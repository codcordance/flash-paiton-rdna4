// =============================================================================
// c4_dflash2_fused_ops.hip - Fused DFlash2 Auxiliary Ops (Quant, Conv, Norm, RoPE, Score)
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Fused auxiliary kernels for the 5-layer DFlash2 speculative drafter
// (attention_conv, mlp_conv, self_attn QK-Norm+RoPE, post-layer residual and
// RMSNorm, and CandidateSelector edge scoring before drafting the next K=7
// tokens). Left unfused, DFlash2 runs each 2-tap grouped convolution, residual
// add, RMSNorm, block-128 FP8 quant, QK-Norm, RoPE, and edge scoring as
// separate PyTorch or Triton launches, writing and re-reading [M, 5120] BF16
// buffers dozens of times per step while streaming 254.3 MB of BF16 codebooks
// during candidate scoring.
//
// Replacing those eager/Triton launches with single-pass Wave32 HIP kernels
// keeps adjacent elementwise and reduction stages in registers:
//   1. rdna4_bf16_to_fp8_g128:
//      1-wave-per-128-group BF16 -> FP8 E4M3FN + scale quantizer.
//   2. rdna4_grouped_conv_t2_quant_g128 (M = 33..64 & prefill):
//      Fuses 2-tap grouped conv directly into block-128 FP8 quant, skipping
//      the intermediate [M, 5120] BF16 write before qkv_proj and gate_up_proj.
//   3. rdna4_grouped_conv_t2_add_rms_5120 (M = 17..64 o_proj, M >= 33 down_proj):
//      Fuses 2-tap output conv + residual add + RMSNorm into a single launch.
//   4. rdna4_score_edges_k16_r256_int8:
//      Fuses CandidateSelector._score_edges (K=16, R=256) on row-wise INT8
//      codebooks (2x less memory traffic, freeing +125.2 MB VRAM).
//   5. rdna4_dflash_qk_norm_rope & rdna4_grouped_conv_t2:
//      Prefill (M > 64) and fallback fused kernels for QK-Norm+NeoX-RoPE and
//      standalone 2-tap grouped conv.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Reinterpret a BF16 bit pattern as FP32 by placing it in the upper 16 bits
// (zero-extending the lower 16 mantissa bits, exact for all finite BF16 values).
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// IEEE-754 round-to-nearest-even (RNE) conversion from FP32 to BF16.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// ============================================================================
// 1. Fast BF16 -> Block-128 FP8 E4M3FN + FP32 Scale (1 wave = 1 group of 128)
// ============================================================================
// Quantizes X[M, K] BF16 into per-group-128 FP8 E4M3FN activations Q[M, K] and
// per-group FP32 scales As[M, K/128] for downstream NF4-A8 WMMA projections.
// Work mapping: 1 Wave32 owns 1 group of 128 elements (32 lanes x 4 BF16/lane),
// so the group absmax reduction finishes entirely in registers with 0 LDS.
__global__ __launch_bounds__(128, 8)
void bf16_to_fp8_g128_kernel(
    const uint16_t* __restrict__ X,  // [M, K] BF16
    uint8_t* __restrict__ Q,         // [M, K] FP8 E4M3FN
    float* __restrict__ As,          // [M, K/128] FP32
    int M,
    int K
) {
    // 4 waves (128 threads) per workgroup -> 4 groups of 128 elements per block.
    int ng = K >> 7;
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= M * ng) return;

    int m = warp_global / ng;
    int g = warp_global - m * ng;
    int col_base = (g << 7) + (lane << 2);

    // Coalesced 64-bit load (4 contiguous BF16 values per lane = 128 per wave).
    uint2 v = *reinterpret_cast<const uint2*>(X + (int64_t)m * K + col_base);
    float f0 = bf16_to_f32(v.x & 0xFFFFu);
    float f1 = bf16_to_f32(v.x >> 16);
    float f2 = bf16_to_f32(v.y & 0xFFFFu);
    float f3 = bf16_to_f32(v.y >> 16);

    // Wave32 butterfly reduction to find group absmax across all 128 channels.
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    // Scale maps group absmax onto FP8 E4M3FN max finite value (448.0), floored
    // at 1e-12 to guard against division by zero on all-zero groups.
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;

    float q0 = fminf(fmaxf(f0 * inv_sc, -448.0f), 448.0f);
    float q1 = fminf(fmaxf(f1 * inv_sc, -448.0f), 448.0f);
    float q2 = fminf(fmaxf(f2 * inv_sc, -448.0f), 448.0f);
    float q3 = fminf(fmaxf(f3 * inv_sc, -448.0f), 448.0f);

    // Hardware RDNA4 FP32->FP8 packed conversion: first call writes bytes 0..1,
    // second call with hi=true packs bytes 2..3 into the upper half of `pk`.
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(q2, q3, pk, true);
    *reinterpret_cast<uint32_t*>(Q + (int64_t)m * K + col_base) = pk;
    if (lane == 0) {
        As[(int64_t)m * ng + g] = sc;
    }
}

// ============================================================================
// 2. Standalone Fused DFlashGroupedConv (taps=2, group_size=16)
// ============================================================================
// Computes the causal 2-tap grouped convolution within each draft block of
// length `block_size` (typically 8):
//   Out[m, c] = (Base[0, c] + Delta[m, 0, c/16]) * H[m, c]
//             + (pos >= 1 ? (Base[1, c] + Delta[m, 1, c/16]) * H[m-1, c] : 0)
// where `pos = m % block_size` prevents tap 1 from bleeding across independent
// draft blocks. Explicit (d_row_stride, d_tap_stride) reads slices directly
// from kernel_projection output without .contiguous() copies.
__global__ __launch_bounds__(128, 8)
void grouped_conv_t2_g16_kernel(
    const uint16_t* __restrict__ H,     // [M, D] BF16 (row-stride h_row_stride)
    const uint16_t* __restrict__ Delta, // [M, 2, D/16] BF16 (strided)
    const uint16_t* __restrict__ Base,  // [2, D] BF16 contiguous
    uint16_t* __restrict__ Out,         // [M, D] BF16 contiguous
    int M,
    int D,
    int block_size,
    int64_t h_row_stride,
    int64_t d_row_stride,
    int64_t d_tap_stride
) {
    // Each thread processes 8 contiguous BF16 channels (uint4 = 16 bytes),
    // which lie inside ONE single group of 16 -> only 2 scalar delta loads per thread.
    int m = blockIdx.y;
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int col = col8 << 3;
    if (m >= M || col >= D) return;

    // Fast bitmask modulo when block_size is a power of two (e.g. 8).
    int grp = col >> 4;
    int pos = (block_size & (block_size - 1)) == 0 ? (m & (block_size - 1)) : (m % block_size);
    bool has_prev = (pos >= 1);

    // Load dynamic per-group tap-0 and (if not first in block) tap-1 deltas.
    const uint16_t* d_ptr = Delta + (int64_t)m * d_row_stride + grp;
    float d0 = bf16_to_f32(d_ptr[0]);
    float d1 = has_prev ? bf16_to_f32(d_ptr[d_tap_stride]) : 0.0f;

    // Vectorized 16B loads for tap-0 hidden states and static base weights.
    uint4 h0 = *reinterpret_cast<const uint4*>(H + (int64_t)m * h_row_stride + col);
    uint4 b0 = *reinterpret_cast<const uint4*>(Base + col);

    // Tap-1 reads token (m - 1) and Base[1, col..col+7] when inside a block.
    uint4 h1 = {0u, 0u, 0u, 0u};
    uint4 b1 = {0u, 0u, 0u, 0u};
    if (has_prev) {
        h1 = *reinterpret_cast<const uint4*>(H + (int64_t)(m - 1) * h_row_stride + col);
        b1 = *reinterpret_cast<const uint4*>(Base + D + col);
    }

    // Evaluate 2 packed BF16 channels in FP32 and repack as BF16.
    auto calc_pair = [&](uint32_t hp0, uint32_t bp0, uint32_t hp1, uint32_t bp1) -> uint32_t {
        float x0 = bf16_to_f32(hp0 & 0xFFFFu);
        float c0 = bf16_to_f32(bp0 & 0xFFFFu) + d0;
        float y0 = c0 * x0;
        float x1 = bf16_to_f32(hp0 >> 16);
        float c1 = bf16_to_f32(bp0 >> 16) + d0;
        float y1 = c1 * x1;
        if (has_prev) {
            y0 += (bf16_to_f32(bp1 & 0xFFFFu) + d1) * bf16_to_f32(hp1 & 0xFFFFu);
            y1 += (bf16_to_f32(bp1 >> 16) + d1)     * bf16_to_f32(hp1 >> 16);
        }
        return static_cast<uint32_t>(f32_to_bf16_rn(y0)) | (static_cast<uint32_t>(f32_to_bf16_rn(y1)) << 16);
    };

    uint4 out_v;
    out_v.x = calc_pair(h0.x, b0.x, h1.x, b1.x);
    out_v.y = calc_pair(h0.y, b0.y, h1.y, b1.y);
    out_v.z = calc_pair(h0.z, b0.z, h1.z, b1.z);
    out_v.w = calc_pair(h0.w, b0.w, h1.w, b1.w);
    *reinterpret_cast<uint4*>(Out + (int64_t)m * D + col) = out_v;
}

// ============================================================================
// 3. Fused CandidateSelector._score_edges (K=16, R=256, INT8 codebooks)
// ============================================================================
// Computes the 16x16 pairwise transition score matrix for each draft step (b, l):
//   ScoresOut[b, l, p, c] = UnaryLogits[b, l, c]
//                         + sum_{k=0}^{255} (Pred[prev_tok[p], k] * Hidden[b, l, k]) * Succ[cur_tok[c], k]
// At l == 0, every predecessor row p uses the single confirmed AnchorIds[b].
//
// Work mapping: 1 block of 256 threads per (b, l) position.
//   - Load phase: all 256 threads coalesce across rank R=256 to dequantize
//     the 16 successor rows and 16 predecessor rows (pre-multiplied by Hidden)
//     from row-wise INT8 codebooks into LDS.
//   - Compute phase: each of the 256 threads owns one (p, c) output cell
//     (p = tid >> 4, c = tid & 15) and accumulates its 256-dim dot product.
template <bool UNARY_FP32>
__global__ __launch_bounds__(256, 4)
void score_edges_k16_r256_int8_kernel(
    const int8_t* __restrict__ PredI8,       // [V, 256] int8 predecessor codebook
    const float* __restrict__ PredSc,        // [V] FP32 per-token scale
    const int8_t* __restrict__ SuccI8,       // [V, 256] int8 successor codebook
    const float* __restrict__ SuccSc,        // [V] FP32 per-token scale
    const int32_t* __restrict__ CandIds,     // [B, L, 16] int32 top-16 candidate IDs
    const void* __restrict__ UnaryLogits,    // [B, L, 16] fp32 or bf16 unary scores
    const uint16_t* __restrict__ Hidden,     // [B, L, 256] BF16 projected hidden state
    const int32_t* __restrict__ AnchorIds,   // [B] int32 anchor token ID for l == 0
    void* __restrict__ ScoresOut,            // [B, L, 16, 16] fp32 or bf16
    int B,
    int L,
    int V
) {
    int bl = blockIdx.x;
    int b = bl / L;
    int l = bl - b * L;
    int tid = threadIdx.x;

    // `succ_lds` is padded from 256 to 260 floats (+4 floats = +16B) so threads
    // with the same k and different successor index c hit distinct LDS banks.
    __shared__ float h_lds[256];
    __shared__ float succ_lds[16][260];
    __shared__ float pred_lds[16][256];

    h_lds[tid] = bf16_to_f32(Hidden[(int64_t)bl * 256 + tid]);
    __syncthreads();

    // Cooperatively gather and dequantize the 16 current-step successor vectors.
    const int32_t* cands_cur = CandIds + (int64_t)bl * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int32_t tok = cands_cur[r];
        if (tok < 0 || tok >= V) tok = 0;
        succ_lds[r][tid] = static_cast<float>(SuccI8[(int64_t)tok * 256 + tid]) * SuccSc[tok];
    }

    // Gather predecessor vectors and fuse the elementwise Hidden multiplication
    // into pred_lds once (16*256 muls instead of 16*16*256 in the inner loop).
    if (l == 0) {
        int32_t atok = AnchorIds[b];
        if (atok < 0 || atok >= V) atok = 0;
        pred_lds[0][tid] = static_cast<float>(PredI8[(int64_t)atok * 256 + tid]) * PredSc[atok] * h_lds[tid];
    } else {
        const int32_t* cands_prev = CandIds + (int64_t)(bl - 1) * 16;
        float hv = h_lds[tid];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int32_t tok = cands_prev[r];
            if (tok < 0 || tok >= V) tok = 0;
            pred_lds[r][tid] = static_cast<float>(PredI8[(int64_t)tok * 256 + tid]) * PredSc[tok] * hv;
        }
    }
    __syncthreads();

    // Each thread computes one (p, c) bilinear edge score across R=256 dims.
    int p = tid >> 4;
    int c = tid & 15;
    int p_src = (l == 0) ? 0 : p;

    float dot = 0.0f;
    const float* pp = pred_lds[p_src];
    const float* sp = succ_lds[c];
    #pragma unroll 16
    for (int k = 0; k < 256; ++k) {
        dot = __fmaf_rn(pp[k], sp[k], dot);
    }

    // Add unary logit for successor candidate c and write out in requested dtype.
    int64_t out_idx = (int64_t)bl * 256 + tid;
    if constexpr (UNARY_FP32) {
        float u = reinterpret_cast<const float*>(UnaryLogits)[(int64_t)bl * 16 + c];
        reinterpret_cast<float*>(ScoresOut)[out_idx] = u + dot;
    } else {
        float u = bf16_to_f32(reinterpret_cast<const uint16_t*>(UnaryLogits)[(int64_t)bl * 16 + c]);
        reinterpret_cast<uint16_t*>(ScoresOut)[out_idx] = f32_to_bf16_rn(u + dot);
    }
}

extern "C" {

// Host dispatcher for standalone BF16 -> block-128 FP8 quantizer.
int rdna4_bf16_to_fp8_g128(
    const void* X_bf16,
    void* Q_fp8_out,
    void* As_fp32_out,
    int M,
    int K,
    hipStream_t stream
) {
    if (M <= 0 || (K & 127) != 0) return -1;
    int ng = K >> 7;
    int total_warps = M * ng;
    int q_blocks = (total_warps + 3) >> 2;
    bf16_to_fp8_g128_kernel<<<q_blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(X_bf16),
        reinterpret_cast<uint8_t*>(Q_fp8_out),
        reinterpret_cast<float*>(As_fp32_out),
        M, K
    );
    return 0;
}

// Host dispatcher for standalone 2-tap grouped conv (prefill / fallback path).
int rdna4_grouped_conv_t2(
    const void* H,
    const void* Delta,
    const void* Base,
    void* Out,
    int M,
    int D,
    int block_size,
    int64_t h_row_stride,
    int64_t d_row_stride,
    int64_t d_tap_stride,
    hipStream_t stream
) {
    if (M <= 0 || (D & 15) != 0) return -1;
    int n_col8 = D >> 3;
    dim3 grid((n_col8 + 127) >> 7, M, 1);
    grouped_conv_t2_g16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(H),
        reinterpret_cast<const uint16_t*>(Delta),
        reinterpret_cast<const uint16_t*>(Base),
        reinterpret_cast<uint16_t*>(Out),
        M, D, block_size, h_row_stride, d_row_stride, d_tap_stride
    );
    return 0;
}

// Host dispatcher for fused INT8 CandidateSelector edge scoring (1 block per (b, l)).
int rdna4_score_edges_k16_r256_int8(
    const void* PredI8,
    const void* PredSc,
    const void* SuccI8,
    const void* SuccSc,
    const void* CandIds,
    const void* UnaryLogits,
    const void* Hidden,
    const void* AnchorIds,
    void* ScoresOut,
    int B,
    int L,
    int V,
    int unary_is_fp32,
    hipStream_t stream
) {
    if (B <= 0 || L <= 0 || V <= 0) return -1;
    int bl = B * L;
    if (unary_is_fp32) {
        score_edges_k16_r256_int8_kernel<true><<<bl, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(PredI8),
            reinterpret_cast<const float*>(PredSc),
            reinterpret_cast<const int8_t*>(SuccI8),
            reinterpret_cast<const float*>(SuccSc),
            reinterpret_cast<const int32_t*>(CandIds),
            UnaryLogits,
            reinterpret_cast<const uint16_t*>(Hidden),
            reinterpret_cast<const int32_t*>(AnchorIds),
            ScoresOut, B, L, V
        );
    } else {
        score_edges_k16_r256_int8_kernel<false><<<bl, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(PredI8),
            reinterpret_cast<const float*>(PredSc),
            reinterpret_cast<const int8_t*>(SuccI8),
            reinterpret_cast<const float*>(SuccSc),
            reinterpret_cast<const int32_t*>(CandIds),
            UnaryLogits,
            reinterpret_cast<const uint16_t*>(Hidden),
            reinterpret_cast<const int32_t*>(AnchorIds),
            ScoresOut, B, L, V
        );
    }
    return 0;
}

} // extern "C"

// ============================================================================
// 4. Fused DFlash2 QK-RMSNorm + NeoX RoPE (head_dim=128, 32 Q + 8 K)
// ============================================================================
// Replaces 2x rms_norm + index_select + 2x Triton NeoX RoPE per layer
// (5 layers -> 20-30 launches reduced to 5 launches, ~3 us/layer, 0 LDS, 0 spills).
//
// Pure-VALU Wave32 butterfly sum reduction (zero LDS ds_bpermute traffic):
//   - DPP 0xB1: quad_perm [1,0,3,2] (XOR 1)
//   - DPP 0x4E: quad_perm [2,3,0,1] (XOR 2)
//   - permlane16 (0x32107654, 0xBA98FEDC): swap 4-lane quads within 16-lane half (XOR 4)
//   - permlane16 (0xFEDCBA98, 0x76543210): swap 8-lane halves within 16-lane half (XOR 8)
//   - permlanex16 (0x76543210, 0xFEDCBA98): exchange lanes 0..15 with 16..31 (XOR 16)
__device__ __forceinline__ float c4_wave32_sum_valu(float v) {
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xB1, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4E, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0x32107654u, 0xBA98FEDCu, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0xFEDCBA98u, 0x76543210u, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xFEDCBA98u, false, false));
    return v;
}

// 1 Wave32 processes one complete 128-dim Q or K head for one token.
// Lane `lane` (0..31) owns 4 elements: {2*lane, 2*lane+1} in the lower half
// (0..63) and {2*lane+64, 2*lane+65} in the upper half (64..127). Because
// NeoX RoPE rotates pairs (d, d+64), both elements of each pair live in the
// same lane's registers, eliminating cross-lane shuffles during RoPE.
template <bool POS_I64, bool CS_F32>
__launch_bounds__(128, 8)
__global__ void dflash_qk_norm_rope_kernel(
    const uint16_t* __restrict__ qkv,           // [M, qkv_stride] bf16 (Q: 0..4095, K: 4096..5119)
    int64_t qkv_stride,
    const uint16_t* __restrict__ q_weight,      // [128] bf16
    const uint16_t* __restrict__ k_weight,      // [128] bf16
    const void* __restrict__ cos_sin_cache,     // [max_pos, 128] (cos: 0..63, sin: 64..127)
    const void* __restrict__ positions,         // [M] int64 or int32
    uint16_t* __restrict__ q_out,               // [M, 4096] bf16
    uint16_t* __restrict__ k_out,               // [M, 1024] bf16
    int M,
    float eps
) {
    // Map each wave to one (tok, head) pair across all 40 Q+K heads per token.
    const int wave_global = (blockIdx.x * 4) + (threadIdx.x >> 5);
    const int total_waves = M * 40; // 32 Q + 8 K heads per token
    if (wave_global >= total_waves) return;

    const int tok = wave_global / 40;
    const int h = wave_global - tok * 40;
    const bool is_k = (h >= 32);
    const int lane = threadIdx.x & 31;
    const int p0 = lane * 2; // 0, 2, ..., 62

    const uint16_t* in_head = qkv + static_cast<int64_t>(tok) * qkv_stride + h * 128;
    const uint16_t* w_ptr = is_k ? k_weight : q_weight;
    uint16_t* out_head = is_k
        ? (k_out + static_cast<int64_t>(tok) * 1024 + (h - 32) * 128)
        : (q_out + static_cast<int64_t>(tok) * 4096 + h * 128);

    // Load lower-half pair (p0, p0+1) and upper-half NeoX partner (p0+64, p0+65).
    uint32_t x_lo_u = *reinterpret_cast<const uint32_t*>(in_head + p0);
    uint32_t x_hi_u = *reinterpret_cast<const uint32_t*>(in_head + p0 + 64);
    float x0 = bf16_to_f32(static_cast<uint16_t>(x_lo_u & 0xFFFFu));
    float x1 = bf16_to_f32(static_cast<uint16_t>(x_lo_u >> 16));
    float x2 = bf16_to_f32(static_cast<uint16_t>(x_hi_u & 0xFFFFu));
    float x3 = bf16_to_f32(static_cast<uint16_t>(x_hi_u >> 16));

    // Per-head RMSNorm across all 128 channels using pure-VALU Wave32 sum.
    float ssq = c4_wave32_sum_valu(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv = rsqrtf(ssq * (1.0f / 128.0f) + eps);

    uint32_t w_lo_u = *reinterpret_cast<const uint32_t*>(w_ptr + p0);
    uint32_t w_hi_u = *reinterpret_cast<const uint32_t*>(w_ptr + p0 + 64);
    float n0 = x0 * inv * bf16_to_f32(static_cast<uint16_t>(w_lo_u & 0xFFFFu));
    float n1 = x1 * inv * bf16_to_f32(static_cast<uint16_t>(w_lo_u >> 16));
    float n2 = x2 * inv * bf16_to_f32(static_cast<uint16_t>(w_hi_u & 0xFFFFu));
    float n3 = x3 * inv * bf16_to_f32(static_cast<uint16_t>(w_hi_u >> 16));

    // Fetch cos/sin frequencies for this token's rotary position (FP32 or BF16 cache).
    int64_t pos = POS_I64
        ? reinterpret_cast<const int64_t*>(positions)[tok]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[tok]);

    float c0, c1, s0, s1;
    if constexpr (CS_F32) {
        const float* cs = reinterpret_cast<const float*>(cos_sin_cache) + pos * 128;
        float2 c01 = *reinterpret_cast<const float2*>(cs + p0);
        float2 s01 = *reinterpret_cast<const float2*>(cs + p0 + 64);
        c0 = c01.x; c1 = c01.y; s0 = s01.x; s1 = s01.y;
    } else {
        const uint16_t* cs = reinterpret_cast<const uint16_t*>(cos_sin_cache) + pos * 128;
        uint32_t c_u = *reinterpret_cast<const uint32_t*>(cs + p0);
        uint32_t s_u = *reinterpret_cast<const uint32_t*>(cs + p0 + 64);
        c0 = bf16_to_f32(static_cast<uint16_t>(c_u & 0xFFFFu));
        c1 = bf16_to_f32(static_cast<uint16_t>(c_u >> 16));
        s0 = bf16_to_f32(static_cast<uint16_t>(s_u & 0xFFFFu));
        s1 = bf16_to_f32(static_cast<uint16_t>(s_u >> 16));
    }

    // Apply lane-private NeoX rotation on (n0, n2) and (n1, n3), then pack BF16.
    float o0 = n0 * c0 - n2 * s0;
    float o1 = n1 * c1 - n3 * s1;
    float o2 = n2 * c0 + n0 * s0;
    float o3 = n3 * c1 + n1 * s1;

    uint32_t o_lo = static_cast<uint32_t>(f32_to_bf16_rn(o0)) | (static_cast<uint32_t>(f32_to_bf16_rn(o1)) << 16);
    uint32_t o_hi = static_cast<uint32_t>(f32_to_bf16_rn(o2)) | (static_cast<uint32_t>(f32_to_bf16_rn(o3)) << 16);
    *reinterpret_cast<uint32_t*>(out_head + p0) = o_lo;
    *reinterpret_cast<uint32_t*>(out_head + p0 + 64) = o_hi;
}

// Host dispatcher specializing on position index width (i64 vs i32) and
// cos/sin cache dtype (fp32 vs bf16).
extern "C" int rdna4_dflash_qk_norm_rope(
    const void* qkv,
    int64_t qkv_stride,
    const void* q_weight,
    const void* k_weight,
    const void* cos_sin_cache,
    const void* positions,
    void* q_out,
    void* k_out,
    int M,
    float eps,
    int pos_is_i64,
    int cs_is_f32,
    hipStream_t stream
) {
    if (M <= 0) return 0;
    int blocks = (M * 40 + 3) / 4;
    if (pos_is_i64) {
        if (cs_is_f32) {
            dflash_qk_norm_rope_kernel<true, true><<<blocks, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qkv), qkv_stride,
                reinterpret_cast<const uint16_t*>(q_weight), reinterpret_cast<const uint16_t*>(k_weight),
                cos_sin_cache, positions,
                reinterpret_cast<uint16_t*>(q_out), reinterpret_cast<uint16_t*>(k_out), M, eps);
        } else {
            dflash_qk_norm_rope_kernel<true, false><<<blocks, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qkv), qkv_stride,
                reinterpret_cast<const uint16_t*>(q_weight), reinterpret_cast<const uint16_t*>(k_weight),
                cos_sin_cache, positions,
                reinterpret_cast<uint16_t*>(q_out), reinterpret_cast<uint16_t*>(k_out), M, eps);
        }
    } else {
        if (cs_is_f32) {
            dflash_qk_norm_rope_kernel<false, true><<<blocks, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qkv), qkv_stride,
                reinterpret_cast<const uint16_t*>(q_weight), reinterpret_cast<const uint16_t*>(k_weight),
                cos_sin_cache, positions,
                reinterpret_cast<uint16_t*>(q_out), reinterpret_cast<uint16_t*>(k_out), M, eps);
        } else {
            dflash_qk_norm_rope_kernel<false, false><<<blocks, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qkv), qkv_stride,
                reinterpret_cast<const uint16_t*>(q_weight), reinterpret_cast<const uint16_t*>(k_weight),
                cos_sin_cache, positions,
                reinterpret_cast<uint16_t*>(q_out), reinterpret_cast<uint16_t*>(k_out), M, eps);
        }
    }
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 5. Fused DFlashGroupedConv (taps=2, group=16) + Residual Add + RMSNorm (D=5120)
// ============================================================================
// Grid: (M,), Block: 320 threads = 10 waves x 32 lanes.
// Because D = 5120 = 320 * 16, each thread owns EXACTLY 16 contiguous channels
// (= 1 full conv group -> only 2 scalar delta loads, 2x uint4 vector loads).
// Pure-VALU wave32_sum + 40B LDS + 1 workgroup barrier keeps all 16 residual
// channels live in registers (`r_val[16]`) across the RMSNorm reduction.
__device__ __forceinline__ float wave32_sum_valu_c4(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    int iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
    iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
    iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false));
    return v;
}

__global__ __launch_bounds__(320, 4)
void grouped_conv_t2_add_rms_5120_kernel(
    const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ Delta,
    const uint16_t* __restrict__ Base,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    uint16_t* __restrict__ Norm_out,
    uint16_t* __restrict__ Res_out,
    int M, int block_size, float eps,
    int64_t h_row_stride, int64_t d_row_stride, int64_t d_tap_stride
) {
    constexpr int D = 5120;
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..319 = conv group index
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = tid << 4;    // 16 contiguous channels per thread

    // Only 10 floats used (1 partial sum-of-squares per wave).
    __shared__ float smem[16];

    // Check draft-block boundary so tap 1 does not cross into the prior block.
    int pos = (block_size & (block_size - 1)) == 0 ? (m & (block_size - 1)) : (m % block_size);
    bool has_prev = (pos >= 1);

    const uint16_t* d_ptr = Delta + (int64_t)m * d_row_stride + tid;
    float d0 = bf16_to_f32(d_ptr[0]);
    float d1 = has_prev ? bf16_to_f32(d_ptr[d_tap_stride]) : 0.0f;

    // Issue coalesced 128-bit loads for all 16 channels (2 x uint4 each).
    const uint4* h0_p = reinterpret_cast<const uint4*>(H + (int64_t)m * h_row_stride + col);
    const uint4* b0_p = reinterpret_cast<const uint4*>(Base + col);
    const uint4* r_p  = reinterpret_cast<const uint4*>(Residual + (int64_t)m * D + col);
    const uint4* w_p  = reinterpret_cast<const uint4*>(Weight + col);

    uint4 h0a = h0_p[0], h0b = h0_p[1];
    uint4 b0a = b0_p[0], b0b = b0_p[1];
    uint4 ra  = r_p[0],  rb  = r_p[1];
    uint4 wa  = w_p[0],  wb  = w_p[1];

    uint4 h1a = {0u,0u,0u,0u}, h1b = {0u,0u,0u,0u};
    uint4 b1a = {0u,0u,0u,0u}, b1b = {0u,0u,0u,0u};
    if (has_prev) {
        const uint4* h1_p = reinterpret_cast<const uint4*>(H + (int64_t)(m - 1) * h_row_stride + col);
        const uint4* b1_p = reinterpret_cast<const uint4*>(Base + D + col);
        h1a = h1_p[0]; h1b = h1_p[1];
        b1a = b1_p[0]; b1b = b1_p[1];
    }

    // Stage 1: compute 2-tap grouped conv + residual add in FP32, keep the
    // updated residual in `r_val[16]` for Stage 2, accumulate local sum-of-squares,
    // and pack BF16 residual output `Res_out`.
    float r_val[16];
    float sq = 0.0f;
    auto proc_u4 = [&](uint4 h0v, uint4 b0v, uint4 h1v, uint4 b1v, uint4 rv, int base_i, uint4& ro_out) {
        const uint32_t h0a_u[4] = {h0v.x, h0v.y, h0v.z, h0v.w};
        const uint32_t b0a_u[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
        const uint32_t h1a_u[4] = {h1v.x, h1v.y, h1v.z, h1v.w};
        const uint32_t b1a_u[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
        const uint32_t rva_u[4] = {rv.x,  rv.y,  rv.z,  rv.w};
        uint32_t out_u[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float y0 = (bf16_to_f32(b0a_u[p] & 0xFFFFu) + d0) * bf16_to_f32(h0a_u[p] & 0xFFFFu);
            float y1 = (bf16_to_f32(b0a_u[p] >> 16)     + d0) * bf16_to_f32(h0a_u[p] >> 16);
            if (has_prev) {
                y0 += (bf16_to_f32(b1a_u[p] & 0xFFFFu) + d1) * bf16_to_f32(h1a_u[p] & 0xFFFFu);
                y1 += (bf16_to_f32(b1a_u[p] >> 16)     + d1) * bf16_to_f32(h1a_u[p] >> 16);
            }
            float s0 = y0 + bf16_to_f32(rva_u[p] & 0xFFFFu);
            float s1 = y1 + bf16_to_f32(rva_u[p] >> 16);
            r_val[base_i + 2 * p + 0] = s0;
            r_val[base_i + 2 * p + 1] = s1;
            sq += s0 * s0 + s1 * s1;
            out_u[p] = static_cast<uint32_t>(f32_to_bf16_rn(s0)) | (static_cast<uint32_t>(f32_to_bf16_rn(s1)) << 16);
        }
        ro_out = {out_u[0], out_u[1], out_u[2], out_u[3]};
    };

    uint4 ro_a, ro_b;
    proc_u4(h0a, b0a, h1a, b1a, ra, 0, ro_a);
    proc_u4(h0b, b0b, h1b, b1b, rb, 8, ro_b);

    uint4* ro_p = reinterpret_cast<uint4*>(Res_out + (int64_t)m * D + col);
    ro_p[0] = ro_a;
    ro_p[1] = ro_b;

    // Stage 2: two-level RMSNorm reduction across 10 waves -> single __syncthreads().
    // Every wave independently reduces all 10 wave totals so every thread gets
    // `inv_rms` without a second barrier.
    float w_sq = wave32_sum_valu_c4(sq);
    if (lane == 0) smem[wid] = w_sq;
    __syncthreads();

    float tot_sq = (lane < 10) ? smem[lane] : 0.0f;
    tot_sq = wave32_sum_valu_c4(tot_sq);
    float inv_rms = rsqrtf(tot_sq * (1.0f / 5120.0f) + eps);

    // Stage 3: scale register-resident residuals by inv_rms * Weight and write BF16.
    auto pack_norm = [&](uint4 wv, int base_i) -> uint4 {
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ou[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float n0 = r_val[base_i + 2 * p + 0] * inv_rms * bf16_to_f32(wu[p] & 0xFFFFu);
            float n1 = r_val[base_i + 2 * p + 1] * inv_rms * bf16_to_f32(wu[p] >> 16);
            ou[p] = static_cast<uint32_t>(f32_to_bf16_rn(n0)) | (static_cast<uint32_t>(f32_to_bf16_rn(n1)) << 16);
        }
        return {ou[0], ou[1], ou[2], ou[3]};
    };

    uint4* no_p = reinterpret_cast<uint4*>(Norm_out + (int64_t)m * D + col);
    no_p[0] = pack_norm(wa, 0);
    no_p[1] = pack_norm(wb, 8);
}

// Host dispatcher for fused 2-tap conv + residual add + RMSNorm (D=5120).
extern "C" int rdna4_grouped_conv_t2_add_rms_5120(
    const void* H, const void* Delta, const void* Base,
    const void* Residual, const void* Weight,
    void* Norm_out, void* Res_out,
    int M, int block_size, float eps,
    int64_t h_row_stride, int64_t d_row_stride, int64_t d_tap_stride,
    hipStream_t stream
) {
    if (M <= 0) return -1;
    grouped_conv_t2_add_rms_5120_kernel<<<M, 320, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(H),
        reinterpret_cast<const uint16_t*>(Delta),
        reinterpret_cast<const uint16_t*>(Base),
        reinterpret_cast<const uint16_t*>(Residual),
        reinterpret_cast<const uint16_t*>(Weight),
        reinterpret_cast<uint16_t*>(Norm_out),
        reinterpret_cast<uint16_t*>(Res_out),
        M, block_size, eps, h_row_stride, d_row_stride, d_tap_stride
    );
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 6. Fused DFlashGroupedConv (taps=2, group=16) + Block-128 FP8 E4M3FN Quant
// ============================================================================
// 1 Wave32 = 1 block-128 quantization group (32 lanes x 4 contiguous BF16
// channels; each lane falls cleanly inside 1 conv group of 16).
// Eliminates the [M, 5120] BF16 round-trip + separate bf16_to_fp8_g128 launch
// before DFlash2 NF4-A8 MLP and QKV projections.
//
// Pure-VALU Wave32 butterfly max reduction (zero LDS traffic).
__device__ __forceinline__ float wave32_max_valu_c4(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    int iv = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false)));
    iv = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false)));
    iv = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false)));
    return v;
}

__global__ __launch_bounds__(128, 8)
void grouped_conv_t2_g16_quant_g128_kernel(
    const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ Delta,
    const uint16_t* __restrict__ Base,
    uint8_t* __restrict__ Q_out,
    float* __restrict__ As_out,
    int M, int D, int block_size,
    int64_t h_row_stride, int64_t d_row_stride, int64_t d_tap_stride
) {
    int ng128 = D >> 7;
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= M * ng128) return;

    // Each lane owns 4 contiguous channels; col >> 4 selects its group of 16.
    int m = warp_global / ng128;
    int g128 = warp_global - m * ng128;
    int col = (g128 << 7) + (lane << 2);
    int grp16 = col >> 4;
    int pos = (block_size & (block_size - 1)) == 0 ? (m & (block_size - 1)) : (m % block_size);
    bool has_prev = (pos >= 1);

    // Stage 1: evaluate 2-tap grouped conv on 4 channels in FP32.
    const uint16_t* d_ptr = Delta + (int64_t)m * d_row_stride + grp16;
    float d0 = bf16_to_f32(d_ptr[0]);
    float d1 = has_prev ? bf16_to_f32(d_ptr[d_tap_stride]) : 0.0f;

    uint2 h0 = *reinterpret_cast<const uint2*>(H + (int64_t)m * h_row_stride + col);
    uint2 b0 = *reinterpret_cast<const uint2*>(Base + col);
    float y0 = (bf16_to_f32(b0.x & 0xFFFFu) + d0) * bf16_to_f32(h0.x & 0xFFFFu);
    float y1 = (bf16_to_f32(b0.x >> 16)     + d0) * bf16_to_f32(h0.x >> 16);
    float y2 = (bf16_to_f32(b0.y & 0xFFFFu) + d0) * bf16_to_f32(h0.y & 0xFFFFu);
    float y3 = (bf16_to_f32(b0.y >> 16)     + d0) * bf16_to_f32(h0.y >> 16);

    if (has_prev) {
        uint2 h1 = *reinterpret_cast<const uint2*>(H + (int64_t)(m - 1) * h_row_stride + col);
        uint2 b1 = *reinterpret_cast<const uint2*>(Base + D + col);
        y0 += (bf16_to_f32(b1.x & 0xFFFFu) + d1) * bf16_to_f32(h1.x & 0xFFFFu);
        y1 += (bf16_to_f32(b1.x >> 16)     + d1) * bf16_to_f32(h1.x >> 16);
        y2 += (bf16_to_f32(b1.y & 0xFFFFu) + d1) * bf16_to_f32(h1.y & 0xFFFFu);
        y3 += (bf16_to_f32(b1.y >> 16)     + d1) * bf16_to_f32(h1.y >> 16);
    }

    // Stage 2: Wave32 absmax reduction and packed FP8 E4M3FN quantization.
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = wave32_max_valu_c4(amax);
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;

    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(y0 * inv_sc, -448.0f), 448.0f),
        fminf(fmaxf(y1 * inv_sc, -448.0f), 448.0f), 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(y2 * inv_sc, -448.0f), 448.0f),
        fminf(fmaxf(y3 * inv_sc, -448.0f), 448.0f), pk, true);
    *reinterpret_cast<uint32_t*>(Q_out + (int64_t)m * D + col) = pk;
    if (lane == 0) {
        As_out[(int64_t)m * ng128 + g128] = sc;
    }
}

// Host dispatcher for fused 2-tap grouped conv + block-128 FP8 quantization.
extern "C" int rdna4_grouped_conv_t2_quant_g128(
    const void* H, const void* Delta, const void* Base,
    void* Q_out, void* As_out,
    int M, int D, int block_size,
    int64_t h_row_stride, int64_t d_row_stride, int64_t d_tap_stride,
    hipStream_t stream
) {
    if (M <= 0 || (D & 127) != 0) return -1;
    int ng128 = D >> 7;
    int blocks = (M * ng128 + 3) >> 2;
    grouped_conv_t2_g16_quant_g128_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(H),
        reinterpret_cast<const uint16_t*>(Delta),
        reinterpret_cast<const uint16_t*>(Base),
        reinterpret_cast<uint8_t*>(Q_out),
        reinterpret_cast<float*>(As_out),
        M, D, block_size, h_row_stride, d_row_stride, d_tap_stride
    );
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 7. Fused Split-K=2 FP32 Reduce + GroupedConv (taps=2) + Residual Add + RMSNorm (D=5120)
// ============================================================================
// Paired directly with `rdna4_nf4a8_gemm_splitk2_partials` for M=33..64
// mlp.down_proj: consumes both FP32 Split-K partial halves [2, M, 5120] straight
// from L2 without launching a separate reduce kernel or writing an intermediate
// [M, 5120] BF16 buffer.
__global__ __launch_bounds__(320, 2)
void splitk2_reduce_conv_t2_add_rms_5120_kernel(
    const float* __restrict__ Part,
    const uint16_t* __restrict__ Delta,
    const uint16_t* __restrict__ Base,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    uint16_t* __restrict__ Norm_out,
    uint16_t* __restrict__ Res_out,
    int M, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride
) {
    constexpr int D = 5120;
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..319 = conv group index
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = tid << 4;

    __shared__ float smem[16];

    int pos = (block_size & (block_size - 1)) == 0 ? (m & (block_size - 1)) : (m % block_size);
    bool has_prev = (pos >= 1);

    const uint16_t* d_ptr = Delta + (int64_t)m * d_row_stride + tid;
    float d0 = bf16_to_f32(d_ptr[0]);
    float d1 = has_prev ? bf16_to_f32(d_ptr[d_tap_stride]) : 0.0f;

    // Stage 1: reduce Split-K=2 FP32 partials for token m (and m-1 when has_prev)
    // directly into register arrays h0[16] and h1[16] via 128-bit float4 loads.
    float h0[16], h1[16];
    const float4* p0a = reinterpret_cast<const float4*>(Part + (int64_t)m * D + col);
    const float4* p0b = reinterpret_cast<const float4*>(Part + (int64_t)(M + m) * D + col);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 a = p0a[i], b = p0b[i];
        h0[i * 4 + 0] = a.x + b.x;
        h0[i * 4 + 1] = a.y + b.y;
        h0[i * 4 + 2] = a.z + b.z;
        h0[i * 4 + 3] = a.w + b.w;
    }
    if (has_prev) {
        const float4* p1a = reinterpret_cast<const float4*>(Part + (int64_t)(m - 1) * D + col);
        const float4* p1b = reinterpret_cast<const float4*>(Part + (int64_t)(M + m - 1) * D + col);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = p1a[i], b = p1b[i];
            h1[i * 4 + 0] = a.x + b.x;
            h1[i * 4 + 1] = a.y + b.y;
            h1[i * 4 + 2] = a.z + b.z;
            h1[i * 4 + 3] = a.w + b.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) h1[i] = 0.0f;
    }

    // Load conv base weights, incoming residual, and RMSNorm weight (2 x uint4 each).
    const uint4* b0_p = reinterpret_cast<const uint4*>(Base + col);
    const uint4* r_p  = reinterpret_cast<const uint4*>(Residual + (int64_t)m * D + col);
    const uint4* w_p  = reinterpret_cast<const uint4*>(Weight + col);
    uint4 b0a = b0_p[0], b0b = b0_p[1];
    uint4 ra  = r_p[0],  rb  = r_p[1];
    uint4 wa  = w_p[0],  wb  = w_p[1];
    uint4 b1a = {0u, 0u, 0u, 0u}, b1b = {0u, 0u, 0u, 0u};
    if (has_prev) {
        const uint4* b1_p = reinterpret_cast<const uint4*>(Base + D + col);
        b1a = b1_p[0]; b1b = b1_p[1];
    }

    // Stage 2: fuse 2-tap grouped conv + residual add, write Res_out, and
    // accumulate per-thread sum-of-squares for RMSNorm.
    float r_val[16];
    float sq = 0.0f;
    auto proc = [&](uint4 b0v, uint4 b1v, uint4 rv, int bi, uint4& ro_out) {
        const uint32_t b0u[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
        const uint32_t b1u[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
        const uint32_t rvu[4] = {rv.x,  rv.y,  rv.z,  rv.w};
        uint32_t ou[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float y0 = (bf16_to_f32(b0u[p] & 0xFFFFu) + d0) * h0[bi + 2 * p + 0];
            float y1 = (bf16_to_f32(b0u[p] >> 16)     + d0) * h0[bi + 2 * p + 1];
            if (has_prev) {
                y0 += (bf16_to_f32(b1u[p] & 0xFFFFu) + d1) * h1[bi + 2 * p + 0];
                y1 += (bf16_to_f32(b1u[p] >> 16)     + d1) * h1[bi + 2 * p + 1];
            }
            float s0 = y0 + bf16_to_f32(rvu[p] & 0xFFFFu);
            float s1 = y1 + bf16_to_f32(rvu[p] >> 16);
            r_val[bi + 2 * p + 0] = s0;
            r_val[bi + 2 * p + 1] = s1;
            sq += s0 * s0 + s1 * s1;
            ou[p] = static_cast<uint32_t>(f32_to_bf16_rn(s0)) | (static_cast<uint32_t>(f32_to_bf16_rn(s1)) << 16);
        }
        ro_out = {ou[0], ou[1], ou[2], ou[3]};
    };

    uint4 ro_a, ro_b;
    proc(b0a, b1a, ra, 0, ro_a);
    proc(b0b, b1b, rb, 8, ro_b);
    uint4* ro_p = reinterpret_cast<uint4*>(Res_out + (int64_t)m * D + col);
    ro_p[0] = ro_a; ro_p[1] = ro_b;

    // Stage 3: two-level wave/workgroup sum-of-squares reduction + RMSNorm output.
    float w_sq = wave32_sum_valu_c4(sq);
    if (lane == 0) smem[wid] = w_sq;
    __syncthreads();
    float tot = (lane < 10) ? smem[lane] : 0.0f;
    tot = wave32_sum_valu_c4(tot);
    float inv_rms = rsqrtf(tot * (1.0f / 5120.0f) + eps);

    auto norm_u4 = [&](uint4 wv, int bi) -> uint4 {
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ou[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v0 = r_val[bi + 2 * p + 0] * bf16_to_f32(wu[p] & 0xFFFFu) * inv_rms;
            float v1 = r_val[bi + 2 * p + 1] * bf16_to_f32(wu[p] >> 16)     * inv_rms;
            ou[p] = static_cast<uint32_t>(f32_to_bf16_rn(v0)) | (static_cast<uint32_t>(f32_to_bf16_rn(v1)) << 16);
        }
        return {ou[0], ou[1], ou[2], ou[3]};
    };
    uint4* no_p = reinterpret_cast<uint4*>(Norm_out + (int64_t)m * D + col);
    no_p[0] = norm_u4(wa, 0);
    no_p[1] = norm_u4(wb, 8);
}

// Host dispatcher for fused Split-K=2 reduce + 2-tap conv + residual add + RMSNorm.
extern "C" int rdna4_splitk2_reduce_conv_t2_add_rms_5120(
    const void* Part, const void* Delta, const void* Base,
    const void* Residual, const void* Weight,
    void* Norm_out, void* Res_out,
    int M, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride, hipStream_t stream
) {
    if (M <= 0) return 0;
    splitk2_reduce_conv_t2_add_rms_5120_kernel<<<M, 320, 0, stream>>>(
        reinterpret_cast<const float*>(Part),
        reinterpret_cast<const uint16_t*>(Delta),
        reinterpret_cast<const uint16_t*>(Base),
        reinterpret_cast<const uint16_t*>(Residual),
        reinterpret_cast<const uint16_t*>(Weight),
        reinterpret_cast<uint16_t*>(Norm_out),
        reinterpret_cast<uint16_t*>(Res_out),
        M, block_size, eps, d_row_stride, d_tap_stride
    );
    return static_cast<int>(hipGetLastError());
}
