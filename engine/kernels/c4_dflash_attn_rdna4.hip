// =============================================================================
// c4_dflash_attn_rdna4.hip - 2-Wave Split-KV Transposed-WMMA SWA Attention
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Self-attention for all 5 DFlash2 drafter layers during decode graphs
// (q_len=8 parallel draft tokens per sequence, 32 Q heads / 8 KV heads,
// GQA 4:1, head_dim=128, FP8 paged KV cache, non-causal sliding window
// SW=2048), intercepting vLLM's TritonAttentionImpl.forward. By default, vLLM
// falls back to generic TRITON_ATTN, which under-uses the 64 CUs on small
// q_len=8 batches, loads non-transposed V tiles through LDS inefficiently, and
// loses numerical accuracy (cos ~0.9875 vs an FP32 SWA oracle), spending 0.40
// to 0.93 ms/step across B=1..8.
//
// This hand-tuned 2-pass Split-KV BF16-WMMA kernel runs 1.8x to 4.9x faster
// than TRITON_ATTN (0.08 to 0.37 ms/step), reaches cos=0.999998 against FP32,
// and stays 100% graph-safe with static scratch:
//   - Exact per-lane non-causal SWA bounds start at t_min = max(0,
//     seq_len-7-W) >> 4, keeping attention cost O(1) for contexts > 2048.
//   - Transposed V stored in LDS (v_lds_T[128][24] BF16) allows single 16B
//     ds_read_b128 loads per D-tile WMMA.
//   - Two wavefronts per workgroup (wavefront 0: query rows 0..15, wavefront 1:
//     16..31) run FP32 online softmax with convergent s_barrier_signal/wait.
//   - Pass 2 (dflash_attn_reduce_vec4_kernel) pads grid.z=9 when num_seqs==8
//     to sidestep an RDNA4 SPI dispatch stall on exact dim3(8, 8, 8) grids,
//     cutting B=8 reduction time from 19.8 us down to 5.4 us.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector typedefs for gfx12 Wave32 BF16 WMMA:
//   - bf16x8: 8 BF16 elements (16B = 4 VGPRs/lane).
//   - f32x8:  8 FP32 accumulator elements per lane for a 16x16 output tile.
typedef __bf16 bf16_t;
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));

// Lightweight LDS-only workgroup barrier on RDNA4 (gfx12).
// Waiting strictly on `s_wait_dscnt 0` synchronizes LDS writes without stalling
// unrelated global memory operations across the two wavefronts.
__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
}

// IEEE-754 round-to-nearest-even (RNE) conversion from FP32 to BF16.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Dequantize 8 packed FP8 E4M3FN bytes (in uint2) into 8 BF16 values (bf16x8).
// Because FP8 E4M3FN has only 3 mantissa bits while BF16 has 7 mantissa bits
// (and identical 8-bit exponent range), every FP8 value converts to FP32 with
// its lower 16 bits identically zero - so taking the upper 16 bits is EXACT
// with zero rounding error!
__device__ __forceinline__ bf16x8 fp8x8_to_bf16x8(uint2 v) {
    uint32_t p[4];
    float f0 = __builtin_amdgcn_cvt_f32_fp8(v.x, 0);
    float f1 = __builtin_amdgcn_cvt_f32_fp8(v.x, 1);
    float f2 = __builtin_amdgcn_cvt_f32_fp8(v.x, 2);
    float f3 = __builtin_amdgcn_cvt_f32_fp8(v.x, 3);
    float f4 = __builtin_amdgcn_cvt_f32_fp8(v.y, 0);
    float f5 = __builtin_amdgcn_cvt_f32_fp8(v.y, 1);
    float f6 = __builtin_amdgcn_cvt_f32_fp8(v.y, 2);
    float f7 = __builtin_amdgcn_cvt_f32_fp8(v.y, 3);
    p[0] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
    p[1] = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
    p[2] = (__float_as_uint(f4) >> 16) | (__float_as_uint(f5) & 0xFFFF0000u);
    p[3] = (__float_as_uint(f6) >> 16) | (__float_as_uint(f7) & 0xFFFF0000u);
    bf16x8 out;
    __builtin_memcpy(&out, p, sizeof(out));
    return out;
}

// Round 8 FP32 softmax probabilities into a BF16 WMMA A-operand fragment (bf16x8).
__device__ __forceinline__ bf16x8 pack_f32x8_to_bf16x8(f32x8 v) {
    uint32_t p[4];
    p[0] = static_cast<uint32_t>(f32_to_bf16_rn(v[0])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[1])) << 16);
    p[1] = static_cast<uint32_t>(f32_to_bf16_rn(v[2])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[3])) << 16);
    p[2] = static_cast<uint32_t>(f32_to_bf16_rn(v[4])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[5])) << 16);
    p[3] = static_cast<uint32_t>(f32_to_bf16_rn(v[6])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[7])) << 16);
    bf16x8 out;
    __builtin_memcpy(&out, p, sizeof(out));
    return out;
}

// ============================================================================
// Pass 1: 2-Wave Split-KV Transposed-V BF16-WMMA SWA Attention Kernel
// ============================================================================
// Geometry:
//   - Grid:  (8 KV heads, num_seqs, num_splits)
//   - Block: 64 threads = 2 Wave32 wavefronts.
//   - DFlash2 decodes q_len=8 parallel draft tokens per sequence with 4:1 GQA
//     (32 Q heads / 8 KV heads) -> 8 * 4 = 32 query rows share each KV head!
//   - Wave 0 owns query rows 0..15; Wave 1 owns query rows 16..31.
//   - Each wave holds its entire [16, 128] BF16 Q tile in registers (`q_reg[8]`
//     = 32 VGPRs) for zero Q LDS traffic across the entire KV loop.
//   - Both waves cooperatively load each [16, 128] FP8 paged KV tile into LDS,
//     storing V transposed (`v_lds_T[128][24]`) so every D-tile WMMA reads
//     8 contiguous KV elements via a single 16B `ds_read_b128`.
template <bool SINGLE_SPLIT>
__global__ __launch_bounds__(64, 4)
void dflash_attn_2w_fp8_kernel(
    const uint16_t* __restrict__ Q,          // [num_seqs * 8, 32, 128] BF16
    const uint8_t*  __restrict__ K_cache,    // paged FP8 E4M3FN
    const uint8_t*  __restrict__ V_cache,    // paged FP8 E4M3FN
    const int32_t*  __restrict__ block_table,// [num_seqs, max_num_blocks]
    const int32_t*  __restrict__ seq_lens,   // [num_seqs]
    const float*    __restrict__ k_scale_ptr,
    const float*    __restrict__ v_scale_ptr,
    float*          __restrict__ O_part,     // [num_seqs, 8, num_splits, 33, 128] (33 = 32 + 1 pad row)
    float*          __restrict__ M_part,     // [num_seqs, 8, num_splits, 32]
    float*          __restrict__ L_part,     // [num_seqs, 8, num_splits, 32]
    uint16_t*       __restrict__ Out,        // [num_seqs * 8, 32, 128] BF16 (used if SINGLE_SPLIT)
    int64_t q_s_tok, int64_t q_s_head,
    int64_t k_s_blk, int64_t k_s_off, int64_t k_s_head,
    int64_t v_s_blk, int64_t v_s_off, int64_t v_s_head,
    int64_t o_s_tok, int64_t o_s_head,
    int bt_stride,
    int block_size,
    int num_splits,
    int sliding_window,                      // <= 0 disables SWA; > 0 matches unified_attention SLIDING_WINDOW (= 1 + window_size[0])
    float softmax_scale
) {
    const int kvh   = blockIdx.x;  // 0..7
    const int seq   = blockIdx.y;  // 0..num_seqs-1
    const int split = SINGLE_SPLIT ? 0 : static_cast<int>(blockIdx.z);
    const int tid   = threadIdx.x; // 0..63
    const int wave  = __builtin_amdgcn_readfirstlane(tid >> 5); // 0 or 1 (owns query rows 0..15 or 16..31)
    const int lane  = tid & 31;    // 0..31
    const int half  = lane >> 4;   // 0 or 1
    const int l16   = lane & 15;   // 0..15

    // Compute active 16-token KV tile range [t_start, t_end) for this split.
    // Earliest KV pos reachable by q_pos=0 (q_abs = seq_len - 8) under SWA is:
    //   seq_len - 8 - (sliding_window - 1) = seq_len - 7 - sliding_window.
    // Starting at t_min = kv_min >> 4 keeps attention cost O(1) for seq_len > 2048.
    const int seq_len = seq_lens[seq];
    const int n_tiles = (seq_len + 15) >> 4;
    int kv_min = (sliding_window > 0) ? (seq_len - 7 - sliding_window) : 0;
    if (kv_min < 0) kv_min = 0;
    const int t_min = kv_min >> 4;
    const int active_tiles = (n_tiles > t_min) ? (n_tiles - t_min) : 0;
    const int tiles_per = SINGLE_SPLIT ? active_tiles : ((active_tiles + num_splits - 1) / num_splits);
    const int t_start = SINGLE_SPLIT ? t_min : (t_min + split * tiles_per);
    const int t_end   = SINGLE_SPLIT ? n_tiles : ((t_start + tiles_per < n_tiles) ? (t_start + tiles_per) : n_tiles);

    // O_part uses 33 rows per split (32 active + 1 unused pad row) instead of 32
    // to break power-of-2 L2 cache set/channel aliasing across splits during Pass 2.
    const int64_t part_base = (((int64_t)seq * 8 + kvh) * num_splits + split);
    float* mp_out = M_part + part_base * 32;
    float* lp_out = L_part + part_base * 32;
    float* op_out = O_part + part_base * 33 * 128;

    // Empty split fast-exit: write sentinel softmax state (m=-1e30, l=0) so
    // Pass 2 skips this split cleanly (or zero Out if SINGLE_SPLIT).
    if (t_start >= t_end || seq_len <= 0) {
        if constexpr (SINGLE_SPLIT) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int qr = wave * 16 + (half << 3) + i;
                    int q_pos = qr >> 2;
                    int gqa_h = qr & 3;
                    int q_tok = seq * 8 + q_pos;
                    int q_hd  = kvh * 4 + gqa_h;
                    Out[(int64_t)q_tok * o_s_tok + (int64_t)q_hd * o_s_head + d_col] = 0;
                }
            }
        } else {
            if (wave == 0) {
                mp_out[lane] = -1e30f;
                lp_out[lane] = 0.0f;
            }
        }
        return;
    }

    // Total LDS: K[16*136] (4.35 KB) + V_T[128*24] (6.14 KB) + alpha[32] (128 B) = 10.62 KB,
    // easily allowing 4 workgroups/CU (__launch_bounds__(64, 4)).
    // Q stays entirely in VGPRs (8 x bf16x8 = 32 VGPRs) -> zero Q LDS reads.
    constexpr int K_STRIDE  = 136; // 128 + 8 bf16 pad -> 0 bank conflicts on K loads
    constexpr int VT_STRIDE = 24;  // 16 + 8 bf16 pad = 48B (16B aligned per d_col -> single ds_read_b128)
    __shared__ uint16_t k_lds[16 * K_STRIDE];
    __shared__ uint16_t v_lds_T[128 * VT_STRIDE];
    __shared__ float    alpha_lds[32];

    // Precompute exact non-causal sliding-window bounds [kv_lo, kv_hi) for this
    // lane's fixed query row `my_qr = wave*16 + l16` (q_pos = my_qr >> 2, gqa_h = my_qr & 3).
    // In DFlash2 non-causal block attention, draft tokens attend bidirectionally
    // to all tokens in [q_abs - W + 1, min(seq_len, q_abs + W)).
    const int my_qr   = wave * 16 + l16; // 0..31 (fixed query row owned by this lane for softmax)
    const int my_qpos = my_qr >> 2;      // 0..7
    const int my_qabs = (seq_len - 8) + my_qpos;
    const int kv_lo   = (sliding_window > 0) ? (my_qabs - sliding_window + 1) : 0;
    const int kv_hi_sw = (sliding_window > 0) ? (my_qabs + sliding_window) : seq_len;
    const int kv_hi   = (kv_hi_sw < seq_len) ? kv_hi_sw : seq_len;

    // Load this wave's [16, 128] BF16 Q tile directly into registers (`q_reg[0..7]`)
    // in gfx12 WMMA B-operand layout: lane (half, l16) holds query row l16,
    // head-dim slice [ks*16 + half*8 .. ks*16 + half*8 + 7].
    bf16x8 q_reg[8];
    {
        int gqa_h = my_qr & 3;
        int q_tok = seq * 8 + my_qpos;
        int q_hd  = kvh * 4 + gqa_h;
        const uint16_t* q_src = Q + (int64_t)q_tok * q_s_tok + (int64_t)q_hd * q_s_head + (half << 3);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            __builtin_memcpy(&q_reg[ks], q_src + (ks << 4), 16);
        }
    }

    // Fuse FP8 K dequantization scale into softmax_scale once outside the loop;
    // V scale is deferred to the epilogue since softmax is invariant to V scaling.
    const float qk_scale = softmax_scale * (*k_scale_ptr);
    const float v_scale  = *v_scale_ptr;
    const int32_t* bt_row = block_table + (int64_t)seq * bt_stride;
    const uint8_t* k_h_base = K_cache + (int64_t)kvh * k_s_head;
    const uint8_t* v_h_base = V_cache + (int64_t)kvh * v_s_head;

    // Running FP32 online-softmax state (max `m_cur`, normalizer `l_cur`) and
    // 8 D-tile output accumulators (`o_acc[0..7]` covering D = 8 x 16 = 128).
    float m_cur = -1e30f;
    float l_cur = 0.0f;

    f32x8 o_acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Cooperative K & V loader mapping: 64 threads = 16 KV rows x 4 chunks of
    // 32 FP8 bytes (2 x uint4 = 32B per thread -> 128 cols/row in 1 pass).
    const int ld_row = tid >> 2;         // 0..15
    const int ld_col = (tid & 3) << 5;   // 0, 32, 64, 96

    // Track current paged KV block cursor to avoid an integer division per tile.
    int kv_tok0 = t_start << 4;
    int cur_blk_idx = kv_tok0 / block_size;
    int cur_blk_off = kv_tok0 - cur_blk_idx * block_size;
    int cur_phys_blk = bt_row[cur_blk_idx];

    for (int tile = t_start; tile < t_end; ++tile) {
        const int kv_base = tile << 4;
        const int kv_pos_ld = kv_base + ld_row;
        const bool ld_valid = (kv_pos_ld < seq_len);

        // Advance paged block_table cursor for this 16-token KV tile.
        // Fast path handles tiles contained inside a single KV page; fallback
        // handles tiles straddling two pages (when block_size is not a multiple of 16).
        int my_blk, my_off;
        if (cur_blk_off + 16 <= block_size) {
            my_blk = cur_phys_blk;
            my_off = cur_blk_off + ld_row;
            cur_blk_off += 16;
            if (cur_blk_off == block_size) {
                cur_blk_off = 0;
                cur_blk_idx++;
                if (tile + 1 < t_end) cur_phys_blk = bt_row[cur_blk_idx];
            }
        } else {
            int off_try = cur_blk_off + ld_row;
            if (off_try < block_size) {
                my_blk = cur_phys_blk;
                my_off = off_try;
            } else {
                my_blk = bt_row[cur_blk_idx + 1];
                my_off = off_try - block_size;
            }
            cur_blk_off += 16 - block_size;
            cur_blk_idx++;
            cur_phys_blk = bt_row[cur_blk_idx];
        }

        // Cooperative coalesced 16B uint4 loads of K[16, 128] and V[16, 128] FP8,
        // dequantized in registers to BF16 and staged into LDS.
        if (ld_valid) {
            const uint8_t* kp = k_h_base + (int64_t)my_blk * k_s_blk + (int64_t)my_off * k_s_off + ld_col;
            const uint8_t* vp = v_h_base + (int64_t)my_blk * v_s_blk + (int64_t)my_off * v_s_off + ld_col;
            uint4 k01 = *reinterpret_cast<const uint4*>(kp + 0);
            uint4 k23 = *reinterpret_cast<const uint4*>(kp + 16);
            uint4 v01 = *reinterpret_cast<const uint4*>(vp + 0);
            uint4 v23 = *reinterpret_cast<const uint4*>(vp + 16);

            // Stage K in row-major [kv_row][d_col] layout for K @ Q^T WMMA.
            bf16x8 kf0 = fp8x8_to_bf16x8({k01.x, k01.y});
            bf16x8 kf1 = fp8x8_to_bf16x8({k01.z, k01.w});
            bf16x8 kf2 = fp8x8_to_bf16x8({k23.x, k23.y});
            bf16x8 kf3 = fp8x8_to_bf16x8({k23.z, k23.w});
            uint16_t* kdst = k_lds + ld_row * K_STRIDE + ld_col;
            __builtin_memcpy(kdst + 0,  &kf0, 16);
            __builtin_memcpy(kdst + 8,  &kf1, 16);
            __builtin_memcpy(kdst + 16, &kf2, 16);
            __builtin_memcpy(kdst + 24, &kf3, 16);

            // Stage V TRANSPOSED in v_lds_T[d_col][kv_row] so the P @ V WMMA
            // loop below can load 8 contiguous KV positions per d_col with a
            // single 16B ds_read_b128 (paying transpose cost once on write).
            uint16_t v_tmp[32];
            bf16x8 vf0 = fp8x8_to_bf16x8({v01.x, v01.y});
            bf16x8 vf1 = fp8x8_to_bf16x8({v01.z, v01.w});
            bf16x8 vf2 = fp8x8_to_bf16x8({v23.x, v23.y});
            bf16x8 vf3 = fp8x8_to_bf16x8({v23.z, v23.w});
            __builtin_memcpy(v_tmp + 0,  &vf0, 16);
            __builtin_memcpy(v_tmp + 8,  &vf1, 16);
            __builtin_memcpy(v_tmp + 16, &vf2, 16);
            __builtin_memcpy(v_tmp + 24, &vf3, 16);
            uint16_t* vtdst = v_lds_T + ld_col * VT_STRIDE + ld_row;
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                vtdst[c * VT_STRIDE] = v_tmp[c];
            }
        } else {
            // Zero-pad out-of-bounds tail KV rows so WMMA never reads NaN/garbage.
            uint4 z = {0u, 0u, 0u, 0u};
            uint4* kdst = reinterpret_cast<uint4*>(k_lds + ld_row * K_STRIDE + ld_col);
            kdst[0] = z; kdst[1] = z; kdst[2] = z; kdst[3] = z;
            uint16_t* vtdst = v_lds_T + ld_col * VT_STRIDE + ld_row;
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                vtdst[c * VT_STRIDE] = 0;
            }
        }
        lds_barrier();

        // Stage 1: S^T = K[16, 128] @ Q_wave[16, 128]^T via 8 BF16 16x16x16 WMMAs.
        // Putting K as A and Q as B is the key layout trick: in gfx12 WMMA output
        // layout, lane (half, l16) receives column `l16` (= query row `my_qr`)
        // and rows `half*8 + 0..7` (= 8 KV positions). Thus ALL 16 KV scores
        // for query row `my_qr` live in just TWO lanes: (half=0, l16) and (half=1, l16)!
        f32x8 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint16_t* k_rd = k_lds + l16 * K_STRIDE + (half << 3);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            bf16x8 k_frag;
            __builtin_memcpy(&k_frag, k_rd + (ks << 4), 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k_frag, q_reg[ks], s);
        }

        // Stage 2: Online softmax with exact per-query-row SWA mask.
        // Because all 16 KV scores for query row `my_qr` sit in lanes l16 and l16+16,
        // both tile-max and tile-sum reductions require only ONE __shfl_xor(..., 16, 32)!
        float tmax = -1e30f;
        const int kv_c_base = kv_base + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int kv_p = kv_c_base + i;
            if (kv_p >= kv_lo && kv_p < kv_hi) {
                s[i] *= qk_scale;
                tmax = fmaxf(tmax, s[i]);
            } else {
                s[i] = -1e30f;
            }
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        float m_new = fmaxf(m_cur, tmax);
        float alpha = __expf(m_cur - m_new);
        // Deposit per-query-row rescaling factor `alpha` into alpha_lds[0..31]
        // so Stage 3 can fetch the 8 query rows (half*8..half*8+7) matching
        // `o_acc`'s WMMA output row layout (no cross-lane transpose needed).
        if (half == 0) {
            alpha_lds[my_qr] = alpha;
        }

        float tsum = 0.0f;
        f32x8 p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int kv_p = kv_c_base + i;
            float e = (kv_p >= kv_lo && kv_p < kv_hi) ? __expf(s[i] - m_new) : 0.0f;
            p[i] = e;
            tsum += e;
        }
        tsum += __shfl_xor(tsum, 16, 32);
        l_cur = l_cur * alpha + tsum;
        m_cur = m_new;

        // Pack P[16_q, 16_kv] from S^T's lane layout (which is ALREADY the exact
        // WMMA A-operand layout for P: lane (half, l16) holds row l16 = query row
        // and K-cols half*8..half*8+7 = KV positions!) directly into bf16x8!
        bf16x8 p_frag = pack_f32x8_to_bf16x8(p);

        // Read the 8 rescaling alphas corresponding to this lane's 8 output rows in o_acc.
        float a_vec[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a_vec[i] = alpha_lds[wave * 16 + (half << 3) + i];
        }

        // Stage 3: O = alpha * O + P @ V across all 8 D-tiles (8 x 16 = 128).
        // Because V was stored transposed as v_lds_T[d_col][kv_row], each lane
        // reads its 8 KV elements for column (dt*16 + l16) via ONE 16B ds_read_b128.
        const uint16_t* vt_rd = v_lds_T + l16 * VT_STRIDE + (half << 3);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] *= a_vec[i];
            bf16x8 v_frag;
            __builtin_memcpy(&v_frag, vt_rd + dt * (16 * VT_STRIDE), 16);
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(p_frag, v_frag, o_acc[dt]);
        }
        lds_barrier();
    }

    // Epilogue: either normalize and write BF16 Out directly (SINGLE_SPLIT), or
    // write unnormalized FP32 partials (O_part scaled by v_scale, M_part, L_part)
    // for Pass 2 log-sum-exp reduction across splits.
    if constexpr (SINGLE_SPLIT) {
        if (half == 0) {
            alpha_lds[my_qr] = (l_cur > 0.0f) ? (v_scale / l_cur) : 0.0f;
        }
        float inv_l[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) inv_l[i] = alpha_lds[wave * 16 + (half << 3) + i];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int qr = wave * 16 + (half << 3) + i;
                int q_pos = qr >> 2;
                int gqa_h = qr & 3;
                int q_tok = seq * 8 + q_pos;
                int q_hd  = kvh * 4 + gqa_h;
                Out[(int64_t)q_tok * o_s_tok + (int64_t)q_hd * o_s_head + d_col] = f32_to_bf16_rn(o_acc[dt][i] * inv_l[i]);
            }
        }
    } else {
        if (half == 0) {
            mp_out[my_qr] = m_cur;
            lp_out[my_qr] = l_cur;
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int qr = wave * 16 + (half << 3) + i;
                op_out[qr * 128 + d_col] = o_acc[dt][i] * v_scale;
            }
        }
    }
}

// ============================================================================
// Pass 2: Vectorized Split-KV Log-Sum-Exp Reduction (1 wave = 1 query row)
// ============================================================================
// Block: 128 threads = 4 waves (4 query rows per block); each wave maps
// 32 lanes x float4 = 128 head dims for 100% coalesced 128-bit partial loads
// and 64-bit (4x BF16) output stores.
// Grid: (8, 8, gz) where gz = num_seqs (or 9 when num_seqs == 8; see host note).
__global__ __launch_bounds__(128, 8)
void dflash_attn_reduce_vec4_kernel(
    const float* __restrict__ O_part,
    const float* __restrict__ M_part,
    const float* __restrict__ L_part,
    uint16_t*    __restrict__ Out,
    int64_t o_s_tok, int64_t o_s_head,
    int num_splits,
    int num_seqs
) {
    const int wave = threadIdx.x >> 5;       // 0..3 (4 rows per block)
    const int lane = threadIdx.x & 31;       // 0..31 (4 floats per lane = 128 cols)
    const int r    = blockIdx.x * 4 + wave;  // 0..31 (query row = q_pos*4 + gqa_h)
    const int kvh  = blockIdx.y;             // 0..7
    const int seq  = blockIdx.z;             // 0..num_seqs-1
    if (seq >= num_seqs) return; // Guards the padded gz=9 slice when num_seqs==8

    const int64_t base_s = ((int64_t)seq * 8 + kvh) * num_splits;

    // Pass A: find global softmax maximum across all KV splits for row `r`.
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = M_part[(base_s + s) * 32 + r];
        if (ms > m_max) m_max = ms;
    }

    // Pass B: rescale each non-empty split's partial O and L by exp(m_s - m_max)
    // and accumulate across splits (note the 33-row padded stride in O_part).
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = L_part[(base_s + s) * 32 + r];
        if (ls > 0.0f) {
            float ms = M_part[(base_s + s) * 32 + r];
            float w = __expf(ms - m_max);
            l_sum += ls * w;
            float4 v = *reinterpret_cast<const float4*>(O_part + ((base_s + s) * 33 + r) * 128 + lane * 4);
            o0 += v.x * w; o1 += v.y * w; o2 += v.z * w; o3 += v.w * w;
        }
    }

    // Normalize by total softmax denominator `l_sum`, pack 4 BF16, and store.
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_rn(o0 * inv_l))
                | (static_cast<uint32_t>(f32_to_bf16_rn(o1 * inv_l)) << 16);
    uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_rn(o2 * inv_l))
                | (static_cast<uint32_t>(f32_to_bf16_rn(o3 * inv_l)) << 16);
    int q_pos = r >> 2;
    int gqa_h = r & 3;
    int q_tok = seq * 8 + q_pos;
    int q_hd  = kvh * 4 + gqa_h;
    *reinterpret_cast<uint2*>(Out + (int64_t)q_tok * o_s_tok + (int64_t)q_hd * o_s_head + lane * 4) = {p0, p1};
}

extern "C" {

// Host dispatcher launching Pass 1 (Split-KV attention) + Pass 2 (vec4 reduce).
int rdna4_dflash_attn_fp8(
    const void* Q,
    const void* K_cache,
    const void* V_cache,
    const void* block_table,
    const void* seq_lens,
    const void* k_scale,
    const void* v_scale,
    void* O_part,
    void* M_part,
    void* L_part,
    void* Out,
    int num_seqs,
    int bt_stride,
    int block_size,
    int num_splits,
    int sliding_window,
    int64_t q_s_tok, int64_t q_s_head,
    int64_t k_s_blk, int64_t k_s_off, int64_t k_s_head,
    int64_t v_s_blk, int64_t v_s_off, int64_t v_s_head,
    int64_t o_s_tok, int64_t o_s_head,
    float softmax_scale,
    hipStream_t stream
) {
    if (num_seqs <= 0 || num_splits <= 1 || block_size <= 0) return -1;
    // Pass 1: 8 KV heads x num_seqs x num_splits workgroups of 2 waves (64 threads).
    dim3 g1(8, num_seqs, num_splits);
    dflash_attn_2w_fp8_kernel<false><<<g1, 64, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(Q),
        reinterpret_cast<const uint8_t*>(K_cache),
        reinterpret_cast<const uint8_t*>(V_cache),
        reinterpret_cast<const int32_t*>(block_table),
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const float*>(k_scale),
        reinterpret_cast<const float*>(v_scale),
        reinterpret_cast<float*>(O_part),
        reinterpret_cast<float*>(M_part),
        reinterpret_cast<float*>(L_part),
        reinterpret_cast<uint16_t*>(Out),
        q_s_tok, q_s_head,
        k_s_blk, k_s_off, k_s_head,
        v_s_blk, v_s_off, v_s_head,
        o_s_tok, o_s_head,
        bt_stride, block_size, num_splits, sliding_window, softmax_scale
    );
    // Pass 2 workaround: an RDNA4 SPI (Shader Processor Input) dispatch quirk
    // causes a 3.6x slowdown on exact dim3(8, 8, 8) = 512 workgroups (due to
    // wave-distribution/bank aliasing across shader engines). Padding gz=9 when
    // num_seqs==8 (with the extra slice exiting immediately on `seq >= num_seqs`)
    // drops B=8 reduction time from 19.8 us down to 5.4 us.
    int gz = (num_seqs == 8) ? 9 : num_seqs;
    dim3 g2(8, 8, gz);
    dflash_attn_reduce_vec4_kernel<<<g2, 128, 0, stream>>>(
        reinterpret_cast<const float*>(O_part),
        reinterpret_cast<const float*>(M_part),
        reinterpret_cast<const float*>(L_part),
        reinterpret_cast<uint16_t*>(Out),
        o_s_tok, o_s_head, num_splits, num_seqs
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
