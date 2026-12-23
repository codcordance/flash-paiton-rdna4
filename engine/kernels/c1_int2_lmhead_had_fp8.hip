// =============================================================================
// c1_int2_lmhead_had_fp8.hip - Hadamard-128 INT2 LM Head + Exact BF16 Rerank
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Output projection (lm_head: hidden_size=5120 -> vocab=248,320) called twice
// per speculative decode step, once for the target model's verify_head
// (M = 8*B tokens) and once for the DFlash2 drafter's draft_head (M = 7*B).
// Reading the full BF16 lm_head.weight (2.54 GB) on every step would spend
// ~4 ms/call in HBM bandwidth alone. Stock Paiton works around this with a
// Triton 2-bit prescreen kernel in BF16 math (half the peak WMMA rate of
// FP8/INT4), emitting 31,040 candidates per row while losing recall on strong
// activation and weight channel outliers.
//
// Because H_128 is orthogonal, (X @ H_128) @ (W @ H_128)^T == X @ W^T.
// Rotating W once at load time before 2-bit packing (one shared 357.6 MB
// buffer for both heads, replacing Triton's copy for 0 MB net extra VRAM) and
// rotating X on the fly in VALU registers via a zero-LDS permlane FWHT-128
// spreads channel outliers evenly across 128 dimensions before quantization:
//
//   1. rdna4_int2_lmhead_had_fp8_topkc (M <= 32, kc=4):
//      Uses RDNA4 FP8 WMMA (2x BF16 peak) with L2-cached weight loads so the
//      paired verify_head and draft_head calls reuse hot cache lines.
//   2. rdna4_int2_lmhead_had_iu4_topkc (33 <= M <= 64, kc=8):
//      Switches to INT4 WMMA (v_wmma_i32_16x16x32_iu4, 8w x 2nt, BLOCK_N=256)
//      with non-temporal weight loads (keeping 64-row activations in L2), an
//      mt-outer/ni-inner loop that halves LDS reads, and a 4-interleaved-octet
//      Top-2 epilogue (6 warp shuffles instead of 48, saving ~205 us/call and
//      cutting downstream Top-K candidates to 7,760 per row).
//   3. rdna4_rerank_exact_bf16:
//      Recomputes exact v_dot2_f32_bf16 logits on unrotated lm_head.weight for
//      only the top R <= 128 tokens, preserving exact output quality.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector register types matching RDNA4 Wave32 WMMA operand & accumulator widths:
//   i32x2: 8 bytes (8 FP8 values or 16 INT4 values) per lane for WMMA A/B tiles.
//   i32x8 / f32x8: 8 outputs per lane (32 lanes x 8 = 256 outputs = 16x16 C tile).
typedef int   i32x2 __attribute__((ext_vector_type(2)));
typedef int   i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

// Workgroup-wide barrier synchronizing LDS (shared memory) reads/writes across waves.
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// =============================================================================
// 100% VALU Wave32 Lane-XOR Helpers on RDNA4 (gfx1201) - ZERO ds_bpermute!
//
// Standard __shfl_xor on AMD GPUs often lowers to `ds_bpermute_b32`, which
// routes through the LDS crossbar and stalls behind LDS loads/stores. On RDNA4
// (Wave32), every power-of-2 lane XOR (1, 2, 4, 8, 16) maps directly to native
// VALU cross-lane primitives:
//   - XOR 1, 2:  `v_mov_b32` with DPP quad_perm (swaps within each 4-lane quad)
//   - XOR 4, 8:  `v_permlane16_b32` (arbitrary permute inside each 16-lane half)
//   - XOR 16:    `v_permlanex16_b32` (swaps lane l with lane l^16 across halves)
// =============================================================================

// Swaps adjacent even/odd lanes (l <-> l^1) via DPP quad_perm [1,0,3,2] (0xB1).
__device__ __forceinline__ float valu_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
// Swaps lane pairs within each 4-lane quad (l <-> l^2) via DPP quad_perm [2,3,0,1] (0x4E).
__device__ __forceinline__ float valu_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
// Swaps 4-lane quads within each 16-lane half-wave (0..3 <-> 4..7, 8..11 <-> 12..15):
// low mask 0x32107654 maps lanes 0..7 -> [4,5,6,7,0,1,2,3]; high mask maps 8..15 -> [12..15,8..11].
__device__ __forceinline__ float valu_xor4(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
}
// Swaps the two 8-lane octets inside each 16-lane half-wave (0..7 <-> 8..15, 16..23 <-> 24..31).
__device__ __forceinline__ float valu_xor8(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
}
// Exchanges identical positions across the lower (0..15) and upper (16..31) half-waves (l <-> l^16).
__device__ __forceinline__ float valu_xor16(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false));
}

// Full 32-lane butterfly all-reduce sum in 5 VALU instructions (0 LDS traffic).
__device__ __forceinline__ float wave32_sum_valu(float v) {
    v += valu_xor1(v);
    v += valu_xor2(v);
    v += valu_xor4(v);
    v += valu_xor8(v);
    v += valu_xor16(v);
    return v;
}

// Full 32-lane butterfly all-reduce max in 5 VALU instructions (0 LDS traffic).
__device__ __forceinline__ float wave32_max_valu(float v) {
    v = fmaxf(v, valu_xor1(v));
    v = fmaxf(v, valu_xor2(v));
    v = fmaxf(v, valu_xor4(v));
    v = fmaxf(v, valu_xor8(v));
    v = fmaxf(v, valu_xor16(v));
    return v;
}

// 128-point Sylvester Fast Walsh-Hadamard Transform (FWHT) across a Wave32,
// where each of the 32 lanes holds 4 contiguous elements (v0..v3) in VGPRs.
// 100% VALU, 0 LDS! Multiplying by the orthogonal H_128 matrix spreads single-
// channel activation outliers evenly across all 128 dimensions before low-bit
// quantization, dramatically improving 2-bit prescreen recall.
__device__ __forceinline__ void fwht128_wave32_valu(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stages 1 & 2 (strides 1 and 2): 4-point Hadamard transform purely in VGPRs.
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;

    // Stages 3..7 (strides 4, 8, 16, 32, 64 across the 128-vector = lane XOR 1..16):
    // In each paired lane (l_low, l_high = l_low ^ s):
    //   - l_low  has sign +1 -> computes partner + self = high + low = low + high.
    //   - l_high has sign -1 -> computes partner - self = low  - high.
    float s1 = (lane & 1) ? -1.0f : 1.0f;
    v0 = valu_xor1(v0) + s1 * v0; v1 = valu_xor1(v1) + s1 * v1;
    v2 = valu_xor1(v2) + s1 * v2; v3 = valu_xor1(v3) + s1 * v3;

    float s2 = (lane & 2) ? -1.0f : 1.0f;
    v0 = valu_xor2(v0) + s2 * v0; v1 = valu_xor2(v1) + s2 * v1;
    v2 = valu_xor2(v2) + s2 * v2; v3 = valu_xor2(v3) + s2 * v3;

    float s4 = (lane & 4) ? -1.0f : 1.0f;
    v0 = valu_xor4(v0) + s4 * v0; v1 = valu_xor4(v1) + s4 * v1;
    v2 = valu_xor4(v2) + s4 * v2; v3 = valu_xor4(v3) + s4 * v3;

    float s8 = (lane & 8) ? -1.0f : 1.0f;
    v0 = valu_xor8(v0) + s8 * v0; v1 = valu_xor8(v1) + s8 * v1;
    v2 = valu_xor8(v2) + s8 * v2; v3 = valu_xor8(v3) + s8 * v3;

    float s16 = (lane & 16) ? -1.0f : 1.0f;
    v0 = valu_xor16(v0) + s16 * v0; v1 = valu_xor16(v1) + s16 * v1;
    v2 = valu_xor16(v2) + s16 * v2; v3 = valu_xor16(v3) + s16 * v3;
}

// =============================================================================
// Activation Preprocessing Kernel (FP8 Path): FWHT-128 + Per-Group FP8 Quant + Sum
//   Grid: (ng = K/128, M) - e.g. (40, M) for K = 5120; 1 Wave32 per 128-group
//   Block: (32,)          - 16 waves/SIMD occupancy target
//
// Produces three small L2-resident scratch buffers consumed by the GEMM kernel:
//   X_fp8[M, K]: rotated activations quantized to OCP FP8 E4M3FN ([-448, +448]).
//   As[M, ng]:   per-group FP8 dequantization scale = amax / 448.0.
//   XS[M, ng]:   exact FP32 sum of the 128 rotated activations in group g.
//                Needed because 2-bit asymmetric weights store W_rot ~= sc*q + lo
//                (q in {0..3}), so dot(x_rot, W_rot) = sc*As*dot(q_x, q) + lo*XS.
// =============================================================================
__global__ __launch_bounds__(32, 16)
void lmhead_had128_fp8_sum_kernel(
    const uint16_t* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    float* __restrict__ As,
    float* __restrict__ XS,
    int M,
    int K
) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    int lane = threadIdx.x;
    int ng = K >> 7;
    int64_t base = (int64_t)m * K + (g << 7);

    // Coalesced 8-byte (uint2 = 4 BF16s) load per lane -> 32 lanes cover 128 elements.
    // Pre-multiply by 1/sqrt(128) so H_128 is orthonormal (H * H^T = I).
    const uint2* x_ptr = reinterpret_cast<const uint2*>(X + base);
    uint2 p = x_ptr[lane];
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    float v0 = __uint_as_float((p.x & 0xFFFFu) << 16) * INV_SQRT128;
    float v1 = __uint_as_float(p.x & 0xFFFF0000u)     * INV_SQRT128;
    float v2 = __uint_as_float((p.y & 0xFFFFu) << 16) * INV_SQRT128;
    float v3 = __uint_as_float(p.y & 0xFFFF0000u)     * INV_SQRT128;

    // Rotate 128 activation channels in registers via zero-LDS FWHT-128.
    fwht128_wave32_valu(v0, v1, v2, v3, lane);

    // Reduce group max-abs (for FP8 scale) and exact group sum (for zero-point term).
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float sum = (v0 + v1) + (v2 + v3);
    amax = wave32_max_valu(amax);
    sum  = wave32_sum_valu(sum);

    // Clamp scale floor at 1e-8 to avoid divide-by-zero on all-zero groups;
    // 448.0 is the maximum finite magnitude of OCP FP8 E4M3FN.
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-8f);
    float inv_sc = 1.0f / sc;

    float q0 = fminf(fmaxf(v0 * inv_sc, -448.0f), 448.0f);
    float q1 = fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f);
    float q2 = fminf(fmaxf(v2 * inv_sc, -448.0f), 448.0f);
    float q3 = fminf(fmaxf(v3 * inv_sc, -448.0f), 448.0f);

    // Pack 4 floats into 4 OCP FP8 bytes via two RDNA4 v_cvt_pk_fp8_f32 instructions
    // (word_sel=false writes bytes 0..1, word_sel=true writes bytes 2..3).
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(q2, q3, pk, true);
    reinterpret_cast<uint32_t*>(X_fp8 + base)[lane] = pk;

    if (lane == 0) {
        int idx = m * ng + g;
        As[idx] = sc;
        XS[idx] = sum;
    }
}

// Unpacks 16 unsigned 2-bit weights packed inside `w` (4 weights per byte at
// bit shifts 0, 2, 4, 6) into 16 OCP FP8 E4M3FN bytes across (b0, b1).
// Uses RDNA4 `v_perm_b32` as a 4-way parallel byte-LUT lookup against LUT2 =
// {0x00=0.0, 0x38=1.0, 0x40=2.0, 0x44=3.0}: 4 instructions unpack 16 weights!
__device__ __forceinline__ void unpack_16x_u2_to_fp8(uint32_t w, i32x2& b0, i32x2& b1) {
    constexpr uint32_t LUT2 = 0x44403800u; // {0.0, 1.0, 2.0, 3.0} in OCP FP8 E4M3FN
    b0[0] = static_cast<int>(__builtin_amdgcn_perm(0u, LUT2, w & 0x03030303u));
    b0[1] = static_cast<int>(__builtin_amdgcn_perm(0u, LUT2, (w >> 2) & 0x03030303u));
    b1[0] = static_cast<int>(__builtin_amdgcn_perm(0u, LUT2, (w >> 4) & 0x03030303u));
    b1[1] = static_cast<int>(__builtin_amdgcn_perm(0u, LUT2, (w >> 6) & 0x03030303u));
}

// Non-temporal 16-byte (uint4) weight load bypassing L1/L2 cache allocation so
// streaming the 357.6 MB 2-bit LM-head weight table does not evict the small
// activation (X_fp8 / X_i4) and scale (As / XS) tensors from L2 cache.
__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    uint4 v;
    v.x = __builtin_nontemporal_load(p + 0);
    v.y = __builtin_nontemporal_load(p + 1);
    v.z = __builtin_nontemporal_load(p + 2);
    v.w = __builtin_nontemporal_load(p + 3);
    return v;
}

// =============================================================================
// Kernel 1 (M <= 16): Hadamard-128 INT2 x FP8 WMMA Prescreen + Block Top-KC
//   Grid: (nblk = ceil(N / BLOCK_N),)  - e.g. 1,940 blocks for N=248,320, BLOCK_N=128
//   Block: (WAVES * 32,)               - WAVES=8 Wave32s (256 threads), 16 N-cols/wave
//   Output: BM[M, nblk * KC], BI[M, nblk * KC] (e.g. 1,940 * 4 = 7,760 cands/row)
//
// Each wave owns one 16-column N-tile (`n_tile`). Across K = 5120 (ng = 40
// groups of 128), workgroup threads cooperatively stage X_fp8 into double-
// buffered LDS while each wave streams its 2-bit weights (Wq) and packed BF16
// (scale, zero-point) pairs (SZ), unpacks to FP8 on the fly via v_perm_b32,
// and executes RDNA4 FP8 WMMA (16x16x16, 2x peak BF16 throughput).
// =============================================================================
template <int M_TILES, int WAVES, int KC>
__global__ __launch_bounds__(WAVES * 32, 2)
void int2_lmhead_had_fp8_topkc_kernel(
    const uint4* __restrict__ Wq,
    const uint32_t* __restrict__ SZ,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ As,
    const float* __restrict__ XS,
    float* __restrict__ BM,
    int32_t* __restrict__ BI,
    int M,
    int N,
    int K,
    int nblk
) {
    constexpr int BLOCK_N = WAVES * 16;
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B pad -> 16B-aligned ds_load_b128 + 0 bank conflicts
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    constexpr int SCORE_STRIDE = BLOCK_N + 4; // +16B pad avoids LDS bank conflicts on score reads

    // Union aliases double-buffered FP8 activations (used during K-loop) with
    // the 16-row score tile (used during epilogue Top-KC), cutting LDS in half.
    __shared__ union {
        uint8_t x_lds[2 * BUF_BYTES];
        float scores[16 * SCORE_STRIDE];
    } smem;
    __shared__ float as_lds[2][M_PAD];
    __shared__ float xs_lds[2][M_PAD];
    __shared__ float top_v[WAVES][KC];
    __shared__ int32_t top_i[WAVES][KC];

    // Wave32 lane decomposition for RDNA4 16x16x16 WMMA:
    //   l16  = lane & 15 (0..15): N-column owned by this lane (and A-row on load)
    //   half = lane >> 4 (0 or 1): selects K-half [0..15] vs [16..31] per 32-K pair
    //                              and output M-rows [0..7] vs [8..15] in f32x8 acc.
    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;

    int ng = K >> 7;
    int n_tile = blockIdx.x * WAVES + wave_id;
    bool valid_n = (n_tile * 16 < N);
    // Clamp out-of-bounds tail tiles to tile 0 so loads stay valid (masked in epilogue).
    int n_tile_safe = valid_n ? n_tile : 0;

    // FP32 output accumulators in VGPRs: 8 M-rows per lane x M_TILES.
    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Cooperative X_fp8 -> LDS load geometry: 8 threads load one 128B row
    // (8 x 16B uint4), so WAVES * 32 threads load WAVES * 4 rows per pass.
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Software-pipelined prologue: populate buffer 0 of LDS with group g=0
    // activations/scales and fetch group g=0 packed weights (Wq) & scale/zero (SZ).
    // Each (n_tile, g) group in Wq is 16 cols x 128 K x 2 bits = 512 B = 32 uint4s
    // (exactly 1 uint4 = 64 2-bit weights per Wave32 lane!).
    uint4 w_cur;
    uint32_t sz_cur;
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < M) v = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + x_col16);
                *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if (tid < M_PAD) {
            as_lds[0][tid] = (tid < M) ? As[tid * ng] : 0.0f;
            xs_lds[0][tid] = (tid < M) ? XS[tid * ng] : 0.0f;
        }
        int64_t wg_idx = (int64_t)n_tile_safe * ng;
        w_cur = nt_load_u4(Wq + wg_idx * 32 + lane);
        sz_cur = SZ[wg_idx * 16 + l16];
    }
    lds_barrier();

    // -------------------------------------------------------------------------
    // Main K-Group Loop (g = 0..ng-1, 128 hidden dims per group, ng = 40 for K=5120):
    // Double-buffered pipeline overlaps global memory prefetches for group (g+1)
    // into VGPRs with WMMA execution on group g from LDS.
    // -------------------------------------------------------------------------
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);

        uint4 xn0 = {0u, 0u, 0u, 0u}, xn1 = {0u, 0u, 0u, 0u}, xn2 = {0u, 0u, 0u, 0u}, xn3 = {0u, 0u, 0u, 0u};
        float as_nxt_reg = 0.0f;
        float xs_nxt_reg = 0.0f;
        uint4 w_nxt;
        uint32_t sz_nxt = 0;

        // Issue asynchronous global loads for group (g+1) into VGPRs so HBM/L2
        // latency hides behind the 8*M_TILES WMMA instructions below.
        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile_safe * ng + gn;
            w_nxt = nt_load_u4(Wq + wg_idx_n * 32 + lane);
            sz_nxt = SZ[wg_idx_n * 16 + l16];
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M) xn0 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + k_group_n + x_col16); }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M) xn1 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + k_group_n + x_col16); }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M) xn2 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + k_group_n + x_col16); }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M) xn3 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + k_group_n + x_col16); }
            if (tid < M_PAD) {
                as_nxt_reg = (tid < M) ? As[tid * ng + gn] : 0.0f;
                xs_nxt_reg = (tid < M) ? XS[tid * ng + gn] : 0.0f;
            }
        }

        // Unpack per-(column, group) BF16 weight scale (low 16b) and zero-point (high 16b).
        const uint8_t* x_cur_ptr = smem.x_lds + cur_buf * BUF_BYTES;
        float sc_f = __uint_as_float((sz_cur & 0xFFFFu) << 16);
        float lo_f = __uint_as_float(sz_cur & 0xFFFF0000u);

        // mt-outer with single f32x8 g_acc -> higher occupancy (9 waves/SIMD @ M=64!) + 0 spills!
        // Each pair processes 32 K-elements (2 WMMAs of K=16, split across half=0/1);
        // 4 pairs cover the full 128-element Hadamard group before applying group scale + zero-point.
        uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* row_ptr = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_16x_u2_to_fp8(ww[pair], b0, b1);
                // 16-byte ds_load_b128 fetches 16 FP8 activations = 2 WMMA A operands (a0, a1).
                uint4 a01 = *reinterpret_cast<const uint4*>(row_ptr + pair * 32);
                i32x2 a0 = {static_cast<int>(a01.x), static_cast<int>(a01.y)};
                i32x2 a1 = {static_cast<int>(a01.z), static_cast<int>(a01.w)};
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, g_acc);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, g_acc);
            }
            // Dequantize group dot product and add asymmetric zero-point correction:
            //   acc[mr, n] += g_acc * (sc_w * As[mr, g]) + lo_w * XS[mr, g].
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                acc[mt][i] += g_acc[i] * (sc_f * as_lds[cur_buf][mr]) + lo_f * xs_lds[cur_buf][mr];
            }
        }

        // Commit prefetched (g+1) activations from VGPRs into the alternate LDS buffer.
        if (has_nxt) {
            uint8_t* x_nxt_ptr = smem.x_lds + nxt_buf * BUF_BYTES;
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn0; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn1; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn2; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn3; }
            if (tid < M_PAD) {
                as_lds[nxt_buf][tid] = as_nxt_reg;
                xs_lds[nxt_buf][tid] = xs_nxt_reg;
            }
            w_cur = w_nxt;
            sz_cur = sz_nxt;
            cur_buf = nxt_buf;
            lds_barrier();
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue: Stage 16-Row Score Tiles in LDS & Emit Block Top-KC Candidates
    // Each M-tile (16 rows x BLOCK_N vocab columns) is scattered from WMMA VGPRs
    // into smem.scores, then waves divide the 16 rows (each wave handles a full
    // row across all BLOCK_N columns via 32 lanes x COLS_PER_LANE values).
    // -------------------------------------------------------------------------
    int col_local = wave_id * 16 + l16;
    int col_global = blockIdx.x * BLOCK_N + col_local;
    bool col_ok = (col_global < N);
    int out_blk_base = blockIdx.x * KC;
    int out_row_stride = nblk * KC;
    constexpr int COLS_PER_LANE = BLOCK_N / 32;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        // Transpose WMMA fragment layout (lane owns 1 col, 8 rows) into row-major LDS.
        lds_barrier();
        int r0_base = half << 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.scores[(r0_base + i) * SCORE_STRIDE + col_local] = col_ok ? acc[mt][i] : -1e30f;
        }
        lds_barrier();

        // Each wave reduces its assigned rows across all BLOCK_N columns.
        int m_tile_base = mt * 16;
        for (int r = wave_id; r < 16; r += WAVES) {
            int mr = m_tile_base + r;
            if (mr >= M) continue;
            const float* srow = smem.scores + r * SCORE_STRIDE;
            float vals[COLS_PER_LANE];
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                vals[c] = srow[lane + c * 32];
            }
            if constexpr (KC == 8) {
                // Fast 4-interleaved-octet Top-2 (6 shuffles vs 48 for exact Top-8!):
                // Partition the 32 lanes into 4 interleaved octets q = (lane & 3).
                // Each octet spans 8 lanes {q, q+4, ..., q+28} x COLS_PER_LANE cols,
                // so XOR-reducing at off = 16, 8, 4 (3 shuffles) finds each octet's
                // winner independently. Because 4 consecutive token IDs map to 4
                // distinct octets, up to 8 consecutive top tokens all survive!
                float bv1 = vals[0];
                int bc1 = lane;
                #pragma unroll
                for (int c = 1; c < COLS_PER_LANE; ++c) {
                    if (vals[c] > bv1) { bv1 = vals[c]; bc1 = lane + c * 32; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv1, off, 32);
                    int oc = __shfl_xor(bc1, off, 32);
                    if (ov > bv1 || (ov == bv1 && oc < bc1)) { bv1 = ov; bc1 = oc; }
                }
                // Mask winner 1 in its owning lane, then run 3 more shuffles for runner-up.
                float bv2 = -1e30f;
                int bc2 = lane;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    int col = lane + c * 32;
                    float v = (col == bc1) ? -1e30f : vals[c];
                    if (v > bv2) { bv2 = v; bc2 = col; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv2, off, 32);
                    int oc = __shfl_xor(bc2, off, 32);
                    if (ov > bv2 || (ov == bv2 && oc < bc2)) { bv2 = ov; bc2 = oc; }
                }
                // Lanes 0..3 hold the 4 octets' (winner, runner-up) pairs -> write 8 candidates.
                if (lane < 4) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = bv1;
                    BI[out_idx] = blockIdx.x * BLOCK_N + bc1;
                    BM[out_idx + 4] = bv2;
                    BI[out_idx + 4] = blockIdx.x * BLOCK_N + bc2;
                }
            } else if constexpr (KC == 4) {
                // Fast 4-interleaved-octet Top-1 (3 shuffles vs 20 for exact Top-4!):
                // Each octet q = (lane & 3) emits its local maximum (4 candidates/block).
                float bv1 = vals[0];
                int bc1 = lane;
                #pragma unroll
                for (int c = 1; c < COLS_PER_LANE; ++c) {
                    if (vals[c] > bv1) { bv1 = vals[c]; bc1 = lane + c * 32; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv1, off, 32);
                    int oc = __shfl_xor(bc1, off, 32);
                    if (ov > bv1 || (ov == bv1 && oc < bc1)) { bv1 = ov; bc1 = oc; }
                }
                if (lane < 4) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = bv1;
                    BI[out_idx] = blockIdx.x * BLOCK_N + bc1;
                }
            } else {
                // Generic exact Top-KC fallback: KC sequential 5-step Wave32 max
                // reductions, masking out each winning column before the next pass.
                #pragma unroll
                for (int k = 0; k < KC; ++k) {
                    float bv = vals[0];
                    int bc = lane;
                    #pragma unroll
                    for (int c = 1; c < COLS_PER_LANE; ++c) {
                        if (vals[c] > bv) {
                            bv = vals[c];
                            bc = lane + c * 32;
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        float ov = __shfl_xor(bv, off, 32);
                        int oc = __shfl_xor(bc, off, 32);
                        if (ov > bv || (ov == bv && oc < bc)) {
                            bv = ov;
                            bc = oc;
                        }
                    }
                    int win_c = __shfl(bc, 0, 32);
                    if (lane == 0) {
                        top_v[wave_id][k] = bv;
                        top_i[wave_id][k] = blockIdx.x * BLOCK_N + win_c;
                    }
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        if (lane + c * 32 == win_c) vals[c] = -1e30f;
                    }
                }
                if (lane < KC) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = top_v[wave_id][lane];
                    BI[out_idx] = top_i[wave_id][lane];
                }
            }
        }
    }
}

// =============================================================================
// Kernel 1B (17 <= M <= 32): 4-Wave x 2-N-Tile (BLOCK_N=128) FP8 Prescreen
//   Grid: (nblk = ceil(N / 128),)  - 1,940 blocks for N=248,320
//   Block: (128,)                  - 4 Wave32s, each owning NT=2 N-tiles (32 cols)
//
// Compared to the 8-wave x 1-N-tile kernel above, giving each wave NT=2 weight
// tiles and looping mt-outer / nt-inner lets every 16-byte X_fp8 LDS load
// (ds_load_b128) feed BOTH N-tiles, halving LDS read traffic! Also vectorizes
// As/XS reads with float4 and supports optional single-buffer LDS + weight
// prefetch (SINGLE_BUF, PREF_W) for 0 VGPR spills and 8-9 waves/SIMD:
//   M=32: 657 -> 640 us | M=48: 1004 -> 840 us (-164 us) | M=56: 1336 -> 1127 us (-209 us) | M=64: 1388 -> 1159 us (-230 us)
// =============================================================================
template <int M_TILES, int WAVES, int NT, int KC, bool SINGLE_BUF, bool PREF_W>
__global__ __launch_bounds__(WAVES * 32, 4)
void int2_lmhead_had_fp8_nt2_topkc_kernel(
    const uint4* __restrict__ Wq,
    const uint32_t* __restrict__ SZ,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ As,
    const float* __restrict__ XS,
    float* __restrict__ BM,
    int32_t* __restrict__ BI,
    int M,
    int N,
    int K,
    int nblk
) {
    constexpr int BLOCK_N = WAVES * NT * 16;
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B FP8 row + 16B bank-conflict padding
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    constexpr int NBUFS = SINGLE_BUF ? 1 : 2;
    constexpr int SCORE_STRIDE = BLOCK_N + 4;

    __shared__ union {
        uint8_t x_lds[NBUFS * BUF_BYTES];
        float scores[16 * SCORE_STRIDE];
    } smem;
    __shared__ float as_lds[NBUFS][M_PAD];
    __shared__ float xs_lds[NBUFS][M_PAD];
    __shared__ float top_v[WAVES][KC];
    __shared__ int32_t top_i[WAVES][KC];

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;

    int ng = K >> 7;
    // First of NT contiguous 16-column N-tiles owned by this wave.
    int n_tile0 = blockIdx.x * (WAVES * NT) + wave_id * NT;

    // Accumulators indexed [nt][mt]: NT=2 tiles x M_TILES x 8 rows per lane.
    f32x8 acc[NT][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[nt][mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: double-buffered mode stages group g=0 X_fp8/As/XS into LDS and
    // fetches g=0 weights; single-buffered mode with PREF_W prefetches only
    // weights here and stages X_fp8 at the top of each K-group iteration.
    uint4 w_cur[NT];
    uint32_t sz_cur[NT];
    if constexpr (!SINGLE_BUF) {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < M) v = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + x_col16);
                *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if (tid < M_PAD) {
            as_lds[0][tid] = (tid < M) ? As[tid * ng] : 0.0f;
            xs_lds[0][tid] = (tid < M) ? XS[tid * ng] : 0.0f;
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int t = n_tile0 + nt;
            int ts = (t * 16 < N) ? t : 0;
            int64_t wg_idx = (int64_t)ts * ng;
            w_cur[nt] = nt_load_u4(Wq + wg_idx * 32 + lane);
            sz_cur[nt] = SZ[wg_idx * 16 + l16];
        }
        lds_barrier();
    } else if constexpr (PREF_W) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int t = n_tile0 + nt;
            int ts = (t * 16 < N) ? t : 0;
            int64_t wg_idx = (int64_t)ts * ng;
            w_cur[nt] = nt_load_u4(Wq + wg_idx * 32 + lane);
            sz_cur[nt] = SZ[wg_idx * 16 + l16];
        }
    }

    // -------------------------------------------------------------------------
    // Main K-Group Loop (g = 0..ng-1)
    // -------------------------------------------------------------------------
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        bool has_nxt = (g + 1 < ng);
        uint4 xn0 = {0u, 0u, 0u, 0u}, xn1 = {0u, 0u, 0u, 0u}, xn2 = {0u, 0u, 0u, 0u}, xn3 = {0u, 0u, 0u, 0u};
        float as_nxt_reg = 0.0f, xs_nxt_reg = 0.0f;
        uint4 w_nxt[NT];
        uint32_t sz_nxt[NT];

        // Load/prefetch stage: either fill single LDS buffer for group g (and
        // optionally prefetch g+1 weights), or prefetch all g+1 inputs in
        // double-buffered mode while current buffer is read by WMMA.
        if constexpr (SINGLE_BUF) {
            // Single-buffer path: reuse one x_lds slot to cut LDS footprint in half
            // (enabling higher wave occupancy at M_TILES=3,4).
            int kg = g << 7;
            if constexpr (!PREF_W) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int t = n_tile0 + nt;
                    int ts = (t * 16 < N) ? t : 0;
                    int64_t wg_idx = (int64_t)ts * ng + g;
                    w_cur[nt] = nt_load_u4(Wq + wg_idx * 32 + lane);
                    sz_cur[nt] = SZ[wg_idx * 16 + l16];
                }
            }
            // Cooperatively fill the single LDS activation + scale buffer for group g.
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) {
                    uint4 v = {0u, 0u, 0u, 0u};
                    if (mr < M) v = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + kg + x_col16);
                    *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = v;
                }
            }
            if (tid < M_PAD) {
                as_lds[0][tid] = (tid < M) ? As[tid * ng + g] : 0.0f;
                xs_lds[0][tid] = (tid < M) ? XS[tid * ng + g] : 0.0f;
            }
            lds_barrier();
            // Optionally prefetch group (g+1) weights into VGPRs before WMMA on group g.
            if constexpr (PREF_W) {
                if (has_nxt) {
                    int gn = g + 1;
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        int t = n_tile0 + nt;
                        int ts = (t * 16 < N) ? t : 0;
                        int64_t wg_idx_n = (int64_t)ts * ng + gn;
                        w_nxt[nt] = nt_load_u4(Wq + wg_idx_n * 32 + lane);
                        sz_nxt[nt] = SZ[wg_idx_n * 16 + l16];
                    }
                }
            }
        } else if (has_nxt) {
            // Double-buffer path: prefetch group (g+1) weights (non-temporal) and
            // activations into VGPRs while group g executes from LDS buffer `cur_buf`.
            int gn = g + 1;
            int kgn = gn << 7;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int t = n_tile0 + nt;
                int ts = (t * 16 < N) ? t : 0;
                int64_t wg_idx_n = (int64_t)ts * ng + gn;
                w_nxt[nt] = nt_load_u4(Wq + wg_idx_n * 32 + lane);
                sz_nxt[nt] = SZ[wg_idx_n * 16 + l16];
            }
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M) xn0 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + kgn + x_col16); }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M) xn1 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + kgn + x_col16); }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M) xn2 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + kgn + x_col16); }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M) xn3 = *reinterpret_cast<const uint4*>(X_fp8 + (int64_t)mr * K + kgn + x_col16); }
            if (tid < M_PAD) {
                as_nxt_reg = (tid < M) ? As[tid * ng + gn] : 0.0f;
                xs_nxt_reg = (tid < M) ? XS[tid * ng + gn] : 0.0f;
            }
        }

        // Unpack per-tile BF16 weight scale (sc_f) and zero-point (lo_f).
        const uint8_t* x_cur_ptr = smem.x_lds + cur_buf * BUF_BYTES;
        float sc_f[NT], lo_f[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            sc_f[nt] = __uint_as_float((sz_cur[nt] & 0xFFFFu) << 16);
            lo_f[nt] = __uint_as_float(sz_cur[nt] & 0xFFFF0000u);
        }

        // Compute stage (mt-outer / nt-inner): load each 16B FP8 activation chunk
        // (rp + 0/32/64/96) from LDS ONCE and immediately reuse it across all NT=2
        // weight tiles, cutting LDS read traffic in half vs NT=1.
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 ga[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) ga[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            // K = [0..31] (pair 0)
            uint4 a01 = *reinterpret_cast<const uint4*>(rp + 0);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                i32x2 b0, b1;
                unpack_16x_u2_to_fp8(w_cur[nt].x, b0, b1);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.x), static_cast<int>(a01.y)}, b0, ga[nt]);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.z), static_cast<int>(a01.w)}, b1, ga[nt]);
            }
            // K = [32..63] (pair 1)
            a01 = *reinterpret_cast<const uint4*>(rp + 32);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                i32x2 b0, b1;
                unpack_16x_u2_to_fp8(w_cur[nt].y, b0, b1);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.x), static_cast<int>(a01.y)}, b0, ga[nt]);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.z), static_cast<int>(a01.w)}, b1, ga[nt]);
            }
            // K = [64..95] (pair 2)
            a01 = *reinterpret_cast<const uint4*>(rp + 64);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                i32x2 b0, b1;
                unpack_16x_u2_to_fp8(w_cur[nt].z, b0, b1);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.x), static_cast<int>(a01.y)}, b0, ga[nt]);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.z), static_cast<int>(a01.w)}, b1, ga[nt]);
            }
            // K = [96..127] (pair 3)
            a01 = *reinterpret_cast<const uint4*>(rp + 96);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                i32x2 b0, b1;
                unpack_16x_u2_to_fp8(w_cur[nt].w, b0, b1);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.x), static_cast<int>(a01.y)}, b0, ga[nt]);
                ga[nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a01.z), static_cast<int>(a01.w)}, b1, ga[nt]);
            }

            // Vectorized float4 loads of group activation scales (As) and sums (XS),
            // shared across all NT tiles to dequantize ga[nt] into acc[nt][mt].
            int mb = mt * 16 + (half << 3);
            float4 as0 = *reinterpret_cast<const float4*>(as_lds[cur_buf] + mb + 0);
            float4 as1 = *reinterpret_cast<const float4*>(as_lds[cur_buf] + mb + 4);
            float4 xs0 = *reinterpret_cast<const float4*>(xs_lds[cur_buf] + mb + 0);
            float4 xs1 = *reinterpret_cast<const float4*>(xs_lds[cur_buf] + mb + 4);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float sc = sc_f[nt], lo = lo_f[nt];
                acc[nt][mt][0] += ga[nt][0] * (sc * as0.x) + lo * xs0.x;
                acc[nt][mt][1] += ga[nt][1] * (sc * as0.y) + lo * xs0.y;
                acc[nt][mt][2] += ga[nt][2] * (sc * as0.z) + lo * xs0.z;
                acc[nt][mt][3] += ga[nt][3] * (sc * as0.w) + lo * xs0.w;
                acc[nt][mt][4] += ga[nt][4] * (sc * as1.x) + lo * xs1.x;
                acc[nt][mt][5] += ga[nt][5] * (sc * as1.y) + lo * xs1.y;
                acc[nt][mt][6] += ga[nt][6] * (sc * as1.z) + lo * xs1.z;
                acc[nt][mt][7] += ga[nt][7] * (sc * as1.w) + lo * xs1.w;
            }
            if constexpr (SINGLE_BUF) {
                // Prevent LLVM scheduler from overlapping M-tile VGPR live ranges
                // and spilling registers in single-buffer mode.
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        // Advance pipeline to group (g+1).
        if constexpr (SINGLE_BUF) {
            if constexpr (PREF_W) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    w_cur[nt] = w_nxt[nt];
                    sz_cur[nt] = sz_nxt[nt];
                }
            }
            lds_barrier();
        } else if (has_nxt) {
            int nxt_buf = cur_buf ^ 1;
            uint8_t* x_nxt_ptr = smem.x_lds + nxt_buf * BUF_BYTES;
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn0; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn1; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn2; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn3; }
            if (tid < M_PAD) {
                as_lds[nxt_buf][tid] = as_nxt_reg;
                xs_lds[nxt_buf][tid] = xs_nxt_reg;
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w_cur[nt] = w_nxt[nt];
                sz_cur[nt] = sz_nxt[nt];
            }
            cur_buf = nxt_buf;
            lds_barrier();
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue: Scatter NT*16 Columns/Wave to LDS & Run Interleaved-Octet Top-KC
    // -------------------------------------------------------------------------
    int out_blk_base = blockIdx.x * KC;
    int out_row_stride = nblk * KC;
    constexpr int COLS_PER_LANE = BLOCK_N / 32;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        lds_barrier();
        int r0_base = half << 3;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col_local = (wave_id * NT + nt) * 16 + l16;
            int col_global = blockIdx.x * BLOCK_N + col_local;
            bool col_ok = (col_global < N);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.scores[(r0_base + i) * SCORE_STRIDE + col_local] = col_ok ? acc[nt][mt][i] : -1e30f;
            }
        }
        lds_barrier();

        int m_tile_base = mt * 16;
        for (int r = wave_id; r < 16; r += WAVES) {
            int mr = m_tile_base + r;
            if (mr >= M) continue;
            const float* srow = smem.scores + r * SCORE_STRIDE;
            float vals[COLS_PER_LANE];
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                vals[c] = srow[lane + c * 32];
            }
            if constexpr (KC == 8) {
                // Fast 4-interleaved-octet Top-2 (6 shuffles vs 48!):
                // Octet q = (lane & 3) spans 8 lanes {q, q+4, ..., q+28} x COLS_PER_LANE cols.
                // 4 consecutive token IDs map to 4 distinct octets -> 8 consecutive top tokens all survive!
                float bv1 = vals[0];
                int bc1 = lane;
                #pragma unroll
                for (int c = 1; c < COLS_PER_LANE; ++c) {
                    if (vals[c] > bv1) { bv1 = vals[c]; bc1 = lane + c * 32; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv1, off, 32);
                    int oc = __shfl_xor(bc1, off, 32);
                    if (ov > bv1 || (ov == bv1 && oc < bc1)) { bv1 = ov; bc1 = oc; }
                }
                // Mask winner 1 in its owning lane, find runner-up in same octet.
                float bv2 = -1e30f;
                int bc2 = lane;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    int col = lane + c * 32;
                    float v = (col == bc1) ? -1e30f : vals[c];
                    if (v > bv2) { bv2 = v; bc2 = col; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv2, off, 32);
                    int oc = __shfl_xor(bc2, off, 32);
                    if (ov > bv2 || (ov == bv2 && oc < bc2)) { bv2 = ov; bc2 = oc; }
                }
                if (lane < 4) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = bv1;
                    BI[out_idx] = blockIdx.x * BLOCK_N + bc1;
                    BM[out_idx + 4] = bv2;
                    BI[out_idx + 4] = blockIdx.x * BLOCK_N + bc2;
                }
            } else if constexpr (KC == 4) {
                // Fast 4-interleaved-octet Top-1 (3 shuffles vs 20!).
                float bv1 = vals[0];
                int bc1 = lane;
                #pragma unroll
                for (int c = 1; c < COLS_PER_LANE; ++c) {
                    if (vals[c] > bv1) { bv1 = vals[c]; bc1 = lane + c * 32; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv1, off, 32);
                    int oc = __shfl_xor(bc1, off, 32);
                    if (ov > bv1 || (ov == bv1 && oc < bc1)) { bv1 = ov; bc1 = oc; }
                }
                if (lane < 4) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = bv1;
                    BI[out_idx] = blockIdx.x * BLOCK_N + bc1;
                }
            } else {
                // Generic exact Top-KC fallback via full 32-lane iterative reductions.
                #pragma unroll
                for (int k = 0; k < KC; ++k) {
                    float bv = vals[0];
                    int bc = lane;
                    #pragma unroll
                    for (int c = 1; c < COLS_PER_LANE; ++c) {
                        if (vals[c] > bv) {
                            bv = vals[c];
                            bc = lane + c * 32;
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        float ov = __shfl_xor(bv, off, 32);
                        int oc = __shfl_xor(bc, off, 32);
                        if (ov > bv || (ov == bv && oc < bc)) {
                            bv = ov;
                            bc = oc;
                        }
                    }
                    int win_c = __shfl(bc, 0, 32);
                    if (lane == 0) {
                        top_v[wave_id][k] = bv;
                        top_i[wave_id][k] = blockIdx.x * BLOCK_N + win_c;
                    }
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        if (lane + c * 32 == win_c) vals[c] = -1e30f;
                    }
                }
                if (lane < KC) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = top_v[wave_id][lane];
                    BI[out_idx] = top_i[wave_id][lane];
                }
            }
        }
    }
}

// =============================================================================
// Exact BF16 Rerank Kernels (Stage 3)
// Recomputes exact FP32-accumulated BF16 dot products on unrotated lm_head.weight
// for ONLY the top R <= 128 surviving candidate tokens per row (R << 248,320),
// reading ~1.3 MB of weights instead of 2.54 GB while preserving exact logits.
// =============================================================================

// Fast 4-Candidate-Per-Wave Rerank (when R % 4 == 0, e.g. R = 80 or 128):
//   Grid: (R/4, M), Block: (32,) - 1 Wave32 computes 4 candidate logits together.
// Reusing each 16-byte activation load (uint4 = 8 BF16s) across 4 weight rows
// cuts activation bandwidth by 4x and keeps RDNA4 `v_dot2_f32_bf16` dual-BF16
// FMA units saturated (16 dot2 instructions = 32 BF16 FMAs per loop iteration).
__global__ __launch_bounds__(32, 16)
void rerank_exact_bf16_rc4_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    const int32_t* __restrict__ IDX,
    float* __restrict__ OUT,
    int K,
    int64_t stride_w,
    int R
) {
    int j0 = blockIdx.x << 2;
    int m = blockIdx.y;
    int lane = threadIdx.x;

    // Fetch 4 candidate token IDs for row m and compute their BF16 weight pointers.
    const int32_t* idp = IDX + (int64_t)m * R + j0;
    int32_t n0 = idp[0];
    int32_t n1 = idp[1];
    int32_t n2 = idp[2];
    int32_t n3 = idp[3];

    const uint4* x_row  = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
    const uint4* w0_row = reinterpret_cast<const uint4*>(W + (int64_t)n0 * stride_w);
    const uint4* w1_row = reinterpret_cast<const uint4*>(W + (int64_t)n1 * stride_w);
    const uint4* w2_row = reinterpret_cast<const uint4*>(W + (int64_t)n2 * stride_w);
    const uint4* w3_row = reinterpret_cast<const uint4*>(W + (int64_t)n3 * stride_w);
    int k8 = K >> 3; // 8 BF16 elements per 16-byte uint4

    // Stream K/8 = 640 chunks across 32 lanes (20 iterations/lane for K=5120).
    // Each v_dot2_f32_bf16 multiplies 2 packed BF16 pairs in a 32-bit VGPR and
    // accumulates into FP32 (a0..a3).
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int idx = lane; idx < k8; idx += 32) {
        uint4 xv = x_row[idx];
        uint4 w0 = w0_row[idx];
        uint4 w1 = w1_row[idx];
        uint4 w2 = w2_row[idx];
        uint4 w3 = w3_row[idx];
        asm volatile(
            "v_dot2_f32_bf16 %0, %4, %8,  %0\n\t"
            "v_dot2_f32_bf16 %0, %5, %9,  %0\n\t"
            "v_dot2_f32_bf16 %0, %6, %10, %0\n\t"
            "v_dot2_f32_bf16 %0, %7, %11, %0\n\t"
            "v_dot2_f32_bf16 %1, %4, %12, %1\n\t"
            "v_dot2_f32_bf16 %1, %5, %13, %1\n\t"
            "v_dot2_f32_bf16 %1, %6, %14, %1\n\t"
            "v_dot2_f32_bf16 %1, %7, %15, %1\n\t"
            "v_dot2_f32_bf16 %2, %4, %16, %2\n\t"
            "v_dot2_f32_bf16 %2, %5, %17, %2\n\t"
            "v_dot2_f32_bf16 %2, %6, %18, %2\n\t"
            "v_dot2_f32_bf16 %2, %7, %19, %2\n\t"
            "v_dot2_f32_bf16 %3, %4, %20, %3\n\t"
            "v_dot2_f32_bf16 %3, %5, %21, %3\n\t"
            "v_dot2_f32_bf16 %3, %6, %22, %3\n\t"
            "v_dot2_f32_bf16 %3, %7, %23, %3\n\t"
            : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3)
            : "v"(xv.x), "v"(xv.y), "v"(xv.z), "v"(xv.w),
              "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w),
              "v"(w2.x), "v"(w2.y), "v"(w2.z), "v"(w2.w),
              "v"(w3.x), "v"(w3.y), "v"(w3.z), "v"(w3.w)
        );
    }
    // Zero-LDS VALU wave reductions + single 16-byte vectorized float4 store.
    a0 = wave32_sum_valu(a0);
    a1 = wave32_sum_valu(a1);
    a2 = wave32_sum_valu(a2);
    a3 = wave32_sum_valu(a3);
    if (lane == 0) {
        float* op = OUT + (int64_t)m * R + j0;
        *reinterpret_cast<float4*>(op) = {a0, a1, a2, a3};
    }
}

// Generic Exact BF16 Rerank Fallback (when R % 4 != 0):
//   Grid: (R, M), Block: (64,) - 2 Wave32s cooperatively reduce one (m, j) dot product.
// Alternates between two accumulators (acc0, acc1) to break RAW dependency chains
// on `v_dot2_f32_bf16`, then combines the 2 wave sums through a 2-float LDS slot.
__global__ __launch_bounds__(64, 8)
void rerank_exact_bf16_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    const int32_t* __restrict__ IDX,
    float* __restrict__ OUT,
    int K,
    int64_t stride_w,
    int R
) {
    int j = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int32_t n = IDX[m * R + j];

    const uint4* x_row = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)n * stride_w);
    int k8 = K >> 3;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = tid; idx < k8; idx += 64) {
        uint4 xv = x_row[idx];
        uint4 wv = w_row[idx];
        asm volatile(
            "v_dot2_f32_bf16 %0, %2, %3, %0\n\t"
            "v_dot2_f32_bf16 %1, %4, %5, %1\n\t"
            "v_dot2_f32_bf16 %0, %6, %7, %0\n\t"
            "v_dot2_f32_bf16 %1, %8, %9, %1\n\t"
            : "+v"(acc0), "+v"(acc1)
            : "v"(xv.x), "v"(wv.x), "v"(xv.y), "v"(wv.y),
              "v"(xv.z), "v"(wv.z), "v"(xv.w), "v"(wv.w)
        );
    }
    float sum = acc0 + acc1;
    sum = wave32_sum_valu(sum);
    __shared__ float wave_sums[2];
    if ((tid & 31) == 0) wave_sums[tid >> 5] = sum;
    lds_barrier();
    if (tid == 0) OUT[m * R + j] = wave_sums[0] + wave_sums[1];
}

// ============================================================================
// Hadamard-128 rotated INT4 x INT2 (v_wmma_i32_16x16x32_iu4) LM head (33 <= M <= 64)
// 0 extra weight VRAM (reads exact same Wq/SZ), 0 VGPR spills, BLOCK_N=256 (970 blks).
//
// Why switch from FP8 to INT4 WMMA for larger batches (M = 33..64)?
//   1. v_wmma_i32_16x16x32_iu4 processes K=32 per instruction (2x FP8's K=16),
//      cutting WMMAs per 128-element group from 8 down to 4!
//   2. X_i4 takes 64 bytes per 128-element row (half of X_fp8's 128 bytes), so
//      double-buffered LDS fits M_PAD=64 easily while halving LDS load traffic.
//   3. 8 waves x NT=2 yields BLOCK_N=256 -> only 970 blocks across N=248,320,
//      emitting 970 x 8 = 7,760 candidates/row into fast_topk_gather.
// ============================================================================

// Symmetric quantization of a scaled float to signed 4-bit integer in [-7, +7],
// returned as a 4-bit two's-complement nibble (low 4 bits).
__device__ __forceinline__ int q_i4(float x) {
    int q = __float2int_rn(fminf(fmaxf(x, -7.0f), 7.0f));
    return q & 0xF;
}

// Unpacks 16 unsigned 2-bit weights in `w` (4 weights/byte at bits 0,2,4,6)
// into 16 unsigned 4-bit nibbles in `i32x2` (2 weights/byte, 0..3 per nibble)
// for `v_wmma_i32_16x16x32_iu4` (signB=false). Needs zero LUTs: bit shifts and
// masks pair (bit0..1, bit2..3) into word 0 and (bit4..5, bit6..7) into word 1.
__device__ __forceinline__ i32x2 unpack_16x_u2_to_u4(uint32_t w) {
    constexpr uint32_t M3 = 0x03030303u;
    return {
        static_cast<int>((w & M3) | (((w >> 2) & M3) << 4)),
        static_cast<int>(((w >> 4) & M3) | (((w >> 6) & M3) << 4)),
    };
}

// Activation Preprocessing Kernel (INT4 Path): FWHT-128 + Signed INT4 Quant + Sum
//   Grid: (ng = K/128, M), Block: (32,) - 1 Wave32 per 128-element group.
// Produces X_i4[M, K/2] (64B per 128-element group), As[M, ng] (= amax / 7.0),
// and exact FP32 group sum XS[M, ng] for the asymmetric 2-bit zero-point term.
__global__ __launch_bounds__(32, 16)
void lmhead_had128_i4_sum_kernel(
    const uint16_t* __restrict__ X,
    uint32_t* __restrict__ X_i4,
    float* __restrict__ As,
    float* __restrict__ XS,
    int M,
    int K
) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    int lane = threadIdx.x;
    int ng = K >> 7;
    int64_t base = (int64_t)m * K + (g << 7);

    // Load 4 BF16s per lane, scale by 1/sqrt(128), and apply zero-LDS FWHT-128.
    uint2 p = reinterpret_cast<const uint2*>(X + base)[lane];
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    float v0 = __uint_as_float((p.x & 0xFFFFu) << 16) * INV_SQRT128;
    float v1 = __uint_as_float(p.x & 0xFFFF0000u)     * INV_SQRT128;
    float v2 = __uint_as_float((p.y & 0xFFFFu) << 16) * INV_SQRT128;
    float v3 = __uint_as_float(p.y & 0xFFFF0000u)     * INV_SQRT128;

    fwht128_wave32_valu(v0, v1, v2, v3, lane);

    // Reduce group max-abs (for signed INT4 scale) and exact FP32 sum.
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float sum = (v0 + v1) + (v2 + v3);
    amax = wave32_max_valu(amax);
    sum  = wave32_sum_valu(sum);

    float sc = fmaxf(amax * (1.0f / 7.0f), 1e-8f);
    float inv_sc = 1.0f / sc;

    // Pack this lane's 4 signed INT4 nibbles into the low nibble of each byte,
    // exchange with adjacent lane (l^1) via DPP quad_perm 0xB1, and merge into
    // 8 packed INT4 values per uint32 on even lanes (16 uint32s = 64B per group).
    // This interleaves (lane 2k, lane 2k+1) nibbles to match unpack_16x_u2_to_u4!
    uint32_t low4 = static_cast<uint32_t>(q_i4(v0 * inv_sc))
                  | (static_cast<uint32_t>(q_i4(v1 * inv_sc)) << 8)
                  | (static_cast<uint32_t>(q_i4(v2 * inv_sc)) << 16)
                  | (static_cast<uint32_t>(q_i4(v3 * inv_sc)) << 24);
    uint32_t mate = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(low4), 0xB1, 0xF, 0xF, true));
    if ((lane & 1) == 0) {
        uint32_t pk = low4 | (mate << 4);
        X_i4[(int64_t)m * (K >> 3) + g * 16 + (lane >> 1)] = pk;
    }
    if (lane == 0) {
        int idx = m * ng + g;
        As[idx] = sc;
        XS[idx] = sum;
    }
}

// =============================================================================
// Kernel 2 (33 <= M <= 64): Hadamard-128 INT2 x INT4 WMMA Prescreen + Top-KC
//   Grid: (nblk = ceil(N / 256),)  - 970 blocks for N=248,320, BLOCK_N=256
//   Block: (WAVES * 32,)           - 8 Wave32s (256 threads), NT=2 tiles/wave (32 cols/wave)
//   Output: BM[M, 970*8], BI[M, 970*8] = 7,760 prescreened candidates per row
//
// Combines:
//   - Non-temporal Wq loads (keeping 64-row X_i4/As/XS hot in L2 cache)
//   - Double-buffered 64B-row LDS staging (LDS_STRIDE = 80 = 64B + 16B pad)
//   - mt-outer / ni-inner compute loop (halves X_i4 + As + XS LDS reads for NT=2)
//   - 4x v_wmma_i32_16x16x32_iu4 per K=128 group (signed INT4 x unsigned INT2)
//   - 4-interleaved-octet Top-2 epilogue (6 shuffles vs 48, saving ~205 us/call)
// =============================================================================
template <int M_TILES, int WAVES, int NT, int KC>
__global__ __launch_bounds__(WAVES * 32, 2)
void int2_lmhead_had_iu4_nt_topkc_kernel(
    const uint4* __restrict__ Wq,
    const uint32_t* __restrict__ SZ,
    const uint8_t* __restrict__ X_i4,
    const float* __restrict__ As,
    const float* __restrict__ XS,
    float* __restrict__ BM,
    int32_t* __restrict__ BI,
    int M,
    int N,
    int K,
    int nblk
) {
    constexpr int BLOCK_N = WAVES * NT * 16;
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 80; // 64B (128 INT4s) + 16B pad -> 16B-aligned, 0 bank conflicts
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    constexpr int SCORE_STRIDE = BLOCK_N + 4;

    __shared__ union {
        uint8_t x_lds[2 * BUF_BYTES];
        float scores[16 * SCORE_STRIDE];
    } smem;
    __shared__ float as_lds[2][M_PAD];
    __shared__ float xs_lds[2][M_PAD];
    __shared__ float top_v[WAVES][KC];
    __shared__ int32_t top_i[WAVES][KC];

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;
    int ng = K >> 7;
    int K_half = K >> 1; // Row byte stride of packed INT4 activations (2 elems/byte)
    int nt_base = blockIdx.x * (WAVES * NT) + wave_id * NT;

    // FP32 output accumulators across M_TILES x NT tiles (8 rows/lane).
    f32x8 acc[M_TILES][NT];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            acc[mt][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Cooperative X_i4 -> LDS load geometry: 4 threads load one 64B row (4 x 16B
    // uint4), so 8 waves (256 threads) load 64 rows in a single pass (X_PASSES=1)!
    constexpr int ROWS_PER_PASS = WAVES * 8;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 3) << 4;
    int x_row0  = tid >> 2;
    int lds_rd_col = half * 8; // Each half-wave reads 8B (16 INT4s) per K=32 WMMA

    // Precompute clamped tile indices for tail blocks past N=248,320.
    int nt_safe[NT];
    #pragma unroll
    for (int ni = 0; ni < NT; ++ni) {
        nt_safe[ni] = ((nt_base + ni) * 16 < N) ? (nt_base + ni) : 0;
    }

    // Prologue: load group g=0 activations/scales into LDS buffer 0 and prefetch
    // group g=0 2-bit weights (Wq) & scale/zero-points (SZ) for all NT tiles.
    uint4 w_cur[NT];
    uint32_t sz_cur[NT];
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = (mr < M)
                    ? *reinterpret_cast<const uint4*>(X_i4 + (int64_t)mr * K_half + x_col16)
                    : uint4{0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if (tid < M_PAD) {
            as_lds[0][tid] = (tid < M) ? As[tid * ng] : 0.0f;
            xs_lds[0][tid] = (tid < M) ? XS[tid * ng] : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            int64_t wgi = (int64_t)nt_safe[ni] * ng;
            w_cur[ni] = nt_load_u4(Wq + wgi * 32 + lane);
            sz_cur[ni] = SZ[wgi * 16 + l16];
        }
    }
    lds_barrier();

    // -------------------------------------------------------------------------
    // Main K-Group Loop (g = 0..ng-1; #pragma nounroll keeps code size compact
    // and prevents instruction cache thrashing + VGPR spilling).
    // -------------------------------------------------------------------------
    int cur_buf = 0;
    #pragma nounroll
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);
        uint4 xn0 = {0u, 0u, 0u, 0u}, xn1 = {0u, 0u, 0u, 0u};
        float as_nxt = 0.0f, xs_nxt = 0.0f;
        uint4 w_nxt[NT];
        uint32_t sz_nxt[NT];

        // Prefetch group (g+1) weights (non-temporal) and activations into VGPRs.
        if (has_nxt) {
            int gn = g + 1;
            int k_half_n = gn << 6; // gn * 64 bytes per 128 INT4 group
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                int64_t wgi = (int64_t)nt_safe[ni] * ng + gn;
                w_nxt[ni] = nt_load_u4(Wq + wgi * 32 + lane);
                sz_nxt[ni] = SZ[wgi * 16 + l16];
            }
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M) xn0 = *reinterpret_cast<const uint4*>(X_i4 + (int64_t)mr * K_half + k_half_n + x_col16); }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M) xn1 = *reinterpret_cast<const uint4*>(X_i4 + (int64_t)mr * K_half + k_half_n + x_col16); }
            if (tid < M_PAD) {
                as_nxt = (tid < M) ? As[tid * ng + gn] : 0.0f;
                xs_nxt = (tid < M) ? XS[tid * ng + gn] : 0.0f;
            }
        }

        const uint8_t* x_cur_ptr = smem.x_lds + cur_buf * BUF_BYTES;

        if constexpr (NT == 1) {
            // Single-N-tile compute path: unpack 4 x 16 = 64 2-bit weights to u4 once,
            // then stream all M_TILES through 4 K=32 INT4 WMMAs per tile.
            float sc_f = __uint_as_float((sz_cur[0] & 0xFFFFu) << 16);
            float lo_f = __uint_as_float(sz_cur[0] & 0xFFFF0000u);
            i32x2 b0 = unpack_16x_u2_to_u4(w_cur[0].x);
            i32x2 b1 = unpack_16x_u2_to_u4(w_cur[0].y);
            i32x2 b2 = unpack_16x_u2_to_u4(w_cur[0].z);
            i32x2 b3 = unpack_16x_u2_to_u4(w_cur[0].w);

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                uint2 a0 = *reinterpret_cast<const uint2*>(rp + 0);
                uint2 a1 = *reinterpret_cast<const uint2*>(rp + 16);
                uint2 a2 = *reinterpret_cast<const uint2*>(rp + 32);
                uint2 a3 = *reinterpret_cast<const uint2*>(rp + 48);
                // Exact integer dot product over K=128 via 4x 16x16x32 signed-A x unsigned-B WMMA.
                i32x8 ic = {0, 0, 0, 0, 0, 0, 0, 0};
                ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a0.x), static_cast<int>(a0.y)}, false, b0, ic, false);
                ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a1.x), static_cast<int>(a1.y)}, false, b1, ic, false);
                ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a2.x), static_cast<int>(a2.y)}, false, b2, ic, false);
                ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a3.x), static_cast<int>(a3.y)}, false, b3, ic, false);
                int m_c_base = mt * 16 + (half << 3);
                float4 as0 = *reinterpret_cast<const float4*>(&as_lds[cur_buf][m_c_base + 0]);
                float4 as1 = *reinterpret_cast<const float4*>(&as_lds[cur_buf][m_c_base + 4]);
                float4 xs0 = *reinterpret_cast<const float4*>(&xs_lds[cur_buf][m_c_base + 0]);
                float4 xs1 = *reinterpret_cast<const float4*>(&xs_lds[cur_buf][m_c_base + 4]);
                // Convert exact int32 dot product to FP32 and fuse scale + zero-point via nested FMA.
                acc[mt][0][0] = fmaf(static_cast<float>(ic[0]) * sc_f, as0.x, fmaf(lo_f, xs0.x, acc[mt][0][0]));
                acc[mt][0][1] = fmaf(static_cast<float>(ic[1]) * sc_f, as0.y, fmaf(lo_f, xs0.y, acc[mt][0][1]));
                acc[mt][0][2] = fmaf(static_cast<float>(ic[2]) * sc_f, as0.z, fmaf(lo_f, xs0.z, acc[mt][0][2]));
                acc[mt][0][3] = fmaf(static_cast<float>(ic[3]) * sc_f, as0.w, fmaf(lo_f, xs0.w, acc[mt][0][3]));
                acc[mt][0][4] = fmaf(static_cast<float>(ic[4]) * sc_f, as1.x, fmaf(lo_f, xs1.x, acc[mt][0][4]));
                acc[mt][0][5] = fmaf(static_cast<float>(ic[5]) * sc_f, as1.y, fmaf(lo_f, xs1.y, acc[mt][0][5]));
                acc[mt][0][6] = fmaf(static_cast<float>(ic[6]) * sc_f, as1.z, fmaf(lo_f, xs1.z, acc[mt][0][6]));
                acc[mt][0][7] = fmaf(static_cast<float>(ic[7]) * sc_f, as1.w, fmaf(lo_f, xs1.w, acc[mt][0][7]));
            }
        } else {
            // mt-outer / ni-inner: unpack all NT=2 weight tiles once per K-group,
            // then load X_i4 (a0..a3), As (as0..1), and XS (xs0..1) from LDS ONCE
            // per M-tile and reuse across both ni=0,1 -> halves LDS read traffic!
            float sc_f[NT], lo_f[NT];
            i32x2 b0[NT], b1[NT], b2[NT], b3[NT];
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                sc_f[ni] = __uint_as_float((sz_cur[ni] & 0xFFFFu) << 16);
                lo_f[ni] = __uint_as_float(sz_cur[ni] & 0xFFFF0000u);
                b0[ni] = unpack_16x_u2_to_u4(w_cur[ni].x);
                b1[ni] = unpack_16x_u2_to_u4(w_cur[ni].y);
                b2[ni] = unpack_16x_u2_to_u4(w_cur[ni].z);
                b3[ni] = unpack_16x_u2_to_u4(w_cur[ni].w);
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                uint2 a0 = *reinterpret_cast<const uint2*>(rp + 0);
                uint2 a1 = *reinterpret_cast<const uint2*>(rp + 16);
                uint2 a2 = *reinterpret_cast<const uint2*>(rp + 32);
                uint2 a3 = *reinterpret_cast<const uint2*>(rp + 48);
                int m_c_base = mt * 16 + (half << 3);
                float4 as0 = *reinterpret_cast<const float4*>(&as_lds[cur_buf][m_c_base + 0]);
                float4 as1 = *reinterpret_cast<const float4*>(&as_lds[cur_buf][m_c_base + 4]);
                float4 xs0 = *reinterpret_cast<const float4*>(&xs_lds[cur_buf][m_c_base + 0]);
                float4 xs1 = *reinterpret_cast<const float4*>(&xs_lds[cur_buf][m_c_base + 4]);
                #pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    // Single transient i32x8 accumulator per ni keeps VGPR usage flat (0 spills).
                    i32x8 ic = {0, 0, 0, 0, 0, 0, 0, 0};
                    ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a0.x), static_cast<int>(a0.y)}, false, b0[ni], ic, false);
                    ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a1.x), static_cast<int>(a1.y)}, false, b1[ni], ic, false);
                    ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a2.x), static_cast<int>(a2.y)}, false, b2[ni], ic, false);
                    ic = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, {static_cast<int>(a3.x), static_cast<int>(a3.y)}, false, b3[ni], ic, false);
                    acc[mt][ni][0] = fmaf(static_cast<float>(ic[0]) * sc_f[ni], as0.x, fmaf(lo_f[ni], xs0.x, acc[mt][ni][0]));
                    acc[mt][ni][1] = fmaf(static_cast<float>(ic[1]) * sc_f[ni], as0.y, fmaf(lo_f[ni], xs0.y, acc[mt][ni][1]));
                    acc[mt][ni][2] = fmaf(static_cast<float>(ic[2]) * sc_f[ni], as0.z, fmaf(lo_f[ni], xs0.z, acc[mt][ni][2]));
                    acc[mt][ni][3] = fmaf(static_cast<float>(ic[3]) * sc_f[ni], as0.w, fmaf(lo_f[ni], xs0.w, acc[mt][ni][3]));
                    acc[mt][ni][4] = fmaf(static_cast<float>(ic[4]) * sc_f[ni], as1.x, fmaf(lo_f[ni], xs1.x, acc[mt][ni][4]));
                    acc[mt][ni][5] = fmaf(static_cast<float>(ic[5]) * sc_f[ni], as1.y, fmaf(lo_f[ni], xs1.y, acc[mt][ni][5]));
                    acc[mt][ni][6] = fmaf(static_cast<float>(ic[6]) * sc_f[ni], as1.z, fmaf(lo_f[ni], xs1.z, acc[mt][ni][6]));
                    acc[mt][ni][7] = fmaf(static_cast<float>(ic[7]) * sc_f[ni], as1.w, fmaf(lo_f[ni], xs1.w, acc[mt][ni][7]));
                }
            }
        }

        // Commit prefetched group (g+1) activations into alternate LDS buffer.
        if (has_nxt) {
            uint8_t* x_nxt_ptr = smem.x_lds + nxt_buf * BUF_BYTES;
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn0; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = xn1; }
            if (tid < M_PAD) {
                as_lds[nxt_buf][tid] = as_nxt;
                xs_lds[nxt_buf][tid] = xs_nxt;
            }
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                w_cur[ni] = w_nxt[ni];
                sz_cur[ni] = sz_nxt[ni];
            }
            cur_buf = nxt_buf;
            lds_barrier();
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue: Stage 16 x BLOCK_N (=256) Scores in LDS & Run Octet Top-2 (KC=8)
    // At BLOCK_N = 256, each lane holds COLS_PER_LANE = 8 columns; 4 octets x
    // 8 lanes = 32 lanes, each octet covers 64 columns and emits its Top-2 in
    // just 6 warp shuffles -> 970 blocks x 8 = 7,760 candidates per row.
    // -------------------------------------------------------------------------
    int out_blk_base = blockIdx.x * KC;
    int out_row_stride = nblk * KC;
    constexpr int COLS_PER_LANE = BLOCK_N / 32;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        lds_barrier();
        int r0_base = half << 3;
        #pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            int col_local = (wave_id * NT + ni) * 16 + l16;
            bool col_ok = (blockIdx.x * BLOCK_N + col_local < N);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.scores[(r0_base + i) * SCORE_STRIDE + col_local] = col_ok ? acc[mt][ni][i] : -1e30f;
            }
        }
        lds_barrier();

        int m_tile_base = mt * 16;
        for (int r = wave_id; r < 16; r += WAVES) {
            int mr = m_tile_base + r;
            if (mr >= M) continue;
            const float* srow = smem.scores + r * SCORE_STRIDE;
            float vals[COLS_PER_LANE];
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                vals[c] = srow[lane + c * 32];
            }
            if constexpr (KC == 8) {
                // Fast 4-interleaved-octet Top-2 (6 shuffles vs 48!):
                // Octet q = (lane & 3) spans 8 lanes {q, q+4, ..., q+28} x 8 cols = 64 cols.
                // 4 consecutive token IDs map to 4 distinct octets -> 8 consecutive top tokens all survive!
                float bv1 = vals[0];
                int bc1 = lane;
                #pragma unroll
                for (int c = 1; c < COLS_PER_LANE; ++c) {
                    if (vals[c] > bv1) { bv1 = vals[c]; bc1 = lane + c * 32; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv1, off, 32);
                    int oc = __shfl_xor(bc1, off, 32);
                    if (ov > bv1 || (ov == bv1 && oc < bc1)) { bv1 = ov; bc1 = oc; }
                }
                // Mask winner 1 in its owning lane, find runner-up in same octet.
                float bv2 = -1e30f;
                int bc2 = lane;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    int col = lane + c * 32;
                    float v = (col == bc1) ? -1e30f : vals[c];
                    if (v > bv2) { bv2 = v; bc2 = col; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv2, off, 32);
                    int oc = __shfl_xor(bc2, off, 32);
                    if (ov > bv2 || (ov == bv2 && oc < bc2)) { bv2 = ov; bc2 = oc; }
                }
                if (lane < 4) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = bv1;
                    BI[out_idx] = blockIdx.x * BLOCK_N + bc1;
                    BM[out_idx + 4] = bv2;
                    BI[out_idx + 4] = blockIdx.x * BLOCK_N + bc2;
                }
            } else if constexpr (KC == 4) {
                // Fast 4-interleaved-octet Top-1 (3 shuffles vs 20!).
                float bv1 = vals[0];
                int bc1 = lane;
                #pragma unroll
                for (int c = 1; c < COLS_PER_LANE; ++c) {
                    if (vals[c] > bv1) { bv1 = vals[c]; bc1 = lane + c * 32; }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_xor(bv1, off, 32);
                    int oc = __shfl_xor(bc1, off, 32);
                    if (ov > bv1 || (ov == bv1 && oc < bc1)) { bv1 = ov; bc1 = oc; }
                }
                if (lane < 4) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = bv1;
                    BI[out_idx] = blockIdx.x * BLOCK_N + bc1;
                }
            } else {
                // Generic exact Top-KC fallback via full 32-lane iterative reductions.
                #pragma unroll
                for (int k = 0; k < KC; ++k) {
                    float bv = vals[0];
                    int bc = lane;
                    #pragma unroll
                    for (int c = 1; c < COLS_PER_LANE; ++c) {
                        if (vals[c] > bv) {
                            bv = vals[c];
                            bc = lane + c * 32;
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        float ov = __shfl_xor(bv, off, 32);
                        int oc = __shfl_xor(bc, off, 32);
                        if (ov > bv || (ov == bv && oc < bc)) {
                            bv = ov;
                            bc = oc;
                        }
                    }
                    int win_c = __shfl(bc, 0, 32);
                    if (lane == 0) {
                        top_v[wave_id][k] = bv;
                        top_i[wave_id][k] = blockIdx.x * BLOCK_N + win_c;
                    }
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        if (lane + c * 32 == win_c) vals[c] = -1e30f;
                    }
                }
                if (lane < KC) {
                    int out_idx = mr * out_row_stride + out_blk_base + lane;
                    BM[out_idx] = top_v[wave_id][lane];
                    BI[out_idx] = top_i[wave_id][lane];
                }
            }
        }
    }
}

// =============================================================================
// C ABI Host Dispatchers
// =============================================================================
extern "C" {

// FP8 prescreen dispatcher (M <= 32, BLOCK_N = 128, kc = 4 -> 7,760 cands/row):
//   1. Rotates & quantizes X_bf16 -> (X_fp8, As, XS) via FWHT-128.
//   2. Selects 8w x 1nt for M <= 16 (maximizing block parallelism) or
//      4w x 2nt for 17 <= M <= 32 (halving X_fp8 LDS reads across 2 M-tiles).
int rdna4_int2_lmhead_had_fp8_topkc(
    const void* Wq,
    const void* SZ,
    const void* X_bf16,
    void* X_fp8_scratch,
    void* As_scratch,
    void* XS_scratch,
    void* BM,
    void* BI,
    int M,
    int N,
    int K,
    int waves,
    int kc,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (K & 127) != 0) return -1;
    int ng = K >> 7;
    lmhead_had128_fp8_sum_kernel<<<dim3(ng, M), 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(X_bf16),
        reinterpret_cast<uint8_t*>(X_fp8_scratch),
        reinterpret_cast<float*>(As_scratch),
        reinterpret_cast<float*>(XS_scratch),
        M, K
    );
    int block_n = waves * 16;
    int nblk = (N + block_n - 1) / block_n;

    #define LAUNCH(MT, W, KCV) \
        int2_lmhead_had_fp8_topkc_kernel<MT, W, KCV><<<nblk, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint32_t*>(SZ), \
            reinterpret_cast<const uint8_t*>(X_fp8_scratch), \
            reinterpret_cast<const float*>(As_scratch), reinterpret_cast<const float*>(XS_scratch), \
            reinterpret_cast<float*>(BM), reinterpret_cast<int32_t*>(BI), M, N, K, nblk)

    #define LAUNCH_NT2(MT, KCV, SB, PW) \
        int2_lmhead_had_fp8_nt2_topkc_kernel<MT, 4, 2, KCV, SB, PW><<<nblk, 128, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint32_t*>(SZ), \
            reinterpret_cast<const uint8_t*>(X_fp8_scratch), \
            reinterpret_cast<const float*>(As_scratch), reinterpret_cast<const float*>(XS_scratch), \
            reinterpret_cast<float*>(BM), reinterpret_cast<int32_t*>(BI), M, N, K, nblk)

    if (waves == 8 && kc == 4) {
        if (M <= 16) { LAUNCH(1, 8, 4); }
        else if (M <= 32) { LAUNCH_NT2(2, 4, false, false); }
        else return -2;
    } else return -2;

    #undef LAUNCH_NT2
    #undef LAUNCH
    return static_cast<int>(hipGetLastError());
}

// INT4 x INT2 prescreen dispatcher (33 <= M <= 64, BLOCK_N = 256, kc = 8):
//   1. Rotates & quantizes X_bf16 -> (X_i4, As, XS) via FWHT-128.
//   2. Launches 8w x 2nt across 970 blocks (M_TILES=3 for M<=48, M_TILES=4 for
//      M<=64), emitting 970 x 8 = 7,760 prescreened candidates per row.
int rdna4_int2_lmhead_had_iu4_topkc(
    const void* Wq,
    const void* SZ,
    const void* X_bf16,
    void* X_i4_scratch,
    void* As_scratch,
    void* XS_scratch,
    void* BM,
    void* BI,
    int M,
    int N,
    int K,
    int kc,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (K & 127) != 0) return -1;
    int ng = K >> 7;
    lmhead_had128_i4_sum_kernel<<<dim3(ng, M), 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(X_bf16),
        reinterpret_cast<uint32_t*>(X_i4_scratch),
        reinterpret_cast<float*>(As_scratch),
        reinterpret_cast<float*>(XS_scratch),
        M, K
    );
    int nblk = (N + 255) / 256;

    #define LAUNCH_IU4(MT, NT_V, KCV, NB) \
        int2_lmhead_had_iu4_nt_topkc_kernel<MT, 8, NT_V, KCV><<<NB, 256, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint32_t*>(SZ), \
            reinterpret_cast<const uint8_t*>(X_i4_scratch), \
            reinterpret_cast<const float*>(As_scratch), reinterpret_cast<const float*>(XS_scratch), \
            reinterpret_cast<float*>(BM), reinterpret_cast<int32_t*>(BI), M, N, K, NB)

    if (kc == 8) {
        if (M <= 48) { LAUNCH_IU4(3, 2, 8, nblk); }
        else { LAUNCH_IU4(4, 2, 8, nblk); }
    } else return -2;

    #undef LAUNCH_IU4
    return static_cast<int>(hipGetLastError());
}

// Exact BF16 rerank dispatcher for the top R surviving candidate tokens per row:
// uses the 4x-activation-reuse rc4 kernel whenever R is a multiple of 4 (e.g.
// R = 80 or 128), falling back to the 2-wave-per-candidate kernel otherwise.
int rdna4_rerank_exact_bf16(
    const void* X_bf16,
    const void* W_bf16,
    const void* IDX,
    void* OUT,
    int M,
    int K,
    int64_t stride_w,
    int R,
    hipStream_t stream
) {
    if (M <= 0 || R <= 0 || (K & 7) != 0) return -1;
    if ((R & 3) == 0) {
        rerank_exact_bf16_rc4_kernel<<<dim3(R >> 2, M), 32, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X_bf16),
            reinterpret_cast<const uint16_t*>(W_bf16),
            reinterpret_cast<const int32_t*>(IDX),
            reinterpret_cast<float*>(OUT),
            K, stride_w, R
        );
    } else {
        rerank_exact_bf16_kernel<<<dim3(R, M), 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X_bf16),
            reinterpret_cast<const uint16_t*>(W_bf16),
            reinterpret_cast<const int32_t*>(IDX),
            reinterpret_cast<float*>(OUT),
            K, stride_w, R
        );
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
