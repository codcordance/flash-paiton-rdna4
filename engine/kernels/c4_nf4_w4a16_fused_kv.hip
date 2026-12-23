// =============================================================================
// c4_nf4_w4a16_fused_kv.hip - Exact-BF16-Activation NF4-W4A16 BF16-WMMA GEMM
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Outlier-sensitive linear projections in the DFlash2 drafter during decode
// (M <= 64): the 5-layer context KV projection (_fused_kv_weight 10240x5120
// after hidden_norm), all 10 grouped-conv kernel_projection layers (1280x5120),
// attention o_proj (5120x4096 at M=17..64), and small-M draft linears. By
// default, DFlash2 stores _fused_kv_weight (104.9 MB) and kernel_projection
// (131 MB) in BF16, spending excess VRAM and HBM bandwidth. Quantizing
// hidden_norm or o_proj activations down to FP8 is not viable either: strong
// channel outliers cause a -3.6 pp acceptance-rate drop and add a quant launch.
//
// Keeping activations in exact BF16 while reading 4-bit NF4 weights (shrinking
// fused_kv from 104.9 MB to 27.0 MB, freeing +77.9 MB VRAM, cos=1.000000 vs
// dequantized BF16) preserves speculative acceptance completely. Eight 4-bit
// NF4 codes unpack directly to BF16 via two v_perm_b32 LUTs (12 ops vs 26, no
// FP8 conversion) before feeding BF16 WMMA:
//   1. rdna4_nf4_w4a16_bf16_gemm:
//      4-wave and 5-wave (exact 64-block grid for N=5120) BF16-WMMA GEMM.
//   2. rdna4_nf4_w4a16_bf16_splitk_partials (M <= 32 kernel_projection):
//      Splits K=5120 across 4 K-blocks so narrow N=1280 saturates all 64 CUs,
//      handing FP32 partials straight to rdna4_splitk_reduce_conv_t2_quant_g128.
//   3. rdna4_nf4_w4a16_bf16_splitk_gemm (M = 33..64 kernel_projection):
//      Split-K GEMM paired with a vec4 FP32->BF16 reduction.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector typedefs matching gfx12 Wave32 BF16 WMMA operands:
//   - bf16x8: 8 BF16 elements (16 bytes = 4 VGPRs per lane).
//   - f32x8:  8 FP32 accumulators per lane in a 16x16 output tile.
typedef __bf16 bf16_t;
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));

// 128-bit non-temporal load for streaming NF4 weights with low cache reuse.
__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    uint4 v;
    v.x = __builtin_nontemporal_load(p + 0);
    v.y = __builtin_nontemporal_load(p + 1);
    v.z = __builtin_nontemporal_load(p + 2);
    v.w = __builtin_nontemporal_load(p + 3);
    return v;
}

// IEEE-754 round-to-nearest-even (RNE) conversion from FP32 to BF16.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Unpack 8 x 4-bit symmetric NF4 codes directly into EXACT bf16x8 via split
// high/low-byte `v_perm_b32` LUTs (12 VALU ops vs ~26 via FP8->FP32->BF16).
//
// Each 4-bit code is sign-magnitude (bit 3 = sign, bits 2:0 = magnitude index):
//   NF4 magnitudes: {0.375, 1.125, 1.875, 2.75, 3.75, 4.5, 6.0, 8.0}
//   Exact BF16 hex: {3EC0,  3F90,  3FF0,  4030, 4070, 4090, 40C0, 4100}
//
// Stage 1 (4 v_perm_b32): look up the high byte (OR'd with sign bit 7) and low
// byte separately for the 4 low nibbles (h_lo, l_lo) and 4 high nibbles (h_hi, l_hi).
// Stage 2 (4 v_perm_b32): interleave {low_byte, high_byte} pairs into little-endian
// 16-bit BF16 pairs:
//   - selector 0x05010400 gathers {l[0], h[0], l[1], h[1]} (elements 0 and 1)
//   - selector 0x07030602 gathers {l[2], h[2], l[3], h[3]} (elements 2 and 3)
__device__ __forceinline__ bf16x8 unpack_8x_nf4_to_bf16(uint32_t w) {
    constexpr uint32_t HI_LO = 0x403F3F3Eu; // High bytes for levels 0..3: {3E, 3F, 3F, 40}
    constexpr uint32_t HI_HI = 0x41404040u; // High bytes for levels 4..7: {40, 40, 40, 41}
    constexpr uint32_t LO_LO = 0x30F090C0u; // Low bytes  for levels 0..3: {C0, 90, F0, 30}
    constexpr uint32_t LO_HI = 0x00C09070u; // Low bytes  for levels 4..7: {70, 90, C0, 00}
    uint32_t sel_lo = w & 0x07070707u;
    uint32_t sel_hi = (w >> 4) & 0x07070707u;
    uint32_t h_lo = __builtin_amdgcn_perm(HI_HI, HI_LO, sel_lo) | ((w << 4) & 0x80808080u);
    uint32_t l_lo = __builtin_amdgcn_perm(LO_HI, LO_LO, sel_lo);
    uint32_t h_hi = __builtin_amdgcn_perm(HI_HI, HI_LO, sel_hi) | (w & 0x80808080u);
    uint32_t l_hi = __builtin_amdgcn_perm(LO_HI, LO_LO, sel_hi);
    uint32_t p[4];
    p[0] = __builtin_amdgcn_perm(h_lo, l_lo, 0x05010400u);
    p[1] = __builtin_amdgcn_perm(h_lo, l_lo, 0x07030602u);
    p[2] = __builtin_amdgcn_perm(h_hi, l_hi, 0x05010400u);
    p[3] = __builtin_amdgcn_perm(h_hi, l_hi, 0x07030602u);
    bf16x8 out;
    __builtin_memcpy(&out, p, sizeof(out));
    return out;
}

// ============================================================================
// Kernel 1: Exact-BF16-Activation NF4-W4A16 BF16-WMMA GEMM
// ============================================================================
// Computes Y[M, N] = X_bf16[M, K] @ dequant(Wq_nf4[N, K], Sw)^T without
// quantizing activations to FP8. Essential for outlier-heavy projections
// (_fused_kv_weight post-hidden_norm, kernel_projection, attention o_proj)
// where FP8 activation quantization degrades speculative draft acceptance.
//
// Each wave computes M_TILES x 16 rows by 16 columns; all WAVES share double-
// buffered BF16 activations in LDS (136 BF16/row = 272B, 0 bank conflicts).
template <int M_TILES, int WAVES, bool MULTI_M>
__global__ __launch_bounds__(WAVES * 32, 2)
void nf4_w4a16_bf16_gemm_kernel(
    const uint4* __restrict__ Wq,    // [N/16, K/128, 2, 32] uint4 (pre-packed NF4)
    const uint16_t* __restrict__ Sw, // [N/16, K/128, 16] uint16 (BF16 weight scales)
    const uint16_t* __restrict__ X,  // [M, K] BF16 (exact activations, no quant!)
    uint16_t* __restrict__ Y,        // [M, N] BF16
    int M,
    int N,
    int K
) {
    // 128 BF16 elements = 256B = 64 banks (0 mod 32). Padding by 8 BF16 (16B)
    // to 136 elements (272B) shifts consecutive rows by 4 banks while keeping
    // 16B alignment for ds_load_b128, yielding zero LDS bank conflicts.
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 136; // 128 bf16 + 8 bf16 pad -> 0 bank conflicts
    constexpr int BUF_ELEMS = M_PAD * LDS_STRIDE;

    __shared__ uint16_t x_lds[2 * BUF_ELEMS];

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // Resolve this block's M-slice and this wave's 16-column N-tile.
    int m_base = MULTI_M ? (static_cast<int>(blockIdx.y) * M_PAD) : 0;
    int m_rem = M - m_base;
    if (m_rem <= 0) return;
    int m_lim = (m_rem < M_PAD) ? m_rem : M_PAD;

    int ng = K >> 7;
    int n_tile = blockIdx.x * WAVES + wave_id;
    bool valid_n = (n_tile * 16 < N);
    int n_tile_safe = valid_n ? n_tile : 0;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Cooperative global->LDS loader for X[M_PAD, 128] BF16:
    // 128 BF16 = 256B = 16 x uint4 (8 BF16 each) per row -> 16 threads/row.
    constexpr int ROWS_PER_PASS = (WAVES * 32) / 16; // WAVES * 2
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col8 = (tid & 15) << 3;
    int x_row0 = tid >> 4;

    // Matching the offline NF4 weight packer: for each 32-element K-chunk,
    // half=0 reads elements [0..15] (split as [0..7] and [8..15]) while half=1
    // reads [16..31] ([16..23] and [24..31]) via consecutive 16B LDS loads.
    int lds_rd_col = half * 16;
    const uint16_t* X_blk = X + (int64_t)m_base * K;

    // Prologue: load K-group 0 BF16 activations into LDS buf 0 + prefetch Wq[0].
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur = 0;
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < m_lim) v = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + x_col8);
                *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col8) = v;
            }
        }
        int64_t wg_idx = (int64_t)n_tile_safe * ng;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Main double-buffered K-group loop (128 elements per iteration).
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);

        // Prefetch K-group (g + 1) weights and BF16 activations into registers
        // so DRAM latency overlaps with current-group BF16 WMMA execution.
        uint4 x_n0, x_n1, x_n2, x_n3, x_n4, x_n5, x_n6, x_n7;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile_safe * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; x_n0 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; x_n1 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; x_n2 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; x_n3 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 4) { int mr = 4 * ROWS_PER_PASS + x_row0; x_n4 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 5) { int mr = 5 * ROWS_PER_PASS + x_row0; x_n5 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 6) { int mr = 6 * ROWS_PER_PASS + x_row0; x_n6 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 7) { int mr = 7 * ROWS_PER_PASS + x_row0; x_n7 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
        }

        const uint16_t* x_cur_ptr = x_lds + cur_buf * BUF_ELEMS;
        float sw_f = __uint_as_float(static_cast<uint32_t>(sw_cur) << 16);

        if constexpr (M_TILES <= 2) {
            // For M <= 32, split the 128-element K-group into two 64-element
            // halves (w0_cur then w1_cur) so only 4 bf16x8 weight vectors
            // (16 VGPRs) are live at once while still reusing them across M_TILES.
            bf16x8 b0 = unpack_8x_nf4_to_bf16(w0_cur.x);
            bf16x8 b1 = unpack_8x_nf4_to_bf16(w0_cur.y);
            bf16x8 b2 = unpack_8x_nf4_to_bf16(w0_cur.z);
            bf16x8 b3 = unpack_8x_nf4_to_bf16(w0_cur.w);

            f32x8 g_acc[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                bf16x8 a0, a1, a2, a3;
                __builtin_memcpy(&a0, rp + 0, 16);
                __builtin_memcpy(&a1, rp + 8, 16);
                __builtin_memcpy(&a2, rp + 32, 16);
                __builtin_memcpy(&a3, rp + 40, 16);
                f32x8 ga = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a2, b2, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a3, b3, ga);
                g_acc[mt] = ga;
            }

            b0 = unpack_8x_nf4_to_bf16(w1_cur.x);
            b1 = unpack_8x_nf4_to_bf16(w1_cur.y);
            b2 = unpack_8x_nf4_to_bf16(w1_cur.z);
            b3 = unpack_8x_nf4_to_bf16(w1_cur.w);

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                bf16x8 a4, a5, a6, a7;
                __builtin_memcpy(&a4, rp + 64, 16);
                __builtin_memcpy(&a5, rp + 72, 16);
                __builtin_memcpy(&a6, rp + 96, 16);
                __builtin_memcpy(&a7, rp + 104, 16);
                f32x8 ga = g_acc[mt];
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a4, b0, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a5, b1, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a6, b2, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a7, b3, ga);
                // Apply per-group BF16 weight scale once after all 8 K-slices.
                // (No activation scale needed since X is exact BF16.)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[mt][i] += ga[i] * sw_f;
                }
            }
        } else {
            // For M=33..64 (3-4 M-tiles), unpack NF4->BF16 on-the-fly per WMMA
            // to avoid keeping 16 VGPRs of unpacked B fragments live alongside
            // 24-32 VGPRs of accumulators, keeping 0 VGPR spills.
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                f32x8 ga = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                bf16x8 a0, a1;
                __builtin_memcpy(&a0, rp + 0, 16);  __builtin_memcpy(&a1, rp + 8, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w0_cur.x), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w0_cur.y), ga);
                __builtin_memcpy(&a0, rp + 32, 16); __builtin_memcpy(&a1, rp + 40, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w0_cur.z), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w0_cur.w), ga);
                __builtin_memcpy(&a0, rp + 64, 16); __builtin_memcpy(&a1, rp + 72, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w1_cur.x), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w1_cur.y), ga);
                __builtin_memcpy(&a0, rp + 96, 16); __builtin_memcpy(&a1, rp + 104, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w1_cur.z), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w1_cur.w), ga);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[mt][i] += ga[i] * sw_f;
                }
            }
        }

        // Write prefetched next K-group activations to the inactive LDS buffer.
        if (has_nxt) {
            uint16_t* x_nxt_ptr = x_lds + nxt_buf * BUF_ELEMS;
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n0; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n1; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n2; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n3; }
            if constexpr (X_PASSES > 4) { int mr = 4 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n4; }
            if constexpr (X_PASSES > 5) { int mr = 5 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n5; }
            if constexpr (X_PASSES > 6) { int mr = 6 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n6; }
            if constexpr (X_PASSES > 7) { int mr = 7 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n7; }
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Epilogue: convert FP32 accumulators to BF16 and store to row-major Y[M, N].
    if (!valid_n) return;
    int col = n_tile * 16 + l16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < m_lim) {
                Y[(int64_t)(m_base + mr) * N + col] = f32_to_bf16_rn(acc[mt][i]);
            }
        }
    }
}

// ============================================================================
// Kernel 2: Exact-BF16 W4A16 Split-K GEMM (narrow-N projections like 1280x5120)
// ============================================================================
// DFlash2 runs 10 grouped-conv kernel_projection layers per step with N=1280,
// K=5120. Without Split-K, N=1280 yields only 80 16-col tiles = 20 4-wave
// blocks, leaving two-thirds of the 64 RDNA4 CUs idle. Splitting K across
// `sk` blocks in grid.z launches 20 * sk = 80..160 blocks, saturating all CUs:
//   M=8:  29.5 -> 14.3 us (10x: 295 -> 143 us, -152 us/step)
//   M=32: 26.6 -> 16.0 us (10x: 266 -> 160 us, -106 us/step)
template <int M_TILES, int WAVES, bool MULTI_M>
__global__ __launch_bounds__(WAVES * 32, 2)
void nf4_w4a16_bf16_splitk_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint16_t* __restrict__ X,
    float* __restrict__ Partials, // [SK, M, N] FP32
    int M,
    int N,
    int K,
    int sk
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 136;
    constexpr int BUF_ELEMS = M_PAD * LDS_STRIDE;

    __shared__ uint16_t x_lds[2 * BUF_ELEMS];

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int m_base = MULTI_M ? (static_cast<int>(blockIdx.y) * M_PAD) : 0;
    int m_rem = M - m_base;
    if (m_rem <= 0) return;
    int m_lim = (m_rem < M_PAD) ? m_rem : M_PAD;

    // Partition the ng = K/128 groups evenly across `sk` z-blocks.
    int ng = K >> 7;
    int ks = static_cast<int>(blockIdx.z);
    int g_start = (ks * ng) / sk;
    int g_end   = ((ks + 1) * ng) / sk;
    if (g_start >= g_end) return;

    int n_tile = blockIdx.x * WAVES + wave_id;
    bool valid_n = (n_tile * 16 < N);
    int n_tile_safe = valid_n ? n_tile : 0;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    constexpr int ROWS_PER_PASS = (WAVES * 32) / 16;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col8 = (tid & 15) << 3;
    int x_row0 = tid >> 4;
    int lds_rd_col = half * 16;
    const uint16_t* X_blk = X + (int64_t)m_base * K;

    // Prologue: load this split's starting K-group (g_start) into LDS buf 0.
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur = 0;
    {
        int k0 = g_start << 7;
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < m_lim) v = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k0 + x_col8);
                *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col8) = v;
            }
        }
        int64_t wg_idx = (int64_t)n_tile_safe * ng + g_start;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Pipelined K-group loop over [g_start, g_end) identical to Kernel 1.
    int cur_buf = 0;
    for (int g = g_start; g < g_end; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < g_end);

        uint4 x_n0, x_n1, x_n2, x_n3, x_n4, x_n5, x_n6, x_n7;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile_safe * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; x_n0 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; x_n1 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; x_n2 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; x_n3 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 4) { int mr = 4 * ROWS_PER_PASS + x_row0; x_n4 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 5) { int mr = 5 * ROWS_PER_PASS + x_row0; x_n5 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 6) { int mr = 6 * ROWS_PER_PASS + x_row0; x_n6 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
            if constexpr (X_PASSES > 7) { int mr = 7 * ROWS_PER_PASS + x_row0; x_n7 = (mr < m_lim) ? *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u}; }
        }

        const uint16_t* x_cur_ptr = x_lds + cur_buf * BUF_ELEMS;
        float sw_f = __uint_as_float(static_cast<uint32_t>(sw_cur) << 16);

        if constexpr (M_TILES <= 2) {
            bf16x8 b0 = unpack_8x_nf4_to_bf16(w0_cur.x);
            bf16x8 b1 = unpack_8x_nf4_to_bf16(w0_cur.y);
            bf16x8 b2 = unpack_8x_nf4_to_bf16(w0_cur.z);
            bf16x8 b3 = unpack_8x_nf4_to_bf16(w0_cur.w);

            f32x8 g_acc[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                bf16x8 a0, a1, a2, a3;
                __builtin_memcpy(&a0, rp + 0, 16);
                __builtin_memcpy(&a1, rp + 8, 16);
                __builtin_memcpy(&a2, rp + 32, 16);
                __builtin_memcpy(&a3, rp + 40, 16);
                f32x8 ga = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a2, b2, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a3, b3, ga);
                g_acc[mt] = ga;
            }

            b0 = unpack_8x_nf4_to_bf16(w1_cur.x);
            b1 = unpack_8x_nf4_to_bf16(w1_cur.y);
            b2 = unpack_8x_nf4_to_bf16(w1_cur.z);
            b3 = unpack_8x_nf4_to_bf16(w1_cur.w);

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                bf16x8 a4, a5, a6, a7;
                __builtin_memcpy(&a4, rp + 64, 16);
                __builtin_memcpy(&a5, rp + 72, 16);
                __builtin_memcpy(&a6, rp + 96, 16);
                __builtin_memcpy(&a7, rp + 104, 16);
                f32x8 ga = g_acc[mt];
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a4, b0, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a5, b1, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a6, b2, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a7, b3, ga);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[mt][i] += ga[i] * sw_f;
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                f32x8 ga = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                bf16x8 a0, a1;
                __builtin_memcpy(&a0, rp + 0, 16);  __builtin_memcpy(&a1, rp + 8, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w0_cur.x), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w0_cur.y), ga);
                __builtin_memcpy(&a0, rp + 32, 16); __builtin_memcpy(&a1, rp + 40, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w0_cur.z), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w0_cur.w), ga);
                __builtin_memcpy(&a0, rp + 64, 16); __builtin_memcpy(&a1, rp + 72, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w1_cur.x), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w1_cur.y), ga);
                __builtin_memcpy(&a0, rp + 96, 16); __builtin_memcpy(&a1, rp + 104, 16);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, unpack_8x_nf4_to_bf16(w1_cur.z), ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, unpack_8x_nf4_to_bf16(w1_cur.w), ga);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[mt][i] += ga[i] * sw_f;
                }
            }
        }

        if (has_nxt) {
            uint16_t* x_nxt_ptr = x_lds + nxt_buf * BUF_ELEMS;
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n0; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n1; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n2; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n3; }
            if constexpr (X_PASSES > 4) { int mr = 4 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n4; }
            if constexpr (X_PASSES > 5) { int mr = 5 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n5; }
            if constexpr (X_PASSES > 6) { int mr = 6 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n6; }
            if constexpr (X_PASSES > 7) { int mr = 7 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n7; }
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Write this split's FP32 partial outputs to Partials[ks, M, N].
    if (!valid_n) return;
    int col = n_tile * 16 + l16;
    float* P = Partials + (int64_t)ks * M * N;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < m_lim) {
                P[(int64_t)(m_base + mr) * N + col] = acc[mt][i];
            }
        }
    }
}

// Vectorized Split-K reduction: sums `sk` FP32 partial slices (float4 = 16B
// per thread) and stores 4 packed BF16 values (uint2 = 8B) to Y.
__global__ __launch_bounds__(256, 8)
void nf4_w4a16_splitk_reduce_vec4_kernel(
    const float* __restrict__ Partials, // [SK, M*N]
    uint16_t* __restrict__ Y,           // [M*N] BF16
    int total,
    int sk
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (idx >= total) return;
    float4 s = {0.f, 0.f, 0.f, 0.f};
    int64_t stride = static_cast<int64_t>(total);
    for (int k = 0; k < sk; ++k) {
        float4 v = *reinterpret_cast<const float4*>(Partials + (int64_t)k * stride + idx);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    uint2 out;
    out.x = static_cast<uint32_t>(f32_to_bf16_rn(s.x)) | (static_cast<uint32_t>(f32_to_bf16_rn(s.y)) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16_rn(s.z)) | (static_cast<uint32_t>(f32_to_bf16_rn(s.w)) << 16);
    *reinterpret_cast<uint2*>(Y + idx) = out;
}

extern "C" {

// Host dispatcher for non-split exact-BF16 W4A16 GEMM.
// Note: for M=49..64 with N<=5120 and K<=4096 (e.g. attention o_proj),
// tiling M in 32-row chunks (M_TILES=2, grid.y=2) uses the faster pre-unpacked
// M_TILES<=2 path and doubles block count to better fill all 64 CUs.
int rdna4_nf4_w4a16_bf16_gemm(
    const void* Wq,
    const void* Sw,
    const void* X_bf16,
    void* Y_bf16,
    int M,
    int N,
    int K,
    int waves,
    hipStream_t stream
) {
    if (M <= 0 || (N & 15) != 0 || (K & 127) != 0) return -1;
    int n_tiles = N >> 4;
    int gx = (n_tiles + waves - 1) / waves;

    #define LAUNCH(MT, W, MM, GY) \
        nf4_w4a16_bf16_gemm_kernel<MT, W, MM><<<dim3(gx, GY), W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
            reinterpret_cast<const uint16_t*>(X_bf16), reinterpret_cast<uint16_t*>(Y_bf16), M, N, K)

    if (waves == 4) {
        if (M <= 16) LAUNCH(1, 4, false, 1);
        else if (M <= 32) LAUNCH(2, 4, false, 1);
        else if (M <= 48) LAUNCH(3, 4, false, 1);
        else if (M <= 64 && N <= 5120 && K <= 4096) LAUNCH(2, 4, true, (M + 31) >> 5);
        else if (M <= 64) LAUNCH(4, 4, false, 1);
        else LAUNCH(2, 4, true, (M + 31) >> 5);
    } else if (waves == 5) {
        if (M <= 16) LAUNCH(1, 5, false, 1);
        else if (M <= 32) LAUNCH(2, 5, false, 1);
        else if (M <= 48) LAUNCH(3, 5, false, 1);
        else if (M <= 64) LAUNCH(4, 5, false, 1);
        else LAUNCH(2, 5, true, (M + 31) >> 5);
    } else {
        return -2;
    }
    #undef LAUNCH
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher launching only the Split-K partials kernel into Partials_f32.
// Used directly before `rdna4_splitk_reduce_conv_t2_quant_g128` (in c4_dflash2_mega.hip)
// so kernel_projection skips writing an intermediate [M, 1280] BF16 tensor.
int rdna4_nf4_w4a16_bf16_splitk_partials(
    const void* Wq,
    const void* Sw,
    const void* X_bf16,
    void* Partials_f32,
    int M,
    int N,
    int K,
    int waves,
    int sk,
    hipStream_t stream
) {
    if (M <= 0 || (N & 15) != 0 || (K & 127) != 0 || sk <= 1 || waves != 4) return -1;
    int n_tiles = N >> 4;
    int gx = (n_tiles + waves - 1) / waves;

    #define LAUNCH_SK(MT, W, MM, GY) \
        nf4_w4a16_bf16_splitk_kernel<MT, W, MM><<<dim3(gx, GY, sk), W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
            reinterpret_cast<const uint16_t*>(X_bf16), reinterpret_cast<float*>(Partials_f32), M, N, K, sk)

    if (M <= 16) LAUNCH_SK(1, 4, false, 1);
    else if (M <= 32) LAUNCH_SK(2, 4, false, 1);
    else LAUNCH_SK(2, 4, true, (M + 31) >> 5);
    #undef LAUNCH_SK
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher running Split-K W4A16 GEMM + vectorized FP32->BF16 reduction.
int rdna4_nf4_w4a16_bf16_splitk_gemm(
    const void* Wq,
    const void* Sw,
    const void* X_bf16,
    void* Partials_f32,
    void* Y_bf16,
    int M,
    int N,
    int K,
    int waves,
    int sk,
    hipStream_t stream
) {
    int rc = rdna4_nf4_w4a16_bf16_splitk_partials(
        Wq, Sw, X_bf16, Partials_f32, M, N, K, waves, sk, stream
    );
    if (rc != 0) return rc;

    int total = M * N;
    int r_blocks = ((total >> 2) + 255) >> 8;
    nf4_w4a16_splitk_reduce_vec4_kernel<<<r_blocks, 256, 0, stream>>>(
        reinterpret_cast<const float*>(Partials_f32),
        reinterpret_cast<uint16_t*>(Y_bf16),
        total, sk
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
