// =============================================================================
// c2_nf4a8_wmma_draft.hip - Symmetric NF4-FP8 (W4A8) WMMA GEMM for DFlash2
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Linear projections inside the 5-layer DFlash2 speculative drafter
// (fc 25600->5120, down_proj 17408->5120, qkv_proj 5120->6144, gate_up_proj
// 5120->34816) during decode (M <= 64) and medium prefill (M <= 1024). By
// default, DFlash2 stores drafter weights in FP8 (~2.2 GB), burning twice the
// HBM bandwidth on every decode step (~11+ ms drafter propose time) and taking
// ~1.1 GB of VRAM away from the target model's KV4 cache. On medium prefill
// chunks (65 <= M <= 1024), materializing dequantized FP8 weights to HBM before
// calling rocBLAS also adds avoidable memory round-trips.
//
// At load time, the FP8 drafter weights are repacked into 4-bit symmetric NF4
// per group of 128 elements (no zero-points, BF16 scales). The 16 codebook
// levels are snapped to exact FP8 E4M3FN values (+/- {0.375..8.0}) so 8 weights
// unpack directly into hardware FP8 WMMA operands in 6 bit-parallel v_perm_b32
// instructions, halving weight bandwidth and freeing ~1.1 GB of VRAM:
//
//   1. rdna4_nf4a8_gemm (decode & general):
//      Non-temporal 128-bit weight loads, ping-pong double-buffered LDS for
//      X_fp8 (144B stride, zero bank conflicts), and exact 5-wave 64-block
//      grids for N=5120 (zero tail wave on 64 CUs, 460-475 GB/s cold DRAM).
//   2. rdna4_nf4a8_prefill_2n (65 <= M <= 1024 prefill):
//      128x128 direct NF4->FP8-WMMA prefill GEMM that unpacks weights in
//      registers on the fly without writing intermediate FP8 weights to HBM.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector typedefs matching RDNA4 (gfx1201) Wave32 WMMA intrinsic operand types:
//   - i32x2: 8 packed FP8 E4M3FN elements (64 bits = 2 VGPRs per lane).
//   - f32x8: 8 FP32 accumulator elements held per lane for a 16x16 output tile.
typedef int   i32x2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

// Unpack 8 symmetric 4-bit NF4 weights packed in one uint32_t directly into
// 8 hardware FP8 E4M3FN bytes (returned as i32x2 for FP8 WMMA).
//
// Packing format inside `w` (4 bytes = 8 nibbles):
//   - Low nibble  (bits 3:0) of each byte -> weights 0..3 -> returned in res[0]
//   - High nibble (bits 7:4) of each byte -> weights 4..7 -> returned in res[1]
// Each 4-bit code is sign-magnitude: bit 3 is the sign, bits 2:0 index one of
// 8 positive codebook levels snapped to exact FP8 E4M3FN values:
//   {0.375, 1.125, 1.875, 2.75, 3.75, 4.5, 6.0, 8.0}
//   -> hex {0x2C, 0x39, 0x3F, 0x43, 0x47, 0x49, 0x4C, 0x50}.
//
// RDNA4's `v_perm_b32` (`__builtin_amdgcn_perm(hi, lo, sel)`) treats {hi, lo}
// as an 8-byte LUT and gathers 4 bytes in parallel in a single VALU op. OR-ing
// the extracted sign bit into bit 7 of each FP8 byte produces 8 ready-to-use
// FP8 WMMA operands in 6 bit-parallel VALU instructions.
__device__ __forceinline__ i32x2 unpack_8x_nf4_to_fp8(uint32_t w) {
    constexpr uint32_t LUT_LO = 0x433F392Cu; // {0.375, 1.125, 1.875, 2.75}
    constexpr uint32_t LUT_HI = 0x504C4947u; // {3.75,  4.5,   6.0,   8.0}
    // Extract 3-bit magnitude selectors and sign bits for the 4 low nibbles.
    uint32_t lo_sel = w & 0x07070707u;
    uint32_t lo_sgn = (w << 4) & 0x80808080u;
    uint32_t lo_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, lo_sel) | lo_sgn;
    // Repeat for the 4 high nibbles (sign bits already sit at bit 7 of each byte).
    uint32_t hi_sel = (w >> 4) & 0x07070707u;
    uint32_t hi_sgn = w & 0x80808080u;
    uint32_t hi_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, hi_sel) | hi_sgn;
    i32x2 res;
    res[0] = static_cast<int>(lo_fp8);
    res[1] = static_cast<int>(hi_fp8);
    return res;
}

// 128-bit non-temporal global load for streaming packed NF4 weights.
// Decode GEMMs stream gigabytes of weights with low temporal reuse; marking
// weight loads non-temporal keeps L1/L2 caches free for activations and KV cache.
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
// Adding (0x7FFF + lsb) rounds ties to the even LSB before truncating low 16 bits.
__device__ __forceinline__ uint16_t float_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// ============================================================================
// Kernel 1: Double-Buffered NF4-A8 Group-128 WMMA GEMM (decode & general M)
// ============================================================================
// Computes Y[M, N] = dequant(X_fp8[M, K], As) @ dequant(Wq_nf4[N, K], Sw)^T.
//
// Work partitioning:
//   - Each Wave32 computes `M_TILES` vertically stacked 16x16 output tiles
//     (M_PAD = M_TILES * 16 rows) by 16 output columns (1 N-tile).
//   - A workgroup runs `WAVES` waves (4, 5, or 8) covering `WAVES * 16` output
//     columns while sharing the same [M_PAD, 128] FP8 activation tile in LDS.
//   - When MULTI_M is true (M > 64), blockIdx.y tiles the M dimension in chunks
//     of M_PAD = 64 rows.
//
// Memory layouts:
//   Wq: [N/16, K/128, 2(sub), 32(lane)] of uint4
//       Pre-permuted offline so each lane loads 2 x uint4 = 64 NF4 weights per
//       128-element K-group, matching the striped 16-byte LDS read pattern.
//   Sw: [N/16, K/128, 16] of uint16_t (BF16 weight scale per (n_col, k_group))
//   X:  [M, lda] of uint8_t (FP8 E4M3FN activations, row-major)
//   As: [M, K/128] of FP32 activation scales (strided by as_stride_m, as_stride_k)
template <int M_TILES, int WAVES, bool MULTI_M>
__global__ __launch_bounds__(WAVES * 32, 2)
void nf4a8_g128_pp_gemm_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint8_t* __restrict__ X,
    const float* __restrict__ As,
    uint16_t* __restrict__ Y,
    int M,
    int N,
    int K,
    int lda,
    int as_stride_m,
    int as_stride_k
) {
    // Ping-pong LDS double buffer for X_fp8 and per-row activation scales As.
    // RDNA4 LDS has 32 banks x 4B = 128B per bank cycle. Padding each 128B row
    // by 16B to 144B preserves 16B alignment for ds_load_b128 while shifting
    // consecutive rows by 4 banks, eliminating LDS bank conflicts completely.
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B pad -> 0 bank conflicts on ds_load_b128
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    __shared__ uint8_t x_lds[2 * BUF_BYTES];
    __shared__ float as_lds[2][M_PAD];

    // Wave32 geometry: `half` (0 or 1) splits the 32 lanes into two 16-lane
    // halves required by gfx12 16x16x16 WMMA; `l16` (0..15) is the row/col index
    // within a 16x16 tile. `readfirstlane` forces wave_id into an SGPR so
    // uniform address math stays on the scalar unit (SALU).
    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;

    // Resolve this workgroup's M-slice (0..M_PAD or blockIdx.y * M_PAD).
    int m_base = MULTI_M ? (static_cast<int>(blockIdx.y) * M_PAD) : 0;
    int m_rem = M - m_base;
    if (m_rem <= 0) return;
    int m_lim = (m_rem < M_PAD) ? m_rem : M_PAD;

    // Resolve this wave's 16-column N-tile; out-of-bounds tail waves clamp to
    // tile 0 so they still participate safely in workgroup barriers and X loads.
    int ng = K >> 7;
    int n_tile = blockIdx.x * WAVES + wave_id;
    bool valid_n = (n_tile * 16 < N);
    int n_tile_safe = valid_n ? n_tile : 0;

    // Persistent FP32 accumulators across all K-groups (8 rows/lane per M-tile).
    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Cooperative global->LDS loader mapping for X[M_PAD, 128]:
    // Each row of 128 FP8 bytes = 8 x uint4 (16B each), so 8 consecutive threads
    // load one full row; all WAVES*32 threads cover WAVES*4 rows per pass.
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;

    // Each WMMA pair consumes a 32B K-chunk: half=0 reads bytes [0..15] and
    // half=1 reads bytes [16..31] in a single 16B ds_load_b128.
    int lds_rd_col = half * 16;
    const uint8_t* X_blk = X + (int64_t)m_base * lda;
    const float* As_blk = As + (int64_t)m_base * as_stride_m;

    // Prologue: load K-group g = 0 activations into LDS buffer 0 and prefetch
    // group-0 NF4 weights (w0_cur = K[0..63], w1_cur = K[64..127]) + BF16 scale.
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur = 0;
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < m_lim) {
                    v = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + x_col16);
                }
                *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if (tid < M_PAD) {
            as_lds[0][tid] = (tid < m_lim) ? As_blk[(int64_t)tid * as_stride_m] : 0.0f;
        }
        int64_t wg_idx = (int64_t)n_tile_safe * ng;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Main K-group loop (128 elements per iteration, software-pipelined via
    // register prefetching for g+1 while computing WMMA on g).
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);

        // Issue asynchronous global memory loads for group (g + 1) into
        // registers BEFORE running group g's WMMA math so DRAM latency overlaps
        // with matrix core execution. Explicit scalar variables x_n0..x_n7
        // guarantee register allocation (avoiding stack indexing in LLVM).
        uint4 x_n0 = {0u,0u,0u,0u}, x_n1 = {0u,0u,0u,0u}, x_n2 = {0u,0u,0u,0u}, x_n3 = {0u,0u,0u,0u};
        uint4 x_n4 = {0u,0u,0u,0u}, x_n5 = {0u,0u,0u,0u}, x_n6 = {0u,0u,0u,0u}, x_n7 = {0u,0u,0u,0u};
        float as_nxt_reg = 0.0f;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;

        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile_safe * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n0 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n1 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n2 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n3 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 4) { int mr = 4 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n4 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 5) { int mr = 5 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n5 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 6) { int mr = 6 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n6 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if constexpr (X_PASSES > 7) { int mr = 7 * ROWS_PER_PASS + x_row0; if (mr < m_lim) x_n7 = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * lda + k_group_n + x_col16); }
            if (tid < M_PAD) {
                as_nxt_reg = (tid < m_lim) ? As_blk[(int64_t)tid * as_stride_m + (int64_t)gn * as_stride_k] : 0.0f;
            }
        }

        // Convert this lane's BF16 weight scale (for output column l16) to FP32
        // and unpack all 8 x 8 = 64 NF4 weights for K-group g into FP8 registers
        // so they can be reused across all M_TILES activation tiles.
        const uint8_t* x_cur_ptr = x_lds + cur_buf * BUF_BYTES;
        float sw_f = __uint_as_float(static_cast<uint32_t>(sw_cur) << 16);

        i32x2 b0 = unpack_8x_nf4_to_fp8(w0_cur.x);
        i32x2 b1 = unpack_8x_nf4_to_fp8(w0_cur.y);
        i32x2 b2 = unpack_8x_nf4_to_fp8(w0_cur.z);
        i32x2 b3 = unpack_8x_nf4_to_fp8(w0_cur.w);
        i32x2 b4 = unpack_8x_nf4_to_fp8(w1_cur.x);
        i32x2 b5 = unpack_8x_nf4_to_fp8(w1_cur.y);
        i32x2 b6 = unpack_8x_nf4_to_fp8(w1_cur.z);
        i32x2 b7 = unpack_8x_nf4_to_fp8(w1_cur.w);

        // Compute 8 FP8 16x16x16 WMMAs (8 x 16 = 128 K elements) per M-tile.
        // Because all 128 K elements share a single weight scale `sw_f` and
        // per-row activation scale `as_lds`, we accumulate into a fresh group
        // accumulator `g_acc` and apply the combined scale once per K-group.
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* row_ptr = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            uint4 a;
            // Each 16B load fetches two 8B halves for a 32-element K-chunk:
            // half=0 reads [0..7] and [8..15], half=1 reads [16..23] and [24..31].
            // Offline weight packing matches this striped K order, allowing
            // single coalesced ds_load_b128 reads with zero bank conflicts.
            a = *reinterpret_cast<const uint4*>(row_ptr + 0);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g_acc);
            a = *reinterpret_cast<const uint4*>(row_ptr + 32);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b2, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b3, g_acc);
            a = *reinterpret_cast<const uint4*>(row_ptr + 64);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b4, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b5, g_acc);
            a = *reinterpret_cast<const uint4*>(row_ptr + 96);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b6, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b7, g_acc);

            // In gfx12 Wave32 WMMA, lane (half, l16) holds column l16 and the
            // 8 consecutive rows [mt*16 + half*8 .. mt*16 + half*8 + 7].
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sc = sw_f * as_lds[cur_buf][m_c_base + i];
                acc[mt][i] += g_acc[i] * sc;
            }
            // Compiler scheduling fence for M_TILES >= 3: pins acc[mt] so LLVM
            // finishes one M-tile before hoisting the next tile's g_acc/LDS
            // reads, preventing live-range overlap and VGPR spills.
            if constexpr (M_TILES >= 3) {
                float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
                float v4 = acc[mt][4], v5 = acc[mt][5], v6 = acc[mt][6], v7 = acc[mt][7];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                  "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                acc[mt] = {v0, v1, v2, v3, v4, v5, v6, v7};
            }
        }

        // Commit prefetched (g + 1) activations into the inactive LDS buffer,
        // advance weight registers, flip ping-pong buffer, and synchronize.
        if (has_nxt) {
            uint8_t* x_nxt_ptr = x_lds + nxt_buf * BUF_BYTES;
            if constexpr (X_PASSES > 0) { int mr = 0 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n0; }
            if constexpr (X_PASSES > 1) { int mr = 1 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n1; }
            if constexpr (X_PASSES > 2) { int mr = 2 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n2; }
            if constexpr (X_PASSES > 3) { int mr = 3 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n3; }
            if constexpr (X_PASSES > 4) { int mr = 4 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n4; }
            if constexpr (X_PASSES > 5) { int mr = 5 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n5; }
            if constexpr (X_PASSES > 6) { int mr = 6 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n6; }
            if constexpr (X_PASSES > 7) { int mr = 7 * ROWS_PER_PASS + x_row0; if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n7; }
            if (tid < M_PAD) {
                as_lds[nxt_buf][tid] = as_nxt_reg;
            }
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Epilogue: round FP32 accumulators to BF16 and scatter to row-major Y[M, N].
    if (!valid_n) return;
    int n_col = n_tile * 16 + l16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < m_lim) {
                Y[(int64_t)(m_base + mr) * N + n_col] = float_to_bf16_rn(acc[mt][i]);
            }
        }
    }
}

extern "C" {

// Host dispatcher for decode / general-M NF4-A8 WMMA GEMM.
// Selects the smallest M_TILES specialization (1..4) covering M to minimize
// VGPR usage and wasted work; for M > 64, enables MULTI_M tiling across grid.y.
// `waves` = 5 gives an exact 64-block grid for N=5120 (zero tail wave on 64 CUs).
int rdna4_nf4a8_gemm(
    const void* Wq,
    const void* Sw,
    const void* X,
    const void* As,
    void* Y,
    int M,
    int N,
    int K,
    int lda,
    int as_stride_m,
    int as_stride_k,
    int waves,
    hipStream_t stream
) {
    if (M <= 0 || (N & 15) != 0 || (K & 127) != 0) return -1;
    int n_tiles = N >> 4;
    int gx = (n_tiles + waves - 1) / waves;

    #define LAUNCH(MT, W, MM, GY) \
        nf4a8_g128_pp_gemm_kernel<MT, W, MM><<<dim3(gx, GY), W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
            reinterpret_cast<const uint8_t*>(X), reinterpret_cast<const float*>(As), \
            reinterpret_cast<uint16_t*>(Y), M, N, K, lda, as_stride_m, as_stride_k)

    #define DISPATCH_M(W) \
        if (M <= 16) { LAUNCH(1, W, false, 1); } \
        else if (M <= 32) { LAUNCH(2, W, false, 1); } \
        else if (M <= 48) { LAUNCH(3, W, false, 1); } \
        else if (M <= 64) { LAUNCH(4, W, false, 1); } \
        else { LAUNCH(4, W, true, (M + 63) >> 6); }

    if (waves == 4) { DISPATCH_M(4) }
    else if (waves == 5) { DISPATCH_M(5) }
    else { DISPATCH_M(8) }

    #undef DISPATCH_M
    #undef LAUNCH
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// Lightweight LDS-only workgroup barrier for RDNA4 (gfx12).
// Unlike __syncthreads(), `s_wait_dscnt 0` waits only for outstanding LDS
// (DS) operations without draining in-flight global memory prefetches.
__device__ __forceinline__ void c2_lds_barrier() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
}

// ============================================================================
// Kernel 2: 128x128 Direct NF4->FP8-WMMA Prefill GEMM (65 <= M <= 1024)
// ============================================================================
// Avoids materializing dequantized FP8 weights to HBM before calling rocBLAS
// on medium prefill chunks. Uses a 2D wave grid (WM=2 x WN=4 = 8 waves/block):
//   - Block tile: BM = WM*64 = 128 rows by BN = WN*32 = 128 cols.
//   - Each wave owns 4 M-tiles (64 rows) x 2 N-tiles (32 cols) = 8 accumulators,
//     giving high arithmetic intensity (reuse of unpacked weights across 4 M-tiles
//     and reuse of LDS activations across 2 N-tiles).
//   - Per-token activation scale `As[r]` is applied once in the epilogue
//     (prefill uses per-token FP8 quantization rather than per-group-128 As).
template <int WM, int WN, bool DBUF>
__global__ __launch_bounds__(WM * WN * 32, 2)
void nf4a8_prefill_2n_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint8_t* __restrict__ X,
    const float* __restrict__ As,
    uint16_t* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int WAVES = WM * WN;
    constexpr int BM = WM * 64;
    constexpr int BN = WN * 32;
    constexpr int LDS_STRIDE = 144; // 128B + 16B pad for bank-conflict-free ds_load_b128
    constexpr int BUF_BYTES = BM * LDS_STRIDE;

    __shared__ uint8_t x_lds[(DBUF ? 2 : 1) * BUF_BYTES];

    // Map each wave into a 2D (w_m, w_n) sub-tile of the 128x128 block output.
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int w_m = wid / WN;
    int w_n = wid - w_m * WN;
    int lane = tid & 31, half = lane >> 4, l16 = lane & 15;

    // Each wave computes two adjacent 16-col N-tiles: n_tile0 and n_tile0 + 1.
    int m_base = blockIdx.y * BM;
    int n_tile0 = blockIdx.x * (BN >> 4) + w_n * 2;
    if (m_base >= M) return;
    int m_lim = min(BM, M - m_base);
    int ng = K >> 7;

    // 4 M-tiles x 2 N-tiles = 8 FP32 accumulators (64 VGPRs/lane).
    f32x8 acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0] = {0,0,0,0,0,0,0,0};
        acc[mi][1] = {0,0,0,0,0,0,0,0};
    }

    // Cooperative global->LDS loader for [BM, 128] FP8 bytes (8 threads/row).
    constexpr int ROWS_PER_PASS = (WAVES * 32) / 8;
    constexpr int X_PASSES = BM / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;
    const uint8_t* X_blk = X + (int64_t)m_base * K;

    auto load_x_to_lds = [&](int g, int buf) {
        uint8_t* dst = x_lds + buf * BUF_BYTES;
        int kg_off = g << 7;
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            uint4 v = {0u, 0u, 0u, 0u};
            if (mr < m_lim) v = *reinterpret_cast<const uint4*>(X_blk + (int64_t)mr * K + kg_off + x_col16);
            *reinterpret_cast<uint4*>(dst + mr * LDS_STRIDE + x_col16) = v;
        }
    };

    // Clamp out-of-bounds N-tiles to 0 so non-temporal loads stay in range.
    int nt0_safe = (n_tile0 * 16 < N) ? n_tile0 : 0;
    int nt1_safe = ((n_tile0 + 1) * 16 < N) ? (n_tile0 + 1) : 0;

    if constexpr (DBUF) {
        load_x_to_lds(0, 0);
        c2_lds_barrier();
    }

    // Main K-group loop (single-buffered by default to fit 2 workgroups/CU
    // within RDNA4's 64 KB LDS budget: 128 * 144 = 18.4 KB/block).
    int cur_buf = 0;
    #pragma nounroll
    for (int g = 0; g < ng; ++g) {
        if constexpr (!DBUF) {
            load_x_to_lds(g, 0);
            c2_lds_barrier();
        }
        const uint8_t* x_cur = x_lds + cur_buf * BUF_BYTES + (w_m * 64) * LDS_STRIDE;

        // Stream NF4 weights + BF16 scales for both N-tiles of this wave.
        int64_t wg0 = (int64_t)nt0_safe * ng + g;
        int64_t wg1 = (int64_t)nt1_safe * ng + g;
        uint4 w0a = nt_load_u4(Wq + (wg0 * 2 + 0) * 32 + lane);
        uint4 w0b = nt_load_u4(Wq + (wg0 * 2 + 1) * 32 + lane);
        uint4 w1a = nt_load_u4(Wq + (wg1 * 2 + 0) * 32 + lane);
        uint4 w1b = nt_load_u4(Wq + (wg1 * 2 + 1) * 32 + lane);
        float sw0 = __uint_as_float((uint32_t)Sw[wg0 * 16 + l16] << 16);
        float sw1 = __uint_as_float((uint32_t)Sw[wg1 * 16 + l16] << 16);

        if constexpr (DBUF) {
            if (g + 1 < ng) load_x_to_lds(g + 1, cur_buf ^ 1);
        }

        // Group-local accumulators reset per K-group before applying sw0/sw1.
        f32x8 g_acc[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            g_acc[mi][0] = {0,0,0,0,0,0,0,0};
            g_acc[mi][1] = {0,0,0,0,0,0,0,0};
        }

        // First half of K-group (K[0..63]): unpack 4 K-slices for both N-tiles
        // and reuse the unpacked B operands across all 4 M-tiles.
        {
            i32x2 b0_0 = unpack_8x_nf4_to_fp8(w0a.x), b0_1 = unpack_8x_nf4_to_fp8(w0a.y);
            i32x2 b0_2 = unpack_8x_nf4_to_fp8(w0a.z), b0_3 = unpack_8x_nf4_to_fp8(w0a.w);
            i32x2 b1_0 = unpack_8x_nf4_to_fp8(w1a.x), b1_1 = unpack_8x_nf4_to_fp8(w1a.y);
            i32x2 b1_2 = unpack_8x_nf4_to_fp8(w1a.z), b1_3 = unpack_8x_nf4_to_fp8(w1a.w);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint8_t* rp = x_cur + (mi * 16 + l16) * LDS_STRIDE + lds_rd_col;
                uint4 a0 = *reinterpret_cast<const uint4*>(rp + 0);
                uint4 a1 = *reinterpret_cast<const uint4*>(rp + 32);
                i32x2 f0 = {(int)a0.x, (int)a0.y}, f1 = {(int)a0.z, (int)a0.w};
                i32x2 f2 = {(int)a1.x, (int)a1.y}, f3 = {(int)a1.z, (int)a1.w};
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f0, b0_0, g_acc[mi][0]);
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f1, b0_1, g_acc[mi][0]);
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f2, b0_2, g_acc[mi][0]);
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f3, b0_3, g_acc[mi][0]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f0, b1_0, g_acc[mi][1]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f1, b1_1, g_acc[mi][1]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f2, b1_2, g_acc[mi][1]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f3, b1_3, g_acc[mi][1]);
            }
        }
        // Prevent the scheduler from merging both halves' unpacked B registers,
        // keeping live B-fragment VGPRs halved (16 VGPRs instead of 32).
        __builtin_amdgcn_sched_barrier(0);
        // Second half of K-group (K[64..127]): unpack w0b/w1b and finish group.
        {
            i32x2 b0_4 = unpack_8x_nf4_to_fp8(w0b.x), b0_5 = unpack_8x_nf4_to_fp8(w0b.y);
            i32x2 b0_6 = unpack_8x_nf4_to_fp8(w0b.z), b0_7 = unpack_8x_nf4_to_fp8(w0b.w);
            i32x2 b1_4 = unpack_8x_nf4_to_fp8(w1b.x), b1_5 = unpack_8x_nf4_to_fp8(w1b.y);
            i32x2 b1_6 = unpack_8x_nf4_to_fp8(w1b.z), b1_7 = unpack_8x_nf4_to_fp8(w1b.w);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint8_t* rp = x_cur + (mi * 16 + l16) * LDS_STRIDE + lds_rd_col;
                uint4 a2 = *reinterpret_cast<const uint4*>(rp + 64);
                uint4 a3 = *reinterpret_cast<const uint4*>(rp + 96);
                i32x2 f4 = {(int)a2.x, (int)a2.y}, f5 = {(int)a2.z, (int)a2.w};
                i32x2 f6 = {(int)a3.x, (int)a3.y}, f7 = {(int)a3.z, (int)a3.w};
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f4, b0_4, g_acc[mi][0]);
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f5, b0_5, g_acc[mi][0]);
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f6, b0_6, g_acc[mi][0]);
                g_acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f7, b0_7, g_acc[mi][0]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f4, b1_4, g_acc[mi][1]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f5, b1_5, g_acc[mi][1]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f6, b1_6, g_acc[mi][1]);
                g_acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f7, b1_7, g_acc[mi][1]);
            }
        }
        // Fold per-group weight scales into persistent FP32 accumulators.
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[mi][0][e] = fmaf(g_acc[mi][0][e], sw0, acc[mi][0][e]);
                acc[mi][1][e] = fmaf(g_acc[mi][1][e], sw1, acc[mi][1][e]);
            }
        }
        // Ensure all waves finish reading x_lds before the next K-group overwrites it.
        if constexpr (DBUF) {
            cur_buf ^= 1;
            if (g + 1 < ng) c2_lds_barrier();
        } else {
            if (g + 1 < ng) c2_lds_barrier();
        }
    }

    // Epilogue: apply per-token FP32 activation scale As[r], convert to BF16,
    // and store both N-tile columns owned by this lane.
    int col0 = n_tile0 * 16 + l16;
    int col1 = (n_tile0 + 1) * 16 + l16;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r0 = m_base + w_m * 64 + mi * 16 + (half << 3);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int r = r0 + e;
            if (r < M) {
                float as_r = As[r];
                if (col0 < N) Y[(int64_t)r * N + col0] = float_to_bf16_rn(acc[mi][0][e] * as_r);
                if (col1 < N) Y[(int64_t)r * N + col1] = float_to_bf16_rn(acc[mi][1][e] * as_r);
            }
        }
    }
}

// Host dispatcher for the 128x128 direct NF4->FP8 prefill GEMM (8 waves = 256 threads).
extern "C" int rdna4_nf4a8_prefill_2n(
    const void* Wq, const void* Sw, const void* X, const void* As, void* Y,
    int M, int N, int K, int variant, hipStream_t stream
) {
    (void)variant;
    if (M <= 0 || (N & 15) != 0 || (K & 127) != 0) return -1;
    dim3 g((N + 127) / 128, (M + 127) / 128);
    nf4a8_prefill_2n_kernel<2, 4, false><<<g, 256, 0, stream>>>(
        (const uint4*)Wq, (const uint16_t*)Sw, (const uint8_t*)X, (const float*)As, (uint16_t*)Y, M, N, K);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// Kernel 3: Split-K=2 NF4-FP8 WMMA GEMM (M=33..64, N=5120 -> 160 blocks x 4 waves)
// ============================================================================
// For large-K / N=5120 layers like DFlash2 down_proj (17408->5120) and fc
// (25600->5120), a non-split 5-wave grid launches only 64 blocks (1 block/CU),
// leaving latency hiding thin. Splitting K into 2 halves with 4 waves/block
// spawns 80 x 2 = 160 blocks (2.5 blocks/CU) while staying at ~124 VGPRs (0
// spills) via on-the-fly NF4 unpacking and accumulator pinning.
template <int M_TILES, int WAVES>
__global__ __launch_bounds__(WAVES * 32, 3)
void nf4a8_splitk2_lds_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint8_t* __restrict__ X,
    const float* __restrict__ As,
    float* __restrict__ Part,
    int M, int N, int K
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144;
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    __shared__ uint8_t x_lds[2 * BUF_BYTES];
    __shared__ float as_lds[2][M_PAD];

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // Assign wave to its N-tile and split blockIdx.y (0 or 1) to its K-half.
    int n_tile = blockIdx.x * WAVES + wid;
    int valid_n = (n_tile * 16 < N);
    int n_safe = valid_n ? n_tile : 0;
    int sk = blockIdx.y;

    // Partition the K/128 groups evenly across the two split-K slices.
    int ng = K >> 7;
    int g_per = (ng + 1) >> 1;
    int g_beg = sk * g_per;
    int g_end = min(g_beg + g_per, ng);
    if (g_beg >= g_end) return;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: load the first K-group of this split (g_beg) into buffer 0.
    #pragma unroll
    for (int p = 0; p < X_PASSES; ++p) {
        int mr = p * ROWS_PER_PASS + x_row0;
        if (mr < M_PAD) {
            uint4 v = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + (g_beg << 7) + x_col16) : uint4{0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col16) = v;
        }
    }
    if (tid < M_PAD) as_lds[0][tid] = (tid < M) ? As[(int64_t)tid * ng + g_beg] : 0.0f;
    int64_t wg0 = (int64_t)n_safe * ng + g_beg;
    uint4 w0_cur = nt_load_u4(Wq + (wg0 * 2 + 0) * 32 + lane);
    uint4 w1_cur = nt_load_u4(Wq + (wg0 * 2 + 1) * 32 + lane);
    uint16_t sw_cur = Sw[wg0 * 16 + l16];
    __syncthreads();

    // Pipelined K-group loop over [g_beg, g_end).
    int cur_buf = 0;
    for (int g = g_beg; g < g_end; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < g_end);
        uint4 x_n[X_PASSES];
        float as_n = 0.0f;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        // Prefetch next K-group weights and activations while computing current group.
        if (has_nxt) {
            int gn = g + 1;
            int64_t wgn = (int64_t)n_safe * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wgn * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wgn * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wgn * 16 + l16];
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                x_n[p] = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + (gn << 7) + x_col16) : uint4{0u, 0u, 0u, 0u};
            }
            if (tid < M_PAD) as_n = (tid < M) ? As[(int64_t)tid * ng + gn] : 0.0f;
        }

        const uint8_t* xp_base = x_lds + cur_buf * BUF_BYTES;
        float sw_f = __uint_as_float(static_cast<uint32_t>(sw_cur) << 16);

        // Unpack NF4 weights on-the-fly inside the M_TILES loop instead of
        // holding all 8 unpacked i32x2 vectors (16 VGPRs) live simultaneously.
        // Paired with the inline asm accumulator pin below, this holds peak
        // VGPR usage under 128 so 3 workgroups/CU remain resident with 0 spills.
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* rp = xp_base + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 ga = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            uint4 a;
            a = *reinterpret_cast<const uint4*>(rp + 0);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w0_cur.x), ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w0_cur.y), ga);
            a = *reinterpret_cast<const uint4*>(rp + 32);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w0_cur.z), ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w0_cur.w), ga);
            a = *reinterpret_cast<const uint4*>(rp + 64);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w1_cur.x), ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w1_cur.y), ga);
            a = *reinterpret_cast<const uint4*>(rp + 96);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w1_cur.z), ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w1_cur.w), ga);

            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[mt][i] = fmaf(ga[i], sw_f * as_lds[cur_buf][m_c_base + i], acc[mt][i]);
            float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
            float v4 = acc[mt][4], v5 = acc[mt][5], v6 = acc[mt][6], v7 = acc[mt][7];
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                              "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
            acc[mt] = {v0, v1, v2, v3, v4, v5, v6, v7};
        }

        // Write prefetched next K-group activations to the alternate LDS buffer.
        if (has_nxt) {
            uint8_t* xn_base = x_lds + nxt_buf * BUF_BYTES;
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) *reinterpret_cast<uint4*>(xn_base + mr * LDS_STRIDE + x_col16) = x_n[p];
            }
            if (tid < M_PAD) as_lds[nxt_buf][tid] = as_n;
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Store FP32 partial results for split `sk` into Part[sk, M, N].
    if (!valid_n) return;
    int col = n_tile * 16 + l16;
    float* pb = Part + (int64_t)sk * M * N;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (m_c_base + i < M) pb[(int64_t)(m_c_base + i) * N + col] = acc[mt][i];
        }
    }
}

// Vectorized Split-K=2 reduction: sums the two FP32 partial buffers [2, M, N]
// 4 elements (float4 = 16B) per thread and packs 4 BF16 outputs as uint2 (8B).
__global__ __launch_bounds__(256, 4)
void nf4a8_splitk2_reduce_bf16_kernel(
    const float* __restrict__ Part,
    uint16_t* __restrict__ Y,
    int M, int N
) {
    int64_t tot4 = ((int64_t)M * N) >> 2;
    int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= tot4) return;
    float4 a = reinterpret_cast<const float4*>(Part)[idx];
    float4 b = reinterpret_cast<const float4*>(Part + (int64_t)M * N)[idx];
    uint2 out;
    out.x = static_cast<uint32_t>(float_to_bf16_rn(a.x + b.x))
          | (static_cast<uint32_t>(float_to_bf16_rn(a.y + b.y)) << 16);
    out.y = static_cast<uint32_t>(float_to_bf16_rn(a.z + b.z))
          | (static_cast<uint32_t>(float_to_bf16_rn(a.w + b.w)) << 16);
    reinterpret_cast<uint2*>(Y)[idx] = out;
}

extern "C" {

// Host dispatcher producing only the [2, M, N] FP32 Split-K partials.
// Used when a fused downstream consumer (such as splitk2_reduce_conv_t2_add_rms_5120)
// reads the partials straight from L2 without a BF16 round-trip.
int rdna4_nf4a8_gemm_splitk2_partials(
    const void* Wq, const void* Sw, const void* X, const void* As, void* Part,
    int M, int N, int K, hipStream_t stream
) {
    if (M <= 32 || M > 64 || (N & 15) != 0 || (K & 255) != 0) return -1;
    int gx = (N + 63) >> 6;
    dim3 grid(gx, 2);
    if (M <= 48) {
        nf4a8_splitk2_lds_kernel<3, 4><<<grid, 128, 0, stream>>>(
            (const uint4*)Wq, (const uint16_t*)Sw, (const uint8_t*)X, (const float*)As, (float*)Part, M, N, K);
    } else {
        nf4a8_splitk2_lds_kernel<4, 4><<<grid, 128, 0, stream>>>(
            (const uint4*)Wq, (const uint16_t*)Sw, (const uint8_t*)X, (const float*)As, (float*)Part, M, N, K);
    }
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher running Split-K=2 GEMM followed by BF16 reduction into Y[M, N].
int rdna4_nf4a8_gemm_splitk2_bf16(
    const void* Wq, const void* Sw, const void* X, const void* As, void* Part, void* Y,
    int M, int N, int K, hipStream_t stream
) {
    int rc = rdna4_nf4a8_gemm_splitk2_partials(Wq, Sw, X, As, Part, M, N, K, stream);
    if (rc != 0) return rc;
    int blocks = (((M * N) >> 2) + 255) >> 8;
    nf4a8_splitk2_reduce_bf16_kernel<<<blocks, 256, 0, stream>>>((const float*)Part, (uint16_t*)Y, M, N);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
