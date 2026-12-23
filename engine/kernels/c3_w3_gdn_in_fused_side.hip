// =============================================================================
// c3_w3_gdn_in_fused_side.hip - Fused W3Rot-SB / W3-INT3 gdn_in_proj + BF16 Side Rows
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Fused input projection for the 48 Gated DeltaNet (GDN) layers in Qwen3.8-27B
// during decode (in_proj_qkvz 16384x5120 in W3Rot-SB or W3-INT3 paired with
// in_proj_ba 96x5120 in unquantized BF16, M <= 32 on FP8-GEMV while M=33..64
// uses W3A4). Stock Paiton runs these as two separate kernels per layer (96
// launches/step), reading the same FP8 activation tensor X twice from memory.
// A naive fusion also needed 28.7 KB of LDS per workgroup for the side
// reduction, capping occupancy across all 128+ W3 blocks, and a ternary
// W3Rot-SB parity unpack pushed register usage to 135 VGPRs (> 128 cliff).
//
// Merging both projections into one zero-spill kernel removes 48 launches/step
// and avoids reading X twice:
//   - Shrinks side_red LDS from 28.7 KB to 7 KB (reducing one M-tile at a time)
//     so multi-workgroup CU occupancy stays high across the full grid.
//   - Uses branchless W3Rot-SB LUT selection (__builtin_amdgcn_sbfe + v_bfi_b32)
//     and late weight prefetching in rdna4_w3sb_gdn_in_fused_side, dropping
//     M <= 16 from 135 to 97 VGPRs with zero spills.
//   - mode=0: Direct-L1 separate side blocks (M <= 16, M=33..48).
//   - mode=1: Ping-pong LDS separate side blocks (M=17..32).
//   - mode=2: Ping-pong LDS inline side (blocks 0..5 run side then W3, giving
//     an exact 128-block = 2x64 CU grid with zero tail wave at M=49..64).
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector types matching RDNA4 Wave32 WMMA operands and accumulators:
//   - i32x2  (64 bits): 8 packed OCP FP8 E4M3FN elements (one A or B operand for
//     16x16x16 FP8 WMMA per lane).
//   - bf16x8 (128 bits): 8 packed BF16 elements (one A or B operand for
//     16x16x16 BF16 WMMA per lane).
//   - f32x8  (256 bits): 8 FP32 accumulator registers owned by each lane in a
//     16x16 output tile (half=0 owns rows 0..7, half=1 owns rows 8..15).
typedef int    i32x2  __attribute__((ext_vector_type(2)));
typedef __bf16 bf16_t;
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));

// -----------------------------------------------------------------------------
// Standard W3-INT3 3-bit -> OCP FP8 E4M3FN table lookup (4 weights in 1 cycle).
// Each byte of `sel` holds a 3-bit code q in [0..7]. RDNA4's `v_perm_b32`
// treats the 8-byte pair {LUT_HI, LUT_LO} as an 8-entry byte LUT and maps
// q -> (q - 4) in {-4, -3, -2, -1, 0, +1, +2, +3} encoded as OCP FP8 E4M3FN:
//   LUT_LO bytes [0..3]: 0xC8 (-4.0), 0xC4 (-3.0), 0xC0 (-2.0), 0xB8 (-1.0)
//   LUT_HI bytes [4..7]: 0x00 ( 0.0), 0x38 (+1.0), 0x40 (+2.0), 0x44 (+3.0)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t perm_w3_to_fp8(uint32_t sel) {
    constexpr uint32_t LUT_LO = 0xB8C0C4C8u;
    constexpr uint32_t LUT_HI = 0x44403800u;
    return __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel);
}

// -----------------------------------------------------------------------------
// Branchless W3Rot-SB parity codebook selector (even vs. odd FP8 LUT).
// W3Rot-SB doubles the effective resolution of 3-bit weights by assigning each
// 8-element K-subblock a 1-bit parity flag packed in `sm`:
//   - parity = 0 (even codebook): 2*(q - 4)     in {-8, -6, -4, -2,  0, +2, +4, +6}
//   - parity = 1 (odd  codebook): 2*(q - 4) + 1 in {-7, -5, -3, -1, +1, +3, +5, +7}
// Extracting the bit with signed bit-field extract (`v_bfe_i32`, width=1)
// sign-extends 0 -> 0x00000000 and 1 -> 0xFFFFFFFF, allowing the ternary mux
// to compile into two 1-cycle `v_bfi_b32` instructions with zero VCC pressure
// (avoiding the 128-VGPR occupancy cliff on RDNA4).
// -----------------------------------------------------------------------------
__device__ __forceinline__ void select_w3sb_lut(uint32_t sm, int bit_pos, uint32_t& lo, uint32_t& hi) {
    constexpr uint32_t EVEN_LO = 0xC0C8CCD0u; // FP8 E4M3FN: {-8, -6, -4, -2}
    constexpr uint32_t EVEN_HI = 0x4C484000u; // FP8 E4M3FN: { 0, +2, +4, +6}
    constexpr uint32_t ODD_LO  = 0xB8C4CACEu; // FP8 E4M3FN: {-7, -5, -3, -1}
    constexpr uint32_t ODD_HI  = 0x4E4A4438u; // FP8 E4M3FN: {+1, +3, +5, +7}
    uint32_t m = static_cast<uint32_t>(__builtin_amdgcn_sbfe(static_cast<int>(sm), bit_pos, 1));
    lo = (m & ODD_LO) | (~m & EVEN_LO);
    hi = (m & ODD_HI) | (~m & EVEN_HI);
}

// -----------------------------------------------------------------------------
// Streaming 3-bit W3Rot-SB unpacker for one K=32 pair (two 16x16x16 WMMA B tiles).
// Within a 128-K group, each lane holds 6 uint32 words (w0..w5 = 192 bits = 64
// 3-bit weights, 8 subblocks of 8 weights). Each byte of w0..w5 packs 3-bit
// codes with zero wasted bits:
//   - bits [2:0] of w0..w5 -> subblocks 0, 1, 2 (pairs 0 and 1.lo)
//   - bits [5:3] of w0..w5 -> subblocks 3, 4, 5 (pairs 1.hi and 2)
//   - bits [7:6] of w0..w3 (low 2 bits) + bits [6]/[7] of w4..w5 (MSB) -> pair 3
// `sm` is already pre-shifted by `half * 2` so bit `4*pair` and `4*pair + 1`
// index the two 8-element K-subblocks owned by this lane-half:
//   - half=0 covers K[32*pair +  0.. 7] (b0) and K[32*pair +  8..15] (b1)
//   - half=1 covers K[32*pair + 16..23] (b0) and K[32*pair + 24..31] (b1)
// Unpacking just 1 pair (4 VGPRs: b0, b1) at a time keeps live VGPRs minimal.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void unpack_w3sb_pair(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    uint32_t sm, int pair, i32x2& b0, i32x2& b1
) {
    constexpr uint32_t M7 = 0x07070707u; // 3-bit mask per byte
    constexpr uint32_t M3 = 0x03030303u; // low-2-bit mask per byte (for split pair 3)
    constexpr uint32_t M4 = 0x04040404u; // MSB (bit 2) mask per byte (for split pair 3)
    uint32_t lo0, hi0, lo1, hi1;
    // Select even/odd FP8 lookup tables for the two 8-element K-subblocks.
    select_w3sb_lut(sm, 4 * pair, lo0, hi0);
    select_w3sb_lut(sm, 4 * pair + 1, lo1, hi1);
    if (pair == 0) {
        // Subblocks 0 and 1: bits [2:0] of w0..w3.
        b0 = {static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w0 & M7)),        static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w1 & M7))};
        b1 = {static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, w2 & M7)),        static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, w3 & M7))};
    } else if (pair == 1) {
        // Subblock 2: bits [2:0] of w4..w5; subblock 3: bits [5:3] of w0..w1.
        b0 = {static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w4 & M7)),        static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w5 & M7))};
        b1 = {static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w0 >> 3) & M7)), static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w1 >> 3) & M7))};
    } else if (pair == 2) {
        // Subblocks 4 and 5: bits [5:3] of w2..w5.
        b0 = {static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, (w2 >> 3) & M7)), static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, (w3 >> 3) & M7))};
        b1 = {static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w4 >> 3) & M7)), static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w5 >> 3) & M7))};
    } else {
        // Subblocks 6 and 7: reassemble low 2 bits from w0..w3[7:6] with MSB from w4..w5[6..7].
        b0 = {
            static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, ((w0 >> 6) & M3) | ((w4 >> 4) & M4))),
            static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, ((w1 >> 6) & M3) | ((w4 >> 5) & M4))),
        };
        b1 = {
            static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, ((w2 >> 6) & M3) | ((w5 >> 4) & M4))),
            static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, ((w3 >> 6) & M3) | ((w5 >> 5) & M4))),
        };
    }
}

// -----------------------------------------------------------------------------
// Streaming 3-bit W3-INT3 unpacker for one K=32 pair (fixed codebook {-4..+3}).
// Same bit layout in w0..w5 as `unpack_w3sb_pair`, without parity LUT switching.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void unpack_w3_pair(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    int pair, i32x2& b0, i32x2& b1
) {
    constexpr uint32_t M7 = 0x07070707u;
    constexpr uint32_t M3 = 0x03030303u;
    constexpr uint32_t M4 = 0x04040404u;
    if (pair == 0) {
        b0 = {static_cast<int>(perm_w3_to_fp8(w0 & M7)),        static_cast<int>(perm_w3_to_fp8(w1 & M7))};
        b1 = {static_cast<int>(perm_w3_to_fp8(w2 & M7)),        static_cast<int>(perm_w3_to_fp8(w3 & M7))};
    } else if (pair == 1) {
        b0 = {static_cast<int>(perm_w3_to_fp8(w4 & M7)),        static_cast<int>(perm_w3_to_fp8(w5 & M7))};
        b1 = {static_cast<int>(perm_w3_to_fp8((w0 >> 3) & M7)), static_cast<int>(perm_w3_to_fp8((w1 >> 3) & M7))};
    } else if (pair == 2) {
        b0 = {static_cast<int>(perm_w3_to_fp8((w2 >> 3) & M7)), static_cast<int>(perm_w3_to_fp8((w3 >> 3) & M7))};
        b1 = {static_cast<int>(perm_w3_to_fp8((w4 >> 3) & M7)), static_cast<int>(perm_w3_to_fp8((w5 >> 3) & M7))};
    } else {
        b0 = {
            static_cast<int>(perm_w3_to_fp8(((w0 >> 6) & M3) | ((w4 >> 4) & M4))),
            static_cast<int>(perm_w3_to_fp8(((w1 >> 6) & M3) | ((w4 >> 5) & M4))),
        };
        b1 = {
            static_cast<int>(perm_w3_to_fp8(((w2 >> 6) & M3) | ((w5 >> 4) & M4))),
            static_cast<int>(perm_w3_to_fp8(((w3 >> 6) & M3) | ((w5 >> 5) & M4))),
        };
    }
}

// -----------------------------------------------------------------------------
// Non-temporal 128-bit load (`global_load_b128` with streaming/bypass hint).
// Large weight matrices (`Wk`, `Side`) are streamed once per decode step with
// zero temporal reuse across blocks; bypassing L1/L2 prevents weights from
// evicting the hot FP8 activation matrix `X` out of L1/L2 cache.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    uint4 v;
    v.x = __builtin_nontemporal_load(p + 0);
    v.y = __builtin_nontemporal_load(p + 1);
    v.z = __builtin_nontemporal_load(p + 2);
    v.w = __builtin_nontemporal_load(p + 3);
    return v;
}

// IEEE-754 round-to-nearest-even conversion from FP32 to BF16.
// Adds 0x7FFF + bit[16] (tie-to-even bias) before shifting right by 16.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Named workgroup barrier wrapper for LDS staging and cross-wave reductions.
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// -----------------------------------------------------------------------------
// Convert 8 packed OCP FP8 E4M3FN activations (`uint2`, 8 bytes) into a
// `bf16x8` WMMA A-fragment for the unquantized BF16 side projection (`Side`).
// Since every FP8 E4M3FN value has only 3 mantissa bits (well within BF16's 7
// mantissa bits), converting FP8 -> FP32 via hardware `v_cvt_f32_fp8` and
// truncating the low 16 zero bits of FP32 yields an exact BF16 conversion.
// -----------------------------------------------------------------------------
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
    // Pack pairs of upper 16-bit BF16 halves into four 32-bit words.
    p[0] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
    p[1] = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
    p[2] = (__float_as_uint(f4) >> 16) | (__float_as_uint(f5) & 0xFFFF0000u);
    p[3] = (__float_as_uint(f6) >> 16) | (__float_as_uint(f7) & 0xFFFF0000u);
    bf16x8 out;
    __builtin_memcpy(&out, p, sizeof(out));
    return out;
}

// =============================================================================
// Fused GDN Input Projection Kernel: W3 main (N=16384) + BF16 side (Ns=96)
// =============================================================================
// Template parameters:
//   - M_TILES:     ceil(M / 16), 1..4 (covers decode batch sizes M = 1..64).
//   - WAVES:       Wave32 count per workgroup (4 or 8). Each wave computes one
//                  16-column N-tile on the main W3 path, or a K-slice on the
//                  side BF16 path.
//   - USE_LDS:     When true, cooperatively stages 128-K slices of X into
//                  ping-pong LDS so all WAVES share X with 1x global read per
//                  workgroup. When false, reads X directly from L1 cache.
//   - INLINE_SIDE: When false, blocks [0 .. n_side_blocks-1] execute ONLY the
//                  BF16 side projection and return, while blocks >= n_side_blocks
//                  run the W3 main projection. When true, blocks [0 .. 5] run
//                  the tiny BF16 side first and then fall through to also run
//                  their assigned W3 main block (producing an exact 128-block
//                  = 2x64 CU grid with zero tail wave at N=16384, WAVES=8).
//   - IS_W3SB:     false = W3-INT3 (per-g128 BF16 scales in Sk),
//                  true  = W3Rot-SB (per-subblock parity bits in Sk + per-row Hr).
// =============================================================================
template <int M_TILES, int WAVES, bool USE_LDS, bool INLINE_SIDE, bool IS_W3SB = false>
__global__ __launch_bounds__(WAVES * 32, 2)
void w3_gdn_in_fused_side_kernel(
    const uint4* __restrict__ Wk,      // [N/16, K/256, 3, 32] uint4
    const uint32_t* __restrict__ Sk,   // [N/16, K/256, 16] uint32
    const float* __restrict__ Hr,      // [N] float32 (only used when IS_W3SB)
    const uint16_t* __restrict__ Side, // [Ns, K] BF16
    const uint8_t* __restrict__ X,     // [M, K] FP8 E4M3FN
    const float* __restrict__ Xs,      // [M] per-row FP8 scale
    uint16_t* __restrict__ Y,          // [M, ldc] BF16 (ldc = N + Ns)
    int64_t ldc,
    int M,
    int N,
    int Ns,
    int K,
    int n_side_blocks                  // (Ns + 15) / 16 = 6
) {
    constexpr int M_PAD = M_TILES * 16;
    // 128 bytes per K-group + 16-byte skew (4 LDS banks) eliminates 16-way bank
    // conflicts when lanes l16=0..15 read the same column across 16 rows.
    constexpr int LDS_STRIDE = 144;
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Shared memory is aliased across the side reduction and the main X staging
    // because a workgroup finishes the side phase before touching `x_lds`.
    __shared__ union {
        uint8_t x_lds[USE_LDS ? (2 * BUF_BYTES) : 16];
        // 1 MT at a time -> (WAVES - 1) * 256 floats (max 7 KB vs 28.7 KB!)
        float side_red[(WAVES > 1 ? (WAVES - 1) : 1) * 256];
    } smem;

    // Wave32 geometry: `wave_id` is uniform across the wave (forced to SGPR via
    // readfirstlane); `half` (0/1) splits the 32 lanes into two 16-lane halves;
    // `l16` (0..15) selects row/col index within each 16x16 WMMA tile.
    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // =========================================================================
    // Phase 1 (blocks 0 .. n_side_blocks - 1): Unquantized BF16 side projection
    // =========================================================================
    // Computes in_proj_ba (Ns=96, K=5120 -> 6 tiles of 16 columns) by splitting
    // K=5120 (320 K=16 tiles) evenly across all WAVES in the workgroup, then
    // reducing wave partials through the compact 1-MT `smem.side_red` buffer.
    if (static_cast<int>(blockIdx.x) < n_side_blocks) {
        int s_tile = static_cast<int>(blockIdx.x);
        int s_col = s_tile * 16 + l16;
        int s_safe = (s_col < Ns) ? s_col : 0;

        // Partition the K/16 = 320 BF16 WMMA steps across `WAVES` waves.
        int n_k16 = K >> 4;
        int k_per = (n_k16 + WAVES - 1) / WAVES;
        int k0 = wave_id * k_per;
        int k1 = k0 + k_per;
        if (k1 > n_k16) k1 = n_k16;

        f32x8 acc[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        // Precompute per-M-tile pointers into FP8 X. For 16x16x16 BF16 WMMA,
        // half=0 holds K[0..7] and half=1 holds K[8..15] (8 bytes each in FP8).
        const uint8_t* x_row[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = mt * 16 + l16;
            if (r >= M) r = M - 1;
            x_row[mt] = X + (int64_t)r * K + half * 8;
        }

        // Double-buffered K-loop: prefetch next 16-byte BF16 weight chunk (`b_nxt`)
        // while converting FP8 X -> BF16 and issuing BF16 WMMA across all M_TILES.
        const uint16_t* s_row = Side + (int64_t)s_safe * K + half * 8;
        if (k0 < k1) {
            uint4 b_cur = nt_load_u4(reinterpret_cast<const uint4*>(s_row + (k0 << 4)));
            for (int kt = k0; kt < k1; ++kt) {
                uint4 b_nxt;
                if (kt + 1 < k1) {
                    b_nxt = nt_load_u4(reinterpret_cast<const uint4*>(s_row + ((kt + 1) << 4)));
                }
                bf16x8 b_frag;
                __builtin_memcpy(&b_frag, &b_cur, sizeof(b_frag));
                int k_off = kt << 4;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint2 xv = *reinterpret_cast<const uint2*>(x_row[mt] + k_off);
                    bf16x8 a_frag = fp8x8_to_bf16x8(xv);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc[mt]);
                }
                b_cur = b_nxt;
            }
        }

        // Cross-wave K-reduction for side columns, one M-tile at a time to cap
        // LDS usage at (WAVES - 1) * 1 KB (<= 7 KB). Wave 0 sums all wave
        // partials, applies per-row FP8 dequant scale `Xs[mr]`, and stores BF16
        // into columns [N .. N + Ns - 1] of Y.
        int out_col = N + s_col;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if constexpr (WAVES > 1) {
                if (wave_id > 0) {
                    int w_off = (wave_id - 1) * 256;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        smem.side_red[w_off + i * 32 + lane] = acc[mt][i];
                    }
                }
                lds_barrier();
                if (wave_id == 0 && s_col < Ns) {
                    int m_c_base = mt * 16 + (half << 3);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int mr = m_c_base + i;
                        if (mr < M) {
                            float v = acc[mt][i];
                            #pragma unroll
                            for (int w = 1; w < WAVES; ++w) {
                                v += smem.side_red[(w - 1) * 256 + i * 32 + lane];
                            }
                            Y[(int64_t)mr * ldc + out_col] = f32_to_bf16_rn(v * Xs[mr]);
                        }
                    }
                }
                lds_barrier();
            } else if (s_col < Ns) {
                int m_c_base = mt * 16 + (half << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int mr = m_c_base + i;
                    if (mr < M) {
                        Y[(int64_t)mr * ldc + out_col] = f32_to_bf16_rn(acc[mt][i] * Xs[mr]);
                    }
                }
            }
        }
        // In separate-side modes (mode 0/1), side blocks finish here.
        // In inline-side mode (mode 2), blocks 0..5 fall through to run W3 too.
        if constexpr (!INLINE_SIDE) return;
    }

    // =========================================================================
    // Phase 2: Main W3-INT3 / W3Rot-SB projection (in_proj_qkvz, N=16384, K=5120)
    // =========================================================================
    // Each wave owns one 16-column N-tile (`n_tile`). A 256-K supergroup holds
    // 96 uint4s (3 per lane across 32 lanes) in `Wk` and 16 uint32s (1 per
    // output column `l16`) in `Sk`.
    int main_bx = INLINE_SIDE ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) - n_side_blocks);
    int n_tile = main_bx * WAVES + wave_id;
    bool valid_n = (n_tile * 16 < N);
    int n_tile_safe = valid_n ? n_tile : 0;

    int n_super = K >> 8; // K / 256 = 20 supergroups for K=5120
    int64_t base_sg = (int64_t)n_tile_safe * n_super;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Direct-L1 X pointers (when !USE_LDS): half=0 starts at K+0, half=1 starts
    // at K+16 so each lane reads a single coalesced 16-byte `uint4` covering two
    // 8-element K-subblocks per `pair` (stride 32 bytes/pair).
    const uint8_t* x_row[M_TILES];
    if constexpr (!USE_LDS) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = mt * 16 + l16;
            if (r >= M) r = M - 1;
            x_row[mt] = X + (int64_t)r * K + half * 16;
        }
    }

    // Cooperative LDS loader geometry (when USE_LDS): 8 threads per row load
    // 8 * 16B = 128B (one K-group), so `WAVES * 32` threads load `WAVES * 4`
    // rows per pass across `X_PASSES` passes.
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: prefetch supergroup 0 weights (3 non-temporal uint4s + 1 Sk word)
    // and stage group 0 (K[0..127]) of X into LDS buffer 0 if USE_LDS is enabled.
    uint4 c0_cur = nt_load_u4(wk_ptr + 0);
    uint4 c1_cur = nt_load_u4(wk_ptr + 32);
    uint4 c2_cur = nt_load_u4(wk_ptr + 64);
    uint32_t sk_cur = sk_ptr[0];

    if constexpr (USE_LDS) {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < M) v = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + x_col16);
                *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        lds_barrier();
    }

    // -------------------------------------------------------------------------
    // Main K-supergroup loop: each iteration processes 256 K-elements as two
    // 128-K groups (group 0: c0.xyzw + c1.xy; group 1: c1.zw + c2.xyzw).
    // -------------------------------------------------------------------------
    for (int sg = 0; sg < n_super; ++sg) {
        int k_off = sg << 8;

        // Overlap global load of X group 1 (K[128..255]) into registers while
        // the tensor cores compute group 0 from LDS buffer 0.
        uint4 x_g1_reg[X_PASSES];
        if constexpr (USE_LDS) {
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M) x_g1_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_off + 128 + x_col16);
                else x_g1_reg[p] = {0u, 0u, 0u, 0u};
            }
        }

        uint4 c0_nxt, c1_nxt, c2_nxt;
        uint32_t sk_nxt = 0;
        bool has_nxt = (sg + 1 < n_super);

        // --- Group 0 (K[0..127]): 4 pairs x 2 FP8 WMMAs = 8 WMMAs per M-tile ---
        if constexpr (IS_W3SB) {
            // Low 16 bits of sk_cur hold group-0 parity bits (shifted by half*2
            // so half=0 reads even-pair subblocks and half=1 reads odd-pair ones).
            // W3Rot-SB has no per-group scale, so WMMA accumulates directly into `acc`.
            uint32_t sm0 = (sk_cur & 0xFFFFu) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, sm0, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS ? (smem.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32) : (x_row[mt] + k_off + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc[mt]);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc[mt]);
                }
            }
            // Late weight prefetch on W3Rot-SB (!USE_LDS): waiting until after
            // group 0 kills c0_cur..c1_cur.xy early and keeps live VGPRs under
            // the 128-VGPR cliff (97 VGPRs at M <= 16), while group 1's 8 WMMAs
            // still hide DRAM latency for supergroup `sg + 1`.
            if constexpr (!USE_LDS) {
                if (has_nxt) {
                    const uint4* wk_n = wk_ptr + (int64_t)(sg + 1) * 96;
                    c0_nxt = nt_load_u4(wk_n + 0);
                    c1_nxt = nt_load_u4(wk_n + 32);
                    c2_nxt = nt_load_u4(wk_n + 64);
                    sk_nxt = sk_ptr[(int64_t)(sg + 1) * 16];
                }
            }
        } else {
            // Standard W3-INT3: early weight prefetch when !USE_LDS, then decode
            // group-0 BF16 scale `s0` from low 16 bits of `sk_cur` and scale
            // the per-group accumulator `ga` into `acc`.
            if constexpr (!USE_LDS) {
                if (has_nxt) {
                    const uint4* wk_n = wk_ptr + (int64_t)(sg + 1) * 96;
                    c0_nxt = nt_load_u4(wk_n + 0);
                    c1_nxt = nt_load_u4(wk_n + 32);
                    c2_nxt = nt_load_u4(wk_n + 64);
                    sk_nxt = sk_ptr[(int64_t)(sg + 1) * 16];
                }
            }
            float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
            if constexpr (M_TILES <= 2) {
                // Pair-outer loop: unpack each weight pair once and reuse across
                // M_TILES <= 2 (holds <= 16 extra VGPRs for `ga[M_TILES]`).
                f32x8 ga[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 b0, b1;
                    unpack_w3_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, pair, b0, b1);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint8_t* xp = USE_LDS ? (smem.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32) : (x_row[mt] + k_off + pair * 32);
                        uint4 a = *reinterpret_cast<const uint4*>(xp);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += ga[mt][i] * s0;
            } else {
                // M_TILES >= 3: mt-outer loop uses a single 8-VGPR temporary `g`
                // instead of `M_TILES * 8` VGPRs, trading minor re-unpacking for
                // zero register spills.
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    f32x8 g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const uint8_t* xp = USE_LDS ? (smem.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col) : (x_row[mt] + k_off);
                    #pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        i32x2 b0, b1;
                        unpack_w3_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, pair, b0, b1);
                        uint4 a = *reinterpret_cast<const uint4*>(xp + pair * 32);
                        g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g);
                        g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += g[i] * s0;
                }
            }
        }

        // Ping-pong LDS swap: commit preloaded X group 1 into LDS buffer 1,
        // synchronize, and issue both next-supergroup weight prefetch and X
        // group-0 prefetch so they overlap with group-1 WMMA execution.
        uint4 x_g0_reg[X_PASSES];
        if constexpr (USE_LDS) {
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) *reinterpret_cast<uint4*>(smem.x_lds + BUF_BYTES + mr * LDS_STRIDE + x_col16) = x_g1_reg[p];
            }
            lds_barrier();
            if (has_nxt) {
                const uint4* wk_n = wk_ptr + (int64_t)(sg + 1) * 96;
                c0_nxt = nt_load_u4(wk_n + 0);
                c1_nxt = nt_load_u4(wk_n + 32);
                c2_nxt = nt_load_u4(wk_n + 64);
                sk_nxt = sk_ptr[(int64_t)(sg + 1) * 16];
                int k_nxt = (sg + 1) << 8;
                #pragma unroll
                for (int p = 0; p < X_PASSES; ++p) {
                    int mr = p * ROWS_PER_PASS + x_row0;
                    if (mr < M) x_g0_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_nxt + x_col16);
                    else x_g0_reg[p] = {0u, 0u, 0u, 0u};
                }
            }
        }

        // --- Group 1 (K[128..255]): same structure using high 16 bits of sk_cur ---
        if constexpr (IS_W3SB) {
            uint32_t sm1 = (sk_cur >> 16) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, sm1, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS ? (smem.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32) : (x_row[mt] + k_off + 128 + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc[mt]);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc[mt]);
                }
            }
        } else {
            // High 16 bits of sk_cur are already aligned as the upper half of FP32 BF16 scale s1.
            float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);
            if constexpr (M_TILES <= 2) {
                f32x8 ga[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 b0, b1;
                    unpack_w3_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, pair, b0, b1);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint8_t* xp = USE_LDS ? (smem.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32) : (x_row[mt] + k_off + 128 + pair * 32);
                        uint4 a = *reinterpret_cast<const uint4*>(xp);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += ga[mt][i] * s1;
            } else {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    f32x8 g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const uint8_t* xp = USE_LDS ? (smem.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col) : (x_row[mt] + k_off + 128);
                    #pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        i32x2 b0, b1;
                        unpack_w3_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, pair, b0, b1);
                        uint4 a = *reinterpret_cast<const uint4*>(xp + pair * 32);
                        g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g);
                        g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += g[i] * s1;
                }
            }
        }

        // Advance pipeline to supergroup `sg + 1`: write prefetched X group 0
        // into LDS buffer 0 and rotate prefetched weight registers into `*_cur`.
        if (has_nxt) {
            if constexpr (USE_LDS) {
                #pragma unroll
                for (int p = 0; p < X_PASSES; ++p) {
                    int mr = p * ROWS_PER_PASS + x_row0;
                    if (mr < M_PAD) *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = x_g0_reg[p];
                }
                lds_barrier();
            }
            c0_cur = c0_nxt; c1_cur = c1_nxt; c2_cur = c2_nxt; sk_cur = sk_nxt;
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue: apply per-row FP8 activation scale `Xs[mr]` (and per-column
    // W3Rot-SB scale `Hr[col]` when IS_W3SB), round to BF16, and store into
    // columns [0 .. N - 1] of Y. Each lane writes 8 rows of its own column `col`.
    // -------------------------------------------------------------------------
    if (!valid_n) return;
    int col = n_tile * 16 + l16;
    float hr_val = IS_W3SB ? Hr[col] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) {
                Y[(int64_t)mr * ldc + col] = f32_to_bf16_rn(acc[mt][i] * (IS_W3SB ? (hr_val * Xs[mr]) : Xs[mr]));
            }
        }
    }
}

extern "C" {

// -----------------------------------------------------------------------------
// Host dispatcher for W3-INT3 fused GDN input projection + BF16 side rows.
// Validates alignment (N % 16 == 0, K % 256 == 0) and selects the template
// specialization for (mode, waves, M_TILES = ceil(M/16)).
// mode: 0 = direct-L1 sep side, 1 = ping-pong LDS sep side, 2 = ping-pong LDS inline side (0-tail 128 blk!)
// -----------------------------------------------------------------------------
int rdna4_w3_gdn_in_fused_side(
    const void* Wk,
    const void* Sk,
    const void* Side_bf16,
    const void* X_fp8,
    const void* X_scale,
    void* Y_bf16,
    int64_t ldc,
    int M,
    int N,
    int Ns,
    int K,
    int waves,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (N & 15) != 0 || Ns <= 0 || (K & 255) != 0) return -1;
    // Side takes ceil(Ns/16) = 6 blocks; main takes ceil((N/16)/waves) blocks.
    // In mode=2 (inline), blocks 0..5 serve both side and main so total gx = n_main_blocks.
    int n_side_blocks = (Ns + 15) >> 4;
    int n_main_blocks = ((N >> 4) + waves - 1) / waves;
    int gx = (mode == 2) ? n_main_blocks : (n_side_blocks + n_main_blocks);
    if (mode == 2 && n_main_blocks < n_side_blocks) return -3;
    int mt = (M + 15) >> 4;

    // Instantiation helper for standard W3-INT3 (IS_W3SB = false, Hr = nullptr).
    #define LAUNCH(MT, W, LDS, INL) \
        w3_gdn_in_fused_side_kernel<MT, W, LDS, INL, false><<<gx, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), nullptr, \
            reinterpret_cast<const uint16_t*>(Side_bf16), reinterpret_cast<const uint8_t*>(X_fp8), \
            reinterpret_cast<const float*>(X_scale), reinterpret_cast<uint16_t*>(Y_bf16), \
            ldc, M, N, Ns, K, n_side_blocks)

    if (mode == 0) {
        if (waves == 4 && mt == 3) LAUNCH(3, 4, false, false);
        else if (waves == 8 && mt == 1) LAUNCH(1, 8, false, false);
        else return -2;
    } else if (mode == 1) {
        if (waves == 4 && mt == 2) LAUNCH(2, 4, true, false);
        else return -2;
    } else if (mode == 2) {
        if (waves == 8 && mt == 4) LAUNCH(4, 8, true, true);
        else return -2;
    } else {
        return -2;
    }
    #undef LAUNCH
    return static_cast<int>(hipGetLastError());
}

// -----------------------------------------------------------------------------
// Host dispatcher for W3Rot-SB fused GDN input projection + BF16 side rows.
// Same grid layout as `rdna4_w3_gdn_in_fused_side`, plus per-output-row `Hr`
// scales and expanded mode=2 inline-side coverage for M=1..64 at WAVES=8.
// -----------------------------------------------------------------------------
int rdna4_w3sb_gdn_in_fused_side(
    const void* Wk,
    const void* Sk,
    const void* Hr,
    const void* Side_bf16,
    const void* X_fp8,
    const void* X_scale,
    void* Y_bf16,
    int64_t ldc,
    int M,
    int N,
    int Ns,
    int K,
    int waves,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (N & 15) != 0 || Ns <= 0 || (K & 255) != 0) return -1;
    int n_side_blocks = (Ns + 15) >> 4;
    int n_main_blocks = ((N >> 4) + waves - 1) / waves;
    int gx = (mode == 2) ? n_main_blocks : (n_side_blocks + n_main_blocks);
    if (mode == 2 && n_main_blocks < n_side_blocks) return -3;
    int mt = (M + 15) >> 4;

    // Instantiation helper for W3Rot-SB (IS_W3SB = true, passes per-row Hr).
    #define LAUNCH_SB(MT, W, LDS, INL) \
        w3_gdn_in_fused_side_kernel<MT, W, LDS, INL, true><<<gx, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), \
            reinterpret_cast<const float*>(Hr), \
            reinterpret_cast<const uint16_t*>(Side_bf16), reinterpret_cast<const uint8_t*>(X_fp8), \
            reinterpret_cast<const float*>(X_scale), reinterpret_cast<uint16_t*>(Y_bf16), \
            ldc, M, N, Ns, K, n_side_blocks)

    if (mode == 0) {
        if (waves == 4 && mt == 3) LAUNCH_SB(3, 4, false, false);
        else if (waves == 8 && mt == 1) LAUNCH_SB(1, 8, false, false);
        else return -2;
    } else if (mode == 1) {
        if (waves == 4 && mt == 2) LAUNCH_SB(2, 4, true, false);
        else if (waves == 8 && mt == 2) LAUNCH_SB(2, 8, true, false);
        else return -2;
    } else if (mode == 2) {
        if (waves == 8 && mt == 1) LAUNCH_SB(1, 8, false, true);
        else if (waves == 8 && mt == 2) LAUNCH_SB(2, 8, true, true);
        else if (waves == 8 && mt == 4) LAUNCH_SB(4, 8, true, true);
        else return -2;
    } else {
        return -2;
    }
    #undef LAUNCH_SB
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
