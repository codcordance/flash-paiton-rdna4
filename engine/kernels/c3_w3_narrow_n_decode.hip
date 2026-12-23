// =============================================================================
// c3_w3_narrow_n_decode.hip - High-Occupancy Narrow-N W3Rot-SB / W3-INT3 Decode GEMV/GEMM
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Target Qwen3.8-27B decode FP8-GEMV projections that are not fused with a
// downstream RMSNorm or SiLU: primarily the 16 full-attention attn_qkv
// projections (N=14336, K=5120 at M <= 16), plus unfused fallback paths for
// N=5120 (mlp_down / gdn_out / attn_o) and N=34816 (mlp_gate_up). Stock
// Paiton's general W3 GEMV uses wide wave counts and heavier activation staging
// that under-saturate 64 CUs on narrow output widths (N=5120..14336) at small
// batch sizes (M <= 16) and pay LDS/barrier overhead when X already fits in L1.
//
// Reads Paiton's existing w3_wk / w3_sk (and W3Rot-SB hr) packed 3-bit weight
// layout in-place (0 MB extra VRAM) with FP8 WMMA:
//   - W3Rot-SB direct-L1 path (rdna4_w3sb_narrow_decode, mode=0, M <= 16):
//     branchless parity LUT selection (__builtin_amdgcn_sbfe + v_bfi_b32),
//     zero LDS, zero barriers, and exact-CU grids (WAVES=1 on attn_qkv,
//     100 VGPRs, 0 spills).
//   - W3-INT3 direct-L1, ping-pong LDS (mode=1, M=17..64), and Split-K=2 LDS
//     (rdna4_w3_narrow_decode_splitk) paths for non-SB weight formats.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector types matching RDNA4 Wave32 FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8`):
//   - i32x2 (64 bits):  8 packed OCP FP8 E4M3FN elements (one A or B operand
//     per lane; two 16-lane halves provide K=16 total).
//   - f32x8 (256 bits): 8 FP32 accumulators per lane for a 16x16 output tile
//     (half=0 owns rows 0..7, half=1 owns rows 8..15; l16 owns column 0..15).
typedef int   i32x2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

// -----------------------------------------------------------------------------
// Standard W3-INT3 3-bit -> OCP FP8 E4M3FN lookup (4 weights in 1 cycle).
// Uses RDNA4 `v_perm_b32` with the 8-byte table {LUT_HI, LUT_LO} to map each
// byte's 3-bit index q in [0..7] to (q - 4) in {-4..+3} as FP8 E4M3FN.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t perm_w3_to_fp8(uint32_t sel) {
    // q in 0..7 -> {-4, -3, -2, -1, 0, +1, +2, +3} in OCP FP8 E4M3FN
    constexpr uint32_t LUT_LO = 0xB8C0C4C8u; // {-4.0, -3.0, -2.0, -1.0}
    constexpr uint32_t LUT_HI = 0x44403800u; // { 0.0, +1.0, +2.0, +3.0}
    return __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel);
}

// -----------------------------------------------------------------------------
// Branchless W3Rot-SB parity codebook selector (even vs. odd FP8 E4M3FN LUT).
// W3Rot-SB stores 1 parity bit per 8-element K-subblock in `sm`:
//   - bit=0 (even): {-8, -6, -4, -2,  0, +2, +4, +6}
//   - bit=1 (odd):  {-7, -5, -3, -1, +1, +3, +5, +7}
// Signed 1-bit extract (`v_bfe_i32`) yields 0x00000000 or 0xFFFFFFFF so the
// bitwise mux lowers to two 1-cycle `v_bfi_b32` ops with zero VCC pressure.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void select_w3sb_lut(uint32_t sm, int bit_pos, uint32_t& lo, uint32_t& hi) {
    constexpr uint32_t EVEN_LO = 0xC0C8CCD0u; // {-8, -6, -4, -2}
    constexpr uint32_t EVEN_HI = 0x4C484000u; // { 0, +2, +4, +6}
    constexpr uint32_t ODD_LO  = 0xB8C4CACEu; // {-7, -5, -3, -1}
    constexpr uint32_t ODD_HI  = 0x4E4A4438u; // {+1, +3, +5, +7}
    uint32_t m = static_cast<uint32_t>(__builtin_amdgcn_sbfe(static_cast<int>(sm), bit_pos, 1));
    lo = (m & ODD_LO) | (~m & EVEN_LO);
    hi = (m & ODD_HI) | (~m & EVEN_HI);
}

// -----------------------------------------------------------------------------
// Streaming 3-bit W3Rot-SB unpacker for one K=32 pair (two 16x16x16 WMMA tiles).
// Each lane holds 6 uint32 words (w0..w5 = 192 bits = 64 3-bit weights) for a
// 128-K group, packed tightly across every byte:
//   - bits [2:0] of w0..w5 -> pairs 0 and 1.lo
//   - bits [5:3] of w0..w5 -> pairs 1.hi and 2
//   - bits [7:6] of w0..w3 (low 2 bits) + bits [6]/[7] of w4..w5 (MSB) -> pair 3
// `sm` is pre-shifted by `half * 2` so bit `4*pair` and `4*pair + 1` select
// the parity LUTs for this lane-half's two 8-element K-subblocks.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void unpack_w3sb_pair(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    uint32_t sm, int pair, i32x2& b0, i32x2& b1
) {
    constexpr uint32_t M7 = 0x07070707u;
    constexpr uint32_t M3 = 0x03030303u;
    constexpr uint32_t M4 = 0x04040404u;
    uint32_t lo0, hi0, lo1, hi1;
    select_w3sb_lut(sm, 4 * pair, lo0, hi0);
    select_w3sb_lut(sm, 4 * pair + 1, lo1, hi1);
    if (pair == 0) {
        b0 = {static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w0 & M7)),        static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w1 & M7))};
        b1 = {static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, w2 & M7)),        static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, w3 & M7))};
    } else if (pair == 1) {
        b0 = {static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w4 & M7)),        static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, w5 & M7))};
        b1 = {static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w0 >> 3) & M7)), static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w1 >> 3) & M7))};
    } else if (pair == 2) {
        b0 = {static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, (w2 >> 3) & M7)), static_cast<int>(__builtin_amdgcn_perm(hi0, lo0, (w3 >> 3) & M7))};
        b1 = {static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w4 >> 3) & M7)), static_cast<int>(__builtin_amdgcn_perm(hi1, lo1, (w5 >> 3) & M7))};
    } else {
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

// Streaming 3-bit W3-INT3 unpacker for one K=32 pair (4 VGPRs live: b0, b1).
// Used when M_TILES <= 2 so peak VGPRs stay low for 4-block/CU occupancy.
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
// Bulk 128-K group W3-INT3 unpacker (16 VGPRs: b[0..7] = all 8 WMMA B tiles).
// For M_TILES >= 3 (or LDS-staged kernels), unpacking the entire 128-K group
// once up front and reusing `b[0..7]` across all M_TILES amortizes the 16
// `v_perm_b32` ops while keeping a single 8-VGPR temporary accumulator `g`.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void unpack_w3_g128(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    i32x2 b[8]
) {
    constexpr uint32_t M7 = 0x07070707u;
    constexpr uint32_t M3 = 0x03030303u;
    constexpr uint32_t M4 = 0x04040404u;

    b[0] = {static_cast<int>(perm_w3_to_fp8(w0 & M7)),        static_cast<int>(perm_w3_to_fp8(w1 & M7))};
    b[1] = {static_cast<int>(perm_w3_to_fp8(w2 & M7)),        static_cast<int>(perm_w3_to_fp8(w3 & M7))};
    b[2] = {static_cast<int>(perm_w3_to_fp8(w4 & M7)),        static_cast<int>(perm_w3_to_fp8(w5 & M7))};
    b[3] = {static_cast<int>(perm_w3_to_fp8((w0 >> 3) & M7)), static_cast<int>(perm_w3_to_fp8((w1 >> 3) & M7))};
    b[4] = {static_cast<int>(perm_w3_to_fp8((w2 >> 3) & M7)), static_cast<int>(perm_w3_to_fp8((w3 >> 3) & M7))};
    b[5] = {static_cast<int>(perm_w3_to_fp8((w4 >> 3) & M7)), static_cast<int>(perm_w3_to_fp8((w5 >> 3) & M7))};
    b[6] = {
        static_cast<int>(perm_w3_to_fp8(((w0 >> 6) & M3) | ((w4 >> 4) & M4))),
        static_cast<int>(perm_w3_to_fp8(((w1 >> 6) & M3) | ((w4 >> 5) & M4))),
    };
    b[7] = {
        static_cast<int>(perm_w3_to_fp8(((w2 >> 6) & M3) | ((w5 >> 4) & M4))),
        static_cast<int>(perm_w3_to_fp8(((w3 >> 6) & M3) | ((w5 >> 5) & M4))),
    };
}

// Non-temporal 128-bit load (`global_load_b128` streaming hint): prevents
// single-use weight streams from evicting the hot FP8 activation tensor `X`
// out of L1/L2 cache.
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
__device__ __forceinline__ uint16_t float_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// =============================================================================
// Variant A: Direct L1-cached X loads with 4-VGPR streaming unpack
// (ZERO LDS, ZERO barriers!)
// =============================================================================
// Designed for narrow-N, small-M decode projections (primarily attn_qkv with
// N=14336, K=5120 at M <= 16 -> 896 N-tiles = 14 waves/CU with WAVES=1).
// At M <= 16, X is at most 16 * 5120 = 80 KB (4 KB per K=256 supergroup),
// which stays resident in RDNA4's L1/L2 cache with zero LDS staging overhead.
// Each wave owns one 16-column N-tile (`n_tile`) and runs independently.
// =============================================================================
template <int M_TILES, int WAVES, bool IS_W3SB = false>
__global__ __launch_bounds__(WAVES * 32, (WAVES <= 2 ? 4 : 2))
void w3_narrow_direct_kernel(
    const uint4* __restrict__ Wk,    // [N/16, K/256, 3, 32] uint4
    const uint32_t* __restrict__ Sk, // [N/16, K/256, 16] uint32 (low16=s0, high16=s1)
    const float* __restrict__ Hr,    // [N] float32 (only used when IS_W3SB)
    const uint8_t* __restrict__ X,   // [M, K] FP8 E4M3FN
    const float* __restrict__ Xs,    // [M] per-row FP8 scale
    uint16_t* __restrict__ Y,        // [M, ldc] BF16
    int64_t ldc,
    int M,
    int N,
    int K
) {
    // Wave32 coordinates: `half` (0/1) splits the 32 lanes across K-subblocks
    // and output row-halves; `l16` (0..15) selects row of A / column of B & C.
    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;

    // Assign one 16-column N-tile per wave; early-exit any out-of-bounds waves.
    int n_tile = blockIdx.x * WAVES + wave_id;
    if (n_tile * 16 >= N) return;

    // Each 256-K supergroup stores 96 uint4s (3 per lane) in Wk and 16 uint32s
    // (1 per column l16) in Sk.
    int n_super = K >> 8; // K / 256
    int64_t base_sg = (int64_t)n_tile * n_super;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Precompute clamped per-M-tile row pointers into X. `half * 16` aligns
    // each lane to read a single coalesced 16-byte `uint4` (two 8-byte FP8
    // WMMA A-fragments) per K=32 pair.
    const uint8_t* x_row[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r = mt * 16 + l16;
        if (r >= M) r = M - 1;
        x_row[mt] = X + (int64_t)r * K + half * 16;
    }

    // Prologue: issue non-temporal loads for supergroup 0 weights + Sk.
    uint4 c0_cur = nt_load_u4(wk_ptr + 0);
    uint4 c1_cur = nt_load_u4(wk_ptr + 32);
    uint4 c2_cur = nt_load_u4(wk_ptr + 64);
    uint32_t sk_cur = sk_ptr[0];

    // Software-pipelined K-supergroup loop (20 iterations for K=5120):
    // prefetch sg+1 weights while running 16 FP8 WMMAs per M-tile on sg.
    for (int sg = 0; sg < n_super; ++sg) {
        uint4 c0_nxt, c1_nxt, c2_nxt;
        uint32_t sk_nxt = 0;
        if (sg + 1 < n_super) {
            const uint4* wk_n = wk_ptr + (int64_t)(sg + 1) * 96;
            c0_nxt = nt_load_u4(wk_n + 0);
            c1_nxt = nt_load_u4(wk_n + 32);
            c2_nxt = nt_load_u4(wk_n + 64);
            sk_nxt = sk_ptr[(int64_t)(sg + 1) * 16];
        }

        int k_off = sg << 8;

        if constexpr (IS_W3SB) {
            // W3Rot-SB: `sk_cur` holds two 16-bit subblock parity masks (low16
            // for K[0..127], high16 for K[128..255]). No per-group scale ->
            // accumulate directly into `acc[mt]` across all 16 WMMAs.
            uint32_t sm0 = (sk_cur & 0xFFFFu) >> (half << 1);
            uint32_t sm1 = (sk_cur >> 16) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, sm0, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 a = *reinterpret_cast<const uint4*>(x_row[mt] + k_off + pair * 32);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc[mt]);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc[mt]);
                }
            }
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, sm1, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 a = *reinterpret_cast<const uint4*>(x_row[mt] + k_off + 128 + pair * 32);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc[mt]);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc[mt]);
                }
            }
        } else if constexpr (M_TILES <= 2) {
            // Standard W3-INT3 (M <= 32): decode BF16 group scales s0 (low16)
            // and s1 (high16), then stream 1 weight pair (4 VGPRs) at a time
            // into per-group accumulators `ga` before scaling into `acc`.
            float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
            float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);
            // Streaming 4-VGPR pair-outer unpack (highest occupancy at M<=32!)
            {
                f32x8 ga[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 b0, b1;
                    unpack_w3_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, pair, b0, b1);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 a = *reinterpret_cast<const uint4*>(x_row[mt] + k_off + pair * 32);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += ga[mt][i] * s0;
            }
            {
                f32x8 ga[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 b0, b1;
                    unpack_w3_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, pair, b0, b1);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 a = *reinterpret_cast<const uint4*>(x_row[mt] + k_off + 128 + pair * 32);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                        ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += ga[mt][i] * s1;
            }
        } else {
            // Standard W3-INT3 (M = 33..64): unpack all 8 B-fragments once per
            // 128-K group and loop mt-outer with a single 8-VGPR temp `g`.
            float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
            float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);
            // mt-outer with streaming uint4 a for M_TILES=3,4
            {
                i32x2 b0[8];
                unpack_w3_g128(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, b0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = x_row[mt] + k_off;
                    f32x8 g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    uint4 a;
                    a = *reinterpret_cast<const uint4*>(xp + 0);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[0], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[1], g);
                    a = *reinterpret_cast<const uint4*>(xp + 32);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[2], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[3], g);
                    a = *reinterpret_cast<const uint4*>(xp + 64);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[4], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[5], g);
                    a = *reinterpret_cast<const uint4*>(xp + 96);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[6], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[7], g);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += g[i] * s0;
                }
            }
            {
                i32x2 b1[8];
                unpack_w3_g128(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = x_row[mt] + k_off + 128;
                    f32x8 g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    uint4 a;
                    a = *reinterpret_cast<const uint4*>(xp + 0);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[0], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[1], g);
                    a = *reinterpret_cast<const uint4*>(xp + 32);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[2], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[3], g);
                    a = *reinterpret_cast<const uint4*>(xp + 64);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[4], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[5], g);
                    a = *reinterpret_cast<const uint4*>(xp + 96);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[6], g);
                    g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[7], g);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][i] += g[i] * s1;
                }
            }
        }

        // Rotate prefetched supergroup sg+1 weights into the active registers.
        c0_cur = c0_nxt;
        c1_cur = c1_nxt;
        c2_cur = c2_nxt;
        sk_cur = sk_nxt;
    }

    // Epilogue: apply per-row FP8 activation scale `Xs[mr]` (and per-column
    // W3Rot-SB scale `Hr[n_col]` when IS_W3SB) and write BF16 outputs to Y.
    int n_col = n_tile * 16 + l16;
    float hr_val = IS_W3SB ? Hr[n_col] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) {
                Y[(int64_t)mr * ldc + n_col] = float_to_bf16_rn(acc[mt][i] * (IS_W3SB ? (hr_val * Xs[mr]) : Xs[mr]));
            }
        }
    }
}

// =============================================================================
// Variant B: Low-VGPR Ping-Pong LDS-staged X_fp8 (streaming 1-uint4 a, optional Split-K!)
// =============================================================================
// Used for larger decode batches (M=17..64) where sharing X across WAVES=4 or 8
// via double-buffered LDS cuts global activation reads by 4x-8x.
// When SPLIT_K > 1 (e.g. SPLIT_K=2 on mlp_down N=5120, K=17408 at M=49..64),
// `blockIdx.y` partitions the K-supergroups across 2 workgroups per N-strip so
// the grid doubles from 80 to 160 blocks (better filling 64 CUs), emitting
// FP32 partials into `Partials` for the L2-hot reduction kernel below.
// =============================================================================
template <int M_TILES, int WAVES, int SPLIT_K>
__global__ __launch_bounds__(WAVES * 32, (M_TILES <= 2 && WAVES == 4) ? 4 : 2)
void w3_narrow_lds_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const uint8_t* __restrict__ X,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ Y,
    float* __restrict__ Partials, // [SPLIT_K, M, N] when SPLIT_K > 1
    int64_t ldc,
    int M,
    int N,
    int K
) {
    // Double-buffered LDS for 128-K X groups: 128B + 16B bank-conflict skew = 144B/row.
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B pad
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    __shared__ uint8_t x_lds[2 * BUF_BYTES];

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;

    int n_tile = blockIdx.x * WAVES + wave_id;
    bool valid_n = (n_tile * 16 < N);
    int n_tile_safe = valid_n ? n_tile : 0;

    // Determine this workgroup's K-supergroup range [sg0, sg1).
    int n_super = K >> 8;
    int sg0 = 0, sg1 = n_super;
    if constexpr (SPLIT_K > 1) {
        int sk_id = blockIdx.y;
        int per = (n_super + SPLIT_K - 1) / SPLIT_K;
        sg0 = sk_id * per;
        sg1 = sg0 + per;
        if (sg1 > n_super) sg1 = n_super;
        if (sg0 >= sg1) return;
    }

    int64_t base_sg = (int64_t)n_tile_safe * n_super;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Cooperative X loader: 8 threads/row x 16B/thread = 128B/row, loading
    // `WAVES * 4` rows per pass across `X_PASSES` passes.
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: prefetch supergroup `sg0` weights + Sk and populate LDS buf 0
    // with group 0 (K[0..127]) of X.
    uint4 c0_cur = nt_load_u4(wk_ptr + (int64_t)sg0 * 96 + 0);
    uint4 c1_cur = nt_load_u4(wk_ptr + (int64_t)sg0 * 96 + 32);
    uint4 c2_cur = nt_load_u4(wk_ptr + (int64_t)sg0 * 96 + 64);
    uint32_t sk_cur = sk_ptr[(int64_t)sg0 * 16];
    {
        int k0 = sg0 << 8;
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (mr < M) v = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k0 + x_col16);
                *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Ping-pong LDS K-supergroup loop:
    //   1. Prefetch X group 1 into registers while computing group 0 from buf 0.
    //   2. Store X group 1 into buf 1 + barrier, then prefetch sg+1 weights &
    //      X group 0 into registers while computing group 1 from buf 1.
    //   3. Store X group 0 into buf 0 + barrier and advance `*_cur`.
    // -------------------------------------------------------------------------
    for (int sg = sg0; sg < sg1; ++sg) {
        int k_off = sg << 8;
        float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
        float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);

        // Preload X group 1 (K[128..255]) from global memory into registers.
        uint4 x_g1_reg[X_PASSES];
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M) x_g1_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_off + 128 + x_col16);
            else x_g1_reg[p] = {0u, 0u, 0u, 0u};
        }

        // Group 0 (K[0..127]): unpack 8 B-fragments once, stream 1 uint4 A at a time!
        {
            i32x2 b0[8];
            unpack_w3_g128(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, b0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xp = x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                f32x8 g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                uint4 a;
                a = *reinterpret_cast<const uint4*>(xp + 0);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[0], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[1], g);
                a = *reinterpret_cast<const uint4*>(xp + 32);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[2], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[3], g);
                a = *reinterpret_cast<const uint4*>(xp + 64);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[4], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[5], g);
                a = *reinterpret_cast<const uint4*>(xp + 96);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0[6], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b0[7], g);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] += g[i] * s0;
            }
        }

        // Commit preloaded X group 1 into LDS buf 1 and synchronize before Group 1.
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                *reinterpret_cast<uint4*>(x_lds + BUF_BYTES + mr * LDS_STRIDE + x_col16) = x_g1_reg[p];
            }
        }
        __syncthreads();

        // Issue next-supergroup weight + X group-0 prefetches to overlap with Group 1.
        uint4 c0_nxt, c1_nxt, c2_nxt;
        uint32_t sk_nxt = 0;
        uint4 x_g0_reg[X_PASSES];
        bool has_nxt = (sg + 1 < sg1);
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

        // Group 1 (K[128..255]): read from LDS buf 1 and scale by s1.
        {
            i32x2 b1[8];
            unpack_w3_g128(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, b1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xp = x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                f32x8 g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                uint4 a;
                a = *reinterpret_cast<const uint4*>(xp + 0);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[0], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[1], g);
                a = *reinterpret_cast<const uint4*>(xp + 32);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[2], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[3], g);
                a = *reinterpret_cast<const uint4*>(xp + 64);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[4], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[5], g);
                a = *reinterpret_cast<const uint4*>(xp + 96);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b1[6], g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1[7], g);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] += g[i] * s1;
            }
        }

        // Commit next supergroup's X group 0 into LDS buf 0 and rotate weights.
        if (has_nxt) {
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) {
                    *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col16) = x_g0_reg[p];
                }
            }
            c0_cur = c0_nxt;
            c1_cur = c1_nxt;
            c2_cur = c2_nxt;
            sk_cur = sk_nxt;
            __syncthreads();
        }
    }

    // Epilogue: when SPLIT_K == 1, scale by Xs[mr] and store BF16 directly to Y;
    // when SPLIT_K > 1, store unscaled FP32 partials for the reduction kernel.
    if (!valid_n) return;
    int n_col = n_tile * 16 + l16;
    if constexpr (SPLIT_K == 1) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    Y[(int64_t)mr * ldc + n_col] = float_to_bf16_rn(acc[mt][i] * Xs[mr]);
                }
            }
        }
    } else {
        int64_t sk_off = (int64_t)blockIdx.y * M * N;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    Partials[sk_off + (int64_t)mr * N + n_col] = acc[mt][i];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// L2-hot Split-K reduction kernel: sums `SPLIT_K` FP32 partial buffers
// `[SPLIT_K, M, N]` in vectorized `float4` chunks (4 columns/thread), applies
// per-row FP8 activation scale `Xs[mr]`, and writes packed `uint2` (4x BF16).
// For N=5120, M=64, SPLIT_K=2, the entire 2.5 MB partial buffer stays L2-hot.
// -----------------------------------------------------------------------------
template <int SPLIT_K>
__global__ __launch_bounds__(256, 8)
void w3_narrow_splitk_reduce_kernel(
    const float* __restrict__ Partials,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ Y,
    int64_t ldc,
    int M,
    int N
) {
    int col = (blockIdx.x * 256 + threadIdx.x) * 4;
    int mr = blockIdx.y;
    if (col >= N || mr >= M) return;
    float xs = Xs[mr];
    float4 sum = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        float4 v = *reinterpret_cast<const float4*>(Partials + ((int64_t)s * M + mr) * N + col);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    // Round all 4 scaled sums to BF16 and issue one 64-bit aligned store.
    uint16_t b0 = float_to_bf16_rn(sum.x * xs);
    uint16_t b1 = float_to_bf16_rn(sum.y * xs);
    uint16_t b2 = float_to_bf16_rn(sum.z * xs);
    uint16_t b3 = float_to_bf16_rn(sum.w * xs);
    uint2 out = {static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                 static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16)};
    *reinterpret_cast<uint2*>(Y + (int64_t)mr * ldc + col) = out;
}

extern "C" {

// -----------------------------------------------------------------------------
// Host dispatcher for W3-INT3 narrow-N decode GEMV/GEMM.
// mode: 0 = direct-L1 (zero LDS, streaming unpack), 1 = ping-pong LDS (streaming a)
// waves: 1, 2, 4, or 8 (8 supported for mode=1)
// -----------------------------------------------------------------------------
int rdna4_w3_narrow_decode(
    const void* Wk,
    const void* Sk,
    const void* X_fp8,
    const void* X_scale,
    void* Y_bf16,
    int64_t ldc,
    int M,
    int N,
    int K,
    int waves,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (N & 15) != 0 || (K & 255) != 0) return -1;
    int n_tiles = N >> 4;
    int gx = (n_tiles + waves - 1) / waves;

    // Launch helpers for Variant A (direct-L1) and Variant B (ping-pong LDS, SPLIT_K=1).
    #define LAUNCH_DIR(MT, W) \
        w3_narrow_direct_kernel<MT, W, false><<<gx, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), nullptr, \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale), \
            reinterpret_cast<uint16_t*>(Y_bf16), ldc, M, N, K)

    #define LAUNCH_LDS(MT, W) \
        w3_narrow_lds_kernel<MT, W, 1><<<gx, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale), \
            reinterpret_cast<uint16_t*>(Y_bf16), nullptr, ldc, M, N, K)

    int mt = (M + 15) >> 4;
    if (mode == 0) {
        if (waves == 1 && mt == 1) LAUNCH_DIR(1, 1);
        else if (waves == 2 && mt == 1) LAUNCH_DIR(1, 2);
        else return -2;
    } else {
        if (waves == 4) {
            if (mt == 2) LAUNCH_LDS(2, 4);
            else if (mt == 3) LAUNCH_LDS(3, 4);
            else if (mt == 4) LAUNCH_LDS(4, 4);
            else return -2;
        } else if (waves == 8) {
            if (mt == 2) LAUNCH_LDS(2, 8);
            else if (mt == 4) LAUNCH_LDS(4, 8);
            else return -2;
        } else {
            return -2;
        }
    }
    #undef LAUNCH_DIR
    #undef LAUNCH_LDS
    return static_cast<int>(hipGetLastError());
}

// -----------------------------------------------------------------------------
// Host dispatcher for Split-K=2 LDS decode + L2-hot vec4 reduce.
// Optimal for narrow-N, deep-K projections (e.g. N=5120, K=17408 at M=49..64),
// where splitting K=17408 into two halves doubles CU utilization before the
// tiny L2-hot reduction combines partials into BF16 Y.
// -----------------------------------------------------------------------------
int rdna4_w3_narrow_decode_splitk(
    const void* Wk,
    const void* Sk,
    const void* X_fp8,
    const void* X_scale,
    void* Partials_f32, // [split_k * M * N] float32 scratch
    void* Y_bf16,
    int64_t ldc,
    int M,
    int N,
    int K,
    int waves,
    int split_k,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (N & 15) != 0 || (K & 255) != 0 || split_k != 2) return -1;
    int n_tiles = N >> 4;
    int gx = (n_tiles + waves - 1) / waves;
    dim3 grid(gx, 2, 1);
    int mt = (M + 15) >> 4;

    // Launch helper for Split-K=2 LDS GEMM writing into `Partials_f32`.
    #define LAUNCH_SK2(MT, W) \
        w3_narrow_lds_kernel<MT, W, 2><<<grid, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale), \
            reinterpret_cast<uint16_t*>(Y_bf16), reinterpret_cast<float*>(Partials_f32), ldc, M, N, K)

    if (waves == 4 && mt == 4) {
        LAUNCH_SK2(4, 4);
    } else {
        return -2;
    }
    #undef LAUNCH_SK2

    // Reduce the 2 FP32 partial slices (4 columns per thread -> 1024 cols/block).
    dim3 rgrid(((N >> 2) + 255) / 256, M, 1);
    w3_narrow_splitk_reduce_kernel<2><<<rgrid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(Partials_f32),
        reinterpret_cast<const float*>(X_scale),
        reinterpret_cast<uint16_t*>(Y_bf16),
        ldc, M, N
    );
    return static_cast<int>(hipGetLastError());
}

// -----------------------------------------------------------------------------
// Host dispatcher for W3Rot-SB direct-L1 narrow decode (attn_qkv M <= 16).
// Uses WAVES=1 (896 blocks = 14 waves/CU on N=14336) or WAVES=2 with zero LDS,
// zero barriers, and 100 VGPRs / 0 spills.
// -----------------------------------------------------------------------------
int rdna4_w3sb_narrow_decode(
    const void* Wk,
    const void* Sk,
    const void* Hr,
    const void* X_fp8,
    const void* X_scale,
    void* Y_bf16,
    int64_t ldc,
    int M,
    int N,
    int K,
    int waves,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 16 || (N & 15) != 0 || (K & 255) != 0 || mode != 0) return -1;
    int n_tiles = N >> 4;
    int gx = (n_tiles + waves - 1) / waves;
    if (waves == 1) {
        w3_narrow_direct_kernel<1, 1, true><<<gx, 32, 0, stream>>>(
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk),
            reinterpret_cast<const float*>(Hr),
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale),
            reinterpret_cast<uint16_t*>(Y_bf16), ldc, M, N, K);
    } else if (waves == 2) {
        w3_narrow_direct_kernel<1, 2, true><<<gx, 64, 0, stream>>>(
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk),
            reinterpret_cast<const float*>(Hr),
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale),
            reinterpret_cast<uint16_t*>(Y_bf16), ldc, M, N, K);
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
