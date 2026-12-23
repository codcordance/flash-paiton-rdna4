// =============================================================================
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
//
// Decode-specialized W3Rot-SB INT4xINT3 (mode=129 a4m-ifold) kernels for
// M = 17..48 on RDNA4 (gfx1201, Radeon AI PRO R9700).
//
// With PAITON_OPT_W3_A4_DECODE_MIN_ROWS=17, speculative decode batches of
// M = 17..48 tokens (C2, C3, C4 at M=32, and partial C8 / mixed-batch steps at
// M=40..48) consume W3Rot-SB INT4 activations (Xa, Xs) emitted directly by
// c5_w3_rms_mega (mega40_i4_sb at M <= 32, splitk2 at M = 33..48). At these
// batch sizes, FP8 W3 decode runs at half RDNA4's INT4 WMMA throughput and
// twice the activation bandwidth (146.4 us on mlp_gate_up, 77.4 us on
// gdn_in+side at M=32), while stock Paiton r8's W3A4 path writes an unfused
// BF16 intermediate on MLP, hits a >520 us fallback at M=33..48, and launches
// gdn_in's 16,384-column W3 projection and 96-column BF16 side as two kernels.
//
// These two zero-spill kernels replace both paths with zero extra VRAM:
//   1. rdna4_w3sb_a4_gate_up_silu_g128 (M <= 48, 106 VGPRs, 512 B LDS):
//      Single-launch, barrier-free K-loop fusing W3Rot-SB INT4xINT3 gate + up,
//      SiLU(gate)*up, and direct per-g128 FP8 quantization (Q_fp8 + Q_scale_g)
//      feeding c5_w3_rms_mega directly across all 64 layers. Each workgroup owns
//      one exact g128 group (128 H-cols) x one M-tile (16 rows), scheduling
//      M-slices of the same group consecutively so weights hit in the 64 MB L2
//      cache (136.1 us at M=32 = 98.3% of physical DRAM SoL; 151.2 us at M=48
//      vs 521.8 us on stock Paiton).
//   2. rdna4_w3sb_a4_gdn_in_fused_side (M <= 48, 0 spills):
//      Single-launch fusion of N=16384 W3Rot-SB main + Ns=96 BF16 side. The
//      6*m_tiles tiny K-split side workgroups are scheduled first
//      (blockIdx.x < 6*m_tiles) so they finish in ~2 us and overlap completely
//      with the 256 main blocks, saving 48 kernel launches per step.
//
// Key RDNA4 micro-optimizations shared by both kernels:
//   - Full-rate 1-cycle v_mad_i32_i24 for acc += g * mg (exact because
//     |g| <= 8192 and 0 <= mg <= 255), avoiding LLVM's quarter-rate 64-bit
//     v_mad_co_u64_u32 lowering and saving 16 VGPRs.
//   - Minimal-VALU 3-bit to 4-bit signed unpack via a pre-merged parity/sign
//     mask ((sbfe & 0x11111111) | 0x88888888) and v_xor3_b32 (7 VALU ops/word).
//   - Coalesced 1024 B/kg Xa loads (2x global_load_b128 + permlanex16 lane-half
//     exchange) with 2x weight-unpack reuse across M-tiles in gdn_in_fused_side.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector types matching RDNA4 Wave32 INT4 and BF16 WMMA instructions:
//   - i32x2  (64 bits):  16 packed signed 4-bit integers (one A or B operand
//     per lane for `v_wmma_i32_16x16x32_iu4`, where two lane-halves supply K=32).
//   - i32x8  (256 bits): 8 INT32 accumulators per lane for a 16x16 output tile
//     (half=0 owns rows 0..7, half=1 owns rows 8..15; l16 owns column 0..15).
//   - f32x8  (256 bits): 8 FP32 values per lane (used in BF16 side WMMA and
//     in the SiLU*mul epilogue).
//   - bf16x8 (128 bits): 8 packed BF16 values per lane for BF16 side WMMA.
typedef int    i32x2  __attribute__((ext_vector_type(2)));
typedef int    i32x8  __attribute__((ext_vector_type(8)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));
typedef __bf16 bf16_t;
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));

// Non-temporal 128-bit load (`global_load_b128` streaming hint): bypasses L1
// cache for single-use weight streams so hot activation tiles stay cache-resident.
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
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Fast SiLU activation: x * sigmoid(x) = x / (1 + exp(-x)) using hardware exp2.
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// -----------------------------------------------------------------------------
// Cross-half lane swap (lane <-> lane ^ 16) via RDNA4 `v_permlanex16_b32`.
// Identity-maps l16 -> l16 (0x76543210 / 0xFEDCBA98) across the two 16-lane
// halves of Wave32 in a single register-level op without touching LDS.
// Used to redistribute coalesced 128-bit `Xa` loads between half=0 and half=1.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t xor16_u32(uint32_t v) {
    int iv = static_cast<int>(v);
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false));
}

// -----------------------------------------------------------------------------
// Full-rate signed 24-bit multiply-accumulate (`v_mad_i32_i24`: 1 cycle/op).
// For each K=128 group, the INT4xINT4 WMMA dot product satisfies
//   |g| <= 128 * 8 * 8 = 8192  (14 signed bits, well inside signed 24-bit),
// and the integer-folded activation group multiplier satisfies 0 <= mgv <= 255
// (9 signed bits). Thus `g * mgv` is 100% exact in 24-bit signed arithmetic
// and avoids LLVM's quarter-rate 32x32 multiply emulation.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int mad_i24(int g, int mgv, int acc) {
    int out;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(out) : "v"(g), "v"(mgv), "v"(acc));
    return out;
}

// Fold one K=128 group's 8-row INT32 WMMA partial `g` into `acc` using the
// 8 per-row integer group scales (`mg0` = rows 0..3, `mg1` = rows 4..7).
__device__ __forceinline__ void acc_mad_i24_8(i32x8& acc, const i32x8& g, int4 mg0, int4 mg1) {
    int a0 = mad_i24(g[0], mg0.x, acc[0]);
    int a1 = mad_i24(g[1], mg0.y, acc[1]);
    int a2 = mad_i24(g[2], mg0.z, acc[2]);
    int a3 = mad_i24(g[3], mg0.w, acc[3]);
    int a4 = mad_i24(g[4], mg1.x, acc[4]);
    int a5 = mad_i24(g[5], mg1.y, acc[5]);
    int a6 = mad_i24(g[6], mg1.z, acc[6]);
    int a7 = mad_i24(g[7], mg1.w, acc[7]);
    acc = {a0, a1, a2, a3, a4, a5, a6, a7};
}

// -----------------------------------------------------------------------------
// 4-instruction DPP max-reduction across the 16 lanes of each half-wave
// (lanes 0..15 and 16..31 independently, matching the 16 N-columns of one row):
//   - 0xB1  (quad_perm [1,0,3,2]): swap adjacent lanes (XOR 1)
//   - 0x4E  (quad_perm [2,3,0,1]): swap lane pairs (XOR 2)
//   - 0x141 (row_half_mirror):     mirror each 8-lane half-row (0<->7, 1<->6...)
//   - 0x140 (row_mirror):          mirror each 16-lane row (0..7 <-> 15..8)
// After all 4 ops, every lane in a half holds the row max across its 16 cols.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float dpp_max16(float v) {
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x140, 0xF, 0xF, true)));
    return v;
}

// -----------------------------------------------------------------------------
// W3Rot-SB 3-bit -> signed INT4 direct bit-unpacking helpers (`a4m-ifold`).
// Each 3-bit code q in [0..7] with 1-bit subblock parity p in {0, 1} decodes
// to the signed 4-bit integer:
//     v = (2 * q + p) - 8   in [-8 .. +7]
// In 4-bit two's complement, subtracting 8 is identical to XORing bit 3 (^ 8).
// `pm_x88` replicates p into bit 0 and 1 into bit 3 of all 8 nibbles in a
// 32-bit word (`0x88888888 | (p ? 0x11111111 : 0)`), so each 8-weight unpack
// finishes with a single 3-input `v_xor3_b32(lo_nibbles, hi_nibbles, pm_x88)`.
//
// Nibble ordering matches the interleaved-fold (`a4m-ifold`) layout of `Xa`:
// byte j (j=0..3) puts `wa`'s byte j in the low nibble (even nibble 2*j) and
// `wb`'s byte j in the high nibble (odd nibble 2*j + 1), avoiding byte shuffles.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pm_x88(uint32_t sm, int bit_pos) {
    uint32_t s = static_cast<uint32_t>(__builtin_amdgcn_sbfe(static_cast<int>(sm), bit_pos, 1));
    return (s & 0x11111111u) | 0x88888888u;
}

// Unpack bits [2:0] of wa (low nibbles) and wb (high nibbles) into 8x signed INT4.
__device__ __forceinline__ int pack8_sh0(uint32_t wa, uint32_t wb, uint32_t sm, int bp) {
    uint32_t t0 = (wa << 1) & 0x0E0E0E0Eu;
    uint32_t t1 = (wb << 5) & 0xE0E0E0E0u;
    return static_cast<int>(t0 ^ t1 ^ pm_x88(sm, bp));
}

// Unpack bits [5:3] of wa (low nibbles) and wb (high nibbles) into 8x signed INT4.
__device__ __forceinline__ int pack8_sh3(uint32_t wa, uint32_t wb, uint32_t sm, int bp) {
    uint32_t t0 = (wa >> 2) & 0x0E0E0E0Eu;
    uint32_t t1 = (wb << 2) & 0xE0E0E0E0u;
    return static_cast<int>(t0 ^ t1 ^ pm_x88(sm, bp));
}

// Unpack split pair 3: low 2 bits from wa/wb bits [7:6] + MSB from wtop bits [6]/[7].
// Bit 3 of each nibble carries MSB of (2*q), which `^ pm_x88` flips for -8 bias.
__device__ __forceinline__ int pack8_p3(uint32_t wa, uint32_t wb, uint32_t wtop, uint32_t sm, int bp) {
    uint32_t lo = ((wa >> 5) & 0x06060606u) | ((wtop >> 3) & 0x08080808u);
    uint32_t hi = ((wb >> 1) & 0x60606060u) | (wtop & 0x80808080u);
    return static_cast<int>(lo ^ hi ^ pm_x88(sm, bp));
}

// Unpack one K=32 pair (16 INT4 weights = `i32x2` per lane = 1 IU4 WMMA B-tile)
// from a 128-K group's 6 packed words `w0..w5` and pre-shifted parity mask `sm`.
__device__ __forceinline__ i32x2 unpack_w3sb_pair_i4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    uint32_t sm, int pair
) {
    int bp0 = 4 * pair;
    int bp1 = 4 * pair + 1;
    if (pair == 0)      return {pack8_sh0(w0, w1, sm, bp0), pack8_sh0(w2, w3, sm, bp1)};
    else if (pair == 1) return {pack8_sh0(w4, w5, sm, bp0), pack8_sh3(w0, w1, sm, bp1)};
    else if (pair == 2) return {pack8_sh3(w2, w3, sm, bp0), pack8_sh3(w4, w5, sm, bp1)};
    else                return {pack8_p3(w0, w1, w4, sm, bp0), pack8_p3(w2, w3, w5, sm, bp1)};
}

// -----------------------------------------------------------------------------
// Direct (non-coalesced) `Xa` loader for one K=32 pair (`uint2` = 16 INT4s).
// `Xa` is stored per (m_tile, k_group) as [32, 8] uint32 (1024 B):
//   - ho = pair >> 1 (0 for pairs 0..1 = K[0..63], 1 for pairs 2..3 = K[64..127])
//   - row = ho * 16 + l16 (16 rows per half-group)
//   - d0  = ((pair & 1) << 2) + (half << 1) selects this lane-half's 2 words.
// Used when COAL_XA=false (M=49..64) to save VGPRs and hold 5 blocks/CU.
// -----------------------------------------------------------------------------
__device__ __forceinline__ i32x2 load_xa_u2(
    const uint32_t* Xa, int mt, int kg, int n_grp, int half, int l16, int pair
) {
    int ho = pair >> 1;
    int d0 = ((pair & 1) << 2) + (half << 1);
    uint2 av = *reinterpret_cast<const uint2*>(Xa + (((int64_t)mt * n_grp + kg) * 32 + ho * 16 + l16) * 8 + d0);
    return {static_cast<int>(av.x), static_cast<int>(av.y)};
}

// Coalesced 1024-byte `Xa` container for one full (mt, kg) K=128 group across
// a Wave32: each lane holds 2 uint4s = 32 bytes (32 lanes * 32 B = 1024 B).
struct XaKg { uint4 lo, hi; };

// Load an entire (mt, kg) 16x128 INT4 activation tile with just two fully
// coalesced `global_load_b128` instructions across the wave:
//   - lanes  0..15 (half=0) load ho=0 (pairs 0 & 1, both half=0 and half=1 words)
//   - lanes 16..31 (half=1) load ho=1 (pairs 2 & 3, both half=0 and half=1 words)
__device__ __forceinline__ XaKg load_xa_kg_coal(const uint4* Xa_u4, int mt, int kg, int n_grp, int lane) {
    const uint4* p = Xa_u4 + ((int64_t)mt * n_grp + kg) * 64 + lane * 2;
    return {p[0], p[1]};
}

// Extract the `i32x2` A-operand for a given `pair` (0..3) from a coalesced
// `XaKg` tile by exchanging the missing lane-half's 2 words via `xor16_u32`:
//   - pairs 0,1 live on half=0 (`x.lo` / `x.hi`), so half=1 fetches `.z/.w` from half=0.
//   - pairs 2,3 live on half=1 (`x.lo` / `x.hi`), so half=0 fetches `.x/.y` from half=1.
__device__ __forceinline__ i32x2 extract_xa_pair(const XaKg& x, int half, int pair) {
    if (pair == 0) {
        uint32_t sx = xor16_u32(x.lo.z), sy = xor16_u32(x.lo.w);
        return {static_cast<int>(half ? sx : x.lo.x), static_cast<int>(half ? sy : x.lo.y)};
    } else if (pair == 1) {
        uint32_t sx = xor16_u32(x.hi.z), sy = xor16_u32(x.hi.w);
        return {static_cast<int>(half ? sx : x.hi.x), static_cast<int>(half ? sy : x.hi.y)};
    } else if (pair == 2) {
        uint32_t sx = xor16_u32(x.lo.x), sy = xor16_u32(x.lo.y);
        return {static_cast<int>(half ? x.lo.z : sx), static_cast<int>(half ? x.lo.w : sy)};
    } else {
        uint32_t sx = xor16_u32(x.hi.x), sy = xor16_u32(x.hi.y);
        return {static_cast<int>(half ? x.hi.z : sx), static_cast<int>(half ? x.hi.w : sy)};
    }
}

// -----------------------------------------------------------------------------
// Un-interleave and dequantize 8 packed signed INT4 activations (`a4m-ifold`
// nibble order) into 8 BF16 values packed in a `uint4` (ready to memcpy into
// `bf16x8` for the unquantized BF16 side projection).
// Because `a4m-ifold` places K-elements {0,1,2,3} in low nibbles (shifts 0,8,
// 16,24) and {4,5,6,7} in high nibbles (shifts 4,12,20,28), we extract and
// sign-extend each 4-bit nibble, convert to FP32 -> BF16, and pack contiguous
// pairs (b0,b1), (b2,b3), (b4,b5), (b6,b7).
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 i4x8_to_bf16x8_u4(uint32_t packed) {
    auto s4_to_bf16 = [](int v) -> uint32_t {
        float f = static_cast<float>(v);
        return (__float_as_uint(f) >> 16) & 0xFFFFu;
    };
    auto sx = [](uint32_t nib) -> int { return static_cast<int>(nib << 28) >> 28; };
    uint32_t b0 = s4_to_bf16(sx(packed >>  0));
    uint32_t b4 = s4_to_bf16(sx(packed >>  4));
    uint32_t b1 = s4_to_bf16(sx(packed >>  8));
    uint32_t b5 = s4_to_bf16(sx(packed >> 12));
    uint32_t b2 = s4_to_bf16(sx(packed >> 16));
    uint32_t b6 = s4_to_bf16(sx(packed >> 20));
    uint32_t b3 = s4_to_bf16(sx(packed >> 24));
    uint32_t b7 = s4_to_bf16(sx(packed >> 28));
    return {b0 | (b1 << 16), b2 | (b3 << 16), b4 | (b5 << 16), b6 | (b7 << 16)};
}

// ============================================================================
// 1. Fused mlp_gate_up + SiLU(gate)*up + per-g128 FP8 quant (M <= 64, 0 spills)
//    136 * m_tiles blocks x 256 threads (8 waves = 128 H-cols = 1 exact g128 group),
//    512 B LDS, barrier-free K-loop.
//    COAL_XA=true  (M <= 48): 2x uint4 coalesced Xa loads + permlanex16 (-7.5 us/L).
//    COAL_XA=false (M = 49..64): 106 VGPRs (5 blk/CU at 544 blocks -> 148.8 us/L).
//    On Qwen3.8-27B (K=5120, H=17408 -> N_total=34816), each block owns 128
//    gate+up column pairs and 1 M-tile (16 rows), writing Q_fp8 [M, 17408] and
//    Q_scale_g [136, 64] directly for downstream mlp_down with zero BF16 scratch.
// ============================================================================
template <bool COAL_XA>
__global__ __launch_bounds__(256, 5)
void w3sb_a4_gu_silu_g128_m1_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const float* __restrict__ Hr,
    const uint32_t* __restrict__ Xa,
    const float* __restrict__ Xs,
    uint8_t* __restrict__ Q_fp8,
    float* __restrict__ Q_scale_g,
    int M, int Mp, int H, int K, int m_tiles
) {
    constexpr int WAVES = 8;
    // Tiny 512-byte LDS buffer holds per-wave row-amax across 8 waves x 16 rows
    // in the epilogue (zero LDS usage inside the K-loop -> no K-loop barriers).
    __shared__ float blk_amax[WAVES * 16];

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // Schedule M-tiles (`mt`) consecutively within each g128 column group `g`
    // so blocks sharing the same Wk weight group execute back-to-back and hit
    // in RDNA4's 64 MB L2 cache (`blockIdx.x = g * m_tiles + mt`).
    int g = blockIdx.x / m_tiles;
    int mt = blockIdx.x - g * m_tiles;
    int row_base = mt * 16;
    int mr_base = row_base + (half << 3);

    // Each wave computes both gate tile `tg` (in [0 .. H/16 - 1]) and its
    // matching up tile `tu = tg + H/16` in registers, eliminating any LDS
    // handoff between gate and up waves.
    int half_tiles = H >> 4;
    int t = g * WAVES + wid;
    bool valid_n = (t < half_tiles);
    int tg = valid_n ? t : 0;
    int tu = valid_n ? (t + half_tiles) : 0;

    // Weight and scale layout pointers:
    //   - Wk:    [N/16, K/256, 3, 32] uint4 (96 uint4s/supergroup)
    //   - Sk:    [N/16, K/256, 16] uint32 (low16=g0 parity, high16=g1 parity)
    //   - Xs:    3 concatenated sections from `c5_w3_rms_mega`:
    //              [0 .. n_grp*Mp)           -> float per-group scale (for BF16 side)
    //              [n_grp*Mp .. 2*n_grp*Mp)  -> int32 `Mg` integer group multiplier
    //              [2*n_grp*Mp .. +Mp)       -> float `BaseS` per-row base scale
    int n_super = K >> 8;
    int n_grp = K >> 7;
    const uint4* wkg_ptr = Wk + (int64_t)tg * n_super * 96 + lane;
    const uint32_t* skg_ptr = Sk + (int64_t)tg * n_super * 16 + l16;
    const uint4* wku_ptr = Wk + (int64_t)tu * n_super * 96 + lane;
    const uint32_t* sku_ptr = Sk + (int64_t)tu * n_super * 16 + l16;
    const int32_t* Mg = reinterpret_cast<const int32_t*>(Xs) + (int64_t)n_grp * Mp;
    const float* BaseS = Xs + (int64_t)(2 * n_grp) * Mp;

    // Final integer-folded accumulators across all K=128 groups (exact INT32).
    i32x8 acc_g = {0,0,0,0,0,0,0,0};
    i32x8 acc_u = {0,0,0,0,0,0,0,0};

    // Prologue: prefetch gate weights of supergroup 0 using cached loads so
    // consecutive M-tile blocks on the same column group reuse Wk in L2.
    uint4 g0 = wkg_ptr[0], g1 = wkg_ptr[32], g2 = wkg_ptr[64];
    uint32_t skg = skg_ptr[0];

    // -------------------------------------------------------------------------
    // Barrier-free alternating gate/up K-loop (20 supergroups for K=5120):
    //   - Start of sg: issue up(sg) loads while computing gate(sg) on kg0.
    //   - Mid-sg (after gate kg1): g0..g2 are dead, so issue gate(sg+1) loads
    //     directly into g0..g2 while computing up(sg) on kg1.
    // This hides DRAM/L2 weight latency completely with zero double-buffer VGPRs.
    // -------------------------------------------------------------------------
    for (int sg = 0; sg < n_super; ++sg) {
        const uint4* wu = wku_ptr + (int64_t)sg * 96;
        uint4 u0 = wu[0], u1 = wu[32], u2 = wu[64];
        uint32_t sku = sku_ptr[(int64_t)sg * 16];

        // kg0 (K[0..127]): gate(sg) then up(sg) sharing Xa in registers
        {
            int kg0 = sg * 2;
            // Load the 8 per-row integer multipliers `mg` for this lane-half's 8 rows.
            int4 mg0 = *reinterpret_cast<const int4*>(Mg + (int64_t)kg0 * Mp + mr_base);
            int4 mg1 = *reinterpret_cast<const int4*>(Mg + (int64_t)kg0 * Mp + mr_base + 4);
            uint32_t smg0 = (skg & 0xFFFFu) >> (half << 1);
            uint32_t smu0 = (sku & 0xFFFFu) >> (half << 1);
            i32x8 dg = {0,0,0,0,0,0,0,0};
            i32x8 du = {0,0,0,0,0,0,0,0};
            if constexpr (COAL_XA) {
                // Coalesced 2x uint4 load of Xa(kg0), reused across both gate and up.
                XaKg xk0 = load_xa_kg_coal(reinterpret_cast<const uint4*>(Xa), mt, kg0, n_grp, lane);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 bg = unpack_w3sb_pair_i4(g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, smg0, pair);
                    // Signed INT4 x Signed INT4 -> INT32 WMMA (16x16x32); 4 pairs = K=128.
                    dg = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(xk0, half, pair), true, bg, dg, false);
                }
                acc_mad_i24_8(acc_g, dg, mg0, mg1);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 bu = unpack_w3sb_pair_i4(u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, smu0, pair);
                    du = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(xk0, half, pair), true, bu, du, false);
                }
                acc_mad_i24_8(acc_u, du, mg0, mg1);
            } else {
                // Low-VGPR path for M=49..64: keep only this lane's 4 pairs in registers.
                i32x2 xa_p[4];
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) xa_p[pair] = load_xa_u2(Xa, mt, kg0, n_grp, half, l16, pair);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 bg = unpack_w3sb_pair_i4(g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, smg0, pair);
                    dg = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, xa_p[pair], true, bg, dg, false);
                }
                acc_mad_i24_8(acc_g, dg, mg0, mg1);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 bu = unpack_w3sb_pair_i4(u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, smu0, pair);
                    du = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, xa_p[pair], true, bu, du, false);
                }
                acc_mad_i24_8(acc_u, du, mg0, mg1);
            }
        }

        // kg1 (K[128..255]): gate(sg) -> prefetch gate(sg+1) into dead g0..g2 -> up(sg)
        {
            int kg1 = sg * 2 + 1;
            int4 mg0 = *reinterpret_cast<const int4*>(Mg + (int64_t)kg1 * Mp + mr_base);
            int4 mg1 = *reinterpret_cast<const int4*>(Mg + (int64_t)kg1 * Mp + mr_base + 4);
            uint32_t smg1 = (skg >> 16) >> (half << 1);
            uint32_t smu1 = (sku >> 16) >> (half << 1);
            i32x8 dg = {0,0,0,0,0,0,0,0};
            i32x8 du = {0,0,0,0,0,0,0,0};
            if constexpr (COAL_XA) {
                XaKg xk1 = load_xa_kg_coal(reinterpret_cast<const uint4*>(Xa), mt, kg1, n_grp, lane);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 bg = unpack_w3sb_pair_i4(g1.z, g1.w, g2.x, g2.y, g2.z, g2.w, smg1, pair);
                    dg = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(xk1, half, pair), true, bg, dg, false);
                }
                acc_mad_i24_8(acc_g, dg, mg0, mg1);
                // Overwrite dead gate(sg) weight registers with gate(sg+1) prefetch
                // so it flies in parallel with up(sg) below.
                if (sg + 1 < n_super) {
                    const uint4* wg_n = wkg_ptr + (int64_t)(sg + 1) * 96;
                    g0 = wg_n[0]; g1 = wg_n[32]; g2 = wg_n[64];
                    skg = skg_ptr[(int64_t)(sg + 1) * 16];
                }
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 bu = unpack_w3sb_pair_i4(u1.z, u1.w, u2.x, u2.y, u2.z, u2.w, smu1, pair);
                    du = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(xk1, half, pair), true, bu, du, false);
                }
                acc_mad_i24_8(acc_u, du, mg0, mg1);
            } else {
                // Stream Xa pair-by-pair from L1 to stay under 106 VGPRs at M=49..64.
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 xa = load_xa_u2(Xa, mt, kg1, n_grp, half, l16, pair);
                    i32x2 bg = unpack_w3sb_pair_i4(g1.z, g1.w, g2.x, g2.y, g2.z, g2.w, smg1, pair);
                    dg = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, xa, true, bg, dg, false);
                }
                acc_mad_i24_8(acc_g, dg, mg0, mg1);
                if (sg + 1 < n_super) {
                    const uint4* wg_n = wkg_ptr + (int64_t)(sg + 1) * 96;
                    g0 = wg_n[0]; g1 = wg_n[32]; g2 = wg_n[64];
                    skg = skg_ptr[(int64_t)(sg + 1) * 16];
                }
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    i32x2 xa = load_xa_u2(Xa, mt, kg1, n_grp, half, l16, pair);
                    i32x2 bu = unpack_w3sb_pair_i4(u1.z, u1.w, u2.x, u2.y, u2.z, u2.w, smu1, pair);
                    du = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, xa, true, bu, du, false);
                }
                acc_mad_i24_8(acc_u, du, mg0, mg1);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue Stage 1: Dequantize INT32 gate & up -> SiLU(gate)*up -> per-wave
    // 16-column amax via 4-cycle DPP reduction into `blk_amax[wid * 16 + lr]`.
    // -------------------------------------------------------------------------
    float hrg = valid_n ? Hr[tg * 16 + l16] : 0.0f;
    float hru = valid_n ? Hr[tu * 16 + l16] : 0.0f;
    f32x8 act_f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lr = (half << 3) + i;
        int mr = row_base + lr;
        if (valid_n && mr < M) {
            float bs = BaseS[mr];
            float gv = static_cast<float>(acc_g[i]) * hrg * bs;
            float uv = static_cast<float>(acc_u[i]) * hru * bs;
            float av = silu_f32(gv) * uv;
            act_f[i] = av;
            float am16 = dpp_max16(fabsf(av));
            if (l16 == 0) blk_amax[wid * 16 + lr] = am16;
        } else {
            act_f[i] = 0.0f;
            if (l16 == 0) blk_amax[wid * 16 + lr] = 0.0f;
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Epilogue Stage 2: Cross-wave amax across all 8 waves (128 contiguous H
    // columns = 1 exact g128 group). First 16 threads reduce 1 row each, write
    // the FP8 scale `sc = max(amax / 448, 1e-12)` to `Q_scale_g[g, mr]`, and
    // broadcast `1/sc` back via `blk_amax[0..15]`.
    // -------------------------------------------------------------------------
    if (tid < 16) {
        int mr = row_base + tid;
        if (mr < M) {
            float mv = blk_amax[tid];
            #pragma unroll
            for (int p = 1; p < WAVES; ++p) mv = fmaxf(mv, blk_amax[p * 16 + tid]);
            float sc = fmaxf(mv * (1.0f / 448.0f), 1e-12f);
            Q_scale_g[(int64_t)g * 64 + mr] = sc;
            blk_amax[tid] = 1.0f / sc;
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Epilogue Stage 3: Quantize `act_f` to OCP FP8 E4M3FN (range [-448, 448]),
    // pack 4 contiguous column lanes into one 32-bit word via wave shuffles,
    // and issue aligned 4-byte stores (4x fewer memory transactions than byte stores).
    // -------------------------------------------------------------------------
    if (valid_n) {
        int col = t * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lr = (half << 3) + i;
            int mr = row_base + lr;
            if (mr < M) {
                float v = fminf(fmaxf(act_f[i] * blk_amax[lr], -448.0f), 448.0f);
                uint32_t b0 = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false) & 0xFFu;
                uint32_t b1 = __shfl_xor(b0, 1, 32);
                uint32_t b2 = __shfl_xor(b0, 2, 32);
                uint32_t b3 = __shfl_xor(b1, 2, 32);
                if ((l16 & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(Q_fp8 + (int64_t)mr * H + col) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
}

// ============================================================================
// 2. Fused gdn_in (N=16384 W3SB-IU4) + BF16 Side (Ns=96) - SIDE BLOCKS FIRST!
//    MW_CNT=1 (M <= 32, 4w=128 thr): 6*m_tiles side blocks + 256 main blocks
//    MW_CNT=2 (M = 33..48, 8w=256 thr): 6*m_tiles side blocks + 256 main blocks
//    Scheduling the 6*m_tiles tiny K-split side blocks at blockIdx.x < s_blks
//    lets them retire in ~2 us while the 256 main W3SB-IU4 blocks run, hiding
//    the side projection completely with zero tail-wave penalty.
// ============================================================================
template <int MW_CNT>
__global__ __launch_bounds__(MW_CNT * 128, MW_CNT == 1 ? 6 : 4)
void w3sb_a4_gdn_in_fused_side_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const float* __restrict__ Hr,
    const uint16_t* __restrict__ Side,
    const uint32_t* __restrict__ Xa,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ Out,
    int64_t ldc,
    int M, int Mp, int N, int Ns, int K, int s_blks
) {
    constexpr int WAVES = MW_CNT * 4;
    // Cross-wave reduction buffer for the BF16 side blocks (unused by main blocks).
    __shared__ float s_acc[WAVES][256];

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;
    int n_grp = K >> 7;        // K / 128 = 40 groups for K=5120
    int m_tiles_total = Mp >> 4;
    const uint4* Xa_u4 = reinterpret_cast<const uint4*>(Xa);

    // =========================================================================
    // Branch 1 (blockIdx.x < s_blks): BF16 side projection (in_proj_ba, Ns=96)
    // =========================================================================
    // Each side block handles 16 output columns (`nt_s`) x 1 M-tile (`mt`),
    // splitting the 40 K=128 groups across all `WAVES` waves in the block.
    if (blockIdx.x < s_blks) {
        int nt_s = blockIdx.x / m_tiles_total;
        int mt   = blockIdx.x - nt_s * m_tiles_total;
        int col  = nt_s * 16 + l16;
        int nsafe = (col < Ns) ? col : 0;
        int kg_beg = (wid * n_grp) / WAVES;
        int kg_end = ((wid + 1) * n_grp) / WAVES;
        // Each `uint4` holds 8 BF16 weights; half=0 reads K[0..7], half=1 reads K[8..15].
        const uint4* side_row = reinterpret_cast<const uint4*>(Side + (int64_t)nsafe * K) + half;

        f32x8 acc = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        for (int kg = kg_beg; kg < kg_end; ++kg) {
            // Load all 8 K=16 BF16 weight fragments covering this 128-K group.
            const uint4* sp = side_row + kg * 16;
            bf16x8 b_frag[8];
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint4 bv = sp[kk * 2];
                __builtin_memcpy(&b_frag[kk], &bv, sizeof(bf16x8));
            }
            // Coalesced load of the 16x128 INT4 activation group `Xa(mt, kg)` plus
            // its 8 per-row FP32 dequant scales `sa[0..7]` from section 0 of `Xs`.
            const uint4* ap = Xa_u4 + ((int64_t)mt * n_grp + kg) * 64 + lane * 2;
            uint4 alo = ap[0], ahi = ap[1];
            const float* sp_a = Xs + (int64_t)kg * Mp + mt * 16 + (half << 3);
            float4 s0 = *reinterpret_cast<const float4*>(sp_a + 0);
            float4 s1 = *reinterpret_cast<const float4*>(sp_a + 4);
            float sa[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

            // Dequantize INT4 -> BF16 and run two 16x16x16 BF16 WMMAs (one at
            // K-subtile `kk0` from ho=0, one at `kk0 + 4` from ho=1). `xor16_u32`
            // swaps half=0's `w_hi` with half=1's `w_lo` so half=0/1 hold the
            // matching K[0..7] / K[8..15] slices required by BF16 WMMA.
            f32x8 c = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            auto run_k32 = [&](uint32_t w_lo, uint32_t w_hi, int kk0) {
                uint32_t xt = xor16_u32(half ? w_lo : w_hi);
                uint4 a0_u4 = i4x8_to_bf16x8_u4(half ? xt : w_lo);
                uint4 a1_u4 = i4x8_to_bf16x8_u4(half ? w_hi : xt);
                bf16x8 a0, a1;
                __builtin_memcpy(&a0, &a0_u4, sizeof(bf16x8));
                __builtin_memcpy(&a1, &a1_u4, sizeof(bf16x8));
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b_frag[kk0], c);
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b_frag[kk0 + 4], c);
            };
            run_k32(alo.x, alo.y, 0);
            run_k32(alo.z, alo.w, 1);
            run_k32(ahi.x, ahi.y, 2);
            run_k32(ahi.z, ahi.w, 3);
            // Apply per-group FP32 activation scale `sa[i]` into running total.
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(c[i], sa[i], acc[i]);
        }
        // Reduce partial sums across the `WAVES` K-split waves in LDS, then
        // wave 0 writes BF16 outputs into columns [N .. N + Ns - 1] of `Out`.
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_acc[wid][(half * 8 + i) * 16 + l16] = acc[i];
        __syncthreads();
        if (wid == 0 && col < Ns) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    float sum = s_acc[0][(half * 8 + i) * 16 + l16];
                    #pragma unroll
                    for (int w = 1; w < WAVES; ++w) sum += s_acc[w][(half * 8 + i) * 16 + l16];
                    Out[(int64_t)mr * ldc + N + col] = f32_to_bf16_rn(sum);
                }
            }
        }
        return;
    }

    // =========================================================================
    // Branch 2 (blockIdx.x >= s_blks): Main W3Rot-SB INT4xINT3 projection
    // =========================================================================
    // Each main block owns 4 N-tiles (64 output columns, `nw = wid & 3`) and
    // `MW_CNT` groups of 2 M-tiles (`mw = wid >> 2`):
    //   - MW_CNT=1 (M <= 32, 4 waves): each wave computes 2 M-tiles (32 rows),
    //     reusing every unpacked weight fragment `b` across `mt0` and `mt1` (2x).
    //   - MW_CNT=2 (M = 33..64, 8 waves): mw=0 handles M-tiles 0..1 and mw=1
    //     handles M-tiles 2..3 on the SAME CU, sharing `Wk` in L1/L2 cache!
    int mbx = blockIdx.x - s_blks;
    int mw = (MW_CNT == 1) ? 0 : (wid >> 2);
    int nw = wid & 3;
    int n_tile = mbx * 4 + nw;
    bool valid_n = (n_tile * 16 < N);
    int nt = valid_n ? n_tile : 0;

    int n_super = K >> 8;
    int mt0 = mw * 2;
    int mt1 = mt0 + 1;
    int mt0_safe = (mt0 < m_tiles_total) ? mt0 : 0;
    int mt1_safe = (mt1 < m_tiles_total) ? mt1 : mt0_safe;
    int m0_base = mt0_safe * 16 + (half << 3);
    int m1_base = mt1_safe * 16 + (half << 3);

    const uint4* wk_ptr = Wk + (int64_t)nt * n_super * 96 + lane;
    const uint32_t* sk_ptr = Sk + (int64_t)nt * n_super * 16 + l16;
    const int32_t* Mg = reinterpret_cast<const int32_t*>(Xs) + (int64_t)n_grp * Mp;
    const float* BaseS = Xs + (int64_t)(2 * n_grp) * Mp;

    i32x8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
    // Use cached loads when MW_CNT=2 so mw=0 and mw=1 share Wk in L1/L2;
    // use non-temporal streaming loads when MW_CNT=1 (single consumer per CU).
    auto ld_wk = [](const uint4* p) -> uint4 {
        if constexpr (MW_CNT == 2) return *p; // Cached L1/L2 so mw=0 and mw=1 share Wk on the same CU
        else return nt_load_u4(p);
    };
    // Prologue: prefetch supergroup 0 weights + parity mask.
    uint4 c0 = ld_wk(wk_ptr + 0), c1 = ld_wk(wk_ptr + 32), c2 = ld_wk(wk_ptr + 64);
    uint32_t sk = sk_ptr[0];

    // Software-pipelined K-supergroup loop (zero barriers): prefetch sg+1
    // weights up front, then process group 0 (`kg0`) and group 1 (`kg1`),
    // unpacking each weight pair once and reusing it across both `mt0` & `mt1`.
    for (int sg = 0; sg < n_super; ++sg) {
        uint4 c0_n, c1_n, c2_n; uint32_t sk_n = 0;
        if (sg + 1 < n_super) {
            const uint4* wn = wk_ptr + (int64_t)(sg + 1) * 96;
            c0_n = ld_wk(wn + 0); c1_n = ld_wk(wn + 32); c2_n = ld_wk(wn + 64);
            sk_n = sk_ptr[(int64_t)(sg + 1) * 16];
        }
        // Group 0 (K[0..127]): 2x weight-unpack reuse across mt0 and mt1.
        {
            int kg0 = sg * 2;
            uint32_t sm0 = (sk & 0xFFFFu) >> (half << 1);
            XaKg x0 = load_xa_kg_coal(Xa_u4, mt0_safe, kg0, n_grp, lane);
            XaKg x1 = load_xa_kg_coal(Xa_u4, mt1_safe, kg0, n_grp, lane);
            i32x8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b = unpack_w3sb_pair_i4(c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, sm0, pair);
                g0 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(x0, half, pair), true, b, g0, false);
                g1 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(x1, half, pair), true, b, g1, false);
            }
            // Fold group-0 INT32 partials into acc0/acc1 via 1-cycle v_mad_i32_i24.
            acc_mad_i24_8(acc0, g0,
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg0 * Mp + m0_base),
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg0 * Mp + m0_base + 4));
            acc_mad_i24_8(acc1, g1,
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg0 * Mp + m1_base),
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg0 * Mp + m1_base + 4));
        }
        // Group 1 (K[128..255]): same 2x weight-unpack reuse using high 16 bits of sk.
        {
            int kg1 = sg * 2 + 1;
            uint32_t sm1 = (sk >> 16) >> (half << 1);
            XaKg x0 = load_xa_kg_coal(Xa_u4, mt0_safe, kg1, n_grp, lane);
            XaKg x1 = load_xa_kg_coal(Xa_u4, mt1_safe, kg1, n_grp, lane);
            i32x8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b = unpack_w3sb_pair_i4(c1.z, c1.w, c2.x, c2.y, c2.z, c2.w, sm1, pair);
                g0 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(x0, half, pair), true, b, g0, false);
                g1 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, extract_xa_pair(x1, half, pair), true, b, g1, false);
            }
            acc_mad_i24_8(acc0, g0,
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg1 * Mp + m0_base),
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg1 * Mp + m0_base + 4));
            acc_mad_i24_8(acc1, g1,
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg1 * Mp + m1_base),
                *reinterpret_cast<const int4*>(Mg + (int64_t)kg1 * Mp + m1_base + 4));
        }
        if (sg + 1 < n_super) { c0 = c0_n; c1 = c1_n; c2 = c2_n; sk = sk_n; }
    }

    // Epilogue: apply per-row base scale `BaseS[r]` and per-column W3Rot-SB
    // scale `Hr[col]` once, round to BF16, and store into columns [0 .. N - 1].
    if (!valid_n) return;
    int col = n_tile * 16 + l16;
    float hr_v = Hr[col];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (mt0 < m_tiles_total) {
            int r0 = m0_base + i;
            if (r0 < M) Out[(int64_t)r0 * ldc + col] = f32_to_bf16_rn(static_cast<float>(acc0[i]) * BaseS[r0] * hr_v);
        }
        if (mt1 < m_tiles_total) {
            int r1 = m1_base + i;
            if (r1 < M) Out[(int64_t)r1 * ldc + col] = f32_to_bf16_rn(static_cast<float>(acc1[i]) * BaseS[r1] * hr_v);
        }
    }
}

extern "C" {

// -----------------------------------------------------------------------------
// Host dispatcher for fused W3Rot-SB INT4xINT3 mlp_gate_up + SiLU*mul + g128
// FP8 quantization. Launches `n_g * m_tiles` blocks (e.g., 136 * 2 = 272 blocks
// at M=32, H=17408) x 256 threads:
//   - M <= 48: COAL_XA=true  (coalesced 2x uint4 Xa + permlanex16)
//   - M >  48: COAL_XA=false (lower VGPRs for 5 blocks/CU at 544 blocks)
// -----------------------------------------------------------------------------
int rdna4_w3sb_a4_gate_up_silu_g128(
    const void* Wk, const void* Sk, const void* Hr,
    const void* Xa, const void* Xs,
    void* Q_fp8_out, void* Q_scale_g_out,
    int M, int H, int K, hipStream_t stream
) {
    if (M <= 0 || M > 64 || (H & 127) != 0 || (K & 255) != 0) return -1;
    int Mp = ((M + 15) >> 4) << 4;
    int n_g = H >> 7;
    int m_tiles = Mp >> 4;
    if (M <= 48) {
        w3sb_a4_gu_silu_g128_m1_kernel<true><<<n_g * m_tiles, 256, 0, stream>>>(
            (const uint4*)Wk, (const uint32_t*)Sk, (const float*)Hr,
            (const uint32_t*)Xa, (const float*)Xs,
            (uint8_t*)Q_fp8_out, (float*)Q_scale_g_out, M, Mp, H, K, m_tiles);
    } else {
        w3sb_a4_gu_silu_g128_m1_kernel<false><<<n_g * m_tiles, 256, 0, stream>>>(
            (const uint4*)Wk, (const uint32_t*)Sk, (const float*)Hr,
            (const uint32_t*)Xa, (const float*)Xs,
            (uint8_t*)Q_fp8_out, (float*)Q_scale_g_out, M, Mp, H, K, m_tiles);
    }
    return static_cast<int>(hipGetLastError());
}

// -----------------------------------------------------------------------------
// Host dispatcher for fused W3Rot-SB INT4xINT3 gdn_in_proj + BF16 side rows.
// Launches `s_blks + main_blks` workgroups (e.g., 12 side + 256 main at M=32,
// N=16384, Ns=96):
//   - M <= 32: MW_CNT=1 (128 threads, 4 waves -> 64 N-cols x 32 M-rows/block)
//   - M >  32: MW_CNT=2 (256 threads, 8 waves -> 64 N-cols x 64 M-rows/block)
// -----------------------------------------------------------------------------
int rdna4_w3sb_a4_gdn_in_fused_side(
    const void* Wk, const void* Sk, const void* Hr, const void* Side,
    const void* Xa, const void* Xs,
    void* Out, int64_t ldc, int M, int N, int Ns, int K, hipStream_t stream
) {
    if (M <= 0 || M > 64 || (N & 15) != 0 || Ns < 0 || (K & 255) != 0) return -1;
    int Mp = ((M + 15) >> 4) << 4;
    int m_tiles = Mp >> 4;
    int s_tiles = (Ns > 0) ? ((Ns + 15) >> 4) : 0;
    int s_blks = s_tiles * m_tiles;
    int main_blks = (N + 63) >> 6;
    if (M <= 32) {
        w3sb_a4_gdn_in_fused_side_kernel<1><<<s_blks + main_blks, 128, 0, stream>>>(
            (const uint4*)Wk, (const uint32_t*)Sk, (const float*)Hr, (const uint16_t*)Side,
            (const uint32_t*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, N, Ns, K, s_blks);
    } else {
        w3sb_a4_gdn_in_fused_side_kernel<2><<<s_blks + main_blks, 256, 0, stream>>>(
            (const uint4*)Wk, (const uint32_t*)Sk, (const float*)Hr, (const uint16_t*)Side,
            (const uint32_t*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, N, Ns, K, s_blks);
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
