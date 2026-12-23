// =============================================================================
// c3_w3_gate_up_silu_quant.hip - Fused W3Rot-SB / W3-INT3 mlp_gate_up + SiLU*mul + Quant
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Handles the SwiGLU MLP gate_up_proj (K=5120 -> N=34816 = 17408 gate + 17408
// up), SiLU*mul activation, and FP8 quantization feeding mlp_down across all 64
// layers of Qwen3.8-27B during decode (M <= 32 on FP8-GEMV; M=33..64 routes to
// W3A4). These 64 projections account for the largest share of W3 weight reads.
// Left unfused, each layer writes a [M, 34816] BF16 intermediate to HBM, runs a
// second kernel for SiLU(gate)*up into [M, 17408], and runs a third pass to
// find per-row amax and quantize to FP8.
//
// For W3Rot-SB weights (per-subblock parity bits in sk plus per-row hr scales),
// naive ternary parity selection and early weight prefetching push register
// usage to 136-138 VGPRs, crossing RDNA4's 128-VGPR occupancy cliff. Branchless
// parity LUT selection (__builtin_amdgcn_sbfe + v_bfi_b32) paired with late
// weight prefetching drops the 16-wave M <= 16 kernel to 98 VGPRs (3 blocks/CU),
// while an alternating-pipeline 8-wave kernel handles M = 17..32 at 118 VGPRs.
//
// Pairing each gate tile with its matching up tile inside the same workgroup
// keeps gate and up in registers and LDS all the way through SiLU*mul and FP8
// quantization:
//
//   1. rdna4_w3sb_gate_up_silu_g128 / rdna4_w3_gate_up_silu_g128 (M <= 32):
//      136 workgroups (128 contiguous output columns = 1 exact K-group for
//      downstream mlp_down) compute gate_up, SiLU*mul, DPP group-128 amax, and
//      FP8 quant in one launch with zero BF16 scratch traffic, passing
//      [M, 17408] FP8 + [136, 64] scales straight to c5_w3_rms_mega:
//        - M <= 16 (mode=0, 16-wave w16_kernel): 8 gate/up wave pairs, 98 VGPRs.
//        - M = 17..32 on W3Rot-SB (mode=3, 8-wave w8_inwave_kernel): each wave
//          computes both its gate and up tiles in registers with alternating
//          g/u DRAM prefetching and 1-barrier LDS-X sharing (16x reuse), zero
//          up_lds, and 100% active epilogue waves (118 VGPRs, 0 spills).
//   2. rdna4_w3_gate_up_silu_quant_lockfree (fallback for non-g128 W3-INT3):
//      Lock-free partial-amax reduction + L2-hot FP8 quantization without global
//      atomic contention.
//   3. rdna4_fast_silu_mul_quant (standalone M <= 64 SiLU*mul + FP8 quant):
//      Coalesced uint4/uint2 loads and stores with 1024t (M <= 40) or 544t
//      (M > 40, exact divisor of 2176 uint4s), replacing paiton_silu_decode.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector types matching RDNA4 Wave32 FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8`):
//   - i32x2 (64 bits):  8 packed OCP FP8 E4M3FN elements (one A or B operand
//     per lane; half=0 and half=1 together cover K=16).
//   - f32x8 (256 bits): 8 FP32 accumulators owned by each lane in a 16x16 tile
//     (half=0 owns rows 0..7, half=1 owns rows 8..15; l16 owns column 0..15).
typedef int   i32x2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

// -----------------------------------------------------------------------------
// Standard W3-INT3 3-bit -> OCP FP8 E4M3FN table lookup (4 weights in 1 cycle).
// Uses RDNA4 `v_perm_b32` with the 8-byte table {LUT_HI, LUT_LO} to map each
// byte's 3-bit code q in [0..7] to (q - 4) in {-4..+3} encoded as FP8 E4M3FN:
//   LUT_LO bytes [0..3]: 0xC8 (-4.0), 0xC4 (-3.0), 0xC0 (-2.0), 0xB8 (-1.0)
//   LUT_HI bytes [4..7]: 0x00 ( 0.0), 0x38 (+1.0), 0x40 (+2.0), 0x44 (+3.0)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t perm_w3_to_fp8(uint32_t sel) {
    constexpr uint32_t LUT_LO = 0xB8C0C4C8u;
    constexpr uint32_t LUT_HI = 0x44403800u;
    return __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel);
}

// -----------------------------------------------------------------------------
// Branchless W3Rot-SB parity codebook selector (even vs. odd FP8 E4M3FN LUT).
// W3Rot-SB stores 1 parity bit per 8-element K-subblock in `sm`:
//   - bit=0 (even): 2*(q - 4)     in {-8, -6, -4, -2,  0, +2, +4, +6}
//   - bit=1 (odd):  2*(q - 4) + 1 in {-7, -5, -3, -1, +1, +3, +5, +7}
// Signed 1-bit extract (`v_bfe_i32`) sign-extends the bit to 0x00000000 or
// 0xFFFFFFFF so the bitwise mux compiles to two 1-cycle `v_bfi_b32` ops with
// zero VCC pressure (keeping the 16-wave kernel at 98 VGPRs, well below the
// 128-VGPR RDNA4 occupancy cliff).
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
// Streaming 3-bit W3Rot-SB unpacker for one K=32 pair (two 16x16x16 WMMA B tiles).
// Each lane holds 6 uint32 words (w0..w5 = 192 bits = 64 3-bit weights) for a
// 128-K group, densely packed with zero wasted bits:
//   - bits [2:0] of w0..w5 -> subblocks 0..2 (pair 0, pair 1.lo)
//   - bits [5:3] of w0..w5 -> subblocks 3..5 (pair 1.hi, pair 2)
//   - bits [7:6] of w0..w3 (low 2 bits) + bits [6]/[7] of w4..w5 (MSB) -> pair 3
// `sm` is pre-shifted by `half * 2` so bits `4*pair` and `4*pair + 1` index
// this lane-half's two 8-element K-subblocks.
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

// Streaming 3-bit W3-INT3 unpacker for one K=32 pair (fixed codebook {-4..+3},
// only 4 VGPRs live for b0 + b1).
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

// Bulk 128-K group W3-INT3 unpacker (16 VGPRs: b[0..7] = all 8 WMMA B tiles).
// Amortizes bit-extraction across M_TILES >= 3 when iterating mt-outer.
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
// large single-use weight streams from evicting hot activation tiles from L1/L2.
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

// Named workgroup barrier wrapper for LDS staging and cross-wave reductions.
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// ============================================================================
// Fast standalone SiLU*mul + FP8 row-quant for N=17408 (M=1..64)
// Replaces paiton_silu_mul_quant<512> (V=112) with coalesced uint4 + uint2 FP8:
//   - M<=40: 1024 threads (32w, 5.28 vs 6.75 us @ M=32 -> -0.094 ms/64L!)
//   - M>40 : 544 threads (17w exact divisor of 2176 uint4s, 7.02 vs 9.14 us @ M=64 -> -0.136 ms/64L!)
// Each block processes one token row (17408 gate BF16 + 17408 up BF16 = 2176
// uint4 pairs), caches the FP32 SiLU(gate)*up results in registers across a
// single pass so HBM is read ONCE, reduces the row amax via wave shuffles +
// 128B LDS, and writes packed `uint2` (8x OCP FP8 E4M3FN) per thread.
// ============================================================================
// Exact BF16 -> FP32 bit-reinterpretation (zero-fills lower 16 mantissa bits).
__device__ __forceinline__ float bf16_to_f32(uint32_t u) {
    return __uint_as_float((u & 0xFFFFu) << 16);
}
// Fast SiLU activation: x * sigmoid(x) = x / (1 + exp(-x)).
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Full-Wave32 butterfly max-reduction across all 32 lanes (5 shuffle steps).
__device__ __forceinline__ float silu_wave_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// 544-thread (17-wave) standalone SiLU*mul + FP8 quant kernel for M > 40.
// 544 divides 2176 (`17408 / 8` uint4 vectors) evenly (2176 / 544 = 4 passes),
// eliminating boundary branches and letting 2 blocks/CU run concurrently.
__launch_bounds__(544, 2)
__global__ void fast_silu_quant_544_kernel(
    const uint16_t* __restrict__ gu,
    uint8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..543
    const int wid = tid >> 5, lane = tid & 31;
    // Row layout of `gu`: [gate[0..17407], up[0..17407]] in BF16 (8 BF16s/uint4).
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gu + (int64_t)row * 34816);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(gu + (int64_t)row * 34816 + 17408);
    uint2* q_ptr = reinterpret_cast<uint2*>(q_out + (int64_t)row * 17408);

    // Pass 1: load 4 x 8 = 32 gate/up BF16 pairs per thread, compute SiLU*mul
    // into register buffer `vals[32]`, and track thread-local amax.
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = p * 544 + tid; // 0..2175 (2176 * 8 = 17408)
        uint4 gv = g_ptr[idx];
        uint4 uv = u_ptr[idx];
        float v0 = silu_f32(bf16_to_f32(gv.x & 0xFFFFu)) * bf16_to_f32(uv.x & 0xFFFFu);
        float v1 = silu_f32(bf16_to_f32(gv.x >> 16))     * bf16_to_f32(uv.x >> 16);
        float v2 = silu_f32(bf16_to_f32(gv.y & 0xFFFFu)) * bf16_to_f32(uv.y & 0xFFFFu);
        float v3 = silu_f32(bf16_to_f32(gv.y >> 16))     * bf16_to_f32(uv.y >> 16);
        float v4 = silu_f32(bf16_to_f32(gv.z & 0xFFFFu)) * bf16_to_f32(uv.z & 0xFFFFu);
        float v5 = silu_f32(bf16_to_f32(gv.z >> 16))     * bf16_to_f32(uv.z >> 16);
        float v6 = silu_f32(bf16_to_f32(gv.w & 0xFFFFu)) * bf16_to_f32(uv.w & 0xFFFFu);
        float v7 = silu_f32(bf16_to_f32(gv.w >> 16))     * bf16_to_f32(uv.w >> 16);
        vals[p*8+0]=v0; vals[p*8+1]=v1; vals[p*8+2]=v2; vals[p*8+3]=v3;
        vals[p*8+4]=v4; vals[p*8+5]=v5; vals[p*8+6]=v6; vals[p*8+7]=v7;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    }
    // Two-stage row amax reduction across all 17 waves (544 threads).
    __shared__ float wmax[32];
    amax = silu_wave_max(amax);
    if (lane == 0) wmax[wid] = amax;
    lds_barrier();
    if (wid == 0) {
        float v = (lane < 17) ? wmax[lane] : 0.0f;
        v = silu_wave_max(v);
        if (lane == 0) wmax[0] = v;
    }
    lds_barrier();
    // Compute OCP FP8 E4M3FN row scale (max finite value = 448.0, floor 1e-12).
    float sc = fmaxf(wmax[0] * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) s_out[row] = sc;
    // Pass 2: quantize register-cached `vals` with hardware `v_cvt_pk_fp8_f32`
    // (2 FP8 values/instruction) and issue coalesced 8-byte `uint2` stores.
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = p * 544 + tid;
        uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+0]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+1]*inv_sc,-448.f),448.f), 0u, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+2]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+3]*inv_sc,-448.f),448.f), pk0, true);
        uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+4]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+5]*inv_sc,-448.f),448.f), 0u, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+6]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+7]*inv_sc,-448.f),448.f), pk1, true);
        q_ptr[idx] = {pk0, pk1};
    }
}

// 1024-thread (32-wave) standalone SiLU*mul + FP8 quant kernel for M <= 40.
// Uses wider 32-wave blocks so fewer rows (M <= 40 on 64 CUs) still maximize
// memory-level parallelism with only 3 passes (24 float regs/thread).
__launch_bounds__(1024, 1)
__global__ void fast_silu_quant_1024_kernel(
    const uint16_t* __restrict__ gu,
    uint8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..1023
    const int wid = tid >> 5, lane = tid & 31;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gu + (int64_t)row * 34816);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(gu + (int64_t)row * 34816 + 17408);
    uint2* q_ptr = reinterpret_cast<uint2*>(q_out + (int64_t)row * 17408);

    // Pass 1: load up to 3 uint4 pairs (2176 total = 2*1024 + 128), compute SiLU*mul.
    float vals[24];
    float amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        int idx = p * 1024 + tid;
        if (idx < 2176) {
            uint4 gv = g_ptr[idx], uv = u_ptr[idx];
            float v0 = silu_f32(bf16_to_f32(gv.x & 0xFFFFu)) * bf16_to_f32(uv.x & 0xFFFFu);
            float v1 = silu_f32(bf16_to_f32(gv.x >> 16))     * bf16_to_f32(uv.x >> 16);
            float v2 = silu_f32(bf16_to_f32(gv.y & 0xFFFFu)) * bf16_to_f32(uv.y & 0xFFFFu);
            float v3 = silu_f32(bf16_to_f32(gv.y >> 16))     * bf16_to_f32(uv.y >> 16);
            float v4 = silu_f32(bf16_to_f32(gv.z & 0xFFFFu)) * bf16_to_f32(uv.z & 0xFFFFu);
            float v5 = silu_f32(bf16_to_f32(gv.z >> 16))     * bf16_to_f32(uv.z >> 16);
            float v6 = silu_f32(bf16_to_f32(gv.w & 0xFFFFu)) * bf16_to_f32(uv.w & 0xFFFFu);
            float v7 = silu_f32(bf16_to_f32(gv.w >> 16))     * bf16_to_f32(uv.w >> 16);
            vals[p*8+0]=v0; vals[p*8+1]=v1; vals[p*8+2]=v2; vals[p*8+3]=v3;
            vals[p*8+4]=v4; vals[p*8+5]=v5; vals[p*8+6]=v6; vals[p*8+7]=v7;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        }
    }
    // Two-stage reduction across all 32 waves (wave 0 reduces all 32 lanes).
    __shared__ float wmax[32];
    amax = silu_wave_max(amax);
    if (lane == 0) wmax[wid] = amax;
    lds_barrier();
    if (wid == 0) {
        float v = silu_wave_max(wmax[lane]);
        if (lane == 0) wmax[0] = v;
    }
    lds_barrier();
    float sc = fmaxf(wmax[0] * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) s_out[row] = sc;
    // Pass 2: quantize cached FP32 values to OCP FP8 E4M3FN and store `uint2`.
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        int idx = p * 1024 + tid;
        if (idx < 2176) {
            uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+0]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+1]*inv_sc,-448.f),448.f), 0u, false);
            pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+2]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+3]*inv_sc,-448.f),448.f), pk0, true);
            uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+4]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+5]*inv_sc,-448.f),448.f), 0u, false);
            pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vals[p*8+6]*inv_sc,-448.f),448.f), fminf(fmaxf(vals[p*8+7]*inv_sc,-448.f),448.f), pk1, true);
            q_ptr[idx] = {pk0, pk1};
        }
    }
}

// Host dispatcher for standalone SiLU*mul + FP8 row-quant (H=17408):
// picks 1024-thread blocks for M <= 40 and 544-thread blocks (2 blk/CU) for M > 40.
extern "C" int rdna4_fast_silu_mul_quant(
    const void* gu,
    void* q_out,
    void* s_out,
    int M,
    int H,
    hipStream_t stream
) {
    if (M <= 0 || H != 17408) return -1;
    if (M <= 40) {
        fast_silu_quant_1024_kernel<<<M, 1024, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gu),
            reinterpret_cast<uint8_t*>(q_out),
            reinterpret_cast<float*>(s_out), M
        );
    } else {
        fast_silu_quant_544_kernel<<<M, 544, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gu),
            reinterpret_cast<uint8_t*>(q_out),
            reinterpret_cast<float*>(s_out), M
        );
    }
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// Lock-free paired W3 Gate+Up+SiLU*Mul + FP8 quant
// ZERO global atomics! 4-cycle DPP amax + Amax_part[M, gx] + 512t vectorized quant.
// Cold-DRAM proven win at M=32 (C4): 137.22 us vs 140.23 us (-0.193 ms/64L)!
// Used as fallback when downstream mlp_down expects per-row (non-g128) FP8 scale.
// ============================================================================
// 4-instruction DPP max-reduction across each 16-lane half-wave (16 N-columns):
//   0xB1 (quad XOR 1), 0x4E (quad XOR 2), 0x141 (row_half_mirror), 0x140 (row_mirror).
__device__ __forceinline__ float dpp_reduce_max16_lf(float v) {
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x140, 0xF, 0xF, true)));
    return v;
}

// Stage 1 of the lock-free two-kernel fallback:
// Pairs adjacent waves inside each workgroup (`is_up=0` gate wave + `is_up=1`
// up wave = `N_PAIRS` pairs per block). Each pair computes matching 16-column
// gate and up tiles, hands `up` to the gate wave through `smem.up_lds`, writes
// L2-hot BF16 `SiLU(gate)*up` into `Act`, and emits per-block row maxes into
// `Amax_part[mr, blockIdx.x]` with zero global atomic contention.
template <int M_TILES, int WAVES, bool USE_LDS>
__global__ __launch_bounds__(WAVES * 32, (!USE_LDS && WAVES <= 4 && M_TILES <= 2) ? 4 : 2)
void w3_gate_up_silu_lockfree_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const uint8_t* __restrict__ X,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ Act,      // [M, H] BF16 (L2-hot!)
    float* __restrict__ Amax_part,   // [M, gridDim.x] FP32 (ZERO atomics!)
    int M,
    int H,
    int K
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B bank-conflict skew
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    constexpr int N_PAIRS = WAVES >> 1;

    // Shared memory aliases the K-loop X buffer with epilogue handoff buffers.
    __shared__ union {
        uint8_t x_lds[USE_LDS ? (2 * BUF_BYTES) : 16];
        float   up_lds[N_PAIRS * 256];
        float   blk_amax[N_PAIRS * M_PAD];
    } smem;

    // Even waves (`is_up == 0`) compute gate tile `t`; odd waves (`is_up == 1`)
    // compute matching up tile `t + half_tiles` (offset by 1088 tiles for H=17408).
    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int pair_id = wave_id >> 1;
    int is_up   = wave_id & 1;
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int half_tiles = H >> 4; // 1088
    int t = blockIdx.x * N_PAIRS + pair_id;
    bool valid_n = (t < half_tiles);
    int n_tile_safe = valid_n ? (is_up ? (t + half_tiles) : t) : 0;

    int n_super = K >> 8; // 20 supergroups for K=5120
    int64_t base_sg = (int64_t)n_tile_safe * n_super;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Direct-L1 X pointers when !USE_LDS (16B-aligned per lane-half).
    const uint8_t* x_row[M_TILES];
    if constexpr (!USE_LDS) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = mt * 16 + l16;
            if (r >= M) r = M - 1;
            x_row[mt] = X + (int64_t)r * K + half * 16;
        }
    }

    // Cooperative LDS staging geometry when USE_LDS (8 threads/row -> 128B/row).
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: prefetch supergroup 0 weights + scales and stage X group 0 if USE_LDS.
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

    // Main K-supergroup loop (256 K-elements = two 128-K groups per iteration).
    for (int sg = 0; sg < n_super; ++sg) {
        int k_off = sg << 8;

        // Overlap global load of X group 1 into registers while running group 0.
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
        if constexpr (!USE_LDS) {
            if (has_nxt) {
                const uint4* wk_n = wk_ptr + (int64_t)(sg + 1) * 96;
                c0_nxt = nt_load_u4(wk_n + 0);
                c1_nxt = nt_load_u4(wk_n + 32);
                c2_nxt = nt_load_u4(wk_n + 64);
                sk_nxt = sk_ptr[(int64_t)(sg + 1) * 16];
            }
        }

        // Decode BF16 group scales s0 (low16) and s1 (high16) for this 256-K supergroup.
        float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
        float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);

        // Group 0 (K[0..127]): streaming pair-outer for M_TILES <= 2, bulk mt-outer for M_TILES >= 3.
        if constexpr (M_TILES <= 2) {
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
            i32x2 b0[8];
            unpack_w3_g128(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, b0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xp = USE_LDS ? (smem.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col) : (x_row[mt] + k_off);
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

        // Ping-pong LDS swap: commit X group 1 into buf 1 and prefetch sg+1.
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

        // Group 1 (K[128..255]): same structure using scale s1.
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
            i32x2 b1[8];
            unpack_w3_g128(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, b1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xp = USE_LDS ? (smem.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col) : (x_row[mt] + k_off + 128);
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

        // Advance pipeline to supergroup sg+1.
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

    // Epilogue Stage 1: Up wave deposits its 16x16 M-tile into `smem.up_lds`;
    // paired gate wave computes `SiLU(gate * Xs) * (up * Xs)`, writes BF16 to
    // `Act`, and reduces the 16-column amax into `acc[mt][i]` via 4-cycle DPP.
    int col = t * 16 + l16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        if (USE_LDS || mt > 0) lds_barrier();
        if (is_up) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.up_lds[(pair_id * 8 + i) * 32 + lane] = acc[mt][i];
            }
        }
        lds_barrier();
        if (!is_up && valid_n) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    float xs = Xs[mr];
                    float gv = acc[mt][i] * xs;
                    float uv = smem.up_lds[(pair_id * 8 + i) * 32 + lane] * xs;
                    float act = (gv / (1.0f + __expf(-gv))) * uv;
                    Act[(int64_t)mr * H + col] = float_to_bf16_rn(act);
                    acc[mt][i] = dpp_reduce_max16_lf(fabsf(act));
                } else {
                    acc[mt][i] = 0.0f;
                }
            }
        } else if (!is_up) {
            acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Epilogue Stage 2: Combine per-pair row maxes across the workgroup and
    // write one lock-free partial max per (row, blockIdx.x) into `Amax_part`.
    int gx = gridDim.x;
    if constexpr (N_PAIRS == 1) {
        if (!is_up && valid_n && l16 == 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m_c_base = mt * 16 + (half << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int mr = m_c_base + i;
                    if (mr < M) Amax_part[(int64_t)mr * gx + blockIdx.x] = acc[mt][i];
                }
            }
        }
    } else {
        __syncthreads();
        if (!is_up && l16 == 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m_c_base = mt * 16 + (half << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int mr = m_c_base + i;
                    if (mr < M) smem.blk_amax[pair_id * M_PAD + mr] = acc[mt][i];
                }
            }
        }
        __syncthreads();
        if (tid < M) {
            float mv = smem.blk_amax[tid];
            #pragma unroll
            for (int p = 1; p < N_PAIRS; ++p) {
                mv = fmaxf(mv, smem.blk_amax[p * M_PAD + tid]);
            }
            Amax_part[(int64_t)tid * gx + blockIdx.x] = mv;
        }
    }
}

// Stage 2 of the lock-free fallback: finishes the row-wide amax reduction over
// `Amax_part[m, 0..n_part-1]` and quantizes the L2-hot BF16 `Act[m, 0..H-1]`
// tensor into row-scaled OCP FP8 E4M3FN (`uint4` BF16 loads -> `uint2` FP8 stores).
// `BLOCKS_PER_ROW` (1, 2, or 4) splits each row across multiple CUs at small M.
template <int BLOCKS_PER_ROW>
__global__ __launch_bounds__(512, 2)
void w3_l2_fp8_quant_lockfree_kernel(
    const uint16_t* __restrict__ Act,
    const float* __restrict__ Amax_part,
    uint8_t* __restrict__ Q_fp8,
    float* __restrict__ Q_scale,
    int M,
    int H,
    int n_part
) {
    int m   = blockIdx.y;
    int sub = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    // Reduce all `n_part` block-level partial amaxes for row `m` (16 waves).
    const float* ap = Amax_part + (int64_t)m * n_part;
    float local_max = 0.0f;
    for (int i = tid; i < n_part; i += 512) {
        local_max = fmaxf(local_max, ap[i]);
    }
    local_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 8, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 4, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));

    __shared__ float wmax[16];
    if (lane == 0) wmax[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? wmax[lane] : 0.0f;
        v = fmaxf(v, __shfl_xor(v, 8, 32));
        v = fmaxf(v, __shfl_xor(v, 4, 32));
        v = fmaxf(v, __shfl_xor(v, 2, 32));
        v = fmaxf(v, __shfl_xor(v, 1, 32));
        if (lane == 0) wmax[0] = v;
    }
    __syncthreads();

    // Compute per-row FP8 scale and write it once (from sub-block 0, thread 0).
    float amax = wmax[0];
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;

    if (sub == 0 && tid == 0) Q_scale[m] = sc;

    // Vectorized BF16 -> FP8 quantization: 8 elements per thread per iteration.
    int h8 = H >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(Act + (int64_t)m * H);
    uint2* dst       = reinterpret_cast<uint2*>(Q_fp8 + (int64_t)m * H);
    int stride = BLOCKS_PER_ROW * 512;
    for (int idx = sub * 512 + tid; idx < h8; idx += stride) {
        uint4 v = src[idx];
        float f0 = fminf(fmaxf(__uint_as_float((v.x & 0xFFFFu) << 16) * inv_sc, -448.0f), 448.0f);
        float f1 = fminf(fmaxf(__uint_as_float(v.x & 0xFFFF0000u)     * inv_sc, -448.0f), 448.0f);
        float f2 = fminf(fmaxf(__uint_as_float((v.y & 0xFFFFu) << 16) * inv_sc, -448.0f), 448.0f);
        float f3 = fminf(fmaxf(__uint_as_float(v.y & 0xFFFF0000u)     * inv_sc, -448.0f), 448.0f);
        float f4 = fminf(fmaxf(__uint_as_float((v.z & 0xFFFFu) << 16) * inv_sc, -448.0f), 448.0f);
        float f5 = fminf(fmaxf(__uint_as_float(v.z & 0xFFFF0000u)     * inv_sc, -448.0f), 448.0f);
        float f6 = fminf(fmaxf(__uint_as_float((v.w & 0xFFFFu) << 16) * inv_sc, -448.0f), 448.0f);
        float f7 = fminf(fmaxf(__uint_as_float(v.w & 0xFFFF0000u)     * inv_sc, -448.0f), 448.0f);

        uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, pk0, true);
        uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(f4, f5, 0u, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(f6, f7, pk1, true);
        dst[idx] = {pk0, pk1};
    }
}

// Host dispatcher for the lock-free two-stage W3-INT3 gate_up + SiLU + FP8 quant
// fallback. Launches Stage 1 (`w3_gate_up_silu_lockfree_kernel`) followed by
// Stage 2 (`w3_l2_fp8_quant_lockfree_kernel`) with adaptive `BLOCKS_PER_ROW`.
extern "C" int rdna4_w3_gate_up_silu_quant_lockfree(
    const void* Wk,
    const void* Sk,
    const void* X_fp8,
    const void* X_scale,
    void* Act_scratch,
    void* Amax_part_scratch,
    void* Q_fp8_out,
    void* Q_scale_out,
    int M,
    int H,
    int K,
    int waves,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (H & 15) != 0 || (K & 255) != 0) return -1;
    int half_tiles = H >> 4;
    int n_pairs = waves >> 1;
    int gx = (half_tiles + n_pairs - 1) / n_pairs;
    int mt = (M + 15) >> 4;

    // Launch helper for Stage 1 lock-free gate_up + SiLU*mul kernel.
    #define LAUNCH_LF(MT, W, LDS) \
        w3_gate_up_silu_lockfree_kernel<MT, W, LDS><<<gx, W * 32, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale), \
            reinterpret_cast<uint16_t*>(Act_scratch), reinterpret_cast<float*>(Amax_part_scratch), \
            M, H, K)

    if (mode == 0) {
        if (waves == 4) {
            if (mt == 2) LAUNCH_LF(2, 4, false);
            else if (mt == 3) LAUNCH_LF(3, 4, false);
            else return -2;
        } else if (waves == 8 && mt == 1) {
            LAUNCH_LF(1, 8, false);
        } else {
            return -2;
        }
    } else {
        return -2;
    }
    #undef LAUNCH_LF

    // Stage 2: choose BLOCKS_PER_ROW (4/2/1) so total grid fills >= 64 CUs.
    if (M <= 16) {
        w3_l2_fp8_quant_lockfree_kernel<4><<<dim3(4, M), 512, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Act_scratch),
            reinterpret_cast<const float*>(Amax_part_scratch),
            reinterpret_cast<uint8_t*>(Q_fp8_out),
            reinterpret_cast<float*>(Q_scale_out),
            M, H, gx);
    } else if (M <= 32) {
        w3_l2_fp8_quant_lockfree_kernel<2><<<dim3(2, M), 512, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Act_scratch),
            reinterpret_cast<const float*>(Amax_part_scratch),
            reinterpret_cast<uint8_t*>(Q_fp8_out),
            reinterpret_cast<float*>(Q_scale_out),
            M, H, gx);
    } else {
        w3_l2_fp8_quant_lockfree_kernel<1><<<dim3(1, M), 512, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Act_scratch),
            reinterpret_cast<const float*>(Amax_part_scratch),
            reinterpret_cast<uint8_t*>(Q_fp8_out),
            reinterpret_cast<float*>(Q_scale_out),
            M, H, gx);
    }
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// Single-Launch Fused Gate+Up+SiLU + Per-G128 FP8 Quant (16 waves = 128 cols)
// Each block owns exactly 8 gate/up pairs = 128 contiguous output columns
// (= 1 exact K-group of 128 for the downstream mlp_down W3 megakernel).
// Eliminates the second quant launch and BF16 Act scratch traffic completely.
// Output layout:
//   Q_fp8:      [M, H] row-major FP8 E4M3
//   Q_scale_g:  [H/128, 64] FP32 (matching c5_w3_rms_mega G128_XS=true layout)
// On Qwen3.8-27B (H=17408, K=5120), gx = 136 blocks x 512 threads; at M <= 16
// on W3Rot-SB this runs at 98 VGPRs (3 blocks/CU, 0 spills).
// ============================================================================
template <int M_TILES, bool USE_LDS, bool IS_W3SB = false>
__global__ __launch_bounds__(512, (IS_W3SB && M_TILES <= 2) ? 3 : 2)
void w3_gate_up_silu_g128_w16_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const float* __restrict__ Hr,
    const uint8_t* __restrict__ X,
    const float* __restrict__ Xs,
    uint8_t* __restrict__ Q_fp8,
    float* __restrict__ Q_scale_g,
    int M,
    int H,
    int K
) {
    constexpr int WAVES = 16;
    constexpr int N_PAIRS = 8; // 8 * 16 = 128 output cols per block
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B bank-conflict skew
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Alias K-loop X staging buffer with epilogue `up_lds` + `blk_amax`
    // (`up_lds` and `blk_amax` coexist in struct `ep` because the epilogue
    // processes one M-tile at a time while accumulating `blk_amax` across all M).
    __shared__ union {
        uint8_t x_lds[USE_LDS ? (2 * BUF_BYTES) : 16];
        struct {
            float up_lds[N_PAIRS * 8 * 32];
            float blk_amax[N_PAIRS * M_PAD];
        } ep;
    } smem;

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    int pair_id = wave_id >> 1; // 0..7
    int is_up   = wave_id & 1;
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // Pair `pair_id` covers columns `[blockIdx.x * 128 + pair_id * 16 .. +15]`:
    // even wave owns gate tile `t`, odd wave owns up tile `t + half_tiles`.
    int half_tiles = H >> 4;
    int t = blockIdx.x * N_PAIRS + pair_id;
    bool valid_n = (t < half_tiles);
    int n_tile_safe = valid_n ? (is_up ? (t + half_tiles) : t) : 0;

    int n_super = K >> 8;
    int64_t base_sg = (int64_t)n_tile_safe * n_super;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint8_t* x_row[M_TILES];
    if constexpr (!USE_LDS) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = mt * 16 + l16;
            if (r >= M) r = M - 1;
            x_row[mt] = X + (int64_t)r * K + half * 16;
        }
    }

    // With 512 threads = 64 rows x 8 threads/row (16B each), a single pass loads
    // all M <= 64 rows of a 128-K X slice into LDS with zero pass loop needed.
    constexpr int ROWS_PER_PASS = WAVES * 4; // 64 >= M_PAD for M<=64
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3; // 0..63
    int lds_rd_col = half * 16;

    // Prologue: prefetch supergroup 0 weights + Sk and populate LDS buf 0.
    uint4 c0_cur = nt_load_u4(wk_ptr + 0);
    uint4 c1_cur = nt_load_u4(wk_ptr + 32);
    uint4 c2_cur = nt_load_u4(wk_ptr + 64);
    uint32_t sk_cur = sk_ptr[0];

    if constexpr (USE_LDS) {
        if (x_row0 < M_PAD) {
            uint4 v = {0u, 0u, 0u, 0u};
            if (x_row0 < M) v = *reinterpret_cast<const uint4*>(X + (int64_t)x_row0 * K + x_col16);
            *reinterpret_cast<uint4*>(smem.x_lds + x_row0 * LDS_STRIDE + x_col16) = v;
        }
        lds_barrier();
    }

    // Main K-supergroup loop (20 supergroups for K=5120).
    for (int sg = 0; sg < n_super; ++sg) {
        int k_off = sg << 8;

        // Overlap global load of X group 1 into registers while computing group 0.
        uint4 x_g1_reg = {0u, 0u, 0u, 0u};
        if constexpr (USE_LDS) {
            if (x_row0 < M) {
                x_g1_reg = *reinterpret_cast<const uint4*>(X + (int64_t)x_row0 * K + k_off + 128 + x_col16);
            }
        }

        uint4 c0_nxt, c1_nxt, c2_nxt;
        uint32_t sk_nxt = 0;
        bool has_nxt = (sg + 1 < n_super);

        // --- Group 0 (K[0..127]) ---
        if constexpr (IS_W3SB) {
            // W3Rot-SB: unpack via branchless parity LUT and accumulate directly
            // into `acc[mt]` (no per-group scale needed).
            uint32_t sm0 = (sk_cur & 0xFFFFu) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, sm0, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32)
                        : (x_row[mt] + k_off + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc[mt]);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc[mt]);
                }
            }
            // Late weight prefetch (!USE_LDS): issuing sg+1 weight loads AFTER
            // group 0 kills c0_cur..c1_cur.xy early, keeping peak VGPRs at 98
            // (3 blocks/CU) while group 1's 8 WMMAs still cover DRAM latency.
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
            // Standard W3-INT3: early weight prefetch (!USE_LDS), accumulate into
            // temporary `ga`, then scale by group-0 BF16 scale `s0`.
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
            f32x8 ga[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32)
                        : (x_row[mt] + k_off + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] += ga[mt][i] * s0;
        }

        // Ping-pong LDS swap: publish X group 1 into buf 1 and issue sg+1
        // weight + X group-0 prefetches in parallel with group 1 WMMAs.
        uint4 x_g0_reg = {0u, 0u, 0u, 0u};
        if constexpr (USE_LDS) {
            if (x_row0 < M_PAD) {
                *reinterpret_cast<uint4*>(smem.x_lds + BUF_BYTES + x_row0 * LDS_STRIDE + x_col16) = x_g1_reg;
            }
            lds_barrier();
            if (has_nxt) {
                const uint4* wk_n = wk_ptr + (int64_t)(sg + 1) * 96;
                c0_nxt = nt_load_u4(wk_n + 0);
                c1_nxt = nt_load_u4(wk_n + 32);
                c2_nxt = nt_load_u4(wk_n + 64);
                sk_nxt = sk_ptr[(int64_t)(sg + 1) * 16];
                int k_nxt = (sg + 1) << 8;
                if (x_row0 < M) {
                    x_g0_reg = *reinterpret_cast<const uint4*>(X + (int64_t)x_row0 * K + k_nxt + x_col16);
                }
            }
        }

        // --- Group 1 (K[128..255]) ---
        if constexpr (IS_W3SB) {
            uint32_t sm1 = (sk_cur >> 16) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, sm1, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32)
                        : (x_row[mt] + k_off + 128 + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc[mt]);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc[mt]);
                }
            }
        } else {
            float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);
            f32x8 ga[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32)
                        : (x_row[mt] + k_off + 128 + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] += ga[mt][i] * s1;
        }

        // Advance pipeline to supergroup sg+1.
        if (has_nxt) {
            if constexpr (USE_LDS) {
                if (x_row0 < M_PAD) {
                    *reinterpret_cast<uint4*>(smem.x_lds + x_row0 * LDS_STRIDE + x_col16) = x_g0_reg;
                }
                lds_barrier();
            }
            c0_cur = c0_nxt; c1_cur = c1_nxt; c2_cur = c2_nxt; sk_cur = sk_nxt;
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue Stage 1: Up waves hand `up * Hr` to paired gate waves via
    // `smem.ep.up_lds` (one M-tile at a time); gate waves compute SiLU(gate)*up
    // in registers (`acc[mt][i]`) and record per-pair 16-col amax via 4-cycle DPP.
    // -------------------------------------------------------------------------
    float hr_val = (IS_W3SB && valid_n) ? Hr[n_tile_safe * 16 + l16] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        if (USE_LDS || mt > 0) lds_barrier();
        if (is_up) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.ep.up_lds[(pair_id * 8 + i) * 32 + lane] = IS_W3SB ? (acc[mt][i] * hr_val) : acc[mt][i];
            }
        }
        lds_barrier();
        if (!is_up && valid_n) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    float xs = Xs[mr];
                    float gv = (IS_W3SB ? (acc[mt][i] * hr_val) : acc[mt][i]) * xs;
                    float uv = smem.ep.up_lds[(pair_id * 8 + i) * 32 + lane] * xs;
                    float act = (gv / (1.0f + __expf(-gv))) * uv;
                    acc[mt][i] = act;
                    float am16 = dpp_reduce_max16_lf(fabsf(act));
                    if (l16 == 0) smem.ep.blk_amax[pair_id * M_PAD + mr] = am16;
                } else {
                    acc[mt][i] = 0.0f;
                }
            }
        } else if (!is_up && l16 == 0) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) smem.ep.blk_amax[pair_id * M_PAD + mr] = 0.0f;
            }
        }
    }

    __syncthreads();
    // -------------------------------------------------------------------------
    // Epilogue Stage 2: Reduce across 8 pairs (128 contiguous cols = 1 exact
    // g128 group) for each row mr < M, write `Q_scale_g[kg * 64 + mr]`, and
    // broadcast `inv_sc = 1 / sc` back through `smem.ep.blk_amax[0..M-1]`.
    // -------------------------------------------------------------------------
    if (tid < M) {
        float mv = smem.ep.blk_amax[tid];
        #pragma unroll
        for (int p = 1; p < N_PAIRS; ++p) {
            mv = fmaxf(mv, smem.ep.blk_amax[p * M_PAD + tid]);
        }
        float sc = fmaxf(mv * (1.0f / 448.0f), 1e-12f);
        Q_scale_g[(int64_t)blockIdx.x * 64 + tid] = sc;
        smem.ep.blk_amax[tid] = 1.0f / sc;
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Epilogue Stage 3: Gate waves quantize their register-held `acc[mt][i]`
    // into OCP FP8 E4M3FN, pack 4 adjacent lanes via `__shfl_xor`, and emit
    // 32-bit aligned stores to `Q_fp8[mr, col]` (zero BF16 HBM round-trip!).
    // -------------------------------------------------------------------------
    if (!is_up && valid_n) {
        int col = t * 16 + l16;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    float inv_sc = smem.ep.blk_amax[mr];
                    float v = fminf(fmaxf(acc[mt][i] * inv_sc, -448.0f), 448.0f);
                    uint32_t b0 = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false) & 0xFFu;
                    // Pack 4 contiguous lanes into 1 aligned uint32_t store (4x fewer store ops)
                    uint32_t b1 = __shfl_xor(b0, 1, 32);
                    uint32_t b2 = __shfl_xor(b0, 2, 32);
                    uint32_t b3 = __shfl_xor(b1, 2, 32);
                    if ((l16 & 3) == 0) {
                        uint32_t pk4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        *reinterpret_cast<uint32_t*>(Q_fp8 + (int64_t)mr * H + col) = pk4;
                    }
                }
            }
        }
    }
}

// Host dispatcher for single-launch W3-INT3 gate_up + SiLU + per-g128 FP8 quant
// (M <= 32, direct-L1 mode=0). Launches H/128 = 136 blocks x 512 threads.
extern "C" int rdna4_w3_gate_up_silu_g128(
    const void* Wk,
    const void* Sk,
    const void* X_fp8,
    const void* X_scale,
    void* Q_fp8_out,
    void* Q_scale_g_out,
    int M,
    int H,
    int K,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 32 || (H & 127) != 0 || (K & 255) != 0) return -1;
    int gx = H >> 7; // 128 cols per block (136 exact for H=17408)
    int mt = (M + 15) >> 4;
    if (mode != 0) return -2;
    if (mt == 1) {
        w3_gate_up_silu_g128_w16_kernel<1, false, false><<<gx, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), nullptr,
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale),
            reinterpret_cast<uint8_t*>(Q_fp8_out), reinterpret_cast<float*>(Q_scale_g_out), M, H, K);
    } else {
        w3_gate_up_silu_g128_w16_kernel<2, false, false><<<gx, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), nullptr,
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale),
            reinterpret_cast<uint8_t*>(Q_fp8_out), reinterpret_cast<float*>(Q_scale_g_out), M, H, K);
    }
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 8-Wave Paired-In-Wave W3SB Gate+Up+SiLU + Per-G128 FP8 Quant
// Alternating g/u software pipeline:
//   - Prefetches u(sg) while executing all 16 WMMAs of g(sg), then prefetches
//     g(sg+1) while executing all 16 WMMAs of u(sg) -> 100% DRAM latency hiding
//     with ZERO extra VGPRs (<= 112 VGPRs -> 4 blocks/CU -> 0 tail wave!).
//   - Optional USE_LDS=true stages full 256-K X slice into ping-pong LDS once
//     per supergroup (only 1 barrier/sg, shared across both g and u -> 16x reuse).
//   - Pure-register SiLU(gate)*up + DPP amax (0 up_lds, 100% active waves!).
// Primary FP8-GEMV MLP path for W3Rot-SB at M = 17..32 (mode=3, 118 VGPRs).
// ============================================================================
template <int M_TILES, bool USE_LDS>
__global__ __launch_bounds__(256, 4)
void w3sb_gate_up_silu_g128_w8_inwave_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const float* __restrict__ Hr,
    const uint8_t* __restrict__ X,
    const float* __restrict__ Xs,
    uint8_t* __restrict__ Q_fp8,
    float* __restrict__ Q_scale_g,
    int M,
    int H,
    int K
) {
    constexpr int WAVES = 8; // 8 * 16 = 128 output cols per block = 1 exact G128 group
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 272; // 256 + 16 pad for bank-conflict-free uint4 reads
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Ping-pong LDS holds two full 256-K X supergroups (buf 0 and buf 1), then
    // aliases with the tiny `blk_amax` reduction buffer in the epilogue.
    __shared__ union {
        uint8_t x_lds[USE_LDS ? (2 * BUF_BYTES) : 16];
        float blk_amax[WAVES * M_PAD];
    } smem;

    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // Every wave owns BOTH gate tile `tg` and its matching up tile `tu = tg + H/16`,
    // eliminating the 50%-idle epilogue and `up_lds` handoff of the 16-wave design.
    int half_tiles = H >> 4;
    int t = blockIdx.x * WAVES + wave_id;
    bool valid_n = (t < half_tiles);
    int tg = valid_n ? t : 0;
    int tu = valid_n ? (t + half_tiles) : 0;

    int n_super = K >> 8;
    int64_t base_g = (int64_t)tg * n_super;
    int64_t base_u = (int64_t)tu * n_super;
    const uint4* wkg_ptr = Wk + base_g * 96 + lane;
    const uint32_t* skg_ptr = Sk + base_g * 16 + l16;
    const uint4* wku_ptr = Wk + base_u * 96 + lane;
    const uint32_t* sku_ptr = Sk + base_u * 16 + l16;

    // Separate gate and up accumulators live in registers throughout the K-loop.
    f32x8 acc_g[M_TILES];
    f32x8 acc_u[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc_g[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc_u[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint8_t* x_row[M_TILES];
    if constexpr (!USE_LDS) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = mt * 16 + l16;
            if (r >= M) r = M - 1;
            x_row[mt] = X + (int64_t)r * K + half * 16;
        }
    }

    // 256 threads load 16 rows x 256B = 16 threads/row (1 uint4 = 16B each) per pass.
    // Because all 256 K-elements of a supergroup are loaded together, the K-loop
    // needs only ONE `lds_barrier()` per supergroup (shared by 8 waves x g & u = 16x reuse).
    constexpr int X_PASSES = M_TILES;
    int x_col16 = (tid & 15) << 4; // 0, 16, ..., 240
    int x_row0  = tid >> 4;        // 0..15
    int lds_rd_col = half * 16;

    // Prologue: prefetch gate(0) weights and populate LDS buf 0 with X(0).
    uint4 g0 = nt_load_u4(wkg_ptr + 0);
    uint4 g1 = nt_load_u4(wkg_ptr + 32);
    uint4 g2 = nt_load_u4(wkg_ptr + 64);
    uint32_t skg = skg_ptr[0];

    if constexpr (USE_LDS) {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * 16 + x_row0;
            uint4 v = {0u, 0u, 0u, 0u};
            if (mr < M) v = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + x_col16);
            *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col16) = v;
        }
        lds_barrier();
    }

    // Alternating gate/up K-supergroup loop (20 iterations for K=5120).
    for (int sg = 0; sg < n_super; ++sg) {
        int k_off = sg << 8;
        int buf_cur = (sg & 1) * BUF_BYTES;
        int buf_nxt = ((sg + 1) & 1) * BUF_BYTES;

        // Issue up(sg) prefetch while running gate(sg)
        const uint4* wu = wku_ptr + (int64_t)sg * 96;
        uint4 u0 = nt_load_u4(wu + 0);
        uint4 u1 = nt_load_u4(wu + 32);
        uint4 u2 = nt_load_u4(wu + 64);
        uint32_t sku = sku_ptr[(int64_t)sg * 16];

        // Prefetch X(sg+1) into registers while computing gate(sg)
        uint4 x_nxt_reg[X_PASSES];
        bool has_nxt = (sg + 1 < n_super);
        if constexpr (USE_LDS) {
            if (has_nxt) {
                int k_nxt = (sg + 1) << 8;
                #pragma unroll
                for (int p = 0; p < X_PASSES; ++p) {
                    int mr = p * 16 + x_row0;
                    if (mr < M) x_nxt_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_nxt + x_col16);
                    else x_nxt_reg[p] = {0u, 0u, 0u, 0u};
                }
            }
        }

        // Compute gate(sg): group 0 (K[0..127]) + group 1 (K[128..255]) = 16 WMMAs/mt
        {
            uint32_t smg0 = (skg & 0xFFFFu) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, smg0, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + buf_cur + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32)
                        : (x_row[mt] + k_off + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc_g[mt]);
                    acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc_g[mt]);
                }
            }
            uint32_t smg1 = (skg >> 16) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(g1.z, g1.w, g2.x, g2.y, g2.z, g2.w, smg1, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + buf_cur + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + 128 + pair * 32)
                        : (x_row[mt] + k_off + 128 + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc_g[mt]);
                    acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc_g[mt]);
                }
            }
        }

        // gate(sg) regs are DEAD -> immediately overwrite g0..g2 with gate(sg+1)
        // prefetch and write prefetched X(sg+1) into the alternate LDS buffer `buf_nxt`
        // while all 16 WMMAs of up(sg) still read from `buf_cur`!
        if (has_nxt) {
            const uint4* wg_n = wkg_ptr + (int64_t)(sg + 1) * 96;
            g0 = nt_load_u4(wg_n + 0);
            g1 = nt_load_u4(wg_n + 32);
            g2 = nt_load_u4(wg_n + 64);
            skg = skg_ptr[(int64_t)(sg + 1) * 16];
            if constexpr (USE_LDS) {
                #pragma unroll
                for (int p = 0; p < X_PASSES; ++p) {
                    int mr = p * 16 + x_row0;
                    *reinterpret_cast<uint4*>(smem.x_lds + buf_nxt + mr * LDS_STRIDE + x_col16) = x_nxt_reg[p];
                }
            }
        }

        // Compute up(sg): group 0 + group 1 (16 WMMAs/mt) reusing `buf_cur`.
        {
            uint32_t smu0 = (sku & 0xFFFFu) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, smu0, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + buf_cur + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32)
                        : (x_row[mt] + k_off + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc_u[mt]);
                    acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc_u[mt]);
                }
            }
            uint32_t smu1 = (sku >> 16) >> (half << 1);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3sb_pair(u1.z, u1.w, u2.x, u2.y, u2.z, u2.w, smu1, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS
                        ? (smem.x_lds + buf_cur + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + 128 + pair * 32)
                        : (x_row[mt] + k_off + 128 + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, acc_u[mt]);
                    acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, acc_u[mt]);
                }
            }
        }

        // Single barrier per supergroup ensures `buf_nxt` is ready for sg+1.
        if constexpr (USE_LDS) {
            if (has_nxt) lds_barrier();
        }
    }

    // Ensure all waves finished reading `x_lds` before reusing `smem` for `blk_amax`.
    if constexpr (USE_LDS) {
        lds_barrier();
    }

    // Pure-register SiLU(gate)*up + 4-cycle DPP amax (ZERO up_lds, 100% active waves!)
    float hrg = valid_n ? Hr[tg * 16 + l16] : 1.0f;
    float hru = valid_n ? Hr[tu * 16 + l16] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (valid_n && mr < M) {
                float xs = Xs[mr];
                float gv = acc_g[mt][i] * hrg * xs;
                float uv = acc_u[mt][i] * hru * xs;
                float act = (gv / (1.0f + __expf(-gv))) * uv;
                acc_g[mt][i] = act;
                float am16 = dpp_reduce_max16_lf(fabsf(act));
                if (l16 == 0) smem.blk_amax[wave_id * M_PAD + mr] = am16;
            } else {
                acc_g[mt][i] = 0.0f;
                if (l16 == 0 && mr < M) smem.blk_amax[wave_id * M_PAD + mr] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Cross-wave amax across all 8 waves (128 cols = 1 exact g128 group), write
    // `Q_scale_g[blockIdx.x, mr]`, and broadcast `1 / sc` via `smem.blk_amax`.
    if (tid < M) {
        float mv = smem.blk_amax[tid];
        #pragma unroll
        for (int w = 1; w < WAVES; ++w) {
            mv = fmaxf(mv, smem.blk_amax[w * M_PAD + tid]);
        }
        float sc = fmaxf(mv * (1.0f / 448.0f), 1e-12f);
        Q_scale_g[(int64_t)blockIdx.x * 64 + tid] = sc;
        smem.blk_amax[tid] = 1.0f / sc;
    }
    __syncthreads();

    // All 8 waves quantize `acc_g[mt][i]` to OCP FP8 E4M3FN and issue coalesced
    // 32-bit packed stores (4 contiguous columns per aligned store).
    if (valid_n) {
        int col = t * 16 + l16;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) {
                    float inv_sc = smem.blk_amax[mr];
                    float v = fminf(fmaxf(acc_g[mt][i] * inv_sc, -448.0f), 448.0f);
                    uint32_t b0 = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false) & 0xFFu;
                    uint32_t b1 = __shfl_xor(b0, 1, 32);
                    uint32_t b2 = __shfl_xor(b0, 2, 32);
                    uint32_t b3 = __shfl_xor(b1, 2, 32);
                    if ((l16 & 3) == 0) {
                        uint32_t pk4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        *reinterpret_cast<uint32_t*>(Q_fp8 + (int64_t)mr * H + col) = pk4;
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Host dispatcher for W3Rot-SB single-launch gate_up + SiLU*mul + g128 FP8 quant:
//   - mode=0: 16-wave direct-L1 (best for M <= 16: 98 VGPRs, 3 blocks/CU)
//   - mode=1: 16-wave ping-pong LDS
//   - mode=2: 8-wave in-wave direct-L1
//   - mode=3: 8-wave in-wave ping-pong LDS (best for M=17..32: 118 VGPRs, 1 barrier/sg)
// -----------------------------------------------------------------------------
extern "C" int rdna4_w3sb_gate_up_silu_g128(
    const void* Wk,
    const void* Sk,
    const void* Hr,
    const void* X_fp8,
    const void* X_scale,
    void* Q_fp8_out,
    void* Q_scale_g_out,
    int M,
    int H,
    int K,
    int mode,
    hipStream_t stream
) {
    if (M <= 0 || M > 64 || (H & 127) != 0 || (K & 255) != 0) return -1;
    int gx = H >> 7;
    int mt = (M + 15) >> 4;
    // Launch helpers for 16-wave paired and 8-wave in-wave W3Rot-SB kernels.
    #define LAUNCH_SB_G128(MT, LDS) \
        w3_gate_up_silu_g128_w16_kernel<MT, LDS, true><<<gx, 512, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), \
            reinterpret_cast<const float*>(Hr), \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale), \
            reinterpret_cast<uint8_t*>(Q_fp8_out), reinterpret_cast<float*>(Q_scale_g_out), M, H, K)
    #define LAUNCH_SB_W8(MT, LDS) \
        w3sb_gate_up_silu_g128_w8_inwave_kernel<MT, LDS><<<gx, 256, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wk), reinterpret_cast<const uint32_t*>(Sk), \
            reinterpret_cast<const float*>(Hr), \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(X_scale), \
            reinterpret_cast<uint8_t*>(Q_fp8_out), reinterpret_cast<float*>(Q_scale_g_out), M, H, K)
    if (mode == 0) {
        if (mt == 1) LAUNCH_SB_G128(1, false);
        else if (mt == 2) LAUNCH_SB_G128(2, false);
        else return -2;
    } else if (mode == 1) {
        if (mt == 1) LAUNCH_SB_G128(1, true);
        else if (mt == 2) LAUNCH_SB_G128(2, true);
        else if (mt == 3) LAUNCH_SB_G128(3, true);
        else if (mt == 4) LAUNCH_SB_G128(4, true);
        else return -2;
    } else if (mode == 2) {
        if (mt == 1) LAUNCH_SB_W8(1, false);
        else if (mt == 2) LAUNCH_SB_W8(2, false);
        else if (mt == 3) LAUNCH_SB_W8(3, false);
        else if (mt == 4) LAUNCH_SB_W8(4, false);
        else return -2;
    } else if (mode == 3) {
        if (mt == 1) LAUNCH_SB_W8(1, true);
        else if (mt == 2) LAUNCH_SB_W8(2, true);
        else if (mt == 3) LAUNCH_SB_W8(3, true);
        else if (mt == 4) LAUNCH_SB_W8(4, true);
        else return -2;
    } else {
        return -2;
    }
    #undef LAUNCH_SB_G128
    #undef LAUNCH_SB_W8
    return static_cast<int>(hipGetLastError());
}
