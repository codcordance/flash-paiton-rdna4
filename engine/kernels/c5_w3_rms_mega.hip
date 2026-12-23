// =============================================================================
// c5_w3_rms_mega.hip - 128-Site W3-INT3 + Residual + GemmaRMSNorm + FWHT-128 + Quant
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills, 0 B scratch)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Covers all 128 narrow-N (N=5120) residual-exit projections across the 64
// layers of Qwen3.8-27B during decode (M = 1..64): 48x gdn_out (K=6144) and
// 16x attn_o (K=6144) followed by post_attention_layernorm, 63x mlp_down
// (K=17408) followed by the next layer's input_layernorm, and Layer 63's
// mlp_down followed by the final GemmaRMSNorm into BF16 hidden states. Left
// unfused, each site runs a W3 linear kernel writing [M, 5120] BF16 to HBM,
// then launches a second residual-add + GemmaRMSNorm + FWHT-128 + quant kernel
// that reads those 5,120 BF16 columns right back (256 launches and 128 HBM
// round-trips per decode step).
//
// Fusing the W3 projection directly into residual add, GemmaRMSNorm, VALU
// FWHT-128, and FP8/INT4 quantization removes the intermediate BF16 write:
//   - M <= 32 (w3_linear_rms_fwht_mega40_kernel): 40 co-resident workgroups
//     (40 <= 64 CUs, guaranteed deadlock-free on an L2-hot agent barrier). Each
//     block owns 128 contiguous output columns (= 1 local VALU FWHT-128 group),
//     using 3 independent 64-slot ring buffers (gdn_out, attn_o, mlp_down) so
//     odd/even layer counts remain graph-safe.
//   - 33 <= M <= 64 (w3_splitk2_gemv_mega_kernel + splitk2_reduce): 160-block
//     Split-K=2 GEMV followed by a fused reduce + residual add + GemmaRMSNorm +
//     VALU FWHT-128 + Paiton INT4 (mode=128 Xa/Xs or W3Rot-SB mode=129 a4m-ifold
//     quantized scales via _i4_sb / _i4_g128_sb) or Layer-63 BF16 epilogue (no
//     grid barrier, no BF16 Y round-trip).
//   - Direct per-group-128 consumption (_g128 exports): reads per-group-128 FP8
//     outputs straight from c5_gdn_verify_single and c3_w3_gate_up_silu_quant,
//     removing 48 gdn_norm_quant and 64 second-pass MLP quant launches/step.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector types matching RDNA4 Wave32 WMMA 16x16x16 FP8 inputs (8 FP8 = 2 int32)
// and FP32 output accumulator fragment (8 floats per lane).
typedef int   i32x2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

// Workgroup-wide barrier synchronizing LDS producers and consumers.
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// Compiler scheduling fence on a WMMA accumulator vector.
// Prevents LLVM from sinking/reordering accumulator updates across K-group iterations,
// which otherwise stretches live ranges and spikes VGPR count past the 3-block/CU cliff.
__device__ __forceinline__ void pin_f32x8(f32x8& v) {
    float v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
    float v4 = v[4], v5 = v[5], v6 = v[6], v7 = v[7];
    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                      "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
    v = {v0, v1, v2, v3, v4, v5, v6, v7};
}

// Single-instruction 3-bit signed integer -> FP8 E4M3FN lookup via v_perm_b32.
// Each of the 4 bytes in `sel` holds a 3-bit code 0..7 representing {-4,-3,-2,-1,0,+1,+2,+3}.
// The 8-byte LUT {LUT_LO, LUT_HI} stores their exact IEEE FP8 E4M3FN encodings:
//   bytes 0..3 (LUT_LO = 0xB8C0C4C8): 0xC8=-4, 0xC4=-3, 0xC0=-2, 0xB8=-1
//   bytes 4..7 (LUT_HI = 0x44403800): 0x00= 0, 0x38=+1, 0x40=+2, 0x44=+3
// Translates 4 weights simultaneously in 1 VALU cycle with zero register pressure.
__device__ __forceinline__ uint32_t perm_w3_to_fp8(uint32_t sel) {
    constexpr uint32_t LUT_LO = 0xB8C0C4C8u;
    constexpr uint32_t LUT_HI = 0x44403800u;
    return __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel);
}

// On-the-fly W3 bit-unpacker for one pair of 16x16x16 WMMA B-fragments (32 K-elements).
// A 128-element K-group of 3-bit weights for a lane is bit-packed across 6 uint32s (w0..w5):
//   - pair 0 (k=0..31):   low 3 bits [2:0] of w0..w3
//   - pair 1 (k=32..63):  low 3 bits [2:0] of w4..w5, then mid 3 bits [5:3] of w0..w1
//   - pair 2 (k=64..95):  mid 3 bits [5:3] of w2..w5
//   - pair 3 (k=96..127): top 2 bits [7:6] of w0..w3 combined with MSB bits [7:6] of w4..w5
// Unpacking one pair at a time keeps only 2 B-fragments live, saving 12 VGPRs vs full unpack.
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

// Full-group W3 unpacker for M_TILES > 2: decodes all 8 FP8 WMMA B-fragments
// (128 K-elements) once so they can be amortized across 3+ M-tiles without re-unpacking.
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

// Non-temporal 16-byte global load for W3 weight streams.
// Weights are read once per decode step and never reused across layers, so bypassing
// L1/L2 preserves cache residency for activations X, Residual, and Arrive/Ssq buffers.
__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    uint4 v;
    v.x = __builtin_nontemporal_load(p + 0);
    v.y = __builtin_nontemporal_load(p + 1);
    v.z = __builtin_nontemporal_load(p + 2);
    v.w = __builtin_nontemporal_load(p + 3);
    return v;
}

// Fast BF16 <-> FP32 conversion helpers (round-to-nearest-even for FP32 -> BF16).
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// 100% VALU lane-XOR primitives on RDNA4 (gfx1201, zero ds_bpermute / DS pipe traffic):
//   xor1:  DPP quad_perm:[1,0,3,2] (0xB1)
//   xor2:  DPP quad_perm:[2,3,0,1] (0x4E)
//   xor4:  permlane16 swapping 4-lane quads within each 16-lane half-wave
//   xor8:  permlane16 swapping 8-lane octants within each 16-lane half-wave
//   xor16: permlanex16 swapping the lower (0..15) and upper (16..31) half-waves
__device__ __forceinline__ float valu_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float valu_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float valu_xor4(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float valu_xor8(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
}
__device__ __forceinline__ float valu_xor16(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false));
}

// Half-wave16 (lanes 0..15 and 16..31 independent) and full-Wave32 VALU reductions.
__device__ __forceinline__ float lane16_sum_valu(float v) {
    v += valu_xor1(v); v += valu_xor2(v); v += valu_xor4(v); v += valu_xor8(v);
    return v;
}
__device__ __forceinline__ float lane16_max_valu(float v) {
    v = fmaxf(v, valu_xor1(v)); v = fmaxf(v, valu_xor2(v));
    v = fmaxf(v, valu_xor4(v)); v = fmaxf(v, valu_xor8(v));
    return v;
}
__device__ __forceinline__ float wave32_sum_valu(float v) {
    float a = lane16_sum_valu(v);
    return a + valu_xor16(a);
}
__device__ __forceinline__ float wave32_max_valu(float v) {
    float a = lane16_max_valu(v);
    return fmaxf(a, valu_xor16(a));
}

// Unnormalized 128-point Sylvester FWHT across 16 lanes x 8 elements/lane.
// Stages 1..3 execute purely in registers; stages 4..7 use VALU lane-XOR butterflies
// so each 16-lane half-wave transforms its 128 output columns with zero LDS traffic.
__device__ __forceinline__ void fwht128_16lane_valu(float x[8], int lane) {
    float t0 = x[0] + x[1], t1 = x[0] - x[1];
    float t2 = x[2] + x[3], t3 = x[2] - x[3];
    float t4 = x[4] + x[5], t5 = x[4] - x[5];
    float t6 = x[6] + x[7], t7 = x[6] - x[7];

    float u0 = t0 + t2, u2 = t0 - t2;
    float u1 = t1 + t3, u3 = t1 - t3;
    float u4 = t4 + t6, u6 = t4 - t6;
    float u5 = t5 + t7, u7 = t5 - t7;

    x[0] = u0 + u4; x[4] = u0 - u4;
    x[1] = u1 + u5; x[5] = u1 - u5;
    x[2] = u2 + u6; x[6] = u2 - u6;
    x[3] = u3 + u7; x[7] = u3 - u7;

    float s1 = (lane & 1) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = valu_xor1(x[i]) + s1 * x[i];
    float s2 = (lane & 2) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = valu_xor2(x[i]) + s2 * x[i];
    float s4 = (lane & 4) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = valu_xor4(x[i]) + s4 * x[i];
    float s8 = (lane & 8) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = valu_xor8(x[i]) + s8 * x[i];
}

// Dequantize one 128-element K-group's WMMA partial `g` and fold it into `acc`.
// - G128_XS == true:  activations carry a distinct scale per (K-group, token) in
//   Xs_g128[n_groups, 64] (produced by fused GDN verify or fused MLP gate*up), so
//   each of the 8 token rows held by this lane multiplies by (sw * Xs_g128[kg, m]).
// - G128_XS == false: activations share a single per-row scale Xs[m], so only the
//   weight group scale `sw` is applied here and `* Xs[m]` is deferred to the epilogue.
template <bool G128_XS>
__device__ __forceinline__ void accum_group_scale(
    f32x8& acc, const f32x8& g, float sw, const float* __restrict__ Xs_g128, int kg, int m_c_base
) {
    if constexpr (G128_XS) {
        const float* xsp = Xs_g128 + kg * 64 + m_c_base;
        float4 a = *reinterpret_cast<const float4*>(xsp + 0);
        float4 b = *reinterpret_cast<const float4*>(xsp + 4);
        acc[0] = fmaf(g[0], sw * a.x, acc[0]);
        acc[1] = fmaf(g[1], sw * a.y, acc[1]);
        acc[2] = fmaf(g[2], sw * a.z, acc[2]);
        acc[3] = fmaf(g[3], sw * a.w, acc[3]);
        acc[4] = fmaf(g[4], sw * b.x, acc[4]);
        acc[5] = fmaf(g[5], sw * b.y, acc[5]);
        acc[6] = fmaf(g[6], sw * b.z, acc[6]);
        acc[7] = fmaf(g[7], sw * b.w, acc[7]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += g[i] * sw;
    }
}

// Quantize 8 FP32 values to signed [-7, +7] INT4 and pack into Paiton's interleaved
// WMMA nibble order: byte i holds (v[i] in low nibble, v[i+4] in high nibble).
__device__ __forceinline__ uint32_t pack_8x_f32_to_paiton_i4(const float v[8], float inv_sc) {
    auto q4 = [&](float x) -> uint32_t {
        int q = __float2int_rn(fminf(fmaxf(x * inv_sc, -7.0f), 7.0f));
        return static_cast<uint32_t>(q & 0xF);
    };
    return q4(v[0])
        | (q4(v[4]) << 4)
        | (q4(v[1]) << 8)
        | (q4(v[5]) << 12)
        | (q4(v[2]) << 16)
        | (q4(v[6]) << 20)
        | (q4(v[3]) << 24)
        | (q4(v[7]) << 28);
}

// ============================================================================
// KERNEL A: 40-Block Co-Resident Megakernel (1 SINGLE KERNEL LAUNCH)
// ============================================================================
// Geometry: 40 workgroups x 256 threads (8 Wave32s/block), launched with
// __launch_bounds__(256, 1). Because 40 <= 64 CUs on RDNA4 (gfx1201), all 40
// blocks are guaranteed to be simultaneously resident, making the GL2/agent
// spin-barriers below deadlock-free without cooperative-groups overhead.
//
// Each block computes 8 waves x 16 cols = 128 contiguous output columns of
// N = 5120 (40 * 128 = 5120), which aligns 1:1 with a single FWHT-128 group
// so the Hadamard transform runs locally in registers with zero cross-block
// data exchange. Only 2 tiny cross-block scalars per token (ssq, amax) travel
// through L2-hot Ssq_part / Amax_part scratch buffers.
//
// Template parameters:
//   M_TILES:   1 (M=1..16) or 2 (M=17..32); M_PAD = M_TILES * 16
//   USE_LDS:   stage FP8 activations X (and Xs_g128) in double-buffered LDS
//   G128_XS:   activations have per-K-group-128 scales (GDN/MLP fused path)
//   BF16_OUT:  Layer 63 final GemmaRMSNorm -> BF16 (skips FWHT and barrier #2)
//   I4_SB_OUT: emit W3Rot-SB mode=129 WMMA-tiled INT4 Xa + [81, M_PAD] scales
// ============================================================================
template <int M_TILES, bool USE_LDS, bool G128_XS = false, bool BF16_OUT = false, bool I4_SB_OUT = false>
__global__ __launch_bounds__(256, 1)
void w3_linear_rms_fwht_mega40_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const uint8_t* __restrict__ X,
    const float* __restrict__ Xs,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    float eps,
    uint8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    uint16_t* __restrict__ Ro_out,
    float* __restrict__ Ssq_part,
    float* __restrict__ Amax_part,
    uint32_t* __restrict__ Arrive,
    int M,
    int K,
    int slot,
    int next_slot
) {
    constexpr int WAVES = 8;
    constexpr int M_PAD = M_TILES * 16;
    // 128 FP8 bytes + 16 B padding per row avoids 32-bank LDS conflicts on 16 B loads.
    constexpr int LDS_STRIDE = 144;
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Union aliases GEMV activation staging buffers with the epilogue transpose tile:
    // GEMV and epilogue are strictly disjoint in time, cutting peak LDS footprint in half.
    // h_lds uses stride 132 (128 + 4 floats) so 16-byte epilogue reads hit distinct banks.
    __shared__ union {
        struct {
            uint8_t x_lds[USE_LDS ? (2 * BUF_BYTES) : 16];
            float   xs_lds[(USE_LDS && G128_XS) ? 2 : 1][(USE_LDS && G128_XS) ? 2 : 1][(USE_LDS && G128_XS) ? 64 : 1];
        } gemv;
        float   h_lds[M_PAD][132];
    } smem;

    const int blk = blockIdx.x; // 0..39 (each block owns 128 output columns = 1 FWHT group)
    const int tid = threadIdx.x;
    const int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int half = lane >> 4; // 0: K-sub-half 0 / rows 0..7, 1: K-sub-half 1 / rows 8..15
    const int l16  = lane & 15; // output column 0..15 within this wave's N-tile

    // Each wave computes one 16-column N-tile. Along K, weights are grouped into
    // 256-element super-groups (2 x 128-element scale groups):
    //   Wk layout: 96 uint4s per (n_tile, super_group) = 32 lanes x 3 uint4s (48 B/lane)
    //   Sk layout: 16 uint32s per (n_tile, super_group) = 16 cols x packed (bf16 s0, bf16 s1)
    const int n_tile = blk * 8 + wid;
    const int n_super = K >> 8;
    const int64_t base_sg = (int64_t)n_tile * n_super;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    // Direct-from-L2 activation pointers used when !USE_LDS (M <= 16 where X fits in L1/L2).
    const uint8_t* x_row[M_TILES];
    if constexpr (!USE_LDS) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = mt * 16 + l16;
            if (r >= M) r = M - 1;
            x_row[mt] = X + (int64_t)r * K + half * 16;
        }
    }

    // Cooperative LDS loader geometry: 256 threads = 32 rows x 8 uint4s (128 B/row).
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Software pipeline prologue: prefetch super-group 0 weights (non-temporal) and scales.
    uint4 c0_cur = nt_load_u4(wk_ptr + 0);
    uint4 c1_cur = nt_load_u4(wk_ptr + 32);
    uint4 c2_cur = nt_load_u4(wk_ptr + 64);
    uint32_t sk_cur = sk_ptr[0];

    // Stage K-group 0 activations (bytes 0..127) and initial g128 scales into LDS buffer 0.
    if constexpr (USE_LDS) {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = {0u,0u,0u,0u};
                if (mr < M) v = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + x_col16);
                *reinterpret_cast<uint4*>(smem.gemv.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if constexpr (G128_XS) {
            if (tid < 128) {
                smem.gemv.xs_lds[0][tid >> 6][tid & 63] = Xs[(tid >> 6) * 64 + (tid & 63)];
            }
        }
        lds_barrier();
    }

    // Main GEMV loop over K in 256-element super-groups (group 0 = +0..127, group 1 = +128..255).
    int xs_buf = 0;
    for (int sg = 0; sg < n_super; ++sg) {
        int k_off = sg << 8;
        // Prefetch K-group 1 activations into registers while WMMA consumes K-group 0.
        uint4 x_g1_reg[X_PASSES];
        if constexpr (USE_LDS) {
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M) x_g1_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_off + 128 + x_col16);
                else x_g1_reg[p] = {0u,0u,0u,0u};
            }
        }
        // When !USE_LDS, issue next super-group's NT weight loads before current WMMAs.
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

        // Unpack the two BF16 weight group scales (group 0 in low 16b, group 1 in high 16b).
        float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
        float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);

        // --- K-Group 0 (first 128 K-elements of this super-group: c0.{x,y,z,w}, c1.{x,y}) ---
        if constexpr (M_TILES <= 2) {
            // Pairwise on-the-fly unpack keeps live B-fragments to 2 i32x2 (zero VGPR spills).
            f32x8 ga[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS ? (smem.gemv.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32) : (x_row[mt] + k_off + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                accum_group_scale<G128_XS>(acc[mt], ga[mt], s0, (USE_LDS && G128_XS) ? &smem.gemv.xs_lds[xs_buf][0][0] : Xs, (USE_LDS && G128_XS) ? 0 : (sg * 2), mt * 16 + (half << 3));
        } else {
            // Amortize full 8-fragment unpack across M_TILES > 2.
            i32x2 b0[8];
            unpack_w3_g128(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, b0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xp = USE_LDS ? (smem.gemv.x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col) : (x_row[mt] + k_off);
                f32x8 g = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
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
                accum_group_scale<G128_XS>(acc[mt], g, s0, (USE_LDS && G128_XS) ? &smem.gemv.xs_lds[xs_buf][0][0] : Xs, (USE_LDS && G128_XS) ? 0 : (sg * 2), mt * 16 + (half << 3));
                if constexpr (G128_XS) pin_f32x8(acc[mt]);
            }
        }

        // Commit prefetched K-group 1 activations into LDS buffer 1, then issue next
        // super-group's global weight/activation/scale prefetches to overlap with K-Group 1 WMMAs.
        uint4 x_g0_reg[X_PASSES];
        float xs_nxt_val = 0.0f;
        if constexpr (USE_LDS) {
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) *reinterpret_cast<uint4*>(smem.gemv.x_lds + BUF_BYTES + mr * LDS_STRIDE + x_col16) = x_g1_reg[p];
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
                    else x_g0_reg[p] = {0u,0u,0u,0u};
                }
                if constexpr (G128_XS) {
                    if (tid < 128) {
                        xs_nxt_val = Xs[((sg + 1) * 2 + (tid >> 6)) * 64 + (tid & 63)];
                    }
                }
            }
        }

        // --- K-Group 1 (second 128 K-elements: c1.{z,w}, c2.{x,y,z,w}) ---
        if constexpr (M_TILES <= 2) {
            f32x8 ga[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) ga[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, pair, b0, b1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint8_t* xp = USE_LDS ? (smem.gemv.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col + pair * 32) : (x_row[mt] + k_off + 128 + pair * 32);
                    uint4 a = *reinterpret_cast<const uint4*>(xp);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, ga[mt]);
                    ga[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, ga[mt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                accum_group_scale<G128_XS>(acc[mt], ga[mt], s1, (USE_LDS && G128_XS) ? &smem.gemv.xs_lds[xs_buf][0][0] : Xs, (USE_LDS && G128_XS) ? 1 : (sg * 2 + 1), mt * 16 + (half << 3));
        } else {
            i32x2 b1[8];
            unpack_w3_g128(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, b1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xp = USE_LDS ? (smem.gemv.x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col) : (x_row[mt] + k_off + 128);
                f32x8 g = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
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
                accum_group_scale<G128_XS>(acc[mt], g, s1, (USE_LDS && G128_XS) ? &smem.gemv.xs_lds[xs_buf][0][0] : Xs, (USE_LDS && G128_XS) ? 1 : (sg * 2 + 1), mt * 16 + (half << 3));
                if constexpr (G128_XS) pin_f32x8(acc[mt]);
            }
        }

        // Advance pipeline: write next super-group's K-group 0 into LDS buffer 0 and swap buffers.
        if (has_nxt) {
            if constexpr (USE_LDS) {
                #pragma unroll
                for (int p = 0; p < X_PASSES; ++p) {
                    int mr = p * ROWS_PER_PASS + x_row0;
                    if (mr < M_PAD) *reinterpret_cast<uint4*>(smem.gemv.x_lds + mr * LDS_STRIDE + x_col16) = x_g0_reg[p];
                }
                if constexpr (G128_XS) {
                    if (tid < 128) smem.gemv.xs_lds[xs_buf ^ 1][tid >> 6][tid & 63] = xs_nxt_val;
                    xs_buf ^= 1;
                }
                lds_barrier();
            }
            c0_cur = c0_nxt; c1_cur = c1_nxt; c2_cur = c2_nxt; sk_cur = sk_nxt;
        }
    }

    // Ensure all waves finished reading gemv.x_lds before reusing the union as h_lds.
    if constexpr (USE_LDS) lds_barrier();

    // -------------------------------------------------------------------------
    // Epilogue Stage 1: Transpose WMMA accumulators into smem.h_lds[M_PAD][132]
    // -------------------------------------------------------------------------
    // In WMMA output layout, lane (half, l16) of wave `wid` owns 8 contiguous M-rows
    // at column `wid*16 + l16`. Writing to h_lds lets the epilogue re-partition the
    // 256 threads into 16 half-waves of 16 lanes, each owning 1 token row x 128 cols.
    const int col_in_blk = wid * 16 + l16;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) {
                float y_val = G128_XS ? acc[mt][i] : (acc[mt][i] * Xs[mr]);
                smem.h_lds[mr][col_in_blk] = y_val;
            }
        }
    }
    lds_barrier();

    // Re-index 256 threads as 16 half-waves (hw = 0..15) x 16 lanes (l16 = 0..15).
    // Each half-wave processes EP_PASSES (= M_TILES) rows across all 128 cols (8 elems/lane).
    const int hw = tid >> 4;
    float* ssq_cur  = Ssq_part;
    float* amax_cur = Amax_part;

    // Preload this block's 128 GemmaRMSNorm weights (+1.0 offset) once across all M rows.
    uint4 w_u4 = *reinterpret_cast<const uint4*>(Weight + blk * 128 + l16 * 8);
    float w_f[8] = {
        bf16_to_f32(w_u4.x & 0xFFFFu) + 1.0f, bf16_to_f32(w_u4.x >> 16) + 1.0f,
        bf16_to_f32(w_u4.y & 0xFFFFu) + 1.0f, bf16_to_f32(w_u4.y >> 16) + 1.0f,
        bf16_to_f32(w_u4.z & 0xFFFFu) + 1.0f, bf16_to_f32(w_u4.z >> 16) + 1.0f,
        bf16_to_f32(w_u4.w & 0xFFFFu) + 1.0f, bf16_to_f32(w_u4.w >> 16) + 1.0f
    };

    // -------------------------------------------------------------------------
    // Epilogue Stage 2: Residual Add + Ro_out Write + Local 128-Col Sum-of-Squares
    // -------------------------------------------------------------------------
    constexpr int EP_PASSES = M_TILES;
    float h_reg[EP_PASSES][8];
    #pragma unroll
    for (int p = 0; p < EP_PASSES; ++p) {
        int mr = hw + p * 16;
        if (mr < M) {
            const float4* yp = reinterpret_cast<const float4*>(&smem.h_lds[mr][l16 * 8]);
            float4 y0 = yp[0], y1 = yp[1];
            uint4 rv = *reinterpret_cast<const uint4*>(Residual + (int64_t)mr * 5120 + blk * 128 + l16 * 8);
            h_reg[p][0] = y0.x + bf16_to_f32(rv.x & 0xFFFFu);
            h_reg[p][1] = y0.y + bf16_to_f32(rv.x >> 16);
            h_reg[p][2] = y0.z + bf16_to_f32(rv.y & 0xFFFFu);
            h_reg[p][3] = y0.w + bf16_to_f32(rv.y >> 16);
            h_reg[p][4] = y1.x + bf16_to_f32(rv.z & 0xFFFFu);
            h_reg[p][5] = y1.y + bf16_to_f32(rv.z >> 16);
            h_reg[p][6] = y1.z + bf16_to_f32(rv.w & 0xFFFFu);
            h_reg[p][7] = y1.w + bf16_to_f32(rv.w >> 16);

            // Stream the updated BF16 residual back out immediately (16 B coalesced/lane).
            uint4 out_ro = {
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][0])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][1])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][2])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][3])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][4])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][5])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][6])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][7])) << 16)
            };
            *reinterpret_cast<uint4*>(Ro_out + (int64_t)mr * 5120 + blk * 128 + l16 * 8) = out_ro;

            // Publish this block's 128-column sum-of-squares into L2-hot Ssq_part[mr, blk].
            float sq = h_reg[p][0]*h_reg[p][0] + h_reg[p][1]*h_reg[p][1]
                     + h_reg[p][2]*h_reg[p][2] + h_reg[p][3]*h_reg[p][3]
                     + h_reg[p][4]*h_reg[p][4] + h_reg[p][5]*h_reg[p][5]
                     + h_reg[p][6]*h_reg[p][6] + h_reg[p][7]*h_reg[p][7];
            sq = lane16_sum_valu(sq);
            if (l16 == 0) ssq_cur[mr * 40 + blk] = sq;
        }
    }

    // GL2 Agent-Scoped Grid Barrier #1 (40 arrivals):
    // __ATOMIC_RELEASE flushes this block's Ssq_part writes to GL2 before incrementing
    // Arrive[slot]; __ATOMIC_ACQUIRE spin-wait guarantees all 40 blocks' partials are visible.
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_fetch_add(&Arrive[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&Arrive[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 40u) {}
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Epilogue Stage 3: Full-Row GemmaRMSNorm + Local VALU FWHT-128 + Local Amax
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int p = 0; p < EP_PASSES; ++p) {
        int mr = hw + p * 16;
        if (mr < M) {
            // 16 lanes cooperatively sum all 40 block partials (16 + 16 + 8 = 40).
            const float* sp = ssq_cur + mr * 40;
            float ssq = sp[l16] + sp[l16 + 16] + ((l16 < 8) ? sp[l16 + 32] : 0.0f);
            ssq = lane16_sum_valu(ssq);
            if constexpr (BF16_OUT) {
                // Layer 63 final norm: emit BF16 hidden states directly, skipping FWHT & barrier #2.
                float inv_rms = rsqrtf(ssq * (1.0f / 5120.0f) + eps);
                uint4 out_h = {
                    static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][0] * w_f[0] * inv_rms)) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][1] * w_f[1] * inv_rms)) << 16),
                    static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][2] * w_f[2] * inv_rms)) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][3] * w_f[3] * inv_rms)) << 16),
                    static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][4] * w_f[4] * inv_rms)) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][5] * w_f[5] * inv_rms)) << 16),
                    static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][6] * w_f[6] * inv_rms)) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][7] * w_f[7] * inv_rms)) << 16)
                };
                *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(Q_out) + (int64_t)mr * 5120 + blk * 128 + l16 * 8) = out_h;
            } else {
                // Fuse 1/sqrt(128) into inv_rms, run local FWHT-128 on this block's 128 cols,
                // and publish this block's max (or INT4 group scale for I4_SB_OUT) to Amax_part.
                float inv_rms_h = rsqrtf(ssq * (1.0f / 5120.0f) + eps) * 0.08838834764831845f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) h_reg[p][i] *= w_f[i] * inv_rms_h;
                fwht128_16lane_valu(h_reg[p], lane);
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(h_reg[p][i]));
                am = lane16_max_valu(am);
                if (l16 == 0) {
                    if constexpr (I4_SB_OUT) {
                        amax_cur[mr * 40 + blk] = fmaxf(am * (1.0f / 7.0f), 1e-12f);
                    } else {
                        amax_cur[mr * 40 + blk] = am;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue Stage 4: Grid Barrier #2 (80 arrivals) + Final Quantization Store
    // -------------------------------------------------------------------------
    if constexpr (!BF16_OUT) {
        // Monotonic second-phase barrier on the same Arrive[slot] counter (40 -> 80).
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(&Arrive[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while (__hip_atomic_load(&Arrive[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 80u) {}
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < EP_PASSES; ++p) {
            int mr = hw + p * 16;
            if constexpr (I4_SB_OUT) {
                // W3Rot-SB mode=129: factor each group's INT4 scale into shared row base_s
                // and integer multiplier mg in [1..255], writing directly to WMMA-tiled Xa_out.
                uint32_t* Xa_out = reinterpret_cast<uint32_t*>(Q_out);
                int half_out = l16 >> 3;
                int d_out = l16 & 7;
                int mt_r = mr >> 4;
                int r_in = mr & 15;
                int64_t xa_idx = (((int64_t)mt_r * 40 + blk) * 32 + (half_out * 16 + r_in)) * 8 + d_out;
                if (mr < M) {
                    const float* ap = amax_cur + mr * 40;
                    float row_max_sc = fmaxf(ap[l16], ap[l16 + 16]);
                    if (l16 < 8) row_max_sc = fmaxf(row_max_sc, ap[l16 + 32]);
                    row_max_sc = lane16_max_valu(row_max_sc);
                    float my_sc = ap[blk];
                    float base_s = row_max_sc * (1.0f / 255.0f);
                    float inv_base = (base_s > 0.0f) ? (1.0f / base_s) : 0.0f;
                    int mg = static_cast<int>(ceilf(my_sc * inv_base));
                    if (mg < 1) mg = 1;
                    if (mg > 255) mg = 255;
                    float sc = static_cast<float>(mg) * base_s;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    if (l16 == 0) {
                        // S_out layout: [0..39] float sc, [40..79] int32 mg, [80] float base_s.
                        S_out[(int64_t)blk * M_PAD + mr] = sc;
                        reinterpret_cast<int32_t*>(S_out)[(int64_t)(40 + blk) * M_PAD + mr] = mg;
                        if (blk == 0) S_out[(int64_t)80 * M_PAD + mr] = base_s;
                    }
                    Xa_out[xa_idx] = pack_8x_f32_to_paiton_i4(h_reg[p], inv_sc);
                } else {
                    // Zero-pad trailing rows (M <= mr < M_PAD) so downstream W3A4 WMMA reads clean zeros.
                    if (l16 == 0) {
                        S_out[(int64_t)blk * M_PAD + mr] = 0.0f;
                        reinterpret_cast<int32_t*>(S_out)[(int64_t)(40 + blk) * M_PAD + mr] = 0;
                        if (blk == 0) S_out[(int64_t)80 * M_PAD + mr] = 0.0f;
                    }
                    Xa_out[xa_idx] = 0u;
                }
            } else if (mr < M) {
                // Rowwise FP8 E4M3FN quantization: reduce row-wide amax across all 40 blocks.
                const float* ap = amax_cur + mr * 40;
                float am = fmaxf(ap[l16], ap[l16 + 16]);
                if (l16 < 8) am = fmaxf(am, ap[l16 + 32]);
                am = lane16_max_valu(am);
                float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
                float inv_sc = 1.0f / sc;
                if (blk == 0 && l16 == 0) S_out[mr] = sc;

                // Pack 8 clamped FP8 bytes into uint2 via RDNA4 v_cvt_pk_fp8_f32.
                uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(h_reg[p][0] * inv_sc, -448.0f), 448.0f),
                    fminf(fmaxf(h_reg[p][1] * inv_sc, -448.0f), 448.0f), 0u, false);
                pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(h_reg[p][2] * inv_sc, -448.0f), 448.0f),
                    fminf(fmaxf(h_reg[p][3] * inv_sc, -448.0f), 448.0f), pk0, true);
                uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(h_reg[p][4] * inv_sc, -448.0f), 448.0f),
                    fminf(fmaxf(h_reg[p][5] * inv_sc, -448.0f), 448.0f), 0u, false);
                pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(h_reg[p][6] * inv_sc, -448.0f), 448.0f),
                    fminf(fmaxf(h_reg[p][7] * inv_sc, -448.0f), 448.0f), pk1, true);
                *reinterpret_cast<uint2*>(Q_out + (int64_t)mr * 5120 + blk * 128 + l16 * 8) = {pk0, pk1};
            }
        }
    }
    // Graph-safe ring-buffer maintenance: clear the NEXT slot's arrival counter before
    // exiting so back-to-back megakernel sites never need an extra hipMemsetAsync launch.
    if (blk == 0 && tid == 0) {
        __hip_atomic_store(&Arrive[next_slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// KERNEL B: Split-K=2 Reduce + Residual + GemmaRMSNorm + FWHT-128 + FP8 / BF16
// ============================================================================
// Second stage of the 33 <= M <= 64 Split-K=2 path (used for Layer 63 BF16_OUT
// and FP8 outputs). Grid: (M,), 1 workgroup per token row. Sums the two FP32
// K-halves from Part[2, M, 5120], applies Xs[m], fuses residual add + Ro_out +
// GemmaRMSNorm + VALU FWHT-128 + FP8/BF16 output without writing intermediate Y.
template <int WAVES, int CHUNKS_PER_WAVE, bool BF16_OUT = false>
__global__ __launch_bounds__(WAVES * 32, 2)
void w3_splitk2_reduce_rms_fwht_fp8_kernel(
    const float* __restrict__ Part,
    const float* __restrict__ Xs,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    float eps,
    uint8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    uint16_t* __restrict__ Ro_out,
    int M
) {
    constexpr int K = 5120;
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    __shared__ float smem[32];

    const float* p0_row = Part + (int64_t)m * K;
    const float* p1_row = Part + (int64_t)(M + m) * K;
    const uint16_t* r_row = Residual + (int64_t)m * K;
    uint16_t* ro_row      = Ro_out + (int64_t)m * K;
    uint8_t* q_row        = Q_out + (int64_t)m * K;
    float xs = Xs[m];

    float x[CHUNKS_PER_WAVE][8];
    uint4 w_raw[CHUNKS_PER_WAVE];
    float sq = 0.0f;

    // Pass 1: reduce Split-K=2 halves (p0 + p1) * xs + Residual, emit BF16 Ro_out,
    // prefetch norm Weight, and accumulate local sum-of-squares.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
        float4 a0 = *reinterpret_cast<const float4*>(p0_row + col);
        float4 a1 = *reinterpret_cast<const float4*>(p0_row + col + 4);
        float4 b0 = *reinterpret_cast<const float4*>(p1_row + col);
        float4 b1 = *reinterpret_cast<const float4*>(p1_row + col + 4);
        uint4 rv  = *reinterpret_cast<const uint4*>(r_row + col);
        w_raw[c]  = *reinterpret_cast<const uint4*>(Weight + col);

        float s0 = (a0.x + b0.x) * xs + bf16_to_f32(rv.x & 0xFFFFu);
        float s1 = (a0.y + b0.y) * xs + bf16_to_f32(rv.x >> 16);
        float s2 = (a0.z + b0.z) * xs + bf16_to_f32(rv.y & 0xFFFFu);
        float s3 = (a0.w + b0.w) * xs + bf16_to_f32(rv.y >> 16);
        float s4 = (a1.x + b1.x) * xs + bf16_to_f32(rv.z & 0xFFFFu);
        float s5 = (a1.y + b1.y) * xs + bf16_to_f32(rv.z >> 16);
        float s6 = (a1.z + b1.z) * xs + bf16_to_f32(rv.w & 0xFFFFu);
        float s7 = (a1.w + b1.w) * xs + bf16_to_f32(rv.w >> 16);

        x[c][0] = s0; x[c][1] = s1; x[c][2] = s2; x[c][3] = s3;
        x[c][4] = s4; x[c][5] = s5; x[c][6] = s6; x[c][7] = s7;
        sq += s0*s0 + s1*s1 + s2*s2 + s3*s3 + s4*s4 + s5*s5 + s6*s6 + s7*s7;

        uint4 out_ro = {
            (uint32_t)f32_to_bf16_rn(s0) | ((uint32_t)f32_to_bf16_rn(s1) << 16),
            (uint32_t)f32_to_bf16_rn(s2) | ((uint32_t)f32_to_bf16_rn(s3) << 16),
            (uint32_t)f32_to_bf16_rn(s4) | ((uint32_t)f32_to_bf16_rn(s5) << 16),
            (uint32_t)f32_to_bf16_rn(s6) | ((uint32_t)f32_to_bf16_rn(s7) << 16)
        };
        *reinterpret_cast<uint4*>(ro_row + col) = out_ro;
    }

    // Row-wide RMSNorm reduction across WAVES.
    float w_sq = wave32_sum_valu(sq);
    if (lane == 0) smem[wid] = w_sq;
    lds_barrier();

    float total_sq = (lane < WAVES) ? smem[lane] : 0.0f;
    total_sq = wave32_sum_valu(total_sq);
    if constexpr (BF16_OUT) {
        // Layer 63 final norm path: write BF16 directly and return.
        float inv_rms = rsqrtf(total_sq * (1.0f / 5120.0f) + eps);
        uint16_t* h_row = reinterpret_cast<uint16_t*>(Q_out) + (int64_t)m * K;
        #pragma unroll
        for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
            int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
            const uint32_t wa[4] = {w_raw[c].x, w_raw[c].y, w_raw[c].z, w_raw[c].w};
            uint32_t ou[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float v0 = x[c][2 * p + 0] * (bf16_to_f32(wa[p] & 0xFFFFu) + 1.0f) * inv_rms;
                float v1 = x[c][2 * p + 1] * (bf16_to_f32(wa[p] >> 16)     + 1.0f) * inv_rms;
                ou[p] = (uint32_t)f32_to_bf16_rn(v0) | ((uint32_t)f32_to_bf16_rn(v1) << 16);
            }
            *reinterpret_cast<uint4*>(h_row + col) = {ou[0], ou[1], ou[2], ou[3]};
        }
        return;
    }
    // Pass 2: GemmaRMSNorm + 1/sqrt(128) + VALU FWHT-128 + rowwise amax.
    float inv_rms_h = rsqrtf(total_sq * (1.0f / 5120.0f) + eps) * 0.08838834764831845f;

    float amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        const uint32_t wa[4] = {w_raw[c].x, w_raw[c].y, w_raw[c].z, w_raw[c].w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            x[c][2 * p + 0] *= (bf16_to_f32(wa[p] & 0xFFFFu) + 1.0f) * inv_rms_h;
            x[c][2 * p + 1] *= (bf16_to_f32(wa[p] >> 16)     + 1.0f) * inv_rms_h;
        }
        fwht128_16lane_valu(x[c], lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(x[c][i]));
    }

    // Reduce row-wide amax and quantize to FP8 E4M3FN.
    float w_amax = wave32_max_valu(amax);
    if (lane == 0) smem[wid] = w_amax;
    lds_barrier();

    float total_amax = (lane < WAVES) ? smem[lane] : 0.0f;
    total_amax = wave32_max_valu(total_amax);

    float sc = fmaxf(total_amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) S_out[m] = sc;

    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
        uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(x[c][0] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(x[c][1] * inv_sc, -448.0f), 448.0f), 0u, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(x[c][2] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(x[c][3] * inv_sc, -448.0f), 448.0f), pk0, true);
        uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(x[c][4] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(x[c][5] * inv_sc, -448.0f), 448.0f), 0u, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(x[c][6] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(x[c][7] * inv_sc, -448.0f), 448.0f), pk1, true);
        *reinterpret_cast<uint2*>(q_row + col) = {pk0, pk1};
    }
}

// ============================================================================
// Split-K=2 W3 GEMV Stage (for 33 <= M <= 64, M_TILES = 3 or 4)
// ============================================================================
// Grid: dim3(80, 2), Block: 128 threads (4 Wave32s, 3 blocks/CU occupancy).
// 80 N-blocks x 4 waves x 16 cols = 5120 output columns; blockIdx.y splits K
// into two halves to double parallelism across all 64 CUs without needing a
// grid barrier. Writes FP32 partial sums into Part[sk_id, M, 5120] for the
// fused reduce+norm+FWHT+quant kernel immediately following it.
template <int M_TILES, int WAVES, bool G128_XS = false>
__global__ __launch_bounds__(WAVES * 32, 3)
void w3_splitk2_gemv_mega_kernel(
    const uint4* __restrict__ Wk,
    const uint32_t* __restrict__ Sk,
    const uint8_t* __restrict__ X,
    const float* __restrict__ Xs_g128,
    float* __restrict__ Part,
    int M, int K
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144;
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;
    __shared__ uint8_t x_lds[2 * BUF_BYTES];
    __shared__ float xs_lds[G128_XS ? 2 : 1][G128_XS ? 2 : 1][G128_XS ? 64 : 1];

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;
    int n_tile = blockIdx.x * WAVES + wid;
    int sk_id  = blockIdx.y; // 0 = first half of K super-groups, 1 = second half

    // Partition the K/256 super-groups evenly across the 2 Split-K slices.
    int n_super = K >> 8;
    int sg_per  = (n_super + 1) >> 1;
    int sg_beg  = sk_id * sg_per;
    int sg_end  = min(sg_beg + sg_per, n_super);

    int64_t base_sg = (int64_t)n_tile * n_super + sg_beg;
    const uint4* wk_ptr = Wk + base_sg * 96 + lane;
    const uint32_t* sk_ptr = Sk + base_sg * 16 + l16;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    // 128 threads cooperatively load 16 rows x 8 uint4s (128 B/row) per pass into LDS.
    constexpr int ROWS_PER_PASS = WAVES * 4;
    constexpr int X_PASSES = (M_PAD + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: prefetch first super-group's NT weights, scales, and LDS activations.
    uint4 c0_cur = nt_load_u4(wk_ptr + 0);
    uint4 c1_cur = nt_load_u4(wk_ptr + 32);
    uint4 c2_cur = nt_load_u4(wk_ptr + 64);
    uint32_t sk_cur = sk_ptr[0];

    int k_init = sg_beg << 8;
    #pragma unroll
    for (int p = 0; p < X_PASSES; ++p) {
        int mr = p * ROWS_PER_PASS + x_row0;
        if (mr < M_PAD) {
            uint4 v = {0u,0u,0u,0u};
            if (mr < M) v = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_init + x_col16);
            *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col16) = v;
        }
    }
    if constexpr (G128_XS) {
        if (tid < 128) {
            xs_lds[0][tid >> 6][tid & 63] = Xs_g128[(sg_beg * 2 + (tid >> 6)) * 64 + (tid & 63)];
        }
    }
    lds_barrier();

    // Double-buffered super-group K-loop (2 x 128-element groups per iteration).
    int n_iters = sg_end - sg_beg;
    int xs_buf = 0;
    for (int it = 0; it < n_iters; ++it) {
        int k_off = (sg_beg + it) << 8;
        // Prefetch group 1 activations into registers while computing group 0.
        uint4 x_g1_reg[X_PASSES];
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M) x_g1_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_off + 128 + x_col16);
            else x_g1_reg[p] = {0u,0u,0u,0u};
        }

        float s0 = __uint_as_float((sk_cur & 0xFFFFu) << 16);
        float s1 = __uint_as_float(sk_cur & 0xFFFF0000u);

        // Group 0: on-the-fly pair unpack + pin_f32x8 keeps VGPRs <= 145 (3 blocks/CU vs 2).
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* xp = x_lds + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 g = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3_pair(c0_cur.x, c0_cur.y, c0_cur.z, c0_cur.w, c1_cur.x, c1_cur.y, pair, b0, b1);
                uint4 a = *reinterpret_cast<const uint4*>(xp + pair * 32);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g);
            }
            accum_group_scale<G128_XS>(acc[mt], g, s0, G128_XS ? &xs_lds[xs_buf][0][0] : nullptr, 0, mt * 16 + (half << 3));
            pin_f32x8(acc[mt]);
        }

        // Stage group 1 activations into LDS buffer 1, then prefetch next super-group.
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) *reinterpret_cast<uint4*>(x_lds + BUF_BYTES + mr * LDS_STRIDE + x_col16) = x_g1_reg[p];
        }
        lds_barrier();

        uint4 c0_nxt, c1_nxt, c2_nxt; uint32_t sk_nxt = 0;
        uint4 x_g0_reg[X_PASSES];
        float xs_nxt_val = 0.0f;
        bool has_nxt = (it + 1 < n_iters);
        if (has_nxt) {
            const uint4* wk_n = wk_ptr + (int64_t)(it + 1) * 96;
            c0_nxt = nt_load_u4(wk_n + 0); c1_nxt = nt_load_u4(wk_n + 32); c2_nxt = nt_load_u4(wk_n + 64);
            sk_nxt = sk_ptr[(int64_t)(it + 1) * 16];
            int k_nxt = (sg_beg + it + 1) << 8;
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M) x_g0_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_nxt + x_col16);
                else x_g0_reg[p] = {0u,0u,0u,0u};
            }
            if constexpr (G128_XS) {
                if (tid < 128) {
                    xs_nxt_val = Xs_g128[((sg_beg + it + 1) * 2 + (tid >> 6)) * 64 + (tid & 63)];
                }
            }
        }

        // Group 1 WMMAs using LDS buffer 1 while next super-group loads travel from HBM.
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* xp = x_lds + BUF_BYTES + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 g = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                i32x2 b0, b1;
                unpack_w3_pair(c1_cur.z, c1_cur.w, c2_cur.x, c2_cur.y, c2_cur.z, c2_cur.w, pair, b0, b1);
                uint4 a = *reinterpret_cast<const uint4*>(xp + pair * 32);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g);
                g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g);
            }
            accum_group_scale<G128_XS>(acc[mt], g, s1, G128_XS ? &xs_lds[xs_buf][0][0] : nullptr, 1, mt * 16 + (half << 3));
            pin_f32x8(acc[mt]);
        }

        // Commit next super-group's K-group 0 into LDS buffer 0 and advance registers.
        if (has_nxt) {
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) *reinterpret_cast<uint4*>(x_lds + mr * LDS_STRIDE + x_col16) = x_g0_reg[p];
            }
            if constexpr (G128_XS) {
                if (tid < 128) {
                    xs_lds[xs_buf ^ 1][tid >> 6][tid & 63] = xs_nxt_val;
                }
                xs_buf ^= 1;
            }
            lds_barrier();
            c0_cur = c0_nxt; c1_cur = c1_nxt; c2_cur = c2_nxt; sk_cur = sk_nxt;
        }
    }

    // Write FP32 partial results for this Split-K slice into Part[sk_id, M, 5120].
    int col = n_tile * 16 + l16;
    float* p_base = Part + (int64_t)sk_id * M * 5120;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) p_base[(int64_t)mr * 5120 + col] = acc[mt][i];
        }
    }
}

extern "C" {

// Host dispatcher: M <= 32 single-launch megakernel emitting FP8 (non-g128: attn_o,
// eager gdn_out, fallback mlp_down). mode=0: direct L2 X loads; mode=1: LDS-staged X.
int rdna4_w3_linear_add_rms_fwht_fp8(
    const void* Wk, const void* Sk, const void* X, const void* Xs,
    const void* Res, const void* W_norm, float eps,
    void* Q_out, void* S_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Amax_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, hipStream_t stream
) {
    (void)Part_buf;
    if (M <= 0 || M > 32 || (K & 255) != 0) return -1;
    int mt = (M + 15) >> 4;
    #define LM(MT, L) w3_linear_rms_fwht_mega40_kernel<MT, L><<<40, 256, 0, stream>>>( \
        (const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs, \
        (const uint16_t*)Res, (const uint16_t*)W_norm, eps, \
        (uint8_t*)Q_out, (float*)S_out, (uint16_t*)Ro_out, \
        (float*)Ssq_part, (float*)Amax_part, (uint32_t*)Arrive, M, K, slot, next_slot)
    if (mode == 0) {
        if (mt == 1) LM(1, false);
        else LM(2, false);
    } else if (mode == 1 && mt == 2) {
        LM(2, true);
    } else {
        return -2;
    }
    #undef LM
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// ============================================================================
// Split-K=2 Reduce + Residual + GemmaRMSNorm + FWHT-128 -> Paiton INT4 (mode=128/129)
// ============================================================================
// Grid: (Mp,) where Mp = align16(M). Produces exact Paiton WMMA-tiled INT4 Xa
// ([Mp/16, 40, 32, 8] uint32) and Xs ([40, Mp] f32 for mode=128, or [81, Mp] f32
// for W3Rot-SB mode=129 with per-row base_s and integer group multipliers mg).
template <int WAVES, int CHUNKS_PER_WAVE, bool IS_SB = false>
__global__ __launch_bounds__(WAVES * 32, 2)
void w3_splitk2_reduce_rms_fwht_i4_kernel(
    const float* __restrict__ Part,
    const float* __restrict__ Xs_in,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    float eps,
    uint32_t* __restrict__ Xa_out,
    float* __restrict__ Xs_out,
    uint16_t* __restrict__ Ro_out,
    int M, int Mp
) {
    constexpr int K = 5120;
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;
    int mt   = m >> 4;
    int r_in = m & 15;
    int half_out = l16 >> 3;
    int d_out = l16 & 7;

    // Padded tail rows (M <= m < Mp): zero out Xa_out and Xs_out tiles so downstream
    // 16-row W3A4 WMMA tiles never accumulate stale garbage from unused rows.
    if (m >= M) {
        #pragma unroll
        for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
            int kg = ((wid * CHUNKS_PER_WAVE + c) << 1) + half;
            if (l16 == 0) {
                Xs_out[(int64_t)kg * Mp + m] = 0.0f;
                if constexpr (IS_SB) {
                    reinterpret_cast<int32_t*>(Xs_out)[(int64_t)(40 + kg) * Mp + m] = 0;
                }
            }
            int64_t xa_idx = (((int64_t)mt * 40 + kg) * 32 + (half_out * 16 + r_in)) * 8 + d_out;
            Xa_out[xa_idx] = 0u;
        }
        if constexpr (IS_SB) {
            if (tid == 0) Xs_out[(int64_t)80 * Mp + m] = 0.0f;
        }
        return;
    }

    __shared__ float smem[32];
    const float* p0_row = Part + (int64_t)m * K;
    const float* p1_row = Part + (int64_t)(M + m) * K;
    const uint16_t* r_row = Residual + (int64_t)m * K;
    uint16_t* ro_row      = Ro_out + (int64_t)m * K;
    float xs = Xs_in[m];

    float x[CHUNKS_PER_WAVE][8];
    uint4 w_raw[CHUNKS_PER_WAVE];
    float sq = 0.0f;

    // Pass 1: combine Split-K=2 halves, add Residual, write BF16 Ro_out, and sum squares.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
        float4 a0 = *reinterpret_cast<const float4*>(p0_row + col);
        float4 a1 = *reinterpret_cast<const float4*>(p0_row + col + 4);
        float4 b0 = *reinterpret_cast<const float4*>(p1_row + col);
        float4 b1 = *reinterpret_cast<const float4*>(p1_row + col + 4);
        uint4 rv  = *reinterpret_cast<const uint4*>(r_row + col);
        w_raw[c]  = *reinterpret_cast<const uint4*>(Weight + col);

        float s0 = (a0.x + b0.x) * xs + bf16_to_f32(rv.x & 0xFFFFu);
        float s1 = (a0.y + b0.y) * xs + bf16_to_f32(rv.x >> 16);
        float s2 = (a0.z + b0.z) * xs + bf16_to_f32(rv.y & 0xFFFFu);
        float s3 = (a0.w + b0.w) * xs + bf16_to_f32(rv.y >> 16);
        float s4 = (a1.x + b1.x) * xs + bf16_to_f32(rv.z & 0xFFFFu);
        float s5 = (a1.y + b1.y) * xs + bf16_to_f32(rv.z >> 16);
        float s6 = (a1.z + b1.z) * xs + bf16_to_f32(rv.w & 0xFFFFu);
        float s7 = (a1.w + b1.w) * xs + bf16_to_f32(rv.w >> 16);

        x[c][0]=s0; x[c][1]=s1; x[c][2]=s2; x[c][3]=s3;
        x[c][4]=s4; x[c][5]=s5; x[c][6]=s6; x[c][7]=s7;
        sq += s0*s0 + s1*s1 + s2*s2 + s3*s3 + s4*s4 + s5*s5 + s6*s6 + s7*s7;

        uint4 out_ro = {
            (uint32_t)f32_to_bf16_rn(s0) | ((uint32_t)f32_to_bf16_rn(s1) << 16),
            (uint32_t)f32_to_bf16_rn(s2) | ((uint32_t)f32_to_bf16_rn(s3) << 16),
            (uint32_t)f32_to_bf16_rn(s4) | ((uint32_t)f32_to_bf16_rn(s5) << 16),
            (uint32_t)f32_to_bf16_rn(s6) | ((uint32_t)f32_to_bf16_rn(s7) << 16)
        };
        *reinterpret_cast<uint4*>(ro_row + col) = out_ro;
    }

    // Row-wide RMSNorm reduction + fused 1/sqrt(128) Hadamard normalization.
    float w_sq = wave32_sum_valu(sq);
    if (lane == 0) smem[wid] = w_sq;
    lds_barrier();

    float total_sq = (lane < WAVES) ? smem[lane] : 0.0f;
    total_sq = wave32_sum_valu(total_sq);
    float inv_rms_h = rsqrtf(total_sq * (1.0f / 5120.0f) + eps) * 0.08838834764831845f;

    // Pass 2: GemmaRMSNorm + VALU FWHT-128 + per-group-128 INT4 scale (max / 7).
    float sc_arr[CHUNKS_PER_WAVE];
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        const uint32_t wa[4] = {w_raw[c].x, w_raw[c].y, w_raw[c].z, w_raw[c].w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            x[c][2 * p + 0] *= (bf16_to_f32(wa[p] & 0xFFFFu) + 1.0f) * inv_rms_h;
            x[c][2 * p + 1] *= (bf16_to_f32(wa[p] >> 16)     + 1.0f) * inv_rms_h;
        }
        fwht128_16lane_valu(x[c], lane);
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(x[c][i]));
        am = lane16_max_valu(am);
        sc_arr[c] = fmaxf(am * (1.0f / 7.0f), 1e-12f);
    }

    // Optional W3Rot-SB super-block reduction: compute per-row base_s = max_g(sc_g) / 255.
    float base_s = 0.0f;
    float inv_base = 0.0f;
    if constexpr (IS_SB) {
        float my_sg = sc_arr[0];
        if constexpr (CHUNKS_PER_WAVE > 1) {
            #pragma unroll
            for (int c = 1; c < CHUNKS_PER_WAVE; ++c) my_sg = fmaxf(my_sg, sc_arr[c]);
        }
        my_sg = fmaxf(my_sg, valu_xor16(my_sg));
        lds_barrier();
        if (lane == 0) smem[wid] = my_sg;
        lds_barrier();
        float row_max_sg = (lane < WAVES) ? smem[lane] : 0.0f;
        row_max_sg = fmaxf(row_max_sg, valu_xor1(row_max_sg));
        row_max_sg = fmaxf(row_max_sg, valu_xor2(row_max_sg));
        row_max_sg = fmaxf(row_max_sg, valu_xor4(row_max_sg));
        row_max_sg = fmaxf(row_max_sg, valu_xor8(row_max_sg));
        row_max_sg = fmaxf(row_max_sg, valu_xor16(row_max_sg));
        base_s = row_max_sg * (1.0f / 255.0f);
        inv_base = (base_s > 0.0f) ? (1.0f / base_s) : 0.0f;
        if (tid == 0) Xs_out[(int64_t)80 * Mp + m] = base_s;
    }

    // Pass 3: quantize scales (if IS_SB) and pack INT4 directly into WMMA-tiled Xa_out.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int kg = ((wid * CHUNKS_PER_WAVE + c) << 1) + half;
        float sc = sc_arr[c];
        if constexpr (IS_SB) {
            int mg = static_cast<int>(ceilf(sc * inv_base));
            if (mg < 1) mg = 1;
            if (mg > 255) mg = 255;
            sc = static_cast<float>(mg) * base_s;
            if (l16 == 0) {
                Xs_out[(int64_t)kg * Mp + m] = sc;
                reinterpret_cast<int32_t*>(Xs_out)[(int64_t)(40 + kg) * Mp + m] = mg;
            }
        } else {
            if (l16 == 0) Xs_out[(int64_t)kg * Mp + m] = sc;
        }
        int64_t xa_idx = (((int64_t)mt * 40 + kg) * 32 + (half_out * 16 + r_in)) * 8 + d_out;
        Xa_out[xa_idx] = pack_8x_f32_to_paiton_i4(x[c], 1.0f / sc);
    }
}

extern "C" {

// Host dispatcher: 33 <= M <= 64 Split-K=2 -> INT4 (mode=128) with rowwise input scales.
int rdna4_w3_linear_add_rms_fwht_i4(
    const void* Wk, const void* Sk, const void* X, const void* Xs,
    const void* Res, const void* W_norm, float eps,
    void* Xa_out, void* Xs_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, hipStream_t stream
) {
    (void)Ssq_part; (void)Arrive; (void)slot; (void)next_slot;
    if (M <= 32 || M > 64 || (K & 255) != 0 || mode != 2) return -1;
    int Mp = ((M + 15) >> 4) << 4;
    int mt = Mp >> 4;
    dim3 g(80, 2);
    if (mt == 3) w3_splitk2_gemv_mega_kernel<3, 4, false><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, nullptr, (float*)Part_buf, M, K);
    else w3_splitk2_gemv_mega_kernel<4, 4, false><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, nullptr, (float*)Part_buf, M, K);
    w3_splitk2_reduce_rms_fwht_i4_kernel<10, 2, false><<<Mp, 320, 0, stream>>>(
        (const float*)Part_buf, (const float*)Xs, (const uint16_t*)Res, (const uint16_t*)W_norm,
        eps, (uint32_t*)Xa_out, (float*)Xs_out, (uint16_t*)Ro_out, M, Mp);
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher: 1 <= M <= 64 -> W3Rot-SB INT4 (mode=129) with rowwise input scales.
// Uses single-launch 40-block megakernel for M <= 32 (mode 0/1) and Split-K=2 for 33..64 (mode 2).
// Note: in mode 0/1, Part_buf is repurposed as the 40-block Amax_part scratch buffer.
int rdna4_w3_linear_add_rms_fwht_i4_sb(
    const void* Wk, const void* Sk, const void* X, const void* Xs,
    const void* Res, const void* W_norm, float eps,
    void* Xa_out, void* Xs_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, hipStream_t stream
) {
    if (M <= 0 || M > 64 || (K & 255) != 0) return -1;
    int Mp = ((M + 15) >> 4) << 4;
    int mt = Mp >> 4;
    if (mode == 0 || mode == 1) {
        if (M > 32) return -2;
        #define LM_I4(MT, L) w3_linear_rms_fwht_mega40_kernel<MT, L, false, false, true><<<40, 256, 0, stream>>>( \
            (const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs, \
            (const uint16_t*)Res, (const uint16_t*)W_norm, eps, \
            (uint8_t*)Xa_out, (float*)Xs_out, (uint16_t*)Ro_out, \
            (float*)Ssq_part, (float*)Part_buf, (uint32_t*)Arrive, M, K, slot, next_slot)
        if (mode == 0) { if (mt == 1) LM_I4(1, false); else LM_I4(2, false); }
        else if (mt == 2) LM_I4(2, true);
        else return -2;
        #undef LM_I4
        return static_cast<int>(hipGetLastError());
    }
    if (M <= 32 || mode != 2) return -2;
    dim3 g(80, 2);
    if (mt == 3) w3_splitk2_gemv_mega_kernel<3, 4, false><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, nullptr, (float*)Part_buf, M, K);
    else w3_splitk2_gemv_mega_kernel<4, 4, false><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, nullptr, (float*)Part_buf, M, K);
    w3_splitk2_reduce_rms_fwht_i4_kernel<10, 2, true><<<Mp, 320, 0, stream>>>(
        (const float*)Part_buf, (const float*)Xs, (const uint16_t*)Res, (const uint16_t*)W_norm,
        eps, (uint32_t*)Xa_out, (float*)Xs_out, (uint16_t*)Ro_out, M, Mp);
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher: M <= 32 FP8 output consuming per-K-group-128 activation scales directly
// from fused c5_gdn_verify_single (gdn_out) or c3_w3_gate_up_silu_quant (mlp_down).
int rdna4_w3_linear_add_rms_fwht_fp8_g128(
    const void* Wk, const void* Sk, const void* X, const void* Xs_g128, const void* Xs_ones,
    const void* Res, const void* W_norm, float eps,
    void* Q_out, void* S_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Amax_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, hipStream_t stream
) {
    (void)Xs_ones; (void)Part_buf;
    if (M <= 0 || M > 32 || (K & 255) != 0) return -1;
    int mt = (M + 15) >> 4;
    #define LM(MT, L) w3_linear_rms_fwht_mega40_kernel<MT, L, true><<<40, 256, 0, stream>>>( \
        (const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, \
        (const uint16_t*)Res, (const uint16_t*)W_norm, eps, \
        (uint8_t*)Q_out, (float*)S_out, (uint16_t*)Ro_out, \
        (float*)Ssq_part, (float*)Amax_part, (uint32_t*)Arrive, M, K, slot, next_slot)
    if (mode == 0) {
        if (mt == 1) LM(1, false);
        else LM(2, false);
    } else if (mode == 1 && mt == 2) {
        LM(2, true);
    } else {
        return -2;
    }
    #undef LM
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher: 33 <= M <= 64 Split-K=2 -> INT4 (mode=128) with per-K-group-128 input scales.
// Because g128 scales are already applied inside the GEMV stage, the reduce stage multiplies
// by Xs_ones (all 1.0f) so it reuses the exact same reduce kernel without branching.
int rdna4_w3_linear_add_rms_fwht_i4_g128(
    const void* Wk, const void* Sk, const void* X, const void* Xs_g128, const void* Xs_ones,
    const void* Res, const void* W_norm, float eps,
    void* Xa_out, void* Xs_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, hipStream_t stream
) {
    (void)Ssq_part; (void)Arrive; (void)slot; (void)next_slot;
    if (M <= 32 || M > 64 || (K & 255) != 0 || mode != 2) return -1;
    int Mp = ((M + 15) >> 4) << 4;
    int mt = Mp >> 4;
    if (mt == 3) {
        w3_splitk2_gemv_mega_kernel<3, 4, true><<<dim3(80, 2), 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, (float*)Part_buf, M, K);
    } else {
        w3_splitk2_gemv_mega_kernel<4, 4, true><<<dim3(80, 2), 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, (float*)Part_buf, M, K);
    }
    w3_splitk2_reduce_rms_fwht_i4_kernel<10, 2, false><<<Mp, 320, 0, stream>>>(
        (const float*)Part_buf, (const float*)Xs_ones, (const uint16_t*)Res, (const uint16_t*)W_norm,
        eps, (uint32_t*)Xa_out, (float*)Xs_out, (uint16_t*)Ro_out, M, Mp);
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher: 1 <= M <= 64 -> W3Rot-SB INT4 (mode=129) with per-K-group-128 input scales.
int rdna4_w3_linear_add_rms_fwht_i4_g128_sb(
    const void* Wk, const void* Sk, const void* X, const void* Xs_g128, const void* Xs_ones,
    const void* Res, const void* W_norm, float eps,
    void* Xa_out, void* Xs_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, hipStream_t stream
) {
    if (M <= 0 || M > 64 || (K & 255) != 0) return -1;
    int Mp = ((M + 15) >> 4) << 4;
    int mt = Mp >> 4;
    if (mode == 0 || mode == 1) {
        if (M > 32) return -2;
        #define LM_I4G(MT, L) w3_linear_rms_fwht_mega40_kernel<MT, L, true, false, true><<<40, 256, 0, stream>>>( \
            (const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, \
            (const uint16_t*)Res, (const uint16_t*)W_norm, eps, \
            (uint8_t*)Xa_out, (float*)Xs_out, (uint16_t*)Ro_out, \
            (float*)Ssq_part, (float*)Part_buf, (uint32_t*)Arrive, M, K, slot, next_slot)
        if (mode == 0) { if (mt == 1) LM_I4G(1, false); else LM_I4G(2, false); }
        else if (mt == 2) LM_I4G(2, true);
        else return -2;
        #undef LM_I4G
        return static_cast<int>(hipGetLastError());
    }
    if (M <= 32 || mode != 2) return -2;
    if (mt == 3) {
        w3_splitk2_gemv_mega_kernel<3, 4, true><<<dim3(80, 2), 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, (float*)Part_buf, M, K);
    } else {
        w3_splitk2_gemv_mega_kernel<4, 4, true><<<dim3(80, 2), 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, (float*)Part_buf, M, K);
    }
    w3_splitk2_reduce_rms_fwht_i4_kernel<10, 2, true><<<Mp, 320, 0, stream>>>(
        (const float*)Part_buf, (const float*)Xs_ones, (const uint16_t*)Res, (const uint16_t*)W_norm,
        eps, (uint32_t*)Xa_out, (float*)Xs_out, (uint16_t*)Ro_out, M, Mp);
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher: Final layer (Layer 63) fused W3 mlp_down + residual add + GemmaRMSNorm -> BF16.
// Supports both per-group-128 (is_g128=1, fused MLP path) and per-row (is_g128=0, Xs_ones holds Xs)
// across M = 1..32 (single-launch megakernel) and M = 33..64 (Split-K=2 + BF16 reduce).
int rdna4_w3_linear_add_rms_bf16_g128(
    const void* Wk, const void* Sk, const void* X, const void* Xs_g128, const void* Xs_ones,
    const void* Res, const void* W_norm, float eps,
    void* H_out, void* Ro_out,
    void* Part_buf, void* Ssq_part, void* Arrive,
    int M, int K, int mode, int slot, int next_slot, int is_g128, hipStream_t stream
) {
    if (M <= 0 || M > 64 || (K & 255) != 0) return -1;
    int mt = (M + 15) >> 4;
    if (mode == 0 || mode == 1) {
        if (M > 32) return -2;
        #define LM_BF(MT, L, G128) w3_linear_rms_fwht_mega40_kernel<MT, L, G128, true><<<40, 256, 0, stream>>>( \
            (const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)(G128 ? Xs_g128 : Xs_ones), \
            (const uint16_t*)Res, (const uint16_t*)W_norm, eps, \
            (uint8_t*)H_out, nullptr, (uint16_t*)Ro_out, \
            (float*)Ssq_part, nullptr, (uint32_t*)Arrive, M, K, slot, next_slot)
        if (is_g128) {
            if (mode == 0) { if (mt == 1) LM_BF(1, false, true); else LM_BF(2, false, true); }
            else if (mt == 2) LM_BF(2, true, true);
            else return -2;
        } else {
            if (mode == 0) { if (mt == 1) LM_BF(1, false, false); else LM_BF(2, false, false); }
            else if (mt == 2) LM_BF(2, true, false);
            else return -2;
        }
        #undef LM_BF
    } else if (mode == 2) {
        if (M <= 32) return -2;
        dim3 g(80, 2);
        if (is_g128) {
            if (mt == 3) w3_splitk2_gemv_mega_kernel<3, 4, true><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, (float*)Part_buf, M, K);
            else w3_splitk2_gemv_mega_kernel<4, 4, true><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, (const float*)Xs_g128, (float*)Part_buf, M, K);
        } else {
            if (mt == 3) w3_splitk2_gemv_mega_kernel<3, 4, false><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, nullptr, (float*)Part_buf, M, K);
            else w3_splitk2_gemv_mega_kernel<4, 4, false><<<g, 128, 0, stream>>>((const uint4*)Wk, (const uint32_t*)Sk, (const uint8_t*)X, nullptr, (float*)Part_buf, M, K);
        }
        w3_splitk2_reduce_rms_fwht_fp8_kernel<10, 2, true><<<M, 320, 0, stream>>>(
            (const float*)Part_buf, (const float*)Xs_ones, (const uint16_t*)Res, (const uint16_t*)W_norm,
            eps, (uint8_t*)H_out, nullptr, (uint16_t*)Ro_out, M);
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
