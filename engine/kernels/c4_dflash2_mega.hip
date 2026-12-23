// =============================================================================
// c4_dflash2_mega.hip - Fused DFlash2 Decoder-Layer Megakernels
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills, 0 B scratch)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Layer-level megakernels inside each of the 5 DFlash2 drafter decoder layers
// during decode graph execution (M <= 64), covering attention kernel_projection
// -> qkv_proj -> QK-Norm+RoPE, o_proj -> conv -> residual+RMSNorm, and MLP
// kernel_projection -> down_proj -> conv -> residual+next-layer RMSNorm. Even
// after compressing drafter weights to NF4/W4A16, keeping Split-K reduce,
// grouped conv + quant, qkv_proj, QK-Norm+RoPE, o_proj, down_proj, and
// conv+add+RMSNorm in separate launches leaves substantial kernel-launch
// overhead and [M, 5120] / [M, 6144] BF16 HBM round-trips at small M (8..64).
//
// Each megakernel fuses a producer GEMM directly with its downstream conv,
// norm, or RoPE in registers and LDS (zero spills, graph-safe ring slots):
//   1. rdna4_splitk_reduce_conv_t2_quant_g128 (M <= 64, 10x/step):
//      Fuses kernel_projection (1280x5120) Split-K reduction with 2-tap
//      grouped conv and block-128 FP8 quant (0 LDS), eliminating the
//      intermediate [M, 1280] BF16 buffer (-30 to -49 us/step across all
//      decode graph sizes M <= 64).
//   2. rdna4_nf4a8_qkv_qk_norm_rope (M <= 64, 5x/step):
//      48-workgroup single kernel where each workgroup computes one 128-dim
//      head of qkv_proj (6144x5120) and immediately applies QK-RMSNorm + NeoX
//      RoPE in registers/LDS with zero global barrier (-18 to -24 us/step).
//   3. rdna4_nf4_w4a16_conv_t2_add_rms_5120 (M <= 32, 5x/step):
//      40-workgroup co-resident megakernel fusing W4A16 o_proj (5120x4096) +
//      grouped_conv_t2 + residual add + RMSNorm using device-scoped
//      (__HIP_MEMORY_SCOPE_AGENT) GL2 atomics (-10 to -57 us/step).
//   4. rdna4_nf4a8_conv_t2_add_rms_5120_mega40 (M <= 32, 5x/step):
//      40-workgroup co-resident megakernel fusing NF4-A8 mlp.down_proj
//      (5120x17408) + grouped_conv_t2 + residual add + next-layer RMSNorm
//      (-12 to -19 us/step).
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector typedefs matching RDNA4 (gfx1201) Wave32 WMMA intrinsic operands.
typedef __bf16 bf16_t;
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));
typedef int    i32x2  __attribute__((ext_vector_type(2)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));

// 128-bit non-temporal load for streaming NF4 weights without polluting L1/L2.
__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    uint4 v;
    v.x = __builtin_nontemporal_load(p + 0);
    v.y = __builtin_nontemporal_load(p + 1);
    v.z = __builtin_nontemporal_load(p + 2);
    v.w = __builtin_nontemporal_load(p + 3);
    return v;
}

// Reinterpret BF16 bits in upper half of FP32 (exact for all finite BF16).
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// IEEE-754 round-to-nearest-even (RNE) conversion from FP32 to BF16.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Unpack 8 symmetric 4-bit NF4 codes (packed in one uint32_t) directly into
// 8 FP8 E4M3FN bytes (i32x2) via two hardware `v_perm_b32` LUT lookups + sign ORs.
// Codebook levels +/- {0.375, 1.125, 1.875, 2.75, 3.75, 4.5, 6.0, 8.0} are exact
// in FP8 E4M3FN; low nibbles unpack to res[0], high nibbles to res[1].
__device__ __forceinline__ i32x2 unpack_8x_nf4_to_fp8(uint32_t w) {
    constexpr uint32_t LUT_LO = 0x433F392Cu;
    constexpr uint32_t LUT_HI = 0x504C4947u;
    uint32_t lo_sel = w & 0x07070707u;
    uint32_t lo_sgn = (w << 4) & 0x80808080u;
    uint32_t lo_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, lo_sel) | lo_sgn;
    uint32_t hi_sel = (w >> 4) & 0x07070707u;
    uint32_t hi_sgn = w & 0x80808080u;
    uint32_t hi_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, hi_sel) | hi_sgn;
    return {static_cast<int>(lo_fp8), static_cast<int>(hi_fp8)};
}

// Unpack 8 symmetric 4-bit NF4 codes directly into exact BF16 (bf16x8) using
// split high-byte / low-byte `v_perm_b32` LUTs followed by byte interleaving.
// Eliminates FP8->FP32->BF16 conversion chains for W4A16 BF16-WMMA layers.
__device__ __forceinline__ bf16x8 unpack_8x_nf4_to_bf16(uint32_t w) {
    constexpr uint32_t HI_LO = 0x403F3F3Eu; // High bytes of BF16 levels 0..3
    constexpr uint32_t HI_HI = 0x41404040u; // High bytes of BF16 levels 4..7
    constexpr uint32_t LO_LO = 0x30F090C0u; // Low bytes  of BF16 levels 0..3
    constexpr uint32_t LO_HI = 0x00C09070u; // Low bytes  of BF16 levels 4..7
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

// Pure-VALU cross-lane XOR exchanges on RDNA4 (gfx12) with zero LDS usage:
//   - xor1 / xor2: DPP quad permutations (0xB1 = [1,0,3,2], 0x4E = [2,3,0,1])
//   - xor4 / xor8: permlane16 within each 16-lane half
//   - xor16:       permlanex16 swapping the low 16 lanes with the high 16 lanes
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
// Half-wave (16-lane) sum reduction: leaves identical sum in each 16-lane half.
__device__ __forceinline__ float lane16_sum_valu(float v) {
    v += valu_xor1(v); v += valu_xor2(v); v += valu_xor4(v); v += valu_xor8(v);
    return v;
}
// Full Wave32 sum and max reductions in registers (0 LDS).
__device__ __forceinline__ float wave32_sum_valu(float v) {
    float a = lane16_sum_valu(v);
    return a + valu_xor16(a);
}
__device__ __forceinline__ float wave32_max_valu(float v) {
    v = fmaxf(v, valu_xor1(v));
    v = fmaxf(v, valu_xor2(v));
    v = fmaxf(v, valu_xor4(v));
    v = fmaxf(v, valu_xor8(v));
    return fmaxf(v, valu_xor16(v));
}

// ============================================================================
// 1. Fused kernel_projection (1280x5120) Split-K Reduce + GroupedConv + FP8 Quant
// ============================================================================
// DFlash2's kernel_projection outputs 1280 coefficients per token:
//   4 kinds (in_tap0, in_tap1, out_tap0, out_tap1) x 320 conv groups (= 5120/16).
// Mapping 1 Wave32 to 1 block-128 quantization group (= 8 conv groups of 16)
// gives an exact 1-to-1 match: 4 kinds x 8 groups = 32 coefficients = 32 lanes!
//
// Execution flow (0 LDS, 0 intermediate [M, 1280] BF16 buffer):
//   - Each lane reduces its 1 coefficient across all `sk` Split-K partials.
//   - Lanes 16..31 (out_tap0, out_tap1) store their BF16 coefficients into
//     Cf_out for the downstream output conv (after o_proj or down_proj).
//   - Lanes 0..15 (in_tap0, in_tap1) broadcast via __shfl to 4-lane quads so
//     each lane computes the 2-tap input conv on its 4 channels and immediately
//     quantizes the 128-channel block to FP8 E4M3FN for qkv_proj / gate_up_proj.
__global__ __launch_bounds__(128, 8)
void splitk_reduce_conv_t2_quant_g128_kernel(
    const float* __restrict__ Partials,   // [sk, M, 1280] FP32 from W4A16 Split-K
    const uint16_t* __restrict__ Bias,    // optional [1280] BF16 or nullptr
    const uint16_t* __restrict__ H,       // [M, 5120] BF16 normalized hidden states
    const uint16_t* __restrict__ Base,    // [2, 5120] BF16 static input-conv weights
    uint16_t* __restrict__ Cf_out,        // [M, 2, 320] BF16 output-conv deltas (rs=640, ts=320)
    uint8_t* __restrict__ Q_out,          // [M, 5120] FP8 E4M3FN quantized input
    float* __restrict__ As_out,           // [M, 40] FP32 per-group-128 scales
    int M, int sk, int block_size,
    int64_t h_row_stride
) {
    constexpr int D = 5120;
    constexpr int NG128 = 40;
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= M * NG128) return;

    int m = warp_global / NG128;
    int g128 = warp_global - m * NG128;
    int grp_base = g128 << 3; // 8 conv groups per block-128

    // Stage 1: lanes 0..31 reduce 4 kinds x 8 groups = 32 coefficients for (m, g128).
    int kind = lane >> 3;  // 0=in_t0, 1=in_t1, 2=out_t0, 3=out_t1
    int gsub = lane & 7;
    int col_cf = kind * 320 + grp_base + gsub;
    int64_t p_off = (int64_t)m * 1280 + col_cf;
    int64_t sk_stride = (int64_t)M * 1280;
    float s = 0.0f;
    for (int k = 0; k < sk; ++k) {
        s += Partials[k * sk_stride + p_off];
    }
    // Round to BF16 before adding Bias (and after) to match unfused BF16 semantics.
    if (Bias != nullptr) {
        s = bf16_to_f32(f32_to_bf16_rn(s)) + bf16_to_f32(Bias[col_cf]);
    }
    uint16_t s_bf16 = f32_to_bf16_rn(s);
    // Persist output-conv deltas (kinds 2 & 3) for the post-GEMM output conv.
    if (kind >= 2) {
        Cf_out[(int64_t)m * 640 + (kind - 2) * 320 + grp_base + gsub] = s_bf16;
    }
    float s_q = bf16_to_f32(s_bf16);

    // Stage 2: broadcast input-conv deltas (lanes 0..7 = tap 0, 8..15 = tap 1)
    // to the 4 lanes covering each 16-channel conv group (my_g = lane >> 2).
    int pos = (block_size & (block_size - 1)) == 0 ? (m & (block_size - 1)) : (m % block_size);
    bool has_prev = (pos >= 1);

    int my_g = lane >> 2; // 0..7 (4 lanes x 4 channels = 16 channels = 1 conv group)
    float d0 = __shfl(s_q, my_g, 32);
    float d1 = has_prev ? __shfl(s_q, 8 + my_g, 32) : 0.0f;

    // Evaluate 2-tap grouped conv on this lane's 4 contiguous channels.
    int col = (g128 << 7) + (lane << 2);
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

    // Stage 3: Wave32 absmax reduction and packed FP8 E4M3FN quantization.
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = wave32_max_valu(amax);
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
        As_out[(int64_t)m * NG128 + g128] = sc;
    }
}

// ============================================================================
// Shared Co-Resident 40-Block Epilogue: GroupedConv (taps=2) + Add + RMSNorm
// ============================================================================
// Used by both 40-workgroup megakernels below (o_proj W4A16 and down_proj NF4-A8).
//
// Why 40 blocks is deadlock-free on RDNA4 (gfx1201):
//   D = 5120 = 40 blocks x 128 cols/block. Because gfx1201 has 64 CUs, all 40
//   workgroups (256 threads each, __launch_bounds__(256, 1)) fit simultaneously
//   with 1 workgroup/CU. That guarantees co-residency so workgroups can safely
//   synchronize via a GL2 agent-scoped atomic barrier without risking deadlock.
//
// Why agent-scoped atomics (__HIP_MEMORY_SCOPE_AGENT):
//   Device-scope atomics resolve coherently in RDNA4's shared GL2 cache across
//   all 64 CUs without expensive PCIe/system-scope cache flushes.
//
// Why ring-buffer (slot, next_slot):
//   In HIP Graphs, the host cannot zero `Arrive` between replays, and clearing
//   `Arrive[slot]` right after the spin loop would race with slower blocks still
//   checking `Arrive[slot]`. Instead, block 0 clears `Arrive[next_slot]` after
//   all 40 blocks have arrived at `slot`, guaranteeing `next_slot` is 0 before
//   the next invocation wraps around to it.
template <int M_TILES>
__device__ __forceinline__ void conv_t2_add_rms_5120_epilogue(
    const uint16_t (*h_lds)[136],
    const uint16_t* __restrict__ Delta,
    const uint16_t* __restrict__ Base,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    uint16_t* __restrict__ Norm_out,
    uint16_t* __restrict__ Res_out,
    float* __restrict__ Ssq_part,
    uint32_t* __restrict__ Arrive,
    int M, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride,
    int slot, int next_slot, int blk, int tid
) {
    // Repurpose the 256 threads as 16 half-warps (hw = 0..15, one token row
    // per M-tile pass) x 16 lanes (l16 = 0..15, each owning 8 contiguous cols
    // out of this block's 128 cols -> 2 lanes share each 16-col conv group).
    const int hw = tid >> 4;
    const int l16 = tid & 15;
    const int col = blk * 128 + l16 * 8;
    const int grp = blk * 8 + (l16 >> 1);
    const bool pow2_bs = (block_size & (block_size - 1)) == 0;

    // Preload static conv base weights (tap 0 & tap 1) and RMSNorm weight once
    // in registers for reuse across all M_TILES row passes.
    uint4 b0_u4 = *reinterpret_cast<const uint4*>(Base + col);
    uint4 b1_u4 = *reinterpret_cast<const uint4*>(Base + 5120 + col);
    uint4 w_u4  = *reinterpret_cast<const uint4*>(Weight + col);

    float b0[8] = {
        bf16_to_f32(b0_u4.x & 0xFFFFu), bf16_to_f32(b0_u4.x >> 16),
        bf16_to_f32(b0_u4.y & 0xFFFFu), bf16_to_f32(b0_u4.y >> 16),
        bf16_to_f32(b0_u4.z & 0xFFFFu), bf16_to_f32(b0_u4.z >> 16),
        bf16_to_f32(b0_u4.w & 0xFFFFu), bf16_to_f32(b0_u4.w >> 16),
    };
    float b1[8] = {
        bf16_to_f32(b1_u4.x & 0xFFFFu), bf16_to_f32(b1_u4.x >> 16),
        bf16_to_f32(b1_u4.y & 0xFFFFu), bf16_to_f32(b1_u4.y >> 16),
        bf16_to_f32(b1_u4.z & 0xFFFFu), bf16_to_f32(b1_u4.z >> 16),
        bf16_to_f32(b1_u4.w & 0xFFFFu), bf16_to_f32(b1_u4.w >> 16),
    };
    float wf[8] = {
        bf16_to_f32(w_u4.x & 0xFFFFu), bf16_to_f32(w_u4.x >> 16),
        bf16_to_f32(w_u4.y & 0xFFFFu), bf16_to_f32(w_u4.y >> 16),
        bf16_to_f32(w_u4.z & 0xFFFFu), bf16_to_f32(w_u4.z >> 16),
        bf16_to_f32(w_u4.w & 0xFFFFu), bf16_to_f32(w_u4.w >> 16),
    };

    // Phase 1: for each row owned by this half-warp, apply 2-tap grouped conv
    // on the BF16-rounded GEMM outputs in h_lds, add Residual, write Res_out,
    // and publish this block's 128-channel partial sum-of-squares to GL2.
    float h_reg[M_TILES][8];
    #pragma unroll
    for (int p = 0; p < M_TILES; ++p) {
        int mr = hw + p * 16;
        if (mr < M) {
            int pos = pow2_bs ? (mr & (block_size - 1)) : (mr % block_size);
            bool has_prev = (pos >= 1);
            const uint16_t* dp = Delta + (int64_t)mr * d_row_stride + grp;
            float d0 = bf16_to_f32(dp[0]);
            float d1 = has_prev ? bf16_to_f32(dp[d_tap_stride]) : 0.0f;

            uint4 y0_u = *reinterpret_cast<const uint4*>(&h_lds[mr][l16 * 8]);
            float y0v[8] = {
                bf16_to_f32(y0_u.x & 0xFFFFu), bf16_to_f32(y0_u.x >> 16),
                bf16_to_f32(y0_u.y & 0xFFFFu), bf16_to_f32(y0_u.y >> 16),
                bf16_to_f32(y0_u.z & 0xFFFFu), bf16_to_f32(y0_u.z >> 16),
                bf16_to_f32(y0_u.w & 0xFFFFu), bf16_to_f32(y0_u.w >> 16),
            };

            float y1v[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            if (has_prev) {
                uint4 y1_u = *reinterpret_cast<const uint4*>(&h_lds[mr - 1][l16 * 8]);
                y1v[0] = bf16_to_f32(y1_u.x & 0xFFFFu); y1v[1] = bf16_to_f32(y1_u.x >> 16);
                y1v[2] = bf16_to_f32(y1_u.y & 0xFFFFu); y1v[3] = bf16_to_f32(y1_u.y >> 16);
                y1v[4] = bf16_to_f32(y1_u.z & 0xFFFFu); y1v[5] = bf16_to_f32(y1_u.z >> 16);
                y1v[6] = bf16_to_f32(y1_u.w & 0xFFFFu); y1v[7] = bf16_to_f32(y1_u.w >> 16);
            }

            uint4 rv = *reinterpret_cast<const uint4*>(Residual + (int64_t)mr * 5120 + col);
            float rf[8] = {
                bf16_to_f32(rv.x & 0xFFFFu), bf16_to_f32(rv.x >> 16),
                bf16_to_f32(rv.y & 0xFFFFu), bf16_to_f32(rv.y >> 16),
                bf16_to_f32(rv.z & 0xFFFFu), bf16_to_f32(rv.z >> 16),
                bf16_to_f32(rv.w & 0xFFFFu), bf16_to_f32(rv.w >> 16),
            };

            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = (b0[k] + d0) * y0v[k];
                if (has_prev) v += (b1[k] + d1) * y1v[k];
                v += rf[k];
                h_reg[p][k] = v;
                sq += v * v;
            }
            uint4 ro = {
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][0])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][1])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][2])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][3])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][4])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][5])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][6])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][7])) << 16),
            };
            *reinterpret_cast<uint4*>(Res_out + (int64_t)mr * 5120 + col) = ro;

            // Reduce across all 16 lanes (128 cols) and store partial sum to GL2.
            sq = lane16_sum_valu(sq);
            if (l16 == 0) {
                __hip_atomic_store(&Ssq_part[mr * 40 + blk], sq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    // Phase 2: Global inter-workgroup barrier across all 40 co-resident blocks.
    // The RELEASE fetch_add guarantees all Ssq_part stores from this block are
    // visible in GL2 before incrementing Arrive[slot]; the ACQUIRE spin-load
    // ensures this block observes every other block's Ssq_part stores afterward.
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_fetch_add(&Arrive[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&Arrive[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 40u) {}
    }
    __syncthreads();

    // Phase 3: each 16-lane half-warp loads all 40 partial sums (16 + 16 + 8)
    // for its row from GL2, computes full-5120 inv_rms, and writes Norm_out.
    #pragma unroll
    for (int p = 0; p < M_TILES; ++p) {
        int mr = hw + p * 16;
        if (mr < M) {
            const float* sp = Ssq_part + mr * 40;
            float s0 = __hip_atomic_load(&sp[l16], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float s1 = __hip_atomic_load(&sp[l16 + 16], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float s2 = (l16 < 8) ? __hip_atomic_load(&sp[l16 + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
            float ssq = lane16_sum_valu(s0 + s1 + s2);
            float inv_rms = rsqrtf(ssq * (1.0f / 5120.0f) + eps);
            uint4 no = {
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][0] * inv_rms * wf[0])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][1] * inv_rms * wf[1])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][2] * inv_rms * wf[2])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][3] * inv_rms * wf[3])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][4] * inv_rms * wf[4])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][5] * inv_rms * wf[5])) << 16),
                static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][6] * inv_rms * wf[6])) | (static_cast<uint32_t>(f32_to_bf16_rn(h_reg[p][7] * inv_rms * wf[7])) << 16),
            };
            *reinterpret_cast<uint4*>(Norm_out + (int64_t)mr * 5120 + col) = no;
        }
    }
    // Prepare the next ring-buffer barrier slot for a future graph invocation.
    if (blk == 0 && tid == 0) {
        __hip_atomic_store(&Arrive[next_slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// 2. 40-Block Co-Resident Megakernel: W4A16 o_proj + GroupedConv + Add + RMSNorm
// ============================================================================
// Keeps attention o_proj activations in exact BF16 (avoiding FP8 quantization
// accuracy loss on attention outliers) while fusing the 5120x4096 GEMM straight
// into output grouped conv + residual add + RMSNorm for M <= 32.
template <int M_TILES>
__global__ __launch_bounds__(256, 1)
void nf4_w4a16_conv_t2_add_rms_mega40_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ Delta,
    const uint16_t* __restrict__ Base,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    uint16_t* __restrict__ Norm_out,
    uint16_t* __restrict__ Res_out,
    float* __restrict__ Ssq_part,
    uint32_t* __restrict__ Arrive,
    int M, int K, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride,
    int slot, int next_slot
) {
    constexpr int WAVES = 8; // 8 waves x 16 cols = 128 cols/block -> 40 blocks = 5120
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 136; // 128 + 8 BF16 pad -> 0 bank conflicts
    constexpr int BUF_ELEMS = M_PAD * LDS_STRIDE;

    // Union aliases the double-buffered GEMM activation buffer `x_lds` with the
    // epilogue's transposed BF16 output buffer `h_lds` (never live simultaneously).
    __shared__ union {
        uint16_t x_lds[2 * BUF_ELEMS];
        uint16_t h_lds[M_PAD][136];
    } smem;

    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int ng = K >> 7;
    int n_tile = blk * WAVES + wid;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    // 256 threads = 16 rows x 16 uint4 (8 BF16 each) loads per pass.
    constexpr int ROWS_PER_PASS = 16;
    constexpr int X_PASSES = M_TILES;
    int x_col8 = (tid & 15) << 3;
    int x_row0 = tid >> 4;
    int lds_rd_col = half * 16;

    // Prologue: load K-group 0 BF16 activations + prefetch NF4 weights & scale.
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur;
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            uint4 v = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + x_col8) : uint4{0u,0u,0u,0u};
            *reinterpret_cast<uint4*>(smem.x_lds + mr * LDS_STRIDE + x_col8) = v;
        }
        int64_t wg_idx = (int64_t)n_tile * ng;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Double-buffered W4A16 BF16-WMMA K-group loop.
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);
        uint4 x_n[X_PASSES];
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                x_n[p] = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_group_n + x_col8) : uint4{0u,0u,0u,0u};
            }
        }

        const uint16_t* x_cur_ptr = smem.x_lds + cur_buf * BUF_ELEMS;
        float sw_f = bf16_to_f32(sw_cur);

        // First 64 K elements: unpack w0_cur -> 4 bf16x8 vectors, run 4 WMMAs/tile.
        bf16x8 b0 = unpack_8x_nf4_to_bf16(w0_cur.x);
        bf16x8 b1 = unpack_8x_nf4_to_bf16(w0_cur.y);
        bf16x8 b2 = unpack_8x_nf4_to_bf16(w0_cur.z);
        bf16x8 b3 = unpack_8x_nf4_to_bf16(w0_cur.w);
        f32x8 g_acc[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            bf16x8 a0, a1, a2, a3;
            __builtin_memcpy(&a0, rp + 0, 16);  __builtin_memcpy(&a1, rp + 8, 16);
            __builtin_memcpy(&a2, rp + 32, 16); __builtin_memcpy(&a3, rp + 40, 16);
            f32x8 ga = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a2, b2, ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a3, b3, ga);
            g_acc[mt] = ga;
        }
        // Second 64 K elements: unpack w1_cur, finish group, fold weight scale sw_f.
        b0 = unpack_8x_nf4_to_bf16(w1_cur.x);
        b1 = unpack_8x_nf4_to_bf16(w1_cur.y);
        b2 = unpack_8x_nf4_to_bf16(w1_cur.z);
        b3 = unpack_8x_nf4_to_bf16(w1_cur.w);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint16_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            bf16x8 a4, a5, a6, a7;
            __builtin_memcpy(&a4, rp + 64, 16); __builtin_memcpy(&a5, rp + 72, 16);
            __builtin_memcpy(&a6, rp + 96, 16); __builtin_memcpy(&a7, rp + 104, 16);
            f32x8 ga = g_acc[mt];
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a4, b0, ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a5, b1, ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a6, b2, ga);
            ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a7, b3, ga);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[mt][i] += ga[i] * sw_f;
        }

        if (has_nxt) {
            uint16_t* x_nxt_ptr = smem.x_lds + nxt_buf * BUF_ELEMS;
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col8) = x_n[p];
            }
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Repack GEMM outputs from WMMA lane layout into row-major BF16 smem.h_lds
    // (exact BF16 rounding preserves bit-exact parity with unfused conv_t2).
    __syncthreads();
    int col_in_blk = wid * 16 + l16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) smem.h_lds[mr][col_in_blk] = f32_to_bf16_rn(acc[mt][i]);
        }
    }
    __syncthreads();

    conv_t2_add_rms_5120_epilogue<M_TILES>(
        smem.h_lds, Delta, Base, Residual, Weight, Norm_out, Res_out,
        Ssq_part, Arrive, M, block_size, eps, d_row_stride, d_tap_stride,
        slot, next_slot, blk, tid
    );
}

// ============================================================================
// 3. 40-Block Co-Resident Megakernel: NF4-A8 down_proj + GroupedConv + Add + RMSNorm
// ============================================================================
// Fuses MLP down_proj (5120 x 17408, consuming FP8 outputs from gate_up_silu)
// straight into output grouped conv + residual add + next-layer RMSNorm for M <= 32.
template <int M_TILES>
__global__ __launch_bounds__(256, 1)
void nf4a8_conv_t2_add_rms_mega40_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint8_t* __restrict__ X,
    const float* __restrict__ As,
    const uint16_t* __restrict__ Delta,
    const uint16_t* __restrict__ Base,
    const uint16_t* __restrict__ Residual,
    const uint16_t* __restrict__ Weight,
    uint16_t* __restrict__ Norm_out,
    uint16_t* __restrict__ Res_out,
    float* __restrict__ Ssq_part,
    uint32_t* __restrict__ Arrive,
    int M, int K, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride,
    int slot, int next_slot
) {
    constexpr int WAVES = 8;
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B pad -> 0 bank conflicts on FP8 ds_load_b128
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Reuse GEMM LDS (x_lds + as_lds) for the epilogue's BF16 h_lds buffer.
    __shared__ union {
        struct {
            uint8_t x_lds[2 * BUF_BYTES];
            float   as_lds[2][M_PAD];
        } gemv;
        uint16_t h_lds[M_PAD][136];
    } smem;

    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int ng = K >> 7;
    int n_tile = blk * WAVES + wid;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    // 256 threads = 32 rows x 8 uint4 (16B) loads -> 1 pass for M <= 32.
    constexpr int ROWS_PER_PASS = 32;
    constexpr int X_PASSES = (M_PAD + 31) / 32;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: load K-group 0 FP8 activations & scales + prefetch NF4 weights.
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur;
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + x_col16) : uint4{0u,0u,0u,0u};
                *reinterpret_cast<uint4*>(smem.gemv.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if (tid < M_PAD) smem.gemv.as_lds[0][tid] = (tid < M) ? As[(int64_t)tid * ng] : 0.0f;
        int64_t wg_idx = (int64_t)n_tile * ng;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Double-buffered NF4-A8 FP8-WMMA K-group loop.
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);
        uint4 x_n[X_PASSES];
        float as_nxt_reg = 0.0f;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                x_n[p] = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_group_n + x_col16) : uint4{0u,0u,0u,0u};
            }
            if (tid < M_PAD) as_nxt_reg = (tid < M) ? As[(int64_t)tid * ng + gn] : 0.0f;
        }

        const uint8_t* x_cur_ptr = smem.gemv.x_lds + cur_buf * BUF_BYTES;
        float sw_f = bf16_to_f32(sw_cur);

        i32x2 b0 = unpack_8x_nf4_to_fp8(w0_cur.x);
        i32x2 b1 = unpack_8x_nf4_to_fp8(w0_cur.y);
        i32x2 b2 = unpack_8x_nf4_to_fp8(w0_cur.z);
        i32x2 b3 = unpack_8x_nf4_to_fp8(w0_cur.w);
        i32x2 b4 = unpack_8x_nf4_to_fp8(w1_cur.x);
        i32x2 b5 = unpack_8x_nf4_to_fp8(w1_cur.y);
        i32x2 b6 = unpack_8x_nf4_to_fp8(w1_cur.z);
        i32x2 b7 = unpack_8x_nf4_to_fp8(w1_cur.w);

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 g_acc = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            uint4 a;
            a = *reinterpret_cast<const uint4*>(rp + 0);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g_acc);
            a = *reinterpret_cast<const uint4*>(rp + 32);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b2, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b3, g_acc);
            a = *reinterpret_cast<const uint4*>(rp + 64);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b4, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b5, g_acc);
            a = *reinterpret_cast<const uint4*>(rp + 96);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b6, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b7, g_acc);
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[mt][i] += g_acc[i] * (sw_f * smem.gemv.as_lds[cur_buf][m_c_base + i]);
            }
        }

        if (has_nxt) {
            uint8_t* x_nxt_ptr = smem.gemv.x_lds + nxt_buf * BUF_BYTES;
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n[p];
            }
            if (tid < M_PAD) smem.gemv.as_lds[nxt_buf][tid] = as_nxt_reg;
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Transpose BF16-rounded GEMM outputs into smem.h_lds and run shared epilogue.
    __syncthreads();
    int col_in_blk = wid * 16 + l16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) smem.h_lds[mr][col_in_blk] = f32_to_bf16_rn(acc[mt][i]);
        }
    }
    __syncthreads();

    conv_t2_add_rms_5120_epilogue<M_TILES>(
        smem.h_lds, Delta, Base, Residual, Weight, Norm_out, Res_out,
        Ssq_part, Arrive, M, block_size, eps, d_row_stride, d_tap_stride,
        slot, next_slot, blk, tid
    );
}

// ============================================================================
// 4. 48-Workgroup Fused Megakernel: NF4-A8 qkv_proj + QK-RMSNorm + NeoX RoPE
// ============================================================================
// qkv_proj outputs 6144 channels = 48 heads of head_dim=128:
//   - blk  0..31 -> 32 Q heads (4096 cols) -> Q-RMSNorm + NeoX RoPE -> q_out
//   - blk 32..39 ->  8 K heads (1024 cols) -> K-RMSNorm + NeoX RoPE -> k_out
//   - blk 40..47 ->  8 V heads (1024 cols) -> direct BF16 store     -> v_out
//
// Because each workgroup (8 waves x 16 cols = 128 cols) owns ONE complete
// 128-dim head, QK-RMSNorm and NeoX RoPE run purely inside the workgroup's
// registers + LDS with ZERO global barriers and zero [M, 6144] HBM round-trip!
template <int M_TILES, bool POS_I64, bool CS_F32>
__global__ __launch_bounds__(256, 1)
void nf4a8_qkv_qk_norm_rope_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    const uint8_t* __restrict__ X,
    const float* __restrict__ As,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    const void* __restrict__ cos_sin_cache,
    const void* __restrict__ positions,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    int M, int K, float eps
) {
    constexpr int WAVES = 8;
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144;
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Union shares LDS between the GEMM activation double-buffer and the
    // per-head [M_PAD, 128] BF16 transpose buffer used for QK-Norm + RoPE.
    __shared__ union {
        struct {
            uint8_t x_lds[2 * BUF_BYTES];
            float   as_lds[2][M_PAD];
        } gemv;
        uint16_t h_lds[M_PAD][136];
    } smem;

    int blk = blockIdx.x; // 0..47 (head index across Q, K, V)
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int ng = K >> 7;
    int n_tile = blk * WAVES + wid;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    constexpr int ROWS_PER_PASS = 32;
    constexpr int X_PASSES = (M_PAD + 31) / 32;
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3;
    int lds_rd_col = half * 16;

    // Prologue: load K-group 0 FP8 activations & scales + prefetch NF4 weights.
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur;
    {
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int mr = p * ROWS_PER_PASS + x_row0;
            if (mr < M_PAD) {
                uint4 v = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + x_col16) : uint4{0u,0u,0u,0u};
                *reinterpret_cast<uint4*>(smem.gemv.x_lds + mr * LDS_STRIDE + x_col16) = v;
            }
        }
        if (tid < M_PAD) smem.gemv.as_lds[0][tid] = (tid < M) ? As[(int64_t)tid * ng] : 0.0f;
        int64_t wg_idx = (int64_t)n_tile * ng;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Double-buffered NF4-A8 FP8-WMMA K-group loop for this 128-dim head.
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);
        uint4 x_n[X_PASSES];
        float as_nxt_reg = 0.0f;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        if (has_nxt) {
            int gn = g + 1;
            int k_group_n = gn << 7;
            int64_t wg_idx_n = (int64_t)n_tile * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                x_n[p] = (mr < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)mr * K + k_group_n + x_col16) : uint4{0u,0u,0u,0u};
            }
            if (tid < M_PAD) as_nxt_reg = (tid < M) ? As[(int64_t)tid * ng + gn] : 0.0f;
        }
        const uint8_t* x_cur_ptr = smem.gemv.x_lds + cur_buf * BUF_BYTES;
        float sw_f = bf16_to_f32(sw_cur);
        i32x2 b0 = unpack_8x_nf4_to_fp8(w0_cur.x);
        i32x2 b1 = unpack_8x_nf4_to_fp8(w0_cur.y);
        i32x2 b2 = unpack_8x_nf4_to_fp8(w0_cur.z);
        i32x2 b3 = unpack_8x_nf4_to_fp8(w0_cur.w);
        i32x2 b4 = unpack_8x_nf4_to_fp8(w1_cur.x);
        i32x2 b5 = unpack_8x_nf4_to_fp8(w1_cur.y);
        i32x2 b6 = unpack_8x_nf4_to_fp8(w1_cur.z);
        i32x2 b7 = unpack_8x_nf4_to_fp8(w1_cur.w);

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint8_t* rp = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
            f32x8 g_acc = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            uint4 a;
            a = *reinterpret_cast<const uint4*>(rp + 0);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, g_acc);
            a = *reinterpret_cast<const uint4*>(rp + 32);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b2, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b3, g_acc);
            a = *reinterpret_cast<const uint4*>(rp + 64);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b4, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b5, g_acc);
            a = *reinterpret_cast<const uint4*>(rp + 96);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b6, g_acc);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b7, g_acc);
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[mt][i] += g_acc[i] * (sw_f * smem.gemv.as_lds[cur_buf][m_c_base + i]);
            }
            // Pin acc[mt] for M=33..64 so LLVM does not interleave M-tile live ranges.
            if constexpr (M_TILES >= 3) {
                float v0=acc[mt][0],v1=acc[mt][1],v2=acc[mt][2],v3=acc[mt][3],v4=acc[mt][4],v5=acc[mt][5],v6=acc[mt][6],v7=acc[mt][7];
                asm volatile("" : "+v"(v0),"+v"(v1),"+v"(v2),"+v"(v3),"+v"(v4),"+v"(v5),"+v"(v6),"+v"(v7));
                acc[mt] = {v0,v1,v2,v3,v4,v5,v6,v7};
            }
        }
        if (has_nxt) {
            uint8_t* x_nxt_ptr = smem.gemv.x_lds + nxt_buf * BUF_BYTES;
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int mr = p * ROWS_PER_PASS + x_row0;
                if (mr < M_PAD) *reinterpret_cast<uint4*>(x_nxt_ptr + mr * LDS_STRIDE + x_col16) = x_n[p];
            }
            if (tid < M_PAD) smem.gemv.as_lds[nxt_buf][tid] = as_nxt_reg;
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Fast path for V heads (blk 40..47): no norm or RoPE needed, stream straight to v_out.
    int col_in_blk = wid * 16 + l16;
    if (blk >= 40) {
        int v_col = (blk - 40) * 128 + col_in_blk;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_c_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mr = m_c_base + i;
                if (mr < M) v_out[(int64_t)mr * 1024 + v_col] = f32_to_bf16_rn(acc[mt][i]);
            }
        }
        return;
    }

    // Q/K heads (blk 0..39): transpose WMMA outputs into BF16 smem.h_lds[M_PAD][136].
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_c_base = mt * 16 + (half << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = m_c_base + i;
            if (mr < M) smem.h_lds[mr][col_in_blk] = f32_to_bf16_rn(acc[mt][i]);
        }
    }
    __syncthreads();

    // Repurpose the 8 waves as 1 wave per token row (tok = wid + r * 8).
    // Lane `lane` (0..31) owns NeoX pairs (2*lane, 2*lane+64) and (2*lane+1, 2*lane+65)
    // so both RMSNorm weights and NeoX rotations are completely lane-private.
    bool is_k = (blk >= 32);
    const uint16_t* w_ptr = is_k ? k_weight : q_weight;
    int p0 = lane * 2;
    uint32_t w_lo_u = *reinterpret_cast<const uint32_t*>(w_ptr + p0);
    uint32_t w_hi_u = *reinterpret_cast<const uint32_t*>(w_ptr + p0 + 64);
    float w0 = bf16_to_f32(w_lo_u & 0xFFFFu), w1 = bf16_to_f32(w_lo_u >> 16);
    float w2 = bf16_to_f32(w_hi_u & 0xFFFFu), w3 = bf16_to_f32(w_hi_u >> 16);

    uint16_t* out_base = is_k ? (k_out + (blk - 32) * 128) : (q_out + blk * 128);
    int64_t out_stride = is_k ? 1024 : 4096;

    #pragma unroll
    for (int r = 0; r < M_TILES * 2; ++r) {
        int tok = wid + r * 8;
        if (tok < M) {
            uint32_t x_lo_u = *reinterpret_cast<const uint32_t*>(&smem.h_lds[tok][p0]);
            uint32_t x_hi_u = *reinterpret_cast<const uint32_t*>(&smem.h_lds[tok][p0 + 64]);
            float x0 = bf16_to_f32(x_lo_u & 0xFFFFu), x1 = bf16_to_f32(x_lo_u >> 16);
            float x2 = bf16_to_f32(x_hi_u & 0xFFFFu), x3 = bf16_to_f32(x_hi_u >> 16);
            // Per-head RMSNorm via pure-VALU Wave32 reduction.
            float ssq = wave32_sum_valu(x0*x0 + x1*x1 + x2*x2 + x3*x3);
            float inv = rsqrtf(ssq * (1.0f / 128.0f) + eps);
            float n0 = x0 * inv * w0, n1 = x1 * inv * w1;
            float n2 = x2 * inv * w2, n3 = x3 * inv * w3;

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
                c0 = bf16_to_f32(c_u & 0xFFFFu); c1 = bf16_to_f32(c_u >> 16);
                s0 = bf16_to_f32(s_u & 0xFFFFu); s1 = bf16_to_f32(s_u >> 16);
            }
            // Apply lane-private NeoX rotation and write BF16 directly to q_out / k_out.
            float o0 = n0 * c0 - n2 * s0;
            float o1 = n1 * c1 - n3 * s1;
            float o2 = n2 * c0 + n0 * s0;
            float o3 = n3 * c1 + n1 * s1;
            uint16_t* out_head = out_base + (int64_t)tok * out_stride;
            *reinterpret_cast<uint32_t*>(out_head + p0) =
                static_cast<uint32_t>(f32_to_bf16_rn(o0)) | (static_cast<uint32_t>(f32_to_bf16_rn(o1)) << 16);
            *reinterpret_cast<uint32_t*>(out_head + p0 + 64) =
                static_cast<uint32_t>(f32_to_bf16_rn(o2)) | (static_cast<uint32_t>(f32_to_bf16_rn(o3)) << 16);
        }
    }
}

extern "C" {

// Host dispatcher for fused kernel_projection Split-K reduce + grouped conv + FP8 quant.
int rdna4_splitk_reduce_conv_t2_quant_g128(
    const void* Partials, const void* Bias, const void* H, const void* Base,
    void* Cf_out, void* Q_out, void* As_out,
    int M, int sk, int block_size, int64_t h_row_stride, hipStream_t stream
) {
    if (M <= 0 || sk <= 1) return -1;
    int blocks = (M * 40 + 3) >> 2;
    splitk_reduce_conv_t2_quant_g128_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const float*>(Partials),
        reinterpret_cast<const uint16_t*>(Bias),
        reinterpret_cast<const uint16_t*>(H),
        reinterpret_cast<const uint16_t*>(Base),
        reinterpret_cast<uint16_t*>(Cf_out),
        reinterpret_cast<uint8_t*>(Q_out),
        reinterpret_cast<float*>(As_out),
        M, sk, block_size, h_row_stride);
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for 40-block co-resident W4A16 o_proj + conv_t2 + add + RMSNorm (M <= 32).
int rdna4_nf4_w4a16_conv_t2_add_rms_5120(
    const void* Wq, const void* Sw, const void* X,
    const void* Delta, const void* Base, const void* Residual, const void* Weight,
    void* Norm_out, void* Res_out, void* Ssq_part, void* Arrive,
    int M, int K, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride,
    int slot, int next_slot, hipStream_t stream
) {
    if (M <= 0 || M > 32 || (K & 127) != 0) return -1;
    #define LW(MT) nf4_w4a16_conv_t2_add_rms_mega40_kernel<MT><<<40, 256, 0, stream>>>( \
        reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
        reinterpret_cast<const uint16_t*>(X), reinterpret_cast<const uint16_t*>(Delta), \
        reinterpret_cast<const uint16_t*>(Base), reinterpret_cast<const uint16_t*>(Residual), \
        reinterpret_cast<const uint16_t*>(Weight), reinterpret_cast<uint16_t*>(Norm_out), \
        reinterpret_cast<uint16_t*>(Res_out), reinterpret_cast<float*>(Ssq_part), \
        reinterpret_cast<uint32_t*>(Arrive), M, K, block_size, eps, \
        d_row_stride, d_tap_stride, slot, next_slot)
    if (M <= 16) LW(1); else LW(2);
    #undef LW
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for 40-block co-resident NF4-A8 down_proj + conv_t2 + add + RMSNorm (M <= 32).
int rdna4_nf4a8_conv_t2_add_rms_5120_mega40(
    const void* Wq, const void* Sw, const void* X, const void* As,
    const void* Delta, const void* Base, const void* Residual, const void* Weight,
    void* Norm_out, void* Res_out, void* Ssq_part, void* Arrive,
    int M, int K, int block_size, float eps,
    int64_t d_row_stride, int64_t d_tap_stride,
    int slot, int next_slot, hipStream_t stream
) {
    if (M <= 0 || M > 32 || (K & 127) != 0) return -1;
    #define LA(MT) nf4a8_conv_t2_add_rms_mega40_kernel<MT><<<40, 256, 0, stream>>>( \
        reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
        reinterpret_cast<const uint8_t*>(X), reinterpret_cast<const float*>(As), \
        reinterpret_cast<const uint16_t*>(Delta), reinterpret_cast<const uint16_t*>(Base), \
        reinterpret_cast<const uint16_t*>(Residual), reinterpret_cast<const uint16_t*>(Weight), \
        reinterpret_cast<uint16_t*>(Norm_out), reinterpret_cast<uint16_t*>(Res_out), \
        reinterpret_cast<float*>(Ssq_part), reinterpret_cast<uint32_t*>(Arrive), \
        M, K, block_size, eps, d_row_stride, d_tap_stride, slot, next_slot)
    if (M <= 16) LA(1); else LA(2);
    #undef LA
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for 48-block fused NF4-A8 qkv_proj + QK-RMSNorm + NeoX RoPE (M <= 64).
int rdna4_nf4a8_qkv_qk_norm_rope(
    const void* Wq, const void* Sw, const void* X, const void* As,
    const void* q_weight, const void* k_weight,
    const void* cos_sin_cache, const void* positions,
    void* q_out, void* k_out, void* v_out,
    int M, int K, float eps, int pos_is_i64, int cs_is_f32, hipStream_t stream
) {
    if (M <= 0 || M > 64 || (K & 127) != 0) return -1;
    #define LQ(MT, PI, CF) nf4a8_qkv_qk_norm_rope_kernel<MT, PI, CF><<<48, 256, 0, stream>>>( \
        reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
        reinterpret_cast<const uint8_t*>(X), reinterpret_cast<const float*>(As), \
        reinterpret_cast<const uint16_t*>(q_weight), reinterpret_cast<const uint16_t*>(k_weight), \
        cos_sin_cache, positions, reinterpret_cast<uint16_t*>(q_out), \
        reinterpret_cast<uint16_t*>(k_out), reinterpret_cast<uint16_t*>(v_out), M, K, eps)
    #define DQ(PI, CF) if (M <= 16) LQ(1,PI,CF); else if (M <= 32) LQ(2,PI,CF); else if (M <= 48) LQ(3,PI,CF); else LQ(4,PI,CF);
    if (pos_is_i64) {
        if (cs_is_f32) { DQ(true, true) } else { DQ(true, false) }
    } else {
        if (cs_is_f32) { DQ(false, true) } else { DQ(false, false) }
    }
    #undef DQ
    #undef LQ
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
