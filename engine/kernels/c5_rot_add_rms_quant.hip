// =============================================================================
// c5_rot_add_rms_quant.hip - VALU-Only FWHT-128 + Residual Add + RMSNorm + Quant
// Target: AMD RDNA4 (gfx1201, Wave32, 0 ds_bpermute)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Runs between every residual block and the next rotated W3 projection across
// Qwen3.8-27B's 64 layers (128 sites per forward pass: input_layernorm and
// post_attention_layernorm) during all prefill chunks (M >= 65 -> INT4 Xa/Xs)
// and any non-megakernel decode fallback (M <= 64 -> FP8). Stock Paiton's
// rotation + RMSNorm + quant kernel relies on LDS/ds_bpermute for the
// 128-point Hadamard transform and uses cached loads/stores on large prefill
// chunks, saturating the DS pipe and thrashing L2/MALL (>2.5 ms per 4K chunk).
//
// Mapping each 128-element Hadamard block to 16 consecutive lanes x 8
// contiguous elements (1x uint4 = 16 B per lane) eliminates all ds_bpermute
// traffic:
//   - Stages 1..3 (strides 1, 2, 4): 100% in-register butterfly (0 shuffles).
//   - Stages 4..5 (lane ^ 1, lane ^ 2): VALU DPP quad_perm.
//   - Stages 6..7 (lane ^ 4, lane ^ 8): VALU v_permlane16_b32.
//   - rdna4_rot_add_rms_quant_fp8 outputs FP8 E4M3FN for decode fallbacks,
//     while rdna4_rot_add_rms_quant_i4 and rdna4_rot_add_rms_quant_i4_sb
//     (W3Rot-SB mode=129 a4m-ifold with per-row base_s and integer group
//     multipliers mg in Xs_out[81, Mp]) output packed INT4 Xa/Xs for prefill
//     with selective non-temporal Residual loads and Ro_out stores at M >= 512
//     (keeping Y and Xa L2-hot, hitting 182 us / 607 GB/s at M=4096).
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Synchronize all waves in the workgroup before consuming LDS reduction partials.
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// Fast BF16 -> FP32 bitcast: BF16 shares IEEE-754 FP32's sign and 8-bit exponent,
// so placing the 16-bit payload in the upper halfword produces the exact FP32 value.
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// IEEE-754 round-to-nearest-even (RNE) FP32 -> BF16 conversion.
// Adding 0x7FFF plus the tie-breaking LSB of the truncated mantissa rounds ties
// to even without branching (safe for all finite neural-network activations).
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// -----------------------------------------------------------------------------
// 100% VALU lane-XOR exchange primitives on RDNA4 (gfx1201, Wave32).
// Standard HIP __shfl_xor compiles to ds_bpermute_b32, which routes through the
// LDS/DS pipe and competes with shared-memory traffic and lower issue rate.
// Using DPP quad_perm (xor 1, 2), v_permlane16_b32 (xor 4, 8), and
// v_permlanex16_b32 (xor 16) executes purely on the VALU with zero DS traffic.
// -----------------------------------------------------------------------------

// Swap adjacent even/odd lanes (lane ^ 1) via DPP quad_perm:[1,0,3,2] (0xB1).
// Row/bank masks 0xF/0xF enable all lanes; bound_ctrl=true zeroes out-of-bounds.
__device__ __forceinline__ float valu_xor1(float v) {
    int i = __builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true); // quad_perm:[1,0,3,2]
    return __int_as_float(i);
}

// Swap lane pairs within each 4-lane quad (lane ^ 2) via DPP quad_perm:[2,3,0,1] (0x4E).
__device__ __forceinline__ float valu_xor2(float v) {
    int i = __builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true); // quad_perm:[2,3,0,1]
    return __int_as_float(i);
}

// Swap 4-lane quads within each 16-lane half-wave (lane ^ 4) using permlane16.
// Selector nibbles map lanes 0..3 <-> 4..7 (0x32107654) and 8..11 <-> 12..15 (0xBA98FEDC)
// independently inside both lower (0..15) and upper (16..31) half-waves.
__device__ __forceinline__ float valu_xor4(float v) {
    int iv = __float_as_int(v);
    int r = __builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false);
    return __int_as_float(r);
}

// Swap 8-lane octants within each 16-lane half-wave (lane ^ 8) using permlane16.
// Selector nibbles map lanes 0..7 <-> 8..15 independently in both half-waves.
__device__ __forceinline__ float valu_xor8(float v) {
    int iv = __float_as_int(v);
    int r = __builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false);
    return __int_as_float(r);
}

// Exchange values across the two 16-lane half-waves (lane ^ 16) using permlanex16.
// Identity selectors (0x76543210 / 0xFEDCBA98) pair lane l with lane (l ^ 16).
__device__ __forceinline__ float valu_xor16(float v) {
    int iv = __float_as_int(v);
    int r = __builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(r);
}

// Full-wave32 butterfly sum reduction: every lane receives the sum of all 32 lanes.
__device__ __forceinline__ float wave32_sum_valu(float v) {
    v += valu_xor1(v);
    v += valu_xor2(v);
    v += valu_xor4(v);
    v += valu_xor8(v);
    v += valu_xor16(v);
    return v;
}

// Full-wave32 butterfly max reduction: every lane receives the max across all 32 lanes.
__device__ __forceinline__ float wave32_max_valu(float v) {
    v = fmaxf(v, valu_xor1(v));
    v = fmaxf(v, valu_xor2(v));
    v = fmaxf(v, valu_xor4(v));
    v = fmaxf(v, valu_xor8(v));
    v = fmaxf(v, valu_xor16(v));
    return v;
}

// Unnormalized 128-point Sylvester Fast Walsh-Hadamard Transform (FWHT-128).
// Layout: 16 consecutive lanes hold 8 contiguous elements each (16 * 8 = 128).
// Because valu_xor1..8 stay strictly within each 16-lane half-wave, lanes 0..15
// and lanes 16..31 transform two independent 128-element blocks in parallel!
// Normalization by 1/sqrt(128) is fused into the preceding RMSNorm scale.
__device__ __forceinline__ void fwht128_16lane_valu(float x[8], int lane) {
    // Stage 1 (stride 1): pairwise butterfly within each lane's 8 registers.
    float t0 = x[0] + x[1], t1 = x[0] - x[1];
    float t2 = x[2] + x[3], t3 = x[2] - x[3];
    float t4 = x[4] + x[5], t5 = x[4] - x[5];
    float t6 = x[6] + x[7], t7 = x[6] - x[7];

    // Stage 2 (stride 2): in-register butterfly across adjacent pairs.
    float u0 = t0 + t2, u2 = t0 - t2;
    float u1 = t1 + t3, u3 = t1 - t3;
    float u4 = t4 + t6, u6 = t4 - t6;
    float u5 = t5 + t7, u7 = t5 - t7;

    // Stage 3 (stride 4): completes the local 8-point Hadamard transform per lane.
    x[0] = u0 + u4; x[4] = u0 - u4;
    x[1] = u1 + u5; x[5] = u1 - u5;
    x[2] = u2 + u6; x[6] = u2 - u6;
    x[3] = u3 + u7; x[7] = u3 - u7;

    // Stages 4..7 (strides 8, 16, 32, 64 -> lane ^ 1, 2, 4, 8): pure VALU butterflies.
    // For any butterfly pair (a, b) where a is the lower lane (bit=0) and b is the
    // upper lane (bit=1): lower computes (b + a) = a + b, upper computes (a - b).
    // Equivalently, every lane computes partner + s * self with s = (bit ? -1 : +1).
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

// =============================================================================
// Decode Fallback Kernel: Residual Add + GemmaRMSNorm + FWHT-128 -> Rowwise FP8
// =============================================================================
// Grid: (M,), 1 workgroup per token row (K = 5120 = 40 Hadamard-128 groups).
// Each Wave32 owns CHUNKS_PER_WAVE * 256 elements (2 Hadamard-128 groups/chunk):
//   - WAVES=20, CHUNKS_PER_WAVE=1 (640 threads): lowest register pressure.
//   - WAVES=10, CHUNKS_PER_WAVE=2 (320 threads): higher CU occupancy.
// Keeps the entire row in VGPRs across both reductions (only 128 B LDS used).
template <int WAVES, int CHUNKS_PER_WAVE>
__global__ __launch_bounds__(WAVES * 32, 2)
void rot_add_rms_quant_fp8_v2_kernel(
    const uint16_t* __restrict__ Y,        // [M, 5120] bf16: sub-block output
    const uint16_t* __restrict__ Residual, // [M, 5120] bf16: incoming residual stream
    const uint16_t* __restrict__ Weight,   // [5120] bf16: GemmaRMSNorm weight (offset by +1)
    float eps,
    uint8_t* __restrict__ Q_out,           // [M, 5120] fp8_e4m3fn: rotated quantized activations
    float* __restrict__ S_out,             // [M] f32: per-row FP8 dequantization scale
    uint16_t* __restrict__ Ro_out          // [M, 5120] bf16: updated residual (Y + Residual)
) {
    constexpr int K = 5120;
    int m = blockIdx.x;
    int tid = threadIdx.x;
    // readfirstlane lifts uniform wave ID into an SGPR so address arithmetic stays scalar.
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    // Tiny shared scratchpad for cross-wave reduction of sum-of-squares and amax.
    __shared__ float smem[32];

    const uint16_t* y_row = Y + (int64_t)m * K;
    const uint16_t* r_row = Residual + (int64_t)m * K;
    uint16_t* ro_row      = Ro_out + (int64_t)m * K;
    uint8_t* q_row        = Q_out + (int64_t)m * K;

    float x[CHUNKS_PER_WAVE][8];
    uint4 w_raw[CHUNKS_PER_WAVE];
    float sq = 0.0f;

    // Pass 1: vectorized 16-byte loads of Y, Residual, and Weight.
    // Compute updated residual Ro = Y + Residual, stream Ro_out back to HBM,
    // keep FP32 sum in x[][] registers, and accumulate local sum-of-squares.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        // Each chunk spans 256 BF16 elements (32 lanes x 8 BF16 = 16 B coalesced/lane).
        int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
        uint4 yv = *reinterpret_cast<const uint4*>(y_row + col);
        uint4 rv = *reinterpret_cast<const uint4*>(r_row + col);
        // Issue Weight load early so its L2/HBM latency overlaps with the RMSNorm reduction.
        w_raw[c] = *reinterpret_cast<const uint4*>(Weight + col);

        const uint32_t ya[4] = {yv.x, yv.y, yv.z, yv.w};
        const uint32_t ra[4] = {rv.x, rv.y, rv.z, rv.w};
        uint32_t roa[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float s0 = bf16_to_f32(ya[p] & 0xFFFFu) + bf16_to_f32(ra[p] & 0xFFFFu);
            float s1 = bf16_to_f32(ya[p] >> 16)     + bf16_to_f32(ra[p] >> 16);
            x[c][2 * p + 0] = s0;
            x[c][2 * p + 1] = s1;
            sq += s0 * s0 + s1 * s1;
            roa[p] = static_cast<uint32_t>(f32_to_bf16_rn(s0)) |
                     (static_cast<uint32_t>(f32_to_bf16_rn(s1)) << 16);
        }
        uint4 out_ro = {roa[0], roa[1], roa[2], roa[3]};
        *reinterpret_cast<uint4*>(ro_row + col) = out_ro;
    }

    // Two-level reduction for row sum-of-squares: intra-wave VALU, then 1 LDS hop.
    float w_sq = wave32_sum_valu(sq);
    if (lane == 0) smem[wid] = w_sq;
    lds_barrier();

    // Every wave reduces all WAVES partials redundantly in registers (avoids a 2nd barrier).
    float total_sq = (lane < WAVES) ? smem[lane] : 0.0f;
    total_sq = wave32_sum_valu(total_sq);
    // Fuse the 1/sqrt(128) = 0.08838834764831845f orthogonal Hadamard scale into inv_rms.
    float inv_rms_h = rsqrtf(total_sq * (1.0f / 5120.0f) + eps) * 0.08838834764831845f;

    // Pass 2: apply GemmaRMSNorm weight (w + 1.0) * inv_rms_h, run in-register/VALU
    // FWHT-128 across each 16-lane half-wave, and track per-lane abs-max for FP8 scaling.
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
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf(x[c][i]));
        }
    }

    // Two-level reduction for row-wide abs-max to compute the per-row FP8 E4M3FN scale.
    float w_amax = wave32_max_valu(amax);
    if (lane == 0) smem[wid] = w_amax;
    lds_barrier();

    float total_amax = (lane < WAVES) ? smem[lane] : 0.0f;
    total_amax = wave32_max_valu(total_amax);

    // FP8 E4M3FN finite dynamic range is [-448, +448]; clamp floor at 1e-12 to avoid /0.
    float sc = fmaxf(total_amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) {
        S_out[m] = sc;
    }

    // Pass 3: scale, clamp to [-448, 448], pack 8 FP8 bytes into uint2 via RDNA4
    // v_cvt_pk_fp8_f32 (low/high word select false/true), and write 8 B coalesced/lane.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
        uint2 out_q;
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
        out_q.x = pk0;
        out_q.y = pk1;
        *reinterpret_cast<uint2*>(q_row + col) = out_q;
    }
}

extern "C" {

// Host dispatcher for the FP8 decode-fallback kernel (supports 10 or 20 waves/row).
int rdna4_rot_add_rms_quant_fp8(
    const void* Y,
    const void* Residual,
    const void* Weight,
    float eps,
    void* Q_out,
    void* S_out,
    void* Ro_out,
    int M,
    int K,
    int waves,
    hipStream_t stream
) {
    if (M <= 0 || K != 5120) return -1;
    if (waves == 20) {
        rot_add_rms_quant_fp8_v2_kernel<20, 1><<<M, 640, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Y),
            reinterpret_cast<const uint16_t*>(Residual),
            reinterpret_cast<const uint16_t*>(Weight),
            eps,
            reinterpret_cast<uint8_t*>(Q_out),
            reinterpret_cast<float*>(S_out),
            reinterpret_cast<uint16_t*>(Ro_out)
        );
    } else if (waves == 10) {
        rot_add_rms_quant_fp8_v2_kernel<10, 2><<<M, 320, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Y),
            reinterpret_cast<const uint16_t*>(Residual),
            reinterpret_cast<const uint16_t*>(Weight),
            eps,
            reinterpret_cast<uint8_t*>(Q_out),
            reinterpret_cast<float*>(S_out),
            reinterpret_cast<uint16_t*>(Ro_out)
        );
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// ============================================================================
// Prefill W3A4 INT4 (mode=128/129) Fused Add + GemmaRMSNorm + FWHT-128 + WMMA Pack
// Only 1 barrier in mode=128 (RMSNorm), 128 B LDS, 100% VALU FWHT-128 + half-wave16
// amax, writing directly into Paiton's WMMA tile layout [Mp/16, 40, 32, 8] uint32.
// ============================================================================

// Half-wave16 max reduction: lanes 0..15 and 16..31 independently reduce their
// own 128-element Hadamard group's abs-max without touching LDS or ds_bpermute.
__device__ __forceinline__ float hw16_max_valu(float v) {
    v = fmaxf(v, valu_xor1(v));
    v = fmaxf(v, valu_xor2(v));
    v = fmaxf(v, valu_xor4(v));
    v = fmaxf(v, valu_xor8(v));
    return v;
}

// Symmetric signed 4-bit quantization to [-7, +7] (two's-complement low nibble).
// Using [-7, +7] avoids the asymmetric -8 value so dequantization is zero-point-free.
__device__ __forceinline__ uint32_t quant_i4_nibble(float v, float inv_sc) {
    float q = rintf(v * inv_sc);
    int qi = static_cast<int>(fminf(fmaxf(q, -7.0f), 7.0f));
    return static_cast<uint32_t>(qi) & 0xFu;
}

// Non-temporal 16-byte global load/store hints (RDNA4 GLC/SLC bypass).
// Used selectively for streaming Residual reads and Ro_out writes on large prefills
// (M >= 512) so they do not evict hot Y inputs or freshly written Xa outputs from L2/MALL.
__device__ __forceinline__ uint4 c5_nt_load_u4(const void* p) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return {v[0], v[1], v[2], v[3]};
}

__device__ __forceinline__ void c5_nt_store_u4(void* p, uint4 v) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 t = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(t, reinterpret_cast<u32x4*>(p));
}

// Prefill fused Add + GemmaRMSNorm + FWHT-128 + per-group-128 INT4 WMMA packer.
// Template flags:
//   - NT_RES_RO: stream Residual/Ro_out non-temporally (enabled at M >= 512).
//   - IS_SB:     enable W3Rot-SB (mode=129 a4m-ifold) super-block scale quantization:
//                computes per-row base_s = max_g(sc_g)/255 and integer multipliers
//                mg in [1..255], storing [0..39]=sc, [40..79]=mg (int32), [80]=base_s.
template <int WAVES, int CHUNKS_PER_WAVE, bool NT_RES_RO = false, bool IS_SB = false>
__global__ __launch_bounds__(WAVES * 32, (WAVES == 10) ? 3 : 2)
void rot_add_rms_quant_i4_prefill_kernel(
    const uint16_t* __restrict__ Y,        // [M, 5120] bf16
    const uint16_t* __restrict__ Residual, // [M, 5120] bf16
    const uint16_t* __restrict__ Weight,   // [5120] bf16
    float eps,
    uint32_t* __restrict__ Xa_u32,         // [Mp/16, 40, 32, 8] uint32 WMMA-tiled INT4 activations
    float* __restrict__ Xs_out,            // [40, Mp] f32 (or [81, Mp] f32 when IS_SB)
    uint16_t* __restrict__ Ro_out,         // [M, 5120] bf16
    int M, int Mp
) {
    constexpr int K = 5120;
    constexpr int NG = 40; // 5120 / 128 K-groups
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    // Each Wave32 splits into two 16-lane half-waves (half = 0 or 1, l16 = 0..15).
    // Each half-wave independently transforms and quantizes one 128-element group.
    int half = lane >> 4;
    int l16  = lane & 15;

    __shared__ float smem[32];

    const uint16_t* y_row = Y + (int64_t)m * K;
    const uint16_t* r_row = Residual + (int64_t)m * K;
    uint16_t* ro_row      = Ro_out + (int64_t)m * K;

    float x[CHUNKS_PER_WAVE][8];
    uint4 w_raw[CHUNKS_PER_WAVE];
    float sq = 0.0f;

    // Pass 1: fuse Residual add + Ro_out writeback + RMSNorm sum-of-squares,
    // overlapping Weight prefetch with memory latency.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int col = ((wid * CHUNKS_PER_WAVE + c) << 8) + (lane << 3);
        uint4 yv = *reinterpret_cast<const uint4*>(y_row + col);
        uint4 rv = NT_RES_RO ? c5_nt_load_u4(r_row + col) : *reinterpret_cast<const uint4*>(r_row + col);
        w_raw[c] = *reinterpret_cast<const uint4*>(Weight + col);

        const uint32_t ya[4] = {yv.x, yv.y, yv.z, yv.w};
        const uint32_t ra[4] = {rv.x, rv.y, rv.z, rv.w};
        uint32_t roa[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float s0 = bf16_to_f32(ya[p] & 0xFFFFu) + bf16_to_f32(ra[p] & 0xFFFFu);
            float s1 = bf16_to_f32(ya[p] >> 16)     + bf16_to_f32(ra[p] >> 16);
            uint16_t b0 = f32_to_bf16_rn(s0);
            uint16_t b1 = f32_to_bf16_rn(s1);
            x[c][2 * p + 0] = s0;
            x[c][2 * p + 1] = s1;
            sq += s0 * s0 + s1 * s1;
            roa[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        uint4 out_ro = {roa[0], roa[1], roa[2], roa[3]};
        if constexpr (NT_RES_RO) {
            c5_nt_store_u4(ro_row + col, out_ro);
        } else {
            *reinterpret_cast<uint4*>(ro_row + col) = out_ro;
        }
    }

    // Reduce sum-of-squares across all waves in the row (only barrier in mode=128).
    float w_sq = wave32_sum_valu(sq);
    if (lane == 0) smem[wid] = w_sq;
    lds_barrier();

    float total_sq = (lane < WAVES) ? smem[lane] : 0.0f;
    total_sq = wave32_sum_valu(total_sq);
    float inv_rms_h = rsqrtf(total_sq * (1.0f / 5120.0f) + eps) * 0.08838834764831845f;

    // Precompute coordinates in Paiton's pre-swizzled WMMA-A tensor [Mp/16, 40, 32, 8]:
    //   mt      = 16-row M-tile index (m / 16)
    //   r16     = row within the 16-row tile (m % 16)
    //   xa_lane = WMMA Wave32 lane index: l16 in 0..7 -> lanes 0..15 (K half 0),
    //             l16 in 8..15 -> lanes 16..31 (K half 1), paired with row r16
    //   j       = uint32 word index (0..7) within that lane's 64-element K slice
    int mt = m >> 4;
    int r16 = m & 15;
    int xa_lane = ((l16 >> 3) << 4) | r16;
    int j = l16 & 7;

    // Pass 2: GemmaRMSNorm + VALU FWHT-128 + per-group-128 INT4 scale (max / 7.0).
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

        // Reduce abs-max over the 128 elements owned by this 16-lane half-wave.
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(x[c][0]), fabsf(x[c][1])), fmaxf(fabsf(x[c][2]), fabsf(x[c][3]))),
            fmaxf(fmaxf(fabsf(x[c][4]), fabsf(x[c][5])), fmaxf(fabsf(x[c][6]), fabsf(x[c][7])))
        );
        amax = hw16_max_valu(amax);
        sc_arr[c] = fmaxf(amax * (1.0f / 7.0f), 1e-12f);
    }

    // Optional W3Rot-SB (mode=129 a4m-ifold) super-block scale quantization:
    // Factor each group's scale sc_g = mg * base_s with shared FP32 base_s per row
    // and uint8 multiplier mg in [1..255], allowing downstream W3A4 kernels to fold
    // activation scales into integer arithmetic inside the inner K-loop.
    float base_s = 0.0f;
    float inv_base = 0.0f;
    if constexpr (IS_SB) {
        float my_sg = sc_arr[0];
        if constexpr (CHUNKS_PER_WAVE > 1) {
            #pragma unroll
            for (int c = 1; c < CHUNKS_PER_WAVE; ++c) my_sg = fmaxf(my_sg, sc_arr[c]);
        }
        // Combine the two half-waves in this Wave32, then reduce across all WAVES via LDS.
        my_sg = fmaxf(my_sg, valu_xor16(my_sg));
        lds_barrier();
        if (lane == 0) smem[wid] = my_sg;
        lds_barrier();
        float row_max_sg = (lane < WAVES) ? smem[lane] : 0.0f;
        row_max_sg = wave32_max_valu(row_max_sg);
        base_s = row_max_sg * (1.0f / 255.0f);
        inv_base = (base_s > 0.0f) ? (1.0f / base_s) : 0.0f;
        if (tid == 0) {
            // Row 80 of Xs_out[81, Mp] stores the per-token super-block base scale.
            Xs_out[(int64_t)80 * Mp + m] = base_s;
        }
    }

    // Pass 3: finalize group scales, quantize 8 values to signed 4-bit nibbles,
    // interleave into Paiton's WMMA nibble order, and write directly to Xa_u32.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c) {
        int kg = ((wid * CHUNKS_PER_WAVE + c) << 1) + half; // group index in 0..39
        float sc = sc_arr[c];
        if constexpr (IS_SB) {
            // Ceiling ensures mg * base_s >= sc so no activation exceeds +-7 after rescaling.
            int mg = static_cast<int>(ceilf(sc * inv_base));
            if (mg < 1) mg = 1;
            if (mg > 255) mg = 255;
            sc = static_cast<float>(mg) * base_s;
            if (l16 == 0) {
                Xs_out[(int64_t)kg * Mp + m] = sc;
                reinterpret_cast<int32_t*>(Xs_out)[(int64_t)(40 + kg) * Mp + m] = mg;
            }
        } else {
            if (l16 == 0) {
                Xs_out[(int64_t)kg * Mp + m] = sc;
            }
        }
        float inv_sc = 1.0f / sc;

        uint32_t q0 = quant_i4_nibble(x[c][0], inv_sc);
        uint32_t q1 = quant_i4_nibble(x[c][1], inv_sc);
        uint32_t q2 = quant_i4_nibble(x[c][2], inv_sc);
        uint32_t q3 = quant_i4_nibble(x[c][3], inv_sc);
        uint32_t q4 = quant_i4_nibble(x[c][4], inv_sc);
        uint32_t q5 = quant_i4_nibble(x[c][5], inv_sc);
        uint32_t q6 = quant_i4_nibble(x[c][6], inv_sc);
        uint32_t q7 = quant_i4_nibble(x[c][7], inv_sc);

        // Paiton INT4 nibble interleave: byte b holds (q[b] in low nibble, q[b+4] in high nibble),
        // matching the fast unpack sequence in Paiton's W3A4 WMMA inner loop.
        uint32_t pk = q0 | (q4 << 4)
                    | (q1 << 8) | (q5 << 12)
                    | (q2 << 16) | (q6 << 20)
                    | (q3 << 24) | (q7 << 28);

        // 8 consecutive lanes (l16 = 0..7 or 8..15) share xa_lane and write contiguous j = 0..7
        // (32 bytes coalesced per half-group into [Mp/16, 40, 32, 8] uint32).
        int64_t dst_idx = (((int64_t)mt * NG + kg) * 32 + xa_lane) * 8 + j;
        Xa_u32[dst_idx] = pk;
    }
}

// Host dispatcher for prefill W3A4 INT4 mode=128 (float per-group scales in Xs_out[40, Mp]).
extern "C" int rdna4_rot_add_rms_quant_i4(
    const void* Y,
    const void* Residual,
    const void* Weight,
    float eps,
    void* Q_out,
    void* S_out,
    void* Ro_out,
    int M,
    int K,
    int waves,
    hipStream_t stream
) {
    if (M <= 0 || K != 5120) return -1;
    // Pad M up to a multiple of 16 rows to match WMMA 16x16 M-tile granularity.
    int Mp = (M + 15) & ~15;
    if (M >= 512) {
        // Large prefill: 10 waves (3 WGs/CU = 93.75% occ) + NT Residual load & Ro_out store
        // keeps Y and Xa L2-hot (-10.3 ms on 4K chunks).
        rot_add_rms_quant_i4_prefill_kernel<10, 2, true, false><<<M, 320, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Y), reinterpret_cast<const uint16_t*>(Residual),
            reinterpret_cast<const uint16_t*>(Weight), eps,
            reinterpret_cast<uint32_t*>(Q_out), reinterpret_cast<float*>(S_out),
            reinterpret_cast<uint16_t*>(Ro_out), M, Mp);
    } else if (waves == 20) {
        // Small/medium prefill: 20 waves keeps latency low while all tensors fit in L2/MALL.
        rot_add_rms_quant_i4_prefill_kernel<20, 1, false, false><<<M, 640, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Y), reinterpret_cast<const uint16_t*>(Residual),
            reinterpret_cast<const uint16_t*>(Weight), eps,
            reinterpret_cast<uint32_t*>(Q_out), reinterpret_cast<float*>(S_out),
            reinterpret_cast<uint16_t*>(Ro_out), M, Mp);
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for prefill W3Rot-SB INT4 mode=129 (super-block scales in Xs_out[81, Mp]).
extern "C" int rdna4_rot_add_rms_quant_i4_sb(
    const void* Y,
    const void* Residual,
    const void* Weight,
    float eps,
    void* Q_out,
    void* S_out,
    void* Ro_out,
    int M,
    int K,
    int waves,
    hipStream_t stream
) {
    if (M <= 0 || K != 5120) return -1;
    int Mp = (M + 15) & ~15;
    if (M >= 512) {
        rot_add_rms_quant_i4_prefill_kernel<10, 2, true, true><<<M, 320, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Y), reinterpret_cast<const uint16_t*>(Residual),
            reinterpret_cast<const uint16_t*>(Weight), eps,
            reinterpret_cast<uint32_t*>(Q_out), reinterpret_cast<float*>(S_out),
            reinterpret_cast<uint16_t*>(Ro_out), M, Mp);
    } else if (waves == 20) {
        rot_add_rms_quant_i4_prefill_kernel<20, 1, false, true><<<M, 640, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(Y), reinterpret_cast<const uint16_t*>(Residual),
            reinterpret_cast<const uint16_t*>(Weight), eps,
            reinterpret_cast<uint32_t*>(Q_out), reinterpret_cast<float*>(S_out),
            reinterpret_cast<uint16_t*>(Ro_out), M, Mp);
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}
