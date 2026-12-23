// =============================================================================
// c5_gdn_verify_single.hip - Fused Conv1D + Lazy-GDN Verify + Head-128 Norm-Quant
// Target: AMD RDNA4 (gfx1201, Wave32, 16 waves/SIMD, 0 spills)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Recurrent core of the 48 Gated DeltaNet (GDN) linear-attention layers in
// Qwen3.8-27B, sitting between in_proj_qkvz and gdn_out_proj on every
// speculative decode verification step (8 tokens per request, B=1..8). In
// stock Paiton, speculative GDN verification splits Conv1D, SiLU, QK L2-norm,
// lazy stash replay, the 128x128 SSM state recurrence, and head-128 RMSNorm *
// SiLU(z) -> FP8 quantization across separate passes (~167.4 us/layer, ~8 ms
// per step at B=8), writing full [M, 6144] BF16 core_attn_out to HBM only to
// read it back in gdn_norm_quant, and writing unused q[1..7] vectors into the
// LZS1 lazy rollback stash.
//
// Fusing the entire Conv1D + Lazy-GDN recurrence + head-128 norm-quant chain
// into a single streaming kernel cuts B=8 from 167.4 us to ~64 us/layer (and
// B=1 to 15.2 us/layer):
//   - Half-Wave16 layout: 16 lanes x 8 FP16 (16 B uint4 NT global loads/stores)
//     = 256 B coalesced per state row, with 4-way simultaneous VALU butterfly
//     reductions (0 ds_bpermute) and <= 16 KB BF16 LDS (16 waves/SIMD).
//   - Single-pass 4-row packed-FP16 recurrence (__builtin_amdgcn_fdot2 + f16x2
//     state) prefetches all 4 state rows before stash writes and L2-norm.
//   - Skips the redundant final-token state update and unused q[1..7] writes
//     to the LZS1 stash (-40% stash DRAM write traffic, bit-exact after
//     pdk.gdn_lazy_materialize).
//   - rdna4_gdn_verify_single_fused_quant (captured decode graphs) writes
//     per-head FP8 g128 outputs directly for c5_w3_rms_mega, removing 48
//     gdn_norm_quant launches and all core_attn_out BF16 HBM traffic.
//   - rdna4_gdn_verify_single (eager decode and mixed prefill+spec batches)
//     dispatches adaptively by batch size (B==1: h_vt2, B=2..5: hg3_vt2<16>,
//     B>=6: hg3_vt1).
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// LZS1 lazy rollback stash protocol constants and GDN head geometry:
//   - Qwen3.8-27B GDN has Hg=16 Q/K head groups, H=48 V/output heads (3:1 GQA),
//     K_DIM=V_DIM=128, and up to MAX_Q=8 speculative verification tokens/step.
//   - Lazy-GDN commits only token 0's updated SSM state into base_slot and writes
//     tokens 1..sl-1 (up to MAX_STASH=7 entries) into stash_slot with magic 'LZS1'.
//     On the next step, if na = num_accepted tokens were accepted, we replay
//     n_rep = na - 1 stashed transitions to advance base_slot to the new frontier.
static constexpr uint32_t LZS1_MAGIC = 0x4C5A5331u; // 'LZS1'
static constexpr int K_DIM = 128;
static constexpr int V_DIM = 128;
static constexpr int V_HALF = 64;
static constexpr int MAX_Q = 8;
static constexpr int MAX_STASH = 7;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// Lightweight LDS-only workgroup barrier for RDNA4 (gfx1201).
// Unlike __syncthreads(), which also drains pending global-memory vmcnt/storecnt
// queues, s_wait_dscnt 0 + split s_barrier_signal/wait waits ONLY for LDS DS ops.
// This lets prefetched non-temporal HBM state loads and stash writes stay in flight
// across LDS barriers, hiding cold DRAM latency behind L2-norm and kq compute.
__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
}

// Fast BF16 <-> FP32 conversion helpers (round-to-nearest-even for FP32 -> BF16).
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Fast device-math elementwise activations for Conv1D (SiLU) and GDN gating
// (softplus for log-decay g = exp(-exp(A_log) * softplus(a + dt_bias)), sigmoid for beta).
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x, float threshold) {
    return (x > threshold) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// -----------------------------------------------------------------------------
// Half-Wave16 (16-lane) VALU-only butterfly reductions (0 ds_bpermute / 0 LDS).
// Each Wave32 splits into two independent 16-lane half-waves (lanes 0..15 and
// 16..31), matching 16 lanes x 8 elements = 128 K-dim per SSM state row:
//   - mov_dpp 0xB1: quad_perm:[1,0,3,2] (lane ^ 1)
//   - mov_dpp 0x4E: quad_perm:[2,3,0,1] (lane ^ 2)
//   - permlane16 (0x32107654, 0xBA98FEDC): swaps 4-lane quads (lane ^ 4)
//   - permlane16 (0xFEDCBA98, 0x76543210): swaps 8-lane octants (lane ^ 8)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float hw16_sum_valu(float v) {
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xB1, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4E, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0x32107654u, 0xBA98FEDCu, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0xFEDCBA98u, 0x76543210u, false, false));
    return v;
}

// Interleaved 2-way and 4-way Half-Wave16 reductions: issuing 2 or 4 independent
// DPP / permlane16 instructions back-to-back hides permlane pipeline latency and
// reduces 2 or 4 SSM state-row dot products simultaneously.
__device__ __forceinline__ void hw16_sum_valu_x2(float& a, float& b) {
    a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0xB1, 0xF, 0xF, true));
    b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0xB1, 0xF, 0xF, true));
    a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x4E, 0xF, 0xF, true));
    b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x4E, 0xF, 0xF, true));
    a += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(a), __float_as_uint(a), 0x32107654u, 0xBA98FEDCu, false, false));
    b += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(b), __float_as_uint(b), 0x32107654u, 0xBA98FEDCu, false, false));
    a += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(a), __float_as_uint(a), 0xFEDCBA98u, 0x76543210u, false, false));
    b += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(b), __float_as_uint(b), 0xFEDCBA98u, 0x76543210u, false, false));
}

__device__ __forceinline__ void hw16_sum_valu_x4(float& a, float& b, float& c, float& d) {
    a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0xB1, 0xF, 0xF, true));
    b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0xB1, 0xF, 0xF, true));
    c += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(c), 0xB1, 0xF, 0xF, true));
    d += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(d), 0xB1, 0xF, 0xF, true));
    a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x4E, 0xF, 0xF, true));
    b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x4E, 0xF, 0xF, true));
    c += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(c), 0x4E, 0xF, 0xF, true));
    d += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(d), 0x4E, 0xF, 0xF, true));
    a += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(a), __float_as_uint(a), 0x32107654u, 0xBA98FEDCu, false, false));
    b += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(b), __float_as_uint(b), 0x32107654u, 0xBA98FEDCu, false, false));
    c += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(c), __float_as_uint(c), 0x32107654u, 0xBA98FEDCu, false, false));
    d += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(d), __float_as_uint(d), 0x32107654u, 0xBA98FEDCu, false, false));
    a += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(a), __float_as_uint(a), 0xFEDCBA98u, 0x76543210u, false, false));
    b += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(b), __float_as_uint(b), 0xFEDCBA98u, 0x76543210u, false, false));
    c += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(c), __float_as_uint(c), 0xFEDCBA98u, 0x76543210u, false, false));
    d += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(d), __float_as_uint(d), 0xFEDCBA98u, 0x76543210u, false, false));
}

// Half-Wave16 max reduction used for per-head FP8 quantization scale calculation.
__device__ __forceinline__ float hw16_max_valu(float v) {
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0x32107654u, 0xBA98FEDCu, false, false)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0xFEDCBA98u, 0x76543210u, false, false)));
    return v;
}

// Pack 4 FP32 values into 4 FP8 E4M3FN bytes inside one uint32 via RDNA4 cvt_pk_fp8_f32.
__device__ __forceinline__ uint32_t cvt4_fp8(float a, float b, float c, float d) {
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}

// Fused Epilogue: Head-128 RMSNorm * SiLU(z) -> FP8 E4M3FN + head-major [48, 64] FP32 scales.
// Consumes o_lds[t][0..127] (the BF16 core_attn_out written in-place over v_lds during
// the recurrence) and reads the z-gate directly from in_proj_qkvz output x at offset +10240
// (q=2048 + k=2048 + v=6144 = 10240). Writing per-head FP8 + [48, 64] scales directly feeds
// c5_w3_rms_mega's _g128 path with zero BF16 core_attn_out HBM round-trip.
__device__ __forceinline__ void fused_gdn_norm_quant_head(
    const uint16_t (&o_lds)[MAX_Q][V_DIM],
    const uint16_t* __restrict__ x, int64_t x_stride,
    const uint16_t* __restrict__ norm_w,
    float norm_eps,
    uint8_t* __restrict__ q_out,
    float* __restrict__ qs_h,
    int t0, int sl, int h,
    int hw_id, int hw_lane
) {
    // One 16-lane half-wave per speculative token t in 0..sl-1 (16 lanes x 8 elems = 128).
    if (hw_id < sl) {
        const int t = hw_id;
        const int tok = t0 + t;
        u32x4 ov = *reinterpret_cast<const u32x4*>(o_lds[t] + hw_lane * 8);
        u32x4 zv = *reinterpret_cast<const u32x4*>(x + static_cast<int64_t>(tok) * x_stride + 10240 + h * V_DIM + hw_lane * 8);
        u32x4 wv = *reinterpret_cast<const u32x4*>(norm_w + hw_lane * 8);

        float o[8], z[8], w[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[2 * i + 0] = bf16_to_f32(ov[i] & 0xFFFFu);
            o[2 * i + 1] = bf16_to_f32(ov[i] >> 16);
            z[2 * i + 0] = bf16_to_f32(zv[i] & 0xFFFFu);
            z[2 * i + 1] = bf16_to_f32(zv[i] >> 16);
            w[2 * i + 0] = bf16_to_f32(wv[i] & 0xFFFFu);
            w[2 * i + 1] = bf16_to_f32(wv[i] >> 16);
        }

        // Standard (non-Gemma) Head-128 RMSNorm across the 16 lanes of this half-wave.
        float sq = o[0]*o[0] + o[1]*o[1] + o[2]*o[2] + o[3]*o[3]
                 + o[4]*o[4] + o[5]*o[5] + o[6]*o[6] + o[7]*o[7];
        sq = hw16_sum_valu(sq);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);

        // Apply norm_w and SiLU(z) gate, then reduce head-128 abs-max for FP8 scale.
        float y[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float yi = (o[i] * inv_rms * w[i]) * silu_f32(z[i]);
            y[i] = yi;
            amax = fmaxf(amax, fabsf(yi));
        }
        amax = hw16_max_valu(amax);
        float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        float inv_sc = 1.0f / sc;

        // Quantize to clamped FP8 E4M3FN and emit 8 B coalesced/lane + per-head scale.
        uint2 pk;
        pk.x = cvt4_fp8(
            fminf(fmaxf(y[0] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(y[1] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(y[2] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(y[3] * inv_sc, -448.0f), 448.0f)
        );
        pk.y = cvt4_fp8(
            fminf(fmaxf(y[4] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(y[5] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(y[6] * inv_sc, -448.0f), 448.0f),
            fminf(fmaxf(y[7] * inv_sc, -448.0f), 448.0f)
        );
        *reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(tok) * 6144 + h * V_DIM + hw_lane * 8) = pk;
        if (hw_lane == 0) {
            // Head-major [48, 64] layout matches c5_w3_rms_mega's Xs_g128[kg * 64 + m].
            qs_h[h * 64 + tok] = sc;
        }
    }
}

// Non-temporal 16-byte global load/store for streaming 128x128 FP16 SSM states and
// LZS1 stash writes (each state is touched once per layer, so bypassing L2 avoids thrashing).
__device__ __forceinline__ u32x4 load_u4_nt(const u32x4* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ void store_u4_nt(u32x4* p, u32x4 v) {
    __builtin_nontemporal_store(v, p);
}

// Unpack / pack 8 IEEE FP16 elements (stored as 4 packed __half2 in u32x4) <-> 8 FP32 registers.
__device__ __forceinline__ void unpack_8xhalf(u32x4 raw, float s[8]) {
    uint32_t w0 = raw[0], w1 = raw[1], w2 = raw[2], w3 = raw[3];
    __half2 h0 = *reinterpret_cast<const __half2*>(&w0);
    __half2 h1 = *reinterpret_cast<const __half2*>(&w1);
    __half2 h2 = *reinterpret_cast<const __half2*>(&w2);
    __half2 h3 = *reinterpret_cast<const __half2*>(&w3);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    float2 f2 = __half22float2(h2);
    float2 f3 = __half22float2(h3);
    s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
    s[4] = f2.x; s[5] = f2.y; s[6] = f3.x; s[7] = f3.y;
}

__device__ __forceinline__ u32x4 pack_8xhalf(const float s[8]) {
    __half2 h0 = __float22half2_rn(make_float2(s[0], s[1]));
    __half2 h1 = __float22half2_rn(make_float2(s[2], s[3]));
    __half2 h2 = __float22half2_rn(make_float2(s[4], s[5]));
    __half2 h3 = __float22half2_rn(make_float2(s[6], s[7]));
    u32x4 r;
    r[0] = *reinterpret_cast<const uint32_t*>(&h0);
    r[1] = *reinterpret_cast<const uint32_t*>(&h1);
    r[2] = *reinterpret_cast<const uint32_t*>(&h2);
    r[3] = *reinterpret_cast<const uint32_t*>(&h3);
    return r;
}

// =============================================================================
// Helper: 2-Row Half-Wave16 GDN Recurrence Loop (FP32 state registers)
// =============================================================================
// Each 16-lane half-wave owns 2 rows (v0, v1) of the 128x128 SSM state matrix S
// per outer-loop iteration, streaming across [v_base .. v_base + NV - 1] with
// software-pipelined NT prefetching of the next row pair.
//
// Gated DeltaNet (GDN) recurrence equations for state row S[v, 0..127]:
//   1. Decay + delta prediction:  d   = S_{t-1}[v] . k_t
//   2. Delta update coefficient:  u   = beta_t * (v_t[v] - g_t * d)
//   3. Output (algebraic rewrite):
//        o_t[v] = (g_t * S_{t-1}[v] + u * k_t) . q_t
//               = g_t * (S_{t-1}[v] . q_t) + u * (k_t . q_t)
//   4. State update:              S_t[v] = g_t * S_{t-1}[v] + u * k_t
//
// Precomputing kq_lds[t] = (k_t . q_t) lets us compute o_t BEFORE step 4, so on
// the final speculative token (t == sl - 1, when sl > 1) we skip step 4 completely!
// Under Lazy-GDN, only S_0 (at t == 0) is written back to base_slot in HBM;
// tokens 1..sl-1 are lazily stashed and replayed on the next step if accepted.
template <int NHW, int NV, bool FUSE_TO_VLDS = false>
__device__ __forceinline__ void run_recurrence_2row(
    uint16_t* s_head,
    uint16_t* o_base,
    int64_t o_row_stride,
    int v_base,
    int hw_id,
    int hw_lane,
    int sl,
    int n_rep,
    const float (&q_lds)[MAX_Q][K_DIM],
    const float (&k_lds)[MAX_Q][K_DIM],
    const float (&rep_k_lds)[MAX_STASH][K_DIM],
    const float (&kq_lds)[MAX_Q],
    uint16_t* v_lds_flat,            // [MAX_Q][NV] (overwritten with bf16(o) if FUSE_TO_VLDS)
    const uint16_t* rep_v_lds_flat,  // [MAX_STASH][NV]
    const float* g_cur,
    const float* b_cur,
    const float* g_rep,
    const float* b_rep,
    u32x4 raw0_cur,
    u32x4 raw1_cur
) {
    constexpr int STEP = NHW * 2;
    u32x4* p0;
    u32x4* p1;

    for (int r = 0; r < NV; r += STEP) {
        const int v0 = r + hw_id * 2;
        const int v1 = v0 + 1;
        p0 = reinterpret_cast<u32x4*>(s_head + (v_base + v0) * K_DIM + hw_lane * 8);
        p1 = reinterpret_cast<u32x4*>(s_head + (v_base + v1) * K_DIM + hw_lane * 8);

        // Issue next iteration's NT state-row prefetches before unpacking current pair.
        u32x4 raw0_nxt = {0u, 0u, 0u, 0u};
        u32x4 raw1_nxt = {0u, 0u, 0u, 0u};
        if (r + STEP < NV) {
            const int v0_n = v0 + STEP;
            raw0_nxt = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (v_base + v0_n) * K_DIM + hw_lane * 8));
            raw1_nxt = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (v_base + v0_n + 1) * K_DIM + hw_lane * 8));
        }

        float s0[8], s1[8];
        unpack_8xhalf(raw0_cur, s0);
        unpack_8xhalf(raw1_cur, s1);
        raw0_cur = raw0_nxt;
        raw1_cur = raw1_nxt;

        // Phase A: Lazy-GDN stash replay (n_rep = num_accepted - 1 transitions).
        // Advances S from previous step's token 0 to the verified prefix end (no output needed).
        for (int j = 0; j < n_rep; ++j) {
            float4 ka = *reinterpret_cast<const float4*>(rep_k_lds[j] + hw_lane * 8 + 0);
            float4 kb = *reinterpret_cast<const float4*>(rep_k_lds[j] + hw_lane * 8 + 4);
            float g = g_rep[j], bt = b_rep[j];
            float d0 = s0[0]*ka.x + s0[1]*ka.y + s0[2]*ka.z + s0[3]*ka.w + s0[4]*kb.x + s0[5]*kb.y + s0[6]*kb.z + s0[7]*kb.w;
            float d1 = s1[0]*ka.x + s1[1]*ka.y + s1[2]*ka.z + s1[3]*ka.w + s1[4]*kb.x + s1[5]*kb.y + s1[6]*kb.z + s1[7]*kb.w;
            // Decay state in-place while preparing for the 2-way half-wave reduction.
            #pragma unroll
            for (int i = 0; i < 8; ++i) { s0[i] *= g; s1[i] *= g; }
            hw16_sum_valu_x2(d0, d1);
            float u0 = bt * (bf16_to_f32(rep_v_lds_flat[j * NV + v0]) - g * d0);
            float u1 = bt * (bf16_to_f32(rep_v_lds_flat[j * NV + v1]) - g * d1);
            s0[0]=fmaf(u0,ka.x,s0[0]); s0[1]=fmaf(u0,ka.y,s0[1]); s0[2]=fmaf(u0,ka.z,s0[2]); s0[3]=fmaf(u0,ka.w,s0[3]);
            s0[4]=fmaf(u0,kb.x,s0[4]); s0[5]=fmaf(u0,kb.y,s0[5]); s0[6]=fmaf(u0,kb.z,s0[6]); s0[7]=fmaf(u0,kb.w,s0[7]);
            s1[0]=fmaf(u1,ka.x,s1[0]); s1[1]=fmaf(u1,ka.y,s1[1]); s1[2]=fmaf(u1,ka.z,s1[2]); s1[3]=fmaf(u1,ka.w,s1[3]);
            s1[4]=fmaf(u1,kb.x,s1[4]); s1[5]=fmaf(u1,kb.y,s1[5]); s1[6]=fmaf(u1,kb.z,s1[6]); s1[7]=fmaf(u1,kb.w,s1[7]);
        }

        // Phase B: Current speculative verification tokens (t = 0..sl-1).
        for (int t = 0; t < sl; ++t) {
            float4 ka = *reinterpret_cast<const float4*>(k_lds[t] + hw_lane * 8 + 0);
            float4 kb = *reinterpret_cast<const float4*>(k_lds[t] + hw_lane * 8 + 4);
            float4 qa = *reinterpret_cast<const float4*>(q_lds[t] + hw_lane * 8 + 0);
            float4 qb = *reinterpret_cast<const float4*>(q_lds[t] + hw_lane * 8 + 4);
            float g = g_cur[t], bt = b_cur[t];

            // Compute both (S . k) and (S . q) for both rows, then reduce all 4 in parallel!
            float d0  = s0[0]*ka.x + s0[1]*ka.y + s0[2]*ka.z + s0[3]*ka.w + s0[4]*kb.x + s0[5]*kb.y + s0[6]*kb.z + s0[7]*kb.w;
            float d1  = s1[0]*ka.x + s1[1]*ka.y + s1[2]*ka.z + s1[3]*ka.w + s1[4]*kb.x + s1[5]*kb.y + s1[6]*kb.z + s1[7]*kb.w;
            float oq0 = s0[0]*qa.x + s0[1]*qa.y + s0[2]*qa.z + s0[3]*qa.w + s0[4]*qb.x + s0[5]*qb.y + s0[6]*qb.z + s0[7]*qb.w;
            float oq1 = s1[0]*qa.x + s1[1]*qa.y + s1[2]*qa.z + s1[3]*qa.w + s1[4]*qb.x + s1[5]*qb.y + s1[6]*qb.z + s1[7]*qb.w;
            hw16_sum_valu_x4(d0, d1, oq0, oq1);

            float u0 = bt * (bf16_to_f32(v_lds_flat[t * NV + v0]) - g * d0);
            float u1 = bt * (bf16_to_f32(v_lds_flat[t * NV + v1]) - g * d1);
            float kq = kq_lds[t];
            float o0 = fmaf(u0, kq, g * oq0);
            float o1 = fmaf(u1, kq, g * oq1);
            // Lane 0 writes the packed pair of BF16 outputs for rows (v0, v1).
            if constexpr (FUSE_TO_VLDS) {
                if (hw_lane == 0) {
                    *reinterpret_cast<uint32_t*>(v_lds_flat + t * NV + v0) =
                        static_cast<uint32_t>(f32_to_bf16_rne(o0)) | (static_cast<uint32_t>(f32_to_bf16_rne(o1)) << 16);
                }
            } else {
                if (hw_lane == 0) {
                    *reinterpret_cast<uint32_t*>(o_base + t * o_row_stride + v0) =
                        static_cast<uint32_t>(f32_to_bf16_rne(o0)) | (static_cast<uint32_t>(f32_to_bf16_rne(o1)) << 16);
                }
            }
            // Skip the redundant final-token state update (t == sl-1 when sl > 1).
            // At t == 0, immediately persist the updated base state S_0 to HBM via NT store.
            if (t == 0 || t + 1 < sl) {
                s0[0]=fmaf(g,s0[0],u0*ka.x); s0[1]=fmaf(g,s0[1],u0*ka.y); s0[2]=fmaf(g,s0[2],u0*ka.z); s0[3]=fmaf(g,s0[3],u0*ka.w);
                s0[4]=fmaf(g,s0[4],u0*kb.x); s0[5]=fmaf(g,s0[5],u0*kb.y); s0[6]=fmaf(g,s0[6],u0*kb.z); s0[7]=fmaf(g,s0[7],u0*kb.w);
                s1[0]=fmaf(g,s1[0],u1*ka.x); s1[1]=fmaf(g,s1[1],u1*ka.y); s1[2]=fmaf(g,s1[2],u1*ka.z); s1[3]=fmaf(g,s1[3],u1*ka.w);
                s1[4]=fmaf(g,s1[4],u1*kb.x); s1[5]=fmaf(g,s1[5],u1*kb.y); s1[6]=fmaf(g,s1[6],u1*kb.z); s1[7]=fmaf(g,s1[7],u1*kb.w);
                if (t == 0) {
                    store_u4_nt(p0, pack_8xhalf(s0));
                    store_u4_nt(p1, pack_8xhalf(s1));
                }
            }
        }
    }
}

// =============================================================================
// Helper: Single-Pass 4-Row Packed-FP16 Recurrence (FP32 q/k LDS variant)
// =============================================================================
// With 512 threads = 32 half-waves x 4 rows/half-wave = 128 V-rows, the ENTIRE
// 128x128 SSM state fits live in registers in a single pass (zero outer loop!).
// Keeping state rows in packed f16x2 halves VGPR footprint (16 VGPRs vs 32) and
// enables RDNA4 v_dot2_f32_f16 (__builtin_amdgcn_fdot2) at 2x FP16 MAC/cycle
// with FP32 accumulation, overwriting v_lds_flat in-place with BF16 outputs.
__device__ __forceinline__ void run_recurrence_4row_1pass(
    uint16_t* s_head,
    int hw_id,
    int hw_lane,
    int sl,
    int n_rep,
    const float (&q_lds)[MAX_Q][K_DIM],
    const float (&k_lds)[MAX_Q][K_DIM],
    const float (&rep_k_lds)[MAX_STASH][K_DIM],
    const float (&kq_lds)[MAX_Q],
    uint16_t* v_lds_flat,
    const uint16_t* rep_v_lds_flat,
    const float* g_cur,
    const float* b_cur,
    const float* g_rep,
    const float* b_rep,
    u32x4 r0, u32x4 r1, u32x4 r2, u32x4 r3
) {
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    const int v0 = hw_id * 4;
    u32x4* p0 = reinterpret_cast<u32x4*>(s_head + (v0 + 0) * K_DIM + hw_lane * 8);
    u32x4* p1 = reinterpret_cast<u32x4*>(s_head + (v0 + 1) * K_DIM + hw_lane * 8);
    u32x4* p2 = reinterpret_cast<u32x4*>(s_head + (v0 + 2) * K_DIM + hw_lane * 8);
    u32x4* p3 = reinterpret_cast<u32x4*>(s_head + (v0 + 3) * K_DIM + hw_lane * 8);

    // Reinterpret the 4 prefetched 16-byte FP16 state slices directly as f16x2[4].
    f16x2 s0[4], s1[4], s2[4], s3[4];
    __builtin_memcpy(s0, &r0, 16);
    __builtin_memcpy(s1, &r1, 16);
    __builtin_memcpy(s2, &r2, 16);
    __builtin_memcpy(s3, &r3, 16);

    // 8-element FP16 dot product accumulated in FP32 using 4 v_dot2_f32_f16 instructions.
    auto dot8_f16 = [](const f16x2 s[4], const f16x2 k[4]) -> float {
        float acc = 0.0f;
        acc = __builtin_amdgcn_fdot2(s[0], k[0], acc, false);
        acc = __builtin_amdgcn_fdot2(s[1], k[1], acc, false);
        acc = __builtin_amdgcn_fdot2(s[2], k[2], acc, false);
        acc = __builtin_amdgcn_fdot2(s[3], k[3], acc, false);
        return acc;
    };
    auto load_f16x2_4 = [](const float* ptr, f16x2 dst[4]) {
        float4 a = *reinterpret_cast<const float4*>(ptr + 0);
        float4 b = *reinterpret_cast<const float4*>(ptr + 4);
        dst[0] = {(_Float16)a.x, (_Float16)a.y};
        dst[1] = {(_Float16)a.z, (_Float16)a.w};
        dst[2] = {(_Float16)b.x, (_Float16)b.y};
        dst[3] = {(_Float16)b.z, (_Float16)b.w};
    };

    // Phase A: Replay n_rep accepted tokens from the previous step's LZS1 stash.
    for (int j = 0; j < n_rep; ++j) {
        f16x2 kv[4];
        load_f16x2_4(rep_k_lds[j] + hw_lane * 8, kv);
        float g = g_rep[j], bt = b_rep[j];
        float d0 = dot8_f16(s0, kv), d1 = dot8_f16(s1, kv), d2 = dot8_f16(s2, kv), d3 = dot8_f16(s3, kv);
        hw16_sum_valu_x4(d0, d1, d2, d3);
        float u0 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 0]) - g * d0);
        float u1 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 1]) - g * d1);
        float u2 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 2]) - g * d2);
        float u3 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 3]) - g * d3);
        f16x2 gv = {(_Float16)g, (_Float16)g};
        f16x2 uv0 = {(_Float16)u0, (_Float16)u0}, uv1 = {(_Float16)u1, (_Float16)u1};
        f16x2 uv2 = {(_Float16)u2, (_Float16)u2}, uv3 = {(_Float16)u3, (_Float16)u3};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] = s0[i] * gv + uv0 * kv[i];
            s1[i] = s1[i] * gv + uv1 * kv[i];
            s2[i] = s2[i] * gv + uv2 * kv[i];
            s3[i] = s3[i] * gv + uv3 * kv[i];
        }
    }

    // Phase B: Verify sl speculative tokens, overwriting v_lds_flat in-place with BF16(o).
    for (int t = 0; t < sl; ++t) {
        f16x2 kv[4], qv[4];
        load_f16x2_4(k_lds[t] + hw_lane * 8, kv);
        load_f16x2_4(q_lds[t] + hw_lane * 8, qv);
        float g = g_cur[t], bt = b_cur[t];
        float d0 = dot8_f16(s0, kv), d1 = dot8_f16(s1, kv), d2 = dot8_f16(s2, kv), d3 = dot8_f16(s3, kv);
        hw16_sum_valu_x4(d0, d1, d2, d3);
        float oq0 = dot8_f16(s0, qv), oq1 = dot8_f16(s1, qv), oq2 = dot8_f16(s2, qv), oq3 = dot8_f16(s3, qv);
        hw16_sum_valu_x4(oq0, oq1, oq2, oq3);

        float u0 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 0]) - g * d0);
        float u1 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 1]) - g * d1);
        float u2 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 2]) - g * d2);
        float u3 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 3]) - g * d3);
        float kq = kq_lds[t];
        float o0 = fmaf(u0, kq, g * oq0), o1 = fmaf(u1, kq, g * oq1);
        float o2 = fmaf(u2, kq, g * oq2), o3 = fmaf(u3, kq, g * oq3);
        if (hw_lane == 0) {
            uint2 pk;
            pk.x = static_cast<uint32_t>(f32_to_bf16_rne(o0)) | (static_cast<uint32_t>(f32_to_bf16_rne(o1)) << 16);
            pk.y = static_cast<uint32_t>(f32_to_bf16_rne(o2)) | (static_cast<uint32_t>(f32_to_bf16_rne(o3)) << 16);
            *reinterpret_cast<uint2*>(v_lds_flat + t * V_DIM + v0) = pk;
        }
        if (t == 0 || t + 1 < sl) {
            f16x2 gv = {(_Float16)g, (_Float16)g};
            f16x2 uv0 = {(_Float16)u0, (_Float16)u0}, uv1 = {(_Float16)u1, (_Float16)u1};
            f16x2 uv2 = {(_Float16)u2, (_Float16)u2}, uv3 = {(_Float16)u3, (_Float16)u3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0[i] = s0[i] * gv + uv0 * kv[i];
                s1[i] = s1[i] * gv + uv1 * kv[i];
                s2[i] = s2[i] * gv + uv2 * kv[i];
                s3[i] = s3[i] * gv + uv3 * kv[i];
            }
            if (t == 0) {
                u32x4 w0, w1, w2, w3;
                __builtin_memcpy(&w0, s0, 16);
                __builtin_memcpy(&w1, s1, 16);
                __builtin_memcpy(&w2, s2, 16);
                __builtin_memcpy(&w3, s3, 16);
                store_u4_nt(p0, w0); store_u4_nt(p1, w1); store_u4_nt(p2, w2); store_u4_nt(p3, w3);
            }
        }
    }
}

// =============================================================================
// Helper: Single-Pass 4-Row Packed-FP16 Recurrence with Pre-Converted FP16 LDS
// =============================================================================
// Same 4-row single-pass packed-FP16 recurrence as above, but q_lds/k_lds/rep_k_lds
// already hold normalized _Float16 values produced during the L2-norm pass.
// Cuts LDS footprint and LDS read bandwidth in half (1x u32x4 instead of 2x float4)
// and eliminates all FP32 -> FP16 conversions inside the hot recurrence loop.
__device__ __forceinline__ void run_recurrence_4row_1pass_f16lds(
    uint16_t* s_head,
    int hw_id,
    int hw_lane,
    int sl,
    int n_rep,
    const uint16_t (&q_lds)[MAX_Q][K_DIM],
    const uint16_t (&k_lds)[MAX_Q][K_DIM],
    const uint16_t (&rep_k_lds)[MAX_STASH][K_DIM],
    const float (&kq_lds)[MAX_Q],
    uint16_t* v_lds_flat,
    const uint16_t* rep_v_lds_flat,
    const float* g_cur,
    const float* b_cur,
    const float* g_rep,
    const float* b_rep,
    u32x4 r0, u32x4 r1, u32x4 r2, u32x4 r3
) {
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    const int v0 = hw_id * 4;
    u32x4* p0 = reinterpret_cast<u32x4*>(s_head + (v0 + 0) * K_DIM + hw_lane * 8);
    u32x4* p1 = reinterpret_cast<u32x4*>(s_head + (v0 + 1) * K_DIM + hw_lane * 8);
    u32x4* p2 = reinterpret_cast<u32x4*>(s_head + (v0 + 2) * K_DIM + hw_lane * 8);
    u32x4* p3 = reinterpret_cast<u32x4*>(s_head + (v0 + 3) * K_DIM + hw_lane * 8);

    f16x2 s0[4], s1[4], s2[4], s3[4];
    __builtin_memcpy(s0, &r0, 16);
    __builtin_memcpy(s1, &r1, 16);
    __builtin_memcpy(s2, &r2, 16);
    __builtin_memcpy(s3, &r3, 16);

    auto dot8_f16 = [](const f16x2 s[4], const f16x2 k[4]) -> float {
        float acc = 0.0f;
        acc = __builtin_amdgcn_fdot2(s[0], k[0], acc, false);
        acc = __builtin_amdgcn_fdot2(s[1], k[1], acc, false);
        acc = __builtin_amdgcn_fdot2(s[2], k[2], acc, false);
        acc = __builtin_amdgcn_fdot2(s[3], k[3], acc, false);
        return acc;
    };

    // Phase A: Replay n_rep accepted stashed tokens using zero-conversion FP16 LDS loads.
    for (int j = 0; j < n_rep; ++j) {
        u32x4 kr = *reinterpret_cast<const u32x4*>(rep_k_lds[j] + hw_lane * 8);
        f16x2 kv[4];
        __builtin_memcpy(kv, &kr, 16);
        float g = g_rep[j], bt = b_rep[j];
        float d0 = dot8_f16(s0, kv), d1 = dot8_f16(s1, kv), d2 = dot8_f16(s2, kv), d3 = dot8_f16(s3, kv);
        hw16_sum_valu_x4(d0, d1, d2, d3);
        float u0 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 0]) - g * d0);
        float u1 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 1]) - g * d1);
        float u2 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 2]) - g * d2);
        float u3 = bt * (bf16_to_f32(rep_v_lds_flat[j * V_DIM + v0 + 3]) - g * d3);
        f16x2 gv = {(_Float16)g, (_Float16)g};
        f16x2 uv0 = {(_Float16)u0, (_Float16)u0}, uv1 = {(_Float16)u1, (_Float16)u1};
        f16x2 uv2 = {(_Float16)u2, (_Float16)u2}, uv3 = {(_Float16)u3, (_Float16)u3};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] = s0[i] * gv + uv0 * kv[i];
            s1[i] = s1[i] * gv + uv1 * kv[i];
            s2[i] = s2[i] * gv + uv2 * kv[i];
            s3[i] = s3[i] * gv + uv3 * kv[i];
        }
    }

    // Phase B: Verify sl speculative tokens, overwriting v_lds_flat in-place with BF16(o)
    // so fused_gdn_norm_quant_head can quantize directly from LDS without an HBM round-trip.
    for (int t = 0; t < sl; ++t) {
        u32x4 kr = *reinterpret_cast<const u32x4*>(k_lds[t] + hw_lane * 8);
        u32x4 qr = *reinterpret_cast<const u32x4*>(q_lds[t] + hw_lane * 8);
        f16x2 kv[4], qv[4];
        __builtin_memcpy(kv, &kr, 16);
        __builtin_memcpy(qv, &qr, 16);
        float g = g_cur[t], bt = b_cur[t];
        float d0 = dot8_f16(s0, kv), d1 = dot8_f16(s1, kv), d2 = dot8_f16(s2, kv), d3 = dot8_f16(s3, kv);
        hw16_sum_valu_x4(d0, d1, d2, d3);
        float oq0 = dot8_f16(s0, qv), oq1 = dot8_f16(s1, qv), oq2 = dot8_f16(s2, qv), oq3 = dot8_f16(s3, qv);
        hw16_sum_valu_x4(oq0, oq1, oq2, oq3);

        float u0 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 0]) - g * d0);
        float u1 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 1]) - g * d1);
        float u2 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 2]) - g * d2);
        float u3 = bt * (bf16_to_f32(v_lds_flat[t * V_DIM + v0 + 3]) - g * d3);
        float kq = kq_lds[t];
        float o0 = fmaf(u0, kq, g * oq0), o1 = fmaf(u1, kq, g * oq1);
        float o2 = fmaf(u2, kq, g * oq2), o3 = fmaf(u3, kq, g * oq3);
        if (hw_lane == 0) {
            uint2 pk;
            pk.x = static_cast<uint32_t>(f32_to_bf16_rne(o0)) | (static_cast<uint32_t>(f32_to_bf16_rne(o1)) << 16);
            pk.y = static_cast<uint32_t>(f32_to_bf16_rne(o2)) | (static_cast<uint32_t>(f32_to_bf16_rne(o3)) << 16);
            *reinterpret_cast<uint2*>(v_lds_flat + t * V_DIM + v0) = pk;
        }
        // Persist S_0 at t == 0 and skip the unneeded state update on the final token.
        if (t == 0 || t + 1 < sl) {
            f16x2 gv = {(_Float16)g, (_Float16)g};
            f16x2 uv0 = {(_Float16)u0, (_Float16)u0}, uv1 = {(_Float16)u1, (_Float16)u1};
            f16x2 uv2 = {(_Float16)u2, (_Float16)u2}, uv3 = {(_Float16)u3, (_Float16)u3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0[i] = s0[i] * gv + uv0 * kv[i];
                s1[i] = s1[i] * gv + uv1 * kv[i];
                s2[i] = s2[i] * gv + uv2 * kv[i];
                s3[i] = s3[i] * gv + uv3 * kv[i];
            }
            if (t == 0) {
                u32x4 w0, w1, w2, w3;
                __builtin_memcpy(&w0, s0, 16);
                __builtin_memcpy(&w1, s1, 16);
                __builtin_memcpy(&w2, s2, 16);
                __builtin_memcpy(&w3, s3, 16);
                store_u4_nt(p0, w0); store_u4_nt(p1, w1); store_u4_nt(p2, w2); store_u4_nt(p3, w3);
            }
        }
    }
}

// ============================================================================
// KERNEL 1: h_vt2 (96*B blocks = 48 heads x 2 V-tiles, 16w = 512 thr, 15.8 KB LDS)
// ============================================================================
// Best for B == 1: launches 96 workgroups to saturate all 64 RDNA4 CUs!
// Each block owns 1 V-head x 64 V-rows (32 half-waves x 2 rows = 64 rows in 1 pass).
// Because 3 heads x 2 V-tiles = 6 blocks share each GQA Q/K group `hg`, they use
// an agent-scoped atomic arrival counter (`arrive[seq*Hg + hg]`) so only the 6th
// block (prev == 5) writes the updated Q/K conv_state after all 6 have read it.
// ============================================================================
__launch_bounds__(512, 2)
__global__ void gdn_verify_h_vt2_16w_kernel(
    const uint16_t* __restrict__ x, int64_t x_stride,
    const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ conv_bias,
    uint16_t* __restrict__ conv_state, int64_t cs_s0, int64_t cs_s2, int state_len_max,
    const int32_t* __restrict__ cache_idx, int64_t cidx_stride,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ a_ptr, const uint16_t* __restrict__ b_ptr, int64_t ab_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint16_t* __restrict__ ssm_state, int64_t st_s0, int64_t st_s1,
    uint16_t* __restrict__ o_ptr,
    const int32_t* __restrict__ sidx, int64_t sidx_stride,
    int32_t* __restrict__ arrive,
    int num_seqs, int H, int Hg, float scale, float sp_thresh
) {
    const int h = blockIdx.x, seq = blockIdx.y, v_tile = blockIdx.z;
    const int32_t base_slot = sidx[seq * sidx_stride];
    const int32_t stash_slot = sidx[seq * sidx_stride + 1];
    if (base_slot <= 0 || stash_slot <= 0) return;
    const int32_t t0 = cu[seq], t1 = cu[seq + 1];
    const int sl = t1 - t0;
    if (sl <= 0 || sl > MAX_Q) return;
    const int32_t cslot = cache_idx[seq * cidx_stride];
    if (cslot <= 0) return;

    // na = tokens accepted from previous verification step; hg = GQA Q/K group (0..15).
    const int32_t na = num_accepted ? num_accepted[seq] : 1;
    const int hg = h / 3, v_base = v_tile * V_HALF;
    const int tid = threadIdx.x, hw_id = tid >> 4, hw_lane = tid & 15;

    // 15,808 B LDS (<= 16 KB -> fits 4 WGs/CU on RDNA4!).
    __shared__ float q_lds[MAX_Q][K_DIM];
    __shared__ float k_lds[MAX_Q][K_DIM];
    __shared__ float rep_k_lds[MAX_STASH][K_DIM];
    __shared__ float v_lds[MAX_Q][V_HALF];
    __shared__ float rep_v_lds[MAX_STASH][V_HALF];
    __shared__ float g_cur[MAX_Q], b_cur[MAX_Q], a_raw_cur[MAX_Q], b_raw_cur[MAX_Q];
    __shared__ float g_rep[MAX_STASH], b_rep[MAX_STASH];
    __shared__ int sm_is_last, sm_n_rep;

    // History indices in conv_state: rolling back to `na` selects the 3 causal taps
    // [na-1, na, na+1] immediately preceding token 0 of the current step.
    const float neg_exp_A = -__expf(A_log[h]), dtb = dt_bias[h];
    uint16_t* cs_base = conv_state + static_cast<int64_t>(cslot) * cs_s0;
    const int idx_h0 = na - 1, idx_h1 = na, idx_h2 = na + 1;
    // Packed in_proj_qkvz channel layout: Q=[0..2047], K=[2048..4095], V=[4096..10239].
    const int q_ch_off = hg * K_DIM, k_ch_off = 2048 + hg * K_DIM, v_ch_off = 4096 + h * V_DIM + v_base;
    uint16_t qk_h1_save = 0, qk_h2_save = 0;

    // Stage 1: Parallel 4-tap causal depthwise Conv1D + SiLU + gating preparation.
    //   - tid 0..255:     Q (0..127) and K (128..255) Conv1D -> q_lds / k_lds (defer conv_state write)
    //   - tid 256..319:   V[v_base..v_base+63] Conv1D -> v_lds + immediate conv_state update (owned exclusively!)
    //   - tid 320..320+sl: compute decay g_cur and write-gate b_cur from raw (a, b) projections
    if (tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127;
        const int ch = (is_k ? k_ch_off : q_ch_off) + c;
        uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
        uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
        uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
        // Save h1/h2 in registers in case this block wins the last-arrival Q/K conv_state commit.
        qk_h1_save = h1_u; qk_h2_save = h2_u;
        uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
        float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
        float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
        float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
        for (int t = 0; t < sl; ++t) {
            float s3 = bf16_to_f32(x[(t0 + t) * x_stride + ch]);
            // Round through BF16 after SiLU to stay bit-exact with unfused Conv1D -> BF16 -> GDN.
            float y_q = bf16_to_f32(f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias)));
            if (is_k) k_lds[t][c] = y_q; else q_lds[t][c] = y_q;
            s0 = s1; s1 = s2; s2 = s3;
        }
    } else if (tid < 320) {
        int vi = tid - 256, ch = v_ch_off + vi;
        uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
        uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
        uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
        uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
        float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
        float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
        // Shift surviving history [h1, h2] into slots [0, 1] and append current tokens [2..2+sl-1].
        cs_base[0 * cs_s2 + ch] = h1_u; cs_base[1 * cs_s2 + ch] = h2_u;
        float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
        for (int t = 0; t < sl; ++t) {
            uint16_t x_u = x[(t0 + t) * x_stride + ch];
            cs_base[(2 + t) * cs_s2 + ch] = x_u;
            float s3 = bf16_to_f32(x_u);
            v_lds[t][vi] = bf16_to_f32(f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias)));
            s0 = s1; s1 = s2; s2 = s3;
        }
    } else if (tid < 320 + sl) {
        int t = tid - 320;
        float av = bf16_to_f32(a_ptr[(t0 + t) * ab_stride + h]);
        float bv = bf16_to_f32(b_ptr[(t0 + t) * ab_stride + h]);
        a_raw_cur[t] = av; b_raw_cur[t] = bv;
        g_cur[t] = __expf(neg_exp_A * softplus_f32(av + dtb, sp_thresh));
        b_cur[t] = sigmoid_f32(bv);
    }
    __syncthreads();

    // Stage 2: Check last-arrival for shared Q/K conv_state AND parse LZS1 stash header.
    // Each head's 32 KB stash slot holds two 8 KB regions (v_tile=0 at +0, v_tile=1 at +8192)
    // so vt2 and vt1 kernels operate identically on the same stash layout.
    uint8_t* stash_reg = reinterpret_cast<uint8_t*>(
        ssm_state + static_cast<int64_t>(stash_slot) * st_s0 + static_cast<int64_t>(h) * st_s1
    ) + v_tile * 8192;

    if (tid == 0) {
        // 3 heads x 2 V-tiles = 6 blocks share Q/K group `hg`; prev==5 is the final reader.
        int prev = __hip_atomic_fetch_add(&arrive[seq * Hg + hg], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        sm_is_last = (prev == 5) ? 1 : 0;
        if (prev == 5) __hip_atomic_store(&arrive[seq * Hg + hg], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (tid == 1) {
        // LZS1 header: hdr[0]=magic, hdr[1]=stashed_count, hdr[2]=base_slot, hdr[3]=version(2).
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(stash_reg);
        int nr = 0;
        if (hdr[0] == LZS1_MAGIC && hdr[2] == static_cast<uint32_t>(base_slot) && na > 1 && hdr[1] > 0) {
            nr = na - 1;
            if (nr > static_cast<int>(hdr[1])) nr = static_cast<int>(hdr[1]);
            if (nr > MAX_STASH) nr = MAX_STASH;
        }
        sm_n_rep = nr;
    }
    lds_barrier();

    // Only the last block to finish reading Q/K conv_state commits its shifted history.
    if (sm_is_last && tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127, ch = (is_k ? k_ch_off : q_ch_off) + c;
        cs_base[0 * cs_s2 + ch] = qk_h1_save;
        cs_base[1 * cs_s2 + ch] = qk_h2_save;
        for (int t = 0; t < sl; ++t) cs_base[(2 + t) * cs_s2 + ch] = x[(t0 + t) * x_stride + ch];
    }

    // Stage 3: Read previous step's LZS1 stash (g_rep, b_rep, rep_k, rep_v) BEFORE overwriting it.
    // Each 768 B stash entry at +128+j*768 has: [0..255] unused q, [256..511] bf16 k[128],
    // [512..639] bf16 v[0..63], [640..767] bf16 v[64..127].
    const int n_rep = sm_n_rep;
    if (n_rep > 0) {
        if (tid < n_rep) {
            const float* ab_st = reinterpret_cast<const float*>(stash_reg + 64);
            g_rep[tid] = __expf(neg_exp_A * softplus_f32(ab_st[tid * 2 + 0] + dtb, sp_thresh));
            b_rep[tid] = sigmoid_f32(ab_st[tid * 2 + 1]);
        }
        if (tid < n_rep * 24) {
            // 24 u32x4s per replay entry = 16 for k[128] + 8 for v_half[64].
            int j = tid / 24, rem = tid - j * 24;
            const uint8_t* entry = stash_reg + 128 + j * 768;
            if (rem < 16) {
                u32x4 raw = *(reinterpret_cast<const u32x4*>(entry + 256) + rem);
                float* dst = rep_k_lds[j] + rem * 8;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dst[w * 2 + 0] = bf16_to_f32(raw[w] & 0xFFFFu);
                    dst[w * 2 + 1] = bf16_to_f32(raw[w] >> 16);
                }
            } else {
                int vr = rem - 16;
                u32x4 raw = *(reinterpret_cast<const u32x4*>(entry + 512 + v_tile * 128) + vr);
                float* dst = rep_v_lds[j] + vr * 8;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dst[w * 2 + 0] = bf16_to_f32(raw[w] & 0xFFFFu);
                    dst[w * 2 + 1] = bf16_to_f32(raw[w] >> 16);
                }
            }
        }
    }
    __syncthreads();

    // Stage 4: Write NEW LZS1 stash for tokens 1..sl-1 BEFORE L2-norm mutates k_lds!
    // Skips unused q[1..7] writes (-40% stash DRAM traffic); <= 7*24 = 168 u32x4s fit in 1 burst.
    if (tid == 0) {
        uint32_t* hdr = reinterpret_cast<uint32_t*>(stash_reg);
        hdr[0] = LZS1_MAGIC; hdr[1] = static_cast<uint32_t>(sl - 1);
        hdr[2] = static_cast<uint32_t>(base_slot); hdr[3] = 2u;
    }
    if (tid < sl - 1) {
        float* ab_st = reinterpret_cast<float*>(stash_reg + 64);
        ab_st[tid * 2 + 0] = a_raw_cur[tid + 1];
        ab_st[tid * 2 + 1] = b_raw_cur[tid + 1];
    }
    if (tid < (sl - 1) * 24) {
        int j = tid / 24, rem = tid - j * 24;
        uint8_t* entry = stash_reg + 128 + j * 768;
        const float* src = (rem < 16) ? (k_lds[j + 1] + rem * 8) : (v_lds[j + 1] + (rem - 16) * 8);
        u32x4* dst = (rem < 16) ? (reinterpret_cast<u32x4*>(entry + 256) + rem)
                                : (reinterpret_cast<u32x4*>(entry + 512 + v_tile * 128) + (rem - 16));
        u32x4 packed;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            packed[w] = static_cast<uint32_t>(f32_to_bf16_rne(src[w * 2 + 0]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne(src[w * 2 + 1])) << 16);
        store_u4_nt(dst, packed);
    }
    lds_barrier();

    // Stage 5: In-place L2 normalization of q (with 1/sqrt(K_DIM) scale), k, and rep_k.
    // Total vectors = 2*sl + n_rep <= 23 <= 32 half-waves, so every vector finishes in 1 pass.
    const int total_vecs = 2 * sl + n_rep;
    if (hw_id < total_vecs) {
        float* vec = (hw_id < sl) ? q_lds[hw_id] : ((hw_id < 2 * sl) ? k_lds[hw_id - sl] : rep_k_lds[hw_id - 2 * sl]);
        float mult = (hw_id < sl) ? scale : 1.0f;
        float4 a4 = *reinterpret_cast<const float4*>(vec + hw_lane * 8 + 0);
        float4 b4 = *reinterpret_cast<const float4*>(vec + hw_lane * 8 + 4);
        float ssq = hw16_sum_valu(a4.x*a4.x + a4.y*a4.y + a4.z*a4.z + a4.w*a4.w
                                + b4.x*b4.x + b4.y*b4.y + b4.z*b4.z + b4.w*b4.w);
        float inv = rsqrtf(ssq + 1e-6f) * mult;
        a4.x *= inv; a4.y *= inv; a4.z *= inv; a4.w *= inv;
        b4.x *= inv; b4.y *= inv; b4.z *= inv; b4.w *= inv;
        *reinterpret_cast<float4*>(vec + hw_lane * 8 + 0) = a4;
        *reinterpret_cast<float4*>(vec + hw_lane * 8 + 4) = b4;
    }
    lds_barrier();

    // Stage 6: Precompute kq_lds[t] = dot(q_t, k_t) so the recurrence can emit o_t
    // before updating S_t and skip the final token's state update.
    __shared__ float kq_lds[MAX_Q];
    if (hw_id < sl) {
        float4 qa = *reinterpret_cast<const float4*>(q_lds[hw_id] + hw_lane * 8 + 0);
        float4 qb = *reinterpret_cast<const float4*>(q_lds[hw_id] + hw_lane * 8 + 4);
        float4 ka = *reinterpret_cast<const float4*>(k_lds[hw_id] + hw_lane * 8 + 0);
        float4 kb = *reinterpret_cast<const float4*>(k_lds[hw_id] + hw_lane * 8 + 4);
        float dp = hw16_sum_valu(qa.x*ka.x + qa.y*ka.y + qa.z*ka.z + qa.w*ka.w
                               + qb.x*kb.x + qb.y*kb.y + qb.z*kb.z + qb.w*kb.w);
        if (hw_lane == 0) kq_lds[hw_id] = dp;
    }
    lds_barrier();

    // Stage 7: Single-pass 2 rows/half-wave recurrence (32 half-waves x 2 = 64 V-rows).
    // Uses direct FP32 v_lds with zero outer-loop overhead and persists S_0 at t == 0.
    uint16_t* s_head = ssm_state + static_cast<int64_t>(base_slot) * st_s0 + static_cast<int64_t>(h) * st_s1;
    uint16_t* o_base = o_ptr + (static_cast<int64_t>(t0) * H + h) * V_DIM + v_base;
    const int64_t o_row_stride = static_cast<int64_t>(H) * V_DIM;
    const int v0 = hw_id * 2, v1 = v0 + 1;
    u32x4* p0 = reinterpret_cast<u32x4*>(s_head + (v_base + v0) * K_DIM + hw_lane * 8);
    u32x4* p1 = reinterpret_cast<u32x4*>(s_head + (v_base + v1) * K_DIM + hw_lane * 8);
    float s0[8], s1[8];
    unpack_8xhalf(load_u4_nt(p0), s0);
    unpack_8xhalf(load_u4_nt(p1), s1);

    // Replay n_rep accepted stashed tokens.
    for (int j = 0; j < n_rep; ++j) {
        float4 ka = *reinterpret_cast<const float4*>(rep_k_lds[j] + hw_lane * 8 + 0);
        float4 kb = *reinterpret_cast<const float4*>(rep_k_lds[j] + hw_lane * 8 + 4);
        float g = g_rep[j], bt = b_rep[j];
        float d0 = s0[0]*ka.x + s0[1]*ka.y + s0[2]*ka.z + s0[3]*ka.w + s0[4]*kb.x + s0[5]*kb.y + s0[6]*kb.z + s0[7]*kb.w;
        float d1 = s1[0]*ka.x + s1[1]*ka.y + s1[2]*ka.z + s1[3]*ka.w + s1[4]*kb.x + s1[5]*kb.y + s1[6]*kb.z + s1[7]*kb.w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= g; s1[i] *= g; }
        hw16_sum_valu_x2(d0, d1);
        float u0 = bt * (rep_v_lds[j][v0] - g * d0), u1 = bt * (rep_v_lds[j][v1] - g * d1);
        s0[0]=fmaf(u0,ka.x,s0[0]); s0[1]=fmaf(u0,ka.y,s0[1]); s0[2]=fmaf(u0,ka.z,s0[2]); s0[3]=fmaf(u0,ka.w,s0[3]);
        s0[4]=fmaf(u0,kb.x,s0[4]); s0[5]=fmaf(u0,kb.y,s0[5]); s0[6]=fmaf(u0,kb.z,s0[6]); s0[7]=fmaf(u0,kb.w,s0[7]);
        s1[0]=fmaf(u1,ka.x,s1[0]); s1[1]=fmaf(u1,ka.y,s1[1]); s1[2]=fmaf(u1,ka.z,s1[2]); s1[3]=fmaf(u1,ka.w,s1[3]);
        s1[4]=fmaf(u1,kb.x,s1[4]); s1[5]=fmaf(u1,kb.y,s1[5]); s1[6]=fmaf(u1,kb.z,s1[6]); s1[7]=fmaf(u1,kb.w,s1[7]);
    }
    // Process sl current speculative tokens and write BF16 core_attn_out to o_base.
    for (int t = 0; t < sl; ++t) {
        float4 ka = *reinterpret_cast<const float4*>(k_lds[t] + hw_lane * 8 + 0);
        float4 kb = *reinterpret_cast<const float4*>(k_lds[t] + hw_lane * 8 + 4);
        float4 qa = *reinterpret_cast<const float4*>(q_lds[t] + hw_lane * 8 + 0);
        float4 qb = *reinterpret_cast<const float4*>(q_lds[t] + hw_lane * 8 + 4);
        float g = g_cur[t], bt = b_cur[t];
        float d0  = s0[0]*ka.x + s0[1]*ka.y + s0[2]*ka.z + s0[3]*ka.w + s0[4]*kb.x + s0[5]*kb.y + s0[6]*kb.z + s0[7]*kb.w;
        float d1  = s1[0]*ka.x + s1[1]*ka.y + s1[2]*ka.z + s1[3]*ka.w + s1[4]*kb.x + s1[5]*kb.y + s1[6]*kb.z + s1[7]*kb.w;
        float oq0 = s0[0]*qa.x + s0[1]*qa.y + s0[2]*qa.z + s0[3]*qa.w + s0[4]*qb.x + s0[5]*qb.y + s0[6]*qb.z + s0[7]*qb.w;
        float oq1 = s1[0]*qa.x + s1[1]*qa.y + s1[2]*qa.z + s1[3]*qa.w + s1[4]*qb.x + s1[5]*qb.y + s1[6]*qb.z + s1[7]*qb.w;
        hw16_sum_valu_x4(d0, d1, oq0, oq1);
        float u0 = bt * (v_lds[t][v0] - g * d0), u1 = bt * (v_lds[t][v1] - g * d1);
        float kq = kq_lds[t];
        float o0 = fmaf(u0, kq, g * oq0), o1 = fmaf(u1, kq, g * oq1);
        if (hw_lane == 0) {
            *reinterpret_cast<uint32_t*>(o_base + t * o_row_stride + v0) =
                static_cast<uint32_t>(f32_to_bf16_rne(o0)) | (static_cast<uint32_t>(f32_to_bf16_rne(o1)) << 16);
        }
        if (t == 0 || t + 1 < sl) {
            s0[0]=fmaf(g,s0[0],u0*ka.x); s0[1]=fmaf(g,s0[1],u0*ka.y); s0[2]=fmaf(g,s0[2],u0*ka.z); s0[3]=fmaf(g,s0[3],u0*ka.w);
            s0[4]=fmaf(g,s0[4],u0*kb.x); s0[5]=fmaf(g,s0[5],u0*kb.y); s0[6]=fmaf(g,s0[6],u0*kb.z); s0[7]=fmaf(g,s0[7],u0*kb.w);
            s1[0]=fmaf(g,s1[0],u1*ka.x); s1[1]=fmaf(g,s1[1],u1*ka.y); s1[2]=fmaf(g,s1[2],u1*ka.z); s1[3]=fmaf(g,s1[3],u1*ka.w);
            s1[4]=fmaf(g,s1[4],u1*kb.x); s1[5]=fmaf(g,s1[5],u1*kb.y); s1[6]=fmaf(g,s1[6],u1*kb.z); s1[7]=fmaf(g,s1[7],u1*kb.w);
            if (t == 0) {
                store_u4_nt(p0, pack_8xhalf(s0));
                store_u4_nt(p1, pack_8xhalf(s1));
            }
        }
    }
}

// ============================================================================
// KERNEL 2: hg3_vt2 (32*B blocks = 16 GQA groups x 2 V-tiles, 8w or 16w, <= 16 KB LDS)
// ============================================================================
// Best for medium batches (B = 2..5 -> 64..160 blocks). Grouping all 3 V-heads
// belonging to GQA group `hg` inside one block amortizes Q/K Conv1D, Q/K L2-norm,
// and kq dot products 3x, and cuts `arrive` contention from 6 blocks down to 2
// (only v_tile=0 and v_tile=1 share `hg`).
// ============================================================================
template <int NWAVES>
__launch_bounds__(NWAVES * 32, (NWAVES == 8) ? 4 : 2)
__global__ void gdn_verify_hg3_vt2_kernel(
    const uint16_t* __restrict__ x, int64_t x_stride,
    const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ conv_bias,
    uint16_t* __restrict__ conv_state, int64_t cs_s0, int64_t cs_s2, int state_len_max,
    const int32_t* __restrict__ cache_idx, int64_t cidx_stride,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ a_ptr, const uint16_t* __restrict__ b_ptr, int64_t ab_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint16_t* __restrict__ ssm_state, int64_t st_s0, int64_t st_s1,
    uint16_t* __restrict__ o_ptr,
    const int32_t* __restrict__ sidx, int64_t sidx_stride,
    int32_t* __restrict__ arrive,
    int num_seqs, int H, int Hg, float scale, float sp_thresh
) {
    const int hg = blockIdx.x, seq = blockIdx.y, v_tile = blockIdx.z;
    const int32_t base_slot = sidx[seq * sidx_stride];
    const int32_t stash_slot = sidx[seq * sidx_stride + 1];
    if (base_slot <= 0 || stash_slot <= 0) return;
    const int32_t t0 = cu[seq], t1 = cu[seq + 1];
    const int sl = t1 - t0;
    if (sl <= 0 || sl > MAX_Q) return;
    const int32_t cslot = cache_idx[seq * cidx_stride];
    if (cslot <= 0) return;

    const int32_t na = num_accepted ? num_accepted[seq] : 1;
    const int v_base = v_tile * V_HALF;
    const int tid = threadIdx.x, hw_id = tid >> 4, hw_lane = tid & 15;
    constexpr int NTHR = NWAVES * 32, NHW = NWAVES * 2;

    // 4096 + 4096 + 3584 + 3072 + 896 + 448 = 16,192 B (<= 16,384 B -> 4 WGs/CU!).
    // Storing v_lds and rep_v_lds as BF16 keeps all 3 heads' V-halves inside 16 KB.
    __shared__ float q_lds[MAX_Q][K_DIM];
    __shared__ float k_lds[MAX_Q][K_DIM];
    __shared__ float rep_k_lds[MAX_STASH][K_DIM];
    __shared__ uint16_t v_lds[3][MAX_Q][V_HALF];
    __shared__ uint16_t rep_v_lds[MAX_STASH][V_HALF];
    __shared__ float g_cur[3][MAX_Q], b_cur[3][MAX_Q], a_raw_cur[3][MAX_Q], b_raw_cur[3][MAX_Q];
    __shared__ float g_rep[MAX_STASH], b_rep[MAX_STASH];
    __shared__ int sm_is_last, sm_n_rep;

    uint16_t* cs_base = conv_state + static_cast<int64_t>(cslot) * cs_s0;
    const int idx_h0 = na - 1, idx_h1 = na, idx_h2 = na + 1;
    const int q_ch_off = hg * K_DIM, k_ch_off = 2048 + hg * K_DIM;
    uint16_t qk_h1_save = 0, qk_h2_save = 0;

    // Stage 1: Conv1D + SiLU for shared Q/K (256 channels), all 3 heads' V-halves
    // (192 channels), and all 3 heads' (g_cur, b_cur) gating scalars in parallel.
    if (tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127, ch = (is_k ? k_ch_off : q_ch_off) + c;
        uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
        uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
        uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
        qk_h1_save = h1_u; qk_h2_save = h2_u;
        uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
        float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
        float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
        float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
        for (int t = 0; t < sl; ++t) {
            float s3 = bf16_to_f32(x[(t0 + t) * x_stride + ch]);
            float y_q = bf16_to_f32(f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias)));
            if (is_k) k_lds[t][c] = y_q; else q_lds[t][c] = y_q;
            s0 = s1; s1 = s2; s2 = s3;
        }
    }
    {
        // With 512 threads, V runs in parallel with Q/K on threads 256..447; with 256 threads it reuses 0..191.
        int v_idx = (NTHR >= 512) ? (tid - 256) : tid;
        if (v_idx >= 0 && v_idx < 192) {
            int sub = v_idx >> 6, vi = v_idx & 63, h = hg * 3 + sub;
            int ch = 4096 + h * V_DIM + v_base + vi;
            uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
            uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
            uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
            uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
            float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
            float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
            float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
            cs_base[0 * cs_s2 + ch] = h1_u; cs_base[1 * cs_s2 + ch] = h2_u;
            float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
            for (int t = 0; t < sl; ++t) {
                uint16_t x_u = x[(t0 + t) * x_stride + ch];
                cs_base[(2 + t) * cs_s2 + ch] = x_u;
                float s3 = bf16_to_f32(x_u);
                v_lds[sub][t][vi] = f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias));
                s0 = s1; s1 = s2; s2 = s3;
            }
        }
    }
    {
        int g_idx = (NTHR >= 512) ? (tid - 448) : (tid - 192);
        if (g_idx >= 0 && g_idx < 3 * sl) {
            int sub = g_idx / sl, t = g_idx - sub * sl, h = hg * 3 + sub;
            float av = bf16_to_f32(a_ptr[(t0 + t) * ab_stride + h]);
            float bv = bf16_to_f32(b_ptr[(t0 + t) * ab_stride + h]);
            a_raw_cur[sub][t] = av; b_raw_cur[sub][t] = bv;
            g_cur[sub][t] = __expf(-__expf(A_log[h]) * softplus_f32(av + dt_bias[h], sp_thresh));
            b_cur[sub][t] = sigmoid_f32(bv);
        }
    }
    __syncthreads();

    // Stage 2: Synchronize Q/K conv_state update across the 2 V-tiles (prev == 1 is last)
    // and read the shared LZS1 stash header from head 0 of this GQA group.
    uint8_t* stash_h0 = reinterpret_cast<uint8_t*>(
        ssm_state + static_cast<int64_t>(stash_slot) * st_s0 + static_cast<int64_t>(hg * 3) * st_s1
    ) + v_tile * 8192;

    if (tid == 0) {
        int prev = __hip_atomic_fetch_add(&arrive[seq * Hg + hg], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        sm_is_last = (prev == 1) ? 1 : 0;
        if (prev == 1) __hip_atomic_store(&arrive[seq * Hg + hg], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (tid == 1) {
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(stash_h0);
        int nr = 0;
        if (hdr[0] == LZS1_MAGIC && hdr[2] == static_cast<uint32_t>(base_slot) && na > 1 && hdr[1] > 0) {
            nr = na - 1;
            if (nr > static_cast<int>(hdr[1])) nr = static_cast<int>(hdr[1]);
            if (nr > MAX_STASH) nr = MAX_STASH;
        }
        sm_n_rep = nr;
    }
    lds_barrier();

    if (sm_is_last && tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127, ch = (is_k ? k_ch_off : q_ch_off) + c;
        cs_base[0 * cs_s2 + ch] = qk_h1_save;
        cs_base[1 * cs_s2 + ch] = qk_h2_save;
        for (int t = 0; t < sl; ++t) cs_base[(2 + t) * cs_s2 + ch] = x[(t0 + t) * x_stride + ch];
    }

    // Stage 3: Load shared rep_k once (identical across all 3 heads in `hg`), then
    // immediately broadcast new k[1..sl-1] to all 3 heads' stashes before L2-norm.
    const int n_rep = sm_n_rep;
    if (n_rep > 0 && tid < n_rep * 16) {
        int j = tid >> 4, rem = tid & 15;
        u32x4 raw = *(reinterpret_cast<const u32x4*>(stash_h0 + 128 + j * 768 + 256) + rem);
        float* dst = rep_k_lds[j] + rem * 8;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            dst[w * 2 + 0] = bf16_to_f32(raw[w] & 0xFFFFu);
            dst[w * 2 + 1] = bf16_to_f32(raw[w] >> 16);
        }
    }
    __syncthreads();

    // Write NEW k stash (skipping unused q) to all 3 heads BEFORE L2-norm mutates k_lds.
    if (tid < (sl - 1) * 16) {
        int j = tid >> 4, rem = tid & 15;
        const float* src = k_lds[j + 1] + rem * 8;
        u32x4 packed;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            packed[w] = static_cast<uint32_t>(f32_to_bf16_rne(src[w * 2 + 0]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne(src[w * 2 + 1])) << 16);
        int byte_off = 128 + j * 768 + 256 + rem * 16;
        #pragma unroll
        for (int sub = 0; sub < 3; ++sub)
            store_u4_nt(reinterpret_cast<u32x4*>(stash_h0 + static_cast<int64_t>(sub) * st_s1 * 2 + byte_off), packed);
    }
    lds_barrier();

    // Stage 4: L2-norm q, k, rep_k and precompute kq_lds[t] ONCE for all 3 heads.
    const int total_vecs = 2 * sl + n_rep;
    for (int vid = hw_id; vid < total_vecs; vid += NHW) {
        float* vec = (vid < sl) ? q_lds[vid] : ((vid < 2 * sl) ? k_lds[vid - sl] : rep_k_lds[vid - 2 * sl]);
        float mult = (vid < sl) ? scale : 1.0f;
        float4 a4 = *reinterpret_cast<const float4*>(vec + hw_lane * 8 + 0);
        float4 b4 = *reinterpret_cast<const float4*>(vec + hw_lane * 8 + 4);
        float ssq = hw16_sum_valu(a4.x*a4.x + a4.y*a4.y + a4.z*a4.z + a4.w*a4.w
                                + b4.x*b4.x + b4.y*b4.y + b4.z*b4.z + b4.w*b4.w);
        float inv = rsqrtf(ssq + 1e-6f) * mult;
        a4.x *= inv; a4.y *= inv; a4.z *= inv; a4.w *= inv;
        b4.x *= inv; b4.y *= inv; b4.z *= inv; b4.w *= inv;
        *reinterpret_cast<float4*>(vec + hw_lane * 8 + 0) = a4;
        *reinterpret_cast<float4*>(vec + hw_lane * 8 + 4) = b4;
    }
    lds_barrier();

    __shared__ float kq_lds[MAX_Q];
    for (int t = hw_id; t < sl; t += NHW) {
        float4 qa = *reinterpret_cast<const float4*>(q_lds[t] + hw_lane * 8 + 0);
        float4 qb = *reinterpret_cast<const float4*>(q_lds[t] + hw_lane * 8 + 4);
        float4 ka = *reinterpret_cast<const float4*>(k_lds[t] + hw_lane * 8 + 0);
        float4 kb = *reinterpret_cast<const float4*>(k_lds[t] + hw_lane * 8 + 4);
        float dp = hw16_sum_valu(qa.x*ka.x + qa.y*ka.y + qa.z*ka.z + qa.w*ka.w
                               + qb.x*kb.x + qb.y*kb.y + qb.z*kb.z + qb.w*kb.w);
        if (hw_lane == 0) kq_lds[t] = dp;
    }
    lds_barrier();

    // Stage 5: Loop over the 3 V-heads belonging to this GQA group.
    // For each head: load old rep_ab/rep_v -> write new hdr/ab/v -> prefetch & run recurrence.
    const int64_t o_row_stride = static_cast<int64_t>(H) * V_DIM;
    for (int sub = 0; sub < 3; ++sub) {
        const int h = hg * 3 + sub;
        uint8_t* stash_reg = stash_h0 + static_cast<int64_t>(sub) * st_s1 * 2;
        if (n_rep > 0) {
            if (tid < n_rep) {
                const float* ab_st = reinterpret_cast<const float*>(stash_reg + 64);
                g_rep[tid] = __expf(-__expf(A_log[h]) * softplus_f32(ab_st[tid * 2 + 0] + dt_bias[h], sp_thresh));
                b_rep[tid] = sigmoid_f32(ab_st[tid * 2 + 1]);
            }
            if (tid < n_rep * 8) {
                int j = tid >> 3, vr = tid & 7;
                *reinterpret_cast<u32x4*>(rep_v_lds[j] + vr * 8) =
                    *(reinterpret_cast<const u32x4*>(stash_reg + 128 + j * 768 + 512 + v_tile * 128) + vr);
            }
        }
        __syncthreads();

        // Commit per-head stash header, raw (a, b), and BF16 V-half for tokens 1..sl-1.
        if (tid == 0) {
            uint32_t* hdr = reinterpret_cast<uint32_t*>(stash_reg);
            hdr[0] = LZS1_MAGIC; hdr[1] = static_cast<uint32_t>(sl - 1);
            hdr[2] = static_cast<uint32_t>(base_slot); hdr[3] = 2u;
        }
        if (tid < sl - 1) {
            float* ab_st = reinterpret_cast<float*>(stash_reg + 64);
            ab_st[tid * 2 + 0] = a_raw_cur[sub][tid + 1];
            ab_st[tid * 2 + 1] = b_raw_cur[sub][tid + 1];
        }
        if (tid < (sl - 1) * 8) {
            int j = tid >> 3, vr = tid & 7;
            store_u4_nt(reinterpret_cast<u32x4*>(stash_reg + 128 + j * 768 + 512 + v_tile * 128) + vr,
                        *reinterpret_cast<const u32x4*>(v_lds[sub][j + 1] + vr * 8));
        }

        // Prefetch first pair of FP16 SSM state rows and run 2-row Half-Wave16 recurrence.
        uint16_t* s_head = ssm_state + static_cast<int64_t>(base_slot) * st_s0 + static_cast<int64_t>(h) * st_s1;
        uint16_t* o_base = o_ptr + (static_cast<int64_t>(t0) * H + h) * V_DIM + v_base;
        u32x4 r0 = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (v_base + hw_id * 2) * K_DIM + hw_lane * 8));
        u32x4 r1 = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (v_base + hw_id * 2 + 1) * K_DIM + hw_lane * 8));
        run_recurrence_2row<NHW, V_HALF>(
            s_head, o_base, o_row_stride, v_base, hw_id, hw_lane, sl, n_rep,
            q_lds, k_lds, rep_k_lds, kq_lds, &v_lds[sub][0][0], &rep_v_lds[0][0],
            g_cur[sub], b_cur[sub], g_rep, b_rep, r0, r1
        );
        if (sub < 2) lds_barrier();
    }
}

// ============================================================================
// KERNEL 3: hg3_vt1 (16*B blocks, ZERO arrive atomics! 16w = 512 thr, <= 16 KB LDS)
// ============================================================================
// Best for larger batches (B >= 6 -> >= 96 blocks): one workgroup owns ALL 3 heads
// AND ALL 128 V-rows of (seq, hg), so it updates Q/K conv_state immediately with
// zero inter-block atomics! To remain binary-compatible with vt2 kernels (and
// lazy materialization), it mirrors headers, ab, and k into BOTH 8 KB stash
// regions (+0 for v[0..63], +8192 for v[64..127]) and splits v across both regions.
// ============================================================================
__launch_bounds__(512, 2)
__global__ void gdn_verify_hg3_vt1_16w_kernel(
    const uint16_t* __restrict__ x, int64_t x_stride,
    const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ conv_bias,
    uint16_t* __restrict__ conv_state, int64_t cs_s0, int64_t cs_s2, int state_len_max,
    const int32_t* __restrict__ cache_idx, int64_t cidx_stride,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ a_ptr, const uint16_t* __restrict__ b_ptr, int64_t ab_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint16_t* __restrict__ ssm_state, int64_t st_s0, int64_t st_s1,
    uint16_t* __restrict__ o_ptr,
    const int32_t* __restrict__ sidx, int64_t sidx_stride,
    int num_seqs, int H, int Hg, float scale, float sp_thresh
) {
    const int hg = blockIdx.x, seq = blockIdx.y;
    const int32_t base_slot = sidx[seq * sidx_stride];
    const int32_t stash_slot = sidx[seq * sidx_stride + 1];
    if (base_slot <= 0 || stash_slot <= 0) return;
    const int32_t t0 = cu[seq], t1 = cu[seq + 1];
    const int sl = t1 - t0;
    if (sl <= 0 || sl > MAX_Q) return;
    const int32_t cslot = cache_idx[seq * cidx_stride];
    if (cslot <= 0) return;

    const int32_t na = num_accepted ? num_accepted[seq] : 1;
    const int tid = threadIdx.x, hw_id = tid >> 4, hw_lane = tid & 15;

    // 4096 + 4096 + 3584 + 2048 (v 1 head x 128 bf16) + 1792 (rep_v 1 head x 128 bf16) + 448 = 16,064 B (<= 16 KB!).
    // Reusing one v_lds/rep_v_lds buffer sequentially across sub=0..2 keeps LDS <= 16 KB.
    __shared__ float q_lds[MAX_Q][K_DIM];
    __shared__ float k_lds[MAX_Q][K_DIM];
    __shared__ float rep_k_lds[MAX_STASH][K_DIM];
    __shared__ uint16_t v_lds[MAX_Q][V_DIM];
    __shared__ uint16_t rep_v_lds[MAX_STASH][V_DIM];
    __shared__ float g_cur[3][MAX_Q], b_cur[3][MAX_Q], a_raw_cur[3][MAX_Q], b_raw_cur[3][MAX_Q];
    __shared__ float g_rep[MAX_STASH], b_rep[MAX_STASH];
    __shared__ int sm_n_rep;

    uint16_t* cs_base = conv_state + static_cast<int64_t>(cslot) * cs_s0;
    const int idx_h0 = na - 1, idx_h1 = na, idx_h2 = na + 1;
    const int q_ch_off = hg * K_DIM, k_ch_off = 2048 + hg * K_DIM;

    // Stage 1: Q/K Conv1D + immediate conv_state update (no atomics needed because this
    // block is the sole owner of hg!), in parallel with (g_cur, b_cur) and stash header parse.
    if (tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127, ch = (is_k ? k_ch_off : q_ch_off) + c;
        uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
        uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
        uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
        cs_base[0 * cs_s2 + ch] = h1_u;
        cs_base[1 * cs_s2 + ch] = h2_u;
        uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
        float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
        float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
        float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
        for (int t = 0; t < sl; ++t) {
            uint16_t x_u = x[(t0 + t) * x_stride + ch];
            cs_base[(2 + t) * cs_s2 + ch] = x_u;
            float s3 = bf16_to_f32(x_u);
            float y_q = bf16_to_f32(f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias)));
            if (is_k) k_lds[t][c] = y_q; else q_lds[t][c] = y_q;
            s0 = s1; s1 = s2; s2 = s3;
        }
    } else if (tid >= 256 && tid < 256 + 3 * sl) {
        int g_idx = tid - 256;
        int sub = g_idx / sl, t = g_idx - sub * sl, h = hg * 3 + sub;
        float av = bf16_to_f32(a_ptr[(t0 + t) * ab_stride + h]);
        float bv = bf16_to_f32(b_ptr[(t0 + t) * ab_stride + h]);
        a_raw_cur[sub][t] = av; b_raw_cur[sub][t] = bv;
        g_cur[sub][t] = __expf(-__expf(A_log[h]) * softplus_f32(av + dt_bias[h], sp_thresh));
        b_cur[sub][t] = sigmoid_f32(bv);
    }

    uint8_t* stash_h0 = reinterpret_cast<uint8_t*>(
        ssm_state + static_cast<int64_t>(stash_slot) * st_s0 + static_cast<int64_t>(hg * 3) * st_s1
    );
    if (tid == 384) {
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(stash_h0);
        int nr = 0;
        if (hdr[0] == LZS1_MAGIC && hdr[2] == static_cast<uint32_t>(base_slot) && na > 1 && hdr[1] > 0) {
            nr = na - 1;
            if (nr > static_cast<int>(hdr[1])) nr = static_cast<int>(hdr[1]);
            if (nr > MAX_STASH) nr = MAX_STASH;
        }
        sm_n_rep = nr;
    }
    lds_barrier();

    // Stage 2: Load shared rep_k once, then write new k[1..sl-1] to BOTH Region 0 (+0)
    // and Region 1 (+8192) across all 3 heads before L2-norm.
    const int n_rep = sm_n_rep;
    if (n_rep > 0 && tid < n_rep * 16) {
        int j = tid >> 4, rem = tid & 15;
        u32x4 raw = *(reinterpret_cast<const u32x4*>(stash_h0 + 128 + j * 768 + 256) + rem);
        float* dst = rep_k_lds[j] + rem * 8;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            dst[w * 2 + 0] = bf16_to_f32(raw[w] & 0xFFFFu);
            dst[w * 2 + 1] = bf16_to_f32(raw[w] >> 16);
        }
    }
    __syncthreads();

    if (tid < (sl - 1) * 16) {
        int j = tid >> 4, rem = tid & 15;
        const float* src = k_lds[j + 1] + rem * 8;
        u32x4 packed;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            packed[w] = static_cast<uint32_t>(f32_to_bf16_rne(src[w * 2 + 0]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne(src[w * 2 + 1])) << 16);
        int byte_off = 128 + j * 768 + 256 + rem * 16;
        #pragma unroll
        for (int sub = 0; sub < 3; ++sub) {
            uint8_t* st_s = stash_h0 + static_cast<int64_t>(sub) * st_s1 * 2;
            store_u4_nt(reinterpret_cast<u32x4*>(st_s + byte_off), packed);
            store_u4_nt(reinterpret_cast<u32x4*>(st_s + 8192 + byte_off), packed);
        }
    }
    lds_barrier();

    // Stage 3: L2-norm q, k, rep_k and precompute kq_lds[t] ONCE for all 3 heads.
    const int total_vecs = 2 * sl + n_rep;
    if (hw_id < total_vecs) {
        float* vec = (hw_id < sl) ? q_lds[hw_id] : ((hw_id < 2 * sl) ? k_lds[hw_id - sl] : rep_k_lds[hw_id - 2 * sl]);
        float mult = (hw_id < sl) ? scale : 1.0f;
        float4 a4 = *reinterpret_cast<const float4*>(vec + hw_lane * 8 + 0);
        float4 b4 = *reinterpret_cast<const float4*>(vec + hw_lane * 8 + 4);
        float ssq = hw16_sum_valu(a4.x*a4.x + a4.y*a4.y + a4.z*a4.z + a4.w*a4.w
                                + b4.x*b4.x + b4.y*b4.y + b4.z*b4.z + b4.w*b4.w);
        float inv = rsqrtf(ssq + 1e-6f) * mult;
        a4.x *= inv; a4.y *= inv; a4.z *= inv; a4.w *= inv;
        b4.x *= inv; b4.y *= inv; b4.z *= inv; b4.w *= inv;
        *reinterpret_cast<float4*>(vec + hw_lane * 8 + 0) = a4;
        *reinterpret_cast<float4*>(vec + hw_lane * 8 + 4) = b4;
    }
    lds_barrier();

    __shared__ float kq_lds[MAX_Q];
    if (hw_id < sl) {
        float4 qa = *reinterpret_cast<const float4*>(q_lds[hw_id] + hw_lane * 8 + 0);
        float4 qb = *reinterpret_cast<const float4*>(q_lds[hw_id] + hw_lane * 8 + 4);
        float4 ka = *reinterpret_cast<const float4*>(k_lds[hw_id] + hw_lane * 8 + 0);
        float4 kb = *reinterpret_cast<const float4*>(k_lds[hw_id] + hw_lane * 8 + 4);
        float dp = hw16_sum_valu(qa.x*ka.x + qa.y*ka.y + qa.z*ka.z + qa.w*ka.w
                               + qb.x*kb.x + qb.y*kb.y + qb.z*kb.z + qb.w*kb.w);
        if (hw_lane == 0) kq_lds[hw_id] = dp;
    }
    lds_barrier();

    // Stage 4: Iterate across the 3 V-heads (each runs all 128 V-rows in 2 passes of 64).
    const int64_t o_row_stride = static_cast<int64_t>(H) * V_DIM;
    for (int sub = 0; sub < 3; ++sub) {
        const int h = hg * 3 + sub;
        uint8_t* st_h = stash_h0 + static_cast<int64_t>(sub) * st_s1 * 2;

        // Overlap V[0..127] Conv1D + conv_state write (tid 0..127) with old stash
        // rep_v loads (tid 128..255) and rep_ab loads (tid 256..256+n_rep) in parallel.
        if (tid < V_DIM) {
            int ch = 4096 + h * V_DIM + tid;
            uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
            uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
            uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
            cs_base[0 * cs_s2 + ch] = h1_u; cs_base[1 * cs_s2 + ch] = h2_u;
            uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
            float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
            float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
            float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
            float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
            for (int t = 0; t < sl; ++t) {
                uint16_t x_u = x[(t0 + t) * x_stride + ch];
                cs_base[(2 + t) * cs_s2 + ch] = x_u;
                float s3 = bf16_to_f32(x_u);
                v_lds[t][tid] = f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias));
                s0 = s1; s1 = s2; s2 = s3;
            }
        } else if (n_rep > 0 && tid >= 128 && tid < 128 + n_rep * 16) {
            int idx = tid - 128;
            int j = idx >> 4, vr = idx & 15; // vr 0..7 -> Region 0[+512], vr 8..15 -> Region 1[+640]
            int reg_off = (vr < 8) ? 0 : 8192;
            int v_off = 512 + vr * 16;
            *reinterpret_cast<u32x4*>(rep_v_lds[j] + vr * 8) =
                *reinterpret_cast<const u32x4*>(st_h + reg_off + 128 + j * 768 + v_off);
        } else if (n_rep > 0 && tid >= 256 && tid < 256 + n_rep) {
            int j = tid - 256;
            const float* ab_st = reinterpret_cast<const float*>(st_h + 64);
            g_rep[j] = __expf(-__expf(A_log[h]) * softplus_f32(ab_st[j * 2 + 0] + dt_bias[h], sp_thresh));
            b_rep[j] = sigmoid_f32(ab_st[j * 2 + 1]);
        }
        __syncthreads();

        // Write BOTH Region 0 (+0) and Region 1 (+8192) headers, ab, and split V[0..63 / 64..127].
        if (tid < 2) {
            uint32_t* hdr = reinterpret_cast<uint32_t*>(st_h + tid * 8192);
            hdr[0] = LZS1_MAGIC; hdr[1] = static_cast<uint32_t>(sl - 1);
            hdr[2] = static_cast<uint32_t>(base_slot); hdr[3] = 2u;
        }
        if (tid < sl - 1) {
            float av = a_raw_cur[sub][tid + 1], bv = b_raw_cur[sub][tid + 1];
            reinterpret_cast<float*>(st_h + 64)[tid * 2 + 0] = av;
            reinterpret_cast<float*>(st_h + 64)[tid * 2 + 1] = bv;
            reinterpret_cast<float*>(st_h + 8192 + 64)[tid * 2 + 0] = av;
            reinterpret_cast<float*>(st_h + 8192 + 64)[tid * 2 + 1] = bv;
        }
        if (tid < (sl - 1) * 16) {
            int j = tid >> 4, vr = tid & 15;
            int reg_off = (vr < 8) ? 0 : 8192;
            int v_off = 512 + vr * 16;
            store_u4_nt(reinterpret_cast<u32x4*>(st_h + reg_off + 128 + j * 768 + v_off),
                        *reinterpret_cast<const u32x4*>(v_lds[j + 1] + vr * 8));
        }

        // Prefetch first 2 state rows and run 2-row Half-Wave16 recurrence over all 128 V-rows.
        uint16_t* s_head = ssm_state + static_cast<int64_t>(base_slot) * st_s0 + static_cast<int64_t>(h) * st_s1;
        uint16_t* o_base = o_ptr + (static_cast<int64_t>(t0) * H + h) * V_DIM;
        u32x4 r0 = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (hw_id * 2) * K_DIM + hw_lane * 8));
        u32x4 r1 = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (hw_id * 2 + 1) * K_DIM + hw_lane * 8));
        run_recurrence_2row<32, V_DIM, false>(
            s_head, o_base, o_row_stride, 0, hw_id, hw_lane, sl, n_rep,
            q_lds, k_lds, rep_k_lds, kq_lds, &v_lds[0][0], &rep_v_lds[0][0],
            g_cur[sub], b_cur[sub], g_rep, b_rep, r0, r1
        );
        if (sub < 2) lds_barrier();
    }
}

// ============================================================================
// KERNEL 4: h_vt1_16w_fused (48*B blocks, 16w = 512 thr, < 10 KB FP16 LDS)
// ============================================================================
// Primary captured-decode-graph kernel for all 48 GDN layers.
// Fuses the ENTIRE chain into 1 launch with ZERO BF16 core_attn_out HBM traffic:
//   Conv1D + SiLU + LZS1 replay/stash + early 4-row state prefetch +
//   in-place BF16->FP16 L2-norm + single-pass 4-row fdot2 recurrence (overwriting
//   v_lds in-place) + Head-128 RMSNorm * SiLU(z) -> FP8 + [48, 64] g128 scales.
// Each block owns 1 head x all 128 V-rows; 3 blocks share each `hg` (prev == 2).
// ============================================================================
__launch_bounds__(512, 2)
__global__ void gdn_verify_h_vt1_16w_fused_kernel(
    const uint16_t* __restrict__ x, int64_t x_stride,
    const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ conv_bias,
    uint16_t* __restrict__ conv_state, int64_t cs_s0, int64_t cs_s2, int state_len_max,
    const int32_t* __restrict__ cache_idx, int64_t cidx_stride,
    const int32_t* __restrict__ num_accepted, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ a_ptr, const uint16_t* __restrict__ b_ptr, int64_t ab_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint16_t* __restrict__ ssm_state, int64_t st_s0, int64_t st_s1,
    const uint16_t* __restrict__ norm_w, float norm_eps,
    uint8_t* __restrict__ q_out, float* __restrict__ qs_h,
    const int32_t* __restrict__ sidx, int64_t sidx_stride,
    int32_t* __restrict__ arrive,
    int num_seqs, int H, int Hg, float scale, float sp_thresh
) {
    const int h = blockIdx.x, seq = blockIdx.y;
    const int32_t base_slot = sidx[seq * sidx_stride];
    const int32_t stash_slot = sidx[seq * sidx_stride + 1];
    if (base_slot <= 0 || stash_slot <= 0) return;
    const int32_t t0 = cu[seq], t1 = cu[seq + 1];
    const int sl = t1 - t0;
    if (sl <= 0 || sl > MAX_Q) return;
    const int32_t cslot = cache_idx[seq * cidx_stride];
    if (cslot <= 0) return;

    const int32_t na = num_accepted ? num_accepted[seq] : 1;
    const int hg = h / 3;
    const int tid = threadIdx.x, hw_id = tid >> 4, hw_lane = tid & 15;

    // Total LDS = 9,984 B (< 10 KB -> full CU occupancy!).
    // q_lds/k_lds/rep_k_lds hold BF16 after Conv1D (allowing direct u32x4 stash stores),
    // then get normalized and overwritten IN-PLACE with _Float16 for fdot2 recurrence.
    __shared__ uint16_t q_lds[MAX_Q][K_DIM];
    __shared__ uint16_t k_lds[MAX_Q][K_DIM];
    __shared__ uint16_t rep_k_lds[MAX_STASH][K_DIM];
    __shared__ uint16_t v_lds[MAX_Q][V_DIM];
    __shared__ uint16_t rep_v_lds[MAX_STASH][V_DIM];
    __shared__ float g_cur[MAX_Q], b_cur[MAX_Q], a_raw_cur[MAX_Q], b_raw_cur[MAX_Q];
    __shared__ float g_rep[MAX_STASH], b_rep[MAX_STASH];
    __shared__ float kq_lds[MAX_Q];
    __shared__ int sm_is_last, sm_n_rep;

    const float neg_exp_A = -__expf(A_log[h]), dtb = dt_bias[h];
    uint16_t* cs_base = conv_state + static_cast<int64_t>(cslot) * cs_s0;
    const int idx_h0 = na - 1, idx_h1 = na, idx_h2 = na + 1;
    const int q_ch_off = hg * K_DIM, k_ch_off = 2048 + hg * K_DIM, v_ch_off = 4096 + h * V_DIM;
    uint16_t qk_h1_save = 0, qk_h2_save = 0;

    // Stage 1: Parallel Conv1D + SiLU across Q (0..127), K (128..255), V (256..383),
    // and gating (a, b) -> (g_cur, b_cur) (384..384+sl-1).
    if (tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127, ch = (is_k ? k_ch_off : q_ch_off) + c;
        uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
        uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
        uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
        qk_h1_save = h1_u; qk_h2_save = h2_u;
        uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
        float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
        float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
        float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
        for (int t = 0; t < sl; ++t) {
            float s3 = bf16_to_f32(x[(t0 + t) * x_stride + ch]);
            uint16_t y_b = f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias));
            if (is_k) k_lds[t][c] = y_b; else q_lds[t][c] = y_b;
            s0 = s1; s1 = s2; s2 = s3;
        }
    } else if (tid < 384) {
        int vi = tid - 256, ch = v_ch_off + vi;
        uint16_t h0_u = (idx_h0 >= 0 && idx_h0 < state_len_max) ? cs_base[idx_h0 * cs_s2 + ch] : 0;
        uint16_t h1_u = (idx_h1 >= 0 && idx_h1 < state_len_max) ? cs_base[idx_h1 * cs_s2 + ch] : 0;
        uint16_t h2_u = (idx_h2 >= 0 && idx_h2 < state_len_max) ? cs_base[idx_h2 * cs_s2 + ch] : 0;
        uint2 w_raw = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
        float w0 = bf16_to_f32(w_raw.x & 0xFFFFu), w1 = bf16_to_f32(w_raw.x >> 16);
        float w2 = bf16_to_f32(w_raw.y & 0xFFFFu), w3 = bf16_to_f32(w_raw.y >> 16);
        float bias = conv_bias ? bf16_to_f32(conv_bias[ch]) : 0.0f;
        cs_base[0 * cs_s2 + ch] = h1_u; cs_base[1 * cs_s2 + ch] = h2_u;
        float s0 = bf16_to_f32(h0_u), s1 = bf16_to_f32(h1_u), s2 = bf16_to_f32(h2_u);
        for (int t = 0; t < sl; ++t) {
            uint16_t x_u = x[(t0 + t) * x_stride + ch];
            cs_base[(2 + t) * cs_s2 + ch] = x_u;
            float s3 = bf16_to_f32(x_u);
            v_lds[t][vi] = f32_to_bf16_rne(silu_f32(s0*w0 + s1*w1 + s2*w2 + s3*w3 + bias));
            s0 = s1; s1 = s2; s2 = s3;
        }
    } else if (tid < 384 + sl) {
        int t = tid - 384;
        float av = bf16_to_f32(a_ptr[(t0 + t) * ab_stride + h]);
        float bv = bf16_to_f32(b_ptr[(t0 + t) * ab_stride + h]);
        a_raw_cur[t] = av; b_raw_cur[t] = bv;
        g_cur[t] = __expf(neg_exp_A * softplus_f32(av + dtb, sp_thresh));
        b_cur[t] = sigmoid_f32(bv);
    }
    __syncthreads();

    uint8_t* st_h = reinterpret_cast<uint8_t*>(
        ssm_state + static_cast<int64_t>(stash_slot) * st_s0 + static_cast<int64_t>(h) * st_s1
    );

    // Stage 2: 3-block Q/K conv_state arrival counter (prev == 2 is last) + LZS1 header parse.
    if (tid == 0) {
        int prev = __hip_atomic_fetch_add(&arrive[seq * Hg + hg], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        sm_is_last = (prev == 2) ? 1 : 0;
        if (prev == 2) __hip_atomic_store(&arrive[seq * Hg + hg], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (tid == 1) {
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(st_h);
        int nr = 0;
        if (hdr[0] == LZS1_MAGIC && hdr[2] == static_cast<uint32_t>(base_slot) && na > 1 && hdr[1] > 0) {
            nr = na - 1;
            if (nr > static_cast<int>(hdr[1])) nr = static_cast<int>(hdr[1]);
            if (nr > MAX_STASH) nr = MAX_STASH;
        }
        sm_n_rep = nr;
    }
    lds_barrier();

    if (sm_is_last && tid < 256) {
        const bool is_k = (tid >= 128);
        const int c = tid & 127, ch = (is_k ? k_ch_off : q_ch_off) + c;
        cs_base[0 * cs_s2 + ch] = qk_h1_save;
        cs_base[1 * cs_s2 + ch] = qk_h2_save;
        for (int t = 0; t < sl; ++t) cs_base[(2 + t) * cs_s2 + ch] = x[(t0 + t) * x_stride + ch];
    }

    // Stage 3: Read previous step's stashed rep_k, rep_v (both regions), and rep_ab in parallel.
    const int n_rep = sm_n_rep;
    if (n_rep > 0) {
        if (tid < n_rep * 16) {
            int j = tid >> 4, rem = tid & 15;
            *reinterpret_cast<u32x4*>(rep_k_lds[j] + rem * 8) =
                *(reinterpret_cast<const u32x4*>(st_h + 128 + j * 768 + 256) + rem);
        } else if (tid >= 128 && tid < 128 + n_rep * 16) {
            int idx = tid - 128;
            int j = idx >> 4, vr = idx & 15;
            int reg_off = (vr < 8) ? 0 : 8192;
            int v_off = 512 + vr * 16;
            *reinterpret_cast<u32x4*>(rep_v_lds[j] + vr * 8) =
                *reinterpret_cast<const u32x4*>(st_h + reg_off + 128 + j * 768 + v_off);
        } else if (tid >= 256 && tid < 256 + n_rep) {
            int j = tid - 256;
            const float* ab_st = reinterpret_cast<const float*>(st_h + 64);
            g_rep[j] = __expf(neg_exp_A * softplus_f32(ab_st[j * 2 + 0] + dtb, sp_thresh));
            b_rep[j] = sigmoid_f32(ab_st[j * 2 + 1]);
        }
    }
    __syncthreads();

    // Stage 4: Early NT prefetch of ALL 4 SSM state rows per half-wave BEFORE stash writes,
    // L2-norm, and kq dot! Because subsequent barriers use LDS-only lds_barrier() (s_wait_dscnt 0),
    // these 4 cold HBM loads travel in parallel with all LDS/VALU setup below.
    uint16_t* s_head = ssm_state + static_cast<int64_t>(base_slot) * st_s0 + static_cast<int64_t>(h) * st_s1;
    u32x4 raw0_pre = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (hw_id * 4 + 0) * K_DIM + hw_lane * 8));
    u32x4 raw1_pre = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (hw_id * 4 + 1) * K_DIM + hw_lane * 8));
    u32x4 raw2_pre = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (hw_id * 4 + 2) * K_DIM + hw_lane * 8));
    u32x4 raw3_pre = load_u4_nt(reinterpret_cast<u32x4*>(s_head + (hw_id * 4 + 3) * K_DIM + hw_lane * 8));

    // Stage 5: Write NEW LZS1 stash (Region 0 + Region 1) directly from BF16 k_lds/v_lds
    // using 16-byte u32x4 copies (zero float->bf16 packing needed!).
    if (tid < 2) {
        uint32_t* hdr = reinterpret_cast<uint32_t*>(st_h + tid * 8192);
        hdr[0] = LZS1_MAGIC; hdr[1] = static_cast<uint32_t>(sl - 1);
        hdr[2] = static_cast<uint32_t>(base_slot); hdr[3] = 2u;
    }
    if (tid < sl - 1) {
        float av = a_raw_cur[tid + 1], bv = b_raw_cur[tid + 1];
        reinterpret_cast<float*>(st_h + 64)[tid * 2 + 0] = av;
        reinterpret_cast<float*>(st_h + 64)[tid * 2 + 1] = bv;
        reinterpret_cast<float*>(st_h + 8192 + 64)[tid * 2 + 0] = av;
        reinterpret_cast<float*>(st_h + 8192 + 64)[tid * 2 + 1] = bv;
    }
    if (tid < (sl - 1) * 16) {
        int j = tid >> 4, rem = tid & 15;
        u32x4 packed = *reinterpret_cast<const u32x4*>(k_lds[j + 1] + rem * 8);
        int byte_off = 128 + j * 768 + 256 + rem * 16;
        store_u4_nt(reinterpret_cast<u32x4*>(st_h + byte_off), packed);
        store_u4_nt(reinterpret_cast<u32x4*>(st_h + 8192 + byte_off), packed);
    } else if (tid >= 128 && tid < 128 + (sl - 1) * 16) {
        int idx = tid - 128;
        int j = idx >> 4, vr = idx & 15;
        int reg_off = (vr < 8) ? 0 : 8192;
        int v_off = 512 + vr * 16;
        store_u4_nt(reinterpret_cast<u32x4*>(st_h + reg_off + 128 + j * 768 + v_off),
                    *reinterpret_cast<const u32x4*>(v_lds[j + 1] + vr * 8));
    }
    lds_barrier();

    // Stage 6: In-place L2-norm converting BF16 -> _Float16 across q_lds, k_lds, rep_k_lds
    // so run_recurrence_4row_1pass_f16lds feeds fdot2 directly with zero in-loop conversions.
    const int total_vecs = 2 * sl + n_rep;
    if (hw_id < total_vecs) {
        uint16_t* vec = (hw_id < sl) ? q_lds[hw_id] : ((hw_id < 2 * sl) ? k_lds[hw_id - sl] : rep_k_lds[hw_id - 2 * sl]);
        float mult = (hw_id < sl) ? scale : 1.0f;
        u32x4 raw = *reinterpret_cast<const u32x4*>(vec + hw_lane * 8);
        float vf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vf[2 * i + 0] = bf16_to_f32(raw[i] & 0xFFFFu);
            vf[2 * i + 1] = bf16_to_f32(raw[i] >> 16);
        }
        float ssq = hw16_sum_valu(vf[0]*vf[0] + vf[1]*vf[1] + vf[2]*vf[2] + vf[3]*vf[3]
                                + vf[4]*vf[4] + vf[5]*vf[5] + vf[6]*vf[6] + vf[7]*vf[7]);
        float inv = rsqrtf(ssq + 1e-6f) * mult;
        typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
        f16x2 h16[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h16[i] = {(_Float16)(vf[2 * i + 0] * inv), (_Float16)(vf[2 * i + 1] * inv)};
        }
        u32x4 out_h;
        __builtin_memcpy(&out_h, h16, 16);
        *reinterpret_cast<u32x4*>(vec + hw_lane * 8) = out_h;
    }
    lds_barrier();

    // Stage 7: Precompute kq_lds[t] = dot(q_t, k_t) using packed FP16 fdot2.
    if (hw_id < sl) {
        typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
        u32x4 qr = *reinterpret_cast<const u32x4*>(q_lds[hw_id] + hw_lane * 8);
        u32x4 kr = *reinterpret_cast<const u32x4*>(k_lds[hw_id] + hw_lane * 8);
        f16x2 qv[4], kv[4];
        __builtin_memcpy(qv, &qr, 16);
        __builtin_memcpy(kv, &kr, 16);
        float dp = 0.0f;
        dp = __builtin_amdgcn_fdot2(qv[0], kv[0], dp, false);
        dp = __builtin_amdgcn_fdot2(qv[1], kv[1], dp, false);
        dp = __builtin_amdgcn_fdot2(qv[2], kv[2], dp, false);
        dp = __builtin_amdgcn_fdot2(qv[3], kv[3], dp, false);
        dp = hw16_sum_valu(dp);
        if (hw_lane == 0) kq_lds[hw_id] = dp;
    }
    lds_barrier();

    // Stage 8: Single-pass 4-row packed-FP16 recurrence (overwrites v_lds with BF16 o).
    run_recurrence_4row_1pass_f16lds(
        s_head, hw_id, hw_lane, sl, n_rep,
        q_lds, k_lds, rep_k_lds, kq_lds, &v_lds[0][0], &rep_v_lds[0][0],
        g_cur, b_cur, g_rep, b_rep, raw0_pre, raw1_pre, raw2_pre, raw3_pre
    );
    lds_barrier();

    // Stage 9: Fused Head-128 RMSNorm * SiLU(z) -> FP8 + [48, 64] scales straight to HBM.
    fused_gdn_norm_quant_head(
        v_lds, x, x_stride, norm_w, norm_eps, q_out, qs_h, t0, sl, h, hw_id, hw_lane
    );
}

// Host dispatcher for captured decode graphs: always launches the fused FP8 quant
// kernel (h_vt1_16w_fused) across dim3(48, num_seqs, 1) x 512 threads.
extern "C" int rdna4_gdn_verify_single_fused_quant(
    const void* x, int64_t x_stride,
    const void* conv_w, const void* conv_bias,
    void* conv_state, int64_t cs_s0, int64_t cs_s2, int state_len_max,
    const void* cache_idx, int64_t cidx_stride,
    const void* num_accepted, const void* cu,
    const void* a_ptr, const void* b_ptr, int64_t ab_stride,
    const void* A_log, const void* dt_bias,
    void* ssm_state, int64_t st_s0, int64_t st_s1,
    const void* norm_w, float norm_eps,
    void* q_out, void* qs_h,
    const void* sidx, int64_t sidx_stride,
    void* arrive,
    int num_seqs, int H, int Hg,
    float scale, float sp_thresh,
    int variant, // unused (always dispatches h_vt1_16w_fused with FP16 LDS)
    void* stream_ptr
) {
    (void)variant;
    if (num_seqs <= 0 || H != 48 || Hg != 16) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        gdn_verify_h_vt1_16w_fused_kernel, dim3(H, num_seqs, 1), dim3(512), 0, stream,
        reinterpret_cast<const uint16_t*>(x), x_stride,
        reinterpret_cast<const uint16_t*>(conv_w), reinterpret_cast<const uint16_t*>(conv_bias),
        reinterpret_cast<uint16_t*>(conv_state), cs_s0, cs_s2, state_len_max,
        reinterpret_cast<const int32_t*>(cache_idx), cidx_stride,
        reinterpret_cast<const int32_t*>(num_accepted), reinterpret_cast<const int32_t*>(cu),
        reinterpret_cast<const uint16_t*>(a_ptr), reinterpret_cast<const uint16_t*>(b_ptr), ab_stride,
        reinterpret_cast<const float*>(A_log), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<uint16_t*>(ssm_state), st_s0, st_s1,
        reinterpret_cast<const uint16_t*>(norm_w), norm_eps,
        reinterpret_cast<uint8_t*>(q_out), reinterpret_cast<float*>(qs_h),
        reinterpret_cast<const int32_t*>(sidx), sidx_stride,
        reinterpret_cast<int32_t*>(arrive),
        num_seqs, H, Hg, scale, sp_thresh
    );
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for eager decode and mixed prefill+spec batches (BF16 o_ptr output).
// Auto-selects the kernel geometry by batch size to balance CU saturation vs Q/K reuse:
//   - B == 1:    variant 0 (h_vt2_16w, 96 blocks -> fills all 64 CUs)
//   - B == 2..5: variant 2 (hg3_vt2_16w, 64..160 blocks -> 3x Q/K amortization)
//   - B >= 6:    variant 3 (hg3_vt1_16w, >= 96 blocks -> 3x Q/K reuse + 0 arrive atomics)
extern "C" int rdna4_gdn_verify_single(
    const void* x, int64_t x_stride,
    const void* conv_w, const void* conv_bias,
    void* conv_state, int64_t cs_s0, int64_t cs_s2, int state_len_max,
    const void* cache_idx, int64_t cidx_stride,
    const void* num_accepted, const void* cu,
    const void* a_ptr, const void* b_ptr, int64_t ab_stride,
    const void* A_log, const void* dt_bias,
    void* ssm_state, int64_t st_s0, int64_t st_s1,
    void* o_ptr,
    const void* sidx, int64_t sidx_stride,
    void* arrive,
    int num_seqs, int H, int Hg,
    float scale, float sp_thresh,
    int variant, // -1: auto, 0: h_vt2_16w, 1: hg3_vt2_8w, 2: hg3_vt2_16w, 3: hg3_vt1_16w (0 atomics!)
    void* stream_ptr
) {
    if (num_seqs <= 0 || H != 48 || Hg != 16) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (variant < 0) {
        variant = (num_seqs == 1) ? 0 : ((num_seqs >= 6) ? 3 : 2);
    }

#define ARGS_ARR \
    reinterpret_cast<const uint16_t*>(x), x_stride, \
    reinterpret_cast<const uint16_t*>(conv_w), reinterpret_cast<const uint16_t*>(conv_bias), \
    reinterpret_cast<uint16_t*>(conv_state), cs_s0, cs_s2, state_len_max, \
    reinterpret_cast<const int32_t*>(cache_idx), cidx_stride, \
    reinterpret_cast<const int32_t*>(num_accepted), reinterpret_cast<const int32_t*>(cu), \
    reinterpret_cast<const uint16_t*>(a_ptr), reinterpret_cast<const uint16_t*>(b_ptr), ab_stride, \
    reinterpret_cast<const float*>(A_log), reinterpret_cast<const float*>(dt_bias), \
    reinterpret_cast<uint16_t*>(ssm_state), st_s0, st_s1, \
    reinterpret_cast<uint16_t*>(o_ptr), \
    reinterpret_cast<const int32_t*>(sidx), sidx_stride, \
    reinterpret_cast<int32_t*>(arrive), \
    num_seqs, H, Hg, scale, sp_thresh

    switch (variant) {
        case 0:
            hipLaunchKernelGGL(gdn_verify_h_vt2_16w_kernel, dim3(H, num_seqs, 2), dim3(512), 0, stream, ARGS_ARR);
            break;
        case 2:
            hipLaunchKernelGGL((gdn_verify_hg3_vt2_kernel<16>), dim3(Hg, num_seqs, 2), dim3(512), 0, stream, ARGS_ARR);
            break;
        case 3:
            hipLaunchKernelGGL(
                gdn_verify_hg3_vt1_16w_kernel, dim3(Hg, num_seqs, 1), dim3(512), 0, stream,
                reinterpret_cast<const uint16_t*>(x), x_stride,
                reinterpret_cast<const uint16_t*>(conv_w), reinterpret_cast<const uint16_t*>(conv_bias),
                reinterpret_cast<uint16_t*>(conv_state), cs_s0, cs_s2, state_len_max,
                reinterpret_cast<const int32_t*>(cache_idx), cidx_stride,
                reinterpret_cast<const int32_t*>(num_accepted), reinterpret_cast<const int32_t*>(cu),
                reinterpret_cast<const uint16_t*>(a_ptr), reinterpret_cast<const uint16_t*>(b_ptr), ab_stride,
                reinterpret_cast<const float*>(A_log), reinterpret_cast<const float*>(dt_bias),
                reinterpret_cast<uint16_t*>(ssm_state), st_s0, st_s1,
                reinterpret_cast<uint16_t*>(o_ptr),
                reinterpret_cast<const int32_t*>(sidx), sidx_stride,
                num_seqs, H, Hg, scale, sp_thresh
            );
            break;
        default:
            hipLaunchKernelGGL(gdn_verify_h_vt2_16w_kernel, dim3(H, num_seqs, 2), dim3(512), 0, stream, ARGS_ARR);
            break;
    }
#undef ARGS_ARR
    return static_cast<int>(hipGetLastError());
}
