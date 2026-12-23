// =============================================================================
// c6_prefill_fast.hip - RDNA4 Prefill & Shared Target/Drafter Fast Kernels
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Prefill kernels (M = 65..4096) and shared target/drafter elementwise stages
// across Qwen3.8-27B (48 GDN layers, 16 full-attention layers, 64 MLP layers),
// DFlash2 (auxiliary hidden-state concat, hidden_norm, FP8 GEMMs), and vLLM KV
// block allocation. During prefill, Paiton's W3A4/W3A8 GEMMs already run near
// 92-95% of peak WMMA throughput, so the remaining bottleneck lives in the
// surrounding ops: slow scalar side-row projections (267 us/layer), multi-pass
// or LDS-heavy SiLU/GDN/gate quantizers, PyTorch fancy indexing with host
// .item() syncs for GDN state I/O, unfused QK-Norm + M-RoPE + KV4 cache write,
// L2-evicting KV block zeroing, and 209 MB BF16 torch.cat copies in DFlash2.
//
// Exports 18 zero-spill kernels grouped by stage:
//   1. W3A4 GDN side projection (rdna4_w3a4_side_fast):
//      BF16-WMMA in-workgroup Split-K (M<=1024, 0 DRAM partials) and LDS-tiled
//      (M>1024) reading Paiton's INT4 Xa/Xs directly (267 -> 51.7 us = 5.2x).
//   2. Register-only prefill quantizers (0 LDS, selective NT for M >= 2048):
//      rdna4_silu_mul_quant_lds (544 threads = exact divisor of 2176 uint4s,
//      657 GB/s on H=17408), rdna4_gdn_norm_quant_lds (489 GB/s + alignment
//      fallback), and rdna4_gate_quant_6144 (16 full-attention output gates).
//   3. DFlash2 prefill FP8 GEMM and fused input helpers:
//      rdna4_nf4_dequant_fp8_rowwise, rdna4_bf16_to_fp8_rowwise, and
//      rdna4_scale_bf16_row_col (rocBLAS _scaled_mm path at M > 1024);
//      rdna4_cat5_bf16_to_fp8_rowwise / _g128 reading all 5 auxiliary hidden
//      states straight into FP8 (removing the 209 MB BF16 torch.cat copy); and
//      rdna4_rms_bf16_to_fp8_5120 fusing hidden_norm + FP8 quant (5.6x).
//   4. Zero-sync GDN prefill state I/O and causal Conv1D prep:
//      rdna4_gdn_state_load_fp32, rdna4_gdn_state_store_fp16,
//      rdna4_gdn_conv_copy, and rdna4_gdn_conv_seed_from_x replace PyTorch
//      indexing + host syncs (86.9 -> 13.4 us), paired with 0-LDS register
//      sliding-window rdna4_gdn_conv_prep (Conv1D + SiLU + QK L2-norm + gating
//      in a single HBM read of x).
//   5. Full-attention QK-Norm + 3D M-RoPE + KV4 cache write and NT zeroing:
//      rdna4_qk_norm_rope_kv4_write fuses Q/K GemmaRMSNorm, interleaved 3D
//      M-RoPE, 2x FWHT-128 on K, and KV4t page packing into one launch on
//      eager prefill and FULL decode graphs (skipping paiton_kv4_cache_write);
//      rdna4_w3f_qk_norm_rope serves PIECEWISE/profile fallbacks; and
//      rdna4_zero_kv_blocks_nt (9 VGPRs, 16B NT stores, 523 GB/s) zeroes newly
//      allocated KV blocks without evicting L2/MALL.
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

// Vector types matching RDNA4 Wave32 BF16 WMMA 16x16x16 fragments (8 BF16 inputs, 8 FP32 outputs).
typedef __bf16 bf16_t;
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));

// Workgroup synchronization barrier for LDS producers/consumers.
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// Fast BF16 <-> FP32 conversion helpers (round-to-nearest-even for FP32 -> BF16).
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// VALU cross-half-wave lane swap (lane ^ 16) via v_permlanex16_b32 (0 ds_bpermute).
// Used to exchange 4-bit activation words between lanes 0..15 and 16..31 when
// converting Paiton's INT4 Xa layout into RDNA4 BF16 WMMA 16x16x16 fragments.
__device__ __forceinline__ uint32_t xor16_u32(uint32_t v) {
    int iv = static_cast<int>(v);
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false)
    );
}

// Pack 4 FP32 values into 4 FP8 E4M3FN bytes inside one uint32 via RDNA4 cvt_pk_fp8_f32.
__device__ __forceinline__ uint32_t cvt4_fp8(float a, float b, float c, float d) {
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}

// Non-temporal 16-byte global load and 8-byte global store hints (RDNA4 L2/MALL bypass).
// Used on large prefill chunks (M >= 2048) to prevent single-use streaming buffers
// (such as gate/z tensors or huge MLP outputs) from evicting hot weights/activations.
__device__ __forceinline__ uint4 c6_nt_load_u4(const void* p) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return {v[0], v[1], v[2], v[3]};
}

__device__ __forceinline__ void c6_nt_store_u2(void* p, uint2 v) {
    typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
    u32x2 t = {v.x, v.y};
    __builtin_nontemporal_store(t, reinterpret_cast<u32x2*>(p));
}

// Pure-VALU Half-Wave16 sum reduction (lanes 0..15 and 16..31 independent, 0 ds_bpermute):
// DPP quad_perm 0xB1 (xor 1), 0x4E (xor 2) + permlane16 (xor 4, xor 8).
__device__ __forceinline__ float c6_hw16_sum_valu(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    int iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
    iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
    return v;
}

// Pure-VALU Wave32 max and sum reductions (DPP xor 1,2 + permlane16 xor 4,8 + permlanex16 xor 16).
__device__ __forceinline__ float c6_wave32_max_valu(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    int iv = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false)));
    iv = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false)));
    iv = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false)));
    return v;
}

__device__ __forceinline__ float c6_wave32_sum_valu(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    int iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
    iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
    iv = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false));
    return v;
}

// ============================================================================
// 1. W3A4 GDN Side Rows (Ns=96 [a, b], K=5120, group=128) - BF16 WMMA
// ============================================================================
// Computes the 96 unquantized BF16 side-projection rows (48 `a` + 48 `b` gating
// channels per GDN layer) directly from Paiton's already-packed INT4 activations
// Xa ([Mp/16, 40, 32, 8] uint32) and per-group scales Xs ([40, Mp] f32), avoiding
// a separate BF16 activation copy or slow scalar side-row GEMM (267 -> 51.7 us).

// Unpack 8 signed INT4 nibbles ([-7, +7]) from Paiton's interleaved uint32 Xa word
// into 8 BF16 values packed in a uint4 (suitable for RDNA4 BF16 WMMA A-fragment).
// Because small integers [-7, +7] are exact in BF16, shifting the FP32 bits >> 16
// requires no rounding.
__device__ __forceinline__ uint4 i4x8_to_bf16x8_u4(uint32_t w) {
    auto to_b16 = [](int v) -> uint32_t {
        float f = static_cast<float>(v);
        return __float_as_uint(f) >> 16;
    };
    // Exact Paiton Xa nibble order: low nibbles = k+0..3, high nibbles = k+4..7.
    // Arithmetic right shift by 28 sign-extends each 4-bit two's-complement nibble.
    int v0 = static_cast<int>(w << 28) >> 28;
    int v1 = static_cast<int>(w << 20) >> 28;
    int v2 = static_cast<int>(w << 12) >> 28;
    int v3 = static_cast<int>(w <<  4) >> 28;
    int v4 = static_cast<int>(w << 24) >> 28;
    int v5 = static_cast<int>(w << 16) >> 28;
    int v6 = static_cast<int>(w <<  8) >> 28;
    int v7 = static_cast<int>(w      ) >> 28;
    return {
        to_b16(v0) | (to_b16(v1) << 16),
        to_b16(v2) | (to_b16(v3) << 16),
        to_b16(v4) | (to_b16(v5) << 16),
        to_b16(v6) | (to_b16(v7) << 16),
    };
}

// Large-M (M > 1024) LDS-tiled W3A4 side-row GEMM.
// Grid: (ceil(m_tiles / WM),), Block: 192 threads = 6 waves (6 * 16 = 96 = Ns!).
// Each wave owns 16 output columns of Side[Ns, K], while the first WM waves
// cooperatively unpack WM M-tiles of INT4 Xa into a_lds[WM][8][32] so all 6
// waves reuse the unpacked BF16 A-fragments without redundant Xa reads.
template <int WM, int OCC>
__global__ __launch_bounds__(192, OCC)
void w3a4_side_lds_kernel(
    const uint16_t* __restrict__ Side,
    const uint4* __restrict__ Xa,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ Out,
    int64_t ldc,
    int M, int Mp, int Ns, int K
) {
    __shared__ uint4 a_lds[WM][8][32];

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int mt0 = blockIdx.x * WM;
    int m_tiles_total = Mp >> 4;
    if (mt0 >= m_tiles_total) return;

    int n_grp = K >> 7; // 5120 / 128 = 40 K-groups
    int ncol = wid * 16 + l16;
    int nsafe = (ncol < Ns) ? ncol : 0;
    // Each lane reads 8 BF16 (1 uint4) from row `nsafe`; half=0 reads k+0..7, half=1 reads k+8..15.
    const uint4* side_row = reinterpret_cast<const uint4*>(Side + (int64_t)nsafe * K) + half;

    f32x8 acc[WM];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) acc[mi] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    // Clamp trailing M-tile indices to avoid out-of-bounds Xa/Xs reads on partial last block.
    int mt_clamped[WM];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) mt_clamped[mi] = min(mt0 + mi, m_tiles_total - 1);

    #pragma nounroll
    for (int kg = 0; kg < n_grp; ++kg) {
        // Cooperatively unpack WM tiles of INT4 Xa into BF16 WMMA A-fragments in LDS.
        // Paiton stores K=0..63 in lanes 0..15 and K=64..127 in lanes 16..31 (4 pairs of 8 elems);
        // BF16 WMMA 16x16x16 expects k0..7 in half 0 and k8..15 in half 1 for each k-step kk,
        // so xor16_u32 swaps odd words across half-waves to align kk0 (0..3) and kk0+4 (4..7).
        if (wid < WM) {
            int mt = mt_clamped[wid];
            const uint4* ap = Xa + ((int64_t)mt * n_grp + kg) * 64 + lane * 2;
            uint4 alo = ap[0], ahi = ap[1];
            auto unpack_store = [&](uint32_t w_lo, uint32_t w_hi, int kk0) {
                uint32_t xt = xor16_u32(half ? w_lo : w_hi);
                a_lds[wid][kk0][lane]     = i4x8_to_bf16x8_u4(half ? xt : w_lo);
                a_lds[wid][kk0 + 4][lane] = i4x8_to_bf16x8_u4(half ? w_hi : xt);
            };
            unpack_store(alo.x, alo.y, 0);
            unpack_store(alo.z, alo.w, 1);
            unpack_store(ahi.x, ahi.y, 2);
            unpack_store(ahi.z, ahi.w, 3);
        }

        // In parallel with Xa unpack, all 6 waves preload their 8 BF16 Side weight fragments.
        const uint4* sp = side_row + kg * 16;
        bf16x8 b_frag[8];
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint4 bv = sp[kk * 2];
            __builtin_memcpy(&b_frag[kk], &bv, sizeof(bf16x8));
        }

        lds_barrier();

        // Execute 8x BF16 16x16x16 WMMAs (128 K-elements) per M-tile, then apply the
        // per-(K-group, token) activation scale Xs[kg, m] before folding into FP32 acc.
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            f32x8 c = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint4 av = a_lds[mi][kk][lane];
                bf16x8 a_f;
                __builtin_memcpy(&a_f, &av, sizeof(bf16x8));
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_f, b_frag[kk], c);
            }
            const float* sp_a = Xs + (int64_t)kg * Mp + mt_clamped[mi] * 16 + (half << 3);
            float4 s0 = *reinterpret_cast<const float4*>(sp_a + 0);
            float4 s1 = *reinterpret_cast<const float4*>(sp_a + 4);
            acc[mi][0] = fmaf(c[0], s0.x, acc[mi][0]);
            acc[mi][1] = fmaf(c[1], s0.y, acc[mi][1]);
            acc[mi][2] = fmaf(c[2], s0.z, acc[mi][2]);
            acc[mi][3] = fmaf(c[3], s0.w, acc[mi][3]);
            acc[mi][4] = fmaf(c[4], s1.x, acc[mi][4]);
            acc[mi][5] = fmaf(c[5], s1.y, acc[mi][5]);
            acc[mi][6] = fmaf(c[6], s1.z, acc[mi][6]);
            acc[mi][7] = fmaf(c[7], s1.w, acc[mi][7]);
        }
        if (kg + 1 < n_grp) lds_barrier();
    }

    // Store BF16 output rows into Out[r, ncol] (skipping padded rows r >= M).
    if (ncol < Ns) {
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            int m_base = (mt0 + mi) * 16 + (half << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r = m_base + e;
                if (r < M)
                    Out[(int64_t)r * ldc + ncol] = f32_to_bf16_rn(acc[mi][e]);
            }
        }
    }
}

// Small/Medium-M (M <= 1024) In-Workgroup Split-K W3A4 side-row GEMM (ZERO DRAM partials!).
// Grid: dim3(m_tiles, n_tiles), Block: NW_K * 32 threads (NW_K in {4, 8, 20}).
// Because M and Ns=96 are too small to fill 64 CUs with 2D tiling alone, all NW_K waves
// inside each workgroup split the K=40 groups evenly, unpack Xa directly in registers,
// and reduce their FP32 accumulators inside LDS (s_acc[NW_K][256]) with zero HBM partials.
template <int NW_K, int OCC>
__global__ __launch_bounds__(NW_K * 32, OCC)
void w3a4_side_inwg_sk_kernel(
    const uint16_t* __restrict__ Side,
    const uint4* __restrict__ Xa,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ Out,
    int64_t ldc,
    int M, int Mp, int Ns, int K
) {
    __shared__ float s_acc[NW_K][256];
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int mt = blockIdx.x;
    int nt = blockIdx.y;
    int m_tiles_total = Mp >> 4;
    if (mt >= m_tiles_total) return;

    // Partition K-groups evenly across the NW_K waves inside this workgroup.
    int n_grp = K >> 7;
    int kg_start = (wid * n_grp) / NW_K;
    int kg_end   = ((wid + 1) * n_grp) / NW_K;

    int col = nt * 16 + l16;
    int nsafe = (col < Ns) ? col : 0;
    const uint4* side_row = reinterpret_cast<const uint4*>(Side + (int64_t)nsafe * K) + half;

    f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Each wave loops over its assigned K-groups, unpacking Xa on-the-fly with xor16_u32.
    for (int kg = kg_start; kg < kg_end; ++kg) {
        const uint4* sp = side_row + kg * 16;
        bf16x8 b_frag[8];
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint4 bv = sp[kk * 2];
            __builtin_memcpy(&b_frag[kk], &bv, sizeof(bf16x8));
        }
        const uint4* ap = Xa + ((int64_t)mt * n_grp + kg) * 64 + lane * 2;
        uint4 alo = ap[0], ahi = ap[1];
        const float* sp_a = Xs + (int64_t)kg * Mp + mt * 16 + (half << 3);
        float4 s0 = *reinterpret_cast<const float4*>(sp_a + 0);
        float4 s1 = *reinterpret_cast<const float4*>(sp_a + 4);
        float sa[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

        f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(c[e], sa[e], acc[e]);
    }

    // Publish each wave's partial 16x16 accumulator tile into LDS for in-WG tree reduction.
    #pragma unroll
    for (int e = 0; e < 8; ++e) s_acc[wid][lane * 8 + e] = acc[e];
    lds_barrier();

    // Two-stage tree reduction (20->4->1, 8->4->1, or 4->1) before wave 0 writes BF16 Out.
    if constexpr (NW_K == 20) {
        if (wid < 4) {
            f32x8 sum = acc;
            #pragma unroll
            for (int k = 1; k < 5; ++k) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) sum[e] += s_acc[wid + k * 4][lane * 8 + e];
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) s_acc[wid][lane * 8 + e] = sum[e];
        }
        lds_barrier();
        if (wid != 0) return;
        f32x8 tot;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            tot[e] = s_acc[0][lane * 8 + e] + s_acc[1][lane * 8 + e]
                   + s_acc[2][lane * 8 + e] + s_acc[3][lane * 8 + e];
        }
        if (col < Ns) {
            int m_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r = m_base + e;
                if (r < M) Out[(int64_t)r * ldc + col] = f32_to_bf16_rn(tot[e]);
            }
        }
    } else if constexpr (NW_K == 8) {
        if (wid < 4) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) s_acc[wid][lane * 8 + e] = acc[e] + s_acc[wid + 4][lane * 8 + e];
        }
        lds_barrier();
        if (wid != 0) return;
        f32x8 tot;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            tot[e] = s_acc[0][lane * 8 + e] + s_acc[1][lane * 8 + e]
                   + s_acc[2][lane * 8 + e] + s_acc[3][lane * 8 + e];
        }
        if (col < Ns) {
            int m_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r = m_base + e;
                if (r < M) Out[(int64_t)r * ldc + col] = f32_to_bf16_rn(tot[e]);
            }
        }
    } else if constexpr (NW_K == 4) {
        if (wid != 0) return;
        f32x8 tot = acc;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] += s_acc[k][lane * 8 + e];
        }
        if (col < Ns) {
            int m_base = mt * 16 + (half << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r = m_base + e;
                if (r < M) Out[(int64_t)r * ldc + col] = f32_to_bf16_rn(tot[e]);
            }
        }
    }
}

// ============================================================================
// 2. Register-Only 1-Pass Vectorized SiLU(gate)*up -> Per-Row FP8 E4M3FN
// ============================================================================
// Specialized for Qwen3.8-27B's MLP intermediate width H = 17,408 = 2,176 uint4s.
// Choosing 544 threads (17 Wave32s) divides 2,176 EXACTLY (2176 / 544 = 4), so
// every thread executes 4 branch-free iterations and caches its 32 intermediate
// results packed as BF16 in 4 uint4 VGPRs (16 VGPRs vs 32 for FP32, 0 B data LDS!).
// Eliminates the 2nd full HBM read of the [M, 34816] gate_up tensor (657 GB/s).
template <bool NT_IN, bool NT_OUT>
__global__ __launch_bounds__(544, 2)
void rdna4_silu_mul_quant_reg544_kernel(
    const uint4* __restrict__ X,
    uint2* __restrict__ Q,
    float* __restrict__ Sc,
    int M
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    __shared__ float s_wmax[32];

    constexpr int h8 = 2176; // 17408 / 8 BF16 elements per uint4
    const uint4* g_row = X + (int64_t)r * (h8 * 2);
    const uint4* u_row = g_row + h8;
    uint2* q_row = Q + (int64_t)r * h8;

    uint4 reg_v[4];
    float amax = 0.0f;

    // Fast SiLU(g) * u using hardware exp2f(-log2(e) * g) and reciprocal __frcp_rn;
    // returns BF16 to pack 8 results per uint4 register while updating exact FP32 amax.
    auto silu_mul = [&](uint16_t gb, uint16_t ub) -> uint16_t {
        float g = bf16_to_f32(gb);
        float u = bf16_to_f32(ub);
        float v = (g * __frcp_rn(1.0f + exp2f(-1.4426950408889634f * g))) * u;
        amax = fmaxf(amax, fabsf(v));
        return f32_to_bf16_rn(v);
    };

    // Pass 1: single streaming read of gate and up halves -> BF16 register cache + local amax.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 544;
        uint4 gv = NT_IN ? c6_nt_load_u4(g_row + i) : g_row[i];
        uint4 uv = NT_IN ? c6_nt_load_u4(u_row + i) : u_row[i];
        uint4 out_v;
        out_v.x = (uint32_t)silu_mul(gv.x & 0xFFFFu, uv.x & 0xFFFFu) | ((uint32_t)silu_mul(gv.x >> 16, uv.x >> 16) << 16);
        out_v.y = (uint32_t)silu_mul(gv.y & 0xFFFFu, uv.y & 0xFFFFu) | ((uint32_t)silu_mul(gv.y >> 16, uv.y >> 16) << 16);
        out_v.z = (uint32_t)silu_mul(gv.z & 0xFFFFu, uv.z & 0xFFFFu) | ((uint32_t)silu_mul(gv.z >> 16, uv.z >> 16) << 16);
        out_v.w = (uint32_t)silu_mul(gv.w & 0xFFFFu, uv.w & 0xFFFFu) | ((uint32_t)silu_mul(gv.w >> 16, uv.w >> 16) << 16);
        reg_v[k] = out_v;
    }

    // Two-level VALU max reduction across all 17 waves (only 1 barrier, 68 B LDS).
    amax = c6_wave32_max_valu(amax);
    if (lane == 0) s_wmax[wid] = amax;
    lds_barrier();

    float rmax = (lane < 17) ? s_wmax[lane] : 0.0f;
    rmax = c6_wave32_max_valu(rmax);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    if (tid == 0) Sc[r] = scale;

    // Pass 2: quantize cached BF16 values directly from registers -> 8 B coalesced FP8 stores.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 544;
        uint4 v = reg_v[k];
        uint2 pk = {
            cvt4_fp8(bf16_to_f32(v.x & 0xFFFFu) * inv_s, bf16_to_f32(v.x >> 16) * inv_s,
                     bf16_to_f32(v.y & 0xFFFFu) * inv_s, bf16_to_f32(v.y >> 16) * inv_s),
            cvt4_fp8(bf16_to_f32(v.z & 0xFFFFu) * inv_s, bf16_to_f32(v.z >> 16) * inv_s,
                     bf16_to_f32(v.w & 0xFFFFu) * inv_s, bf16_to_f32(v.w >> 16) * inv_s)
        };
        if constexpr (NT_OUT) c6_nt_store_u2(q_row + i, pk);
        else q_row[i] = pk;
    }
}

// ============================================================================
// 3. DFlash2 Prefill Fast NF4 -> FP8 Rowwise Dequant + BF16 Quant + Rescale
// ============================================================================
// Enables rocBLAS _scaled_mm FP8 GEMMs on DFlash2 prefill (M > 1024) by:
//   (a) dequantizing NF4 weights (group=128) into rowwise-scaled FP8 once,
//   (b) quantizing BF16 activations to rowwise FP8 in 1 pass, and
//   (c) applying combined row/col dequantization scales onto the BF16 GEMM output.

// Dequantize one 16-row N-tile of NF4 weights (Wq, Sw) -> rowwise FP8 OutFp8 + OutScale.
// Grid: (N / 16,), Block: 256 threads (8 waves).
__global__ __launch_bounds__(256, 4)
void rdna4_nf4_dequant_fp8_rowwise_kernel(
    const uint4* __restrict__ Wq,
    const uint16_t* __restrict__ Sw,
    uint8_t* __restrict__ OutFp8,
    float* __restrict__ OutScale,
    int N, int K
) {
    int nt = blockIdx.x;
    if (nt * 16 >= N) return;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15; // row 0..15 inside this 16-row N-tile
    int ng = K >> 7;      // number of 128-element weight groups

    __shared__ float s_row_max[16];
    __shared__ float s_wave_max[8][16];

    // Pass 1: find the maximum group scale |Sw[g, row]| across all K-groups for each row.
    // Because NF4 magnitudes are bounded by 8.0 (in scaled LUT units), row_scale = max(Sw) * 8 / 448.
    float mmax = 0.0f;
    const uint16_t* sw_nt = Sw + (int64_t)nt * ng * 16;
    if (half == 0) {
        for (int g = wid; g < ng; g += 8) {
            mmax = fmaxf(mmax, fabsf(bf16_to_f32(sw_nt[g * 16 + l16])));
        }
        s_wave_max[wid][l16] = mmax;
    }
    lds_barrier();

    if (tid < 16) {
        float m = s_wave_max[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wave_max[w][tid]);
        float sc = fmaxf(m * (8.0f / 448.0f), 1e-12f);
        s_row_max[tid] = sc;
        OutScale[nt * 16 + tid] = sc;
    }
    lds_barrier();

    float inv_row_sc = 1.0f / s_row_max[l16];
    // 8-entry symmetric NF4 positive-magnitude LUT encoded directly as FP8 E4M3FN bytes
    // (scaled by 8x so NF4 values fit cleanly inside FP8 normal precision):
    // v_perm_b32 selects byte 0..7 from bits [2:0], and bit 3 provides the FP8 sign bit (0x80).
    constexpr uint32_t LUT_LO = 0x433F392Cu;
    constexpr uint32_t LUT_HI = 0x504C4947u;

    int row = nt * 16 + l16;
    uint8_t* row_out = OutFp8 + (int64_t)row * K;

    // Decode 8 packed NF4 nibbles (4 low + 4 high in `word`) via v_perm_b32 LUT,
    // convert to FP32, rescale by (group_scale / row_scale), and re-pack as 8 FP8 bytes.
    auto deq_u32_to_fp8_u2 = [&](uint32_t word, float ratio) -> uint2 {
        uint32_t lo_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, word & 0x07070707u) | ((word << 4) & 0x80808080u);
        uint32_t hi_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
        uint32_t o0 = cvt4_fp8(
            __builtin_amdgcn_cvt_f32_fp8(lo_fp8, 0) * ratio,
            __builtin_amdgcn_cvt_f32_fp8(lo_fp8, 1) * ratio,
            __builtin_amdgcn_cvt_f32_fp8(lo_fp8, 2) * ratio,
            __builtin_amdgcn_cvt_f32_fp8(lo_fp8, 3) * ratio
        );
        uint32_t o1 = cvt4_fp8(
            __builtin_amdgcn_cvt_f32_fp8(hi_fp8, 0) * ratio,
            __builtin_amdgcn_cvt_f32_fp8(hi_fp8, 1) * ratio,
            __builtin_amdgcn_cvt_f32_fp8(hi_fp8, 2) * ratio,
            __builtin_amdgcn_cvt_f32_fp8(hi_fp8, 3) * ratio
        );
        return {o0, o1};
    };

    // Pass 2: 4 wave-pairs stride across K-groups (sub=0 handles K+0..63, sub=1 handles K+64..127).
    int g_wid = wid >> 1;
    int sub   = wid & 1;
    for (int g = g_wid; g < ng; g += 4) {
        float sw = bf16_to_f32(sw_nt[g * 16 + l16]);
        float ratio = sw * inv_row_sc;
        uint4 w = Wq[(((int64_t)nt * ng + g) * 2 + sub) * 32 + lane];
        int k_base = g * 128 + sub * 64 + half * 16;
        uint2 v0 = deq_u32_to_fp8_u2(w.x, ratio);
        uint2 v1 = deq_u32_to_fp8_u2(w.y, ratio);
        uint2 v2 = deq_u32_to_fp8_u2(w.z, ratio);
        uint2 v3 = deq_u32_to_fp8_u2(w.w, ratio);
        *reinterpret_cast<uint4*>(row_out + k_base + 0)  = {v0.x, v0.y, v1.x, v1.y};
        *reinterpret_cast<uint4*>(row_out + k_base + 32) = {v2.x, v2.y, v3.x, v3.y};
    }
}

// Single-pass register-cached BF16 -> rowwise FP8 quantizer (Grid: (M,), 0 data LDS).
// Keeps up to REGS uint4s (8 * REGS BF16 elements) per thread in VGPRs across the
// rowwise abs-max reduction so input X is read from HBM exactly once.
template <int THREADS, int REGS>
__global__ __launch_bounds__(THREADS, 4)
void rdna4_bf16_to_fp8_rowwise_1pass_kernel(
    const uint4* __restrict__ X,
    uint2* __restrict__ Q,
    float* __restrict__ Sc,
    int M, int K
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int k8 = K >> 3;
    const uint4* x_row = X + (int64_t)r * k8;
    uint2* q_row = Q + (int64_t)r * k8;

    __shared__ float s_wmax[THREADS / 32];
    uint4 reg_x[REGS];
    float amax = 0.0f;

    // Pass 1: load X into VGPRs and compute per-thread abs-max.
    #pragma unroll
    for (int k = 0; k < REGS; ++k) {
        int i = tid + k * THREADS;
        if (i < k8) {
            uint4 v = x_row[i];
            reg_x[k] = v;
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.x & 0xFFFFu)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.x >> 16)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.y & 0xFFFFu)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.y >> 16)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.z & 0xFFFFu)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.z >> 16)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.w & 0xFFFFu)));
            amax = fmaxf(amax, fabsf(bf16_to_f32(v.w >> 16)));
        }
    }
    amax = c6_wave32_max_valu(amax);
    if (lane == 0) s_wmax[wid] = amax;
    lds_barrier();

    float rmax = (lane < (THREADS / 32)) ? s_wmax[lane] : 0.0f;
    rmax = c6_wave32_max_valu(rmax);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    if (tid == 0) Sc[r] = scale;

    // Pass 2: quantize from register cache -> 8-byte coalesced FP8 writes.
    #pragma unroll
    for (int k = 0; k < REGS; ++k) {
        int i = tid + k * THREADS;
        if (i < k8) {
            uint4 v = reg_x[k];
            q_row[i] = {
                cvt4_fp8(bf16_to_f32(v.x & 0xFFFFu) * inv_s, bf16_to_f32(v.x >> 16) * inv_s,
                         bf16_to_f32(v.y & 0xFFFFu) * inv_s, bf16_to_f32(v.y >> 16) * inv_s),
                cvt4_fp8(bf16_to_f32(v.z & 0xFFFFu) * inv_s, bf16_to_f32(v.z >> 16) * inv_s,
                         bf16_to_f32(v.w & 0xFFFFu) * inv_s, bf16_to_f32(v.w >> 16) * inv_s)
            };
        }
    }
}

// In-place post-GEMM rescaling: Y[r, c] *= (Xsc[r] * scale_mul) * Wsc[c].
// Used after rocBLAS FP8 _scaled_mm (which takes scalar scales) to apply per-row
// activation scales and per-column weight scales in a single vectorized BF16 pass.
__global__ __launch_bounds__(256, 4)
void rdna4_scale_bf16_row_col_kernel(
    uint4* __restrict__ Y,         // [M, N/8] uint4 (8 bf16)
    const float* __restrict__ Xsc, // [M]
    const float4* __restrict__ Wsc4, // [N/4]
    float scale_mul,
    int M, int N
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x;
    int n8 = N >> 3;
    float xs = Xsc[r] * scale_mul;
    uint4* y_row = Y + (int64_t)r * n8;

    for (int i = tid; i < n8; i += 256) {
        uint4 v = y_row[i];
        float4 w0 = Wsc4[i * 2 + 0];
        float4 w1 = Wsc4[i * 2 + 1];
        uint4 o;
        o.x = (uint32_t)f32_to_bf16_rn(bf16_to_f32(v.x & 0xFFFFu) * (xs * w0.x))
            | ((uint32_t)f32_to_bf16_rn(bf16_to_f32(v.x >> 16)     * (xs * w0.y)) << 16);
        o.y = (uint32_t)f32_to_bf16_rn(bf16_to_f32(v.y & 0xFFFFu) * (xs * w0.z))
            | ((uint32_t)f32_to_bf16_rn(bf16_to_f32(v.y >> 16)     * (xs * w0.w)) << 16);
        o.z = (uint32_t)f32_to_bf16_rn(bf16_to_f32(v.z & 0xFFFFu) * (xs * w1.x))
            | ((uint32_t)f32_to_bf16_rn(bf16_to_f32(v.z >> 16)     * (xs * w1.y)) << 16);
        o.w = (uint32_t)f32_to_bf16_rn(bf16_to_f32(v.w & 0xFFFFu) * (xs * w1.z))
            | ((uint32_t)f32_to_bf16_rn(bf16_to_f32(v.w >> 16)     * (xs * w1.w)) << 16);
        y_row[i] = o;
    }
}

// ============================================================================
// 4. 1-Pass GDN Head-128 RMSNorm * SiLU(z) -> Per-Row FP8 E4M3FN (+ Gate Quant)
// ============================================================================
// Eliminates the 2nd full HBM read of x & z (226 MB -> 125.8 MB at M=4096) AND
// covers ALL prefill lengths M >= 65.
// Two variants:
//   - rdna4_gdn_norm_quant_lds_kernel: 8B-aligned fallback using 24 KB FP32 LDS
//     (8 waves x 6 heads/wave = 48 heads x 128 = 6144, 4 elems/lane).
//   - rdna4_gdn_norm_quant_reg_kernel: 16B-aligned fast path (0 data LDS, 32 B
//     total LDS, 16 half-waves x 3 heads/hw = 48 heads, 8 elems/lane, 489 GB/s).

__global__ __launch_bounds__(256, 2)
void rdna4_gdn_norm_quant_lds_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ Z,
    int64_t z_stride,
    const uint16_t* __restrict__ W,
    uint32_t* __restrict__ Q,
    float* __restrict__ Sc,
    int M,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    __shared__ float smem_w[128];
    __shared__ float4 smem_y[48 * 32]; // 24,576 B (exact FP32, zero bank conflicts)
    __shared__ float smem_wmax[8];

    // Load the shared 128-element head RMSNorm weight into LDS once per workgroup.
    if (tid < 128) {
        smem_w[tid] = bf16_to_f32(W[tid]);
    }
    lds_barrier();

    float w0 = smem_w[lane * 4 + 0];
    float w1 = smem_w[lane * 4 + 1];
    float w2 = smem_w[lane * 4 + 2];
    float w3 = smem_w[lane * 4 + 3];

    const uint2* x_row = reinterpret_cast<const uint2*>(X + (int64_t)row * 6144);
    const uint2* z_row = reinterpret_cast<const uint2*>(Z + (int64_t)row * z_stride);

    float amax = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    // Pass 1: each wave processes 6 heads (1 wave32 x 4 elems/lane = 128 elems/head),
    // staging FP32 (RMSNorm(x) * w * SiLU(z)) in smem_y while tracking wave amax.
    #pragma unroll
    for (int hi = 0; hi < 6; ++hi) {
        int h = wid * 6 + hi;
        int idx = h * 32 + lane;
        uint2 xv = x_row[idx];
        uint2 zv = z_row[idx];

        float x0 = bf16_to_f32(xv.x & 0xFFFFu);
        float x1 = bf16_to_f32(xv.x >> 16);
        float x2 = bf16_to_f32(xv.y & 0xFFFFu);
        float x3 = bf16_to_f32(xv.y >> 16);

        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        sq += __shfl_xor(sq, 16, 32);
        sq += __shfl_xor(sq,  8, 32);
        sq += __shfl_xor(sq,  4, 32);
        sq += __shfl_xor(sq,  2, 32);
        sq += __shfl_xor(sq,  1, 32);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        float z0 = bf16_to_f32(zv.x & 0xFFFFu);
        float z1 = bf16_to_f32(zv.x >> 16);
        float z2 = bf16_to_f32(zv.y & 0xFFFFu);
        float z3 = bf16_to_f32(zv.y >> 16);

        float s0 = z0 / (1.0f + exp2f(-LOG2E * z0));
        float s1 = z1 / (1.0f + exp2f(-LOG2E * z1));
        float s2 = z2 / (1.0f + exp2f(-LOG2E * z2));
        float s3 = z3 / (1.0f + exp2f(-LOG2E * z3));

        float y0 = (x0 * inv_rms * w0) * s0;
        float y1 = (x1 * inv_rms * w1) * s1;
        float y2 = (x2 * inv_rms * w2) * s2;
        float y3 = (x3 * inv_rms * w3) * s3;

        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        smem_y[idx] = {y0, y1, y2, y3};
    }

    // Reduce row-wide abs-max across all 8 waves, then quantize smem_y -> FP8 in Pass 2.
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax,  8, 32));
    amax = fmaxf(amax, __shfl_xor(amax,  4, 32));
    amax = fmaxf(amax, __shfl_xor(amax,  2, 32));
    amax = fmaxf(amax, __shfl_xor(amax,  1, 32));
    if (lane == 0) smem_wmax[wid] = amax;
    lds_barrier();

    float rmax = smem_wmax[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, smem_wmax[w]);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    if (tid == 0) Sc[row] = scale;
    float inv_sc = 1.0f / scale;

    uint32_t* q_row = Q + (int64_t)row * 1536; // 6144 / 4 = 1536 uint32s
    #pragma unroll
    for (int hi = 0; hi < 6; ++hi) {
        int h = wid * 6 + hi;
        int idx = h * 32 + lane;
        float4 y = smem_y[idx];
        q_row[idx] = cvt4_fp8(y.x * inv_sc, y.y * inv_sc, y.z * inv_sc, y.w * inv_sc);
    }
}

// 0-LDS Register-Only HW16 uint4 GDN Head-128 RMSNorm * SiLU(z) -> Per-Row FP8 E4M3FN.
// 256 threads = 16 half-waves x 3 heads/half-wave = 48 heads; 16 lanes x 8 elems = 128.
// Drops LDS from 24,576 B -> 32 B (unlocking 4+ WGs/CU), 1 barrier, 0 ds_bpermute.
template <bool NT_Z>
__global__ __launch_bounds__(256, 4)
void rdna4_gdn_norm_quant_reg_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ Z,
    int64_t z_stride,
    const uint16_t* __restrict__ W,
    uint2* __restrict__ Q,
    float* __restrict__ Sc,
    int M,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int hw = tid >> 4;   // 0..15 half-wave index (each half-wave owns 3 heads)
    int l16 = tid & 15;  // 0..15 lane within 128-element head (8 elems/lane)

    __shared__ float smem_wmax[8];

    // Load this lane's 8 shared RMSNorm weights directly into registers (0 LDS needed).
    uint4 wv = *reinterpret_cast<const uint4*>(W + (l16 << 3));
    float wf[8] = {
        bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(wv.x >> 16),
        bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(wv.y >> 16),
        bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(wv.z >> 16),
        bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(wv.w >> 16),
    };

    const uint4* x_row = reinterpret_cast<const uint4*>(X + (int64_t)row * 6144);
    const uint4* z_row = reinterpret_cast<const uint4*>(Z + (int64_t)row * z_stride);

    float y_reg[3][8];
    float amax = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    // Pass 1: compute Head-128 RMSNorm * SiLU(z) for 3 heads in registers (24 floats).
    #pragma unroll
    for (int hi = 0; hi < 3; ++hi) {
        int h = hw * 3 + hi;
        int idx = h * 16 + l16;
        uint4 xv = x_row[idx];
        uint4 zv = NT_Z ? c6_nt_load_u4(z_row + idx) : z_row[idx];

        const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t zu[4] = {zv.x, zv.y, zv.z, zv.w};
        float xf[8];
        float sq = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = bf16_to_f32(xu[p] & 0xFFFFu);
            float b = bf16_to_f32(xu[p] >> 16);
            xf[2 * p + 0] = a;
            xf[2 * p + 1] = b;
            sq += a * a + b * b;
        }
        sq = c6_hw16_sum_valu(sq);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float z0 = bf16_to_f32(zu[p] & 0xFFFFu);
            float z1 = bf16_to_f32(zu[p] >> 16);
            float s0 = z0 * __frcp_rn(1.0f + exp2f(-LOG2E * z0));
            float s1 = z1 * __frcp_rn(1.0f + exp2f(-LOG2E * z1));
            float o0 = (xf[2 * p + 0] * inv_rms * wf[2 * p + 0]) * s0;
            float o1 = (xf[2 * p + 1] * inv_rms * wf[2 * p + 1]) * s1;
            y_reg[hi][2 * p + 0] = o0;
            y_reg[hi][2 * p + 1] = o1;
            amax = fmaxf(amax, fmaxf(fabsf(o0), fabsf(o1)));
        }
    }

    // Single cross-wave amax reduction across 8 waves, then quantize from y_reg -> FP8.
    amax = c6_wave32_max_valu(amax);
    if (lane == 0) smem_wmax[wid] = amax;
    lds_barrier();

    float rmax = (lane < 8) ? smem_wmax[lane] : 0.0f;
    rmax = c6_wave32_max_valu(rmax);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    if (tid == 0) Sc[row] = scale;
    float inv_sc = 1.0f / scale;

    uint2* q_row = Q + (int64_t)row * 768; // 6144 / 8 = 768 uint2s
    #pragma unroll
    for (int hi = 0; hi < 3; ++hi) {
        int h = hw * 3 + hi;
        int idx = h * 16 + l16;
        q_row[idx] = {
            cvt4_fp8(y_reg[hi][0] * inv_sc, y_reg[hi][1] * inv_sc, y_reg[hi][2] * inv_sc, y_reg[hi][3] * inv_sc),
            cvt4_fp8(y_reg[hi][4] * inv_sc, y_reg[hi][5] * inv_sc, y_reg[hi][6] * inv_sc, y_reg[hi][7] * inv_sc)
        };
    }
}

// 0-LDS Register-Only Full-Attention Output Gate + FP8 Quantizer (16 full-attn layers).
// Computes y = x * sigmoid(gate) -> per-row FP8 E4M3FN for N = 6144 = 24 heads x 256.
// Supports both contiguous 2D gate (g_stride1=256) and strided 3D QKV gate views (g_stride1=512),
// eliminating separate gate extraction + multiplication + quantization passes.
template <bool NT_G>
__global__ __launch_bounds__(256, 4)
void rdna4_gate_quant_6144_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ Gate,
    int64_t x_stride,
    int64_t g_stride0,
    int64_t g_stride1,
    uint8_t* __restrict__ Q,
    int64_t q_stride,
    float* __restrict__ Sc,
    int M
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    __shared__ float smem_wmax[8];

    const uint16_t* x_row = X + (int64_t)row * x_stride;
    const uint16_t* g_row = Gate + (int64_t)row * g_stride0;

    float y_reg[3][8];
    float amax = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    // 256 threads x 3 iterations = 768 uint4s = 6144 BF16 elements (24 heads x 256).
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx = tid + k * 256; // 32 uint4s = 256 elems = 1 head
        int head = idx >> 5;
        int hoff = idx & 31;
        uint4 xv = *reinterpret_cast<const uint4*>(x_row + (idx << 3));
        const void* gp = g_row + (int64_t)head * g_stride1 + (hoff << 3);
        uint4 gv = NT_G ? c6_nt_load_u4(gp) : *reinterpret_cast<const uint4*>(gp);
        const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float x0 = bf16_to_f32(xu[p] & 0xFFFFu);
            float x1 = bf16_to_f32(xu[p] >> 16);
            float g0 = bf16_to_f32(gu[p] & 0xFFFFu);
            float g1 = bf16_to_f32(gu[p] >> 16);
            float o0 = x0 * __frcp_rn(1.0f + exp2f(-LOG2E * g0));
            float o1 = x1 * __frcp_rn(1.0f + exp2f(-LOG2E * g1));
            y_reg[k][2 * p + 0] = o0;
            y_reg[k][2 * p + 1] = o1;
            amax = fmaxf(amax, fmaxf(fabsf(o0), fabsf(o1)));
        }
    }

    // Reduce row-wide abs-max across 8 waves and write quantized FP8 from y_reg.
    amax = c6_wave32_max_valu(amax);
    if (lane == 0) smem_wmax[wid] = amax;
    lds_barrier();

    float rmax = (lane < 8) ? smem_wmax[lane] : 0.0f;
    rmax = c6_wave32_max_valu(rmax);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    if (tid == 0) Sc[row] = scale;
    float inv_sc = 1.0f / scale;

    uint8_t* q_row = Q + (int64_t)row * q_stride;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx = tid + k * 256;
        *reinterpret_cast<uint2*>(q_row + (idx << 3)) = {
            cvt4_fp8(y_reg[k][0] * inv_sc, y_reg[k][1] * inv_sc, y_reg[k][2] * inv_sc, y_reg[k][3] * inv_sc),
            cvt4_fp8(y_reg[k][4] * inv_sc, y_reg[k][5] * inv_sc, y_reg[k][6] * inv_sc, y_reg[k][7] * inv_sc)
        };
    }
}

// ============================================================================
// 5. Zero-Sync GDN Prefill State Load / Store / ConvCopy / ConvSeed
// ============================================================================
// Replace PyTorch fancy indexing (which triggers host .item() synchronizations
// and slow generic index_elementwise kernels) with direct 16-byte vectorized
// gather/scatter kernels reading slot indices straight from GPU memory (86.9 -> 13.4 us).

// Gather initial GDN SSM state from cache slots into contiguous FP32 [nseq, elems_per_slot]
// (or zero-initialize sequences with has_init[seq] == 0) for chunked GDN prefill.
__global__ __launch_bounds__(256)
void rdna4_gdn_state_load_fp32_kernel(
    const uint16_t* __restrict__ ssm_cache,
    const int32_t* __restrict__ state_idx,
    const uint8_t* __restrict__ has_init,
    float* __restrict__ dst_fp32,
    int nseq,
    int64_t slot_stride_elems,
    int is_bf16,
    int elems_per_slot
) {
    int blocks_per_seq = gridDim.x / nseq;
    int seq = blockIdx.x / blocks_per_seq;
    int blk = blockIdx.x - seq * blocks_per_seq;
    if (seq >= nseq) return;

    int vecs_total = elems_per_slot >> 3; // 8 elems (16 B FP16/BF16 -> 32 B FP32) per thread step
    float4* dst4 = reinterpret_cast<float4*>(dst_fp32 + (int64_t)seq * elems_per_slot);
    bool do_load = (has_init == nullptr) || (has_init[seq] != 0);

    // Fresh sequences without prior prefix state receive clean zeros directly.
    if (!do_load) {
        float4 z = {0.f, 0.f, 0.f, 0.f};
        for (int i = blk * 256 + threadIdx.x; i < vecs_total; i += blocks_per_seq * 256) {
            dst4[i * 2 + 0] = z;
            dst4[i * 2 + 1] = z;
        }
        return;
    }

    int slot = state_idx[seq];
    const uint4* src4 = reinterpret_cast<const uint4*>(ssm_cache + (int64_t)slot * slot_stride_elems);
    for (int i = blk * 256 + threadIdx.x; i < vecs_total; i += blocks_per_seq * 256) {
        uint4 v = src4[i];
        float4 a, b;
        if (is_bf16) {
            a.x = bf16_to_f32(v.x & 0xFFFFu);
            a.y = bf16_to_f32(v.x >> 16);
            a.z = bf16_to_f32(v.y & 0xFFFFu);
            a.w = bf16_to_f32(v.y >> 16);
            b.x = bf16_to_f32(v.z & 0xFFFFu);
            b.y = bf16_to_f32(v.z >> 16);
            b.z = bf16_to_f32(v.w & 0xFFFFu);
            b.w = bf16_to_f32(v.w >> 16);
        } else {
            __half2 h0, h1, h2, h3;
            __builtin_memcpy(&h0, &v.x, 4);
            __builtin_memcpy(&h1, &v.y, 4);
            __builtin_memcpy(&h2, &v.z, 4);
            __builtin_memcpy(&h3, &v.w, 4);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            float2 f2 = __half22float2(h2);
            float2 f3 = __half22float2(h3);
            a = {f0.x, f0.y, f1.x, f1.y};
            b = {f2.x, f2.y, f3.x, f3.y};
        }
        dst4[i * 2 + 0] = a;
        dst4[i * 2 + 1] = b;
    }
}

// Scatter final FP32 GDN SSM state back into FP16/BF16 cache slots after prefill.
__global__ __launch_bounds__(256)
void rdna4_gdn_state_store_fp16_kernel(
    const float* __restrict__ src_fp32,
    uint16_t* __restrict__ ssm_cache,
    const int32_t* __restrict__ state_idx,
    int nseq,
    int64_t slot_stride_elems,
    int is_bf16,
    int elems_per_slot
) {
    int blocks_per_seq = gridDim.x / nseq;
    int seq = blockIdx.x / blocks_per_seq;
    int blk = blockIdx.x - seq * blocks_per_seq;
    if (seq >= nseq) return;

    int slot = state_idx[seq];
    int vecs_total = elems_per_slot >> 3;
    const float4* src4 = reinterpret_cast<const float4*>(src_fp32 + (int64_t)seq * elems_per_slot);
    uint4* dst4 = reinterpret_cast<uint4*>(ssm_cache + (int64_t)slot * slot_stride_elems);

    for (int i = blk * 256 + threadIdx.x; i < vecs_total; i += blocks_per_seq * 256) {
        float4 a = src4[i * 2 + 0];
        float4 b = src4[i * 2 + 1];
        uint4 o;
        if (is_bf16) {
            o.x = (uint32_t)f32_to_bf16_rn(a.x) | ((uint32_t)f32_to_bf16_rn(a.y) << 16);
            o.y = (uint32_t)f32_to_bf16_rn(a.z) | ((uint32_t)f32_to_bf16_rn(a.w) << 16);
            o.z = (uint32_t)f32_to_bf16_rn(b.x) | ((uint32_t)f32_to_bf16_rn(b.y) << 16);
            o.w = (uint32_t)f32_to_bf16_rn(b.z) | ((uint32_t)f32_to_bf16_rn(b.w) << 16);
        } else {
            __half2 h0 = __float22half2_rn({a.x, a.y});
            __half2 h1 = __float22half2_rn({a.z, a.w});
            __half2 h2 = __float22half2_rn({b.x, b.y});
            __half2 h3 = __float22half2_rn({b.z, b.w});
            __builtin_memcpy(&o.x, &h0, 4);
            __builtin_memcpy(&o.y, &h1, 4);
            __builtin_memcpy(&o.z, &h2, 4);
            __builtin_memcpy(&o.w, &h3, 4);
        }
        dst4[i] = o;
    }
}

// Conditional slot-to-slot Conv1D state copy (e.g. cloning prefix-cache slots on fork).
__global__ __launch_bounds__(256)
void rdna4_gdn_conv_copy_kernel(
    uint16_t* __restrict__ conv_cache,
    const int32_t* __restrict__ src_idx,
    const int32_t* __restrict__ dst_idx,
    const uint8_t* __restrict__ cond_or_null,
    int nseq,
    int64_t slot_stride_elems,
    int elems_per_slot
) {
    int seq = blockIdx.y;
    if (seq >= nseq) return;
    if (cond_or_null != nullptr && cond_or_null[seq] == 0) return;
    int s_slot = src_idx[seq];
    int d_slot = dst_idx[seq];
    if (s_slot == d_slot) return;

    int vecs = elems_per_slot >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(conv_cache + (int64_t)s_slot * slot_stride_elems);
    uint4* dst = reinterpret_cast<uint4*>(conv_cache + (int64_t)d_slot * slot_stride_elems);
    int idx = blockIdx.x * 256 + threadIdx.x;
    for (int i = idx; i < vecs; i += gridDim.x * 256) {
        dst[i] = src[i];
    }
}

// Seed conv_state[dst_slots[s], :, 0..2] from the last 3 tokens of a chunked prefix
// x[tok_ends[s] - 3 .. tok_ends[s] - 1, :] for intermediate block-aligned prefix caching.
// Requires cs_s1 == 1 (dim-first contiguous channel layout) and D % 8 == 0.
__global__ __launch_bounds__(256)
void rdna4_gdn_conv_seed_from_x_kernel(
    const uint16_t* __restrict__ x,
    int64_t x_stride,
    uint16_t* __restrict__ conv_cache,
    int64_t cs_s0,
    int64_t cs_s2,
    const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ tok_ends,
    int n_split,
    int D
) {
    int s = blockIdx.y;
    if (s >= n_split) return;
    int slot = dst_slots[s];
    int tend = tok_ends[s];
    if (slot < 0 || tend < 3) return;
    int vecs = D >> 3;
    int tid = blockIdx.x * 256 + threadIdx.x;
    uint16_t* cs_base = conv_cache + (int64_t)slot * cs_s0;
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        const uint4* src = reinterpret_cast<const uint4*>(x + (int64_t)(tend - 3 + t) * x_stride);
        uint4* dst = reinterpret_cast<uint4*>(cs_base + (int64_t)t * cs_s2);
        for (int i = tid; i < vecs; i += gridDim.x * 256) {
            dst[i] = src[i];
        }
    }
}

extern "C" {

// Host dispatcher for W3A4 GDN side projection (adaptive Split-K vs LDS-tiled by M).
// Small/medium M <= 1024 uses in-workgroup Split-K (NW_K = 20, 8, or 4) to saturate CUs;
// large M > 1024 switches to LDS-tiled WM = 1/2/4 to amortize Xa unpacks across 6 N-waves.
int rdna4_w3a4_side_fast(
    const void* Side, const void* Xa, const void* Xs, void* Out,
    int64_t ldc, int M, int Ns, int K, hipStream_t s
) {
    if (M <= 0 || Ns <= 0 || Ns > 96 || (K & 127) != 0) return -1;
    int Mp = (M + 15) & ~15;
    int m_tiles = Mp >> 4;
    int n_tiles = (Ns + 15) >> 4;
    int n_grp = K >> 7;
    if (M <= 16 && (n_grp % 8) == 0) {
        w3a4_side_inwg_sk_kernel<8, 4><<<dim3(m_tiles, n_tiles), 256, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    } else if (M <= 256 && (n_grp % 20) == 0) {
        w3a4_side_inwg_sk_kernel<20, 2><<<dim3(m_tiles, n_tiles), 640, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    } else if (M <= 512 && (n_grp % 8) == 0) {
        w3a4_side_inwg_sk_kernel<8, 4><<<dim3(m_tiles, n_tiles), 256, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    } else if (M <= 1024 && (n_grp % 4) == 0) {
        w3a4_side_inwg_sk_kernel<4, 4><<<dim3(m_tiles, n_tiles), 128, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    } else if (M <= 2048) {
        w3a4_side_lds_kernel<1, 4><<<m_tiles, 192, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    } else if (M <= 5120) {
        w3a4_side_lds_kernel<2, 4><<<(m_tiles + 1) / 2, 192, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    } else {
        w3a4_side_lds_kernel<4, 2><<<(m_tiles + 3) / 4, 192, 0, s>>>(
            (const uint16_t*)Side, (const uint4*)Xa, (const float*)Xs, (uint16_t*)Out, ldc, M, Mp, Ns, K
        );
    }
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for 544-thread register-only SiLU(gate)*up -> FP8 (NT at M >= 2048).
int rdna4_silu_mul_quant_lds(
    const void* X, void* Q, void* Sc, int M, int H, hipStream_t s
) {
    if (M <= 0 || H <= 0 || (H & 7) != 0 || H > 24576) return -1;
    if (H == 17408) {
        if (M >= 2048) {
            rdna4_silu_mul_quant_reg544_kernel<true, true><<<M, 544, 0, s>>>(
                (const uint4*)X, (uint2*)Q, (float*)Sc, M
            );
        } else {
            rdna4_silu_mul_quant_reg544_kernel<false, false><<<M, 544, 0, s>>>(
                (const uint4*)X, (uint2*)Q, (float*)Sc, M
            );
        }
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

// Host dispatchers for DFlash2 prefill FP8 GEMM helpers (NF4 dequant, BF16 quant, rescale).
int rdna4_nf4_dequant_fp8_rowwise(
    const void* Wq, const void* Sw, void* OutFp8, void* OutScale, int N, int K, hipStream_t s
) {
    if (N <= 0 || (N & 15) != 0 || K <= 0 || (K & 127) != 0) return -1;
    rdna4_nf4_dequant_fp8_rowwise_kernel<<<N >> 4, 256, 0, s>>>(
        (const uint4*)Wq, (const uint16_t*)Sw, (uint8_t*)OutFp8, (float*)OutScale, N, K
    );
    return static_cast<int>(hipGetLastError());
}

int rdna4_bf16_to_fp8_rowwise(
    const void* X, void* Q, void* Sc, int M, int K, hipStream_t s
) {
    if (M <= 0 || K <= 0 || (K & 7) != 0) return -1;
    if (K <= 6144) {
        rdna4_bf16_to_fp8_rowwise_1pass_kernel<256, 3><<<M, 256, 0, s>>>(
            (const uint4*)X, (uint2*)Q, (float*)Sc, M, K
        );
    } else if (K <= 28672) {
        rdna4_bf16_to_fp8_rowwise_1pass_kernel<512, 7><<<M, 512, 0, s>>>(
            (const uint4*)X, (uint2*)Q, (float*)Sc, M, K
        );
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

int rdna4_scale_bf16_row_col(
    void* Y, const void* Xsc, const void* Wsc, float scale_mul, int M, int N, hipStream_t s
) {
    if (M <= 0 || N <= 0 || (N & 7) != 0) return -1;
    rdna4_scale_bf16_row_col_kernel<<<M, 256, 0, s>>>(
        (uint4*)Y, (const float*)Xsc, (const float4*)Wsc, scale_mul, M, N
    );
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for GDN Head-128 RMSNorm * SiLU(z) -> FP8: selects the 0-LDS HW16
// register path when 16B-aligned (with NT z-reads at M >= 2048), else 24 KB LDS fallback.
int rdna4_gdn_norm_quant_lds(
    const void* X, const void* Z, int64_t z_stride, const void* W,
    void* Q, void* Sc, int M, float eps, hipStream_t s
) {
    if (M <= 0 || (z_stride & 3) != 0) return -1;
    bool aligned16 = ((z_stride & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(X) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(Z) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(W) & 15) == 0);
    if (aligned16) {
        if (M >= 2048) {
            rdna4_gdn_norm_quant_reg_kernel<true><<<M, 256, 0, s>>>(
                (const uint16_t*)X, (const uint16_t*)Z, z_stride, (const uint16_t*)W,
                (uint2*)Q, (float*)Sc, M, eps
            );
        } else {
            rdna4_gdn_norm_quant_reg_kernel<false><<<M, 256, 0, s>>>(
                (const uint16_t*)X, (const uint16_t*)Z, z_stride, (const uint16_t*)W,
                (uint2*)Q, (float*)Sc, M, eps
            );
        }
    } else {
        rdna4_gdn_norm_quant_lds_kernel<<<M, 256, 0, s>>>(
            (const uint16_t*)X, (const uint16_t*)Z, z_stride, (const uint16_t*)W,
            (uint32_t*)Q, (float*)Sc, M, eps
        );
    }
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for Full-Attention output gate + FP8 quant (NT gate reads at M >= 2048).
int rdna4_gate_quant_6144(
    const void* X, const void* Gate, int64_t x_stride, int64_t g_stride0, int64_t g_stride1,
    void* Q, int64_t q_stride, void* Sc, int M, hipStream_t s
) {
    if (M <= 0 || (x_stride & 7) != 0 || (g_stride0 & 7) != 0 || (g_stride1 & 7) != 0 || (q_stride & 7) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(Gate) & 15) != 0 || (reinterpret_cast<uintptr_t>(Q) & 7) != 0) return -1;
    if (M >= 2048) {
        rdna4_gate_quant_6144_kernel<true><<<M, 256, 0, s>>>(
            (const uint16_t*)X, (const uint16_t*)Gate, x_stride, g_stride0, g_stride1,
            (uint8_t*)Q, q_stride, (float*)Sc, M
        );
    } else {
        rdna4_gate_quant_6144_kernel<false><<<M, 256, 0, s>>>(
            (const uint16_t*)X, (const uint16_t*)Gate, x_stride, g_stride0, g_stride1,
            (uint8_t*)Q, q_stride, (float*)Sc, M
        );
    }
    return static_cast<int>(hipGetLastError());
}

// Host dispatchers for zero-sync GDN prefill state load/store and conv-state copy.
int rdna4_gdn_state_load_fp32(
    const void* ssm_cache, const void* state_idx, const void* has_init, void* dst_fp32,
    int nseq, int64_t slot_stride_elems, int is_bf16, int elems_per_slot, hipStream_t s
) {
    if (nseq <= 0 || (elems_per_slot & 7) != 0 || (slot_stride_elems & 7) != 0) return -1;
    int blocks_per_seq = 128;
    rdna4_gdn_state_load_fp32_kernel<<<nseq * blocks_per_seq, 256, 0, s>>>(
        (const uint16_t*)ssm_cache, (const int32_t*)state_idx, (const uint8_t*)has_init,
        (float*)dst_fp32, nseq, slot_stride_elems, is_bf16, elems_per_slot
    );
    return static_cast<int>(hipGetLastError());
}

int rdna4_gdn_state_store_fp16(
    const void* src_fp32, void* ssm_cache, const void* state_idx,
    int nseq, int64_t slot_stride_elems, int is_bf16, int elems_per_slot, hipStream_t s
) {
    if (nseq <= 0 || (elems_per_slot & 7) != 0 || (slot_stride_elems & 7) != 0) return -1;
    int blocks_per_seq = 128;
    rdna4_gdn_state_store_fp16_kernel<<<nseq * blocks_per_seq, 256, 0, s>>>(
        (const float*)src_fp32, (uint16_t*)ssm_cache, (const int32_t*)state_idx,
        nseq, slot_stride_elems, is_bf16, elems_per_slot
    );
    return static_cast<int>(hipGetLastError());
}

int rdna4_gdn_conv_copy(
    void* conv_cache, const void* src_idx, const void* dst_idx, const void* cond_or_null,
    int nseq, int64_t slot_stride_elems, int elems_per_slot, hipStream_t s
) {
    if (nseq <= 0 || (elems_per_slot & 7) != 0 || (slot_stride_elems & 7) != 0) return -1;
    int vecs = elems_per_slot >> 3;
    int bx = (vecs + 255) / 256;
    if (bx > 64) bx = 64;
    if (bx < 1) bx = 1;
    dim3 grid(bx, nseq);
    rdna4_gdn_conv_copy_kernel<<<grid, 256, 0, s>>>(
        (uint16_t*)conv_cache, (const int32_t*)src_idx, (const int32_t*)dst_idx,
        (const uint8_t*)cond_or_null, nseq, slot_stride_elems, elems_per_slot
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// ============================================================================
// 6. Non-Temporal 16B KV Block Zeroer (replaces Triton _zero_kv_blocks_kernel)
// ============================================================================
// Uses 16-byte non-temporal stores (9 VGPRs, 16 waves/SIMD, 523 GB/s) to zero
// newly allocated vLLM KV-cache pages without polluting L2/MALL caches.
__device__ __forceinline__ void c6_nt_store_u4(void* p, uint4 v) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 t = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(t, reinterpret_cast<u32x4*>(p));
}

// Grid: dim3(n_blocks, n_segs), Block: 256 threads.
// Each block zeroes one KV page (block_ids[bi]) inside one cache segment (si).
__global__ __launch_bounds__(256, 8)
void rdna4_zero_kv_blocks_nt_kernel(
    const uint64_t* __restrict__ seg_addrs,
    const int64_t*  __restrict__ seg_block_strides, // in int32 elements
    const int64_t*  __restrict__ seg_page_sizes,    // in int32 elements
    const int64_t*  __restrict__ block_ids,
    int n_blocks,
    int n_segs
) {
    int bi = blockIdx.x;
    int si = blockIdx.y;
    if (bi >= n_blocks || si >= n_segs) return;

    int64_t page_el = seg_page_sizes[si];
    if (page_el <= 0) return;
    int64_t bid = block_ids[bi];
    int64_t bstride = seg_block_strides[si];
    uint64_t base_addr = seg_addrs[si] + static_cast<uint64_t>(bid * bstride) * 4ull;
    int tid = threadIdx.x;

    // Fast 16-byte vectorized path when aligned; scalar 4-byte NT fallback otherwise.
    if ((base_addr & 15ull) == 0ull && (page_el & 3ll) == 0ll) {
        int64_t n_u4 = page_el >> 2;
        uint4* dst4 = reinterpret_cast<uint4*>(base_addr);
        uint4 z = {0u, 0u, 0u, 0u};
        for (int64_t i = tid; i < n_u4; i += 256) {
            c6_nt_store_u4(dst4 + i, z);
        }
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>(base_addr);
        for (int64_t i = tid; i < page_el; i += 256) {
            __builtin_nontemporal_store(0u, dst + i);
        }
    }
}

// ============================================================================
// 7. Vectorized uint4 QK-GemmaRMSNorm + Interleaved M-RoPE / NeoX RoPE (D=256, rot=64)
// ============================================================================
// Standalone QK-Norm + RoPE fallback for PIECEWISE/profile runs where KV4 cache
// write is not fused. Block: 4 waves (128 threads) = 4 heads/block; 1 Wave32
// owns 1 full head of 256 BF16 elements (32 lanes x 8 BF16 = 1 uint4/lane).
template <bool IS_MROPE, bool NT_IN, bool NT_OUT>
__global__ __launch_bounds__(128, 8)
void rdna4_w3f_qk_norm_rope_kernel(
    const uint16_t* __restrict__ qkv,
    const int64_t*  __restrict__ pos,
    const uint16_t* __restrict__ cos_sin, // [max_pos, 64] bf16: [0..31]=cos, [32..63]=sin
    const uint16_t* __restrict__ q_w,     // [256] bf16: GemmaRMSNorm weight
    const uint16_t* __restrict__ k_w,     // [256] bf16: GemmaRMSNorm weight
    uint16_t*       __restrict__ q_out,
    uint16_t*       __restrict__ k_out,
    int64_t qkv_row,
    int64_t pos_stride,
    int64_t q_head_stride,
    int64_t k_offset,
    int rows, int q_heads, int kv_heads,
    int h_limit, int w_limit,
    float eps
) {
    int total_h = q_heads + kv_heads;
    int wave_g = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total_waves = rows * total_h;
    if (wave_g >= total_waves) return;

    int m = wave_g / total_h;
    int h = wave_g - m * total_h;
    int lane = threadIdx.x & 31;
    bool is_k = (h >= q_heads);
    int head = is_k ? (h - q_heads) : h;

    const uint16_t* qkv_row_p = qkv + (int64_t)m * qkv_row;
    const uint16_t* in_p = is_k ? (qkv_row_p + k_offset + (int64_t)head * 256)
                                : (qkv_row_p + (int64_t)head * q_head_stride);
    const uint16_t* w_p  = is_k ? k_w : q_w;
    uint16_t* out_p      = is_k ? (k_out + (int64_t)m * (kv_heads * 256) + head * 256)
                                : (q_out + (int64_t)m * (q_heads * 256)  + head * 256);

    // Stage 1: Load 8 BF16 elements per lane and apply GemmaRMSNorm (w + 1.0f).
    int col = lane << 3;
    uint4 xv = NT_IN ? c6_nt_load_u4(in_p + col) : *reinterpret_cast<const uint4*>(in_p + col);
    uint4 wv = *reinterpret_cast<const uint4*>(w_p + col);

    const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float a = bf16_to_f32(xu[p] & 0xFFFFu);
        float b = bf16_to_f32(xu[p] >> 16);
        xf[2 * p + 0] = a;
        xf[2 * p + 1] = b;
        sq += a * a + b * b;
    }
    float inv_rms = rsqrtf(c6_wave32_sum_valu(sq) * (1.0f / 256.0f) + eps);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float w0 = bf16_to_f32(wu[p] & 0xFFFFu) + 1.0f;
        float w1 = bf16_to_f32(wu[p] >> 16) + 1.0f;
        xf[2 * p + 0] = xf[2 * p + 0] * inv_rms * w0;
        xf[2 * p + 1] = xf[2 * p + 1] * inv_rms * w1;
    }

    // Stage 2: Partial NeoX RoPE on the first rot=64 dimensions (lanes 0..7 only!).
    // NeoX pairs dim d (in 0..31, lanes 0..3) with dim d+32 (in 32..63, lanes 4..7),
    // which is an exact xor-4 lane exchange (__shfl_xor(..., 4, 32)).
    if (lane < 8) {
        int r_base = (lane & 3) << 3;
        bool is_hi = (lane >= 4);
        float partner[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            partner[i] = __shfl_xor(xf[i], 4, 32);
        }
        if constexpr (!IS_MROPE) {
            // Standard 1D RoPE: vectorized 16-byte cos/sin lookup for position pos[m].
            int64_t p_val = pos[m];
            const uint16_t* cs = cos_sin + p_val * 64;
            uint4 cv = *reinterpret_cast<const uint4*>(cs + r_base);
            uint4 sv = *reinterpret_cast<const uint4*>(cs + 32 + r_base);
            const uint32_t cu[4] = {cv.x, cv.y, cv.z, cv.w};
            const uint32_t su[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c0 = bf16_to_f32(cu[p] & 0xFFFFu), c1 = bf16_to_f32(cu[p] >> 16);
                float s0 = bf16_to_f32(su[p] & 0xFFFFu), s1 = bf16_to_f32(su[p] >> 16);
                if (!is_hi) {
                    xf[2 * p + 0] = xf[2 * p + 0] * c0 - partner[2 * p + 0] * s0;
                    xf[2 * p + 1] = xf[2 * p + 1] * c1 - partner[2 * p + 1] * s1;
                } else {
                    xf[2 * p + 0] = xf[2 * p + 0] * c0 + partner[2 * p + 0] * s0;
                    xf[2 * p + 1] = xf[2 * p + 1] * c1 + partner[2 * p + 1] * s1;
                }
            }
        } else {
            // Interleaved 3D M-RoPE (T, H, W positions in pos[0..2, m]).
            int64_t p0 = pos[0 * pos_stride + m];
            int64_t p1 = pos[1 * pos_stride + m];
            int64_t p2 = pos[2 * pos_stride + m];
            if (p0 == p1 && p1 == p2) {
                // Fast path for pure-text tokens where T == H == W: vectorized 16B cos/sin load.
                const uint16_t* cs = cos_sin + p0 * 64;
                uint4 cv = *reinterpret_cast<const uint4*>(cs + r_base);
                uint4 sv = *reinterpret_cast<const uint4*>(cs + 32 + r_base);
                const uint32_t cu[4] = {cv.x, cv.y, cv.z, cv.w};
                const uint32_t su[4] = {sv.x, sv.y, sv.z, sv.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float c0 = bf16_to_f32(cu[p] & 0xFFFFu), c1 = bf16_to_f32(cu[p] >> 16);
                    float s0 = bf16_to_f32(su[p] & 0xFFFFu), s1 = bf16_to_f32(su[p] >> 16);
                    if (!is_hi) {
                        xf[2 * p + 0] = xf[2 * p + 0] * c0 - partner[2 * p + 0] * s0;
                        xf[2 * p + 1] = xf[2 * p + 1] * c1 - partner[2 * p + 1] * s1;
                    } else {
                        xf[2 * p + 0] = xf[2 * p + 0] * c0 + partner[2 * p + 0] * s0;
                        xf[2 * p + 1] = xf[2 * p + 1] * c1 + partner[2 * p + 1] * s1;
                    }
                }
            } else {
                // Multimodal token: select T/H/W position per frequency d via interleaved (d % 3).
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = r_base + i;
                    int64_t pv = p0;
                    if ((d % 3 == 1) && (d < h_limit)) pv = p1;
                    else if ((d % 3 == 2) && (d < w_limit)) pv = p2;
                    const uint16_t* cs = cos_sin + pv * 64;
                    float c = bf16_to_f32(cs[d]);
                    float s = bf16_to_f32(cs[32 + d]);
                    xf[i] = (!is_hi) ? (xf[i] * c - partner[i] * s) : (xf[i] * c + partner[i] * s);
                }
            }
        }
    }

    // Stage 3: Pack all 256 dims (rotated 0..63 + untouched 64..255) back to BF16.
    uint4 ov;
    ov.x = (uint32_t)f32_to_bf16_rn(xf[0]) | ((uint32_t)f32_to_bf16_rn(xf[1]) << 16);
    ov.y = (uint32_t)f32_to_bf16_rn(xf[2]) | ((uint32_t)f32_to_bf16_rn(xf[3]) << 16);
    ov.z = (uint32_t)f32_to_bf16_rn(xf[4]) | ((uint32_t)f32_to_bf16_rn(xf[5]) << 16);
    ov.w = (uint32_t)f32_to_bf16_rn(xf[6]) | ((uint32_t)f32_to_bf16_rn(xf[7]) << 16);
    if constexpr (NT_OUT) c6_nt_store_u4(out_p + col, ov);
    else *reinterpret_cast<uint4*>(out_p + col) = ov;
}

// ============================================================================
// 8. Fused 5x [M, 5120] BF16 -> [M, 25600] FP8 Rowwise + [M] Scale (0 torch.cat)
// ============================================================================
// Feeds DFlash2's fc input projection during prefill by reading all 5 captured
// target auxiliary hidden states directly via non-temporal loads, keeping them
// in 5 uint4 VGPRs across the rowwise amax reduction, and writing quantized FP8
// straight into Q_out (eliminating a 209 MB BF16 torch.cat copy at M=4096).
__global__ __launch_bounds__(640, 2)
void rdna4_cat5_bf16_to_fp8_rowwise_kernel(
    const uint4* __restrict__ X0,
    const uint4* __restrict__ X1,
    const uint4* __restrict__ X2,
    const uint4* __restrict__ X3,
    const uint4* __restrict__ X4,
    uint2*       __restrict__ Q_out, // [M, 3200] uint2 (25600 fp8)
    float*       __restrict__ Sc_out,
    int M
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x; // 0..639 = exact 5120 / 8 uint4s per input tensor (20 waves)
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    __shared__ float s_wmax[32];
    int64_t row_off = (int64_t)r * 640;

    // Non-temporal reads from the 5 auxiliary hidden tensors preserve L2 for Q_out.
    uint4 v[5];
    v[0] = c6_nt_load_u4(X0 + row_off + tid);
    v[1] = c6_nt_load_u4(X1 + row_off + tid);
    v[2] = c6_nt_load_u4(X2 + row_off + tid);
    v[3] = c6_nt_load_u4(X3 + row_off + tid);
    v[4] = c6_nt_load_u4(X4 + row_off + tid);

    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].x & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].x >> 16)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].y & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].y >> 16)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].z & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].z >> 16)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].w & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v[k].w >> 16)));
    }
    // Cross-wave rowwise amax reduction across all 20 waves.
    amax = c6_wave32_max_valu(amax);
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();

    float rmax = (lane < 20) ? s_wmax[lane] : 0.0f;
    rmax = c6_wave32_max_valu(rmax);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    if (tid == 0) Sc_out[r] = scale;

    // Emit the 5 concatenated slices directly as FP8 into Q_out[r, k*5120 + tid*8].
    uint2* q_row = Q_out + (int64_t)r * 3200;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        q_row[k * 640 + tid] = {
            cvt4_fp8(bf16_to_f32(v[k].x & 0xFFFFu) * inv_s, bf16_to_f32(v[k].x >> 16) * inv_s,
                     bf16_to_f32(v[k].y & 0xFFFFu) * inv_s, bf16_to_f32(v[k].y >> 16) * inv_s),
            cvt4_fp8(bf16_to_f32(v[k].z & 0xFFFFu) * inv_s, bf16_to_f32(v[k].z >> 16) * inv_s,
                     bf16_to_f32(v[k].w & 0xFFFFu) * inv_s, bf16_to_f32(v[k].w >> 16) * inv_s)
        };
    }
}

// ============================================================================
// 9. Fused Standard RMSNorm + BF16->FP8 Rowwise (D=5120, 320 thr x 2 uint4 = 5120)
// ============================================================================
// Used for DFlash2's hidden_norm (standard RMSNorm with weight `w`, NOT Gemma `w+1`).
// 10 waves (320 threads) hold all 5120 BF16 inputs in registers (16 floats/thread)
// across both RMSNorm and FP8 amax reductions, removing the intermediate BF16 tensor.
__global__ __launch_bounds__(320, 4)
void rdna4_rms_bf16_to_fp8_5120_kernel(
    const uint4* __restrict__ X,
    const uint4* __restrict__ W,
    uint2*       __restrict__ Q_out,
    float*       __restrict__ Sc_out,
    int M, float eps
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x; // 0..319 (10 waves, 2 uint4s = 16 elements/thread)
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;

    __shared__ float smem[16];
    const uint4* xr = X + (int64_t)r * 640;
    uint4 x0 = xr[tid], x1 = xr[tid + 320];
    uint4 w0 = W[tid],  w1 = W[tid + 320];

    float xf[16];
    float sq = 0.0f;
    auto unpack8 = [&](uint4 v, int base) {
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = bf16_to_f32(u[p] & 0xFFFFu);
            float b = bf16_to_f32(u[p] >> 16);
            xf[base + 2 * p + 0] = a;
            xf[base + 2 * p + 1] = b;
            sq += a * a + b * b;
        }
    };
    unpack8(x0, 0);
    unpack8(x1, 8);

    // Cross-wave sum-of-squares reduction across 10 waves.
    float wsq = c6_wave32_sum_valu(sq);
    if (lane == 0) smem[wid] = wsq;
    __syncthreads();
    float tot_sq = (lane < 10) ? smem[lane] : 0.0f;
    tot_sq = c6_wave32_sum_valu(tot_sq);
    float inv_rms = rsqrtf(tot_sq * (1.0f / 5120.0f) + eps);

    // Apply standard RMSNorm weight and track local abs-max.
    float amax = 0.0f;
    auto apply_w = [&](uint4 wv, int base) {
        const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = xf[base + 2 * p + 0] * inv_rms * bf16_to_f32(u[p] & 0xFFFFu);
            float b = xf[base + 2 * p + 1] * inv_rms * bf16_to_f32(u[p] >> 16);
            xf[base + 2 * p + 0] = a;
            xf[base + 2 * p + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
    };
    apply_w(w0, 0);
    apply_w(w1, 8);

    // Cross-wave abs-max reduction -> per-row FP8 scale -> coalesced uint2 FP8 writes.
    float wmx = c6_wave32_max_valu(amax);
    if (lane == 0) smem[wid] = wmx;
    __syncthreads();
    float rmax = (lane < 10) ? smem[lane] : 0.0f;
    rmax = c6_wave32_max_valu(rmax);
    float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    if (tid == 0) Sc_out[r] = scale;

    uint2* qr = Q_out + (int64_t)r * 640;
    qr[tid] = {
        cvt4_fp8(xf[0] * inv_s, xf[1] * inv_s, xf[2] * inv_s, xf[3] * inv_s),
        cvt4_fp8(xf[4] * inv_s, xf[5] * inv_s, xf[6] * inv_s, xf[7] * inv_s)
    };
    qr[tid + 320] = {
        cvt4_fp8(xf[8] * inv_s, xf[9] * inv_s, xf[10] * inv_s, xf[11] * inv_s),
        cvt4_fp8(xf[12] * inv_s, xf[13] * inv_s, xf[14] * inv_s, xf[15] * inv_s)
    };
}

extern "C" {

// Host dispatchers for Sections 6-9 (KV zeroer, standalone QK-Norm+RoPE, DFlash2 cat5/rms, conv_seed).
int rdna4_zero_kv_blocks_nt(
    const void* seg_addrs, const void* seg_block_strides, const void* seg_page_sizes,
    const void* block_ids, int n_blocks, int n_segs, hipStream_t s
) {
    if (n_blocks <= 0 || n_segs <= 0) return 0;
    dim3 grid(n_blocks, n_segs, 1);
    rdna4_zero_kv_blocks_nt_kernel<<<grid, 256, 0, s>>>(
        (const uint64_t*)seg_addrs, (const int64_t*)seg_block_strides,
        (const int64_t*)seg_page_sizes, (const int64_t*)block_ids, n_blocks, n_segs
    );
    return static_cast<int>(hipGetLastError());
}

int rdna4_w3f_qk_norm_rope(
    const void* qkv, const void* pos, const void* cs, const void* qw, const void* kw,
    void* q_out, void* k_out, int64_t qkv_row, int64_t pos_stride, int64_t q_hs, int64_t k_off,
    int rows, int qh, int kvh, int sec1, int sec2, float eps, hipStream_t s
) {
    if (rows <= 0 || qh <= 0 || kvh <= 0) return 0;
    if ((qkv_row & 7) != 0 || (q_hs & 7) != 0 || (k_off & 7) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(qkv) & 15) != 0
        || (reinterpret_cast<uintptr_t>(q_out) & 15) != 0
        || (reinterpret_cast<uintptr_t>(k_out) & 15) != 0
        || (reinterpret_cast<uintptr_t>(qw) & 15) != 0
        || (reinterpret_cast<uintptr_t>(kw) & 15) != 0
        || (reinterpret_cast<uintptr_t>(cs) & 15) != 0) return -1;
    int blocks = (rows * (qh + kvh) + 3) >> 2;
    int hl = sec1 * 3, wl = sec2 * 3;
    bool is_mr = (pos_stride > 0);
    bool use_nt = (rows >= 2048);
    #define LQK(MR, NI, NO) rdna4_w3f_qk_norm_rope_kernel<MR, NI, NO><<<blocks, 128, 0, s>>>( \
        (const uint16_t*)qkv, (const int64_t*)pos, (const uint16_t*)cs, (const uint16_t*)qw, (const uint16_t*)kw, \
        (uint16_t*)q_out, (uint16_t*)k_out, qkv_row, pos_stride, q_hs, k_off, rows, qh, kvh, hl, wl, eps)
    if (!is_mr) {
        if (use_nt) LQK(false, true, true);
        else LQK(false, false, false);
    } else {
        if (use_nt) LQK(true, true, true);
        else LQK(true, false, false);
    }
    #undef LQK
    return static_cast<int>(hipGetLastError());
}

int rdna4_cat5_bf16_to_fp8_rowwise(
    const void* x0, const void* x1, const void* x2, const void* x3, const void* x4,
    void* q, void* sc, int M, hipStream_t s
) {
    if (M <= 0) return 0;
    if ((reinterpret_cast<uintptr_t>(x0) & 15) != 0
        || (reinterpret_cast<uintptr_t>(x1) & 15) != 0
        || (reinterpret_cast<uintptr_t>(x2) & 15) != 0
        || (reinterpret_cast<uintptr_t>(x3) & 15) != 0
        || (reinterpret_cast<uintptr_t>(x4) & 15) != 0
        || (reinterpret_cast<uintptr_t>(q) & 7) != 0) return -1;
    rdna4_cat5_bf16_to_fp8_rowwise_kernel<<<M, 640, 0, s>>>(
        (const uint4*)x0, (const uint4*)x1, (const uint4*)x2, (const uint4*)x3, (const uint4*)x4,
        (uint2*)q, (float*)sc, M
    );
    return static_cast<int>(hipGetLastError());
}

int rdna4_rms_bf16_to_fp8_5120(
    const void* x, const void* w, void* q, void* sc, int M, float eps, hipStream_t s
) {
    if (M <= 0) return 0;
    if ((reinterpret_cast<uintptr_t>(x) & 15) != 0
        || (reinterpret_cast<uintptr_t>(w) & 15) != 0
        || (reinterpret_cast<uintptr_t>(q) & 7) != 0) return -1;
    rdna4_rms_bf16_to_fp8_5120_kernel<<<M, 320, 0, s>>>(
        (const uint4*)x, (const uint4*)w, (uint2*)q, (float*)sc, M, eps
    );
    return static_cast<int>(hipGetLastError());
}

int rdna4_gdn_conv_seed_from_x(
    const void* x, int64_t x_stride,
    void* conv_cache, int64_t cs_s0, int64_t cs_s2,
    const void* dst_slots, const void* tok_ends,
    int n_split, int D, hipStream_t s
) {
    if (n_split <= 0 || D <= 0 || (D & 7) != 0 || (x_stride & 7) != 0 || (cs_s0 & 7) != 0 || (cs_s2 & 7) != 0) return -1;
    int vecs = D >> 3;
    int bx = (vecs + 255) / 256;
    if (bx > 32) bx = 32;
    if (bx < 1) bx = 1;
    dim3 grid(bx, n_split);
    rdna4_gdn_conv_seed_from_x_kernel<<<grid, 256, 0, s>>>(
        (const uint16_t*)x, x_stride, (uint16_t*)conv_cache, cs_s0, cs_s2,
        (const int32_t*)dst_slots, (const int32_t*)tok_ends, n_split, D
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// ============================================================================
// 12. Fused QK-Norm + M-RoPE/1D-RoPE + 2x FWHT-128 + KV4t Cache Write (0 LDS)
// ============================================================================
// Fuses Q/K GemmaRMSNorm, interleaved 3D M-RoPE, 2x FWHT-128 Hadamard rotation
// on K, asymmetric 4-bit quantization of K and V, and packed KV4t page writes
// into a single persistent-grid kernel for all 16 full-attention layers (skipping
// separate paiton_kv4_cache_write launches and BF16 K/V intermediate traffic).

// Pure-VALU lane-XOR helpers within each 16-lane half-wave (0 ds_bpermute).
__device__ __forceinline__ float c6_t2_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float c6_t2_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float c6_t2_xor4(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float c6_t2_xor8(float v) {
    int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(iv, iv, 0xFEDCBA98u, 0x76543210u, false, false));
}

// 128-point Sylvester FWHT executed independently on lanes 0..15 (K[0..127]) and
// lanes 16..31 (K[128..255]), spreading KV outliers uniformly before 4-bit quant.
__device__ __forceinline__ void c6_t2_fwht128_16lane(float x[8], int lane) {
    float t0 = x[0] + x[1], t1 = x[0] - x[1];
    float t2 = x[2] + x[3], t3 = x[2] - x[3];
    float t4 = x[4] + x[5], t5 = x[4] - x[5];
    float t6 = x[6] + x[7], t7 = x[6] - x[7];
    float u0 = t0 + t2, u2 = t0 - t2, u1 = t1 + t3, u3 = t1 - t3;
    float u4 = t4 + t6, u6 = t4 - t6, u5 = t5 + t7, u7 = t5 - t7;
    x[0] = u0 + u4; x[4] = u0 - u4;
    x[1] = u1 + u5; x[5] = u1 - u5;
    x[2] = u2 + u6; x[6] = u2 - u6;
    x[3] = u3 + u7; x[7] = u3 - u7;
    float s1 = (lane & 1) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = c6_t2_xor1(x[i]) + s1 * x[i];
    float s2 = (lane & 2) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = c6_t2_xor2(x[i]) + s2 * x[i];
    float s4 = (lane & 4) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = c6_t2_xor4(x[i]) + s4 * x[i];
    float s8 = (lane & 8) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = c6_t2_xor8(x[i]) + s8 * x[i];
}

// Round FP32 UP (ceiling) to unsigned 8-bit floating-point UE5M3 (bias=7) for V scales:
//   - e == 0 (subnormal): value = m / 512  (m in 0..7)
//   - e >  0 (normal):    value = 2^(e - 7) * (1 + m / 8)
// Rounding UP guarantees reconstructed_scale >= ideal_scale so 4-bit values stay in [0..15].
__device__ __forceinline__ uint8_t c6_t2_ceil_ue5m3_b7(float f) {
    if (f <= 0.0f) return 0u;
    uint32_t u = __float_as_uint(f);
    int exp = (int)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp < -6) {
        int m = (int)ceilf(f * 512.0f);
        if (m < 1) m = 1;
        if (m >= 8) return 8u;
        return (uint8_t)m;
    }
    int e_code = exp + 7;
    uint32_t m3 = mant >> 20;
    if (mant & 0xFFFFFu) {
        m3 += 1u;
        if (m3 >= 8u) { m3 = 0u; e_code += 1; }
    }
    if (e_code > 31) return 255u;
    return (uint8_t)((e_code << 3) | m3);
}

// Decode UE5M3 (bias=7) byte back to exact FP32 so quantization uses the exact stored scale.
__device__ __forceinline__ float c6_t2_ue5m3_b7_to_f32(uint32_t b) {
    uint32_t e = b >> 3;
    uint32_t m = b & 7u;
    if (e > 0u) return __uint_as_float(((e + 120u) << 23) | (m << 20));
    return static_cast<float>(m) * (1.0f / 512.0f);
}

// Round positive FP32 UP (ceiling) to IEEE FP16 for K per-token base scale.
__device__ __forceinline__ uint16_t c6_t2_ceil_fp16(float f) {
    if (f <= 0.0f) return 0u;
    _Float16 h = (_Float16)f;
    uint16_t hu;
    __builtin_memcpy(&hu, &h, 2);
    if ((float)h < f && hu < 0x7BFFu) hu += 1u;
    return hu;
}

// Asymmetric unsigned 4-bit packer: quantizes 8 FP32 values into [0..15] using
// (x * inv_sc + zp) and packs them sequentially into 8 nibbles of one uint32.
__device__ __forceinline__ uint32_t c6_t2_pack_8_nibbles(const float x[8], float inv_sc, float zp) {
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = __float2int_rn(x[i] * inv_sc + zp);
        q = max(0, min(15, q));
        pk |= ((uint32_t)q << (i * 4));
    }
    return pk;
}

// Fused QK-Norm + M-RoPE + 2x FWHT-128 + KV4t Cache Write kernel.
// Geometry: persistent grid (<= 1024 blocks) x 128 threads (4 Wave32s/block).
// Each token has 24 Q heads + 4 KV heads = 28 heads = 7 work items of 4 waves
// (grp = 0..5 -> Q heads 0..23; grp = 6 -> KV heads 0..3).
// Preloads q_w and k_w into registers ONCE per block across the persistent loop!
template <bool IS_MROPE, bool USE_NT>
__global__ __launch_bounds__(128, 6)
void rdna4_qk_norm_rope_kv4_write_kernel(
    const uint16_t* __restrict__ qkv,
    const int64_t* __restrict__ pos,
    const uint16_t* __restrict__ cos_sin,
    const uint16_t* __restrict__ q_w,
    const uint16_t* __restrict__ k_w,
    uint16_t* __restrict__ q_out,
    uint8_t* __restrict__ kv_cache,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr,
    int64_t qkv_row, int64_t pos_stride, int64_t q_head_stride,
    int64_t kv_block_stride, int64_t kv_head_stride, int64_t num_blocks,
    int k_offset, int v_offset,
    int M, int sec1, int sec2, float eps, int per_head_scale
) {
    int tid = threadIdx.x;
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    // Preload GemmaRMSNorm weights (w + 1.0f) for both Q and K into VGPRs once per block.
    uint4 qw_u4 = *reinterpret_cast<const uint4*>(q_w + lane * 8);
    uint4 kw_u4 = *reinterpret_cast<const uint4*>(k_w + lane * 8);
    float qw[8], kw[8];
    qw[0] = bf16_to_f32(qw_u4.x & 0xFFFFu) + 1.0f; qw[1] = bf16_to_f32(qw_u4.x >> 16) + 1.0f;
    qw[2] = bf16_to_f32(qw_u4.y & 0xFFFFu) + 1.0f; qw[3] = bf16_to_f32(qw_u4.y >> 16) + 1.0f;
    qw[4] = bf16_to_f32(qw_u4.z & 0xFFFFu) + 1.0f; qw[5] = bf16_to_f32(qw_u4.z >> 16) + 1.0f;
    qw[6] = bf16_to_f32(qw_u4.w & 0xFFFFu) + 1.0f; qw[7] = bf16_to_f32(qw_u4.w >> 16) + 1.0f;
    kw[0] = bf16_to_f32(kw_u4.x & 0xFFFFu) + 1.0f; kw[1] = bf16_to_f32(kw_u4.x >> 16) + 1.0f;
    kw[2] = bf16_to_f32(kw_u4.y & 0xFFFFu) + 1.0f; kw[3] = bf16_to_f32(kw_u4.y >> 16) + 1.0f;
    kw[4] = bf16_to_f32(kw_u4.z & 0xFFFFu) + 1.0f; kw[5] = bf16_to_f32(kw_u4.z >> 16) + 1.0f;
    kw[6] = bf16_to_f32(kw_u4.w & 0xFFFFu) + 1.0f; kw[7] = bf16_to_f32(kw_u4.w >> 16) + 1.0f;

    // Persistent loop over M * 7 four-head work groups (28 heads/token = 24 Q + 4 KV).
    int total_work = M * 7;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int m = work / 7;
        int grp = work - m * 7;
        int head_global = grp * 4 + wid;
        bool is_kv = (head_global >= 24);
        int head = is_kv ? (head_global - 24) : head_global;
        const uint16_t* row_qkv = qkv + (int64_t)m * qkv_row;

        const uint16_t* in_ptr = is_kv ? (row_qkv + k_offset + head * 256)
                                       : (row_qkv + (int64_t)head * q_head_stride);

        // Stage 1: Load 256-dim Q or K head (8 BF16/lane) and apply GemmaRMSNorm.
        uint4 xv;
        if constexpr (USE_NT) {
            typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
            u32x4 t = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(in_ptr + lane * 8));
            xv = make_uint4(t[0], t[1], t[2], t[3]);
        } else {
            xv = *reinterpret_cast<const uint4*>(in_ptr + lane * 8);
        }

        float x[8];
        x[0] = bf16_to_f32(xv.x & 0xFFFFu); x[1] = bf16_to_f32(xv.x >> 16);
        x[2] = bf16_to_f32(xv.y & 0xFFFFu); x[3] = bf16_to_f32(xv.y >> 16);
        x[4] = bf16_to_f32(xv.z & 0xFFFFu); x[5] = bf16_to_f32(xv.z >> 16);
        x[6] = bf16_to_f32(xv.w & 0xFFFFu); x[7] = bf16_to_f32(xv.w >> 16);

        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(x[i], x[i], sq);
        float inv_rms = rsqrtf(c6_wave32_sum_valu(sq) * (1.0f / 256.0f) + eps);

        // Round through BF16 after norm to stay bit-exact with unfused QK-Norm -> RoPE.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float wi = is_kv ? kw[i] : qw[i];
            x[i] = bf16_to_f32(f32_to_bf16_rn(x[i] * inv_rms * wi));
        }

        // Stage 2: Partial NeoX / 3D M-RoPE on dims 0..63 (VALU xor4 pairs lanes 0..3 <-> 4..7).
        float mate[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) mate[i] = c6_t2_xor4(x[i]);

        if (lane < 8) {
            int rbase = (lane & 3) * 8;
            bool is_hi = (lane >= 4);
            int64_t p0 = pos[m];
            int64_t p1 = IS_MROPE ? pos[pos_stride + m] : p0;
            int64_t p2 = IS_MROPE ? pos[2 * pos_stride + m] : p0;
            int h_lim = sec1 * 3;
            int w_lim = sec2 * 3;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = rbase + i;
                int64_t pv = p0;
                if constexpr (IS_MROPE) {
                    int mod3 = d % 3;
                    if (mod3 == 1 && d < h_lim) pv = p1;
                    else if (mod3 == 2 && d < w_lim) pv = p2;
                }
                const uint16_t* cs = cos_sin + pv * 64;
                float c = bf16_to_f32(cs[d]);
                float s = bf16_to_f32(cs[32 + d]);
                float x1 = is_hi ? mate[i] : x[i];
                float x2 = is_hi ? x[i] : mate[i];
                float ro = is_hi ? (x2 * c + x1 * s) : (x1 * c - x2 * s);
                x[i] = bf16_to_f32(f32_to_bf16_rn(ro));
            }
        }

        // Q heads finish immediately by writing BF16 q_out and advancing to next work item.
        if (!is_kv) {
            uint4 out_u4;
            out_u4.x = (uint32_t)f32_to_bf16_rn(x[0]) | ((uint32_t)f32_to_bf16_rn(x[1]) << 16);
            out_u4.y = (uint32_t)f32_to_bf16_rn(x[2]) | ((uint32_t)f32_to_bf16_rn(x[3]) << 16);
            out_u4.z = (uint32_t)f32_to_bf16_rn(x[4]) | ((uint32_t)f32_to_bf16_rn(x[5]) << 16);
            out_u4.w = (uint32_t)f32_to_bf16_rn(x[6]) | ((uint32_t)f32_to_bf16_rn(x[7]) << 16);
            uint16_t* dst = q_out + ((int64_t)m * 24 + head) * 256 + lane * 8;
            if constexpr (USE_NT) {
                typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
                u32x4 t = {out_u4.x, out_u4.y, out_u4.z, out_u4.w};
                __builtin_nontemporal_store(t, reinterpret_cast<u32x4*>(dst));
            } else {
                *reinterpret_cast<uint4*>(dst) = out_u4;
            }
            continue;
        }

        // Stage 3 (KV heads 0..3): Resolve paged KV4t destination slot (16 tokens/block).
        // KV4t page layout per (block, kv_head) (4416 bytes total):
        //   +0..2047:    4-bit K data (16 tokens x 128 B, pre-swizzled for attention loads)
        //   +2048..4095: 4-bit V data (16 tokens x 128 B, linear lane order)
        //   +4096..4127: FP16 K base scales (16 tokens x 2 B)
        //   +4128..4191: 4-bit K zero-points (16 tokens x 4 B = 8 groups of 32 dims)
        //   +4192..4223: 2-bit K sub-group multipliers (16 tokens x 2 B = 8 groups x 2 bits)
        //   +4224..4351: UE5M3 V scales (8 groups x 16 tokens, group-major)
        //   +4352..4415: 4-bit V zero-points (16 tokens x 4 B = 8 groups of 32 dims)
        int64_t slot = slot_mapping[m];
        if (slot < 0) continue;
        int64_t blk = slot >> 4;
        if (blk >= num_blocks) continue;
        int s = (int)(slot & 15);
        uint8_t* page = kv_cache + blk * kv_block_stride + (int64_t)head * kv_head_stride;

        float k_sc_in = (k_scale_ptr != nullptr) ? k_scale_ptr[per_head_scale ? head : 0] : 1.0f;
        float v_sc_in = (v_scale_ptr != nullptr) ? v_scale_ptr[per_head_scale ? head : 0] : 1.0f;
        // Fuse 1/sqrt(128) = 0.08838834764831845f Hadamard normalization into K's static scale.
        float inv_k_scale = (k_sc_in > 0.0f) ? (0.08838834764831845f / k_sc_in) : 0.08838834764831845f;
        float inv_v_scale = (v_sc_in > 0.0f) ? (1.0f / v_sc_in) : 1.0f;

        // Prefetch V head early while executing K's 2x FWHT-128 and 4-bit quantization.
        uint4 vv;
        if constexpr (USE_NT) {
            typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
            u32x4 t = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(row_qkv + v_offset + head * 256 + lane * 8));
            vv = make_uint4(t[0], t[1], t[2], t[3]);
        } else {
            vv = *reinterpret_cast<const uint4*>(row_qkv + v_offset + head * 256 + lane * 8);
        }

        // Stage 3a: 2x FWHT-128 on K (half 0 = K[0..127], half 1 = K[128..255]) + scale.
        c6_t2_fwht128_16lane(x, lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= inv_k_scale;

        // Compute asymmetric [min, max] per 32-element group (4 lanes = 1 DPP quad: xor1 & xor2).
        // Clamping gmin <= 0 <= gmax ensures zero is always representable cleanly.
        float gmin = 0.0f, gmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gmin = fminf(gmin, x[i]);
            gmax = fmaxf(gmax, x[i]);
        }
        gmin = fminf(gmin, c6_t2_xor1(gmin)); gmin = fminf(gmin, c6_t2_xor2(gmin));
        gmax = fmaxf(gmax, c6_t2_xor1(gmax)); gmax = fmaxf(gmax, c6_t2_xor2(gmax));
        float sc_g = (gmax - gmin) * (1.0f / 15.0f);

        // Compress the 8 group scales into 1 FP16 base scale k_sc0 + 8x 2-bit power-of-2
        // sub-group multipliers {0.125, 0.25, 0.5, 1.0} (total 4 bytes/token vs 16 bytes!).
        float max_sc = c6_wave32_max_valu(sc_g);
        uint16_t k_sc0_h = c6_t2_ceil_fp16(max_sc);
        float k_sc0 = (float)(*reinterpret_cast<const _Float16*>(&k_sc0_h));

        uint32_t mul_code = 3u;
        float mul = 1.0f;
        if (k_sc0 > 0.0f) {
            float ratio = sc_g / k_sc0;
            if      (ratio <= 0.125f) { mul_code = 0u; mul = 0.125f; }
            else if (ratio <= 0.25f)  { mul_code = 1u; mul = 0.25f;  }
            else if (ratio <= 0.5f)   { mul_code = 2u; mul = 0.5f;   }
        }
        float k_sc = k_sc0 * mul;
        float inv_k_sc = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        int k_zp = (k_sc > 0.0f) ? max(0, min(15, __float2int_rn(-gmin * inv_k_sc))) : 0;

        // Pack 8 K nibbles and store in KV4t's interleaved even/odd-lane K layout.
        uint32_t k_pk = c6_t2_pack_8_nibbles(x, inv_k_sc, (float)k_zp);
        int k_byte_off = ((l16 & 1) ? 64 : 0) + half * 32 + (l16 >> 1) * 4;
        *reinterpret_cast<uint32_t*>(page + s * 128 + k_byte_off) = k_pk;

        // Pack pairs of 4-bit K zero-points (even/odd groups) and OR all 8x 2-bit mul codes.
        uint32_t k_zp_odd = (uint32_t)__shfl_down(k_zp, 4, 32);
        if ((lane & 7) == 0) {
            int gp = lane >> 3;
            page[4128 + s * 4 + gp] = (uint8_t)((k_zp & 0xFu) | ((k_zp_odd & 0xFu) << 4));
        }
        uint32_t m_bit = ((lane & 3) == 0) ? (mul_code << ((lane >> 2) * 2)) : 0u;
        m_bit |= __shfl_xor(m_bit, 4, 32);
        m_bit |= __shfl_xor(m_bit, 8, 32);
        m_bit |= __shfl_xor(m_bit, 16, 32);
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(page + 4096 + s * 2) = k_sc0_h;
            *reinterpret_cast<uint16_t*>(page + 4192 + s * 2) = (uint16_t)m_bit;
        }

        // Stage 3b: Asymmetric 4-bit V quantization (32-dim groups, UE5M3 scales, no FWHT).
        float v[8];
        v[0] = bf16_to_f32(vv.x & 0xFFFFu) * inv_v_scale; v[1] = bf16_to_f32(vv.x >> 16) * inv_v_scale;
        v[2] = bf16_to_f32(vv.y & 0xFFFFu) * inv_v_scale; v[3] = bf16_to_f32(vv.y >> 16) * inv_v_scale;
        v[4] = bf16_to_f32(vv.z & 0xFFFFu) * inv_v_scale; v[5] = bf16_to_f32(vv.z >> 16) * inv_v_scale;
        v[6] = bf16_to_f32(vv.w & 0xFFFFu) * inv_v_scale; v[7] = bf16_to_f32(vv.w >> 16) * inv_v_scale;

        float vmin = 0.0f, vmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vmin = fminf(vmin, v[i]);
            vmax = fmaxf(vmax, v[i]);
        }
        vmin = fminf(vmin, c6_t2_xor1(vmin)); vmin = fminf(vmin, c6_t2_xor2(vmin));
        vmax = fmaxf(vmax, c6_t2_xor1(vmax)); vmax = fmaxf(vmax, c6_t2_xor2(vmax));
        float v_sc_ideal = (vmax - vmin) * (1.0f / 15.0f);
        uint8_t v_sc_b = c6_t2_ceil_ue5m3_b7(v_sc_ideal);
        float v_sc = c6_t2_ue5m3_b7_to_f32(v_sc_b);
        float inv_v_sc = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
        int v_zp = (v_sc > 0.0f) ? max(0, min(15, __float2int_rn(-vmin * inv_v_sc))) : 0;

        // Write packed 4-bit V nibbles, group-major UE5M3 scales, and packed V zero-points.
        uint32_t v_pk = c6_t2_pack_8_nibbles(v, inv_v_sc, (float)v_zp);
        *reinterpret_cast<uint32_t*>(page + 2048 + s * 128 + lane * 4) = v_pk;

        uint32_t v_zp_odd = (uint32_t)__shfl_down(v_zp, 4, 32);
        if ((lane & 3) == 0) {
            int g = lane >> 2;
            page[4224 + g * 16 + s] = v_sc_b;
        }
        if ((lane & 7) == 0) {
            int gp = lane >> 3;
            page[4352 + s * 4 + gp] = (uint8_t)((v_zp & 0xFu) | ((v_zp_odd & 0xFu) << 4));
        }
    }
}

// ============================================================================
// 13. Sliding-Window 0-LDS GDN Prefill conv_prep (460 GB/s, 1x HBM read of x)
// ============================================================================
// Fuses all GDN prefill pre-recurrence stages into 1 kernel launch:
//   1. 4-tap causal depthwise Conv1D over 10,240 Q/K/V channels using a 0-LDS
//      register sliding window (r0, r1, r2) across 64-token chunks,
//   2. SiLU activation + QK head-128 L2-normalization,
//   3. Chunk-cumulative log-decay g_out (prefix-summed within each 64-token chunk
//      as expected by chunked GDN attention) and sigmoid beta_out,
//   4. Final 3-token conv_state writeback for the last chunk of each sequence.
//
// Grid: dim3(total_chunks, 21), Block: 128 threads (4 Wave32s):
//   - blockIdx.y in 0..19: 20 groups x 4 waves = 80 heads (16 Q + 16 K + 48 V)
//   - blockIdx.y == 20:    48 threads compute chunk-cumulative g_out & beta_out
template <bool USE_NT, bool AB_BF16>
__global__ __launch_bounds__(128, 6)
void rdna4_gdn_conv_prep_kernel(
    const uint16_t* __restrict__ x, int64_t x_stride,
    const uint16_t* __restrict__ conv_w,
    const uint16_t* __restrict__ conv_bias,
    uint16_t* __restrict__ conv_state, int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const int32_t* __restrict__ cache_idx, int64_t cidx_stride,
    const uint8_t* __restrict__ has_init,
    const void* __restrict__ a_ptr, const void* __restrict__ b_ptr, int64_t ab_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint16_t* __restrict__ q_out, uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out,
    float* __restrict__ g_out, float* __restrict__ beta_out,
    const int32_t* __restrict__ cu,
    int num_seqs, int T, int H, int Hg, float sp_thresh
) {
    int chunk_global = blockIdx.x;
    int grp = blockIdx.y;

    // Locate which sequence and 64-token chunk [t_start .. t_start + clen - 1] this block owns.
    int seq = -1, s0 = 0, s1 = 0, t_start = 0, clen = 0, c_acc = 0;
    for (int s = 0; s < num_seqs; ++s) {
        int a0 = cu[s], a1 = cu[s + 1];
        int nch = (a1 - a0 + 63) >> 6;
        if (chunk_global < c_acc + nch) {
            seq = s; s0 = a0; s1 = a1;
            t_start = s0 + ((chunk_global - c_acc) << 6);
            clen = min(64, s1 - t_start);
            break;
        }
        c_acc += nch;
    }
    if (seq < 0 || clen <= 0) return;

    int tid = threadIdx.x;

    // Dedicated Y-group 20: compute chunk-cumulative log-decay g_out and write-gate beta_out
    // for all H=48 heads in parallel (1 thread per head streaming over clen <= 64 tokens).
    if (grp == 20) {
        if (tid < H) {
            int h = tid;
            float neg_exp_A = -__expf(A_log[h]);
            float dtb = dt_bias[h];
            float g_acc = 0.0f;
            for (int t = 0; t < clen; ++t) {
                int tok = t_start + t;
                float av, bv;
                if constexpr (AB_BF16) {
                    av = bf16_to_f32(reinterpret_cast<const uint16_t*>(a_ptr)[(int64_t)tok * ab_stride + h]);
                    bv = bf16_to_f32(reinterpret_cast<const uint16_t*>(b_ptr)[(int64_t)tok * ab_stride + h]);
                } else {
                    av = reinterpret_cast<const float*>(a_ptr)[(int64_t)tok * ab_stride + h];
                    bv = reinterpret_cast<const float*>(b_ptr)[(int64_t)tok * ab_stride + h];
                }
                float spv = ((av + dtb) > sp_thresh) ? (av + dtb) : __logf(1.0f + __expf(av + dtb));
                g_acc += neg_exp_A * spv;
                g_out[(int64_t)tok * H + h] = g_acc;
                beta_out[(int64_t)tok * H + h] = 1.0f / (1.0f + __expf(-bv));
            }
        }
        return;
    }

    // Y-groups 0..19: each Wave32 owns 1 full 128-dim head (32 lanes x 4 contiguous channels).
    int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    int lane = tid & 31;
    int head_global = grp * 4 + wid;
    int ch_base = head_global * 128 + lane * 4;

    // Preload the 4-tap Conv1D weights and bias for this lane's 4 channels into registers.
    float w0[4], w1[4], w2[4], w3[4], bias[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint2 wr = *reinterpret_cast<const uint2*>(conv_w + (ch_base + i) * 4);
        w0[i] = bf16_to_f32(wr.x & 0xFFFFu);
        w1[i] = bf16_to_f32(wr.x >> 16);
        w2[i] = bf16_to_f32(wr.y & 0xFFFFu);
        w3[i] = bf16_to_f32(wr.y >> 16);
        bias[i] = conv_bias ? bf16_to_f32(conv_bias[ch_base + i]) : 0.0f;
    }

    // Seed the 3 causal lag taps (t_start - 3, -2, -1):
    //   - if inside the current sequence (lag_tok >= s0), read directly from x;
    //   - else if continuing a cached prefix (use_init), read from conv_state[cslot];
    //   - else leave as zero (causal zero-padding at sequence start).
    int32_t cslot = cache_idx[(int64_t)seq * cidx_stride];
    bool use_init = (has_init != nullptr) ? (has_init[seq] != 0) : false;
    uint16_t h0_u[4] = {0,0,0,0}, h1_u[4] = {0,0,0,0}, h2_u[4] = {0,0,0,0};

    auto load_lag = [&](int lag_tok, uint16_t dst[4], int cs_lag_idx) {
        if (lag_tok >= s0) {
            uint2 v = *reinterpret_cast<const uint2*>(x + (int64_t)lag_tok * x_stride + ch_base);
            dst[0] = v.x & 0xFFFFu; dst[1] = v.x >> 16;
            dst[2] = v.y & 0xFFFFu; dst[3] = v.y >> 16;
        } else if (use_init && cslot > 0) {
            const uint16_t* csp = conv_state + (int64_t)cslot * cs_s0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = csp[(ch_base + i) * cs_s1 + cs_lag_idx * cs_s2];
        }
    };
    load_lag(t_start - 3, h0_u, 0);
    load_lag(t_start - 2, h1_u, 1);
    load_lag(t_start - 1, h2_u, 2);

    float r0[4], r1[4], r2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r0[i] = bf16_to_f32(h0_u[i]);
        r1[i] = bf16_to_f32(h1_u[i]);
        r2[i] = bf16_to_f32(h2_u[i]);
    }

    // Route head_global to Q (0..15), K (16..31), or V (32..79) output buffers.
    bool is_qk = (head_global < 32);
    uint16_t* dst_base;
    int64_t dst_row_stride;
    if (head_global < 16) {
        dst_base = q_out + head_global * 128 + lane * 4;
        dst_row_stride = (int64_t)Hg * 128;
    } else if (head_global < 32) {
        dst_base = k_out + (head_global - 16) * 128 + lane * 4;
        dst_row_stride = (int64_t)Hg * 128;
    } else {
        dst_base = v_out + (head_global - 32) * 128 + lane * 4;
        dst_row_stride = (int64_t)H * 128;
    }

    // Only single-chunk sequences (s1 - s0 <= 64, i.e. t_start == s0 && t_start + clen == s1)
    // update conv_state in place. Multi-chunk sequences defer their tail commit to
    // rdna4_gdn_conv_save_tail_kernel on the same stream so a short final chunk can
    // never race and overwrite conv_state[cslot] before chunk 0 finishes reading it.
    bool is_last_chunk = (t_start == s0) && (t_start + clen == s1) && (cslot > 0);
    uint16_t last0[4] = {h0_u[0], h0_u[1], h0_u[2], h0_u[3]};
    uint16_t last1[4] = {h1_u[0], h1_u[1], h1_u[2], h1_u[3]};
    uint16_t last2[4] = {h2_u[0], h2_u[1], h2_u[2], h2_u[3]};

    // Sliding-window token loop: reads each x[tok] ONCE, shifts (r0, r1, r2) in registers,
    // computes Conv1D + SiLU (+ L2-norm for Q/K via Wave32 VALU sum), and stores BF16 output.
    for (int t = 0; t < clen; ++t) {
        int tok = t_start + t;
        uint2 xv;
        if constexpr (USE_NT) {
            typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
            u32x2 tmp = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(x + (int64_t)tok * x_stride + ch_base));
            xv = make_uint2(tmp[0], tmp[1]);
        } else {
            xv = *reinterpret_cast<const uint2*>(x + (int64_t)tok * x_stride + ch_base);
        }
        uint16_t u3[4] = {
            (uint16_t)(xv.x & 0xFFFFu), (uint16_t)(xv.x >> 16),
            (uint16_t)(xv.y & 0xFFFFu), (uint16_t)(xv.y >> 16)
        };
        float r3[4], y[4];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r3[i] = bf16_to_f32(u3[i]);
            float acc = fmaf(r0[i], w0[i], fmaf(r1[i], w1[i], fmaf(r2[i], w2[i], fmaf(r3[i], w3[i], bias[i]))));
            y[i] = acc / (1.0f + __expf(-acc));
            sq = fmaf(y[i], y[i], sq);
            r0[i] = r1[i]; r1[i] = r2[i]; r2[i] = r3[i];
        }
        if (is_last_chunk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                last0[i] = last1[i]; last1[i] = last2[i]; last2[i] = u3[i];
            }
        }
        if (is_qk) {
            // Head-128 L2 normalization across the 32 lanes (4 channels/lane = 128).
            float inv_n = rsqrtf(c6_wave32_sum_valu(sq) + 1e-6f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) y[i] *= inv_n;
        }
        uint2 out_u2;
        out_u2.x = (uint32_t)f32_to_bf16_rn(y[0]) | ((uint32_t)f32_to_bf16_rn(y[1]) << 16);
        out_u2.y = (uint32_t)f32_to_bf16_rn(y[2]) | ((uint32_t)f32_to_bf16_rn(y[3]) << 16);
        uint16_t* dst = dst_base + (int64_t)tok * dst_row_stride;
        if constexpr (USE_NT) {
            typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
            u32x2 tv = {out_u2.x, out_u2.y};
            __builtin_nontemporal_store(tv, reinterpret_cast<u32x2*>(dst));
        } else {
            *reinterpret_cast<uint2*>(dst) = out_u2;
        }
    }

    // Commit the final 3 raw input tokens into conv_state for single-chunk sequences.
    if (is_last_chunk) {
        uint16_t* csp = conv_state + (int64_t)cslot * cs_s0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            csp[(ch_base + i) * cs_s1 + 0 * cs_s2] = last0[i];
            csp[(ch_base + i) * cs_s1 + 1 * cs_s2] = last1[i];
            csp[(ch_base + i) * cs_s1 + 2 * cs_s2] = last2[i];
        }
    }
}

// Post-pass to commit the final 3 raw input tokens into conv_state[cslot] for
// multi-chunk sequences (s1 - s0 > 64). Launching this right after
// rdna4_gdn_conv_prep_kernel on the same stream guarantees every chunk-0 block
// has finished reading the prior conv_state before it is overwritten.
__global__ __launch_bounds__(256)
void rdna4_gdn_conv_save_tail_kernel(
    const uint16_t* __restrict__ x, int64_t x_stride,
    uint16_t* __restrict__ conv_state, int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const int32_t* __restrict__ cache_idx, int64_t cidx_stride,
    const int32_t* __restrict__ cu,
    int num_seqs, int D
) {
    int seq = blockIdx.y;
    if (seq >= num_seqs) return;
    int s0 = cu[seq];
    int s1 = cu[seq + 1];
    if (s1 - s0 <= 64) return;
    int32_t cslot = cache_idx[(int64_t)seq * cidx_stride];
    if (cslot <= 0) return;
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= D) return;
    uint16_t* csp = conv_state + (int64_t)cslot * cs_s0 + (int64_t)ch * cs_s1;
    csp[0 * cs_s2] = x[(int64_t)(s1 - 3) * x_stride + ch];
    csp[1 * cs_s2] = x[(int64_t)(s1 - 2) * x_stride + ch];
    csp[2 * cs_s2] = x[(int64_t)(s1 - 1) * x_stride + ch];
}

extern "C" {

// Host dispatcher for fused QK-Norm + M-RoPE + 2x FWHT-128 + KV4t Cache Write.
int rdna4_qk_norm_rope_kv4_write(
    const void* qkv, const void* pos, const void* cos_sin,
    const void* q_w, const void* k_w, void* q_out,
    void* kv_cache, const void* slot_mapping,
    const void* k_scale, const void* v_scale,
    int64_t qkv_row, int64_t pos_stride, int64_t q_head_stride,
    int64_t kv_block_stride, int64_t kv_head_stride, int64_t num_blocks,
    int k_offset, int v_offset,
    int M, int sec1, int sec2, float eps, int per_head_scale,
    hipStream_t stream
) {
    if (M <= 0) return 0;
    if ((reinterpret_cast<uintptr_t>(qkv) & 15) != 0
        || (reinterpret_cast<uintptr_t>(q_out) & 15) != 0
        || (reinterpret_cast<uintptr_t>(q_w) & 15) != 0
        || (reinterpret_cast<uintptr_t>(k_w) & 15) != 0
        || (qkv_row & 7) != 0 || (q_head_stride & 7) != 0) return -1;
    int total_work = M * 7;
    int blocks = (total_work < 1024) ? total_work : 1024;
    bool is_mrope = (pos_stride > 0 && (sec1 > 0 || sec2 > 0));
    bool use_nt = (M >= 512);
    #define LAUNCH_QKKV(MR, NT) rdna4_qk_norm_rope_kv4_write_kernel<MR, NT><<<blocks, 128, 0, stream>>>( \
        (const uint16_t*)qkv, (const int64_t*)pos, (const uint16_t*)cos_sin, \
        (const uint16_t*)q_w, (const uint16_t*)k_w, (uint16_t*)q_out, \
        (uint8_t*)kv_cache, (const int64_t*)slot_mapping, \
        (const float*)k_scale, (const float*)v_scale, \
        qkv_row, pos_stride, q_head_stride, kv_block_stride, kv_head_stride, num_blocks, \
        k_offset, v_offset, M, sec1, sec2, eps, per_head_scale)
    if (is_mrope) {
        if (use_nt) LAUNCH_QKKV(true, true);
        else        LAUNCH_QKKV(true, false);
    } else {
        if (use_nt) LAUNCH_QKKV(false, true);
        else        LAUNCH_QKKV(false, false);
    }
    #undef LAUNCH_QKKV
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for 0-LDS sliding-window GDN prefill conv_prep (NT at T >= 512).
int rdna4_gdn_conv_prep(
    const void* x, int64_t x_stride,
    const void* conv_w, const void* conv_bias,
    void* conv_state, int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const void* cache_idx, int64_t cidx_stride,
    const void* has_init,
    const void* a_ptr, const void* b_ptr, int64_t ab_stride, int ab_is_bf16,
    const void* A_log, const void* dt_bias,
    void* q_out, void* k_out, void* v_out, void* g_out, void* beta_out,
    const void* cu, int total_chunks, int num_seqs, int T, int H, int Hg,
    float sp_thresh, hipStream_t stream
) {
    if (total_chunks <= 0 || T <= 0) return 0;
    if (H != 48 || Hg != 16 || (x_stride & 3) != 0) return -1;
    dim3 grid(total_chunks, 21);
    bool use_nt = (T >= 512);
    #define L_CP(NT, BF) rdna4_gdn_conv_prep_kernel<NT, BF><<<grid, 128, 0, stream>>>( \
        (const uint16_t*)x, x_stride, (const uint16_t*)conv_w, (const uint16_t*)conv_bias, \
        (uint16_t*)conv_state, cs_s0, cs_s1, cs_s2, (const int32_t*)cache_idx, cidx_stride, \
        (const uint8_t*)has_init, a_ptr, b_ptr, ab_stride, (const float*)A_log, (const float*)dt_bias, \
        (uint16_t*)q_out, (uint16_t*)k_out, (uint16_t*)v_out, (float*)g_out, (float*)beta_out, \
        (const int32_t*)cu, num_seqs, T, H, Hg, sp_thresh)
    if (use_nt) {
        if (ab_is_bf16) L_CP(true, true); else L_CP(true, false);
    } else {
        if (ab_is_bf16) L_CP(false, true); else L_CP(false, false);
    }
    #undef L_CP
    // Commit conv_state tails for any multi-chunk sequence (s1 - s0 > 64) after
    // all conv_prep blocks have finished reading prior conv_state.
    if (total_chunks > num_seqs) {
        int D = (Hg * 2 + H) * 128;
        dim3 tail_grid((D + 255) >> 8, num_seqs);
        rdna4_gdn_conv_save_tail_kernel<<<tail_grid, 256, 0, stream>>>(
            (const uint16_t*)x, x_stride,
            (uint16_t*)conv_state, cs_s0, cs_s1, cs_s2,
            (const int32_t*)cache_idx, cidx_stride,
            (const int32_t*)cu, num_seqs, D
        );
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// ============================================================================
// 14. Fused 5x [M, 5120] BF16 -> [M, 25600] Block-128 FP8 + [M, 200] Scale
// ============================================================================
// Decode counterpart to Section 8: eliminates eager torch.cat([5 x (M,5120)])
// and bf16_to_fp8_g128 on every DFlash2 decode step. 1 Wave32 owns 1 group of
// 128 elements (32 lanes x 4 BF16 = 1 uint2 load -> 1 uint32 FP8 store, 0 LDS).
__global__ __launch_bounds__(128, 8)
void rdna4_cat5_bf16_to_fp8_g128_kernel(
    const uint16_t* __restrict__ X0,
    const uint16_t* __restrict__ X1,
    const uint16_t* __restrict__ X2,
    const uint16_t* __restrict__ X3,
    const uint16_t* __restrict__ X4,
    uint8_t* __restrict__ Q_out,
    float* __restrict__ As_out,
    int M
) {
    constexpr int NG = 200; // 25600 / 128 total groups across the 5 concatenated tensors
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= M * NG) return;

    // Map group index g in 0..199 to source tensor src_idx in 0..4 and local group lg in 0..39.
    int m = warp_global / NG;
    int g = warp_global - m * NG;
    int src_idx = g / 40;
    int lg = g - src_idx * 40;
    const uint16_t* Xsrc = (src_idx == 0) ? X0 : ((src_idx == 1) ? X1 : ((src_idx == 2) ? X2 : ((src_idx == 3) ? X3 : X4)));
    int col_local = (lg << 7) + (lane << 2);

    uint2 v = *reinterpret_cast<const uint2*>(Xsrc + (int64_t)m * 5120 + col_local);
    float f0 = bf16_to_f32(v.x & 0xFFFFu);
    float f1 = bf16_to_f32(v.x >> 16);
    float f2 = bf16_to_f32(v.y & 0xFFFFu);
    float f3 = bf16_to_f32(v.y >> 16);

    // Pure-VALU group-128 abs-max reduction -> FP8 scale -> 4-byte coalesced FP8 store.
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = c6_wave32_max_valu(amax);
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;

    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(f0 * inv_sc, -448.0f), 448.0f),
        fminf(fmaxf(f1 * inv_sc, -448.0f), 448.0f), 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(f2 * inv_sc, -448.0f), 448.0f),
        fminf(fmaxf(f3 * inv_sc, -448.0f), 448.0f), pk, true);
    int col_out = (g << 7) + (lane << 2);
    *reinterpret_cast<uint32_t*>(Q_out + (int64_t)m * 25600 + col_out) = pk;
    if (lane == 0) {
        As_out[(int64_t)m * NG + g] = sc;
    }
}

// Host dispatcher for decode 5-way auxiliary hidden concat + group-128 FP8 quant.
extern "C" int rdna4_cat5_bf16_to_fp8_g128(
    const void* x0, const void* x1, const void* x2, const void* x3, const void* x4,
    void* q_out, void* as_out, int M, hipStream_t stream
) {
    if (M <= 0) return 0;
    int blocks = (M * 200 + 3) >> 2;
    rdna4_cat5_bf16_to_fp8_g128_kernel<<<blocks, 128, 0, stream>>>(
        (const uint16_t*)x0, (const uint16_t*)x1, (const uint16_t*)x2,
        (const uint16_t*)x3, (const uint16_t*)x4,
        (uint8_t*)q_out, (float*)as_out, M
    );
    return static_cast<int>(hipGetLastError());
}
