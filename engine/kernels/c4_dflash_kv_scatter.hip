// =============================================================================
// c4_dflash_kv_scatter.hip - Fused Context K-Norm + NeoX RoPE + KV-Cache Scatter
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Replaces DFlashQwen3Model.precompute_and_store_context_kv on every decode
// and prefill step right after projecting target hidden states through
// _fused_kv_weight (5120 -> 10240 = 5 drafter layers x K/V x 8 heads x 128).
// By default, vLLM runs 9 separate eager ops to populate the 5 drafter KV
// caches: a full [num_ctx, 10240] permute().contiguous() transpose copy,
// RMSNorm on K, positions.repeat(5), rotary_embedding, and 5 Triton
// reshape_and_cache launches, doing wasted work on rejected draft tokens whose
// slot is PAD_SLOT_ID (-1).
//
// All 9 ops are fused into one (num_ctx, 5, 8) Wave32 kernel (~6 to 9 us, zero
// intermediate allocations):
//   - Workgroups exit immediately when slot < 0 (PAD_SLOT_ID rejected tokens).
//   - Head_dim=128 maps to 4 elements/lane (t, t+32, t+64, t+96), so NeoX
//     RoPE pairs (t, t+64) and (t+32, t+96) are lane-private (zero shuffles).
//   - rdna4_dflash_kv_norm_rope_cache_ex handles decode (M <= 64) with native
//     int32/int64 position and slot indexing.
//   - rdna4_dflash_kv_norm_rope_cache_scaled handles prefill (M > 64), fusing
//     post-FP8-GEMM row/column rescaling directly before K-Norm, RoPE, and FP8
//     cache scatter to eliminate a full [M, 10240] BF16 rescale pass.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Reinterpret BF16 bit pattern in the upper 16 bits of FP32 (exact for finite BF16).
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// IEEE-754 round-to-nearest-even (RNE) conversion from FP32 to BF16.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Clamp to E4M3FN finite range [-448, +448] and convert one FP32 value to
// hardware FP8 E4M3FN via RDNA4's `v_cvt_pk_fp8_f32` instruction.
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    float c = fminf(fmaxf(x, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0u, false);
    return static_cast<uint8_t>(pk & 0xFFu);
}

// Descriptor passed by value in kernel arguments (constant SGPRs) holding
// per-layer KV-cache base pointers, scales, slot mappings, and tensor strides
// for all 5 DFlash2 drafter layers - eliminating host-to-device metadata copies.
struct DFlashKvLayerDesc {
    uint64_t k_cache_ptrs[5];
    uint64_t v_cache_ptrs[5];
    uint64_t k_scale_ptrs[5];
    uint64_t v_scale_ptrs[5];
    uint64_t slot_ptrs[5];
    int64_t  k_s_blk[5];
    int64_t  k_s_off[5];
    int64_t  k_s_head[5];
    int64_t  v_s_blk[5];
    int64_t  v_s_off[5];
    int64_t  v_s_head[5];
    int      block_size;
    int      is_fp8; // 1 = fp8_e4m3fn (1B), 0 = bf16 (2B)
    int      pos_is_i32;
    int      slot_is_i32;
};

// ============================================================================
// Fused Context K-RMSNorm + NeoX RoPE + Paged KV-Cache Scatter (5 layers x 8 heads)
// ============================================================================
// Grid:  (num_ctx, 5 layers, 8 KV heads)
// Block: 32 threads (1 Wave32 per (context_token, layer, kv_head)).
//
// Key design choices:
//   - Immediate early exit when `slot < 0` (PAD_SLOT_ID), skipping rejected
//     speculative draft tokens with almost zero cost.
//   - Strided lane ownership: lane `t` (0..31) owns head indices {t, t+32, t+64, t+96}.
//     Because NeoX RoPE rotates pairs (i, i + 64), BOTH pairs (t, t+64) and
//     (t+32, t+96) stay completely lane-private inside registers (0 shuffles!).
//   - When APPLY_SCALE=true (prefill M > 64), fuses post-FP8-GEMM row/column
//     rescaling (`x_scale[ctx] * scale_mul * w_scale[col]`) directly in registers,
//     eliminating a full [M, 10240] BF16 rescale pass.
template <bool APPLY_SCALE>
__global__ __launch_bounds__(32, 16)
void dflash_kv_norm_rope_cache_kernel(
    const uint16_t* __restrict__ all_kv_flat, // [num_ctx, 5 * 2 * 8 * 128] = [num_ctx, 10240] BF16
    const uint16_t* __restrict__ k_norm_w,    // [5, 128] BF16 per-layer K-RMSNorm weights
    const void*     __restrict__ positions,   // [num_ctx] int64 or int32 rotary positions
    const uint16_t* __restrict__ cos_sin,     // [max_pos, 128] BF16 (0..63=cos, 64..127=sin)
    const float*    __restrict__ x_scale,     // [num_ctx] FP32 (used when APPLY_SCALE=true)
    const float*    __restrict__ w_scale,     // [10240] FP32 (used when APPLY_SCALE=true)
    float scale_mul,
    DFlashKvLayerDesc desc,
    int max_pos,
    float eps
) {
    const int ctx = blockIdx.x;
    const int layer = blockIdx.y; // 0..4
    const int head = blockIdx.z;  // 0..7
    const int t = threadIdx.x;    // 0..31

    // Fast skip for unpopulated layers or rejected draft tokens (PAD_SLOT_ID == -1).
    if (desc.slot_ptrs[layer] == 0) return;
    int64_t slot = desc.slot_is_i32
        ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(desc.slot_ptrs[layer])[ctx])
        : reinterpret_cast<const int64_t*>(desc.slot_ptrs[layer])[ctx];
    if (slot < 0) return; // PAD_SLOT_ID (rejected draft token -> skip)

    // Load and clamp this context token's rotary position index.
    int64_t pos = desc.pos_is_i32
        ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[ctx])
        : reinterpret_cast<const int64_t*>(positions)[ctx];
    if (pos < 0) pos = 0;
    if (pos >= max_pos) pos = max_pos - 1;

    // Locate K and V slices inside the flat fused_kv output [num_ctx, 5, 2(K/V), 8, 128].
    // Each layer occupies 2048 elements: 1024 K (8x128) followed by 1024 V (8x128).
    const int col_k = layer * 2048 + head * 128;
    const int col_v = col_k + 1024;
    const int64_t row_base = (int64_t)ctx * 10240;
    const uint16_t* k_in = all_kv_flat + row_base + col_k;
    const uint16_t* v_in = all_kv_flat + row_base + col_v;

    // Lane t loads {t, t+32, t+64, t+96} (4 coalesced 32-lane transactions across
    // the 128-dim head), keeping NeoX pairs (t, t+64) and (t+32, t+96) lane-private.
    float k0 = bf16_to_f32(k_in[t]);
    float k1 = bf16_to_f32(k_in[t + 32]);
    float k2 = bf16_to_f32(k_in[t + 64]);
    float k3 = bf16_to_f32(k_in[t + 96]);
    float xs = 1.0f;
    if constexpr (APPLY_SCALE) {
        // Fuse prefill post-FP8-GEMM rescaling with BF16 rounding to match unfused path.
        xs = x_scale[ctx] * scale_mul;
        const float* wk = w_scale + col_k;
        k0 = bf16_to_f32(f32_to_bf16_rn(k0 * (xs * wk[t])));
        k1 = bf16_to_f32(f32_to_bf16_rn(k1 * (xs * wk[t + 32])));
        k2 = bf16_to_f32(f32_to_bf16_rn(k2 * (xs * wk[t + 64])));
        k3 = bf16_to_f32(f32_to_bf16_rn(k3 * (xs * wk[t + 96])));
    }

    // Wave32 butterfly RMSNorm reduction over all 128 head elements (0 LDS).
    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    sq += __shfl_xor(sq, 16, 32);
    sq += __shfl_xor(sq, 8, 32);
    sq += __shfl_xor(sq, 4, 32);
    sq += __shfl_xor(sq, 2, 32);
    sq += __shfl_xor(sq, 1, 32);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    // Apply per-layer K-RMSNorm weight and round to BF16 to match unfused ops.rms_norm.
    const uint16_t* kw = k_norm_w + layer * 128;
    float n0 = bf16_to_f32(f32_to_bf16_rn(k0 * inv_rms * bf16_to_f32(kw[t])));
    float n1 = bf16_to_f32(f32_to_bf16_rn(k1 * inv_rms * bf16_to_f32(kw[t + 32])));
    float n2 = bf16_to_f32(f32_to_bf16_rn(k2 * inv_rms * bf16_to_f32(kw[t + 64])));
    float n3 = bf16_to_f32(f32_to_bf16_rn(k3 * inv_rms * bf16_to_f32(kw[t + 96])));

    // Lane-private NeoX RoPE on pairs (t, t+64) and (t+32, t+96), rounded to
    // BF16 to match unfused ops.rotary_embedding before optional FP8 quantization.
    const uint16_t* cs = cos_sin + pos * 128;
    float c0 = bf16_to_f32(cs[t]);
    float s0 = bf16_to_f32(cs[t + 64]);
    float c1 = bf16_to_f32(cs[t + 32]);
    float s1 = bf16_to_f32(cs[t + 96]);

    uint16_t r0_b = f32_to_bf16_rn(n0 * c0 - n2 * s0);
    uint16_t r2_b = f32_to_bf16_rn(n2 * c0 + n0 * s0);
    uint16_t r1_b = f32_to_bf16_rn(n1 * c1 - n3 * s1);
    uint16_t r3_b = f32_to_bf16_rn(n3 * c1 + n1 * s1);
    float r0 = bf16_to_f32(r0_b);
    float r1 = bf16_to_f32(r1_b);
    float r2 = bf16_to_f32(r2_b);
    float r3 = bf16_to_f32(r3_b);

    // Load V head elements (no RMSNorm or RoPE; apply optional prefill scale only).
    float v0 = bf16_to_f32(v_in[t]);
    float v1 = bf16_to_f32(v_in[t + 32]);
    float v2 = bf16_to_f32(v_in[t + 64]);
    float v3 = bf16_to_f32(v_in[t + 96]);
    if constexpr (APPLY_SCALE) {
        const float* wv = w_scale + col_v;
        v0 = bf16_to_f32(f32_to_bf16_rn(v0 * (xs * wv[t])));
        v1 = bf16_to_f32(f32_to_bf16_rn(v1 * (xs * wv[t + 32])));
        v2 = bf16_to_f32(f32_to_bf16_rn(v2 * (xs * wv[t + 64])));
        v3 = bf16_to_f32(f32_to_bf16_rn(v3 * (xs * wv[t + 96])));
    }

    // Translate flat KV slot index into paged (block, offset_in_block) coordinates.
    int64_t blk = slot / desc.block_size;
    int64_t off = slot - blk * desc.block_size;

    int64_t k_dst_off = blk * desc.k_s_blk[layer] + off * desc.k_s_off[layer] + (int64_t)head * desc.k_s_head[layer];
    int64_t v_dst_off = blk * desc.v_s_blk[layer] + off * desc.v_s_off[layer] + (int64_t)head * desc.v_s_head[layer];

    // Scatter K and V directly into this layer's paged KV cache (FP8 E4M3FN or BF16).
    if (desc.is_fp8) {
        float k_inv_s = 1.0f / (*reinterpret_cast<const float*>(desc.k_scale_ptrs[layer]));
        float v_inv_s = 1.0f / (*reinterpret_cast<const float*>(desc.v_scale_ptrs[layer]));
        uint8_t* kc = reinterpret_cast<uint8_t*>(desc.k_cache_ptrs[layer]) + k_dst_off;
        uint8_t* vc = reinterpret_cast<uint8_t*>(desc.v_cache_ptrs[layer]) + v_dst_off;
        kc[t]      = f32_to_fp8_e4m3fn(r0 * k_inv_s);
        kc[t + 32] = f32_to_fp8_e4m3fn(r1 * k_inv_s);
        kc[t + 64] = f32_to_fp8_e4m3fn(r2 * k_inv_s);
        kc[t + 96] = f32_to_fp8_e4m3fn(r3 * k_inv_s);
        vc[t]      = f32_to_fp8_e4m3fn(v0 * v_inv_s);
        vc[t + 32] = f32_to_fp8_e4m3fn(v1 * v_inv_s);
        vc[t + 64] = f32_to_fp8_e4m3fn(v2 * v_inv_s);
        vc[t + 96] = f32_to_fp8_e4m3fn(v3 * v_inv_s);
    } else {
        uint16_t* kc = reinterpret_cast<uint16_t*>(desc.k_cache_ptrs[layer]) + k_dst_off;
        uint16_t* vc = reinterpret_cast<uint16_t*>(desc.v_cache_ptrs[layer]) + v_dst_off;
        kc[t]      = f32_to_bf16_rn(r0);
        kc[t + 32] = f32_to_bf16_rn(r1);
        kc[t + 64] = f32_to_bf16_rn(r2);
        kc[t + 96] = f32_to_bf16_rn(r3);
        vc[t]      = f32_to_bf16_rn(v0);
        vc[t + 32] = f32_to_bf16_rn(v1);
        vc[t + 64] = f32_to_bf16_rn(v2);
        vc[t + 96] = f32_to_bf16_rn(v3);
    }
}

extern "C" {

// Host dispatcher for decode (M <= 64): packs 5-layer KV cache metadata into a
// by-value descriptor and launches (num_ctx, 5, 8) Wave32 workgroups.
int rdna4_dflash_kv_norm_rope_cache_ex(
    const void* all_kv_flat,
    const void* k_norm_w,
    const void* positions,
    const void* cos_sin,
    const uint64_t* k_cache_ptrs,
    const uint64_t* v_cache_ptrs,
    const uint64_t* k_scale_ptrs,
    const uint64_t* v_scale_ptrs,
    const uint64_t* slot_ptrs,
    const int64_t* k_s_blk,
    const int64_t* k_s_off,
    const int64_t* k_s_head,
    const int64_t* v_s_blk,
    const int64_t* v_s_off,
    const int64_t* v_s_head,
    int num_ctx,
    int max_pos,
    int block_size,
    int is_fp8,
    int pos_is_i32,
    int slot_is_i32,
    float eps,
    hipStream_t stream
) {
    if (num_ctx <= 0 || block_size <= 0) return 0;
    DFlashKvLayerDesc desc;
    for (int i = 0; i < 5; ++i) {
        desc.k_cache_ptrs[i] = k_cache_ptrs[i];
        desc.v_cache_ptrs[i] = v_cache_ptrs[i];
        desc.k_scale_ptrs[i] = k_scale_ptrs[i];
        desc.v_scale_ptrs[i] = v_scale_ptrs[i];
        desc.slot_ptrs[i]    = slot_ptrs[i];
        desc.k_s_blk[i]      = k_s_blk[i];
        desc.k_s_off[i]      = k_s_off[i];
        desc.k_s_head[i]     = k_s_head[i];
        desc.v_s_blk[i]      = v_s_blk[i];
        desc.v_s_off[i]      = v_s_off[i];
        desc.v_s_head[i]     = v_s_head[i];
    }
    desc.block_size  = block_size;
    desc.is_fp8      = is_fp8;
    desc.pos_is_i32  = pos_is_i32;
    desc.slot_is_i32 = slot_is_i32;

    dim3 grid(num_ctx, 5, 8);
    dflash_kv_norm_rope_cache_kernel<false><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(all_kv_flat),
        reinterpret_cast<const uint16_t*>(k_norm_w),
        positions,
        reinterpret_cast<const uint16_t*>(cos_sin),
        nullptr,
        nullptr,
        1.0f,
        desc,
        max_pos,
        eps
    );
    return static_cast<int>(hipGetLastError());
}

// Host dispatcher for prefill (M > 64): enables APPLY_SCALE=true to fuse
// per-row/per-column FP8-GEMM rescaling right before K-Norm, RoPE, and scatter.
int rdna4_dflash_kv_norm_rope_cache_scaled(
    const void* all_kv_flat,
    const void* k_norm_w,
    const void* positions,
    const void* cos_sin,
    const void* x_scale,
    const void* w_scale,
    float scale_mul,
    const uint64_t* k_cache_ptrs,
    const uint64_t* v_cache_ptrs,
    const uint64_t* k_scale_ptrs,
    const uint64_t* v_scale_ptrs,
    const uint64_t* slot_ptrs,
    const int64_t* k_s_blk,
    const int64_t* k_s_off,
    const int64_t* k_s_head,
    const int64_t* v_s_blk,
    const int64_t* v_s_off,
    const int64_t* v_s_head,
    int num_ctx,
    int max_pos,
    int block_size,
    int is_fp8,
    int pos_is_i32,
    int slot_is_i32,
    float eps,
    hipStream_t stream
) {
    if (num_ctx <= 0 || block_size <= 0) return 0;
    DFlashKvLayerDesc desc;
    for (int i = 0; i < 5; ++i) {
        desc.k_cache_ptrs[i] = k_cache_ptrs[i];
        desc.v_cache_ptrs[i] = v_cache_ptrs[i];
        desc.k_scale_ptrs[i] = k_scale_ptrs[i];
        desc.v_scale_ptrs[i] = v_scale_ptrs[i];
        desc.slot_ptrs[i]    = slot_ptrs[i];
        desc.k_s_blk[i]      = k_s_blk[i];
        desc.k_s_off[i]      = k_s_off[i];
        desc.k_s_head[i]     = k_s_head[i];
        desc.v_s_blk[i]      = v_s_blk[i];
        desc.v_s_off[i]      = v_s_off[i];
        desc.v_s_head[i]     = v_s_head[i];
    }
    desc.block_size  = block_size;
    desc.is_fp8      = is_fp8;
    desc.pos_is_i32  = pos_is_i32;
    desc.slot_is_i32 = slot_is_i32;

    dim3 grid(num_ctx, 5, 8);
    dflash_kv_norm_rope_cache_kernel<true><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(all_kv_flat),
        reinterpret_cast<const uint16_t*>(k_norm_w),
        positions,
        reinterpret_cast<const uint16_t*>(cos_sin),
        reinterpret_cast<const float*>(x_scale),
        reinterpret_cast<const float*>(w_scale),
        scale_mul,
        desc,
        max_pos,
        eps
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
