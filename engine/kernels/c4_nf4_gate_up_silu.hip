// =============================================================================
// c4_nf4_gate_up_silu.hip - Wave-Paired NF4-A8 Fused gate_up + SiLU*mul + FP8 Quant
// Target: AMD RDNA4 (gfx1201, Wave32, 0 VGPR/SGPR spills)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// SwiGLU MLP gate_up_proj (5120 -> 34816 = 17408 gate + 17408 up), SiLU*mul,
// and FP8 quantization inside each of the 5 DFlash2 drafter decoder layers
// during decode (M <= 64) and prefill fallback, feeding mlp.down_proj directly.
// Unfused, each drafter MLP layer executes 3 separate launches (15 per step):
// gate_up_proj writing [M, 34816] BF16 to HBM, Triton silu_and_mul writing
// [M, 17408] BF16 to HBM, and bf16_to_fp8_g128 reading it right back to
// quantize inputs for down_proj.
//
// Reading DFlash2's packed NF4 gate_up_proj weights [34816, 5120] in-place
// (gate = tiles 0..1087, up = tiles 1088..2175, 0 MB extra VRAM), this kernel
// collapses all three stages into a single launch:
//   - 16 waves per block (8 gate + 8 up = 128 contiguous output columns = 1
//     exact FP8 quantization group, 136 blocks for H=17408).
//   - Shares X_fp8 in LDS across all 16 waves (halving activation traffic).
//   - Computes silu(gate) * up and per-group-128 FP8 quant in the epilogue,
//     writing Q_fp8 [M, 17408] + As_f32 [M, 136] straight for mlp.down_proj
//     and eliminating 10 launches/step plus both BF16 intermediate buffers.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// Vector typedefs for gfx12 Wave32 FP8 WMMA:
//   - i32x2: 8 packed FP8 E4M3FN elements (2 VGPRs/lane).
//   - f32x8: 8 FP32 accumulator elements per lane in a 16x16 tile.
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

// Fast FP32 SiLU activation (x * sigmoid(x)) using hardware transcendental __expf.
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Unpack 8 symmetric 4-bit NF4 codes (packed in one uint32_t) directly into
// 8 FP8 E4M3FN bytes via two v_perm_b32 LUT lookups + sign-bit ORs.
// Low nibbles of each byte unpack to res[0], high nibbles to res[1].
__device__ __forceinline__ i32x2 unpack_8x_nf4_to_fp8(uint32_t w) {
    constexpr uint32_t LUT_LO = 0x433F392Cu; // {0.375, 1.125, 1.875, 2.75}
    constexpr uint32_t LUT_HI = 0x504C4947u; // {3.75,  4.5,   6.0,   8.0}
    uint32_t lo_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, w & 0x07070707u) | ((w << 4) & 0x80808080u);
    uint32_t hi_fp8 = __builtin_amdgcn_perm(LUT_HI, LUT_LO, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
    return i32x2{static_cast<int>(lo_fp8), static_cast<int>(hi_fp8)};
}


// ============================================================================
// Wave-Paired 16-Wave NF4-A8 Fused gate_up + SiLU*mul + Block-128 FP8 Quant
// ============================================================================
// Architecture:
//   - WAVES = 16 (512 threads/workgroup): waves 0..7 compute 128 contiguous
//     `gate` columns; waves 8..15 compute the paired 128 `up` columns.
//   - Because 128 columns equals ONE exact block-128 FP8 quantization group
//     for the downstream mlp.down_proj, each workgroup owns a completely
//     self-contained output quantization group (136 blocks for H=17408).
//   - Both halves share X_fp8 in LDS, halving global activation loads and
//     avoiding any [M, 34816] or [M, 17408] BF16 HBM round-trips.
template <int M_TILES, bool MULTI_M>
__global__ __launch_bounds__(512, 2)
void nf4a8_gate_up_silu_fp8_kernel(
    const uint4* __restrict__ Wq,    // [2*H/16, K/128, 2, 32] uint4 (gate stacked before up)
    const uint16_t* __restrict__ Sw, // [2*H/16, K/128, 16] uint16 (BF16 weight scales)
    const uint8_t* __restrict__ X,   // [M, K] FP8 E4M3FN
    const float* __restrict__ As,    // [M, K/128] FP32 activation scales
    uint8_t* __restrict__ Q_out,     // [M, H] FP8 E4M3FN output for down_proj
    float* __restrict__ As_out,      // [M, H/128] FP32 output scales for down_proj
    int M,
    int H,                           // 17408 (136 groups of 128)
    int K                            // 5120
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int LDS_STRIDE = 144; // 128B + 16B pad -> 16B aligned ds_load_b128 + 0 bank conflicts
    constexpr int BUF_BYTES = M_PAD * LDS_STRIDE;

    // Union reuses the GEMM activation LDS as the epilogue's [16, 128] FP32
    // activation tile buffer (+4 float padding eliminates 32-bank conflicts
    // when 16 waves read rows of 128 floats for row-wise FP8 quantization).
    __shared__ union {
        uint8_t x_lds[2 * BUF_BYTES];
        float tile_buf[16 * 132];    // 16 rows x 128 cols (+4 pad) = 8.45 KB
    } smem;
    __shared__ float as_lds[2][M_PAD];
    __shared__ float row_amax_lds[16];

    // Partition the 16 waves into gate (0..7) and up (8..15) halves.
    int tid = threadIdx.x;
    int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);   // 0..15
    int is_up = wave_id >> 3; // 0 = gate (waves 0..7), 1 = up (waves 8..15)
    int w_local = wave_id & 7;
    int lane = tid & 31;
    int half = lane >> 4;
    int l16  = lane & 15;

    int m_base = MULTI_M ? (static_cast<int>(blockIdx.y) * M_PAD) : 0;
    int m_rem = M - m_base;
    if (m_rem <= 0) return;
    int m_lim = (m_rem < M_PAD) ? m_rem : M_PAD;

    // Map gate waves to tiles [grp_idx*8 + 0..7] and up waves to the matching
    // offset +h_tiles in the stacked [gate; up] weight tensor (0 extra VRAM).
    int ng = K >> 7;
    int h_tiles = H >> 4;
    int grp_idx = blockIdx.x; // 0..135 (group of 128 cols)
    int n_tile_base = grp_idx * 8 + w_local;
    bool valid_n = (n_tile_base < h_tiles);
    int n_tile_safe = valid_n ? (n_tile_base + is_up * h_tiles) : 0;

    f32x8 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // With 512 threads = 64 rows x 8 uint4 (16B) loads per row, loading an
    // entire [64, 128] FP8 tile requires only ONE pass (X_PASSES = 1) even at M=64.
    int x_col16 = (tid & 7) << 4;
    int x_row0  = tid >> 3; // 0..63
    int lds_rd_col = half * 16;

    const uint8_t* X_blk = X + (int64_t)m_base * K;
    const float* As_blk  = As + (int64_t)m_base * ng;

    // Prologue: load K-group 0 activations into LDS buffer 0 and prefetch weights.
    uint4 w0_cur, w1_cur;
    uint16_t sw_cur = 0;
    {
        if (x_row0 < M_PAD) {
            uint4 v = {0u, 0u, 0u, 0u};
            if (x_row0 < m_lim) v = *reinterpret_cast<const uint4*>(X_blk + (int64_t)x_row0 * K + x_col16);
            *reinterpret_cast<uint4*>(smem.x_lds + x_row0 * LDS_STRIDE + x_col16) = v;
        }
        if (tid < M_PAD) {
            as_lds[0][tid] = (tid < m_lim) ? As_blk[(int64_t)tid * ng] : 0.0f;
        }
        int64_t wg_idx = (int64_t)n_tile_safe * ng;
        w0_cur = nt_load_u4(Wq + (wg_idx * 2 + 0) * 32 + lane);
        w1_cur = nt_load_u4(Wq + (wg_idx * 2 + 1) * 32 + lane);
        sw_cur = Sw[wg_idx * 16 + l16];
    }
    __syncthreads();

    // Main double-buffered K-group loop (128 K elements per iteration).
    int cur_buf = 0;
    for (int g = 0; g < ng; ++g) {
        int nxt_buf = cur_buf ^ 1;
        bool has_nxt = (g + 1 < ng);

        // Issue next K-group weight and activation prefetches into registers
        // so global latency overlaps with current-group WMMA math.
        uint4 x_nxt_reg = {0u, 0u, 0u, 0u};
        float as_nxt_reg = 0.0f;
        uint4 w0_nxt, w1_nxt;
        uint16_t sw_nxt = 0;
        if (has_nxt) {
            int gn = g + 1;
            int64_t wg_idx_n = (int64_t)n_tile_safe * ng + gn;
            w0_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 0) * 32 + lane);
            w1_nxt = nt_load_u4(Wq + (wg_idx_n * 2 + 1) * 32 + lane);
            sw_nxt = Sw[wg_idx_n * 16 + l16];
            if (x_row0 < m_lim) {
                x_nxt_reg = *reinterpret_cast<const uint4*>(X_blk + (int64_t)x_row0 * K + (gn << 7) + x_col16);
            }
            if (tid < M_PAD) {
                as_nxt_reg = (tid < m_lim) ? As_blk[(int64_t)tid * ng + gn] : 0.0f;
            }
        }

        const uint8_t* x_cur_ptr = smem.x_lds + cur_buf * BUF_BYTES;
        float sw_f = __uint_as_float(static_cast<uint32_t>(sw_cur) << 16);

        if constexpr (M_TILES >= 3) {
            // For M=33..64 (3-4 M-tiles), unpacking NF4 weights on-the-fly per
            // WMMA instead of keeping 8 i32x2 vectors live, combined with the
            // asm volatile accumulator pin, drops peak VGPRs from 137 -> 113
            // (12 waves/SIMD, 0 spills, bit-exact).
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint8_t* xr = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                f32x8 gc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                uint4 a;
                a = *reinterpret_cast<const uint4*>(xr + 0);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w0_cur.x), gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w0_cur.y), gc);
                a = *reinterpret_cast<const uint4*>(xr + 32);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w0_cur.z), gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w0_cur.w), gc);
                a = *reinterpret_cast<const uint4*>(xr + 64);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w1_cur.x), gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w1_cur.y), gc);
                a = *reinterpret_cast<const uint4*>(xr + 96);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, unpack_8x_nf4_to_fp8(w1_cur.z), gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, unpack_8x_nf4_to_fp8(w1_cur.w), gc);

                int m_c_base = mt * 16 + (half << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sc = sw_f * as_lds[cur_buf][m_c_base + i];
                    acc[mt][i] += gc[i] * sc;
                }
                float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
                float v4 = acc[mt][4], v5 = acc[mt][5], v6 = acc[mt][6], v7 = acc[mt][7];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                  "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                acc[mt] = {v0, v1, v2, v3, v4, v5, v6, v7};
            }
        } else {
            // For M <= 32 (1-2 M-tiles), VGPR pressure is low, so pre-unpack
            // all 8 weight chunks once and reuse them across both M-tiles.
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
                const uint8_t* xr = x_cur_ptr + (mt * 16 + l16) * LDS_STRIDE + lds_rd_col;
                f32x8 gc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                uint4 a;
                a = *reinterpret_cast<const uint4*>(xr + 0);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b0, gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b1, gc);
                a = *reinterpret_cast<const uint4*>(xr + 32);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b2, gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b3, gc);
                a = *reinterpret_cast<const uint4*>(xr + 64);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b4, gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b5, gc);
                a = *reinterpret_cast<const uint4*>(xr + 96);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.x), static_cast<int>(a.y)}, b6, gc);
                gc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({static_cast<int>(a.z), static_cast<int>(a.w)}, b7, gc);

                int m_c_base = mt * 16 + (half << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sc = sw_f * as_lds[cur_buf][m_c_base + i];
                    acc[mt][i] += gc[i] * sc;
                }
            }
        }

        // Commit prefetched (g + 1) activations into the alternate LDS buffer.
        if (has_nxt) {
            if (x_row0 < M_PAD) {
                *reinterpret_cast<uint4*>(smem.x_lds + nxt_buf * BUF_BYTES + x_row0 * LDS_STRIDE + x_col16) = x_nxt_reg;
            }
            if (tid < M_PAD) {
                as_lds[nxt_buf][tid] = as_nxt_reg;
            }
            w0_cur = w0_nxt; w1_cur = w1_nxt; sw_cur = sw_nxt;
            cur_buf = nxt_buf;
            __syncthreads();
        }
    }

    // Fused SwiGLU + block-128 FP8 quantization epilogue (16 rows = 1 M_TILE at a time):
    //   Step 1: Up waves (8..15) deposit up[16, 128] into smem.tile_buf.
    //   Step 2: Gate waves (0..7) read up, compute silu(gate) * up in FP32, and
    //           overwrite smem.tile_buf with the activated values.
    //   Step 3: All 16 waves pivot to 1-wave-per-row (wave_id = row 0..15).
    //           Each lane reads 4 contiguous floats (32 lanes x 4 = 128 cols),
    //           reduces the row absmax in Wave32, packs 4 FP8 E4M3FN bytes via
    //           cvt_pk_fp8_f32, and issues coalesced 32-bit stores to Q_out
    //           plus one FP32 scale to As_out.
    int col_local = w_local * 16 + l16;
    int r0 = half << 3;
    int h_ng = H >> 7;
    int col_grp_base = grp_idx << 7;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        __syncthreads();
        // Step 1: up waves write their FP32 tile to LDS.
        if (is_up) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.tile_buf[(r0 + i) * 132 + col_local] = acc[mt][i];
            }
        }
        __syncthreads();
        // Step 2: gate waves fuse silu(gate) * up in-place in LDS.
        if (!is_up) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float u = smem.tile_buf[(r0 + i) * 132 + col_local];
                smem.tile_buf[(r0 + i) * 132 + col_local] = silu_f32(acc[mt][i]) * u;
            }
        }
        __syncthreads();

        // Step 3: wave_id (0..15) quantizes row r = wave_id across all 128 cols.
        int mr_local = mt * 16 + wave_id;
        if (mr_local < m_lim) {
            int mr_global = m_base + mr_local;
            const float* arow = smem.tile_buf + wave_id * 132 + (lane << 2);
            float v0 = arow[0], v1 = arow[1], v2 = arow[2], v3 = arow[3];
            // Wave32 butterfly max reduction over 128 elements -> per-group amax.
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            // Map amax to E4M3FN max representable finite value (448.0), floored
            // at 1e-12 to avoid division by zero on all-zero rows.
            float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            float inv_sc = 1.0f / sc;
            // Pack 4 scaled FP32 values into 4 FP8 bytes inside one uint32_t.
            uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                fminf(fmaxf(v0 * inv_sc, -448.0f), 448.0f),
                fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f), 0u, false);
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                fminf(fmaxf(v2 * inv_sc, -448.0f), 448.0f),
                fminf(fmaxf(v3 * inv_sc, -448.0f), 448.0f), pk, true);
            *reinterpret_cast<uint32_t*>(Q_out + (int64_t)mr_global * H + col_grp_base + (lane << 2)) = pk;
            if (lane == 0) {
                As_out[(int64_t)mr_global * h_ng + grp_idx] = sc;
            }
        }
    }
}

extern "C" {

// Host dispatcher for fused NF4-A8 gate_up_proj + SiLU*mul + block-128 FP8 quant.
// Launches H/128 blocks of 512 threads (136 blocks for DFlash2 H=17408), tiling
// across grid.y in 64-row chunks when M > 64.
int rdna4_nf4a8_gate_up_silu_fp8(
    const void* Wq,
    const void* Sw,
    const void* X_fp8,
    const void* As_f32,
    void* Q_out,
    void* As_out,
    int M,
    int H,
    int K,
    hipStream_t stream
) {
    if (M <= 0 || (H & 127) != 0 || (K & 127) != 0) return -1;
    int grid_x = H >> 7; // 128 cols = 1 FP8 quant group per block
    if (M <= 64) {
        int mt = (M + 15) >> 4;
        #define LF(MT) nf4a8_gate_up_silu_fp8_kernel<MT, false><<<grid_x, 512, 0, stream>>>( \
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw), \
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(As_f32), \
            reinterpret_cast<uint8_t*>(Q_out), reinterpret_cast<float*>(As_out), M, H, K)
        if (mt == 1) LF(1);
        else if (mt == 2) LF(2);
        else if (mt == 3) LF(3);
        else LF(4);
        #undef LF
    } else {
        dim3 grid(grid_x, (M + 63) >> 6, 1);
        nf4a8_gate_up_silu_fp8_kernel<4, true><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(Wq), reinterpret_cast<const uint16_t*>(Sw),
            reinterpret_cast<const uint8_t*>(X_fp8), reinterpret_cast<const float*>(As_f32),
            reinterpret_cast<uint8_t*>(Q_out), reinterpret_cast<float*>(As_out), M, H, K);
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
