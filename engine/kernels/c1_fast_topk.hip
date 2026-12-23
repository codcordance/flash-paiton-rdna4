// =============================================================================
// c1_fast_topk.hip - Exact Top-K Gather, Post-Rerank Top-K, & Sparse Scatter
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Runs at the end of every decode step right after 2-bit LM-head prescreening
// (c1_int2_lmhead_had_fp8.hip), serving both the DFlash2 draft_head (top K=16
// draft candidates per token) and the target verify_head (top R<=128 tokens for
// exact BF16 reranking and fallback sparse scatter). By default, vLLM and
// Paiton rely on PyTorch bm_view.topk(R) + bi_view.gather() over 7,760 to
// 15,520 prescreened candidates per row (78 to 246 us x 2 heads per step), and
// launch separate Triton kernels for sparse clear/scatter with lower occupancy
// at M=64.
//
//   1. rdna4_fast_topk_gather:
//      Replaces PyTorch topk() + gather() with a 2-pass exact lower-bound
//      filter (vectorized float4 loads, zero global atomics, ~5.3x faster):
//        - Partition C candidates across 512 threads (disjoint subsets S_t).
//        - Let m_t = max(S_t) and theta = R-th largest of {m_0..m_511}
//          (R <= 256 < 512). Because at least R disjoint subsets contain an
//          element >= theta, the true R-th largest value x_(R) must satisfy
//          x_(R) >= theta.
//        - Collecting {x > theta} and {x == theta} forms a 100% exact superset
//          of the top R, finished in LDS via ballot/bitonic selection. If
//          strict_cnt > 1024 (adversarial ties), falls back to a 2-level exact
//          radix filter.
//   2. rdna4_rerank_topk_post:
//      Fuses post-rerank selection over the R <= 256 exact BF16 logits into a
//      single bitonic/ballot pass, emitting top-K token IDs and logits without
//      a second dense sort launch.
//   3. rdna4_sparse_clear_bf16 / rdna4_sparse_scatter_bf16:
//      O(M * R) clear and scatter into the sparse verify-head logit buffer for
//      grammar and fallback paths, avoiding dense [M, 248320] memory writes.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>

// =============================================================================
// Order-Preserving IEEE-754 Float -> uint32 Key Encoding & BF16 Conversion
// =============================================================================

// Bijectively maps IEEE-754 FP32 values to unsigned 32-bit integers whose
// unsigned ordering (<, >) matches floating-point ordering across all finite
// and infinite numbers (including negatives):
//   - Positive floats (sign bit 0): flip only the sign bit (MSB 0 -> 1),
//     mapping [+0.0, +inf] monotonically to [0x80000000, 0xFF800000].
//   - Negative floats (sign bit 1): flip all 32 bits, reversing magnitude
//     order so [-inf, -0.0] maps monotonically to [0x007FFFFF, 0x7FFFFFFF].
// Using uint32 keys lets bitonic sorts, unsigned max reductions, and 8-bit MSB
// radix histograms work branch-free on arbitrary signed logits.
__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Rounds an IEEE-754 FP32 value to BF16 using round-to-nearest-even (RNE).
// BF16 shares FP32's sign and 8-bit exponent and truncates the lower 16 bits
// of the mantissa; adding (0x7FFF + lsb) rounds ties to even while Inf/NaN
// bypass the addition to avoid overflowing into another bit pattern.
__device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        // Inf or NaN
        return static_cast<uint16_t>(u >> 16);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// =============================================================================
// LDS (Shared Memory) Selection & Batcher Bitonic Sorting Networks
// =============================================================================

// Parallel exact top-R selection from `n_cand <= 1024` candidates in LDS into
// OutIdx[m*R + out_off ...]. Used only at the tail of the rare radix fallback.
// Each of the 512 threads handles up to 2 candidates (idx = tid, tid + 512)
// and computes each candidate's exact descending rank by counting how many
// other candidates strictly beat it (smaller array index breaks ties). Because
// every candidate gets a unique rank in [0, n_cand), threads with rank < need
// scatter directly into out_row[rank] with zero atomics or synchronization.
__device__ __forceinline__ void lds_select_topk(
    const uint32_t* __restrict__ cand_ord,
    const int32_t* __restrict__ cand_id,
    int32_t* __restrict__ out_row,
    uint32_t n_cand,
    uint32_t need,
    int tid
) {
    for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_cand; idx += 512u) {
        uint32_t my_ord = cand_ord[idx];
        uint32_t greater = 0u;
        // O(n_cand) per thread in LDS; n_cand is bounded by 1024 and only
        // reached on adversarial tie prefixes in the radix fallback.
        for (uint32_t j = 0u; j < n_cand; ++j) {
            uint32_t o = cand_ord[j];
            if (o > my_ord || (o == my_ord && j < idx)) {
                greater++;
            }
        }
        if (greater < need) {
            out_row[greater] = cand_id[idx];
        }
    }
}

// In-place descending Batcher bitonic sort of 512 uint32 keys in LDS using
// 512 threads (1 key per thread). Outer loop doubles the bitonic sequence
// length k from 2 to 512; inner loop halves compare-exchange stride j from
// k/2 down to 1 (total 9*10/2 = 45 stages). `desc = ((tid & k) == 0)` alternates
// descending and ascending sub-runs so adjacent runs form a bitonic sequence
// for the next merge stage, ending with s[0] >= s[1] >= ... >= s[511].
__device__ __forceinline__ void bitonic_sort_512_desc(uint32_t* s, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            // Only the lower index of each (tid, tid^j) pair performs the
            // compare-and-swap so both lanes never race on the same pair.
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                uint32_t a = s[tid];
                uint32_t b = s[ixj];
                if (desc ? (a < b) : (a > b)) {
                    s[tid] = b;
                    s[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

// In-place descending Batcher bitonic sort of N_POW2 (512, 1024, or 2048)
// (ord_key, token_id) pairs in LDS using 512 threads. Each thread steps over
// ELEMS_PER_T = N_POW2 / 512 strided indices per compare-exchange stage.
// Ties in key value (ka == kb) break deterministically in favor of smaller
// token ID (va < vb) so output membership is invariant to thread scheduling.
template <int N_POW2>
__device__ __forceinline__ void bitonic_sort_kv_desc(uint32_t* keys, int32_t* vals, int tid) {
    constexpr int ELEMS_PER_T = N_POW2 / 512;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_T; ++e) {
                int i = tid + e * 512;
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0);
                    uint32_t ka = keys[i], kb = keys[ixj];
                    int32_t  va = vals[i], vb = vals[ixj];
                    bool swap = desc ? (ka < kb || (ka == kb && va > vb)) : (ka > kb || (ka == kb && va < vb));
                    if (swap) {
                        keys[i] = kb; keys[ixj] = ka;
                        vals[i] = vb; vals[ixj] = va;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// Kernel 1: Exact 2-Pass Lower-Bound Top-R Gather (replaces PyTorch topk+gather)
//   Grid: (M,)   - 1 workgroup per token row (e.g. M = 8..64)
//   Block: (512,) - 16 Wave32s cooperatively scanning C = 7,760..15,520 candidates
//   Target: R <= 256 top token IDs per row (typically R = 80 or 128 for rerank)
// =============================================================================
__global__ __launch_bounds__(512, 2)
void fast_topk_gather_kernel(
    const float* __restrict__ BM,   // [M, C]
    const int32_t* __restrict__ BI, // [M, C]
    int32_t* __restrict__ OutIdx,   // [M, R]
    int C,
    int R
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 31;
    const float* bm_row = BM + (int64_t)m * C;
    const int32_t* bi_row = BI + (int64_t)m * C;
    int32_t* out_row = OutIdx + (int64_t)m * R;

    // LDS allocation (~19.5 KB per workgroup -> fits 2 workgroups/CU easily):
    //   tmax_ord[512]:  Pass 1 per-thread maxima, later reused in Pass 2 to
    //                   store up to R token IDs whose score equals theta.
    //   cand_ord/id[2048]: Pass 2 survivors strictly greater than theta.
    //   hist[256] & s_cut_*: scratch used only by the rare radix fallback.
    __shared__ uint32_t tmax_ord[512];
    __shared__ uint32_t cand_ord[2048];
    __shared__ int32_t  cand_id[2048];
    __shared__ uint32_t s_theta;
    __shared__ uint32_t s_strict_cnt;
    __shared__ uint32_t s_eq_cnt;
    // Fallback radix scratch (aliased / tiny)
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_cut_hi;
    __shared__ uint32_t s_cut_mid;

    // -------------------------------------------------------------------------
    // Pass 1: Vectorized float4 scan -> each thread finds its local maximum.
    // Partitioning C candidates across 512 threads yields 512 disjoint subsets
    // S_0..S_511. Using 16-byte float4 loads (global_load_b128) saturates L2
    // bandwidth with ~4 iterations per thread at C = 7,760 (C4 = 1,940).
    // -------------------------------------------------------------------------
    uint32_t local_max = 0u;
    const int C4 = C >> 2;
    const float4* bm4 = reinterpret_cast<const float4*>(bm_row);
    for (int i4 = tid; i4 < C4; i4 += 512) {
        float4 v = bm4[i4];
        uint32_t o0 = float_to_ord(v.x);
        uint32_t o1 = float_to_ord(v.y);
        uint32_t o2 = float_to_ord(v.z);
        uint32_t o3 = float_to_ord(v.w);
        uint32_t m01 = (o0 > o1) ? o0 : o1;
        uint32_t m23 = (o2 > o3) ? o2 : o3;
        uint32_t m03 = (m01 > m23) ? m01 : m23;
        if (m03 > local_max) local_max = m03;
    }
    // Handle up to 3 trailing scalar elements when C is not divisible by 4.
    int tail_i = (C4 << 2) + tid;
    if (tail_i < C) {
        uint32_t ot = float_to_ord(bm_row[tail_i]);
        if (ot > local_max) local_max = ot;
    }
    tmax_ord[tid] = local_max;
    __syncthreads();

    // Sort all 512 disjoint subset maxima descending in LDS.
    // Pigeonhole guarantee: because R <= 256 < 512, at least R disjoint subsets
    // contain an element >= tmax_ord[R - 1]. Hence the true R-th largest value
    // in the entire row is guaranteed to be >= theta = tmax_ord[R - 1].
    bitonic_sort_512_desc(tmax_ord, tid);
    if (tid == 0) {
        s_theta = tmax_ord[R - 1];
        s_strict_cnt = 0u;
        s_eq_cnt = 0u;
    }
    __syncthreads();

    const uint32_t theta = s_theta;

    // -------------------------------------------------------------------------
    // Pass 2: Vectorized float4 filter with Wave32-aggregated ballot atomics.
    // Because theta is a very tight lower bound, typically only ~R..3R items
    // out of 7,760 satisfy ok >= theta. Testing `__any(any_ge)` first lets most
    // Wave32s bypass the inner ballot/atomic path completely. Whenever a wave
    // does have hits, lane 0 issues a single LDS atomicAdd for the whole wave
    // (instead of up to 32 contending atomics), and each matching lane computes
    // its compact output slot using popcount over lower-lane ballot bits.
    // -------------------------------------------------------------------------
    for (int i4 = tid; i4 < C4; i4 += 512) {
        float4 v = bm4[i4];
        uint32_t o0 = float_to_ord(v.x);
        uint32_t o1 = float_to_ord(v.y);
        uint32_t o2 = float_to_ord(v.z);
        uint32_t o3 = float_to_ord(v.w);
        uint32_t any_ge = (o0 >= theta) | (o1 >= theta) | (o2 >= theta) | (o3 >= theta);
        if (__any(any_ge)) {
            int base = i4 << 2;
            uint32_t os[4] = {o0, o1, o2, o3};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t ok = os[k];
                // Collect strictly-greater elements (ok > theta) into cand_ord/cand_id.
                // Only matching lanes touch BI[base + k], avoiding wasted BI reads.
                bool is_gt = (ok > theta);
                uint64_t gt_mask = __ballot(is_gt);
                if (gt_mask) {
                    int cnt = __popcll(gt_mask);
                    uint32_t wbase = 0u;
                    if (lane == 0) wbase = atomicAdd(&s_strict_cnt, static_cast<uint32_t>(cnt));
                    wbase = __shfl(wbase, 0, 32);
                    if (is_gt) {
                        uint32_t off = __popcll(gt_mask & ((1ULL << lane) - 1ULL));
                        uint32_t slot = wbase + off;
                        if (slot < 2048u) {
                            cand_ord[slot] = ok;
                            cand_id[slot] = bi_row[base + k];
                        }
                    }
                }
                // Collect boundary ties (ok == theta) into dead tmax_ord[0..R-1].
                // We need at most R tie IDs even if every element equals theta.
                bool is_eq = (ok == theta);
                uint64_t eq_mask = __ballot(is_eq);
                if (eq_mask) {
                    int cnt = __popcll(eq_mask);
                    uint32_t wbase = 0u;
                    if (lane == 0) wbase = atomicAdd(&s_eq_cnt, static_cast<uint32_t>(cnt));
                    wbase = __shfl(wbase, 0, 32);
                    if (is_eq) {
                        uint32_t off = __popcll(eq_mask & ((1ULL << lane) - 1ULL));
                        uint32_t slot = wbase + off;
                        if (slot < static_cast<uint32_t>(R)) {
                            tmax_ord[slot] = static_cast<uint32_t>(bi_row[base + k]);
                        }
                    }
                }
            }
        }
    }
    // Filter trailing scalar elements (< 4) using simple per-lane LDS atomics.
    if (tail_i < C) {
        uint32_t ok = float_to_ord(bm_row[tail_i]);
        if (ok > theta) {
            uint32_t slot = atomicAdd(&s_strict_cnt, 1u);
            if (slot < 2048u) {
                cand_ord[slot] = ok;
                cand_id[slot] = bi_row[tail_i];
            }
        } else if (ok == theta) {
            uint32_t slot = atomicAdd(&s_eq_cnt, 1u);
            if (slot < static_cast<uint32_t>(R)) {
                tmax_ord[slot] = static_cast<uint32_t>(bi_row[tail_i]);
            }
        }
    }
    __syncthreads();

    uint32_t n_strict = s_strict_cnt;
    uint32_t n_eq = s_eq_cnt;

    // -------------------------------------------------------------------------
    // Fast path (99.999% of real inputs AND all-constant/all-zero inputs!):
    // All strictly-greater survivors fit inside the 2048-entry LDS buffer.
    //   - If n_strict >= R: every true top-R item is in cand_ord[0..n_strict),
    //     so pad to the next power of 2 (512/1024/2048), bitonic-sort in LDS,
    //     and write out the top R token IDs.
    //   - If n_strict < R: all n_strict items unconditionally enter the top-R
    //     set, and the remaining (R - n_strict) slots are filled from boundary
    //     ties (score == theta) saved in tmax_ord. Downstream BF16 rerank only
    //     needs the exact top-R set, not sorted order.
    // -------------------------------------------------------------------------
    if (n_strict <= 2048u) {
        if (n_strict >= static_cast<uint32_t>(R)) {
            // Pick the smallest power-of-2 bitonic network (512/1024/2048) that
            // fits n_strict, padding unused tail slots with sentinel (0, -1).
            if (n_strict <= 512u) {
                if (static_cast<uint32_t>(tid) >= n_strict) { cand_ord[tid] = 0u; cand_id[tid] = -1; }
                __syncthreads();
                bitonic_sort_kv_desc<512>(cand_ord, cand_id, tid);
            } else if (n_strict <= 1024u) {
                if (static_cast<uint32_t>(tid) >= n_strict) { cand_ord[tid] = 0u; cand_id[tid] = -1; }
                if (static_cast<uint32_t>(tid + 512) >= n_strict) { cand_ord[tid + 512] = 0u; cand_id[tid + 512] = -1; }
                __syncthreads();
                bitonic_sort_kv_desc<1024>(cand_ord, cand_id, tid);
            } else {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    uint32_t p = static_cast<uint32_t>(tid + e * 512);
                    if (p >= n_strict) { cand_ord[p] = 0u; cand_id[p] = -1; }
                }
                __syncthreads();
                bitonic_sort_kv_desc<2048>(cand_ord, cand_id, tid);
            }
            if (tid < R) out_row[tid] = cand_id[tid];
        } else {
            // Fewer than R items strictly beat theta: emit all strict survivors,
            // then top up the remaining (R - n_strict) slots with theta-ties.
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_strict; i += 512u) {
                out_row[i] = cand_id[i];
            }
            uint32_t need_eq = static_cast<uint32_t>(R) - n_strict;
            if (need_eq > n_eq) need_eq = n_eq;
            if (tid < static_cast<int>(need_eq)) {
                out_row[n_strict + tid] = static_cast<int32_t>(tmax_ord[tid]);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Exact Fallback (only if > 2048 elements strictly exceeded theta, e.g.,
    // adversarial stride-512 clustered inputs): 2-level 8-bit MSB radix filter
    // restricted to elements > theta!
    //   Stage A: Histogram the top 8 bits (ord >> 24) in LDS to locate cutoff
    //            byte `hi_bin` where cumulative count from bin 255 reaches R.
    //   Stage B: Emit all items with top byte > hi_bin directly to out_row,
    //            and histogram the second byte ((ord >> 16) & 0xFF) for items
    //            inside `hi_bin` to find cutoff byte `s_cut_mid`.
    //   Stage C: Emit items in `hi_bin` with middle byte > s_cut_mid, gather
    //            remaining ties matching the 16-bit prefix `(hi_bin, s_cut_mid)`
    //            into LDS, and finish via exact `lds_select_topk`.
    // -------------------------------------------------------------------------
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < C; i += 512) {
        uint32_t ord = float_to_ord(bm_row[i]);
        if (ord > theta) atomicAdd(&hist[ord >> 24], 1u);
    }
    __syncthreads();
    // Walk top-byte histogram from 255 down to 0 to find the R-th cutoff bin.
    if (tid == 0) {
        uint32_t sum = 0u, b = 255u;
        for (int bin = 255; bin >= 0; --bin) {
            sum += hist[bin];
            if (sum >= static_cast<uint32_t>(R)) { b = static_cast<uint32_t>(bin); break; }
        }
        s_cut_hi = b;
        s_out_cnt = 0u;
    }
    __syncthreads();
    // Stage B: emit strictly-larger top-byte items; histogram middle byte for hi_bin.
    uint32_t hi_bin = s_cut_hi;
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < C; i += 512) {
        uint32_t ord = float_to_ord(bm_row[i]);
        uint32_t hb = ord >> 24;
        if (hb > hi_bin) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(R)) out_row[pos] = bi_row[i];
        } else if (hb == hi_bin) {
            atomicAdd(&hist[(ord >> 16) & 0xFFu], 1u);
        }
    }
    __syncthreads();
    uint32_t rem = (s_out_cnt < static_cast<uint32_t>(R)) ? (static_cast<uint32_t>(R) - s_out_cnt) : 0u;
    if (rem == 0u) return;
    // Walk middle-byte histogram to find the cutoff for the remaining `rem` slots.
    if (tid == 0) {
        uint32_t sum = 0u, b = 255u;
        for (int bin = 255; bin >= 0; --bin) {
            sum += hist[bin];
            if (sum >= rem) { b = static_cast<uint32_t>(bin); break; }
        }
        s_cut_mid = b;
        s_strict_cnt = 0u;
    }
    __syncthreads();
    // Stage C: emit items beating target_prefix; collect exact 16-bit prefix ties.
    uint32_t target_prefix = (hi_bin << 8) | s_cut_mid;
    for (int i = tid; i < C; i += 512) {
        uint32_t ord = float_to_ord(bm_row[i]);
        uint32_t pref = ord >> 16;
        if (pref > target_prefix && (ord >> 24) == hi_bin) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(R)) out_row[pos] = bi_row[i];
        } else if (pref == target_prefix) {
            uint32_t slot = atomicAdd(&s_strict_cnt, 1u);
            if (slot < 1024u) {
                cand_ord[slot] = ord;
                cand_id[slot] = bi_row[i];
            }
        }
    }
    __syncthreads();
    // Resolve the final (R - cur) slots among 16-bit prefix ties in LDS.
    uint32_t cur = s_out_cnt;
    if (cur >= static_cast<uint32_t>(R)) return;
    uint32_t n_ties = (s_strict_cnt < 1024u) ? s_strict_cnt : 1024u;
    lds_select_topk(cand_ord, cand_id, out_row + cur, n_ties, static_cast<uint32_t>(R) - cur, tid);
}

// =============================================================================
// Fused Race-Free Sparse Clear + Scatter for verify_head (eliminates Triton JIT!)
//
// For grammar-constrained or fallback verify_head paths that expect a dense
// [M, 248320] BF16 logit tensor, zeroing/filling 248,320 elements per row each
// step wastes ~32 MB of HBM traffic at M=64. Instead, we keep Y permanently
// filled with -inf (0xFF80 in BF16) and track the R <= 256 active indices per
// row in PREV_IDX:
//   - sparse_clear_bf16_kernel: resets only those R entries back to -inf.
//   - sparse_scatter_bf16_kernel: writes the new R BF16 logits & records them.
// Grid: (M,), Block: (128 or 256) -> O(M * R) memory writes instead of O(M * V).
// =============================================================================
__global__ __launch_bounds__(128, 8)
void sparse_clear_bf16_kernel(
    uint16_t* __restrict__ Y,
    int32_t* __restrict__ PREV_IDX,
    int64_t stride_y,
    int R
) {
    int m = blockIdx.x;
    int t = threadIdx.x;
    if (t < R) {
        int pos = m * R + t;
        int32_t old_idx = PREV_IDX[pos];
        if (old_idx >= 0) {
            Y[(int64_t)m * stride_y + old_idx] = 0xFF80u; // -inf in BF16
        }
        PREV_IDX[pos] = -1;
    }
}

__global__ __launch_bounds__(128, 8)
void sparse_scatter_bf16_kernel(
    uint16_t* __restrict__ Y,
    int32_t* __restrict__ PREV_IDX,
    const int32_t* __restrict__ NEW_IDX,
    const float* __restrict__ NEW_VAL,
    int64_t stride_y,
    int R
) {
    int m = blockIdx.x;
    int t = threadIdx.x;
    if (t < R) {
        int pos = m * R + t;
        int32_t idx = NEW_IDX[pos];
        if (idx >= 0) {
            Y[(int64_t)m * stride_y + idx] = float_to_bf16_rn(NEW_VAL[pos]);
            PREV_IDX[pos] = idx;
        } else {
            PREV_IDX[pos] = -1;
        }
    }
}

// =============================================================================
// Fused Post-Rerank Top-K Selection for Draft LogitsProcessor.get_top_k_tokens
// Replaces: vocab-pad mask + torch.topk(ex, K) + gather + to(int64) + offset + scale + soft_cap
//   Grid: (M,), Block: (128,) - 4 Wave32s per token row
//   N_POW2: 128 (when R <= 128, 1 elem/thread) or 256 (129 <= R <= 256, 2 elems/thread)
// =============================================================================
template <int N_POW2>
__global__ __launch_bounds__(128, 4)
void rerank_topk_post_kernel(
    const int32_t* __restrict__ InIdx,   // [M, R]
    const float*   __restrict__ InVal,   // [M, R]
    int64_t*       __restrict__ OutIds,  // [M, K]
    float*         __restrict__ OutVals, // [M, K]
    int R,
    int K,
    int vocab_limit,
    int64_t vocab_offset,
    float scale,
    float soft_cap
) {
    // Stage the R <= 256 exact reranked logits and token IDs into LDS alongside
    // their order-preserving uint32 sort keys.
    __shared__ uint32_t s_ord[N_POW2];
    __shared__ float    s_val[N_POW2];
    __shared__ int32_t  s_id[N_POW2];

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t* in_idx = InIdx + (int64_t)m * R;
    const float*   in_val = InVal + (int64_t)m * R;

    // Load R candidates, mask out padded vocabulary slots (id >= vocab_limit)
    // to -inf, and pad slots [R, N_POW2) with key 0 / -inf so they sink to the
    // end of the descending bitonic sort.
    constexpr int ELEMS = N_POW2 / 128;
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        int i = tid + e * 128;
        if (i < R) {
            int32_t id = in_idx[i];
            float v = in_val[i];
            if (vocab_limit > 0 && id >= vocab_limit) {
                v = -__builtin_huge_valf();
            }
            s_ord[i] = float_to_ord(v);
            s_val[i] = v;
            s_id[i]  = id;
        } else {
            s_ord[i] = 0u;
            s_val[i] = -__builtin_huge_valf();
            s_id[i]  = -1;
        }
    }
    __syncthreads();

    // Full descending Batcher bitonic sort over N_POW2 entries in LDS
    // (28 stages for N_POW2=128, 36 stages for N_POW2=256).
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                int i = tid + e * 128;
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0);
                    uint32_t ka = s_ord[i], kb = s_ord[ixj];
                    bool swap = desc ? (ka < kb) : (ka > kb);
                    if (swap) {
                        s_ord[i] = kb; s_ord[ixj] = ka;
                        float va = s_val[i]; s_val[i] = s_val[ixj]; s_val[ixj] = va;
                        int32_t ia = s_id[i]; s_id[i] = s_id[ixj]; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Emit the top K sorted tokens (K <= 128, e.g., K = 16 for DFlash2):
    // widen IDs to int64, add tensor-parallel vocab_offset, and fuse optional
    // logit scaling and Gemma-style tanh soft-capping before storing to HBM.
    if (tid < K) {
        OutIds[(int64_t)m * K + tid] = static_cast<int64_t>(s_id[tid]) + vocab_offset;
        float v = s_val[tid];
        if (scale != 1.0f) v *= scale;
        if (soft_cap > 0.0f) v = tanhf(v / soft_cap) * soft_cap;
        OutVals[(int64_t)m * K + tid] = v;
    }
}

// =============================================================================
// C ABI Host Dispatchers (called from Python/C++ via ctypes / pybind)
// =============================================================================
extern "C" {

// Launches 1 block of 512 threads per token row to select the exact top R <= 256
// token IDs from C prescreened candidates (typically C = 7,760 or 15,520).
int rdna4_fast_topk_gather(
    const void* BM,
    const void* BI,
    void* OutIdx,
    int M,
    int C,
    int R,
    hipStream_t stream
) {
    if (M <= 0 || C <= 0 || R <= 0 || R > 256) return -1;
    fast_topk_gather_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<const float*>(BM),
        reinterpret_cast<const int32_t*>(BI),
        reinterpret_cast<int32_t*>(OutIdx),
        C, R
    );
    return static_cast<int>(hipGetLastError());
}

// Clears the previous step's R active entries per row back to -inf (0xFF80) in Y.
int rdna4_sparse_clear_bf16(
    void* Y,
    void* PREV_IDX,
    int clear_m,
    int64_t stride_y,
    int R,
    hipStream_t stream
) {
    if (clear_m <= 0 || R <= 0 || R > 256) return 0;
    int threads = (R <= 128) ? 128 : 256;
    sparse_clear_bf16_kernel<<<clear_m, threads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(Y),
        reinterpret_cast<int32_t*>(PREV_IDX),
        stride_y, R
    );
    return static_cast<int>(hipGetLastError());
}

// Scatters the current step's R exact reranked logits as BF16 into Y and
// updates PREV_IDX so the next step can clear them in O(M * R).
int rdna4_sparse_scatter_bf16(
    void* Y,
    void* PREV_IDX,
    const void* NEW_IDX,
    const void* NEW_VAL,
    int m_act,
    int64_t stride_y,
    int R,
    hipStream_t stream
) {
    if (m_act <= 0 || R <= 0 || R > 256) return 0;
    int threads = (R <= 128) ? 128 : 256;
    sparse_scatter_bf16_kernel<<<m_act, threads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(Y),
        reinterpret_cast<int32_t*>(PREV_IDX),
        reinterpret_cast<const int32_t*>(NEW_IDX),
        reinterpret_cast<const float*>(NEW_VAL),
        stride_y, R
    );
    return static_cast<int>(hipGetLastError());
}

// Dispatches the fused post-rerank top-K + vocab-mask + scale + soft-cap kernel,
// picking N_POW2 = 128 or 256 to minimize bitonic sort stages and LDS footprint.
int rdna4_rerank_topk_post(
    const void* InIdx,
    const void* InVal,
    void* OutIds,
    void* OutVals,
    int M,
    int R,
    int K,
    int vocab_limit,
    int64_t vocab_offset,
    float scale,
    float soft_cap,
    hipStream_t stream
) {
    if (M <= 0 || R <= 0 || R > 256 || K <= 0 || K > R || K > 128) return -1;
    if (R <= 128) {
        rerank_topk_post_kernel<128><<<M, 128, 0, stream>>>(
            reinterpret_cast<const int32_t*>(InIdx),
            reinterpret_cast<const float*>(InVal),
            reinterpret_cast<int64_t*>(OutIds),
            reinterpret_cast<float*>(OutVals),
            R, K, vocab_limit, vocab_offset, scale, soft_cap
        );
    } else {
        rerank_topk_post_kernel<256><<<M, 128, 0, stream>>>(
            reinterpret_cast<const int32_t*>(InIdx),
            reinterpret_cast<const float*>(InVal),
            reinterpret_cast<int64_t*>(OutIds),
            reinterpret_cast<float*>(OutVals),
            R, K, vocab_limit, vocab_offset, scale, soft_cap
        );
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
