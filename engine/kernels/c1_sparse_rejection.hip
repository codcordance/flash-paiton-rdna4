// =============================================================================
// c1_sparse_rejection.hip - Sparse-R128 Sampling & Block Verification Sampler
// Target: AMD RDNA4 (gfx1201, Wave32)
// @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
// =============================================================================
//
// Replaces vLLM's RejectionSampler._verify right after target verify_head
// reranking on every speculative decode step, accepting or rejecting the 7
// drafted tokens per request and resampling the bonus or recovery token.
// Standard vLLM materializes dense [M, 248320] FP32 logits (63.6 MB at M=64,
// which also triggers allocator fragmentation under max_split_size_mb:64) and
// runs separate full-vocabulary kernels for penalties, temperature, top-k/top-p
// sorting, softmax, and rejection sampling (0.6 to 8.2 ms/step).
//
// Because verify_head already knows the exact top R <= 128 logits per token
// (all other 248,192 entries are -inf in the sparse head), we never allocate or
// touch a dense [M, 248320] buffer. Two small HIP passes execute the entire
// sampling and verification pipeline in ~20 us (30x to 300x faster, 0 MB FP32):
//
//   1. sparse_preprocess_r128_kernel:
//      Applies repetition, frequency, and presence penalties (including
//      intra-step draft token counts), temperature scaling, tie-preserving
//      top-k and top-p filtering, and computes per-row log-sum-exp and argmax.
//   2. sparse_reject_resample_kernel:
//      Executes greedy or probabilistic block verification (Sun et al., 2024)
//      and vLLM 0.32's exact Murmur3 / Philox-4x32-10 Gumbel residual
//      resampling (verified bit-exact against vLLM's Triton sampler).
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// Exact Triton Philox-4x32-10 RNG (matches triton.language.random bit-for-bit!)
//
// Counter-based PRNG: deterministic per (seed, offset) with zero mutable RNG
// state in memory, allowing parallel threads to draw independent uniforms
// matching vLLM's Triton rejection sampler bit-for-bit.
// ============================================================================

// Evaluates 10 Feistel rounds of Philox-4x32 on counter (c0, c1, 0, 0) and
// 64-bit key `seed`. Each round computes two 32x32->64-bit unsigned products
// (via __umulhi + low-32 multiply) using standard Salmon et al. multipliers
// A, B and increments the round keys by Weyl constants KA, KB.
__device__ __forceinline__ uint32_t triton_philox_u32(uint64_t seed, uint32_t c0, uint32_t c1) {
    uint32_t c2 = 0u, c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFull);
    constexpr uint32_t A  = 0xD2511F53u;
    constexpr uint32_t B  = 0xCD9E8D57u;
    constexpr uint32_t KA = 0x9E3779B9u;
    constexpr uint32_t KB = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t _c0 = c0;
        uint32_t _c2 = c2;
        c0 = __umulhi(B, _c2) ^ c1 ^ k0;
        c2 = __umulhi(A, _c0) ^ c3 ^ k1;
        c1 = B * _c2;
        c3 = A * _c0;
        k0 += KA;
        k1 += KB;
    }
    return c0;
}

// Converts a raw 32-bit Philox output into FP32 uniform u in (0, 1) (or [0, 1)
// if includes_zero) matching Triton's `uint_to_uniform_float`: folds negative
// signed ints via bitwise NOT into [0, 2^31 - 1], scales by ~2^-31, and clamps
// away from exact 0 so logf(u) never produces -inf.
__device__ __forceinline__ float triton_u32_to_rand32(uint32_t x, bool includes_zero) {
    int32_t xi = static_cast<int32_t>(x);
    if (xi < 0) xi = ~xi;
    float u = static_cast<float>(xi) * 4.6566127342e-10f;
    if (!includes_zero) {
        u = fmaxf(u, 4.6566127342e-10f);
    }
    return u;
}

// Draws uniform u in (0, 1) keyed by (seed, 64-bit sequence position offset),
// splitting offset into low/high 32-bit Philox counters (c0, c1).
__device__ __forceinline__ float triton_rand32_i64(int64_t seed, int64_t offset) {
    uint64_t uoff = static_cast<uint64_t>(offset);
    uint32_t r = triton_philox_u32(
        static_cast<uint64_t>(seed),
        static_cast<uint32_t>(uoff & 0xFFFFFFFFull),
        static_cast<uint32_t>((uoff >> 32) & 0xFFFFFFFFull)
    );
    return triton_u32_to_rand32(r, false);
}

// Draws a 32-bit signed integer seed from Philox(seed, offset) used to derive
// a per-position Gumbel sub-seed for legacy Triton Gumbel-max resampling.
__device__ __forceinline__ int32_t triton_randint_i64(int64_t seed, int64_t offset) {
    uint64_t uoff = static_cast<uint64_t>(offset);
    return static_cast<int32_t>(triton_philox_u32(
        static_cast<uint64_t>(seed),
        static_cast<uint32_t>(uoff & 0xFFFFFFFFull),
        static_cast<uint32_t>((uoff >> 32) & 0xFFFFFFFFull)
    ));
}

// Draws uniform u in (0, 1) for a 32-bit sub-seed and 32-bit token ID offset.
__device__ __forceinline__ float triton_rand32_i32(int32_t seed_i32, int32_t offset_i32) {
    // Matches Triton tl.rand(gumbel_seed_int32, keys_int32): int32->uint64 zero-extends in Triton!
    uint64_t seed_u64 = static_cast<uint64_t>(static_cast<uint32_t>(seed_i32));
    uint32_t r = triton_philox_u32(seed_u64, static_cast<uint32_t>(offset_i32), 0u);
    return triton_u32_to_rand32(r, false);
}

// ============================================================================
// Exact vLLM 0.32 Murmur3 Gumbel RNG
// Matches vllm/v1/worker/gpu/sample/gumbel.py bit-for-bit, allowing Gumbel-max
// sampling over only R <= 128 sparse survivors while producing the exact same
// token as full-vocabulary [M, 248320] sampling.
// ============================================================================

// 32-bit cyclic left rotate used by MurmurHash3 body mixing.
__device__ __forceinline__ uint32_t _murmur3_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}

// Standard MurmurHash3-x86-32 4-byte block mixer.
__device__ __forceinline__ uint32_t _murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = _murmur3_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = _murmur3_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

// MurmurHash3-x86-32 avalanche finalizer ensuring full bit dispersion.
__device__ __forceinline__ uint32_t _murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

// Computes exact standard Gumbel noise G = -log(-log(1 - u)) keyed by
// (seed_lo, seed_hi, pos_lo, token_id):
//   1. Hashes 4 words (16 bytes -> finalize with h ^ 16) via MurmurHash3.
//   2. Splits r32 into hi16 * 2^-16 + (lo16 + 0.5) * 2^-32 for full FP32
//      mantissa resolution near u = 0 (strictly in (0, 1)).
//   3. Evaluates log(1 - u) via an 8-term Horner Maclaurin series when u < 0.25
//      to avoid catastrophic cancellation in (1 - u), matching vLLM bit-for-bit.
__device__ __forceinline__ float murmur3_gumbel_noise(int64_t seed, int64_t pos, int32_t offset) {
    uint64_t su = static_cast<uint64_t>(seed);
    uint64_t pu = static_cast<uint64_t>(pos);
    uint32_t h = 0u;
    h = _murmur3_mix(h, static_cast<uint32_t>(su & 0xFFFFFFFFull));
    h = _murmur3_mix(h, static_cast<uint32_t>((su >> 32) & 0xFFFFFFFFull));
    h = _murmur3_mix(h, static_cast<uint32_t>(pu & 0xFFFFFFFFull));
    h = _murmur3_mix(h, static_cast<uint32_t>(offset));
    uint32_t r32 = _murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r32 >> 16);
    int32_t lo16 = static_cast<int32_t>(r32 & 0xFFFFu);
    float u = static_cast<float>(hi16) * 1.52587890625e-05f
            + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    float poly = 1.0f / 8.0f;
    poly = 1.0f / 7.0f + u * poly;
    poly = 1.0f / 6.0f + u * poly;
    poly = 1.0f / 5.0f + u * poly;
    poly = 1.0f / 4.0f + u * poly;
    poly = 1.0f / 3.0f + u * poly;
    poly = 1.0f / 2.0f + u * poly;
    poly = 1.0f + u * poly;
    float series = -u * poly;
    float direct = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
    float l1p = (u < 0.25f) ? series : direct;
    return -logf(-l1p);
}

// ============================================================================
// Kernel 1: Per-row sparse penalties + temp + top_k + top_p + LSE + argmax
//   Grid: (M,)   - 1 workgroup per token row (e.g. M = 8*B for 7 draft + 1 bonus)
//   Block: (128,) - 4 Wave32s; each lane owns 1 of R <= 128 sparse reranked logits
//
// Operates strictly on the [M, R] exact reranked logits (R = 80..128) in VGPRs
// and LDS, completely eliminating materialization of a dense [M, 248320] FP32
// tensor (63.6 MB at M=64) and fusing 4 separate vLLM kernels into 1 pass.
// ============================================================================
__global__ __launch_bounds__(128, 8)
void sparse_preprocess_r128_kernel(
    const int32_t* __restrict__ in_idx,            // [M, R]
    const float*   __restrict__ in_val,            // [M, R] FP32
    const int32_t* __restrict__ expanded_idx_map,  // [M] -> req_state_idx
    const int32_t* __restrict__ draft_sampled,     // [M] input_ids[logits_indices]
    const int32_t* __restrict__ expanded_local_pos,// [M]
    const float*   __restrict__ temp_ptr,          // [max_num_reqs]
    const int32_t* __restrict__ top_k_ptr,         // [max_num_reqs]
    const float*   __restrict__ top_p_ptr,         // [max_num_reqs]
    const float*   __restrict__ rep_pen_ptr,       // [max_num_reqs] (nullable if !use_penalties)
    const float*   __restrict__ freq_pen_ptr,      // [max_num_reqs]
    const float*   __restrict__ pres_pen_ptr,      // [max_num_reqs]
    const int32_t* __restrict__ prompt_bin_mask,   // [max_num_reqs, ceil(V/32)]
    int64_t prompt_mask_stride,
    const int32_t* __restrict__ output_bin_counts, // [max_num_reqs, V]
    int64_t output_cnt_stride,
    int32_t*       __restrict__ proc_idx,          // [M, R] sorted descending
    float*         __restrict__ proc_val,          // [M, R] processed logits (-inf if masked)
    float*         __restrict__ row_lse,           // [M]
    int32_t*       __restrict__ row_argmax,        // [M]
    int R,
    int vocab_size,
    int use_penalties,
    int round_bf16_input                           // 0 = exact FP32, 1 = match BF16 scatter parity
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127

    const int req = expanded_idx_map[m];
    const float temp = temp_ptr[req];

    // Load this thread's candidate (tok, val) from [M, R]; threads tid >= R
    // become sentinel (-1, -inf) padding for the 128-wide bitonic sort.
    // Optional round_bf16_input replicates BF16 truncation for parity testing.
    int32_t tok = -1;
    float val = -INFINITY;
    if (tid < R) {
        tok = in_idx[m * R + tid];
        float v = in_val[m * R + tid];
        if (round_bf16_input) {
            uint32_t u = __float_as_uint(v);
            uint32_t lsb = (u >> 16) & 1u;
            u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
            v = __uint_as_float(u);
        }
        if (tok >= 0 && tok < vocab_size && !isnan(v)) {
            val = v;
        } else {
            tok = -1;
            val = -INFINITY;
        }
    }

    // 1. Penalties (exact match to vLLM _penalties_kernel, including intra-step draft tokens!)
    // Because speculative verification evaluates positions 0..num_draft in parallel,
    // position `lpos` must also count earlier draft tokens (0..lpos-1) from the
    // same speculative step so frequency/presence/repetition penalties match
    // sequential autoregressive decoding.
    if (use_penalties && tok >= 0) {
        float rp = rep_pen_ptr[req];
        float fp = freq_pen_ptr[req];
        float pp = pres_pen_ptr[req];
        if (rp != 1.0f || fp != 0.0f || pp != 0.0f) {
            int cnt = output_bin_counts[(int64_t)req * output_cnt_stride + tok];
            int lpos = expanded_local_pos[m];
            int start_idx = m - lpos;
            for (int p_i = 0; p_i < lpos; ++p_i) {
                if (draft_sampled[start_idx + p_i + 1] == tok) {
                    cnt += 1;
                }
            }
            bool in_out = (cnt > 0);
            if (rp != 1.0f) {
                // prompt_bin_mask is bit-packed (32 tokens per int32 word).
                int32_t word = prompt_bin_mask[(int64_t)req * prompt_mask_stride + (tok >> 5)];
                bool in_prompt = ((word >> (tok & 31)) & 1) != 0;
                if (in_prompt || in_out) {
                    val = (val > 0.0f) ? (val / rp) : (val * rp);
                }
            }
            if (fp != 0.0f) val -= fp * static_cast<float>(cnt);
            if (pp != 0.0f && in_out) val -= pp;
        }
    }

    // 2. Temperature scaling (applied before top-k/top-p softmax).
    if (temp > 0.0f && temp != 1.0f && isfinite(val)) {
        val /= temp;
    }

    // 3. Bitonic sort 128 elements descending by val in LDS (28 stages).
    // Tie-break: smaller valid token ID wins so s_tok[0] matches stable argmax
    // over the full vocabulary.
    __shared__ float   s_val[128];
    __shared__ int32_t s_tok[128];
    __shared__ float   s_prob[128];

    s_val[tid] = val;
    s_tok[tid] = tok;
    __syncthreads();

    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                float va = s_val[tid];
                float vb = s_val[ixj];
                int32_t ta = s_tok[tid];
                int32_t tb = s_tok[ixj];
                bool ascending = ((tid & k) != 0);
                // Descending order when !ascending: want a >= b (tie: ta < tb when valid)
                bool a_better = (va > vb) || (va == vb && ta >= 0 && (tb < 0 || ta < tb));
                bool swap = ascending ? a_better : (!a_better && !(va == vb && ta == tb));
                if (swap) {
                    s_val[tid] = vb; s_tok[tid] = tb;
                    s_val[ixj] = va; s_tok[ixj] = ta;
                }
            }
            __syncthreads();
        }
    }

    // Slot 0 holds the global maximum token after descending bitonic sort.
    if (tid == 0) {
        row_argmax[m] = (s_tok[0] >= 0) ? s_tok[0] : 0;
    }

    // Greedy fast exit: skip top-k/top-p/softmax when temperature == 0.
    if (temp == 0.0f) {
        if (tid < R) {
            proc_idx[m * R + tid] = s_tok[tid];
            proc_val[m * R + tid] = s_val[tid];
        }
        if (tid == 0) row_lse[m] = 0.0f;
        return;
    }

    // 4. Exact tie-preserving top_k + top_p (nucleus) masking + LogSumExp.
    // Top-k compares against the k-th sorted logit (s_val[k_req - 1]) with >=
    // so equal-value ties at the cutoff boundary are preserved.
    const int k_req = top_k_ptr[req];
    const float p_req = top_p_ptr[req];

    float my_v = s_val[tid];
    int32_t my_t = s_tok[tid];
    float max_v = s_val[0];

    bool kept = (tid < R) && (my_t >= 0) && isfinite(my_v);
    if (k_req >= 1 && k_req < R) {
        float thr = s_val[k_req - 1];
        kept = kept && (my_v >= thr);
    }

    // Numerically stable exp(logit - max_v) and 128-element LDS tree reduction.
    float ew = kept ? expf(my_v - max_v) : 0.0f;
    s_prob[tid] = ew;
    __syncthreads();

    // Block sum of ew (128 elements)
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_prob[tid] += s_prob[tid + off];
        __syncthreads();
    }
    float sum_ew = s_prob[0];
    __syncthreads();

    // Nucleus (top_p) filter: normalize probabilities over top_k survivors, run
    // a 7-step Hillis-Steele inclusive prefix sum in LDS, drop tokens whose
    // exclusive cumulative mass >= p_req (guaranteeing at least token 0 survives
    // because its exclusive prefix is 0.0 < p_req), then recompute sum_ew for LSE.
    if (p_req < 1.0f && sum_ew > 0.0f) {
        float prob = ew / sum_ew;
        s_prob[tid] = prob;
        __syncthreads();
        // Inclusive prefix sum (Hillis-Steele on 128 elements in LDS)
        for (int off = 1; off < 128; off <<= 1) {
            float add_v = (tid >= off) ? s_prob[tid - off] : 0.0f;
            __syncthreads();
            s_prob[tid] += add_v;
            __syncthreads();
        }
        float excl_cum = s_prob[tid] - prob;
        if (excl_cum >= p_req) {
            kept = false;
        }
        // Recompute LSE over final kept entries
        ew = kept ? expf(my_v - max_v) : 0.0f;
        s_prob[tid] = ew;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) s_prob[tid] += s_prob[tid + off];
            __syncthreads();
        }
        sum_ew = s_prob[0];
    }

    // Write sorted processed logits (masked tokens set to -inf) and exact row LSE.
    if (tid < R) {
        proc_idx[m * R + tid] = my_t;
        proc_val[m * R + tid] = kept ? my_v : -INFINITY;
    }
    if (tid == 0) {
        row_lse[m] = (sum_ew > 0.0f && isfinite(max_v)) ? (max_v + logf(sum_ew)) : -INFINITY;
    }
}

// ============================================================================
// Kernel 2: Exact Rejection Sampling (One-Hot OR Sparse-K Draft Logits) + Gumbel-Max Resampling
//   Grid: (num_reqs,) - 1 workgroup per active request in the batch
//   Block: (128,)     - 4 Wave32s cooperatively scanning R <= 128 target logits
//
// Supports three verification modes without touching dense [M, 248320] buffers:
//   - Greedy (temp == 0): prefix-matches drafted tokens against row_argmax.
//   - Block Verification (use_block_verif & 1, Sun et al. 2024): joint block
//     acceptance tests over cumulative log-probability ratios, maximizing
//     accepted prefix length while remaining mathematically lossless.
//   - Standard Rejection (!(use_block_verif & 1)): token-by-token Leviathan et
//     al. acceptance test (target_logp > log(u) + draft_logp).
// Followed by exact Gumbel-max residual resampling (Murmur3 or Philox) for the
// recovery token (on rejection) or bonus token (when all draft tokens pass).
// ============================================================================
__global__ __launch_bounds__(128, 8)
void sparse_reject_resample_kernel(
    const int32_t* __restrict__ proc_idx,          // [M, R]
    const float*   __restrict__ proc_val,          // [M, R]
    const float*   __restrict__ row_lse,           // [M]
    const int32_t* __restrict__ row_argmax,        // [M]
    const int32_t* __restrict__ draft_sampled,     // [M]
    const int32_t* __restrict__ cu_num_logits,     // [num_reqs + 1]
    const int32_t* __restrict__ idx_mapping,       // [num_reqs]
    const float*   __restrict__ temp_ptr,          // [max_num_reqs]
    const int64_t* __restrict__ seed_ptr,          // [max_num_reqs]
    const int64_t* __restrict__ pos_ptr,           // [M]
    const float*   __restrict__ draft_logits,      // [max_num_reqs, num_spec_steps, V] or nullptr
    int64_t dl_s0, int64_t dl_s1,
    const int64_t* __restrict__ cached_draft_ids,  // [max_num_reqs, num_spec_steps, draft_k] or nullptr
    int draft_k,
    int num_spec_steps,
    int vocab_size,
    int64_t*       __restrict__ sampled_out,       // [num_reqs, num_spec_steps + 1]
    int64_t sampled_stride,
    int32_t*       __restrict__ num_sampled_out,   // [num_reqs]
    int R,
    int use_block_verif
) {
    const int req_i = blockIdx.x;
    const int tid = threadIdx.x;

    // Decode this request's slice [start_idx, end_idx) in the flattened [M] batch:
    // the first num_draft = (end_idx - start_idx - 1) rows verify drafted tokens;
    // the final row (end_idx - 1) supplies the bonus token if all drafts pass.
    const int req_state = idx_mapping[req_i];
    const int start_idx = cu_num_logits[req_i];
    const int end_idx   = cu_num_logits[req_i + 1];
    const int num_draft = end_idx - start_idx - 1;
    const float temp    = temp_ptr[req_state];
    const int64_t seed  = seed_ptr[req_state];
    const bool is_greedy = (temp == 0.0f);
    const bool has_dl    = (draft_logits != nullptr && cached_draft_ids != nullptr && draft_k > 0);
    const float* __restrict__ dl_base = has_dl ? (draft_logits + (int64_t)req_state * dl_s0) : nullptr;
    const int64_t* __restrict__ cids_base = has_dl ? (cached_draft_ids + (int64_t)req_state * num_spec_steps * draft_k) : nullptr;
    const bool do_block_verif = ((use_block_verif & 1) != 0);
    const bool use_murmur_gumbel = ((use_block_verif & 2) != 0);

    // LDS scratch per request:
    //   s_dtok/s_dlse/s_cum_logp[16]: per-draft-step token, draft LSE, cumulative log ratio
    //   s_dcid_all/s_dval_all[16][16]: caches all sparse draft (id, logit/temp) in LDS when
    //                                  draft_k <= 16 & num_draft <= 16 (e.g. DFlash2 K=16, 7 steps)
    //                                  so Pass 2 and resampling avoid global draft_logits lookups!
    //   s_gscore/s_gtok[128]: block reduction buffer for Pass 2 residual mass & Gumbel argmax.
    __shared__ int     s_acc_len;
    __shared__ float   s_match_val;
    __shared__ int     s_verifying;
    __shared__ float   s_rej_draft_lse;
    __shared__ float   s_log_p_tau;
    __shared__ int32_t s_dtok[16];
    __shared__ float   s_dlse[16];
    __shared__ float   s_cum_logp[16];
    __shared__ int64_t s_dcid[64];
    __shared__ float   s_dval[64];
    __shared__ int32_t s_dcid_all[16][16];
    __shared__ float   s_dval_all[16][16];
    __shared__ float   s_gscore[128];
    __shared__ int32_t s_gtok[128];
    const bool use_lds_dl = (has_dl && draft_k <= 16 && num_draft <= 16);

    // Greedy fast path: accept drafted tokens sequentially while row_argmax matches
    // dtok; on first mismatch emit target argmax and stop; if all pass, emit bonus argmax.
    if (is_greedy) {
        if (tid == 0) {
            int acc = 0;
            bool verifying = true;
            for (int i = 0; i < num_draft; ++i) {
                int logit_idx = start_idx + i;
                int32_t dtok = draft_sampled[logit_idx + 1];
                if (verifying) {
                    int32_t amax = row_argmax[logit_idx];
                    bool accepted = (dtok >= 0) && (amax == dtok);
                    sampled_out[req_i * sampled_stride + i] = accepted ? dtok : amax;
                    if (accepted) {
                        acc += 1;
                    } else {
                        verifying = false;
                    }
                }
            }
            if (acc == num_draft) {
                sampled_out[req_i * sampled_stride + num_draft] = row_argmax[end_idx - 1];
            }
            num_sampled_out[req_i] = acc + 1;
        }
        return;
    }

    // Sampled path (temp > 0): initialize shared verification state.
    if (tid == 0) {
        s_acc_len = 0;
        s_verifying = 1;
        s_rej_draft_lse = 0.0f;
        s_log_p_tau = 0.0f;
    }
    __syncthreads();

    if (do_block_verif) {
        // ---------------------------------------------------------------------
        // Exact Block Verification (Sun et al., 2024; arXiv:2403.10444) over
        // sparse R <= 128 target + K <= 64 draft logits.
        // Pass 1: for each draft step i, compute deduplicated draft_lse and the
        // capped cumulative log acceptance ratio:
        //   s_cum_logp[i] = min(s_cum_logp[i-1] + (log P_target(dtok) - log P_draft(dtok)), 0).
        // ---------------------------------------------------------------------
        for (int i = 0; i < num_draft; ++i) {
            int logit_idx = start_idx + i;
            int32_t dtok = draft_sampled[logit_idx + 1];
            if (tid == 0) {
                s_dtok[i] = dtok;
                s_match_val = -INFINITY;
            }
            // Cooperatively gather the K sparse draft logits and locate dtok in
            // the R sparse target logits across all 128 threads.
            const float* dl_row = has_dl ? (dl_base + (int64_t)i * dl_s1) : nullptr;
            if (has_dl && dtok >= 0 && tid < draft_k) {
                int64_t cid = cids_base[(int64_t)i * draft_k + tid];
                s_dcid[tid] = cid;
                float dv = (cid >= 0 && cid < vocab_size) ? dl_row[cid] : -INFINITY;
                float dv_t = isfinite(dv) ? (dv / temp) : -INFINITY;
                s_dval[tid] = dv_t;
                if (use_lds_dl) {
                    s_dcid_all[i][tid] = (cid >= 0 && cid < vocab_size) ? static_cast<int32_t>(cid) : -1;
                    s_dval_all[i][tid] = dv_t;
                }
            }
            if (dtok >= 0 && tid < R) {
                if (proc_idx[logit_idx * R + tid] == dtok) {
                    s_match_val = proc_val[logit_idx * R + tid];
                }
            }
            __syncthreads();

            // Thread 0 deduplicates draft IDs, computes exact draft_lse, and
            // advances the cumulative block log-probability ratio s_cum_logp[i].
            if (tid == 0) {
                float prev_lp = (i > 0) ? s_cum_logp[i - 1] : 0.0f;
                float draft_lse = 0.0f;
                if (dtok >= 0) {
                    float mv = s_match_val;
                    float lse = row_lse[logit_idx];
                    float target_logp = isfinite(mv) ? (mv - lse) : -INFINITY;
                    float draft_logp = 0.0f;
                    if (has_dl) {
                        // Mask duplicate cached draft token IDs to -inf before
                        // computing draft LogSumExp so repeated IDs are not double-counted.
                        float dmax = -INFINITY;
                        for (int k = 0; k < draft_k; ++k) {
                            int64_t ck = s_dcid[k];
                            bool dup = false;
                            for (int p = 0; p < k; ++p) {
                                if (s_dcid[p] == ck) { dup = true; break; }
                            }
                            if (dup) {
                                s_dval[k] = -INFINITY;
                                if (use_lds_dl) s_dcid_all[i][k] = -1;
                            }
                            if (s_dval[k] > dmax) dmax = s_dval[k];
                        }
                        float dsum = 0.0f;
                        if (isfinite(dmax)) {
                            for (int k = 0; k < draft_k; ++k) {
                                if (isfinite(s_dval[k])) dsum += expf(s_dval[k] - dmax);
                            }
                            draft_lse = dmax + logf(dsum);
                        } else {
                            draft_lse = -INFINITY;
                        }
                        // Look up drafted token's normalized log-probability under the drafter.
                        float dv_tok_t = -INFINITY;
                        if (use_lds_dl) {
                            for (int k = 0; k < draft_k; ++k) {
                                if (s_dcid_all[i][k] == dtok) {
                                    dv_tok_t = s_dval_all[i][k];
                                    break;
                                }
                            }
                        } else {
                            float dv_tok = (dtok < vocab_size) ? dl_row[dtok] : -INFINITY;
                            dv_tok_t = isfinite(dv_tok) ? (dv_tok / temp) : -INFINITY;
                        }
                        draft_logp = isfinite(dv_tok_t) ? (dv_tok_t - draft_lse) : -INFINITY;
                    }
                    // Update capped cumulative log-ratio: log(p_i) = min(log(p_{i-1}) + log(P_t/P_d), 0).
                    float delta = isfinite(target_logp) ? (target_logp - draft_logp) : -INFINITY;
                    s_cum_logp[i] = fminf(prev_lp + delta, 0.0f);
                } else {
                    s_cum_logp[i] = prev_lp;
                }
                s_dlse[i] = draft_lse;
            }
            __syncthreads();
        }

        // ---------------------------------------------------------------------
        // Pass 2: test every valid draft position i with exact block acceptance
        // threshold h_i = rm / (rm + 1 - p_ratio), where rm is the next-position
        // residual probability mass sum_x max(p_ratio * P_target(x) - P_draft(x), 0).
        // Unlike token-by-token verification, block verification tests ALL draft
        // positions and keeps the LONGEST passing prefix (s_acc_len = i + 1).
        // ---------------------------------------------------------------------
        for (int i = 0; i < num_draft; ++i) {
            if (!s_verifying) break;
            int32_t dtok = s_dtok[i];
            if (dtok < 0) {
                if (tid == 0) s_verifying = 0;
                __syncthreads();
                break;
            }
            float p_ratio = expf(s_cum_logp[i]);
            int32_t next_dtok = (i + 1 < num_draft) ? s_dtok[i + 1] : -1;
            if (next_dtok >= 0) {
                int next_logit_idx = start_idx + i + 1;
                float next_t_lse = row_lse[next_logit_idx];
                const float* dl_next = has_dl
                    ? (dl_base + (int64_t)(i + 1) * dl_s1)
                    : nullptr;
                float next_d_lse = has_dl ? s_dlse[i + 1] : 0.0f;
                // Each thread evaluates one sparse target token's contribution to rm.
                float contrib = 0.0f;
                if (tid < R) {
                    int32_t tok = proc_idx[next_logit_idx * R + tid];
                    float lv = proc_val[next_logit_idx * R + tid];
                    if (tok >= 0 && isfinite(lv)) {
                        float m_b = expf(lv - next_t_lse);
                        if (has_dl) {
                            float m_s = 0.0f;
                            if (use_lds_dl) {
                                for (int k = 0; k < draft_k; ++k) {
                                    if (s_dcid_all[i + 1][k] == tok) {
                                        float dv_t = s_dval_all[i + 1][k];
                                        if (isfinite(dv_t)) m_s = expf(dv_t - next_d_lse);
                                        break;
                                    }
                                }
                            } else {
                                float dv = dl_next[tok];
                                m_s = isfinite(dv) ? expf((dv / temp) - next_d_lse) : 0.0f;
                            }
                            contrib = fmaxf(p_ratio * m_b - m_s, 0.0f);
                        } else {
                            // One-hot draft has P_draft(next_dtok) = 1 -> clipped residual is 0.
                            contrib = (tok == next_dtok) ? 0.0f : (p_ratio * m_b);
                        }
                    }
                }
                // Sum residual mass rm across all 128 threads in LDS.
                s_gscore[tid] = contrib;
                __syncthreads();
                for (int off = 64; off > 0; off >>= 1) {
                    if (tid < off) s_gscore[tid] += s_gscore[tid + off];
                    __syncthreads();
                }
                if (tid == 0) {
                    float rm = s_gscore[0];
                    float denom = rm + 1.0f - p_ratio;
                    float h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                    float u = triton_rand32_i64(seed, pos_ptr[start_idx + i]);
                    if (u <= h) s_acc_len = i + 1;
                    sampled_out[req_i * sampled_stride + i] = dtok;
                }
            } else {
                // Final draft position (no next draft token): acceptance threshold simplifies to p_ratio.
                if (tid == 0) {
                    float h = p_ratio;
                    float u = triton_rand32_i64(seed, pos_ptr[start_idx + i]);
                    if (u <= h) s_acc_len = i + 1;
                    sampled_out[req_i * sampled_stride + i] = dtok;
                }
            }
            __syncthreads();
        }

        // Save draft_lse at the rejection point and cumulative log_p_tau for residual resampling.
        if (tid == 0) {
            int acc = s_acc_len;
            s_rej_draft_lse = (acc < num_draft) ? s_dlse[acc] : 0.0f;
            s_log_p_tau = (acc > 0) ? s_cum_logp[acc - 1] : 0.0f;
        }
        __syncthreads();
    } else {
        // ---------------------------------------------------------------------
        // Standard token-by-token speculative rejection sampling: stops at the
        // first draft token failing target_logp > log(u) + draft_logp.
        // ---------------------------------------------------------------------
        for (int i = 0; i < num_draft; ++i) {
            if (!s_verifying) break;
            int logit_idx = start_idx + i;
            int32_t dtok = draft_sampled[logit_idx + 1];
            if (dtok < 0) {
                if (tid == 0) s_verifying = 0;
                __syncthreads();
                break;
            }
            if (tid == 0) s_match_val = -INFINITY;
            // Load K sparse draft candidates for (req_state, i) in parallel!
            const float* dl_row = has_dl ? (dl_base + (int64_t)i * dl_s1) : nullptr;
            if (has_dl && tid < draft_k) {
                int64_t cid = cids_base[(int64_t)i * draft_k + tid];
                s_dcid[tid] = cid;
                float dv = (cid >= 0 && cid < vocab_size) ? dl_row[cid] : -INFINITY;
                s_dval[tid] = isfinite(dv) ? (dv / temp) : -INFINITY;
            }
            __syncthreads();

            if (tid < R) {
                if (proc_idx[logit_idx * R + tid] == dtok) {
                    s_match_val = proc_val[logit_idx * R + tid];
                }
            }
            __syncthreads();

            if (tid == 0) {
                float mv = s_match_val;
                float lse = row_lse[logit_idx];
                float target_logp = isfinite(mv) ? (mv - lse) : -INFINITY;
                float draft_logp = 0.0f;
                float draft_lse = 0.0f;
                if (has_dl) {
                    // Exact deduplicated LSE over K<=64 draft candidates (K=16 for DFlash2 -> 16 floats in LDS!)
                    float dmax = -INFINITY;
                    for (int k = 0; k < draft_k; ++k) {
                        int64_t ck = s_dcid[k];
                        bool dup = false;
                        for (int p = 0; p < k; ++p) {
                            if (s_dcid[p] == ck) { dup = true; break; }
                        }
                        if (dup) s_dval[k] = -INFINITY;
                        if (s_dval[k] > dmax) dmax = s_dval[k];
                    }
                    float dsum = 0.0f;
                    if (isfinite(dmax)) {
                        for (int k = 0; k < draft_k; ++k) {
                            if (isfinite(s_dval[k])) dsum += expf(s_dval[k] - dmax);
                        }
                        draft_lse = dmax + logf(dsum);
                    } else {
                        draft_lse = -INFINITY;
                    }
                    float dv_tok = (dtok < vocab_size) ? dl_row[dtok] : -INFINITY;
                    draft_logp = isfinite(dv_tok) ? ((dv_tok / temp) - draft_lse) : -INFINITY;
                }
                float u = triton_rand32_i64(seed, pos_ptr[logit_idx]);
                bool accepted = (target_logp > logf(u) + draft_logp);
                sampled_out[req_i * sampled_stride + i] = dtok;
                if (accepted) {
                    s_acc_len += 1;
                } else {
                    s_rej_draft_lse = draft_lse;
                    s_verifying = 0;
                }
            }
            __syncthreads();
        }
    }

    // -------------------------------------------------------------------------
    // Resample rejected (recovery) or bonus token using exact Gumbel-max!
    // For bonus tokens (all drafts passed), sample directly from target logits;
    // for rejected positions, construct the exact log residual distribution:
    //   log(max(p_tau * P_target(x) - P_draft(x), 0)) = t_lp + log1p(-exp(d_lp - t_lp))
    // (or simply mask out rej_tok for one-hot draft), add per-token Gumbel noise,
    // and take the parallel argmax over the R <= 128 sparse survivors.
    // -------------------------------------------------------------------------
    const int acc_len = s_acc_len;
    const int resample_idx = start_idx + acc_len;
    const bool is_bonus = (resample_idx == end_idx - 1);
    const int32_t rej_tok = is_bonus ? -1 : draft_sampled[resample_idx + 1];
    const int64_t rpos = pos_ptr[resample_idx];
    const int32_t gumbel_seed = triton_randint_i64(seed, rpos);
    const float t_lse = row_lse[resample_idx];
    const float d_lse = s_rej_draft_lse;
    const float log_p_tau = do_block_verif ? s_log_p_tau : 0.0f;
    const float* dl_rej = (has_dl && !is_bonus && rej_tok >= 0)
        ? (draft_logits + (int64_t)req_state * dl_s0 + (int64_t)acc_len * dl_s1)
        : nullptr;

    float score = -INFINITY;
    int32_t my_t = -1;
    if (tid < R) {
        my_t = proc_idx[resample_idx * R + tid];
        float lv = proc_val[resample_idx * R + tid];
        if (my_t >= 0 && isfinite(lv)) {
            float res_lv = lv;
            if (!is_bonus && rej_tok >= 0) {
                if (dl_rej != nullptr) {
                    float t_lp = (lv - t_lse) + log_p_tau;
                    float dv_t = -INFINITY;
                    if (use_lds_dl && do_block_verif) {
                        for (int k = 0; k < draft_k; ++k) {
                            if (s_dcid_all[acc_len][k] == my_t) {
                                dv_t = s_dval_all[acc_len][k];
                                break;
                            }
                        }
                    } else {
                        float dl_v = dl_rej[my_t];
                        dv_t = isfinite(dl_v) ? (dl_v / temp) : -INFINITY;
                    }
                    if (isfinite(dv_t)) {
                        float d_lp = dv_t - d_lse;
                        float ratio = expf(d_lp - t_lp);
                        res_lv = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : -INFINITY;
                    } else {
                        res_lv = t_lp;
                    }
                } else {
                    if (my_t == rej_tok) res_lv = -INFINITY;
                }
            }
            if (isfinite(res_lv)) {
                float gnoise;
                if (use_murmur_gumbel) {
                    gnoise = murmur3_gumbel_noise(seed, rpos, my_t);
                } else {
                    float u = triton_rand32_i32(gumbel_seed, my_t);
                    gnoise = -logf(-log1pf(-u));
                }
                score = res_lv + gnoise;
            }
        }
    }
    s_gscore[tid] = score;
    s_gtok[tid] = my_t;
    __syncthreads();

    // Parallel block argmax across 128 threads (tie-break: smaller valid token ID).
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            float va = s_gscore[tid];
            float vb = s_gscore[tid + off];
            int32_t ta = s_gtok[tid];
            int32_t tb = s_gtok[tid + off];
            if (vb > va || (vb == va && tb >= 0 && (ta < 0 || tb < ta))) {
                s_gscore[tid] = vb;
                s_gtok[tid] = tb;
            }
        }
        __syncthreads();
    }

    // Emit resampled recovery/bonus token (fallback to row_argmax if residual mass underflowed).
    if (tid == 0) {
        int32_t best = (s_gtok[0] >= 0 && isfinite(s_gscore[0])) ? s_gtok[0] : row_argmax[resample_idx];
        sampled_out[req_i * sampled_stride + acc_len] = best;
        num_sampled_out[req_i] = acc_len + 1;
    }
}

// ============================================================================
// Wave32 / Half-Wave16 Warp-Shuffle Reductions & Polymorphic Index Loaders
// Used by the fused kernels (1B and 2B) to replace multi-barrier LDS tree
// reductions with zero-barrier register-level butterfly shuffles.
// ============================================================================

// Full 32-lane butterfly all-reduce sum across a Wave32.
__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

// Full 32-lane butterfly all-reduce max across a Wave32.
__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

// 16-lane butterfly all-reduce max within each half-wave (used for K<=16 draft LSE).
__device__ __forceinline__ float wave16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    return v;
}

// 16-lane butterfly all-reduce sum within each half-wave (used for K<=16 draft LSE).
__device__ __forceinline__ float wave16_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    return v;
}

// Polymorphic index loaders avoiding host-side int64->int32 cast kernels when
// vLLM passes either int32 or int64 metadata tensors.
__device__ __forceinline__ int32_t load_idx_any(const void* ptr, int i, int is_i64) {
    return is_i64
        ? static_cast<int32_t>(reinterpret_cast<const int64_t*>(ptr)[i])
        : reinterpret_cast<const int32_t*>(ptr)[i];
}

__device__ __forceinline__ int64_t load_i64_any(const void* ptr, int i, int is_i64) {
    return is_i64
        ? reinterpret_cast<const int64_t*>(ptr)[i]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

// ============================================================================
// Kernel 1B: Fused gather_draft_sampled + sparse_preprocess_r128
//   Eliminates k_gather_draft_sampled + int64->int32 casts on idx_mapping!
//   Grid: (M,), Block: (128,) - 4 Wave32s per token row
//
// Upgrades Kernel 1 by:
//   1. Gathering draft_sampled_out[m] and pos_out[m] directly from input_ids /
//      positions via logits_indices (masking prefill-overlap positions to -1).
//   2. Replacing 7-barrier LDS tree sums with 1-barrier Wave32 warp-shuffle
//      reductions (wave32_sum + 4-float s_wsum combine).
// ============================================================================
__global__ __launch_bounds__(128, 8)
void sparse_gather_preprocess_r128_kernel(
    const int32_t* __restrict__ in_idx,            // [M, R]
    const float*   __restrict__ in_val,            // [M, R] FP32
    const void*    __restrict__ input_ids_ptr,     // [num_tokens] int32 or int64
    const int64_t* __restrict__ positions_ptr,     // [num_tokens] int64
    const void*    __restrict__ logits_indices_ptr,// [M] int32 or int64
    const void*    __restrict__ expanded_idx_map,  // [M] int32 or int64
    const int32_t* __restrict__ expanded_local_pos,// [M] int32
    const int32_t* __restrict__ prefill_len_ptr,   // [max_num_reqs] int32
    int32_t*       __restrict__ draft_sampled_out, // [M] int32 scratch
    int64_t*       __restrict__ pos_out,           // [M] int64 scratch
    const float*   __restrict__ temp_ptr,          // [max_num_reqs]
    const int32_t* __restrict__ top_k_ptr,         // [max_num_reqs]
    const float*   __restrict__ top_p_ptr,         // [max_num_reqs]
    const float*   __restrict__ rep_pen_ptr,       // [max_num_reqs]
    const float*   __restrict__ freq_pen_ptr,      // [max_num_reqs]
    const float*   __restrict__ pres_pen_ptr,      // [max_num_reqs]
    const int32_t* __restrict__ prompt_bin_mask,   // [max_num_reqs, ceil(V/32)]
    int64_t prompt_mask_stride,
    const int32_t* __restrict__ output_bin_counts, // [max_num_reqs, V]
    int64_t output_cnt_stride,
    int32_t*       __restrict__ proc_idx,          // [M, R]
    float*         __restrict__ proc_val,          // [M, R]
    float*         __restrict__ row_lse,           // [M]
    int32_t*       __restrict__ row_argmax,        // [M]
    int R,
    int vocab_size,
    int use_penalties,
    int dtype_flags                                // bit0: idx_is_i64, bit1: li_is_i64, bit2: ids_is_i64
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int idx_i64 = dtype_flags & 1;
    const int li_i64  = (dtype_flags >> 1) & 1;
    const int ids_i64 = (dtype_flags >> 2) & 1;

    const int req = load_idx_any(expanded_idx_map, m, idx_i64);
    const int lpos = expanded_local_pos[m];
    const int32_t plen = prefill_len_ptr[req];

    // Fused gather_draft_sampled: lane 0 resolves this row's drafted token ID
    // and sequence position for Kernel 2B. If (p - lpos) falls inside the
    // prompt (chunked prefill overlap), mark dtok = -1 so verification stops.
    if (tid == 0) {
        int64_t tok_idx = load_i64_any(logits_indices_ptr, m, li_i64);
        int32_t dtok = load_idx_any(input_ids_ptr, static_cast<int>(tok_idx), ids_i64);
        int64_t p = positions_ptr[tok_idx];
        if (lpos > 0 && (p - static_cast<int64_t>(lpos) < static_cast<int64_t>(plen))) {
            dtok = -1;
        }
        draft_sampled_out[m] = dtok;
        pos_out[m] = p;
    }

    const float temp = temp_ptr[req];

    int32_t tok = -1;
    float val = -INFINITY;
    if (tid < R) {
        tok = in_idx[m * R + tid];
        float v = in_val[m * R + tid];
        if (tok >= 0 && tok < vocab_size && !isnan(v)) {
            val = v;
        } else {
            tok = -1;
            val = -INFINITY;
        }
    }

    // 1. Penalties (exact match to vLLM _penalties_kernel, computing intra-step
    // draft token IDs inline so we never need a barrier or separate gather pass).
    if (use_penalties && tok >= 0) {
        float rp = rep_pen_ptr[req];
        float fp = freq_pen_ptr[req];
        float pp = pres_pen_ptr[req];
        if (rp != 1.0f || fp != 0.0f || pp != 0.0f) {
            int cnt = output_bin_counts[(int64_t)req * output_cnt_stride + tok];
            int start_idx = m - lpos;
            for (int p_i = 0; p_i < lpos; ++p_i) {
                int row_d = start_idx + p_i + 1;
                int64_t d_tidx = load_i64_any(logits_indices_ptr, row_d, li_i64);
                int64_t d_pos = positions_ptr[d_tidx];
                int32_t d_tok = (d_pos - static_cast<int64_t>(p_i + 1) < static_cast<int64_t>(plen))
                    ? -1
                    : load_idx_any(input_ids_ptr, static_cast<int>(d_tidx), ids_i64);
                if (d_tok == tok) cnt += 1;
            }
            bool in_out = (cnt > 0);
            if (rp != 1.0f) {
                int32_t word = prompt_bin_mask[(int64_t)req * prompt_mask_stride + (tok >> 5)];
                bool in_prompt = ((word >> (tok & 31)) & 1) != 0;
                if (in_prompt || in_out) {
                    val = (val > 0.0f) ? (val / rp) : (val * rp);
                }
            }
            if (fp != 0.0f) val -= fp * static_cast<float>(cnt);
            if (pp != 0.0f && in_out) val -= pp;
        }
    }

    // 2. Temperature scaling.
    if (temp > 0.0f && temp != 1.0f && isfinite(val)) {
        val /= temp;
    }

    // 3. Bitonic sort 128 elements descending by val in LDS (tie-break: smaller tok wins).
    __shared__ float   s_val[128];
    __shared__ int32_t s_tok[128];
    __shared__ float   s_prob[128];
    __shared__ float   s_wsum[4];

    s_val[tid] = val;
    s_tok[tid] = tok;
    __syncthreads();

    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                float va = s_val[tid];
                float vb = s_val[ixj];
                int32_t ta = s_tok[tid];
                int32_t tb = s_tok[ixj];
                bool ascending = ((tid & k) != 0);
                bool a_better = (va > vb) || (va == vb && ta >= 0 && (tb < 0 || ta < tb));
                bool swap = ascending ? a_better : (!a_better && !(va == vb && ta == tb));
                if (swap) {
                    s_val[tid] = vb; s_tok[tid] = tb;
                    s_val[ixj] = va; s_tok[ixj] = ta;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        row_argmax[m] = (s_tok[0] >= 0) ? s_tok[0] : 0;
    }

    if (temp == 0.0f) {
        if (tid < R) {
            proc_idx[m * R + tid] = s_tok[tid];
            proc_val[m * R + tid] = s_val[tid];
        }
        if (tid == 0) row_lse[m] = 0.0f;
        return;
    }

    // 4. Exact top_k + top_p masking with 1-barrier Wave32 reductions
    // (each of 4 Wave32s reduces 32 floats in registers, writes 1 float to
    // s_wsum[wid], then 1 barrier sums all 4 wave totals).
    const int k_req = top_k_ptr[req];
    const float p_req = top_p_ptr[req];

    float my_v = s_val[tid];
    int32_t my_t = s_tok[tid];
    float max_v = s_val[0];

    bool kept = (tid < R) && (my_t >= 0) && isfinite(my_v);
    if (k_req >= 1 && k_req < R) {
        float thr = s_val[k_req - 1];
        kept = kept && (my_v >= thr);
    }

    float ew = kept ? expf(my_v - max_v) : 0.0f;
    float ws = wave32_sum(ew);
    if (lane == 0) s_wsum[wid] = ws;
    __syncthreads();
    float sum_ew = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];

    // Nucleus (top_p) Hillis-Steele prefix sum + 1-barrier post-filter LSE recompute.
    if (p_req < 1.0f && sum_ew > 0.0f) {
        float prob = ew / sum_ew;
        s_prob[tid] = prob;
        __syncthreads();
        for (int off = 1; off < 128; off <<= 1) {
            float add_v = (tid >= off) ? s_prob[tid - off] : 0.0f;
            __syncthreads();
            s_prob[tid] += add_v;
            __syncthreads();
        }
        float excl_cum = s_prob[tid] - prob;
        if (excl_cum >= p_req) {
            kept = false;
        }
        ew = kept ? expf(my_v - max_v) : 0.0f;
        float ws2 = wave32_sum(ew);
        if (lane == 0) s_wsum[wid] = ws2;
        __syncthreads();
        sum_ew = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
    }

    if (tid < R) {
        proc_idx[m * R + tid] = my_t;
        proc_val[m * R + tid] = kept ? my_v : -INFINITY;
    }
    if (tid == 0) {
        row_lse[m] = (sum_ew > 0.0f && isfinite(max_v)) ? (max_v + logf(sum_ew)) : -INFINITY;
    }
}

// ============================================================================
// Kernel 2B: Parallelized Block/Standard Rejection + Gumbel + get_num_sampled_and_rejected
//   Wave32 warp-shuffle reductions (cuts 63+ barriers to ~10!) and parallelized
//   draft LSE/dedup + precomputed draft probs (eliminating draft expf in Pass 2).
//   Template flags <DO_BLOCK_VERIF, USE_MURMUR> specialize the hot path at
//   compile time so unused branches take 0 VGPRs and 0 icache space.
//   Grid: (num_reqs,), Block: (128,)
// ============================================================================

// Packed kernel argument block keeping kernarg descriptor compact on HIP/ROCm.
struct SparseRejFusedArgs {
    const int32_t* proc_idx;
    const float*   proc_val;
    const float*   row_lse;
    const int32_t* row_argmax;
    const int32_t* draft_sampled;
    const int32_t* cu_num_logits;
    const void*    idx_mapping;
    const int32_t* seq_lens_ptr;
    const int32_t* prefill_len_ptr;
    const float*   temp_ptr;
    const int64_t* seed_ptr;
    const int64_t* pos_ptr;
    const float*   draft_logits;
    int64_t dl_s0;
    int64_t dl_s1;
    const int64_t* cached_draft_ids;
    int draft_k;
    int num_spec_steps;
    int vocab_size;
    int64_t* sampled_out;
    int64_t sampled_stride;
    int32_t* num_sampled_out;
    int32_t* num_rejected_out;
    int R;
    int flags;
};

template <bool DO_BLOCK_VERIF, bool USE_MURMUR>
__global__ __launch_bounds__(128, 4)
void sparse_reject_resample_fused_kernel(SparseRejFusedArgs a) {
    const int32_t* __restrict__ proc_idx      = a.proc_idx;
    const float*   __restrict__ proc_val      = a.proc_val;
    const float*   __restrict__ row_lse       = a.row_lse;
    const int32_t* __restrict__ draft_sampled = a.draft_sampled;
    const int draft_k                         = a.draft_k;
    const int vocab_size                      = a.vocab_size;
    const int R                               = a.R;

    const int req_i = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int req_state = load_idx_any(a.idx_mapping, req_i, (a.flags >> 2) & 1);
    const int start_idx = a.cu_num_logits[req_i];
    const int end_idx   = a.cu_num_logits[req_i + 1];
    const int nlogits   = end_idx - start_idx;
    const int num_draft = nlogits - 1;
    const float temp    = a.temp_ptr[req_state];
    const bool is_greedy = (temp == 0.0f);
    const bool has_dl    = (a.draft_logits != nullptr && a.cached_draft_ids != nullptr && draft_k > 0);
    int64_t* __restrict__ sampled_row = a.sampled_out + req_i * a.sampled_stride;
    const float* __restrict__ dl_base = has_dl ? (a.draft_logits + (int64_t)req_state * a.dl_s0) : nullptr;
    const int64_t* __restrict__ cids_base = has_dl ? (a.cached_draft_ids + (int64_t)req_state * a.num_spec_steps * draft_k) : nullptr;
    const int64_t dl_s1 = a.dl_s1;
    constexpr bool do_block_verif = DO_BLOCK_VERIF;

    // LDS scratch:
    //   s_dprob_all[16][16]: precomputed softmax draft probabilities from Pass 1,
    //                        avoiding 128 * num_draft expf calls in Pass 2.
    //   s_wsum[2][4]:        double-buffered (ping-pong by i & 1) 4-wave sum slots
    //                        so Pass 2 needs only ONE __syncthreads() per draft step!
    __shared__ int     s_acc_len;
    __shared__ int     s_verifying;
    __shared__ float   s_rej_draft_lse;
    __shared__ float   s_log_p_tau;
    __shared__ int32_t s_dtok[16];
    __shared__ float   s_dlse[16];
    __shared__ float   s_cum_logp[16];
    __shared__ int64_t s_dcid[64];
    __shared__ float   s_dval[64];
    __shared__ int32_t s_dcid_all[16][16];
    __shared__ float   s_dval_all[16][16];
    __shared__ float   s_dprob_all[16][16];
    __shared__ float   s_wsum[2][4];
    __shared__ float   s_wmax[4];
    __shared__ int32_t s_wtok[4];
    const bool use_lds_dl = (has_dl && draft_k <= 16 && num_draft <= 16);

    // Greedy fast path + fused chunked-prefill (is_cp) num_sampled / num_rejected output.
    if (is_greedy) {
        if (tid == 0) {
            int acc = 0;
            bool verifying = true;
            for (int i = 0; i < num_draft; ++i) {
                int logit_idx = start_idx + i;
                int32_t dtok = draft_sampled[logit_idx + 1];
                if (verifying) {
                    int32_t amax = a.row_argmax[logit_idx];
                    bool accepted = (dtok >= 0) && (amax == dtok);
                    sampled_row[i] = accepted ? dtok : amax;
                    if (accepted) acc += 1;
                    else verifying = false;
                }
            }
            if (acc == num_draft) {
                sampled_row[num_draft] = a.row_argmax[end_idx - 1];
            }
            bool is_cp = (a.seq_lens_ptr[req_i] < a.prefill_len_ptr[req_state]);
            int ns = is_cp ? 0 : (acc + 1);
            a.num_sampled_out[req_i] = ns;
            a.num_rejected_out[req_i] = is_cp ? 0 : (nlogits - ns);
        }
        return;
    }

    const int64_t seed = a.seed_ptr[req_state];

    if (tid == 0) {
        s_acc_len = 0;
        s_verifying = 1;
        s_rej_draft_lse = 0.0f;
        s_log_p_tau = 0.0f;
    }
    __syncthreads();

    if constexpr (DO_BLOCK_VERIF) {
        const float inv_temp = 1.0f / temp;
        // ---------------------------------------------------------------------
        // Pass 1: Parallelized draft LSE / dedup / softmax probs + cumulative
        // log_p across num_draft steps.
        //   - All 4 waves cooperatively locate dtok in target proc_idx via
        //     wave32_max (zero racy LDS overwrites).
        //   - When draft_k <= 16 & num_draft <= 16 (DFlash2), Wave0 lanes 0..15
        //     deduplicate all K draft IDs and compute draft_lse + s_dprob_all
        //     in parallel using wave16_max / wave16_sum.
        // ---------------------------------------------------------------------
        for (int i = 0; i < num_draft; ++i) {
            int logit_idx = start_idx + i;
            int32_t dtok = draft_sampled[logit_idx + 1];
            if (tid == 0) {
                s_dtok[i] = dtok;
            }
            const float* dl_row = has_dl ? (dl_base + (int64_t)i * dl_s1) : nullptr;
            if (has_dl && dtok >= 0 && tid < draft_k) {
                int64_t cid = cids_base[(int64_t)i * draft_k + tid];
                s_dcid[tid] = cid;
                float dv = (cid >= 0 && cid < vocab_size) ? dl_row[cid] : -INFINITY;
                float dv_t = isfinite(dv) ? (dv * inv_temp) : -INFINITY;
                s_dval[tid] = dv_t;
            }
            float my_mv = -INFINITY;
            if (dtok >= 0 && tid < R && proc_idx[logit_idx * R + tid] == dtok) {
                my_mv = proc_val[logit_idx * R + tid];
            }
            float wmv = wave32_max(my_mv);
            if (lane == 0) s_wmax[wid] = wmv;
            __syncthreads();

            if (use_lds_dl && dtok >= 0 && wid == 0 && lane < 16) {
                // Parallel Wave0 (16 lanes) dedup + LSE + precomputed draft_prob!
                bool active = (lane < draft_k);
                int64_t my_cid = active ? s_dcid[lane] : -2;
                float my_dv = active ? s_dval[lane] : -INFINITY;
                bool dup = false;
                if (active) {
                    for (int p = 0; p < lane; ++p) {
                        if (s_dcid[p] == my_cid) { dup = true; break; }
                    }
                    if (dup) my_dv = -INFINITY;
                }
                float dmax = wave16_max(my_dv);
                float ew = (active && isfinite(my_dv) && isfinite(dmax)) ? expf(my_dv - dmax) : 0.0f;
                float dsum = wave16_sum(ew);
                float dlse = (isfinite(dmax) && dsum > 0.0f) ? (dmax + logf(dsum)) : -INFINITY;
                float dprob = (dsum > 0.0f) ? (ew / dsum) : 0.0f;
                if (active) {
                    s_dcid_all[i][lane] = (!dup && my_cid >= 0 && my_cid < vocab_size) ? static_cast<int32_t>(my_cid) : -1;
                    s_dval_all[i][lane] = my_dv;
                    s_dprob_all[i][lane] = dprob;
                }
                // Find draft_logp of dtok via wave16 max (at most 1 lane matches after dedup)
                float match_dv = (active && !dup && my_cid == static_cast<int64_t>(dtok)) ? my_dv : -INFINITY;
                float dv_tok_t = wave16_max(match_dv);
                if (lane == 0) {
                    float prev_lp = (i > 0) ? s_cum_logp[i - 1] : 0.0f;
                    float mv = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
                    float lse = row_lse[logit_idx];
                    float target_logp = isfinite(mv) ? (mv - lse) : -INFINITY;
                    float draft_logp = isfinite(dv_tok_t) ? (dv_tok_t - dlse) : -INFINITY;
                    float delta = isfinite(target_logp) ? (target_logp - draft_logp) : -INFINITY;
                    s_cum_logp[i] = fminf(prev_lp + delta, 0.0f);
                    s_dlse[i] = dlse;
                }
            } else if (tid == 0) {
                // Scalar fallback when draft_k > 16, num_draft > 16, or !has_dl.
                float prev_lp = (i > 0) ? s_cum_logp[i - 1] : 0.0f;
                float draft_lse = 0.0f;
                if (dtok >= 0) {
                    float mv = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
                    float lse = row_lse[logit_idx];
                    float target_logp = isfinite(mv) ? (mv - lse) : -INFINITY;
                    float draft_logp = 0.0f;
                    if (has_dl) {
                        float dmax = -INFINITY;
                        for (int k = 0; k < draft_k; ++k) {
                            int64_t ck = s_dcid[k];
                            bool dup = false;
                            for (int p = 0; p < k; ++p) {
                                if (s_dcid[p] == ck) { dup = true; break; }
                            }
                            if (dup) s_dval[k] = -INFINITY;
                            if (s_dval[k] > dmax) dmax = s_dval[k];
                        }
                        float dsum = 0.0f;
                        if (isfinite(dmax)) {
                            for (int k = 0; k < draft_k; ++k) {
                                if (isfinite(s_dval[k])) dsum += expf(s_dval[k] - dmax);
                            }
                            draft_lse = dmax + logf(dsum);
                        } else {
                            draft_lse = -INFINITY;
                        }
                        float dv_tok = (dtok < vocab_size) ? dl_row[dtok] : -INFINITY;
                        float dv_tok_t = isfinite(dv_tok) ? (dv_tok * inv_temp) : -INFINITY;
                        draft_logp = isfinite(dv_tok_t) ? (dv_tok_t - draft_lse) : -INFINITY;
                    }
                    float delta = isfinite(target_logp) ? (target_logp - draft_logp) : -INFINITY;
                    s_cum_logp[i] = fminf(prev_lp + delta, 0.0f);
                } else {
                    s_cum_logp[i] = prev_lp;
                }
                s_dlse[i] = draft_lse;
            }
            __syncthreads();
        }

        // ---------------------------------------------------------------------
        // Pass 2: 1-barrier Wave32 reduction + precomputed s_dprob_all (0 draft expf!).
        // Ping-ponging s_wsum[i & 1][wid] lets iteration i+1 write its wave sums
        // without needing a second barrier after tid==0 reads s_wsum[i & 1].
        // ---------------------------------------------------------------------
        for (int i = 0; i < num_draft; ++i) {
            int32_t dtok = s_dtok[i];
            if (dtok < 0) break;
            float p_ratio = expf(s_cum_logp[i]);
            int32_t next_dtok = (i + 1 < num_draft) ? s_dtok[i + 1] : -1;
            if (next_dtok >= 0) {
                int next_logit_idx = start_idx + i + 1;
                float next_t_lse = row_lse[next_logit_idx];
                const float* dl_next = has_dl
                    ? (dl_base + (int64_t)(i + 1) * dl_s1)
                    : nullptr;
                float next_d_lse = has_dl ? s_dlse[i + 1] : 0.0f;
                float contrib = 0.0f;
                if (tid < R) {
                    int32_t tok = proc_idx[next_logit_idx * R + tid];
                    float lv = proc_val[next_logit_idx * R + tid];
                    if (tok >= 0 && isfinite(lv)) {
                        float m_b = expf(lv - next_t_lse);
                        if (has_dl) {
                            float m_s = 0.0f;
                            if (use_lds_dl) {
                                // Direct LDS lookup of precomputed draft softmax probability.
                                for (int k = 0; k < draft_k; ++k) {
                                    if (s_dcid_all[i + 1][k] == tok) {
                                        m_s = s_dprob_all[i + 1][k];
                                        break;
                                    }
                                }
                            } else {
                                float dv = dl_next[tok];
                                m_s = isfinite(dv) ? expf((dv * inv_temp) - next_d_lse) : 0.0f;
                            }
                            contrib = fmaxf(p_ratio * m_b - m_s, 0.0f);
                        } else {
                            contrib = (tok == next_dtok) ? 0.0f : (p_ratio * m_b);
                        }
                    }
                }
                float ws = wave32_sum(contrib);
                int pp = i & 1;
                if (lane == 0) s_wsum[pp][wid] = ws;
                __syncthreads();
                if (tid == 0) {
                    float rm = s_wsum[pp][0] + s_wsum[pp][1] + s_wsum[pp][2] + s_wsum[pp][3];
                    float denom = rm + 1.0f - p_ratio;
                    float h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                    float u = triton_rand32_i64(seed, a.pos_ptr[start_idx + i]);
                    if (u <= h) s_acc_len = i + 1;
                    sampled_row[i] = dtok;
                }
            } else {
                if (tid == 0) {
                    float h = p_ratio;
                    float u = triton_rand32_i64(seed, a.pos_ptr[start_idx + i]);
                    if (u <= h) s_acc_len = i + 1;
                    sampled_row[i] = dtok;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = s_acc_len;
            s_rej_draft_lse = (acc < num_draft) ? s_dlse[acc] : 0.0f;
            s_log_p_tau = (acc > 0) ? s_cum_logp[acc - 1] : 0.0f;
        }
        __syncthreads();
    } else {
        // Standard sequential speculative rejection path (using wave32_max for target lookup).
        for (int i = 0; i < num_draft; ++i) {
            if (!s_verifying) break;
            int logit_idx = start_idx + i;
            int32_t dtok = draft_sampled[logit_idx + 1];
            if (dtok < 0) {
                if (tid == 0) s_verifying = 0;
                __syncthreads();
                break;
            }
            const float* dl_row = has_dl ? (dl_base + (int64_t)i * dl_s1) : nullptr;
            if (has_dl && tid < draft_k) {
                int64_t cid = cids_base[(int64_t)i * draft_k + tid];
                s_dcid[tid] = cid;
                float dv = (cid >= 0 && cid < vocab_size) ? dl_row[cid] : -INFINITY;
                s_dval[tid] = isfinite(dv) ? (dv / temp) : -INFINITY;
            }
            float my_mv = -INFINITY;
            if (tid < R && proc_idx[logit_idx * R + tid] == dtok) {
                my_mv = proc_val[logit_idx * R + tid];
            }
            float wmv = wave32_max(my_mv);
            if (lane == 0) s_wmax[wid] = wmv;
            __syncthreads();

            if (tid == 0) {
                float mv = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
                float lse = row_lse[logit_idx];
                float target_logp = isfinite(mv) ? (mv - lse) : -INFINITY;
                float draft_logp = 0.0f;
                float draft_lse = 0.0f;
                if (has_dl) {
                    float dmax = -INFINITY;
                    for (int k = 0; k < draft_k; ++k) {
                        int64_t ck = s_dcid[k];
                        bool dup = false;
                        for (int p = 0; p < k; ++p) {
                            if (s_dcid[p] == ck) { dup = true; break; }
                        }
                        if (dup) s_dval[k] = -INFINITY;
                        if (s_dval[k] > dmax) dmax = s_dval[k];
                    }
                    float dsum = 0.0f;
                    if (isfinite(dmax)) {
                        for (int k = 0; k < draft_k; ++k) {
                            if (isfinite(s_dval[k])) dsum += expf(s_dval[k] - dmax);
                        }
                        draft_lse = dmax + logf(dsum);
                    } else {
                        draft_lse = -INFINITY;
                    }
                    float dv_tok = (dtok < vocab_size) ? dl_row[dtok] : -INFINITY;
                    draft_logp = isfinite(dv_tok) ? ((dv_tok / temp) - draft_lse) : -INFINITY;
                }
                float u = triton_rand32_i64(seed, a.pos_ptr[logit_idx]);
                bool accepted = (target_logp > logf(u) + draft_logp);
                sampled_row[i] = dtok;
                if (accepted) {
                    s_acc_len += 1;
                } else {
                    s_rej_draft_lse = draft_lse;
                    s_verifying = 0;
                }
            }
            __syncthreads();
        }
    }

    // -------------------------------------------------------------------------
    // Resample rejected or bonus token with 1-barrier Wave32 Gumbel-max argmax!
    // Each of the 128 threads computes residual log-prob + Gumbel noise for its
    // candidate token, runs a 0-barrier 5-step Wave32 __shfl_xor argmax, then
    // combines the 4 wave winners across a single __syncthreads().
    // -------------------------------------------------------------------------
    const int acc_len = s_acc_len;
    const int resample_idx = start_idx + acc_len;
    const bool is_bonus = (resample_idx == end_idx - 1);
    const int32_t rej_tok = is_bonus ? -1 : draft_sampled[resample_idx + 1];
    const int64_t rpos = a.pos_ptr[resample_idx];
    const int32_t gumbel_seed = USE_MURMUR ? 0 : triton_randint_i64(seed, rpos);
    const float t_lse = row_lse[resample_idx];
    const float d_lse = s_rej_draft_lse;
    const float log_p_tau = do_block_verif ? s_log_p_tau : 0.0f;
    const float* dl_rej = (has_dl && !is_bonus && rej_tok >= 0)
        ? (dl_base + (int64_t)acc_len * dl_s1)
        : nullptr;

    float score = -INFINITY;
    int32_t my_t = -1;
    if (tid < R) {
        my_t = proc_idx[resample_idx * R + tid];
        float lv = proc_val[resample_idx * R + tid];
        if (my_t >= 0 && isfinite(lv)) {
            float res_lv = lv;
            if (!is_bonus && rej_tok >= 0) {
                if (dl_rej != nullptr) {
                    // Log residual probability for token my_t:
                    //   log(max(p_tau * P_target - P_draft, 0)) = t_lp + log1p(-exp(d_lp - t_lp)).
                    float t_lp = (lv - t_lse) + log_p_tau;
                    float dv_t = -INFINITY;
                    if (use_lds_dl && do_block_verif) {
                        for (int k = 0; k < draft_k; ++k) {
                            if (s_dcid_all[acc_len][k] == my_t) {
                                dv_t = s_dval_all[acc_len][k];
                                break;
                            }
                        }
                    } else {
                        float dl_v = dl_rej[my_t];
                        dv_t = isfinite(dl_v) ? (dl_v / temp) : -INFINITY;
                    }
                    if (isfinite(dv_t)) {
                        float d_lp = dv_t - d_lse;
                        float ratio = expf(d_lp - t_lp);
                        res_lv = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : -INFINITY;
                    } else {
                        res_lv = t_lp;
                    }
                } else {
                    // One-hot draft rejection: zero out probability mass on the rejected draft token.
                    if (my_t == rej_tok) res_lv = -INFINITY;
                }
            }
            // Add exact Gumbel noise (vLLM 0.32 Murmur3 or legacy Triton Philox).
            if (isfinite(res_lv)) {
                float gnoise;
                if constexpr (USE_MURMUR) {
                    gnoise = murmur3_gumbel_noise(seed, rpos, my_t);
                } else {
                    float u = triton_rand32_i32(gumbel_seed, my_t);
                    gnoise = -logf(-log1pf(-u));
                }
                score = res_lv + gnoise;
            }
        }
    }

    // Wave32 argmax via warp shuffles (0 barriers!) + 1 barrier across 4 waves.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(score, off, 32);
        int32_t ot = __shfl_xor(my_t, off, 32);
        if (ov > score || (ov == score && ot >= 0 && (my_t < 0 || ot < my_t))) {
            score = ov;
            my_t = ot;
        }
    }
    if (lane == 0) {
        s_wsum[0][wid] = score;
        s_wtok[wid] = my_t;
    }
    __syncthreads();

    // Lane 0 merges the 4 wave winners, writes the final sampled token, and
    // records both num_sampled_out and num_rejected_out (zeroing chunked-prefill rows).
    if (tid == 0) {
        float bv = s_wsum[0][0];
        int32_t bt = s_wtok[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            float ov = s_wsum[0][w];
            int32_t ot = s_wtok[w];
            if (ov > bv || (ov == bv && ot >= 0 && (bt < 0 || ot < bt))) {
                bv = ov;
                bt = ot;
            }
        }
        int32_t best = (bt >= 0 && isfinite(bv)) ? bt : a.row_argmax[resample_idx];
        sampled_row[acc_len] = best;
        bool is_cp = (a.seq_lens_ptr[req_i] < a.prefill_len_ptr[req_state]);
        int ns = is_cp ? 0 : (acc_len + 1);
        a.num_sampled_out[req_i] = ns;
        a.num_rejected_out[req_i] = is_cp ? 0 : (nlogits - ns);
    }
}

// =============================================================================
// C ABI Host Dispatchers
// =============================================================================
extern "C" {

// Production fused 2-pass entry point: launches Kernel 1B (gather + penalties +
// temp + top-k/top-p + LSE/argmax) followed by the compile-time specialized
// Kernel 2B (<DO_BLOCK_VERIF, USE_MURMUR>) to verify all requests and resample.
int rdna4_sparse_rejection_call_fused(
    const void* in_idx,
    const void* in_val,
    const void* input_ids,
    const void* positions,
    const void* logits_indices,
    const void* expanded_idx_map,
    const void* expanded_local_pos,
    const void* cu_num_logits,
    const void* idx_mapping,
    const void* seq_lens,
    const void* prefill_len,
    const void* temp_ptr,
    const void* top_k_ptr,
    const void* top_p_ptr,
    const void* seed_ptr,
    const void* rep_pen_ptr,
    const void* freq_pen_ptr,
    const void* pres_pen_ptr,
    const void* prompt_bin_mask,
    int64_t prompt_mask_stride,
    const void* output_bin_counts,
    int64_t output_cnt_stride,
    const void* draft_logits,
    int64_t dl_s0, int64_t dl_s1,
    const void* cached_draft_ids,
    int draft_k,
    int num_spec_steps,
    void* draft_sampled_scratch,
    void* pos_scratch,
    void* proc_idx,
    void* proc_val,
    void* row_lse,
    void* row_argmax,
    void* sampled_out,
    int64_t sampled_stride,
    void* num_sampled_out,
    void* num_rejected_out,
    int M,
    int num_reqs,
    int R,
    int vocab_size,
    int use_penalties,
    int dtype_flags,
    int rej_flags,
    hipStream_t stream
) {
    if (M <= 0 || num_reqs <= 0 || R <= 0 || R > 128 || draft_k > 64) return -1;
    if ((rej_flags & 1) && num_spec_steps > 16) return -1;
    sparse_gather_preprocess_r128_kernel<<<M, 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(in_idx),
        reinterpret_cast<const float*>(in_val),
        input_ids,
        reinterpret_cast<const int64_t*>(positions),
        logits_indices,
        expanded_idx_map,
        reinterpret_cast<const int32_t*>(expanded_local_pos),
        reinterpret_cast<const int32_t*>(prefill_len),
        reinterpret_cast<int32_t*>(draft_sampled_scratch),
        reinterpret_cast<int64_t*>(pos_scratch),
        reinterpret_cast<const float*>(temp_ptr),
        reinterpret_cast<const int32_t*>(top_k_ptr),
        reinterpret_cast<const float*>(top_p_ptr),
        reinterpret_cast<const float*>(rep_pen_ptr),
        reinterpret_cast<const float*>(freq_pen_ptr),
        reinterpret_cast<const float*>(pres_pen_ptr),
        reinterpret_cast<const int32_t*>(prompt_bin_mask),
        prompt_mask_stride,
        reinterpret_cast<const int32_t*>(output_bin_counts),
        output_cnt_stride,
        reinterpret_cast<int32_t*>(proc_idx),
        reinterpret_cast<float*>(proc_val),
        reinterpret_cast<float*>(row_lse),
        reinterpret_cast<int32_t*>(row_argmax),
        R, vocab_size, use_penalties, dtype_flags
    );
    // Pack rej_flags (bit0: block_verif, bit1: murmur_gumbel) + idx_mapping dtype (bit2).
    int rflags = (rej_flags & 3) | ((dtype_flags & 1) << 2);
    SparseRejFusedArgs args = {
        reinterpret_cast<const int32_t*>(proc_idx),
        reinterpret_cast<const float*>(proc_val),
        reinterpret_cast<const float*>(row_lse),
        reinterpret_cast<const int32_t*>(row_argmax),
        reinterpret_cast<const int32_t*>(draft_sampled_scratch),
        reinterpret_cast<const int32_t*>(cu_num_logits),
        idx_mapping,
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(prefill_len),
        reinterpret_cast<const float*>(temp_ptr),
        reinterpret_cast<const int64_t*>(seed_ptr),
        reinterpret_cast<const int64_t*>(pos_scratch),
        reinterpret_cast<const float*>(draft_logits),
        dl_s0, dl_s1,
        reinterpret_cast<const int64_t*>(cached_draft_ids),
        draft_k, num_spec_steps, vocab_size,
        reinterpret_cast<int64_t*>(sampled_out),
        sampled_stride,
        reinterpret_cast<int32_t*>(num_sampled_out),
        reinterpret_cast<int32_t*>(num_rejected_out),
        R,
        rflags
    };
    bool bv = (rej_flags & 1) != 0;
    bool mm = (rej_flags & 2) != 0;
    if (bv && mm)       sparse_reject_resample_fused_kernel<true, true><<<num_reqs, 128, 0, stream>>>(args);
    else if (bv && !mm) sparse_reject_resample_fused_kernel<true, false><<<num_reqs, 128, 0, stream>>>(args);
    else if (!bv && mm) sparse_reject_resample_fused_kernel<false, true><<<num_reqs, 128, 0, stream>>>(args);
    else                sparse_reject_resample_fused_kernel<false, false><<<num_reqs, 128, 0, stream>>>(args);
    return static_cast<int>(hipGetLastError());
}

// Standalone / parity-testing entry point taking pre-gathered draft_sampled and
// pos_ptr buffers and optional BF16 input rounding (round_bf16_input).
int rdna4_sparse_rejection_sample_ex(
    const void* in_idx,
    const void* in_val,
    const void* expanded_idx_map,
    const void* draft_sampled,
    const void* expanded_local_pos,
    const void* cu_num_logits,
    const void* idx_mapping,
    const void* temp_ptr,
    const void* top_k_ptr,
    const void* top_p_ptr,
    const void* seed_ptr,
    const void* pos_ptr,
    const void* rep_pen_ptr,
    const void* freq_pen_ptr,
    const void* pres_pen_ptr,
    const void* prompt_bin_mask,
    int64_t prompt_mask_stride,
    const void* output_bin_counts,
    int64_t output_cnt_stride,
    const void* draft_logits,
    int64_t dl_s0, int64_t dl_s1,
    const void* cached_draft_ids,
    int draft_k,
    int num_spec_steps,
    void* proc_idx,
    void* proc_val,
    void* row_lse,
    void* row_argmax,
    void* sampled_out,
    int64_t sampled_stride,
    void* num_sampled_out,
    int M,
    int num_reqs,
    int R,
    int vocab_size,
    int use_penalties,
    int round_bf16_input,
    int use_block_verif,
    hipStream_t stream
) {
    if (M <= 0 || num_reqs <= 0 || R <= 0 || R > 128 || draft_k > 64) return -1;
    if ((use_block_verif & 1) && num_spec_steps > 16) return -1;
    sparse_preprocess_r128_kernel<<<M, 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(in_idx),
        reinterpret_cast<const float*>(in_val),
        reinterpret_cast<const int32_t*>(expanded_idx_map),
        reinterpret_cast<const int32_t*>(draft_sampled),
        reinterpret_cast<const int32_t*>(expanded_local_pos),
        reinterpret_cast<const float*>(temp_ptr),
        reinterpret_cast<const int32_t*>(top_k_ptr),
        reinterpret_cast<const float*>(top_p_ptr),
        reinterpret_cast<const float*>(rep_pen_ptr),
        reinterpret_cast<const float*>(freq_pen_ptr),
        reinterpret_cast<const float*>(pres_pen_ptr),
        reinterpret_cast<const int32_t*>(prompt_bin_mask),
        prompt_mask_stride,
        reinterpret_cast<const int32_t*>(output_bin_counts),
        output_cnt_stride,
        reinterpret_cast<int32_t*>(proc_idx),
        reinterpret_cast<float*>(proc_val),
        reinterpret_cast<float*>(row_lse),
        reinterpret_cast<int32_t*>(row_argmax),
        R, vocab_size, use_penalties, round_bf16_input
    );
    sparse_reject_resample_kernel<<<num_reqs, 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(proc_idx),
        reinterpret_cast<const float*>(proc_val),
        reinterpret_cast<const float*>(row_lse),
        reinterpret_cast<const int32_t*>(row_argmax),
        reinterpret_cast<const int32_t*>(draft_sampled),
        reinterpret_cast<const int32_t*>(cu_num_logits),
        reinterpret_cast<const int32_t*>(idx_mapping),
        reinterpret_cast<const float*>(temp_ptr),
        reinterpret_cast<const int64_t*>(seed_ptr),
        reinterpret_cast<const int64_t*>(pos_ptr),
        reinterpret_cast<const float*>(draft_logits),
        dl_s0, dl_s1,
        reinterpret_cast<const int64_t*>(cached_draft_ids),
        draft_k, num_spec_steps, vocab_size,
        reinterpret_cast<int64_t*>(sampled_out),
        sampled_stride,
        reinterpret_cast<int32_t*>(num_sampled_out),
        R,
        use_block_verif
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
