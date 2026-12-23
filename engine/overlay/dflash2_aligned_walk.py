"""Fused, race-free, sampler-aligned candidate tree walk and logit caching for DFlash2.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Runs once per drafting step inside DFlash2Speculator right after the drafter
scores candidate edges and produces conditional logits, immediately before
target-model verification. By default, vLLM launches _selector_walk_kernel and
_cache_draft_logits_kernel as two separate Triton kernels (adding launch
overhead and a write-after-write race when candidate token IDs overlap between
consecutive steps) and samples raw draft logits across all 16 candidates
without applying per-request top_p, top_k, min_p, or presence_penalty, causing
the target sampler to reject out-of-support draft tokens.

This hook (PAITON_OPT_DFLASH2_ALIGNED_WALK=1):
  1. Fuses walk and caching into one Triton kernel with race-free sparse erase
     (clearing only old candidate IDs absent from the new step's candidates).
  2. Applies exact per-request top_k, temperature, min_p, top_p, and committed
     plus intra-block presence_penalty before Gumbel sampling, and caches those
     filtered logits for the rejection sampler. Because rejection sampling
     verifies against the cached draft distribution, sampling stays 100%
     distribution-preserving while increasing speculative acceptance length.
"""
from functools import wraps
import sys

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax


# Device helper: mirror vLLM's target-sampler truncation pipeline (top_k ->
# temperature scaling -> min_p -> top_p) over a small candidate vector of width
# BLOCK_K (typically 16) entirely in registers using O(BLOCK_K^2) pairwise
# comparisons. Because BLOCK_K is 16, a 16x16 boolean matrix fits cleanly inside
# one wave with zero sorting passes or shared-memory synchronization.
@triton.jit
def _filter_dflash2_logits(logits, temperature, top_p, top_k, min_p, BLOCK_K: tl.constexpr):
    # Greedy decoding (temperature == 0) only cares about argmax, so skip all
    # stochastic truncation filters.
    if temperature > 0.0:
        lane = tl.arange(0, BLOCK_K)
        # Strict total order over the BLOCK_K candidates: element j precedes
        # element i iff logits[j] > logits[i], breaking ties by smaller lane
        # index. Summing across axis=1 yields each candidate's exact 0-based
        # descending rank without a sort kernel.
        precedes = (
            (logits[None, :] > logits[:, None])
            | ((logits[None, :] == logits[:, None]) & (lane[None, :] < lane[:, None]))
        )
        rank = tl.sum(precedes.to(tl.int32), axis=1)
        if top_k > 0:
            logits = tl.where(rank < top_k, logits, float('-inf'))

        # Compute numerically stable unnormalized softmax weights at the
        # request's temperature for min_p and nucleus (top_p) filtering.
        scaled = logits / tl.maximum(temperature, 1e-6)
        peak = tl.max(scaled, axis=0)
        valid_peak = peak > float('-inf')
        weight = tl.where(valid_peak, tl.exp(scaled - tl.where(valid_peak, peak, 0.0)), 0.0)
        total = tl.sum(weight, axis=0)

        # min_p filter: drop any candidate whose probability falls below
        # min_p * max_prob, then recompute the remaining probability mass so
        # subsequent top_p uses the post-min_p normalization (matching vLLM).
        if min_p > 0.0:
            max_w = tl.max(weight, axis=0)
            keep_minp = weight >= min_p * max_w
            logits = tl.where(keep_minp, logits, float('-inf'))
            weight = tl.where(keep_minp, weight, 0.0)
            total = tl.sum(weight, axis=0)

        # top_p (nucleus) filter: `earlier[i]` is the cumulative weight of all
        # strictly higher-ranked candidates. Keeping `earlier <= top_p * total`
        # retains the minimal prefix whose cumulative mass reaches top_p (and
        # always keeps rank 0 where earlier == 0).
        if top_p < 1.0:
            earlier = tl.sum(tl.where(precedes, weight[None, :], 0.0), axis=1)
            logits = tl.where(earlier <= top_p * total, logits, float('-inf'))
    return logits


# Fused candidate-tree walk + dense draft-logit cache update kernel.
#
# What stock vLLM DFlash2 does:
#   1. Launches `_selector_walk_kernel` to walk the 7-step candidate tree using
#      RAW unfiltered draft logits across all K=16 candidates (ignoring top_k,
#      top_p, min_p, and presence_penalty). Draft tokens outside the target
#      sampler's support are guaranteed to be rejected at target verification.
#   2. Launches a second kernel `_cache_draft_logits_kernel` that scatters -inf
#      to old cached token IDs and then scatters new logits to new token IDs.
#      When old and new candidate sets overlap on the same vocab ID, parallel
#      lanes can race (WAW hazard), silently overwriting a fresh logit with -inf.
#
# What this fused kernel does instead (1 program per request, num_warps=1):
#   - Walks all `num_steps` sequentially in one launch (zero inter-kernel gap).
#   - Applies committed + intra-block presence_penalty and exact per-request
#     top_k/min_p/top_p filtering BEFORE Gumbel sampling.
#   - Caches those exact filtered logits into `draft_logits` using a race-free
#     sparse erase (clearing ONLY old IDs absent from the new candidate set).
#     Because vLLM's rejection sampler verifies against the cached draft
#     distribution, filtering the draft proposal is 100% distribution-preserving.
@triton.jit
def _dflash2_aligned_walk_cache_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    top_p_ptr,
    top_k_ptr,
    min_p_ptr,
    seeds_ptr,
    tokens_ptr,
    cached_candidate_ptr,
    draft_logits_ptr,
    stride_req: tl.constexpr,
    stride_step: tl.constexpr,
    num_steps: tl.constexpr,
    top_k_width: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    WRITE_DENSE: tl.constexpr,
    HAS_PER_REQ_PARAMS: tl.constexpr,
    HAS_PRESENCE: tl.constexpr,
    bin_counts_ptr,
    bin_stride: tl.constexpr,
    presence_penalties_ptr,
):
    # Each Triton program owns one request row in the current batch and walks
    # its speculative steps [0 .. num_steps-1] sequentially.
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    k_mask = offsets < top_k_width
    # req_state_ptr maps each (row, step) slot back to the persistent request
    # state slot in GPUModelRunner; negative values mark padded/inactive rows.
    req_state = tl.load(req_state_ptr + row * num_steps)
    if req_state < 0:
        return
    # Load per-request sampling parameters once per row from persistent
    # GPUModelRunner.sampler state arrays indexed by req_state slot.
    slot64 = req_state.to(tl.int64)
    temperature = tl.load(temperature_ptr + slot64).to(tl.float32)
    seed = tl.load(seeds_ptr + slot64)
    if HAS_PER_REQ_PARAMS:
        req_top_p = tl.load(top_p_ptr + slot64).to(tl.float32)
        req_top_k = tl.load(top_k_ptr + slot64).to(tl.int32)
        req_min_p = tl.load(min_p_ptr + slot64).to(tl.float32)
    else:
        req_top_p = 1.0
        req_top_k = 0
        req_min_p = 0.0
    if HAS_PRESENCE:
        req_pres = tl.load(presence_penalties_ptr + slot64).to(tl.float32)
    else:
        req_pres = 0.0

    # `previous` holds the chosen candidate index [0..K-1] from step-1 (0 at
    # step 0, which corresponds to the anchor edge in CandidateSelector scores).
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        # Load the conditional transition scores for (step, previous -> next_k)
        # and the corresponding vocabulary IDs of the K candidate tokens.
        score_base = (flat * top_k_width + previous) * top_k_width
        logits = tl.load(
            scores_ptr + score_base + offsets, mask=k_mask, other=float('-inf')
        ).to(tl.float32)
        cand_base = flat * top_k_width
        ids = tl.load(candidate_ptr + cand_base + offsets, mask=k_mask, other=-1).to(tl.int64)

        if SAMPLE_PROBABILISTIC:
            # Apply presence penalty when active: check both already-committed
            # output tokens (bin_counts_ptr) AND draft tokens already picked in
            # earlier steps [0..step-1] of this same speculative block so we
            # match the exact penalty the target sampler will see at step `step`.
            if HAS_PRESENCE:
                if req_pres != 0.0:
                    safe_ids = tl.where(k_mask & (ids >= 0), ids, 0)
                    committed = tl.load(
                        bin_counts_ptr + slot64 * bin_stride + safe_ids,
                        mask=k_mask & (ids >= 0),
                        other=0,
                    ) > 0
                    seen = committed
                    for prev_d in range(step):
                        prev_tok = tl.load(tokens_ptr + row * num_steps + prev_d).to(tl.int64)
                        seen = seen | (ids == prev_tok)
                    logits = tl.where(seen, logits - req_pres, logits)

            # Truncate the K candidate logits to match the target sampler's
            # top_k, min_p, and top_p support before drawing from Gumbel noise.
            filtered = _filter_dflash2_logits(
                logits, temperature, req_top_p, req_top_k, req_min_p, BLOCK_K
            )
            filtered = tl.where(k_mask, filtered, float('-inf'))
        else:
            filtered = logits

        # Draw the step's draft token via vLLM's exact Gumbel-max primitive
        # (keyed by seed and sample_pos) so drafting RNG matches target RNG.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        draw = filtered.to(tl.float64 if USE_FP64 else tl.float32)
        _, index = gumbel_noised_argmax(
            draw,
            ids,
            k_mask,
            seed,
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )
        # Store the selected draft token ID and advance the tree-walk parent.
        token = tl.load(candidate_ptr + cand_base + index)
        tl.store(tokens_ptr + flat, token)
        previous = index

        # Update the dense [max_reqs, num_steps, vocab_size] draft_logits cache
        # used by the target rejection sampler on the next verify step.
        # Because `draft_logits` is vocab-sized, vLLM maintains it sparsely by
        # tracking the K candidate IDs written on the previous step (`old_ids`).
        if WRITE_DENSE:
            cache_slot = tl.load(req_state_ptr + flat).to(tl.int64)
            if cache_slot >= 0:
                cache_base = (cache_slot * num_steps + step) * top_k_width
                old_ids = tl.load(
                    cached_candidate_ptr + cache_base + offsets, mask=k_mask, other=-1
                ).to(tl.int64)
                logits_row = draft_logits_ptr + cache_slot * stride_req + step * stride_step
                # Race-free erase: compute the KxK membership matrix between
                # old_ids and new ids, and ONLY write -inf to old_ids that do
                # NOT appear in the new set. That guarantees the erase scatter
                # and the new-logit scatter target strictly disjoint addresses
                # (zero WAW hazard even without a barrier between stores).
                still_present = tl.sum(
                    ((old_ids[:, None] == ids[None, :]) & k_mask[None, :]).to(tl.int32), axis=1
                ) > 0
                erase_mask = k_mask & (old_ids >= 0) & (~still_present)
                tl.store(logits_row + tl.where(erase_mask, old_ids, 0), float('-inf'), mask=erase_mask)
                valid_new = k_mask & (ids >= 0)
                tl.store(logits_row + tl.where(valid_new, ids, 0), filtered, mask=valid_new)
                tl.store(cached_candidate_ptr + cache_base + offsets, ids, mask=k_mask)


# Hook registration point: called when vLLM's DFlash2 speculator module is
# imported. Replaces `DFlash2Speculator._generate_draft` so every drafting step
# executes our single fused sampler-aligned walk+cache kernel instead of stock
# vLLM's two separate unfiltered kernels.
def hook_dflash2_speculator(module):
    cls = getattr(module, 'DFlash2Speculator', None)
    if cls is None or getattr(cls, '_paiton_opt_aligned_walk', False):
        return
    orig_generate = cls._generate_draft

    # Replacement for DFlash2Speculator._generate_draft: runs the 5-layer draft
    # forward pass, candidate top-K head, and CandidateSelector edge scorer just
    # like stock DFlash2, then swaps the trailing two-kernel walk+cache stage
    # for `_dflash2_aligned_walk_cache_kernel`.
    @wraps(orig_generate)
    def _generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=module.CUDAGraphMode.NONE,
    ):
        # Stage 1: execute the 5-layer DFlash2 drafter backbone (typically inside
        # a captured HIP graph) to obtain per-token final hidden states.
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        # Stage 2: gather the hidden states at the speculative drafting positions
        # and run the draft LM head to get the top-K (K=16) candidate token IDs
        # and unary logits per (req, step).
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            hidden_states.flatten(0, 1)
        )
        top_k_w = getattr(self, 'top_k', None) or self.selector_top_k
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, top_k_w
        )
        unary_logits = unary_logits.view_as(candidate_ids)
        # Stage 3: score the K x K pairwise candidate transitions using the
        # low-rank CandidateSelector codebooks (intercepted into INT8 HIP by
        # dflash2_fused_ops.py when enabled). Support both newer `_score_candidates`
        # and direct `candidate_selector` vLLM APIs.
        if hasattr(self, '_score_candidates'):
            scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        else:
            anchor_token_ids = self.input_buffers.input_ids[self._anchor_indices[:num_reqs]]
            scores = self.model.model.candidate_selector(
                candidate_ids,
                unary_logits,
                hidden_states,
                anchor_token_ids,
            )

        # Stage 4: Fused sampler-aligned walk + race-free dense cache update.
        # Resolve buffer attributes across vLLM versions (candidate_sampler vs
        # inline fields on DFlash2Speculator).
        block_k = triton.next_power_of_2(top_k_w)
        write_dense = self.draft_logits is not None
        cs = getattr(self, 'candidate_sampler', None)
        sel_scores = cs.scores if cs is not None else self._selector_scores
        cached_cids = cs.cached_candidate_ids if cs is not None else self._cached_candidate_ids
        dense = self.draft_logits if write_dense else sel_scores
        s0 = dense.stride(0) if write_dense else 0
        s1 = dense.stride(1) if write_dense else 0

        # Retrieve live per-request sampling parameters (top_p/top_k/min_p) and
        # presence-penalty token bin counts from the GPUModelRunner.sampler bound
        # by `hook_model_runner_bind`. Allocate tiny static dummy pointers once
        # so unused Triton pointer args stay valid during HIP graph capture.
        sampler = getattr(self, '_paiton_opt_sampler', None)
        ss = getattr(sampler, 'sampling_states', None) if sampler is not None else None
        ps = getattr(sampler, 'penalties_state', None) if sampler is not None else None
        has_params = ss is not None
        has_pres = ps is not None and getattr(ps, 'output_bin_counts', None) is not None
        dummy_f = getattr(self, '_paiton_opt_dummy_f', None)
        if dummy_f is None:
            dummy_f = torch.zeros((1,), dtype=torch.float32, device=self.device)
            self._paiton_opt_dummy_f = dummy_f
            self._paiton_opt_dummy_i = torch.zeros((1,), dtype=torch.int32, device=self.device)
        dummy_i = self._paiton_opt_dummy_i

        top_p_ptr = ss.top_p.gpu if has_params else dummy_f
        top_k_ptr = ss.top_k.gpu if has_params else dummy_i
        min_p_ptr = ss.min_p.gpu if has_params else dummy_f
        bin_counts = ps.output_bin_counts if has_pres else dummy_i
        bin_stride = bin_counts.stride(0) if has_pres else 0
        pres_ptr = ps.presence_penalty.gpu if has_pres else dummy_f

        # Launch with num_warps=1 and enable_fp_fusion=False so Gumbel FP64/FP32
        # arithmetic matches vLLM's reference rejection sampler bit-for-bit.
        _dflash2_aligned_walk_cache_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            top_p_ptr,
            top_k_ptr,
            min_p_ptr,
            self.seeds,
            self.draft_tokens,
            cached_cids,
            dense,
            s0,
            s1,
            num_steps=self.num_speculative_steps,
            top_k_width=top_k_w,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=write_dense,
            USE_FP64=self.use_fp64_gumbel,
            WRITE_DENSE=write_dense,
            HAS_PER_REQ_PARAMS=has_params,
            HAS_PRESENCE=has_pres,
            bin_counts_ptr=bin_counts,
            bin_stride=bin_stride,
            presence_penalties_ptr=pres_ptr,
            num_warps=1,
            enable_fp_fusion=False,
        )

    cls._generate_draft = _generate_draft
    cls._paiton_opt_aligned_walk = True
    sys.stderr.write('[paiton_rdna4_opt.dflash2_walk] installed fused sampler-aligned walk+cache on DFlash2Speculator\n')
    sys.stderr.flush()


# Hook registration point: called when `vllm.v1.worker.gpu.model_runner` is
# imported. Serves two roles on GPUModelRunner:
#   1. Binds `runner.sampler` onto `runner.speculator._paiton_opt_sampler` so
#      the aligned tree walk can read live top_p/top_k/min_p and presence counts.
#   2. Fast-paths `GPUModelRunner.sample` on pure speculative decode steps to
#      slice `hidden_states[:num_tokens]` directly instead of running an eager
#      `index_select` copy of [M, 5120] BF16 hidden states before `lm_head`.
def hook_model_runner_bind(module):
    cls = getattr(module, 'GPUModelRunner', None)
    if cls is None or getattr(cls, '_paiton_opt_dflash2_bound', False):
        return
    orig_init = cls.__init__
    orig_load_model = cls.load_model
    orig_sample = cls.sample
    logged_fast_sample = [False]
    logged_sampler_bind = [False]

    # Attach the runner's Sampler instance onto the DFlash2Speculator as soon as
    # both objects exist (init order varies depending on when load_model runs).
    def _ensure_sampler_bound(runner):
        spec = getattr(runner, 'speculator', None)
        sampler = getattr(runner, 'sampler', None)
        if spec is not None and sampler is not None and getattr(spec, '_paiton_opt_sampler', None) is not sampler:
            spec._paiton_opt_sampler = sampler
            if not logged_sampler_bind[0]:
                logged_sampler_bind[0] = True
                has_ss = getattr(sampler, 'sampling_states', None) is not None
                ps = getattr(sampler, 'penalties_state', None)
                has_ps = ps is not None and getattr(ps, 'output_bin_counts', None) is not None
                sys.stderr.write(
                    f'[paiton_rdna4_opt.dflash2_walk] bound GPUModelRunner.sampler -> speculator '
                    f'(has_params={has_ss}, has_pres={has_ps})\n'
                )
                sys.stderr.flush()

    # Bind after __init__ if speculator and sampler are already constructed.
    @wraps(orig_init)
    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _ensure_sampler_bound(self)

    # Bind again after load_model, which is where speculator is normally built.
    @wraps(orig_load_model)
    def _patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        _ensure_sampler_bound(self)
        return res

    # Zero-copy fast path for GPUModelRunner.sample during speculative decode.
    # Stock vLLM gathers `hidden_states[input_batch.logits_indices]` via an
    # eager `index_select` even when every single token in the batch needs
    # logits (all pure spec-decode steps). Slicing `hidden_states[:M]` avoids
    # that extra kernel launch and HBM round-trip on every decode step.
    @wraps(orig_sample)
    def _fast_sample(self, hidden_states, input_batch, grammar_output):
        _ensure_sampler_bound(self)
        # On pure spec-decode steps where num_tokens == len(logits_indices),
        # logits_indices is strictly [0..num_tokens-1]. Slicing directly avoids
        # an eager [M, 5120] BF16 index_select copy on every decode step.
        if (
            self.batch_sharder is None
            and grammar_output is None
            and not input_batch.has_prefill
            and input_batch.num_reqs > 0
            and input_batch.num_draft_tokens > 0
            and self.rejection_sampler is not None
            and self.speculator is not None
            and input_batch.num_tokens == int(input_batch.logits_indices.shape[0])
        ):
            sample_hidden_states = hidden_states[: input_batch.num_tokens]
            # Cooperate with Paiton's `paiton_verifyhead` fast lm_head hook if
            # loaded: arm it right before compute_logits and disarm right after,
            # matching stock GPUModelRunner.sample's exact lifecycle.
            _paiton_vh = sys.modules.get('paiton_verifyhead')
            if _paiton_vh is not None:
                try:
                    _paiton_vh.before_compute_logits(self, input_batch, None)
                except Exception:
                    pass
            logits = self.model.compute_logits(sample_hidden_states)
            if _paiton_vh is not None:
                try:
                    _paiton_vh._state['lp']._paiton_fast_ok = False
                except Exception:
                    pass
            # Run rejection sampling directly against our filtered draft_logits.
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                self.speculator.draft_logits,
                None,
            )
            if not logged_fast_sample[0]:
                logged_fast_sample[0] = True
                sys.stderr.write(
                    f'[paiton_rdna4_opt.dflash2_walk] FIRST LIVE zero-copy sample_hidden_states M={input_batch.num_tokens}\n'
                )
                sys.stderr.flush()
            return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected
        # Prefill, structured-output grammar, or sharded batches use stock sample.
        return orig_sample(self, hidden_states, input_batch, grammar_output)

    cls.__init__ = _patched_init
    cls.load_model = _patched_load_model
    cls.sample = _fast_sample
    cls._paiton_opt_dflash2_bound = True
