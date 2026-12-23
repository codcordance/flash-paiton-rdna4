"""Bridge Paiton lazy GDN state materialization with vLLM prefix caching (mamba_cache_mode='align').

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks vLLM's MambaHybridModelState and Paiton's paiton_gdn_lazy across the 48
Gated DeltaNet (GDN) recurrent layers during speculative decode state save and
restore. With --enable-prefix-caching, vLLM selects mamba_cache_mode='align'
to keep speculative rollback checkpoints for GDN states, and stock Paiton
disables PAITON_RT_GDN_LAZY under align mode, forcing eager full copies of all
48 layers' [48 heads x 128 x 128] recurrent state tensors inside precopy and
postprocess_align Triton kernels before knowing how many draft tokens accept.

This hook unlocks lazy state materialization under align mode cleanly:
  1. Allows num_speculative_blocks=1 for GDN layers under align mode and fixes
     paiton_gdn_lazy._Tables.__init__ for dict copy_funcs and temporal_enabled().
  2. Adds a LAZY_TEMPORAL skip in precopy and postprocess_align Triton kernels
     (with a compact TEMPORAL_TILES=1 precopy grid) and delegates actual state
     materialization to paiton_gdn_lazy.materialize(mode 0 / 1).
  3. Preserves batch-order block_table indexing via aligned_index_block_table_ptrs
     so prefix-cache hits stay 100% exact.
"""
from functools import wraps
import inspect
import linecache
import os
import sys
import textwrap

import torch


# Environment check for Paiton's lazy GDN state materialization runtime flag.
def _lazy_env_enabled() -> bool:
    return os.environ.get('PAITON_RT_GDN_LAZY', '0') == '1'


# Thin lazy-import helpers so this overlay can hook vLLM modules before Paiton
# runtime modules have been imported into sys.modules.
def _import_gdn_lazy():
    import paiton_gdn_lazy as mod
    return mod


def _import_gdn():
    import paiton_gdn as mod
    return mod


def _import_pdk():
    import pdk as mod
    return mod


# Patch 1/4 (`vllm.model_executor.layers.mamba.abstract`):
# Under --enable-prefix-caching, vLLM selects `mamba_cache_mode='align'` so
# speculative decode can snapshot and roll back GDN recurrent states cleanly at
# block boundaries (e.g., 1600-token Mamba blocks). Stock Paiton r8 refuses
# `PAITON_RT_GDN_LAZY=1` whenever `mamba_cache_mode='align'`, forcing vLLM to
# allocate N=7 speculative state slots per request and eagerly copy all 48
# layers' [48, 128, 128] recurrent tensors every step.
#
# This patch lifts that refusal: it reduces `num_speculative_blocks` from 7 to
# 1 (just one lightweight stash slot per request for lazy replay) and optionally
# reserves 1 prefill checkpoint block when PAITON_OPT_GDN_PREFILL_CKPT=1.
def _patch_abstract(module):
    if getattr(module, '_paiton_opt_lazy_align', False):
        return

    # Replacement helper queried by Paiton's KV-cache sizing logic to decide how
    # many speculative GDN state blocks to reserve per sequence.
    def _radiance_lazy_spec_blocks(layer, vllm_config):
        n = vllm_config.num_speculative_tokens
        if (
            0 < n <= 7
            and _lazy_env_enabled()
            and 'GDN' in str(getattr(layer.mamba_type, 'name', layer.mamba_type)).upper()
        ):
            mode = vllm_config.cache_config.mamba_cache_mode
            if mode not in ('none', 'align'):
                raise RuntimeError(f'GDN Lazy align overlay supports none/align only, got {mode!r}')
            # 1 speculative block suffices because lazy GDN stashes the 1..7
            # token (k, v, g, beta) deltas instead of full [48, 128, 128] states.
            return 1
        return n

    module._radiance_lazy_spec_blocks = _radiance_lazy_spec_blocks
    module._paiton_lazy_spec_blocks = _radiance_lazy_spec_blocks
    mamba_base = getattr(module, 'MambaBase', None)
    if mamba_base is not None and hasattr(mamba_base, 'get_kv_cache_spec'):
        orig_get_spec = mamba_base.get_kv_cache_spec

        # Wrap MambaBase.get_kv_cache_spec so the MambaSpec dataclass returned
        # to vLLM's KVCacheManager reflects both num_speculative_blocks=1 (lazy
        # stash) and num_prefill_checkpoint_blocks=1 (internal GDN prefill
        # checkpointing in prefill_opt.py, alignment=1).
        @wraps(orig_get_spec)
        def _wrapped_get_kv_cache_spec(self, vllm_config):
            spec = orig_get_spec(self, vllm_config)
            if spec is not None and 'GDN' in str(getattr(self.mamba_type, 'name', self.mamba_type)).upper():
                import dataclasses
                updates = {}
                mode = vllm_config.cache_config.mamba_cache_mode
                if _lazy_env_enabled():
                    n = getattr(vllm_config, 'num_speculative_tokens', 0) or 0
                    if (
                        0 < n <= 7
                        and getattr(spec, 'num_speculative_blocks', 0) > 1
                        and mode in ('none', 'align')
                    ):
                        updates['num_speculative_blocks'] = 1
                if (
                    os.environ.get('PAITON_OPT_GDN_PREFILL_CKPT', '0') == '1'
                    and mode == 'align'
                    and hasattr(spec, 'num_prefill_checkpoint_blocks')
                    and getattr(spec, 'num_prefill_checkpoint_blocks', 0) == 0
                ):
                    updates['num_prefill_checkpoint_blocks'] = 1
                    updates['prefill_checkpoint_alignment'] = 1
                if updates:
                    spec = dataclasses.replace(spec, **updates)
            return spec

        mamba_base.get_kv_cache_spec = _wrapped_get_kv_cache_spec

    module._paiton_opt_lazy_align = True
    sys.stderr.write('[paiton_rdna4_opt.gdn_lazy_align] lifted mamba_cache_mode=align refusal in abstract.py\n')
    sys.stderr.flush()


# Patch 2/4 (`paiton_gdn_lazy` / `radiance_gdn_lazy`):
# Fixes three vLLM 0.32 + align-mode incompatibilities in stock Paiton r8's
# lazy GDN materializer:
#   1. `temporal_enabled`: inspects UniformTypeKVCacheSpecs nested `.kv_cache_specs`
#      so align-mode hybrid groups are recognized as lazy-enabled.
#   2. `_Tables.__init__`: handles `mamba_state_copy_funcs` being a dict keyed
#      by `mamba_type` (vLLM 0.32 format) instead of a flat tuple.
#   3. `materialize`: converts vLLM V2's int64 `idx_mapping` to contiguous int32
#      (preventing upper-32-bit zero reads from corrupting unrelated requests!)
#      and temporarily swaps `ctx.block_table_ptrs` to batch-order
#      `aligned_index_block_table_ptrs` so libpdk indexes the right block rows.
def _patch_radiance_gdn_lazy(module):
    if getattr(module, '_paiton_opt_lazy_align', False):
        return

    # Return True iff lazy GDN is enabled globally and at least one Mamba KV
    # cache group contains a GDN spec configured with num_speculative_blocks=1.
    def temporal_enabled(kv_cache_config, mamba_group_ids) -> bool:
        if not module.ENABLED:
            return False
        for gid in mamba_group_ids:
            grp = kv_cache_config.kv_cache_groups[gid]
            spec = grp.kv_cache_spec
            # Handle both grouped UniformTypeKVCacheSpecs and standalone specs.
            specs = spec.kv_cache_specs.values() if hasattr(spec, 'kv_cache_specs') else (spec,)
            for s in specs:
                if (
                    getattr(s, 'num_speculative_blocks', 0) == 1
                    and 'GDN' in str(getattr(s, 'mamba_type', '')).upper()
                ):
                    return True
        return False

    # Replacement for `paiton_gdn_lazy._Tables.__init__`: builds the GPU pointer
    # tables (recurrent state base ptrs, slot byte strides, group IDs, and
    # per-layer A_log/dt_bias gate params) across all 48 GDN layers so a single
    # `pdk.gdn_lazy_materialize_k128_v128_bf16_*` launch replays all layers at once.
    def _fixed_tables_init(self, ctx, kv_cache_config, forward_context):
        gdn_mod = _import_gdn()
        from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
        from vllm.v1.worker.mamba_utils import _get_mamba_spec_for_layer

        raw_copy_funcs = getattr(ctx, '_paiton_copy_funcs', None) or getattr(ctx, '_radiance_copy_funcs', None)
        ptrs, strides, groups, alogs, dtbs = [], [], [], [], []
        self.keep = []
        geom = None
        for g_local, gid in enumerate(ctx.mamba_group_ids):
            kv_group = kv_cache_config.kv_cache_groups[gid]
            for name in kv_group.layer_names:
                layer = forward_context[name]
                # vLLM 0.32 passes a dict {mamba_type: tuple[copy_fn, ...]}
                # whereas earlier vLLM passed a flat sequence; handle both.
                if isinstance(raw_copy_funcs, dict):
                    mspec = _get_mamba_spec_for_layer(kv_group, name)
                    copy_funcs = tuple(raw_copy_funcs[mspec.mamba_type])
                else:
                    copy_funcs = tuple(raw_copy_funcs)
                a_log, dt_bias = gdn_mod._gate_params(layer)
                # Keep gate tensors referenced so their device pointers stay live.
                self.keep.append((a_log, dt_bias))
                # Collect only temporal (recurrent SSM) state tensors, skipping
                # the tiny conv1d ring-buffer states (handled by Triton copy).
                for st_idx, state in enumerate(layer.kv_cache):
                    if st_idx >= len(copy_funcs) or copy_funcs[st_idx] is not get_temporal_copy_spec:
                        continue
                    ptrs.append(state.data_ptr())
                    strides.append(state.stride(0) * state.element_size())
                    groups.append(g_local)
                    alogs.append(a_log.data_ptr())
                    dtbs.append(dt_bias.data_ptr())
                    # Verify every GDN layer shares identical (H, Hg, K, V, stride, dtype).
                    g = (
                        layer.num_v_heads // layer.tp_size,
                        layer.num_k_heads // layer.tp_size,
                        layer.head_k_dim,
                        layer.head_v_dim,
                        state.stride(1),
                        state.dtype,
                    )
                    if geom is None:
                        geom = g
                    elif g != geom:
                        raise RuntimeError(f'lazy GDN: layer {name} geometry {g} != {geom}')
        if not ptrs:
            raise RuntimeError('lazy GDN: found 0 temporal states in _Tables')
        # Upload all per-layer metadata arrays to GPU once during initialization.
        dev = torch.device('cuda')
        self.state_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=dev)
        self.slot_strides = torch.tensor(strides, dtype=torch.int64, device=dev)
        self.group_idx = torch.tensor(groups, dtype=torch.int32, device=dev)
        self.alog_ptrs = torch.tensor(alogs, dtype=torch.int64, device=dev)
        self.dtb_ptrs = torch.tensor(dtbs, dtype=torch.int64, device=dev)
        self.n = len(ptrs)
        self.H, self.Hg, self.K, self.V, self.st_head, self.dtype = geom
        # Select the matching FP16 or FP32 recurrent-state materializer in libpdk.
        pdk_mod = _import_pdk()
        tag = {torch.float16: 'f16state', torch.float32: 'fp32state'}.get(self.dtype)
        if tag is None:
            raise RuntimeError(f'lazy GDN: no materialize kernel for a {self.dtype} state cache')
        self.fn = getattr(pdk_mod, f'gdn_lazy_materialize_k128_v128_bf16_{tag}')
        module._log(
            f'materialize tables (dict-fixed): {self.n} temporal states, '
            f'H {self.H} Hg {self.Hg} st_head {self.st_head} state {self.dtype}'
        )

    orig_materialize = module.materialize

    # Safe wrapper around `paiton_gdn_lazy.materialize(ctx, mode, ...)` where
    # mode=0 is precopy (materialize committed prefix into dst block before a
    # block-boundary advance) and mode=1 is postprocess_align (materialize exact
    # accepted-token state after rejection sampling).
    def _fixed_materialize(ctx, mode, num_reqs, a, b, c, idx_mapping):
        # vLLM V2 passes InputBatch.idx_mapping as torch.int64, while libpdk/libr4d's
        # gdn_lazy_materialize takes const int32_t* idx_mapping. Passing raw
        # int64 data_ptr caused odd batch rows to read the upper 32 zero bits
        # (= req 0) and corrupt unrelated requests' states!
        # Reuse a persistent GPU scratch buffer `_radiance_lazy_im32` so this
        # narrowing copy is allocation-free on the hot path.
        if idx_mapping is not None and (idx_mapping.dtype != torch.int32 or not idx_mapping.is_contiguous()):
            buf = getattr(ctx, '_radiance_lazy_im32', None)
            n = idx_mapping.shape[0]
            if buf is None or buf.shape[0] < n or buf.device != idx_mapping.device:
                buf = torch.empty(max(n, 64), dtype=torch.int32, device=idx_mapping.device)
                ctx._radiance_lazy_im32 = buf
            im32 = buf[:n]
            im32.copy_(idx_mapping)
            idx_mapping = im32
        # Guarantee all three integer index arguments (a, b, c) are contiguous int32.
        if a.dtype != torch.int32 or not a.is_contiguous():
            a = a.to(torch.int32).contiguous()
        if b.dtype != torch.int32 or not b.is_contiguous():
            b = b.to(torch.int32).contiguous()
        if c.dtype != torch.int32 or not c.is_contiguous():
            c = c.to(torch.int32).contiguous()
        # In vLLM 0.32+, ctx.block_table_ptrs is indexed by req_idx (persistent slot)
        # while ctx.aligned_index_block_table_ptrs holds the batch_idx-ordered
        # input_block_tables that libpdk::gdn_lazy_materialize indexes by batch_idx.
        # Temporarily swap to aligned_index_block_table_ptrs during the C++ call
        # and restore in `finally` so vLLM's own Triton kernels still see req_idx order.
        aligned_bt = getattr(ctx, 'aligned_index_block_table_ptrs', None)
        if aligned_bt is not None and aligned_bt is not ctx.block_table_ptrs:
            orig_bt = ctx.block_table_ptrs
            ctx.block_table_ptrs = aligned_bt
            try:
                return orig_materialize(ctx, mode, num_reqs, a, b, c, idx_mapping)
            finally:
                ctx.block_table_ptrs = orig_bt
        return orig_materialize(ctx, mode, num_reqs, a, b, c, idx_mapping)

    module.temporal_enabled = temporal_enabled
    module._Tables.__init__ = _fixed_tables_init
    module.materialize = _fixed_materialize
    module._paiton_opt_lazy_align = True
    sys.stderr.write(f'[paiton_rdna4_opt.gdn_lazy_align] patched {module.__name__} (_Tables dict fix + temporal_enabled + int32 idx_mapping)\n')
    sys.stderr.flush()


# Source-level Triton kernel cloner: takes stock vLLM's `precopy_mamba_align_fused_kernel`
# or `postprocess_mamba_fused_kernel`, injects a compile-time `LAZY_TEMPORAL`
# constexpr flag, and short-circuits temporal SSM states (`state_conv_widths == 0`)
# before `_copy_mamba_state_block(...)` so Triton only copies the tiny conv1d
# states while `paiton_gdn_lazy.materialize` handles the huge [48, 128, 128]
# recurrent states lazily.
def _clone_kernel_with_lazy_skip(orig_kernel, new_name, module_globals, allow_null_stash_copy=False):
    """Clone a Triton mamba copy kernel adding `LAZY_TEMPORAL: tl.constexpr = False` skip.

    When allow_null_stash_copy=True (precopy), if a temporal state has token_bias == 0
    and bt[src_col + 1] == 0 (NULL_BLOCK, which occurs during chunked prefill or
    prefix-cache hit resumes when dst_col >= src_col + 2 and MambaManager relocates
    the speculative block), libr4d's gdn_lazy_materialize skips the copy because
    stash_blk == 0. In that exact case, let Triton perform the direct block copy!
    """
    # Extract the original Triton JIT Python source and locate the exact
    # signature and inner copy call anchors.
    src = textwrap.dedent(inspect.getsource(orig_kernel.fn))
    sig_anchor = 'TEMPORAL_TILES: tl.constexpr = 1,'
    call_anchor = '_copy_mamba_state_block('
    if src.count(sig_anchor) != 1 or src.count(call_anchor) != 1:
        raise RuntimeError(f'Cannot patch {orig_kernel.__name__}: unexpected source layout')
    src = src.replace(
        sig_anchor,
        sig_anchor + '\n    LAZY_TEMPORAL: tl.constexpr = False,',
        1,
    )
    if allow_null_stash_copy:
        # Match _copy_mamba_state_block's row index: req_idx in vLLM 0.32+, batch_idx in vLLM 0.29.
        # In precopy, if `token_bias == 0` AND the speculative stash column
        # `bt[row, src_col + 1]` is NULL_BLOCK (0), libpdk's materializer will
        # skip it, so we let Triton execute the exact direct copy to preserve
        # bit-exactness across prefix-cache hit resumes and chunked prefills.
        _call_tail = src.split(call_anchor, 1)[1][:120]
        _bt_row_var = 'req_idx' if ('req_idx,' in _call_tail and 'batch_idx,' not in _call_tail) else 'batch_idx'
        guard = (
            'if LAZY_TEMPORAL:\n'
            '        if tl.load(state_conv_widths_ptr + state_idx) == 0:\n'
            '            if token_bias != 0:\n'
            '                return\n'
            '            _lazy_gid = tl.load(state_group_indices_ptr + state_idx)\n'
            '            _lazy_bt = tl.load(block_table_ptrs_ptr + _lazy_gid).to(tl.pointer_type(tl.int32))\n'
            f'            _lazy_st = tl.load(_lazy_bt + {_bt_row_var} * block_table_stride_req + src_col + 1)\n'
            '            if _lazy_st != 0:\n'
            '                return\n'
            '    '
        )
    else:
        # In postprocess_align, libpdk's materializer always handles all
        # temporal states unconditionally, so Triton returns immediately.
        guard = (
            'if LAZY_TEMPORAL:\n'
            '        if tl.load(state_conv_widths_ptr + state_idx) == 0:\n'
            '            return\n'
            '    '
        )
    # Inject the guard, rename the kernel, register synthetic source in
    # linecache (required by Triton's AST inspector), and compile into module ns.
    src = src.replace(call_anchor, guard + call_anchor, 1)
    old_def = f'def {orig_kernel.fn.__name__}('
    src = src.replace(old_def, f'def {new_name}(', 1)
    if not src.lstrip().startswith('@triton.jit'):
        src = '@triton.jit(do_not_specialize=["num_reqs"])\n' + src
    filename = f'<paiton-rdna4-opt-{new_name}>'
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    ns = dict(module_globals)
    exec(compile(src, filename, 'exec'), ns)
    return ns[new_name]


# Patch 3/4 (`vllm.v1.worker.mamba_utils`):
# Hooks `MambaSpecDecodeGPUContext` so precopy and postprocess_align run our
# cloned `LAZY_TEMPORAL=True, TEMPORAL_TILES=1` Triton kernels (cutting the
# Triton grid 16x because conv1d states only use tile 0) paired with
# `paiton_gdn_lazy.materialize(mode=0 / mode=1)` for the 48 temporal GDN states.
def _patch_mamba_utils(module):
    if getattr(module, '_paiton_opt_lazy_align', False):
        return
    cls = module.MambaSpecDecodeGPUContext
    # Clone both vLLM align-mode Triton kernels once at module import time.
    lazy_precopy_kernel = _clone_kernel_with_lazy_skip(
        module.precopy_mamba_align_fused_kernel,
        'precopy_mamba_align_fused_lazy_kernel',
        vars(module),
        allow_null_stash_copy=True,
    )
    lazy_post_kernel = _clone_kernel_with_lazy_skip(
        module.postprocess_mamba_fused_kernel,
        'postprocess_mamba_fused_lazy_kernel',
        vars(module),
        allow_null_stash_copy=False,
    )

    orig_init = cls.initialize_from_forward_context

    # Wrap context initialization to patch `paiton_gdn_lazy` (in case it was
    # imported late), stash kv_cache/forward_context/copy_funcs handles needed
    # by `_fixed_tables_init`, and cache `_radiance_lazy_temporal`.
    @wraps(orig_init)
    def initialize_from_forward_context(
        self, kv_cache_config, forward_context, mamba_state_copy_funcs, block_tables, *args, **kwargs
    ):
        if not self.is_initialized:
            gdn_lazy = _import_gdn_lazy()
            _patch_radiance_gdn_lazy(gdn_lazy)
            self._radiance_kv_cfg = kv_cache_config
            self._radiance_fwd_ctx = forward_context
            self._radiance_copy_funcs = mamba_state_copy_funcs
            self._paiton_kv_cfg = kv_cache_config
            self._paiton_fwd_ctx = forward_context
            self._paiton_copy_funcs = mamba_state_copy_funcs
            self._radiance_lazy_temporal = gdn_lazy.temporal_enabled(
                kv_cache_config, self.mamba_group_ids
            )
            sys.stderr.write(
                f'[paiton_rdna4_opt.gdn_lazy_align] MambaSpecDecodeGPUContext initialized: '
                f'lazy_temporal={self._radiance_lazy_temporal}\n'
            )
            sys.stderr.flush()
        return orig_init(self, kv_cache_config, forward_context, mamba_state_copy_funcs, block_tables, *args, **kwargs)

    orig_precopy = cls.run_fused_precopy
    orig_postalign = cls.run_fused_postprocess_align

    # Pre-step state alignment: copies conv1d states (and any rare null-stash
    # temporal blocks) with a 16x-smaller Triton grid, then runs libpdk mode=0
    # materialization to advance any pending lazy GDN states into the new block.
    @wraps(orig_precopy)
    def run_fused_precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping):
        if num_reqs == 0 or not self.is_initialized:
            return
        lazy_t = getattr(self, '_radiance_lazy_temporal', False)
        if not lazy_t:
            return orig_precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping)
        total_states = self.num_states
        # LAZY_TEMPORAL skips temporal states on 99.9% of steps; TEMPORAL_TILES=1 keeps
        # exact fallback copy on rare null-stash prefill resumes while cutting grid 16x.
        grid = (num_reqs, total_states, 1)
        lazy_precopy_kernel[grid](
            state_idx_gpu, src_col_gpu, token_bias_gpu,
            self.block_table_ptrs, self.block_table_stride_req,
            self.state_base_addrs, self.state_block_strides,
            self.state_elem_sizes, self.state_inner_sizes,
            self.state_conv_widths, self.state_group_indices,
            self.state_dim_row_count, self.state_dim_row_stride,
            idx_mapping, num_reqs,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=module.is_conv_state_dim_first(),
            HAS_IDX_MAPPING=idx_mapping is not None,
            TEMPORAL_TILES=1,
            LAZY_TEMPORAL=True,
        )
        _import_gdn_lazy().materialize(
            self, 0, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping
        )

    # Post-step state alignment: first runs libpdk mode=1 materialization to
    # commit the exact accepted-token temporal GDN state (rolling back rejected
    # speculative tokens lazily), snapshots `num_accepted_tokens_gpu` (matching
    # vLLM's aliasing contract), and runs our 16x-smaller Triton postprocess
    # kernel to commit conv1d states and reset accepted counters.
    @wraps(orig_postalign)
    def run_fused_postprocess_align(
        self, num_reqs, num_accepted_tokens_gpu, state_idx_gpu, new_num_computed_tokens_gpu, idx_mapping
    ):
        if num_reqs == 0 or not self.is_initialized:
            return
        lazy_t = getattr(self, '_radiance_lazy_temporal', False)
        if not lazy_t:
            return orig_postalign(
                self, num_reqs, num_accepted_tokens_gpu, state_idx_gpu,
                new_num_computed_tokens_gpu, idx_mapping,
            )
        _import_gdn_lazy().materialize(
            self, 1, num_reqs, num_accepted_tokens_gpu, state_idx_gpu,
            new_num_computed_tokens_gpu, idx_mapping,
        )
        num_accepted_tokens_snapshot = self.num_accepted_tokens_out
        num_accepted_tokens_snapshot.copy_(num_accepted_tokens_gpu)
        total_states = self.num_states
        # LAZY_TEMPORAL skips all temporal states unconditionally in postprocess_align,
        # and conv states only ever execute on tile_idx == 0 -> TEMPORAL_TILES=1 (16x smaller grid!)
        grid = (num_reqs, total_states, 1)
        lazy_post_kernel[grid](
            num_accepted_tokens_snapshot, state_idx_gpu, None,
            new_num_computed_tokens_gpu, None,
            self.block_table_ptrs, self.block_table_stride_req,
            self.state_base_addrs, self.state_block_strides,
            self.state_elem_sizes, self.state_inner_sizes,
            self.state_conv_widths, self.state_group_indices,
            self.state_dim_row_count, self.state_dim_row_stride,
            num_accepted_tokens_gpu, idx_mapping, num_reqs,
            block_size=self.block_size,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=module.is_conv_state_dim_first(),
            HAS_IDX_MAPPING=True,
            PRECOMPUTED_NEW_COMPUTED=True,
            TEMPORAL_TILES=1,
            LAZY_TEMPORAL=True,
        )

    cls.initialize_from_forward_context = initialize_from_forward_context
    cls.run_fused_precopy = run_fused_precopy
    cls.run_fused_postprocess_align = run_fused_postprocess_align
    module._paiton_opt_lazy_align = True
    sys.stderr.write('[paiton_rdna4_opt.gdn_lazy_align] hooked mamba_utils (precopy + postprocess_align)\n')
    sys.stderr.flush()


# Patch 4/4 (`vllm.v1.worker.gpu.model_states.mamba_hybrid`):
# Non-boundary align fast-skip for `MambaHybridModelState`.
#
# Why this is bit-exact across 1600-token Mamba block boundaries:
# In align mode, precopy and postprocess_align only have real work to do when a
# request is freshly admitted (first 2 steps after prefill/prefix-cache resume),
# is currently prefilling, or is about to cross a Mamba block boundary (every
# `block_size` tokens, typically 1600 tokens). On the other ~92% of pure decode
# steps, every sequence stays strictly inside its current block (`margin <=
# seq_ub % bs <= bs - margin` with conservative 64-token margin >> max 8 tokens
# per spec step), so precopy and postprocess_align are pure no-ops except for
# scattering `num_sampled` into `num_accepted_tokens_gpu`. Skipping those two
# kernel pairs completely eliminates their launch overhead while guaranteeing
# every boundary-crossing step still runs full align bookkeeping bit-exactly.
def _patch_mamba_hybrid_state(module):
    if getattr(module, '_paiton_opt_align_fast_skip', False):
        return
    if os.environ.get('PAITON_OPT_GDN_ALIGN_FAST_SKIP', '1') != '1':
        return
    cls = getattr(module, 'MambaHybridModelState', None)
    if cls is None:
        return
    import numpy as np

    orig_init = cls.__init__
    orig_add_req = cls.add_request
    orig_preprocess = cls.preprocess_state
    orig_postprocess = cls.postprocess_state
    scatter_kernel = getattr(module, '_scatter_num_accepted_kernel', None)
    if scatter_kernel is None:
        return

    # Initialize per-request warm-up counters (`_paiton_opt_fresh_steps=2`) so
    # newly admitted requests always execute full align preprocess/postprocess
    # for their first 2 steps before becoming eligible for non-boundary skip.
    @wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._paiton_opt_fresh_steps = np.full(self.max_num_reqs, 2, dtype=np.int32)
        self._paiton_opt_skip_postprocess = False
        self._paiton_opt_skip_nreqs = 0
        self._paiton_opt_skip_logged = False

    # Reset the 2-step warm-up counter whenever a request slot is reused.
    @wraps(orig_add_req)
    def add_request(self, req_index, new_req_data):
        orig_add_req(self, req_index, new_req_data)
        self._paiton_opt_fresh_steps[req_index] = 2

    # Fast-skip guard in `preprocess_state`: runs purely on CPU metadata (zero
    # GPU sync). If every active request is past its 2 warm-up steps, none are
    # prefilling, every scheduled query length is <= 16, and every sequence's
    # upper-bound length stays at least `margin=64` tokens away from both sides
    # of any `bs`-token block boundary (e.g. 1600), skip precopy entirely and
    # arm `_paiton_opt_skip_postprocess=True` for the paired postprocess call.
    @wraps(orig_preprocess)
    def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
        self._paiton_opt_skip_postprocess = False
        self._paiton_opt_skip_nreqs = 0
        if (
            self._align_mode
            and self.recoverssm is None
            and self._mamba_ctx is not None
            and self._mamba_ctx.is_initialized
            and getattr(self._mamba_ctx, '_radiance_lazy_temporal', False)
        ):
            num_reqs = int(input_batch.num_reqs)
            if num_reqs > 0:
                idx_np = input_batch.idx_mapping_np[:num_reqs]
                fresh = self._paiton_opt_fresh_steps
                has_fresh = False
                for r in idx_np:
                    ri = int(r)
                    if ri >= 0 and fresh[ri] > 0:
                        fresh[ri] -= 1
                        has_fresh = True
                if (
                    not has_fresh
                    and not np.any(input_batch.is_prefilling_np)
                    and int(input_batch.num_scheduled_tokens.max()) <= 16
                ):
                    _, mamba_spec = self._get_mamba_group_info(kv_cache_config)
                    bs = int(mamba_spec.block_size)
                    # Conservative 64-token margin accounts for async-scheduling
                    # 1-step upper-bound drift + max 8 spec tokens per step.
                    margin = 64
                    if bs >= 256:
                        seq_ub = input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy()
                        rem = seq_ub % bs
                        if bool(np.all(seq_ub >= margin)) and bool(np.all((rem >= margin) & (rem <= bs - margin))):
                            self._paiton_opt_skip_postprocess = True
                            self._paiton_opt_skip_nreqs = num_reqs
                            if not self._paiton_opt_skip_logged:
                                self._paiton_opt_skip_logged = True
                                sys.stderr.write(
                                    f'[paiton_rdna4_opt.gdn_lazy_align] FIRST LIVE non-boundary align fast-skip '
                                    f'(num_reqs={num_reqs}, block_size={bs}, margin={margin})\n'
                                )
                                sys.stderr.flush()
                            return
        # Boundary-approaching, prefill, or fresh steps run full align preprocess.
        return orig_preprocess(self, input_batch, block_tables, kv_cache_config, num_computed_tokens)

    # Paired fast-skip in `postprocess_state`: when `preprocess_state` proved no
    # request could cross a block boundary this step, only scatter `num_sampled`
    # into `self.num_accepted_tokens_gpu` (so the next step's lazy GDN verify
    # knows how many speculative tokens survived) and skip `run_fused_postprocess_align`.
    @wraps(orig_postprocess)
    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        can_skip = self._paiton_opt_skip_postprocess
        skip_nreqs = self._paiton_opt_skip_nreqs
        self._paiton_opt_skip_postprocess = False
        self._paiton_opt_skip_nreqs = 0
        if (
            can_skip
            and self.recoverssm is None
            and not isinstance(num_sampled, int)
            and idx_mapping.shape[0] == skip_nreqs
            and skip_nreqs > 0
        ):
            scatter_kernel[(skip_nreqs,)](
                idx_mapping,
                num_sampled,
                self.num_accepted_tokens_gpu,
            )
            return
        return orig_postprocess(self, idx_mapping, num_sampled, num_computed_tokens)

    cls.__init__ = __init__
    cls.add_request = add_request
    cls.preprocess_state = preprocess_state
    cls.postprocess_state = postprocess_state
    module._paiton_opt_align_fast_skip = True
    sys.stderr.write('[paiton_rdna4_opt.gdn_lazy_align] hooked MambaHybridModelState (non-boundary align fast-skip)\n')
    sys.stderr.flush()


# Hook registration dispatcher: invoked by our import-time MetaPathFinder for
# each of the four target modules that coordinate lazy GDN under align mode.
def hook_module(module):
    name = module.__name__
    if name == 'vllm.model_executor.layers.mamba.abstract':
        _patch_abstract(module)
    elif name in ('radiance_gdn_lazy', 'paiton_gdn_lazy'):
        _patch_radiance_gdn_lazy(module)
    elif name == 'vllm.v1.worker.mamba_utils':
        _patch_mamba_utils(module)
    elif name == 'vllm.v1.worker.gpu.model_states.mamba_hybrid':
        _patch_mamba_hybrid_state(module)
