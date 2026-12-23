"""Import-time MetaPathFinder that hooks Paiton and vLLM modules without modifying upstream code.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Installed at process startup (via sitecustomize / launch.py) before vLLM
imports any model, scheduler, attention, or Paiton adapter module. Because
vLLM and stock Paiton wire every forward pass, linear adapter, attention
backend, speculator, and scheduler directly at import time, wrapping
sys.meta_path loaders for the 29 modules in _TARGETS lets each hook apply
once right after module execution without forking or patching files on disk.

Also disables torch._inductor's indirect-indexing runtime asserts
(PAITON_OPT_NO_IND_ASSERT=1) so compiled Triton kernels do not emit per-step
device bounds checks or hostcalls on PCIe setups without atomics.
"""
import importlib.abc
import os
import sys

# Process-wide idempotency guard so repeated calls to install() (e.g. from both
# sitecustomize and worker subprocess bootstrap) do not stack duplicate finders.
_INSTALLED = False

# Exact set of module names intercepted at import time. Checking a flat set in
# _Finder.find_spec keeps import overhead near zero for the thousands of other
# modules loaded by Python, PyTorch, and vLLM.
_TARGETS = {
    # PyTorch Inductor codegen config (PCIe atomics / hostcall workaround).
    'torch._inductor.config',
    # Stock Paiton core kernels, GDN recurrence, and verification LM head.
    'paiton_gdn',
    'paiton_gdn_lazy',
    'paiton_verifyhead',
    'paiton_kernels',
    # vLLM engine config, logits/quantization/mamba layers, scheduler, and runner.
    'vllm.config.vllm',
    'vllm.model_executor.layers.logits_processor',
    'vllm.model_executor.layers.quantization.fp8',
    'vllm.model_executor.layers.mamba.abstract',
    'vllm.v1.core.sched.scheduler',
    'vllm.v1.worker.mamba_utils',
    'vllm.v1.worker.utils',
    'vllm.v1.worker.gpu.model_runner',
    'vllm.v1.worker.gpu.model_states.mamba_hybrid',
    # vLLM speculative decoding (DFlash2 drafter + rejection sampler) and attention.
    'vllm.v1.worker.gpu.spec_decode.dflash2.speculator',
    'vllm.v1.worker.gpu.spec_decode.rejection_sampler',
    'vllm.v1.attention.backends.triton_attn',
    # Target (Qwen3.8-27B / Qwen3Next) and DFlash/DFlash2 draft model definitions.
    'vllm.model_executor.models.qwen3_next',
    'vllm.model_executor.models.qwen3_dflash',
    'vllm.model_executor.models.qwen3_dflash2',
    # Stock Paiton native decode, W3-INT3, KV4, ARNQ, and DFA adapters.
    'paiton_rms_decode_adapter',
    'paiton_silu_decode_adapter',
    'paiton_gdn_fixed_adapter',
    'paiton_vllm_plugin.runtime_native_gdn_norm',
    'paiton_w3_decode_adapter',
    'paiton_draft_fp8_gemm_adapter',
    'paiton_gdn_verify_fused_adapter',
    'paiton_kv4_adapter',
    'paiton_arnq',
    'paiton_dfa_adapter',
}


def _apply_hook(module):
    # Dispatch environment-gated monkey-patch hooks immediately after a target module executes.
    name = module.__name__

    # 1) Disable TorchInductor indirect-indexing device asserts.
    # On ROCm PCIe rigs lacking hardware PCIe atomics, Triton device_assert
    # emits hostcall instructions that stall or fail inside HIP graph capture.
    if name == 'torch._inductor.config':
        if os.environ.get('PAITON_OPT_NO_IND_ASSERT', '1') != '0':
            module.assert_indirect_indexing = False
            sys.stderr.write('[paiton_rdna4_opt.rocm102] disabled inductor assert_indirect_indexing\n')
            sys.stderr.flush()
        return

    # 2) Allow async scheduling with DFlash2 speculative decoding in vLLM config.
    if name == 'vllm.config.vllm' and os.environ.get('PAITON_OPT_DFLASH_ASYNC_SCHED') == '1':
        from .dflash_async_sched import install_dflash_async_sched
        install_dflash_async_sched(module)

    # 3) Stack target-model W3-INT3 / W3Rot-SB hooks on paiton_w3_decode_adapter.
    # Order matters here because several hooks wrap each other or share state:
    #   a) w3_table_opt tunes fallback launch_config(site, M, prefill) first;
    #   b) w3_fused_decode wraps linear_impl & gate_up_silu_impl with custom HIP kernels;
    #   c) target_fused_ops replaces add_rms_rot_quant_impl with VALU FWHT-128;
    #   d) w3_rms_mega replaces _w3a4_stream_forward & after_install to fuse
    #      128 residual-exit sites (delegating prefill fallback to (b) and (c));
    #   e) prefill_opt layers prefill W3A4 side-projection fusion on top.
    elif name == 'paiton_w3_decode_adapter':
        if os.environ.get('PAITON_OPT_W3_TABLE') == '1':
            from .w3_table_opt import hook_w3_decode
            hook_w3_decode(module)
        if os.environ.get('PAITON_OPT_W3_NARROW') == '1' or os.environ.get('PAITON_OPT_W3_FUSED_SILU', '0') not in ('0', '', 'off', 'false'):
            from .w3_fused_decode import hook_w3_custom
            hook_w3_custom(module)
        if os.environ.get('PAITON_OPT_ROT_RMS_FAST') == '1':
            from .target_fused_ops import hook_w3_rot_rms_fast
            hook_w3_rot_rms_fast(module)
        if os.environ.get('PAITON_OPT_W3_RMS_MEGA') == '1':
            from .w3_rms_mega import hook_w3_rms_mega
            hook_w3_rms_mega(module)
        if (
            os.environ.get('PAITON_OPT_PREFILL_W3A4_SIDE') == '1'
            or int(os.environ.get('PAITON_OPT_W3_A4_DECODE_MIN_ROWS', '0') or '0') > 0
        ):
            from .prefill_opt import hook_w3_prefill_side
            hook_w3_prefill_side(module)

    # 4) Prefill-oriented scheduler, activation-quant, KV-zeroing, and GDN hooks.
    elif name == 'vllm.v1.core.sched.scheduler':
        if os.environ.get('PAITON_OPT_PREFILL_CHUNK_ALIGN') == '1':
            from .prefill_opt import hook_scheduler_chunk_align
            hook_scheduler_chunk_align(module)
    elif name == 'paiton_arnq':
        if (
            os.environ.get('PAITON_OPT_PREFILL_SILU_LDS') == '1'
            or os.environ.get('PAITON_OPT_PREFILL_GDN_NORM_LDS') == '1'
        ):
            from .prefill_opt import hook_arnq_silu_lds
            hook_arnq_silu_lds(module)
    elif name == 'paiton_dfa_adapter':
        if os.environ.get('PAITON_OPT_GATE_QUANT_FAST', '1') == '1' or os.environ.get('PAITON_OPT_QK_ROPE_FAST', '1') == '1':
            from .prefill_opt import hook_dfa_gate_quant
            hook_dfa_gate_quant(module)
    elif name == 'vllm.v1.worker.utils':
        if os.environ.get('PAITON_OPT_ZERO_KV_NT', '1') == '1':
            from .prefill_opt import hook_kv_block_zeroer
            hook_kv_block_zeroer(module)
    elif name == 'paiton_gdn':
        if os.environ.get('PAITON_OPT_GDN_PREFILL_CKPT') == '1':
            from .prefill_opt import hook_gdn_prefill_checkpoint
            hook_gdn_prefill_checkpoint(module)

    # 5) Target decode GDN verification kernel and KV4 attention hooks.
    elif name == 'paiton_gdn_verify_fused_adapter' and os.environ.get('PAITON_OPT_GDN_VERIFY_FAST') == '1':
        from .target_fused_ops import hook_gdn_verify_fast
        hook_gdn_verify_fast(module)
    elif name == 'paiton_kv4_adapter':
        if os.environ.get('PAITON_OPT_KV4_SPLIT_TUNE', '1') == '1':
            from .target_fused_ops import hook_kv4_split_tune
            hook_kv4_split_tune(module)
        if os.environ.get('PAITON_OPT_QK_ROPE_KV4_FUSED', '1') == '1':
            from .prefill_opt import hook_kv4_write_skip
            hook_kv4_write_skip(module)

    # 6) Target Qwen3Next model hooks: fused QK-Norm+RoPE+KV4 write and tuple
    # hidden_states handling for DFlash2 auxiliary feature extraction under w3_rms_mega.
    elif name == 'vllm.model_executor.models.qwen3_next':
        if os.environ.get('PAITON_OPT_QK_ROPE_KV4_FUSED', '1') == '1':
            from .prefill_opt import hook_qwen3_next_qk_kv4
            hook_qwen3_next_qk_kv4(module)
        if os.environ.get('PAITON_OPT_W3_RMS_MEGA') == '1':
            from .w3_rms_mega import hook_qwen3_next_aux
            hook_qwen3_next_aux(module)

    # 7) DFlash2 drafter W4 weight quantization across vLLM FP8 and Paiton draft adapters.
    elif os.environ.get('PAITON_OPT_DFLASH2_W4', '0') not in ('0', '', 'off', 'false') and name in (
        'vllm.model_executor.layers.quantization.fp8',
        'paiton_kernels',
        'paiton_draft_fp8_gemm_adapter',
    ):
        from .dflash2_w4_draft import (
            hook_fp8_module,
            hook_paiton_draft_fp8_adapter,
            hook_radiance_kernels,
        )
        if name == 'vllm.model_executor.layers.quantization.fp8':
            hook_fp8_module(module)
        elif name == 'paiton_kernels':
            hook_radiance_kernels(module)
        else:
            hook_paiton_draft_fp8_adapter(module)

    # 8) Shared Hadamard-128 INT2 LM head, lazy scatter, and sparse rejection sampler.
    elif os.environ.get('PAITON_OPT_FAST_DRAFT_HEAD') == '1' and name in (
        'vllm.model_executor.layers.logits_processor',
        'paiton_verifyhead',
        'vllm.v1.worker.gpu.spec_decode.rejection_sampler',
    ):
        from .fast_draft_head import hook_logits_processor, hook_rejection_sampler, hook_verify_head
        if name == 'vllm.model_executor.layers.logits_processor':
            hook_logits_processor(module)
        elif name == 'paiton_verifyhead':
            hook_verify_head(module)
        elif os.environ.get('PAITON_OPT_SPARSE_REJECTION', '1') == '1':
            hook_rejection_sampler(module)

    # 9) GDN lazy-state alignment across vLLM mamba state managers and Paiton GDN lazy.
    elif (
        os.environ.get('PAITON_OPT_GDN_LAZY_ALIGN') == '1'
        or os.environ.get('PAITON_OPT_GDN_PREFILL_CKPT') == '1'
    ) and name in (
        'vllm.model_executor.layers.mamba.abstract',
        'paiton_gdn_lazy',
        'vllm.v1.worker.mamba_utils',
        'vllm.v1.worker.gpu.model_states.mamba_hybrid',
    ):
        from .gdn_lazy_align import hook_module
        hook_module(module)

    # 10) Generalize stock Paiton native HIP decode adapters from M in (8, 64) to M=1..64.
    elif os.environ.get('PAITON_OPT_GENERALIZE_NATIVE') == '1' and name in (
        'paiton_rms_decode_adapter',
        'paiton_silu_decode_adapter',
        'paiton_gdn_fixed_adapter',
        'paiton_vllm_plugin.runtime_native_gdn_norm',
    ):
        from .generalize_native_adapters import hook_adapter
        hook_adapter(module)

    # 11) DFlash2 attention, drafter fused ops, speculator hooks, and model_runner binding.
    # Notice these use independent `if` blocks (not `elif`) so modules that participate
    # in multiple features still receive every applicable hook.
    if name == 'vllm.v1.attention.backends.triton_attn' and os.environ.get('PAITON_OPT_DFLASH2_HIP_ATTN', '1') == '1':
        from .dflash2_attn import hook_triton_attn
        hook_triton_attn(module)
    if name == 'vllm.model_executor.models.qwen3_dflash2' and os.environ.get('PAITON_OPT_DFLASH2_FUSED_OPS') == '1':
        from .dflash2_fused_ops import hook_qwen3_dflash2
        hook_qwen3_dflash2(module)
    elif name == 'vllm.model_executor.models.qwen3_dflash' and os.environ.get('PAITON_OPT_DFLASH2_FUSED_OPS') == '1':
        from .dflash2_fused_ops import hook_qwen3_dflash
        hook_qwen3_dflash(module)
    if name == 'vllm.v1.worker.gpu.spec_decode.dflash2.speculator':
        if os.environ.get('PAITON_OPT_FAST_DRAFT_HEAD') == '1' and os.environ.get('PAITON_OPT_SPARSE_REJECTION', '1') == '1':
            from .fast_draft_head import hook_dflash2_draft_logits_meta
            hook_dflash2_draft_logits_meta(module)
        if os.environ.get('PAITON_OPT_DFLASH2_ALIGNED_WALK') == '1':
            from .dflash2_aligned_walk import hook_dflash2_speculator
            hook_dflash2_speculator(module)
        if os.environ.get('PAITON_OPT_DFLASH2_PREFILL_FP8') == '1' and os.environ.get('PAITON_OPT_DFLASH2_CAT5_FP8', '1') == '1':
            from .prefill_opt import hook_dflash2_cat5_fc
            hook_dflash2_cat5_fc(module)
    elif name == 'vllm.v1.worker.gpu.model_runner':
        if os.environ.get('PAITON_OPT_DFLASH2_ALIGNED_WALK') == '1':
            from .dflash2_aligned_walk import hook_model_runner_bind
            hook_model_runner_bind(module)


class _Loader:
    # Thin importlib loader proxy that runs _apply_hook immediately after module execution.

    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        # Forward any optional loader protocol attributes (e.g. get_source,
        # get_filename, path) transparently so inspect/linecache keep working.
        return getattr(self.delegate, name)

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        # Execute the real upstream module body first so all classes, functions,
        # and module globals exist, then immediately apply our overlay hook
        # before Python hands the module back to its importer.
        self.delegate.exec_module(module)
        _apply_hook(module)


class _Finder(importlib.abc.MetaPathFinder):
    # MetaPathFinder that wraps only the module specs listed in _TARGETS.

    def find_spec(self, fullname, path=None, target=None):
        # Fast-path ignore for every non-target module.
        if fullname not in _TARGETS:
            return None
        # Resume search strictly AFTER ourselves in sys.meta_path to avoid
        # infinite recursion while still honoring normal PathFinder/frozen loaders.
        idx = sys.meta_path.index(self)
        for finder in sys.meta_path[idx + 1:]:
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    # Activate the overlay MetaPathFinder once when PAITON_RDNA4_OPT=1.
    global _INSTALLED
    if _INSTALLED or os.environ.get('PAITON_RDNA4_OPT') != '1':
        return
    # Prepend at index 0 so we intercept every future target import before
    # Python's default PathFinder resolves it directly.
    sys.meta_path.insert(0, _Finder())
    # Retroactively hook any target module that was already imported earlier
    # during interpreter startup (for example, torch._inductor.config).
    for name in _TARGETS:
        if name in sys.modules:
            _apply_hook(sys.modules[name])
    _INSTALLED = True
