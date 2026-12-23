"""Enable vLLM async_scheduling with DFlash2 speculative decoding and Mamba align mode.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks VllmConfig.__post_init__ at engine startup so CPU scheduling overlaps
with GPU target-verify and drafter steps. In vLLM 0.32, VllmConfig whitelists
async_scheduling only for certain speculative methods (such as eagle/dspark)
and rejects method='dflash', forcing synchronous CPU-GPU step barriers that
expose ~1-2 ms of host bubble per decode step while the CPU reads back accepted
token counts and builds next-step metadata.

Because GPUModelRunner V2, DFlash2Speculator, and MambaHybridModelState
(mamba_cache_mode='align') already keep draft tokens, sequence lengths, and
Mamba/GDN state indices GPU-resident, lifting that whitelist check (and
rebuilding the Pydantic validator with disable_cascade_attn=True and
disable_nccl_for_dp_sync=True at DP=1) unlocks overlap cleanly.
"""
from functools import wraps
import sys


# Hook registration point: called by our import-time MetaPathFinder when
# `vllm.config` is imported, before any VllmConfig instance is constructed.
def install_dflash_async_sched(module):
    cls = getattr(module, 'VllmConfig', None)
    # Guard against missing class or double installation across reloads.
    if cls is None or getattr(cls, '_paiton_opt_dflash_async', False):
        return
    orig_post_init = cls.__post_init__

    # Wrap VllmConfig.__post_init__ to lift stock vLLM's speculative-method
    # whitelist for async_scheduling.
    #
    # Why stock vLLM blocks this:
    # In vLLM 0.32, VllmConfig.__post_init__ explicitly validates that
    # `scheduler_config.async_scheduling` is only combined with a hardcoded set
    # of speculative methods (such as eagle and dspark). When method=='dflash',
    # stock validation raises an error or forces synchronous execution, which
    # introduces a ~1-2 ms CPU-GPU synchronization bubble on every decode step
    # while the host reads back accepted token counts and builds next-step
    # scheduler metadata.
    #
    # Why lifting the check is safe here:
    # GPUModelRunner V2 + DFlash2Speculator + MambaHybridModelState (in
    # mamba_cache_mode='align') keep draft tokens, sequence lengths, and
    # recurrent GDN/Mamba state indices GPU-resident across steps, so CPU
    # scheduling for step N+1 can safely overlap with GPU execution of step N.
    @wraps(orig_post_init)
    def _patched_post_init(self):
        spec = self.speculative_config
        sched = self.scheduler_config
        # Activate only when DFlash speculative decoding is configured and the
        # user did not explicitly opt out via async_scheduling=False.
        wants_async = (
            spec is not None
            and spec.method == 'dflash'
            and sched is not None
            and sched.async_scheduling is not False
        )
        if wants_async:
            # Temporarily mask async_scheduling and disable_padded_drafter_batch
            # so stock VllmConfig.__post_init__ completes all unrelated config
            # validation without tripping the method=='dflash' rejection guard.
            orig_flag = sched.async_scheduling
            orig_dpdb = getattr(spec, 'disable_padded_drafter_batch', False)
            sched.async_scheduling = False
            spec.disable_padded_drafter_batch = False
            try:
                orig_post_init(self)
            finally:
                # Always restore the drafter batch padding preference even if
                # stock validation raises an unrelated configuration error.
                spec.disable_padded_drafter_batch = orig_dpdb
            # Re-enable async_scheduling and mirror the exact post-init side
            # effects that stock vLLM applies for whitelisted eagle/dspark:
            # 1. Disable cascade attention (incompatible with async GPU-side
            #    metadata updates).
            # 2. At DP=1, skip NCCL DP-sync barriers since there are no peers.
            sched.async_scheduling = True
            if self.model_config is not None:
                self.model_config.disable_cascade_attn = True
            if self.parallel_config is not None and self.parallel_config.data_parallel_size == 1:
                self.parallel_config.disable_nccl_for_dp_synchronization = True
            sys.stderr.write(
                f'[paiton_rdna4_opt.async_sched] enabled async_scheduling for method=dflash '
                f'(requested={orig_flag}, disable_cascade_attn=True)\n'
            )
            sys.stderr.flush()
            return
        # Non-dflash configs or explicitly synchronous runs pass straight through.
        return orig_post_init(self)

    cls.__post_init__ = _patched_post_init
    # VllmConfig is a Pydantic dataclass whose compiled validator caches a
    # direct reference to the original __post_init__ at class-creation time.
    # Rebuilding the dataclass forces Pydantic to rebind to _patched_post_init.
    try:
        import pydantic.dataclasses as _pdc
        if hasattr(cls, '__pydantic_validator__'):
            _pdc.rebuild_dataclass(cls, force=True)
    except Exception:
        pass
    cls._paiton_opt_dflash_async = True
