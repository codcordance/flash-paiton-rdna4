"""Tune fallback W3-INT3 GEMV launch configs in paiton_w3_decode_adapter for RDNA4 (gfx1201).

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks paiton_w3_decode_adapter.launch_config for any unfused mlp_down,
attn_qkv, attn_o_proj, or gdn_out_proj calls that reach paiton_w3_decode_gemv.
Stock Paiton's launch table selects split-K (ks > 1) or staged activation
modes (amode != 0) at M=1..16 on narrow sites and ks > 1 on mlp_down at
M=33..64, adding unnecessary split-K reduction and LDS staging overhead on
RDNA4's fast L1 cache.

Overrides launch_config to select direct-L1 single-split (amode=0, ks=1) at
M=1..16 on mlp_down, attn_qkv, attn_o_proj, and gdn_out_proj, and single-split
(amode=1, ks=1) on mlp_down at M=33..64.
"""
from functools import wraps
import sys


def hook_w3_decode(module):
    # Guard against double-hooking if bootstrap retroactively scans sys.modules
    # or if another hook triggers a re-check of paiton_w3_decode_adapter.
    if getattr(module, '_paiton_opt_w3_table', False):
        return
    # Stock Paiton r8 exposes launch_config(site, M, prefill, ...) -> (path, amode, ks).
    # Bail gracefully if an incompatible Paiton build removed or renamed it.
    orig_launch_config = getattr(module, 'launch_config', None)
    if orig_launch_config is None:
        return

    @wraps(orig_launch_config)
    def _patched_launch_config(site, M, prefill, *args, **kwargs):
        # Delegate first to stock Paiton so path selection ('gemv' vs 'a4' vs
        # prefill) and all site/policy checks remain identical to upstream.
        path, amode, ks = orig_launch_config(site, M, prefill, *args, **kwargs)

        # Only tune the FP8-activation W3-INT3 GEMV path. W3A4 ('a4') and
        # prefill paths use different kernels with their own launch policies.
        if path == 'gemv':
            if site == 'mlp_down':
                # At M=33..64, mlp_down (K=17408, N=5120) already exposes enough
                # row parallelism for RDNA4 CUs; stock Paiton's ks > 1 adds a
                # split-K partial-sum buffer and second reduction launch. Force
                # single-split (ks=1) with LDS-staged activations (amode=1).
                if 33 <= M <= 64 and ks != 1:
                    return path, 1, 1
                # At small decode batches (M=1..16), the [M, K] FP8 activation
                # slice stays hot in RDNA4's L1 cache. Direct L1 loads (amode=0)
                # with single split (ks=1) eliminate LDS staging barriers and
                # split-K combine traffic.
                if 1 <= M <= 16 and amode != 0:
                    return path, 0, 1
            elif site in ('attn_qkv', 'attn_o_proj', 'gdn_out_proj') and 1 <= M <= 16 and amode != 0:
                # Same direct-L1 win for the other narrow-N fallback sites at
                # low concurrency (C1/C2 decode and small verify steps).
                return path, 0, 1
        return path, amode, ks

    # Install the wrapper in-place; w3_fused_decode and w3_rms_mega read path
    # from launch_config too, while any fallback to stock paiton_w3_decode_gemv
    # picks up the tuned (amode, ks) pair automatically.
    module.launch_config = _patched_launch_config
    module._paiton_opt_w3_table = True
    sys.stderr.write('[paiton_rdna4_opt.w3_table] patched mlp_down/attn_qkv/attn_o/gdn_out M=1..16 (a0,ks1) & mlp_down M=33..64 (a1,ks1)\n')
    sys.stderr.flush()
