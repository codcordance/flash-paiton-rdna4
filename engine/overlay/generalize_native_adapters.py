"""Generalize native Paiton HIP decode adapters to cover all decode batch sizes M=1..64.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks Paiton's native elementwise and recurrent decode dispatchers (RMSNorm,
SiLU*mul+quant, GDN fixed-step decode, and native GDN norm). Stock Paiton
hardcodes narrow batch-size guards in these adapters (M in (8, 64) for RMS and
SiLU, and M in (64, 4089) for GDN fixed), so intermediate concurrency levels
(C2..C7, e.g. M=16, 24, 32, 40, 48, 56) or non-padded mixed batches silently
fall back to slower Triton or PyTorch paths.

After GPU parity verification across M=1..64, this hook relaxes those host
dispatch guards so every decode batch size stays on native HIP kernels, and
routes standalone SiLU*mul+FP8 quant calls for M=1..64 to our faster
rdna4_fast_silu_mul_quant kernel in c3_w3_gate_up_silu_quant.so.
"""
import ctypes as C
import os
import sys


# Full decode batch-size range covered by speculative verification up to C8
# (8 concurrent sequences * 8 draft/verify tokens = 64 rows).
ALLOWED_DECODE_M = frozenset(range(1, 65))
# Lazy singleton handle for c3_w3_gate_up_silu_quant.so (provides the fast
# standalone SiLU*mul+FP8 quant kernel used when MLP gate_up is not fused).
_FAST_SILU_LIB = None


def _load_fast_silu_lib():
    global _FAST_SILU_LIB
    if _FAST_SILU_LIB is not None:
        return _FAST_SILU_LIB
    # Probe the repo-local engine/bin first, then the container install path.
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (
        os.path.join(os.path.dirname(here), 'bin', 'c3_w3_gate_up_silu_quant.so'),
        '/opt/engine/bin/c3_w3_gate_up_silu_quant.so',
    ):
        if os.path.isfile(p):
            # RTLD_LOCAL prevents symbol collisions across custom HIP shared objects.
            lib = C.CDLL(p, mode=C.RTLD_LOCAL)
            if hasattr(lib, 'rdna4_fast_silu_mul_quant'):
                # C signature: int rdna4_fast_silu_mul_quant(
                #   const bf16* gu, fp8* q, float* scale, int M, int N, hipStream_t stream)
                lib.rdna4_fast_silu_mul_quant.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
                lib.rdna4_fast_silu_mul_quant.restype = C.c_int
                _FAST_SILU_LIB = lib
                return lib
    return None


def hook_adapter(module):
    name = module.__name__
    # Ensure each adapter module is patched at most once.
    if getattr(module, '_paiton_opt_generalized', False):
        return

    # 1) Native GDN norm plugin (paiton_vllm_plugin.runtime_native_gdn_norm).
    # Unlike the other three adapters which expose wrap(target_mod), this plugin
    # stores its batch-size allowlist directly in module.SMALL_ROWS and populates
    # it inside install().
    if name == 'paiton_vllm_plugin.runtime_native_gdn_norm':
        orig_install = getattr(module, 'install', None)
        if orig_install is None:
            return
        # Handle the case where the plugin already ran install() before our hook
        # attached: update SMALL_ROWS immediately in place.
        if getattr(module, '_installed', False):
            module.SMALL_ROWS = frozenset(range(1, 65))
            module._paiton_opt_generalized = True
            sys.stderr.write('[paiton_rdna4_opt.native] generalized runtime_native_gdn_norm SMALL_ROWS to 1..64\n')
            sys.stderr.flush()
            return

        # Otherwise wrap install() so SMALL_ROWS is widened right after upstream
        # finishes registering its custom op and setting its default tuple.
        def _wrapped_install():
            res = orig_install()
            module.SMALL_ROWS = frozenset(range(1, 65))
            sys.stderr.write('[paiton_rdna4_opt.native] generalized runtime_native_gdn_norm SMALL_ROWS to 1..64\n')
            sys.stderr.flush()
            return res

        module.install = _wrapped_install
        module._paiton_opt_generalized = True
        return

    # The remaining three Paiton decode adapters all follow the same pattern:
    # Paiton calls module.wrap(target_mod) to replace a launch_* entry point on
    # a kernel wrapper module. Replace wrap() so we install our widened guard.
    orig_wrap = getattr(module, 'wrap', None)
    if orig_wrap is None:
        return

    # 2) Residual-add + RMSNorm + FP8 quant decode adapter (K=5120).
    if name == 'paiton_rms_decode_adapter':
        def patched_wrap(target_mod):
            if getattr(target_mod, '_paiton_rms_decode_wrapped', False):
                return
            original = target_mod.launch_add_rms_quant

            def launch(y, residual, weight, q, scale, residual_out, M, K, eps, stream, tiled=0):
                # Stock Paiton restricts M to (8, 64), forcing C2..C7 decode
                # steps onto Triton. The underlying HIP kernel is already valid
                # for any M in 1..64 when K=5120, non-tiled, and standard eps.
                if M not in ALLOWED_DECODE_M or (K, tiled) != (5120, 0) or eps not in (1e-06, 1e-05):
                    module.FALLBACKS += 1
                    return original(y, residual, weight, q, scale, residual_out, M, K, eps, stream, tiled)
                # Lazily load the Paiton shared library on first qualifying call.
                if module.LIB is None:
                    module.load()
                module.check(module.LIB.paiton_rms_decode(y, residual, weight, q, scale, residual_out, M, K, eps, stream))
                module.CALLS += 1
                return None

            target_mod.launch_add_rms_quant = launch
            target_mod._paiton_rms_decode_wrapped = True
            sys.stderr.write('[paiton_rdna4_opt.native] generalized paiton_rms_decode to M in 1..64\n')
            sys.stderr.flush()

        module.wrap = patched_wrap
        module._paiton_opt_generalized = True

    # 3) Standalone MLP SiLU(gate)*up + FP8 quant decode adapter (N=17408).
    elif name == 'paiton_silu_decode_adapter':
        # Load our RDNA4-tuned SiLU*mul+quant kernel once at hook time so we
        # never perform filesystem/dlopen work during a HIP graph capture.
        fast_silu = _load_fast_silu_lib()

        def patched_wrap(target_mod):
            if getattr(target_mod, '_paiton_silu_decode_wrapped', False):
                return
            original = target_mod.launch_silu_mul_quant

            def launch(gu, q, scale, M, N, stream, tiled=0):
                # Stock Paiton only dispatches M in (8, 64) for N=17408 (the
                # Qwen3.8-27B MLP intermediate width). Any prefill (M>64),
                # tiled call, or unexpected width falls back to upstream.
                if M not in ALLOWED_DECODE_M or N != 17408 or tiled != 0:
                    module.FALLBACKS += 1
                    return original(gu, q, scale, M, N, stream, tiled)
                # Prefer our custom RDNA4 kernel when pointer alignment permits
                # vectorized 16B BF16 loads on gu and 8B FP8 stores on q.
                if fast_silu is not None and 1 <= M <= 64 and (gu & 15) == 0 and (q & 7) == 0:
                    module.check(fast_silu.rdna4_fast_silu_mul_quant(gu, q, scale, M, N, stream))
                    module.CALLS += 1
                    return None
                # Fallback to stock Paiton's native HIP SiLU decode kernel across
                # all M=1..64 if our library is missing or buffers are unaligned.
                if module.LIB is None:
                    module.load()
                module.check(module.LIB.paiton_silu_decode(gu, q, scale, M, N, 0, stream))
                module.CALLS += 1
                return None

            target_mod.launch_silu_mul_quant = launch
            target_mod._paiton_silu_decode_wrapped = True
            sys.stderr.write(
                f'[paiton_rdna4_opt.native] generalized paiton_silu_decode to M in 1..64 '
                f'(fast_silu_quant={fast_silu is not None})\n'
            )
            sys.stderr.flush()

        module.wrap = patched_wrap
        module._paiton_opt_generalized = True

    # 4) Fixed-shape GDN output RMSNorm + SiLU gate + FP8 quant adapter (N=6144).
    elif name == 'paiton_gdn_fixed_adapter':
        def patched_wrap(target_mod):
            if getattr(target_mod, '_paiton_gdn_fixed_wrapped', False):
                return
            original = target_mod.launch_gdn_norm_quant

            def launch(x, z, zs, weight, q, scale, M, N, eps, stream):
                # Stock Paiton only allows M in (64, 4089), where 4089 is a
                # special prefill-chunk length. Preserve 4089 while opening all
                # decode batch sizes M=1..64. Keep N=6144 (48 heads * 128),
                # GATE_ROW_STRIDES (validates strided z view from merged qkvz),
                # and eps guards intact.
                if (M not in ALLOWED_DECODE_M and M != 4089) or N != 6144 or zs not in module.GATE_ROW_STRIDES or eps not in (1e-06, 1e-05):
                    module.FALLBACKS += 1
                    return original(x, z, zs, weight, q, scale, M, N, eps, stream)
                if module.LIB is None:
                    module.load()
                module.check(module.LIB.paiton_gdn_fixed(x, z, zs, weight, q, scale, M, N, eps, stream))
                module.CALLS += 1
                return None

            target_mod.launch_gdn_norm_quant = launch
            target_mod._paiton_gdn_fixed_wrapped = True
            sys.stderr.write('[paiton_rdna4_opt.native] generalized paiton_gdn_fixed to M in 1..64 + 4089\n')
            sys.stderr.flush()

        module.wrap = patched_wrap
        module._paiton_opt_generalized = True
