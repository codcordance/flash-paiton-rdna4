"""Paiton RDNA4 runtime optimization overlay.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
"""

# Architecture overview:
# This package implements an import-time optimization overlay that sits between
# vLLM and stock Paiton r8 on AMD RDNA4 (gfx1201) GPUs without modifying any
# upstream files on disk.
#
# Entry point:
#   - bootstrap.install() registers a sys.meta_path finder when
#     PAITON_RDNA4_OPT=1 is set in the environment. Whenever vLLM or Paiton
#     imports a target module, the finder lets the real loader execute the
#     module and then immediately applies the corresponding monkey-patch hook
#     before downstream callers cache references to functions or classes.
#
# Core decode/verification hook modules in this overlay:
#   - bootstrap.py: Import-time MetaPathFinder and env-gated hook router.
#   - w3_table_opt.py: RDNA4 launch-table overrides for fallback W3-INT3 GEMV.
#   - w3_fused_decode.py: Custom HIP W3Rot-SB / W3-INT3 narrow-N, fused GDN-in
#     + BF16 side, and fused MLP gate_up + SiLU + per-g128 FP8 quant kernels.
#   - w3_rms_mega.py: 128-site W3 + residual add + GemmaRMSNorm + FWHT-128 +
#     FP8/INT4/BF16 megakernel custom ops with HIP-graph-safe ring buffers.
#   - target_fused_ops.py: VALU-only FWHT-128 rot-add-rms-quant, 1-pass fused
#     Conv1D + GDN verify + norm-quant, and batch-aware KV4 split-KV capping.
#   - fast_draft_head.py: Shared Hadamard-128 INT2 LM head, exact 2-pass HIP
#     Top-K, lazy O(M*R) logit scatter, and 20 us sparse rejection sampling.
#   - generalize_native_adapters.py: Widens stock Paiton's narrow M-size guards
#     on native HIP RMSNorm, SiLU*mul+quant, and GDN norm kernels to M=1..64.
