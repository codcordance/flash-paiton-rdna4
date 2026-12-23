"""Prefill, mixed-batch, and target-to-drafter bridge HIP hooks for Qwen3.8-27B + DFlash2.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks prompt prefill (M >= 65), mixed prefill+decode batches, vLLM's chunked
prefill scheduler, full-attention KV4 cache writes (16 layers), GDN recurrent
prefill (48 layers), and the target-hidden-state -> DFlash2 fc bridge. By
default, prefill pays for slow scalar GDN side projections ([96, 5120] x 48),
unfused QK-Norm / M-RoPE / KV4 cache writes, Triton quantizers, extra 10 GB
full-model weight sweeps whenever prefix-cache alignment splits long prompts
at block boundaries, tensor copies on mixed batches, and temporary 209 MB BF16
concat buffers in DFlash2.

Backed by c6_prefill_fast.so and c2_nf4a8_wmma_draft.so:
  1. Custom prefill kernels: BF16-WMMA rdna4_w3a4_side_fast (4.4x-6.2x faster
     on 48x [96, 5120]), register-only SiLU+FP8 (544t) and GDN norm-quant for
     M>=65, single-kernel QK-Norm + M-RoPE + KV4 cache write, zero-sync GDN
     state I/O, and 16B non-temporal KV block zeroing.
  2. Internal GDN prefill checkpointing and penultimate-chunk alignment: lets
     all 64 W3 layers and 16 full-attention layers execute in one large chunk
     while splitting only the 48 GDN recurrences internally at checkpoint
     offsets, with zero-copy mixed-batch dispatch and aligned penultimate chunks.
  3. DFlash2 prefill and decode bridge: direct NF4->FP8-WMMA for M<=1024,
     rocBLAS FP8 for M>1024, and zero-copy decode cat5->g128->fc straight into
     the speculator hidden-state buffer.
"""
import ctypes as C
from functools import wraps
import os
from pathlib import Path
import sys

import torch

# Module-level library handles, static caches, fused-write handoff map, and
# live diagnostic counters:
# - _SCALAR_SCALE_CACHE: cached 1/64 scalar tensor for torch._scaled_mm FP8
#   calls (avoids FP8 overflow during accumulation, restored by *4096.0 later).
# - _GDN_STATE_SCRATCH / _GDN_TRUE_1_CACHE / _GDN_CU1_CACHE / _GDN_VERIFY_ARRIVE:
#   reused device buffers that eliminate per-layer allocations across all 48 GDN layers.
# - _KV4_FUSED_WRITTEN: per-layer handshake between `qk_norm_rope_kv4_write`
#   and `paiton_kv4_adapter.kv4_write` so the latter skips duplicate KV4 writes.
_C6_LIB = None
_C2_PREFILL_LIB = None
_SCALAR_SCALE_CACHE: dict = {}
_GDN_STATE_SCRATCH: dict = {}
_GDN_TRUE_1_CACHE: dict = {}
_GDN_CU1_CACHE: dict = {}
_GDN_VERIFY_ARRIVE: dict = {}
_KV4_FUSED_WRITTEN: dict = {}
_QK_KV4_OP_REGISTERED = False
_STATS = {
    "side_calls": 0,
    "silu_lds_calls": 0,
    "gdn_norm_lds_calls": 0,
    "gdn_fast_state_calls": 0,
    "gdn_conv_prep_calls": 0,
    "qk_kv4_fused_calls": 0,
    "gdn_ckpt_splits": 0,
    "gdn_ckpt_batched": 0,
    "gdn_mixed_zerocopy": 0,
    "dflash_fp8_calls": 0,
    "dflash_direct_calls": 0,
    "chunk_align_snaps": 0,
}


# Set Paiton's thread-local scan-mode hint to "prefill" right before calling
# `gdn_mod.fused_prefill`. Without this, mixed `prefill+spec` batches or Part-B
# checkpoint subranges can inherit a stale "decode" hint and bypass Paiton's
# high-throughput `a64wgp_pf1` prefill chunk_scan kernel.
def _set_gdn_scan_kind_prefill():
    """Ensure Paiton's native a64wgp_pf1 chunk_scan handles mixed prefill+spec and Part-B splits."""
    gsa = sys.modules.get("paiton_gdn_scan_adapter")
    if gsa is not None:
        loc = getattr(gsa, "LOCAL", None)
        if loc is not None:
            loc.kind = "prefill"


# Persistent atomic arrival-counter buffer for `rdna4_gdn_verify_single` when
# executing the speculative-decode slice inside a mixed prefill+spec batch.
def _get_verify_arrive(dev):
    buf = _GDN_VERIFY_ARRIVE.get(dev)
    if buf is None:
        buf = torch.zeros((64 * 16,), dtype=torch.int32, device=dev)
        _GDN_VERIFY_ARRIVE[dev] = buf
    return buf


# Locate `c6_prefill_fast.so` across repo, overlay, and container paths.
def _find_c6_so() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / "bin" / "c6_prefill_fast.so",
        here.parent / "bin" / "c6_prefill_fast.so",
        Path("/opt/engine/bin/c6_prefill_fast.so"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"c6_prefill_fast.so not found in {[str(c) for c in candidates]}")


# Lazily dlopen `c6_prefill_fast.so` and bind C ABI signatures for all prefill,
# mixed-batch, KV4, GDN state/conv, and DFlash2 target->drafter bridge kernels.
def load_c6_lib():
    global _C6_LIB
    if _C6_LIB is not None:
        return _C6_LIB
    so = _find_c6_so()
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I, L, F = C.c_void_p, C.c_int, C.c_long, C.c_float
    # W3A4 side-row GEMM (48x [96, 5120] GDN gate projections) + prefill quantizers.
    lib.rdna4_w3a4_side_fast.argtypes = [V, V, V, V, L, I, I, I, V]
    lib.rdna4_w3a4_side_fast.restype = I
    lib.rdna4_silu_mul_quant_lds.argtypes = [V, V, V, I, I, V]
    lib.rdna4_silu_mul_quant_lds.restype = I
    # NF4->FP8 rowwise dequant, BF16->FP8 rowwise quant, and post-rocBLAS rescaling.
    lib.rdna4_nf4_dequant_fp8_rowwise.argtypes = [V, V, V, V, I, I, V]
    lib.rdna4_nf4_dequant_fp8_rowwise.restype = I
    lib.rdna4_bf16_to_fp8_rowwise.argtypes = [V, V, V, I, I, V]
    lib.rdna4_bf16_to_fp8_rowwise.restype = I
    lib.rdna4_scale_bf16_row_col.argtypes = [V, V, V, F, I, I, V]
    lib.rdna4_scale_bf16_row_col.restype = I
    lib.rdna4_gdn_norm_quant_lds.argtypes = [V, V, L, V, V, V, I, F, V]
    lib.rdna4_gdn_norm_quant_lds.restype = I
    if hasattr(lib, "rdna4_gate_quant_6144"):
        lib.rdna4_gate_quant_6144.argtypes = [V, V, L, L, L, V, L, V, I, V]
        lib.rdna4_gate_quant_6144.restype = I
    # Zero-sync GDN state I/O (FP16/BF16 <-> FP32 scratch) and conv slot ops.
    lib.rdna4_gdn_state_load_fp32.argtypes = [V, V, V, V, I, L, I, I, V]
    lib.rdna4_gdn_state_load_fp32.restype = I
    lib.rdna4_gdn_state_store_fp16.argtypes = [V, V, V, I, L, I, I, V]
    lib.rdna4_gdn_state_store_fp16.restype = I
    lib.rdna4_gdn_conv_copy.argtypes = [V, V, V, V, I, L, I, V]
    lib.rdna4_gdn_conv_copy.restype = I
    if hasattr(lib, "rdna4_gdn_conv_seed_from_x"):
        lib.rdna4_gdn_conv_seed_from_x.argtypes = [V, L, V, L, L, V, V, I, I, V]
        lib.rdna4_gdn_conv_seed_from_x.restype = I
    # 16-byte non-temporal KV block zeroer (avoids polluting L2 cache).
    if hasattr(lib, "rdna4_zero_kv_blocks_nt"):
        lib.rdna4_zero_kv_blocks_nt.argtypes = [V, V, V, V, I, I, V]
        lib.rdna4_zero_kv_blocks_nt.restype = I
    # Standalone QK-Norm + M-RoPE and fused QK-Norm + M-RoPE + FWHT-128 + KV4 write.
    if hasattr(lib, "rdna4_w3f_qk_norm_rope"):
        lib.rdna4_w3f_qk_norm_rope.argtypes = [
            V, V, V, V, V, V, V, L, L, L, L, I, I, I, I, I, F, V,
        ]
        lib.rdna4_w3f_qk_norm_rope.restype = I
    if hasattr(lib, "rdna4_cat5_bf16_to_fp8_rowwise"):
        lib.rdna4_cat5_bf16_to_fp8_rowwise.argtypes = [V, V, V, V, V, V, V, I, V]
        lib.rdna4_cat5_bf16_to_fp8_rowwise.restype = I
    if hasattr(lib, "rdna4_rms_bf16_to_fp8_5120"):
        lib.rdna4_rms_bf16_to_fp8_5120.argtypes = [V, V, V, V, I, F, V]
        lib.rdna4_rms_bf16_to_fp8_5120.restype = I
    if hasattr(lib, "rdna4_qk_norm_rope_kv4_write"):
        lib.rdna4_qk_norm_rope_kv4_write.argtypes = [
            V, V, V, V, V, V, V, V, V, V,
            L, L, L, L, L, L,
            I, I, I, I, I, F, I, V,
        ]
        lib.rdna4_qk_norm_rope_kv4_write.restype = I
    # 0-LDS sliding-window GDN conv_prep + decode cat5->FP8 g=128 bridge.
    if hasattr(lib, "rdna4_gdn_conv_prep"):
        lib.rdna4_gdn_conv_prep.argtypes = [
            V, L, V, V, V, L, L, L, V, L, V,
            V, V, L, I, V, V,
            V, V, V, V, V,
            V, I, I, I, I, I, F, V,
        ]
        lib.rdna4_gdn_conv_prep.restype = I
    if hasattr(lib, "rdna4_cat5_bf16_to_fp8_g128"):
        lib.rdna4_cat5_bf16_to_fp8_g128.argtypes = [V, V, V, V, V, V, V, I, V]
        lib.rdna4_cat5_bf16_to_fp8_g128.restype = I
    _C6_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.prefill_opt] loaded {so}\n")
    sys.stderr.flush()
    return lib


# Lazily load the prefill 128x128 direct NF4->FP8-WMMA entry point from
# `c2_nf4a8_wmma_draft.so`, used for medium-sized DFlash2 prefills (65 <= M <= 1024).
def _load_c2_prefill_lib():
    global _C2_PREFILL_LIB
    if _C2_PREFILL_LIB is not None:
        return _C2_PREFILL_LIB
    here = Path(__file__).resolve().parent
    for p in (
        here.parent.parent / "bin" / "c2_nf4a8_wmma_draft.so",
        here.parent / "bin" / "c2_nf4a8_wmma_draft.so",
        Path("/opt/engine/bin/c2_nf4a8_wmma_draft.so"),
    ):
        if p.is_file():
            lib = C.CDLL(str(p), mode=C.RTLD_LOCAL)
            V, I = C.c_void_p, C.c_int
            if hasattr(lib, "rdna4_nf4a8_prefill_2n"):
                lib.rdna4_nf4a8_prefill_2n.argtypes = [V, V, V, V, V, I, I, I, I, V]
                lib.rdna4_nf4a8_prefill_2n.restype = I
            _C2_PREFILL_LIB = lib
            return lib
    return None


# High-throughput prefill linear for repacked DFlash2 NF4 weights at M > 64.
# Decode kernels are memory-bandwidth tuned (small M-tiles) and stall on large
# prefills; here we quantize activations rowwise to FP8 and dispatch either:
#   - 65 <= M <= 1024: direct on-the-fly NF4->FP8-WMMA (`rdna4_nf4a8_prefill_2n`,
#     zero intermediate FP8 weight materialization in HBM), or
#   - M > 1024: dequantize NF4 -> rowwise FP8 once and run rocBLAS FP8
#     `torch._scaled_mm` with 1/64 pre-scaling (to stay inside BF16 output range)
#     followed by exact row*col*4096 rescaling.
def nf4_prefill_fp8_linear(
    x2d: torch.Tensor, wq: torch.Tensor, sw: torch.Tensor, N: int, K: int
) -> torch.Tensor:
    """Fast DFlash2 prefill linear for M > 64.
    For 65 <= M <= 1024 uses direct 128x128 NF4->FP8-WMMA (zero dequant HBM traffic);
    for M > 1024 uses NF4->FP8 rowwise dequant + rocBLAS FP8.
    """
    lib = load_c6_lib()
    dev = x2d.device
    M = int(x2d.shape[0])
    stream = torch.cuda.current_stream(dev).cuda_stream

    # Quantize [M, K] BF16 input activations to rowwise FP8 + FP32 row scales.
    x_f8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
    rc2 = lib.rdna4_bf16_to_fp8_rowwise(
        x2d.data_ptr(), x_f8.data_ptr(), x_sc.data_ptr(), M, K, stream
    )
    if rc2 != 0:
        raise RuntimeError(f"rdna4_bf16_to_fp8_rowwise failed rc={rc2} M={M} K={K}")

    # Medium prefill fast path (M <= 1024): direct NF4->FP8-WMMA avoids writing
    # an [N, K] dequantized FP8 weight matrix to HBM.
    if (
        M <= 1024
        and (N & 15) == 0
        and (K & 127) == 0
        and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_DIRECT", "1") == "1"
    ):
        c2 = _load_c2_prefill_lib()
        if c2 is not None and hasattr(c2, "rdna4_nf4a8_prefill_2n"):
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            rc_d = c2.rdna4_nf4a8_prefill_2n(
                wq.data_ptr(), sw.data_ptr(), x_f8.data_ptr(), x_sc.data_ptr(), out.data_ptr(),
                M, N, K, 0, stream,
            )
            if rc_d == 0:
                _STATS["dflash_direct_calls"] += 1
                if _STATS["dflash_direct_calls"] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE direct NF4->FP8-WMMA prefill M={M} N={N} K={K}\n"
                    )
                    sys.stderr.flush()
                return out

    # Large prefill path (M > 1024): materialize rowwise FP8 weights and run
    # rocBLAS FP8 tensor cores; pre-scale by (1/64)*(1/64) = 1/4096 so BF16
    # outputs never saturate, then apply exact per-row/col scales * 4096.0.
    w_f8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    w_sc = torch.empty((N,), dtype=torch.float32, device=dev)
    rc1 = lib.rdna4_nf4_dequant_fp8_rowwise(
        wq.data_ptr(), sw.data_ptr(), w_f8.data_ptr(), w_sc.data_ptr(), N, K, stream
    )
    if rc1 != 0:
        raise RuntimeError(f"rdna4_nf4_dequant_fp8_rowwise failed rc={rc1} N={N} K={K}")

    s_inv64 = _SCALAR_SCALE_CACHE.get(dev)
    if s_inv64 is None:
        s_inv64 = torch.tensor([1.0 / 64.0], dtype=torch.float32, device=dev)
        _SCALAR_SCALE_CACHE[dev] = s_inv64

    out = torch._scaled_mm(
        x_f8, w_f8.t(), scale_a=s_inv64, scale_b=s_inv64, out_dtype=torch.bfloat16
    )
    rc3 = lib.rdna4_scale_bf16_row_col(
        out.data_ptr(), x_sc.data_ptr(), w_sc.data_ptr(), 4096.0, M, N, stream
    )
    if rc3 != 0:
        raise RuntimeError(f"rdna4_scale_bf16_row_col failed rc={rc3} M={M} N={N}")

    _STATS["dflash_fp8_calls"] += 1
    if _STATS["dflash_fp8_calls"] == 1:
        sys.stderr.write(
            f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE DFlash2 prefill FP8 GEMM M={M} N={N} K={K}\n"
        )
        sys.stderr.flush()
    return out


# Prefill target->drafter bridge for `DFlash2Speculator.propose`: fuses reading
# the 5 target auxiliary hidden-state tensors (5x [M, 5120] BF16) directly into
# rowwise FP8 [M, 25600] without allocating stock DFlash2's temporary 209 MB
# `torch.cat` BF16 buffer, then executes the `fc` [5120, 25600] GEMM via direct
# NF4->FP8-WMMA (M<=1024) or rocBLAS FP8 (M>1024).
def nf4_prefill_fp8_cat5_linear(
    aux5: list[torch.Tensor], wq: torch.Tensor, sw: torch.Tensor, N: int, K: int
) -> torch.Tensor:
    """Fused 5x[M, 5120] BF16 -> [M, 25600] FP8 + direct NF4->FP8-WMMA (M<=1024) or rocBLAS FP8."""
    lib = load_c6_lib()
    dev = aux5[0].device
    M = int(aux5[0].shape[0])
    stream = torch.cuda.current_stream(dev).cuda_stream

    x_f8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
    rc2 = lib.rdna4_cat5_bf16_to_fp8_rowwise(
        aux5[0].data_ptr(), aux5[1].data_ptr(), aux5[2].data_ptr(),
        aux5[3].data_ptr(), aux5[4].data_ptr(),
        x_f8.data_ptr(), x_sc.data_ptr(), M, stream,
    )
    if rc2 != 0:
        raise RuntimeError(f"rdna4_cat5_bf16_to_fp8_rowwise failed rc={rc2} M={M}")

    if (
        M <= 1024
        and (N & 15) == 0
        and (K & 127) == 0
        and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_DIRECT", "1") == "1"
    ):
        c2 = _load_c2_prefill_lib()
        if c2 is not None and hasattr(c2, "rdna4_nf4a8_prefill_2n"):
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            rc_d = c2.rdna4_nf4a8_prefill_2n(
                wq.data_ptr(), sw.data_ptr(), x_f8.data_ptr(), x_sc.data_ptr(), out.data_ptr(),
                M, N, K, 0, stream,
            )
            if rc_d == 0:
                _STATS["dflash_direct_calls"] += 1
                return out

    w_f8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    w_sc = torch.empty((N,), dtype=torch.float32, device=dev)
    rc1 = lib.rdna4_nf4_dequant_fp8_rowwise(
        wq.data_ptr(), sw.data_ptr(), w_f8.data_ptr(), w_sc.data_ptr(), N, K, stream
    )
    if rc1 != 0:
        raise RuntimeError(f"rdna4_nf4_dequant_fp8_rowwise failed rc={rc1} N={N} K={K}")

    s_inv64 = _SCALAR_SCALE_CACHE.get(dev)
    if s_inv64 is None:
        s_inv64 = torch.tensor([1.0 / 64.0], dtype=torch.float32, device=dev)
        _SCALAR_SCALE_CACHE[dev] = s_inv64

    out = torch._scaled_mm(
        x_f8, w_f8.t(), scale_a=s_inv64, scale_b=s_inv64, out_dtype=torch.bfloat16
    )
    rc3 = lib.rdna4_scale_bf16_row_col(
        out.data_ptr(), x_sc.data_ptr(), w_sc.data_ptr(), 4096.0, M, N, stream
    )
    if rc3 != 0:
        raise RuntimeError(f"rdna4_scale_bf16_row_col failed rc={rc3} M={M} N={N}")
    return out


# Prefill context-KV projection helper called by `dflash2_fused_ops._install_fused_precompute_kv`:
# fuses RMSNorm(5120) + BF16->FP8 rowwise quant, then runs direct NF4->FP8-WMMA
# (returning `x_sc=None, w_sc=None` since output is already scaled) or rocBLAS
# FP8 (returning unscaled `out, x_sc, w_sc` so `rdna4_dflash_kv_norm_rope_cache_scaled`
# folds row*col*4096 rescaling into the KV scatter kernel for free!).
def nf4_prefill_fp8_rms_unscaled(
    x2d: torch.Tensor,
    rms_w: torch.Tensor,
    eps: float,
    wq: torch.Tensor,
    sw: torch.Tensor,
    N: int,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused RMSNorm + BF16->FP8 (D=5120) + direct NF4->FP8-WMMA (M<=1024) or rocBLAS FP8."""
    lib = load_c6_lib()
    x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
    w_c = rms_w if rms_w.is_contiguous() else rms_w.contiguous()
    dev = x_c.device
    M = int(x_c.shape[0])
    stream = torch.cuda.current_stream(dev).cuda_stream

    x_f8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
    rc2 = lib.rdna4_rms_bf16_to_fp8_5120(
        x_c.data_ptr(), w_c.data_ptr(), x_f8.data_ptr(), x_sc.data_ptr(), M, float(eps), stream
    )
    if rc2 != 0:
        raise RuntimeError(f"rdna4_rms_bf16_to_fp8_5120 failed rc={rc2} M={M}")

    if (
        M <= 1024
        and (N & 15) == 0
        and (K & 127) == 0
        and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_DIRECT", "1") == "1"
    ):
        c2 = _load_c2_prefill_lib()
        if c2 is not None and hasattr(c2, "rdna4_nf4a8_prefill_2n"):
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            rc_d = c2.rdna4_nf4a8_prefill_2n(
                wq.data_ptr(), sw.data_ptr(), x_f8.data_ptr(), x_sc.data_ptr(), out.data_ptr(),
                M, N, K, 0, stream,
            )
            if rc_d == 0:
                _STATS["dflash_direct_calls"] += 1
                return out, None, None

    w_f8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    w_sc = torch.empty((N,), dtype=torch.float32, device=dev)
    rc1 = lib.rdna4_nf4_dequant_fp8_rowwise(
        wq.data_ptr(), sw.data_ptr(), w_f8.data_ptr(), w_sc.data_ptr(), N, K, stream
    )
    if rc1 != 0:
        raise RuntimeError(f"rdna4_nf4_dequant_fp8_rowwise failed rc={rc1} N={N} K={K}")

    s_inv64 = _SCALAR_SCALE_CACHE.get(dev)
    if s_inv64 is None:
        s_inv64 = torch.tensor([1.0 / 64.0], dtype=torch.float32, device=dev)
        _SCALAR_SCALE_CACHE[dev] = s_inv64

    out = torch._scaled_mm(
        x_f8, w_f8.t(), scale_a=s_inv64, scale_b=s_inv64, out_dtype=torch.bfloat16
    )
    return out, x_sc, w_sc


# ============================================================================
# 1. Hook paiton_w3_decode_adapter -> rdna4_w3a4_side_fast
# ============================================================================

# Hook registration point: called when Paiton r8's `paiton_w3_decode_adapter` is
# imported. Performs three targeted prefill overrides on Paiton's W3A4 engine:
#   1. Replaces `paiton_w3_a4_side_rows` (slow scalar kernel for 48x GDN
#      [96, 5120] side projections) with BF16-WMMA `rdna4_w3a4_side_fast` (4.4x-6.2x).
#   2. Optionally overrides `POLICY.a4_min_rows` via env for W3A4 threshold tuning.
#   3. Raises `SILU_MIN_ROWS` to infinity when `PAITON_OPT_PREFILL_SILU_LDS=1`
#      so Paiton uses unfused W3A4 prefill + our 0-LDS `rdna4_silu_mul_quant_lds`,
#      which beats Paiton's fused prefill+silu kernel by 5.7-10.3 ms on 1K-4K prompts.
def hook_w3_prefill_side(w3_mod):
    if getattr(w3_mod, "_paiton_opt_prefill_side", False):
        return
    orig_ensure = getattr(w3_mod, "ensure_loaded", None)
    if orig_ensure is None:
        return

    # Patch the ctypes library handle once `ensure_loaded()` loads `libpdk`/w3.
    def _patch_lib(lib):
        if lib is None or getattr(lib, "_paiton_opt_a4_side_patched", False):
            return
        orig_side = lib.paiton_w3_a4_side_rows
        c6 = load_c6_lib()

        def _fast_a4_side(side_ptr, xa_ptr, xs_ptr, out_ptr, ldc, M, ns, k, group, stream):
            if group == 128 and 0 < ns <= 96 and M > 0 and (k & 127) == 0:
                rc = c6.rdna4_w3a4_side_fast(
                    side_ptr, xa_ptr, xs_ptr, out_ptr, ldc, M, ns, k, stream
                )
                if rc == 0:
                    _STATS["side_calls"] += 1
                    if _STATS["side_calls"] == 1:
                        sys.stderr.write(
                            f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_w3a4_side_fast M={M} Ns={ns} K={k}\n"
                        )
                        sys.stderr.flush()
                    return 0
            return orig_side(side_ptr, xa_ptr, xs_ptr, out_ptr, ldc, M, ns, k, group, stream)

        lib.paiton_w3_a4_side_rows = _fast_a4_side
        lib._paiton_opt_a4_side_patched = True

    # Apply optional `POLICY.a4_min_rows` override on frozen Policy dataclass.
    def _patch_a4_min_rows():
        a4_dec = int(os.environ.get("PAITON_OPT_W3_A4_DECODE_MIN_ROWS", "0") or "0")
        pol = getattr(w3_mod, "POLICY", None)
        if a4_dec > 0 and pol is not None and not getattr(w3_mod, "_paiton_opt_a4_min_rows_set", False):
            old = pol.a4_min_rows
            if old != a4_dec:
                object.__setattr__(pol, "a4_min_rows", a4_dec)
                sys.stderr.write(
                    f"[paiton_rdna4_opt.prefill_opt] W3A4 decode override: POLICY.a4_min_rows {old} -> {pol.a4_min_rows}\n"
                )
                sys.stderr.flush()
            w3_mod._paiton_opt_a4_min_rows_set = True

    @wraps(orig_ensure)
    def _wrapped_ensure(*args, **kwargs):
        res = orig_ensure(*args, **kwargs)
        _patch_lib(getattr(w3_mod, "LIB", None))
        _patch_a4_min_rows()
        return res

    w3_mod.ensure_loaded = _wrapped_ensure
    if getattr(w3_mod, "LIB", None) is not None:
        _patch_lib(w3_mod.LIB)
    _patch_a4_min_rows()
    if (
        os.environ.get("PAITON_OPT_PREFILL_SILU_LDS", "0") == "1"
        and os.environ.get("PAITON_OPT_PREFILL_UNFUSED_SILU", "1") == "1"
        and hasattr(w3_mod, "SILU_MIN_ROWS")
    ):
        # Unfused paiton_w3_a4_prefill + 0-LDS rdna4_silu_mul_quant_reg beats paiton_w3_a4_prefill_silu_quant
        # by -5.73 ms @ 1K, -6.44 ms @ 2K, -10.33 ms @ 4K (cold DRAM verified!).
        old_smr = w3_mod.SILU_MIN_ROWS
        w3_mod.SILU_MIN_ROWS = 1 << 30
        sys.stderr.write(
            f"[paiton_rdna4_opt.prefill_opt] W3 prefill gate_up+silu: SILU_MIN_ROWS {old_smr} -> {w3_mod.SILU_MIN_ROWS} (using 0-LDS rdna4_silu_mul_quant_reg)\n"
        )
        sys.stderr.flush()
    w3_mod._paiton_opt_prefill_side = True
    sys.stderr.write("[paiton_rdna4_opt.prefill_opt] armed rdna4_w3a4_side_fast hook\n")
    sys.stderr.flush()


# Hook registration point: called when Paiton r8's `paiton_dfa_adapter` is
# imported. Intercepts `_w3f_call` to accelerate full-attention post-gate FP8
# quantization (`paiton_w3f_gate_quant`, 24 heads x 256 = 6144) and prefill
# QK-Norm+M-RoPE (`paiton_w3f_qk_norm_rope`, M>=65) with 0-LDS HIP kernels, and
# disarms Paiton's `_w3f_qk_ok` guard when our fused QK+KV4 writer is active.
def hook_dfa_gate_quant(dfa_mod):
    """Replace paiton_w3f_gate_quant (N=6144) and prefill paiton_w3f_qk_norm_rope (M>=65)
    with vectorized 0-LDS HIP kernels in c6_prefill_fast.so.
    """
    use_gate = os.environ.get("PAITON_OPT_GATE_QUANT_FAST", "1") == "1"
    use_qk = os.environ.get("PAITON_OPT_QK_ROPE_FAST", "1") == "1"
    if not use_gate and not use_qk:
        return
    if getattr(dfa_mod, "_paiton_opt_gate_quant_fast", False):
        return
    orig_call = getattr(dfa_mod, "_w3f_call", None)
    if orig_call is None:
        return
    c6 = load_c6_lib()
    has_gate = use_gate and hasattr(c6, "rdna4_gate_quant_6144")
    has_qk = use_qk and hasattr(c6, "rdna4_w3f_qk_norm_rope")
    if not has_gate and not has_qk:
        return
    calls = [0, 0]

    @wraps(orig_call)
    def _fast_w3f_call(name, args, t):
        if has_gate and name == "paiton_w3f_gate_quant" and int(args.heads) == 24 and int(args.rows) > 0:
            stream = torch.cuda.current_stream(t.device).cuda_stream
            rc = c6.rdna4_gate_quant_6144(
                args.x, args.gate,
                int(args.x_row), int(args.gate_row), int(args.gate_head),
                args.q, int(args.q_row), args.scale, int(args.rows), stream,
            )
            if rc == 0:
                calls[0] += 1
                if calls[0] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_gate_quant_6144 M={int(args.rows)} gh={int(args.gate_head)}\n"
                    )
                    sys.stderr.flush()
                return
        elif has_qk and name == "paiton_w3f_qk_norm_rope" and int(args.rows) >= 65 and t.dtype == torch.bfloat16:
            stream = torch.cuda.current_stream(t.device).cuda_stream
            rc = c6.rdna4_w3f_qk_norm_rope(
                args.qkv, args.pos, args.cos_sin, args.q_w, args.k_w,
                args.q_out, args.k_out,
                int(args.qkv_row), int(args.pos_stride), int(args.q_head_stride), int(args.k_offset),
                int(args.rows), int(args.q_heads), int(args.kv_heads),
                int(args.sec1), int(args.sec2), float(args.eps), stream,
            )
            if rc == 0:
                calls[1] += 1
                if calls[1] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_w3f_qk_norm_rope M={int(args.rows)} qh={int(args.q_heads)} kvh={int(args.kv_heads)}\n"
                    )
                    sys.stderr.flush()
                return
        return orig_call(name, args, t)

    dfa_mod._w3f_call = _fast_w3f_call
    # When our fused QK-Norm + M-RoPE + KV4 cache write kernel is active, prevent
    # paiton_dfa_adapter.patch_attn_gate from intercepting Qwen3NextAttention._project_qkv_gate
    # on decode steps so calls fall through to hook_qwen3_next_qk_kv4 (while keeping
    # patch_attn_gate's zero-copy gate view and w3f_gate_quant o_proj path intact).
    if (
        os.environ.get("PAITON_OPT_QK_ROPE_KV4_FUSED", "1") == "1"
        and hasattr(c6, "rdna4_qk_norm_rope_kv4_write")
        and hasattr(dfa_mod, "_w3f_qk_ok")
    ):
        dfa_mod._w3f_qk_ok = lambda *a, **kw: False
    dfa_mod._paiton_opt_gate_quant_fast = True
    sys.stderr.write(
        f"[paiton_rdna4_opt.prefill_opt] hooked paiton_dfa_adapter._w3f_call (gate_quant={has_gate}, qk_rope={has_qk})\n"
    )
    sys.stderr.flush()


# Hook registration point: called when vLLM's `KVBlockZeroer` module is imported.
# Stock vLLM zeroes newly allocated Mamba/KV blocks via a Triton kernel using
# normal write-allocating stores, which evicts hot target weights from gfx1201's
# L2 cache. Our 16B non-temporal (`global_store_dwordx4` NT) HIP kernel zeroes
# those pages directly to DRAM with zero L2 pollution.
def hook_kv_block_zeroer(utils_mod):
    """Replace Triton KVBlockZeroer.zero_block_ids with 16B non-temporal HIP kernel (zero L2 eviction)."""
    if os.environ.get("PAITON_OPT_ZERO_KV_NT", "1") != "1":
        return
    cls = getattr(utils_mod, "KVBlockZeroer", None)
    if cls is None or getattr(cls, "_paiton_opt_zero_kv_nt", False):
        return
    c6 = load_c6_lib()
    if not hasattr(c6, "rdna4_zero_kv_blocks_nt"):
        return
    orig_zero = cls.zero_block_ids
    async_h2d = getattr(utils_mod, "async_tensor_h2d", None)
    if async_h2d is None:
        return
    logged = [False]

    @wraps(orig_zero)
    def _fast_zero_block_ids(self, block_ids):
        if not block_ids or self._meta is None:
            return
        seg_addrs, seg_block_strides, seg_page_sizes, _max_chunks, _blk_size, n_segs = self._meta
        n_blocks = len(block_ids)
        idx = async_h2d(block_ids, device=self.device, dtype=torch.int64)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = c6.rdna4_zero_kv_blocks_nt(
            seg_addrs.data_ptr(), seg_block_strides.data_ptr(), seg_page_sizes.data_ptr(),
            idx.data_ptr(), n_blocks, n_segs, stream,
        )
        if rc == 0:
            if not logged[0]:
                logged[0] = True
                sys.stderr.write(
                    f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_zero_kv_blocks_nt n_blocks={n_blocks} n_segs={n_segs}\n"
                )
                sys.stderr.flush()
            return
        return orig_zero(self, block_ids)

    cls.zero_block_ids = _fast_zero_block_ids
    cls._paiton_opt_zero_kv_nt = True
    sys.stderr.write("[paiton_rdna4_opt.prefill_opt] hooked KVBlockZeroer.zero_block_ids (16B NT HIP)\n")
    sys.stderr.flush()


# Hook registration point: called when `vllm.v1.worker.gpu.spec_decode.dflash2`
# is imported. Intercepts `DFlash2Speculator.propose` to optimize BOTH the
# target->drafter `fc` fusion bridge AND the pure-decode FULL HIP graph path:
#   1. Prefill (M > 64): fuses 5x [M, 5120] BF16 aux states -> rowwise FP8 +
#      `fc` GEMM without allocating a temporary 209 MB `torch.cat` buffer.
#   2. Decode (M <= 64): fuses 5x [M, 5120] BF16 -> g128 FP8 + NF4-A8 `fc` GEMM
#      writing directly into `self.hidden_states[:M]` (zero `torch.cat`, zero `.copy_()`).
#   3. Pure-decode FULL HIP graph fast path: when all drafter attention groups
#      use TritonAttentionMetadataBuilder without RSWA and `b_desc.cg_mode == FULL`,
#      prepares DFlash context anchor + inputs, dispatches `query_cudagraph_manager`,
#      and replays `run_fullgraph(b_desc)` directly - completely bypassing stock
#      `orig_propose`'s redundant `hidden_states.copy_()`, empty-slice `.fill_()`,
#      and full Python attention-metadata rebuild!
def hook_dflash2_cat5_fc(spec_mod):
    """Bypass torch.cat(aux_hidden_states, dim=-1) on BOTH decode (M<=64) and prefill (M>64)
    by fusing 5x[M, 5120] BF16 -> [M, 25600] FP8 directly into DFlash2 fc GEMM (and writing
    directly into speculator.hidden_states[:M] on decode to eliminate .copy_() too!).
    """
    if os.environ.get("PAITON_OPT_DFLASH2_PREFILL_FP8", "0") != "1":
        return
    if os.environ.get("PAITON_OPT_DFLASH2_CAT5_FP8", "1") != "1":
        return
    cls = getattr(spec_mod, "DFlash2Speculator", None)
    if cls is None or getattr(cls, "_paiton_opt_cat5_fc", False):
        return
    c6 = load_c6_lib()
    if not hasattr(c6, "rdna4_cat5_bf16_to_fp8_rowwise"):
        return
    has_g128 = hasattr(c6, "rdna4_cat5_bf16_to_fp8_g128") and os.environ.get("PAITON_OPT_DFLASH2_CAT5_DECODE", "1") == "1"
    orig_propose = cls.propose
    logged = [False, False, False]

    # One-time capability probe: FULL-graph replay does not need Python
    # `attn_metadata` rebuilt each step as long as every drafter attention group
    # uses `TritonAttentionMetadataBuilder` (which reads GPU-resident buffers
    # updated by `prepare_dflash_inputs`) and has no RSWA prefix-length table.
    def _can_skip_draft_attn_meta(spec_self) -> bool:
        cached = getattr(spec_self, "_paiton_opt_skip_attn_meta", None)
        if cached is not None:
            return cached
        ok = bool(getattr(spec_self, "supports_decode_metadata_update", False))
        if not ok and getattr(spec_self, "dcp_size", 1) == 1:
            attn_groups = getattr(spec_self, "attn_groups", None)
            if attn_groups:
                all_triton_no_rswa = True
                for groups in attn_groups:
                    for grp in groups:
                        b = grp.get_metadata_builder(0)
                        bname = type(b).__name__
                        if "TritonAttentionMetadataBuilder" not in bname or getattr(b, "rswa_window", None) is not None:
                            all_triton_no_rswa = False
                            break
                    if not all_triton_no_rswa:
                        break
                ok = all_triton_no_rswa
        spec_self._paiton_opt_skip_attn_meta = ok
        return ok

    @wraps(orig_propose)
    def _fast_propose(
        self, input_batch, attn_metadata, slot_mappings,
        last_hidden_states, aux_hidden_states, *args, **kwargs
    ):
        # Match 5-layer target aux hidden states feeding the repacked NF4 `fc` [5120, 25600].
        if aux_hidden_states is not None and len(aux_hidden_states) == 5:
            num_target_tokens = int(input_batch.num_tokens)
            if num_target_tokens > 0:
                inner = getattr(self.model, "model", None)
                fc = getattr(inner, "fc", None) if inner is not None and getattr(inner, "use_aux_hidden_state", False) else None
                if fc is not None and hasattr(fc, "weight"):
                    from . import dflash2_w4_draft as w4m
                    entry = w4m._NF4_REGISTRY.get(fc.weight.data_ptr())
                    if entry is not None:
                        wq, sw, N, K, _ = entry
                        if N == 5120 and K == 25600:
                            aux5 = [t[:num_target_tokens] for t in aux_hidden_states]
                            # Require 16-byte aligned contiguous BF16 [M, 5120] slices
                            # for vectorized float4 loads in rdna4_cat5_bf16_to_fp8_*.
                            if all(
                                t.dtype == torch.bfloat16
                                and t.dim() == 2
                                and int(t.shape[0]) == num_target_tokens
                                and int(t.shape[1]) == 5120
                                and t.is_contiguous()
                                and (t.data_ptr() & 15) == 0
                                for t in aux5
                            ):
                                if num_target_tokens > 64:
                                    # Prefill path: compute `combined` with 0 torch.cat
                                    # and pass `aux_hidden_states=None` to stock propose.
                                    combined = nf4_prefill_fp8_cat5_linear(aux5, wq, sw, 5120, 25600)
                                    if not logged[0]:
                                        logged[0] = True
                                        sys.stderr.write(
                                            f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE fused cat5->FP8 DFlash2 fc M={num_target_tokens} (0 torch.cat!)\n"
                                        )
                                        sys.stderr.flush()
                                    return orig_propose(
                                        self, input_batch, attn_metadata, slot_mappings,
                                        combined, None, *args, **kwargs
                                    )
                                elif has_g128 and num_target_tokens <= 64 and getattr(self, "hidden_states", None) is not None:
                                    # Decode path: quantize all 5 aux slices straight into
                                    # static g128 FP8 scratch and run `fc` writing directly
                                    # into `self.hidden_states[:M]` (the static HIP graph input!).
                                    dev = aux5[0].device
                                    q_buf, as_buf = w4m._get_quant_scratch(dev)
                                    c2 = w4m._load_lib()
                                    stream = torch.cuda.current_stream(dev).cuda_stream
                                    dst = self.hidden_states[:num_target_tokens]
                                    rc1 = c6.rdna4_cat5_bf16_to_fp8_g128(
                                        aux5[0].data_ptr(), aux5[1].data_ptr(), aux5[2].data_ptr(),
                                        aux5[3].data_ptr(), aux5[4].data_ptr(),
                                        q_buf.data_ptr(), as_buf.data_ptr(), num_target_tokens, stream,
                                    )
                                    if rc1 == 0:
                                        if (
                                            33 <= num_target_tokens <= 64
                                            and hasattr(c2, "rdna4_nf4a8_gemm_splitk2_bf16")
                                        ):
                                            part_buf = w4m._get_sk2_partials(dev)
                                            rc2 = c2.rdna4_nf4a8_gemm_splitk2_bf16(
                                                wq.data_ptr(), sw.data_ptr(),
                                                q_buf.data_ptr(), as_buf.data_ptr(),
                                                part_buf.data_ptr(), dst.data_ptr(),
                                                num_target_tokens, 5120, 25600, stream,
                                            )
                                        else:
                                            waves = 5
                                            rc2 = c2.rdna4_nf4a8_gemm(
                                                wq.data_ptr(), sw.data_ptr(),
                                                q_buf.data_ptr(), as_buf.data_ptr(), dst.data_ptr(),
                                                num_target_tokens, 5120, 25600, 25600, 200, 1, waves, stream,
                                            )
                                        if rc2 == 0:
                                            if not logged[1]:
                                                logged[1] = True
                                                sys.stderr.write(
                                                    f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE fused cat5->g128->fc decode M={num_target_tokens} (0 torch.cat, 0 copy_!)\n"
                                                )
                                                sys.stderr.flush()
                                            # Fast path for pure-decode FULL HIP/CUDA graph:
                                            # Since `self.hidden_states[:M]` is already populated
                                            # in-place and `num_target_tokens == num_query_tokens`
                                            # (pure decode, no prefill), we can prepare the GPU
                                            # input buffers and replay the captured FULL graph
                                            # directly, skipping `orig_propose`'s redundant copy_(),
                                            # empty-slice fill_(), and Python attn_metadata rebuild.
                                            dummy_run = kwargs.get("dummy_run", False) or (len(args) >= 8 and bool(args[7]))
                                            is_profile = kwargs.get("is_profile", False) or (len(args) >= 11 and bool(args[10]))
                                            dp_sync = kwargs.get("dp_sync_state", None) if "dp_sync_state" in kwargs else (args[6] if len(args) >= 7 else None)
                                            mm_in = kwargs.get("mm_inputs", None) if "mm_inputs" in kwargs else (args[9] if len(args) >= 10 else None)
                                            num_reqs = int(input_batch.num_reqs)
                                            num_query_tokens = num_reqs * int(self.num_query_per_req)
                                            if (
                                                not dummy_run
                                                and not is_profile
                                                and dp_sync is None
                                                and mm_in is None
                                                and getattr(self, "pcp_manager", None) is None
                                                and getattr(self, "dp_size", 1) == 1
                                                and getattr(self, "dcp_size", 1) == 1
                                                and _can_skip_draft_attn_meta(self)
                                                and getattr(self, "query_cudagraph_manager", None) is not None
                                                and num_target_tokens == num_query_tokens
                                                and len(args) >= 6
                                            ):
                                                from vllm.v1.worker.gpu.spec_decode.dflash import speculator as _df1
                                                num_sampled_a, num_rejected_a, last_sampled_a, next_prefill_a, temp_a, seeds_a = args[:6]
                                                max_sl = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
                                                self.draft_max_seq_len = min(max_sl + self.num_query_per_req, self.max_model_len)
                                                # Update GPU-resident anchor tokens, context positions,
                                                # slot mappings, and sampling indices in-place.
                                                self.prepare_context_anchor(input_batch, num_rejected_a)
                                                for gi, gid in enumerate(self.draft_kv_cache_group_ids):
                                                    _df1.prepare_dflash_inputs(
                                                        self.input_buffers,
                                                        self.block_tables.slot_mappings[gid],
                                                        self.context_positions,
                                                        self._context_slot_mappings[gi],
                                                        self.sample_indices,
                                                        self.sample_pos,
                                                        self.sample_idx_mapping,
                                                        self.temperature,
                                                        self.seeds,
                                                        input_batch,
                                                        num_sampled_a,
                                                        num_rejected_a,
                                                        last_sampled_a,
                                                        next_prefill_a,
                                                        temp_a,
                                                        seeds_a,
                                                        self.block_tables.input_block_tables[gid],
                                                        self.block_tables.block_sizes[gid],
                                                        self.block_tables.cp_rank,
                                                        self.dcp_size,
                                                        self.block_tables.cp_interleave,
                                                        self.parallel_drafting_token_id,
                                                        self.num_query_per_req,
                                                        self.num_speculative_steps,
                                                        self.max_num_reqs,
                                                        self.max_num_tokens,
                                                        self.max_model_len,
                                                        self.sample_from_anchor,
                                                    )
                                                # Select the matching captured FULL HIP graph bucket
                                                # for (num_reqs, uniform_token_count=8).
                                                b_desc, _ = _df1.dispatch_cg_and_sync_dp(
                                                    self.query_cudagraph_manager,
                                                    num_reqs,
                                                    num_query_tokens,
                                                    uniform_token_count=self.num_query_per_req,
                                                    dp_size=1,
                                                    dp_rank=0,
                                                    need_eager=False,
                                                    dp_sync_state=None,
                                                )
                                                if b_desc.cg_mode == _df1.CUDAGraphMode.FULL:
                                                    # Pad any unused graph context slots with PAD_SLOT_ID
                                                    # (or precompute overflow context KV if num_target_tokens > n_ctx),
                                                    # then replay the full drafter + aligned-walk graph!
                                                    n_ctx = self._num_graph_context_tokens(b_desc.num_reqs)
                                                    if num_target_tokens < n_ctx:
                                                        self._context_slot_mappings[:, num_target_tokens:n_ctx].fill_(_df1.PAD_SLOT_ID)
                                                    elif num_target_tokens > n_ctx:
                                                        self._precompute_context_kv(n_ctx, num_target_tokens)
                                                    self._prepare_eplb_forward(num_query_tokens)
                                                    self.query_cudagraph_manager.run_fullgraph(b_desc)
                                                    if not logged[2]:
                                                        logged[2] = True
                                                        sys.stderr.write(
                                                            f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE fast-path DFlash2 FULL graph M={num_target_tokens} (0 copy_, 0 attn_meta build!)\n"
                                                        )
                                                        sys.stderr.flush()
                                                    return self.draft_tokens[:num_reqs]
                                            # Non-FULL graph or mixed batch fallback: still saves
                                            # the 5-way torch.cat by passing `dst` with aux=None.
                                            return orig_propose(
                                                self, input_batch, attn_metadata, slot_mappings,
                                                dst, None, *args, **kwargs
                                            )
        return orig_propose(
            self, input_batch, attn_metadata, slot_mappings,
            last_hidden_states, aux_hidden_states, *args, **kwargs
        )

    cls.propose = _fast_propose
    cls._paiton_opt_cat5_fc = True
    sys.stderr.write("[paiton_rdna4_opt.prefill_opt] hooked DFlash2Speculator.propose (fused cat5->FP8 fc @ M>64)\n")
    sys.stderr.flush()


# ============================================================================
# 2. Hook paiton_arnq -> rdna4_silu_mul_quant_lds for M >= 65
# ============================================================================

# Hook registration point: called when Paiton r8's `paiton_arnq` extension
# module is imported. Intercepts its C extension launcher `_ext()` to plug in:
#   1. `rdna4_silu_mul_quant_lds` for prefill M>=65 (0-LDS register-only SiLU*mul+FP8).
#   2. `rdna4_gdn_norm_quant_lds` for prefill M>=65 GDN gated-RMSNorm+FP8, PLUS
#      a zero-kernel bypass on decode M<=64 when `target_fused_ops` already fused
#      GDN gated-RMSNorm+FP8 into the preceding GDN verify kernel (handshake via
#      `GDN_FUSED_STATE["last_o_ptr"]`).
def hook_arnq_silu_lds(arnq_mod):
    if getattr(arnq_mod, "_paiton_opt_silu_lds", False):
        return
    orig_ext = getattr(arnq_mod, "_ext", None)
    if orig_ext is None:
        return
    use_silu = os.environ.get("PAITON_OPT_PREFILL_SILU_LDS", "0") == "1"
    use_gdn_norm = os.environ.get("PAITON_OPT_PREFILL_GDN_NORM_LDS", "0") == "1"
    use_gdn_fused = (
        os.environ.get("PAITON_OPT_GDN_FUSED_NORM_QUANT", "1") == "1"
        and os.environ.get("PAITON_OPT_GDN_VERIFY_FAST", "0") == "1"
        and os.environ.get("PAITON_OPT_W3_RMS_MEGA", "0") == "1"
    )

    def _patch_ext(ext):
        if ext is None or getattr(ext, "_paiton_opt_c6_arnq_patched", False):
            return
        c6 = load_c6_lib()
        if use_silu and hasattr(ext, "launch_silu_mul_quant"):
            orig_launch = ext.launch_silu_mul_quant

            def _fast_launch_silu(gu_ptr, q_ptr, sc_ptr, M, H, stream, *extra):
                tiled = extra[0] if extra else 0
                if tiled == 0 and M >= 65 and 0 < H <= 24576 and (H & 7) == 0:
                    rc = c6.rdna4_silu_mul_quant_lds(gu_ptr, q_ptr, sc_ptr, M, H, stream)
                    if rc == 0:
                        _STATS["silu_lds_calls"] += 1
                        if _STATS["silu_lds_calls"] == 1:
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_silu_mul_quant_lds M={M} H={H}\n"
                            )
                            sys.stderr.flush()
                        return 0
                return orig_launch(gu_ptr, q_ptr, sc_ptr, M, H, stream, *extra)

            ext.launch_silu_mul_quant = _fast_launch_silu

        if (use_gdn_norm or use_gdn_fused) and hasattr(ext, "launch_gdn_norm_quant"):
            orig_gdn_launch = ext.launch_gdn_norm_quant
            from .target_fused_ops import GDN_FUSED_STATE

            def _fast_launch_gdn_norm(x_ptr, z_ptr, z_stride, w_ptr, q_ptr, sc_ptr, M, N, eps, stream, *extra):
                # Decode zero-kernel bypass: if `target_fused_ops` armed
                # `last_o_ptr`, GDN verify already produced quantized FP8 outputs
                # in-place; record `(q_ptr, sc_ptr)` for the downstream `out_proj`
                # megakernel and return immediately without launching a kernel!
                if not extra and M <= 64 and N == 6144 and GDN_FUSED_STATE["last_o_ptr"] != 0:
                    if x_ptr == GDN_FUSED_STATE["last_o_ptr"]:
                        if z_ptr != GDN_FUSED_STATE["last_z_ptr"] or z_stride != 16480:
                            raise RuntimeError(
                                f"GDN fused norm_quant mismatch: z_ptr={z_ptr:#x} != {GDN_FUSED_STATE['last_z_ptr']:#x} z_stride={z_stride}"
                            )
                        GDN_FUSED_STATE["last_o_ptr"] = 0
                        GDN_FUSED_STATE["last_z_ptr"] = 0
                        GDN_FUSED_STATE["armed_q_ptr"] = q_ptr
                        GDN_FUSED_STATE["armed_sc_ptr"] = sc_ptr
                        if not GDN_FUSED_STATE["logged_bypass"]:
                            GDN_FUSED_STATE["logged_bypass"] = True
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE fused gdn_norm_quant bypass (M={M}, 0 kernels!)\n"
                            )
                            sys.stderr.flush()
                        return 0
                # Prefill path (M >= 65): fast LDS-assisted GDN gated-RMSNorm + FP8 quant.
                if use_gdn_norm and not extra and M >= 65 and N == 6144 and (z_stride & 3) == 0:
                    rc = c6.rdna4_gdn_norm_quant_lds(
                        x_ptr, z_ptr, int(z_stride), w_ptr, q_ptr, sc_ptr, int(M), float(eps), stream
                    )
                    if rc == 0:
                        _STATS["gdn_norm_lds_calls"] += 1
                        if _STATS["gdn_norm_lds_calls"] == 1:
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_gdn_norm_quant_lds M={M} N={N} zs={z_stride}\n"
                            )
                            sys.stderr.flush()
                        return 0
                return orig_gdn_launch(x_ptr, z_ptr, z_stride, w_ptr, q_ptr, sc_ptr, M, N, eps, stream, *extra)

            ext.launch_gdn_norm_quant = _fast_launch_gdn_norm

        ext._paiton_opt_c6_arnq_patched = True

    @wraps(orig_ext)
    def _wrapped_ext():
        ext = orig_ext()
        _patch_ext(ext)
        return ext

    arnq_mod._ext = _wrapped_ext
    arnq_mod._paiton_opt_silu_lds = True
    sys.stderr.write(
        f"[paiton_rdna4_opt.prefill_opt] armed paiton_arnq prefill LDS hooks "
        f"(silu_lds={use_silu}, gdn_norm_lds={use_gdn_norm}, M>=65)\n"
    )
    sys.stderr.flush()


# ============================================================================
# 3. Hook paiton_gdn -> internal prefill checkpointing + zero-sync HIP state I/O
# ============================================================================

# Persistent FP32 GDN recurrent-state scratch (`[nseq, H, K, V]`), reused across
# all 48 GDN layers so prefill never allocates 48x transient 3.1 MB FP32 copies.
def _get_gdn_state_scratch(dev, nseq: int, H: int, K: int, V: int) -> torch.Tensor:
    key = (dev, H, K, V)
    buf = _GDN_STATE_SCRATCH.get(key)
    if buf is None or buf.shape[0] < nseq:
        buf = torch.empty((max(nseq, 8), H, K, V), dtype=torch.float32, device=dev)
        _GDN_STATE_SCRATCH[key] = buf
    return buf[:nseq]


# Cached 1-element `True` tensor on device for Part-B checkpoint continuation.
def _get_true_1(dev) -> torch.Tensor:
    t = _GDN_TRUE_1_CACHE.get(dev)
    if t is None:
        t = torch.ones((1,), dtype=torch.bool, device=dev)
        _GDN_TRUE_1_CACHE[dev] = t
    return t


# Zero-alloc HIP GDN state loader: replaces PyTorch's `ssm_state[state_idx].float()`
# + boolean-masked zeroing (`initial_state[~has_init] = 0`, which triggers an
# `index_elementwise` launch AND allocates a fresh FP32 tensor on every layer)
# with a single fused gather+cast+conditional-zero kernel into static scratch.
def _fast_load_ssm_fp32(c6, ssm_state, state_idx, has_init, H, K, V, stream):
    nseq = int(state_idx.shape[0])
    dev = ssm_state.device
    if (
        ssm_state.dtype in (torch.float16, torch.bfloat16)
        and ssm_state.dim() == 4
        and ssm_state.stride(3) == 1
        and ssm_state.stride(2) == V
        and ssm_state.stride(1) == K * V
    ):
        idx32 = state_idx if (state_idx.dtype == torch.int32 and state_idx.is_contiguous()) else state_idx.to(torch.int32).contiguous()
        hi_ptr = 0
        if has_init is not None:
            hi_u8 = has_init if (has_init.dtype in (torch.bool, torch.uint8) and has_init.is_contiguous()) else has_init.to(torch.bool).contiguous()
            hi_ptr = hi_u8.data_ptr()
        dst = _get_gdn_state_scratch(dev, nseq, H, K, V)
        is_bf16 = 1 if ssm_state.dtype == torch.bfloat16 else 0
        rc = c6.rdna4_gdn_state_load_fp32(
            ssm_state.data_ptr(), idx32.data_ptr(), hi_ptr, dst.data_ptr(),
            nseq, int(ssm_state.stride(0)), is_bf16, H * K * V, stream,
        )
        if rc == 0:
            return dst
    initial_state = ssm_state[state_idx].float()
    if has_init is not None:
        initial_state[~has_init, ...] = 0
    return initial_state


# Zero-alloc HIP GDN state writer: scatters the FP32 final recurrent state back
# into the FP16/BF16 paged `ssm_state` slot without PyTorch's temporary cast +
# `index_put_` kernel pair.
def _fast_store_ssm_fp16(c6, final_fp32, ssm_state, state_idx, H, K, V, stream):
    nseq = int(state_idx.shape[0])
    if (
        final_fp32.dtype == torch.float32
        and final_fp32.is_contiguous()
        and ssm_state.dtype in (torch.float16, torch.bfloat16)
        and ssm_state.dim() == 4
        and ssm_state.stride(3) == 1
        and ssm_state.stride(2) == V
        and ssm_state.stride(1) == K * V
    ):
        idx32 = state_idx if (state_idx.dtype == torch.int32 and state_idx.is_contiguous()) else state_idx.to(torch.int32).contiguous()
        is_bf16 = 1 if ssm_state.dtype == torch.bfloat16 else 0
        rc = c6.rdna4_gdn_state_store_fp16(
            final_fp32.data_ptr(), ssm_state.data_ptr(), idx32.data_ptr(),
            nseq, int(ssm_state.stride(0)), is_bf16, H * K * V, stream,
        )
        if rc == 0:
            return
    ssm_state[state_idx] = final_fp32.to(ssm_state.dtype)


# Zero-CPU-sync conditional conv1d state slot copy: copies `conv_state[src_idx]`
# -> `conv_state[dst_idx]` on GPU predicated by `cond_or_none` (eliminating
# PyTorch's `bool(cond[0].item())` host synchronization!).
def _fast_copy_conv_slot(c6, conv_state, src_idx, dst_idx, cond_or_none, stream):
    nseq = int(src_idx.shape[0])
    elems = int(conv_state[0].numel())
    slot_contig = conv_state[0].is_contiguous() or (
        conv_state.dim() == 3
        and int(conv_state.stride(1)) == 1
        and int(conv_state.stride(2)) == int(conv_state.size(1))
    )
    if (
        conv_state.element_size() == 2
        and (elems & 7) == 0
        and (int(conv_state.stride(0)) & 7) == 0
        and slot_contig
    ):
        s32 = src_idx if (src_idx.dtype == torch.int32 and src_idx.is_contiguous()) else src_idx.to(torch.int32).contiguous()
        d32 = dst_idx if (dst_idx.dtype == torch.int32 and dst_idx.is_contiguous()) else dst_idx.to(torch.int32).contiguous()
        c_ptr = 0
        if cond_or_none is not None:
            cu8 = cond_or_none if (cond_or_none.dtype in (torch.bool, torch.uint8) and cond_or_none.is_contiguous()) else cond_or_none.to(torch.bool).contiguous()
            c_ptr = cu8.data_ptr()
        rc = c6.rdna4_gdn_conv_copy(
            conv_state.data_ptr(), s32.data_ptr(), d32.data_ptr(), c_ptr,
            nseq, int(conv_state.stride(0)), elems, stream,
        )
        if rc == 0:
            return
    if cond_or_none is None or bool(cond_or_none[0].item()):
        conv_state[dst_idx] = conv_state[src_idx]


# Per-subrange GDN prefill fallback helper (used when batched checkpointing
# `bplan` cannot run, e.g. ck_i < 3): executes conv_prep -> kkt_solve ->
# chunk_scan on a single contiguous subrange with optional FP32 initial-state
# handoff from Part A directly into Part B (zero FP16 round-trip error).
def _run_gdn_prefill_subrange(
    c6,
    gdn_mod,
    self_layer,
    mixed_qkv,
    a,
    b,
    conv_w,
    conv_state,
    ssm_state,
    A_log,
    dt_bias,
    o_slice,
    state_idx_1,
    has_init_1,
    H,
    Hg,
    stream,
    initial_state_override=None,
):
    """Run Paiton's exact conv_prep -> kkt_solve -> chunk_scan on a single contiguous slice with zero CPU sync."""
    t_len = int(mixed_qkv.shape[0])
    if t_len == 0:
        return None
    dev = mixed_qkv.device
    cu_key = (dev, t_len)
    cu_1 = _GDN_CU1_CACHE.get(cu_key)
    if cu_1 is None:
        if len(_GDN_CU1_CACHE) > 64:
            _GDN_CU1_CACHE.clear()
        cu_1 = torch.tensor([0, t_len], dtype=torch.int32, device=dev)
        _GDN_CU1_CACHE[cu_key] = cu_1
    q, k, v, g, beta = gdn_mod.conv_prep(
        mixed_qkv, conv_w, self_layer.conv1d.bias, conv_state,
        state_idx_1, has_init_1, a, b, A_log, dt_bias, cu_1, 1, t_len, H, Hg,
    )
    A = gdn_mod.kkt_solve(k, beta, g, cu_1, 1, t_len, H, Hg)
    if initial_state_override is not None:
        initial_state = initial_state_override
    else:
        initial_state = _fast_load_ssm_fp32(
            c6, ssm_state, state_idx_1, has_init_1, H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream
        )
    o_buf = o_slice.view(1, t_len, H, gdn_mod.HEAD_V)
    _set_gdn_scan_kind_prefill()
    out = gdn_mod.fused_prefill(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), A.unsqueeze(0),
        g.unsqueeze(0), beta.unsqueeze(0), gdn_mod.HEAD_K ** -0.5, initial_state,
        True, cu_1, None, out=o_buf,
    )
    if out is None:
        raise RuntimeError(f"paiton_gdn ckpt: chunk_scan declined t_len={t_len}")
    _fast_store_ssm_fp16(c6, out[1], ssm_state, state_idx_1, H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream)
    return out[1]


# Hook registration point: called when Paiton r8's `paiton_gdn` module is
# imported. Wraps `forward_core_fused` (for prefill and mixed prefill+spec
# batches; pure decode passes straight through) and `conv_prep` (0-LDS HIP).
#
# Why internal GDN prefill checkpointing is a huge win:
#   Under prefix caching (`mamba_cache_mode='align'`), stock vLLM must save a
#   GDN checkpoint at the last block boundary inside a long prompt. Without
#   internal checkpointing, the scheduler has to split the prompt into an extra
#   prefill chunk, triggering another 10 GB full-model weight sweep across all
#   64 W3 layers and 16 full-attention layers. By enabling
#   `num_prefill_checkpoint_blocks=1` (in `gdn_lazy_align.py`) and splitting ONLY
#   the 48 GDN recurrences internally at `ckpt.offsets` (Part A -> save ckpt
#   slot -> FP32 handoff -> Part B -> save run slot), all 64 linear/MLP layers
#   and 16 full-attention layers run in ONE large chunk, with zero CPU-GPU syncs
#   across all 48 layers via step-level `ForwardContext` caching!
def hook_gdn_prefill_checkpoint(gdn_mod):
    """Wrap paiton_gdn.forward_core_fused for internal prefill checkpoints + zero-sync HIP state I/O."""
    if getattr(gdn_mod, "_paiton_opt_prefill_ckpt", False):
        return
    orig_fwd = getattr(gdn_mod, "forward_core_fused", None)
    if orig_fwd is None:
        return
    use_fast_state = os.environ.get("PAITON_OPT_PREFILL_GDN_STATE_FAST", "1") == "1"

    @wraps(orig_fwd)
    def _ckpt_forward_core_fused(self_layer, mixed_qkv, b, a, core_attn_out) -> bool:
        if not gdn_mod.ALL or gdn_mod._pdk is None:
            return False
        # Fast path: pure decode is untouched so decode hooks run with 0 overhead.
        try:
            plan = gdn_mod._plan(self_layer, mixed_qkv, b, a, core_attn_out)
        except Exception:
            return orig_fwd(self_layer, mixed_qkv, b, a, core_attn_out)
        if plan is None:
            return False
        kind, T, conv_state, ssm_state, md, (sidx, cu) = plan
        if kind == "decode":
            return orig_fwd(self_layer, mixed_qkv, b, a, core_attn_out)

        ckpt = getattr(md, "checkpoint", None)
        offsets = getattr(ckpt, "offsets", None) if ckpt is not None else None
        has_ckpt = bool(offsets) and any(o > 0 for o in offsets)
        if not has_ckpt and not use_fast_state:
            return orig_fwd(self_layer, mixed_qkv, b, a, core_attn_out)

        c6 = load_c6_lib()
        stream = torch.cuda.current_stream(mixed_qkv.device).cuda_stream
        H = self_layer.num_v_heads // self_layer.tp_size
        Hg = self_layer.num_k_heads // self_layer.tp_size
        conv_w = self_layer.conv1d.weight.view(
            self_layer.conv1d.weight.size(0), self_layer.conv1d.weight.size(2)
        )
        A_log, dt_bias = gdn_mod._gate_params(self_layer)
        mixed_qkv_t, a_t, b_t = mixed_qkv[:T], a[:T], b[:T]

        spec_o = None
        o_prefill_direct = None
        mixed_needs_scatter = False
        # Mixed batch (`prefill+spec`): vLLM packs ongoing speculative-decode
        # requests alongside chunked-prefill requests in one forward pass.
        # Stock Paiton copies both slices via 6x `index_select` + 2x `index_copy_`.
        # Here we inspect CPU `spec_sequence_masks_cpu` (zero GPU sync, cached
        # once on `md` for all 48 layers): when tokens are contiguous
        # (`spec_first` or `prefill_first`), we slice directly with ZERO copies
        # and run our single-launch `rdna4_gdn_verify_single` on the spec slice!
        if kind == "prefill+spec":
            si, ni = md.spec_token_indx, md.non_spec_token_indx
            nspec = int(md.num_spec_decodes)
            maxq = (self_layer.num_spec + 1) if gdn_mod.LAZY else sidx.size(-1)
            scu = md.spec_query_start_loc[: nspec + 1]
            ts = int(si.shape[0])
            tp_mixed = int(ni.shape[0])

            # Check on CPU (zero GPU-CPU sync, cached on md across all 48 GDN layers)
            # whether spec & non-spec tokens form contiguous slices [0:ts]/[ts:T] or [0:tp]/[tp:T].
            split_layout = getattr(md, "_paiton_opt_split_layout", None)
            if split_layout is None:
                split_layout = "interleaved"
                mask_cpu = getattr(md, "spec_sequence_masks_cpu", None)
                if (
                    ts + tp_mixed == T
                    and ts > 0
                    and tp_mixed > 0
                    and nspec > 0
                    and mask_cpu is not None
                    and mask_cpu.dim() == 1
                    and not mask_cpu.is_cuda
                    and mask_cpu.numel() >= nspec
                ):
                    if bool(mask_cpu[:nspec].all()) and not bool(mask_cpu[nspec:].any()):
                        split_layout = "spec_first"
                    elif (
                        mask_cpu.numel() > nspec
                        and not bool(mask_cpu[:-nspec].any())
                        and bool(mask_cpu[-nspec:].all())
                    ):
                        split_layout = "prefill_first"
                try:
                    md._paiton_opt_split_layout = split_layout
                except Exception:
                    pass

            if split_layout == "spec_first":
                x_spec = mixed_qkv_t[:ts]
                a_spec, b_spec = a_t[:ts], b_t[:ts]
                spec_o = core_attn_out[:ts].view(ts, H, gdn_mod.HEAD_V)
                mixed_qkv_t = mixed_qkv_t[ts:T]
                a_t, b_t = a_t[ts:T], b_t[ts:T]
                o_prefill_direct = core_attn_out[ts:T]
                _STATS["gdn_mixed_zerocopy"] += 1
                if _STATS["gdn_mixed_zerocopy"] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE zero-copy prefill+spec GDN "
                        f"(layout=spec_first ts={ts} tp={tp_mixed} nspec={nspec})\n"
                    )
                    sys.stderr.flush()
            elif split_layout == "prefill_first":
                mixed_qkv_p = mixed_qkv_t[:tp_mixed]
                a_p, b_p = a_t[:tp_mixed], b_t[:tp_mixed]
                o_prefill_direct = core_attn_out[:tp_mixed]
                x_spec = mixed_qkv_t[tp_mixed:T]
                a_spec, b_spec = a_t[tp_mixed:T], b_t[tp_mixed:T]
                spec_o = core_attn_out[tp_mixed:T].view(ts, H, gdn_mod.HEAD_V)
                mixed_qkv_t, a_t, b_t = mixed_qkv_p, a_p, b_p
                _STATS["gdn_mixed_zerocopy"] += 1
                if _STATS["gdn_mixed_zerocopy"] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE zero-copy prefill+spec GDN "
                        f"(layout=prefill_first ts={ts} tp={tp_mixed} nspec={nspec})\n"
                    )
                    sys.stderr.flush()
            else:
                # Truly interleaved batch: fall back to gather + trailing scatter.
                x_spec = mixed_qkv_t.index_select(0, si)
                a_spec, b_spec = a_t.index_select(0, si), b_t.index_select(0, si)
                spec_o = torch.empty((ts, H, gdn_mod.HEAD_V), device=mixed_qkv.device, dtype=torch.bfloat16)
                mixed_qkv_t = mixed_qkv_t.index_select(0, ni)
                a_t, b_t = a_t.index_select(0, ni), b_t.index_select(0, ni)
                mixed_needs_scatter = True

            # Use our single-launch fused rdna4_gdn_verify_single for the spec slice when eligible!
            used_fast_verify = False
            if (
                gdn_mod.LAZY
                and ssm_state.dtype == torch.float16
                and a_spec.dtype == torch.bfloat16
                and b_spec.dtype == torch.bfloat16
                and conv_state.stride(1) == 1
                and H == 48 and Hg == 16
                and 1 <= nspec <= 8 and 1 <= maxq <= 8
                and x_spec.stride(1) == 1
                and a_spec.stride(0) == b_spec.stride(0)
                and sidx.dtype == torch.int32 and sidx.stride(1) == 1
                and scu.dtype == torch.int32 and scu.is_contiguous()
                and md.num_accepted_tokens.dtype == torch.int32 and md.num_accepted_tokens.is_contiguous()
            ):
                from .target_fused_ops import _load_gdn_verify_lib
                vf_lib = _load_gdn_verify_lib()
                if vf_lib is not None:
                    state_len_max = min(int(conv_state.size(2)), (4 - 1) + (maxq - 1))
                    if state_len_max >= 3:
                        arrive = _get_verify_arrive(mixed_qkv.device)
                        cb_ptr = self_layer.conv1d.bias.data_ptr() if self_layer.conv1d.bias is not None else 0
                        rc = vf_lib.rdna4_gdn_verify_single(
                            x_spec.data_ptr(), int(x_spec.stride(0)),
                            conv_w.data_ptr(), cb_ptr,
                            conv_state.data_ptr(), int(conv_state.stride(0)), int(conv_state.stride(2)), state_len_max,
                            sidx.data_ptr(), int(sidx.stride(0)),
                            md.num_accepted_tokens.data_ptr(), scu.data_ptr(),
                            a_spec.data_ptr(), b_spec.data_ptr(), int(a_spec.stride(0)),
                            A_log.data_ptr(), dt_bias.data_ptr(),
                            ssm_state.data_ptr(), int(ssm_state.stride(0)), int(ssm_state.stride(1)),
                            spec_o.data_ptr(), sidx.data_ptr(), int(sidx.stride(0)),
                            arrive.data_ptr(), nspec, H, Hg,
                            float(gdn_mod.HEAD_K ** -0.5), float(gdn_mod.SOFTPLUS_THRESHOLD),
                            -1, stream,
                        )
                        if rc == 0:
                            used_fast_verify = True

            if not used_fast_verify:
                sq, sk, sv = gdn_mod.conv_update(
                    x_spec, conv_w, self_layer.conv1d.bias, conv_state,
                    (4 - 1) + (maxq - 1), sidx[:, 0][:nspec],
                    md.num_accepted_tokens, scu, nspec, ts, H, Hg, maxq,
                )
                if gdn_mod.LAZY:
                    gdn_mod.lazy_update(
                        sq, sk, sv, a_spec, b_spec, A_log, dt_bias, ssm_state, spec_o, scu,
                        sidx, md.num_accepted_tokens, nspec, H, Hg, gdn_mod.HEAD_K ** -0.5,
                    )
                else:
                    gdn_mod.recurrent_update(
                        sq, sk, sv, a_spec, b_spec, A_log, dt_bias, ssm_state, spec_o, scu,
                        sidx, md.num_accepted_tokens, nspec, H, Hg, gdn_mod.HEAD_K ** -0.5,
                    )

        nseq = md.num_prefills
        tp = int(mixed_qkv_t.shape[0])

        # Case A: No internal checkpoint needed this step - run standard batched
        # GDN prefill using our zero-alloc HIP state load/store kernels (cutting
        # 96x PyTorch `index_elementwise` / `index_put_` launches per step).
        if not has_ckpt:
            # Batched non-checkpointed prefill using zero-alloc HIP state load/store!
            # Cache int32 state_idx & bool has_init on md once across all 48 GDN layers!
            p_idx = getattr(md, "_paiton_opt_gdn_pidx32", None)
            if p_idx is None:
                raw_idx = md.prefill_state_indices
                p_idx = raw_idx if (raw_idx.dtype == torch.int32 and raw_idx.is_contiguous()) else raw_idx.to(torch.int32).contiguous()
                try:
                    md._paiton_opt_gdn_pidx32 = p_idx
                except Exception:
                    pass
            p_hi = getattr(md, "_paiton_opt_gdn_phi_u8", None)
            if p_hi is None:
                raw_hi = md.prefill_has_initial_state
                if raw_hi is None:
                    p_hi = False
                else:
                    p_hi = raw_hi if (raw_hi.dtype in (torch.bool, torch.uint8) and raw_hi.is_contiguous()) else raw_hi.to(torch.bool).contiguous()
                try:
                    md._paiton_opt_gdn_phi_u8 = p_hi
                except Exception:
                    pass
            p_hi_arg = None if p_hi is False else p_hi

            q, k, v, g, beta = gdn_mod.conv_prep(
                mixed_qkv_t, conv_w, self_layer.conv1d.bias, conv_state,
                md.non_spec_state_indices_tensor, md.has_initial_state, a_t, b_t,
                A_log, dt_bias, cu, nseq, tp, H, Hg,
            )
            A = gdn_mod.kkt_solve(k, beta, g, cu, nseq, tp, H, Hg)
            initial_state = _fast_load_ssm_fp32(
                c6, ssm_state, p_idx, p_hi_arg,
                H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream,
            )
            if o_prefill_direct is not None:
                o_buf = o_prefill_direct.view(1, tp, H, gdn_mod.HEAD_V)
            elif spec_o is None:
                o_buf = core_attn_out[:tp].view(1, tp, H, gdn_mod.HEAD_V)
            else:
                o_buf = torch.empty((1, tp, H, gdn_mod.HEAD_V), device=mixed_qkv.device, dtype=torch.bfloat16)
            _set_gdn_scan_kind_prefill()
            out = gdn_mod.fused_prefill(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), A.unsqueeze(0),
                g.unsqueeze(0), beta.unsqueeze(0), gdn_mod.HEAD_K ** -0.5, initial_state,
                True, cu, None, out=o_buf,
            )
            if out is None:
                raise RuntimeError("paiton_gdn: chunk_scan declined a shape the preamble accepted")
            _fast_store_ssm_fp16(
                c6, out[1], ssm_state, p_idx,
                H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream,
            )
            _STATS["gdn_fast_state_calls"] += 1
            if _STATS["gdn_fast_state_calls"] == 1:
                sys.stderr.write(
                    f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE fast GDN prefill state I/O (nseq={nseq}, tp={tp}, 0 index_elementwise!)\n"
                )
                sys.stderr.flush()
            if mixed_needs_scatter:
                dst = core_attn_out[:T]
                dst.index_copy_(0, md.spec_token_indx, spec_o)
                dst.index_copy_(0, md.non_spec_token_indx, o_buf.squeeze(0))
            gdn_mod._zero_tail(core_attn_out, T)
            return True

        # Case B: Internal checkpoint active for at least one prefill request!
        if o_prefill_direct is not None:
            o_prefill = o_prefill_direct.view(tp, H, gdn_mod.HEAD_V)
        elif spec_o is None:
            o_prefill = core_attn_out[:tp].view(tp, H, gdn_mod.HEAD_V)
        else:
            o_prefill = torch.empty((tp, H, gdn_mod.HEAD_V), device=mixed_qkv.device, dtype=torch.bfloat16)

        dev = mixed_qkv.device
        true_1 = _get_true_1(dev)
        ck_off_list = offsets[-nseq:]

        # Step-level cache on ForwardContext (shared across all 48 GDN layers and
        # all Mamba md groups, automatically freed at the end of the forward step).
        # Caching `cu_list`, normalized index tensors, and the batched checkpoint
        # plan `bplan` here eliminates up to 48x redundant GPU-CPU syncs per step!
        step_cache = None
        cu_cache = None
        fc = None
        try:
            from vllm.forward_context import get_forward_context
            fc = get_forward_context()
            if fc is not None:
                step_cache = getattr(fc, "_paiton_opt_gdn_ckpt_cache", None)
                if step_cache is None:
                    step_cache = {}
                    fc._paiton_opt_gdn_ckpt_cache = step_cache
                cu_cache = getattr(fc, "_paiton_opt_gdn_cu_cache", None)
                if cu_cache is None:
                    cu_cache = {}
                    fc._paiton_opt_gdn_cu_cache = cu_cache
        except Exception:
            step_cache = None
            cu_cache = None
            fc = None

        step_key = (
            int(cu.data_ptr()),
            int(md.prefill_state_indices.data_ptr()),
            int(ckpt.state_indices.data_ptr()),
            tp,
            nseq,
            tuple(int(x) for x in ck_off_list),
        )
        cached_entry = step_cache.get(step_key) if step_cache is not None else None
        if cached_entry is not None:
            cu_list, ck_slots, run_slots, has_inits, bplan = cached_entry
        else:
            # Resolve cumulative prefill sequence lengths `cu_list` with zero GPU
            # sync whenever possible: trivial `[0, tp]` for nseq==1, or slice from
            # CPU `query_start_loc_cpu` on `md` / `fc.attn_metadata`, falling back
            # to `cu.tolist()` only as a last resort (and caching across 48 layers).
            cu_key = (int(cu.data_ptr()), tp, nseq)
            cu_list = cu_cache.get(cu_key) if cu_cache is not None else None
            if cu_list is None:
                cu_list = getattr(md, "_paiton_opt_cu_list", None)
            if cu_list is None and nseq == 1:
                # Single prefill sequence: cumulative lengths are trivially [0, tp] with zero GPU sync!
                cu_list = [0, int(tp)]
            if cu_list is None:
                # Prefer CPU metadata (zero GPU-CPU sync!) before falling back to cu.tolist()
                qsl_cpu = getattr(md, "query_start_loc_cpu", None)
                if qsl_cpu is None and fc is not None:
                    am = getattr(fc, "attn_metadata", None)
                    if isinstance(am, dict):
                        for _am_v in am.values():
                            _cand = getattr(_am_v, "query_start_loc_cpu", None)
                            if _cand is not None and (not hasattr(_cand, "is_cuda") or not _cand.is_cuda):
                                qsl_cpu = _cand
                                break
                if qsl_cpu is not None and (not hasattr(qsl_cpu, "is_cuda") or not qsl_cpu.is_cuda):
                    try:
                        ns_off = int(getattr(md, "num_spec_decodes", 0) or 0)
                        q_slice = qsl_cpu[ns_off : ns_off + nseq + 1].tolist()
                        if len(q_slice) == nseq + 1 and (q_slice[-1] - q_slice[0]) == tp:
                            base0 = int(q_slice[0])
                            cu_list = [int(v) - base0 for v in q_slice]
                    except Exception:
                        cu_list = None
                if cu_list is None:
                    cu_list = cu.tolist()
                if cu_cache is not None:
                    cu_cache[cu_key] = cu_list
                try:
                    md._paiton_opt_cu_list = cu_list
                except Exception:
                    pass
            elif cu_cache is not None and cu_key not in cu_cache:
                cu_cache[cu_key] = cu_list

            ck_slots = getattr(md, "_paiton_opt_gdn_ck32", None)
            if ck_slots is None:
                raw_ck = ckpt.state_indices[-nseq:]
                ck_slots = raw_ck if (raw_ck.dtype == torch.int32 and raw_ck.is_contiguous()) else raw_ck.to(torch.int32).contiguous()
                try:
                    md._paiton_opt_gdn_ck32 = ck_slots
                except Exception:
                    pass
            run_slots = getattr(md, "_paiton_opt_gdn_run32", None)
            if run_slots is None:
                raw_r = md.prefill_state_indices
                run_slots = raw_r if (raw_r.dtype == torch.int32 and raw_r.is_contiguous()) else raw_r.to(torch.int32).contiguous()
                try:
                    md._paiton_opt_gdn_run32 = run_slots
                except Exception:
                    pass
            has_inits = getattr(md, "_paiton_opt_gdn_hi8", None)
            if has_inits is None:
                raw_h = md.prefill_has_initial_state
                has_inits = raw_h if (raw_h.dtype in (torch.bool, torch.uint8) and raw_h.is_contiguous()) else raw_h.to(torch.bool).contiguous()
                try:
                    md._paiton_opt_gdn_hi8 = has_inits
                except Exception:
                    pass

            # Batched checkpoint plan (`bplan`): instead of running `conv_prep` and
            # `kkt_solve` separately for Part A and Part B of every split sequence,
            # we pre-seed each Part B's conv1d state directly from the last 3 tokens
            # of Part A (`rdna4_gdn_conv_seed_from_x`, requiring `ck_i >= 3`) so ALL
            # Part-A, Part-B, and unsplit segments execute in ONE batched `conv_prep`
            # and ONE batched `kkt_solve` per layer! Built once per step and packed
            # into just 2 H2D transfers (one int32 tensor + one bool tensor).
            bplan = getattr(md, "_paiton_opt_ckpt_bplan", None)
            if bplan is None:
                bplan = False
                if (
                    hasattr(c6, "rdna4_gdn_conv_seed_from_x")
                    and conv_state.stride(1) == 1
                    and int(conv_state.size(1)) == 10240
                    and int(conv_state.size(2)) >= 3
                    and int(mixed_qkv_t.size(1)) == 10240
                    and int(mixed_qkv_t.stride(1)) == 1
                    and (int(mixed_qkv_t.stride(0)) & 7) == 0
                    and (int(conv_state.stride(0)) & 7) == 0
                    and (int(conv_state.stride(2)) & 7) == 0
                ):
                    all_ck_ok = True
                    n_sp_cnt = 0
                    for i in range(nseq):
                        qlen_i = int(cu_list[i + 1]) - int(cu_list[i])
                        ck_i = int(ck_off_list[i])
                        if 0 < ck_i < qlen_i:
                            if ck_i < 3:
                                all_ck_ok = False
                                break
                            n_sp_cnt += 1
                    if all_ck_ok and n_sp_cnt > 0:
                        run_l = run_slots.tolist()
                        ck_l = ck_slots.tolist()
                        hi_l = [bool(v) for v in has_inits.tolist()]
                        cu_sp = [0]
                        seg_sl = []
                        seg_hi = []
                        sp_r, sp_c, sp_h, sp_e = [], [], [], []
                        per_cu_a = []
                        per_cu_b = []

                        def _get_cu1(length):
                            ck_k = (dev, length)
                            t_cu = _GDN_CU1_CACHE.get(ck_k)
                            if t_cu is None:
                                if len(_GDN_CU1_CACHE) > 64:
                                    _GDN_CU1_CACHE.clear()
                                t_cu = torch.tensor([0, length], dtype=torch.int32, device=dev)
                                _GDN_CU1_CACHE[ck_k] = t_cu
                            return t_cu

                        # Partition each split sequence i into two disjoint conv
                        # segments: Part A writes its final conv state into `ck_l[i]`,
                        # while Part B starts from the 3-token seed in `run_l[i]` and
                        # overwrites `run_l[i]` with the sequence's final conv state.
                        for i in range(nseq):
                            s0 = int(cu_list[i])
                            s1 = int(cu_list[i + 1])
                            qlen_i = s1 - s0
                            ck_i = int(ck_off_list[i])
                            if 3 <= ck_i < qlen_i:
                                cu_sp.append(s0 + ck_i)
                                cu_sp.append(s1)
                                seg_sl.append(int(ck_l[i]))
                                seg_sl.append(int(run_l[i]))
                                seg_hi.append(hi_l[i])
                                seg_hi.append(True)
                                sp_r.append(int(run_l[i]))
                                sp_c.append(int(ck_l[i]))
                                sp_h.append(hi_l[i])
                                sp_e.append(s0 + ck_i)
                                per_cu_a.append(_get_cu1(ck_i))
                                per_cu_b.append(_get_cu1(qlen_i - ck_i))
                            else:
                                cu_sp.append(s1)
                                seg_sl.append(int(run_l[i]))
                                seg_hi.append(hi_l[i])
                                per_cu_a.append(_get_cu1(qlen_i))
                                per_cu_b.append(None)
                        # Verify all segment slots are distinct so parallel conv_prep
                        # never races on the same `conv_state` row.
                        if len(set(seg_sl)) == len(seg_sl):
                            n_cu = len(cu_sp)
                            n_sg = len(seg_sl)
                            n_sp = len(sp_r)
                            packed_i32 = torch.tensor(
                                cu_sp + seg_sl + sp_r + sp_c + sp_e,
                                dtype=torch.int32, device=dev,
                            )
                            packed_b = torch.tensor(
                                seg_hi + sp_h,
                                dtype=torch.bool, device=dev,
                            )
                            off0 = n_cu
                            off1 = off0 + n_sg
                            off2 = off1 + n_sp
                            off3 = off2 + n_sp
                            bplan = (
                                packed_i32[0:off0],
                                packed_i32[off0:off1],
                                packed_b[0:n_sg],
                                packed_i32[off1:off2],
                                packed_i32[off2:off3],
                                packed_b[n_sg : n_sg + n_sp],
                                packed_i32[off3 : off3 + n_sp],
                                n_sg,
                                n_sp,
                                per_cu_a,
                                per_cu_b,
                            )
                try:
                    md._paiton_opt_ckpt_bplan = bplan
                except Exception:
                    pass
            if step_cache is not None:
                step_cache[step_key] = (cu_list, ck_slots, run_slots, has_inits, bplan)

        # Execute batched checkpointed prefill (1x conv_prep + 1x kkt_solve across
        # all segments, then per-sequence chunk_scan with FP32 Part A -> Part B handoff).
        if bplan is not False:
            cu_sp, seg_sl, seg_hi, sp_r, sp_c, sp_h, sp_e, n_segs, n_sp, per_cu_a, per_cu_b = bplan
            # 1. Copy initial conv state from run slot -> ckpt slot (when has_init=True).
            # 2. Seed run slot with the 3 tokens immediately before checkpoint offset
            #    so Part B's conv1d window matches sequential execution bit-for-bit.
            _fast_copy_conv_slot(c6, conv_state, sp_r, sp_c, sp_h, stream)
            rc_seed = c6.rdna4_gdn_conv_seed_from_x(
                mixed_qkv_t.data_ptr(), int(mixed_qkv_t.stride(0)),
                conv_state.data_ptr(), int(conv_state.stride(0)), int(conv_state.stride(2)),
                sp_r.data_ptr(), sp_e.data_ptr(), n_sp, 10240, stream,
            )
            if rc_seed != 0:
                raise RuntimeError(f"rdna4_gdn_conv_seed_from_x failed rc={rc_seed}")
            # 3. Run ONE batched conv_prep and ONE batched kkt_solve across all segments.
            q_all, k_all, v_all, g_all, beta_all = gdn_mod.conv_prep(
                mixed_qkv_t, conv_w, self_layer.conv1d.bias, conv_state,
                seg_sl, seg_hi, a_t, b_t, A_log, dt_bias, cu_sp, n_segs, tp, H, Hg,
            )
            A_all = gdn_mod.kkt_solve(k_all, beta_all, g_all, cu_sp, n_segs, tp, H, Hg)
            init_all = _fast_load_ssm_fp32(
                c6, ssm_state, run_slots, has_inits, H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream,
            )
            # 4. Run chunk_scan: for split sequences, store Part A's final state to
            #    `ck_slots[i]` AND hand its exact FP32 state directly into Part B,
            #    then store Part B's final state to `run_slots[i]`.
            for i in range(nseq):
                s0 = int(cu_list[i])
                s1 = int(cu_list[i + 1])
                qlen = s1 - s0
                ck = int(ck_off_list[i])
                if 3 <= ck < qlen:
                    _set_gdn_scan_kind_prefill()
                    out_a = gdn_mod.fused_prefill(
                        q_all[s0 : s0 + ck].unsqueeze(0), k_all[s0 : s0 + ck].unsqueeze(0),
                        v_all[s0 : s0 + ck].unsqueeze(0), A_all[s0 : s0 + ck].unsqueeze(0),
                        g_all[s0 : s0 + ck].unsqueeze(0), beta_all[s0 : s0 + ck].unsqueeze(0),
                        gdn_mod.HEAD_K ** -0.5, init_all[i : i + 1], True, per_cu_a[i], None,
                        out=o_prefill[s0 : s0 + ck].view(1, ck, H, gdn_mod.HEAD_V),
                    )
                    if out_a is None:
                        raise RuntimeError(f"paiton_gdn ckpt batched A declined ck={ck}")
                    _fast_store_ssm_fp16(c6, out_a[1], ssm_state, ck_slots[i : i + 1], H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream)
                    _set_gdn_scan_kind_prefill()
                    out_b = gdn_mod.fused_prefill(
                        q_all[s0 + ck : s1].unsqueeze(0), k_all[s0 + ck : s1].unsqueeze(0),
                        v_all[s0 + ck : s1].unsqueeze(0), A_all[s0 + ck : s1].unsqueeze(0),
                        g_all[s0 + ck : s1].unsqueeze(0), beta_all[s0 + ck : s1].unsqueeze(0),
                        gdn_mod.HEAD_K ** -0.5, out_a[1], True, per_cu_b[i], None,
                        out=o_prefill[s0 + ck : s1].view(1, qlen - ck, H, gdn_mod.HEAD_V),
                    )
                    if out_b is None:
                        raise RuntimeError(f"paiton_gdn ckpt batched B declined rem={qlen - ck}")
                    _fast_store_ssm_fp16(c6, out_b[1], ssm_state, run_slots[i : i + 1], H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream)
                    _STATS["gdn_ckpt_splits"] += 1
                else:
                    _set_gdn_scan_kind_prefill()
                    out_s = gdn_mod.fused_prefill(
                        q_all[s0:s1].unsqueeze(0), k_all[s0:s1].unsqueeze(0),
                        v_all[s0:s1].unsqueeze(0), A_all[s0:s1].unsqueeze(0),
                        g_all[s0:s1].unsqueeze(0), beta_all[s0:s1].unsqueeze(0),
                        gdn_mod.HEAD_K ** -0.5, init_all[i : i + 1], True, per_cu_a[i], None,
                        out=o_prefill[s0:s1].view(1, qlen, H, gdn_mod.HEAD_V),
                    )
                    if out_s is None:
                        raise RuntimeError(f"paiton_gdn ckpt batched S declined qlen={qlen}")
                    _fast_store_ssm_fp16(c6, out_s[1], ssm_state, run_slots[i : i + 1], H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream)
            _STATS["gdn_ckpt_batched"] += 1
            if _STATS["gdn_ckpt_batched"] == 1:
                sys.stderr.write(
                    f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE batched GDN ckpt "
                    f"(nseq={nseq} n_segs={n_segs} n_split={n_sp} tp={tp}, 1x conv_prep + 1x kkt_solve!)\n"
                )
                sys.stderr.flush()
        else:
            # Sequential per-sequence fallback when `ck < 3` (cannot seed conv1d
            # from Part A alone because conv width is 4 and needs prior conv_state).
            for i in range(nseq):
                s0 = int(cu_list[i])
                s1 = int(cu_list[i + 1])
                qlen = s1 - s0
                ck = int(ck_off_list[i])
                run_idx = run_slots[i : i + 1]
                hi_idx = has_inits[i : i + 1]

                if 0 < ck < qlen:
                    ck_idx = ck_slots[i : i + 1]
                    _fast_copy_conv_slot(c6, conv_state, run_idx, ck_idx, hi_idx, stream)
                    init_a = _fast_load_ssm_fp32(
                        c6, ssm_state, run_idx, hi_idx, H, gdn_mod.HEAD_K, gdn_mod.HEAD_V, stream
                    )
                    final_a_fp32 = _run_gdn_prefill_subrange(
                        c6, gdn_mod, self_layer,
                        mixed_qkv_t[s0 : s0 + ck], a_t[s0 : s0 + ck], b_t[s0 : s0 + ck],
                        conv_w, conv_state, ssm_state, A_log, dt_bias,
                        o_prefill[s0 : s0 + ck], ck_idx, hi_idx, H, Hg, stream,
                        initial_state_override=init_a,
                    )
                    _fast_copy_conv_slot(c6, conv_state, ck_idx, run_idx, None, stream)
                    _run_gdn_prefill_subrange(
                        c6, gdn_mod, self_layer,
                        mixed_qkv_t[s0 + ck : s1], a_t[s0 + ck : s1], b_t[s0 + ck : s1],
                        conv_w, conv_state, ssm_state, A_log, dt_bias,
                        o_prefill[s0 + ck : s1], run_idx, true_1, H, Hg, stream,
                        initial_state_override=final_a_fp32,
                    )
                    _STATS["gdn_ckpt_splits"] += 1
                    if _STATS["gdn_ckpt_splits"] == 1:
                        sys.stderr.write(
                            f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE GDN internal prefill checkpoint "
                            f"qlen={qlen} ck={ck} (0 CPU sync, FP32 handoff!)\n"
                        )
                        sys.stderr.flush()
                else:
                    _run_gdn_prefill_subrange(
                        c6, gdn_mod, self_layer,
                        mixed_qkv_t[s0:s1], a_t[s0:s1], b_t[s0:s1],
                        conv_w, conv_state, ssm_state, A_log, dt_bias,
                        o_prefill[s0:s1], run_idx, hi_idx, H, Hg, stream,
                    )

        if mixed_needs_scatter:
            dst = core_attn_out[:T]
            dst.index_copy_(0, md.spec_token_indx, spec_o)
            dst.index_copy_(0, md.non_spec_token_indx, o_prefill)
        gdn_mod._zero_tail(core_attn_out, T)
        return True

    gdn_mod.forward_core_fused = _ckpt_forward_core_fused
    gdn_mod._paiton_opt_prefill_ckpt = True

    # Also replace `paiton_gdn.conv_prep` with our 0-LDS register sliding-window
    # HIP kernel (`rdna4_gdn_conv_prep`) for Qwen3.8-27B's exact GDN geometry
    # (H=48, Hg=16, BF16 inputs), eliminating LDS bank conflicts on prefill.
    if (
        os.environ.get("PAITON_OPT_PREFILL_GDN_CONV_PREP", "1") == "1"
        and hasattr(gdn_mod, "conv_prep")
        and not getattr(gdn_mod, "_paiton_opt_conv_prep", False)
    ):
        c6_cp = load_c6_lib()
        if hasattr(c6_cp, "rdna4_gdn_conv_prep"):
            orig_conv_prep = gdn_mod.conv_prep

            @wraps(orig_conv_prep)
            def _fast_conv_prep(x, conv_w, conv_bias, conv_state, cache_idx, has_init, a, b, A_log, dt_bias,
                                cu, num_seqs, T, H, Hg):
                if (
                    T > 0
                    and num_seqs > 0
                    and H == 48
                    and Hg == 16
                    and x.dtype == torch.bfloat16
                    and conv_w.dtype == torch.bfloat16
                    and conv_state.dtype == torch.bfloat16
                    and (int(x.stride(0)) & 3) == 0
                    and a.dtype in (torch.bfloat16, torch.float32)
                    and b.dtype == a.dtype
                    and int(a.stride(0)) == int(b.stride(0))
                    and a.stride(-1) == 1
                    and b.stride(-1) == 1
                    and conv_w.is_contiguous()
                    and A_log.dtype == torch.float32
                    and dt_bias.dtype == torch.float32
                ):
                    dev = x.device
                    q = torch.empty((T, Hg, gdn_mod.HEAD_K), device=dev, dtype=torch.bfloat16)
                    k = torch.empty((T, Hg, gdn_mod.HEAD_K), device=dev, dtype=torch.bfloat16)
                    v = torch.empty((T, H, gdn_mod.HEAD_V), device=dev, dtype=torch.bfloat16)
                    g = torch.empty((T, H), device=dev, dtype=torch.float32)
                    beta = torch.empty((T, H), device=dev, dtype=torch.float32)
                    total_chunks = ((T + 63) >> 6) + num_seqs
                    stream = torch.cuda.current_stream(dev).cuda_stream
                    rc = c6_cp.rdna4_gdn_conv_prep(
                        x.data_ptr(), int(x.stride(0)),
                        conv_w.data_ptr(),
                        conv_bias.data_ptr() if conv_bias is not None else 0,
                        conv_state.data_ptr(), int(conv_state.stride(0)), int(conv_state.stride(1)), int(conv_state.stride(2)),
                        cache_idx.data_ptr(), int(cache_idx.stride(0)),
                        has_init.data_ptr() if has_init is not None else 0,
                        a.data_ptr(), b.data_ptr(), int(a.stride(0)), 1 if a.dtype == torch.bfloat16 else 0,
                        A_log.data_ptr(), dt_bias.data_ptr(),
                        q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
                        cu.data_ptr(), int(total_chunks), int(num_seqs), int(T), int(H), int(Hg),
                        float(gdn_mod.SOFTPLUS_THRESHOLD), stream,
                    )
                    if rc == 0:
                        _STATS["gdn_conv_prep_calls"] += 1
                        if _STATS["gdn_conv_prep_calls"] == 1:
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_gdn_conv_prep T={T} nseq={num_seqs} chunks={total_chunks}\n"
                            )
                            sys.stderr.flush()
                        return q, k, v, g, beta
                return orig_conv_prep(
                    x, conv_w, conv_bias, conv_state, cache_idx, has_init, a, b, A_log, dt_bias,
                    cu, num_seqs, T, H, Hg,
                )

            gdn_mod.conv_prep = _fast_conv_prep
            gdn_mod._paiton_opt_conv_prep = True
            sys.stderr.write("[paiton_rdna4_opt.prefill_opt] hooked paiton_gdn.conv_prep (0-LDS sliding-window HIP)\n")

    sys.stderr.write(
        f"[paiton_rdna4_opt.prefill_opt] armed GDN internal prefill checkpoint + fast state I/O hook "
        f"(fast_state={use_fast_state})\n"
    )
    sys.stderr.flush()


# Register `paiton_rdna4::qk_norm_rope_kv4_write` custom op (with register_fake
# for torch.compile): fuses QK-RMSNorm, M-RoPE / 1D-RoPE, 2x FWHT-128 Hadamard
# rotation, and quantized 4-bit KV4 paged-cache write across all 16 full-attention
# layers of Qwen3.8-27B into a single HIP kernel, then records `(k_out.data_ptr(), M)`
# in `_KV4_FUSED_WRITTEN[layer_name]` so `hook_kv4_write_skip` skips the redundant
# `paiton_kv4_cache_write` call inside the attention layer immediately afterward.
def _ensure_qk_kv4_custom_op():
    global _QK_KV4_OP_REGISTERED
    if _QK_KV4_OP_REGISTERED:
        return
    c6 = load_c6_lib()
    if not hasattr(c6, "rdna4_qk_norm_rope_kv4_write"):
        return

    @torch.library.custom_op("paiton_rdna4::qk_norm_rope_kv4_write", mutates_args=())
    def qk_norm_rope_kv4_write(
        qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        eps: float,
        sec1: int,
        sec2: int,
        layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = int(qkv.shape[0])
        dev = qkv.device
        q_out = torch.empty((M, 24 * 256), dtype=qkv.dtype, device=dev)
        k_out = torch.empty((M, 4 * 256), dtype=qkv.dtype, device=dev)
        if M == 0:
            return q_out, k_out
        pos_stride = int(positions.stride(0)) if positions.ndim == 2 else 0
        stream = torch.cuda.current_stream(dev).cuda_stream
        # During PIECEWISE CUDA graph capture, KV cache writes belong outside the
        # piecewise graph (in attention); only fuse KV4 writes during eager runs
        # or FULL / FULL_DECODE_ONLY graph capture where `slot_mapping` is static.
        allow_fused_kv4 = True
        if torch.cuda.is_current_stream_capturing():
            try:
                from vllm.forward_context import get_forward_context
                from vllm.config.compilation import CUDAGraphMode
                fc = get_forward_context()
                if fc.cudagraph_runtime_mode not in (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY):
                    allow_fused_kv4 = False
            except Exception:
                allow_fused_kv4 = False
        attn_layer, kv_cache, slot_mapping = None, None, None
        if allow_fused_kv4:
            try:
                from vllm.model_executor.layers.attention.attention import get_attention_context
                _, attn_layer, kv_cache, slot_mapping = get_attention_context(layer_name)
                if isinstance(kv_cache, (list, tuple)) and len(kv_cache) > 0:
                    kv_cache = kv_cache[0]
            except Exception:
                attn_layer, kv_cache, slot_mapping = None, None, None
        # Match Paiton's exact KV4t paged layout: 1-byte packed tensor with
        # page stride 17920 B and head stride 4480 B (4 KV heads x 4480 = 17920).
        if (
            attn_layer is not None
            and kv_cache is not None
            and slot_mapping is not None
            and kv_cache.numel() > 0
            and kv_cache.dim() == 4
            and kv_cache.element_size() == 1
            and int(kv_cache.stride(0)) == 17920
            and int(kv_cache.stride(1)) == 4480
            and int(slot_mapping.shape[0]) >= M
            and slot_mapping.dtype == torch.int64
            and slot_mapping.is_contiguous()
            and qkv.dtype == torch.bfloat16
            and cos_sin.dtype == torch.bfloat16
            and positions.dtype == torch.int64
            and positions.stride(-1) == 1
            and cos_sin.is_contiguous()
        ):
            ks = getattr(attn_layer, "_k_scale", None)
            vs = getattr(attn_layer, "_v_scale", None)
            ks_ptr = ks.data_ptr() if (ks is not None and ks.dtype == torch.float32) else 0
            vs_ptr = vs.data_ptr() if (vs is not None and vs.dtype == torch.float32) else 0
            per_head = 1 if (ks is not None and ks.numel() >= 4) else 0
            rc = c6.rdna4_qk_norm_rope_kv4_write(
                qkv.data_ptr(), positions.data_ptr(), cos_sin.data_ptr(),
                q_w.data_ptr(), k_w.data_ptr(), q_out.data_ptr(),
                kv_cache.data_ptr(), slot_mapping.data_ptr(),
                ks_ptr, vs_ptr,
                int(qkv.stride(0)), int(pos_stride), 512,
                int(kv_cache.stride(0)), int(kv_cache.stride(1)), int(kv_cache.shape[0]),
                12288, 13312, M, int(sec1), int(sec2), float(eps), per_head, stream,
            )
            if rc == 0:
                _KV4_FUSED_WRITTEN[layer_name] = (k_out.data_ptr(), M)
                _STATS["qk_kv4_fused_calls"] += 1
                if _STATS["qk_kv4_fused_calls"] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE rdna4_qk_norm_rope_kv4_write M={M} layer={layer_name}\n"
                    )
                    sys.stderr.flush()
                return q_out, k_out
        # Fallback when KV cache is empty (profile run) or non-KV4 layout: run
        # QK-Norm + M-RoPE only and let downstream attention write its own cache.
        rc = c6.rdna4_w3f_qk_norm_rope(
            qkv.data_ptr(), positions.data_ptr(), cos_sin.data_ptr(),
            q_w.data_ptr(), k_w.data_ptr(), q_out.data_ptr(), k_out.data_ptr(),
            int(qkv.stride(0)), int(pos_stride), 512, 12288,
            M, 24, 4, int(sec1), int(sec2), float(eps), stream,
        )
        if rc != 0:
            raise RuntimeError(f"rdna4_w3f_qk_norm_rope fallback failed rc={rc} M={M}")
        return q_out, k_out

    @qk_norm_rope_kv4_write.register_fake
    def _fake_qk_kv4(qkv, positions, cos_sin, q_w, k_w, eps, sec1, sec2, layer_name):
        M = qkv.shape[0]
        return (
            torch.empty((M, 24 * 256), dtype=qkv.dtype, device=qkv.device),
            torch.empty((M, 4 * 256), dtype=qkv.dtype, device=qkv.device),
        )

    _QK_KV4_OP_REGISTERED = True


# Hook registration point: called when `qwen3_next` model module is imported.
# Replaces `Qwen3NextAttention._project_qkv_gate` for Qwen3.8-27B's 16 full-
# attention layers (24 Q heads + 24 gate heads = 12288, 4 K heads = 1024, 4 V
# heads = 1024 -> qkv dim 14336, head_dim=256, rotary_dim=64) to invoke our
# fused `qk_norm_rope_kv4_write` op and return zero-copy `v` and `gate` views.
def hook_qwen3_next_qk_kv4(qwen_mod, force=False):
    """Fuse QK-Norm + M-RoPE/1D-RoPE + 2x FWHT-128 + KV4t cache write into ONE kernel."""
    if os.environ.get("PAITON_OPT_QK_ROPE_KV4_FUSED", "1") != "1":
        return
    cls = getattr(qwen_mod, "Qwen3NextAttention", None)
    if cls is None:
        return
    if not force and getattr(cls, "_paiton_opt_qk_kv4_fused", False):
        return
    if getattr(cls._project_qkv_gate, "_is_paiton_opt_qk_kv4_wrapper", False):
        return
    c6 = load_c6_lib()
    if not hasattr(c6, "rdna4_qk_norm_rope_kv4_write"):
        return
    _ensure_qk_kv4_custom_op()
    orig_proj = cls._project_qkv_gate

    @wraps(orig_proj)
    def _fused_project_qkv_gate(self, qkv, positions):
        if (
            getattr(self, "attn_output_gate", False)
            and getattr(self, "num_heads", 0) == 24
            and getattr(self, "num_kv_heads", 0) == 4
            and getattr(self, "head_dim", 0) == 256
            and getattr(self, "q_size", 0) == 6144
            and getattr(self, "kv_size", 0) == 1024
            and hasattr(self, "attn")
            and getattr(self.attn, "layer_name", None)
            and qkv.dtype == torch.bfloat16
            and qkv.ndim == 2
            and int(qkv.shape[-1]) == 14336
            and qkv.stride(-1) == 1
            and getattr(self.rotary_emb, "rotary_dim", 0) == 64
            and getattr(self.rotary_emb, "is_neox_style", False)
            and self.rotary_emb.cos_sin_cache.dtype == torch.bfloat16
            and positions.dtype == torch.int64
        ):
            sec = self.rotary_emb.mrope_section if positions.dim() == 2 else (0, 0, 0)
            q, k = torch.ops.paiton_rdna4.qk_norm_rope_kv4_write(
                qkv, positions, self.rotary_emb.cos_sin_cache,
                self.q_norm.weight, self.k_norm.weight,
                float(self.q_norm.variance_epsilon),
                int(sec[1]), int(sec[2]),
                self.attn.layer_name,
            )
            v = qkv[..., 13312:]
            gate = qkv[..., :12288].view(*qkv.shape[:-1], 24, 512)[..., 256:]
            return q, k, v, gate
        return orig_proj(self, qkv, positions)

    _fused_project_qkv_gate._is_paiton_opt_qk_kv4_wrapper = True
    cls._project_qkv_gate = _fused_project_qkv_gate
    cls._paiton_opt_qk_kv4_fused = True
    sys.stderr.write("[paiton_rdna4_opt.prefill_opt] hooked Qwen3NextAttention._project_qkv_gate (fused QK-Norm+RoPE+KV4 write)\n")
    sys.stderr.flush()


# Hook registration point: called when Paiton r8's `paiton_kv4_adapter` is
# imported. Pairs with `qk_norm_rope_kv4_write`: when `_KV4_FUSED_WRITTEN[ln]`
# matches `(key.data_ptr(), rows)`, the KV4 page was already quantized and
# written in-register during `_project_qkv_gate`, so we update Paiton's stats
# and return immediately without launching a duplicate KV4 write kernel.
def hook_kv4_write_skip(kv4_mod):
    """Skip redundant paiton_kv4_cache_write when rdna4_qk_norm_rope_kv4_write already wrote the page."""
    if os.environ.get("PAITON_OPT_QK_ROPE_KV4_FUSED", "1") != "1":
        return
    if getattr(kv4_mod, "_paiton_opt_kv4_write_skip", False):
        return
    orig_write = getattr(kv4_mod, "kv4_write", None)
    if orig_write is None:
        return
    skipped = [0]

    @wraps(orig_write)
    def _skip_kv4_write(impl, layer, key, value, kv_cache, slot_mapping, li):
        ln = getattr(layer, "layer_name", "") or ""
        rows = int(key.shape[0])
        if ln and _KV4_FUSED_WRITTEN.get(ln) == (key.data_ptr(), rows):
            _KV4_FUSED_WRITTEN.pop(ln, None)
            kv4_mod.STATS["writes"] += 1
            kv4_mod.STATS["write_rows"] += rows
            skipped[0] += 1
            if skipped[0] == 1:
                sys.stderr.write(
                    f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE kv4_write skip (fused QK+KV4 wrote layer {li}, rows={rows})\n"
                )
                sys.stderr.flush()
            return
        return orig_write(impl, layer, key, value, kv_cache, slot_mapping, li)

    kv4_mod.kv4_write = _skip_kv4_write
    kv4_mod._paiton_opt_kv4_write_skip = True
    sys.stderr.write("[paiton_rdna4_opt.prefill_opt] hooked paiton_kv4_adapter.kv4_write (skip when fused QK+KV4 ran)\n")
    sys.stderr.flush()


# ============================================================================
# 4. Hook Scheduler._mamba_block_aligned_split -> penultimate-chunk alignment
# ============================================================================

# Hook registration point: called when vLLM's V1 `Scheduler` module is imported.
#
# Why stock vLLM wastes an entire 10 GB weight sweep on long prompts:
#   With `--max-num-batched-tokens 4096` and `mamba_align_block_size=1600`, a
#   long prompt (e.g. 8K/16K/32K tokens) often reaches its penultimate chunk at
#   an offset `end` where the remaining tail `[end, prefill_end]` straddles a
#   Mamba checkpoint position in a way that fails `is_mamba_prefill_checkpoint_valid`.
#   Stock `_mamba_block_aligned_split` only trims the final chunk, forcing that
#   tail to split into TWO chunks (paying another 10 GB sweep across all 64 W3
#   layers). By snapping the PENULTIMATE chunk slightly earlier to a `hash_block_size`
#   boundary `snap < end` that keeps `prefill_end - snap <= next_budget` AND
#   satisfies `is_mamba_prefill_checkpoint_valid`, the remaining tail finishes
#   cleanly in 1 single chunk using internal GDN checkpointing!
def hook_scheduler_chunk_align(sched_mod):
    """Snap a penultimate prefill chunk down to a hash_block_size-aligned boundary so the
    final chunk satisfies is_mamba_prefill_checkpoint_valid and finishes in 1 chunk instead of 2!
    Eliminates an entire 10 GB weight sweep on 8K/16K/32K+ prompts while keeping
    --max-num-batched-tokens 4096 (preserving 454K KV4 cache & paiton_kv4 q_len<=4096).
    """
    cls = getattr(sched_mod, "Scheduler", None)
    if cls is None or getattr(cls, "_paiton_opt_chunk_align", False):
        return
    orig_split = getattr(cls, "_mamba_block_aligned_split", None)
    is_valid_fn = getattr(sched_mod, "is_mamba_prefill_checkpoint_valid", None)
    get_ckpt_fn = getattr(sched_mod, "get_mamba_prefill_checkpoint_position", None)
    if orig_split is None or is_valid_fn is None or get_ckpt_fn is None:
        return

    @wraps(orig_split)
    def _aligned_split(
        self,
        request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        # First run stock vLLM's split calculation; only refine when internal
        # prefill checkpoint blocks are enabled and this is NOT already the final chunk.
        ret = orig_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        if not getattr(self, "mamba_has_prefill_checkpoint_blocks", False) or ret <= 0:
            return ret
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        end = start + ret
        if end >= prefill_end:
            return ret

        hbs = self.hash_block_size
        mbs = self.mamba_align_block_size
        if hbs <= 0 or mbs <= 0:
            return ret

        # Compute conservative token budget available for the final chunk on the
        # next step, reserving room for concurrent running decode requests so we
        # never snap back farther than the next step can absorb in one shot.
        max_prefill_tokens = self.max_num_scheduled_tokens
        long_prefill_threshold = self.scheduler_config.long_prefill_token_threshold
        if long_prefill_threshold > 0:
            max_prefill_tokens = min(max_prefill_tokens, long_prefill_threshold)
        n_other = max(0, len(getattr(self, "running", ())) - 1)
        spec_step = getattr(self, "num_spec_tokens", 0) or 7
        reserve = min(128, n_other * (spec_step + 1))
        next_budget = max_prefill_tokens - reserve if max_prefill_tokens > reserve + 64 else max_prefill_tokens

        # Locate the exact checkpoint position required for the final chunk and
        # search up to 4 `hash_block_size`-aligned snap points <= `end` (skipping
        # any snap that would cross `shared_prefix_boundary`) for the largest
        # `snap` that makes `[snap, prefill_end]` a single valid checkpointed chunk.
        ckpt_block_size = hbs if self.mamba_partial_cache_hit else self.block_size
        checkpoint_position = get_ckpt_fn(
            prefill_end,
            ckpt_block_size,
            drop_eagle_block=self.use_eagle_block_drop,
        )
        cand = min(end, checkpoint_position - hbs)
        snap = (cand // hbs) * hbs
        spb = getattr(request, "shared_prefix_boundary", 0) or 0
        ckpt_col = ((prefill_end + mbs - 1) // mbs) - 2

        for _ in range(4):
            if snap <= start or (prefill_end - snap) > next_budget:
                break
            if snap < end and not (snap < spb < prefill_end):
                if is_valid_fn(
                    query_start=snap,
                    query_end=prefill_end,
                    checkpoint_position=checkpoint_position,
                    hash_block_size=hbs,
                    mamba_block_size=mbs,
                    checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
                ):
                    _STATS["chunk_align_snaps"] += 1
                    if _STATS["chunk_align_snaps"] == 1:
                        sys.stderr.write(
                            f"[paiton_rdna4_opt.prefill_opt] FIRST LIVE prefill_chunk_align "
                            f"start={start} end={end}->snap={snap} prefill_end={prefill_end} "
                            f"ckpt={checkpoint_position} hbs={hbs} mbs={mbs}\n"
                        )
                        sys.stderr.flush()
                    return snap - start
                # If `snap` landed in the same Mamba block column as the
                # checkpoint, jump directly back to the previous Mamba boundary.
                if ((snap - 1) // mbs) >= ckpt_col and ckpt_col > 0:
                    snap = ((ckpt_col * mbs) // hbs) * hbs
                    continue
            snap -= hbs
        return ret

    cls._mamba_block_aligned_split = _aligned_split
    cls._paiton_opt_chunk_align = True
    sys.stderr.write("[paiton_rdna4_opt.prefill_opt] armed Scheduler penultimate-chunk alignment hook\n")
    sys.stderr.flush()
