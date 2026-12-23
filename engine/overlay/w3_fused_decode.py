"""Custom RDNA4 W3Rot-SB / W3-INT3 decode kernels hooking paiton_w3_decode_adapter.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Intercepts target-model 3-bit input projections across all 64 layers during
decode (M=1..64) inside torch.ops.paiton_w3::{linear, gate_up_silu_quant},
reading Paiton's existing w3_wk / w3_sk (and W3Rot-SB hr) weight buffers
in-place with zero extra VRAM. Unfused, the 48 GDN input projections launch W3
[16384, 5120] and BF16 side [96, 5120] separately (reading [M, 5120] twice),
all 64 MLP blocks write [M, 34816] BF16 gate_up outputs to HBM before a
separate SiLU+quant pass, and narrow attn_qkv projections under-use CUs at small M.

Dispatched kernels (with branchless sbfe+bfi W3Rot-SB unpack under 128 VGPRs):
  1. c3_w3_narrow_n_decode.so: direct-L1 narrow-N decode for attn_qkv (M<=16)
     and unfused fallback paths.
  2. c3_w3_gdn_in_fused_side.so: fuses W3 gdn_in [16384, 5120] with BF16 side
     [96, 5120] in one launch (7 KB LDS reduction; inline-side 128-block grid
     at M=49..64).
  3. c3_w3_gate_up_silu_quant.so (M<=16) and c3_w3sb_a4_decode.so (M=17..48) and
     Paiton W3A4 fused gate_up_silu (M=49..64): fuses mlp_gate_up + SiLU*mul +
     per-g128 FP8 quant (or row-wise FP8 at M=49..64) in registers, feeding
     c5_w3_rms_mega directly with zero BF16 scratch traffic. At M=17..48 on
     W3Rot-SB, c3_w3sb_a4_decode.so also fuses gdn_in + BF16 side in one launch.
"""
import ctypes as C
from functools import wraps
import os
import re
import sys


# Lazy singleton handles for the four custom W3/W3Rot-SB decode shared libraries.
_NARROW_LIB = None
_FUSED_LIB = None
_GDN_FUSED_SIDE_LIB = None
_W3SB_A4_LIB = None
# Per-device reusable scratch buffers (allocated once and reused across HIP graphs).
_LOCKFREE_SCRATCH = {}
_SPLITK_SCRATCH = {}
_MLP_G128_BUFFERS = {}

# Cross-module handshake state between gate_up_silu_g128 (producer here) and
# w3_rms_mega.py (consumer running mlp_down + next_input_layernorm).
# w3_rms_mega populates mega_down_layers at model install time; each g128 launch
# writes per-group-128 FP8 into static buffers and arms (armed_q_ptr, armed_sc_ptr)
# so w3_rms_mega verifies pointer identity before reading qs_buf directly.
MLP_G128_STATE = {
    "mega_down_layers": set(),
    "armed_q_ptr": 0,
    "armed_sc_ptr": 0,
    "logged": False,
}
# Regex to extract the transformer block index from Paiton's layer prefix string.
_LAYER_RX = re.compile(r"\.layers\.(\d+)\.")


def get_mlp_g128_buffers(device):
    # Static per-device buffers for per-group-128 FP8 handoff between fused MLP
    # gate_up+SiLU+quant and the downstream w3_rms_mega mlp_down kernel.
    # Pre-allocated outside HIP graph capture (by w3_rms_mega) for graph safety.
    buf = _MLP_G128_BUFFERS.get(device)
    if buf is None:
        import torch
        # q_buf: [max_M=64, H=17408] FP8 post-SiLU activations.
        q_buf = torch.empty((64, 17408), dtype=torch.float8_e4m3fn, device=device)
        # qs_buf: [H/128=136, max_M=64] FP32 per-g128 dequant scales (group-major).
        qs_buf = torch.empty((136, 64), dtype=torch.float32, device=device)
        # xs_ones & dummy_sc: unit row scales satisfying the (q, sc) tuple ABI.
        xs_ones = torch.ones((64,), dtype=torch.float32, device=device)
        dummy_sc = torch.ones((64,), dtype=torch.float32, device=device)
        buf = (q_buf, qs_buf, xs_ones, dummy_sc)
        _MLP_G128_BUFFERS[device] = buf
    return buf


def _find_so(filename):
    # Probe repo-local engine/bin first, then standard container /opt/engine/bin.
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), "bin", filename),
        os.path.join("/opt/engine/bin", filename),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _load_narrow_lib():
    global _NARROW_LIB
    if _NARROW_LIB is not None:
        return _NARROW_LIB
    so = _find_so("c3_w3_narrow_n_decode.so")
    if not so:
        return None
    lib = C.CDLL(so)
    V, L, I = C.c_void_p, C.c_int64, C.c_int
    # Standard W3-INT3 narrow-N GEMV:
    #   (wk, sk, x_fp8, x_scale, out_bf16, ldc, M, N, K, waves, mode, stream)
    lib.rdna4_w3_narrow_decode.argtypes = [V, V, V, V, V, L, I, I, I, I, I, V]
    lib.rdna4_w3_narrow_decode.restype = I
    # Split-K variant adds a FP32 partial-sum scratch buffer before out_bf16:
    #   (wk, sk, x_fp8, x_scale, part_fp32, out_bf16, ldc, M, N, K, waves, split_k, stream)
    if hasattr(lib, "rdna4_w3_narrow_decode_splitk"):
        lib.rdna4_w3_narrow_decode_splitk.argtypes = [V, V, V, V, V, V, L, I, I, I, I, I, V]
        lib.rdna4_w3_narrow_decode_splitk.restype = I
    # W3Rot-SB (scale-block) variant adds the `hr` high-range scale table after sk:
    #   (wk, sk, hr, x_fp8, x_scale, out_bf16, ldc, M, N, K, waves, mode, stream)
    if hasattr(lib, "rdna4_w3sb_narrow_decode"):
        lib.rdna4_w3sb_narrow_decode.argtypes = [V, V, V, V, V, V, L, I, I, I, I, I, V]
        lib.rdna4_w3sb_narrow_decode.restype = I
    _NARROW_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.w3_custom] loaded {so}\n")
    sys.stderr.flush()
    return lib


def _load_fused_lib():
    global _FUSED_LIB
    if _FUSED_LIB is not None:
        return _FUSED_LIB
    so = _find_so("c3_w3_gate_up_silu_quant.so")
    if not so:
        return None
    lib = C.CDLL(so)
    V, I = C.c_void_p, C.c_int
    # Two-stage lock-free (zero device atomics) gate_up + SiLU + rowwise FP8 quant:
    #   (wk, sk, x_fp8, x_scale, act_bf16_scratch, amax_part_fp32, q_fp8, sc_fp32,
    #    M, H, K, waves, mode, stream)
    if hasattr(lib, "rdna4_w3_gate_up_silu_quant_lockfree"):
        lib.rdna4_w3_gate_up_silu_quant_lockfree.argtypes = [V, V, V, V, V, V, V, V, I, I, I, I, I, V]
        lib.rdna4_w3_gate_up_silu_quant_lockfree.restype = I
    # Single-launch per-g128 FP8 quant (zero BF16 scratch, feeds w3_rms_mega_g128):
    #   (wk, sk, x_fp8, x_scale, q_fp8, qs_g128_fp32, M, H, K, mode, stream)
    if hasattr(lib, "rdna4_w3_gate_up_silu_g128"):
        lib.rdna4_w3_gate_up_silu_g128.argtypes = [V, V, V, V, V, V, I, I, I, I, V]
        lib.rdna4_w3_gate_up_silu_g128.restype = I
    # W3Rot-SB per-g128 variant with `hr` scale-block table:
    #   (wk, sk, hr, x_fp8, x_scale, q_fp8, qs_g128_fp32, M, H, K, mode, stream)
    if hasattr(lib, "rdna4_w3sb_gate_up_silu_g128"):
        lib.rdna4_w3sb_gate_up_silu_g128.argtypes = [V, V, V, V, V, V, V, I, I, I, I, V]
        lib.rdna4_w3sb_gate_up_silu_g128.restype = I
    _FUSED_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.w3_custom] loaded {so}\n")
    sys.stderr.flush()
    return lib


def _load_gdn_fused_side_lib():
    global _GDN_FUSED_SIDE_LIB
    if _GDN_FUSED_SIDE_LIB is not None:
        return _GDN_FUSED_SIDE_LIB
    so = _find_so("c3_w3_gdn_in_fused_side.so")
    if not so:
        return None
    lib = C.CDLL(so)
    V, L, I = C.c_void_p, C.c_int64, C.c_int
    # Fuses W3 gdn_in [16384, 5120] + BF16 side [96, 5120] into one [M, 16480] output:
    #   (wk, sk, side_bf16, x_fp8, x_scale, out_bf16, ldc, M, N, Ns, K, waves, mode, stream)
    lib.rdna4_w3_gdn_in_fused_side.argtypes = [V, V, V, V, V, V, L, I, I, I, I, I, I, V]
    lib.rdna4_w3_gdn_in_fused_side.restype = I
    # W3Rot-SB fused gdn_in + side variant with `hr`:
    #   (wk, sk, hr, side_bf16, x_fp8, x_scale, out_bf16, ldc, M, N, Ns, K, waves, mode, stream)
    if hasattr(lib, "rdna4_w3sb_gdn_in_fused_side"):
        lib.rdna4_w3sb_gdn_in_fused_side.argtypes = [V, V, V, V, V, V, V, L, I, I, I, I, I, I, V]
        lib.rdna4_w3sb_gdn_in_fused_side.restype = I
    _GDN_FUSED_SIDE_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.w3_custom] loaded {so}\n")
    sys.stderr.flush()
    return lib


def _load_w3sb_a4_lib():
    global _W3SB_A4_LIB
    if _W3SB_A4_LIB is not None:
        return _W3SB_A4_LIB
    so = _find_so("c3_w3sb_a4_decode.so")
    if not so:
        return None
    lib = C.CDLL(so)
    V, L, I = C.c_void_p, C.c_int64, C.c_int
    # W3Rot-SB INT4-activation (A4) fused MLP gate_up + SiLU + per-g128 FP8 quant (M=17..48):
    #   (wk, sk, hr, x_i4, x_scale, q_fp8, qs_g128_fp32, M, H, K, stream)
    lib.rdna4_w3sb_a4_gate_up_silu_g128.argtypes = [V, V, V, V, V, V, V, I, I, I, V]
    lib.rdna4_w3sb_a4_gate_up_silu_g128.restype = I
    # W3Rot-SB INT4-activation (A4) fused GDN in_proj + BF16 side [96, 5120] (M=1..48):
    #   (wk, sk, hr, side_bf16, x_i4, x_scale, out_bf16, ldc, M, N, Ns, K, stream)
    lib.rdna4_w3sb_a4_gdn_in_fused_side.argtypes = [V, V, V, V, V, V, V, L, I, I, I, I, V]
    lib.rdna4_w3sb_a4_gdn_in_fused_side.restype = I
    _W3SB_A4_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.w3_custom] loaded {so}\n")
    sys.stderr.flush()
    return lib


def _get_splitk_scratch(torch, device, max_n=5120):
    # Persistent FP32 partial-sum buffer for Split-K=2 narrow-N decode (max M=64).
    key = (device, max_n)
    buf = _SPLITK_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((2, 64, max_n), dtype=torch.float32, device=device)
        _SPLITK_SCRATCH[key] = buf
    return buf


def _layer_idx_of(rec):
    # Parse and cache the integer layer index from Paiton's layer metadata dict `rec`.
    # Sentinel -2 means "not parsed yet"; -1 means "no .layers.<idx>. prefix found".
    idx = rec.get("_opt_layer_idx", -2)
    if idx != -2:
        return idx
    m = _LAYER_RX.search(rec.get("prefix", ""))
    idx = int(m.group(1)) if m else -1
    rec["_opt_layer_idx"] = idx
    return idx


def _get_lockfree_scratch(torch, device, h):
    # Scratch buffers for the 2-stage atomic-free gate_up + SiLU + rowwise FP8 quant:
    # stage 1 writes BF16 SiLU(gate)*up into `act` and per-16-col amax partials into
    # `amax_part`; stage 2 reduces `amax_part` and quantizes `act` without global atomics.
    key = (device, h)
    buf = _LOCKFREE_SCRATCH.get(key)
    if buf is None:
        act = torch.empty((64, h), dtype=torch.bfloat16, device=device)
        amax_part = torch.empty((64, h >> 4), dtype=torch.float32, device=device)
        buf = (act, amax_part)
        _LOCKFREE_SCRATCH[key] = buf
    return buf


def hook_w3_custom(module):
    # Idempotency guard on paiton_w3_decode_adapter.
    if getattr(module, "_paiton_opt_w3_custom", False):
        return

    # Read fine-grained feature flags so each kernel family can be toggled independently.
    use_narrow = os.environ.get("PAITON_OPT_W3_NARROW", "0") == "1"
    use_all_sites = os.environ.get("PAITON_OPT_W3_ALL_SITES", "1") == "1" and use_narrow
    use_gdn_fused_side = os.environ.get("PAITON_OPT_W3_GDN_FUSED_SIDE", "1") == "1" and use_narrow
    fused_env = os.environ.get("PAITON_OPT_W3_FUSED_SILU", "0").strip().lower()
    use_fused = fused_env in ("1", "true", "all", "hybrid")
    use_lockfree_env = os.environ.get("PAITON_OPT_W3_FUSED_LOCKFREE", "0") == "1"
    use_mlp_g128_env = os.environ.get("PAITON_OPT_W3_MLP_G128", "1") == "1"
    use_a4_decode_silu = os.environ.get("PAITON_OPT_W3_A4_DECODE_SILU", "0") == "1"
    a4_decode_silu_min_m = int(os.environ.get("PAITON_OPT_W3_A4_DECODE_SILU_MIN_M", "33") or "33")
    use_w3sb_a4_decode = os.environ.get("PAITON_OPT_W3SB_A4_DECODE", "1") == "1"

    # Load all enabled HIP libraries up front (outside any HIP graph capture).
    narrow_lib = _load_narrow_lib() if use_narrow else None
    has_splitk = narrow_lib is not None and hasattr(narrow_lib, "rdna4_w3_narrow_decode_splitk")
    gdn_fused_side_lib = _load_gdn_fused_side_lib() if use_gdn_fused_side else None
    fused_lib = _load_fused_lib() if use_fused else None
    w3sb_a4_lib = _load_w3sb_a4_lib() if use_w3sb_a4_decode else None
    has_lockfree = (
        use_lockfree_env
        and fused_lib is not None
        and hasattr(fused_lib, "rdna4_w3_gate_up_silu_quant_lockfree")
    )
    has_mlp_g128 = (
        use_mlp_g128_env
        and fused_lib is not None
        and hasattr(fused_lib, "rdna4_w3_gate_up_silu_g128")
    )
    if narrow_lib is None and fused_lib is None and gdn_fused_side_lib is None and w3sb_a4_lib is None:
        return

    # -------------------------------------------------------------------------
    # Hook 1: paiton_w3_decode_adapter.linear_impl
    # Handles W3Rot-SB A4 fused gdn_in+side, narrow-N FP8-GEMV fallback sites,
    # and FP8-GEMV fused gdn_in+side without extra weight memory.
    # -------------------------------------------------------------------------
    if (narrow_lib is not None or gdn_fused_side_lib is not None or w3sb_a4_lib is not None) and hasattr(module, "linear_impl"):
        orig_linear = module.linear_impl
        a4_gdn_logged = [False]

        @wraps(orig_linear)
        def _patched_linear_impl(x_fp8, x_scale, wk, sk, side, n, k):
            M = int(x_fp8.shape[0])

            # Dispatch 1A: W3Rot-SB INT4-activation ("a4") fused GDN in_proj [16384, 5120]
            # + BF16 side [96, 5120] for M=1..48. Stock Paiton runs these as two separate
            # kernels, reading the rotated activation [M, 5120] twice from HBM.
            if (
                w3sb_a4_lib is not None
                and 1 <= M <= 48
                and k == 5120
                and side is not None
                and n == 16384
                and int(side.shape[0]) == 96
            ):
                rec = module.LAYERS.get(wk.data_ptr())
                if rec is not None and rec.get("hr") is not None:
                    path = module.launch_config(
                        rec["site"], M, module.POLICY.prefill,
                        a4=rec["rotated"], a4_min_rows=module.POLICY.site_min_rows(rec["site"]),
                    )[0]
                    if path == "a4":
                        # Verify Paiton's strict W3 contract (dtype, contiguity, alignment)
                        # so we fail closed identically to upstream if anything is malformed.
                        reasons = module.POLICY.reasons(
                            module.call_facts(rec, x_fp8, x_scale, wk, sk, side, n, k)
                        )
                        if reasons:
                            module.fail(f"{rec['prefix']}: w3sb_a4 gdn_in outside W3 contract: {reasons} (M={M})")
                        torch = module.TORCH
                        ns = 96
                        ldc = n + ns
                        out = torch.empty((M, ldc), dtype=torch.bfloat16, device=x_fp8.device)
                        stream = torch.cuda.current_stream(x_fp8.device).cuda_stream
                        rc = w3sb_a4_lib.rdna4_w3sb_a4_gdn_in_fused_side(
                            wk.data_ptr(), sk.data_ptr(), rec["hr"].data_ptr(), side.data_ptr(),
                            x_fp8.data_ptr(), x_scale.data_ptr(), out.data_ptr(),
                            ldc, M, n, ns, k, stream,
                        )
                        module.check(rc, f"{rec['prefix']}: rdna4_w3sb_a4_gdn_in_fused_side M={M}")
                        # Keep Paiton's per-site and per-path telemetry in sync.
                        site = rec["site"]
                        module.STATS["calls"][site] = module.STATS["calls"].get(site, 0) + 1
                        module.STATS["rows"][site] = module.STATS["rows"].get(site, 0) + M
                        module.STATS["paths"]["a4"] = module.STATS["paths"].get("a4", 0) + 1
                        module.STATS["paths"]["a4_side"] = module.STATS["paths"].get("a4_side", 0) + 1
                        if not a4_gdn_logged[0]:
                            a4_gdn_logged[0] = True
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.w3_custom] FIRST LIVE rdna4_w3sb_a4_gdn_in_fused_side M={M}\n"
                            )
                            sys.stderr.flush()
                        return out

            # Dispatch 1B: Narrow-N FP8-GEMV decode kernels (no side projection, M=1..64).
            # Covers attn_qkv (14336x5120) and unfused fallback paths for mlp_gate_up,
            # mlp_down, attn_o, and gdn_out when megakernel/fused-SiLU does not intercept.
            if side is None and narrow_lib is not None and 1 <= M <= 64:
                rec = module.LAYERS.get(wk.data_ptr())
                if rec is not None:
                    # cfg = (waves, mode, split_k); mode=0 direct-L1, mode=1 LDS-staged.
                    cfg = None
                    if n == 34816 and k == 5120:
                        # Unfused mlp_gate_up fallback.
                        if 49 <= M <= 64:
                            cfg = (8, 1, 1)
                        elif 17 <= M <= 32:
                            cfg = (4, 1, 1)
                    elif use_all_sites and n == 5120 and k == 17408:
                        # Unfused mlp_down fallback (Split-K=2 at M=49..64 saturates CUs).
                        if 1 <= M <= 16:
                            cfg = (2, 0, 1)
                        elif 17 <= M <= 32:
                            cfg = (8, 1, 1)
                        elif 33 <= M <= 48:
                            cfg = (4, 1, 1)
                        elif 49 <= M <= 64 and has_splitk:
                            cfg = (4, 1, 2)
                    elif use_all_sites and n == 5120 and k == 6144:
                        # Unfused attn_o / gdn_out fallback.
                        if 33 <= M <= 64:
                            cfg = (4, 1, 1)
                    elif use_all_sites and n == 14336 and k == 5120:
                        # attn_qkv (16 full-attention layers): 1-wave direct-L1 at M<=16
                        # maximizes workgroup count across N=14336 on RDNA4.
                        if 1 <= M <= 16:
                            cfg = (1, 0, 1)
                        elif 33 <= M <= 64:
                            cfg = (4, 1, 1)

                    if cfg is not None:
                        path = module.launch_config(
                            rec["site"], M, module.POLICY.prefill,
                            a4=rec["rotated"], a4_min_rows=module.POLICY.site_min_rows(rec["site"]),
                        )[0]
                        if path == "gemv":
                            reasons = module.POLICY.reasons(
                                module.call_facts(rec, x_fp8, x_scale, wk, sk, None, n, k)
                            )
                            if reasons:
                                module.fail(f"{rec['prefix']}: call outside W3 contract: {reasons} (M={M})")
                            torch = module.TORCH
                            hr = rec.get("hr")
                            wv, md, sk_n = cfg
                            # W3Rot-SB layers carry a non-None `hr` scale-block table; our
                            # custom W3SB narrow kernel targets the M<=16 direct-L1 regime
                            # (e.g. attn_qkv at C1/C2) and delegates larger M to upstream.
                            if hr is not None:
                                if md == 0 and sk_n == 1 and M <= 16 and hasattr(narrow_lib, "rdna4_w3sb_narrow_decode"):
                                    out = torch.empty((M, n), dtype=torch.bfloat16, device=x_fp8.device)
                                    stream = torch.cuda.current_stream(x_fp8.device).cuda_stream
                                    rc = narrow_lib.rdna4_w3sb_narrow_decode(
                                        wk.data_ptr(), sk.data_ptr(), hr.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                        out.data_ptr(), n, M, n, k, wv, md, stream,
                                    )
                                    module.check(rc, f"{rec['prefix']}: rdna4_w3sb_narrow_decode M={M}")
                                    site = rec["site"]
                                    module.STATS["calls"][site] = module.STATS["calls"].get(site, 0) + 1
                                    module.STATS["rows"][site] = module.STATS["rows"].get(site, 0) + M
                                    module.STATS["paths"]["gemv"] = module.STATS["paths"].get("gemv", 0) + 1
                                    return out
                                return orig_linear(x_fp8, x_scale, wk, sk, side, n, k)
                            # Plain W3-INT3 narrow-N decode (single-split or Split-K=2).
                            out = torch.empty((M, n), dtype=torch.bfloat16, device=x_fp8.device)
                            stream = torch.cuda.current_stream(x_fp8.device).cuda_stream
                            if sk_n > 1:
                                part = _get_splitk_scratch(torch, x_fp8.device, n)
                                rc = narrow_lib.rdna4_w3_narrow_decode_splitk(
                                    wk.data_ptr(), sk.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                    part.data_ptr(), out.data_ptr(), n, M, n, k, wv, sk_n, stream,
                                )
                            else:
                                rc = narrow_lib.rdna4_w3_narrow_decode(
                                    wk.data_ptr(), sk.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                    out.data_ptr(), n, M, n, k, wv, md, stream,
                                )
                            module.check(rc, f"{rec['prefix']}: rdna4_w3_narrow_decode M={M} sk={sk_n}")
                            site = rec["site"]
                            module.STATS["calls"][site] = module.STATS["calls"].get(site, 0) + 1
                            module.STATS["rows"][site] = module.STATS["rows"].get(site, 0) + M
                            module.STATS["paths"]["gemv"] = module.STATS["paths"].get("gemv", 0) + 1
                            return out

            # Dispatch 1C: FP8-GEMV fused GDN in_proj [16384, 5120] + BF16 side [96, 5120]
            # across all M=1..64 when launch_config selects path=="gemv".
            elif side is not None and gdn_fused_side_lib is not None and 1 <= M <= 64 and n == 16384 and int(side.shape[0]) == 96 and k == 5120:
                rec = module.LAYERS.get(wk.data_ptr())
                if rec is not None:
                    path = module.launch_config(
                        rec["site"], M, module.POLICY.prefill,
                        a4=rec["rotated"], a4_min_rows=module.POLICY.site_min_rows(rec["site"]),
                    )[0]
                    if path == "gemv":
                        reasons = module.POLICY.reasons(
                            module.call_facts(rec, x_fp8, x_scale, wk, sk, side, n, k)
                        )
                        if reasons:
                            module.fail(f"{rec['prefix']}: call outside W3 contract: {reasons} (M={M})")
                        torch = module.TORCH
                        ns = 96
                        ldc = n + ns
                        out = torch.empty((M, ldc), dtype=torch.bfloat16, device=x_fp8.device)
                        stream = torch.cuda.current_stream(x_fp8.device).cuda_stream
                        # Cold-DRAM optimal configs (100% parity):
                        # M<=16: w8D (4-VGPR pair unpack); M=17..32: w4L; M=33..48: w4D; M=49..64: w8 mode=2 (0-tail 128 blk)
                        if M <= 16:
                            wv, md = 8, 0
                        elif M <= 32:
                            wv, md = 4, 1
                        elif M <= 48:
                            wv, md = 4, 0
                        else:
                            wv, md = 8, 2
                        hr = rec.get("hr")
                        if hr is not None:
                            module.check(
                                gdn_fused_side_lib.rdna4_w3sb_gdn_in_fused_side(
                                    wk.data_ptr(), sk.data_ptr(), hr.data_ptr(), side.data_ptr(),
                                    x_fp8.data_ptr(), x_scale.data_ptr(), out.data_ptr(),
                                    ldc, M, n, ns, k, wv, md, stream,
                                ),
                                f"{rec['prefix']}: rdna4_w3sb_gdn_in_fused_side M={M}",
                            )
                        else:
                            module.check(
                                gdn_fused_side_lib.rdna4_w3_gdn_in_fused_side(
                                    wk.data_ptr(), sk.data_ptr(), side.data_ptr(),
                                    x_fp8.data_ptr(), x_scale.data_ptr(), out.data_ptr(),
                                    ldc, M, n, ns, k, wv, md, stream,
                                ),
                                f"{rec['prefix']}: rdna4_w3_gdn_in_fused_side M={M}",
                            )
                        site = rec["site"]
                        module.STATS["calls"][site] = module.STATS["calls"].get(site, 0) + 1
                        module.STATS["rows"][site] = module.STATS["rows"].get(site, 0) + M
                        module.STATS["paths"]["gemv"] = module.STATS["paths"].get("gemv", 0) + 1
                        module.STATS["paths"]["side"] = module.STATS["paths"].get("side", 0) + 1
                        return out
            # Any prefill (M>64) or unmatched shape falls through to stock Paiton.
            return orig_linear(x_fp8, x_scale, wk, sk, side, n, k)

        module.linear_impl = _patched_linear_impl

    # -------------------------------------------------------------------------
    # Hook 2: paiton_w3_decode_adapter.gate_up_silu_impl
    # Fuses MLP gate_up [34816, 5120] + SiLU(gate)*up + FP8 quant across all 64
    # layers during decode (M=1..64), eliminating the [M, 34816] BF16 round-trip.
    # -------------------------------------------------------------------------
    if (fused_lib is not None or use_a4_decode_silu) and hasattr(module, "gate_up_silu_impl"):
        orig_gate_up = module.gate_up_silu_impl
        lf_logged = [False]
        w3sb_a4_silu_logged = [False]
        a4_silu_logged = [False]

        @wraps(orig_gate_up)
        def _patched_gate_up_silu_impl(x_fp8, x_scale, wk, sk, n, k):
            M = int(x_fp8.shape[0])
            # Qwen3.8-27B MLP gate|up dimensions: N=2*H=34816, K=5120.
            if 1 <= M <= 64 and n == 34816 and k == 5120:
                rec = module.LAYERS.get(wk.data_ptr())
                if rec is not None:
                    path = module.launch_config(
                        rec["site"], M, module.POLICY.prefill,
                        a4=rec["rotated"], a4_min_rows=module.POLICY.site_min_rows(rec["site"]),
                    )[0]

                    # Dispatch 2A: W3A4 ("a4") fused gate_up + SiLU + FP8 quant at decode M.
                    # Enabled for M >= a4_decode_silu_min_m (default 33, or lowered to 17 on W3Rot-SB).
                    if path == "a4" and use_a4_decode_silu and a4_decode_silu_min_m <= M <= 64:
                        reasons = module.POLICY.reasons(
                            module.call_facts(rec, x_fp8, x_scale, wk, sk, None, n, k)
                        )
                        if reasons or (n % 64):
                            module.fail(f"{rec['prefix']}: a4+silu decode outside W3 contract: {reasons} (M={M})")
                        torch = module.TORCH
                        h = n >> 1
                        stream = torch.cuda.current_stream(x_fp8.device).cuda_stream
                        hr = rec.get("hr")

                        # Sub-path 2A-1 (M<=48, W3Rot-SB, layer fused in w3_rms_mega):
                        # Single-launch A4 gate_up + SiLU + per-g128 FP8 quant writing into
                        # static g128 buffers and arming the handshake for w3_rms_mega.
                        if (
                            M <= 48
                            and hr is not None
                            and w3sb_a4_lib is not None
                            and has_mlp_g128
                            and _layer_idx_of(rec) in MLP_G128_STATE["mega_down_layers"]
                        ):
                            q_buf, qs_buf, _, dummy_sc = get_mlp_g128_buffers(x_fp8.device)
                            q = q_buf[:M]
                            sc = dummy_sc[:M]
                            rc = w3sb_a4_lib.rdna4_w3sb_a4_gate_up_silu_g128(
                                wk.data_ptr(), sk.data_ptr(), hr.data_ptr(),
                                x_fp8.data_ptr(), x_scale.data_ptr(),
                                q.data_ptr(), qs_buf.data_ptr(),
                                M, h, k, stream,
                            )
                            module.check(rc, f"{rec['prefix']}: rdna4_w3sb_a4_gate_up_silu_g128 M={M}")
                            # Arm exact pointer tokens so w3_rms_mega confirms this call's output.
                            MLP_G128_STATE["armed_q_ptr"] = q.data_ptr()
                            MLP_G128_STATE["armed_sc_ptr"] = sc.data_ptr()
                            st = module.STATS["silu"]
                            st["fused"] += 1
                            st["rows"] += M
                            if not w3sb_a4_silu_logged[0]:
                                w3sb_a4_silu_logged[0] = True
                                sys.stderr.write(
                                    f"[paiton_rdna4_opt.w3_custom] FIRST LIVE rdna4_w3sb_a4_gate_up_silu_g128 M={M}\n"
                                )
                                sys.stderr.flush()
                            return (q, sc)

                        # Sub-path 2A-2 (M=49..64 or non-mega / non-SB layers):
                        # Reuse Paiton's W3A4 fused prefill SiLU+quant kernel for rowwise FP8
                        # output. Stock Paiton only uses this kernel for prefill; routing
                        # high-concurrency decode here avoids unfused BF16 gate_up writes.
                        if module.SILU["amax"] is None or module.SILU["amax"].device != x_fp8.device:
                            module.SILU["amax"] = torch.zeros((65536,), dtype=torch.int32, device=x_fp8.device)
                        p = torch.empty((M, h), dtype=torch.bfloat16, device=x_fp8.device)
                        q = torch.empty((M, h), dtype=torch.float8_e4m3fn, device=x_fp8.device)
                        sc = torch.empty((M,), dtype=torch.float32, device=x_fp8.device)
                        if hr is not None:
                            module.check(
                                module.LIB.paiton_w3sb_a4_prefill_silu_quant(
                                    wk.data_ptr(), sk.data_ptr(), hr.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                    p.data_ptr(), h, module.SILU["amax"].data_ptr(), q.data_ptr(), sc.data_ptr(),
                                    M, n, k, stream,
                                ),
                                f"{rec['prefix']}: w3sb a4+silu decode M={M}",
                            )
                        else:
                            module.check(
                                module.LIB.paiton_w3_a4_prefill_silu_quant(
                                    wk.data_ptr(), sk.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                    p.data_ptr(), h, module.SILU["amax"].data_ptr(), q.data_ptr(), sc.data_ptr(),
                                    M, n, k, module.POLICY.a4_group, stream,
                                ),
                                f"{rec['prefix']}: a4+silu decode M={M}",
                            )
                        st = module.STATS["silu"]
                        st["fused"] += 1
                        st["rows"] += M
                        if not a4_silu_logged[0]:
                            a4_silu_logged[0] = True
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.w3_custom] FIRST LIVE W3A4 fused gate_up_silu decode M={M} sb={hr is not None}\n"
                            )
                            sys.stderr.flush()
                        return (q, sc)

                    # Dispatch 2B: FP8-GEMV fused gate_up + SiLU + quant (only when path == "gemv").
                    hr = rec.get("hr")
                    cfg = None
                    use_g128_now = False
                    if fused_lib is not None and path == "gemv":
                        if M <= 16:
                            # Prefer single-launch per-g128 FP8 when downstream mlp_down
                            # runs in w3_rms_mega (which natively consumes per-g128 scales).
                            if has_mlp_g128 and _layer_idx_of(rec) in MLP_G128_STATE["mega_down_layers"] and module.rot_mode(M) in (0, 128, 129):
                                cfg = (16, 0)
                                use_g128_now = True
                            elif has_lockfree and hr is None:
                                cfg = (8, 0)
                        elif 17 <= M <= 32:
                            if has_mlp_g128 and _layer_idx_of(rec) in MLP_G128_STATE["mega_down_layers"] and module.rot_mode(M) in (0, 128, 129):
                                # W3SB uses alternating-pipeline 8-wave in-wave LDS-X (mode=3, V=118, 0 spills)
                                cfg = (8, 3) if hr is not None else (16, 0)
                                use_g128_now = True
                            elif has_lockfree and hr is None:
                                cfg = (4, 0)
                        elif 33 <= M <= 48 and has_lockfree and hr is None:
                            cfg = (4, 0)

                    if cfg is not None:
                        lidx = _layer_idx_of(rec)
                        if lidx >= 0:
                            reasons = module.POLICY.reasons(
                                module.call_facts(rec, x_fp8, x_scale, wk, sk, None, n, k)
                            )
                            if reasons:
                                module.fail(f"{rec['prefix']}: fused gate|up call outside W3 contract: {reasons}")
                            torch = module.TORCH
                            h = n >> 1
                            stream = torch.cuda.current_stream(x_fp8.device).cuda_stream
                            wv, md = cfg
                            if use_g128_now:
                                # Single-launch per-g128 FP8: computes gate and up pairs in
                                # registers, applies SiLU(gate)*up, quantizes every 128-elem
                                # group in-wave, and arms MLP_G128_STATE for w3_rms_mega.
                                q_buf, qs_buf, _, dummy_sc = get_mlp_g128_buffers(x_fp8.device)
                                q = q_buf[:M]
                                sc = dummy_sc[:M]
                                if hr is not None:
                                    rc = fused_lib.rdna4_w3sb_gate_up_silu_g128(
                                        wk.data_ptr(), sk.data_ptr(), hr.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                        q.data_ptr(), qs_buf.data_ptr(),
                                        M, h, k, md, stream,
                                    )
                                    module.check(rc, f"{rec['prefix']}: rdna4_w3sb_gate_up_silu_g128 M={M}")
                                else:
                                    rc = fused_lib.rdna4_w3_gate_up_silu_g128(
                                        wk.data_ptr(), sk.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                        q.data_ptr(), qs_buf.data_ptr(),
                                        M, h, k, md, stream,
                                    )
                                    module.check(rc, f"{rec['prefix']}: rdna4_w3_gate_up_silu_g128 M={M}")
                                MLP_G128_STATE["armed_q_ptr"] = q.data_ptr()
                                MLP_G128_STATE["armed_sc_ptr"] = sc.data_ptr()
                                if not MLP_G128_STATE["logged"]:
                                    MLP_G128_STATE["logged"] = True
                                    sys.stderr.write(
                                        f"[paiton_rdna4_opt.w3_custom] FIRST LIVE single-launch g128 gate_up_silu M={M} mode={md} sb={hr is not None}\n"
                                    )
                                    sys.stderr.flush()
                            else:
                                # Two-stage atomic-free rowwise FP8 quant fallback for
                                # layers whose mlp_down is not consuming per-g128 scales.
                                q = torch.empty((M, h), dtype=torch.float8_e4m3fn, device=x_fp8.device)
                                sc = torch.empty((M,), dtype=torch.float32, device=x_fp8.device)
                                act_s, amax_p = _get_lockfree_scratch(torch, x_fp8.device, h)
                                rc = fused_lib.rdna4_w3_gate_up_silu_quant_lockfree(
                                    wk.data_ptr(), sk.data_ptr(), x_fp8.data_ptr(), x_scale.data_ptr(),
                                    act_s.data_ptr(), amax_p.data_ptr(), q.data_ptr(), sc.data_ptr(),
                                    M, h, k, wv, md, stream,
                                )
                                module.check(rc, f"{rec['prefix']}: rdna4_w3_gate_up_silu_quant_lockfree M={M}")
                                if not lf_logged[0]:
                                    lf_logged[0] = True
                                    sys.stderr.write(
                                        f"[paiton_rdna4_opt.w3_custom] FIRST LIVE lockfree gate_up_silu M={M} w={wv} mode={md}\n"
                                    )
                                    sys.stderr.flush()
                            st = module.STATS["silu"]
                            st["fused"] += 1
                            st["rows"] += M
                            return (q, sc)
            return orig_gate_up(x_fp8, x_scale, wk, sk, n, k)

        module.gate_up_silu_impl = _patched_gate_up_silu_impl

    module._paiton_opt_w3_custom = True
    sys.stderr.write(
        f"[paiton_rdna4_opt.w3_custom] enabled narrow={narrow_lib is not None} "
        f"all_sites={use_all_sites} splitk={has_splitk} "
        f"gdn_fused_side={gdn_fused_side_lib is not None} "
        f"w3sb_a4_decode={w3sb_a4_lib is not None} "
        f"fused_silu={fused_lib is not None} (lockfree={has_lockfree} g128={has_mlp_g128} a4_dec_silu={use_a4_decode_silu})\n"
    )
    sys.stderr.flush()
