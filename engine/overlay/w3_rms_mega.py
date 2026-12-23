"""128-site W3-INT3 + residual add + GemmaRMSNorm + FWHT-128 + quant megakernel host hook.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Covers all 128 narrow-N (N=5120) residual-exit projections across Qwen3.8-27B's
64 layers during decode: 48x gdn_out (K=6144) and 16x attn_o (K=6144) +
post_attention_layernorm, 63x mlp_down (K=17408) + next layer input_layernorm,
and Layer 63's mlp_down + final GemmaRMSNorm -> BF16. Left unfused, each site
writes an [M, 5120] BF16 tensor to HBM from the W3 linear and immediately reads
it back in a second residual-add + norm + FWHT-128 + quant kernel (128 extra
launches and 128 BF16 round-trips per step).

Wraps each (linear -> residual + norm + rot + quant) pair in a torch.library
custom op backed by c5_w3_rms_mega.so (0 spills, 0 B scratch):
  1. M <= 32 (modes 0/1): 40-block co-resident 1-kernel megakernel using three
     independent 64-slot ring buffers so arbitrary call counts stay graph-safe.
  2. 33 <= M <= 64 (mode 2): 160-block Split-K=2 GEMV + fused reduce, residual
     add, GemmaRMSNorm, VALU FWHT-128, and INT4 (mode=128 Xa/Xs or W3Rot-SB
     mode=129 a4m-ifold quantized scales) or Layer-63 BF16 output.
  3. Prefill (M > 64): delegates inside the same custom op to pw3.linear_impl +
     pw3.add_rms_rot_quant_impl so the compiled graph stays identical.
"""
import ctypes as C
from functools import wraps
import os
import sys

import torch


# Lazy singleton handles and module state shared between hook install and custom ops.
_MEGA_LIB = None
_OP_REGISTERED = False
_PW3_MOD = None
# Saved Layer-63 final GemmaRMSNorm.forward, invoked if Layer-63 falls back (e.g. prefill M>64).
_ORIG_FINAL_NORM = None
# Per-device static scratch + ring-barrier tensors (pre-allocated outside HIP graph capture).
_SCRATCH = {}
# One-shot stderr logging flags per site/dtype family.
_FIRST_LOG = {"mid": False, "down": False, "final": False}
# Cached env-var kernel mode matrix across concurrency regimes (C1, C4, C8).
_MEGA_CFG = None


def _get_mega_cfg():
    # Cache env-configured kernel modes once so hot-path custom_op calls do zero
    # os.environ lookups. Modes: 0=mega40 direct-L1, 1=mega40 LDS-X, 2=Split-K=2 fused.
    global _MEGA_CFG
    if _MEGA_CFG is None:
        _MEGA_CFG = {
            "m_min": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_M_MIN", "1")),
            "down_c1": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_DOWN_C1_MODE", "0")),
            "down_c4": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_DOWN_C4_MODE", "1")),
            "down_c8": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_DOWN_C8_MODE", "2")),
            "mid_c1": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_MID_C1_MODE", "0")),
            "mid_c4": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_MID_C4_MODE", "0")),
            "mid_c8": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_MID_C8_MODE", "2")),
            "attn_o_c8": int(os.environ.get("PAITON_OPT_W3_RMS_MEGA_ATTNO_C8_MODE", "2")),
        }
    return _MEGA_CFG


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


def _load_mega_lib():
    global _MEGA_LIB
    if _MEGA_LIB is not None:
        return _MEGA_LIB
    so = _find_so("c5_w3_rms_mega.so")
    if not so:
        return None
    # Load with RTLD_LOCAL to prevent symbol collisions with other HIP shared objects.
    lib = C.CDLL(so, mode=C.RTLD_LOCAL)
    V, I, F = C.c_void_p, C.c_int, C.c_float

    # 1) Row-scale FP8 input -> W3 GEMV + residual add + GemmaRMSNorm + FWHT-128 + FP8 output.
    #    Args: (wk, sk, x_fp8, x_scale,
    #           residual, norm_w, eps,
    #           q_out, s_out, residual_out,
    #           part_buf, ssq_part, amax_part, arrive_ring,
    #           M, K, mode, slot, next_slot, stream)
    lib.rdna4_w3_linear_add_rms_fwht_fp8.argtypes = [
        V, V, V, V,
        V, V, F,
        V, V, V,
        V, V, V, V,
        I, I, I, I, I, V,
    ]
    lib.rdna4_w3_linear_add_rms_fwht_fp8.restype = I

    # 2) Row-scale FP8 input -> ... + W3A4 INT4 output (mode=128).
    #    Omits amax_part because INT4 quantizes per-group-128 locally in-wave (no global amax).
    if hasattr(lib, "rdna4_w3_linear_add_rms_fwht_i4"):
        lib.rdna4_w3_linear_add_rms_fwht_i4.argtypes = [
            V, V, V, V,
            V, V, F,
            V, V, V,
            V, V, V,
            I, I, I, I, I, V,
        ]
        lib.rdna4_w3_linear_add_rms_fwht_i4.restype = I

    # 3) Row-scale FP8 input -> ... + W3Rot-SB INT4 output (mode=129, a4m-ifold scales).
    if hasattr(lib, "rdna4_w3_linear_add_rms_fwht_i4_sb"):
        lib.rdna4_w3_linear_add_rms_fwht_i4_sb.argtypes = [
            V, V, V, V,
            V, V, F,
            V, V, V,
            V, V, V,
            I, I, I, I, I, V,
        ]
        lib.rdna4_w3_linear_add_rms_fwht_i4_sb.restype = I

    # 4) Per-g128 FP8 input (from fused GDN verify or fused MLP gate_up_silu_g128) -> FP8 output.
    #    Adds qs_g128_ptr before xs_ones_ptr (5 weight/input pointers instead of 4).
    if hasattr(lib, "rdna4_w3_linear_add_rms_fwht_fp8_g128"):
        lib.rdna4_w3_linear_add_rms_fwht_fp8_g128.argtypes = [
            V, V, V, V, V,
            V, V, F,
            V, V, V,
            V, V, V, V,
            I, I, I, I, I, V,
        ]
        lib.rdna4_w3_linear_add_rms_fwht_fp8_g128.restype = I

    # 5) Per-g128 FP8 input -> W3A4 INT4 output (mode=128).
    if hasattr(lib, "rdna4_w3_linear_add_rms_fwht_i4_g128"):
        lib.rdna4_w3_linear_add_rms_fwht_i4_g128.argtypes = [
            V, V, V, V, V,
            V, V, F,
            V, V, V,
            V, V, V,
            I, I, I, I, I, V,
        ]
        lib.rdna4_w3_linear_add_rms_fwht_i4_g128.restype = I

    # 6) Per-g128 FP8 input -> W3Rot-SB INT4 output (mode=129).
    if hasattr(lib, "rdna4_w3_linear_add_rms_fwht_i4_g128_sb"):
        lib.rdna4_w3_linear_add_rms_fwht_i4_g128_sb.argtypes = [
            V, V, V, V, V,
            V, V, F,
            V, V, V,
            V, V, V,
            I, I, I, I, I, V,
        ]
        lib.rdna4_w3_linear_add_rms_fwht_i4_g128_sb.restype = I

    # 7) Layer-63 final mlp_down + residual add + final GemmaRMSNorm -> BF16 (no FWHT/quant).
    #    Last int before stream is `is_g128` (1=per-g128 input, 0=rowwise FP8 input).
    if hasattr(lib, "rdna4_w3_linear_add_rms_bf16_g128"):
        lib.rdna4_w3_linear_add_rms_bf16_g128.argtypes = [
            V, V, V, V, V,
            V, V, F,
            V, V,
            V, V, V,
            I, I, I, I, I, I, V,
        ]
        lib.rdna4_w3_linear_add_rms_bf16_g128.restype = I
    _MEGA_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.w3_rms_mega] loaded {so}\n")
    sys.stderr.flush()
    return lib


def _get_scratch(device):
    # Allocate persistent scratch and barrier rings once per GPU device (always
    # pre-allocated outside HIP graph capture so addresses remain valid across
    # graph replays without touching private graph memory pools).
    buf = _SCRATCH.get(device)
    if buf is None:
        # Split-K=2 FP32 partial-sum buffer for mode=2 (max M=64, N=5120).
        part_buf = torch.empty((2, 64, 5120), dtype=torch.float32, device=device)
        # Per-block reduction partials across the 40 co-resident blocks (5120 / 128 = 40):
        # ssq_part holds partial sums of squares for RMSNorm; amax_part holds partial absmax for FP8.
        ssq_part = torch.empty((64, 40), dtype=torch.float32, device=device)
        amax_part = torch.empty((64, 40), dtype=torch.float32, device=device)
        # Three independent 64-slot ring arrival counters (one ring each for 48 GDN
        # layers, 64 MLP down layers, and 16 full-attention layers). Each launch
        # synchronizes its 40 blocks on arrive[slot] and clears arrive[next_slot]=0,
        # making arbitrary HIP graph replays deadlock-free without host memset calls.
        arrive_mid = torch.zeros((64,), dtype=torch.int32, device=device)
        arrive_down = torch.zeros((64,), dtype=torch.int32, device=device)
        arrive_attno = torch.zeros((64,), dtype=torch.int32, device=device)
        buf = (part_buf, ssq_part, amax_part, arrive_mid, arrive_down, arrive_attno)
        _SCRATCH[device] = buf
    return buf


def _select_mode(M, site_kind):
    """Select kernel mode (0=mega40_D, 1=mega40_L, 2=sk2_fused_rms w4, -1=fallback).
    Cold-DRAM optimal defaults:
      - site_kind == 1 (mlp_down K=17408): M<=16 -> 0 (mega40_D), M=17..32 -> 1 (mega40_L), M=33..64 -> 2 (sk2)
      - site_kind == 0 (gdn_out  K=6144):  M<=32 -> 0 (mega40_D), M=33..64 -> 2 (sk2)
      - site_kind == 2 (attn_o   K=6144):  M<=32 -> 0 (mega40_D), M=33..64 -> 1 (mega40_L)
    """
    cfg = _get_mega_cfg()
    # Outside decode range [m_min..64] (e.g. prefill M>64), return -1 to trigger fallback.
    if M < cfg["m_min"] or M > 64:
        return -1
    if site_kind == 1:
        # mlp_down (K=17408): heavier K reduction switches to LDS-staged activations at
        # M=17..32 and Split-K=2 at M=33..64.
        if M <= 16:
            return cfg["down_c1"]
        if M <= 32:
            return cfg["down_c4"]
        return cfg["down_c8"]
    elif site_kind == 2:
        # attn_o (K=6144): 16 full-attention layers; configurable separately at C8.
        if M <= 16:
            return cfg["mid_c1"]
        if M <= 32:
            return cfg["mid_c4"]
        return cfg["attn_o_c8"]
    else:
        # gdn_out (K=6144): 48 GDN layers.
        if M <= 16:
            return cfg["mid_c1"]
        if M <= 32:
            return cfg["mid_c4"]
        return cfg["mid_c8"]


def _ensure_custom_op(pw3):
    # Register two opaque torch.library custom ops (plus FakeTensor meta kernels)
    # so vLLM's torch.compile / piecewise CUDAGraph capture traces a single static
    # graph that runs our HIP megakernel for decode (M<=64) and delegates cleanly
    # to stock Paiton for prefill (M>64) without graph breaks or recompilation.
    global _OP_REGISTERED, _PW3_MOD
    _PW3_MOD = pw3
    if _OP_REGISTERED:
        return
    lib = _load_mega_lib()
    if lib is None:
        return

    # Custom Op 1: Fused W3 linear + residual add + GemmaRMSNorm + FWHT-128 + FP8/INT4 quant.
    # Covers 127 sites per decode step: 48 gdn_out + 16 attn_o + 63 mlp_down.
    @torch.library.custom_op("paiton_rdna4::w3_linear_add_rms_rot_quant", mutates_args=())
    def w3_linear_add_rms_rot_quant(
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        wk: torch.Tensor,
        sk: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        k: int,
        site_kind: int,
        slot: int,
        next_slot: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = _PW3_MOD
        M = int(x_fp8.shape[0])
        if M == 0:
            q, s = mod.rot_outputs(0, 5120, residual)
            ro = torch.empty((0, 5120), dtype=residual.dtype, device=residual.device)
            return q, s, ro

        # Check and immediately consume any armed per-g128 FP8 handoff pointers from:
        #   - target_fused_ops (fused GDN verify + norm-quant, site_kind==0)
        #   - w3_fused_decode (fused MLP gate_up + SiLU + g128 quant, site_kind==1)
        # Clearing the armed pointers right away prevents stale reuse on later calls.
        from .target_fused_ops import GDN_FUSED_STATE, get_gdn_fused_buffers
        from .w3_fused_decode import MLP_G128_STATE, get_mlp_g128_buffers
        is_gdn_g128 = (
            GDN_FUSED_STATE["armed_q_ptr"] != 0
            and x_fp8.data_ptr() == GDN_FUSED_STATE["armed_q_ptr"]
            and x_scale.data_ptr() == GDN_FUSED_STATE["armed_sc_ptr"]
        )
        if is_gdn_g128:
            GDN_FUSED_STATE["armed_q_ptr"] = 0
            GDN_FUSED_STATE["armed_sc_ptr"] = 0
        is_mlp_g128 = (
            int(site_kind) == 1
            and MLP_G128_STATE["armed_q_ptr"] != 0
            and x_fp8.data_ptr() == MLP_G128_STATE["armed_q_ptr"]
            and x_scale.data_ptr() == MLP_G128_STATE["armed_sc_ptr"]
        )
        if is_mlp_g128:
            MLP_G128_STATE["armed_q_ptr"] = 0
            MLP_G128_STATE["armed_sc_ptr"] = 0

        # Query Paiton's activation rotation/quantization policy for the NEXT layer:
        # rm == 0 -> FP8, rm == 128 -> W3A4 INT4, rm == 129 -> W3Rot-SB INT4 (a4m-ifold).
        has_sb_api = hasattr(mod, "W3SB_A4M_MODE")
        is_sb = bool(getattr(getattr(mod, "_w3pol", None), "W3SB", False))
        mode = _select_mode(M, int(site_kind))
        rm = mod.rot_mode(M, is_sb) if has_sb_api else mod.rot_mode(M)
        use_i4_sb = (rm == 129 and hasattr(lib, "rdna4_w3_linear_add_rms_fwht_i4_sb"))
        use_i4 = (rm == 128 and hasattr(lib, "rdna4_w3_linear_add_rms_fwht_i4")) or use_i4_sb

        # Fast megakernel dispatch guard: decode M (mode 0/1/2), Qwen3.8-27B K=6144/17408,
        # supported output quant mode, and exact BF16/FP8/FP32 dtypes.
        if (
            mode in (0, 1, 2)
            and int(k) in (6144, 17408)
            and (rm == 0 or use_i4)
            and residual.shape == (M, 5120)
            and norm_weight.shape == (5120,)
            and residual.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
            and x_fp8.dtype == torch.float8_e4m3fn
            and x_scale.dtype == torch.float32
        ):
            rec = mod.LAYERS.get(wk.data_ptr())
            if rec is not None:
                path = mod.launch_config(
                    rec["site"], M, mod.POLICY.prefill,
                    a4=rec["rotated"], a4_min_rows=mod.POLICY.site_min_rows(rec["site"]),
                )[0]
                if path == "gemv":
                    x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
                    xs_c = x_scale.view(-1)
                    if not xs_c.is_contiguous():
                        xs_c = xs_c.contiguous()
                    r_c = residual if residual.is_contiguous() else residual.contiguous()
                    w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
                    # Vectorized 128-bit loads require 16-byte alignment on residual and
                    # norm_weight. Also guard slot != next_slot for 40-block ring barriers
                    # (modes 0/1) so a degenerate 1-layer ring could never self-clear/deadlock.
                    if (
                        r_c.data_ptr() % 16 == 0
                        and w_c.data_ptr() % 16 == 0
                        and (mode == 2 or slot != next_slot)
                    ):
                        q, s = mod.rot_outputs(M, 5120, r_c, is_sb) if has_sb_api else mod.rot_outputs(M, 5120, r_c)
                        ro = torch.empty((M, 5120), dtype=r_c.dtype, device=r_c.device)
                        part_buf, ssq_part, amax_part, arrive_mid, arrive_down, arrive_attno = _get_scratch(r_c.device)
                        arrive = arrive_down if site_kind == 1 else (arrive_attno if site_kind == 2 else arrive_mid)
                        stream = torch.cuda.current_stream(r_c.device).cuda_stream

                        # Variant A: Per-g128 FP8 input from fused GDN verify or fused MLP gate_up_silu.
                        if is_gdn_g128 or is_mlp_g128:
                            if is_gdn_g128:
                                q_buf, qs_buf, xs_ones = get_gdn_fused_buffers(r_c.device)
                            else:
                                q_buf, qs_buf, xs_ones, _ = get_mlp_g128_buffers(r_c.device)
                            if use_i4:
                                fn_i4_g = lib.rdna4_w3_linear_add_rms_fwht_i4_g128_sb if use_i4_sb else lib.rdna4_w3_linear_add_rms_fwht_i4_g128
                                rc = fn_i4_g(
                                    wk.data_ptr(), sk.data_ptr(), q_buf.data_ptr(), qs_buf.data_ptr(), xs_ones.data_ptr(),
                                    r_c.data_ptr(), w_c.data_ptr(), float(eps),
                                    q.data_ptr(), s.data_ptr(), ro.data_ptr(),
                                    part_buf.data_ptr(), ssq_part.data_ptr(), arrive.data_ptr(),
                                    M, int(k), int(mode), int(slot), int(next_slot), stream,
                                )
                                mod.check(rc, f"{rec['prefix']}: rdna4_w3_linear_add_rms_fwht_i4_g128(sb={use_i4_sb}) M={M} mode={mode}")
                            else:
                                rc = lib.rdna4_w3_linear_add_rms_fwht_fp8_g128(
                                    wk.data_ptr(), sk.data_ptr(), q_buf.data_ptr(), qs_buf.data_ptr(), xs_ones.data_ptr(),
                                    r_c.data_ptr(), w_c.data_ptr(), float(eps),
                                    q.data_ptr(), s.data_ptr(), ro.data_ptr(),
                                    part_buf.data_ptr(), ssq_part.data_ptr(), amax_part.data_ptr(), arrive.data_ptr(),
                                    M, int(k), int(mode), int(slot), int(next_slot), stream,
                                )
                                mod.check(rc, f"{rec['prefix']}: rdna4_w3_linear_add_rms_fwht_fp8_g128 M={M} mode={mode}")
                            if is_gdn_g128 and not GDN_FUSED_STATE["logged_mega"]:
                                GDN_FUSED_STATE["logged_mega"] = True
                                sys.stderr.write(
                                    f"[paiton_rdna4_opt.w3_rms_mega] FIRST LIVE gdn_g128 ({rec['site']}) M={M} mode={mode} i4={use_i4} sb={use_i4_sb}\n"
                                )
                                sys.stderr.flush()
                            elif is_mlp_g128 and not _FIRST_LOG.get("mlp_g128", False):
                                _FIRST_LOG["mlp_g128"] = True
                                sys.stderr.write(
                                    f"[paiton_rdna4_opt.w3_rms_mega] FIRST LIVE mlp_g128 ({rec['site']}) M={M} mode={mode} i4={use_i4} sb={use_i4_sb}\n"
                                )
                                sys.stderr.flush()
                        # Variant B: Standard row-scale FP8 input -> INT4 rotated output.
                        elif use_i4:
                            fn_i4 = lib.rdna4_w3_linear_add_rms_fwht_i4_sb if use_i4_sb else lib.rdna4_w3_linear_add_rms_fwht_i4
                            rc = fn_i4(
                                wk.data_ptr(), sk.data_ptr(), x_c.data_ptr(), xs_c.data_ptr(),
                                r_c.data_ptr(), w_c.data_ptr(), float(eps),
                                q.data_ptr(), s.data_ptr(), ro.data_ptr(),
                                part_buf.data_ptr(), ssq_part.data_ptr(), arrive.data_ptr(),
                                M, int(k), int(mode), int(slot), int(next_slot), stream,
                            )
                            mod.check(rc, f"{rec['prefix']}: rdna4_w3_linear_add_rms_fwht_i4(sb={use_i4_sb}) M={M} mode={mode}")
                        # Variant C: Standard row-scale FP8 input -> FP8 rotated output.
                        else:
                            rc = lib.rdna4_w3_linear_add_rms_fwht_fp8(
                                wk.data_ptr(), sk.data_ptr(), x_c.data_ptr(), xs_c.data_ptr(),
                                r_c.data_ptr(), w_c.data_ptr(), float(eps),
                                q.data_ptr(), s.data_ptr(), ro.data_ptr(),
                                part_buf.data_ptr(), ssq_part.data_ptr(), amax_part.data_ptr(), arrive.data_ptr(),
                                M, int(k), int(mode), int(slot), int(next_slot), stream,
                            )
                            mod.check(rc, f"{rec['prefix']}: rdna4_w3_linear_add_rms_fwht_fp8 M={M} mode={mode}")

                        # Mirror stock Paiton linear + rotated-producer telemetry counters.
                        site = rec["site"]
                        mod.STATS["calls"][site] = mod.STATS["calls"].get(site, 0) + 1
                        mod.STATS["rows"][site] = mod.STATS["rows"].get(site, 0) + M
                        mod.STATS["paths"]["gemv"] = mod.STATS["paths"].get("gemv", 0) + 1
                        prod = mod.STATS["a4"]["producer"]
                        prod["a4" if use_i4 else "a8"] += 1
                        prod["captured"] += 1 if mod.capturing() else 0
                        tag = ("down_i4" if use_i4 else "down") if site_kind == 1 else ("mid_i4" if use_i4 else "mid")
                        if not _FIRST_LOG.get(tag, False):
                            _FIRST_LOG[tag] = True
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.w3_rms_mega] FIRST LIVE {tag} ({site}) M={M} K={k} mode={mode} slot={slot}->{next_slot}\n"
                            )
                            sys.stderr.flush()
                        return q, s, ro

        # Fail closed if an armed per-g128 producer fell through: x_scale holds a dummy
        # tensor of ones (true per-g128 scales live in qs_buf), so running stock
        # mod.linear_impl here would silently produce garbage!
        if is_gdn_g128 or is_mlp_g128:
            raise RuntimeError(f"Fused g128 (gdn={is_gdn_g128} mlp={is_mlp_g128}) fell through w3_rms_mega (M={M} k={k} mode={mode})")
        # Prefill (M>64) or fallback path: delegate inside the same custom_op to stock
        # Paiton linear + rot_add_rms_quant (which itself benefits from target_fused_ops).
        y = mod.linear_impl(x_fp8, x_scale, wk, sk, None, 5120, int(k))
        if has_sb_api:
            return mod.add_rms_rot_quant_impl(y, residual, norm_weight, float(eps), sb=is_sb)
        return mod.add_rms_rot_quant_impl(y, residual, norm_weight, float(eps))

    # FakeTensor shape/dtype contract for torch.compile / Inductor tracing.
    @w3_linear_add_rms_rot_quant.register_fake
    def _fake(x_fp8, x_scale, wk, sk, residual, norm_weight, eps, k, site_kind, slot, next_slot):
        mod = _PW3_MOD
        M = x_fp8.shape[0]
        dev = residual.device
        return (
            torch.empty((M, 5120), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((mod.a4_scale_numel(M, mod.POLICY.a4_group, 5120),), dtype=torch.float32, device=dev),
            torch.empty((M, 5120), dtype=residual.dtype, device=dev),
        )

    # Custom Op 2: Layer-63 final mlp_down (K=17408, N=5120) + residual add + final GemmaRMSNorm -> BF16.
    # No FWHT or quantization here because the LM head consumes BF16 hidden states directly.
    @torch.library.custom_op("paiton_rdna4::w3_linear_add_rms_bf16", mutates_args=())
    def w3_linear_add_rms_bf16(
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        wk: torch.Tensor,
        sk: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        k: int,
        slot: int,
        next_slot: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mod = _PW3_MOD
        M = int(x_fp8.shape[0])
        if M == 0:
            return (
                torch.empty((0, 5120), dtype=residual.dtype, device=residual.device),
                torch.empty((0, 5120), dtype=residual.dtype, device=residual.device),
            )
        # Consume any armed per-g128 MLP handoff from Layer-63 gate_up_silu_g128.
        from .w3_fused_decode import MLP_G128_STATE, get_mlp_g128_buffers
        is_mlp_g128 = (
            MLP_G128_STATE["armed_q_ptr"] != 0
            and x_fp8.data_ptr() == MLP_G128_STATE["armed_q_ptr"]
            and x_scale.data_ptr() == MLP_G128_STATE["armed_sc_ptr"]
        )
        if is_mlp_g128:
            MLP_G128_STATE["armed_q_ptr"] = 0
            MLP_G128_STATE["armed_sc_ptr"] = 0
        mode = _select_mode(M, 1)
        if (
            mode in (0, 1, 2)
            and int(k) == 17408
            and hasattr(lib, "rdna4_w3_linear_add_rms_bf16_g128")
            and residual.shape == (M, 5120)
            and norm_weight.shape == (5120,)
            and residual.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
            and x_fp8.dtype == torch.float8_e4m3fn
            and x_scale.dtype == torch.float32
        ):
            rec = mod.LAYERS.get(wk.data_ptr())
            if rec is not None:
                path = mod.launch_config(
                    rec["site"], M, mod.POLICY.prefill,
                    a4=rec["rotated"], a4_min_rows=mod.POLICY.site_min_rows(rec["site"]),
                )[0]
                if path == "gemv":
                    x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
                    xs_c = x_scale.view(-1)
                    if not xs_c.is_contiguous():
                        xs_c = xs_c.contiguous()
                    r_c = residual if residual.is_contiguous() else residual.contiguous()
                    w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
                    if r_c.data_ptr() % 16 == 0 and w_c.data_ptr() % 16 == 0 and (mode == 2 or slot != next_slot):
                        h_out = torch.empty((M, 5120), dtype=r_c.dtype, device=r_c.device)
                        ro = torch.empty((M, 5120), dtype=r_c.dtype, device=r_c.device)
                        part_buf, ssq_part, _, _, arrive_down, _ = _get_scratch(r_c.device)
                        stream = torch.cuda.current_stream(r_c.device).cuda_stream
                        # Share the arrive_down ring (slot = 63 -> next_slot = 0) with layers 0..62.
                        if is_mlp_g128:
                            q_buf, qs_buf, xs_ones, _ = get_mlp_g128_buffers(r_c.device)
                            rc = lib.rdna4_w3_linear_add_rms_bf16_g128(
                                wk.data_ptr(), sk.data_ptr(), q_buf.data_ptr(), qs_buf.data_ptr(), xs_ones.data_ptr(),
                                r_c.data_ptr(), w_c.data_ptr(), float(eps),
                                h_out.data_ptr(), ro.data_ptr(),
                                part_buf.data_ptr(), ssq_part.data_ptr(), arrive_down.data_ptr(),
                                M, int(k), int(mode), int(slot), int(next_slot), 1, stream,
                            )
                        else:
                            rc = lib.rdna4_w3_linear_add_rms_bf16_g128(
                                wk.data_ptr(), sk.data_ptr(), x_c.data_ptr(), xs_c.data_ptr(), xs_c.data_ptr(),
                                r_c.data_ptr(), w_c.data_ptr(), float(eps),
                                h_out.data_ptr(), ro.data_ptr(),
                                part_buf.data_ptr(), ssq_part.data_ptr(), arrive_down.data_ptr(),
                                M, int(k), int(mode), int(slot), int(next_slot), 0, stream,
                            )
                        mod.check(rc, f"{rec['prefix']}: rdna4_w3_linear_add_rms_bf16_g128 M={M} mode={mode}")
                        site = rec["site"]
                        mod.STATS["calls"][site] = mod.STATS["calls"].get(site, 0) + 1
                        mod.STATS["rows"][site] = mod.STATS["rows"].get(site, 0) + M
                        mod.STATS["paths"]["gemv"] = mod.STATS["paths"].get("gemv", 0) + 1
                        if not _FIRST_LOG.get("final", False):
                            _FIRST_LOG["final"] = True
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.w3_rms_mega] FIRST LIVE final-layer (L63) M={M} mode={mode} g128={is_mlp_g128}\n"
                            )
                            sys.stderr.flush()
                        return h_out, ro
        # Fail closed on armed g128 fallthrough; otherwise run stock linear + saved final norm.
        if is_mlp_g128:
            raise RuntimeError(f"Fused g128 fell through final w3_linear_add_rms_bf16 (M={M} k={k} mode={mode})")
        y = mod.linear_impl(x_fp8, x_scale, wk, sk, None, 5120, int(k))
        return _ORIG_FINAL_NORM(y, residual)

    # FakeTensor meta kernel for Layer-63 BF16 final norm custom op.
    @w3_linear_add_rms_bf16.register_fake
    def _fake_bf16(x_fp8, x_scale, wk, sk, residual, norm_weight, eps, k, slot, next_slot):
        M = x_fp8.shape[0]
        dev = residual.device
        return (
            torch.empty((M, 5120), dtype=residual.dtype, device=dev),
            torch.empty((M, 5120), dtype=residual.dtype, device=dev),
        )

    _OP_REGISTERED = True


def _attn_forward_mega_mid(attn, positions, hidden_states, residual, norm_weight, eps, slot, next_slot):
    # Fused full-attention exit for the 16 attention layers: runs QKV + gate-quant
    # normally, then replaces attn.o_proj + post_attention_layernorm + FWHT + quant
    # with our site_kind=2 megakernel custom op (0 intermediate [M, 5120] BF16 HBM write).
    qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    attn_output = attn.attn(q, k, v)
    q_o, qs_o = torch.ops.paiton.w3f_gate_quant(attn_output, gate)
    op = attn.o_proj
    return torch.ops.paiton_rdna4.w3_linear_add_rms_rot_quant(
        q_o, qs_o, op.w3_wk, op.w3_sk,
        residual, norm_weight, eps, op.scheme.k, 2, slot, next_slot,
    )


def _gdn_forward_mega_mid(gdn, pw3, hidden_states, residual, norm_weight, eps, slot, next_slot):
    # Fused GDN (Gated DeltaNet) exit for the 48 linear-attention layers:
    # runs merged gdn_in + side W3 linear, GDN recurrence core, gdn_norm_quant
    # (which is a 0-launch passthrough during fused GDN verify graph capture),
    # and concludes with gdn.out_proj + post_attention_layernorm megakernel (site_kind=0).
    if isinstance(hidden_states, tuple):
        # Fast path: pre-quantized (q, qs) tuple arrived directly from previous layer's
        # fused mlp_down + input_layernorm megakernel.
        _q, _qs = hidden_states
        num_tokens = _q.size(0)
        merged = torch.ops.paiton_w3.linear(
            _q, _qs, gdn._w3_wk, gdn._w3_sk, gdn._w3_side, gdn._w3_n, gdn._w3_k,
        )
    else:
        # Unrotated BF16 fallback (e.g. layer 0 or non-fused predecessor).
        if gdn.in_proj_qkvz._paiton_w3["rotated"]:
            pw3.fail(f"{gdn.in_proj_qkvz._paiton_w3['prefix']}: rotated GDN in_proj got a bf16 input")
        num_tokens = hidden_states.size(0)
        if pw3.RM.SANITIZE_X:
            hidden_states = torch.nan_to_num(hidden_states, nan=0.0, posinf=0.0, neginf=0.0)
        x_fp8, x_scale = pw3.RM._traced_quant(hidden_states)
        merged = torch.ops.paiton_w3.linear(
            x_fp8, x_scale.view(-1).float(),
            gdn._w3_wk, gdn._w3_sk, gdn._w3_side, gdn._w3_n, gdn._w3_k,
        )

    # Split merged [M, 16480] into qkvz [M, 16384] and side ba [M, 96].
    projected_states_qkvz = merged[:, :gdn._rad_n1].view(num_tokens, -1)
    projected_states_ba = merged[:, gdn._rad_n1:].view(num_tokens, -1)
    core_attn_out = torch.empty(
        (num_tokens, gdn.num_v_heads // gdn.tp_size, gdn.head_v_dim),
        dtype=merged.dtype,
        device=merged.device,
    )
    # Invoke vLLM's GDN recurrence core, matching stock Paiton's ZVIEW lean vs legacy path.
    if pw3.ZVIEW:
        q0 = (2 * gdn.key_dim + gdn.value_dim) // gdn.tp_size
        mixed_qkv, z_flat = projected_states_qkvz.split(
            [q0, projected_states_qkvz.shape[-1] - q0], dim=-1,
        )
        z = z_flat.reshape(num_tokens, -1, gdn.head_v_dim)
        lean_ok = getattr(pw3, "_paiton_lean_ok", None)
        if lean_ok is not None and lean_ok():
            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv, projected_states_ba, projected_states_ba.new_empty((0,)), core_attn_out,
                layer_name=gdn._rad_layer_name, use_aiter=False,
            )
        else:
            b, a = projected_states_ba.chunk(2, dim=-1)
            core_attn_out.zero_()
            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv, b.contiguous(), a.contiguous(), core_attn_out,
                layer_name=gdn._rad_layer_name, use_aiter=False,
            )
    else:
        core_attn_out.zero_()
        z = torch.empty(
            (num_tokens, gdn.num_v_heads // gdn.tp_size, gdn.head_v_dim),
            dtype=projected_states_qkvz.dtype,
            device=projected_states_qkvz.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            projected_states_qkvz, projected_states_ba, z, core_attn_out,
            layer_name=gdn._rad_layer_name, use_aiter=True,
        )

    # Run GDN gated RMSNorm + FP8 quant. When GDN_FUSED_STATE["enabled"] is True,
    # route through torch.ops.paiton.gdn_norm_quant where our bypass hook detects
    # the fused verify output and arms (armed_q_ptr, armed_sc_ptr) with zero launch.
    from .target_fused_ops import GDN_FUSED_STATE
    if hasattr(gdn, "_paiton_gdn_norm_error") and not GDN_FUSED_STATE["enabled"]:
        q_o, qs_o = torch.ops.paiton_runtime.gdn_norm_quant(
            core_attn_out.reshape(num_tokens, -1),
            z.reshape(num_tokens, -1),
            gdn.norm.weight,
            gdn._paiton_gdn_norm_error,
            float(gdn.norm.eps),
            gdn._paiton_gdn_norm_last,
        )
    else:
        q_o, qs_o = torch.ops.paiton.gdn_norm_quant(
            core_attn_out.reshape(num_tokens, -1),
            z.reshape(num_tokens, -1),
            gdn.norm.weight,
            float(gdn.norm.eps),
        )
    op = gdn.out_proj
    return torch.ops.paiton_rdna4.w3_linear_add_rms_rot_quant(
        q_o, qs_o, op.w3_wk, op.w3_sk,
        residual, norm_weight, eps, op.scheme.k, 0, slot, next_slot,
    )


def hook_qwen3_next_aux(module):
    """Update Qwen3NextModel._maybe_add_hidden_state so tuple hidden_states from
    fused mlp_down + next_input_layernorm appends the exact post-layer `residual`."""
    if os.environ.get("PAITON_OPT_W3_RMS_MEGA", "0") != "1":
        return
    cls = getattr(module, "Qwen3NextModel", None)
    if cls is None or getattr(cls, "_paiton_opt_w3_rms_mega_aux", False):
        return
    orig_fn = cls._maybe_add_hidden_state

    @wraps(orig_fn)
    def _mega_maybe_add_hidden_state(self, aux_hidden_states, layer_idx, hidden_states, residual):
        # DFlash2 extracts hidden states at selected intermediate layers (aux_hidden_state_layers).
        # Stock Qwen3Next layers return (mlp_delta, prev_residual), so upstream computes
        # mlp_delta + prev_residual. When our fused mlp_down + next_input_layernorm runs,
        # hidden_states is already the next layer's quantized (q_nxt, qs_nxt) tuple while
        # `residual` IS the exact post-layer residual sum (mlp_delta + prev_residual)!
        if layer_idx in self.aux_hidden_state_layers:
            if isinstance(hidden_states, tuple):
                aux_hidden_states.append(residual)
            else:
                value = hidden_states + residual if residual is not None else hidden_states
                aux_hidden_states.append(value)
        return aux_hidden_states

    cls._maybe_add_hidden_state = _mega_maybe_add_hidden_state
    cls._paiton_opt_w3_rms_mega_aux = True
    sys.stderr.write("[paiton_rdna4_opt.w3_rms_mega] hooked Qwen3NextModel._maybe_add_hidden_state\n")
    sys.stderr.flush()


def hook_w3_rms_mega(pw3):
    # Entry hook on paiton_w3_decode_adapter: registers custom ops and replaces
    # pw3._w3a4_stream_forward + pw3.after_install to wire up all 128 megakernel sites.
    if os.environ.get("PAITON_OPT_W3_RMS_MEGA", "0") != "1":
        return
    if getattr(pw3, "_paiton_opt_w3_rms_mega", False):
        return
    if _load_mega_lib() is None:
        return
    _ensure_custom_op(pw3)

    orig_after_install = pw3.after_install
    # Independent toggles for mid-layer (gdn_out/attn_o) and end-of-layer (mlp_down) fusion.
    fuse_mid = os.environ.get("PAITON_OPT_W3_RMS_MEGA_MID", "1") == "1"
    fuse_down = os.environ.get("PAITON_OPT_W3_RMS_MEGA_DOWN", "1") == "1"

    def _mega_w3a4_stream_forward(self, hidden_states, residual, positions=None, **kwargs):
        # Replacement for Paiton's per-layer Qwen3NextDecoderLayer forward.
        # Preserves full compatibility with Paiton's PARO, W3Rot-SB, and FP8 flags
        # while enabling cross-layer tuple handoff and mid/down megakernel fusion.
        rot_pre, rot_mid = (getattr(self, "_w3a4_pre", False), getattr(self, "_w3a4_mid", False))
        fp8_pre, fp8_mid = (getattr(self, "_w3a4_pre_fp8", False), getattr(self, "_w3a4_mid_fp8", False))
        paro_pre, paro_mid = (getattr(self, "_w3paro_pre", 0), getattr(self, "_w3paro_mid", 0))
        sb = bool(getattr(getattr(pw3, "_w3pol", None), "W3SB", False))
        if getattr(self, "_w3paro_required", False) and (rot_pre and (not paro_pre) or (rot_mid and (not paro_mid))):
            raise pw3.W3FailClosed("paiton_w3_decode: a PARO layer reached a rotated producer without its tables")

        # Stage 1: Input LayerNorm + rotation + quantization.
        # If the previous layer ran _w3_mega_down, hidden_states is already the
        # normalized+rotated+quantized (q, qs) tuple for THIS layer's attention/GDN input!
        if isinstance(hidden_states, tuple):
            # Already fused by previous layer's mlp_down + this layer's input_layernorm!
            hs = hidden_states
        elif residual is not None and self._rad_fp8_in:
            if rot_pre and paro_pre:
                q, qs, residual = torch.ops.paiton_w3.add_rms_paro_quant(
                    hidden_states, residual, self.input_layernorm.weight,
                    self.input_layernorm.variance_epsilon,
                    self._w3paro_pre_scale, self._w3paro_pre_cs, paro_pre,
                )
            else:
                op = (torch.ops.paiton_w3.add_rms_rot_quant_fp8 if fp8_pre else torch.ops.paiton_w3.add_rms_rot_quant_sb if sb else torch.ops.paiton_w3.add_rms_rot_quant) if rot_pre else torch.ops.paiton.ar_add_rms_quant
                q, qs, residual = op(hidden_states, residual, self.input_layernorm.weight, self.input_layernorm.variance_epsilon)
            hs = (q, qs)
        else:
            # Layer 0 entry (residual is None) or non-FP8-in layer: run stock input_layernorm.
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            if rot_pre and paro_pre:
                hs = torch.ops.paiton_w3.paro_quant(hidden_states, self._w3paro_pre_scale, self._w3paro_pre_cs, paro_pre)
            else:
                rot = torch.ops.paiton_w3.rot_quant_fp8 if fp8_pre else torch.ops.paiton_w3.rot_quant_sb if sb else torch.ops.paiton_w3.rot_quant
                hs = rot(hidden_states) if rot_pre else hidden_states

        # Stage 2 (Fast fused path): Mid-layer megakernel (gdn_out or attn_o + post_attention_layernorm).
        if getattr(self, "_w3_mega_mid", False):
            if self.layer_type == "linear_attention":
                q2, qs2, residual = _gdn_forward_mega_mid(
                    self.linear_attn, pw3, hs, residual,
                    self.post_attention_layernorm.weight, self._w3_mid_eps,
                    self._w3_mid_slot, self._w3_mid_next_slot,
                )
            else:
                q2, qs2, residual = _attn_forward_mega_mid(
                    self.self_attn, positions, hs, residual,
                    self.post_attention_layernorm.weight, self._w3_mid_eps,
                    self._w3_mid_slot, self._w3_mid_next_slot,
                )
            # Stage 3A (Layers 0..62): Fused gate_up_silu + (mlp_down + next_layer input_layernorm).
            # Returns ((q_nxt, qs_nxt), residual) directly to layer i+1.
            if getattr(self, "_w3_mega_down", False):
                gu = self.mlp.gate_up_proj
                dn = self.mlp.down_proj
                q_act, s_act = torch.ops.paiton_w3.gate_up_silu_quant(
                    q2, qs2, gu.w3_wk, gu.w3_sk, gu.scheme.n, gu.scheme.k,
                )
                q_nxt, qs_nxt, residual = torch.ops.paiton_rdna4.w3_linear_add_rms_rot_quant(
                    q_act, s_act, dn.w3_wk, dn.w3_sk, residual,
                    self._w3_next_norm_weight, self._w3_next_norm_eps,
                    dn.scheme.k, 1, self._w3_down_slot, self._w3_down_next_slot,
                )
                return ((q_nxt, qs_nxt), residual)
            # Stage 3B (Layer 63): Fused gate_up_silu + (mlp_down + final GemmaRMSNorm -> BF16).
            if getattr(self, "_w3_mega_down_final", False):
                gu = self.mlp.gate_up_proj
                dn = self.mlp.down_proj
                q_act, s_act = torch.ops.paiton_w3.gate_up_silu_quant(
                    q2, qs2, gu.w3_wk, gu.w3_sk, gu.scheme.n, gu.scheme.k,
                )
                h_out, residual = torch.ops.paiton_rdna4.w3_linear_add_rms_bf16(
                    q_act, s_act, dn.w3_wk, dn.w3_sk, residual,
                    self._w3_final_norm_weight, self._w3_final_norm_eps,
                    dn.scheme.k, self._w3_down_slot, self._w3_down_next_slot,
                )
                return (h_out, residual)
            hidden_states = pw3._w3_mlp(self, (q2, qs2))
            return (hidden_states, residual)

        # Stage 2 (Unfused mid fallback): run attention/GDN normally, then post_attention_layernorm,
        # while still allowing Stage 3 (_w3_mega_down / _w3_mega_down_final) to fuse the MLP exit.
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=hs)
        else:
            attn_out = self.self_attn(hidden_states=hs, positions=positions)

        if self._rad_fp8_mid:
            if rot_mid and paro_mid:
                q2, qs2, residual = torch.ops.paiton_w3.add_rms_paro_quant(
                    attn_out, residual, self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    self._w3paro_mid_scale, self._w3paro_mid_cs, paro_mid,
                )
            else:
                op = (torch.ops.paiton_w3.add_rms_rot_quant_fp8 if fp8_mid else torch.ops.paiton_w3.add_rms_rot_quant_sb if sb else torch.ops.paiton_w3.add_rms_rot_quant) if rot_mid else torch.ops.paiton.ar_add_rms_quant
                q2, qs2, residual = op(attn_out, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon)
            if getattr(self, "_w3_mega_down", False):
                gu = self.mlp.gate_up_proj
                dn = self.mlp.down_proj
                q_act, s_act = torch.ops.paiton_w3.gate_up_silu_quant(
                    q2, qs2, gu.w3_wk, gu.w3_sk, gu.scheme.n, gu.scheme.k,
                )
                q_nxt, qs_nxt, residual = torch.ops.paiton_rdna4.w3_linear_add_rms_rot_quant(
                    q_act, s_act, dn.w3_wk, dn.w3_sk, residual,
                    self._w3_next_norm_weight, self._w3_next_norm_eps,
                    dn.scheme.k, 1, self._w3_down_slot, self._w3_down_next_slot,
                )
                return ((q_nxt, qs_nxt), residual)
            if getattr(self, "_w3_mega_down_final", False):
                gu = self.mlp.gate_up_proj
                dn = self.mlp.down_proj
                q_act, s_act = torch.ops.paiton_w3.gate_up_silu_quant(
                    q2, qs2, gu.w3_wk, gu.w3_sk, gu.scheme.n, gu.scheme.k,
                )
                h_out, residual = torch.ops.paiton_rdna4.w3_linear_add_rms_bf16(
                    q_act, s_act, dn.w3_wk, dn.w3_sk, residual,
                    self._w3_final_norm_weight, self._w3_final_norm_eps,
                    dn.scheme.k, self._w3_down_slot, self._w3_down_next_slot,
                )
                return (h_out, residual)
            hidden_states = pw3._w3_mlp(self, (q2, qs2))
        else:
            hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
            if rot_mid and paro_mid:
                hidden_states = self.mlp(torch.ops.paiton_w3.paro_quant(hidden_states, self._w3paro_mid_scale, self._w3paro_mid_cs, paro_mid))
            elif rot_mid:
                rot = torch.ops.paiton_w3.rot_quant_fp8 if fp8_mid else torch.ops.paiton_w3.rot_quant_sb if sb else torch.ops.paiton_w3.rot_quant
                hidden_states = self.mlp(rot(hidden_states))
            else:
                hidden_states = self.mlp(hidden_states)
        return (hidden_states, residual)

    def _is_w3_unrot_linear(mod, n_want, k_want):
        # Verify a linear layer is an unrotated, bias-free, TP=1 W3-INT3 projection
        # with exact (n_want, k_want) dimensions compatible with c5_w3_rms_mega.so.
        rec = getattr(mod, "_paiton_w3", None)
        scheme = getattr(mod, "scheme", None)
        return (
            rec is not None
            and not rec.get("rotated", True)
            and getattr(mod, "bias", None) is None
            and hasattr(mod, "w3_wk")
            and hasattr(mod, "w3_sk")
            and scheme is not None
            and getattr(scheme, "n", 0) == n_want
            and getattr(scheme, "k", 0) == k_want
            and getattr(mod, "tp_size", 1) == 1
        )

    @wraps(orig_after_install)
    def _mega_after_install(model):
        # Run stock Paiton's model installation first so all W3 weights, layer flags
        # (_rad_fp8_in/mid, _w3a4_pre/mid, _w3silu), and bound methods are populated.
        orig_after_install(model)
        # Re-assert fused QK-Norm+RoPE+KV4 write wrapper ON TOP of paiton_dfa_adapter's attn_gate_view.
        if os.environ.get("PAITON_OPT_QK_ROPE_KV4_FUSED", "1") == "1":
            qwen_mod = sys.modules.get("vllm.model_executor.models.qwen3_next")
            if qwen_mod is not None:
                from .prefill_opt import hook_qwen3_next_qk_kv4
                hook_qwen3_next_qk_kv4(qwen_mod, force=True)

        # Locate the Qwen3NextModel core container holding all 64 transformer layers.
        core = next((m for m in model.modules() if hasattr(m, "layers") and hasattr(m, "aux_hidden_state_layers")), None)
        if core is None:
            return
        layers = list(core.layers)
        if not layers:
            return

        has_w3f_gate = hasattr(torch.ops, "paiton") and hasattr(torch.ops.paiton, "w3f_gate_quant")
        has_gdn_norm = hasattr(torch.ops, "paiton") and hasattr(torch.ops.paiton, "gdn_norm_quant")

        # Pass 1: Discover all eligible mid-layer (GDN out_proj / Attn o_proj) and
        # end-of-layer (MLP down_proj -> next layer input_layernorm) megakernel sites.
        gdn_mid_indices = []
        attn_mid_indices = []
        down_indices = []
        for i, layer in enumerate(layers):
            layer._w3_mega_mid = False
            layer._w3_mega_down = False
            # Confirm Paiton bound our _mega_w3a4_stream_forward onto this layer.
            bound = getattr(getattr(layer, "forward", None), "__func__", None) is pw3._w3a4_stream_forward
            if not bound:
                continue

            # Check mid-layer fusion eligibility: rotated post-attn norm, no PARO, no forced FP8.
            if (
                fuse_mid
                and getattr(layer, "_rad_fp8_mid", False)
                and getattr(layer, "_w3a4_mid", False)
                and not getattr(layer, "_w3a4_mid_fp8", False)
                and not getattr(layer, "_w3paro_mid", 0)
            ):
                if layer.layer_type == "linear_attention":
                    gdn = layer.linear_attn
                    if (
                        has_gdn_norm
                        and hasattr(gdn, "_w3_wk")
                        and hasattr(gdn, "_rad_layer_name")
                        and _is_w3_unrot_linear(gdn.out_proj, 5120, 6144)
                    ):
                        gdn_mid_indices.append(i)
                else:
                    attn = layer.self_attn
                    if (
                        has_w3f_gate
                        and getattr(attn, "attn_output_gate", False)
                        and getattr(attn, "num_heads", 0) == 24
                        and getattr(attn, "head_dim", 0) == 256
                        and _is_w3_unrot_linear(attn.o_proj, 5120, 6144)
                    ):
                        attn_mid_indices.append(i)

            # Check mlp_down + next layer input_layernorm fusion eligibility (layers 0..62).
            if (
                fuse_down
                and i + 1 < len(layers)
                and getattr(layer, "_rad_fp8_mid", False)
                and getattr(layer, "_w3silu", False)
                and _is_w3_unrot_linear(layer.mlp.down_proj, 5120, 17408)
            ):
                nxt = layers[i + 1]
                nxt_bound = getattr(getattr(nxt, "forward", None), "__func__", None) is pw3._w3a4_stream_forward
                if (
                    nxt_bound
                    and getattr(nxt, "_rad_fp8_in", False)
                    and getattr(nxt, "_w3a4_pre", False)
                    and not getattr(nxt, "_w3a4_pre_fp8", False)
                    and not getattr(nxt, "_w3paro_pre", 0)
                ):
                    down_indices.append(i)

        # Pass 2: Assign ring-barrier slots to the GDN-mid and Attn-mid rings, and
        # register each GDN layer's conv1d weight -> norm metadata for fused GDN verify.
        n_gdn_mid = len(gdn_mid_indices)
        n_attn_mid = len(attn_mid_indices)
        n_mid = n_gdn_mid + n_attn_mid
        n_gdn_fused = 0
        want_gdn_fused = (
            os.environ.get("PAITON_OPT_GDN_FUSED_NORM_QUANT", "1") == "1"
            and os.environ.get("PAITON_OPT_GDN_VERIFY_FAST", "0") == "1"
            and _get_mega_cfg()["m_min"] <= 1
            and getattr(pw3, "ZVIEW", False)
            and hasattr(_load_mega_lib(), "rdna4_w3_linear_add_rms_fwht_fp8_g128")
        )
        from .target_fused_ops import GDN_FUSED_STATE
        # Require >= 2 layers per ring so slot != next_slot (self-clearing barrier safety).
        if n_gdn_mid >= 2:
            for slot, i in enumerate(gdn_mid_indices):
                layer = layers[i]
                layer._w3_mega_mid = True
                layer._w3_mid_eps = float(layer.post_attention_layernorm.variance_epsilon)
                layer._w3_mid_slot = slot
                layer._w3_mid_next_slot = (slot + 1) % n_gdn_mid
                if want_gdn_fused:
                    gdn = layer.linear_attn
                    if (
                        not hasattr(gdn, "_paiton_gdn_norm_error")
                        and getattr(gdn, "key_dim", 0) == 2048
                        and getattr(gdn, "value_dim", 0) == 6144
                        and getattr(gdn, "tp_size", 1) == 1
                        and gdn.norm.weight.dtype == torch.bfloat16
                        and tuple(gdn.norm.weight.shape) == (128,)
                    ):
                        cw = gdn.conv1d.weight
                        nw = gdn.norm.weight
                        # Keyed by conv1d weight data_ptr so _FastGdnVerifyLibProxy can
                        # look up this layer's norm weight and eps directly from C pointers.
                        GDN_FUSED_STATE["conv_w_to_norm"][cw.data_ptr()] = (
                            nw.data_ptr(), float(gdn.norm.eps), nw.device
                        )
                        n_gdn_fused += 1
        if n_attn_mid >= 2:
            for slot, i in enumerate(attn_mid_indices):
                layer = layers[i]
                layer._w3_mega_mid = True
                layer._w3_mid_eps = float(layer.post_attention_layernorm.variance_epsilon)
                layer._w3_mid_slot = slot
                layer._w3_mid_next_slot = (slot + 1) % n_attn_mid
        if n_gdn_fused > 0:
            GDN_FUSED_STATE["enabled"] = True
            # CRITICAL: Pre-allocate static buffers OUTSIDE CUDA graph capture so they live
            # in the persistent global allocator pool and are NEVER aliased by private graph pools!
            from .target_fused_ops import get_gdn_fused_buffers
            first_dev = next(iter(GDN_FUSED_STATE["conv_w_to_norm"].values()))[2]
            get_gdn_fused_buffers(first_dev)
            _get_scratch(first_dev)

        # Pass 3: Assign ring-barrier slots to the 63 mlp_down sites plus Layer-63 final norm
        # (total 64 slots = full arrive_down ring), and publish mega_down_layers to w3_fused_decode.
        n_down = len(down_indices)
        final_fused = 0
        fuse_final = (
            os.environ.get("PAITON_OPT_W3_RMS_MEGA_FINAL", "1") == "1"
            and fuse_down
            and hasattr(_load_mega_lib(), "rdna4_w3_linear_add_rms_bf16_g128")
        )
        if n_down >= 2:
            last_idx = len(layers) - 1
            last_layer = layers[last_idx]
            norm_mod = getattr(core, "norm", None)
            aux_set = set(getattr(core, "aux_hidden_state_layers", ()) or ())
            # Layer 63 can fuse final GemmaRMSNorm if it is not extracted as an aux layer
            # and fits within the 64-slot arrive_down ring buffer.
            can_final = (
                fuse_final
                and (len(layers) not in aux_set)
                and norm_mod is not None
                and type(norm_mod).__name__ == "GemmaRMSNorm"
                and getattr(getattr(last_layer, "forward", None), "__func__", None) is pw3._w3a4_stream_forward
                and getattr(last_layer, "_rad_fp8_mid", False)
                and getattr(last_layer, "_w3silu", False)
                and _is_w3_unrot_linear(last_layer.mlp.down_proj, 5120, 17408)
                and (n_down + 1) <= 64
            )
            ring_len = n_down + (1 if can_final else 0)
            for slot, i in enumerate(down_indices):
                layer = layers[i]
                nxt = layers[i + 1]
                layer._w3_mega_down = True
                layer._w3_next_norm_weight = nxt.input_layernorm.weight
                layer._w3_next_norm_eps = float(nxt.input_layernorm.variance_epsilon)
                layer._w3_down_slot = slot
                layer._w3_down_next_slot = (slot + 1) % ring_len
            mega_down_set = set(down_indices)
            if can_final:
                # Save original final norm for prefill fallback, then turn core.norm.forward
                # into a zero-cost passthrough because Layer 63 already applied it in-kernel.
                global _ORIG_FINAL_NORM
                _ORIG_FINAL_NORM = norm_mod.forward
                last_layer._w3_mega_down_final = True
                last_layer._w3_final_norm_weight = norm_mod.weight
                last_layer._w3_final_norm_eps = float(norm_mod.variance_epsilon)
                last_layer._w3_down_slot = n_down
                last_layer._w3_down_next_slot = 0
                norm_mod.forward = lambda x, residual=None: (x, residual)
                mega_down_set.add(last_idx)
                final_fused = 1
            # Tell w3_fused_decode which layers can safely emit single-launch per-g128 FP8
            # directly into the static MLP g128 buffers, and pre-allocate outside graph capture.
            from .w3_fused_decode import MLP_G128_STATE, get_mlp_g128_buffers
            MLP_G128_STATE["mega_down_layers"] = mega_down_set
            first_down_dev = layers[down_indices[0]].mlp.down_proj.w3_wk.device
            get_mlp_g128_buffers(first_down_dev)
            _get_scratch(first_down_dev)

        sys.stderr.write(
            f"[paiton_rdna4_opt.w3_rms_mega] bound mid={n_mid} down={n_down} final={final_fused} total={n_mid + n_down + final_fused} "
            f"(fuse_mid={fuse_mid} fuse_down={fuse_down} gdn_fused_norm_quant={n_gdn_fused})\n"
        )
        sys.stderr.flush()

    # Replace Paiton's layer-forward template and after_install entry point.
    pw3._w3a4_stream_forward = _mega_w3a4_stream_forward
    pw3.after_install = _mega_after_install
    pw3._paiton_opt_w3_rms_mega = True
    sys.stderr.write("[paiton_rdna4_opt.w3_rms_mega] hooked paiton_w3_decode_adapter (127-site W3+Res+RMS+FWHT+FP8 megakernel)\n")
    sys.stderr.flush()
