"""Target-model non-W3 fused HIP ops and KV4 Split-KV tuning for Qwen3.8-27B decode.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks three non-W3 stages across the 64-layer target backbone: residual add +
GemmaRMSNorm + FWHT-128 + quant (K=5120), the 48 GDN recurrent layers during
speculative verification, and the 16 full-attention KV4 decode layers. Left
unoptimized, FWHT-128 leans on ds_bpermute/LDS, each GDN layer writes and
re-reads [M, 6144] BF16 through HBM between Conv1D, Lazy-GDN verify, and
gdn_norm_quant, and KV4 decode graphs hardcode max_ctx=262144 so Paiton
launches 32 splits even at C4/C8 (creating heavy FP32 combine traffic).

Installed hooks:
  1. hook_w3_rot_rms_fast (c5_rot_add_rms_quant.so): VALU-only butterfly
     FWHT-128 + residual add + GemmaRMSNorm + FP8/INT4 quant (including
     W3Rot-SB mode=129 a4m-ifold quantized scales) in one kernel.
  2. hook_gdn_verify_fast (c5_gdn_verify_single.so): 1-pass 4-row packed-FP16
     fused Conv1D + Lazy-GDN verify + head-128 norm-quant feeding a static
     per-head FP8 buffer straight into c5_w3_rms_mega, eliminating 48
     gdn_norm_quant launches and their BF16 HBM round-trips.
  3. hook_kv4_split_tune: caps PDK r8 KV4 splits by batch size (B=1 ->
     max_ctx=256, B=2..4 -> max_ctx=128, B=5..8 -> max_ctx=64), trimming
     FP32 partial-combine overhead across 1K-64K contexts without touching prefill.
"""
import ctypes as C
from functools import wraps
import os
import sys

import torch


# Lazy singleton handles for the two custom HIP shared objects used here.
_ROT_RMS_LIB = None
_GDN_VF_LIB = None

# Shared handshake state for zero-launch fused gdn_verify + gdn_norm_quant -> w3_rms_mega_g128.
# Protocol across the 48 GDN layers during HIP graph capture:
#   1. w3_rms_mega._mega_after_install maps each layer's conv1d weight ptr ->
#      (norm_weight_ptr, norm_eps, device) in conv_w_to_norm and sets enabled=True.
#   2. _FastGdnVerifyLibProxy runs rdna4_gdn_verify_single_fused_quant, writing
#      per-head FP8 directly to static (q_buf, qs_buf) with 0 writes to core_attn_out,
#      and records (last_o_ptr, last_z_ptr).
#   3. The downstream gdn_norm_quant hook matches (last_o_ptr, last_z_ptr), skips
#      its own kernel launch, and sets armed_q_ptr/armed_sc_ptr so w3_rms_mega
#      reads straight from (q_buf, qs_buf) in its g128 W3 megakernel.
GDN_FUSED_STATE = {
    "enabled": False,
    "conv_w_to_norm": {},
    "buffers": {},
    "last_o_ptr": 0,
    "last_z_ptr": 0,
    "armed_q_ptr": 0,
    "armed_sc_ptr": 0,
    "logged_verify": False,
    "logged_bypass": False,
    "logged_mega": False,
}


def get_gdn_fused_buffers(device):
    # Static per-device handoff buffers for fused GDN verify -> w3_rms_mega_g128.
    # Must be pre-allocated outside HIP graph capture (done in w3_rms_mega) so
    # they stay in the persistent global allocator pool and are never aliased by
    # private graph capture pools.
    buf = GDN_FUSED_STATE["buffers"].get(device)
    if buf is None:
        # q_buf: [max_M=64, H*V=48*128=6144] FP8 quantized GDN outputs.
        q_buf = torch.zeros((64, 6144), dtype=torch.float8_e4m3fn, device=device)
        # qs_buf: [H=48, max_M=64] per-head FP32 dequant scales (head-major layout).
        qs_buf = torch.zeros((48, 64), dtype=torch.float32, device=device)
        # xs_ones: unit row-scale vector so g128 megakernel can multiply uniformly.
        xs_ones = torch.ones((64,), dtype=torch.float32, device=device)
        buf = (q_buf, qs_buf, xs_ones)
        GDN_FUSED_STATE["buffers"][device] = buf
    return buf


def _find_so(filename):
    # Locate compiled HIP shared objects in repo-local engine/bin or container /opt/engine/bin.
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), "bin", filename),
        os.path.join("/opt/engine/bin", filename),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _load_rot_rms_lib():
    global _ROT_RMS_LIB
    if _ROT_RMS_LIB is not None:
        return _ROT_RMS_LIB
    so = _find_so("c5_rot_add_rms_quant.so")
    if not so:
        return None
    # Load with RTLD_LOCAL to keep HIP kernel symbols isolated per shared library.
    lib = C.CDLL(so, mode=C.RTLD_LOCAL)
    V, I, F = C.c_void_p, C.c_int, C.c_float
    # Common C signature for all three variants:
    #   int fn(const bf16* y, const bf16* residual, const bf16* weight, float eps,
    #          void* q_out, void* scale_out, bf16* residual_out,
    #          int M, int K, int waves, hipStream_t stream)
    lib.rdna4_rot_add_rms_quant_fp8.argtypes = [V, V, V, F, V, V, V, I, I, I, V]
    lib.rdna4_rot_add_rms_quant_fp8.restype = I
    # Standard W3A4 INT4 rotated quant (mode=128) for M>=16.
    if hasattr(lib, "rdna4_rot_add_rms_quant_i4"):
        lib.rdna4_rot_add_rms_quant_i4.argtypes = [V, V, V, F, V, V, V, I, I, I, V]
        lib.rdna4_rot_add_rms_quant_i4.restype = I
    # W3Rot-SB INT4 rotated quant with a4m-ifold quantized scales (mode=129).
    if hasattr(lib, "rdna4_rot_add_rms_quant_i4_sb"):
        lib.rdna4_rot_add_rms_quant_i4_sb.argtypes = [V, V, V, F, V, V, V, I, I, I, V]
        lib.rdna4_rot_add_rms_quant_i4_sb.restype = I
    _ROT_RMS_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.target_fused] loaded {so}\n")
    sys.stderr.flush()
    return lib


def hook_w3_rot_rms_fast(module):
    """Replace 128x/step paiton_w3_rot_add_rms_quant (mode=0 FP8, M<=64, K=5120) with
    our 100% VALU permlane uint4 FWHT-128 kernel (26 VGPRs, 0 spills, 128B LDS, 0 ds_bpermute).
    """
    # Respect explicit opt-in flag, idempotency guard, and upstream symbol availability.
    if os.environ.get("PAITON_OPT_ROT_RMS_FAST", "0") != "1":
        return
    if getattr(module, "_paiton_opt_rot_rms_fast", False):
        return
    if not hasattr(module, "add_rms_rot_quant_impl"):
        return
    lib = _load_rot_rms_lib()
    if lib is None:
        return
    orig_fn = module.add_rms_rot_quant_impl
    calls = [0]

    # INT4 fast paths (standard mode=128 and W3Rot-SB mode=129) default on once
    # ROT_RMS_FAST is enabled, and can be disabled independently for A/B checks.
    has_i4 = hasattr(lib, "rdna4_rot_add_rms_quant_i4") and os.environ.get("PAITON_OPT_ROT_RMS_I4_FAST", "1") == "1"
    has_i4_sb = hasattr(lib, "rdna4_rot_add_rms_quant_i4_sb") and os.environ.get("PAITON_OPT_ROT_RMS_I4_FAST", "1") == "1"
    # Detect whether this Paiton r8 build supports the W3Rot-SB `sb` kwarg API.
    has_sb_api = hasattr(module, "W3SB_A4M_MODE")
    i4_calls = [0]

    @wraps(orig_fn)
    def _fast_add_rms_rot_quant_impl(y, residual, weight, eps, force_fp8=False, sb=False):
        M, K = int(y.shape[0]), int(y.shape[1])
        # Query stock Paiton's mode policy: 0=FP8, 128=W3A4 INT4, 129=W3Rot-SB INT4.
        mode = 0 if force_fp8 else (module.rot_mode(M, sb) if has_sb_api else module.rot_mode(M))
        # Our VALU FWHT-128 kernel is specialized for Qwen3.8-27B hidden_size K=5120.
        if K == 5120 and residual.shape == y.shape and weight.shape == (K,):
            # Path 1: Decode FP8 path (M=1..64, mode=0).
            if 1 <= M <= 64 and mode == 0:
                y_c = y if y.is_contiguous() else y.contiguous()
                r_c = residual if residual.is_contiguous() else residual.contiguous()
                # Vectorized 128-bit (uint4) BF16 loads require 16-byte pointer alignment.
                if (
                    y_c.dtype == torch.bfloat16
                    and r_c.dtype == torch.bfloat16
                    and weight.dtype == torch.bfloat16
                    and weight.is_contiguous()
                    and y_c.data_ptr() % 16 == 0
                    and r_c.data_ptr() % 16 == 0
                    and weight.data_ptr() % 16 == 0
                ):
                    q, s = module.rot_outputs(M, K, y_c, sb) if has_sb_api else module.rot_outputs(M, K, y_c)
                    ro = torch.empty((M, K), dtype=r_c.dtype, device=y_c.device)
                    # Use 20 waves/WG for M<=32 (1 wave per 256 elems along K=5120)
                    # and 10 waves/WG for M=33..64 to keep multi-row CU occupancy high.
                    waves = 20 if M <= 32 else 10
                    stream = torch.cuda.current_stream(y_c.device).cuda_stream
                    module.check(
                        lib.rdna4_rot_add_rms_quant_fp8(
                            y_c.data_ptr(), r_c.data_ptr(), weight.data_ptr(), float(eps),
                            q.data_ptr(), s.data_ptr(), ro.data_ptr(),
                            M, K, waves, stream,
                        ),
                        f"rdna4_rot_add_rms_quant_fp8 M={M}",
                    )
                    # Mirror stock Paiton's producer telemetry counters so runtime audits match.
                    prod = module.STATS["a4"]["producer"]
                    if force_fp8:
                        prod["a8_site"] = prod.get("a8_site", 0) + 1
                    else:
                        prod["a8"] += 1
                    prod["captured"] += 1 if module.capturing() else 0
                    calls[0] += 1
                    if calls[0] == 1:
                        sys.stderr.write(
                            f"[paiton_rdna4_opt.target_fused] FIRST LIVE rdna4_rot_add_rms_quant_fp8 M={M} waves={waves}\n"
                        )
                        sys.stderr.flush()
                    return (q, s, ro)
            # Path 2: W3A4 / W3Rot-SB INT4 path (M>=16, including prefill chunks and larger decode batches).
            elif ((has_i4 and mode == 128) or (has_i4_sb and mode == 129)) and M >= 16:
                y_c = y if y.is_contiguous() else y.contiguous()
                r_c = residual if residual.is_contiguous() else residual.contiguous()
                if (
                    y_c.dtype == torch.bfloat16
                    and r_c.dtype == torch.bfloat16
                    and weight.dtype == torch.bfloat16
                    and weight.is_contiguous()
                    and y_c.data_ptr() % 16 == 0
                    and r_c.data_ptr() % 16 == 0
                    and weight.data_ptr() % 16 == 0
                ):
                    q, s = module.rot_outputs(M, K, y_c, sb) if has_sb_api else module.rot_outputs(M, K, y_c)
                    ro = torch.empty((M, K), dtype=r_c.dtype, device=y_c.device)
                    waves = 20
                    stream = torch.cuda.current_stream(y_c.device).cuda_stream
                    # Mode 129 writes W3Rot-SB a4m-ifold quantized scales; mode 128 writes standard Xa/Xs.
                    fn = lib.rdna4_rot_add_rms_quant_i4_sb if mode == 129 else lib.rdna4_rot_add_rms_quant_i4
                    module.check(
                        fn(
                            y_c.data_ptr(), r_c.data_ptr(), weight.data_ptr(), float(eps),
                            q.data_ptr(), s.data_ptr(), ro.data_ptr(),
                            M, K, waves, stream,
                        ),
                        f"rdna4_rot_add_rms_quant_i4(mode={mode}) M={M}",
                    )
                    prod = module.STATS["a4"]["producer"]
                    prod["a4"] += 1
                    prod["captured"] += 1 if module.capturing() else 0
                    i4_calls[0] += 1
                    if i4_calls[0] == 1:
                        sys.stderr.write(
                            f"[paiton_rdna4_opt.target_fused] FIRST LIVE rdna4_rot_add_rms_quant_i4(mode={mode}) M={M} waves={waves}\n"
                        )
                        sys.stderr.flush()
                    return (q, s, ro)
        # Fallback to stock Paiton for unsupported K, dtypes, unaligned inputs, or other modes.
        if has_sb_api:
            return orig_fn(y, residual, weight, eps, force_fp8=force_fp8, sb=sb)
        return orig_fn(y, residual, weight, eps, force_fp8=force_fp8)

    module.add_rms_rot_quant_impl = _fast_add_rms_rot_quant_impl
    module._paiton_opt_rot_rms_fast = True
    sys.stderr.write("[paiton_rdna4_opt.target_fused] hooked paiton_w3_decode_adapter.add_rms_rot_quant_impl (VALU uint4 FWHT-128)\n")
    sys.stderr.flush()


def _load_gdn_verify_lib():
    global _GDN_VF_LIB
    if _GDN_VF_LIB is not None:
        return _GDN_VF_LIB
    so = _find_so("c5_gdn_verify_single.so")
    if not so:
        return None
    lib = C.CDLL(so, mode=C.RTLD_LOCAL)
    V, L, I, F = C.c_void_p, C.c_int64, C.c_int, C.c_float
    # Standard 1-pass fused Conv1D + Lazy-GDN verify writing BF16 core_attn_out (31 args):
    #   (x, x_stride, conv_w, conv_bias,
    #    conv_state, cs_s0, cs_s2, state_len_max,
    #    conv_idx, cidx_stride, num_acc, cu_seqlens,
    #    a, b, ab_stride,
    #    A_log, dt_bias,
    #    ssm_state, st_s0, st_s1,
    #    out_bf16, ssm_idx, sidx_stride,
    #    arrive_buf, num_seqs, H, Hg,
    #    scale, sp_thresh, variant, stream)
    lib.rdna4_gdn_verify_single.argtypes = [
        V, L, V, V,
        V, L, L, I,
        V, L, V, V,
        V, V, L,
        V, V,
        V, L, L,
        V, V, L,
        V, I, I, I,
        F, F, I, V,
    ]
    lib.rdna4_gdn_verify_single.restype = I
    # Fused Conv1D + Lazy-GDN verify + head-128 gated RMSNorm + FP8 quant (35 args):
    # replaces out_bf16 with (norm_w, norm_eps, q_buf_fp8, qs_buf_fp32) so BF16
    # core_attn_out is never materialized in HBM.
    if hasattr(lib, "rdna4_gdn_verify_single_fused_quant"):
        lib.rdna4_gdn_verify_single_fused_quant.argtypes = [
            V, L, V, V,
            V, L, L, I,
            V, L, V, V,
            V, V, L,
            V, V,
            V, L, L,
            V, F,
            V, V,
            V, L,
            V, I, I, I,
            F, F, I, V,
        ]
        lib.rdna4_gdn_verify_single_fused_quant.restype = I
    _GDN_VF_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.target_fused] loaded {so}\n")
    sys.stderr.flush()
    return lib


class _FastGdnVerifyLibProxy:
    """Drop-in proxy for paiton_gdn_verify_fused_adapter.LIB forwarding to rdna4_gdn_verify_single."""

    def __init__(self, orig_lib, fast_lib):
        self._orig = orig_lib
        self._fast = fast_lib
        self._calls = 0

    def __getattr__(self, name):
        # Forward any other symbol on stock paiton_gdn_verify_fused.so untouched.
        return getattr(self._orig, name)

    def paiton_gdn_verify_fused(
        self,
        x_ptr, x_stride, conv_w_ptr, conv_bias_ptr,
        cs_ptr, cs_s0, cs_s1, cs_s2, state_len_max,
        cidx_ptr, cidx_stride, num_acc_ptr, cu_ptr,
        a_ptr, b_ptr, ab_stride, a_is_bf16,
        alog_ptr, dtb_ptr,
        ssm_ptr, st_s0, st_s1,
        o_ptr, sidx_ptr, sidx_stride,
        unused_flag, arrive_ptr,
        num_seqs, H, Hg, K, V, W, max_query_len,
        scale, sp_thresh, stream,
    ):
        # Match Qwen3.8-27B GDN decode/verify geometry:
        #   - channel-contiguous conv state (cs_s1 == 1) and BF16 alpha/beta gates
        #   - 48 value heads (H=48), 16 key/query groups (Hg=16), K=V=128, conv width W=4
        #   - speculative decode verify window (1..8 tokens per seq, 1..8 concurrent seqs)
        if (
            cs_s1 == 1
            and a_is_bf16 == 1
            and H == 48 and Hg == 16 and K == 128 and V == 128 and W == 4
            and 1 <= max_query_len <= 8 and state_len_max >= 3
            and 1 <= num_seqs <= 8
        ):
            # Fused norm-quant path: only active inside HIP graph capture (where
            # static buffers and layer execution order are fixed) and when x points
            # into the merged [qkvz(16384) | ba(96)] buffer (x_stride == 16480) so
            # the kernel can read the z gate directly at x_ptr + 10240 BF16 elements.
            if (
                GDN_FUSED_STATE["enabled"]
                and x_stride == 16480
                and hasattr(self._fast, "rdna4_gdn_verify_single_fused_quant")
                and torch.cuda.is_current_stream_capturing()
            ):
                norm_info = GDN_FUSED_STATE["conv_w_to_norm"].get(conv_w_ptr)
                if norm_info is not None:
                    norm_w_ptr, norm_eps, dev = norm_info
                    q_buf, qs_buf, _ = get_gdn_fused_buffers(dev)
                    rc = self._fast.rdna4_gdn_verify_single_fused_quant(
                        x_ptr, x_stride, conv_w_ptr, conv_bias_ptr,
                        cs_ptr, cs_s0, cs_s2, state_len_max,
                        cidx_ptr, cidx_stride, num_acc_ptr, cu_ptr,
                        a_ptr, b_ptr, ab_stride,
                        alog_ptr, dtb_ptr,
                        ssm_ptr, st_s0, st_s1,
                        norm_w_ptr, float(norm_eps),
                        q_buf.data_ptr(), qs_buf.data_ptr(),
                        sidx_ptr, sidx_stride,
                        arrive_ptr, num_seqs, H, Hg,
                        float(scale), float(sp_thresh), 0, stream,
                    )
                    if rc == 0:
                        # Record output & z-gate addresses for the downstream
                        # gdn_norm_quant bypass handshake. In merged qkvz, q(2048) +
                        # k(2048) + v(6144) = 10240 BF16 elements (20480 bytes) before z.
                        GDN_FUSED_STATE["last_o_ptr"] = o_ptr
                        GDN_FUSED_STATE["last_z_ptr"] = x_ptr + 10240 * 2
                        if not GDN_FUSED_STATE["logged_verify"]:
                            GDN_FUSED_STATE["logged_verify"] = True
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.target_fused] FIRST LIVE fused rdna4_gdn_verify_single_fused_quant "
                                f"(num_seqs={num_seqs}, h_vt1_16w_fused, 0 core_attn_out writes!)\n"
                            )
                            sys.stderr.flush()
                        return 0
            # Non-fused fast path (eager execution or unmapped layer): clear any stale
            # handshake pointers so downstream gdn_norm_quant runs normally on core_attn_out.
            GDN_FUSED_STATE["last_o_ptr"] = 0
            GDN_FUSED_STATE["last_z_ptr"] = 0
            rc = self._fast.rdna4_gdn_verify_single(
                x_ptr, x_stride, conv_w_ptr, conv_bias_ptr,
                cs_ptr, cs_s0, cs_s2, state_len_max,
                cidx_ptr, cidx_stride, num_acc_ptr, cu_ptr,
                a_ptr, b_ptr, ab_stride,
                alog_ptr, dtb_ptr,
                ssm_ptr, st_s0, st_s1,
                o_ptr, sidx_ptr, sidx_stride,
                arrive_ptr, num_seqs, H, Hg,
                float(scale), float(sp_thresh), -1, stream,
            )
            self._calls += 1
            if self._calls == 1:
                sys.stderr.write(
                    f"[paiton_rdna4_opt.target_fused] FIRST LIVE rdna4_gdn_verify_single "
                    f"(num_seqs={num_seqs}, HW16 uint4 NT + HG3)\n"
                )
                sys.stderr.flush()
            return rc
        # Shape outside our specialized Qwen3.8-27B verify kernel: delegate to stock Paiton.
        return self._orig.paiton_gdn_verify_fused(
            x_ptr, x_stride, conv_w_ptr, conv_bias_ptr,
            cs_ptr, cs_s0, cs_s1, cs_s2, state_len_max,
            cidx_ptr, cidx_stride, num_acc_ptr, cu_ptr,
            a_ptr, b_ptr, ab_stride, a_is_bf16,
            alog_ptr, dtb_ptr,
            ssm_ptr, st_s0, st_s1,
            o_ptr, sidx_ptr, sidx_stride,
            unused_flag, arrive_ptr,
            num_seqs, H, Hg, K, V, W, max_query_len,
            scale, sp_thresh, stream,
        )


def hook_gdn_verify_fast(module):
    """Replace paiton_gdn_verify_fused.so kernel with our Half-Wave16 uint4 NT + HG3 kernel."""
    if os.environ.get("PAITON_OPT_GDN_VERIFY_FAST", "0") != "1":
        return
    if getattr(module, "_paiton_opt_gdn_verify_fast", False):
        return
    fast_lib = _load_gdn_verify_lib()
    if fast_lib is None:
        return
    # Wrap LIB immediately if already loaded, and also wrap load() for lazy initialization.
    if getattr(module, "LIB", None) is not None and not isinstance(module.LIB, _FastGdnVerifyLibProxy):
        module.LIB = _FastGdnVerifyLibProxy(module.LIB, fast_lib)
    if hasattr(module, "load"):
        orig_load = module.load

        @wraps(orig_load)
        def _wrapped_load():
            res = orig_load()
            if getattr(module, "LIB", None) is not None and not isinstance(module.LIB, _FastGdnVerifyLibProxy):
                module.LIB = _FastGdnVerifyLibProxy(module.LIB, fast_lib)
            return res

        module.load = _wrapped_load
    module._paiton_opt_gdn_verify_fast = True
    sys.stderr.write("[paiton_rdna4_opt.target_fused] hooked paiton_gdn_verify_fused_adapter (HW16 uint4 NT + HG3)\n")
    sys.stderr.flush()


def hook_kv4_split_tune(module):
    """Tune PDK KV4 decode split-KV hint (max_ctx) by batch size.

    Default build_for_cudagraph_capture passes max_ctx=262144 for all B, forcing
    over-splitting and redundant FP32 partial-combine HBM traffic on r8's kv4.so
    (kv4t-decode-iu8-kpre-klds3-gprev-wkldsk-law1). Verified cos=0.9999998 across
    1K-64K context:
      - B==1   : cap max_ctx=256 (-0.07 to -0.34 ms/step vs auto)
      - 2<=B<=4: cap max_ctx=128 (-0.11 to -0.29 ms/step vs 64)
      - B>=5   : cap max_ctx=64
    Prefill (q_len > 16) is completely untouched.
    """
    if os.environ.get("PAITON_OPT_KV4_SPLIT_TUNE", "1") != "1":
        return
    if getattr(module, "_paiton_opt_kv4_split_tune", False):
        return

    def _wrap_entry():
        # Paiton's kv4 adapter populates module.ENTRY["decode"] inside load().
        dec = module.ENTRY.get("decode")
        if dec is None or getattr(dec, "_paiton_opt_split_tuned", False):
            return
        calls = [0]

        # Batch-dependent max_ctx caps control how many KV splits kv4.so launches:
        # at higher concurrency (B=5..8), sequences * heads already fill RDNA4 CUs,
        # so fewer splits avoid FP32 partial-combine HBM traffic.
        b1_cap = int(os.environ.get("PAITON_OPT_KV4_B1_MAXCTX", "256"))
        b2_cap = int(os.environ.get("PAITON_OPT_KV4_B2_MAXCTX", "128"))
        b5_cap = int(os.environ.get("PAITON_OPT_KV4_B5_MAXCTX", "64"))

        def _tuned_decode(args_ref, stream):
            # args_ref is a ctypes.byref(struct) passed to kv4.so; ._obj exposes
            # the mutable Python ctypes Structure in place before the C call.
            a = args_ref._obj
            # Only cap decode / speculative verify steps (q_len <= 16); never alter prefill.
            if a.q_len <= 16:
                if a.num_seqs == 1 and b1_cap > 0 and a.max_ctx > b1_cap:
                    a.max_ctx = b1_cap
                elif 2 <= a.num_seqs <= 4 and a.max_ctx > b2_cap:
                    a.max_ctx = b2_cap
                elif a.num_seqs >= 5 and a.max_ctx > b5_cap:
                    a.max_ctx = b5_cap
                calls[0] += 1
                if calls[0] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.target_fused] FIRST LIVE kv4_split_tune "
                        f"B={a.num_seqs} q_len={a.q_len} max_ctx={a.max_ctx}\n"
                    )
                    sys.stderr.flush()
            return dec(args_ref, stream)

        _tuned_decode._paiton_opt_split_tuned = True
        module.ENTRY["decode"] = _tuned_decode

    # Wrap immediately if ENTRY["decode"] already exists, and re-wrap after load().
    _wrap_entry()
    if hasattr(module, "load"):
        orig_load = module.load

        @wraps(orig_load)
        def _wrapped_load(*args, **kwargs):
            res = orig_load(*args, **kwargs)
            _wrap_entry()
            return res

        module.load = _wrapped_load

    module._paiton_opt_kv4_split_tune = True
    b1_c = os.environ.get("PAITON_OPT_KV4_B1_MAXCTX", "256")
    b2_c = os.environ.get("PAITON_OPT_KV4_B2_MAXCTX", "128")
    b5_c = os.environ.get("PAITON_OPT_KV4_B5_MAXCTX", "64")
    sys.stderr.write(f"[paiton_rdna4_opt.target_fused] hooked paiton_kv4_adapter (B1->max_ctx={b1_c}, B2-4->max_ctx={b2_c}, B5-8->max_ctx={b5_c})\n")
    sys.stderr.flush()
