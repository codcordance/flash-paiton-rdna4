"""Fused RDNA4 HIP ops and layer-level megakernels for the DFlash2 drafter.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks the 5-layer DFlash2 speculative drafter forward pass (context KV
projection, grouped conv, QKV + QK-Norm + M-RoPE + FP8 KV scatter, O-proj +
residual + RMSNorm, MLP gate/up + SiLU*mul + down_proj + residual + RMSNorm,
and CandidateSelector edge scoring). By default, DFlash2 keeps its 10 grouped
conv kernel_projection layers ([1280, 5120]) and 5-layer context KV projection
([10240, 5120]) in BF16 (236 MB VRAM, ~1.25 ms/step in rocBLAS) and runs each
norm, conv, RoPE, KV cache scatter, residual add, SiLU, quant, and edge-score
stage as separate eager or Triton launches with BF16 HBM round-trips.

Registers torch.library custom ops (with register_fake for full torch.compile
and HIP-graph compatibility) backed by c4_dflash2_fused_ops.so,
c4_nf4_w4a16_fused_kv.so, c4_dflash_kv_scatter.so, c4_nf4_gate_up_silu.so, and
c4_dflash2_mega.so:
  1. Packs kernel_projection (10x) and _fused_kv_weight (sliced directly from
     qkv_proj without the default torch.eye(5120) startup matmul) into NF4-A8
     or exact-BF16 W4A16, freeing ~175 MB VRAM for KV cache and saving ~0.9 ms/step.
  2. Fuses grouped conv (20x/step -> 9 us), INT8 codebook edge scoring (17 us),
     QKV + QK-Norm + M-RoPE + KV scatter, O-proj + conv + residual + RMSNorm,
     and MLP gate/up + SiLU*mul + down_proj + conv + residual + RMSNorm.
"""
import ctypes as C
from functools import wraps
import os
from pathlib import Path
import sys

import torch

# Module-level library handles, static HIP-graph-safe scratch caches, INT8
# codebook registry (keyed by dummy predecessor_codebook.data_ptr()), and live
# call counters for first-call diagnostics.
_C4_LIB = None
_C4_W4A16_LIB = None
_C4_KV_SCATTER_LIB = None
_C4_MLP_FUSED_LIB = None
_C4_MEGA_LIB = None
_C2_LIB = None
_OPS_REGISTERED = False
_SCRATCH: dict = {}
_MLP_SCRATCH: dict = {}
_MEGA_SCRATCH: dict = {}
_CODEBOOK_INT8_REGISTRY: dict[int, tuple] = {}
_STATS = {"kernel_proj_packed": 0, "fused_kv_packed": 0, "conv_calls": 0, "score_calls": 0, "nf4_bf16_calls": 0, "w4a16_calls": 0, "kv_scatter_calls": 0, "mlp_fused_calls": 0, "qk_rope_calls": 0, "mega_qkv_calls": 0, "mega_oproj_calls": 0, "mega_down_calls": 0}
# Positive half of the 16-level FP8-exact symmetric NF4 codebook (matches
# dflash2_w4_draft.py and c4_nf4_w4a16_fused_kv.so / c2_nf4a8_wmma_draft.so).
_NF4_POS_FP8 = [0.375, 1.125, 1.875, 2.75, 3.75, 4.5, 6.0, 8.0]


# Locate a precompiled RDNA4 HIP shared library across repo, overlay, and
# container `/opt/engine/bin` paths.
def _find_so(filename: str) -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / "bin" / filename,
        here.parent / "bin" / filename,
        Path("/opt/engine/bin") / filename,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"{filename} not found in {[str(c) for c in candidates]}")


# Lazily load `c4_dflash2_fused_ops.so`: hosts the standalone RDNA4 HIP kernels
# for group-128 BF16->FP8 quant, 2-tap grouped conv (plain, +quant, +residual+RMSNorm,
# and Split-K=2 reduce+conv+RMSNorm), INT8 CandidateSelector edge scoring, and
# single-kernel QK-Norm + NeoX RoPE.
def _load_c4_lib():
    global _C4_LIB
    if _C4_LIB is not None:
        return _C4_LIB
    so = _find_so("c4_dflash2_fused_ops.so")
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I, L = C.c_void_p, C.c_int, C.c_int64
    lib.rdna4_bf16_to_fp8_g128.argtypes = [V, V, V, I, I, V]
    lib.rdna4_bf16_to_fp8_g128.restype = I
    lib.rdna4_grouped_conv_t2.argtypes = [V, V, V, V, I, I, I, L, L, L, V]
    lib.rdna4_grouped_conv_t2.restype = I
    if hasattr(lib, "rdna4_grouped_conv_t2_quant_g128"):
        lib.rdna4_grouped_conv_t2_quant_g128.argtypes = [V, V, V, V, V, I, I, I, L, L, L, V]
        lib.rdna4_grouped_conv_t2_quant_g128.restype = I
    if hasattr(lib, "rdna4_grouped_conv_t2_add_rms_5120"):
        lib.rdna4_grouped_conv_t2_add_rms_5120.argtypes = [V, V, V, V, V, V, V, I, I, C.c_float, L, L, L, V]
        lib.rdna4_grouped_conv_t2_add_rms_5120.restype = I
    if hasattr(lib, "rdna4_splitk2_reduce_conv_t2_add_rms_5120"):
        lib.rdna4_splitk2_reduce_conv_t2_add_rms_5120.argtypes = [V, V, V, V, V, V, V, I, I, C.c_float, L, L, V]
        lib.rdna4_splitk2_reduce_conv_t2_add_rms_5120.restype = I
    if hasattr(lib, "rdna4_score_edges_k16_r256_int8"):
        lib.rdna4_score_edges_k16_r256_int8.argtypes = [V, V, V, V, V, V, V, V, V, I, I, I, I, V]
        lib.rdna4_score_edges_k16_r256_int8.restype = I
    if hasattr(lib, "rdna4_dflash_qk_norm_rope"):
        lib.rdna4_dflash_qk_norm_rope.argtypes = [V, L, V, V, V, V, V, V, I, C.c_float, I, I, V]
        lib.rdna4_dflash_qk_norm_rope.restype = I
    _C4_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] loaded {so}\n")
    sys.stderr.flush()
    return lib


# Lazily load `c4_nf4_w4a16_fused_kv.so`: exact-BF16-activation x NF4-weight
# GEMM (plus Split-K variants for narrow N=1280 kernel_projection). Keeping
# activations in BF16 avoids FP8 activation quantization error under 100x
# channel outliers in `fused_kv` and `kernel_projection` (cos=0.999997).
def _load_c4_w4a16_lib():
    global _C4_W4A16_LIB
    if _C4_W4A16_LIB is not None:
        return _C4_W4A16_LIB
    so = _find_so("c4_nf4_w4a16_fused_kv.so")
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I = C.c_void_p, C.c_int
    lib.rdna4_nf4_w4a16_bf16_gemm.argtypes = [V, V, V, V, I, I, I, I, V]
    lib.rdna4_nf4_w4a16_bf16_gemm.restype = I
    if hasattr(lib, "rdna4_nf4_w4a16_bf16_splitk_gemm"):
        lib.rdna4_nf4_w4a16_bf16_splitk_gemm.argtypes = [V, V, V, V, V, I, I, I, I, I, V]
        lib.rdna4_nf4_w4a16_bf16_splitk_gemm.restype = I
    if hasattr(lib, "rdna4_nf4_w4a16_bf16_splitk_partials"):
        lib.rdna4_nf4_w4a16_bf16_splitk_partials.argtypes = [V, V, V, V, I, I, I, I, I, V]
        lib.rdna4_nf4_w4a16_bf16_splitk_partials.restype = I
    _C4_W4A16_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] loaded EXACT-BF16 W4A16 {so}\n")
    sys.stderr.flush()
    return lib


# Lazily load `c4_dflash_kv_scatter.so`: single-kernel K-RMSNorm + NeoX RoPE +
# 5-layer FP8 paged-KV scatter (plus a `_scaled` variant that folds rocBLAS FP8
# row/col rescaling directly into prefill KV scatter with zero extra HBM pass).
def _load_c4_kv_scatter_lib():
    global _C4_KV_SCATTER_LIB
    if _C4_KV_SCATTER_LIB is not None:
        return _C4_KV_SCATTER_LIB
    try:
        so = _find_so("c4_dflash_kv_scatter.so")
    except FileNotFoundError:
        return None
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I = C.c_void_p, C.c_int
    PU64, PI64 = C.POINTER(C.c_uint64), C.POINTER(C.c_int64)
    if hasattr(lib, "rdna4_dflash_kv_norm_rope_cache_ex"):
        lib.rdna4_dflash_kv_norm_rope_cache_ex.argtypes = [
            V, V, V, V,
            PU64, PU64, PU64, PU64, PU64,
            PI64, PI64, PI64, PI64, PI64, PI64,
            I, I, I, I, I, I, C.c_float, V,
        ]
        lib.rdna4_dflash_kv_norm_rope_cache_ex.restype = I
    if hasattr(lib, "rdna4_dflash_kv_norm_rope_cache_scaled"):
        lib.rdna4_dflash_kv_norm_rope_cache_scaled.argtypes = [
            V, V, V, V,
            V, V, C.c_float,
            PU64, PU64, PU64, PU64, PU64,
            PI64, PI64, PI64, PI64, PI64, PI64,
            I, I, I, I, I, I, C.c_float, V,
        ]
        lib.rdna4_dflash_kv_norm_rope_cache_scaled.restype = I
    _C4_KV_SCATTER_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] loaded FUSED KV norm+rope+scatter {so}\n")
    sys.stderr.flush()
    return lib


# Lazily load `c4_nf4_gate_up_silu.so`: fuses DFlash2's MLP gate_up NF4-A8 GEMM,
# SiLU(gate)*up activation, and BF16->FP8 g=128 requantization into one kernel
# so the [M, 34816] BF16 intermediate never touches HBM.
def _load_c4_mlp_fused_lib():
    global _C4_MLP_FUSED_LIB
    if _C4_MLP_FUSED_LIB is not None:
        return _C4_MLP_FUSED_LIB
    try:
        so = _find_so("c4_nf4_gate_up_silu.so")
    except FileNotFoundError:
        return None
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I = C.c_void_p, C.c_int
    lib.rdna4_nf4a8_gate_up_silu_fp8.argtypes = [V] * 6 + [I] * 3 + [V]
    lib.rdna4_nf4a8_gate_up_silu_fp8.restype = I
    _C4_MLP_FUSED_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] loaded FUSED MLP gate_up+silu+fp8 {so}\n")
    sys.stderr.flush()
    return lib


# Lazily load `c4_dflash2_mega.so`: layer-level RDNA4 megakernels that fuse
# GEMM + 2-tap grouped conv + residual add + cross-block cooperative RMSNorm
# (40 blocks synchronized via atomic arrival counters) and QKV + QK-Norm + RoPE.
def _load_c4_mega_lib():
    global _C4_MEGA_LIB
    if _C4_MEGA_LIB is not None:
        return _C4_MEGA_LIB
    try:
        so = _find_so("c4_dflash2_mega.so")
    except FileNotFoundError:
        return None
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I, L, F = C.c_void_p, C.c_int, C.c_int64, C.c_float
    lib.rdna4_nf4_w4a16_conv_t2_add_rms_5120.argtypes = [V] * 11 + [I, I, I, F, L, L, I, I, V]
    lib.rdna4_nf4_w4a16_conv_t2_add_rms_5120.restype = I
    lib.rdna4_nf4a8_conv_t2_add_rms_5120_mega40.argtypes = [V] * 12 + [I, I, I, F, L, L, I, I, V]
    lib.rdna4_nf4a8_conv_t2_add_rms_5120_mega40.restype = I
    lib.rdna4_nf4a8_qkv_qk_norm_rope.argtypes = [V] * 11 + [I, I, F, I, I, V]
    lib.rdna4_nf4a8_qkv_qk_norm_rope.restype = I
    if hasattr(lib, "rdna4_splitk_reduce_conv_t2_quant_g128"):
        lib.rdna4_splitk_reduce_conv_t2_quant_g128.argtypes = [V] * 7 + [I, I, I, L, V]
        lib.rdna4_splitk_reduce_conv_t2_quant_g128.restype = I
    _C4_MEGA_LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] loaded DFlash2 megakernels {so}\n")
    sys.stderr.flush()
    return lib


# Allocate persistent per-device scratch for the 40-block cooperative RMSNorm
# megakernels (`ssq_part` holds per-block partial sum-of-squares; `arrive_oproj`
# and `arrive_down` hold per-layer atomic arrival barriers cycled across slots
# so consecutive layers never need a separate zeroing memset inside HIP graphs).
def _get_mega_scratch(device):
    buf = _MEGA_SCRATCH.get(device)
    if buf is None:
        ssq_part = torch.empty((64, 40), dtype=torch.float32, device=device)
        arrive_oproj = torch.zeros((16,), dtype=torch.int32, device=device)
        arrive_down = torch.zeros((16,), dtype=torch.int32, device=device)
        buf = (ssq_part, arrive_oproj, arrive_down)
        _MEGA_SCRATCH[device] = buf
    return buf


# Allocate persistent per-device FP8 g=128 activation scratch for fused
# conv->QKV (`qx`, `asx` for D=5120) and fused gate_up+SiLU->down (`qh`, `ash`
# for H=17408), keeping pointers constant across HIP graph capture/replay.
def _get_mlp_scratch(device):
    buf = _MLP_SCRATCH.get(device)
    if buf is None:
        qx = torch.empty((64, 5120), dtype=torch.uint8, device=device)
        asx = torch.empty((64, 40), dtype=torch.float32, device=device)
        qh = torch.empty((64, 17408), dtype=torch.uint8, device=device)
        ash = torch.empty((64, 136), dtype=torch.float32, device=device)
        buf = (qx, asx, qh, ash)
        _MLP_SCRATCH[device] = buf
    return buf


# Lazily load `c2_nf4a8_wmma_draft.so` for fallback/Split-K=2 NF4-A8 GEMMs.
def _load_c2_lib():
    global _C2_LIB
    if _C2_LIB is not None:
        return _C2_LIB
    so = _find_so("c2_nf4a8_wmma_draft.so")
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I = C.c_void_p, C.c_int
    lib.rdna4_nf4a8_gemm.argtypes = [V, V, V, V, V, I, I, I, I, I, I, I, V]
    lib.rdna4_nf4a8_gemm.restype = I
    if hasattr(lib, "rdna4_nf4a8_gemm_splitk2_partials"):
        lib.rdna4_nf4a8_gemm_splitk2_partials.argtypes = [V, V, V, V, V, I, I, I, V]
        lib.rdna4_nf4a8_gemm_splitk2_partials.restype = I
    _C2_LIB = lib
    return lib


# Allocate persistent Split-K FP32 partials scratch for N=1280 kernel_projection
# (sk=4 or up to 8, M<=64), eliminating per-step allocations inside HIP graphs.
def _get_scratch(device):
    buf = _SCRATCH.get(device)
    if buf is None:
        # Static CUDA-graph-safe Split-K partials scratch for M <= 64, max N_splitk = 1280, max sk = 8
        partials = torch.empty((8, 64, 1280), dtype=torch.float32, device=device)
        _SCRATCH[device] = partials
        buf = partials
    return buf


# Load-time GPU repacker for BF16 DFlash2 weights (`kernel_projection` [1280, 5120]):
# quantizes BF16 weights into the exact same MSE-clipped 4-bit NF4-FP8 g=128
# WMMA layout as `dflash2_w4_draft._pack_nf4a8_g128`, shrinking 10x BF16
# kernel_projection tensors from 131 MB -> ~34 MB (+97 MB freed VRAM) while
# keeping exact BF16 activations via W4A16.
@torch.no_grad()
def _pack_bf16_to_nf4(w_bf16: torch.Tensor):
    dev = w_bf16.device
    n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    ng = k // 128
    w_f32 = w_bf16.float().reshape(n, ng, 128)
    pos_cb = torch.tensor(_NF4_POS_FP8, dtype=torch.float32, device=dev)
    cb = torch.cat([pos_cb, -pos_cb])
    mids = 0.5 * (pos_cb[:-1] + pos_cb[1:])
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    abs_wg = w_f32.abs()
    sgn_bit = (w_f32 < 0).to(torch.uint8) << 3
    best_err = torch.full((n, ng, 1), 1e30, device=dev)
    best_q = torch.empty((n, ng, 128), dtype=torch.uint8, device=dev)
    best_sc = (amax / 8.0).clamp_min(1e-8)
    # Per-group clipping search minimizes L2 error against BF16 reference.
    for alpha in (1.0, 0.94, 0.88, 0.82, 0.76):
        sc = (alpha * amax / 8.0).clamp_min(1e-8)
        mag_idx = torch.bucketize(abs_wg / sc, mids).to(torch.uint8)
        q = mag_idx | sgn_bit
        err = ((cb[q.long()] * sc - w_f32) ** 2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
        best_sc = torch.where(better, sc, best_sc)
    # Pack BF16 scales as [N/16, ng, 16] uint16 and nibbles as [N/16, ng, 2, 32, 4]
    # int32 matching our RDNA4 WMMA tile load order.
    sw_bf16 = best_sc.squeeze(-1).to(torch.bfloat16)
    sw_u16 = sw_bf16.view(torch.uint16).view(n // 16, 16, ng).permute(0, 2, 1).contiguous()
    qv = best_q.view(n // 16, 16, ng, 2, 2, 2, 2, 8).to(torch.int32)
    shifts = torch.tensor([0, 8, 16, 24, 4, 12, 20, 28], device=dev, dtype=torch.int32)
    packed_u32 = (qv << shifts).sum(dim=-1).to(torch.int32)
    wq_u32 = packed_u32.permute(0, 2, 3, 5, 1, 4, 6).reshape(n // 16, ng, 2, 32, 4).contiguous()
    wq_deq = cb[best_q.long()] * sw_bf16.float().unsqueeze(-1)
    cos = torch.nn.functional.cosine_similarity(wq_deq.flatten(), w_f32.flatten(), dim=0).item()
    return wq_u32, sw_u16, cos


# Register all 8 DFlash2 custom ops under `torch.ops.paiton_rdna4.*` with
# `register_fake` meta implementations so torch.compile / Inductor and HIP
# graphs trace the entire 5-layer DFlash2 drafter without graph breaks.
def _ensure_ops_registered():
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    # Op 1: Exact-BF16-activation NF4-W4A16 linear (`kernel_projection` and
    # `fused_kv`). Uses Split-K=4 for narrow N<=1280 at decode M<=64 to quadruple
    # workgroup count across 64 CUs, and delegates M>64 prefill to FP8-WMMA.
    @torch.library.custom_op("paiton_rdna4::nf4_w4a16_bf16_linear", mutates_args=())
    def nf4_w4a16_bf16_linear(
        x: torch.Tensor, wq: torch.Tensor, sw: torch.Tensor, n: int, k: int
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, k).contiguous()
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape, n), dtype=torch.bfloat16, device=x2d.device)
        if M > 64 and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_FP8", "0") == "1":
            from .prefill_opt import nf4_prefill_fp8_linear
            out = nf4_prefill_fp8_linear(x2d, wq, sw, n, k)
            return out.view(*orig_shape, n)
        out = torch.empty((M, n), dtype=torch.bfloat16, device=x2d.device)
        lib = _load_c4_w4a16_lib()
        stream = torch.cuda.current_stream(x2d.device).cuda_stream
        # Narrow N<=1280 (kernel_projection: 1280x5120) only has 20 N-tiles;
        # Split-K=4 raises parallelism to 80 workgroups to saturate 64 CUs.
        if n <= 1280 and M <= 64 and k >= 2560 and hasattr(lib, "rdna4_nf4_w4a16_bf16_splitk_gemm"):
            partials = _get_scratch(x2d.device)
            waves, sk = 4, 4
            rc = lib.rdna4_nf4_w4a16_bf16_splitk_gemm(
                wq.data_ptr(), sw.data_ptr(), x2d.data_ptr(),
                partials.data_ptr(), out.data_ptr(),
                M, n, k, waves, sk, stream,
            )
            if rc != 0:
                raise RuntimeError(f"rdna4_nf4_w4a16_bf16_splitk_gemm failed rc={rc} M={M} N={n} K={k}")
            tag = f"w{waves}sk{sk}"
        else:
            waves = 4
            rc = lib.rdna4_nf4_w4a16_bf16_gemm(
                wq.data_ptr(), sw.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                M, n, k, waves, stream,
            )
            if rc != 0:
                raise RuntimeError(f"rdna4_nf4_w4a16_bf16_gemm failed rc={rc} M={M} N={n} K={k}")
            tag = f"w{waves}"
        _STATS["w4a16_calls"] += 1
        if _STATS["w4a16_calls"] == 1:
            sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE nf4_w4a16_bf16_linear M={M} N={n} K={k} {tag}\n")
            sys.stderr.flush()
        return out.view(*orig_shape, n)

    @nf4_w4a16_bf16_linear.register_fake
    def _(x, wq, sw, n, k):
        return torch.empty((*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device)

    # Op 2: Standalone 2-tap block-local grouped convolution (`DFlashGroupedConv`),
    # replacing stock PyTorch's multi-kernel pad/slice/einsum sequence with a
    # single ~9 us RDNA4 HIP kernel.
    @torch.library.custom_op("paiton_rdna4::grouped_conv_t2", mutates_args=())
    def grouped_conv_t2(
        h: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        M, D = int(h.shape[0]), int(h.shape[1])
        out = torch.empty((M, D), dtype=torch.bfloat16, device=h.device)
        if M == 0:
            return out
        if h.stride(1) != 1:
            h = h.contiguous()
        if delta.stride(2) != 1:
            delta = delta.contiguous()
        if not base.is_contiguous():
            base = base.contiguous()
        c4 = _load_c4_lib()
        stream = torch.cuda.current_stream(h.device).cuda_stream
        rc = c4.rdna4_grouped_conv_t2(
            h.data_ptr(), delta.data_ptr(), base.data_ptr(), out.data_ptr(),
            M, D, int(block_size), int(h.stride(0)), int(delta.stride(0)), int(delta.stride(1)), stream,
        )
        if rc != 0:
            raise RuntimeError(f"rdna4_grouped_conv_t2 failed rc={rc} M={M} D={D}")
        _STATS["conv_calls"] += 1
        if _STATS["conv_calls"] == 1:
            sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE grouped_conv_t2 M={M} D={D} bs={block_size}\n")
            sys.stderr.flush()
        return out

    @grouped_conv_t2.register_fake
    def _(h, delta, base, block_size):
        return torch.empty_like(h)

    # Op 3: Fused 2-tap grouped conv + residual add + RMSNorm (D=5120). Eliminates
    # two BF16 [M, 5120] HBM round-trips between `conv.finish()` and the next
    # sublayer's `RMSNorm(hidden_states, residual)`.
    @torch.library.custom_op("paiton_rdna4::grouped_conv_t2_add_rms_5120", mutates_args=())
    def grouped_conv_t2_add_rms_5120(
        h: torch.Tensor,
        delta: torch.Tensor,
        base: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        block_size: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M, D = int(h.shape[0]), int(h.shape[1])
        norm_out = torch.empty((M, D), dtype=torch.bfloat16, device=h.device)
        res_out = torch.empty((M, D), dtype=torch.bfloat16, device=h.device)
        if M == 0:
            return norm_out, res_out
        if h.stride(1) != 1:
            h = h.contiguous()
        if delta.stride(2) != 1:
            delta = delta.contiguous()
        if not base.is_contiguous():
            base = base.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        c4 = _load_c4_lib()
        stream = torch.cuda.current_stream(h.device).cuda_stream
        rc = c4.rdna4_grouped_conv_t2_add_rms_5120(
            h.data_ptr(), delta.data_ptr(), base.data_ptr(),
            residual.data_ptr(), weight.data_ptr(),
            norm_out.data_ptr(), res_out.data_ptr(),
            M, int(block_size), float(eps),
            int(h.stride(0)), int(delta.stride(0)), int(delta.stride(1)), stream,
        )
        if rc != 0:
            raise RuntimeError(f"rdna4_grouped_conv_t2_add_rms_5120 failed rc={rc} M={M} D={D}")
        return norm_out, res_out

    @grouped_conv_t2_add_rms_5120.register_fake
    def _(h, delta, base, residual, weight, block_size, eps):
        return torch.empty_like(h), torch.empty_like(h)

    # Op 4: Fused INT8 CandidateSelector pairwise edge scorer (K=16, rank R=256).
    # Replaces stock PyTorch's BF16 embedding gathers + batched matmul across
    # [V, 256] predecessor/successor codebooks with a single 17 us HIP kernel
    # reading row-wise INT8 codebooks (halving codebook HBM traffic + 125 MB VRAM).
    @torch.library.custom_op("paiton_rdna4::score_edges_k16_r256", mutates_args=())
    def score_edges_k16_r256(
        pred_t: torch.Tensor,
        succ_t: torch.Tensor,
        cand_ids: torch.Tensor,
        unary: torch.Tensor,
        hidden: torch.Tensor,
        anchor_ids: torch.Tensor,
    ) -> torch.Tensor:
        B, L, K = int(cand_ids.shape[0]), int(cand_ids.shape[1]), int(cand_ids.shape[2])
        is_fp32 = 1 if unary.dtype == torch.float32 else 0
        out_dtype = torch.float32 if is_fp32 else torch.bfloat16
        out = torch.empty((B, L, K, K), dtype=out_dtype, device=unary.device)
        if B == 0 or L == 0:
            return out
        cand_c = cand_ids.to(torch.int32).contiguous() if cand_ids.dtype != torch.int32 else cand_ids.contiguous()
        unary_c = unary.contiguous()
        hidden_c = hidden.contiguous()
        anchor_c = anchor_ids.to(torch.int32).contiguous() if anchor_ids.dtype != torch.int32 else anchor_ids.contiguous()
        V = int(pred_t.shape[0])
        c4 = _load_c4_lib()
        stream = torch.cuda.current_stream(unary.device).cuda_stream
        # Look up the INT8 codebook pair registered at load time by dummy ptr.
        cb_entry = _CODEBOOK_INT8_REGISTRY.get(pred_t.data_ptr())
        if cb_entry is None:
            raise RuntimeError(f"score_edges_k16_r256 missing INT8 codebook entry for ptr={pred_t.data_ptr()}")
        pred_i8, pred_sc, succ_i8, succ_sc, V_cb, _d1, _d2 = cb_entry
        rc = c4.rdna4_score_edges_k16_r256_int8(
            pred_i8.data_ptr(), pred_sc.data_ptr(),
            succ_i8.data_ptr(), succ_sc.data_ptr(),
            cand_c.data_ptr(), unary_c.data_ptr(), hidden_c.data_ptr(), anchor_c.data_ptr(),
            out.data_ptr(), B, L, V_cb, is_fp32, stream,
        )
        mode_s = "INT8"
        if rc != 0:
            raise RuntimeError(f"rdna4_score_edges_k16_r256_int8 failed rc={rc} B={B} L={L}")
        _STATS["score_calls"] += 1
        if _STATS["score_calls"] == 1:
            sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE score_edges_k16_r256 ({mode_s}) B={B} L={L} fp32={is_fp32}\n")
            sys.stderr.flush()
        return out

    @score_edges_k16_r256.register_fake
    def _(pred_t, succ_t, cand_ids, unary, hidden, anchor_ids):
        B, L, K = cand_ids.shape
        out_dtype = torch.float32 if unary.dtype == torch.float32 else torch.bfloat16
        return torch.empty((B, L, K, K), dtype=out_dtype, device=unary.device)

    # Op 5: Single-kernel QK-RMSNorm + NeoX RoPE for DFlash2 attention (32 Q
    # heads + 8 K heads, head_dim=128), replacing 4 separate vLLM norm/RoPE ops.
    @torch.library.custom_op("paiton_rdna4::dflash_qk_norm_rope", mutates_args=())
    def dflash_qk_norm_rope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = int(qkv.shape[0])
        dev = qkv.device
        q_out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
        k_out = torch.empty((M, 1024), dtype=torch.bfloat16, device=dev)
        if M == 0:
            return q_out, k_out
        pos_flat = positions.reshape(-1)
        if not pos_flat.is_contiguous():
            pos_flat = pos_flat.contiguous()
        pos_is_i64 = 1 if pos_flat.dtype == torch.int64 else 0
        cs_is_f32 = 1 if cos_sin_cache.dtype == torch.float32 else 0
        c4 = _load_c4_lib()
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = c4.rdna4_dflash_qk_norm_rope(
            qkv.data_ptr(), int(qkv.stride(0)),
            q_weight.data_ptr(), k_weight.data_ptr(),
            cos_sin_cache.data_ptr(), pos_flat.data_ptr(),
            q_out.data_ptr(), k_out.data_ptr(),
            M, float(eps), pos_is_i64, cs_is_f32, stream,
        )
        if rc != 0:
            raise RuntimeError(f"rdna4_dflash_qk_norm_rope failed rc={rc} M={M}")
        _STATS["qk_rope_calls"] += 1
        if _STATS["qk_rope_calls"] == 1:
            sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE dflash_qk_norm_rope M={M}\n")
            sys.stderr.flush()
        return q_out, k_out

    @dflash_qk_norm_rope.register_fake
    def _(qkv, q_weight, k_weight, cos_sin_cache, positions, eps):
        M = qkv.shape[0]
        dev = qkv.device
        return (
            torch.empty((M, 4096), dtype=torch.bfloat16, device=dev),
            torch.empty((M, 1024), dtype=torch.bfloat16, device=dev),
        )

    # Op 6: Layer-level attention-exit megakernel: fuses exact-BF16 W4A16 o_proj
    # (5120x4096) + 2-tap grouped conv + residual add + post_attention_layernorm
    # into ONE 40-block cooperative HIP launch at decode M<=32. Uses W4A16 (BF16
    # activations) because post-attention outputs carry sharp channel outliers
    # and skipping FP8 quant preserves accuracy and latency simultaneously.
    @torch.library.custom_op("paiton_rdna4::nf4_oproj_conv_t2_add_rms_5120", mutates_args=())
    def nf4_oproj_conv_t2_add_rms_5120(
        attn_out: torch.Tensor, w_o_dummy: torch.Tensor,
        delta: torch.Tensor, base: torch.Tensor,
        residual: torch.Tensor, norm_weight: torch.Tensor,
        block_size: int, eps: float, layer_idx: int, num_layers: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from . import dflash2_w4_draft as w4m
        entry = w4m._NF4_REGISTRY.get(w_o_dummy.data_ptr())
        if entry is None:
            raise RuntimeError("nf4_oproj_conv_t2_add_rms_5120 missing NF4 registry entry")
        wq, sw, N, K, _ = entry
        x2d = attn_out.reshape(-1, K)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = int(x2d.shape[0])
        dev = x2d.device
        norm_out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        res_out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if M == 0:
            return norm_out, res_out
        b_c = base if base.is_contiguous() else base.contiguous()
        r_c = residual if residual.is_contiguous() else residual.contiguous()
        w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        stream = torch.cuda.current_stream(dev).cuda_stream
        mega = _load_c4_mega_lib()
        # Fast decode path (M<=32): 1 cooperative 40-block kernel using rotating
        # per-layer arrival slot (`slot`, clearing `next_slot` for HIP-graph safety).
        if M <= 32 and mega is not None and layer_idx >= 0 and num_layers > 0:
            ssq_part, arrive_oproj, _ = _get_mega_scratch(dev)
            slot = layer_idx % num_layers
            next_slot = (layer_idx + 1) % num_layers
            rc = mega.rdna4_nf4_w4a16_conv_t2_add_rms_5120(
                wq.data_ptr(), sw.data_ptr(), x2d.data_ptr(),
                delta.data_ptr(), b_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(),
                norm_out.data_ptr(), res_out.data_ptr(),
                ssq_part.data_ptr(), arrive_oproj.data_ptr(),
                M, K, int(block_size), float(eps),
                int(delta.stride(0)), int(delta.stride(1)),
                slot, next_slot, stream,
            )
            if rc != 0:
                raise RuntimeError(f"rdna4_nf4_w4a16_conv_t2_add_rms_5120 failed rc={rc} M={M}")
            _STATS["mega_oproj_calls"] += 1
            if _STATS["mega_oproj_calls"] == 1:
                sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE nf4_oproj_conv_t2_add_rms_5120 (40-blk mega) M={M}\n")
                sys.stderr.flush()
            return norm_out, res_out
        # Fallback for M>32 (large decode batch or prefill): 2-kernel split
        # (prefill FP8 or W4A16 o_proj, followed by fused conv+add+RMSNorm).
        if M > 64 and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_FP8", "0") == "1":
            from .prefill_opt import nf4_prefill_fp8_linear
            h_tmp = nf4_prefill_fp8_linear(x2d, wq, sw, N, K)
        else:
            h_tmp = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            w4a16 = _load_c4_w4a16_lib()
            rc1 = w4a16.rdna4_nf4_w4a16_bf16_gemm(
                wq.data_ptr(), sw.data_ptr(), x2d.data_ptr(), h_tmp.data_ptr(),
                M, N, K, 5 if M <= 64 else 4, stream,
            )
            if rc1 != 0:
                raise RuntimeError(f"nf4_oproj_conv_t2_add_rms_5120 w4a16 fallback failed rc={rc1}")
        c4 = _load_c4_lib()
        rc2 = c4.rdna4_grouped_conv_t2_add_rms_5120(
            h_tmp.data_ptr(), delta.data_ptr(), b_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(),
            norm_out.data_ptr(), res_out.data_ptr(),
            M, int(block_size), float(eps),
            int(h_tmp.stride(0)), int(delta.stride(0)), int(delta.stride(1)), stream,
        )
        if rc2 != 0:
            raise RuntimeError(f"nf4_oproj_conv_t2_add_rms_5120 conv+rms fallback failed rc={rc2}")
        return norm_out, res_out

    @nf4_oproj_conv_t2_add_rms_5120.register_fake
    def _(attn_out, w_o_dummy, delta, base, residual, norm_weight, block_size, eps, layer_idx, num_layers):
        return torch.empty_like(residual), torch.empty_like(residual)

    # Op 7: Layer-level attention-entry megakernel pipeline: collapses
    # `attention_conv.kernel_projection` (W4A16 Split-K=4) + bias + input 2-tap
    # grouped conv + FP8 g=128 quant + `qkv_proj` (NF4-A8) + QK-RMSNorm + NeoX
    # RoPE into 3 back-to-back HIP kernels at M<=64 (zero intermediate BF16
    # [M, 5120] or [M, 6144] tensors written to HBM).
    @torch.library.custom_op("paiton_rdna4::nf4_kp_conv_qkv_qk_norm_rope", mutates_args=())
    def nf4_kp_conv_qkv_qk_norm_rope(
        x: torch.Tensor,
        kp_wq: torch.Tensor, kp_sw: torch.Tensor, kp_bias: torch.Tensor | None,
        base_in: torch.Tensor, block_size: int,
        w_qkv_dummy: torch.Tensor,
        q_weight: torch.Tensor, k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor, positions: torch.Tensor, eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from . import dflash2_w4_draft as w4m
        entry = w4m._NF4_REGISTRY.get(w_qkv_dummy.data_ptr())
        if entry is None:
            raise RuntimeError("nf4_kp_conv_qkv_qk_norm_rope missing NF4 registry entry")
        wq, sw, n_q, k_q, _ = entry
        x2d = x.reshape(-1, k_q)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = int(x2d.shape[0])
        dev = x2d.device
        q_out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
        k_out = torch.empty((M, 1024), dtype=torch.bfloat16, device=dev)
        v_out = torch.empty((M, 1024), dtype=torch.bfloat16, device=dev)
        cf_out = torch.empty((M, 2, 320), dtype=torch.bfloat16, device=dev)
        if M == 0:
            return q_out, k_out, v_out, cf_out
        b_c = base_in if base_in.is_contiguous() else base_in.contiguous()
        pos_flat = positions.reshape(-1)
        if not pos_flat.is_contiguous():
            pos_flat = pos_flat.contiguous()
        pos_is_i64 = 1 if pos_flat.dtype == torch.int64 else 0
        cs_is_f32 = 1 if cos_sin_cache.dtype == torch.float32 else 0
        stream = torch.cuda.current_stream(dev).cuda_stream
        mega = _load_c4_mega_lib()
        w4a16 = _load_c4_w4a16_lib()
        ng = k_q >> 7
        # Decode fast path (M<=64): run W4A16 Split-K partials -> fused reduce +
        # bias + conv + FP8 quant (also writing cf_out for o_proj) -> fused
        # NF4-A8 QKV + QK-Norm + NeoX RoPE.
        if (
            M <= 64
            and mega is not None
            and hasattr(w4a16, "rdna4_nf4_w4a16_bf16_splitk_gemm")
        ):
            partials = _get_scratch(dev)
            qx, asx, _, _ = _get_mlp_scratch(dev)
            if (
                M <= 64
                and hasattr(mega, "rdna4_splitk_reduce_conv_t2_quant_g128")
                and hasattr(w4a16, "rdna4_nf4_w4a16_bf16_splitk_partials")
            ):
                # Kernel 1: Split-K=4 W4A16 partials for kernel_projection [1280, 5120].
                rc_kp = w4a16.rdna4_nf4_w4a16_bf16_splitk_partials(
                    kp_wq.data_ptr(), kp_sw.data_ptr(), x2d.data_ptr(),
                    partials.data_ptr(), M, 1280, 5120, 4, 4, stream,
                )
                if rc_kp != 0:
                    raise RuntimeError(f"nf4_kp_conv_qkv splitk_partials failed rc={rc_kp}")
                bias_ptr = 0
                if kp_bias is not None:
                    kb_c = kp_bias if kp_bias.is_contiguous() else kp_bias.contiguous()
                    bias_ptr = kb_c.data_ptr()
                # Kernel 2: Reduce Split-K partials + bias, emit cf_out, apply
                # input grouped conv on x2d, and quantize straight to FP8 (qx, asx).
                rc_rc = mega.rdna4_splitk_reduce_conv_t2_quant_g128(
                    partials.data_ptr(), bias_ptr, x2d.data_ptr(), b_c.data_ptr(),
                    cf_out.data_ptr(), qx.data_ptr(), asx.data_ptr(),
                    M, 4, int(block_size), int(x2d.stride(0)), stream,
                )
                if rc_rc != 0:
                    raise RuntimeError(f"rdna4_splitk_reduce_conv_t2_quant_g128 failed rc={rc_rc}")
            else:
                # Compatibility path if splitk_reduce_conv_t2_quant_g128 is absent.
                cf_all = torch.empty((M, 1280), dtype=torch.bfloat16, device=dev)
                rc_kp = w4a16.rdna4_nf4_w4a16_bf16_splitk_gemm(
                    kp_wq.data_ptr(), kp_sw.data_ptr(), x2d.data_ptr(),
                    partials.data_ptr(), cf_all.data_ptr(), M, 1280, 5120, 4, 4, stream,
                )
                if rc_kp != 0:
                    raise RuntimeError(f"nf4_kp_conv_qkv splitk_gemm failed rc={rc_kp}")
                if kp_bias is not None:
                    cf_all = cf_all + kp_bias
                cf_v = cf_all.view(M, 2, 2, 320)
                cf_in = cf_v[:, 0]
                cf_out.copy_(cf_v[:, 1])
                c4 = _load_c4_lib()
                rc0 = c4.rdna4_grouped_conv_t2_quant_g128(
                    x2d.data_ptr(), cf_in.data_ptr(), b_c.data_ptr(), qx.data_ptr(), asx.data_ptr(),
                    M, k_q, int(block_size), int(x2d.stride(0)), int(cf_in.stride(0)), int(cf_in.stride(1)), stream,
                )
                if rc0 != 0:
                    raise RuntimeError(f"nf4_kp_conv_qkv conv_quant failed rc={rc0}")
            # Kernel 3: Fused NF4-A8 QKV GEMM + QK-RMSNorm + NeoX RoPE emitting
            # separate Q [M, 4096], K [M, 1024], and V [M, 1024] in registers.
            rc_qkv = mega.rdna4_nf4a8_qkv_qk_norm_rope(
                wq.data_ptr(), sw.data_ptr(), qx.data_ptr(), asx.data_ptr(),
                q_weight.data_ptr(), k_weight.data_ptr(),
                cos_sin_cache.data_ptr(), pos_flat.data_ptr(),
                q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(),
                M, k_q, float(eps), pos_is_i64, cs_is_f32, stream,
            )
            if rc_qkv != 0:
                raise RuntimeError(f"rdna4_nf4a8_qkv_qk_norm_rope failed rc={rc_qkv}")
            _STATS["mega_qkv_calls"] += 1
            if _STATS["mega_qkv_calls"] == 1:
                sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE nf4_kp_conv_qkv_qk_norm_rope (M={M})\n")
                sys.stderr.flush()
            return q_out, k_out, v_out, cf_out
        # M > 64 prefill fallback: allocates dynamic FP8 scratch sized to M and
        # uses high-throughput FP8 prefill GEMMs instead of decode megakernels.
        if M > 64 and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_FP8", "0") == "1":
            from .prefill_opt import nf4_prefill_fp8_linear
            cf_all = nf4_prefill_fp8_linear(x2d, kp_wq, kp_sw, 1280, 5120)
        else:
            cf_all = torch.empty((M, 1280), dtype=torch.bfloat16, device=dev)
            rc_kp = w4a16.rdna4_nf4_w4a16_bf16_gemm(
                kp_wq.data_ptr(), kp_sw.data_ptr(), x2d.data_ptr(), cf_all.data_ptr(),
                M, 1280, 5120, 4, stream,
            )
            if rc_kp != 0:
                raise RuntimeError(f"nf4_kp_conv_qkv fallback kp failed rc={rc_kp}")
        if kp_bias is not None:
            cf_all = cf_all + kp_bias
        cf_v = cf_all.view(M, 2, 2, 320)
        cf_in = cf_v[:, 0]
        cf_out.copy_(cf_v[:, 1])
        c4 = _load_c4_lib()
        c2 = _load_c2_lib()
        qx_t = torch.empty((M, k_q), dtype=torch.uint8, device=dev)
        asx_t = torch.empty((M, ng), dtype=torch.float32, device=dev)
        rc0 = c4.rdna4_grouped_conv_t2_quant_g128(
            x2d.data_ptr(), cf_in.data_ptr(), b_c.data_ptr(), qx_t.data_ptr(), asx_t.data_ptr(),
            M, k_q, int(block_size), int(x2d.stride(0)), int(cf_in.stride(0)), int(cf_in.stride(1)), stream,
        )
        if rc0 != 0:
            raise RuntimeError(f"nf4_kp_conv_qkv fallback conv failed rc={rc0}")
        qkv = torch.empty((M, n_q), dtype=torch.bfloat16, device=dev)
        rc1 = c2.rdna4_nf4a8_gemm(
            wq.data_ptr(), sw.data_ptr(), qx_t.data_ptr(), asx_t.data_ptr(), qkv.data_ptr(),
            M, n_q, k_q, k_q, ng, 1, 8 if M > 64 else 4, stream,
        )
        if rc1 != 0:
            raise RuntimeError(f"nf4_kp_conv_qkv fallback gemm failed rc={rc1}")
        rc2 = c4.rdna4_dflash_qk_norm_rope(
            qkv.data_ptr(), int(qkv.stride(0)),
            q_weight.data_ptr(), k_weight.data_ptr(),
            cos_sin_cache.data_ptr(), pos_flat.data_ptr(),
            q_out.data_ptr(), k_out.data_ptr(),
            M, float(eps), pos_is_i64, cs_is_f32, stream,
        )
        if rc2 != 0:
            raise RuntimeError(f"nf4_kp_conv_qkv fallback qk_rope failed rc={rc2}")
        return q_out, k_out, qkv[:, 5120:].contiguous(), cf_out

    @nf4_kp_conv_qkv_qk_norm_rope.register_fake
    def _(x, kp_wq, kp_sw, kp_bias, base_in, block_size, w_qkv_dummy, q_weight, k_weight, cos_sin_cache, positions, eps):
        M = x.reshape(-1, x.shape[-1]).shape[0]
        dev = x.device
        return (
            torch.empty((M, 4096), dtype=torch.bfloat16, device=dev),
            torch.empty((M, 1024), dtype=torch.bfloat16, device=dev),
            torch.empty((M, 1024), dtype=torch.bfloat16, device=dev),
            torch.empty((M, 2, 320), dtype=torch.bfloat16, device=dev),
        )

    # Op 8: Full MLP-block megakernel pipeline: collapses `mlp_conv.kernel_projection`
    # + input conv + FP8 quant -> `gate_up_proj` + SiLU*mul + FP8 quant ->
    # `down_proj` + output conv + residual add + NEXT layer's `input_layernorm`
    # (or final `model.norm`) into just 4 HIP launches at M<=32!
    @torch.library.custom_op("paiton_rdna4::nf4_kp_conv_mlp_down_conv_t2_add_rms_5120", mutates_args=())
    def nf4_kp_conv_mlp_down_conv_t2_add_rms_5120(
        x: torch.Tensor,
        kp_wq: torch.Tensor, kp_sw: torch.Tensor, kp_bias: torch.Tensor | None,
        base_in: torch.Tensor, base_out: torch.Tensor,
        residual: torch.Tensor, norm_weight: torch.Tensor,
        block_size: int, eps: float,
        w_gu_dummy: torch.Tensor, w_dn_dummy: torch.Tensor,
        h: int, k: int, layer_idx: int, num_layers: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from . import dflash2_w4_draft as w4m
        gu_entry = w4m._NF4_REGISTRY.get(w_gu_dummy.data_ptr())
        dn_entry = w4m._NF4_REGISTRY.get(w_dn_dummy.data_ptr())
        if gu_entry is None or dn_entry is None:
            raise RuntimeError("nf4_kp_conv_mlp_down missing NF4 registry entry")
        wq_g, sw_g, n_gu, k_gu, _ = gu_entry
        wq_d, sw_d, n_dn, k_dn, _ = dn_entry
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = int(x2d.shape[0])
        dev = x2d.device
        norm_out = torch.empty((M, k), dtype=torch.bfloat16, device=dev)
        res_out = torch.empty((M, k), dtype=torch.bfloat16, device=dev)
        if M == 0:
            return norm_out, res_out
        bi_c = base_in if base_in.is_contiguous() else base_in.contiguous()
        bo_c = base_out if base_out.is_contiguous() else base_out.contiguous()
        r_c = residual if residual.is_contiguous() else residual.contiguous()
        w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        stream = torch.cuda.current_stream(dev).cuda_stream
        c4 = _load_c4_lib()
        fus = _load_c4_mlp_fused_lib()
        mega = _load_c4_mega_lib()
        w4a16 = _load_c4_w4a16_lib()
        ng_h = h >> 7
        # Decode fast path (M<=64): uses static HIP-graph-safe scratch buffers.
        if (
            M <= 64
            and mega is not None
            and hasattr(w4a16, "rdna4_nf4_w4a16_bf16_splitk_gemm")
        ):
            partials = _get_scratch(dev)
            qx, asx, qh, ash = _get_mlp_scratch(dev)
            # Kernels 1 & 2: mlp_conv.kernel_projection (Split-K=4) + fused
            # reduce/bias/input-conv/FP8-quant into (qx, asx) + cf_out.
            if (
                M <= 64
                and hasattr(mega, "rdna4_splitk_reduce_conv_t2_quant_g128")
                and hasattr(w4a16, "rdna4_nf4_w4a16_bf16_splitk_partials")
            ):
                cf_out = torch.empty((M, 2, 320), dtype=torch.bfloat16, device=dev)
                rc_kp = w4a16.rdna4_nf4_w4a16_bf16_splitk_partials(
                    kp_wq.data_ptr(), kp_sw.data_ptr(), x2d.data_ptr(),
                    partials.data_ptr(), M, 1280, 5120, 4, 4, stream,
                )
                if rc_kp != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp splitk_partials failed rc={rc_kp}")
                bias_ptr = 0
                if kp_bias is not None:
                    kb_c = kp_bias if kp_bias.is_contiguous() else kp_bias.contiguous()
                    bias_ptr = kb_c.data_ptr()
                rc_rc = mega.rdna4_splitk_reduce_conv_t2_quant_g128(
                    partials.data_ptr(), bias_ptr, x2d.data_ptr(), bi_c.data_ptr(),
                    cf_out.data_ptr(), qx.data_ptr(), asx.data_ptr(),
                    M, 4, int(block_size), int(x2d.stride(0)), stream,
                )
                if rc_rc != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp reduce+conv failed rc={rc_rc}")
            else:
                cf_all = torch.empty((M, 1280), dtype=torch.bfloat16, device=dev)
                rc_kp = w4a16.rdna4_nf4_w4a16_bf16_splitk_gemm(
                    kp_wq.data_ptr(), kp_sw.data_ptr(), x2d.data_ptr(),
                    partials.data_ptr(), cf_all.data_ptr(), M, 1280, 5120, 4, 4, stream,
                )
                if rc_kp != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp splitk_gemm failed rc={rc_kp}")
                if kp_bias is not None:
                    cf_all = cf_all + kp_bias
                cf_v = cf_all.view(M, 2, 2, 320)
                cf_in, cf_out = cf_v[:, 0], cf_v[:, 1]
                rc0 = c4.rdna4_grouped_conv_t2_quant_g128(
                    x2d.data_ptr(), cf_in.data_ptr(), bi_c.data_ptr(), qx.data_ptr(), asx.data_ptr(),
                    M, k, int(block_size), int(x2d.stride(0)), int(cf_in.stride(0)), int(cf_in.stride(1)), stream,
                )
                if rc0 != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp conv_quant failed rc={rc0}")
            # Kernel 3: Fused NF4-A8 gate_up_proj [34816, 5120] + SiLU(gate)*up
            # + BF16->FP8 g=128 quant straight into (qh, ash) [M, 17408].
            rc1 = fus.rdna4_nf4a8_gate_up_silu_fp8(
                wq_g.data_ptr(), sw_g.data_ptr(), qx.data_ptr(), asx.data_ptr(),
                qh.data_ptr(), ash.data_ptr(), M, h, k, stream,
            )
            if rc1 != 0:
                raise RuntimeError(f"nf4_kp_conv_mlp gate_up failed rc={rc1}")
            # Kernel 4 (M<=32): 40-block cooperative megakernel fusing down_proj
            # [5120, 17408] + output conv + residual add + next RMSNorm in one launch.
            if M <= 32 and layer_idx >= 0 and num_layers > 0:
                ssq_part, _, arrive_down = _get_mega_scratch(dev)
                slot = layer_idx % num_layers
                next_slot = (layer_idx + 1) % num_layers
                rc2 = mega.rdna4_nf4a8_conv_t2_add_rms_5120_mega40(
                    wq_d.data_ptr(), sw_d.data_ptr(), qh.data_ptr(), ash.data_ptr(),
                    cf_out.data_ptr(), bo_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(),
                    norm_out.data_ptr(), res_out.data_ptr(),
                    ssq_part.data_ptr(), arrive_down.data_ptr(),
                    M, k_dn, int(block_size), float(eps),
                    int(cf_out.stride(0)), int(cf_out.stride(1)),
                    slot, next_slot, stream,
                )
                if rc2 != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp mega40 failed rc={rc2}")
                _STATS["mega_down_calls"] += 1
                if _STATS["mega_down_calls"] == 1:
                    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE nf4_kp_conv_mlp_down (4-kernel fused!) M={M}\n")
                    sys.stderr.flush()
                return norm_out, res_out
            # Kernel 4a+4b (M=33..64): Split-K=2 down_proj partials followed by
            # fused Split-K reduce + output conv + residual add + next RMSNorm.
            c2 = _load_c2_lib()
            if (
                33 <= M <= 64
                and n_dn == 5120
                and (k_dn & 255) == 0
                and hasattr(c2, "rdna4_nf4a8_gemm_splitk2_partials")
                and hasattr(c4, "rdna4_splitk2_reduce_conv_t2_add_rms_5120")
            ):
                part_buf = w4m._get_sk2_partials(dev)
                rc2 = c2.rdna4_nf4a8_gemm_splitk2_partials(
                    wq_d.data_ptr(), sw_d.data_ptr(), qh.data_ptr(), ash.data_ptr(),
                    part_buf.data_ptr(), M, n_dn, k_dn, stream,
                )
                if rc2 != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp down splitk2 failed rc={rc2}")
                rc3 = c4.rdna4_splitk2_reduce_conv_t2_add_rms_5120(
                    part_buf.data_ptr(), cf_out.data_ptr(), bo_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(),
                    norm_out.data_ptr(), res_out.data_ptr(),
                    M, int(block_size), float(eps),
                    int(cf_out.stride(0)), int(cf_out.stride(1)), stream,
                )
                if rc3 != 0:
                    raise RuntimeError(f"nf4_kp_conv_mlp splitk2 reduce+conv+rms failed rc={rc3}")
                return norm_out, res_out
            # Generic M<=64 fallback if cooperative mega40 or Split-K=2 is unused.
            h_tmp = torch.empty((M, n_dn), dtype=torch.bfloat16, device=dev)
            rc2 = c2.rdna4_nf4a8_gemm(
                wq_d.data_ptr(), sw_d.data_ptr(), qh.data_ptr(), ash.data_ptr(), h_tmp.data_ptr(),
                M, n_dn, k_dn, k_dn, ng_h, 1, 5, stream,
            )
            if rc2 != 0:
                raise RuntimeError(f"nf4_kp_conv_mlp down failed rc={rc2}")
            rc3 = c4.rdna4_grouped_conv_t2_add_rms_5120(
                h_tmp.data_ptr(), cf_out.data_ptr(), bo_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(),
                norm_out.data_ptr(), res_out.data_ptr(),
                M, int(block_size), float(eps),
                int(h_tmp.stride(0)), int(cf_out.stride(0)), int(cf_out.stride(1)), stream,
            )
            if rc3 != 0:
                raise RuntimeError(f"nf4_kp_conv_mlp conv+rms failed rc={rc3}")
            return norm_out, res_out
        # M > 64 prefill fallback: dynamically sized FP8 scratch + 8-wave down_proj.
        if M > 64 and os.environ.get("PAITON_OPT_DFLASH2_PREFILL_FP8", "0") == "1":
            from .prefill_opt import nf4_prefill_fp8_linear
            cf_all = nf4_prefill_fp8_linear(x2d, kp_wq, kp_sw, 1280, 5120)
        else:
            cf_all = torch.empty((M, 1280), dtype=torch.bfloat16, device=dev)
            rc_kp = w4a16.rdna4_nf4_w4a16_bf16_gemm(
                kp_wq.data_ptr(), kp_sw.data_ptr(), x2d.data_ptr(), cf_all.data_ptr(),
                M, 1280, 5120, 4, stream,
            )
            if rc_kp != 0:
                raise RuntimeError(f"nf4_kp_conv_mlp fallback kp failed rc={rc_kp}")
        if kp_bias is not None:
            cf_all = cf_all + kp_bias
        cf_v = cf_all.view(M, 2, 2, 320)
        cf_in, cf_out = cf_v[:, 0], cf_v[:, 1]
        qx_t = torch.empty((M, k), dtype=torch.uint8, device=dev)
        asx_t = torch.empty((M, k >> 7), dtype=torch.float32, device=dev)
        qh_t = torch.empty((M, h), dtype=torch.uint8, device=dev)
        ash_t = torch.empty((M, ng_h), dtype=torch.float32, device=dev)
        rc0 = c4.rdna4_grouped_conv_t2_quant_g128(
            x2d.data_ptr(), cf_in.data_ptr(), bi_c.data_ptr(), qx_t.data_ptr(), asx_t.data_ptr(),
            M, k, int(block_size), int(x2d.stride(0)), int(cf_in.stride(0)), int(cf_in.stride(1)), stream,
        )
        if rc0 != 0:
            raise RuntimeError(f"nf4_kp_conv_mlp fallback conv failed rc={rc0}")
        rc1 = fus.rdna4_nf4a8_gate_up_silu_fp8(
            wq_g.data_ptr(), sw_g.data_ptr(), qx_t.data_ptr(), asx_t.data_ptr(),
            qh_t.data_ptr(), ash_t.data_ptr(), M, h, k, stream,
        )
        if rc1 != 0:
            raise RuntimeError(f"nf4_kp_conv_mlp fallback gate_up failed rc={rc1}")
        c2 = _load_c2_lib()
        h_tmp = torch.empty((M, n_dn), dtype=torch.bfloat16, device=dev)
        rc2 = c2.rdna4_nf4a8_gemm(
            wq_d.data_ptr(), sw_d.data_ptr(), qh_t.data_ptr(), ash_t.data_ptr(), h_tmp.data_ptr(),
            M, n_dn, k_dn, k_dn, ng_h, 1, 8, stream,
        )
        if rc2 != 0:
            raise RuntimeError(f"nf4_kp_conv_mlp fallback down failed rc={rc2}")
        rc3 = c4.rdna4_grouped_conv_t2_add_rms_5120(
            h_tmp.data_ptr(), cf_out.data_ptr(), bo_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(),
            norm_out.data_ptr(), res_out.data_ptr(),
            M, int(block_size), float(eps),
            int(h_tmp.stride(0)), int(cf_out.stride(0)), int(cf_out.stride(1)), stream,
        )
        if rc3 != 0:
            raise RuntimeError(f"nf4_kp_conv_mlp fallback conv+rms failed rc={rc3}")
        return norm_out, res_out

    @nf4_kp_conv_mlp_down_conv_t2_add_rms_5120.register_fake
    def _(x, kp_wq, kp_sw, kp_bias, base_in, base_out, residual, norm_weight, block_size, eps, w_gu_dummy, w_dn_dummy, h, k, layer_idx, num_layers):
        return torch.empty_like(residual), torch.empty_like(residual)

    _OPS_REGISTERED = True


# Quantization method shim installed onto each packed `DFlashGroupedConv.kernel_projection`
# so any non-megakernel caller invoking `kernel_projection(x)` transparently runs
# our exact-BF16-activation W4A16 custom op instead of stock BF16 rocBLAS.
class _NF4KernelProjMethod:
    """Drop-in replacement for UnquantizedLinearMethod on DFlashGroupedConv.kernel_projection.

    Uses EXACT-BF16-activation NF4-W4A16 (cos=0.999997 even under 100x outliers; strictly
    faster than NF4-A8 across M=8..64 with 1 kernel launch & 0 activation quantization!).
    """

    def __init__(self, n: int, k: int):
        self.n = n
        self.k = k

    def process_weights_after_loading(self, layer):
        return None

    def apply(self, layer, x, bias=None):
        out = torch.ops.paiton_rdna4.nf4_w4a16_bf16_linear(x, layer._nf4_wq, layer._nf4_sw, self.n, self.k)
        if bias is not None:
            out = out + bias
        return out


# Load-time repacker for all 10 `DFlashGroupedConv.kernel_projection` layers
# (attention_conv + mlp_conv across 5 DFlash2 layers, each [1280, 5120] BF16).
# Replaces the 131 MB of BF16 weights with ~34 MB of NF4 buffers + 1-element
# dummy parameters (+97 MB freed VRAM) and eagerly pre-allocates static
# megakernel scratch buffers before HIP graph capture starts.
def _pack_dflash2_kernel_projections(model):
    """Pack all 10 DFlashGroupedConv.kernel_projection [1280, 5120] BF16 weights to NF4-A8."""
    total_bf16 = 0
    total_nf4 = 0
    cos_min = 1.0
    count = 0
    for layer in getattr(model, "layers", ()):
        for attr in ("attention_conv", "mlp_conv"):
            conv = getattr(layer, attr, None)
            if conv is None:
                continue
            kp = getattr(conv, "kernel_projection", None)
            if kp is None or getattr(kp, "_paiton_opt_nf4_kp", False):
                continue
            w = getattr(kp, "weight", None)
            if w is None or w.dtype != torch.bfloat16 or tuple(w.shape) != (1280, 5120) or not w.is_cuda:
                continue
            wq, sw, cos = _pack_bf16_to_nf4(w.data)
            kp.register_buffer("_nf4_wq", wq)
            kp.register_buffer("_nf4_sw", sw)
            # Drop the 13.1 MB BF16 Parameter so VRAM returns to the KV pool.
            dummy = torch.zeros(1, dtype=torch.bfloat16, device=w.device)
            kp.weight = torch.nn.Parameter(dummy, requires_grad=False)
            kp.quant_method = _NF4KernelProjMethod(1280, 5120)
            kp._paiton_opt_nf4_kp = True
            total_bf16 += 1280 * 5120 * 2
            total_nf4 += wq.numel() * 4 + sw.numel() * 2
            cos_min = min(cos_min, cos)
            count += 1
    if count:
        # Warm static scratch buffers now so HIP graph capture sees fixed addrs.
        _get_scratch(w.device)
        _get_mlp_scratch(w.device)
        _get_mega_scratch(w.device)
        _STATS["kernel_proj_packed"] += count
        sys.stderr.write(
            f"[paiton_rdna4_opt.dflash2_fused] packed {count}x kernel_projection (1280x5120, min_cos={cos_min:.5f}): "
            f"{total_bf16/1e6:.1f}MB -> {total_nf4/1e6:.1f}MB (saved {(total_bf16-total_nf4)/1e6:.1f}MB)\n"
        )
        sys.stderr.flush()


# Load-time row-wise INT8 repacker for CandidateSelector's predecessor and
# successor codebooks ([V, 256] BF16 each, 254.3 MB total). Quantizes in 32K-row
# chunks to keep peak load memory low, replaces both Parameters with 1-element
# expanded dummy views (freeing ~125.2 MB VRAM), and registers the INT8 tables
# in `_CODEBOOK_INT8_REGISTRY` for `score_edges_k16_r256`.
@torch.no_grad()
def _pack_dflash2_codebooks_int8(model):
    """Quantize CandidateSelector predecessor/successor codebooks [V, 256] BF16 -> row-wise INT8.

    Shrinks 254.3 MB -> 129.1 MB (+125.2 MB free VRAM -> ~3,700 extra KV cache tokens) with
    cos ~0.99995 and 2x less global memory traffic in score_edges_k16_r256!
    """
    if os.environ.get("PAITON_OPT_DFLASH2_CODEBOOK_INT8", "0") != "1":
        return
    cs = getattr(model, "candidate_selector", None)
    if cs is None or getattr(cs, "_paiton_opt_cb_int8", False):
        return
    pred = getattr(cs, "predecessor_codebook", None)
    succ = getattr(cs, "successor_codebook", None)
    if (
        pred is None or succ is None
        or not pred.is_cuda or not succ.is_cuda
        or pred.dtype != torch.bfloat16 or succ.dtype != torch.bfloat16
        or pred.dim() != 2 or succ.dim() != 2
        or pred.shape != succ.shape or int(pred.shape[1]) != 256
    ):
        return
    c4 = _load_c4_lib()
    if not hasattr(c4, "rdna4_score_edges_k16_r256_int8"):
        return

    # Symmetric per-row INT8 quantization (scale = max(|row|) / 127) processed
    # in 32K-row slices to avoid allocating a full FP32 copy of [248K, 256].
    def _quant_rowwise_i8(t):
        V, R = int(t.shape[0]), int(t.shape[1])
        dev = t.device
        out_i8 = torch.empty((V, R), dtype=torch.int8, device=dev)
        out_sc = torch.empty((V,), dtype=torch.float32, device=dev)
        CH = 32768
        num = 0.0
        den_a = 0.0
        den_b = 0.0
        for i in range(0, V, CH):
            j = min(i + CH, V)
            x = t[i:j].float()
            amax = x.abs().amax(dim=-1).clamp_min(1e-8)
            sc = amax / 127.0
            q = torch.round(x / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
            out_i8[i:j] = q
            out_sc[i:j] = sc
            # Measure cosine similarity on the first 32K rows for startup telemetry.
            if i == 0:
                deq = q.float() * sc.unsqueeze(-1)
                num = float((deq * x).sum().item())
                den_a = float((deq * deq).sum().item())
                den_b = float((x * x).sum().item())
            del x, amax, sc, q
        cos = num / max((den_a * den_b) ** 0.5, 1e-12)
        return out_i8, out_sc, cos

    V = int(pred.shape[0])
    dev = pred.device
    pred_i8, pred_sc, cos_p = _quant_rowwise_i8(pred.data)
    succ_i8, succ_sc, cos_s = _quant_rowwise_i8(succ.data)
    # 1-element stride-0 dummy tensors preserve `.shape == (V, 256)` for vLLM
    # shape checks and torch.compile FakeTensor tracing while freeing 254 MB.
    dummy_p_store = torch.zeros(1, dtype=torch.bfloat16, device=dev)
    dummy_s_store = torch.zeros(1, dtype=torch.bfloat16, device=dev)
    dummy_p = dummy_p_store.expand(V, 256)
    dummy_s = dummy_s_store.expand(V, 256)
    _CODEBOOK_INT8_REGISTRY[dummy_p.data_ptr()] = (
        pred_i8, pred_sc, succ_i8, succ_sc, V, dummy_p_store, dummy_s_store
    )
    cs.predecessor_codebook = torch.nn.Parameter(dummy_p, requires_grad=False)
    cs.successor_codebook = torch.nn.Parameter(dummy_s, requires_grad=False)
    cs._paiton_opt_cb_int8 = True
    del pred, succ
    torch.cuda.empty_cache()
    bf16_mb = 2 * V * 256 * 2 / 1e6
    i8_mb = (pred_i8.numel() + succ_i8.numel() + (pred_sc.numel() + succ_sc.numel()) * 4) / 1e6
    sys.stderr.write(
        f"[paiton_rdna4_opt.dflash2_fused] quantized codebooks ({V}x256, cos_p={cos_p:.6f}, cos_s={cos_s:.6f}): "
        f"{bf16_mb:.1f}MB -> {i8_mb:.1f}MB (saved {bf16_mb - i8_mb:.1f}MB)\n"
    )
    sys.stderr.flush()


# Hook registration point: called when vLLM's `qwen3_dflash2` model module is
# imported. Installs layer-level megakernel fusion across `DFlash2Qwen3DecoderLayer`
# and `DFlash2Qwen3Model`, replaces `_grouped_conv` and `_score_edges`, packs
# `kernel_projection` and INT8 codebooks at load time, removes no-op embedding
# scaling when scale==1.0, and chains into `hook_qwen3_dflash` for context KV.
def hook_qwen3_dflash2(module):
    if getattr(module, "_paiton_opt_dflash2_fused", False):
        return
    _ensure_ops_registered()
    _load_c4_lib()

    use_conv = os.environ.get("PAITON_OPT_DFLASH2_CONV", "1") == "1"
    use_score = os.environ.get("PAITON_OPT_DFLASH2_SCORE", "1") == "1"
    use_kp = os.environ.get("PAITON_OPT_DFLASH2_KP_NF4", "1") == "1"
    use_mlp_fused = os.environ.get("PAITON_OPT_DFLASH2_MLP_FUSED", "0") == "1" and _load_c4_mlp_fused_lib() is not None
    use_mega = os.environ.get("PAITON_OPT_DFLASH2_MEGA", "1") == "1" and _load_c4_mega_lib() is not None

    # Megakernel layer fusion: wires each DFlash2 decoder layer so the output
    # grouped conv + residual add + next RMSNorm fuses across sublayer and even
    # cross-layer boundaries (passing a 1-tuple `(hidden_states,)` when the
    # previous layer already executed the next layer's `input_layernorm`!).
    if use_mlp_fused and hasattr(module, "DFlash2Qwen3DecoderLayer"):
        dcls = module.DFlash2Qwen3DecoderLayer
        orig_layer_fwd = dcls.forward

        @wraps(orig_layer_fwd)
        def _fast_decoder_layer_fwd(
            self, positions, hidden_states, residual,
            next_norm=None, layer_idx=-1, num_layers=0,
        ):
            c4_lib = _load_c4_lib()
            ac, mc = self.attention_conv, self.mlp_conv
            use_conv_norm = (
                hasattr(c4_lib, "rdna4_grouped_conv_t2_add_rms_5120")
                and ac.taps == 2 and ac.group_size == 16 and ac.num_groups == 320
                and mc.taps == 2 and mc.group_size == 16 and mc.num_groups == 320
                and type(self.input_layernorm).__name__ == "RMSNorm"
                and type(self.post_attention_layernorm).__name__ == "RMSNorm"
            )
            # Entry protocol between layers:
            # - 1-tuple `(h,)`: previous layer's MLP megakernel already ran
            #   conv + residual add + THIS layer's `input_layernorm`!
            # - 4-tuple `(h, cf_out, base, bs)`: deferred conv+add+RMSNorm from
            #   previous layer's non-megakernel MLP exit.
            # - plain Tensor: layer 0 (residual is None) or standard unfused handoff.
            if isinstance(hidden_states, tuple) and len(hidden_states) == 1:
                hidden_states = hidden_states[0]
            elif isinstance(hidden_states, tuple):
                h, cf_out, base, bs = hidden_states
                hidden_states, residual = torch.ops.paiton_rdna4.grouped_conv_t2_add_rms_5120(
                    h, cf_out, base, residual, self.input_layernorm.weight,
                    bs, float(self.input_layernorm.variance_epsilon),
                )
            elif residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)

            # Check whether MLP weights were repacked to NF4-A8 by dflash2_w4_draft.
            gu = getattr(self.mlp, "gate_up_proj", None)
            dn = getattr(self.mlp, "down_proj", None)
            can_nf4_mlp = (
                gu is not None and dn is not None
                and getattr(gu, "_paiton_opt_nf4a8", False)
                and getattr(dn, "_paiton_opt_nf4a8", False)
                and (getattr(gu, "_paiton_preshuffled", None) or getattr(gu, "_radiance_preshuffled", None)) == (34816, 5120)
                and (getattr(dn, "_paiton_preshuffled", None) or getattr(dn, "_radiance_preshuffled", None)) == (5120, 17408)
                and hidden_states.dtype == torch.bfloat16
            )

            if use_conv_norm:
                sa = self.self_attn
                qkv_proj = getattr(sa, "qkv_proj", None)
                o_proj = getattr(sa, "o_proj", None)
                ac_kp = getattr(ac, "kernel_projection", None)
                mc_kp = getattr(mc, "kernel_projection", None)
                # Eligibility predicates for the 3 megakernel stages:
                # (1) attention entry (kp+conv+QKV+QK-Norm+RoPE),
                # (2) attention exit (W4A16 o_proj+conv+residual+RMSNorm),
                # (3) MLP full block (kp+conv+gate_up+SiLU+down+conv+res+next_norm).
                can_conv_qkv = (
                    hasattr(c4_lib, "rdna4_grouped_conv_t2_quant_g128")
                    and getattr(type(sa), "_paiton_opt_qk_fused", False)
                    and qkv_proj is not None
                    and getattr(qkv_proj, "_paiton_opt_nf4a8", False)
                    and (getattr(qkv_proj, "_paiton_preshuffled", None) or getattr(qkv_proj, "_radiance_preshuffled", None)) == (6144, 5120)
                    and getattr(qkv_proj, "bias", None) is None
                    and sa.q_size == 4096 and sa.kv_size == 1024 and sa.head_dim == 128
                    and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim == 2
                    and getattr(sa.rotary_emb, "rotary_dim", 0) == 128
                    and getattr(sa.rotary_emb, "is_neox_style", False)
                    and sa.rotary_emb.cos_sin_cache.dtype in (torch.bfloat16, torch.float32)
                    and positions.dtype in (torch.int64, torch.int32)
                )
                can_mega_oproj = (
                    use_mega
                    and o_proj is not None
                    and getattr(o_proj, "_paiton_opt_nf4a8", False)
                    and (getattr(o_proj, "_paiton_preshuffled", None) or getattr(o_proj, "_radiance_preshuffled", None)) == (5120, 4096)
                    and getattr(o_proj, "bias", None) is None
                    and layer_idx >= 0 and num_layers > 0
                )
                can_kp_a = (
                    use_mega
                    and ac_kp is not None
                    and getattr(ac_kp, "_paiton_opt_nf4_kp", False)
                    and hasattr(ac_kp, "_nf4_wq")
                )
                can_kp_m = (
                    use_mega
                    and mc_kp is not None
                    and getattr(mc_kp, "_paiton_opt_nf4_kp", False)
                    and hasattr(mc_kp, "_nf4_wq")
                )
                # Attention sublayer: fused entry -> SWA attention -> fused exit.
                if can_conv_qkv and can_kp_a:
                    q, k, v, cf_a_out = torch.ops.paiton_rdna4.nf4_kp_conv_qkv_qk_norm_rope(
                        hidden_states,
                        ac_kp._nf4_wq, ac_kp._nf4_sw, getattr(ac_kp, "bias", None),
                        ac.base_kernel[0], ac.block_size,
                        qkv_proj.weight,
                        sa.q_norm.weight, sa.k_norm.weight,
                        sa.rotary_emb.cos_sin_cache, positions,
                        float(sa.q_norm.variance_epsilon),
                    )
                    attn_output = sa.attn(q, k, v)
                    if can_mega_oproj:
                        hidden_states, residual = torch.ops.paiton_rdna4.nf4_oproj_conv_t2_add_rms_5120(
                            attn_output, o_proj.weight,
                            cf_a_out, ac.base_kernel[1], residual,
                            self.post_attention_layernorm.weight,
                            ac.block_size, float(self.post_attention_layernorm.variance_epsilon),
                            layer_idx, num_layers,
                        )
                    else:
                        hidden_states, _ = sa.o_proj(attn_output)
                        hidden_states, residual = torch.ops.paiton_rdna4.grouped_conv_t2_add_rms_5120(
                            hidden_states, cf_a_out, ac.base_kernel[1], residual,
                            self.post_attention_layernorm.weight,
                            ac.block_size, float(self.post_attention_layernorm.variance_epsilon),
                        )
                else:
                    # Non-megakernel attention path: still uses fused conv+add+RMSNorm.
                    cf_a = ac.kernel_projection(hidden_states).view(-1, 2, 2, ac.num_groups)
                    cf_a_in, cf_a_out = cf_a[:, 0], cf_a[:, 1]
                    x = torch.ops.paiton_rdna4.grouped_conv_t2(
                        hidden_states, cf_a_in, ac.base_kernel[0], ac.block_size
                    )
                    hidden_states = sa(positions=positions, hidden_states=x)
                    hidden_states, residual = torch.ops.paiton_rdna4.grouped_conv_t2_add_rms_5120(
                        hidden_states, cf_a_out, ac.base_kernel[1], residual,
                        self.post_attention_layernorm.weight,
                        ac.block_size, float(self.post_attention_layernorm.variance_epsilon),
                    )
                # MLP sublayer: fuse the entire MLP + output conv + residual +
                # next layer's RMSNorm (`next_norm`), returning a 1-tuple marker
                # so the next layer skips `input_layernorm`.
                if (
                    can_kp_m
                    and can_nf4_mlp
                    and next_norm is not None
                    and type(next_norm).__name__ == "RMSNorm"
                    and layer_idx >= 0 and num_layers > 0
                ):
                    hidden_states, residual = torch.ops.paiton_rdna4.nf4_kp_conv_mlp_down_conv_t2_add_rms_5120(
                        hidden_states,
                        mc_kp._nf4_wq, mc_kp._nf4_sw, getattr(mc_kp, "bias", None),
                        mc.base_kernel[0], mc.base_kernel[1], residual, next_norm.weight,
                        mc.block_size, float(next_norm.variance_epsilon),
                        gu.weight, dn.weight, 17408, 5120,
                        layer_idx, num_layers,
                    )
                    return (hidden_states,), residual
                # Fallback MLP path: defer output conv+add+RMSNorm into the next
                # layer's entry via a 4-tuple payload.
                cf_m = mc.kernel_projection(hidden_states).view(-1, 2, 2, mc.num_groups)
                cf_m_in, cf_m_out = cf_m[:, 0], cf_m[:, 1]
                hidden_states = torch.ops.paiton_rdna4.grouped_conv_t2(
                    hidden_states, cf_m_in, mc.base_kernel[0], mc.block_size
                )
                hidden_states = self.mlp(hidden_states)
                return (hidden_states, cf_m_out, mc.base_kernel[1], mc.block_size), residual
            else:
                # Stock unfused layer flow if conv geometry or norm type differs.
                hidden_states, coefficients = ac.prepare(hidden_states)
                hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
                hidden_states = ac.finish(hidden_states, coefficients)
                hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
                hidden_states, coefficients = mc.prepare(hidden_states)
                hidden_states = self.mlp(hidden_states)
                hidden_states = mc.finish(hidden_states, coefficients)
                return hidden_states, residual

        dcls.forward = _fast_decoder_layer_fwd

        # Wrap `DFlash2Qwen3Model.forward` to pass `next_norm` (either layer i+1's
        # `input_layernorm` or the model's final `self.norm`), `layer_idx`, and
        # `num_layers` into each decoder layer so cross-layer RMSNorm fusion works
        # seamlessly from layer 0 through final norm.
        if hasattr(module, "DFlash2Qwen3Model"):
            mcls = module.DFlash2Qwen3Model
            orig_model_fwd = mcls.forward

            @wraps(orig_model_fwd)
            def _fast_model_fwd(self, input_ids, positions, input_embeds=None):
                if input_embeds is None:
                    input_embeds = self.embed_input_ids(input_ids)
                hidden_states = input_embeds
                residual = None
                num_layers = len(self.layers)
                for idx, layer in enumerate(self.layers):
                    next_norm = self.layers[idx + 1].input_layernorm if (idx + 1 < num_layers) else self.norm
                    hidden_states, residual = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        residual=residual,
                        next_norm=next_norm if use_mega else None,
                        layer_idx=idx if use_mega else -1,
                        num_layers=num_layers if use_mega else 0,
                    )
                # Final norm already completed inside layer 4's MLP megakernel.
                if isinstance(hidden_states, tuple) and len(hidden_states) == 1:
                    return hidden_states[0]
                # Deferred conv+add+final-norm from non-megakernel layer 4 exit.
                if isinstance(hidden_states, tuple):
                    h, cf_out, base, bs = hidden_states
                    out, _ = torch.ops.paiton_rdna4.grouped_conv_t2_add_rms_5120(
                        h, cf_out, base, residual, self.norm.weight,
                        bs, float(self.norm.variance_epsilon),
                    )
                    return out
                hidden_states, _ = self.norm(hidden_states, residual)
                return hidden_states

            mcls.forward = _fast_model_fwd

    # Standalone hook for `_grouped_conv` when called outside the megakernel path.
    if use_conv and hasattr(module, "_grouped_conv"):
        orig_conv = module._grouped_conv

        @wraps(orig_conv)
        def _fast_grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps):
            if (
                taps == 2
                and group_size == 16
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and delta.dtype == torch.bfloat16
                and base.dtype == torch.bfloat16
            ):
                return torch.ops.paiton_rdna4.grouped_conv_t2(hidden_states, delta, base, block_size)
            return orig_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps)

        module._grouped_conv = _fast_grouped_conv

    # Hook CandidateSelector `_score_edges` to dispatch to our 17 us INT8 HIP kernel.
    if use_score and hasattr(module, "_score_edges"):
        orig_score = module._score_edges

        @wraps(orig_score)
        def _fast_score_edges(
            predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids, top_k
        ):
            if (
                top_k == 16
                and predecessor_table.is_cuda
                and predecessor_table.dtype == torch.bfloat16
                and successor_table.dtype == torch.bfloat16
                and hidden.dtype == torch.bfloat16
                and predecessor_table.shape[1] == 256
                and unary_logits.dtype in (torch.float32, torch.bfloat16)
                # Check registry non-emptiness rather than data_ptr(), which is 0 on FakeTensor during torch.compile
                and bool(_CODEBOOK_INT8_REGISTRY)
            ):
                return torch.ops.paiton_rdna4.score_edges_k16_r256(
                    predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids
                )
            return orig_score(
                predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids, top_k
            )

        module._score_edges = _fast_score_edges

    # Hook weight loading and buffer setup on `DFlash2Qwen3Model` so NF4
    # `kernel_projection` repacking, INT8 codebook quantization, and fused
    # context-KV scatter binding happen automatically right after weights load.
    if use_kp and hasattr(module, "DFlash2Qwen3Model"):
        cls = module.DFlash2Qwen3Model
        orig_load = cls.load_weights
        orig_build = cls._build_fused_kv_buffers

        @wraps(orig_load)
        def _wrapped_load_weights(self, weights):
            loaded = orig_load(self, weights)
            _pack_dflash2_kernel_projections(self)
            _pack_dflash2_codebooks_int8(self)
            return loaded

        @wraps(orig_build)
        def _wrapped_build(self):
            _pack_dflash2_kernel_projections(self)
            _pack_dflash2_codebooks_int8(self)
            res = orig_build(self)
            _install_fused_precompute_kv(self)
            return res

        cls.load_weights = _wrapped_load_weights
        cls._build_fused_kv_buffers = _wrapped_build
        orig_embed = cls.embed_input_ids

        # Skip redundant BF16 `embed * 1.0` elementwise kernel when embedding scale is 1.0.
        @wraps(orig_embed)
        def _fast_embed_input_ids(self, input_ids):
            if float(getattr(self, "input_embedding_scale", 1.0)) == 1.0:
                return super(cls, self).embed_input_ids(input_ids)
            return orig_embed(self, input_ids)

        cls.embed_input_ids = _fast_embed_input_ids

    module._paiton_opt_dflash2_fused = True
    # Also hook base qwen3_dflash._project_context_kv directly (since qwen3_dflash is often
    # imported inside qwen3_dflash2 via relative import before/around our MetaPathFinder).
    base_cls = getattr(module, "DFlashQwen3Model", None)
    if base_cls is not None:
        base_mod = sys.modules.get(base_cls.__module__)
        if base_mod is not None:
            hook_qwen3_dflash(base_mod)
    sys.stderr.write(
        f"[paiton_rdna4_opt.dflash2_fused] hooked qwen3_dflash2 "
        f"(conv={use_conv}, score_edges={use_score}, kernel_proj_nf4={use_kp}, mlp_fused={use_mlp_fused})\n"
    )
    sys.stderr.flush()


# Zero-error NF4 weight slicer for the 5-layer context KV projection (`[10240, 5120]`).
#
# What stock DFlash2 does at startup:
#   `_build_fused_kv_buffers` extracts the K/V rows of each layer's `qkv_proj`
#   by multiplying `qkv_proj` against a `torch.eye(5120)` identity matrix in BF16
#   and concatenating the result into a 104.9 MB BF16 `_fused_kv_weight` tensor.
#
# What this helper does instead:
#   Slices rows `[4096:6144]` (which are tile indices `256:384` in N/16 layout)
#   directly out of each layer's already-packed NF4 `qkv_proj` tensors in
#   `_NF4_REGISTRY`, concatenates them into a ~27 MB NF4 buffer, and replaces
#   `_fused_kv_weight` with a 0-byte empty tensor (+77.9 MB VRAM freed, zero
#   extra quantization error!). Uses exact-BF16 W4A16 at runtime because target
#   context hidden states carry ~100x channel outliers that caused a -3.63pp
#   acceptance drop under FP8-activation NF4-A8.
def _ensure_nf4_kv_weights(model, device, use_w4a16: bool = True):
    if hasattr(model, "_paiton_opt_nf4_kv_ready"):
        return model._paiton_opt_nf4_kv_ready
    model._paiton_opt_nf4_kv_ready = False
    try:
        from . import dflash2_w4_draft as w4m
        src = getattr(model, "_kv_source_attn", None)
        if (
            src
            and model._fused_kv_bias is None
            and len(src) == 5
            and all(a.q_size == 4096 and a.kv_size == 1024 for a in src)
        ):
            wqs, sws = [], []
            ok = True
            for a in src:
                entry = w4m._NF4_REGISTRY.get(a.qkv_proj.weight.data_ptr())
                if entry is None:
                    ok = False
                    break
                wq_l, sw_l, n_l, k_l, _ = entry
                if (n_l, k_l) != (6144, 5120):
                    ok = False
                    break
                # Row offset 4096..6144 -> tile offset 256..384 (16 rows/tile).
                wqs.append(wq_l[256:384])
                sws.append(sw_l[256:384])
            if ok:
                model._nf4_kv_wq = torch.cat(wqs, dim=0).contiguous()
                model._nf4_kv_sw = torch.cat(sws, dim=0).contiguous()
                # Release the 104.9 MB BF16 _fused_kv_weight buffer back to VRAM.
                model._fused_kv_weight = torch.empty(0, dtype=torch.bfloat16, device=device)
                model._paiton_opt_nf4_kv_ready = True
                _STATS["fused_kv_packed"] += 1
                nf4_mb = (model._nf4_kv_wq.numel() * 4 + model._nf4_kv_sw.numel() * 2) / 1e6
                mode_s = "EXACT-BF16 W4A16" if use_w4a16 else "NF4-A8"
                sys.stderr.write(
                    f"[paiton_rdna4_opt.dflash2_fused] sliced {mode_s} fused_kv (10240x5120) from qkv_proj: "
                    f"104.9MB -> {nf4_mb:.1f}MB (saved {104.9-nf4_mb:.1f}MB, 0 extra quant error!)\n"
                )
                sys.stderr.flush()
    except Exception as e:
        sys.stderr.write(f"[paiton_rdna4_opt.dflash2_fused] fused_kv NF4 slice skipped: {e!r}\n")
        sys.stderr.flush()
    return model._paiton_opt_nf4_kv_ready


# Instance-level binder installed after `_build_fused_kv_buffers`: replaces
# `model.precompute_and_store_context_kv` with our W4A16/prefill-FP8 projection
# + single-kernel 5-layer K-RMSNorm + NeoX RoPE + FP8 paged-KV scatter.
def _install_fused_precompute_kv(model):
    """Bind single-kernel fused K-RMSNorm + NeoX RoPE + 5-layer FP8 KV-cache scatter on model instance.

    Replaces 9 eager ops (permute+contiguous, rms_norm, repeat, rotary_embedding, 5x reshape_and_cache)
    with a single 11 us HIP kernel (49x faster, 100.00% byte-exact FP8 parity, -0.52 ms/step!).
    Bound on instance after _build_fused_kv_buffers so paiton_vllm_plugin import guards stay untouched.
    """
    if getattr(model, "_paiton_opt_kv_scatter_bound", False):
        return
    if os.environ.get("PAITON_OPT_DFLASH2_KV_SCATTER", "1") != "1":
        return
    if os.environ.get("PAITON_OPT_DFLASH2_KV_W4A16", "1") != "1":
        return
    sc_lib = _load_c4_kv_scatter_lib()
    if sc_lib is None:
        return
    _ensure_ops_registered()
    _load_c4_w4a16_lib()
    from vllm import _custom_ops as vllm_ops
    import types

    orig_precompute = model.precompute_and_store_context_kv
    cache_state = {"sig": None, "scratch": None}
    w4a16_lib = _load_c4_w4a16_lib()
    has_kv_ex = hasattr(sc_lib, "rdna4_dflash_kv_norm_rope_cache_ex")
    has_kv_scaled = hasattr(sc_lib, "rdna4_dflash_kv_norm_rope_cache_scaled")
    use_prefill_fp8_kv = os.environ.get("PAITON_OPT_DFLASH2_PREFILL_FP8", "0") == "1"

    # Build and cache the 5-layer KV-cache ctypes pointer/stride descriptor
    # (rebuilt only if any layer's `kv_cache.data_ptr()` changes).
    def _build_cache_desc(self):
        attns = self._attn_layers
        if len(attns) != 5 or self._num_kv_heads != 8 or self._head_dim != 128:
            return None
        if self._rope_head_size != 128 or not self._rope_is_neox:
            return None
        sig = tuple(a.kv_cache.data_ptr() for a in attns)
        if cache_state["sig"] == sig:
            return cache_state["desc"]
        k_ptrs = (C.c_uint64 * 5)()
        v_ptrs = (C.c_uint64 * 5)()
        ks_ptrs = (C.c_uint64 * 5)()
        vs_ptrs = (C.c_uint64 * 5)()
        sl_ptrs = (C.c_uint64 * 5)()
        ksb, kso, ksh = (C.c_int64 * 5)(), (C.c_int64 * 5)(), (C.c_int64 * 5)()
        vsb, vso, vsh = (C.c_int64 * 5)(), (C.c_int64 * 5)(), (C.c_int64 * 5)()
        block_size = None
        is_fp8 = None
        for i, a in enumerate(attns):
            impl = a.impl
            if getattr(impl, "_is_per_token_head_quant", False):
                return None
            kv_c = a.kv_cache
            if kv_c.dim() != 4 or kv_c.shape[-1] != 256:
                return None
            # Match TritonAttentionImpl.do_kv_cache_update: (B, H, N, 2*hs) -> transpose(1,2).split(hs, -1)
            kc, vc = kv_c.transpose(1, 2).split(128, dim=-1)
            if kc.stride(-1) != 1 or vc.stride(-1) != 1:
                return None
            bs = int(kc.shape[1])
            fp8_flag = 1 if kv_c.element_size() == 1 else (0 if kv_c.dtype == torch.bfloat16 else -1)
            if fp8_flag < 0:
                return None
            if block_size is None:
                block_size = bs
                is_fp8 = fp8_flag
            elif block_size != bs or is_fp8 != fp8_flag:
                return None
            if is_fp8:
                ks_t = getattr(a, "_k_scale", None)
                vs_t = getattr(a, "_v_scale", None)
                if (
                    ks_t is None or vs_t is None
                    or not ks_t.is_cuda or not vs_t.is_cuda
                    or ks_t.dtype != torch.float32 or vs_t.dtype != torch.float32
                ):
                    return None
                ks_ptrs[i] = ks_t.data_ptr()
                vs_ptrs[i] = vs_t.data_ptr()
            else:
                ks_ptrs[i] = 0
                vs_ptrs[i] = 0
            k_ptrs[i] = kc.data_ptr()
            v_ptrs[i] = vc.data_ptr()
            ksb[i], kso[i], ksh[i] = int(kc.stride(0)), int(kc.stride(1)), int(kc.stride(2))
            vsb[i], vso[i], vsh[i] = int(vc.stride(0)), int(vc.stride(1)), int(vc.stride(2))

        cs = self._rope_cos_sin_cache
        if cs.dtype != torch.bfloat16 or not cs.is_contiguous():
            cs = cs.to(dtype=torch.bfloat16).contiguous()
        kw = self._k_norm_weights
        if kw.dtype != torch.bfloat16 or not kw.is_contiguous():
            kw = kw.to(dtype=torch.bfloat16).contiguous()
        desc = (k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, sl_ptrs, ksb, kso, ksh, vsb, vso, vsh, block_size, is_fp8, cs, kw)
        cache_state["sig"] = sig
        cache_state["desc"] = desc
        return desc

    # Runtime replacement for `precompute_and_store_context_kv`: projects target
    # context states into all 5 drafter layers' K/V and scatters them straight
    # into the paged FP8 KV cache in a single fused kernel.
    def _fused_precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
        if not hasattr(self, "_num_attn_layers"):
            self._build_fused_kv_buffers()
        if (
            context_states.dtype == torch.bfloat16
            and context_states.shape[-1] == 5120
            and _ensure_nf4_kv_weights(self, context_states.device, use_w4a16=True)
        ):
            num_ctx = int(context_states.shape[0])
            if context_slot_mapping is None:
                # Dummy run (startup profiling): compute projection only, no KV cache writes.
                normed = torch.empty_like(context_states)
                vllm_ops.rms_norm(normed, context_states, self._hidden_norm_weight, self._rms_norm_eps)
                _ = torch.ops.paiton_rdna4.nf4_w4a16_bf16_linear(
                    normed, self._nf4_kv_wq, self._nf4_kv_sw, 10240, 5120
                )
                return None
            desc = _build_cache_desc(self)
            if desc is not None:
                k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, sl_ptrs, ksb, kso, ksh, vsb, vso, vsh, block_size, is_fp8, cs, kw = desc
                per_layer = isinstance(context_slot_mapping, (list, tuple))
                keep_refs = []
                slot_is_i32 = 0
                # Populate the 5-layer slot-mapping pointer table, avoiding
                # int32->int64 conversion kernels whenever the HIP kernel accepts
                # int32 natively (`has_kv_ex`).
                if not per_layer:
                    sm = context_slot_mapping
                    if sm is None:
                        for i in range(5):
                            sl_ptrs[i] = 0
                    else:
                        if has_kv_ex and sm.dtype == torch.int32 and sm.is_contiguous():
                            slot_is_i32 = 1
                        elif sm.dtype != torch.int64 or not sm.is_contiguous():
                            sm = sm.to(torch.int64).contiguous()
                            keep_refs.append(sm)
                        p = sm.data_ptr()
                        for i in range(5):
                            sl_ptrs[i] = p
                else:
                    # Check if all non-None layers share int32 contiguous layout.
                    if has_kv_ex and all(
                        (s is None or (s.dtype == torch.int32 and s.is_contiguous()))
                        for s in context_slot_mapping[:5]
                    ):
                        slot_is_i32 = 1
                        for i in range(5):
                            sm = context_slot_mapping[i]
                            sl_ptrs[i] = 0 if sm is None else sm.data_ptr()
                    else:
                        for i in range(5):
                            sm = context_slot_mapping[i]
                            if sm is None:
                                sl_ptrs[i] = 0
                            else:
                                if sm.dtype != torch.int64 or not sm.is_contiguous():
                                    sm = sm.to(torch.int64).contiguous()
                                    keep_refs.append(sm)
                                sl_ptrs[i] = sm.data_ptr()

                pos_t = context_positions
                pos_is_i32 = 0
                if has_kv_ex and pos_t.dtype == torch.int32 and pos_t.is_contiguous():
                    pos_is_i32 = 1
                elif pos_t.dtype != torch.int64 or not pos_t.is_contiguous():
                    pos_t = pos_t.to(torch.int64).contiguous()

                dev = context_states.device
                stream = torch.cuda.current_stream(dev).cuda_stream
                used_fused_scaled = False
                # Three projection modes by batch size:
                # 1. Eager decode (M<=64, not capturing): reuse static scratch
                #    and call W4A16 directly (0 allocator traffic).
                # 2. Prefill (M>64): fused RMSNorm+FP8 + direct WMMA / unscaled
                #    rocBLAS FP8 whose row/col scales fold into the KV scatter.
                # 3. Graph capture / fallback: torch.ops custom op for traceability.
                if num_ctx <= 64 and w4a16_lib is not None and not torch.cuda.is_current_stream_capturing():
                    sc = cache_state["scratch"]
                    if sc is None or sc[0].device != dev:
                        sc = (
                            torch.empty((64, 5120), dtype=torch.bfloat16, device=dev),
                            torch.empty((64, 10240), dtype=torch.bfloat16, device=dev),
                        )
                        cache_state["scratch"] = sc
                    normed = sc[0][:num_ctx]
                    all_kv_flat = sc[1][:num_ctx]
                    vllm_ops.rms_norm(normed, context_states, self._hidden_norm_weight, self._rms_norm_eps)
                    rc_kv = w4a16_lib.rdna4_nf4_w4a16_bf16_gemm(
                        self._nf4_kv_wq.data_ptr(), self._nf4_kv_sw.data_ptr(),
                        normed.data_ptr(), all_kv_flat.data_ptr(),
                        num_ctx, 10240, 5120, 4, stream,
                    )
                    if rc_kv != 0:
                        raise RuntimeError(f"rdna4_nf4_w4a16_bf16_gemm failed rc={rc_kv} num_ctx={num_ctx}")
                elif num_ctx > 64 and use_prefill_fp8_kv and has_kv_scaled:
                    from .prefill_opt import nf4_prefill_fp8_rms_unscaled
                    all_kv_flat, x_sc, w_sc = nf4_prefill_fp8_rms_unscaled(
                        context_states, self._hidden_norm_weight, float(self._rms_norm_eps),
                        self._nf4_kv_wq, self._nf4_kv_sw, 10240, 5120,
                    )
                    used_fused_scaled = (x_sc is not None)
                else:
                    normed = torch.empty_like(context_states)
                    vllm_ops.rms_norm(normed, context_states, self._hidden_norm_weight, self._rms_norm_eps)
                    all_kv_flat = torch.ops.paiton_rdna4.nf4_w4a16_bf16_linear(
                        normed, self._nf4_kv_wq, self._nf4_kv_sw, 10240, 5120
                    )

                # Launch the single fused K-RMSNorm + NeoX RoPE + 5-layer KV scatter.
                if used_fused_scaled:
                    rc = sc_lib.rdna4_dflash_kv_norm_rope_cache_scaled(
                        all_kv_flat.data_ptr(), kw.data_ptr(), pos_t.data_ptr(), cs.data_ptr(),
                        x_sc.data_ptr(), w_sc.data_ptr(), 4096.0,
                        k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, sl_ptrs,
                        ksb, kso, ksh, vsb, vso, vsh,
                        num_ctx, int(cs.shape[0]), block_size, is_fp8, pos_is_i32, slot_is_i32,
                        float(self._rms_norm_eps), stream,
                    )
                else:
                    rc = sc_lib.rdna4_dflash_kv_norm_rope_cache_ex(
                        all_kv_flat.data_ptr(), kw.data_ptr(), pos_t.data_ptr(), cs.data_ptr(),
                        k_ptrs, v_ptrs, ks_ptrs, vs_ptrs, sl_ptrs,
                        ksb, kso, ksh, vsb, vso, vsh,
                        num_ctx, int(cs.shape[0]), block_size, is_fp8, pos_is_i32, slot_is_i32,
                        float(self._rms_norm_eps), stream,
                    )
                if rc != 0:
                    raise RuntimeError(f"rdna4_dflash_kv_norm_rope_cache failed rc={rc} num_ctx={num_ctx}")
                _STATS["kv_scatter_calls"] += 1
                if _STATS["kv_scatter_calls"] == 1:
                    sys.stderr.write(
                        f"[paiton_rdna4_opt.dflash2_fused] FIRST LIVE fused kv_norm_rope_cache "
                        f"(num_ctx={num_ctx}, fp8={is_fp8}, bs={block_size}, pos_i32={pos_is_i32}, slot_i32={slot_is_i32})\n"
                    )
                    sys.stderr.flush()
                return None
        return orig_precompute(context_states, context_positions, context_slot_mapping)

    model.precompute_and_store_context_kv = types.MethodType(_fused_precompute_and_store_context_kv, model)
    model._paiton_opt_kv_scatter_bound = True
    sys.stderr.write("[paiton_rdna4_opt.dflash2_fused] bound fused precompute_and_store_context_kv (49x faster KV scatter)\n")
    sys.stderr.flush()


# Hook registration point: called when `qwen3_dflash` (base class module of
# `qwen3_dflash2`) is imported. Replaces `DFlashQwen3Model._project_context_kv`
# with our exact-BF16 W4A16 sliced projection and optionally hooks
# `DFlashQwen3Attention.forward` to use single-kernel QK-Norm + NeoX RoPE.
def hook_qwen3_dflash(module):
    """Accelerate DFlashQwen3Model._project_context_kv via EXACT-BF16-activation NF4-W4A16 sliced from qkv_proj.

    Eliminates the -3.63pp acceptance regression seen with FP8-activation NF4-A8 (cos=0.999997 even
    under 100x channel outliers!), saves -0.44..-0.49 ms/step and +77.9 MB VRAM!
    """
    if getattr(module, "_paiton_opt_dflash_kv_nf4", False):
        return
    cls = getattr(module, "DFlashQwen3Model", None)
    if cls is None or not hasattr(cls, "_project_context_kv"):
        return
    _ensure_ops_registered()
    _load_c4_w4a16_lib()
    orig_proj = cls._project_context_kv

    # Fast context-KV projection fallback (used when `_fused_precompute_and_store_context_kv`
    # is disabled or when callers invoke `_project_context_kv` directly).
    @wraps(orig_proj)
    def _fast_project_context_kv(self, context_states, num_ctx, num_layers, num_kv_heads, head_dim):
        if (
            _ensure_nf4_kv_weights(self, context_states.device, use_w4a16=True)
            and context_states.dtype == torch.bfloat16
            and context_states.shape[-1] == 5120
        ):
            normed = torch.empty_like(context_states)
            module.ops.rms_norm(normed, context_states, self._hidden_norm_weight, self._rms_norm_eps)
            all_kv_flat = torch.ops.paiton_rdna4.nf4_w4a16_bf16_linear(
                normed, self._nf4_kv_wq, self._nf4_kv_sw, 10240, 5120
            )
            all_kv = (
                all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
                .permute(2, 1, 0, 3, 4)
                .contiguous()
            )
            return all_kv[0], all_kv[1]

        return orig_proj(self, context_states, num_ctx, num_layers, num_kv_heads, head_dim)

    cls._project_context_kv = _fast_project_context_kv
    # Optional standalone QK-Norm + NeoX RoPE fusion on `DFlashQwen3Attention.forward`
    # (also sets `_paiton_opt_qk_fused = True` checked by the layer megakernel above).
    if os.environ.get("PAITON_OPT_DFLASH2_QK_FUSED", "0") == "1":
        attn_cls = getattr(module, "DFlashQwen3Attention", None)
        c4 = _load_c4_lib()
        if attn_cls is not None and hasattr(c4, "rdna4_dflash_qk_norm_rope") and not getattr(attn_cls, "_paiton_opt_qk_fused", False):
            orig_attn_fwd = attn_cls.forward

            @wraps(orig_attn_fwd)
            def _fast_attn_fwd(self, positions, hidden_states):
                if (
                    self.q_size == 4096
                    and self.kv_size == 1024
                    and self.head_dim == 128
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.ndim == 2
                    and getattr(self.rotary_emb, "rotary_dim", 0) == 128
                    and getattr(self.rotary_emb, "is_neox_style", False)
                    and self.rotary_emb.cos_sin_cache.dtype in (torch.bfloat16, torch.float32)
                    and positions.dtype in (torch.int64, torch.int32)
                ):
                    qkv, _ = self.qkv_proj(hidden_states)
                    q, k = torch.ops.paiton_rdna4.dflash_qk_norm_rope(
                        qkv,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.rotary_emb.cos_sin_cache,
                        positions,
                        float(self.q_norm.variance_epsilon),
                    )
                    v = qkv[:, 5120:]
                    attn_output = self.attn(q, k, v)
                    output, _ = self.o_proj(attn_output)
                    return output
                return orig_attn_fwd(self, positions, hidden_states)

            attn_cls.forward = _fast_attn_fwd
            attn_cls._paiton_opt_qk_fused = True
            sys.stderr.write("[paiton_rdna4_opt.dflash2_fused] hooked DFlashQwen3Attention.forward (1-kernel QK-Norm+NeoX-RoPE)\n")
            sys.stderr.flush()
    module._paiton_opt_dflash_kv_nf4 = True
    sys.stderr.write("[paiton_rdna4_opt.dflash2_fused] hooked qwen3_dflash._project_context_kv (EXACT-BF16 W4A16)\n")
    sys.stderr.flush()
