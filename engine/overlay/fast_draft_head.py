"""Shared Hadamard-128 INT2 LM head, exact sparse Top-K, lazy scatter, and HIP rejection sampling.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Hooks the output-projection and verification pipeline (vLLM LogitsProcessor,
Paiton VerifyHead, DFlash2 drafter LM head, and RejectionSampler) over the
248,320-token Qwen3.8-27B vocabulary. Computing full BF16 logits streams
2.54 GB of weights per call; stock Paiton narrows this with Triton INT2
prescreening, but still relies on PyTorch dense topk()/gather(), scatters
reranked logits into a dense [M, 248320] tensor, and scans the full 248K
vocabulary in Python/Triton rejection sampling.

Replaces that entire end-of-step chain with three HIP libraries that never
materialize dense logits on normal speculative steps:
  1. c1_int2_lmhead_had_fp8.so: shares one 357.6 MB Hadamard-128 INT2 prescreen
     matrix between target verify_head and DFlash2 draft_head (FP8 WMMA for
     M<=32, IU4 WMMA 8w x 2nt for 33<=M<=64), followed by exact BF16 reranking
     of only the top R<=128 candidates.
  2. c1_fast_topk.so: replaces PyTorch topk/gather with an exact 2-pass
     lower-bound filter and fused bitonic post-rerank selection, plus lazy
     O(M*R) sparse scatter materialized only if a grammar/fallback path reads
     the dense logit buffer.
  3. c1_sparse_rejection.so: runs penalties, temperature, top-k/top-p, block
     verification, and Murmur3/Philox Gumbel resampling directly on the R<=128
     sparse candidates in ~20 us.
"""
import ctypes as C
from functools import wraps
import inspect
import linecache
import os
from pathlib import Path
import sys
import textwrap

import torch
from vllm.triton_utils import tl, triton

# Cached Triton fallback kernel (stock _draft_head_int2 with dense Y store stripped).
_NOY_KERNEL = None
# Lazy singleton handles for the three custom HIP shared objects.
_HIP_LIB = None
_TOPK_LIB = None
_REJ_LIB = None
# Per-device static scratch buffers for sparse rejection sampling.
_REJ_SCRATCH: dict = {}
_REJ_CALLS = 0
# Handoff state from verify_head -> RejectionSampler:
#   - _LAST_VERIFY_SPARSE: (y_ptr, m_act, idx, ex, R, vocab_n) exact FP32 sparse logits.
#   - _CAN_DEFER_SCATTER: set by before_compute_logits when no grammar mask will read dense Y.
#   - _DEFERRED_SCATTER: closure tuple to lazily materialize dense Y ONLY on fallback.
_LAST_VERIFY_SPARSE = None
_CAN_DEFER_SCATTER = False
_DEFERRED_SCATTER = None
# Maps DFlash2Speculator.draft_logits.data_ptr() -> (cached_candidate_ids, top_k, n_steps).
_DRAFT_LOGITS_META: dict[int, tuple] = {}
# Shared packed Hadamard-128 INT2 LM head cache keyed by (w_bf16.data_ptr(), N, K),
# allowing target verify_head and DFlash2 draft_head to share a single 357.6 MB weight copy.
_HIP_HEAD_CACHE: dict[tuple[int, int, int], dict] = {}
_HIP_CALLS = 0
_HIP_IU4_CALLS = 0


# Cached environment config so decode-loop calls avoid repeated os.environ parsing.
_CFG_CACHE = {}


def _get_cfg():
    # Parse LM-head, Top-K, and sparse-rejection flags once per process.
    if not _CFG_CACHE:
        def _b(name, default='0'):
            return os.environ.get(name, default).strip().lower() in ('1', 'on', 'true')
        def _i(name, default):
            try:
                return int(os.environ.get(name, str(default)) or default)
            except Exception:
                return default
        kc = _i('PAITON_OPT_LMHEAD_HAD_KC', 6)
        iu4_kc = _i('PAITON_OPT_LMHEAD_HAD_IU4_KC', 6)
        _CFG_CACHE.update({
            'hip_lmhead': _b('PAITON_OPT_HIP_LMHEAD', '0'),
            'had_fp8': _b('PAITON_OPT_LMHEAD_HAD_FP8', '0'),
            # Candidates kept per 128-vocab block in HAD128-FP8 (supported: 4, 6, 8, 12).
            'had_fp8_kc': kc if kc in (4, 6, 8, 12) else 6,
            'had_iu4': _b('PAITON_OPT_LMHEAD_HAD_IU4', '0'),
            # Crossover threshold: M<=32 is bandwidth-bound (FP8 WMMA), M>=33 shifts
            # compute-bound where RDNA4 IU4 WMMA doubles throughput.
            'had_iu4_min_m': _i('PAITON_OPT_LMHEAD_HAD_IU4_MIN_M', 33),
            # Candidates kept per 256-vocab block in HAD128-IU4 (supported: 4, 6, 8).
            'had_iu4_kc': iu4_kc if iu4_kc in (4, 6, 8) else 6,
            'hip_topk': _b('PAITON_OPT_HIP_TOPK', '1'),
            'sparse_block_verify': _b('PAITON_OPT_SPARSE_BLOCK_VERIFY', '1'),
        })
    return _CFG_CACHE


def _use_hip_lmhead() -> bool:
    return _get_cfg()['hip_lmhead']


def _use_had_fp8_lmhead() -> bool:
    return _get_cfg()['had_fp8']


def _had_fp8_kc() -> int:
    return _get_cfg()['had_fp8_kc']


def _use_had_iu4_lmhead() -> bool:
    return _get_cfg()['had_iu4']


def _had_iu4_min_m() -> int:
    return _get_cfg()['had_iu4_min_m']


def _had_iu4_kc() -> int:
    return _get_cfg()['had_iu4_kc']


def _use_hip_topk() -> bool:
    return _get_cfg()['hip_topk']


def _load_topk_lib():
    # Load c1_fast_topk.so (exact 2-pass Top-K gather, sparse O(M*R) clear/scatter,
    # and fused bitonic post-rerank Top-K for draft_head).
    global _TOPK_LIB
    if _TOPK_LIB is not None:
        return _TOPK_LIB
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / 'bin' / 'c1_fast_topk.so',
        here.parent / 'bin' / 'c1_fast_topk.so',
        Path('/opt/engine/bin/c1_fast_topk.so'),
    ]
    so_path = None
    for p in candidates:
        if p.is_file():
            so_path = p
            break
    if so_path is None:
        return None
    lib = C.CDLL(str(so_path), mode=C.RTLD_LOCAL)
    V, I, L = C.c_void_p, C.c_int, C.c_int64
    # Exact 2-pass lower-bound Top-K over prescreen candidates (bm, bi) -> top-R token IDs:
    #   (bm_fp32, bi_i32, out_idx_i32, M, num_cands, R, stream)
    lib.rdna4_fast_topk_gather.argtypes = [V, V, V, I, I, I, V]
    lib.rdna4_fast_topk_gather.restype = I
    # Reset only the R previously written columns per row back to -inf:
    #   (Y_bf16, prev_idx_i32, clear_M, stride_y, R, stream)
    lib.rdna4_sparse_clear_bf16.argtypes = [V, V, I, L, I, V]
    lib.rdna4_sparse_clear_bf16.restype = I
    # Scatter R exact reranked logits into Y_bf16 and record their indices in prev_idx:
    #   (Y_bf16, prev_idx_i32, new_idx_i32, new_val_fp32, M, stride_y, R, stream)
    lib.rdna4_sparse_scatter_bf16.argtypes = [V, V, V, V, I, L, I, V]
    lib.rdna4_sparse_scatter_bf16.restype = I
    # Fused post-rerank Top-K for draft_head: masks vocab padding (>= limit), runs
    # bitonic Top-K, adds org_vocab_start_index, applies scale & optional tanh soft_cap:
    #   (idx_i32, ex_fp32, out_ids_i64, out_vals_fp32, M, R, K, limit, vocab_start, scale, soft_cap, stream)
    if hasattr(lib, 'rdna4_rerank_topk_post'):
        lib.rdna4_rerank_topk_post.argtypes = [V, V, V, V, I, I, I, I, L, C.c_float, C.c_float, V]
        lib.rdna4_rerank_topk_post.restype = I
    _TOPK_LIB = lib
    sys.stderr.write(f'[paiton_rdna4_opt.fast_head] loaded HIP fast_topk + sparse_scatter {so_path}\n')
    sys.stderr.flush()
    return _TOPK_LIB


def _load_hip_lib():
    # Load c1_int2_lmhead_had_fp8.so (Hadamard-128 INT2 prescreen in FP8/IU4 WMMA
    # plus exact BF16 reranking over only the top R candidates).
    global _HIP_LIB
    if _HIP_LIB is not None:
        return _HIP_LIB
    here = Path(__file__).resolve().parent
    had_so = None
    for p in (
        here.parent.parent / 'bin' / 'c1_int2_lmhead_had_fp8.so',
        here.parent / 'bin' / 'c1_int2_lmhead_had_fp8.so',
        Path('/opt/engine/bin/c1_int2_lmhead_had_fp8.so'),
    ):
        if p.is_file():
            had_so = p
            break
    if had_so is None:
        raise FileNotFoundError('c1_int2_lmhead_had_fp8.so not found in engine/bin or /opt/engine/bin')
    lib = C.CDLL(str(had_so), mode=C.RTLD_LOCAL)
    V, I, L = C.c_void_p, C.c_int, C.c_int64
    # HAD128-FP8 prescreen (M<=32, 128-vocab blocks):
    #   (wq, sz, x_bf16, xf_scratch, as_scratch, xs_scratch, bm_out, bi_out,
    #    M, N, K, waves, kc, stream)
    lib.rdna4_int2_lmhead_had_fp8_topkc.argtypes = [V] * 8 + [I] * 5 + [V]
    lib.rdna4_int2_lmhead_had_fp8_topkc.restype = I
    # HAD128-IU4 prescreen (33<=M<=64, 256-vocab blocks, fixed 8w x 2nt):
    #   (wq, sz, x_bf16, xf_scratch, as_scratch, xs_scratch, bm_out, bi_out,
    #    M, N, K, kc, stream)
    lib.rdna4_int2_lmhead_had_iu4_topkc.argtypes = [V] * 8 + [I] * 4 + [V]
    lib.rdna4_int2_lmhead_had_iu4_topkc.restype = I
    # Exact BF16 dot-product rerank over only the selected R token IDs:
    #   (x_bf16, w_bf16, idx_i32, ex_fp32_out, M, K, w_stride0, R, stream)
    lib.rdna4_rerank_exact_bf16.argtypes = [V, V, V, V, I, I, L, I, V]
    lib.rdna4_rerank_exact_bf16.restype = I
    lib._has_had_iu4 = True
    lib._is_had_fp8 = True
    _HIP_LIB = lib
    iu4_str = f", iu4_min_m={_had_iu4_min_m()}, iu4_kc={_had_iu4_kc()}" if _use_had_iu4_lmhead() else ""
    sys.stderr.write(f'[paiton_rdna4_opt.fast_head] loaded HAD128-FP8/IU4 HIP int2 LM_HEAD {had_so} (kc={_had_fp8_kc()}{iu4_str})\n')
    sys.stderr.flush()
    return _HIP_LIB


@torch.no_grad()
def _fwht128_rows(x: torch.Tensor) -> torch.Tensor:
    # Orthogonal 128-point Fast Walsh-Hadamard Transform along the last dimension.
    # Spreading weight outliers evenly across each 128-element group dramatically
    # improves 2-bit asymmetric quantization recall for prescreening while staying
    # orthogonal (so applying the identical FWHT-128 to x in-kernel preserves dot products).
    import math
    orig = x.shape
    v = x.reshape(-1, 128).float().clone()
    h = 1
    while h < 128:
        v = v.view(-1, 128 // (2 * h), 2, h)
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        v = torch.stack([a + b, a - b], dim=2).view(-1, 128)
        h *= 2
    return (v * (1.0 / math.sqrt(128.0))).view(orig)


@torch.no_grad()
def _pack_hip_int2_had_fp8(w_bf16: torch.Tensor):
    # Repack the [248320, 5120] BF16 LM-head weight matrix once at startup into
    # RDNA4 WMMA-friendly Hadamard-128 2-bit quantized layout (~357.6 MB total):
    #   - wq: [n_pad//16, K//128, 32, 4] int32 (16 2-bit weights per int32)
    #   - sz: [n_pad//16, K//128, 16] int32 packing (BF16 scale | BF16 lo << 16)
    dev = w_bf16.device
    n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    n_pad = ((n + 15) // 16) * 16
    ng = k // 128

    wq = torch.zeros((n_pad // 16, ng, 32, 4), dtype=torch.int32, device=dev)
    sz = torch.zeros((n_pad // 16, ng, 16), dtype=torch.int32, device=dev)
    # Interleaved 2-bit shift order matches the in-register byte/bit unpack in
    # c1_int2_lmhead_had_fp8.so so each wave32 lane decodes 4-bit/FP8 WMMA operands
    # with minimal bitfield shifts and zero bank conflicts.
    shifts = torch.tensor(
        [0, 8, 16, 24, 2, 10, 18, 26, 4, 12, 20, 28, 6, 14, 22, 30],
        dtype=torch.int32, device=dev,
    )

    # Process in 8192-row chunks to keep transient FP32 FWHT memory small (~160 MB).
    CH = 8192
    for i in range(0, n, CH):
        j = min(i + CH, n)
        cnt = j - i
        cnt_pad = ((cnt + 15) // 16) * 16
        # 1) Rotate each 128-element K-group with FWHT-128 and zero-pad tail rows to multiple of 16.
        w_f = _fwht128_rows(w_bf16[i:j])
        if cnt_pad != cnt:
            w_f = torch.cat([w_f, torch.zeros((cnt_pad - cnt, k), dtype=torch.float32, device=dev)], dim=0)
        # 2) Per-group-128 asymmetric 2-bit quantization: w ~= sc * q + lo_eff, q in {0, 1, 2, 3}.
        wg = w_f.view(cnt_pad, ng, 128)
        lo = wg.amin(dim=-1)
        hi = wg.amax(dim=-1)
        sc = ((hi - lo) / 3.0).clamp_min(1e-8)
        zp = torch.round(-lo / sc).clamp(0, 3)
        q = torch.round(wg / sc.unsqueeze(-1) + zp.unsqueeze(-1)).clamp(0, 3).to(torch.int32)

        # 3) Pack BF16 scale (low 16 bits) and BF16 offset -(zp*sc) (high 16 bits) per (16-row tile, group).
        sc_u16 = sc.to(torch.bfloat16).view(torch.uint16).view(cnt_pad // 16, 16, ng).permute(0, 2, 1)
        lo_u16 = (-(zp * sc)).to(torch.bfloat16).view(torch.uint16).view(cnt_pad // 16, 16, ng).permute(0, 2, 1)
        sz[i // 16 : (i + cnt_pad) // 16] = sc_u16.to(torch.int32) | (lo_u16.to(torch.int32) << 16)

        # 4) Bit-pack 16 consecutive 2-bit codes into each int32 and permute into WMMA lane layout.
        qv = q.view(cnt_pad // 16, 16, ng, 4, 2, 16)
        packed = (qv << shifts).sum(dim=-1).to(torch.int32)
        wq[i // 16 : (i + cnt_pad) // 16] = packed.permute(0, 2, 4, 1, 3).reshape(cnt_pad // 16, ng, 32, 4)
        del w_f, wg, lo, hi, sc, zp, q, qv, packed

    return wq.contiguous(), sz.contiguous()


def _get_or_build_hip_head(lp, lm_head, dh):
    # Return the shared Hadamard-128 INT2 head entry for lm_head, building it once
    # on first non-capturing call and freeing stock Paiton's redundant Triton INT2 copy.
    w, wsc = dh._head_matrix(lm_head)
    if w is None or wsc is not None or w.dtype != torch.bfloat16 or w.dim() != 2:
        return None
    n, k = int(w.shape[0]), int(w.shape[1])
    if k % 128 != 0:
        return None
    # Key by underlying BF16 weight pointer so target verify_head and DFlash2 draft_head
    # (which share the exact same lm_head weight tensor) share one packed INT2 copy.
    key = (w.data_ptr(), n, k)
    entry = _HIP_HEAD_CACHE.get(key)
    if entry is not None:
        return entry

    # HIP graph safety: never pack weights or call empty_cache() inside graph capture.
    if torch.cuda.is_current_stream_capturing():
        return None

    _load_hip_lib()
    dev = w.device
    # Zero-extra-VRAM trick: replace stock Paiton's ~360 MB Triton INT2 tensors on `lp`
    # and in `dh._HEAD_CACHE` with 1-element sentinels (keeping `wq is not None` truthy
    # for upstream armed checks), then reclaim that VRAM before allocating our packed copy.
    sentinel_u8 = torch.empty(1, dtype=torch.uint8, device=dev)
    sentinel_bf16 = torch.empty(1, dtype=torch.bfloat16, device=dev)
    nblk_orig = getattr(lp, '_paiton_nblk', getattr(lp, '_radiance_nblk', (n + 63) // 64))
    for attr, val in (
        ('_radiance_wq', sentinel_u8), ('_paiton_wq', sentinel_u8),
        ('_radiance_scale', sentinel_bf16), ('_paiton_scale', sentinel_bf16),
        ('_radiance_zs', sentinel_bf16), ('_paiton_zs', sentinel_bf16),
    ):
        if hasattr(lp, attr):
            setattr(lp, attr, val)
    if key in dh._HEAD_CACHE:
        dh._HEAD_CACHE[key] = (sentinel_u8, sentinel_bf16, sentinel_bf16, n, nblk_orig)
    torch.cuda.empty_cache()

    wq, sz = _pack_hip_int2_had_fp8(w.data)
    nblk64 = (n + 63) // 64
    nblk128 = (n + 127) // 128
    nblk256 = (n + 255) // 256
    # Size block-candidate scratch to accommodate either 64- or 128-vocab block modes.
    max_cands = max(nblk64 * 8, nblk128 * 16)
    ng = k // 128
    max_m = 64

    # Pre-allocate persistent scratch buffers once (zero per-step allocations, graph-safe).
    # Keep separate draft (idx_d_buf/ex_d_buf) and verify (idx_v_buf/ex_v_buf) output
    # buffers so verify_head's stashed sparse logits are never overwritten by a draft call.
    entry = {
        'wq': wq,
        'sz': sz,
        'is_had': True,
        'xf_buf': torch.empty((max_m, k), dtype=torch.uint8, device=dev),
        'as_buf': torch.empty((max_m, ng), dtype=torch.float32, device=dev),
        'xs_buf': torch.empty((max_m, ng), dtype=torch.float32, device=dev),
        'bm_buf': torch.empty((max_m, max_cands), dtype=torch.float32, device=dev),
        'bi_buf': torch.empty((max_m, max_cands), dtype=torch.int32, device=dev),
        'idx_d_buf': torch.empty((max_m, 256), dtype=torch.int32, device=dev),
        'ex_d_buf': torch.empty((max_m, 256), dtype=torch.float32, device=dev),
        'idx_v_buf': torch.empty((max_m, 256), dtype=torch.int32, device=dev),
        'ex_v_buf': torch.empty((max_m, 256), dtype=torch.float32, device=dev),
        'n': n,
        'k': k,
        'nblk64': nblk64,
        'nblk128': nblk128,
        'nblk256': nblk256,
        'max_m': max_m,
    }
    _HIP_HEAD_CACHE[key] = entry
    tot_mb = (wq.numel() * 4 + sz.numel() * 4) / 1e6
    tag = f'HAD128-FP8 (w8k{_had_fp8_kc()})'
    sys.stderr.write(
        f'[paiton_rdna4_opt.fast_head] packed shared {tag} HIP int2 LM_HEAD ({n}x{k}) '
        f'{tot_mb:.1f}MB (freed Triton copy -> 0MB extra VRAM)\n'
    )
    sys.stderr.flush()
    return entry


# Triton fallback kernel: clears only the R previously scattered indices per row
# back to -inf when c1_fast_topk.so is unavailable (O(M*R) instead of O(M*248320)).
@triton.jit
def _sparse_clear_kernel(
    Y,
    PREV_IDX,
    stride_y,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    row_base = m * R + offs
    old_idx = tl.load(PREV_IDX + row_base, mask=mask, other=-1).to(tl.int64)
    valid = mask & (old_idx >= 0)
    tl.store(Y + m * stride_y + tl.where(valid, old_idx, 0), float('-inf'), mask=valid)
    tl.store(PREV_IDX + row_base, -1, mask=mask)


# Triton fallback kernel: scatters the R exact reranked logits into dense Y and
# records their indices in PREV_IDX for the next O(M*R) clear.
@triton.jit
def _sparse_scatter_kernel(
    Y,
    PREV_IDX,
    NEW_IDX,
    NEW_VAL,
    stride_y,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    row_base = m * R + offs
    new_idx = tl.load(NEW_IDX + row_base, mask=mask, other=-1).to(tl.int64)
    new_val = tl.load(NEW_VAL + row_base, mask=mask, other=float('-inf')).to(tl.bfloat16)
    valid = mask & (new_idx >= 0)
    tl.store(Y + m * stride_y + tl.where(valid, new_idx, 0), new_val, mask=valid)
    tl.store(PREV_IDX + row_base, tl.where(valid, new_idx, -1).to(tl.int32), mask=mask)


def _get_noy_kernel(dh):
    # Fallback helper when HIP LM head is disabled: clones stock Paiton's Triton
    # _draft_head_int2 kernel with its dense `tl.store(Y + ...)` stripped out so
    # prescreening skips writing [M, 248320] BF16 and emits only block candidates (bm, bi).
    global _NOY_KERNEL
    if _NOY_KERNEL is not None:
        return _NOY_KERNEL
    src = textwrap.dedent(inspect.getsource(dh._draft_head_int2.fn))
    store_snippet = (
        'tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),\n'
        '             mask=mask_n[None, :])'
    )
    if store_snippet not in src:
        # Line-based fallback in case upstream whitespace/formatting shifted slightly.
        lines = src.splitlines()
        out_lines = []
        skip_next = False
        removed = False
        for line in lines:
            if skip_next:
                skip_next = False
                continue
            if 'tl.store(Y +' in line:
                removed = True
                if ')' not in line:
                    skip_next = True
                continue
            out_lines.append(line)
        if not removed:
            raise RuntimeError('Cannot locate tl.store(Y + ...) in _draft_head_int2')
        src = '\n'.join(out_lines) + '\n'
    else:
        src = src.replace(store_snippet, 'pass', 1)
    src = src.replace('def _draft_head_int2(', 'def _draft_head_int2_noy(', 1)
    if not src.lstrip().startswith('@triton.jit'):
        src = '@triton.jit\n' + src
    # Register synthetic source in linecache so Triton's AST compiler can inspect it.
    filename = '<paiton-rdna4-opt-draft-head-int2-noy>'
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    ns = dict(vars(dh))
    exec(compile(src, filename, 'exec'), ns)
    _NOY_KERNEL = ns['_draft_head_int2_noy']
    return _NOY_KERNEL


def _import_drafthead():
    # Support both current `paiton_drafthead` and legacy `radiance_drafthead` module names.
    try:
        import paiton_drafthead as dh
        return dh
    except ImportError:
        import radiance_drafthead as dh
        return dh


def _lp_attr(lp, suffix, default=None):
    # Read Paiton attributes attached to LogitsProcessor with legacy radiance fallback.
    v = getattr(lp, '_paiton_' + suffix, None)
    if v is not None:
        return v
    return getattr(lp, '_radiance_' + suffix, default)


def _run_int2_and_rerank(lp, lm_head, hidden_states, rerank, kcand, is_verify=False):
    # Shared core pipeline for BOTH DFlash2 draft_head (is_verify=False) and target
    # verify_head (is_verify=True):
    #   Stage 1: Hadamard-128 INT2 prescreening across 248,320 vocab -> block candidates (bm, bi)
    #   Stage 2: Exact 2-pass HIP Top-K gather -> top `rerank` (R<=128) token IDs
    #   Stage 3: Exact BF16 matvec rerank on only those R rows -> exact FP32 logits `ex`
    global _HIP_CALLS, _HIP_IU4_CALLS
    dh = _import_drafthead()
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    m, k = int(x.shape[0]), int(x.shape[1])

    # Fast RDNA4 EXACT-BF16 HIP int2 LM_HEAD + HIP BF16 rerank path
    if _use_hip_lmhead() and m > 0 and x.dtype == torch.bfloat16:
        hip_entry = _get_or_build_hip_head(lp, lm_head, dh)
        if hip_entry is not None and m <= hip_entry['max_m']:
            x_c = x.contiguous()
            w, _ = dh._head_matrix(lm_head)
            n = hip_entry['n']
            lib = _load_hip_lib()
            stream = torch.cuda.current_stream(x_c.device).cuda_stream
            if hip_entry.get('is_had', False):
                # Stage 1A (M >= had_iu4_min_m, default 33): HAD128-IU4 WMMA (256-vocab blocks).
                # At higher decode/verify row counts, IU4 WMMA doubles math throughput.
                if _use_had_iu4_lmhead() and getattr(lib, '_has_had_iu4', False) and m >= _had_iu4_min_m():
                    waves = 8
                    kc = _had_iu4_kc()
                    nblk = hip_entry['nblk256']
                    cands = nblk * kc
                    bm_view = hip_entry['bm_buf'].view(-1)[: m * cands].view(m, cands)
                    bi_view = hip_entry['bi_buf'].view(-1)[: m * cands].view(m, cands)
                    rc = lib.rdna4_int2_lmhead_had_iu4_topkc(
                        hip_entry['wq'].data_ptr(), hip_entry['sz'].data_ptr(),
                        x_c.data_ptr(), hip_entry['xf_buf'].data_ptr(),
                        hip_entry['as_buf'].data_ptr(), hip_entry['xs_buf'].data_ptr(),
                        bm_view.data_ptr(), bi_view.data_ptr(),
                        m, n, k, kc, stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f'rdna4_int2_lmhead_had_iu4_topkc failed rc={rc} m={m} n={n} k={k}')
                    mode_lbl = 'HAD128-IU4'
                    _HIP_IU4_CALLS += 1
                    if _HIP_IU4_CALLS == 1:
                        sys.stderr.write(
                            f'[paiton_rdna4_opt.fast_head] FIRST LIVE HAD128-IU4 HIP int2 call (m={m}, w8nt2k{kc}, cands={cands}, R={rerank})\n'
                        )
                        sys.stderr.flush()
                # Stage 1B (M <= 32): HAD128-FP8 WMMA (128-vocab blocks).
                # Memory-bandwidth-bound regime where FP8 WMMA maximizes prescreen recall.
                else:
                    waves = 8
                    kc = _had_fp8_kc()
                    nblk = hip_entry['nblk128']
                    cands = nblk * kc
                    bm_view = hip_entry['bm_buf'].view(-1)[: m * cands].view(m, cands)
                    bi_view = hip_entry['bi_buf'].view(-1)[: m * cands].view(m, cands)
                    rc = lib.rdna4_int2_lmhead_had_fp8_topkc(
                        hip_entry['wq'].data_ptr(), hip_entry['sz'].data_ptr(),
                        x_c.data_ptr(), hip_entry['xf_buf'].data_ptr(),
                        hip_entry['as_buf'].data_ptr(), hip_entry['xs_buf'].data_ptr(),
                        bm_view.data_ptr(), bi_view.data_ptr(),
                        m, n, k, waves, kc, stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f'rdna4_int2_lmhead_had_fp8_topkc failed rc={rc} m={m} n={n} k={k}')
                    mode_lbl = 'HAD128-FP8'

            # Stage 2: Select top-R candidate token IDs from block maxima (exact 2-pass HIP Top-K
            # replaces slow PyTorch dense topk()+gather() with zero extra allocations).
            tk_lib = _load_topk_lib() if (_use_hip_topk() and rerank <= 256) else None
            if tk_lib is not None:
                idx_buf = hip_entry['idx_v_buf'] if is_verify else hip_entry['idx_d_buf']
                idx = idx_buf.view(-1)[: m * rerank].view(m, rerank)
                rc_tk = tk_lib.rdna4_fast_topk_gather(
                    bm_view.data_ptr(), bi_view.data_ptr(), idx.data_ptr(),
                    m, cands, rerank, stream,
                )
                if rc_tk != 0:
                    raise RuntimeError(f'rdna4_fast_topk_gather failed rc={rc_tk} m={m} cands={cands} r={rerank}')
            else:
                idx = bi_view.gather(1, bm_view.topk(rerank, dim=1).indices).contiguous()

            # Stage 3: Exact BF16 dot products on only the top-R vocabulary rows -> FP32 `ex`.
            if rerank <= 256:
                ex_buf = hip_entry['ex_v_buf'] if is_verify else hip_entry['ex_d_buf']
                ex = ex_buf.view(-1)[: m * rerank].view(m, rerank)
            else:
                ex = torch.empty((m, rerank), dtype=torch.float32, device=x_c.device)
            rc2 = lib.rdna4_rerank_exact_bf16(
                x_c.data_ptr(), w.data_ptr(), idx.data_ptr(), ex.data_ptr(),
                m, k, w.stride(0), rerank, stream,
            )
            if rc2 != 0:
                raise RuntimeError(f'rdna4_rerank_exact_bf16 failed rc={rc2} m={m} r={rerank}')
            _HIP_CALLS += 1
            if _HIP_CALLS == 1:
                sys.stderr.write(
                    f'[paiton_rdna4_opt.fast_head] FIRST LIVE {mode_lbl} HIP int2 call (m={m}, w{waves}k{kc}, R={rerank})\n'
                )
                sys.stderr.flush()
            return idx, ex, m, m, n

    # Fallback path (when HIP LM head is disabled or M > 64): run stock Paiton's Triton
    # INT2 prescreen with the dense Y write stripped (_get_noy_kernel), followed by Triton rerank.
    # If _wq was already replaced by our 1-byte sentinel, return None so caller uses exact head.
    wq_orig = _lp_attr(lp, 'wq')
    if wq_orig is None or wq_orig.numel() <= 1:
        return None, None, m, m, int(_lp_attr(lp, 'n', 0))
    noy = _get_noy_kernel(dh)
    M = dh._pow2_at_least(m)
    if M != m:
        x = torch.cat([x, x.new_zeros(M - m, k)])
    x = x.contiguous()

    n = _lp_attr(lp, 'n')
    nblk = _lp_attr(lp, 'nblk')
    scale_orig = _lp_attr(lp, 'scale')
    zs_orig = _lp_attr(lp, 'zs')
    ng = k // dh.GROUP
    xs = x.reshape(M, ng, dh.GROUP).float().sum(-1).contiguous()
    y_dummy = xs
    bm = torch.empty(M, nblk * kcand, dtype=torch.float32, device=x.device)
    bi = torch.empty(M, nblk * kcand, dtype=torch.int32, device=x.device)
    noy[(nblk,)](
        x, xs, wq_orig, scale_orig, zs_orig, y_dummy, bm, bi,
        k, n, wq_orig.stride(0), scale_orig.stride(0), xs.stride(0),
        nblk, kcand, G=dh.GROUP, BLOCK_M=M, BLOCK_N=dh.BLOCK_N, **dh._cfg_for(M),
    )

    w, wsc = dh._head_matrix(lm_head)
    if w is None or w.shape != (n, k) or (wsc is None and w.dtype not in (torch.bfloat16, torch.float16)):
        return None, None, m, M, n
    idx = bi.gather(1, bm.topk(rerank, dim=1).indices).contiguous()
    ex = torch.empty(M, rerank, dtype=torch.float32, device=x.device)
    if wsc is not None:
        dh._rerank_exact[(M, rerank)](
            x, w.view(torch.uint8), wsc, idx, ex, k, w.stride(0),
            R=rerank, BLOCK_K=512, FP8=True, num_warps=4,
        )
    else:
        dh._rerank_exact[(M, rerank)](
            x, w, x, idx, ex, k, w.stride(0),
            R=rerank, BLOCK_K=512, FP8=False, num_warps=4,
        )
    return idx, ex, m, M, n


def hook_logits_processor(module):
    # Hook vLLM's LogitsProcessor.get_top_k_tokens (called by DFlash2 draft_head).
    # Stock Paiton materializes a dense [M, 248320] logit buffer and then runs topk();
    # we bypass dense logits completely and select top-k directly from the R reranked rows.
    cls = getattr(module, 'LogitsProcessor', None)
    if cls is None or getattr(cls, '_paiton_opt_sparse_topk', False):
        return
    orig_get_top_k = cls.get_top_k_tokens

    @wraps(orig_get_top_k)
    def get_top_k_tokens(self, lm_head, hidden_states, k, embedding_bias=None):
        # Engage only for TP=1, bias-free, positive-scale topk_only draft heads armed by Paiton.
        if (
            (_lp_attr(self, 'topk_only', False))
            and lm_head.tp_size == 1
            and embedding_bias is None
            and (self.scale > 0.0 or self.scale == 1.0)
        ):
            if _lp_attr(self, 'wq') is None:
                return orig_get_top_k(self, lm_head, hidden_states, k, embedding_bias)
            dh = _import_drafthead()
            rerank_env = int(os.environ.get('PAITON_OPT_DRAFT_HEAD_RERANK', '0') or 0)
            rerank = rerank_env if rerank_env >= k else int(getattr(self, '_paiton_draft_rerank', dh.RERANK))
            kcand = int(getattr(self, '_paiton_draft_block_candidates', dh.KCAND))
            if k <= rerank:
                idx, ex, m, _M, n = _run_int2_and_rerank(self, lm_head, hidden_states, rerank, kcand, is_verify=False)
                if idx is not None:
                    idx_m = idx[:m]
                    ex_m = ex[:m]
                    # Exclude any padded vocab slots beyond the real tokenizer vocab size.
                    num_pad = lm_head.shard_indices.num_org_vocab_padding
                    limit = (n - num_pad) if num_pad > 0 else 0
                    tk_lib = _load_topk_lib()
                    # Fast 1-kernel HIP post-processing: padding mask + bitonic Top-K +
                    # vocab shard offset + logit scale + optional tanh soft_cap.
                    if (
                        tk_lib is not None
                        and hasattr(tk_lib, 'rdna4_rerank_topk_post')
                        and rerank <= 256
                        and k <= 128
                        and idx_m.dtype == torch.int32
                        and ex_m.dtype == torch.float32
                        and idx_m.is_contiguous()
                        and ex_m.is_contiguous()
                    ):
                        ids = torch.empty((m, k), dtype=torch.int64, device=ex_m.device)
                        values = torch.empty((m, k), dtype=torch.float32, device=ex_m.device)
                        sc_cap = float(self.soft_cap) if self.soft_cap is not None else 0.0
                        stream = torch.cuda.current_stream(ex_m.device).cuda_stream
                        rc_p = tk_lib.rdna4_rerank_topk_post(
                            idx_m.data_ptr(), ex_m.data_ptr(), ids.data_ptr(), values.data_ptr(),
                            m, rerank, k, limit, int(lm_head.shard_indices.org_vocab_start_index),
                            float(self.scale), sc_cap, stream,
                        )
                        if rc_p == 0:
                            return ids, values
                    # PyTorch fallback for post-rerank selection if c1_fast_topk.so is absent.
                    if num_pad > 0:
                        ex_m = ex_m.masked_fill(idx_m >= limit, float('-inf'))
                    values, sel = torch.topk(ex_m, k, dim=-1)
                    ids = idx_m.gather(-1, sel).to(torch.int64) + lm_head.shard_indices.org_vocab_start_index
                    values = values.float()
                    if self.scale != 1.0:
                        values = values * self.scale
                    if self.soft_cap is not None:
                        values = torch.tanh(values / self.soft_cap) * self.soft_cap
                    return ids, values
        return orig_get_top_k(self, lm_head, hidden_states, k, embedding_bias)

    cls.get_top_k_tokens = get_top_k_tokens
    cls._paiton_opt_sparse_topk = True
    sys.stderr.write('[paiton_rdna4_opt.fast_head] hooked LogitsProcessor.get_top_k_tokens (zero-dense sparse draft head)\n')
    sys.stderr.flush()


def hook_verify_head(module):
    # Hook paiton_verifyhead._arm and before_compute_logits to replace target LM-head
    # verification with our shared HIP INT2 head + O(M*R) lazy sparse scatter.
    if getattr(module, '_paiton_opt_fast_verify_head', False):
        return
    orig_arm = getattr(module, '_arm', None)
    if orig_arm is None:
        return

    @wraps(orig_arm)
    def _patched_arm(model):
        # Let stock Paiton arm verify_head first so lp, _exact_head, and _n are initialized.
        orig_arm(model)
        lp = module._state.get('lp')
        wq_t = _lp_attr(lp, 'wq') if lp is not None else None
        if lp is None or not module._state.get('armed', False) or wq_t is None:
            return
        dh = _import_drafthead()
        import types
        orig_fast = _lp_attr(lp, 'fast_head')
        exact_fallback = _lp_attr(lp, 'exact_head', orig_fast)
        n = _lp_attr(lp, 'n')
        rerank = int(dh.RERANK)
        kcand = int(dh.KCAND)
        max_rows = min(128, max(64, int(getattr(module, 'MAX_ROWS', 64))))
        block_r = triton.next_power_of_2(rerank)
        dev = wq_t.device
        # Reusable dense buffer initialized to -inf once; prev_idx tracks the exact R
        # columns written per row so resetting takes O(M*R) instead of filling [M, 248320].
        buf_y = torch.full((max_rows, n), float('-inf'), dtype=torch.bfloat16, device=dev)
        prev_idx = torch.full((max_rows, rerank), -1, dtype=torch.int32, device=dev)
        dirty_rows = [0]

        def _materialize_deferred_scatter():
            # On-demand materializer called ONLY if RejectionSampler cannot take the
            # sparse fast path (e.g. logit_bias, bad_words, logprobs, min_p) and falls
            # back to vLLM's dense sampler. Clears prior dirty entries and scatters R logits.
            global _DEFERRED_SCATTER
            ds = _DEFERRED_SCATTER
            if ds is None:
                return
            _DEFERRED_SCATTER = None
            b_y, p_idx, d_rows, s_idx, s_ex, m_a, rr = ds
            cm = d_rows[0]
            tk_l = _load_topk_lib() if (rr <= 256) else None
            if tk_l is not None:
                st = torch.cuda.current_stream(b_y.device).cuda_stream
                if cm > 0:
                    tk_l.rdna4_sparse_clear_bf16(
                        b_y.data_ptr(), p_idx.data_ptr(), cm, int(b_y.stride(0)), rr, st
                    )
                tk_l.rdna4_sparse_scatter_bf16(
                    b_y.data_ptr(), p_idx.data_ptr(), s_idx.data_ptr(), s_ex.data_ptr(),
                    m_a, int(b_y.stride(0)), rr, st,
                )
            else:
                br = triton.next_power_of_2(rr)
                if cm > 0:
                    _sparse_clear_kernel[(cm,)](b_y, p_idx, b_y.stride(0), R=rr, BLOCK_R=br, num_warps=4)
                _sparse_scatter_kernel[(m_a,)](b_y, p_idx, s_idx, s_ex, b_y.stride(0), R=rr, BLOCK_R=br, num_warps=4)
            d_rows[0] = m_a

        # Expose materializer on paiton_verifyhead so hook_rejection_sampler can trigger it on fallback.
        module._paiton_opt_materialize_deferred = _materialize_deferred_scatter

        def _fast_verify_head(self, lm_head, hidden_states, embedding_bias=None):
            # Clear previous step's sparse handoff and consume the per-step defer permission
            # set by _patched_before right before compute_logits().
            global _LAST_VERIFY_SPARSE, _DEFERRED_SCATTER, _CAN_DEFER_SCATTER
            _LAST_VERIFY_SPARSE = None
            _DEFERRED_SCATTER = None
            can_defer = _CAN_DEFER_SCATTER
            _CAN_DEFER_SCATTER = False
            # Fall back to exact BF16 LM head if bias is present, capturing a HIP graph,
            # or batch exceeds our static max_rows buffer.
            if embedding_bias is not None or torch.cuda.is_current_stream_capturing():
                return exact_fallback(lm_head, hidden_states, embedding_bias)
            x_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            m = int(x_flat.shape[0])
            if m > max_rows:
                return exact_fallback(lm_head, hidden_states, embedding_bias)
            idx, ex, m_act, _M, _n = _run_int2_and_rerank(self, lm_head, hidden_states, rerank, kcand, is_verify=True)
            if idx is None:
                return exact_fallback(lm_head, hidden_states, embedding_bias)

            # Lazy scatter fast path: when no grammar/structured-output mask will inspect
            # the dense logit buffer before RejectionSampler, return a view of buf_y as a
            # pointer token WITHOUT scattering into it, and stash exact FP32 sparse (idx, ex).
            if (
                can_defer
                and rerank <= 128
                and hidden_states.dim() == 2
                and (self.head_dtype is None or self.head_dtype == buf_y.dtype)
                and os.environ.get('PAITON_OPT_LAZY_VERIFY_SCATTER', '1') == '1'
            ):
                y = buf_y[:m_act]
                _DEFERRED_SCATTER = (buf_y, prev_idx, dirty_rows, idx[:m_act], ex[:m_act], m_act, rerank)
                _LAST_VERIFY_SPARSE = (y.data_ptr(), m_act, idx[:m_act], ex[:m_act], rerank, n)
                return y

            # Eager O(M*R) sparse scatter path (used when grammar masks or non-speculative
            # samplers will read the dense [M, 248320] logit buffer directly).
            clear_m = dirty_rows[0]
            tk_lib = _load_topk_lib() if (rerank <= 256) else None
            if tk_lib is not None:
                stream = torch.cuda.current_stream(buf_y.device).cuda_stream
                if clear_m > 0:
                    tk_lib.rdna4_sparse_clear_bf16(
                        buf_y.data_ptr(), prev_idx.data_ptr(), clear_m, int(buf_y.stride(0)), rerank, stream
                    )
                tk_lib.rdna4_sparse_scatter_bf16(
                    buf_y.data_ptr(), prev_idx.data_ptr(), idx.data_ptr(), ex.data_ptr(),
                    m_act, int(buf_y.stride(0)), rerank, stream,
                )
            else:
                if clear_m > 0:
                    _sparse_clear_kernel[(clear_m,)](
                        buf_y, prev_idx, buf_y.stride(0), R=rerank, BLOCK_R=block_r, num_warps=4,
                    )
                _sparse_scatter_kernel[(m_act,)](
                    buf_y, prev_idx, idx, ex, buf_y.stride(0), R=rerank, BLOCK_R=block_r, num_warps=4,
                )
            dirty_rows[0] = m_act
            y = buf_y[:m_act]
            if self.head_dtype is not None and self.head_dtype != y.dtype:
                y = y.to(self.head_dtype)
            out_y = y.reshape(*hidden_states.shape[:-1], -1)
            # Stash exact FP32 sparse (idx, ex) for 12us sparse rejection sampling (0 MB FP32 logits alloc!)
            if rerank <= 128 and out_y.dim() == 2:
                _LAST_VERIFY_SPARSE = (out_y.data_ptr(), m_act, idx[:m_act], ex[:m_act], rerank, n)
            return out_y

        bound = types.MethodType(_fast_verify_head, lp)
        if hasattr(lp, '_paiton_fast_head'):
            lp._paiton_fast_head = bound
        if hasattr(lp, '_radiance_fast_head'):
            lp._radiance_fast_head = bound
        sys.stderr.write(
            f'[paiton_rdna4_opt.fast_head] patched verify_head (hip_bf16_lmhead={_use_hip_lmhead()}, sparse O(M*R) reset, max_rows={max_rows})\n'
        )
        sys.stderr.flush()

    # Hook before_compute_logits to decide whether lazy scatter is safe for THIS step:
    # grammar-constrained decoding (grammar_output is not None) mutates the dense logit
    # tensor in place before sampling, so we must eagerly materialize sparse logits then.
    orig_before = getattr(module, 'before_compute_logits', None)
    if orig_before is not None:
        @wraps(orig_before)
        def _patched_before(runner, input_batch, grammar_output):
            global _CAN_DEFER_SCATTER
            _CAN_DEFER_SCATTER = (
                grammar_output is None
                and getattr(input_batch, 'num_draft_tokens', 0) > 0
                and getattr(runner, 'rejection_sampler', None) is not None
                and getattr(runner, 'batch_sharder', None) is None
            )
            return orig_before(runner, input_batch, grammar_output)
        module.before_compute_logits = _patched_before

    module._arm = _patched_arm
    module._paiton_opt_fast_verify_head = True


def _load_rej_lib():
    # Load c1_sparse_rejection.so providing both the _verify entry point and the
    # 2-kernel fused RejectionSampler.__call__ entry point.
    global _REJ_LIB
    if _REJ_LIB is not None:
        return _REJ_LIB
    here = Path(__file__).resolve().parent
    for p in (
        here.parent.parent / 'bin' / 'c1_sparse_rejection.so',
        here.parent / 'bin' / 'c1_sparse_rejection.so',
        Path('/opt/engine/bin/c1_sparse_rejection.so'),
    ):
        if p.is_file():
            lib = C.CDLL(str(p), mode=C.RTLD_LOCAL)
            V_P, I, L = C.c_void_p, C.c_int, C.c_int64
            # Sparse rejection sampling for _verify (40 args):
            #   - sparse logits & mapping: s_idx, s_ex, expanded_idx_mapping, draft_sampled,
            #     expanded_local_pos, cu_num_logits, idx_mapping
            #   - sampling params: temperature, top_k, top_p, seeds, pos
            #   - penalties: rep_pen, freq_pen, pres_pen, prompt_mask+stride, out_counts+stride
            #   - sparse draft logits: dl_ptr, dl_s0, dl_s1, cids_ptr, draft_k, n_spec
            #   - scratch & outputs: proc_idx, proc_val, row_lse, row_amax, sampled+stride, num_sampled
            #   - dims & flags: m_act, num_reqs, R, vocab_n, use_pen, reserved, rej_flags, stream
            lib.rdna4_sparse_rejection_sample_ex.argtypes = [
                V_P, V_P, V_P, V_P, V_P, V_P, V_P,
                V_P, V_P, V_P, V_P, V_P,
                V_P, V_P, V_P, V_P, L, V_P, L,
                V_P, L, L, V_P, I, I,
                V_P, V_P, V_P, V_P, V_P, L, V_P,
                I, I, I, I, I, I, I, V_P,
            ]
            lib.rdna4_sparse_rejection_sample_ex.restype = I
            # Full RejectionSampler.__call__ fused entry point (46 args):
            # replaces Python/PyTorch pre-verify indexing (draft_sampled & pos extraction
            # from input_batch) + rejection sampling + num_rejected calculation in 2 kernels.
            if hasattr(lib, 'rdna4_sparse_rejection_call_fused'):
                lib.rdna4_sparse_rejection_call_fused.argtypes = [
                    V_P, V_P,
                    V_P, V_P, V_P, V_P, V_P, V_P, V_P, V_P, V_P,
                    V_P, V_P, V_P, V_P,
                    V_P, V_P, V_P, V_P, L, V_P, L,
                    V_P, L, L, V_P, I, I,
                    V_P, V_P, V_P, V_P, V_P, V_P,
                    V_P, L, V_P, V_P,
                    I, I, I, I, I, I, I, V_P,
                ]
                lib.rdna4_sparse_rejection_call_fused.restype = I
            _REJ_LIB = lib
            sys.stderr.write(f'[paiton_rdna4_opt.fast_head] loaded HIP sparse rejection sampler {p}\n')
            sys.stderr.flush()
            return lib
    return None


def hook_dflash2_draft_logits_meta(module):
    """Register DFlash2Speculator's sparse K=16 _cached_candidate_ids for sparse rejection sampling."""
    # DFlash2 stores probabilistic draft logits in a compact [num_reqs, n_spec, K] tensor
    # whose K columns correspond to `cached_candidate_ids`. Recording the pointer mapping
    # here lets our sparse rejection kernel look up exact draft probabilities in O(K).
    cls = getattr(module, 'DFlash2Speculator', None)
    if cls is None or getattr(cls, '_paiton_opt_dl_meta_hooked', False):
        return
    orig_init = cls.__init__

    @wraps(orig_init)
    def _wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        dl = getattr(self, 'draft_logits', None)
        cs = getattr(self, 'candidate_sampler', None)
        cids = getattr(cs, 'cached_candidate_ids', None) if cs is not None else getattr(self, '_cached_candidate_ids', None)
        top_k = getattr(self, 'top_k', None) or getattr(self, 'selector_top_k', None)
        if dl is not None and cids is not None and top_k is not None:
            _DRAFT_LOGITS_META[dl.data_ptr()] = (
                cids,
                int(top_k),
                int(self.num_speculative_steps),
            )
            sys.stderr.write(
                f'[paiton_rdna4_opt.fast_head] registered DFlash2 sparse draft_logits '
                f'(K={top_k}, steps={self.num_speculative_steps})\n'
            )
            sys.stderr.flush()

    cls.__init__ = _wrapped_init
    cls._paiton_opt_dl_meta_hooked = True


def _get_rej_scratch(device):
    # Persistent per-device scratch buffers for sparse rejection sampling (max M=64, R=128):
    # proc_idx/proc_val hold penalty+temp+top_k/top_p filtered logits; row_lse/row_amax hold
    # per-row softmax normalization stats; draft_s/pos_s hold fused __call__ extracted inputs.
    buf = _REJ_SCRATCH.get(device)
    if buf is None:
        proc_idx = torch.empty((64, 128), dtype=torch.int32, device=device)
        proc_val = torch.empty((64, 128), dtype=torch.float32, device=device)
        row_lse = torch.empty(64, dtype=torch.float32, device=device)
        row_amax = torch.empty(64, dtype=torch.int32, device=device)
        draft_s = torch.empty(64, dtype=torch.int32, device=device)
        pos_s = torch.empty(64, dtype=torch.int64, device=device)
        buf = (proc_idx, proc_val, row_lse, row_amax, draft_s, pos_s)
        _REJ_SCRATCH[device] = buf
    return buf


def hook_rejection_sampler(module):
    """Bypass dense 248K-vocab apply_sampling_params + rejection_sample when verify_head produced sparse R<=128 logits.

    Bit-exact (320/320) match to vLLM's dense path for BOTH one-hot AND probabilistic K=16 DFlash2 draft_logits,
    including penalties, temperature, top_k/top_p, and Triton Philox-4x32-10 RNG;
    cuts sampling+rejection from 0.59..8.2 ms -> 0.020 ms (0 MB FP32 alloc!).
    """
    cls = getattr(module, 'RejectionSampler', None)
    if cls is None or getattr(cls, '_paiton_opt_sparse_rej', False):
        return
    if _load_rej_lib() is None:
        return
    import numpy as np
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
    # Detect whether this vLLM version switched Gumbel RNG from Philox-4x32-10 to Murmur3
    # so our HIP kernel selects the bit-identical RNG formula via bit 1 of rej_flags.
    try:
        from vllm.v1.worker.gpu.sample import gumbel as _vllm_gumbel
        _use_murmur_gumbel = hasattr(_vllm_gumbel, 'murmur3_uniform32')
    except Exception:
        _use_murmur_gumbel = False

    # -------------------------------------------------------------------------
    # Hook 1: RejectionSampler._verify
    # Runs whenever __call__ falls through to stock vLLM's _verify (e.g. if an
    # uncommon __call__ flag is present or rdna4_sparse_rejection_call_fused is absent).
    # -------------------------------------------------------------------------
    orig_verify = cls._verify

    @wraps(orig_verify)
    def _fast_verify(
        self,
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
        *extra_args,
        **extra_kwargs,
    ):
        # Consume the stashed sparse logits from verify_head once.
        global _LAST_VERIFY_SPARSE, _REJ_CALLS
        sparse = _LAST_VERIFY_SPARSE
        _LAST_VERIFY_SPARSE = None
        use_block_v = bool(getattr(self, 'use_block_verification', False))
        block_v_ok = (
            (not use_block_v)
            or (
                _get_cfg()['sparse_block_verify']
                and hasattr(_REJ_LIB, 'rdna4_sparse_rejection_sample_ex')
                and int(self.num_speculative_steps) <= 16
            )
        )
        if (
            sparse is not None
            and block_v_ok
            and self.synthetic_conditional_rates is None
            and not self.sampler.use_fp64_gumbel
            and logits.dim() == 2
        ):
            # Validate optional DFlash2 sparse draft_logits against registered metadata.
            dl_ok = True
            dl_ptr = 0
            dl_s0 = 0
            dl_s1 = 0
            cids_ptr = 0
            draft_k = 0
            n_spec = int(self.num_speculative_steps)
            if draft_logits is not None:
                meta = _DRAFT_LOGITS_META.get(draft_logits.data_ptr())
                if meta is None or draft_logits.dtype != torch.float32:
                    dl_ok = False
                else:
                    cids, dk, nsteps = meta
                    if cids.dtype != torch.int64 or not cids.is_contiguous() or dk > 64 or nsteps != n_spec:
                        dl_ok = False
                    else:
                        dl_ptr = draft_logits.data_ptr()
                        dl_s0 = int(draft_logits.stride(0))
                        dl_s1 = int(draft_logits.stride(1))
                        cids_ptr = cids.data_ptr()
                        draft_k = dk

            verify_draft_sampled = extra_args[1] if len(extra_args) >= 2 else extra_kwargs.get('verify_draft_sampled', draft_sampled)
            vds_ok = (verify_draft_sampled is None) or (verify_draft_sampled.data_ptr() == draft_sampled.data_ptr())

            # Confirm pointer identity: `logits` must be the exact tensor returned by our
            # _fast_verify_head (so no intermediate transform reallocated or mutated it).
            ptr, m_act, s_idx, s_ex, R, vocab_n = sparse
            if (
                dl_ok
                and vds_ok
                and logits.data_ptr() == ptr
                and logits.shape[0] == m_act
                and logits.shape[1] == vocab_n
                and m_act <= 64
                and R <= 128
            ):
                # Check per-request sampling features that require dense vocab access
                # (logit_bias, bad_words, custom logits processors, thinking_budget, logprobs, min_p).
                ss = self.sampler.sampling_states
                _lps_ok = True
                _lps = getattr(self.sampler, 'logits_processors', None)
                if _lps is not None:
                    _ps = self.sampler.penalties_state
                    for _lp in _lps:
                        if _lp is _ps:
                            continue
                        if hasattr(_lp, 'use_logit_bias'):
                            if np.any(_lp.use_logit_bias[idx_mapping_np]):
                                _lps_ok = False
                                break
                        elif hasattr(_lp, 'num_bad_words'):
                            if int(_lp.num_bad_words.np[idx_mapping_np].max()) != 0:
                                _lps_ok = False
                                break
                        else:
                            _lps_ok = False
                            break
                else:
                    _lbs = getattr(self.sampler, 'logit_bias_state', None)
                    _bws = getattr(self.sampler, 'bad_words_state', None)
                    if _lbs is not None and np.any(_lbs.use_logit_bias[idx_mapping_np]):
                        _lps_ok = False
                    if _bws is not None and int(_bws.num_bad_words.np[idx_mapping_np].max()) != 0:
                        _lps_ok = False
                _tbs = getattr(self.sampler, 'thinking_budget_state', None)
                _tbs_ok = (
                    _tbs is None
                    or not getattr(_tbs, 'enabled', False)
                    or not np.any(_tbs.use_thinking_budget[idx_mapping_np])
                )
                if (
                    _lps_ok
                    and _tbs_ok
                    and int(ss.num_logprobs[idx_mapping_np].max()) == NO_LOGPROBS
                ):
                    greedy = ss.temperature.np[idx_mapping_np] == 0.0
                    sampled_mask = ~greedy
                    min_p_ok = (not sampled_mask.any()) or (float(ss.min_p.np[idx_mapping_np][sampled_mask].max()) == 0.0)
                    if min_p_ok:
                        ps = self.sampler.penalties_state
                        use_pen = 1 if np.any(ps.use_penalty[idx_mapping_np]) else 0
                        num_reqs = int(idx_mapping.shape[0])
                        dev = logits.device
                        sampled = torch.empty((num_reqs, n_spec + 1), dtype=torch.int64, device=dev)
                        num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=dev)

                        # Normalize dtypes/contiguity to match rdna4_sparse_rejection_sample_ex's C ABI.
                        s_idx_c = s_idx if (s_idx.dtype == torch.int32 and s_idx.is_contiguous()) else s_idx.to(torch.int32).contiguous()
                        s_ex_c = s_ex if (s_ex.dtype == torch.float32 and s_ex.is_contiguous()) else s_ex.to(torch.float32).contiguous()
                        eim_c = expanded_idx_mapping if (expanded_idx_mapping.dtype == torch.int32 and expanded_idx_mapping.is_contiguous()) else expanded_idx_mapping.to(torch.int32).contiguous()
                        ds_c = draft_sampled if (draft_sampled.dtype == torch.int32 and draft_sampled.is_contiguous()) else draft_sampled.to(torch.int32).contiguous()
                        elp_c = expanded_local_pos if (expanded_local_pos.dtype == torch.int32 and expanded_local_pos.is_contiguous()) else expanded_local_pos.to(torch.int32).contiguous()
                        cu_c = cu_num_logits if (cu_num_logits.dtype == torch.int32 and cu_num_logits.is_contiguous()) else cu_num_logits.to(torch.int32).contiguous()
                        im_c = idx_mapping if (idx_mapping.dtype == torch.int32 and idx_mapping.is_contiguous()) else idx_mapping.to(torch.int32).contiguous()
                        pos_c = pos if (pos.dtype == torch.int64 and pos.is_contiguous()) else pos.to(torch.int64).contiguous()

                        proc_idx, proc_val, row_lse, row_amax, _, _ = _get_rej_scratch(dev)
                        stream = torch.cuda.current_stream(dev).cuda_stream
                        # rej_flags bit 0 = block verification, bit 1 = Murmur3 Gumbel RNG.
                        _rej_flags = (1 if use_block_v else 0) | (2 if _use_murmur_gumbel else 0)
                        rc = _REJ_LIB.rdna4_sparse_rejection_sample_ex(
                            s_idx_c.data_ptr(), s_ex_c.data_ptr(), eim_c.data_ptr(), ds_c.data_ptr(), elp_c.data_ptr(),
                            cu_c.data_ptr(), im_c.data_ptr(),
                            ss.temperature.gpu.data_ptr(), ss.top_k.gpu.data_ptr(), ss.top_p.gpu.data_ptr(),
                            ss.seeds.gpu.data_ptr(), pos_c.data_ptr(),
                            ps.repetition_penalty.gpu.data_ptr(), ps.frequency_penalty.gpu.data_ptr(), ps.presence_penalty.gpu.data_ptr(),
                            ps.prompt_bin_mask.data_ptr(), int(ps.prompt_bin_mask.stride(0)),
                            ps.output_bin_counts.data_ptr(), int(ps.output_bin_counts.stride(0)),
                            dl_ptr, dl_s0, dl_s1, cids_ptr, draft_k, n_spec,
                            proc_idx.data_ptr(), proc_val.data_ptr(), row_lse.data_ptr(), row_amax.data_ptr(),
                            sampled.data_ptr(), int(sampled.stride(0)), num_sampled.data_ptr(),
                            m_act, num_reqs, R, vocab_n, use_pen, 0, _rej_flags, stream,
                        )
                        if rc != 0:
                            raise RuntimeError(f'rdna4_sparse_rejection_sample failed rc={rc} M={m_act} nreq={num_reqs} R={R}')
                        _REJ_CALLS += 1
                        # Sparse sampler consumed (s_idx, s_ex) directly; discard deferred dense scatter!
                        global _DEFERRED_SCATTER
                        _DEFERRED_SCATTER = None
                        if _REJ_CALLS == 1:
                            sys.stderr.write(
                                f'[paiton_rdna4_opt.fast_head] FIRST LIVE sparse rejection sample '
                                f'(M={m_act}, nreq={num_reqs}, R={R}, draft_k={draft_k}, pen={use_pen}, block_verif={int(use_block_v)}, 0MB FP32 alloc!)\n'
                            )
                            sys.stderr.flush()
                        return logits, sampled, num_sampled

        # Fallback path: materialize any deferred sparse scatter into dense `logits` BEFORE
        # calling stock vLLM's dense _verify so it sees the exact reranked top-R logits.
        if _DEFERRED_SCATTER is not None:
            vh = sys.modules.get('paiton_verifyhead') or sys.modules.get('radiance_verifyhead')
            mat = getattr(vh, '_paiton_opt_materialize_deferred', None) if vh is not None else None
            if mat is not None:
                mat()
        return orig_verify(
            self, logits, draft_logits, draft_sampled, pos,
            cu_num_logits, idx_mapping, idx_mapping_np,
            expanded_idx_mapping, expanded_local_pos,
            *extra_args, **extra_kwargs,
        )

    cls._verify = _fast_verify

    # -------------------------------------------------------------------------
    # Hook 2: RejectionSampler.__call__ (primary fast path)
    # Fuses the entire Python/PyTorch pre-verify index extraction, sparse penalty/
    # sampling/verification, and SamplerOutput assembly into 2 HIP kernels total.
    # -------------------------------------------------------------------------
    orig_call = cls.__call__
    sampler_output_cls = getattr(module, 'SamplerOutput', None)
    if sampler_output_cls is not None and hasattr(_REJ_LIB, 'rdna4_sparse_rejection_call_fused'):
        fused_call_logged = [False]

        @wraps(orig_call)
        def _fast_call(self, logits, input_batch, draft_logits=None, invalid_drafts=None):
            global _LAST_VERIFY_SPARSE, _DEFERRED_SCATTER, _REJ_CALLS
            sparse = _LAST_VERIFY_SPARSE
            use_block_v = bool(getattr(self, 'use_block_verification', False))
            block_v_ok = (not use_block_v) or (
                _get_cfg()['sparse_block_verify'] and int(self.num_speculative_steps) <= 16
            )
            # Bail cleanly to orig_call (which still checks _fast_verify and materializes
            # deferred scatter if needed) whenever any uncommon diagnostic/watermark/mask
            # feature is enabled on the sampler.
            if (
                sparse is not None
                and invalid_drafts is None
                and block_v_ok
                and self.synthetic_conditional_rates is None
                and getattr(self, 'watermark_key', None) is None
                and not self.sampler.compute_nans
                and not self.sampler.use_fp64_gumbel
                and not self.sampler.return_sampling_mask
                and logits.dim() == 2
            ):
                ptr, m_act, s_idx, s_ex, R, vocab_n = sparse
                n_spec = int(self.num_speculative_steps)
                # Validate optional DFlash2 sparse draft_logits metadata.
                dl_ok = True
                dl_ptr = 0
                dl_s0 = 0
                dl_s1 = 0
                cids_ptr = 0
                draft_k = 0
                if draft_logits is not None:
                    meta = _DRAFT_LOGITS_META.get(draft_logits.data_ptr())
                    if meta is None or draft_logits.dtype != torch.float32:
                        dl_ok = False
                    else:
                        cids, dk, nsteps = meta
                        if cids.dtype != torch.int64 or not cids.is_contiguous() or dk > 64 or nsteps != n_spec:
                            dl_ok = False
                        else:
                            dl_ptr = draft_logits.data_ptr()
                            dl_s0 = int(draft_logits.stride(0))
                            dl_s1 = int(draft_logits.stride(1))
                            cids_ptr = cids.data_ptr()
                            draft_k = dk
                if (
                    dl_ok
                    and logits.data_ptr() == ptr
                    and logits.shape[0] == m_act
                    and logits.shape[1] == vocab_n
                    and m_act <= 64
                    and R <= 128
                ):
                    idx_mapping_np = input_batch.idx_mapping_np
                    ss = self.sampler.sampling_states
                    # Verify no request in the current batch activates dense-only processors
                    # (logit_bias, bad_words, thinking_budget, logprobs, or non-zero min_p).
                    _lps_ok = True
                    _lps = getattr(self.sampler, 'logits_processors', None)
                    if _lps is not None:
                        _ps = self.sampler.penalties_state
                        for _lp in _lps:
                            if _lp is _ps:
                                continue
                            if hasattr(_lp, 'use_logit_bias'):
                                if np.any(_lp.use_logit_bias[idx_mapping_np]):
                                    _lps_ok = False
                                    break
                            elif hasattr(_lp, 'num_bad_words'):
                                if int(_lp.num_bad_words.np[idx_mapping_np].max()) != 0:
                                    _lps_ok = False
                                    break
                            else:
                                _lps_ok = False
                                break
                    else:
                        _lbs = getattr(self.sampler, 'logit_bias_state', None)
                        _bws = getattr(self.sampler, 'bad_words_state', None)
                        if _lbs is not None and np.any(_lbs.use_logit_bias[idx_mapping_np]):
                            _lps_ok = False
                        if _bws is not None and int(_bws.num_bad_words.np[idx_mapping_np].max()) != 0:
                            _lps_ok = False
                    _tbs = getattr(self.sampler, 'thinking_budget_state', None)
                    _tbs_ok = (
                        _tbs is None
                        or not getattr(_tbs, 'enabled', False)
                        or not np.any(_tbs.use_thinking_budget[idx_mapping_np])
                    )
                    if (
                        _lps_ok
                        and _tbs_ok
                        and int(ss.num_logprobs[idx_mapping_np].max()) == NO_LOGPROBS
                    ):
                        greedy = ss.temperature.np[idx_mapping_np] == 0.0
                        sampled_mask = ~greedy
                        min_p_ok = (not sampled_mask.any()) or (float(ss.min_p.np[idx_mapping_np][sampled_mask].max()) == 0.0)
                        im = input_batch.idx_mapping
                        eim = input_batch.expanded_idx_mapping
                        inp_ids = input_batch.input_ids
                        pos_in = input_batch.positions
                        li = input_batch.logits_indices
                        elp = input_batch.expanded_local_pos
                        cu = input_batch.cu_num_logits
                        sl = input_batch.seq_lens
                        plen = self.sampler.req_states.prefill_len.gpu
                        # Verify exact contiguity and supported int32/int64 dtypes across
                        # all input_batch buffers so the fused HIP kernel reads them zero-copy.
                        if (
                            min_p_ok
                            and im.dtype == eim.dtype
                            and im.dtype in (torch.int32, torch.int64)
                            and inp_ids.dtype in (torch.int32, torch.int64)
                            and li.dtype in (torch.int32, torch.int64)
                            and pos_in.dtype == torch.int64
                            and elp.dtype == torch.int32
                            and cu.dtype == torch.int32
                            and sl.dtype == torch.int32
                            and plen.dtype == torch.int32
                            and s_idx.dtype == torch.int32 and s_idx.is_contiguous()
                            and s_ex.dtype == torch.float32 and s_ex.is_contiguous()
                            and im.is_contiguous() and eim.is_contiguous()
                            and inp_ids.is_contiguous() and pos_in.is_contiguous()
                            and li.is_contiguous() and elp.is_contiguous()
                            and cu.is_contiguous() and sl.is_contiguous()
                            and plen.is_contiguous()
                        ):
                            # Commit to the fused sparse path and discard any deferred dense scatter.
                            _LAST_VERIFY_SPARSE = None
                            _DEFERRED_SCATTER = None
                            ps = self.sampler.penalties_state
                            use_pen = 1 if np.any(ps.use_penalty[idx_mapping_np]) else 0
                            num_reqs = int(im.shape[0])
                            dev = logits.device
                            sampled = torch.empty((num_reqs, n_spec + 1), dtype=torch.int64, device=dev)
                            num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=dev)
                            num_rejected = torch.empty(num_reqs, dtype=torch.int32, device=dev)
                            proc_idx, proc_val, row_lse, row_amax, draft_s, pos_s = _get_rej_scratch(dev)
                            # Encode int32 vs int64 widths for (idx_mapping, logits_indices, input_ids)
                            # so one compiled C entry point handles vLLM dtype variations zero-copy.
                            dtype_flags = (
                                (1 if im.dtype == torch.int64 else 0)
                                | (2 if li.dtype == torch.int64 else 0)
                                | (4 if inp_ids.dtype == torch.int64 else 0)
                            )
                            rej_flags = (1 if use_block_v else 0) | (2 if _use_murmur_gumbel else 0)
                            stream = torch.cuda.current_stream(dev).cuda_stream
                            rc = _REJ_LIB.rdna4_sparse_rejection_call_fused(
                                s_idx.data_ptr(), s_ex.data_ptr(),
                                inp_ids.data_ptr(), pos_in.data_ptr(), li.data_ptr(),
                                eim.data_ptr(), elp.data_ptr(), cu.data_ptr(), im.data_ptr(),
                                sl.data_ptr(), plen.data_ptr(),
                                ss.temperature.gpu.data_ptr(), ss.top_k.gpu.data_ptr(),
                                ss.top_p.gpu.data_ptr(), ss.seeds.gpu.data_ptr(),
                                ps.repetition_penalty.gpu.data_ptr(), ps.frequency_penalty.gpu.data_ptr(),
                                ps.presence_penalty.gpu.data_ptr(),
                                ps.prompt_bin_mask.data_ptr(), int(ps.prompt_bin_mask.stride(0)),
                                ps.output_bin_counts.data_ptr(), int(ps.output_bin_counts.stride(0)),
                                dl_ptr, dl_s0, dl_s1, cids_ptr, draft_k, n_spec,
                                draft_s.data_ptr(), pos_s.data_ptr(),
                                proc_idx.data_ptr(), proc_val.data_ptr(),
                                row_lse.data_ptr(), row_amax.data_ptr(),
                                sampled.data_ptr(), int(sampled.stride(0)),
                                num_sampled.data_ptr(), num_rejected.data_ptr(),
                                m_act, num_reqs, R, vocab_n, use_pen, dtype_flags, rej_flags, stream,
                            )
                            if rc != 0:
                                raise RuntimeError(f'rdna4_sparse_rejection_call_fused failed rc={rc} M={m_act} nreq={num_reqs} R={R}')
                            _REJ_CALLS += 1
                            if not fused_call_logged[0]:
                                fused_call_logged[0] = True
                                sys.stderr.write(
                                    f'[paiton_rdna4_opt.fast_head] FIRST LIVE fused RejectionSampler.__call__ '
                                    f'(M={m_act}, nreq={num_reqs}, R={R}, draft_k={draft_k}, pen={use_pen}, block_verif={int(use_block_v)}, 2 kernels total!)\n'
                                )
                                sys.stderr.flush()
                            return sampler_output_cls(
                                sampled_token_ids=sampled,
                                logprobs_tensors=None,
                                num_nans=None,
                                num_sampled=num_sampled,
                                num_rejected=num_rejected,
                                sampling_mask_tensors=None,
                            )
            return orig_call(self, logits, input_batch, draft_logits=draft_logits, invalid_drafts=invalid_drafts)

        cls.__call__ = _fast_call

    cls._paiton_opt_sparse_rej = True
    sys.stderr.write('[paiton_rdna4_opt.fast_head] hooked RejectionSampler (__call__ fused 2-kernel + _verify fallback)\n')
    sys.stderr.flush()
