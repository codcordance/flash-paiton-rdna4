"""Host dispatcher for custom RDNA4 Split-KV Sliding-Window Attention in DFlash2.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Intercepts vLLM's TritonAttentionImpl.forward (outside torch.compile inductor
graphs) across all 5 non-causal Sliding-Window Attention layers in the DFlash2
drafter (SW=2048, H=32, Hkv=8, head_dim=128, FP8 paged KV cache with arbitrary
block sizes such as 880). By default, vLLM routes these layers to generic
TRITON_ATTN, which under-uses the 64 CUs on gfx1201 at decode batch sizes
(nseq=1..8, q_len=8), spends 0.40-0.93 ms/step across the 5 layers, and has
lower numerical accuracy (cos ~0.9875 vs an FP32 oracle).

Routes decode calls to c4_dflash_attn_rdna4.so (2-wave cooperative Split-KV
SWA with online softmax, fixed per-nseq split counts, and a single static
8.6 MB FP32 partial-output buffer so it is 100% HIP-graph safe), cutting
drafter attention time by 1.8x-4.9x (0.08-0.37 ms/step) while raising accuracy
to cos = 0.999998 vs FP32.
"""
import ctypes as C
from functools import wraps
from pathlib import Path
import sys

import torch

# Module-level singletons: loaded ctypes library handle, per-device static
# Split-KV reduction buffers (allocated once so HIP graph capture sees stable
# device addresses), and a live invocation counter for first-call diagnostics.
_LIB = None
_SCRATCH: dict = {}
_CALL_COUNT = 0


# Locate the precompiled RDNA4 Split-KV Sliding-Window Attention shared library
# across repo-local, overlay-adjacent, and container install paths.
def _find_so() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / "bin" / "c4_dflash_attn_rdna4.so",
        here.parent / "bin" / "c4_dflash_attn_rdna4.so",
        Path("/opt/engine/bin/c4_dflash_attn_rdna4.so"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"c4_dflash_attn_rdna4.so not found in {[str(c) for c in candidates]}")


# Lazily dlopen c4_dflash_attn_rdna4.so with RTLD_LOCAL (avoiding symbol
# collisions with ROCm/vLLM libs) and bind the C ABI signature for the FP8
# paged-KV Split-KV attention entry point.
def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so = _find_so()
    lib = C.CDLL(str(so), mode=C.RTLD_LOCAL)
    V, I, L, F = C.c_void_p, C.c_int, C.c_int64, C.c_float
    # C signature of rdna4_dflash_attn_fp8:
    #   [7x input ptrs]  query, k_cache, v_cache, block_table, seq_lens, k_scale, v_scale
    #   [4x work/out]    o_part, m_part, l_part, output
    #   [5x int dims]    num_seqs, bt_stride0, block_size, num_splits, sliding_window
    #   [2x int64]       query strides (row, head)
    #   [3x int64]       k_cache strides (block, pos, head)
    #   [3x int64]       v_cache strides (block, pos, head)
    #   [2x int64]       output strides (row, head)
    #   [1x float, 1x void*] softmax scale, hipStream_t
    lib.rdna4_dflash_attn_fp8.argtypes = [
        V, V, V, V, V, V, V,
        V, V, V, V,
        I, I, I, I, I,
        L, L,
        L, L, L,
        L, L, L,
        L, L,
        F, V,
    ]
    lib.rdna4_dflash_attn_fp8.restype = I
    _LIB = lib
    sys.stderr.write(f"[paiton_rdna4_opt.dflash2_attn] loaded {so}\n")
    sys.stderr.flush()
    return lib


# Allocate (once per GPU) the persistent Split-KV partial-reduction scratch
# buffers: partial outputs (o_part), per-split running max (m_part), and
# per-split softmax denominator sum (l_part), all in FP32 for exact log-sum-exp
# combination across splits. Reusing one static buffer makes the op 100% safe
# inside HIP/CUDA graphs (zero dynamic allocations during capture or replay).
def _get_scratch(device):
    buf = _SCRATCH.get(device)
    if buf is None:
        # Supports num_seqs * num_splits <= 64 (33 padded rows breaks L2 aliasing -> 8.6 MB FP32).
        # Dimension layout: [max_seq_splits=64, num_kv_heads=8, gqa_queries=32 (4 GQA heads * 8 q_len), head_dim=128].
        o_part = torch.empty((64, 8, 33, 128), dtype=torch.float32, device=device)
        m_part = torch.empty((64, 8, 32), dtype=torch.float32, device=device)
        l_part = torch.empty((64, 8, 32), dtype=torch.float32, device=device)
        buf = (o_part, m_part, l_part)
        _SCRATCH[device] = buf
    return buf


# Hook registration point: called when vLLM's Triton attention backend module
# is imported. Replaces TritonAttentionImpl.forward with a fast dispatcher that
# intercepts DFlash2's 5 non-causal Sliding-Window Attention layers during
# speculative decode, while leaving prefill and all non-matching attention
# layers on stock TRITON_ATTN.
def hook_triton_attn(module):
    cls = getattr(module, "TritonAttentionImpl", None)
    if cls is None or getattr(cls, "_paiton_opt_dflash2_attn_hooked", False):
        return
    # Fail gracefully to stock TRITON_ATTN if the HIP .so is absent.
    try:
        _load_lib()
    except FileNotFoundError as e:
        sys.stderr.write(f"[paiton_rdna4_opt.dflash2_attn] disabled: {e}\n")
        sys.stderr.flush()
        return

    is_quantized_kv_cache = getattr(module, "is_quantized_kv_cache", None)
    orig_forward = cls.forward

    # Runtime wrapper around TritonAttentionImpl.forward.
    # Stock vLLM routes DFlash2's 5 non-causal SWA layers (H=32, Hkv=8, D=128,
    # q_len=8, FP8 paged KV cache) through generic TRITON_ATTN, which only
    # launches one workgroup per (seq, kv_head) and leaves most of gfx1201's
    # 64 CUs idle at decode batch sizes (B=1..8). Our HIP kernel splits the
    # 2048-token sliding window across 4 or 8 cooperative Split-KV workgroups
    # per (seq, kv_head) and merges FP32 partials with online softmax.
    @wraps(orig_forward)
    def _fast_dflash_attn_forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        global _CALL_COUNT
        # Strict architectural and dtype guard matching DFlash2's exact decode
        # attention signature: 32 Q heads, 8 KV heads (4:1 GQA), head_dim=128,
        # non-causal block-parallel drafting (max_query_len == 8), BF16 Q/O,
        # and packed 1-byte FP8 paged KV cache with last dim 256 (K[128]|V[128]).
        # Any prefill step, causal layer, soft-cap, ALiBi, sink, or multimodal
        # prefix clamp falls straight through to stock TritonAttentionImpl.
        if (
            attn_metadata is not None
            and output_scale is None
            and output_block_scale is None
            and not self._is_per_token_head_quant
            and self.num_heads == 32
            and self.num_kv_heads == 8
            and self.head_size == 128
            and self.alibi_slopes is None
            and self.logits_soft_cap == 0
            and self.sinks is None
            and self.chunk_lookback < 0
            and attn_metadata.causal is False
            and attn_metadata.max_query_len == 8
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
            and query.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and kv_cache.dim() == 4
            and kv_cache.shape[-1] == 256
            and kv_cache.element_size() == 1
            and (is_quantized_kv_cache is None or is_quantized_kv_cache(self.kv_cache_dtype))
            and not getattr(layer, "mm_prefix_clamp_sliding_window", False)
        ):
            # Verify uniform decode batch: every active sequence contributes
            # exactly 8 parallel draft query tokens (1 anchor + 7 draft slots),
            # and num_seqs <= 16 so num_seqs * num_splits fits inside the 64-row
            # static scratch buffer (16 * 4 = 64; 2 * 8 = 16).
            num_seqs = int(attn_metadata.query_start_loc.shape[0]) - 1
            num_actual_tokens = int(attn_metadata.num_actual_tokens)
            if 0 < num_seqs <= 16 and num_actual_tokens == num_seqs * 8:
                bt = attn_metadata.block_table
                seq_lens = attn_metadata.seq_lens
                ks = getattr(layer, "_k_scale", None)
                vs = getattr(layer, "_v_scale", None)
                # Confirm contiguous inner dimensions and FP32 per-tensor K/V
                # dequantization scales expected by the HIP kernel.
                if (
                    bt.dtype == torch.int32
                    and bt.stride(1) == 1
                    and seq_lens.dtype == torch.int32
                    and seq_lens.stride(0) == 1
                    and ks is not None
                    and vs is not None
                    and ks.dtype == torch.float32
                    and vs.dtype == torch.float32
                    and query.stride(-1) == 1
                    and output.stride(-1) == 1
                ):
                    # Unpack vLLM's 4D hybrid KV cache view (num_blocks, Hkv,
                    # block_size, 2*D) -> (num_blocks, block_size, Hkv, D) for
                    # K and V separately without copying any bytes.
                    kv_t = kv_cache.transpose(1, 2)
                    kc, vc = kv_t.split(128, dim=-1)
                    if kc.stride(-1) == 1 and vc.stride(-1) == 1:
                        block_size = int(kc.shape[1])
                        # vLLM stores sliding_window as (left_window, right_window);
                        # total attended span is left_window + 1 (0 means full context).
                        sw = (1 + int(self.sliding_window[0])) if (
                            self.sliding_window is not None and self.sliding_window[0] >= 0
                        ) else 0
                        # CUDA-graph-safe split schedule tuned for SW=2048 across B=1..8:
                        # Use 8 splits at B<=2 (64-128 workgroups -> saturates 64 CUs)
                        # and 4 splits at B>=3 (96+ workgroups with lower reduction cost).
                        if num_seqs <= 2:
                            num_splits = 8
                        else:
                            num_splits = 4
                        o_part, m_part, l_part = _get_scratch(query.device)
                        stream = torch.cuda.current_stream(query.device).cuda_stream
                        # Launch the 2-phase HIP Split-KV SWA kernel (partial
                        # attention + FP32 log-sum-exp reduction) on PyTorch's
                        # current stream so HIP graph capture records it cleanly.
                        rc = _LIB.rdna4_dflash_attn_fp8(
                            query.data_ptr(),
                            kc.data_ptr(),
                            vc.data_ptr(),
                            bt.data_ptr(),
                            seq_lens.data_ptr(),
                            ks.data_ptr(),
                            vs.data_ptr(),
                            o_part.data_ptr(),
                            m_part.data_ptr(),
                            l_part.data_ptr(),
                            output.data_ptr(),
                            num_seqs,
                            int(bt.stride(0)),
                            block_size,
                            num_splits,
                            sw,
                            int(query.stride(0)),
                            int(query.stride(1)),
                            int(kc.stride(0)),
                            int(kc.stride(1)),
                            int(kc.stride(2)),
                            int(vc.stride(0)),
                            int(vc.stride(1)),
                            int(vc.stride(2)),
                            int(output.stride(0)),
                            int(output.stride(1)),
                            float(self.scale),
                            stream,
                        )
                        if rc != 0:
                            raise RuntimeError(
                                f"rdna4_dflash_attn_fp8 failed rc={rc} nseq={num_seqs} bs={block_size} sw={sw}"
                            )
                        _CALL_COUNT += 1
                        if _CALL_COUNT == 1:
                            sys.stderr.write(
                                f"[paiton_rdna4_opt.dflash2_attn] FIRST LIVE CALL executed "
                                f"nseq={num_seqs} splits={num_splits} sw={sw} bs={block_size}\n"
                            )
                            sys.stderr.flush()
                        return output

        # Fallback path: prefill batches, unsupported query lengths, or non-DFlash2
        # layers delegate transparently to stock TritonAttentionImpl.forward.
        return orig_forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )

    cls.forward = _fast_dflash_attn_forward
    cls._paiton_opt_dflash2_attn_hooked = True
    sys.stderr.write("[paiton_rdna4_opt.dflash2_attn] hooked TritonAttentionImpl.forward (RDNA4 SWA HIP)\n")
    sys.stderr.flush()
