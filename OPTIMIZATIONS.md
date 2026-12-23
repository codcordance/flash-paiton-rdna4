# Notes on the RDNA4 (`gfx1201`) optimizations for [flash-paiton-rdna4](README.md)

Notes on the 18 HIP kernels and 15 overlay hooks enabled by [`engine/profile.json`](engine/profile.json), running on top of [Paiton r8](https://github.com/Eliovp-BV/paiton-vllm-plugin) with unmodified Qwen3.8-27B `W3Rot-SB` (`747e10e`) and DFlash2 FP8 (`K=7`) weights. The kernels, hooks and these notes were mostly written with the help of **Gemini 4 Neon**. All 18 `.hip` translation units compile with `0` VGPR spills, `0` SGPR spills, and `0 B` scratch memory on `gfx1201`.

## Table of Contents

- [0. Hardware, Model, and Stock Baseline](#0-hardware-model-and-stock-baseline)
  - [0.1 RDNA4 (gfx1201) Cheat Sheet and CUDA Equivalents](#01-rdna4-gfx1201-cheat-sheet-and-cuda-equivalents)
  - [0.2 Model Geometry and What M Means](#02-model-geometry-and-what-m-means)
  - [0.3 Stock Paiton r8 vs. This Overlay](#03-stock-paiton-r8-vs-this-overlay)
- [1. Target Model Decode](#1-target-model-decode)
  - [1.1 128-site W3, residual, GemmaRMSNorm, FWHT-128, and quant megakernel](#11-128-site-w3-residual-gemmarmsnorm-fwht-128-and-quant-megakernel)
  - [1.2 W3A4 decode (M=17..64) and fused W3Rot-SB INT4xINT3 kernels](#12-w3a4-decode-m1764-and-fused-w3rot-sb-int4xint3-kernels)
  - [1.3 Fused W3Rot-SB mlp_gate_up, SiLU, and per-g128 FP8 quant](#13-fused-w3rot-sb-mlp_gate_up-silu-and-per-g128-fp8-quant)
  - [1.4 Fused W3Rot-SB gdn_in with side projection and narrow-N decode](#14-fused-w3rot-sb-gdn_in-with-side-projection-and-narrow-n-decode)
  - [1.5 VALU-only FWHT-128, residual add, GemmaRMSNorm, and quant](#15-valu-only-fwht-128-residual-add-gemmarmsnorm-and-quant)
  - [1.6 Single-pass 4-row Conv1D, Lazy-GDN verify, and head-128 norm-quant](#16-single-pass-4-row-conv1d-lazy-gdn-verify-and-head-128-norm-quant)
  - [1.7 Batch-dependent KV4 decode split-KV cap](#17-batch-dependent-kv4-decode-split-kv-cap)
- [2. LM Head and Speculative Verification](#2-lm-head-and-speculative-verification)
  - [2.1 Hadamard-128 INT2 LM head and exact BF16 rerank](#21-hadamard-128-int2-lm-head-and-exact-bf16-rerank)
  - [2.2 Exact Top-K gather, lazy verify scatter, and HIP sparse block verification](#22-exact-top-k-gather-lazy-verify-scatter-and-hip-sparse-block-verification)
- [3. DFlash2 Drafter](#3-dflash2-drafter)
  - [3.1 NF4, W4A16, and INT8 weight packing with layer megakernels](#31-nf4-w4a16-and-int8-weight-packing-with-layer-megakernels)
  - [3.2 Context KV scatter, SWA attention, aligned tree walk, and decode bridge](#32-context-kv-scatter-swa-attention-aligned-tree-walk-and-decode-bridge)
- [4. Prefill and Runtime Scheduling](#4-prefill-and-runtime-scheduling)
  - [4.1 Internal GDN prefill checkpointing and penultimate-chunk alignment](#41-internal-gdn-prefill-checkpointing-and-penultimate-chunk-alignment)
  - [4.2 Fast prefill HIP kernels](#42-fast-prefill-hip-kernels)
  - [4.3 DFlash2 prefill FP8 path](#43-dflash2-prefill-fp8-path)
  - [4.4 Async scheduling, GDN_LAZY_ALIGN, adapter generalization, and ROCm 10.2 hooks](#44-async-scheduling-gdn_lazy_align-adapter-generalization-and-rocm-102-hooks)

---

## 0. Hardware, Model, and Stock Baseline

### 0.1 RDNA4 (`gfx1201`) Cheat Sheet and CUDA Equivalents

If you are used to NVIDIA/CUDA terminology, most concepts in these notes map directly to RDNA4 hardware on the **Radeon AI PRO R9700** (`64` Compute Units):

| Concept | CUDA / NVIDIA | HIP / AMD RDNA4 (`gfx1201`) | R9700 Spec & Why It Matters Here |
| --- | --- | --- | --- |
| Thread group | Warp (32 threads) | **Wave32** (32 lanes `0..31`) | All 32 lanes run in lockstep; lane-to-lane shuffles need no block barrier. |
| Matrix engine | Tensor Core (`mma`) | **WMMA** (`v_wmma_*`) | FP8 WMMA runs at `2x` the peak rate of BF16; INT4 (`16x16x32 iu4`) doubles `K` per instruction. |
| Vector ALU | FP32/INT32 cores | **VALU** | Operates on per-thread registers (**VGPR**). Supports direct lane-to-lane register swaps (`mov_dpp`, `permlane16`, `permlanex16`) with zero shared memory. |
| On-CU scratchpad | Shared Memory (`__shared__`) | **LDS** (Local Data Share) | **64 KB/CU**. Much closer and faster than L2, but limited in size and bandwidth; heavy LDS use or `ds_bpermute` hurts occupancy. |
| Register budget | Registers/thread | **VGPRs** (and scalar **SGPRs**) | Crossing `128` VGPRs drops wave occupancy on RDNA4; spilling to VRAM ("scratch") destroys latency. Every kernel here compiles with `0` spills. |
| L1 / L2 / L3 | L1 / L2 | **L0/GL1**, **GL2 (8 MB)**, **Infinity Cache (64 MB)** | `W` matrices (`358 MB` to `9.55 GB`) dwarf L2. Using **non-temporal (NT)** loads/stores bypasses L2 so small reused activations `X` stay hot. |
| Main VRAM | HBM / GDDR | **GDDR6 (32 GB)** | `640 GB/s` datasheet, `~520 GB/s` sustained cold DRAM. At `C1` decode, latency is dominated by reading `~11.3 GB/step` from GDDR6. |

### 0.2 Model Geometry and What `M` Means

- **Target model (`Qwen3.8-27B`)**: `64` transformer layers (`48` Gated DeltaNet linear-attention layers + `16` full-attention layers), `hidden_size = 5120`, MLP `intermediate_size = 17408` (`gate_up` is `34816 x 5120`), and `vocab_size = 248,320`. Its `W3Rot-SB` weights weigh `~9.55 GB` in VRAM.
- **Drafter (`DFlash2`, `K=7`)**: a `5`-layer block-diffusion drafter that proposes `7` tokens in parallel per request and shares the target's `lm_head`.
- **What `M` means throughout these notes**: `M` is the **number of token rows** processed together in one GPU forward pass (i.e. activation matrix `X` has shape `[M, 5120]`). Under `K=7` speculative decoding, each active request `B` passes `8` tokens (`1` current + `7` drafted) into the target verifier and `7` tokens into the drafter:
  - `C1` (`B = 1`): `M = 8` (target) / `7` (drafter)
  - `C4` (`B = 4`): `M = 32` (target) / `28` (drafter)
  - `C8` (`B = 8`): `M = 64` (target) / `56` (drafter)
  - Prefill: `M = 65..4096` tokens per chunk.

### 0.3 Stock Paiton `r8` vs. This Overlay

Paiton `r8` already provides the base ROCm 10.2 / PyTorch 2.14 / vLLM 0.32 RDNA4 stack, the `W3Rot-SB` INT3 target checkpoint and baseline W3 GEMM kernels, 4-bit KV cache (`KV4`), Triton INT2 LM-head prescreening, and base FP8/BF16 DFlash2 integration. This overlay keeps all model weights untouched on disk and replaces hot paths at import time via [`engine/overlay/bootstrap.py`](engine/overlay/bootstrap.py):

| Subsystem | Stock Paiton `r8` | Added / Replaced by This Overlay |
| --- | --- | --- |
| **Target decode** | Separate W3 GEMV + residual/norm/FWHT/quant launches; `W3A4` restricted to prefill (`M >= 65`); multi-pass GDN verify; fixed `max_ctx=262144` KV4 splits. | 128-site W3+norm+FWHT+quant megakernel; `W3A4` decode from `M >= 17`; fused `mlp_gate_up+SiLU` & `gdn_in+side`; VALU-only FWHT-128; single-pass 4-row GDN verify (`2.6x` faster); batch-tuned KV4 splits. |
| **LM head & verification** | Triton BF16 INT2 prescreening (no Hadamard, `31,040` candidates/row), `torch.topk`, scatter into dense `[M, 248320]` (`63.6 MB`), full-vocab Python/Triton rejection sampling. | Shared Hadamard-128 INT2 matrix (`357.6 MB`), HIP FP8 (`M<=32`) / INT4 (`M=33..64`) WMMA with Top-2 epilogue (`7,760` candidates), 2-pass exact HIP Top-K, lazy scatter, and 2-kernel sparse rejection directly on `R=128` candidates (`~20 us`). |
| **DFlash2 drafter** | Block-FP8 + BF16 weights (`~1.97 GB`), separate layer ops, 9-op KV scatter, slow `TRITON_ATTN`, unaligned tree walk, eager decode bridge. | Load-time 4-bit NF4 / W4A16 / INT8 repacking (`~1.1 GB` freed -> `+22.5%` KV4 pool), layer megakernels, 1-kernel KV scatter, BF16-WMMA SWA attention, sampler-aligned tree walk, zero-copy FULL HIP graph bridge. |
| **Prefill & scheduling** | Scheduler splits prompts at Mamba boundaries (extra `10 GB` sweeps); slow scalar side proj & Triton quantizers; sync `.item()` GDN state I/O; no `--async-scheduling` or `GDN_LAZY` under `align`. | Internal GDN prefill checkpointing + penultimate-chunk alignment; register-only quantizers & WMMA side proj; fused QK-Norm+M-RoPE+KV4 write; `--async-scheduling` with DFlash2; `GDN_LAZY` + non-boundary align fast-skip. |

---

## 1. Target Model Decode

### 1.1 128-site W3, residual, GemmaRMSNorm, FWHT-128, and quant megakernel

**What stock Paiton `r8` does and why it is slow.**
Across all 64 layers of Qwen3.8-27B, every attention/GDN sub-block and every MLP sub-block ends with a narrow `N = 5120` 3-bit projection (`48x gdn_out`, `16x attn_o`, `63x mlp_down` into the next layer's `input_layernorm`, and Layer 63's `mlp_down` into the final `GemmaRMSNorm`). Immediately afterward, the model adds the residual stream, runs `GemmaRMSNorm`, and (on layers `0..62`) applies a 128-point Hadamard transform (`FWHT-128`) plus FP8/INT4 quantization for the next rotated `W3Rot-SB` projection. Left unfused, each of those 128 sites writes an `[M, 5120]` BF16 tensor out to GDDR6 and immediately launches a second kernel to read it right back, adding 128 extra kernel launches and 128 intermediate BF16 round-trips every decode step.

**How our optimization works.**
[`c5_w3_rms_mega.hip`](engine/kernels/c5_w3_rms_mega.hip) fuses the entire tail of each sub-block (`W3 projection -> residual add -> GemmaRMSNorm -> VALU FWHT-128 -> FP8 or INT4 quantization`) so intermediate BF16 outputs never leave on-chip memory:

- **`M <= 32` (`w3_linear_rms_fwht_mega40_kernel`, single launch)**: Because `5120 / 128 = 40`, we launch exactly `40` co-resident workgroups (fits easily on `64` CUs). Each workgroup owns `128` contiguous output columns, which is also **1 exact Hadamard-128 group**. After computing its `128` projection outputs and adding the residual, each workgroup writes its partial sum-of-squares into a tiny L2-hot buffer and synchronizes across the 40 workgroups using device-scoped (`__HIP_MEMORY_SCOPE_AGENT`) GL2 atomics. Three independent 64-slot ring buffers (`gdn_out`, `attn_o`, `mlp_down`) keep barrier generations monotonic and HIP-graph safe across odd/even layer counts. Each workgroup then computes the global RMS factor, runs `FWHT-128` purely in VALU registers, and writes quantized activations directly for the next projection. For `17 <= M <= 32`, setting `I4_SB_OUT=true` (reusing the unused partial buffer for per-group `amax`) packs `W3Rot-SB` `mode=129` (`a4m-ifold`) INT4 activations inside the same single launch (`69.3 us` on `mlp_down`, `30.2 us` on `gdn_out`).
- **`33 <= M <= 64` (`w3_splitk2_gemv_mega_kernel` + `w3_splitk2_reduce_rms_fwht_i4_kernel`)**: At `C8`, 40 workgroups do not expose enough parallelism across `64` CUs. We switch to a `160`-block, 4-wave Split-K=2 GEMV that unpacks 3-bit weight pairs on the fly and pins accumulators in registers (`145` VGPRs, `3` blocks/CU, `-9.8 us/layer` on `mlp_down`), followed by one tiny (`4.8 us`) fused epilogue kernel doing Split-K reduction, residual add, GemmaRMSNorm, VALU FWHT-128, and INT4 packing (`cos_ro = 0.999998`, `cos_a4 = 0.99968`).
- **Direct per-group-128 input consumption (`_g128`)**: On all 48 GDN layers and all 64 MLP layers (`M <= 48`), the megakernel directly consumes per-group-128 FP8 outputs emitted by `c5_gdn_verify_single`, `c3_w3_gate_up_silu_quant` (`M <= 16`), and `c3_w3sb_a4_decode` (`17 <= M <= 48`). That removes 48 `gdn_norm_quant` launches and 64 second-pass MLP quant launches per step.
- **Layer 63 final norm (`rdna4_w3_linear_add_rms_bf16_g128`)**: Fuses the very last `mlp_down` directly with the final residual add and final `GemmaRMSNorm` into BF16 hidden states `X` for the LM head across all `M = 1..64`.

Code: [`engine/kernels/c5_w3_rms_mega.hip`](engine/kernels/c5_w3_rms_mega.hip), [`engine/overlay/w3_rms_mega.py`](engine/overlay/w3_rms_mega.py) | Flags: `PAITON_OPT_W3_RMS_MEGA=1`, `PAITON_OPT_W3_RMS_MEGA_M_MIN=1`, `PAITON_OPT_W3_RMS_MEGA_FINAL=1`

### 1.2 W3A4 decode (`M=17..64`) and fused W3Rot-SB INT4xINT3 kernels

**What stock Paiton `r8` does and why it is slow.**
At `C1/C2` (`M <= 16`), target input projections (`mlp_gate_up`, `gdn_in`, `attn_qkv`) are strictly memory-bound, so FP8 GEMV saturates GDDR6 cleanly. Once concurrency reaches `C3..C8` (`M = 17..64`), the arithmetic intensity increases by `2x` to `8x` and RDNA4's `v_wmma_i32_16x16x32_iu4` (INT4xINT3 integer WMMA, processing `K=32` per instruction) becomes significantly faster than FP8 GEMV. However, stock Paiton restricts its `w3a4` path to prefill (`M >= 65`) and restricts fused `paiton_w3sb_a4_prefill_silu_quant` to `M >= 1024`, forcing all decode batches onto slower FP8 GEMV plus an unfused `SiLU*mul + quant` pass (and hitting a `521.8 us` fallback on `M = 33..48` mixed batches).

**How our optimization works.**
Lowering `POLICY.a4_min_rows` from `65` down to `17` (the exact size where `M * 5120 >= Mp * 2560` so packed `a4m-ifold` INT4 activations fit inside Paiton's existing `rot_outputs` scratch buffer with zero extra allocation) unlocks INT4xINT3 decode in two tuned regimes:

- **`17 <= M <= 48` (`c3_w3sb_a4_decode.hip`)**:
  - `rdna4_w3sb_a4_gate_up_silu_g128` (`132` VGPRs, `512 B` LDS, `0` spills): fuses the `34816 x 5120` `mlp_gate_up` INT4xINT3 GEMM with `SiLU(gate) * up` and per-group-128 FP8 quantization in one launch feeding `c5_w3_rms_mega` directly. Inside the K-loop, it avoids barriers by loading coalesced `2x uint4` `Xa` chunks and exchanging halves across lanes with `v_permlanex16_b32`, uses explicit 24-bit `v_mad_i32_i24` address math (preventing LLVM from lowering index math to quarter-rate 64-bit `v_mad_co_u64_u32`), and unpacks 3-bit `W3Rot-SB` weights into 4-bit integers algebraically with `v_xor3_b32` (`136.4 us` at `M=32`, `141.9 us` at `M=48`).
  - `rdna4_w3sb_a4_gdn_in_fused_side` (`0` spills): fuses the `N=16384` `W3Rot-SB` INT4xINT3 main projection (`in_proj_qkvz`) with the tiny `Ns=96` BF16 side projection (`in_proj_ba`) in one launch. Because the `6 * m_tiles` side workgroups are scheduled first (`bx < s_blks`), they finish in `~2 us` and completely hide behind the `256` main workgroups (`69.4 us` at `M=32` in 1 kernel vs `75.7 us` in 2 kernels; bit-exact main + `cos = 1.000000` side).
- **`49 <= M <= 64` (full `C8`)**: routes the large GEMMs to Paiton's low-register (`104`-VGPR) `a4_prefill` / `paiton_w3sb_a4_prefill_silu_quant` (which keeps higher occupancy in cold 64-layer DRAM than `M_PER_BLK=2` tiling), paired with our `w3a4_side_inwg_sk_kernel` (in-workgroup LDS Split-K with zero DRAM partials, `4.8 us` at `M=64`). For `M <= 16` (`C1/C2`), decode stays on FP8 GEMV.

Combined with 1-kernel `mega40_i4_sb`, this cuts `C4` decode latency by `-0.65` to `-1.06 ms/step` (`28.1 ms/step` at `ctx1k`, ~81% of sustained R9700 DRAM bandwidth) without regressing `C1` or `C8`.

Code: [`engine/kernels/c3_w3sb_a4_decode.hip`](engine/kernels/c3_w3sb_a4_decode.hip), [`engine/overlay/prefill_opt.py`](engine/overlay/prefill_opt.py), [`engine/overlay/w3_fused_decode.py`](engine/overlay/w3_fused_decode.py), [`engine/kernels/c6_prefill_fast.hip`](engine/kernels/c6_prefill_fast.hip) | Flags: `PAITON_OPT_W3SB_A4_DECODE=1`, `PAITON_OPT_W3_A4_DECODE_MIN_ROWS=17`, `PAITON_OPT_W3_A4_DECODE_SILU=1`, `PAITON_OPT_W3_A4_DECODE_SILU_MIN_M=17`

### 1.3 Fused W3Rot-SB `mlp_gate_up`, SiLU, and per-g128 FP8 quant

**What stock Paiton `r8` does and why it is slow.**
The 64 `mlp_gate_up` projections (`N = 34816`, `K = 5120`) represent the largest share of weight traffic in Qwen3.8-27B. Unfused, `mlp_gate_up` writes `[M, 34816]` BF16 values to GDDR6 (`4.5 MB` at `M=64`), then a second kernel reads all `34,816` columns back to compute `silu(gate) * up` and quantize the `17,408` surviving columns to FP8 for `mlp_down`. Furthermore, `W3Rot-SB` weights carry a per-subblock parity bit in `sk` that selects between an even codebook (`{-8,-6,-4,-2,0,2,4,6}`) and an odd codebook (`{-7,-5,-3,-1,1,3,5,7}`) plus a per-row `hr` scale. Implementing that parity check with naive ternary branches plus early weight prefetching pushes register usage to `136-138` VGPRs, crossing RDNA4's `128`-VGPR occupancy cliff and cutting CU residency down to 2 blocks/CU.

**How our optimization works.**
For `M <= 32`, `rdna4_w3sb_gate_up_silu_g128` maps `136` workgroups across the `17,408` MLP intermediate channels (`17408 / 128 = 136`, so each workgroup produces **1 exact 128-channel K-group** for `mlp_down`). Each workgroup computes its `128` gate columns and matching `128` up columns together, evaluates `silu(gate) * up`, finds the group-128 `amax` with VALU DPP reductions, and writes FP8 + scale directly to HBM with zero BF16 scratch traffic:

- **`M <= 16` (`mode=0`, 16-wave `w3_gate_up_silu_g128_w16_kernel`)**: replaces branchy parity selection with branchless `__builtin_amdgcn_sbfe` + `v_bfi_b32` bitfield inserts and delays weight prefetching until needed, dropping register usage from `136` down to **`98` VGPRs** (`0` spills, `3` blocks/CU).
- **`M = 17..32` (`mode=3`, 8-wave `w3sb_gate_up_silu_g128_w8_inwave_kernel`)**: each wave computes both its gate and up tiles in registers using an alternating `g`/`u` DRAM software pipeline (prefetching `up(sg)` while executing `gate(sg)`'s 16 WMMAs, then prefetching `gate(sg+1)` during `up(sg)`'s WMMAs). Both halves share `X` from LDS with a single barrier (`16x` reuse), eliminating `up_lds` and keeping 100% of waves active in the epilogue (`118` VGPRs, `0` spills, `159.8 us` cold DRAM at `M=32` vs `177 us` for 16-wave).
- **Fallbacks**: `rdna4_w3_gate_up_silu_quant_lockfree` provides lock-free partial-amax reduction for non-`g128` layers, and `rdna4_fast_silu_mul_quant` accelerates standalone `silu_and_mul` (`5.28 us` at `M=32`, `7.02 us` at `M=64`).

Code: [`engine/kernels/c3_w3_gate_up_silu_quant.hip`](engine/kernels/c3_w3_gate_up_silu_quant.hip), [`engine/overlay/w3_fused_decode.py`](engine/overlay/w3_fused_decode.py), [`engine/overlay/generalize_native_adapters.py`](engine/overlay/generalize_native_adapters.py) | Flags: `PAITON_OPT_W3_FUSED_SILU=1`, `PAITON_OPT_W3_FUSED_LOCKFREE=1`

### 1.4 Fused W3Rot-SB `gdn_in` with side projection and narrow-N decode

**What stock Paiton `r8` does and why it is slow.**
Each of the 48 Gated DeltaNet layers projects the same `[M, 5120]` FP8 activation vector through two matrices: a large `N = 16,384` 3-bit projection (`in_proj_qkvz`) and a tiny `N = 96` unquantized BF16 side projection (`in_proj_ba`, producing gating scalars `beta` and `alpha`). Stock Paiton executes them as two separate kernel launches per layer (48 extra launches/step reading `X` twice). Additionally, on narrow-`N` projections at `M <= 16`, stock Paiton's GEMV launch table picks Split-K (`ks > 1`) or LDS-staged activation modes that add staging and reduction overhead even though `X` (`<= 80 KB`) already stays hot in L1/L2.

**How our optimization works.**
- **`c3_w3_gdn_in_fused_side.hip`**: fuses both `in_proj_qkvz` and `in_proj_ba` into one zero-spill kernel. Using the same branchless `sbfe+bfi` `W3Rot-SB` LUT unpacking + late prefetching drops VGPRs from `135` to **`97`** at `M <= 16`. Shrinking the side-reduction LDS buffer from `28.7 KB` down to `7 KB` preserves multi-workgroup CU occupancy, and at `M = 49..64` an inline-side `128`-block grid (`2 x 64` CUs) eliminates tail-wave imbalance.
- **`c3_w3_narrow_n_decode.hip` & `w3_table_opt.py`**: adds a direct-L1 `W3Rot-SB` kernel for `attn_qkv` (`w1D` at `M <= 16`, `100` VGPRs, `0` spills) and overrides fallback GEMV launch configs to direct-L1 single-split (`amode=0, ks=1`).

Code: [`engine/kernels/c3_w3_gdn_in_fused_side.hip`](engine/kernels/c3_w3_gdn_in_fused_side.hip), [`engine/kernels/c3_w3_narrow_n_decode.hip`](engine/kernels/c3_w3_narrow_n_decode.hip), [`engine/overlay/w3_fused_decode.py`](engine/overlay/w3_fused_decode.py), [`engine/overlay/w3_table_opt.py`](engine/overlay/w3_table_opt.py) | Flags: `PAITON_OPT_W3_NARROW=1`, `PAITON_OPT_W3_TABLE=1`

### 1.5 VALU-only FWHT-128, residual add, GemmaRMSNorm, and quant

**Why Hadamard-128 (`H_128`) is used across `W3Rot-SB` (and how it works).**
Low-bit quantization (2, 3, or 4 bits) struggles with **channel outliers**: if one channel in a 128-element block is `16.0` while the other 127 channels sit around `0.1`, a 3-bit grid spanning `[-16, +16]` crushes all 127 small channels to zero. Multiplying a 128-element block by the orthogonal Sylvester Walsh-Hadamard matrix $H_{128}$ (every entry is $\pm 1/\sqrt{128}$) spreads that peak evenly across all 128 channels ($16/\sqrt{128} \approx 1.41$ everywhere) and mixes the remaining entries into a smooth bell-shaped distribution. Because $H_{128} H_{128}^T = I$, rotating both activations and weights leaves the exact dot product unchanged:

$$(X H_{128})(W H_{128})^T = X (H_{128} H_{128}^T) W^T = X W^T$$

Even better, $H_{128}$ needs **zero matrix storage and zero multiplies**: the Fast Walsh-Hadamard Transform (`FWHT-128`) applies 7 butterfly stages of simple additions and subtractions (`a+b`, `a-b`).

**What stock Paiton `r8` does vs. our VALU-only implementation.**
On prefill chunks (`M > 64`) and unfused decode fallbacks, stock Paiton runs the cross-lane Hadamard butterflies through `__shfl_xor` -> `ds_bpermute` (which routes traffic through the LDS crossbar hardware) and uses cached loads/stores on huge prefill tensors, saturating the DS pipe and thrashing L2/MALL (`>2.5 ms` per 4K chunk).

In [`c5_rot_add_rms_quant.hip`](engine/kernels/c5_rot_add_rms_quant.hip), we map each 128-element block onto `16` consecutive Wave32 lanes holding `8` contiguous elements each (`1x uint4`), and code the cross-lane exchanges manually with RDNA4 **VALU register-to-register intrinsics** (`0` LDS bytes, `0` `ds_bpermute`, `0` barriers):
- **Stages 1..3** (distances `1, 2, 4`): purely local inside each lane's `8` registers.
- **Stages 4..5** (`lane ^ 1`, `lane ^ 2`): VALU `v_mov_b32` DPP `quad_perm` (`0xB1`, `0x4E`).
- **Stages 6..7** (`lane ^ 4`, `lane ^ 8`): VALU `v_permlane16_b32` (`0x32107654u`/`0xBA98FEDCu`, `0xFEDCBA98u`/`0x76543210u`).

`rdna4_rot_add_rms_quant_fp8` handles decode FP8 fallbacks, while `rdna4_rot_add_rms_quant_i4_sb` (and `rdna4_rot_add_rms_quant_i4`) pack prefill INT4 activations (`W3Rot-SB` `mode=129` `a4m-ifold` per-row `base_s` + integer group multipliers `mg` in `Xs_out[81, Mp]`) using selective non-temporal loads/stores at `M >= 512` to keep L2 clean (`182 us` at `M=4096`, `607 GB/s`).

Code: [`engine/kernels/c5_rot_add_rms_quant.hip`](engine/kernels/c5_rot_add_rms_quant.hip), [`engine/overlay/target_fused_ops.py`](engine/overlay/target_fused_ops.py) | Flags: `PAITON_OPT_ROT_RMS_FAST=1`

### 1.6 Single-pass 4-row Conv1D, Lazy-GDN verify, and head-128 norm-quant

**What stock Paiton `r8` does and why it is slow.**
Three quarters of Qwen3.8-27B's layers (`48` out of `64`) are **Gated DeltaNet (GDN)** recurrent layers. Each layer holds a `48`-head `128 x 128` FP16 recurrent state (`1.5 MB/seq` per layer -> `72 MB/seq` across 48 layers, read and written every decode step). During speculative decode verification (`K+1 = 8` tokens per request), stock Paiton executes causal Conv1D, SiLU, Q/K L2-norm, lazy rollback stash replay, the `128 x 128` SSM recurrence, and head-128 gated RMSNorm + FP8 quant across multiple passes (`167.4 us/layer`, `~8 ms/step` at `C8`). That also writes `[M, 6144]` BF16 `core_attn_out` to VRAM just to read it right back in `gdn_norm_quant`, and writes redundant final-token state updates plus unused `q[1..7]` vectors into the `LZS1` lazy rollback stash.

**How our optimization works.**
[`c5_gdn_verify_single.hip`](engine/kernels/c5_gdn_verify_single.hip) collapses the entire per-layer GDN decode chain into **one streaming kernel** (`gdn_verify_h_vt1_16w_fused_kernel`, `67` VGPRs, `9.9 KB` LDS, `16` waves/SIMD), reaching **`488 GB/s`** (`97.6%` of R9700 HBM bandwidth at `C8`), cutting `C8` from `167.4 us` down to **`~64 us/layer`** (`2.6x` faster) and `C1` to `15.2 us/layer`:

- **Coalesced Half-Wave16 state streaming**: each row of the `128 x 128` FP16 state (`256 B`) is owned by 16 lanes x 8 FP16 (`uint4` non-temporal loads/stores, zero L2 pollution), using 4-way simultaneous VALU butterfly reductions (`0` `ds_bpermute`).
- **Packed FP16 LDS & `fdot2` recurrence**: `q`, `k`, and `rep_k` are L2-normalized in-place from BF16 into packed `_Float16` LDS (shrinking LDS from `15,872 B` down to `9,952 B` for higher occupancy). The single-pass 4-row recurrence then reads `f16x2` directly from LDS using `__builtin_amdgcn_fdot2` with no runtime BF16 conversions, while prefetching all 4 state rows before stash write and L2-norm.
- **`-40%` stash DRAM traffic**: skips the redundant final-token state update and unused `q[1..7]` stash writes (bit-exact after `pdk.gdn_lazy_materialize`).
- **Direct FP8 handoff to `c5_w3_rms_mega`**: writes per-head FP8 + scales directly, eliminating all 48 `gdn_norm_quant` launches and `[M, 6144]` BF16 `core_attn_out` round-trips. Eager decode and mixed prefill+spec batches dispatch adaptively (`B==1`: `h_vt2`, `B=2..5`: `hg3_vt2<16>`, `B>=6`: `hg3_vt1`).

Code: [`engine/kernels/c5_gdn_verify_single.hip`](engine/kernels/c5_gdn_verify_single.hip), [`engine/overlay/target_fused_ops.py`](engine/overlay/target_fused_ops.py) | Flags: `PAITON_OPT_GDN_VERIFY_FAST=1`, `PAITON_GDN_VERIFY_FUSED=1`

### 1.7 Batch-dependent KV4 decode split-KV cap

**What stock Paiton `r8` does and why it is slow.**
On the `16` full-attention layers, vLLM captures decode HIP graphs with `max_ctx = 262,144` regardless of actual batch size `B`. Paiton `r8`'s `kv4.so` uses `max_ctx` to decide how many Split-KV partitions to spawn along the sequence dimension; seeing `262,144` forces aggressive over-splitting even at `1K..16K` contexts, generating redundant FP32 partial-combine HBM traffic across all `B = 1..8`.

**How our optimization works.**
`hook_kv4_split_tune` intercepts decode attention (`q_len <= 16`, leaving prefill untouched) and caps `max_ctx` according to batch size `B`:
- `B = 1`: `max_ctx = 256` (`-0.07` to `-0.34 ms/step` across `1K..64K` vs `auto`, verified `cos = 0.9999998`),
- `B = 2..4`: `max_ctx = 128` (`-0.11` to `-0.29 ms/step` vs `64` across `1K..16K`),
- `B = 5..8`: `max_ctx = 64` (at `C8`, `B * num_heads` already fills all `64` CUs, so extra KV splits only waste combine bandwidth).

Code: [`engine/overlay/target_fused_ops.py`](engine/overlay/target_fused_ops.py) | Flags: `PAITON_OPT_KV4_B1_MAXCTX=256`, `PAITON_OPT_KV4_B2_MAXCTX=128`, `PAITON_OPT_KV4_B5_MAXCTX=64`

---

## 2. LM Head and Speculative Verification

### 2.1 Hadamard-128 INT2 LM head and exact BF16 rerank

**What stock Paiton `r8` does (Triton INT2 prescreening + BF16 rerank) and why it is slow.**
Qwen3.8-27B's vocabulary has `248,320` tokens, so `lm_head.weight` (`[248320, 5120]` in BF16) weighs **`2.54 GB`**. Worse, under speculative decoding it is called **twice per step**: once on the target's final residual stream (`verify_head`, `M = 8*B` rows) and once on DFlash2's final residual stream (`draft_head`, `M = 7*B` rows). Reading `2 x 2.54 GB = 5.08 GB` per step would burn `~8-10 ms` in VRAM bandwidth alone.

Stock Paiton exploits the fact that LLM output distributions are sharply peaked (>99.99% of probability mass sits in a few dozen tokens):
1. At load time, it packs a **2-bit (`INT2`)** copy of `lm_head.weight` (`~358 MB`, `7x` smaller than BF16). Because each weight is rounded to only 4 levels, `X @ W_int2^T` produces **noisy approximate logits**: too noisy to sample from directly, but accurate enough to discard `99.95%` of the vocabulary while keeping the true top tokens inside the Top-128.
2. In Triton, each column block computes approximate scores and emits its local winners (**`31,040` surviving candidates** per row across the `248,320`-token vocab, an `8:1` reduction).
3. PyTorch `topk` + `gather` trims those `31,040` down to `R = 128` token IDs, and a rerank pass reads **only those 128 rows** of the real BF16 `lm_head.weight` (`1.3 MB` instead of `2.54 GB`) to recover **exact BF16 logits**.

Three bottlenecks remain in stock Paiton's Triton implementation:
- Raw 2-bit quantization without Hadamard rotation loses recall when `X` or `W` has strong channel outliers.
- Triton computes the prescreen GEMM in **BF16** (half the peak WMMA rate of FP8/INT4 on RDNA4) and outputs **`31,040` candidates/row** for downstream Top-K.

**How our optimization works.**
[`c1_int2_lmhead_had_fp8.hip`](engine/kernels/c1_int2_lmhead_had_fp8.hip) replaces Triton with a **Hadamard-128 rotated INT2 prescreener** (`(X H_128)(W H_128)^T = X W^T`). Rotating `W` once at load time creates **one shared `357.6 MB` packed matrix** used by both `verify_head` and `draft_head` (replacing Triton's copy for `0 MB` net extra VRAM). At runtime, `X` is rotated on the fly in **100% VALU registers** (`mov_dpp` for `XOR 1/2`, `permlane16` for `XOR 4/8`, `permlanex16` for `XOR 16`, `0` LDS bytes), smoothing outliers in both `W` and `X` before quantization:

- **`M <= 32` (`C1-C4`, `rdna4_int2_lmhead_had_fp8_topkc`)**: runs **FP8 WMMA** (`2x` BF16 peak) with L2-cached weight loads so paired `verify_head` and `draft_head` calls share hot cache lines, emitting `kc = 4` candidates per `128`-token block.
- **`33 <= M <= 64` (`C8`, `rdna4_int2_lmhead_had_iu4_topkc`)**: at `M=56..64` the prescreen turns compute-bound, so we switch to **INT4 WMMA** (`v_wmma_i32_16x16x32_iu4`, `8` waves x `2` N-tiles, `BLOCK_N = 256` -> `970` blocks covering `248,320` tokens) with three key micro-optimizations:
  1. **Non-temporal weight loads**: the `357.6 MB` weights are read once and would evict the small `[64, 5120]` activations `X` from R9700's `8 MB` L2 (even though all `970` column blocks reread `X`). Bypassing L2 for weights keeps `X` L2-resident.
  2. **`mt`-outer / `ni`-inner loop interchange**: weights (`b[0]` and `b[1]`) are already unpacked in registers before the loop, while `X` sits in LDS. Putting `mt` (the 4 row tiles) outside `ni` (the 2 column tiles) loads each `X[mt]` from LDS **once** and consumes it for both `ni=0` and `ni=1`, **halving LDS reads** (`4` loads instead of `8`):
     ```cpp
     // Naive (ni-outer): loads X[0..3] from LDS for ni=0, then reloads X[0..3] again for ni=1 (8 LDS loads)
     // Ours  (mt-outer): loads each X[mt] once and reuses it in registers across both ni=0 and ni=1 (4 LDS loads)
     for (int mt = 0; mt < 4; ++mt) {
         a = load_lds(X[mt]);
         WMMA(a, b[0]);
         WMMA(a, b[1]);
     }
     ```
  3. **4-interleaved-octet Top-2 epilogue (`6` warp shuffles vs `48`)**: each `256`-token block needs `kc = 8` winners across `32` Wave32 lanes (`8` scores/lane). A naive global Top-8 takes `~48` shuffles (`8` passes x `5-6` shuffles across all 32 lanes). Instead, we partition the 32 lanes into **4 interleaved groups of 8 lanes** by `lane % 4` (`64` tokens per group). Each group finds its `#1` in `3` shuffles (`XOR 16, 8, 4`), masks it, and finds its `#2` in `3` shuffles -> **`6` shuffles total** to emit `4 x 2 = 8` winners (`205 us/call` saved at `M=64`). Interleaving by `lane % 4` guarantees that 4 consecutive token IDs land in 4 different groups (even 8 consecutive hot tokens all survive!). Total surviving candidates drop `4x` from `31,040` down to **`970 x 8 = 7,760` per row**.
- **Exact BF16 rerank (`rdna4_rerank_exact_bf16`)**: recomputes exact `v_dot2_f32_bf16` logits against the original **unrotated** BF16 `lm_head.weight` for only the `R = 128` finalists (and forces full `R = 128` on both `verify_head` and `draft_head` to preserve top-16 recall on flat distributions).

Code: [`engine/kernels/c1_int2_lmhead_had_fp8.hip`](engine/kernels/c1_int2_lmhead_had_fp8.hip), [`engine/overlay/fast_draft_head.py`](engine/overlay/fast_draft_head.py) | Flags: `PAITON_OPT_HIP_LMHEAD=1`, `PAITON_OPT_LMHEAD_HAD_FP8=1`, `PAITON_OPT_LMHEAD_HAD_KC=4`, `PAITON_OPT_LMHEAD_HAD_IU4=1`, `PAITON_OPT_LMHEAD_HAD_IU4_MIN_M=33`, `PAITON_OPT_LMHEAD_HAD_IU4_KC=8`

### 2.2 Exact Top-K gather, lazy verify scatter, and HIP sparse block verification

**What stock Paiton `r8` and vLLM do and why it is slow.**
Right after prescreening, stock Paiton runs `torch.topk()` + `gather()` over `7,760..31,040` candidates, reranks the top `128` in BF16, and then does something expensive: it **scatters** those `128` logits back into a dense `[M, 248320]` FP32 buffer filled with `-inf` (`63.6 MB` at `M=64`) so vLLM's stock Python/Triton `RejectionSampler` can scan all **`248,320` vocabulary slots** for penalties, temperature, `top_k`/`top_p`/`min_p`, softmax, and speculative rejection sampling (`0.6-8.2 ms/step`).

**How our optimization works.**
On every normal speculative decode step, the dense `[M, 248320]` logit tensor is **never allocated, cleared, written, or scanned**:

- **2-pass exact HIP Top-K (`c1_fast_topk.hip`)**: replaces `torch.topk` + `gather` with `rdna4_fast_topk_gather`, a 2-pass exact thread-max lower-bound filter using zero histogram atomics (`~5.3x` faster), and completes post-rerank selection in one bitonic pass (`rdna4_rerank_topk_post`).
- **Lazy verify scatter (`PAITON_OPT_LAZY_VERIFY_SCATTER=1`)**: defers the `O(M*R)` clear/scatter into `verify_head`'s dense `buf_y` and materializes it on demand **only** if a grammar-constrained or fallback sampler actually inspects dense logits.
- **2-kernel HIP sparse rejection sampling (`c1_sparse_rejection.hip`)**: hooks `RejectionSampler.__call__` directly to collapse all 7 eager Python/Triton sampling launches (`gather_draft_sampled`, `cu_num_logits` offset, `int64->int32` casts, preprocess, rejection/resampling, and `get_num_sampled_and_rejected`) into **2 zero-spill HIP kernels (`~20 us` total)** operating directly on the **`R <= 128` sparse `(token_id, logit)` pairs** in registers and LDS. It accepts native `int64` index mappings, computes draft log-sum-exp, deduplication, penalties, `top_k`/`top_p`/`min_p`, block-verification sums, and Murmur3/Philox Gumbel resampling via Wave32 warp shuffles while caching all `num_draft x draft_k` sparse draft logits in LDS.

Code: [`engine/kernels/c1_fast_topk.hip`](engine/kernels/c1_fast_topk.hip), [`engine/kernels/c1_sparse_rejection.hip`](engine/kernels/c1_sparse_rejection.hip), [`engine/overlay/fast_draft_head.py`](engine/overlay/fast_draft_head.py) | Flags: `PAITON_OPT_FAST_DRAFT_HEAD=1`, `PAITON_OPT_DRAFT_HEAD_RERANK=128`, `PAITON_OPT_HIP_TOPK=1`, `PAITON_OPT_SPARSE_REJECTION=1`, `PAITON_OPT_SPARSE_BLOCK_VERIFY=1`, `PAITON_OPT_LAZY_VERIFY_SCATTER=1`

---

## 3. DFlash2 Drafter

### 3.1 NF4, W4A16, and INT8 weight packing with layer megakernels

**What stock Paiton `r8` does and why it is slow.**
The 5-layer DFlash2 drafter runs once per decode step to propose `K=7` tokens per request. On disk ([`tcclaviger/Qwen3.8-27B-DFlash2-FP8`](https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8), quantized from `incoai/Qwen3.8-27B-DFlash2`), its `21` main projections sit in block-128 FP8 (`1,730 MB`) while its `10` grouped-conv `kernel_projection` layers, `5`-layer `fused_kv` context projection, and `CandidateSelector` codebooks sit in BF16 (`236 MB`). Together that consumes **`~1.97 GB` of VRAM** (eating into the target KV4 pool) and `~7-8 ms/step` of HBM bandwidth at `M = 8..64`, on top of separate kernel launches and BF16 HBM round-trips between every op inside the 5 layers.

**How our optimization works.**
At model load time (zero retraining), [`dflash2_w4_draft.py`](engine/overlay/dflash2_w4_draft.py) repacks DFlash2 into **4-bit NF4 / W4A16 / INT8** (`~0.85 GB` total):
- **21 block-FP8 linears -> 4-bit symmetric NF4 snapped to exact FP8 E4M3FN levels** (`c2_nf4a8_wmma_draft.hip`): 2 weights per byte unpack straight into FP8 in 6 instructions using RDNA4 `v_perm_b32` byte-permute LUTs, streaming at `460-475 GB/s` cold DRAM (`2.9x-3.4x` faster than FP8 GEMM). *(Why 4-bit NF4 and not INT3? RDNA4 has no native INT3 WMMA, unpacking 3-bit costs more VALU ops than byte-aligned 4-bit, the max possible bandwidth saving on `0.85 GB` would be `~0.4 ms/step`, and even a `-1.5%` drop in acceptance length `L` on a tiny 5-layer drafter would wipe out the gain.)*
- **Outlier-sensitive `fused_kv`, `o_proj`, and `kernel_projection` -> exact-BF16-activation W4A16** (`c4_nf4_w4a16_fused_kv.hip`): 2-LUT `v_perm_b32` unpacks NF4 weights directly to BF16 while keeping activations in exact BF16, avoiding the `-3.6 pp` acceptance drop caused by FP8 activation outliers on `hidden_norm`. At `M = 33..64` (`kernel_proj` Split-K partials) and `M = 49..64` (`o_proj`), `MT2x2` `131`-VGPR tiling sustains `3` blocks/CU.
- **`CandidateSelector` codebooks -> row-wise INT8** (`score_edges_k16_r256_int8`, guarded by registry non-emptiness so `torch.compile` FakeTensors keep exact bigram transition scores).
- **VRAM & KV4 capacity gain**: repacking frees **`~1.1 GB` of VRAM**, expanding the target KV4 pool from `360,699` to **`441,920` tokens (`+22.5%`)** so all 8 concurrent `16K` requests run simultaneously instead of queuing at `7/8` on stock `r8`.

Inside the 5 drafter layers, megakernels and Split-K fusions eliminate intermediate BF16 round-trips:
- `rdna4_splitk_reduce_conv_t2_quant_g128` (`M <= 64`, `10x/step`): fuses `kernel_projection` Split-K reduction with 2-tap grouped conv and block-128 FP8 quant across all decode graph sizes, removing intermediate `[M, 1280]` BF16 buffers.
- `rdna4_nf4a8_qkv_qk_norm_rope` (`M <= 64`, `5x/step`): `48`-block single kernel (`1` block = `1` head of `128` dims, zero global barrier) fusing `qkv_proj` (`6144 x 5120`) with QK-RMSNorm and NeoX RoPE.
- `rdna4_nf4_w4a16_conv_t2_add_rms_5120` & `rdna4_nf4a8_conv_t2_add_rms_5120_mega40` (`M <= 32`): `40`-block co-resident megakernels fusing `o_proj` and `mlp.down_proj` with 2-tap grouped conv, residual add, and RMSNorm via `__HIP_MEMORY_SCOPE_AGENT` GL2 atomics.
- `rdna4_nf4a8_gemm_splitk2_partials` + `rdna4_splitk2_reduce_conv_t2_add_rms_5120` (`33 <= M <= 64`): `160`-block 4-wave Split-K=2 NF4-FP8 GEMM (`124` VGPRs, `2.5` blocks/CU vs `1` block/CU on 5-wave) paired with a fused FP32 reduce + 2-tap conv + residual add + RMSNorm epilogue (`90` VGPRs, `-18 us/layer` on `down_proj`, `-9.6 us` on `fc` via `rdna4_nf4a8_gemm_splitk2_bf16`, `cos = 1.000000`).
- `c4_nf4_gate_up_silu.hip`: `16`-wave `136`-block in-place NF4 `gate_up + SiLU*mul + g128 FP8 quant` feeding `down_proj` directly, using on-the-fly NF4 unpacking + accumulator pinning at `M >= 33` (`113` VGPRs, `12` waves/SIMD, `0` spills, bit-exact).

Code: [`engine/kernels/c2_nf4a8_wmma_draft.hip`](engine/kernels/c2_nf4a8_wmma_draft.hip), [`engine/kernels/c4_nf4_w4a16_fused_kv.hip`](engine/kernels/c4_nf4_w4a16_fused_kv.hip), [`engine/kernels/c4_nf4_gate_up_silu.hip`](engine/kernels/c4_nf4_gate_up_silu.hip), [`engine/kernels/c4_dflash2_fused_ops.hip`](engine/kernels/c4_dflash2_fused_ops.hip), [`engine/kernels/c4_dflash2_mega.hip`](engine/kernels/c4_dflash2_mega.hip), [`engine/overlay/dflash2_w4_draft.py`](engine/overlay/dflash2_w4_draft.py), [`engine/overlay/dflash2_fused_ops.py`](engine/overlay/dflash2_fused_ops.py) | Flags: `PAITON_OPT_DFLASH2_W4=all`, `PAITON_OPT_DFLASH2_FUSED_OPS=1`, `PAITON_OPT_DFLASH2_MLP_FUSED=1`, `PAITON_OPT_DFLASH2_QK_FUSED=1`, `PAITON_OPT_DFLASH2_MEGA=1`, `PAITON_OPT_DFLASH2_CODEBOOK_INT8=1`

### 3.2 Context KV scatter, SWA attention, aligned tree walk, and decode bridge

**What stock Paiton `r8` and vLLM do and why it is slow.**
Outside the drafter's linear layers, four separate overheads added several milliseconds per step:
1. Context KV ingestion launched `9` eager PyTorch/Triton ops per step (even processing rejected `PAD_SLOT_ID` tokens).
2. The 5 non-causal Sliding-Window Attention layers (`SW = 2048`) fell back to slow, lower-accuracy `TRITON_ATTN` (`0.40-0.93 ms/step`, `cos = 0.9875`).
3. Candidate tree walking launched two Triton kernels with a write-after-write (WAW) race on overlapping IDs and sampled raw unfiltered logits (ignoring per-request `top_k`/`top_p`/`min_p`/`presence_penalty`, which hurts speculative acceptance when sampling parameters are active).
4. Non-graph decode plumbing ran an eager `index_select`, allocated temporary `cat5` buffers for `fc`, zeroed empty slot mappings, and built unused attention metadata.

**How our optimization works.**
Replacing all four cuts total DFlash2 propose time from `~11+ ms` down to **`2.7-3.6 ms/step`**:
- **Context KV scatter (`c4_dflash_kv_scatter.hip`)**: replaces all 9 ops with one `(num_ctx, 5, 8)` Wave32 kernel (`6-9 us`) where NeoX RoPE pairs live in the same lane (`0` shuffles) and padded slots return immediately.
- **SWA attention (`c4_dflash_attn_rdna4.hip`)**: 2-wave Split-KV transposed-V BF16-WMMA kernel (`B<=2 -> 8` / `B>=3 -> 4` splits, `0.08-0.37 ms/step`, `1.8x-4.9x` faster, `cos = 0.999998`). At `B = 8`, padding the Z grid dimension to `gz = 9` sidesteps an RDNA4 SPI dispatch stall on `dim3(8, 8, 8)` (`19.8 us -> 5.4 us`).
- **Sampler-aligned tree walk (`dflash2_aligned_walk.py`)**: fuses tree walk + race-free sparse logit caching into one Triton kernel, binds `GPUModelRunner.sampler` on `load_model()` (with a lazy fallback in `sample()` because `self.sampler` is created after `GPUModelRunner.__init__`) so exact per-request `top_k`/`top_p`/`min_p`/`presence_penalty` filtering runs on every decode step (100% distribution-preserving because `c1_sparse_rejection` verifies against those exact cached filtered logits), and slices `hidden_states[:num_tokens]` directly instead of `index_select`.
- **Zero-copy decode bridge (`prefill_opt.py`)**: fuses `cat5 -> g128 FP8 -> fc` directly into `speculator.hidden_states[:M]`, skips the redundant `hidden_states.copy_()`, empty `_context_slot_mappings.fill_(PAD_SLOT_ID)`, and discarded `_build_uniform_attn_metadata()` when all draft attention groups use non-RSWA `TRITON_ATTN` (`dcp_size == 1`), and invokes the FULL HIP graph directly.

Code: [`engine/kernels/c4_dflash_kv_scatter.hip`](engine/kernels/c4_dflash_kv_scatter.hip), [`engine/kernels/c4_dflash_attn_rdna4.hip`](engine/kernels/c4_dflash_attn_rdna4.hip), [`engine/overlay/dflash2_attn.py`](engine/overlay/dflash2_attn.py), [`engine/overlay/dflash2_aligned_walk.py`](engine/overlay/dflash2_aligned_walk.py), [`engine/overlay/prefill_opt.py`](engine/overlay/prefill_opt.py) | Flags: `PAITON_OPT_DFLASH2_HIP_ATTN=1`, `PAITON_OPT_DFLASH2_ALIGNED_WALK=1`, `PAITON_OPT_DFLASH2_CAT5_DECODE=1`

---

## 4. Prefill and Runtime Scheduling

### 4.1 Internal GDN prefill checkpointing and penultimate-chunk alignment

**What stock Paiton `r8` and vLLM do and why it is slow.**
With `--enable-prefix-caching --mamba-cache-mode align`, vLLM must snapshot GDN recurrent state at `hash_block_size` boundaries (`800` / `1600` tokens) so future requests can reuse cached prefixes. By default, vLLM's scheduler achieves this by **splitting the entire prompt into extra forward chunks** at checkpoint boundaries. Every extra scheduler chunk forces the GPU to stream all **`~10 GB` of 64-layer target weights** through GDDR6 all over again. Worse, because `paiton_kv4` caps chunk length at `4096` (`4096 % 800 != 0`), multi-chunk prompts (`8K+`) drift out of alignment and leave a tiny trailing chunk that pays yet another full `10 GB` weight sweep.

**How our optimization works.**
- **Internal GDN-only checkpointing (`hook_gdn_prefill_checkpoint`)**: Setting `num_prefill_checkpoint_blocks=1` and `prefill_checkpoint_alignment=1` on `MambaSpec` lets all `64` heavy W3 GEMM layers and `16` full-attention layers run in **one large chunk**. Only the `48` lightweight GDN recurrences split internally at `md.checkpoint.offsets`, seeding Part-B conv states in parallel (`rdna4_gdn_conv_seed_from_x`) and copying column-major `conv_state` slots on GPU (`rdna4_gdn_conv_copy`) so all segments share one batched `conv_prep` + `kkt_solve` pass. The split plan is built once per step on `ForwardContext` and packed into two small H2D transfers shared across all 48 GDN layers (zero per-layer `.item()` or `.tolist()` CPU-GPU syncs). Contiguous mixed prefill+decode batches use zero-copy slices instead of scatter/gather copies.
- **Penultimate-chunk alignment (`hook_scheduler_chunk_align`)**: Snaps the penultimate chunk down to the largest `hash_block_size` multiple whose remainder fits inside the final chunk budget, eliminating an entire redundant `10 GB` weight sweep on `8K`/`16K`/`32K+` prompts.

Code: [`engine/overlay/prefill_opt.py`](engine/overlay/prefill_opt.py), [`engine/overlay/gdn_lazy_align.py`](engine/overlay/gdn_lazy_align.py) | Flags: `PAITON_OPT_GDN_PREFILL_CKPT=1`, `PAITON_OPT_PREFILL_CHUNK_ALIGN=1`

### 4.2 Fast prefill HIP kernels

**What stock Paiton `r8` does and why it is slow.**
During prefill (`M = 65..4096`), Paiton `r8`'s `W3Rot-SB` W3A4/W3A8 GEMMs already run near `92-95%` of peak WMMA throughput, so the remaining bottleneck lives in the non-GEMM ops around them (`~21.5%` of prefill time): slow scalar GDN side projections (`267 us/layer` x 48 layers), LDS-heavy Triton quantizers, PyTorch fancy indexing with CPU-GPU `.item()` syncs for GDN state I/O, separate QK-Norm / M-RoPE / KV4 cache writes on the 16 full-attention layers, and cached KV block zeroing that evicts L2/MALL.

**How our optimization works.**
[`c6_prefill_fast.hip`](engine/kernels/c6_prefill_fast.hip) replaces each surrounding op with zero-spill RDNA4 kernels:
- **`rdna4_w3a4_side_fast`**: BF16-WMMA replacement for `paiton_w3_a4_side_rows` (`48L x [96, 5120]`), dropping `267.6 us` down to **`51.7 us`** at `M=4096` (`4.4x-6.2x` faster, `cos = 1.00000000`).
- **Register-only quantizers**: `rdna4_silu_mul_quant_reg544_kernel` (`544` threads = exact divisor of `2,176` `uint4`s, **`657 GB/s`** - beating stock `r8`'s fused `paiton_w3sb_a4_prefill_silu_quant` by `63-236 us/layer`, `-15.1 ms` per 4K chunk), `rdna4_gdn_norm_quant_reg_kernel` (`489 GB/s`, selective NT at `M >= 2048`), and `rdna4_gate_quant_6144_kernel` (16 full-attention output gates).
- **Zero-sync GDN state I/O & register Conv1D prep**: `rdna4_gdn_state_load_fp32`, `rdna4_gdn_state_store_fp16`, `rdna4_gdn_conv_copy`, and `rdna4_gdn_conv_seed_from_x` replace PyTorch indexing and `.item()` syncs (`86.9 -> 13.4 us`, `-3.6 ms/chunk`), paired with zero-LDS sliding-window `rdna4_gdn_conv_prep`.
- **Fused QK-Norm + 3D M-RoPE + KV4 cache write (`rdna4_qk_norm_rope_kv4_write`)**: fuses Q/K GemmaRMSNorm, interleaved 3D M-RoPE, `2x` FWHT-128 on K, and KV4t page packing into one kernel on eager prefill and `FULL` / `FULL_DECODE_ONLY` decode HIP graphs (overriding `paiton_dfa_adapter._w3f_qk_ok` so `patch_attn_gate` keeps its zero-copy gate view and `w3f_gate_quant` path intact while skipping all 16 `paiton_kv4t_cache_write_kernel` launches per decode step), with `rdna4_w3f_qk_norm_rope` as fallback for PIECEWISE graphs and profile runs.
- **Non-temporal KV block zeroing (`rdna4_zero_kv_blocks_nt`)**: `9` VGPRs, 16-byte NT stores (`523 GB/s`), zeroing fresh KV blocks without evicting L2/MALL.

Code: [`engine/kernels/c6_prefill_fast.hip`](engine/kernels/c6_prefill_fast.hip), [`engine/overlay/prefill_opt.py`](engine/overlay/prefill_opt.py) | Flags: `PAITON_OPT_PREFILL_W3A4_SIDE=1`, `PAITON_OPT_PREFILL_SILU_LDS=1`, `PAITON_OPT_PREFILL_GDN_NORM_LDS=1`, `PAITON_OPT_PREFILL_GDN_STATE_FAST=1`, `PAITON_OPT_PREFILL_GDN_CONV_PREP=1`, `PAITON_OPT_QK_ROPE_KV4_FUSED=1`, `PAITON_OPT_ZERO_KV_NT=1`

### 4.3 DFlash2 prefill FP8 path

**What stock Paiton `r8` does and why it is slow.**
During prefill (`M >= 65`), DFlash2 must project the 5 concatenated target auxiliary hidden states through `fc` (`25600 -> 5120`) and populate its 5-layer context KV cache. Running decode GEMV kernels at large `M` becomes severely compute-bound, `torch.cat` of the 5 auxiliary tensors allocates a temporary `209 MB` BF16 buffer at `M=4096`, and non-final prefill chunks run drafter query layers whose outputs are immediately thrown away.

**How our optimization works.**
- **`65 <= M <= 1024`**: `rdna4_nf4a8_prefill_2n` executes a `128 x 128` direct NF4 -> FP8-WMMA prefill GEMM with zero dequantized weight buffer in HBM.
- **`M > 1024`**: `rdna4_cat5_bf16_to_fp8_rowwise` fuses the 5-way gather + FP8 quant directly into `[M, 25600]` FP8 (eliminating the `209 MB` BF16 `torch.cat` allocation) and feeds `torch._scaled_mm` (`225 TFLOPS` rocBLAS FP8). For `fused_kv`, `rdna4_rms_bf16_to_fp8_5120` fuses `hidden_norm` + FP8 quant, and `rdna4_dflash_kv_norm_rope_cache_scaled` fuses post-GEMM rescaling straight into K-Norm + RoPE + 5-layer KV scatter.
- **`PAITON_DFLASH_PREFILL_SKIP=1`**: skips drafter query layers completely on non-final prefill chunks.

Code: [`engine/kernels/c2_nf4a8_wmma_draft.hip`](engine/kernels/c2_nf4a8_wmma_draft.hip), [`engine/kernels/c6_prefill_fast.hip`](engine/kernels/c6_prefill_fast.hip), [`engine/kernels/c4_dflash_kv_scatter.hip`](engine/kernels/c4_dflash_kv_scatter.hip), [`engine/overlay/prefill_opt.py`](engine/overlay/prefill_opt.py) | Flags: `PAITON_OPT_DFLASH2_PREFILL_FP8=1`, `PAITON_OPT_DFLASH2_PREFILL_DIRECT=1`, `PAITON_DFLASH_PREFILL_SKIP=1`

### 4.4 Async scheduling, `GDN_LAZY_ALIGN`, adapter generalization, and ROCm 10.2 hooks

**What stock Paiton `r8` and vLLM 0.32 do and why it is slow.**
Four runtime bottlenecks sit outside individual GPU kernels:
1. vLLM's `VllmConfig` rejects `--async-scheduling` when `speculative_config.method == "dflash"`, leaving a `~1-2 ms/step` synchronous CPU scheduling bubble between GPU steps.
2. `PAITON_RT_GDN_LAZY=1` (lazy GDN state rollback) is automatically disabled under `--enable-prefix-caching --mamba-cache-mode align`, forcing eager full-state copies across all 48 GDN layers every decode step.
3. Paiton's native HIP adapters hardcode narrow batch guards (`M in (8, 64)` for RMS/SiLU and `(64, 4089)` for fixed GDN), dropping `C2..C7` onto slower Triton fallbacks.
4. `torch._inductor`'s indirect-indexing asserts emit GPU device hostcalls that fail with `CUDA driver error: 401` on PCIe motherboards without PCIe atomics.

**How our optimization works.**
All four are patched cleanly at import time via [`bootstrap.py`](engine/overlay/bootstrap.py)'s `MetaPathFinder` without modifying upstream site-packages:
- **`dflash_async_sched.py`**: unlocks `--async-scheduling` for DFlash2 (including Pydantic `VllmConfig` validator rebuild) so CPU preparation overlaps GPU execution.
- **`gdn_lazy_align.py`**: bridges `PAITON_RT_GDN_LAZY=1` with `align` mode (fixing `aligned_index_block_table_ptrs`, shrinking `lazy_precopy_kernel` from `TEMPORAL_TILES=16` down to `1`, and fast-skipping no-op `preprocess_state` / `postprocess_align` materialization launches on `MambaHybridModelState` whenever every active decode request is at least `64` tokens clear of a `1600`-token Mamba block boundary - verified bit-exact across mid-decode `1600`-token crossings).
- **`generalize_native_adapters.py`**: widens Paiton's native HIP adapter guards to cover every decode batch size `M = 1..64`.
- **`bootstrap.py`**: installs all hooks and disables `torch._inductor.config.assert_indirect_indexing` under `PAITON_OPT_NO_IND_ASSERT=1`.

Code: [`engine/overlay/dflash_async_sched.py`](engine/overlay/dflash_async_sched.py), [`engine/overlay/gdn_lazy_align.py`](engine/overlay/gdn_lazy_align.py), [`engine/overlay/generalize_native_adapters.py`](engine/overlay/generalize_native_adapters.py), [`engine/overlay/bootstrap.py`](engine/overlay/bootstrap.py) | Flags: `PAITON_OPT_DFLASH_ASYNC_SCHED=1`, `PAITON_OPT_GDN_LAZY_ALIGN=1`, `PAITON_OPT_GENERALIZE_NATIVE=1`, `PAITON_OPT_NO_IND_ASSERT=1`
