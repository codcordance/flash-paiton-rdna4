<h1 align="center"><b>flash-paiton-rdna4</b></h1>
<h3 align="center">RDNA4 HIP kernels and runtime overlay for Qwen3.8-27B on Paiton vLLM</h3>

<br>

An optimization overlay for running **Qwen3.8-27B** in INT3 quantization on a single **AMD Radeon AI PRO R9700** on top of [Paiton r8](https://github.com/Eliovp-BV/paiton-vllm-plugin). Developed and tuned with **Gemini 4 Neon**, it includes 18 custom RDNA4 HIP kernels ([`engine/kernels/`](engine/kernels/)), load-time weight repacking for the LM head and the DFlash2 drafter, sparse speculative verification, and vLLM runtime hooks ([`engine/overlay/`](engine/overlay/)).

Compared to stock [Paiton r8](https://github.com/Eliovp-BV/paiton-vllm-plugin), throughput rises from **238 to 310 tok/s** (`+30%`) on 8 concurrent 4K cold mixed requests (0% cache hit) and reaches **858 tok/s** (`+58%`) in pure decode on 8 concurrent 1K greedy requests. Repacking the DFlash2 drafter also frees **~1.1 GB of VRAM**, growing the KV4 pool by **`+22.5%`**.

Details on each kernel and hook are in [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md).

<br>

## Table of Contents

- [Installation](#installation)
- [Benchmarks](#benchmarks)
  - [Pure Decode Throughput](#pure-decode-throughput)
  - [Cold Mixed Workload (0% cache hit)](#cold-mixed-workload-0-cache-hit)
  - [Cold Prefill](#cold-prefill)
  - [Accuracy Check (Informational)](#accuracy-check-informational)
- [Repository Layout](#repository-layout)
- [Optimizations Reference](OPTIMIZATIONS.md)

<br>

## Installation

Requires an AMD Radeon AI PRO R9700 32 GB (RDNA4), Linux x86_64 with RDNA4 `amdgpu` (`/dev/kfd`, `/dev/dri`), 32+ GB RAM, ~80 GB free disk, Docker, Python 3.10+, and the `hf` CLI (`huggingface_hub`).

```bash
# 1. Clone and pull the pinned Paiton r8 image
git clone https://github.com/codcordance/flash-paiton-rdna4.git && cd flash-paiton-rdna4
docker pull ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm102-vllm032-20261202-r8@sha256:fef7eb581183deda93187741642dc639e5509c461c82fd194e1d279f1110c463

# 2. Download the three checkpoints (base config/embeddings/lm_head, W3Rot-SB overlay, DFlash2 drafter)
mkdir -p models
hf download unsloth/Qwen3.8-27B-NVFP4 --local-dir models/qwen38-nvfp4
hf download EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4 \
  --revision 747e10e30bd589b67df89f3ffa162c8d10213d47 --local-dir models/w3rot-sb
hf download tcclaviger/Qwen3.8-27B-DFlash2-FP8 --local-dir models/qwen38-dflash2

# 3. Compile the 18 RDNA4 HIP kernels (~15s -> engine/bin/*.so)
docker run --rm --entrypoint bash -v "$PWD/engine:/opt/engine" \
  ghcr.io/eliovp/paiton-vllm-plugin:qwen38-rocm102-vllm032-20261202-r8@sha256:fef7eb581183deda93187741642dc639e5509c461c82fd194e1d279f1110c463 \
  /opt/engine/kernels/build.sh /opt/engine/bin

# 4. Launch the OpenAI-compatible server on 127.0.0.1:8000 (pass --dry-run to print the docker command)
python3 engine/launch.py \
  --target ./models/qwen38-nvfp4 \
  --w3-overlay ./models/w3rot-sb \
  --draft ./models/qwen38-dflash2 \
  --cache ./engine-cache
```

First startup takes ~4-5 minutes while HIP graphs and JIT caches compile. Putting `--cache` on a 2 GB `tmpfs` speeds up restarts. See the [vLLM](https://docs.vllm.ai/) and [Paiton](https://github.com/Eliovp-BV/paiton-vllm-plugin) documentation for more options.

## Benchmarks

Run on a single R9700 32 GB (`W3Rot-SB` `747e10e`, DFlash2 `K=7`, `--max-model-len 262144`, `--max-num-seqs 8`, `--enable-prefix-caching`, `--mamba-cache-mode align`, `max_tokens=512`). Both engines are warmed up first so GPU clocks and HIP/Triton JIT caches are hot, while every cold phase prepends a fresh salt to keep prefix-cache hits at **0.0%**.

The test set consists of 24 distinct permissively-licensed long documents evenly split across [`code`](benchmarks/prompts/code.md), [`prose`](benchmarks/prompts/prose.md), and [`reasoning`](benchmarks/prompts/reasoning.md), calibrated with Qwen3.8-27B's tokenizer to exact prompt lengths (`1,024`, `4,096`, `8,192`, and `16,384` tokens, zero text repetition). Scenarios cover `ctx1k` (1K context length) to `ctx16k` (16K context length) at `temp=0.8`, thinking mode (`think1k`, 1K context with reasoning enabled), and greedy decoding (`greedy1k`, 1K context at `temp=0.0`). To reproduce against a running server:

```bash
python3 benchmarks/run_bench.py --base-url http://127.0.0.1:8000 --output results.json
```

### Pure Decode Throughput

Aggregate throughput (`tok/s`, rounded to the nearest integer with two-sided **95% Student-t confidence intervals** `± CI95` from jackknife standard errors across `n=12` requests at C1 and `n=6` synchronous batches at C4/C8 with matched prompt prefixes, measured over `[max(t_first), min(t_end)]` with no prefill overlap).

| Scenario | Stock `r8` (`C1 / C4 / C8`) | Optimized (`C1 / C4 / C8`) | Gain (`C1 / C4 / C8`) |
| --- | ---: | ---: | ---: |
| `ctx1k` | `115±6 / 377±24 / 528±11` | `144±10 / 507±23 / 852±37` | `+25.3% / +34.6% / +61.4%` |
| `ctx4k` | `110±10 / 348±11 / 507±11` | `137±9 / 490±13 / 807±16` | `+24.4% / +40.8% / +59.2%` |
| `ctx8k` | `111±12 / 337±14 / 479±13` | `136±13 / 480±37 / 767±29` | `+23.4% / +42.5% / +60.1%` |
| `ctx16k` | `105±9 / 329±6 / 427±11*` | `129±11 / 446±17 / 694±17` | `+22.0% / +35.5% / +62.4%` |
| `think1k` | `107±11 / 323±14 / 476±15` | `132±12 / 458±29 / 742±30` | `+23.9% / +41.9% / +56.0%` |
| `greedy1k` | `114±8 / 375±20 / 543±22` | `146±13 / 502±15 / 858±28` | `+28.4% / +33.8% / +57.8%` |

*\*At `ctx16k` C8, stock `r8` fits 7/8 concurrent requests in its KV/Mamba pool; the overlay fits all 8.*

### Cold Mixed Workload (0% cache hit)

Aggregate E2E throughput (`tok/s ± 95% CI`, `0%` cache hit, `n=16-24` requests) under continuous batching over fresh prompts, including cold prefills in wall-clock time.

| Scenario | Stock `r8` (`C4 / C8`) | Optimized (`C4 / C8`) | Gain (`C4 / C8`) |
| --- | ---: | ---: | ---: |
| `ctx1k` | `298±14 / 400±28` | `383±16 / 570±40` | `+28.4% / +42.6%` |
| `ctx4k` | `198±14 / 238±28` | `248±20 / 310±43` | `+25.3% / +30.3%` |
| `ctx8k` | `137±16 / 160±30` | `170±21 / 198±41` | `+23.9% / +23.4%` |
| `ctx16k` | `86±12 / 92±19` | `103±15 / 112±27` | `+19.3% / +22.5%` |
| `think1k` | `267±16 / 370±25` | `354±20 / 535±41` | `+32.5% / +44.5%` |
| `greedy1k` | `305±15 / 405±29` | `395±18 / 574±41` | `+29.6% / +41.8%` |

### Cold Prefill

Median single-request prefill throughput (`tok/s ± 95% CI` via IQR standard error across `n=12` requests, `C1`, `0%` KV cache hit).

| Scenario | Stock `r8` (`C1`) | Optimized (`C1`) | Gain |
| --- | ---: | ---: | ---: |
| `ctx1k` | `3,736±22` | `3,982±96` | `+6.6%` |
| `ctx4k` | `4,076±8` | `4,533±18` | `+11.2%` |
| `ctx8k` | `4,184±6` | `4,498±4` | `+7.5%` |
| `ctx16k` | `4,134±5` | `4,390±3` | `+6.2%` |
| `think1k` | `3,637±7` | `3,866±51` | `+6.3%` |
| `greedy1k` | `3,656±6` | `3,893±18` | `+6.5%` |

Decode reaches ~86% of sustained R9700 DRAM bandwidth at `C1` (`~449 GB/s` out of `~520 GB/s` sustained cold DRAM), ~81% at `C4`, and ~71-73% at `C8`.

### Accuracy Check (Informational)

This overlay does not modify the `W3Rot-SB` target weights. As a paired non-regression check, stock Paiton `r8` and the optimized overlay were evaluated back-to-back on the same R9700 (`C=6`, thinking enabled; protocol and decoding parameters in [`benchmarks/run_eval.py`](benchmarks/run_eval.py)):

| Benchmark | BF16 (ref) | Stock `r8` (95% CI) | Optimized (95% CI) |
| --- | ---: | ---: | ---: |
| GSM8K 5-shot (`1,319`) | `95.5%` | `97.0%` (`95.9-97.8%`) | `97.2%` (`96.2-98.0%`) |
| HumanEval pass@1 (`164`) | `95.7%` | `95.7%` (`91.5-97.9%`) | `98.2%` (`94.8-99.4%`) |
| MMLU-Pro 0-shot (`14 x 100`) | `81.5%` | `81.1%` (`78.9-83.0%`) | `79.9%` (`77.8-81.9%`) |
| IFBench (`300`) | `79.5%` | `65.3%` (`59.8-70.5%`) | `63.0%` (`57.4-68.3%`) |

None of the differences between stock `r8` and the overlay are statistically significant (exact two-sided McNemar `p >= 0.13` across all four benchmarks).

## Repository Layout

- [`engine/kernels/`](engine/kernels/) - 18 RDNA4 HIP kernels and [`build.sh`](engine/kernels/build.sh)
- [`engine/overlay/`](engine/overlay/) - 15 runtime hook modules (`paiton_rdna4_opt`)
- [`engine/profile.json`](engine/profile.json) & [`engine/launch.py`](engine/launch.py) - pinned `r8` + `W3Rot-SB` profile and Docker launcher
- [`benchmarks/`](benchmarks/) - throughput runner ([`run_bench.py`](benchmarks/run_bench.py)), accuracy runner ([`run_eval.py`](benchmarks/run_eval.py)), corpus builder ([`build_corpus.py`](benchmarks/build_corpus.py)), and 1K-16K prompts ([`code`](benchmarks/prompts/code.md), [`prose`](benchmarks/prompts/prose.md), [`reasoning`](benchmarks/prompts/reasoning.md))
- [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md) - kernel and hook reference
- [`LICENSE.md`](LICENSE.md), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) & [`licenses/`](licenses/) - Apache-2.0 license and upstream notices
