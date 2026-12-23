# Third-party notices

- This repository's engine overlay, RDNA4 HIP kernels, and benchmark scripts are licensed under [Apache-2.0](LICENSE.md).
- The [licenses directory](licenses/) preserves the original notices for AITER, Composable Kernel, Triton, and Flash Linear Attention.
- The Paiton container image and external model checkpoints (`unsloth/Qwen3.8-27B-NVFP4`, `EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4`, `tcclaviger/Qwen3.8-27B-DFlash2-FP8`) are obtained separately under their respective licenses and terms.

## Benchmark prompt excerpts (`benchmarks/prompts/`)

The files under [`benchmarks/prompts/`](benchmarks/prompts/) contain contiguous excerpts trimmed to exact token lengths (`1K`, `4K`, `8K`, `16K`) and converted to plain text where applicable by [`benchmarks/build_corpus.py`](benchmarks/build_corpus.py). Each upstream source retains its original copyright and license:

### Code
- **CPython 3.13** (`Lib/tarfile.py`, `Lib/typing.py`, `Lib/argparse.py`, tag `v3.13.0`) - Copyright (c) Python Software Foundation, licensed under [PSF-2.0](https://docs.python.org/3/license.html).
- **Go 1.23** (`src/net/http/transport.go`, `src/net/http/server.go`, tag `go1.23.0`) - Copyright (c) The Go Authors, licensed under [BSD-3-Clause](https://go.dev/LICENSE).
- **serde_json** (`src/de.rs`, tag `v1.0.128`) - Copyright (c) Erick Tryzelaar and David Tolnay, dual-licensed under [MIT](https://github.com/serde-rs/json/blob/master/LICENSE-MIT) or [Apache-2.0](https://github.com/serde-rs/json/blob/master/LICENSE-APACHE).
- **stb** (`stb_image.h`, commit `f58f558`) - Sean Barrett et al., dual-licensed under [MIT or Public Domain](https://github.com/nothings/stb/blob/master/LICENSE).
- **Lua 5.4.7** (`lparser.c`, tag `v5.4.7`) - Copyright (c) Lua.org, PUC-Rio, licensed under [MIT](https://www.lua.org/license.html).

### Prose (Public Domain)
- Public-domain works obtained via Project Gutenberg (with Project Gutenberg headers/footers stripped): Charles Darwin (*On the Origin of Species*), John Stuart Mill (*On Liberty*), Mary Shelley (*Frankenstein*), Marcus Aurelius (*Meditations*, tr. George Long), Hamilton/Madison/Jay (*The Federalist Papers*), Albert Einstein (*Relativity: The Special and General Theory*), Adam Smith (*The Wealth of Nations*), and Alexis de Tocqueville (*Democracy in America*).

### Reasoning (`CC-BY-4.0`)
The following arXiv papers are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Excerpts were extracted from the official arXiv HTML renditions to plain text (preserving LaTeX equations) and trimmed to `1K`/`4K`/`8K`/`16K` tokens without altering the original text:
- Albert Gu and Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- Tri Dao and Albert Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- Songlin Yang, Jan Kautz, and Ali Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao, *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)
- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer, *QLoRA: Efficient Finetuning of Quantized LLMs*, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Leo Gao, Tom Dupre la Tour, Henk Tillman, Gabriel Goh, Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike, and Jeffrey Wu, *Scaling and Evaluating Sparse Autoencoders*, [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
- Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljacic, Thomas Y. Hou, and Max Tegmark, *KAN: Kolmogorov-Arnold Networks*, [arXiv:2404.19756](https://arxiv.org/abs/2404.19756)
- Team OLMo, *2 OLMo 2 Furious*, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656)
