# Reasoning Benchmark Prompts

Full prompt sets by context length (Qwen3.8-27B tokenizer, exact token counts including chat template and fixed-width anti-cache salt, zero text repetition):

- **[1K (`1,024` tokens)](reasoning/1k.md)**
- **[4K (`4,096` tokens)](reasoning/4k.md)**
- **[8K (`8,192` tokens)](reasoning/8k.md)**
- **[16K (`16,384` tokens)](reasoning/16k.md)**

Generated reproducibly by [`benchmarks/build_corpus.py`](../build_corpus.py). Each case keeps the same task across all four context lengths while extending the contiguous excerpt from the source document.

## Cases

### 1. Gu & Dao - Mamba: Linear-Time Sequence Modeling with Selective State Spaces (arXiv:2312.00752)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2312.00752
- **Task**: Based strictly on the attached paper excerpt on Mamba, derive how input-dependent selection breaks time-invariance, explain why the hardware-aware parallel scan avoids materializing the expanded state in HBM, and compare its complexity against attention.

### 2. Dao & Gu - Transformers are SSMs: Structured State Space Duality (arXiv:2405.21060)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2405.21060
- **Task**: Using the attached excerpt on State Space Duality (SSD), walk through the mathematical equivalence between semiseparable structured matrices and scalar-identity SSMs, and explain why chunkwise decomposition turns recurrence into tensor-core GEMMs.

### 3. Yang et al. - Gated Delta Networks: Improving Mamba2 with Delta Rule (arXiv:2412.06464)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2412.06464
- **Task**: From the attached Gated DeltaNet paper excerpt, analyze the state transition combining decay gating with the Householder-like delta update. Explain how chunkwise WY representation preserves parallelism and compare its memory update tradeoffs against pure gating and pure DeltaNet.

### 4. Shah et al. - FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv:2407.08608)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2407.08608
- **Task**: Analyze the algorithmic and hardware reasoning in the attached FlashAttention-3 excerpt. Explain how warp-specialized producer-consumer pipelining hides softmax and TMA latency, and derive why block quantization with incoherent processing reduces FP8 error.

### 5. Dettmers et al. - QLoRA: Efficient Finetuning of Quantized LLMs (arXiv:2305.14314)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2305.14314
- **Task**: From the attached QLoRA excerpt, explain the information-theoretic construction of the 4-bit NormalFloat (NF4) datatype, derive the exact memory savings of double quantization, and analyze why 4-bit base weights plus BF16 LoRA adapters match 16-bit finetuning performance.

### 6. Gao et al. - Scaling and Evaluating Sparse Autoencoders (arXiv:2406.04093)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2406.04093
- **Task**: Using the attached excerpt on scaling sparse autoencoders, analyze the Pareto frontier between reconstruction MSE and sparsity (L0), explain why TopK SAEs mitigate shrinkage and dead latents compared to L1-penalized ReLU SAEs, and evaluate the scaling-law methodology.

### 7. Liu et al. - KAN: Kolmogorov-Arnold Networks (arXiv:2404.19756)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2404.19756
- **Task**: Examine the mathematical basis and approximation bounds in the attached KAN excerpt. Compare parameter scaling and grid refinement of B-spline edge activations against standard MLPs, and identify regimes where KANs offer an advantage or incur overhead.

### 8. OLMo Team - 2 OLMo 2 Furious (arXiv:2501.00656)

- **License**: `CC-BY-4.0`
- **Source**: https://arxiv.org/html/2501.00656
- **Task**: Analyze the architectural stability and training-recipe decisions in the attached OLMo 2 excerpt. Explain the causal role of QK-norm, RMSNorm placement, and mid-training data curriculum in preventing loss spikes and improving downstream reasoning.
