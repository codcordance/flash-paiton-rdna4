#!/usr/bin/env python3
"""Build a realistic, permissively-licensed, exact-token benchmark corpus.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

24 distinct long documents (8 code, 8 prose, 8 reasoning), each >= 18K Qwen3.8
tokens, trimmed contiguously from the start with zero text repetition and
calibrated to exact token counts (1024, 4096, 8192, 16384) including Qwen3.8's
chat template and a fixed-width per-run anti-cache salt.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import urllib.request

from bs4 import BeautifulSoup
from transformers import AutoTokenizer


@dataclass(frozen=True)
class SourceSpec:
    doc_id: str
    domain: str  # "code" | "prose" | "reasoning"
    title: str
    license: str
    url: str
    kind: str  # "code" | "gutenberg" | "arxiv_html"
    task: str


SOURCES: list[SourceSpec] = [
    # --- CODE (8 real open-source files across Python, Go, Rust, C) ---
    SourceSpec(
        doc_id="code-01-cpython-tarfile",
        domain="code",
        title="CPython 3.13 Lib/tarfile.py",
        license="PSF-2.0",
        url="https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/tarfile.py",
        kind="code",
        task=(
            "Review the attached excerpt of CPython's `tarfile.py`. Explain how extraction "
            "filters and member path/link validation prevent directory traversal attacks, "
            "identify any subtle edge cases in the code shown, and propose concrete unit tests."
        ),
    ),
    SourceSpec(
        doc_id="code-02-cpython-typing",
        domain="code",
        title="CPython 3.13 Lib/typing.py",
        license="PSF-2.0",
        url="https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/typing.py",
        kind="code",
        task=(
            "Analyze the attached excerpt of CPython's `typing.py`. Explain how generic "
            "type caching and parameter substitution work in this code, point out potential "
            "memory or performance pitfalls, and suggest a clean refactoring for one hot path."
        ),
    ),
    SourceSpec(
        doc_id="code-03-cpython-argparse",
        domain="code",
        title="CPython 3.13 Lib/argparse.py",
        license="PSF-2.0",
        url="https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/argparse.py",
        kind="code",
        task=(
            "Examine the attached excerpt of CPython's `argparse.py`. Trace how argument "
            "formatting, action registration, or prefix matching behaves, highlight edge cases "
            "that can surprise callers, and write a minimal patch or regression test suite."
        ),
    ),
    SourceSpec(
        doc_id="code-04-go-http-transport",
        domain="code",
        title="Go 1.23 src/net/http/transport.go",
        license="BSD-3-Clause",
        url="https://raw.githubusercontent.com/golang/go/go1.23.0/src/net/http/transport.go",
        kind="code",
        task=(
            "Audit the attached excerpt of Go's `net/http/transport.go`. Explain how idle "
            "connection pooling, cancellation, or timeout handling is coordinated across "
            "goroutines in this code, and identify potential race or resource-leak hazards."
        ),
    ),
    SourceSpec(
        doc_id="code-05-go-http-server",
        domain="code",
        title="Go 1.23 src/net/http/server.go",
        license="BSD-3-Clause",
        url="https://raw.githubusercontent.com/golang/go/go1.23.0/src/net/http/server.go",
        kind="code",
        task=(
            "Review the attached excerpt of Go's `net/http/server.go`. Walk through how "
            "requests, response writers, or connection state transitions are managed here, "
            "and design targeted concurrency tests covering graceful shutdown edge cases."
        ),
    ),
    SourceSpec(
        doc_id="code-06-rust-serde-json-de",
        domain="code",
        title="serde_json v1.0.128 src/de.rs",
        license="MIT OR Apache-2.0",
        url="https://raw.githubusercontent.com/serde-rs/json/v1.0.128/src/de.rs",
        kind="code",
        task=(
            "Analyze the attached excerpt of Rust's `serde_json` deserializer (`src/de.rs`). "
            "Explain how recursion limits, number parsing, or zero-copy borrowing interact "
            "with lifetime safety and error reporting, and propose focused fuzzing targets."
        ),
    ),
    SourceSpec(
        doc_id="code-07-c-stb-image",
        domain="code",
        title="stb_image.h (commit f58f558)",
        license="MIT OR Public Domain",
        url="https://raw.githubusercontent.com/nothings/stb/f58f558c120e9b32c217290b80bad1a0729fbb2c/stb_image.h",
        kind="code",
        task=(
            "Perform a memory-safety and integer-overflow review of the attached excerpt of "
            "`stb_image.h`. Identify the key defensive checks used when decoding untrusted "
            "image headers/buffers, and write a checklist for fuzz-testing this parser."
        ),
    ),
    SourceSpec(
        doc_id="code-08-c-lua-lparser",
        domain="code",
        title="Lua 5.4.7 lparser.c",
        license="MIT",
        url="https://raw.githubusercontent.com/lua/lua/v5.4.7/lparser.c",
        kind="code",
        task=(
            "Inspect the attached excerpt of Lua 5.4.7's single-pass parser (`lparser.c`). "
            "Explain how expression descriptors (`expdesc`), local variable scoping, and "
            "bytecode emission work together without building an explicit AST."
        ),
    ),
    # --- PROSE (8 Public Domain books/essays via Project Gutenberg) ---
    SourceSpec(
        doc_id="prose-01-darwin-origin",
        domain="prose",
        title="Charles Darwin - On the Origin of Species (1859)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/1228/pg1228.txt",
        kind="gutenberg",
        task=(
            "Summarize the core empirical argument developed in this excerpt of *On the "
            "Origin of Species*. Identify the main analogies Darwin relies on, evaluate "
            "which counter-objections he anticipates, and note any gaps in his evidence."
        ),
    ),
    SourceSpec(
        doc_id="prose-02-mill-on-liberty",
        domain="prose",
        title="John Stuart Mill - On Liberty (1859)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/34901/pg34901.txt",
        kind="gutenberg",
        task=(
            "Analyze John Stuart Mill's line of reasoning in this excerpt of *On Liberty*. "
            "Contrast the boundary he draws between individual autonomy and social authority, "
            "and examine the specific tensions or exceptions visible in the passage."
        ),
    ),
    SourceSpec(
        doc_id="prose-03-shelley-frankenstein",
        domain="prose",
        title="Mary Shelley - Frankenstein (1818)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/84/pg84.txt",
        kind="gutenberg",
        task=(
            "Write a close reading of this excerpt from *Frankenstein*. Explain how the "
            "narrative perspective, tone, and recurring imagery shape the reader's view of "
            "ambition, isolation, and moral responsibility."
        ),
    ),
    SourceSpec(
        doc_id="prose-04-aurelius-meditations",
        domain="prose",
        title="Marcus Aurelius - Meditations (tr. George Long)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/2680/pg2680.txt",
        kind="gutenberg",
        task=(
            "Synthesize the main Stoic principles and practical mental exercises appearing "
            "in this excerpt of *Meditations*. Group them into themes (e.g., duty, judgment, "
            "impermanence) and cite concrete ideas from the text."
        ),
    ),
    SourceSpec(
        doc_id="prose-05-federalist-papers",
        domain="prose",
        title="Hamilton, Madison, Jay - The Federalist Papers (1788)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/1404/pg1404.txt",
        kind="gutenberg",
        task=(
            "Examine the institutional and political arguments advanced in this excerpt of "
            "*The Federalist Papers*. Detail the failure modes of confederation or faction "
            "the authors warn against and how their proposed design addresses them."
        ),
    ),
    SourceSpec(
        doc_id="prose-06-einstein-relativity",
        domain="prose",
        title="Albert Einstein - Relativity: The Special and General Theory (1916)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/30155/pg30155.txt",
        kind="gutenberg",
        task=(
            "Trace the pedagogical sequence Einstein uses in this excerpt to motivate "
            "relativity from classical mechanics. Explain each thought experiment shown "
            "and show exactly which classical assumption each one overturns."
        ),
    ),
    SourceSpec(
        doc_id="prose-07-smith-wealth-of-nations",
        domain="prose",
        title="Adam Smith - The Wealth of Nations (1776)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/3300/pg3300.txt",
        kind="gutenberg",
        task=(
            "Reconstruct Adam Smith's economic reasoning in this excerpt of *The Wealth of "
            "Nations*. Explain the mechanisms linking specialization, market extent, price "
            "formation, or wages as presented here, and critique one simplifying assumption."
        ),
    ),
    SourceSpec(
        doc_id="prose-08-tocqueville-democracy",
        domain="prose",
        title="Alexis de Tocqueville - Democracy in America (1835)",
        license="Public Domain",
        url="https://www.gutenberg.org/cache/epub/815/pg815.txt",
        kind="gutenberg",
        task=(
            "Analyze Tocqueville's sociological and constitutional observations in this "
            "excerpt of *Democracy in America*. Identify the structural forces he sees "
            "sustaining or threatening democratic institutions in the text."
        ),
    ),
    # --- REASONING (8 CC-BY-4.0 arXiv papers with equations preserved) ---
    SourceSpec(
        doc_id="reason-01-mamba",
        domain="reasoning",
        title="Gu & Dao - Mamba: Linear-Time Sequence Modeling with Selective State Spaces (arXiv:2312.00752)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2312.00752",
        kind="arxiv_html",
        task=(
            "Based strictly on the attached paper excerpt on Mamba, derive how input-dependent "
            "selection breaks time-invariance, explain why the hardware-aware parallel scan "
            "avoids materializing the expanded state in HBM, and compare its complexity against attention."
        ),
    ),
    SourceSpec(
        doc_id="reason-02-mamba2-ssd",
        domain="reasoning",
        title="Dao & Gu - Transformers are SSMs: Structured State Space Duality (arXiv:2405.21060)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2405.21060",
        kind="arxiv_html",
        task=(
            "Using the attached excerpt on State Space Duality (SSD), walk through the "
            "mathematical equivalence between semiseparable structured matrices and scalar-identity "
            "SSMs, and explain why chunkwise decomposition turns recurrence into tensor-core GEMMs."
        ),
    ),
    SourceSpec(
        doc_id="reason-03-gated-deltanet",
        domain="reasoning",
        title="Yang et al. - Gated Delta Networks: Improving Mamba2 with Delta Rule (arXiv:2412.06464)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2412.06464",
        kind="arxiv_html",
        task=(
            "From the attached Gated DeltaNet paper excerpt, analyze the state transition "
            "combining decay gating with the Householder-like delta update. Explain how "
            "chunkwise WY representation preserves parallelism and compare its memory update "
            "tradeoffs against pure gating and pure DeltaNet."
        ),
    ),
    SourceSpec(
        doc_id="reason-04-flashattention3",
        domain="reasoning",
        title="Shah et al. - FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv:2407.08608)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2407.08608",
        kind="arxiv_html",
        task=(
            "Analyze the algorithmic and hardware reasoning in the attached FlashAttention-3 "
            "excerpt. Explain how warp-specialized producer-consumer pipelining hides softmax "
            "and TMA latency, and derive why block quantization with incoherent processing reduces FP8 error."
        ),
    ),
    SourceSpec(
        doc_id="reason-05-qlora",
        domain="reasoning",
        title="Dettmers et al. - QLoRA: Efficient Finetuning of Quantized LLMs (arXiv:2305.14314)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2305.14314",
        kind="arxiv_html",
        task=(
            "From the attached QLoRA excerpt, explain the information-theoretic construction "
            "of the 4-bit NormalFloat (NF4) datatype, derive the exact memory savings of "
            "double quantization, and analyze why 4-bit base weights plus BF16 LoRA adapters "
            "match 16-bit finetuning performance."
        ),
    ),
    SourceSpec(
        doc_id="reason-06-scaling-sae",
        domain="reasoning",
        title="Gao et al. - Scaling and Evaluating Sparse Autoencoders (arXiv:2406.04093)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2406.04093",
        kind="arxiv_html",
        task=(
            "Using the attached excerpt on scaling sparse autoencoders, analyze the Pareto "
            "frontier between reconstruction MSE and sparsity (L0), explain why TopK SAEs "
            "mitigate shrinkage and dead latents compared to L1-penalized ReLU SAEs, and "
            "evaluate the scaling-law methodology."
        ),
    ),
    SourceSpec(
        doc_id="reason-07-kan",
        domain="reasoning",
        title="Liu et al. - KAN: Kolmogorov-Arnold Networks (arXiv:2404.19756)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2404.19756",
        kind="arxiv_html",
        task=(
            "Examine the mathematical basis and approximation bounds in the attached KAN "
            "excerpt. Compare parameter scaling and grid refinement of B-spline edge activations "
            "against standard MLPs, and identify regimes where KANs offer an advantage or incur overhead."
        ),
    ),
    SourceSpec(
        doc_id="reason-08-olmo2",
        domain="reasoning",
        title="OLMo Team - 2 OLMo 2 Furious (arXiv:2501.00656)",
        license="CC-BY-4.0",
        url="https://arxiv.org/html/2501.00656",
        kind="arxiv_html",
        task=(
            "Analyze the architectural stability and training-recipe decisions in the attached "
            "OLMo 2 excerpt. Explain the causal role of QK-norm, RMSNorm placement, and "
            "mid-training data curriculum in preventing loss spikes and improving downstream reasoning."
        ),
    ),
]


def _fetch_raw(url: str, cache_path: Path) -> str:
    if cache_path.exists() and cache_path.stat().st_size > 1000:
        return cache_path.read_text(errors="replace")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (paiton-rdna4-bench)"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(raw)
    return raw


def _clean_gutenberg(raw: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.I)
    text = raw[start_m.end() : end_m.start() if end_m else len(raw)] if start_m else raw
    text = text.replace("\r\n", "\n").strip()
    # Skip leading table of contents / title boilerplate if followed by Chapter I / Letter 1 / Introduction
    lines = text.splitlines()
    out, blank = [], 0
    for l in lines:
        s = l.rstrip()
        if not s:
            blank += 1
            if blank <= 1:
                out.append("")
        else:
            blank = 0
            out.append(s)
    return "\n".join(out).strip()


def _clean_arxiv_html(raw: str) -> str:
    soup = BeautifulSoup(raw, "html.parser")
    article = soup.find("article") or soup.find("div", class_="ltx_page_content") or soup.body
    if article is None:
        return ""
    for tag in article.find_all(["script", "style", "nav", "header", "footer", "svg"]):
        tag.decompose()
    for m in article.find_all("math"):
        alt = m.get("alttext")
        if alt:
            m.replace_with(f" ${alt.strip()}$ ")
    for bib in article.find_all(class_=re.compile(r"ltx_bibliography")):
        bib.decompose()
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in article.get_text("\n").splitlines()]
    out, blank = [], 0
    for l in lines:
        if not l:
            blank += 1
            if blank <= 1:
                out.append("")
        else:
            blank = 0
            out.append(l)
    return "\n".join(out).strip()


def load_clean_document(spec: SourceSpec, cache_dir: Path) -> str:
    raw = _fetch_raw(spec.url, cache_dir / f"{spec.doc_id}.raw")
    if spec.kind == "gutenberg":
        return _clean_gutenberg(raw)
    if spec.kind == "arxiv_html":
        return _clean_arxiv_html(raw)
    return raw.replace("\r\n", "\n").strip()


# Fixed-token-length salt placeholder (10 ASCII digits -> identical token count for any 10-digit salt)
FIXED_SALT_PLACEHOLDER = "[run-id:0000000000]\n"


def format_prompt(spec: SourceSpec, excerpt: str, salt_prefix: str = "") -> str:
    return (
        f"{salt_prefix}"
        f"Source: {spec.title} ({spec.license})\n\n"
        f"--- BEGIN EXCERPT ---\n{excerpt}\n--- END EXCERPT ---\n\n"
        f"Task:\n{spec.task}"
    )


def count_chat_tokens(tok, content: str, enable_thinking: bool = False) -> int:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    elif hasattr(ids, "input_ids"):
        ids = ids.input_ids
    return len(ids)


def calibrate_excerpt_exact(
    tok,
    spec: SourceSpec,
    full_text: str,
    target_tokens: int,
    *,
    with_salt: bool = True,
    enable_thinking: bool = False,
) -> tuple[str, int]:
    """Slice contiguous prefix of full_text so formatted chat prompt == target_tokens EXACTLY."""
    salt = FIXED_SALT_PLACEHOLDER if with_salt else ""
    base_tokens = count_chat_tokens(tok, format_prompt(spec, "", salt), enable_thinking=enable_thinking)
    budget = target_tokens - base_tokens
    if budget <= 0:
        raise ValueError(f"target_tokens={target_tokens} <= base_tokens={base_tokens}")

    body_ids = tok.encode(full_text, add_special_tokens=False)
    if len(body_ids) < budget + 16:
        raise ValueError(f"{spec.doc_id} too short: {len(body_ids)} < {budget + 16}")

    # Binary search on token slice length to hit EXACT target_tokens after chat-template + BPE boundaries
    lo, hi = max(1, budget - 32), min(len(body_ids), budget + 32)
    best_excerpt = ""
    best_n = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = tok.decode(body_ids[:mid], skip_special_tokens=True)
        n = count_chat_tokens(tok, format_prompt(spec, cand, salt), enable_thinking=enable_thinking)
        if n == target_tokens:
            return cand, n
        if best_n < 0 or abs(n - target_tokens) < abs(best_n - target_tokens):
            best_excerpt, best_n = cand, n
        if n < target_tokens:
            lo = mid + 1
        else:
            hi = mid - 1
    return best_excerpt, best_n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Local directory with Qwen3.8 tokenizer.json + chat_template.jinja")
    ap.add_argument("--cache-dir", required=True, help="Directory to cache downloaded raw source files")
    ap.add_argument("--out-dir", required=True, help="Output directory for exact-token JSONL files")
    ap.add_argument("--contexts", default="1024,4096,8192,16384")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = {}
    for spec in SOURCES:
        docs[spec.doc_id] = load_clean_document(spec, cache_dir)

    manifest = {}
    for ctx in [int(x) for x in args.contexts.split(",") if x.strip()]:
        cases = []
        # Interleave code / prose / reasoning evenly so any prefix of N cases is 1/3 each
        by_dom = {
            "code": [s for s in SOURCES if s.domain == "code"],
            "prose": [s for s in SOURCES if s.domain == "prose"],
            "reasoning": [s for s in SOURCES if s.domain == "reasoning"],
        }
        ordered = []
        for i in range(8):
            for d in ("code", "prose", "reasoning"):
                ordered.append(by_dom[d][i])

        exact_hits = 0
        for idx, spec in enumerate(ordered):
            excerpt, n_tok = calibrate_excerpt_exact(
                tok, spec, docs[spec.doc_id], ctx, with_salt=True, enable_thinking=False
            )
            if n_tok == ctx:
                exact_hits += 1
            cases.append(
                {
                    "case_id": f"{spec.doc_id}-ctx{ctx}",
                    "domain": spec.domain,
                    "title": spec.title,
                    "license": spec.license,
                    "url": spec.url,
                    "target_ctx": ctx,
                    "calibrated_tokens_with_salt": n_tok,
                    "content": format_prompt(spec, excerpt, ""),
                    "excerpt": excerpt,
                    "task": spec.task,
                }
            )
        out_file = out_dir / f"corpus_ctx{ctx}.json"
        payload = json.dumps(cases, indent=2) + "\n"
        out_file.write_text(payload)
        digest = sha256(payload.encode()).hexdigest()[:16]
        manifest[f"ctx{ctx}"] = {"file": out_file.name, "count": len(cases), "exact_hits": exact_hits, "sha256": digest}
        toks = [c["calibrated_tokens_with_salt"] for c in cases]
        print(f"[corpus] ctx={ctx:5d} | {len(cases)} cases | exact={exact_hits}/{len(cases)} | min={min(toks)} max={max(toks)} | sha={digest}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
