#!/usr/bin/env python3
"""Benchmark runner for Qwen3.8-27B on an OpenAI-compatible vLLM server.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Loads the exact-token 1K-16K prompts directly from `benchmarks/prompts/`
(code, prose, reasoning) and measures three workloads per scenario:
  1. C1 Cold Prefill + Pure Decode (0.0% KV prefix-cache hit)
  2. Pure Decode C4 & C8 (synchronous primed batches, zero prefill in window)
  3. Cold Mixed Workload C4 & C8 (continuous batching, 0.0% KV prefix-cache hit)

Requires only the Python 3.10+ standard library.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import queue
import re
from statistics import mean, median, quantiles
import time
from typing import Any
from urllib.request import Request, urlopen

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DOMAINS = ("code", "prose", "reasoning")
CTX_TO_TAG = {1024: "1k", 4096: "4k", 8192: "8k", 16384: "16k"}

_METRIC_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)


@dataclass(frozen=True)
class PromptCase:
    case_id: str
    domain: str
    title: str
    license: str
    target_ctx: int
    seed: int
    messages: list[dict[str, str]]


def _parse_domain_md(path: Path, domain: str, target_ctx: int) -> list[PromptCase]:
    """Parse prompts written in `benchmarks/prompts/<domain>/<tag>.md`."""
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## \d+\.\s+", text)[1:]
    cases: list[PromptCase] = []
    for sec in sections:
        title = sec.splitlines()[0].strip()
        cid_m = re.search(r"^- \*\*Case ID\*\*:\s*`([^`]+)`", sec, re.M)
        lic_m = re.search(r"^- \*\*License\*\*:\s*`([^`]+)`", sec, re.M)
        task_m = re.search(r"\*\*Task\*\*\n\n(.*?)\n\n<details>", sec, re.S)
        det_m = re.search(r"<details>\n<summary>.*?</summary>\n\n(.*?)\n\n</details>", sec, re.S)
        if not (cid_m and lic_m and task_m and det_m):
            raise ValueError(f"Failed to parse prompt section '{title}' in {path}")
        case_id = cid_m.group(1).strip()
        lic = lic_m.group(1).strip()
        task = task_m.group(1).strip()
        excerpt = det_m.group(1)
        if domain == "code" and excerpt.startswith("```\n") and excerpt.endswith("\n```"):
            excerpt = excerpt[4:-4]
        content = (
            f"Source: {title} ({lic})\n\n"
            f"--- BEGIN EXCERPT ---\n{excerpt}\n--- END EXCERPT ---\n\n"
            f"Task:\n{task}"
        )
        cases.append(
            PromptCase(
                case_id=case_id,
                domain=domain,
                title=title,
                license=lic,
                target_ctx=target_ctx,
                seed=0,
                messages=[{"role": "user", "content": content}],
            )
        )
    return cases


def load_prompts(prompts_dir: Path, target_ctx: int) -> tuple[list[PromptCase], str]:
    """Load and interleave code/prose/reasoning prompts for `target_ctx`."""
    tag = CTX_TO_TAG[target_ctx]
    by_dom = {d: _parse_domain_md(prompts_dir / d / f"{tag}.md", d, target_ctx) for d in DOMAINS}
    n_per_dom = min(len(v) for v in by_dom.values())
    ordered: list[PromptCase] = []
    for i in range(n_per_dom):
        for d in DOMAINS:
            c = by_dom[d][i]
            ordered.append(replace(c, seed=10000 + target_ctx + len(ordered)))
    digest = sha256(
        json.dumps([c.messages[0]["content"] for c in ordered], separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return ordered, digest


def salt_cases(cases: list[PromptCase], salt: str) -> list[PromptCase]:
    """Prepend a fixed-width 10-digit run tag so cold prompts keep exact token counts."""
    out: list[PromptCase] = []
    for c in cases:
        h = int(sha256(f"{salt}:{c.case_id}".encode()).hexdigest()[:12], 16) % 10_000_000_000
        tag = f"[run-id:{h:010d}]\n"
        msgs = [dict(m) for m in c.messages]
        for m in msgs:
            if m.get("role") == "user":
                m["content"] = tag + m["content"]
                break
        out.append(replace(c, messages=msgs))
    return out


def scrape_metrics(base_url: str, timeout: float = 10.0) -> dict[str, Any]:
    """Read vLLM Prometheus speculative-decoding and prefix-cache counters."""
    try:
        with urlopen(Request(base_url.rstrip("/") + "/metrics"), timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return {"error": str(exc)}
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line.strip())
        if not m:
            continue
        name, _, val_s = m.groups()
        if name in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
            "vllm:num_preemptions_total",
        ):
            totals[name] = totals.get(name, 0.0) + float(val_s)
    return totals


def diff_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    if "error" in before or "error" in after:
        return {}
    drafts = after.get("vllm:spec_decode_num_drafts_total", 0.0) - before.get("vllm:spec_decode_num_drafts_total", 0.0)
    draft_tok = after.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - before.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    acc_tok = after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - before.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    pc_hits = after.get("vllm:prefix_cache_hits_total", 0.0) - before.get("vllm:prefix_cache_hits_total", 0.0)
    pc_queries = after.get("vllm:prefix_cache_queries_total", 0.0) - before.get("vllm:prefix_cache_queries_total", 0.0)
    return {
        "drafts": int(round(drafts)),
        "draft_tokens": int(round(draft_tok)),
        "accepted_tokens": int(round(acc_tok)),
        "acceptance_rate": (acc_tok / draft_tok) if draft_tok > 0 else None,
        "mean_accepted_len": (1.0 + acc_tok / drafts) if drafts > 0 else None,
        "prefix_cache_hits": int(round(pc_hits)),
        "prefix_cache_queries": int(round(pc_queries)),
    }


def stream_request(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str | None,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
    seed: int,
    enable_thinking: bool,
    ignore_eos: bool = False,
    timeout: float = 360.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "presence_penalty": presence_penalty,
        "repetition_penalty": 1.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    req = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    t_send = time.monotonic()
    t_first: float | None = None
    chunk_times: list[float] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None

    with urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line.startswith(b"data:"):
                continue
            payload = raw_line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            ev = json.loads(payload)
            if "error" in ev:
                raise RuntimeError(f"API error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                ch = choices[0]
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

    t_end = time.monotonic()
    usage = usage or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft = (t_first - t_send) if t_first is not None else (t_end - t_send)
    dec_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
    return {
        "t_send": t_send,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_s": ttft,
        "decode_s": dec_s,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "decode_tps": ((ct - 1) / dec_s) if (ct > 1 and dec_s > 1e-6) else None,
        "finish_reason": finish_reason,
        "chunk_times": chunk_times,
    }


_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t_crit_95(n: int) -> float:
    """Two-sided 95% Student-t critical value for sample size `n` (`df = n - 1`)."""
    df = max(n - 1, 1)
    return _T_CRIT_95.get(df, 1.960)


def _ratio_jackknife_se(nums: list[float], dens: list[float], scale: float = 1.0) -> float:
    """Jackknife standard error for ratio estimator `scale * sum(nums) / sum(dens)`."""
    n = len(nums)
    if n < 2:
        return 0.0
    sn, sd = sum(nums), sum(dens)
    vals = [
        scale * (sn - nums[i]) / max(sd - dens[i], 1e-9)
        for i in range(n)
    ]
    m = sum(vals) / n
    return math.sqrt((n - 1) / n * sum((x - m) ** 2 for x in vals))


def _median_se(vals: list[float]) -> float:
    """Robust standard error of the sample median via IQR (`1.253 * IQR / (1.349 * sqrt(n))`)."""
    n = len(vals)
    if n < 2:
        return 0.0
    qs = quantiles(sorted(vals), n=4)
    iqr = qs[2] - qs[0]
    return 1.253 * (iqr / 1.349) / math.sqrt(n)


def run_warmup(base_url: str, model: str, api_key: str | None, prompts_dir: Path | None = None) -> None:
    """Warm GPU clocks, HIP graphs (C1..C8), prefill JIT kernels (1K..16K), and sampled/thinking paths."""
    ts = int(time.time())

    def _one(
        idx: int,
        approx_toks: int,
        max_tokens: int = 24,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        presence_penalty: float = 0.0,
        enable_thinking: bool = False,
    ) -> None:
        n_words = max(20, int(approx_toks / 5.8))
        body = " ".join(f"w{idx}_{j}" for j in range(n_words))
        r = stream_request(
            base_url,
            model,
            [{"role": "user", "content": f"[warmup:{ts}:{idx}]\nAcknowledge briefly.\n{body}"}],
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=1 + idx,
            enable_thinking=enable_thinking,
        )
        tps = r["prompt_tokens"] / max(r["ttft_s"], 1e-6)
        print(f"[warmup {idx:3d}] pt={r['prompt_tokens']:5d} ttft={r['ttft_s']*1000:6.1f}ms ({tps:6.1f} tok/s)", flush=True)

    for i, approx in enumerate([1024, 1024, 1024, 4096, 8192, 16384]):
        _one(i, approx)
    for conc in (4, 8):
        with ThreadPoolExecutor(max_workers=conc) as ex:
            for f in [ex.submit(_one, 100 * conc + k, 900) for k in range(conc)]:
                f.result()
    # Warm sampled (temp=0.8, top_p/top_k/presence_penalty) and thinking paths at exact 1K length before ctx1k C1
    if prompts_dir is not None and (prompts_dir / "code" / "1k.md").is_file():
        warm_cases, _ = load_prompts(prompts_dir, 1024)
        warm_salted = salt_cases(warm_cases[:3], f"warmup-1k-{ts}")
        for idx, (c, pp, th) in enumerate([
            (warm_salted[0], 0.8, False),
            (warm_salted[1], 0.0, True),
            (warm_salted[2], 0.0, False),
        ]):
            r = stream_request(
                base_url, model, c.messages, api_key=api_key,
                max_tokens=32, temperature=0.8, top_p=0.95, top_k=20,
                presence_penalty=pp, seed=c.seed, enable_thinking=th,
            )
            tps = r["prompt_tokens"] / max(r["ttft_s"], 1e-6)
            print(f"[warmup 90{idx}] pt={r['prompt_tokens']:5d} ttft={r['ttft_s']*1000:6.1f}ms ({tps:6.1f} tok/s)", flush=True)
        # Second pass on a fresh salt to settle KV block allocator at exact 1024 tokens
        warm_salted2 = salt_cases(warm_cases[3:5], f"warmup-1k2-{ts}")
        for idx, c in enumerate(warm_salted2):
            r = stream_request(
                base_url, model, c.messages, api_key=api_key,
                max_tokens=32, temperature=0.8, top_p=0.95, top_k=20,
                presence_penalty=0.0, seed=c.seed, enable_thinking=False,
            )
            tps = r["prompt_tokens"] / max(r["ttft_s"], 1e-6)
            print(f"[warmup 91{idx}] pt={r['prompt_tokens']:5d} ttft={r['ttft_s']*1000:6.1f}ms ({tps:6.1f} tok/s)", flush=True)
    else:
        for i in range(3):
            _one(900 + i, 1024, 32, temperature=0.8, top_p=0.95, top_k=20, presence_penalty=0.8, enable_thinking=False)
        for i in range(2):
            _one(910 + i, 1024, 32, temperature=0.8, top_p=0.95, top_k=20, presence_penalty=0.0, enable_thinking=True)
        _one(920, 1024, 32, temperature=0.8, top_p=0.95, top_k=20, presence_penalty=0.0, enable_thinking=False)
    print("[warmup] complete", flush=True)


def run_c1_cold(cases: list[PromptCase], *, base_url: str, model: str, api_key: str | None, cfg: dict[str, Any], salt: str) -> dict[str, Any]:
    salted = salt_cases(cases, salt)
    m0 = scrape_metrics(base_url)
    reqs: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for c in salted:
        rm0 = scrape_metrics(base_url)
        r = stream_request(
            base_url, model, c.messages, api_key=api_key,
            max_tokens=cfg["max_tokens"], temperature=cfg["temp"],
            top_p=cfg["top_p"], top_k=cfg["top_k"],
            presence_penalty=cfg["pp"], seed=c.seed, enable_thinking=cfg["think"],
        )
        rm = diff_metrics(rm0, scrape_metrics(base_url))
        r["case_id"], r["domain"] = c.case_id, c.domain
        r["drafts"] = rm.get("drafts") or 0
        r["accepted_tokens"] = rm.get("accepted_tokens") or 0
        r.pop("chunk_times", None)
        reqs.append(r)
    wall_s = time.monotonic() - t0
    metrics = diff_metrics(m0, scrape_metrics(base_url))

    tot_p = sum(r["prompt_tokens"] for r in reqs)
    tot_c = sum(r["cached_tokens"] for r in reqs)
    dec_reqs = [r for r in reqs if r["decode_s"] > 1e-6]
    dec_nums = [float(max(r["completion_tokens"] - 1, 0)) for r in dec_reqs]
    dec_dens = [float(r["decode_s"]) for r in dec_reqs]
    dec_tps = sum(dec_nums) / max(sum(dec_dens), 1e-6)
    dec_se = _ratio_jackknife_se(dec_nums, dec_dens)
    dec_ci95 = _t_crit_95(len(dec_reqs)) * dec_se

    step_reqs = [r for r in dec_reqs if (r.get("drafts") or 0) > 0]
    step_ms_nums = [1000.0 * float(r["decode_s"]) for r in step_reqs]
    step_counts = [
        float(max(r["completion_tokens"] - 1, 0)) / (1.0 + float(r["accepted_tokens"]) / float(r["drafts"]))
        for r in step_reqs
    ]
    ms_per_step = (sum(step_ms_nums) / max(sum(step_counts), 1e-6)) if step_reqs else None
    ms_se = _ratio_jackknife_se(step_ms_nums, step_counts) if len(step_reqs) >= 2 else 0.0
    ms_ci95 = _t_crit_95(len(step_reqs)) * ms_se if len(step_reqs) >= 2 else 0.0

    rates = [r["prompt_tokens"] / max(r["ttft_s"], 1e-6) for r in reqs]
    pref_se = _median_se(rates)
    pref_ci95 = _t_crit_95(len(rates)) * pref_se
    mal = metrics.get("mean_accepted_len")
    if ms_per_step is None and mal and dec_tps > 0:
        ms_per_step = 1000.0 * mal / dec_tps
    return {
        "summary": {
            "concurrency": 1,
            "num_requests": len(reqs),
            "wall_s": round(wall_s, 3),
            "prompt_tokens_range": [min(r["prompt_tokens"] for r in reqs), max(r["prompt_tokens"] for r in reqs)],
            "cache_hit_pct": round(100.0 * tot_c / max(tot_p, 1), 2),
            "pure_decode_tps": round(dec_tps, 2),
            "pure_decode_se": round(dec_se, 2),
            "pure_decode_ci95": round(dec_ci95, 2),
            "ms_per_step": round(ms_per_step, 2) if ms_per_step is not None else None,
            "ms_per_step_se": round(ms_se, 3) if ms_per_step is not None else None,
            "ms_per_step_ci95": round(ms_ci95, 3) if ms_per_step is not None else None,
            "mean_accepted_len": round(mal, 3) if mal is not None else None,
            "cold_prefill_median_tps": round(median(rates), 1),
            "cold_prefill_se": round(pref_se, 1),
            "cold_prefill_ci95": round(pref_ci95, 1),
            "cold_ttft_median_ms": round(median(r["ttft_s"] for r in reqs) * 1000.0, 1),
            "metrics": metrics,
        },
        "requests": reqs,
    }


def run_pure_decode_sync(
    cases: list[PromptCase], concurrency: int, num_batches: int, *,
    base_url: str, model: str, api_key: str | None, cfg: dict[str, Any], salt: str,
) -> dict[str, Any]:
    batches_out: list[dict[str, Any]] = []
    tot_toks, tot_s = 0.0, 0.0
    tot_drafts, tot_acc, tot_draft_tok = 0, 0, 0

    for b in range(num_batches):
        batch = [cases[(b * concurrency + i) % len(cases)] for i in range(concurrency)]
        salted = salt_cases(batch, f"{salt}-b{b}")
        # Prime only these C prompts so all prefills finish together before measurement
        for c in salted:
            stream_request(
                base_url, model, c.messages, api_key=api_key,
                max_tokens=1, temperature=cfg["temp"],
                top_p=cfg["top_p"], top_k=cfg["top_k"],
                presence_penalty=cfg["pp"], seed=c.seed, enable_thinking=cfg["think"],
            )

        m0 = scrape_metrics(base_url)

        def _one(c: PromptCase) -> dict[str, Any]:
            r = stream_request(
                base_url, model, c.messages, api_key=api_key,
                max_tokens=cfg["max_tokens"], temperature=cfg["temp"],
                top_p=cfg["top_p"], top_k=cfg["top_k"],
                presence_penalty=cfg["pp"], seed=c.seed, enable_thinking=cfg["think"],
                ignore_eos=True,
            )
            r["case_id"], r["domain"] = c.case_id, c.domain
            return r

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            reqs = list(ex.map(_one, salted))
        metrics = diff_metrics(m0, scrape_metrics(base_url))

        t_lo = max(r["t_first"] for r in reqs if r["t_first"] is not None)
        t_hi = min(r["t_end"] for r in reqs)
        win_s = t_hi - t_lo
        active = reqs
        if win_s <= 0.5:
            # Admission queue (e.g. KV pool fits C-1 concurrent sequences at 16K)
            reqs_sorted = sorted(reqs, key=lambda r: r["t_first"] or 1e18)
            for k in range(len(reqs_sorted), 1, -1):
                sub = reqs_sorted[:k]
                lo = max(r["t_first"] for r in sub)
                hi = min(r["t_end"] for r in sub)
                if hi - lo > 0.5:
                    active, t_lo, t_hi, win_s = sub, lo, hi, hi - lo
                    break

        win_toks = 0.0
        for r in active:
            ct = r["chunk_times"]
            if len(ct) > 1:
                after_first = ct[1:]
                in_win = sum(1 for t in after_first if t_lo <= t <= t_hi)
                win_toks += max(r["completion_tokens"] - 1, 0) * (in_win / len(after_first))
            else:
                win_toks += max(r["completion_tokens"] - 1, 0) * (win_s / max(r["decode_s"], 1e-6))

        tot_toks += win_toks
        tot_s += win_s
        tot_drafts += metrics.get("drafts") or 0
        tot_acc += metrics.get("accepted_tokens") or 0
        tot_draft_tok += metrics.get("draft_tokens") or 0
        for r in reqs:
            r.pop("chunk_times", None)
        b_mal = metrics.get("mean_accepted_len")
        b_tps = win_toks / max(win_s, 1e-6)
        b_ms = (1000.0 * len(active) * b_mal / b_tps) if (b_mal and b_tps > 0) else None
        batches_out.append({
            "batch": b,
            "active_concurrency": len(active),
            "window_s": round(win_s, 3),
            "window_tokens": round(win_toks, 2),
            "pure_decode_tps": round(b_tps, 2),
            "ms_per_step": round(b_ms, 3) if b_ms is not None else None,
            "mean_accepted_len": round(b_mal, 4) if b_mal is not None else None,
            "metrics": metrics,
        })

    agg = tot_toks / max(tot_s, 1e-6)
    b_nums = [b["window_tokens"] for b in batches_out]
    b_dens = [b["window_s"] for b in batches_out]
    agg_se = _ratio_jackknife_se(b_nums, b_dens)
    agg_ci95 = _t_crit_95(len(batches_out)) * agg_se
    mal = (1.0 + tot_acc / tot_drafts) if tot_drafts > 0 else None
    eff_c = min(x["active_concurrency"] for x in batches_out)
    ms_batches = [b for b in batches_out if b.get("mean_accepted_len") and b["window_tokens"] > 0]
    ms_nums = [1000.0 * b["window_s"] for b in ms_batches]
    ms_steps = [b["window_tokens"] / (b["active_concurrency"] * b["mean_accepted_len"]) for b in ms_batches]
    ms_per_step = (sum(ms_nums) / max(sum(ms_steps), 1e-6)) if ms_batches else (
        (1000.0 * eff_c * mal / agg) if (mal and agg > 0) else None
    )
    ms_se = _ratio_jackknife_se(ms_nums, ms_steps) if len(ms_batches) >= 2 else 0.0
    ms_ci95 = _t_crit_95(len(ms_batches)) * ms_se if len(ms_batches) >= 2 else 0.0
    return {
        "summary": {
            "concurrency": concurrency,
            "effective_concurrency": eff_c,
            "num_batches": num_batches,
            "total_window_s": round(tot_s, 3),
            "pure_decode_tps": round(agg, 2),
            "pure_decode_se": round(agg_se, 2),
            "pure_decode_ci95": round(agg_ci95, 2),
            "ms_per_step": round(ms_per_step, 2) if ms_per_step is not None else None,
            "ms_per_step_se": round(ms_se, 3) if ms_per_step is not None else None,
            "ms_per_step_ci95": round(ms_ci95, 3) if ms_per_step is not None else None,
            "mean_accepted_len": round(mal, 3) if mal is not None else None,
        },
        "batches": batches_out,
    }


def run_cold_mixed(
    cases: list[PromptCase], concurrency: int, *,
    base_url: str, model: str, api_key: str | None, cfg: dict[str, Any], salt: str,
) -> dict[str, Any]:
    salted = salt_cases(cases, salt)
    q: queue.Queue[PromptCase] = queue.Queue()
    for c in salted:
        q.put(c)

    m0 = scrape_metrics(base_url)
    results: list[dict[str, Any]] = []
    t0 = time.monotonic()

    def worker() -> list[dict[str, Any]]:
        local: list[dict[str, Any]] = []
        while True:
            try:
                c = q.get_nowait()
            except queue.Empty:
                break
            try:
                r = stream_request(
                    base_url, model, c.messages, api_key=api_key,
                    max_tokens=cfg["max_tokens"], temperature=cfg["temp"],
                    top_p=cfg["top_p"], top_k=cfg["top_k"],
                    presence_penalty=cfg["pp"], seed=c.seed, enable_thinking=cfg["think"],
                )
                r["case_id"], r["domain"] = c.case_id, c.domain
                r.pop("chunk_times", None)
                local.append(r)
            finally:
                q.task_done()
        return local

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for f in as_completed([ex.submit(worker) for _ in range(concurrency)]):
            results.extend(f.result())

    wall_s = time.monotonic() - t0
    metrics = diff_metrics(m0, scrape_metrics(base_url))
    tot_p = sum(r["prompt_tokens"] for r in results)
    tot_c = sum(r["cached_tokens"] for r in results)
    tot_comp = sum(r["completion_tokens"] for r in results)
    e2e_tps = tot_comp / max(wall_s, 1e-6)
    r_comps = [float(r["completion_tokens"]) for r in results]
    r_lats = [float(max(r["t_end"] - r["t_send"], 1e-6)) for r in results]
    litt = concurrency * sum(r_comps) / max(sum(r_lats), 1e-6)
    e2e_se = _ratio_jackknife_se(r_comps, r_lats, scale=concurrency * (e2e_tps / max(litt, 1e-6)))
    e2e_ci95 = _t_crit_95(len(results)) * e2e_se
    dec_rates = [r["decode_tps"] for r in results if r["decode_tps"] is not None]
    return {
        "summary": {
            "concurrency": concurrency,
            "num_requests": len(results),
            "wall_s": round(wall_s, 3),
            "cache_hit_pct": round(100.0 * tot_c / max(tot_p, 1), 2),
            "e2e_gen_tps": round(e2e_tps, 2),
            "e2e_gen_se": round(e2e_se, 2),
            "e2e_gen_ci95": round(e2e_ci95, 2),
            "mean_per_req_decode_tps": round(mean(dec_rates), 2) if dec_rates else None,
            "median_ttft_s": round(median(r["ttft_s"] for r in results), 3),
            "metrics": metrics,
        },
        "requests": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible vLLM base URL")
    ap.add_argument("--model", default="qwen3.8-27b", help="Served model name")
    ap.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR, help="Path to benchmarks/prompts/")
    ap.add_argument("--cells", default="ctx1k,ctx4k,ctx8k,ctx16k,think1k,greedy1k")
    ap.add_argument("--label", default="run")
    ap.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--skip-warmup", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("VLLM_API_KEY") or None
    with urlopen(Request(args.base_url.rstrip("/") + "/health"), timeout=10) as resp:
        assert resp.status == 200

    if not args.skip_warmup:
        run_warmup(args.base_url, args.model, api_key, args.prompts_dir)

    cell_defs = {
        "ctx1k":    dict(context=1024,  n_c1=12, pb4=6, pb8=6, n_mix=24, temp=0.8, pp=0.0, think=False),
        "ctx4k":    dict(context=4096,  n_c1=12, pb4=6, pb8=6, n_mix=24, temp=0.8, pp=0.8, think=False),
        "ctx8k":    dict(context=8192,  n_c1=12, pb4=6, pb8=6, n_mix=16, temp=0.8, pp=0.8, think=False),
        "ctx16k":   dict(context=16384, n_c1=12, pb4=6, pb8=6, n_mix=16, temp=0.8, pp=0.8, think=False),
        "think1k":  dict(context=1024,  n_c1=12, pb4=6, pb8=6, n_mix=24, temp=0.8, pp=0.0, think=True),
        "greedy1k": dict(context=1024,  n_c1=12, pb4=6, pb8=6, n_mix=24, temp=0.0, pp=0.0, think=False),
    }

    run_salt = f"{args.label}-{int(time.time())}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": args.base_url,
        "model": args.model,
        "cells": {},
    }

    for cname in [x.strip() for x in args.cells.split(",") if x.strip()]:
        cdef = cell_defs[cname]
        cases, digest = load_prompts(args.prompts_dir, cdef["context"])
        cfg = {
            "max_tokens": 512,
            "temp": cdef["temp"],
            "top_p": 0.95 if cdef["temp"] > 0 else 1.0,
            "top_k": 20 if cdef["temp"] > 0 else -1,
            "pp": cdef["pp"],
            "think": cdef["think"],
        }
        print(f"\n=== {cname} (ctx={cdef['context']}, temp={cfg['temp']}, pp={cfg['pp']}, think={cfg['think']}) ===", flush=True)

        c1 = run_c1_cold(cases[: cdef["n_c1"]], base_url=args.base_url, model=args.model, api_key=api_key, cfg=cfg, salt=f"{run_salt}-{cname}-c1")
        s1 = c1["summary"]
        print(
            f"  C1_COLD     | pt={s1['prompt_tokens_range'][0]}..{s1['prompt_tokens_range'][1]} | "
            f"dec={s1['pure_decode_tps']:.0f}±{s1['pure_decode_ci95']:.0f} tok/s "
            f"({s1['ms_per_step']}±{s1['ms_per_step_ci95']:.2f}ms/st, L={s1['mean_accepted_len']}) | "
            f"prefill={s1['cold_prefill_median_tps']:.0f}±{s1['cold_prefill_ci95']:.0f} tok/s | cache={s1['cache_hit_pct']}%",
            flush=True,
        )

        # Deterministic salt for pure_decode ensures identical prompt prefixes and matched L across engines
        pd4 = run_pure_decode_sync(cases, 4, cdef["pb4"], base_url=args.base_url, model=args.model, api_key=api_key, cfg=cfg, salt=f"pd-fixed-{cname}-c4")
        pd8 = run_pure_decode_sync(cases, 8, cdef["pb8"], base_url=args.base_url, model=args.model, api_key=api_key, cfg=cfg, salt=f"pd-fixed-{cname}-c8")
        s4, s8 = pd4["summary"], pd8["summary"]
        print(
            f"  PURE_DECODE | C4={s4['pure_decode_tps']:.0f}±{s4['pure_decode_ci95']:.0f} tok/s "
            f"({s4['ms_per_step']}±{s4['ms_per_step_ci95']:.2f}ms/st, L={s4['mean_accepted_len']}) | "
            f"C8={s8['pure_decode_tps']:.0f}±{s8['pure_decode_ci95']:.0f} tok/s "
            f"({s8['ms_per_step']}±{s8['ms_per_step_ci95']:.2f}ms/st, L={s8['mean_accepted_len']})",
            flush=True,
        )

        mx4 = run_cold_mixed(cases[: cdef["n_mix"]], 4, base_url=args.base_url, model=args.model, api_key=api_key, cfg=cfg, salt=f"{run_salt}-{cname}-mx4")
        mx8 = run_cold_mixed(cases[: cdef["n_mix"]], 8, base_url=args.base_url, model=args.model, api_key=api_key, cfg=cfg, salt=f"{run_salt}-{cname}-mx8")
        print(
            f"  COLD_MIXED  | C4={mx4['summary']['e2e_gen_tps']:.0f}±{mx4['summary']['e2e_gen_ci95']:.0f} tok/s ({mx4['summary']['cache_hit_pct']}% cache) | "
            f"C8={mx8['summary']['e2e_gen_tps']:.0f}±{mx8['summary']['e2e_gen_ci95']:.0f} tok/s ({mx8['summary']['cache_hit_pct']}% cache)",
            flush=True,
        )

        report["cells"][cname] = {
            "cell": cname,
            "context": cdef["context"],
            "corpus_sha256": digest,
            "c1_cold": c1,
            "pure_decode_c4": pd4,
            "pure_decode_c8": pd8,
            "cold_mixed_c4": mx4,
            "cold_mixed_c8": mx8,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nDone -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
