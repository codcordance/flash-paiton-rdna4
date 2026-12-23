#!/usr/bin/env python3
"""Paired accuracy evaluation runner for Qwen3.8-27B on an OpenAI-compatible vLLM server.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon

Evaluates four benchmarks back-to-back under identical prompts, seeds, and
decoding settings to check non-regression between stock Paiton r8 (W3Rot-SB)
and the flash-paiton-rdna4 overlay (which leaves W3Rot-SB weights unchanged):

  1. GSM8K 5-shot (1,319):
       temp=1.0, top_p=0.95, top_k=20, reasoning_effort=xhigh, max_tokens=8192
  2. HumanEval pass@1 (164):
       temp=1.0, top_p=0.95, top_k=20, reasoning_effort=xhigh, max_tokens=24576
  3. MMLU-Pro 0-shot stratified subset (14 x 100 = 1,400, seed=42):
       temp=0.7, top_p=0.95, top_k=20, reasoning_effort=medium, max_tokens=24576
  4. IFBench (300 prompts, official allenai/IFBench prompt-level loose verifier):
       temp=1.0, top_p=0.95, top_k=20, reasoning_effort=medium, max_tokens=16384

All requests use presence_penalty=0.0, repetition_penalty=1.0, enable_thinking=True,
seed=(42 + item_index), and concurrency C=6 on the same R9700 GPU.

Reference paired r8 results (95% Wilson CI, exact two-sided McNemar p-value):
  - GSM8K 5-shot (1,319):
      BF16 ref 95.5% | Stock r8 97.0% (95.9-97.8%, 1279/1319)
                     | Optimized 97.2% (96.2-98.0%, 1282/1319) | McNemar p=0.68
  - HumanEval pass@1 (164):
      BF16 ref 95.7% | Stock r8 95.7% (91.5-97.9%, 157/164)
                     | Optimized 98.2% (94.8-99.4%, 161/164)   | McNemar p=0.13
  - MMLU-Pro 0-shot (14 x 100):
      BF16 ref 81.5% | Stock r8 81.1% (78.9-83.0%, 1135/1400)
                     | Optimized 79.9% (77.8-81.9%, 1119/1400) | McNemar p=0.17
  - IFBench prompt loose (300):
      BF16 ref 79.5% | Stock r8 65.3% (59.8-70.5%, 196/300)
                     | Optimized 63.0% (57.4-68.3%, 189/300)   | McNemar p=0.43

BF16 reference sources:
  - GSM8K, HumanEval, MMLU-Pro: EliovpAI/Qwen3.8-27B-W3Rot-SB-Paiton-RDNA4 model card.
  - IFBench (79.5%): official Qwen3.8-27B figure reported with a larger thinking
    budget than our 16,384-token completion cap.

Expected local dataset files under --data-dir (JSON lists from Hugging Face datasets):
  - gsm8k_test.json (openai/gsm8k main test, 1,319 items)
  - gsm8k_5shot.json (first 5 items of openai/gsm8k main train)
  - humaneval_test.json (openai/openai_humaneval test, 164 items)
  - mmlu_pro_1400.json (TIGER-Lab/MMLU-Pro test, 100 stratified items per 14 categories)
  - For IFBench, point --ifbench-dir at a checkout of https://github.com/allenai/IFBench
    with dependencies installed via `uv sync`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

# Fixed per-task decoding settings shared verbatim across stock and optimized runs.
TASK_CFG = {
    "gsm8k":     {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "effort": "xhigh",  "max_tokens": 8192},
    "humaneval": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "effort": "xhigh",  "max_tokens": 24576},
    "mmlu_pro":  {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "effort": "medium", "max_tokens": 24576},
    "ifbench":   {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "effort": "medium", "max_tokens": 16384},
}


def wilson_ci95(k: int, n: int) -> tuple[float, float, float]:
    """Return (accuracy_pct, ci95_low_pct, ci95_high_pct) via the Wilson score interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p * 100.0, max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant paired counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n > 800:
        z = (abs(b - c) - 1.0) / math.sqrt(n)
        return math.erfc(z / math.sqrt(2.0))
    log2n = n * math.log(2.0)
    tail = sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2n)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def call_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    thinking: bool,
    reasoning_effort: str | None,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": seed,
    }
    ctk: dict[str, object] = {"enable_thinking": thinking}
    if thinking and reasoning_effort:
        ctk["reasoning_effort"] = reasoning_effort
    payload["chat_template_kwargs"] = ctk

    data = json.dumps(payload).encode("utf-8")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(url, data=data, headers=headers)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            choice = body["choices"][0]
            msg = choice["message"]
            usage = body.get("usage", {})
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "elapsed_s": dt,
            }
        except Exception as err:
            last_err = err
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"API call failed after retries: {last_err}")


# ---------------------------------------------------------------------------
# 1. HumanEval pass@1 (164)
# ---------------------------------------------------------------------------
def build_humaneval_messages(item: dict) -> list[dict]:
    prompt = item["prompt"]
    user_msg = (
        "Complete the following Python function. Return only valid Python code inside a "
        "single ```python``` code block, preserving the exact function signature and imports.\n\n"
        f"```python\n{prompt}\n```"
    )
    return [{"role": "user", "content": user_msg}]


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip("\n")
    return text.strip()


def assemble_humaneval_script(item: dict, content: str) -> str:
    code = extract_python_code(content)
    entry = item["entry_point"]
    prompt = item["prompt"]
    match = re.search(rf"^def\s+{re.escape(entry)}\b", prompt, flags=re.M)
    prefix = prompt[: match.start()] if match else ""
    if re.search(rf"^\s*def\s+{re.escape(entry)}\b", code, flags=re.M):
        candidate = prefix + "\n" + code
    else:
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            code = "\n".join("    " + ln if ln.strip() else "" for ln in lines)
        candidate = prompt + "\n" + code
    return candidate + "\n\n" + item["test"] + f"\n\ncheck({entry})\n"


def grade_humaneval(item: dict, content: str) -> tuple[bool, str]:
    if not content.strip():
        return False, "empty_content"
    script = assemble_humaneval_script(item, content)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            text=True,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else f"rc={proc.returncode}")[:180]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as err:
        return False, f"exec_err:{err}"[:180]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 2. GSM8K 5-shot (1,319)
# ---------------------------------------------------------------------------
def normalize_num(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    val = raw.strip().replace(",", "").replace("$", "").replace(" ", "").rstrip(".%")
    if not val:
        return None
    try:
        return Decimal(val)
    except InvalidOperation:
        frac = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", val)
        if frac:
            try:
                den = Decimal(frac.group(2))
                if den != 0:
                    return Decimal(frac.group(1)) / den
            except InvalidOperation:
                pass
        return None


def extract_gsm8k_gold(ans_str: str) -> Decimal:
    match = re.search(r"####\s*([^\n]+)", ans_str)
    assert match, f"Missing gold #### in {ans_str!r}"
    val = normalize_num(match.group(1))
    assert val is not None, f"Unparseable gold {match.group(1)!r}"
    return val


def extract_gsm8k_pred(content: str) -> tuple[Decimal | None, str]:
    if not content.strip():
        return None, ""
    hashes = re.findall(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", content)
    if hashes:
        return normalize_num(hashes[-1]), hashes[-1]
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", content)
    if boxed:
        raw = re.sub(r"\\text\{[^{}]*\}", "", boxed[-1])
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", raw)
        if nums:
            return normalize_num(nums[-1]), nums[-1]
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", content)
    if nums:
        return normalize_num(nums[-1]), nums[-1]
    return None, ""


def build_gsm8k_messages(item: dict, shots: list[dict]) -> list[dict]:
    # Place the 5 few-shot examples inside one user turn so thinking mode emits
    # a single clean </think> block instead of mimicking un-thought assistant turns.
    ex_blocks = [
        f"Example {i}:\nQuestion: {sh['question']}\nAnswer:\n{sh['answer']}"
        for i, sh in enumerate(shots, 1)
    ]
    user_msg = (
        "Solve the grade-school math word problem step by step, following the format of the "
        "examples below. End your final response with `#### <number>` containing only the final numeric answer.\n\n"
        + "\n\n".join(ex_blocks)
        + f"\n\nNow solve this question:\nQuestion: {item['question']}"
    )
    return [{"role": "user", "content": user_msg}]


def grade_gsm8k(
    item: dict, content: str, reasoning: str = "", finish_reason: str = ""
) -> tuple[bool, str]:
    gold = extract_gsm8k_gold(item["answer"])
    text = content
    src = ""
    if not text.strip() and finish_reason == "stop" and reasoning.strip():
        text = reasoning
        src = " (from_reasoning)"
    pred, raw = extract_gsm8k_pred(text)
    if pred is None:
        return False, f"no_number{src}"
    ok = abs(pred - gold) <= Decimal("1e-6")
    return ok, f"pred={raw} gold={gold}{src}"


# ---------------------------------------------------------------------------
# 3. MMLU-Pro 0-shot (14 x 100 = 1,400)
# ---------------------------------------------------------------------------
LETTERS = "ABCDEFGHIJ"


def build_mmlu_pro_messages(item: dict) -> list[dict]:
    opts = item["options"]
    opt_lines = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(opts))
    valid_end = LETTERS[len(opts) - 1]
    user_msg = (
        f"The following is a multiple-choice question about {item['category']}. "
        f"Choose the single best option from A to {valid_end} and end your response with "
        f"`Answer: (X)` where X is the chosen letter.\n\n"
        f"Question: {item['question']}\n\n"
        f"Options:\n{opt_lines}"
    )
    return [{"role": "user", "content": user_msg}]


def extract_mc_pred(content: str, num_opts: int) -> str | None:
    if not content.strip():
        return None
    cls = f"[{LETTERS[:num_opts]}]"
    patterns = [
        rf"(?:final\s+)?answer\s*(?:is|:)\s*(?:\*\*|__)?\s*\(?({cls})\)?(?:\*\*|__)?\b",
        rf"\\boxed\{{\s*(?:\\text\{{)?\s*\(?({cls})\)?\s*\}}?\s*\}}",
        rf"(?:option|choice)\s*(?:\*\*|__)?\s*\(?({cls})\)?(?:\*\*|__)?\s*(?:is\s+correct|\.|!|$)",
    ]
    for pat in patterns:
        found = re.findall(pat, content, flags=re.I)
        if found:
            return found[-1].upper()
    parens = re.findall(rf"\(({cls})\)", content)
    if parens:
        return parens[-1].upper()
    tail_letters = re.findall(rf"\b({cls})\b", content[-120:])
    if tail_letters:
        return tail_letters[-1]
    return None


def grade_mc(gold: str, content: str, num_opts: int) -> tuple[bool, str]:
    gold = gold.strip().upper()
    pred = extract_mc_pred(content, num_opts)
    if pred is None:
        return False, f"no_letter gold={gold}"
    return (pred == gold), f"pred={pred} gold={gold}"


# ---------------------------------------------------------------------------
# 4. IFBench (300 prompts, official allenai/IFBench prompt-level loose score)
# ---------------------------------------------------------------------------
def load_ifbench_items(ifbench_dir: Path) -> list[dict]:
    path = ifbench_dir / "data" / "IFBench_test.jsonl"
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def score_ifbench_official(
    items: list[dict], done: dict[str, dict], out_dir: Path, ifbench_dir: Path, tag: str
) -> dict:
    in_path = out_dir / f"ifbench_input_{tag}.jsonl"
    resp_path = out_dir / f"ifbench_responses_{tag}.jsonl"
    eval_out_dir = out_dir / f"ifbench_eval_{tag}"
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    with in_path.open("w", encoding="utf-8") as fi, resp_path.open("w", encoding="utf-8") as fr:
        for it in items:
            rec = done[f"ifbench_{it['key']}"]
            fi.write(json.dumps(it) + "\n")
            fr.write(json.dumps({"prompt": it["prompt"], "response": rec.get("content", "")}) + "\n")

    subprocess.run(
        [
            "uv", "run", "python", "-m", "run_eval",
            f"--input_data={in_path}",
            f"--input_response_data={resp_path}",
            f"--output_dir={eval_out_dir}",
        ],
        cwd=str(ifbench_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    loose_path = eval_out_dir / f"ifbench_responses_{tag}-eval_results_loose.jsonl"
    rows = [json.loads(ln) for ln in loose_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    k = sum(1 for r in rows if r.get("follow_all_instructions"))
    p, lo, hi = wilson_ci95(k, n)
    return {
        "n": n,
        "correct": k,
        "accuracy_pct": round(p, 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
    }


def run_task(task: str, args: argparse.Namespace) -> dict:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    jsonl_path = out_dir / f"{task}_{tag}.jsonl"
    cfg = TASK_CFG[task]

    shots = None
    if task == "humaneval":
        items = json.loads((data_dir / "humaneval_test.json").read_text(encoding="utf-8"))
        key_fn = lambda i, it: it["task_id"]
    elif task == "gsm8k":
        items = json.loads((data_dir / "gsm8k_test.json").read_text(encoding="utf-8"))
        shots = json.loads((data_dir / "gsm8k_5shot.json").read_text(encoding="utf-8"))
        key_fn = lambda i, it: f"gsm8k_{i}"
    elif task == "mmlu_pro":
        items = json.loads((data_dir / "mmlu_pro_1400.json").read_text(encoding="utf-8"))
        key_fn = lambda i, it: f"mmlu_pro_{it['question_id']}"
    elif task == "ifbench":
        items = load_ifbench_items(Path(args.ifbench_dir))
        key_fn = lambda i, it: f"ifbench_{it['key']}"
    else:
        raise ValueError(f"Unsupported task: {task}")

    if args.limit > 0:
        items = items[: args.limit]

    done: dict[str, dict] = {}
    if jsonl_path.exists() and not args.fresh:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec

    pending = [(i, key_fn(i, it), it) for i, it in enumerate(items) if key_fn(i, it) not in done]
    print(
        f"[{task}] total={len(items)} done={len(done)} pending={len(pending)} "
        f"C={args.concurrency} temp={cfg['temperature']} effort={cfg['effort']} max_tokens={cfg['max_tokens']}",
        flush=True,
    )

    lock = threading.Lock()
    t_start = time.perf_counter()
    completed_now = 0
    total_gen_toks = 0

    def worker(idx: int, item_id: str, item: dict) -> dict:
        if task == "humaneval":
            msgs = build_humaneval_messages(item)
        elif task == "gsm8k":
            assert shots is not None
            msgs = build_gsm8k_messages(item, shots)
        elif task == "mmlu_pro":
            msgs = build_mmlu_pro_messages(item)
        else:
            msgs = [{"role": "user", "content": item["prompt"]}]

        resp = call_chat(
            args.base_url,
            args.api_key,
            args.model,
            msgs,
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=cfg["top_k"],
            seed=args.seed + idx,
            thinking=True,
            reasoning_effort=cfg["effort"],
        )
        content = resp["content"]
        if task == "humaneval":
            ok, detail = grade_humaneval(item, content)
        elif task == "gsm8k":
            ok, detail = grade_gsm8k(item, content, resp["reasoning"], resp["finish_reason"] or "")
        elif task == "mmlu_pro":
            ok, detail = grade_mc(item["answer"], content, len(item["options"]))
        else:
            ok, detail = False, "deferred_to_official_ifbench"

        rec: dict[str, object] = {
            "id": item_id,
            "idx": idx,
            "category": item.get("category", ""),
            "correct": ok,
            "detail": detail,
            "finish_reason": resp["finish_reason"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "elapsed_s": round(resp["elapsed_s"], 3),
            "content_len": len(content),
            "reasoning_len": len(resp["reasoning"]),
        }
        if task == "ifbench":
            rec["content"] = content
        return rec

    if pending:
        mode = "w" if args.fresh else "a"
        with jsonl_path.open(mode, encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(worker, idx, iid, it) for idx, iid, it in pending]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        done[str(rec["id"])] = rec
                        completed_now += 1
                        total_gen_toks += int(rec["completion_tokens"])
                        if completed_now % args.log_every == 0 or completed_now == len(pending):
                            dt = time.perf_counter() - t_start
                            n_tot = len(done)
                            n_trunc = sum(1 for r in done.values() if r["finish_reason"] == "length")
                            tps = total_gen_toks / max(dt, 1e-6)
                            eta = (len(pending) - completed_now) * (dt / completed_now)
                            if task == "ifbench":
                                print(
                                    f"  [{task}] {n_tot}/{len(items)} trunc={n_trunc} "
                                    f"avg_tok={total_gen_toks / completed_now:.0f} agg={tps:.0f} tok/s "
                                    f"elapsed={dt / 60:.1f}m ETA={eta / 60:.1f}m",
                                    flush=True,
                                )
                            else:
                                n_ok = sum(1 for r in done.values() if r["correct"])
                                print(
                                    f"  [{task}] {n_tot}/{len(items)} acc={100 * n_ok / n_tot:.2f}% "
                                    f"({n_ok}/{n_tot}) trunc={n_trunc} avg_tok={total_gen_toks / completed_now:.0f} "
                                    f"agg={tps:.0f} tok/s elapsed={dt / 60:.1f}m ETA={eta / 60:.1f}m",
                                    flush=True,
                                )

    recs = [done[key_fn(i, it)] for i, it in enumerate(items)]
    n = len(recs)
    trunc = sum(1 for r in recs if r["finish_reason"] == "length")
    empty = sum(1 for r in recs if r["content_len"] == 0)
    avg_tok = sum(int(r["completion_tokens"]) for r in recs) / max(n, 1)

    if task == "ifbench":
        ifb = score_ifbench_official(items, done, out_dir, Path(args.ifbench_dir), tag)
        summary = {
            "task": task,
            **ifb,
            "truncated": trunc,
            "empty_content": empty,
            "avg_completion_tokens": round(avg_tok, 1),
        }
        print(
            f"==> [ifbench] FINAL (loose): {ifb['accuracy_pct']:.2f}% ({ifb['correct']}/{ifb['n']}) "
            f"[95% Wilson CI: {ifb['ci95_lo']:.2f}%..{ifb['ci95_hi']:.2f}%], trunc={trunc}, avg_tok={avg_tok:.0f}",
            flush=True,
        )
        return summary

    k = sum(1 for r in recs if r["correct"])
    p, lo, hi = wilson_ci95(k, n)
    summary = {
        "task": task,
        "n": n,
        "correct": k,
        "accuracy_pct": round(p, 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
        "truncated": trunc,
        "empty_content": empty,
        "avg_completion_tokens": round(avg_tok, 1),
    }
    print(
        f"==> [{task}] FINAL: {p:.2f}% ({k}/{n}) [95% Wilson CI: {lo:.2f}%..{hi:.2f}%], "
        f"trunc={trunc}, empty={empty}, avg_tok={avg_tok:.0f}",
        flush=True,
    )
    return summary


def compare_tags(out_dir: Path, tag_a: str, tag_b: str, tasks: list[str]) -> None:
    """Print paired accuracy deltas and exact two-sided McNemar p-values between two runs."""
    for task in tasks:
        if task == "ifbench":
            pa = out_dir / f"ifbench_eval_{tag_a}" / f"ifbench_responses_{tag_a}-eval_results_loose.jsonl"
            pb = out_dir / f"ifbench_eval_{tag_b}" / f"ifbench_responses_{tag_b}-eval_results_loose.jsonl"
            if not pa.exists() or not pb.exists():
                continue
            ma = {
                r["prompt"]: bool(r["follow_all_instructions"])
                for r in (json.loads(l) for l in pa.read_text(encoding="utf-8").splitlines() if l.strip())
            }
            mb = {
                r["prompt"]: bool(r["follow_all_instructions"])
                for r in (json.loads(l) for l in pb.read_text(encoding="utf-8").splitlines() if l.strip())
            }
        else:
            pa = out_dir / f"{task}_{tag_a}.jsonl"
            pb = out_dir / f"{task}_{tag_b}.jsonl"
            if not pa.exists() or not pb.exists():
                continue
            ma = {
                r["id"]: bool(r["correct"])
                for r in (json.loads(l) for l in pa.read_text(encoding="utf-8").splitlines() if l.strip())
            }
            mb = {
                r["id"]: bool(r["correct"])
                for r in (json.loads(l) for l in pb.read_text(encoding="utf-8").splitlines() if l.strip())
            }

        keys = sorted(set(ma) & set(mb))
        n = len(keys)
        ka = sum(ma[k] for k in keys)
        kb = sum(mb[k] for k in keys)
        b_only = sum(1 for k in keys if not ma[k] and mb[k])
        a_only = sum(1 for k in keys if ma[k] and not mb[k])
        pa_pct, alo, ahi = wilson_ci95(ka, n)
        pb_pct, blo, bhi = wilson_ci95(kb, n)
        pval = mcnemar_exact(b_only, a_only)
        print(
            f"{task:10s} (n={n:4d}): {tag_a}={pa_pct:5.2f}% [{alo:5.2f}-{ahi:5.2f}] | "
            f"{tag_b}={pb_pct:5.2f}% [{blo:5.2f}-{bhi:5.2f}] | "
            f"delta={pb_pct - pa_pct:+5.2f}pp | McNemar p={pval:.4f} (b={b_only}, c={a_only})"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible vLLM base URL")
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""), help="Bearer API key (default: VLLM_API_KEY)")
    ap.add_argument("--model", default="qwen3.8-27b", help="Served model name")
    ap.add_argument("--data-dir", default="eval-data", help="Directory with prepared JSON benchmark files")
    ap.add_argument("--out-dir", default="eval-results", help="Directory for per-item JSONL logs and summaries")
    ap.add_argument("--ifbench-dir", default="IFBench", help="Checkout directory of allenai/IFBench")
    ap.add_argument("--tasks", nargs="+", choices=list(TASK_CFG), default=["gsm8k", "humaneval", "mmlu_pro", "ifbench"])
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only the first N items per task (0 = all)")
    ap.add_argument("--tag", default="eval", help="Output filename tag (e.g. stock_r8, opt_r8)")
    ap.add_argument("--fresh", action="store_true", help="Ignore previous partial JSONL outputs")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"), help="Compare two saved tags with paired McNemar tests and exit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.compare:
        compare_tags(out_dir, args.compare[0], args.compare[1], args.tasks)
        return 0

    out = {}
    for task in args.tasks:
        out[task] = run_task(task, args)
    summary_path = out_dir / f"summary_{args.tag}.json"
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
