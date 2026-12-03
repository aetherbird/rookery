#!/usr/bin/env python3
"""
Narwhal & Rookery Model-Card Open-Source Benchmark Runner (100% Uncapped).

Evaluates any OpenAI-compatible server endpoint (greedy temp=0.0, ZERO max_tokens cap)
across standard, widely-recognized open-source suites:
  - humaneval_plus : All 164 EvalPlus HumanEval+ problems (official evalplus grader -> base & plus pass@1)
  - mbpp_plus      : All 378 EvalPlus MBPP+ problems (official evalplus grader -> base & plus pass@1)
  - gpqa_diamond   : All 198 GPQA Diamond PhD science multiple-choice questions
  - math500        : All 500 HuggingFaceH4/MATH-500 problems (LaTeX + SymPy equivalence grader)
  - mmlu_pro       : Stratified 300-question 10-choice MMLU-Pro slice (optional --mmlu-json)

Features:
  - Zero artificial max_tokens cap (natural EOS stop up to server -c context window)
  - Crash-safe per-item JSONL checkpointing & automatic resume
  - Full conciseness/efficiency telemetry (avg/med/p95/max completion tokens, wall time, tok/s)
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def chat_complete(
    base_url: str,
    model: str,
    messages: list,
    max_tokens: int = 0,
    timeout: int = 900,
    disable_thinking: bool = False,
) -> tuple[str, str, int, float]:
    """Call /v1/chat/completions with greedy decoding (temp=0). Returns (content, reasoning, ctok, lat_s)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }
    if max_tokens and max_tokens > 0:
        payload["max_tokens"] = max_tokens
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    lat = time.time() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    ctok = int(usage.get("completion_tokens") or 0)
    return content, reasoning, ctok, lat


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.S)
    text = re.sub(r"<\|content_thinking\|>.*?<\|/content_thinking\|>", "", text, flags=re.S)
    return text.strip()


def extract_python_code(text: str, entry_point: str, prompt: str = "") -> str:
    """Extract clean Python solution code block."""
    text = strip_thinking(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    code = blocks[-1] if blocks else text
    if entry_point and prompt:
        if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.M):
            if f"def {entry_point}" in prompt:
                pre = prompt.split(f"def {entry_point}")[0]
                return (pre + "\n" + code).strip() + "\n"
            return code.strip() + "\n"
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            code = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
        return (prompt + "\n" + code).strip() + "\n"
    return code.strip() + "\n"


def load_ckpt(ckpt_path: Path) -> dict:
    done = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not rec.get("error"):
                    done[rec["id"]] = rec
    return done


def append_ckpt(ckpt_path: Path, rec: dict):
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def token_stats(records: list[dict], wall_s: float) -> dict:
    ctoks = [int(r.get("ctok", 0)) for r in records if not r.get("error")]
    lats = [float(r.get("lat_s", 0.0)) for r in records if not r.get("error")]
    if not ctoks:
        return {"n": len(records), "n_err": len(records), "wall_s": round(wall_s, 1)}
    s_ctoks = sorted(ctoks)
    p95 = s_ctoks[min(len(s_ctoks) - 1, int(0.95 * len(s_ctoks)))]
    tot_c = sum(ctoks)
    tot_lat = sum(lats)
    return {
        "n": len(records),
        "n_err": sum(1 for r in records if r.get("error")),
        "total_ctok": tot_c,
        "avg_ctok": round(tot_c / len(ctoks), 1),
        "med_ctok": int(statistics.median(ctoks)),
        "p95_ctok": int(p95),
        "max_ctok": int(max(ctoks)),
        "wall_s": round(wall_s, 1),
        "eff_tok_s": round(tot_c / max(0.01, tot_lat), 1),
    }


def eval_evalplus_suite(
    suite: str,
    base_url: str,
    model: str,
    out_dir: Path,
    limit: int,
    max_tokens: int,
    no_think: bool,
) -> dict:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    assert suite in ("humaneval_plus", "mbpp_plus")
    ds_name = "humaneval" if suite == "humaneval_plus" else "mbpp"
    problems = get_human_eval_plus() if suite == "humaneval_plus" else get_mbpp_plus()
    task_ids = list(problems.keys())
    if limit > 0:
        task_ids = task_ids[:limit]

    ckpt_path = out_dir / f"{suite}.ckpt.jsonl"
    done = load_ckpt(ckpt_path)
    t0 = time.time()

    sys_msg = (
        "You are an expert Python programmer. Solve the programming problem accurately. "
        "Output ONLY a single ```python``` code block containing the complete function implementation "
        "(including any required imports and the exact function signature). No explanation."
    )
    if no_think:
        sys_msg += " /no_think"

    records = []
    for i, tid in enumerate(task_ids):
        if tid in done:
            records.append(done[tid])
            continue
        prob = problems[tid]
        prompt = prob["prompt"]
        ep = prob["entry_point"]
        if suite == "humaneval_plus":
            user_msg = f"Complete the following Python function:\n\n```python\n{prompt}```"
        else:
            user_msg = (
                f"Write a Python function named `{ep}` to solve the following task:\n\n"
                f"{prompt}\n\nProvide the complete solution in a single ```python``` code block."
            )
        try:
            content, reasoning, ctok, lat = chat_complete(
                base_url,
                model,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=max_tokens,
                disable_thinking=no_think,
            )
            raw = content if content.strip() else reasoning
            sol = extract_python_code(raw, ep, prompt if suite == "humaneval_plus" else "")
            rec = {"id": tid, "solution": sol, "ctok": ctok, "lat_s": round(lat, 2), "error": ""}
        except Exception as e:
            rec = {"id": tid, "solution": "", "ctok": 0, "lat_s": 0.0, "error": str(e)[:140]}
        append_ckpt(ckpt_path, rec)
        records.append(rec)
        if (i + 1) % 25 == 0 or (i + 1) == len(task_ids):
            print(
                f"  [{suite}] gen {i+1}/{len(task_ids)} elapsed={time.time()-t0:.1f}s "
                f"last_ctok={rec['ctok']}",
                flush=True,
            )

    samples_path = out_dir / f"{suite}_samples.jsonl"
    with open(samples_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"task_id": r["id"], "solution": r["solution"]}) + "\n")

    # Grade with official evalplus CLI
    eval_cmd = [
        sys.executable,
        "-m",
        "evalplus.evaluate",
        "--dataset",
        ds_name,
        "--samples",
        str(samples_path),
    ]
    res = subprocess.run(eval_cmd, capture_output=True, text=True)
    eval_out = (res.stdout or "") + "\n" + (res.stderr or "")
    eval_json_path = out_dir / f"{suite}_samples_eval_results.json"

    base_pass, plus_pass, total = 0, 0, len(records)
    if eval_json_path.exists():
        ev = json.load(open(eval_json_path, "r", encoding="utf-8")).get("eval", {})
        for tid in task_ids:
            arr = ev.get(tid, [])
            if arr:
                if arr[0].get("base_status") == "pass":
                    base_pass += 1
                if arr[0].get("base_status") == "pass" and arr[0].get("plus_status") == "pass":
                    plus_pass += 1

    wall_s = time.time() - t0
    stats = token_stats(records, wall_s)
    return {
        "suite": suite,
        "base_passed": base_pass,
        "plus_passed": plus_pass,
        "total": total,
        "base_acc": round(100.0 * base_pass / max(1, total), 2),
        "plus_acc": round(100.0 * plus_pass / max(1, total), 2),
        "evalplus_rc": res.returncode,
        "evalplus_log_tail": eval_out.strip().splitlines()[-8:],
        **stats,
    }


def extract_choice_letter(text: str, valid: str = "ABCD") -> str:
    text = strip_thinking(text)
    for pat in [
        rf"(?:final\s+answer|answer)\s*[:\-is]+\s*\(?([{valid}])\)?\b",
        rf"\\boxed\{{([{valid}])\}}",
        rf"\*\*([{valid}])\*\*",
        rf"^\s*\(?([{valid}])\)?(?:[\.\)\:]|\s|$)",
    ]:
        ms = re.findall(pat, text, flags=re.I | re.M)
        if ms:
            return ms[-1].upper()
    ms = re.findall(rf"\b([{valid}])\b", text)
    return ms[-1].upper() if ms else "?"


def eval_gpqa_diamond(
    base_url: str,
    model: str,
    out_dir: Path,
    limit: int,
    max_tokens: int,
    no_think: bool,
) -> dict:
    from datasets import load_dataset

    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    items = list(ds)
    if limit > 0:
        items = items[:limit]

    ckpt_path = out_dir / "gpqa_diamond.ckpt.jsonl"
    done = load_ckpt(ckpt_path)
    t0 = time.time()

    sys_msg = (
        "You are a PhD-level scientist. Solve the multiple-choice question carefully and end your "
        "response with `Answer: X` where X is A, B, C, or D."
    )
    if no_think:
        sys_msg += " /no_think"

    records = []
    passed = 0
    for i, item in enumerate(items):
        qid = f"gpqa_{i:03d}"
        gold = str(item["answer"]).strip().upper()
        if qid in done:
            rec = done[qid]
            if rec.get("passed"):
                passed += 1
            records.append(rec)
            continue
        user_msg = f"{item['question']}\n\nRespond with `Answer: <LETTER>`."
        try:
            content, reasoning, ctok, lat = chat_complete(
                base_url,
                model,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=max_tokens,
                disable_thinking=no_think,
            )
            pred = extract_choice_letter(content if content.strip() else reasoning, "ABCD")
            ok = pred == gold
            rec = {"id": qid, "gold": gold, "pred": pred, "passed": ok, "ctok": ctok, "lat_s": round(lat, 2), "error": ""}
        except Exception as e:
            rec = {"id": qid, "gold": gold, "pred": "ERR", "passed": False, "ctok": 0, "lat_s": 0.0, "error": str(e)[:140]}
        if rec["passed"]:
            passed += 1
        append_ckpt(ckpt_path, rec)
        records.append(rec)
        if (i + 1) % 25 == 0 or (i + 1) == len(items):
            print(
                f"  [gpqa_diamond] {i+1}/{len(items)}: {passed}/{i+1} ({100.0*passed/(i+1):.1f}%) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    wall_s = time.time() - t0
    return {
        "suite": "gpqa_diamond",
        "passed": passed,
        "total": len(items),
        "acc": round(100.0 * passed / max(1, len(items)), 2),
        **token_stats(records, wall_s),
    }


def extract_boxed(text: str) -> str:
    text = strip_thinking(text)
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    return text[start:j].strip()
                depth -= 1
    m = re.findall(r"(?:final\s+answer|answer)\s*[:\-is]+\s*\$?([^\n$]+)", text, flags=re.I)
    return m[-1].strip().rstrip(".") if m else ""


def norm_latex(s: str) -> str:
    s = s.strip().strip("$").strip()
    for rep in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\displaystyle", "\\text{", "\\mathrm{"):
        if rep.endswith("{"):
            s = re.sub(re.escape(rep) + r"([^}]*)\}", r"\1", s)
        else:
            s = s.replace(rep, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def math_equal(pred: str, gold: str) -> bool:
    if not pred:
        return False
    np_, ng_ = norm_latex(pred), norm_latex(gold)
    if np_ == ng_:
        return True
    try:
        from sympy import simplify
        from sympy.parsing.latex import parse_latex
        from sympy.parsing.sympy_parser import parse_expr

        def to_expr(x: str):
            try:
                return parse_latex(x)
            except Exception:
                return parse_expr(x.replace("^", "**"))

        ep, eg = to_expr(pred), to_expr(gold)
        if ep == eg:
            return True
        if simplify(ep - eg) == 0:
            return True
        if abs(complex(ep.evalf()) - complex(eg.evalf())) < 1e-6:
            return True
    except Exception:
        pass
    try:
        return abs(float(np_) - float(ng_)) < 1e-6
    except Exception:
        return False


def eval_math500(
    base_url: str,
    model: str,
    out_dir: Path,
    limit: int,
    max_tokens: int,
    no_think: bool,
) -> dict:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = list(ds)
    if limit > 0:
        items = items[:limit]

    ckpt_path = out_dir / "math500.ckpt.jsonl"
    done = load_ckpt(ckpt_path)
    t0 = time.time()

    sys_msg = (
        "Solve the mathematics problem step by step. Put your final simplified answer inside "
        "`\\boxed{...}`."
    )
    if no_think:
        sys_msg += " /no_think"

    records = []
    passed = 0
    for i, item in enumerate(items):
        qid = str(item.get("unique_id", f"math_{i:03d}"))
        gold = str(item["answer"]).strip()
        if qid in done:
            rec = done[qid]
            if rec.get("passed"):
                passed += 1
            records.append(rec)
            continue
        try:
            content, reasoning, ctok, lat = chat_complete(
                base_url,
                model,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": item["problem"]}],
                max_tokens=max_tokens,
                disable_thinking=no_think,
            )
            pred = extract_boxed(content if content.strip() else reasoning)
            ok = math_equal(pred, gold)
            rec = {"id": qid, "gold": gold, "pred": pred, "passed": ok, "ctok": ctok, "lat_s": round(lat, 2), "error": ""}
        except Exception as e:
            rec = {"id": qid, "gold": gold, "pred": "ERR", "passed": False, "ctok": 0, "lat_s": 0.0, "error": str(e)[:140]}
        if rec["passed"]:
            passed += 1
        append_ckpt(ckpt_path, rec)
        records.append(rec)
        if (i + 1) % 50 == 0 or (i + 1) == len(items):
            print(
                f"  [math500] {i+1}/{len(items)}: {passed}/{i+1} ({100.0*passed/(i+1):.1f}%) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    wall_s = time.time() - t0
    return {
        "suite": "math500",
        "passed": passed,
        "total": len(items),
        "acc": round(100.0 * passed / max(1, len(items)), 2),
        **token_stats(records, wall_s),
    }


def eval_mmlu_pro(
    base_url: str,
    model: str,
    mmlu_json: str,
    out_dir: Path,
    limit: int,
    max_tokens: int,
    no_think: bool,
) -> dict:
    items = json.load(open(mmlu_json, "r", encoding="utf-8"))
    if limit > 0:
        items = items[:limit]

    ckpt_path = out_dir / "mmlu_pro.ckpt.jsonl"
    done = load_ckpt(ckpt_path)
    t0 = time.time()

    sys_msg = (
        "Answer the multiple-choice question carefully. End your response with `Answer: X` "
        "where X is the single capital letter of the correct option."
    )
    if no_think:
        sys_msg += " /no_think"

    records = []
    passed = 0
    for i, item in enumerate(items):
        qid = str(item.get("question_id", i))
        gold = item["answer"].strip().upper()
        if qid in done:
            rec = done[qid]
            if rec.get("passed"):
                passed += 1
            records.append(rec)
            continue
        opts = item["options"]
        opt_lines = "\n".join(f"{chr(65+j)}. {o}" for j, o in enumerate(opts))
        user_msg = f"Question ({item.get('category','general')}):\n{item['question']}\n\nOptions:\n{opt_lines}\n\nRespond with `Answer: <LETTER>`."
        try:
            content, reasoning, ctok, lat = chat_complete(
                base_url,
                model,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=max_tokens,
                disable_thinking=no_think,
            )
            pred = extract_choice_letter(content if content.strip() else reasoning, "ABCDEFGHIJ"[: len(opts)])
            ok = pred == gold
            rec = {"id": qid, "gold": gold, "pred": pred, "passed": ok, "ctok": ctok, "lat_s": round(lat, 2), "error": ""}
        except Exception as e:
            rec = {"id": qid, "gold": gold, "pred": "ERR", "passed": False, "ctok": 0, "lat_s": 0.0, "error": str(e)[:140]}
        if rec["passed"]:
            passed += 1
        append_ckpt(ckpt_path, rec)
        records.append(rec)
        if (i + 1) % 50 == 0 or (i + 1) == len(items):
            print(
                f"  [mmlu_pro] {i+1}/{len(items)}: {passed}/{i+1} ({100.0*passed/(i+1):.1f}%) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    wall_s = time.time() - t0
    return {
        "suite": "mmlu_pro",
        "passed": passed,
        "total": len(items),
        "acc": round(100.0 * passed / max(1, len(items)), 2),
        **token_stats(records, wall_s),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--suites", default="humaneval_plus,mbpp_plus,gpqa_diamond,math500")
    ap.add_argument("--mmlu-json", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="Optional per-suite item cap for smoke tests (0=full)")
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = omit max_tokens (100%% uncapped up to server -c)")
    ap.add_argument("--no-think", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    summary = {"model": args.model, "base_url": args.base_url, "max_tokens": args.max_tokens, "suites": {}}

    for s in suites:
        if s in ("humaneval_plus", "mbpp_plus"):
            res = eval_evalplus_suite(s, args.base_url, args.model, out_dir, args.limit, args.max_tokens, args.no_think)
            print(
                f"[CARD SUMMARY] {args.model} | {s}: base={res['base_passed']}/{res['total']} ({res['base_acc']}%) "
                f"plus={res['plus_passed']}/{res['total']} ({res['plus_acc']}%) "
                f"avgC={res.get('avg_ctok')} medC={res.get('med_ctok')} wall={res.get('wall_s')}s",
                flush=True,
            )
        elif s == "gpqa_diamond":
            res = eval_gpqa_diamond(args.base_url, args.model, out_dir, args.limit, args.max_tokens, args.no_think)
            print(
                f"[CARD SUMMARY] {args.model} | gpqa_diamond: {res['passed']}/{res['total']} ({res['acc']}%) "
                f"avgC={res.get('avg_ctok')} medC={res.get('med_ctok')} wall={res.get('wall_s')}s",
                flush=True,
            )
        elif s == "math500":
            res = eval_math500(args.base_url, args.model, out_dir, args.limit, args.max_tokens, args.no_think)
            print(
                f"[CARD SUMMARY] {args.model} | math500: {res['passed']}/{res['total']} ({res['acc']}%) "
                f"avgC={res.get('avg_ctok')} medC={res.get('med_ctok')} wall={res.get('wall_s')}s",
                flush=True,
            )
        elif s == "mmlu_pro":
            assert args.mmlu_json, "--mmlu-json required for mmlu_pro"
            res = eval_mmlu_pro(args.base_url, args.model, args.mmlu_json, out_dir, args.limit, args.max_tokens, args.no_think)
            print(
                f"[CARD SUMMARY] {args.model} | mmlu_pro: {res['passed']}/{res['total']} ({res['acc']}%) "
                f"avgC={res.get('avg_ctok')} medC={res.get('med_ctok')} wall={res.get('wall_s')}s",
                flush=True,
            )
        else:
            raise ValueError(f"Unknown suite: {s}")
        summary["suites"][s] = res
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
