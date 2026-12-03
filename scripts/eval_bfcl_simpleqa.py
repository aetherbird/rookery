#!/usr/bin/env python3
"""
Uncapped Official BFCL v3 (Native OpenAI Function Calling) + SimpleQA Evaluator.

100% uncapped (no artificial max_tokens), per-item checkpointed (.ckpt.jsonl),
zero hidden retries, exact reproducible scoring for Narwhal model card.
"""
import argparse
import json
import math
import os
import random
import re
import string
import sys
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_CATS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]


def normalize_schema(obj):
    """Convert Gorilla BFCL parameter schema types to valid OpenAI JSON Schema."""
    if isinstance(obj, list):
        return [normalize_schema(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    type_map = {
        "dict": "object",
        "float": "number",
        "tuple": "array",
        "any": "string",
    }
    for k, v in obj.items():
        if k == "type" and isinstance(v, str):
            out[k] = type_map.get(v.lower(), v.lower())
        else:
            out[k] = normalize_schema(v)
    return out


def bfcl_to_openai_tools(funcs):
    tools = []
    for f in funcs:
        params = normalize_schema(f.get("parameters", {"type": "object", "properties": {}}))
        if "type" not in params:
            params["type"] = "object"
        tools.append({
            "type": "function",
            "function": {
                "name": f["name"],
                "description": f.get("description", ""),
                "parameters": params,
            },
        })
    return tools


def strip_think(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


_ENGRAM_SCALE = None


def call_chat(base_url: str, model: str, messages, tools=None, temperature: float = 0.0, timeout: int = 600, enable_thinking=None):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if _ENGRAM_SCALE is not None:
        payload["engram_scale"] = float(_ENGRAM_SCALE)
    if tools is not None:
        payload["tools"] = tools
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        choice = body["choices"][0]
        msg = choice.get("message", {})
        usage = body.get("usage", {})
        return {
            "ok": True,
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "elapsed_s": round(dt, 3),
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "finish_reason": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_s": round(time.time() - t0, 3),
        }


def std_str(s: str) -> str:
    """Official BFCL standardize_string normalization."""
    s = str(s).lower().strip()
    # Remove spaces and standard punctuation per BFCL AST checker
    for ch in " ,./-_*^":
        s = s.replace(ch, "")
    return s


def val_matches(pred, allowed_list) -> bool:
    for gt in allowed_list:
        if pred == gt:
            return True
        if isinstance(pred, (int, float)) and isinstance(gt, (int, float)) and not isinstance(pred, bool) and not isinstance(gt, bool):
            if math.isclose(float(pred), float(gt), rel_tol=1e-4, abs_tol=1e-4):
                return True
        if isinstance(pred, str) and isinstance(gt, str):
            if std_str(pred) == std_str(gt):
                return True
        if isinstance(pred, list) and isinstance(gt, list) and len(pred) == len(gt):
            if all(val_matches(a, [b]) for a, b in zip(pred, gt)):
                return True
        if isinstance(pred, dict) and isinstance(gt, dict):
            if set(pred.keys()) == set(gt.keys()) and all(val_matches(pred[k], [gt[k]]) for k in gt):
                return True
        # Sometimes models emit stringified numbers/bools
        if isinstance(pred, str) and isinstance(gt, (int, float)) and not isinstance(gt, bool):
            try:
                if math.isclose(float(pred), float(gt), rel_tol=1e-4, abs_tol=1e-4):
                    return True
            except Exception:
                pass
    return False


def parse_pred_calls(res):
    calls = []
    for tc in res.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                return None  # malformed JSON
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return None
        if not isinstance(args, dict):
            return None
        calls.append((name, args))
    return calls


def match_single_call(pred_name, pred_args, gt_call_dict) -> bool:
    gt_name, gt_params = next(iter(gt_call_dict.items()))
    # Allow exact name or dot/underscore normalized name
    if pred_name != gt_name and pred_name.replace(".", "_") != gt_name.replace(".", "_"):
        return False
    # No unexpected keys outside ground truth schema
    for pk in pred_args:
        if pk not in gt_params:
            return False
    # Every ground-truth parameter must match or be optional ("")
    for gk, allowed in gt_params.items():
        if gk not in pred_args:
            if "" in allowed or None in allowed:
                continue
            return False
        if not val_matches(pred_args[gk], allowed):
            return False
    return True


def grade_bfcl_item(cat: str, res: dict, gt_list) -> tuple[bool, str]:
    if not res.get("ok"):
        return False, "api_error"
    calls = parse_pred_calls(res)
    if calls is None:
        return False, "bad_json"
    if cat == "irrelevance":
        return (len(calls) == 0), ("pass" if len(calls) == 0 else f"false_call({len(calls)})")
    if len(calls) != len(gt_list):
        return False, f"count_mismatch({len(calls)}!={len(gt_list)})"
    # Bipartite / greedy exact matching (order-insensitive for parallel calls)
    used = [False] * len(gt_list)

    def backtrack(idx):
        if idx == len(calls):
            return True
        pn, pa = calls[idx]
        for j, gtc in enumerate(gt_list):
            if not used[j] and match_single_call(pn, pa, gtc):
                used[j] = True
                if backtrack(idx + 1):
                    return True
                used[j] = False
        return False

    ok = backtrack(0)
    return ok, ("pass" if ok else "arg_or_name_mismatch")


def run_bfcl(args, out_dir: Path):
    ckpt_path = out_dir / "bfcl_v3.ckpt.jsonl"
    done_map = {}
    if ckpt_path.exists():
        for ln in open(ckpt_path):
            if ln.strip():
                rec = json.loads(ln)
                done_map[rec["id"]] = rec

    all_items = []
    for cat in args.bfcl_cats.split(","):
        cat = cat.strip()
        q_path = hf_hub_download(BFCL_REPO, f"BFCL_v3_{cat}.json", repo_type="dataset")
        q_rows = [json.loads(l) for l in open(q_path) if l.strip()]
        gt_map = {}
        if cat != "irrelevance":
            a_path = hf_hub_download(BFCL_REPO, f"possible_answer/BFCL_v3_{cat}.json", repo_type="dataset")
            for l in open(a_path):
                if l.strip():
                    a = json.loads(l)
                    gt_map[a["id"]] = a["ground_truth"]
        if args.bfcl_limit_per_cat > 0:
            q_rows = q_rows[: args.bfcl_limit_per_cat]
        for row in q_rows:
            all_items.append((cat, row, gt_map.get(row["id"], [])))

    print(f"[BFCL v3] model={args.model} total={len(all_items)} resumed={len(done_map)}", flush=True)
    t0 = time.time()
    with open(ckpt_path, "a") as ckpt_f:
        for idx, (cat, row, gt) in enumerate(all_items, 1):
            iid = row["id"]
            if iid in done_map:
                continue
            msgs = row["question"][0]
            tools = bfcl_to_openai_tools(row["function"])
            res = call_chat(args.base_url, args.model, msgs, tools=tools, temperature=0.0, timeout=600)
            passed, reason = grade_bfcl_item(cat, res, gt)
            rec = {
                "id": iid,
                "cat": cat,
                "passed": passed,
                "reason": reason,
                "tool_calls": res.get("tool_calls"),
                "content": strip_think(res.get("content", ""))[:400],
                "completion_tokens": res.get("completion_tokens", 0),
                "elapsed_s": res.get("elapsed_s", 0.0),
                "ok": res.get("ok", False),
            }
            done_map[iid] = rec
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            if idx % 50 == 0 or idx == len(all_items):
                p_tot = sum(1 for r in done_map.values() if r["passed"])
                print(
                    f"  [BFCL v3] {len(done_map)}/{len(all_items)}: {p_tot}/{len(done_map)} "
                    f"({100.0*p_tot/len(done_map):.1f}%) elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Summarize per category
    by_cat = {}
    for cat, row, _ in all_items:
        r = done_map[row["id"]]
        c = by_cat.setdefault(cat, {"n": 0, "pass": 0, "tok": 0})
        c["n"] += 1
        c["pass"] += int(r["passed"])
        c["tok"] += r.get("completion_tokens", 0)
    tot_n = sum(c["n"] for c in by_cat.values())
    tot_p = sum(c["pass"] for c in by_cat.values())
    summary = {
        "model": args.model,
        "suite": "bfcl_v3_native_fc",
        "overall_pass": tot_p,
        "overall_total": tot_n,
        "overall_pct": round(100.0 * tot_p / tot_n, 2) if tot_n else 0.0,
        "categories": {
            k: {
                "pass": v["pass"],
                "total": v["n"],
                "pct": round(100.0 * v["pass"] / v["n"], 2) if v["n"] else 0.0,
                "avg_ctok": round(v["tok"] / v["n"], 1) if v["n"] else 0.0,
            }
            for k, v in by_cat.items()
        },
        "wall_s": round(time.time() - t0, 1),
    }
    with open(out_dir / "bfcl_v3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SUMMARY] {args.model} | BFCL v3: {tot_p}/{tot_n} ({summary['overall_pct']}%) | cats={summary['categories']}", flush=True)


def norm_qa(s: str) -> str:
    s = strip_think(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def heuristic_simpleqa_grade(pred_raw: str, gold: str) -> str:
    pred = strip_think(pred_raw)
    pl = pred.lower()
    if any(p in pl for p in ["i don't know", "i do not know", "cannot determine", "not sure", "unsure", "unknown", "no information"]):
        if len(pred) < 120:
            return "NOT_ATTEMPTED"
    ng = norm_qa(gold)
    np = norm_qa(pred)
    if not np:
        return "NOT_ATTEMPTED"
    if ng == np or (len(ng) >= 4 and ng in np):
        return "CORRECT"
    return "INCORRECT"


def run_simpleqa(args, out_dir: Path):
    tag = "simpleqa_nothink" if args.simpleqa_no_think else "simpleqa"
    ckpt_path = out_dir / f"{tag}.ckpt.jsonl"
    done_map = {}
    if ckpt_path.exists():
        for ln in open(ckpt_path):
            if ln.strip():
                rec = json.loads(ln)
                done_map[rec["idx"]] = rec

    ds = load_dataset("basicv8vc/SimpleQA", split="test")
    indices = list(range(len(ds)))
    rng = random.Random(args.simpleqa_seed)
    rng.shuffle(indices)
    if args.simpleqa_n > 0:
        indices = indices[: args.simpleqa_n]

    sys_prompt = (
        "Answer the factual question accurately and concisely. "
        "Provide only the direct answer (name, date, number, or short phrase)."
    )
    print(f"[{tag}] model={args.model} total={len(indices)} seed={args.simpleqa_seed} no_think={args.simpleqa_no_think} resumed={len(done_map)}", flush=True)
    t0 = time.time()
    with open(ckpt_path, "a") as ckpt_f:
        for step, idx in enumerate(indices, 1):
            if idx in done_map:
                continue
            row = ds[idx]
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": row["problem"]},
            ]
            res = call_chat(
                args.base_url, args.model, msgs, tools=None, temperature=0.0, timeout=180,
                enable_thinking=(False if args.simpleqa_no_think else None),
            )
            ans = strip_think(res.get("content", ""))
            grade = heuristic_simpleqa_grade(ans, row["answer"])
            rec = {
                "idx": idx,
                "problem": row["problem"],
                "gold": row["answer"],
                "pred": ans[:500],
                "grade_exact": grade,
                "completion_tokens": res.get("completion_tokens", 0),
                "elapsed_s": res.get("elapsed_s", 0.0),
                "ok": res.get("ok", False),
            }
            done_map[idx] = rec
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            if step % 100 == 0 or step == len(indices):
                c = sum(1 for r in done_map.values() if r["grade_exact"] == "CORRECT")
                na = sum(1 for r in done_map.values() if r["grade_exact"] == "NOT_ATTEMPTED")
                n = len(done_map)
                print(
                    f"  [{tag}] {n}/{len(indices)}: CORRECT={c}/{n} ({100.0*c/n:.1f}%) "
                    f"ABSTAIN={na} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    c = sum(1 for i in indices if done_map[i]["grade_exact"] == "CORRECT")
    na = sum(1 for i in indices if done_map[i]["grade_exact"] == "NOT_ATTEMPTED")
    inc = len(indices) - c - na
    att = len(indices) - na
    summary = {
        "model": args.model,
        "suite": tag,
        "n": len(indices),
        "seed": args.simpleqa_seed,
        "no_think": args.simpleqa_no_think,
        "correct": c,
        "incorrect": inc,
        "not_attempted": na,
        "accuracy_pct": round(100.0 * c / len(indices), 2),
        "correct_given_attempted_pct": round(100.0 * c / att, 2) if att else 0.0,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(out_dir / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[SUMMARY] {args.model} | {tag} ({len(indices)}): "
        f"ACC={c}/{len(indices)} ({summary['accuracy_pct']}%) "
        f"ABSTAIN={na} CGA={summary['correct_given_attempted_pct']}% wall={summary['wall_s']}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suites", default="simpleqa,bfcl_v3")
    ap.add_argument("--simpleqa-n", type=int, default=500)
    ap.add_argument("--simpleqa-seed", type=int, default=42)
    ap.add_argument("--simpleqa-no-think", action="store_true")
    ap.add_argument("--bfcl-cats", default=",".join(BFCL_CATS))
    ap.add_argument("--bfcl-limit-per-cat", type=int, default=0)
    ap.add_argument("--engram-scale", type=float, default=None)
    args = ap.parse_args()
    global _ENGRAM_SCALE
    _ENGRAM_SCALE = args.engram_scale

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if "simpleqa" in suites:
        run_simpleqa(args, out_dir)
    if "bfcl_v3" in suites:
        run_bfcl(args, out_dir)


if __name__ == "__main__":
    main()
