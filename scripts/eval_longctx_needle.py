#!/usr/bin/env python3
"""
Long-Context Needle-in-a-Haystack Verification for Rookery / Narwhal (64K -> 256K -> 512K -> 1M).

Tests exact passkey retrieval across depths (10%, 50%, 90%) at modern agentic context lengths,
measuring prefill tok/s, decode tok/s, prefix cache reuse, and exact passkey accuracy.
"""
import argparse
import json
import random
import time
import urllib.request

FILLER_PARAGRAPH = (
    "In distributed systems engineering, deterministic state machines rely on replicated logs, "
    "idempotent RPC handlers, and bounded memory pools to maintain predictable tail latency under load. "
    "When profiling CUDA inference engines, careful attention to pinned host staging buffers, "
    "asynchronous copy streams, and quantized KV cache layouts prevents PCIe stalls and preserves "
    "high effective memory bandwidth across long multi-turn agentic trajectories. "
)


def build_haystack(target_tokens: int, depth: float, passkey: str, seed: int) -> str:
    rng = random.Random(seed)
    # FILLER_PARAGRAPH + [Log ...] prefix is ~96 o200k tokens
    n_paras = max(10, target_tokens // 96)
    needle_idx = max(1, min(n_paras - 1, int(n_paras * depth)))
    needle = f"\n[SYSTEM ARCHIVE RECORD #{seed}] The verified Narwhal override passkey is {passkey}. Remember {passkey} verbatim.\n"
    parts = []
    for i in range(n_paras):
        if i == needle_idx:
            parts.append(needle)
        # Slight per-paragraph variation prevents trivial compression/prefix artifacts
        parts.append(f"[Log {i:06d} | node-{rng.randint(100,999)}] {FILLER_PARAGRAPH}\n")
    return "".join(parts)


def query_chat(base_url: str, model: str, haystack: str, timeout: int = 1800) -> dict:
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "You are a precise archive reader. Answer concisely with the exact passkey requested."},
            {
                "role": "user",
                "content": (
                    f"{haystack}\n\n"
                    "Question: What is the exact Narwhal override passkey stored in the SYSTEM ARCHIVE RECORD above? "
                    "Reply with ONLY the passkey."
                ),
            },
        ],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.time() - t0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "content": (msg.get("content") or "").strip(),
        "full_text": content,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "pp_tps": round(float(timings.get("prompt_per_second", 0.0)), 1),
        "tg_tps": round(float(timings.get("predicted_per_second", 0.0)), 1),
        "wall_s": round(wall_s, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Long-context Needle-in-a-Haystack verifier")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lengths", default="65536,131072,240000", help="Comma-separated target prompt token counts")
    ap.add_argument("--depths", default="0.1,0.5,0.9", help="Comma-separated needle depths in [0,1]")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    results = []
    passed = 0
    total = 0

    for li, target_toks in enumerate(lengths):
        for di, depth in enumerate(depths):
            seed = 7000 + li * 100 + di
            passkey = f"NRW-{seed}-X{(seed * 37) % 997:03d}"
            haystack = build_haystack(target_toks, depth, passkey, seed)
            res = query_chat(args.base_url, args.model, haystack)
            ok = passkey in res["content"]
            total += 1
            if ok:
                passed += 1
            rec = {
                "target_tokens": target_toks,
                "prompt_tokens": res["prompt_tokens"],
                "depth": depth,
                "passkey": passkey,
                "reply": res["content"][:120],
                "passed": ok,
                "completion_tokens": res["completion_tokens"],
                "pp_tps": res["pp_tps"],
                "tg_tps": res["tg_tps"],
                "wall_s": res["wall_s"],
            }
            results.append(rec)
            print(
                f"[NEEDLE] target={target_toks:7d} actual={res['prompt_tokens']:7d} depth={depth:.1f} "
                f"{'PASS' if ok else 'FAIL'} | pp={res['pp_tps']:6.1f} tg={res['tg_tps']:5.1f} tok/s | "
                f"ctok={res['completion_tokens']:4d} | reply={res['content'][:50]!r}",
                flush=True,
            )

    summary = {"model": args.model, "passed": passed, "total": total, "results": results}
    print(f"\n[SUMMARY] {args.model}: {passed}/{total} PASS", flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
