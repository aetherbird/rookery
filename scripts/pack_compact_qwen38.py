#!/usr/bin/env python3
"""
Build a compact, Frequency Winner-Take-All (WTA) IQ4_NL Qwen3.8-Flash-Next (`qwen4exp`)
Engram table in native Qwen3.8 tokenizer space (ALL 16 heads: 2/3-grams, 2560-D, 100%
compatible with Qwen3.8's native `blk.1.ple_value.weight` [2560x2560] and
`blk.1.ple_key.weight` [10240x2560]).

Default target (~3.82 GiB, ~50% of DeepSeek WTA-8B):
  - 8 x 2.40M (2-gram) + 8 x 3.30M (3-gram) = ~45.6M rows x 90 B/row (IQ4_NL, 5 blocks of 32)
  - Gives 2.85M rows/head (more rows/head than DeepSeek WTA-8B's 2.38M!) by quantizing
    winning Q8_0 rows (170 B/row) -> IQ4_NL (90 B/row) with 1-step LS scale refinement.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_compact_ds4 import iter_clean_docs, next_prime
from pack_engram_table import (
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_UINT64,
    read_gguf_header,
    write_gguf_header,
)

GGML_TYPE_Q8_0 = 8
GGML_TYPE_IQ4_NL = 20
Q8_0_BLOCK_BYTES = 34
IQ4_NL_BLOCK_BYTES = 18

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
# Midpoints between adjacent IQ4_NL levels for fast vectorized searchsorted quantization
IQ4NL_MIDPOINTS = 0.5 * (KVALUES_IQ4NL[:-1] + KVALUES_IQ4NL[1:])


def build_qwen35_tokenizer_from_gguf(src_kvs: dict):
    """Build a fast Rust `tokenizers.Tokenizer` directly from GGUF tokens + merges."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    tokens = src_kvs["tokenizer.ggml.tokens"][1][1]
    merges_raw = src_kvs["tokenizer.ggml.merges"][1][1]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    merges = []
    for m in merges_raw:
        sp = m.split(" ")
        if len(sp) == 2:
            merges.append((sp[0], sp[1]))

    bpe = models.BPE(vocab=vocab, merges=merges, ignore_merges=False)
    tok = Tokenizer(bpe)
    # Exact Qwen2 / Qwen3.5 / Qwen3.8 pre-tokenizer regex
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    return tok


def compute_rolling_hashes_qwen38(
    raw_ids: np.ndarray,
    eos_id: int,
    mult: np.ndarray,  # [3] uint64
) -> tuple[list[np.ndarray], np.ndarray]:
    """Exact match to rookery `EngramTable::hash_tokens` for qwen4exp (no token_map, EOS cut)."""
    t_len = raw_ids.shape[0]
    valid = raw_ids >= 0
    t0 = np.where(valid, raw_ids, eos_id).astype(np.uint64)

    cut = np.zeros(t_len, dtype=bool)
    toks = [t0]
    for s in range(1, 3):
        shifted = np.full(t_len, -1, dtype=np.int64)
        if t_len > s:
            shifted[s:] = raw_ids[:-s]
        cut = cut | (shifted < 0) | (shifted == eos_id)
        ts = np.where(cut, eos_id, shifted).astype(np.uint64)
        toks.append(ts)

    with np.errstate(over="ignore"):
        r2 = (toks[0] * np.uint64(mult[0])) ^ (toks[1] * np.uint64(mult[1]))
        r3 = r2 ^ (toks[2] * np.uint64(mult[2]))
    return [r2, r3], valid


def dequant_q8_0_rows(raw_q8: np.ndarray, n_blocks: int) -> np.ndarray:
    """Dequantize [N, n_blocks * 34] uint8 Q8_0 rows -> [N, n_blocks, 32] float32."""
    n = raw_q8.shape[0]
    blks = raw_q8.reshape(n * n_blocks, Q8_0_BLOCK_BYTES)
    d = blks[:, :2].copy().view(np.float16).astype(np.float32)  # [N*nb, 1]
    qs = blks[:, 2:].view(np.int8).astype(np.float32)          # [N*nb, 32]
    return (d * qs).reshape(n, n_blocks, 32)


def quantize_f32_to_iq4_nl(x: np.ndarray) -> np.ndarray:
    """Quantize [N, n_blocks, 32] float32 -> [N, n_blocks * 18] uint8 exact GGML IQ4_NL layout."""
    n, nb, _ = x.shape
    xf = x.reshape(n * nb, 32).astype(np.float32, copy=False)

    # Initial GGML-style signed scale: align max-magnitude element to -127
    idx_max = np.argmax(np.abs(xf), axis=1)
    max_val = xf[np.arange(xf.shape[0]), idx_max]
    d = max_val / -127.0
    nz = np.abs(d) > 1e-12
    inv_d = np.where(nz, 1.0 / np.where(nz, d, 1.0), 0.0)

    scaled = xf * inv_d[:, None]
    q_idx = np.searchsorted(IQ4NL_MIDPOINTS, scaled).astype(np.uint8)
    q_val = KVALUES_IQ4NL[q_idx]

    # 1-step least-squares scale refinement + re-quantize (boosts cosine >0.993)
    denom = np.sum(q_val * q_val, axis=1)
    good = denom > 1e-6
    d_ref = np.where(good, np.sum(xf * q_val, axis=1) / np.where(good, denom, 1.0), d)
    nz2 = np.abs(d_ref) > 1e-12
    inv_d2 = np.where(nz2, 1.0 / np.where(nz2, d_ref, 1.0), 0.0)
    q_idx = np.searchsorted(IQ4NL_MIDPOINTS, xf * inv_d2[:, None]).astype(np.uint8)
    d_f16 = d_ref.astype(np.float16)

    # Exact GGML IQ4_NL nibble packing: low nibble = elem[0..15], high nibble = elem[16..31]
    out = np.empty((n * nb, IQ4_NL_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:18] = (q_idx[:, :16] & 0x0F) | ((q_idx[:, 16:] & 0x0F) << 4)
    return out.reshape(n, nb * IQ4_NL_BLOCK_BYTES)


def dequant_iq4_nl_rows(raw_q4: np.ndarray, n_blocks: int) -> np.ndarray:
    """Reference dequantizer for round-trip cosine self-check."""
    n = raw_q4.shape[0]
    blks = raw_q4.reshape(n * n_blocks, IQ4_NL_BLOCK_BYTES)
    d = blks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blks[:, 2:18]
    out = np.empty((n * n_blocks, 32), dtype=np.float32)
    out[:, :16] = d * KVALUES_IQ4NL[qs & 0x0F]
    out[:, 16:] = d * KVALUES_IQ4NL[qs >> 4]
    return out.reshape(n, n_blocks, 32)


def main():
    ap = argparse.ArgumentParser(description="Build compact WTA IQ4_NL Qwen3.8-Flash-Next Engram GGUF")
    ap.add_argument("--meta-gguf", required=True, help="Qwen3.8 shard 00001-of-00006.gguf (KV + tokenizer)")
    ap.add_argument("--table-gguf", required=True, help="Qwen3.8 shard 00003-of-00006.gguf (Q8_0 table)")
    ap.add_argument("--corpus", nargs="+", required=True, help="Clean corpus dirs/files (jsonl or txt)")
    ap.add_argument("--out", required=True, help="Output standalone compact IQ4_NL GGUF path")
    ap.add_argument("--name", default="qwen38-flash-next-engram-compact-wta-4b-iq4nl")
    ap.add_argument("--max-tokens", type=int, default=40_000_000)
    ap.add_argument("--per-file-chars", type=int, default=20_000_000)
    ap.add_argument("--rows-2g", type=int, default=2_400_000, help="Target rows per 2-gram head (8 heads)")
    ap.add_argument("--rows-3g", type=int, default=3_300_000, help="Target rows per 3-gram head (8 heads)")
    ap.add_argument("--exclude", nargs="*", default=["mmlu", "humaneval", "gsm8k", "eval", "test", "valid"])
    args = ap.parse_args()

    t0 = time.time()
    print(f"[init] Reading Qwen3.8 metadata from {args.meta_gguf}...", flush=True)
    src_kvs, _, _ = read_gguf_header(args.meta_gguf)
    _, tbl_tensors, tbl_data_off = read_gguf_header(args.table_gguf)
    ti = tbl_tensors["per_layer_token_embd.weight"]
    assert ti["dtype"] == GGML_TYPE_Q8_0, f"Expected Q8_0 (8), got {ti['dtype']}"
    head_dim, src_total_rows = int(ti["dims"][0]), int(ti["dims"][1])
    assert head_dim == 160 and head_dim % 32 == 0, f"Unexpected head_dim={head_dim}"
    n_blocks = head_dim // 32
    src_row_bytes = n_blocks * Q8_0_BLOCK_BYTES
    tgt_row_bytes = n_blocks * IQ4_NL_BLOCK_BYTES

    arch = "qwen4exp"
    src_layers = src_kvs[f"{arch}.ple.layers"][1][1]
    ngram_size = int(src_kvs[f"{arch}.ple.ngram_size"][1])
    heads_per_ngram = int(src_kvs[f"{arch}.ple.heads_per_ngram"][1])
    n_layers = len(src_layers)
    n_cols = (ngram_size - 1) * heads_per_ngram
    assert n_layers == 1 and ngram_size == 3 and heads_per_ngram == 8 and n_cols == 16

    mults = np.asarray(src_kvs[f"{arch}.ple.layer_multipliers"][1][1], dtype=np.uint64)
    src_primes = np.asarray(src_kvs[f"{arch}.ple.head_vocab_sizes"][1][1], dtype=np.uint64)
    src_offs = np.asarray(src_kvs[f"{arch}.ple.head_offsets"][1][1], dtype=np.uint64)
    eos_id = int(src_kvs[f"{arch}.ple.eos_token_id"][1])

    order_caps = [args.rows_2g, args.rows_3g]
    used_primes: set[int] = set()
    tgt_primes = np.zeros(n_cols, dtype=np.uint64)
    tgt_offs = np.zeros(n_cols, dtype=np.uint64)
    cur_off = 0
    for o in range(2):
        for h in range(heads_per_ngram):
            c = o * heads_per_ngram + h
            p = next_prime(order_caps[o], used_primes)
            tgt_primes[c] = p
            tgt_offs[c] = cur_off
            cur_off += p
    tgt_total_rows = int(cur_off)
    out_gib = (tgt_total_rows * tgt_row_bytes) / (1024.0 ** 3)
    print(
        f"[plan] Source={src_total_rows:,} Q8_0 rows ({src_total_rows*src_row_bytes/1024**3:.2f} GiB) -> "
        f"Target={tgt_total_rows:,} IQ4_NL rows ({out_gib:.2f} GiB, 2g={args.rows_2g:,}/h, 3g={args.rows_3g:,}/h)",
        flush=True,
    )

    print("[scan] Building exact Qwen3.8 BPE tokenizer from GGUF metadata...", flush=True)
    tok = build_qwen35_tokenizer_from_gguf(src_kvs)
    src_counts = np.zeros(src_total_rows, dtype=np.uint16)
    best_src = np.full(tgt_total_rows, -1, dtype=np.int32)
    best_cnt = np.zeros(tgt_total_rows, dtype=np.uint16)

    total_toks = 0
    total_docs = 0
    batch_texts: list[str] = []

    def process_batch(texts: list[str]):
        nonlocal total_toks, total_docs
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc in encs:
            ids = np.asarray(enc.ids, dtype=np.int64)
            if ids.size < 3:
                continue
            total_toks += int(ids.size)
            total_docs += 1
            rolls, valid = compute_rolling_hashes_qwen38(ids, eos_id, mults)
            if not np.any(valid):
                continue
            for o in range(2):
                rv = rolls[o][valid]
                if rv.size == 0:
                    continue
                for h in range(heads_per_ngram):
                    c = o * heads_per_ngram + h
                    sr = (rv % src_primes[c]) + src_offs[c]
                    tr = (rv % tgt_primes[c]) + tgt_offs[c]
                    u_sr, inv, u_add = np.unique(sr, return_inverse=True, return_counts=True)
                    cur = src_counts[u_sr].astype(np.int32) + u_add
                    cur = np.minimum(cur, 65535).astype(np.uint16)
                    src_counts[u_sr] = cur
                    c_pair = cur[inv]
                    better = c_pair > best_cnt[tr]
                    if np.any(better):
                        tr_b = tr[better]
                        sr_b = sr[better].astype(np.int32)
                        cnt_b = c_pair[better]
                        if tr_b.size > 1:
                            ord_c = np.argsort(cnt_b, kind="mergesort")
                            tr_b, sr_b, cnt_b = tr_b[ord_c], sr_b[ord_c], cnt_b[ord_c]
                        best_cnt[tr_b] = cnt_b
                        best_src[tr_b] = sr_b

    for doc in iter_clean_docs(args.corpus, args.per_file_chars, [x.lower() for x in args.exclude]):
        batch_texts.append(doc)
        if len(batch_texts) >= 64:
            process_batch(batch_texts)
            batch_texts.clear()
            if total_docs % 512 == 0:
                filled = int((best_src >= 0).sum())
                print(
                    f"[scan] docs={total_docs:,} toks={total_toks/1e6:.2f}M/{args.max_tokens/1e6:.1f}M "
                    f"filled={filled:,}/{tgt_total_rows:,} ({100.0*filled/tgt_total_rows:.1f}%) "
                    f"({time.time()-t0:.1f}s)",
                    flush=True,
                )
            if total_toks >= args.max_tokens:
                break
    if batch_texts and total_toks < args.max_tokens:
        process_batch(batch_texts)
        batch_texts.clear()

    print(f"\n[scan done] docs={total_docs:,} toks={total_toks:,} in {time.time()-t0:.1f}s", flush=True)
    for o, oname in enumerate(("2-gram", "3-gram")):
        c0 = o * heads_per_ngram
        c1 = c0 + heads_per_ngram
        r0 = int(tgt_offs[c0])
        r1 = int(tgt_offs[c1 - 1] + tgt_primes[c1 - 1])
        sub_s = best_src[r0:r1]
        sub_c = best_cnt[r0:r1]
        nz = sub_s >= 0
        med_c = float(np.median(sub_c[nz])) if np.any(nz) else 0.0
        p90_c = float(np.percentile(sub_c[nz], 90)) if np.any(nz) else 0.0
        print(
            f"  L{src_layers[0]:2d} {oname}: filled={nz.mean()*100:.2f}% "
            f"({int(nz.sum()):,}/{r1-r0:,}), winner_cnt med={med_c:.1f} p90={p90_c:.1f}",
            flush=True,
        )
    del src_counts, best_cnt

    # Step 2: Single sequential pass over Qwen3.8 Q8_0 shard, quantizing winning rows -> IQ4_NL!
    t_copy = time.time()
    pop_tgt = np.flatnonzero(best_src >= 0).astype(np.int32)
    pop_src = best_src[pop_tgt]
    del best_src
    print(f"[quant] Sorting {pop_tgt.size:,} winning (src_row -> tgt_row) mappings...", flush=True)
    order = np.argsort(pop_src, kind="mergesort")
    pop_src = pop_src[order]
    pop_tgt = pop_tgt[order]
    del order

    out_buf = np.zeros((tgt_total_rows, tgt_row_bytes), dtype=np.uint8)
    src_base = tbl_data_off + int(ti["offset"])
    chunk_src_rows = 2_000_000  # ~340 MB sequential read per chunk
    n_pairs = pop_src.size
    p_idx = 0
    checked_cos = False

    with open(args.table_gguf, "rb") as fin:
        for s0 in range(0, src_total_rows, chunk_src_rows):
            if p_idx >= n_pairs:
                break
            s1 = min(src_total_rows, s0 + chunk_src_rows)
            p_end = int(np.searchsorted(pop_src, s1, side="left"))
            if p_end <= p_idx:
                continue
            fin.seek(src_base + s0 * src_row_bytes)
            raw = np.frombuffer(fin.read((s1 - s0) * src_row_bytes), dtype=np.uint8).reshape(s1 - s0, src_row_bytes)
            local_s = pop_src[p_idx:p_end] - s0
            sel_q8 = raw[local_s]
            f32_rows = dequant_q8_0_rows(sel_q8, n_blocks)
            q4_rows = quantize_f32_to_iq4_nl(f32_rows)
            if not checked_cos and f32_rows.shape[0] >= 128:
                rec = dequant_iq4_nl_rows(q4_rows[:512], n_blocks).reshape(-1, head_dim)
                orig = f32_rows[:512].reshape(-1, head_dim)
                num = np.sum(orig * rec, axis=1)
                den = np.linalg.norm(orig, axis=1) * np.linalg.norm(rec, axis=1) + 1e-12
                cos_mean = float(np.mean(num / den))
                print(f"[self-check] Q8_0 -> IQ4_NL round-trip cosine (512 rows): {cos_mean:.6f}", flush=True)
                assert cos_mean > 0.985, f"IQ4_NL quantization cosine too low: {cos_mean}"
                checked_cos = True
            out_buf[pop_tgt[p_idx:p_end]] = q4_rows
            p_idx = p_end
            if (s0 // chunk_src_rows) % 20 == 0 or p_idx == n_pairs:
                print(
                    f"[quant] packed {p_idx:,}/{n_pairs:,} IQ4_NL rows ({100.0*p_idx/n_pairs:.1f}%, {time.time()-t_copy:.1f}s)",
                    flush=True,
                )
    assert p_idx == n_pairs, f"Missed rows: {p_idx} != {n_pairs}"

    # Step 3: Write standalone GGUF v3 (native qwen4exp arch + tokenizer + IQ4_NL table)
    kv_list = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, args.name),
        (f"{arch}.ple.layers", src_kvs[f"{arch}.ple.layers"][0], src_kvs[f"{arch}.ple.layers"][1]),
        (f"{arch}.ple.ngram_size", GGUF_TYPE_UINT64, ngram_size),
        (f"{arch}.ple.heads_per_ngram", GGUF_TYPE_UINT64, heads_per_ngram),
        (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT64, head_dim),
        (f"{arch}.ple.layer_multipliers", src_kvs[f"{arch}.ple.layer_multipliers"][0], src_kvs[f"{arch}.ple.layer_multipliers"][1]),
        (f"{arch}.ple.head_offsets", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, tgt_offs.astype(np.uint32).tolist())),
        (f"{arch}.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, tgt_primes.astype(np.uint32).tolist())),
        (f"{arch}.ple.eos_token_id", GGUF_TYPE_UINT64, eos_id),
    ]
    for k, (vt, v) in src_kvs.items():
        if k.startswith("tokenizer.ggml.") and k != "tokenizer.chat_template":
            kv_list.append((k, vt, v))

    tensor_list = [("per_layer_token_embd.weight", (head_dim, tgt_total_rows), GGML_TYPE_IQ4_NL, 0)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t_wr = time.time()
    with open(args.out, "wb") as fout:
        write_gguf_header(fout, kv_list, tensor_list)
        step_rows = 500_000
        for r0 in range(0, tgt_total_rows, step_rows):
            r1 = min(tgt_total_rows, r0 + step_rows)
            fout.write(out_buf[r0:r1].tobytes())
    print(
        f"[done] Wrote {args.out} ({os.path.getsize(args.out)/1024**3:.2f} GiB IQ4_NL) "
        f"in {time.time()-t_wr:.1f}s write / {time.time()-t0:.1f}s total!",
        flush=True,
    )


if __name__ == "__main__":
    main()
