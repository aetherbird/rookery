#!/usr/bin/env python3
"""
Compile a donor Unigram Token Memory GGUF (e.g. Gemma-4 E4B+31B-PCA 262K x 8192 FP8, 2.01 GiB)
into a host-vocab-aligned standalone GGUF (e.g. Inkling-2 o200k 201K x 8192 FP8, 1.54 GiB)
with ZERO runtime donor tokenizer overhead and O(1) direct host_token_id indexing!

Usage:
  python3 scripts/align_unigram_table.py \
      --host-gguf /path/to/Inkling-2-Mini-IQ4_NL.gguf \
      --donor-table /path/to/gemma4_e4b_31bpca_ple_fp8.gguf \
      --unit-test-bin ./build/rookery_unit_test \
      --out /path/to/gemma4_e4b_31bpca_aligned_inkling2_fp8.gguf \
      --rekey-rkad in1.rkad:out1.rkad --rekey-rkad in2.rkad:out2.rkad
"""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from pack_engram_table import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_F8_E4M3,
    GGML_TYPE_Q8_0,
    GGUF_DEFAULT_ALIGN,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    read_gguf_header,
    write_gguf_header,
)

# Exact byte size per row for common unigram table dtypes
DTYPE_ROW_BYTES = {
    GGML_TYPE_F32: lambda d: d * 4,
    GGML_TYPE_F16: lambda d: d * 2,
    GGML_TYPE_BF16: lambda d: d * 2,
    GGML_TYPE_F8_E4M3: lambda d: d,
    GGML_TYPE_Q8_0: lambda d: (d // 32) * 34,
}


def fnv1a_mix(h: int, data: bytes) -> int:
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def compute_unigram_fingerprint(arch: str, n_layers: int, head_dim: int, total_rows: int) -> str:
    """Exact match to EngramTable::open() FNV-1a fingerprint for tokenizer-less UNIGRAM_PLE."""
    fp = 14695981039346656037
    fp = fnv1a_mix(fp, arch.encode("utf-8"))
    fp = fnv1a_mix(fp, struct.pack("<I", 1))          # EngramMode::UNIGRAM_PLE == 1
    fp = fnv1a_mix(fp, struct.pack("<i", n_layers))
    fp = fnv1a_mix(fp, struct.pack("<i", 1))          # ngram_size == 1
    fp = fnv1a_mix(fp, struct.pack("<i", 1))          # heads_per_ngram == 1
    fp = fnv1a_mix(fp, struct.pack("<i", 1))          # n_cols == 1
    fp = fnv1a_mix(fp, struct.pack("<i", head_dim))
    fp = fnv1a_mix(fp, struct.pack("<Q", total_rows))
    fp = fnv1a_mix(fp, struct.pack("<i", 0))          # pad_token_id == 0
    fp = fnv1a_mix(fp, struct.pack("<Q", 0))          # has_tokenizer_ == false -> 0
    return f"0x{fp:016x}"


def rekey_rkad_v3(in_path: str, out_path: str, new_fingerprint: str, new_arch: str | None = None):
    """Copy an RKAD v3 adapter updating only provider_fingerprint (and optionally provider_arch)."""
    raw = Path(in_path).read_bytes()
    if len(raw) < 32 or raw[:4] != b"RKAD":
        raise ValueError(f"Not an RKAD file: {in_path}")
    ver, n_hooks, d_eng, d_host, rank_hdr, has_gate_hdr, man_len = struct.unpack_from("<7I", raw, 4)
    if ver != 3:
        raise ValueError(f"Expected RKAD v3, got v{ver} in {in_path}")
    man_bytes = raw[32 : 32 + man_len]
    tail_bytes = raw[32 + man_len :]
    manifest = json.loads(man_bytes.decode("utf-8"))
    manifest["provider_fingerprint"] = new_fingerprint
    if new_arch is not None:
        manifest["provider_arch"] = new_arch
    new_man = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    header = b"RKAD" + struct.pack("<7I", ver, n_hooks, d_eng, d_host, rank_hdr, has_gate_hdr, len(new_man))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(header + new_man + tail_bytes)
    print(f"  [rkad] {in_path} -> {out_path} (fp={new_fingerprint})")


def main():
    ap = argparse.ArgumentParser(description="Compile host-vocab-aligned Unigram Token Memory GGUF")
    ap.add_argument("--host-gguf", required=True, help="Target host model GGUF (provides target vocab size & tokenizer)")
    ap.add_argument("--donor-table", required=True, help="Source Unigram Token Memory GGUF (e.g. gemma4_e4b_31bpca_ple_fp8.gguf)")
    ap.add_argument("--out", required=True, help="Output host-aligned tokenizer-less GGUF path")
    ap.add_argument("--map-bin", default="", help="Precomputed int32[V_host] mapping binary (optional)")
    ap.add_argument("--unit-test-bin", default="", help="Path to rookery_unit_test binary for exact --vocab-map generation")
    ap.add_argument("--rekey-rkad", action="append", default=[], help="Optional in.rkad:out.rkad pairs to update provider_fingerprint")
    args = ap.parse_args()

    t0 = time.time()
    kvs, tensors, data_off = read_gguf_header(args.donor_table)
    tname = "per_layer_token_embd.weight" if "per_layer_token_embd.weight" in tensors else "engram_table.weight"
    tinfo = tensors[tname]
    head_dim = int(tinfo["dims"][0])
    v_donor = int(tinfo["dims"][1])
    dtype = int(tinfo["dtype"])
    if dtype not in DTYPE_ROW_BYTES:
        raise ValueError(f"Unsupported donor tensor dtype={dtype}")
    row_bytes = DTYPE_ROW_BYTES[dtype](head_dim)
    arch = kvs.get("general.architecture", (GGUF_TYPE_STRING, "gemma4"))[1]
    n_layers = int(kvs.get(f"{arch}.block_count", (GGUF_TYPE_UINT32, 1))[1])

    # 1. Obtain exact int32[V_host] mapping
    tmp_map = None
    map_path = args.map_bin
    if not map_path:
        if not args.unit_test_bin:
            raise SystemExit("Provide either --map-bin or --unit-test-bin")
        fd, tmp_map = tempfile.mkstemp(prefix="vocab_map_", suffix=".i32")
        os.close(fd)
        cmd = [args.unit_test_bin, "--vocab-map", args.host_gguf, args.donor_table, tmp_map]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        map_path = tmp_map

    mapping = np.fromfile(map_path, dtype=np.int32)
    if tmp_map and os.path.exists(tmp_map):
        os.remove(tmp_map)

    v_host = int(mapping.shape[0])
    if np.any((mapping < 0) | (mapping >= v_donor)):
        raise ValueError(f"Mapping contains out-of-range donor IDs (v_donor={v_donor})")

    # 2. Gather raw rows losslessly from donor table (zero dequant/requant!)
    print(f"Gathering {v_host} rows (from {v_donor} donor rows, dim={head_dim}, dtype={dtype}, row_bytes={row_bytes})...")
    donor_mm = np.memmap(
        args.donor_table,
        dtype=np.uint8,
        mode="r",
        offset=data_off + int(tinfo["offset"]),
        shape=(v_donor, row_bytes),
    )

    out_kvs = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, f"{kvs.get('general.name', (8, 'unigram'))[1]}-aligned-v{v_host}"),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_layers),
        (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.vocab_aligned", GGUF_TYPE_INT32, 1),
    ]
    out_tensors = [
        ("per_layer_token_embd.weight", (head_dim, v_host), dtype, 0),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fout:
        write_gguf_header(fout, out_kvs, out_tensors, align=GGUF_DEFAULT_ALIGN)
        chunk = 16384
        for s in range(0, v_host, chunk):
            e = min(v_host, s + chunk)
            idx = mapping[s:e]
            fout.write(np.ascontiguousarray(donor_mm[idx]).tobytes())

    fp = compute_unigram_fingerprint(arch, n_layers, head_dim, v_host)
    gb = out_path.stat().st_size / (1024 ** 3)
    src_gb = Path(args.donor_table).stat().st_size / (1024 ** 3)
    print(f"[DONE] Wrote {out_path} ({gb:.2f} GiB vs {src_gb:.2f} GiB donor, -{(1 - gb/src_gb)*100:.1f}% RAM)")
    print(f"       arch={arch} rows={v_host} dim={head_dim} dtype={dtype} fp={fp} in {time.time() - t0:.1f}s")

    for spec in args.rekey_rkad:
        if ":" not in spec:
            raise ValueError(f"--rekey-rkad expects in.rkad:out.rkad, got {spec}")
        in_rk, out_rk = spec.split(":", 1)
        rekey_rkad_v3(in_rk, out_rk, fp, arch)


if __name__ == "__main__":
    main()
