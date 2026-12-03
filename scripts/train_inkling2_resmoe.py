#!/usr/bin/env python3
"""
Phase 0 & Phase 1 Multi-GPU Trainer for Inkling-2-Mini:
  Frozen-Backbone Zero-Init ResidualMoEBank (L6..17, 12 phys x 3 passes = 36 logical passes)
  + L5 (and optional L22 dual-depth) Native o200k Engram (western4b + gem31).

Supports TWO modes:
  1. Phase 0 offline RKCE mode (default, backward-compatible):
     Reads pre-dumped L5 RKCE + blocks_L5.bin and trains L5 + L6..23 across 3 GPUs.
  2. Phase 1 live-prefix streaming mode (`--live-prefix`, 0 GB disk cache!):
     Runs frozen L0..5 (`tok_embd + tok_norm + blk.0..5`) under `torch.no_grad()`,
     performs exact memory-mapped live Engram lookup (`western4b` IQ4_NL 4-gram + `gem31` F8_E4M3 unigram),
     and streams mixed JSONL/TXT corpora (code/tech + factual/wiki + on-policy KL anchors)
     across 2, 3, or 4 GPUs (e.g. 4-GPU: RTX 3090 24GB + 3x V100 32GB; 2-GPU smoke: RTX 3090 + V100)
     with optional `--quant-base` (native IQ4_NL resident base MoE weights -> 16.9 GB total base VRAM!),
     optional dual-depth L22 Engram (`--enable-l22-engram`), periodic 4-way validation
     (BASE / ResMoE-only / REAL / SHUF-both-tables), and resumable checkpoints.

Exact 1:1 Parity with Rookery C++ (`src/models/inkling2_loop.cu` --resmoe & `src/engram/engram_table.cpp`):
  - Insertion point: AFTER ffn_post_conv (`h = h + shortconv(moe_raw) + res_moe(xn2)`).
  - Routing: sigmoid top-k with renormalization (`bias=None`, `scale=res_moe_scale`).
  - Activation: exact SiTU (`situ_beta=4.0, situ_linear_beta=25.0`), fused `res_ffn_gate_up_exps [E, 2*I, H]`
    (ggml `[H, 2*I, E]`), `res_ffn_down_exps [E, H, I]` (ggml `[I, H, E]`), `res_ffn_gate_inp [E, H]` (ggml `[H, E]`).
  - Built-in Q8_0 GGUF sidecar exporter + multi-hook RKAD v3 exporter (L5 or L5+L22) + Gate 0A/0B parity verifier.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except Exception:
    bnb = None
    HAS_BNB = False

try:
    import tiktoken
    HAS_TIKTOKEN = True
except Exception:
    tiktoken = None
    HAS_TIKTOKEN = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_engram_midlayer import (
    RookeryGatedBridge,
    dequant_gguf_tensor,
    load_rkce_windows,
    rmsnorm,
    write_rkad_v3,
)
from train_inkling2_l5_loop import (
    Inkling2FullLayer,
    load_rkad_v3_into_bridge,
)


# ---------------------------------------------------------------------------
# 1. Exact Tail-Bucket Top-K KL Divergence (zero-gradient at identity)
# ---------------------------------------------------------------------------

def exact_tail_topk_kl_loss(
    student_logits: torch.Tensor,
    ref_topk_idx: torch.Tensor,
    ref_topk_probs: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Forward KL(p_ref || p_student) with an exact residual tail bucket.

    Args:
        student_logits: [N, V] float32
        ref_topk_idx:   [N, K] int64
        ref_topk_probs: [N, K] float32 (unnormalized true probs; sum <= 1)
    Returns:
        per-token KL vector [N] >= 0
    """
    log_p_cur = F.log_softmax(student_logits.float(), dim=-1)
    cur_topk_logp = torch.gather(log_p_cur, dim=-1, index=ref_topk_idx)
    cur_topk_p = cur_topk_logp.exp()

    ref_p = ref_topk_probs.float().clamp_min(0.0)
    ref_sum = ref_p.sum(dim=-1, keepdim=True).clamp(max=1.0)
    ref_tail = (1.0 - ref_sum).clamp_min(0.0)

    cur_sum = cur_topk_p.sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
    cur_tail = (1.0 - cur_sum).clamp_min(eps)

    kl_topk = torch.where(
        ref_p > 0.0,
        ref_p * (torch.log(ref_p.clamp_min(eps)) - cur_topk_logp),
        torch.zeros_like(ref_p),
    ).sum(dim=-1)

    rt = ref_tail.squeeze(-1)
    ct = cur_tail.squeeze(-1)
    kl_tail = torch.where(
        rt > 0.0,
        rt * (torch.log(rt.clamp_min(eps)) - torch.log(ct)),
        torch.zeros_like(rt),
    )
    return (kl_topk + kl_tail).clamp_min(0.0)


class BlockwiseInt8AdamW(torch.optim.Optimizer):
    """Pure-PyTorch 256-elem blockwise 8-bit AdamW (4x less optimizer VRAM, works natively on sm_70 + sm_86!).
    Master weights & update math stay exact FP32; m stored as int8, sqrt(v) stored as uint8 per 256-elem block.
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, block_size=256):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, block_size=block_size)
        super().__init__(params, defaults)

    @staticmethod
    def _quant_s8(t: torch.Tensor, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = t.reshape(-1)
        pad = (bs - (flat.numel() % bs)) % bs
        if pad:
            flat = F.pad(flat, (0, pad))
        blk = flat.view(-1, bs)
        sc = blk.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        q = torch.clamp(torch.round(blk / sc), -127, 127).to(torch.int8)
        return q, sc.squeeze(1)

    @staticmethod
    def _dequant_s8(q: torch.Tensor, sc: torch.Tensor, shape) -> torch.Tensor:
        n = int(math.prod(shape))
        return (q.float() * sc.unsqueeze(1)).reshape(-1)[:n].view(shape)

    @staticmethod
    def _quant_u8_sqrt(v: torch.Tensor, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = v.clamp_min(0.0).sqrt().reshape(-1)
        pad = (bs - (flat.numel() % bs)) % bs
        if pad:
            flat = F.pad(flat, (0, pad))
        blk = flat.view(-1, bs)
        sc = blk.amax(dim=1, keepdim=True).clamp_min(1e-12) / 255.0
        q = torch.clamp(torch.round(blk / sc), 0, 255).to(torch.uint8)
        return q, sc.squeeze(1)

    @staticmethod
    def _dequant_u8_sqrt(q: torch.Tensor, sc: torch.Tensor, shape) -> torch.Tensor:
        n = int(math.prod(shape))
        r = (q.float() * sc.unsqueeze(1)).reshape(-1)[:n].view(shape)
        return r * r

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            bs = group["block_size"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    if p.numel() >= bs * 16:
                        st["q8"] = True
                        m = torch.zeros_like(g)
                        v = torch.zeros_like(g)
                    else:
                        st["q8"] = False
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                st["step"] += 1
                step_t = st["step"]
                if st["q8"]:
                    m = self._dequant_s8(st["mq"], st["ms"], p.shape) if "mq" in st else torch.zeros_like(g)
                    v = self._dequant_u8_sqrt(st["vq"], st["vs"], p.shape) if "vq" in st else torch.zeros_like(g)
                else:
                    m, v = st["m"], st["v"]

                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bc1 = 1.0 - b1 ** step_t
                bc2 = 1.0 - b2 ** step_t
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / bc1)

                if st["q8"]:
                    st["mq"], st["ms"] = self._quant_s8(m, bs)
                    st["vq"], st["vs"] = self._quant_u8_sqrt(v, bs)
        return loss


# ---------------------------------------------------------------------------
# 2. Exact Rust tiktoken Tokenizer + Memory-Mapped Live Engram Tables
# ---------------------------------------------------------------------------

def _build_gpt2_byte_decoder() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_inkling2_tiktoken(gguf_path: str):
    """Build exact Rust tiktoken.Encoding directly from Inkling-2-Mini GGUF metadata."""
    if not HAS_TIKTOKEN:
        raise RuntimeError("tiktoken is required for --live-prefix mode")

    def rs(f):
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def rv(f, t, keep=False):
        fm = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if t in fm:
            return struct.unpack(fm[t], f.read(struct.calcsize(fm[t])))[0]
        if t == 8:
            return rs(f)
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if keep:
                return [rv(f, et, True) for _ in range(cnt)]
            for _ in range(cnt):
                rv(f, et, False)
            return cnt
        raise ValueError(f"Unsupported GGUF KV type {t}")

    toks = ttypes = None
    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF", f"Bad GGUF: {gguf_path}"
        f.read(4)
        _, nkv = struct.unpack("<QQ", f.read(16))
        for _ in range(nkv):
            k = rs(f)
            (t,) = struct.unpack("<I", f.read(4))
            keep = k in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type")
            v = rv(f, t, keep=keep)
            if k == "tokenizer.ggml.tokens":
                toks = v
            elif k == "tokenizer.ggml.token_type":
                ttypes = v

    assert toks is not None, f"tokenizer.ggml.tokens missing in {gguf_path}"
    bdec = _build_gpt2_byte_decoder()
    mergeable: Dict[bytes, int] = {}
    specials: Dict[str, int] = {}
    for i, s in enumerate(toks):
        tt = ttypes[i] if ttypes is not None else 1
        if tt == 3 or i >= 199998:
            if s:
                specials[s] = i
        else:
            b = bytes(bdec[ch] for ch in s)
            mergeable[b] = i

    o200k = tiktoken.get_encoding("o200k_base")
    return tiktoken.Encoding(
        name="inkling2",
        pat_str=o200k._pat_str,
        mergeable_ranks=mergeable,
        special_tokens=specials,
    )


def _build_f8_e4m3_lut_np() -> np.ndarray:
    """Exact IEEE-754 FP8 E4M3FN -> F32 LUT matching src/engram/engram_table.cpp."""
    lut = np.zeros(256, dtype=np.float32)
    for i in range(256):
        s = (i >> 7) & 1
        e = (i >> 3) & 0xF
        m = i & 0x7
        if e == 0:
            val = math.ldexp(float(m), -9)
        elif e == 15 and m == 7:
            val = 0.0
        else:
            val = math.ldexp(1.0 + float(m) * 0.125, e - 7)
        lut[i] = -val if s else val
    return lut


class LiveEngramTable:
    """Zero-copy memory-mapped native o200k Engram table (IQ4_NL ngram_hash OR F8_E4M3 unigram_ple).

    Bit-exact with Rookery C++ `EngramTable::hash_tokens` + `gather_dequant_f32` (including per-head RMSNorm!).
    """

    def __init__(self, gguf_path: str, device: torch.device):
        self.path = gguf_path
        self.device = device

        def rs(f):
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rv(f, t, keep=True):
            fm = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if t in fm:
                return struct.unpack(fm[t], f.read(struct.calcsize(fm[t])))[0]
            if t == 8:
                return rs(f)
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if not keep:
                    for _ in range(cnt):
                        rv(f, et, False)
                    return None
                return [rv(f, et, True) for _ in range(cnt)]
            raise ValueError(t)

        kv = {}
        align = 32
        tbl_info = None
        with open(gguf_path, "rb") as f:
            assert f.read(4) == b"GGUF", f"Bad GGUF: {gguf_path}"
            f.read(4)
            nt, nkv = struct.unpack("<QQ", f.read(16))
            for _ in range(nkv):
                k = rs(f)
                (t,) = struct.unpack("<I", f.read(4))
                keep = not k.startswith("tokenizer.")
                v = rv(f, t, keep=keep)
                if k == "general.alignment":
                    align = int(v)
                if keep:
                    kv[k] = v
            for _ in range(nt):
                nm = rs(f)
                (nd,) = struct.unpack("<I", f.read(4))
                dm = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
                tt, off = struct.unpack("<IQ", f.read(12))
                if nm in ("per_layer_token_embd.weight", "engram_table.weight"):
                    tbl_info = (nm, dm, tt, off)
            data_off = ((f.tell() + align - 1) // align) * align

        assert tbl_info is not None, f"No per_layer_token_embd.weight in {gguf_path}"
        _, dims, tt, off = tbl_info
        self.arch = kv.get("general.architecture", "engram")
        pfx = self.arch + "."
        self.dtype_id = tt
        self.head_dim = int(dims[0])
        self.total_rows = int(np.prod(dims[1:]))

        bsize = {0: (1, 4), 1: (1, 2), 8: (32, 34), 20: (32, 18), 43: (1, 1)}
        bs, nb = bsize[tt]
        self.row_bytes = (self.head_dim // bs) * nb
        self.table_mm = np.memmap(
            gguf_path,
            dtype=np.uint8,
            mode="r",
            offset=data_off + off,
            shape=(self.total_rows, self.row_bytes),
        )

        src_layers = kv.get(pfx + "ple.layers", None)
        mults = kv.get(pfx + "ple.layer_multipliers", None)
        if src_layers and mults:
            self.mode = "ngram_hash"
            self.ngram_size = int(kv.get(pfx + "ple.ngram_size", 4))
            self.heads_per_ngram = int(kv.get(pfx + "ple.heads_per_ngram", 8))
            self.n_cols = (self.ngram_size - 1) * self.heads_per_ngram
            self.mults = np.array(mults[: self.ngram_size], dtype=np.uint64)
            self.primes = np.array(kv[pfx + "ple.head_vocab_sizes"][: self.n_cols], dtype=np.uint64)
            self.offsets = np.array(kv[pfx + "ple.head_offsets"][: self.n_cols], dtype=np.uint64)
            self.pad_id = int(kv.get(pfx + "engram.pad_token_id", kv.get(pfx + "ple.eos_token_id", 199999)))
            self.d_eng = self.n_cols * self.head_dim
        else:
            self.mode = "unigram_ple"
            self.n_layers = int(kv.get(pfx + "block_count", 1))
            self.n_cols = 1
            self.d_eng = self.head_dim

        self._iq4_kvals = torch.tensor(
            [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
            device=device,
            dtype=torch.float32,
        )
        self._f8_lut = torch.from_numpy(_build_f8_e4m3_lut_np()).to(device)
        print(
            f"[LiveEngram] {os.path.basename(gguf_path)} [{self.arch}, {self.mode}, tt={tt}, "
            f"rows={self.total_rows:,}, cols={self.n_cols}, hd={self.head_dim}, d_eng={self.d_eng}]",
            flush=True,
        )

    def _hash_ngram_batch(self, tok_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact match to EngramTable::hash_tokens (no token_map, EOS boundary cut)."""
        B, S = tok_ids.shape
        n_gram = self.ngram_size
        n_head = self.heads_per_ngram
        pad = np.uint64(self.pad_id)

        dead = tok_ids < 0
        t0 = np.where(dead, pad, tok_ids.astype(np.uint64))
        toks = [t0]
        cut = np.zeros((B, S), dtype=bool)
        for s in range(1, n_gram):
            ts = np.full((B, S), -1, dtype=np.int64)
            if s < S:
                ts[:, s:] = tok_ids[:, : S - s]
            cut = cut | (ts < 0) | (ts == self.pad_id)
            toks.append(np.where(cut, pad, ts.astype(np.uint64)))

        with np.errstate(over="ignore"):
            rolling = toks[0] * self.mults[0]
            rows = np.empty((B, S, self.n_cols), dtype=np.int64)
            for o in range(1, n_gram):
                rolling = rolling ^ (toks[o] * self.mults[o])
                c0 = (o - 1) * n_head
                c1 = c0 + n_head
                # rolling[:, :, None] % primes[c0:c1] + offsets[c0:c1]
                rows[:, :, c0:c1] = (rolling[:, :, None] % self.primes[c0:c1]) + self.offsets[c0:c1]
        return rows, ~dead

    @torch.no_grad()
    def lookup(self, tok_ids: np.ndarray, device: Optional[torch.device] = None) -> torch.Tensor:
        """Return float32 per-head-RMSNorm'd Engram tensor [B, S, d_eng] on target device."""
        dev = device or self.device
        B, S = tok_ids.shape
        if self.mode == "unigram_ple":
            rows = np.clip(tok_ids.astype(np.int64), 0, None) * self.n_layers
            rows = rows % self.total_rows
            raw_np = np.array(self.table_mm[rows], copy=True)  # [B, S, row_bytes]
            valid_t = None
        else:
            rows, valid = self._hash_ngram_batch(tok_ids)  # [B, S, n_cols]
            raw_np = np.array(self.table_mm[rows], copy=True)  # [B, S, n_cols, row_bytes]
            valid_t = torch.from_numpy(valid).to(dev)

        raw_u8 = torch.from_numpy(raw_np).to(dev)
        if self.dtype_id == 43:  # F8_E4M3
            lut = self._f8_lut.to(dev) if self._f8_lut.device != dev else self._f8_lut
            x = lut[raw_u8.long()]  # [B, S, head_dim] or [B, S, n_cols, head_dim]
        elif self.dtype_id == 20:  # IQ4_NL
            nb = self.head_dim // 32
            blk = raw_u8.view(-1, nb, 18)
            d_s = blk[:, :, :2].contiguous().view(torch.float16).float()  # [M, nb, 1]
            qs = blk[:, :, 2:18]  # [M, nb, 16]
            kv = self._iq4_kvals.to(dev) if self._iq4_kvals.device != dev else self._iq4_kvals
            lo = kv[(qs & 0x0F).long()] * d_s
            hi = kv[(qs >> 4).long()] * d_s
            x = torch.cat([lo, hi], dim=-1).view(B, S, self.n_cols, self.head_dim)
        elif self.dtype_id == 8:  # Q8_0
            nb = self.head_dim // 32
            blk = raw_u8.view(-1, nb, 34)
            d_s = blk[:, :, :2].contiguous().view(torch.float16).float()
            qs = blk[:, :, 2:].contiguous().view(torch.int8).float()
            x = (qs * d_s).view(B, S, self.n_cols, self.head_dim)
        else:
            raise ValueError(f"Unsupported LiveEngramTable dtype {self.dtype_id}")

        if x.dim() == 3:
            x = x.unsqueeze(2)  # [B, S, 1, head_dim]
        # Per-head RMSNorm (exact match to EngramTable::gather_dequant_range lines 1092-1152!)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x = x * inv_rms
        if valid_t is not None:
            x = x * valid_t.unsqueeze(-1).unsqueeze(-1).float()
        return x.reshape(B, S, self.d_eng)


# ---------------------------------------------------------------------------
# 3. Streaming Mixed-Corpora Token Window Loader (0 GB Disk Cache!)
# ---------------------------------------------------------------------------

def render_inkling2_messages(messages: Sequence[dict]) -> str:
    """Render OpenAI-style messages into Inkling-2-Mini native turn tokens."""
    parts: List[str] = []
    for m in messages:
        role = str(m.get("role", "user")).lower()
        content = str(m.get("content", "") or "")
        reasoning = str(m.get("reasoning_content", "") or "")
        if role == "system":
            parts.append(f"<|message_system|><|content_text|>{content}<|end_message|>")
        elif role == "user":
            parts.append(f"<|message_user|><|content_text|>{content}<|end_message|>")
        elif role == "tool":
            parts.append(f"<|message_tool|><|content_text|>{content}<|end_message|>")
        elif role == "assistant":
            parts.append("<|message_model|>")
            if reasoning:
                parts.append(f"<|content_thinking|>{reasoning}<|end_message|>")
            if content:
                parts.append(f"<|content_text|>{content}<|end_message|>")
            tool_calls = m.get("tool_calls") or []
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    tj = json.dumps({"name": fn.get("name", ""), "arguments": fn.get("arguments", "")})
                    parts.append(f"<|content_invoke_tool_json|>{tj}<|end_message|>")
            parts.append("<|content_model_end_sampling|>")
    return "".join(parts)


class CorpusSource:
    """Streaming single-file JSONL/TXT token generator with exact line-cursor resumability."""

    def __init__(self, path: str, weight: float, role: str, enc, eos_id: int = 199999):
        self.path = path
        self.weight = float(weight)
        self.role = role
        self.enc = enc
        self.eos_id = eos_id
        self.is_jsonl = path.endswith(".jsonl")
        self.line_idx = 0
        self.epochs_seen = 0
        self.buf: List[int] = []
        self._fp = None

    def _open_at(self, target_line: int) -> None:
        if self._fp is not None:
            self._fp.close()
        self._fp = open(self.path, "r", encoding="utf-8", errors="replace")
        self.line_idx = 0
        while self.line_idx < target_line:
            if not self._fp.readline():
                self._fp.seek(0)
                self.line_idx = 0
                break
            self.line_idx += 1

    def state_dict(self) -> dict:
        return {"line_idx": self.line_idx, "epochs_seen": self.epochs_seen}

    def load_state_dict(self, st: dict) -> None:
        self.epochs_seen = int(st.get("epochs_seen", 0))
        self.buf.clear()
        self._open_at(int(st.get("line_idx", 0)))

    def _next_doc_tokens(self) -> List[int]:
        if self._fp is None:
            self._open_at(self.line_idx)
        for _ in range(10000):
            if self.is_jsonl:
                line = self._fp.readline()
                if not line:
                    self._fp.seek(0)
                    self.line_idx = 0
                    self.epochs_seen += 1
                    continue
                self.line_idx += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    if "messages" in obj and isinstance(obj["messages"], list):
                        txt = render_inkling2_messages(obj["messages"])
                        ids = self.enc.encode(txt, allowed_special="all")
                    elif "text" in obj and obj["text"]:
                        txt = str(obj["text"])
                        has_ink_sp = "<|message_" in txt or "<|content_" in txt
                        ids = self.enc.encode(txt, allowed_special="all") if has_ink_sp else self.enc.encode(txt, disallowed_special=())
                    elif "prompt" in obj and ("response" in obj or "completion" in obj):
                        txt = str(obj["prompt"]) + "\n" + str(obj.get("response", obj.get("completion", "")))
                        ids = self.enc.encode(txt, disallowed_special=())
                    else:
                        continue
                else:
                    continue
                if len(ids) >= 8:
                    return ids
            else:
                # Raw .txt: read chunk of ~4096 chars per document step
                chunk_lines = []
                n_chars = 0
                while n_chars < 4096:
                    line = self._fp.readline()
                    if not line:
                        if chunk_lines:
                            break
                        self._fp.seek(0)
                        self.line_idx = 0
                        self.epochs_seen += 1
                        continue
                    self.line_idx += 1
                    chunk_lines.append(line)
                    n_chars += len(line)
                txt = "".join(chunk_lines)
                if not txt.strip():
                    continue
                has_ink_sp = "<|message_" in txt or "<|content_" in txt
                ids = self.enc.encode(txt, allowed_special="all") if has_ink_sp else self.enc.encode(txt, disallowed_special=())
                if len(ids) >= 8:
                    return ids
        raise RuntimeError(f"Could not read valid tokens from {self.path}")

    def next_window(self, win_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (x_ids [win_len] int32, y_ids [win_len] int64) with -1 masked at EOS boundaries."""
        need = win_len + 1
        while len(self.buf) < need:
            doc = self._next_doc_tokens()
            self.buf.extend(doc)
            self.buf.append(self.eos_id)
        seq = self.buf[:need]
        del self.buf[:win_len]
        x = np.array(seq[:win_len], dtype=np.int32)
        y = np.array(seq[1:need], dtype=np.int64)
        # Do not predict across document boundaries after EOS
        y[x == self.eos_id] = -1
        y[-1] = -1
        return x, y


class MixedTokenStream:
    """Weighted multi-corpus streaming batch sampler with deterministic resumable state.

    When `separate_role_batches=True`, never mixes `cpt` (non-anchor) and `kl_anchor` windows
    inside the same microbatch: each microbatch draws ALL `batch_windows` exclusively from
    either the `kl_anchor` group (prob `p_anchor`) or the `cpt` group (prob `1 - p_anchor`).
    """

    def __init__(
        self,
        specs: Sequence[str],
        enc,
        win_len: int,
        seed: int = 20261201,
        separate_role_batches: bool = False,
        anchor_prob: float = -1.0,
    ):
        self.win_len = win_len
        self.separate_role_batches = bool(separate_role_batches)
        self.sources: List[CorpusSource] = []
        weights = []
        for sp in specs:
            parts = sp.split(":")
            path = parts[0]
            w = float(parts[1]) if len(parts) >= 2 and parts[1] else 1.0
            role = parts[2] if len(parts) >= 3 and parts[2] else "cpt"
            assert os.path.isfile(path), f"Corpus file not found: {path}"
            self.sources.append(CorpusSource(path, w, role, enc))
            weights.append(w)
        w_arr = np.array(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()
        self.rng = np.random.default_rng(seed)

        self.anchor_indices = [i for i, s in enumerate(self.sources) if s.role == "kl_anchor"]
        self.cpt_indices = [i for i, s in enumerate(self.sources) if s.role != "kl_anchor"]
        if self.anchor_indices:
            aw = np.array([weights[i] for i in self.anchor_indices], dtype=np.float64)
            self.anchor_probs = aw / aw.sum()
            self.p_anchor = float(anchor_prob) if anchor_prob >= 0.0 else float(aw.sum() / w_arr.sum())
        else:
            self.anchor_probs = np.array([], dtype=np.float64)
            self.p_anchor = 0.0
        if self.cpt_indices:
            cw = np.array([weights[i] for i in self.cpt_indices], dtype=np.float64)
            self.cpt_probs = cw / cw.sum()
        else:
            self.cpt_probs = np.array([], dtype=np.float64)

    def next_batch(self, batch_windows: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        xs, ys, roles = [], [], []
        if self.separate_role_batches and self.anchor_indices and self.cpt_indices:
            if float(self.rng.random()) < self.p_anchor:
                choices = self.rng.choice(self.anchor_indices, size=batch_windows, p=self.anchor_probs)
            else:
                choices = self.rng.choice(self.cpt_indices, size=batch_windows, p=self.cpt_probs)
        else:
            choices = self.rng.choice(len(self.sources), size=batch_windows, p=self.probs)
        for ci in choices.tolist():
            src = self.sources[ci]
            x, y = src.next_window(self.win_len)
            xs.append(x)
            ys.append(y)
            roles.append(src.role)
        return np.stack(xs, axis=0), np.stack(ys, axis=0), roles

    def state_dict(self) -> dict:
        return {
            "rng": self.rng.bit_generator.state,
            "sources": [s.state_dict() for s in self.sources],
        }

    def load_state_dict(self, st: dict) -> None:
        if "rng" in st:
            self.rng.bit_generator.state = st["rng"]
        for s, ss in zip(self.sources, st.get("sources", [])):
            s.load_state_dict(ss)


# ---------------------------------------------------------------------------
# 4. Zero-Init Inkling-2-Mini ResidualMoELayer (SiTU + Sigmoid Top-K)
# ---------------------------------------------------------------------------

def probe_grouped_mm(device: torch.device) -> Tuple[bool, bool]:
    """Probe whether `torch._grouped_mm` supports BF16 forward and autograd backward on `device`."""
    if not hasattr(torch, "_grouped_mm") or device.type != "cuda":
        return False, False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False, False
    try:
        a = torch.randn(16, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(4, 64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        offs = torch.tensor([4, 8, 12, 16], device=device, dtype=torch.int32)
        out = torch._grouped_mm(a, b.transpose(1, 2), offs=offs)
        ok_fwd = (out.shape == (16, 64))
        try:
            out.backward(torch.ones_like(out))
            ok_bwd = (a.grad is not None and b.grad is not None)
        except Exception:
            ok_bwd = False
        return ok_fwd, ok_bwd
    except Exception:
        return False, False


class Inkling2ResidualMoELayer(nn.Module):
    """Exact 1:1 PyTorch match to Rookery's Inkling-2-Mini --resmoe block.

    Weights (FP32 master, row-major; GGUF stores innermost-first reversed dims):
      - res_ffn_gate_inp:     [E, H]       -> GGUF F32  [H, E]
      - res_ffn_gate_up_exps: [E, 2*I, H]  -> GGUF Q8_0 [H, 2*I, E]  (first I rows = gate, next I = up)
      - res_ffn_down_exps:    [E, H, I]    -> GGUF Q8_0 [I, H, E]    (EXACT ZERO-INIT!)
    """

    def __init__(
        self,
        hidden_size: int = 2304,
        intermediate_size: int = 512,
        n_experts: int = 16,
        top_k: int = 2,
        situ_beta: float = 4.0,
        situ_linear_beta: float = 25.0,
        scale: float = 1.0,
        device: Optional[torch.device] = None,
        use_grouped_mm: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.n_experts = n_experts
        self.top_k = top_k
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = float(situ_linear_beta)
        self.scale = float(scale)
        self.use_grouped_mm = bool(use_grouped_mm)

        self.res_ffn_gate_inp = nn.Parameter(
            torch.empty(n_experts, hidden_size, device=device, dtype=torch.float32)
        )
        self.res_ffn_gate_up_exps = nn.Parameter(
            torch.empty(n_experts, 2 * intermediate_size, hidden_size, device=device, dtype=torch.float32)
        )
        self.res_ffn_down_exps = nn.Parameter(
            torch.zeros(n_experts, hidden_size, intermediate_size, device=device, dtype=torch.float32)
        )
        self.reset_parameters()

        self.register_buffer(
            "usage_counts",
            torch.zeros(n_experts, device=device, dtype=torch.float64),
            persistent=False,
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.res_ffn_gate_inp, mean=0.0, std=0.02)
        bound = 1.0 / math.sqrt(float(self.hidden_size))
        nn.init.uniform_(self.res_ffn_gate_up_exps, -bound, bound)
        nn.init.zeros_(self.res_ffn_down_exps)

    def reset_usage(self) -> None:
        self.usage_counts.zero_()

    def forward(self, xn2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = xn2.shape
        x_flat = xn2.reshape(-1, self.hidden_size).float()
        n_tokens = x_flat.shape[0]
        I = self.intermediate_size

        rlogits = F.linear(x_flat, self.res_ffn_gate_inp)  # [N, E]
        probs = torch.sigmoid(rlogits)  # [N, E]
        top_p, top_ids = torch.topk(probs, k=self.top_k, dim=-1)  # [N, k]
        top_w = (top_p / top_p.sum(dim=-1, keepdim=True).clamp(min=1e-9)) * self.scale

        with torch.no_grad():
            counts = torch.bincount(top_ids.reshape(-1), minlength=self.n_experts).float()
            f_e = counts / float(max(1, n_tokens * self.top_k))
            self.usage_counts.add_(counts.double())
        p_dist = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        P_e = p_dist.mean(dim=0)
        aux_loss = float(self.n_experts) * (f_e.to(P_e.dtype) * P_e).sum()

        flat_tok = (
            torch.arange(n_tokens, device=xn2.device)
            .unsqueeze(1)
            .expand(n_tokens, self.top_k)
            .reshape(-1)
        )
        flat_exp = top_ids.reshape(-1)
        flat_w = top_w.reshape(-1)
        order = torch.argsort(flat_exp, stable=True)
        s_tok = flat_tok[order]
        s_exp = flat_exp[order]
        s_w = flat_w[order]

        routed_acc = torch.zeros_like(x_flat)
        if self.use_grouped_mm and x_flat.is_cuda:
            counts = torch.bincount(s_exp, minlength=self.n_experts)
            offs = counts.cumsum(0, dtype=torch.int32)
            x_sorted = x_flat[s_tok].to(torch.bfloat16)
            gu_w = self.res_ffn_gate_up_exps.to(torch.bfloat16).transpose(1, 2)
            dn_w = self.res_ffn_down_exps.to(torch.bfloat16).transpose(1, 2)
            gu = torch._grouped_mm(x_sorted, gu_w, offs=offs).float()
            g_e, u_e = gu[:, :I], gu[:, I:]
            a = self.situ_beta * torch.tanh(g_e / self.situ_beta) * torch.sigmoid(g_e)
            b = self.situ_linear_beta * torch.tanh(u_e / self.situ_linear_beta)
            act = (a * b).to(torch.bfloat16)
            d_e = torch._grouped_mm(act, dn_w, offs=offs).float()
            routed_acc.index_add_(0, s_tok, d_e * s_w.unsqueeze(-1))
            return routed_acc.view(orig_shape), aux_loss

        seg_counts = torch.bincount(s_exp, minlength=self.n_experts).tolist()
        offset = 0
        for e, cnt in enumerate(seg_counts):
            if cnt == 0:
                continue
            end = offset + cnt
            t_idx = s_tok[offset:end]
            x_e = x_flat[t_idx]
            gu = F.linear(x_e, self.res_ffn_gate_up_exps[e])
            g_e, u_e = gu[:, :I], gu[:, I:]
            a = self.situ_beta * torch.tanh(g_e / self.situ_beta) * torch.sigmoid(g_e)
            b = self.situ_linear_beta * torch.tanh(u_e / self.situ_linear_beta)
            act = a * b
            d_e = F.linear(act, self.res_ffn_down_exps[e])
            routed_acc.index_add_(0, t_idx, d_e * s_w[offset:end].unsqueeze(-1))
            offset = end

        return routed_acc.view(orig_shape), aux_loss


def _dequant_iq4_nl_single(w_iq4: torch.Tensor, kvals: torch.Tensor, out_dtype=torch.float16) -> torch.Tensor:
    """Dequantize single expert [rows, nblk_in, 18] IQ4_NL uint8 -> [rows, nblk_in * 32] fp16 (~10 MB peak)."""
    rows, nblk_in, _ = w_iq4.shape
    blk = w_iq4.reshape(-1, 18)
    d_s = blk[:, :2].contiguous().view(torch.float16).float()
    qs = blk[:, 2:18]
    out = torch.empty((blk.shape[0], 32), device=w_iq4.device, dtype=out_dtype)
    out[:, :16] = (kvals[(qs & 0x0F).int()] * d_s).to(out_dtype)
    out[:, 16:] = (kvals[(qs >> 4).int()] * d_s).to(out_dtype)
    return out.view(rows, nblk_in * 32)


class _Iq4LinearFn(torch.autograd.Function):
    """Memory-lean frozen IQ4_NL linear: saves ZERO dequantized FP16 weights for backward!"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_iq4: torch.Tensor, kvals: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w_iq4, kvals)
        w = _dequant_iq4_nl_single(w_iq4, kvals, x.dtype)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_iq4, kvals = ctx.saved_tensors
        w = _dequant_iq4_nl_single(w_iq4, kvals, grad_out.dtype)
        return grad_out @ w, None, None


class Inkling2FullLayerWithResMoE(nn.Module):
    """Exact frozen Inkling-2-Mini physical layer ip in [0..23] with optional IQ4_NL resident MoE
    weights (`--quant-base`), optional blk.0 (no attn_res_query), and optional post-ffn_post_conv ResidualMoE."""

    def __init__(
        self,
        kv: dict,
        tensors: dict,
        layer_idx: int,
        device: torch.device,
        dtype=torch.float16,
        res_moe_experts: int = 0,
        res_moe_ff: int = 512,
        res_moe_topk: int = 2,
        res_moe_scale: float = 1.0,
        use_grouped_mm: bool = False,
        use_grouped_mm_res: bool = False,
    ):
        super().__init__()
        self.ip = layer_idx
        self.dev = device
        self.compute_dtype = dtype
        self.use_grouped_mm = bool(use_grouped_mm)
        pfx = f"blk.{layer_idx}."
        arch = kv.get("general.architecture", "inkling2_loop")
        apfx = arch + "."

        def _first_int(key, default):
            v = kv.get(apfx + key, default)
            if isinstance(v, list):
                return int(v[layer_idx]) if len(v) > layer_idx else (int(v[-1]) if v else int(default))
            return int(v)

        self.H = _first_int("embedding_length", 2304)
        self.n_head = _first_int("attention.head_count", 24)
        self.n_kv = _first_int("attention.head_count_kv", 8)
        self.head_dim = _first_int("attention.key_length", 128)
        self.n_rel = _first_int("attention.relative_length", 16)
        self.attn_res_block_size = int(kv.get(apfx + "attn_res.block_size", 6))
        self.qk_clip = float(kv.get(apfx + "attention.qk_clip", 22.627417))
        self.rel_clip = float(kv.get(apfx + "attention.relative_clip", 8.0))
        self.log_floor = float(kv.get(apfx + "attention.log_scale_floor", 8192))
        self.log_alpha = float(kv.get(apfx + "attention.log_scale_alpha", 0.1))
        self.n_expert = _first_int("expert_count", 128)
        self.n_expert_used = _first_int("expert_used_count", 8)
        self.ff_exp = _first_int("expert_feed_forward_length", 1152)
        self.situ_beta = float(kv.get(apfx + "activation.situ_beta", 4.0))
        self.situ_lb = float(kv.get(apfx + "activation.situ_linear_beta", 25.0))
        self.exp_scale = float(kv.get(apfx + "expert_weights_scale", 8.0))
        self.rms_eps = float(kv.get(apfx + "attention.layer_norm_rms_epsilon", 1e-6))
        self.is_swa = (pfx + "attn_norm.weight") in tensors
        self.has_attn_res_q = (pfx + "attn_res_query.weight") in tensors

        def reg(name, t, dt=dtype):
            if t.device == device and t.dtype == dt:
                self.register_buffer(name, t)
            else:
                self.register_buffer(name, t.to(device=device, dtype=dt))

        if self.is_swa:
            if self.has_attn_res_q:
                reg("attn_res_q", tensors[pfx + "attn_res_query.weight"].reshape(self.H), torch.float32)
            reg("attn_norm", tensors[pfx + "attn_norm.weight"], torch.float32)
        else:
            if self.has_attn_res_q:
                reg("attn_res_q", tensors[pfx + "attn_res_query.weight"].reshape(3, self.H), torch.float32)
            reg("q_norm", tensors[pfx + "attn_q_inp_norm.weight"], torch.float32)
            reg("k_norm", tensors[pfx + "attn_k_inp_norm.weight"], torch.float32)
            reg("v_norm", tensors[pfx + "attn_v_inp_norm.weight"], torch.float32)
            reg("wk_dyn", tensors[pfx + "attn_k_conv_proj.weight"])
            reg("wv_dyn", tensors[pfx + "attn_v_conv_proj.weight"])

        reg("ffn_res_q", tensors[pfx + "ffn_res_query.weight"].reshape(self.H), torch.float32)
        reg("ffn_norm", tensors[pfx + "ffn_norm.weight"], torch.float32)

        reg("wq", tensors[pfx + "attn_q.weight"])
        reg("wk", tensors[pfx + "attn_k.weight"])
        reg("wv", tensors[pfx + "attn_v.weight"])
        reg("wo", tensors[pfx + "attn_output.weight"])
        reg("wgate", tensors[pfx + "attn_gate.weight"])
        reg("wrel", tensors[pfx + "attn_rel.weight"])
        reg("wsink", tensors[pfx + "attn_sink_proj.weight"])

        reg("q_clip_w", tensors[pfx + "attn_q_clip.weight"].reshape(self.n_head, self.head_dim), torch.float32)
        reg("rel_clip_w", tensors[pfx + "attn_rel_clip.weight"].reshape(self.n_head, self.n_rel), torch.float32)
        reg("rel_bias", tensors[pfx + "attn_rel_bias.weight"], torch.float32)
        reg("k_conv", tensors[pfx + "attn_k_conv.weight"], torch.float32)
        reg("v_conv", tensors[pfx + "attn_v_conv.weight"], torch.float32)
        reg("attn_pconv", tensors[pfx + "attn_post_conv.weight"], torch.float32)
        reg("ffn_pconv", tensors[pfx + "ffn_post_conv.weight"], torch.float32)

        reg("router_w", tensors[pfx + "ffn_gate_inp.weight"], torch.float32)
        exp_b = tensors.get(pfx + "exp_probs_b.bias", torch.zeros(self.n_expert, device=device))
        reg("exp_bias", exp_b, torch.float32)

        gu_t = tensors[pfx + "ffn_gate_up_exps.weight"]
        dn_t = tensors[pfx + "ffn_down_exps.weight"]
        if gu_t.dtype == torch.uint8:
            self.quant_exps = True
            self.register_buffer("gu_exps_iq4", gu_t.to(device=device))
            self.register_buffer("dn_exps_iq4", dn_t.to(device=device))
            self.register_buffer(
                "iq4_kvals",
                torch.tensor(
                    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                    device=device,
                    dtype=torch.float32,
                ),
            )
            self.gu_exps = None
            self.dn_exps = None
        else:
            self.quant_exps = False
            reg("gu_exps", gu_t)
            reg("dn_exps", dn_t)
            self.gu_exps_iq4 = None
            self.dn_exps_iq4 = None

        self.has_loop_ctrl = (pfx + "loop_msg_query.weight") in tensors
        if self.has_loop_ctrl:
            reg("msg_query", tensors[pfx + "loop_msg_query.weight"].reshape(4, self.H), torch.float32)
            for c, cname in enumerate(("q", "k", "v", "ffn")):
                cpfx = f"{pfx}loop_{cname}_ctrl_"
                reg(f"ctrl_down_{c}", tensors[cpfx + "down.weight"], torch.float32)
                reg(f"ctrl_gain_{c}", tensors[cpfx + "gain.weight"], torch.float32)
                reg(f"ctrl_forg_{c}", tensors[cpfx + "forget.weight"], torch.float32)

        self.res_moe_enabled = True
        if res_moe_experts > 0:
            self.res_moe = Inkling2ResidualMoELayer(
                hidden_size=self.H,
                intermediate_size=res_moe_ff,
                n_experts=res_moe_experts,
                top_k=res_moe_topk,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_lb,
                scale=res_moe_scale,
                device=device,
                use_grouped_mm=use_grouped_mm_res,
            )
        else:
            self.res_moe = None

    def _depth_mix(self, blocks: torch.Tensor, cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        states = torch.cat([blocks, cur.unsqueeze(2)], dim=2)
        inv_rms = torch.rsqrt(states.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        st_norm = states * inv_rms
        q = query.unsqueeze(0) if query.dim() == 1 else query
        scores = torch.einsum("bsnh,qh->bsqn", st_norm, q) * (1.0 / math.sqrt(float(self.H)))
        w = torch.softmax(scores, dim=-1)
        out = torch.einsum("bsqn,bsnh->bsqh", w, st_norm)
        return out.squeeze(2) if query.dim() == 1 else out

    def _apply_ctrl(self, cur: torch.Tensor, msg: torch.Tensor, c: int) -> torch.Tensor:
        a = cur * torch.rsqrt(cur.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        b = msg * torch.rsqrt(msg.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        cat_in = torch.cat([a, b], dim=-1)
        hid = F.linear(cat_in, getattr(self, f"ctrl_down_{c}"))
        g = torch.tanh(F.linear(hid, getattr(self, f"ctrl_gain_{c}")))
        f = torch.tanh(F.linear(hid, getattr(self, f"ctrl_forg_{c}")))
        return (cur - f * cur) + g * msg

    def _shortconv(self, x: torch.Tensor, w: torch.Tensor, dyn: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, C = x.shape
        x_pad = F.pad(x, (0, 0, 3, 0))
        s0 = x_pad[:, 0:S, :]
        s1 = x_pad[:, 1 : S + 1, :]
        s2 = x_pad[:, 2 : S + 2, :]
        xt = x_pad[:, 3 : S + 3, :]
        acc = s0 * w[:, 0] + s1 * w[:, 1] + s2 * w[:, 2] + xt * w[:, 3]
        if dyn is not None:
            hd = C // self.n_kv
            d_exp = dyn.unsqueeze(3).expand(B, S, self.n_kv, hd, 4).reshape(B, S, C, 4)
            acc = acc + d_exp[..., 0] * xt + d_exp[..., 1] * s2 + d_exp[..., 2] * s1 + d_exp[..., 3] * s0
            inv_scale = 1.0 / 3.0
        else:
            inv_scale = 1.0 / math.sqrt(5.0)
        return (xt + acc) * inv_scale

    def _l2_clip(self, x: torch.Tensor, scale_w: Optional[torch.Tensor], thresh: float, apply_tau: bool) -> torch.Tensor:
        xf = x.float()
        if scale_w is not None:
            xf = xf * scale_w[None, None, :, :]
        norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True)) + 1e-6
        mul = torch.clamp(thresh / norm, max=1.0)
        if apply_tau:
            S = x.shape[1]
            pos = torch.arange(1, S + 1, device=x.device, dtype=torch.float32)
            tau = 1.0 + self.log_alpha * torch.log(torch.clamp(pos / self.log_floor, min=1.0))
            mul = mul * tau[None, :, None, None]
        return xf * mul

    def forward(
        self,
        h: torch.Tensor,
        blocks: Optional[torch.Tensor],
        bank: Optional[torch.Tensor] = None,
        bank_out: Optional[torch.Tensor] = None,
    ):
        B, S, H = h.shape
        dt = self.wq.dtype
        inp_sa = h

        has_messages = (bank is not None and bank_out is not None and self.has_loop_ctrl)
        if has_messages:
            messages = self._depth_mix(bank, bank_out, self.msg_query)
        else:
            messages = None

        if self.is_swa:
            mixed1 = self._depth_mix(blocks, h, self.attn_res_q) if (self.has_attn_res_q and blocks is not None) else h
            if has_messages:
                inp_q = self._apply_ctrl(mixed1, messages[:, :, 0, :], 0)
                inp_k = self._apply_ctrl(mixed1, messages[:, :, 1, :], 1)
                inp_v = self._apply_ctrl(mixed1, messages[:, :, 2, :], 2)
                nq = rmsnorm(inp_q, self.attn_norm, self.rms_eps).to(dt)
                nk = rmsnorm(inp_k, self.attn_norm, self.rms_eps).to(dt)
                nv = rmsnorm(inp_v, self.attn_norm, self.rms_eps).to(dt)
            else:
                nq = nk = nv = rmsnorm(mixed1, self.attn_norm, self.rms_eps).to(dt)
            k_dyn = v_dyn = None
        else:
            if self.has_attn_res_q and blocks is not None:
                mixed3 = self._depth_mix(blocks, h, self.attn_res_q)
                inp_q, inp_k, inp_v = mixed3[:, :, 0, :], mixed3[:, :, 1, :], mixed3[:, :, 2, :]
            else:
                inp_q = inp_k = inp_v = h
            if has_messages:
                inp_q = self._apply_ctrl(inp_q, messages[:, :, 0, :], 0)
                inp_k = self._apply_ctrl(inp_k, messages[:, :, 1, :], 1)
                inp_v = self._apply_ctrl(inp_v, messages[:, :, 2, :], 2)
            nq = rmsnorm(inp_q, self.q_norm, self.rms_eps).to(dt)
            nk = rmsnorm(inp_k, self.k_norm, self.rms_eps).to(dt)
            nv = rmsnorm(inp_v, self.v_norm, self.rms_eps).to(dt)
            k_dyn = F.linear(nk, self.wk_dyn).float().view(B, S, self.n_kv, 4)
            v_dyn = F.linear(nv, self.wv_dyn).float().view(B, S, self.n_kv, 4)

        q = F.linear(nq, self.wq).float().view(B, S, self.n_head, self.head_dim)
        k_raw = F.linear(nk, self.wk).float()
        v_raw = F.linear(nv, self.wv).float()
        r = F.linear(nq, self.wrel).float().view(B, S, self.n_head, self.n_rel)
        sinks = F.linear(nq, self.wsink).float()
        attn_gate = F.linear(nq, self.wgate).float()

        k = self._shortconv(k_raw, self.k_conv, k_dyn).view(B, S, self.n_kv, self.head_dim)
        v = self._shortconv(v_raw, self.v_conv, v_dyn).view(B, S, self.n_kv, self.head_dim)

        q = self._l2_clip(q, self.q_clip_w, self.qk_clip, apply_tau=(not self.is_swa))
        k = self._l2_clip(k, None, self.qk_clip, apply_tau=False)
        v = v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        r = self._l2_clip(r, self.rel_clip_w, self.rel_clip, apply_tau=(not self.is_swa))

        gqa = self.n_head // self.n_kv
        k_exp = k.unsqueeze(3).expand(B, S, self.n_kv, gqa, self.head_dim).reshape(B, S, self.n_head, self.head_dim)
        v_exp = v.unsqueeze(3).expand(B, S, self.n_kv, gqa, self.head_dim).reshape(B, S, self.n_head, self.head_dim)
        scores = torch.einsum("bshd,bthd->bhst", q, k_exp) * (1.0 / math.sqrt(float(self.head_dim)))

        rb_all = torch.einsum("bshr,dr->bhsd", r, self.rel_bias[:S]) - sinks.permute(0, 2, 1).unsqueeze(-1)
        s_idx = torch.arange(S, device=h.device)[:, None]
        t_idx = torch.arange(S, device=h.device)[None, :]
        dist = (s_idx - t_idx).clamp(min=0)
        rel_mat = rb_all.gather(-1, dist[None, None, :, :].expand(B, self.n_head, S, S))
        scores = scores + rel_mat
        causal = t_idx > s_idx
        scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))

        sink_col = torch.zeros(B, self.n_head, S, 1, device=h.device, dtype=scores.dtype)
        probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :S]
        attn_out = torch.einsum("bhst,bthd->bshd", probs, v_exp).reshape(B, S, self.n_head * self.head_dim)
        attn_out_g = (attn_out * torch.sigmoid(attn_gate)).to(dt)
        wo_raw = F.linear(attn_out_g, self.wo).float()

        if self.ip % self.attn_res_block_size == 0:
            h = self._shortconv(wo_raw, self.attn_pconv, None)
            if blocks is None:
                blocks = inp_sa.unsqueeze(2)
            else:
                blocks = torch.cat([blocks, inp_sa.unsqueeze(2)], dim=2)
        else:
            h = inp_sa + self._shortconv(wo_raw, self.attn_pconv, None)

        # FFN Depth Mix + Loop Control + RMSNorm
        ffn_x = self._depth_mix(blocks, h, self.ffn_res_q)
        if has_messages:
            ffn_x = self._apply_ctrl(ffn_x, messages[:, :, 3, :], 3)
        xn2 = rmsnorm(ffn_x, self.ffn_norm, self.rms_eps)
        xn2_flat = xn2.reshape(-1, H)
        xn2_dt = xn2_flat.to(dt)

        # Frozen base 128-expert MoE
        rlogits = F.linear(xn2_flat, self.router_w)
        p = torch.sigmoid(rlogits)
        s = p + self.exp_bias.unsqueeze(0)
        _, top_ids = s.topk(self.n_expert_used, dim=-1)
        top_w = torch.gather(p, 1, top_ids)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)) * self.exp_scale

        flat_tok = torch.arange(xn2_flat.shape[0], device=h.device).unsqueeze(1).expand_as(top_ids).reshape(-1)
        flat_exp = top_ids.reshape(-1)
        flat_w = top_w.reshape(-1)
        order = torch.argsort(flat_exp)
        s_tok, s_exp, s_w = flat_tok[order], flat_exp[order], flat_w[order]
        routed_acc = torch.zeros_like(xn2_flat)
        ff = self.ff_exp

        if self.use_grouped_mm and (not self.quant_exps) and h.is_cuda:
            counts = torch.bincount(s_exp, minlength=self.n_expert)
            offs = counts.cumsum(0, dtype=torch.int32)
            x_sorted = xn2_flat[s_tok].to(torch.bfloat16)
            gu_w = self.gu_exps if self.gu_exps.dtype == torch.bfloat16 else self.gu_exps.to(torch.bfloat16)
            dn_w = self.dn_exps if self.dn_exps.dtype == torch.bfloat16 else self.dn_exps.to(torch.bfloat16)
            gu = torch._grouped_mm(x_sorted, gu_w.transpose(1, 2), offs=offs).float()
            g_e, u_e = gu[:, :ff], gu[:, ff:]
            act = (self.situ_beta * torch.tanh(g_e / self.situ_beta) * torch.sigmoid(g_e)) * (
                self.situ_lb * torch.tanh(u_e / self.situ_lb)
            )
            d_e = torch._grouped_mm(act.to(torch.bfloat16), dn_w.transpose(1, 2), offs=offs).float()
            routed_acc.index_add_(0, s_tok, d_e * s_w.unsqueeze(-1))
        elif self.quant_exps:
            uniq_e, counts = torch.unique_consecutive(s_exp, return_counts=True)
            offsets = torch.cat([torch.zeros(1, device=h.device, dtype=counts.dtype), counts.cumsum(0)])
            uniq_e_list = uniq_e.tolist()
            offsets_list = offsets.tolist()
            for idx, e_id in enumerate(uniq_e_list):
                st, en = offsets_list[idx], offsets_list[idx + 1]
                t_idx_e = s_tok[st:en]
                x_e = xn2_dt[t_idx_e]
                gu = _Iq4LinearFn.apply(x_e, self.gu_exps_iq4[e_id], self.iq4_kvals).float()
                g_e, u_e = gu[:, :ff], gu[:, ff:]
                act = (self.situ_beta * torch.tanh(g_e / self.situ_beta) * torch.sigmoid(g_e)) * (
                    self.situ_lb * torch.tanh(u_e / self.situ_lb)
                )
                d_e = _Iq4LinearFn.apply(act.to(dt), self.dn_exps_iq4[e_id], self.iq4_kvals).float()
                routed_acc.index_add_(0, t_idx_e, d_e * s_w[st:en].unsqueeze(-1))
        else:
            uniq_e, counts = torch.unique_consecutive(s_exp, return_counts=True)
            offsets = torch.cat([torch.zeros(1, device=h.device, dtype=counts.dtype), counts.cumsum(0)])
            uniq_e_list = uniq_e.tolist()
            offsets_list = offsets.tolist()
            for idx, e_id in enumerate(uniq_e_list):
                st, en = offsets_list[idx], offsets_list[idx + 1]
                t_idx_e = s_tok[st:en]
                x_e = xn2_dt[t_idx_e]
                gu = F.linear(x_e, self.gu_exps[e_id]).float()
                g_e, u_e = gu[:, :ff], gu[:, ff:]
                act = (self.situ_beta * torch.tanh(g_e / self.situ_beta) * torch.sigmoid(g_e)) * (
                    self.situ_lb * torch.tanh(u_e / self.situ_lb)
                )
                d_e = F.linear(act.to(dt), self.dn_exps[e_id]).float()
                routed_acc.index_add_(0, t_idx_e, d_e * s_w[st:en].unsqueeze(-1))

        moe_raw = routed_acc.view(B, S, H)
        h = h + self._shortconv(moe_raw, self.ffn_pconv, None)

        # Additive ResidualMoEBank AFTER ffn_post_conv (exact match to inkling2_loop.cu!)
        if self.res_moe is not None and self.res_moe_enabled:
            res_delta, aux_loss = self.res_moe(xn2)
            h = h + res_delta
            return h, blocks, aux_loss

        return h, blocks, None


# ---------------------------------------------------------------------------
# 5. FrozenPrefixNoGrad (L0..5) + Flexible Multi-GPU Inkling2ResMoETail
# ---------------------------------------------------------------------------

class FrozenPrefixNoGrad(nn.Module):
    """Frozen token_embd + token_embd_norm + blk.0..5 running strictly under torch.no_grad()."""

    def __init__(self, kv: dict, tensors: dict, device: torch.device, dtype=torch.float16, use_grouped_mm: bool = False):
        super().__init__()
        arch = kv.get("general.architecture", "inkling2_loop")
        apfx = arch + "."
        self.dev = device
        self.core_start = int(kv.get(apfx + "loop.start", 6))
        self.rms_eps = float(kv.get(apfx + "attention.layer_norm_rms_epsilon", 1e-6))
        self.n_vocab_unpadded = int(kv.get(apfx + "vocab_size_unpadded", 200058))

        self.register_buffer(
            "tok_embd",
            tensors["token_embd.weight"][: self.n_vocab_unpadded].to(device=device, dtype=dtype),
        )
        self.register_buffer(
            "tok_norm",
            tensors["token_embd_norm.weight"].to(device=device, dtype=torch.float32),
        )
        self.layers = nn.ModuleDict()
        for ip in range(self.core_start):
            self.layers[str(ip)] = Inkling2FullLayerWithResMoE(
                kv, tensors, ip, device=device, dtype=dtype, res_moe_experts=0, use_grouped_mm=use_grouped_mm
            )

    @torch.no_grad()
    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """token_ids: [B, S] int32/int64 -> (h_prelude [B, S, H] fp32, blocks_pre [B, S, 1, H] fp32)."""
        t = token_ids.to(device=self.dev, dtype=torch.long)
        x = F.embedding(t, self.tok_embd).float()
        h = rmsnorm(x, self.tok_norm, self.rms_eps)
        blocks = None
        for ip in range(self.core_start):
            h, blocks, _ = self.layers[str(ip)](h, blocks, None, None)
        return h, blocks


def build_layer_device_map(
    n_gpu: int,
    live_prefix: bool,
    layer_splits: str = "",
) -> Tuple[torch.device, Dict[int, torch.device], torch.device]:
    """Compute (dev_prefix, layer_dev[0..23], dev_head) for 2, 3, or 4+ visible GPUs."""
    devs = [torch.device(f"cuda:{i}") for i in range(n_gpu)]
    if layer_splits:
        cuts = [int(x) for x in layer_splits.split(",") if x.strip()]
        assert len(cuts) == n_gpu - 1, f"--layer-splits must have {n_gpu - 1} cut points for {n_gpu} GPUs"
        bounds = [0] + cuts + [24]
        ldev = {}
        for gi in range(n_gpu):
            for ip in range(bounds[gi], bounds[gi + 1]):
                ldev[ip] = devs[gi]
        return ldev[0], ldev, ldev[23]

    if not live_prefix:
        # Phase 0 offline RKCE 3-GPU layout: [6..11]->0, [12..17]->1, [18..23]->2 (or 2-GPU: [6..14]->0, [15..23]->1)
        ldev = {}
        if n_gpu >= 3:
            for ip in range(6, 12): ldev[ip] = devs[0]
            for ip in range(12, 18): ldev[ip] = devs[1]
            for ip in range(18, 24): ldev[ip] = devs[2]
            return devs[0], ldev, devs[2]
        elif n_gpu == 2:
            for ip in range(6, 15): ldev[ip] = devs[0]
            for ip in range(15, 24): ldev[ip] = devs[1]
            return devs[0], ldev, devs[1]
        else:
            for ip in range(6, 24): ldev[ip] = devs[0]
            return devs[0], ldev, devs[0]

    # Live-prefix mode (includes blk.0..5!)
    ldev = {}
    if n_gpu >= 4:
        # 4-GPU Phase 1 layout (RTX 3090 24GB + 3x V100 32GB):
        # cuda:0 (3090): 0..5 (no_grad, ~13.1GB FP16)
        # cuda:1 (V100): L5 + 6..10 (5 ResMoE layers, ~23GB FP16)
        # cuda:2 (V100): 11..15 (5 ResMoE layers, ~23GB FP16)
        # cuda:3 (V100): 16..23 (2 ResMoE + 6 postlude + L22 + lm_head, ~25GB FP16)
        for ip in range(0, 6): ldev[ip] = devs[0]
        for ip in range(6, 11): ldev[ip] = devs[1]
        for ip in range(11, 16): ldev[ip] = devs[2]
        for ip in range(16, 24): ldev[ip] = devs[3]
        return devs[0], ldev, devs[3]
    elif n_gpu == 3:
        for ip in range(0, 12): ldev[ip] = devs[0]
        for ip in range(12, 18): ldev[ip] = devs[1]
        for ip in range(18, 24): ldev[ip] = devs[2]
        return devs[0], ldev, devs[2]
    elif n_gpu == 2:
        # 2-GPU smoke layout (e.g. GPU 4 RTX 3090 24GB + GPU 1 V100 32GB):
        # cuda:0 (24GB): 0..5 (no_grad) + L5 + 6..10 (5 ResMoE layers)
        # cuda:1 (32GB): 11..17 (7 ResMoE layers) + 18..23 + L22 + head
        for ip in range(0, 11): ldev[ip] = devs[0]
        for ip in range(11, 24): ldev[ip] = devs[1]
        return devs[0], ldev, devs[1]
    else:
        for ip in range(0, 24): ldev[ip] = devs[0]
        return devs[0], ldev, devs[0]


class Inkling2ResMoETail(nn.Module):
    """Flexible multi-GPU Inkling-2-Mini Looped Tail (L6..17x3 + L18..23 + optional L22 hook + lm_head)."""

    def __init__(
        self,
        kv: dict,
        tensors: dict,
        layer_dev: Dict[int, torch.device],
        dev_head: torch.device,
        res_moe_experts: int = 16,
        res_moe_ff: int = 512,
        res_moe_topk: int = 2,
        res_moe_scale: float = 1.0,
        dtype=torch.float16,
        use_grouped_mm: bool = False,
        use_grouped_mm_res: bool = False,
    ):
        super().__init__()
        arch = kv.get("general.architecture", "inkling2_loop")
        apfx = arch + "."
        self.H = int(kv.get(apfx + "embedding_length", 2304))
        self.core_start = int(kv.get(apfx + "loop.start", 6))
        self.core_end = int(kv.get(apfx + "loop.end", 18))
        self.n_passes = int(kv.get(apfx + "loop.count", 3))
        self.attn_res_block_size = int(kv.get(apfx + "attn_res.block_size", 6))
        self.logit_softcap = float(kv.get(apfx + "final_logit_softcapping", 30.0))
        self.n_vocab_unpadded = int(kv.get(apfx + "vocab_size_unpadded", 200058))
        self.rms_eps = float(kv.get(apfx + "attention.layer_norm_rms_epsilon", 1e-6))
        self.res_moe_experts = res_moe_experts
        self.res_moe_ff = res_moe_ff
        self.res_moe_topk = res_moe_topk
        self.res_moe_scale = res_moe_scale

        self.layer_dev = dict(layer_dev)
        self.dev_head = dev_head
        self.dev_l5 = layer_dev[self.core_start]
        self.dev_l22 = layer_dev[22]

        self.layers = nn.ModuleDict()
        for ip in range(self.core_start, 24):
            n_exp = res_moe_experts if (self.core_start <= ip < self.core_end) else 0
            self.layers[str(ip)] = Inkling2FullLayerWithResMoE(
                kv,
                tensors,
                ip,
                device=layer_dev[ip],
                dtype=dtype,
                res_moe_experts=n_exp,
                res_moe_ff=res_moe_ff,
                res_moe_topk=res_moe_topk,
                res_moe_scale=res_moe_scale,
                use_grouped_mm=use_grouped_mm,
                use_grouped_mm_res=use_grouped_mm_res,
            )

        self.register_buffer(
            "out_res_q",
            tensors["output_res_query.weight"].reshape(self.H).to(device=dev_head, dtype=torch.float32),
        )
        self.register_buffer(
            "out_norm",
            tensors["output_norm.weight"].to(device=dev_head, dtype=torch.float32),
        )
        self.register_buffer(
            "lm_head",
            tensors["output.weight"][: self.n_vocab_unpadded].to(device=dev_head, dtype=dtype),
        )

    def set_res_moe_enabled(self, enabled: bool) -> None:
        for ip in range(self.core_start, self.core_end):
            self.layers[str(ip)].res_moe_enabled = enabled

    def res_moe_parameters(self) -> List[nn.Parameter]:
        params = []
        for ip in range(self.core_start, self.core_end):
            rm = self.layers[str(ip)].res_moe
            if rm is not None:
                params.extend(rm.parameters())
        return params

    def reset_router_usage(self) -> None:
        for ip in range(self.core_start, self.core_end):
            rm = self.layers[str(ip)].res_moe
            if rm is not None:
                rm.reset_usage()

    def router_usage_summary(self) -> Dict[str, float]:
        entropies, min_fracs, max_fracs = [], [], []
        for ip in range(self.core_start, self.core_end):
            rm = self.layers[str(ip)].res_moe
            if rm is None:
                continue
            c = rm.usage_counts
            tot = c.sum().item()
            if tot <= 0:
                continue
            p = (c / tot).cpu().numpy()
            ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / math.log(self.res_moe_experts))
            entropies.append(ent)
            min_fracs.append(float(p.min()))
            max_fracs.append(float(p.max()))
        if not entropies:
            return {"norm_entropy": 0.0, "min_frac": 0.0, "max_frac": 0.0}
        return {
            "norm_entropy": float(np.mean(entropies)),
            "min_frac": float(np.min(min_fracs)),
            "max_frac": float(np.max(max_fracs)),
        }

    def res_moe_state_cpu(self) -> Dict[int, Dict[str, torch.Tensor]]:
        out = {}
        for ip in range(self.core_start, self.core_end):
            rm = self.layers[str(ip)].res_moe
            if rm is not None:
                out[ip] = {
                    "gate_inp": rm.res_ffn_gate_inp.detach().cpu().clone(),
                    "gate_up_exps": rm.res_ffn_gate_up_exps.detach().cpu().clone(),
                    "down_exps": rm.res_ffn_down_exps.detach().cpu().clone(),
                }
        return out

    def load_res_moe_state_cpu(self, state: Dict[int, Dict[str, torch.Tensor]]) -> None:
        with torch.no_grad():
            for ip, sd in state.items():
                rm = self.layers[str(ip)].res_moe
                if rm is not None:
                    rm.res_ffn_gate_inp.copy_(sd["gate_inp"].to(rm.res_ffn_gate_inp.device))
                    rm.res_ffn_gate_up_exps.copy_(sd["gate_up_exps"].to(rm.res_ffn_gate_up_exps.device))
                    rm.res_ffn_down_exps.copy_(sd["down_exps"].to(rm.res_ffn_down_exps.device))

    def _run_layer(self, ip: int, h, blocks, bank, bank_out, use_ckpt: bool):
        L = self.layers[str(ip)]
        d = L.dev
        if h.device != d:
            h = h.to(d)
        if blocks.device != d:
            blocks = blocks.to(d)
        if bank is not None and bank.device != d:
            bank = bank.to(d)
        if bank_out is not None and bank_out.device != d:
            bank_out = bank_out.to(d)

        active_res = (L.res_moe is not None and L.res_moe_enabled)
        if use_ckpt and (h.requires_grad or active_res):
            if active_res:
                if bank is None:
                    return torch.utils.checkpoint.checkpoint(
                        lambda _h, _b: L(_h, _b, None, None),
                        h, blocks, use_reentrant=False,
                    )
                return torch.utils.checkpoint.checkpoint(
                    lambda _h, _b, _bk, _bo: L(_h, _b, _bk, _bo),
                    h, blocks, bank, bank_out, use_reentrant=False,
                )
            else:
                if bank is None:
                    h2, b2 = torch.utils.checkpoint.checkpoint(
                        lambda _h, _b: L(_h, _b, None, None)[:2],
                        h, blocks, use_reentrant=False,
                    )
                else:
                    h2, b2 = torch.utils.checkpoint.checkpoint(
                        lambda _h, _b, _bk, _bo: L(_h, _b, _bk, _bo)[:2],
                        h, blocks, bank, bank_out, use_reentrant=False,
                    )
                return h2, b2, None
        return L(h, blocks, bank, bank_out)

    def forward_hidden(
        self,
        h_prelude: torch.Tensor,
        blocks_pre: torch.Tensor,
        use_ckpt: bool = True,
        l22_hook_fn=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_pre_blk = self.core_start // self.attn_res_block_size  # 1
        n_bank = (self.core_end - self.core_start) // self.attn_res_block_size - 1  # 1
        bank_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
        cur = h_prelude
        blocks = blocks_pre
        aux_list: List[torch.Tensor] = []

        for p in range(self.n_passes):
            if p > 0:
                bank_src = blocks[:, :, n_pre_blk + 1 : n_pre_blk + 1 + n_bank, :]
                bank_out_src = cur
                bank_cache = {bank_src.device: (bank_src, bank_out_src)}
                cur = h_prelude
                blocks = blocks_pre
            for ip in range(self.core_start, self.core_end):
                if p > 0:
                    d = self.layer_dev[ip]
                    if d not in bank_cache:
                        bank_cache[d] = (bank_src.to(d), bank_out_src.to(d))
                    bk, bo = bank_cache[d]
                else:
                    bk = bo = None
                cur, blocks, aux = self._run_layer(ip, cur, blocks, bk, bo, use_ckpt)
                if aux is not None:
                    aux_list.append(aux.to(self.dev_head))

        for ip in range(self.core_end, 24):
            cur, blocks, _ = self._run_layer(ip, cur, blocks, None, None, use_ckpt)
            if ip == 22 and l22_hook_fn is not None:
                cur = l22_hook_fn(cur)

        L23 = self.layers["23"]
        if cur.device != self.dev_head:
            cur = cur.to(self.dev_head)
        if blocks.device != self.dev_head:
            blocks = blocks.to(self.dev_head)
        h_mixed = L23._depth_mix(blocks, cur, self.out_res_q)
        x_out = rmsnorm(h_mixed, self.out_norm, self.rms_eps).to(self.lm_head.dtype)
        if aux_list:
            aux_mean = torch.stack(aux_list).mean()
        else:
            aux_mean = torch.zeros((), device=self.dev_head, dtype=torch.float32)
        return h_mixed, x_out, aux_mean

    def project_logits(self, x_out: torch.Tensor) -> torch.Tensor:
        logits = F.linear(x_out.to(self.lm_head.dtype), self.lm_head).float()
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits

    @torch.no_grad()
    def compute_ref_topk(self, x_out: torch.Tensor, k: int = 32, chunk_tokens: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact BASE top-K (idx [B,S,K] int32, probs [B,S,K] fp16) in memory-lean chunks."""
        B, S, H = x_out.shape
        xf = x_out.reshape(-1, H)
        n = xf.shape[0]
        idxs, probs = [], []
        for s in range(0, n, chunk_tokens):
            e = min(n, s + chunk_tokens)
            lg = self.project_logits(xf[s:e])
            pr = torch.softmax(lg, dim=-1)
            tp, ti = torch.topk(pr, k=k, dim=-1)
            idxs.append(ti.to(torch.int32))
            probs.append(tp.to(torch.float16))
        return torch.cat(idxs, dim=0).view(B, S, k), torch.cat(probs, dim=0).view(B, S, k)

    def chunked_ce_kl_loss(
        self,
        x_out: torch.Tensor,
        y: torch.Tensor,
        ref_topk_idx: Optional[torch.Tensor] = None,
        ref_topk_probs: Optional[torch.Tensor] = None,
        kl_beta: float = 0.0,
        surprisal_alpha: float = 1.5,
        surprisal_thresh: float = 1.5,
        chunk_tokens: int = 128,
        ce_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, float, float]:
        vm = y >= 0
        x_v = x_out[vm]
        y_v = y[vm]
        idx_v = ref_topk_idx[vm] if ref_topk_idx is not None else None
        prb_v = ref_topk_probs[vm] if ref_topk_probs is not None else None
        n_v = x_v.shape[0]

        def _chunk_fn(xc, yc, ic, pc):
            lg = self.project_logits(xc)
            ce = F.cross_entropy(lg, yc, reduction="none")
            if ic is not None and kl_beta > 0.0:
                kl = exact_tail_topk_kl_loss(lg, ic.long(), pc.float())
            else:
                kl = torch.zeros_like(ce)
            return ce, kl

        ce_chunks, kl_chunks = [], []
        for s in range(0, n_v, chunk_tokens):
            e = min(n_v, s + chunk_tokens)
            xc = x_v[s:e]
            yc = y_v[s:e]
            ic = idx_v[s:e] if idx_v is not None else None
            pc = prb_v[s:e] if prb_v is not None else None
            if x_v.requires_grad:
                if ic is not None:
                    ce_c, kl_c = torch.utils.checkpoint.checkpoint(
                        _chunk_fn, xc, yc, ic, pc, use_reentrant=False
                    )
                else:
                    ce_c, kl_c = torch.utils.checkpoint.checkpoint(
                        lambda _x, _y: _chunk_fn(_x, _y, None, None),
                        xc, yc, use_reentrant=False,
                    )
            else:
                ce_c, kl_c = _chunk_fn(xc, yc, ic, pc)
            ce_chunks.append(ce_c)
            kl_chunks.append(kl_c)

        ce_vec = torch.cat(ce_chunks, dim=0)
        kl_vec = torch.cat(kl_chunks, dim=0)
        with torch.no_grad():
            if surprisal_alpha > 0.0:
                w_surp = 1.0 + surprisal_alpha * torch.sigmoid(ce_vec.detach() - surprisal_thresh)
                w_surp = w_surp / w_surp.mean().clamp(min=1e-6)
            else:
                w_surp = torch.ones_like(ce_vec)
        loss_ce = (ce_vec * w_surp).mean()
        loss_kl = kl_vec.mean()
        total = ce_weight * loss_ce + kl_beta * loss_kl
        return total, float(ce_vec.mean().item()), float(loss_kl.item())

    def chunked_kl_only_loss(
        self,
        x_out: torch.Tensor,
        vm: torch.Tensor,
        ref_topk_idx: torch.Tensor,
        ref_topk_probs: torch.Tensor,
        chunk_tokens: int = 128,
    ) -> torch.Tensor:
        x_v = x_out[vm]
        idx_v = ref_topk_idx[vm]
        prb_v = ref_topk_probs[vm]
        n_v = x_v.shape[0]

        def _chunk_kl(xc, ic, pc):
            lg = self.project_logits(xc)
            return exact_tail_topk_kl_loss(lg, ic.long(), pc.float())

        kl_chunks = []
        for s in range(0, n_v, chunk_tokens):
            e = min(n_v, s + chunk_tokens)
            kl_c = torch.utils.checkpoint.checkpoint(
                _chunk_kl, x_v[s:e], idx_v[s:e], prb_v[s:e], use_reentrant=False
            )
            kl_chunks.append(kl_c)
        return torch.cat(kl_chunks, dim=0).mean()


# ---------------------------------------------------------------------------
# 6. Exporters: GGUF v3 Q8_0 Sidecar + Multi-Hook RKAD v3 (L5 or L5+L22)
# ---------------------------------------------------------------------------

def quantize_q8_0_bytes(arr_f32: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    assert arr.shape[-1] % 32 == 0, f"Last dim {arr.shape[-1]} not divisible by 32"
    flat = arr.reshape(-1, 32)
    nblk = flat.shape[0]
    amax = np.max(np.abs(flat), axis=1)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(flat * inv_d[:, None]), -127, 127).astype(np.int8)

    out = np.empty((nblk, 34), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(nblk, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def export_resmoe_gguf_q8_0(
    out_path: str,
    tail: Inkling2ResMoETail,
    extra_meta: Optional[Dict[str, str]] = None,
) -> None:
    ALIGN = 32
    H = tail.H
    E = tail.res_moe_experts
    I = tail.res_moe_ff
    K = tail.res_moe_topk

    kv_entries = [
        ("general.architecture", 8, "inkling2_resmoe"),
        ("general.alignment", 4, ALIGN),
        ("res_moe.expert_count", 4, E),
        ("res_moe.expert_used_count", 4, K),
        ("res_moe.intermediate_size", 4, I),
        ("res_moe.layer_start", 4, tail.core_start),
        ("res_moe.layer_end", 4, tail.core_end),
    ]
    if extra_meta:
        for k, v in extra_meta.items():
            kv_entries.append((str(k), 8, str(v)))

    tensors_list = []
    for ip in range(tail.core_start, tail.core_end):
        rm = tail.layers[str(ip)].res_moe
        if rm is None:
            continue
        p = f"blk.{ip}."
        g_np = rm.res_ffn_gate_inp.detach().cpu().float().contiguous().numpy()
        gu_np = rm.res_ffn_gate_up_exps.detach().cpu().float().contiguous().numpy()
        dn_np = rm.res_ffn_down_exps.detach().cpu().float().contiguous().numpy()
        assert g_np.shape == (E, H)
        assert gu_np.shape == (E, 2 * I, H)
        assert dn_np.shape == (E, H, I)
        tensors_list.append((p + "res_ffn_gate_inp.weight", [H, E], 0, g_np.tobytes()))
        tensors_list.append((p + "res_ffn_gate_up_exps.weight", [H, 2 * I, E], 8, quantize_q8_0_bytes(gu_np)))
        tensors_list.append((p + "res_ffn_down_exps.weight", [I, H, E], 8, quantize_q8_0_bytes(dn_np)))

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors_list), len(kv_entries)))
        for k, vtype, val in kv_entries:
            f.write(_pack_str(k))
            f.write(struct.pack("<I", vtype))
            if vtype == 8:
                f.write(_pack_str(val))
            elif vtype == 4:
                f.write(struct.pack("<I", int(val)))
            else:
                raise ValueError(f"Unsupported kv type {vtype}")

        cur_off = 0
        offsets = []
        for name, dims, ggml_type, payload in tensors_list:
            f.write(_pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", int(ggml_type), int(cur_off)))
            offsets.append(cur_off)
            cur_off += ((len(payload) + ALIGN - 1) // ALIGN) * ALIGN

        pos = f.tell()
        pad = ((pos + ALIGN - 1) // ALIGN) * ALIGN - pos
        if pad > 0:
            f.write(b"\x00" * pad)
        data_start = f.tell()

        for (_, _, _, payload), rel_off in zip(tensors_list, offsets):
            assert f.tell() - data_start == rel_off
            f.write(payload)
            rem = ((len(payload) + ALIGN - 1) // ALIGN) * ALIGN - len(payload)
            if rem > 0:
                f.write(b"\x00" * rem)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[GGUF Q8_0] Exported {out_path} ({len(tensors_list)} tensors, E={E}, I={I}, k={K}, {sz_mb:.2f} MiB)", flush=True)


def write_rkad_v3_multi(
    out_path: str,
    hooks: List[Tuple[int, int, Optional[np.ndarray], RookeryGatedBridge, float]],
    manifest: dict,
) -> None:
    """Write 1- or multi-hook RKAD v3 file (e.g. L5 alone OR dual-depth L5 + L22!).

    Each hook tuple: (target_layer, src_layer, mu_e_np_or_None, bridge, delta_clip).
    """
    assert hooks, "Need at least 1 hook"
    b0 = hooks[0][3]
    d_eng = int(b0.A_v.shape[1])
    d_host = int(b0.d_host)
    rank_hdr = int(b0.rank)
    m_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"RKAD")
        f.write(struct.pack("<6I", 3, len(hooks), d_eng, d_host, rank_hdr, 0))
        f.write(struct.pack("<I", len(m_bytes)))
        f.write(m_bytes)
        for tgt_l, src_l, mu_e, br, dclip in hooks:
            has_mu = mu_e is not None
            hflags = (
                (1 if has_mu else 0)
                | 2
                | (4 if dclip > 0.0 else 0)
                | (8 if getattr(br, "nonlinear_silu", False) else 0)
                | (16 if getattr(br, "channel_gate", False) else 0)
            )
            f.write(struct.pack("<2if2If", int(tgt_l), int(src_l), float(br.fixed_scale), int(br.rank), int(hflags), float(dclip)))
            if has_mu:
                f.write(mu_e.astype(np.float32).tobytes())
            f.write(br.A_v.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(br.B_v.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(br.A_k.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(br.B_k.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(br.gate_w.detach().cpu().float().contiguous().numpy().tobytes())


# ---------------------------------------------------------------------------
# 7. Fast GPU-Accelerated GGUF Loader (with optional IQ4_NL resident MoE!)
# ---------------------------------------------------------------------------

def load_gguf_subset_gpu(
    gguf_path: str,
    prefixes: Tuple[str, ...],
    exact: Tuple[str, ...],
    dev_fn,
    default_dtype=torch.float16,
    keep_iq4_exps: bool = False,
) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Fast GPU-accelerated GGUF loader (~5-12s).
    When `keep_iq4_exps=True`, keeps frozen base `ffn_{gate_up,down}_exps` in raw IQ4_NL uint8 on GPU (3x less VRAM!).
    """
    def read_str(f):
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def read_val(f, t):
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if t in fmts:
            return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
        if t == 8:
            return read_str(f)
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if cnt > 256:
                for _ in range(cnt):
                    read_val(f, et)
                return None
            return [read_val(f, et) for _ in range(cnt)]
        raise ValueError(t)

    bsize = {0: (1, 4), 1: (1, 2), 30: (1, 2), 6: (32, 22), 8: (32, 34), 12: (256, 144), 14: (256, 210), 20: (32, 18), 40: (64, 36)}
    kvals_cache: Dict[torch.device, torch.Tensor] = {}
    nvfp4_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

    def get_kvals(dev: torch.device) -> torch.Tensor:
        if dev not in kvals_cache:
            kvals_cache[dev] = torch.tensor(
                [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                device=dev,
                dtype=torch.float32,
            )
        return kvals_cache[dev]

    def get_nvfp4_tables(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if dev not in nvfp4_cache:
            # Exact match to llama.cpp ggml_ue4m3_to_fp32 (includes * 0.5f) + kvalues_mxfp4
            ue = np.zeros(256, dtype=np.float32)
            for x in range(256):
                if x == 0 or x == 0x7F:
                    ue[x] = 0.0
                else:
                    exp = (x >> 3) & 0xF
                    man = x & 0x7
                    raw = math.ldexp(float(man), -9) if exp == 0 else math.ldexp(1.0 + float(man) / 8.0, exp - 7)
                    ue[x] = raw * 0.5
            kv_mx = torch.tensor(
                [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                device=dev,
                dtype=torch.float32,
            )
            nvfp4_cache[dev] = (torch.from_numpy(ue).to(dev), kv_mx)
        return nvfp4_cache[dev]

    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF"
        f.read(4)
        nt, nkv = struct.unpack("<QQ", f.read(16))
        kv = {}
        align = 32
        for _ in range(nkv):
            k = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            v = read_val(f, t)
            if k == "general.alignment":
                align = int(v)
            if not k.startswith("tokenizer."):
                kv[k] = v
        tinfo = {}
        for _ in range(nt):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            tt, off = struct.unpack("<IQ", f.read(12))
            tinfo[name] = (dims, tt, off)
        data_off = ((f.tell() + align - 1) // align) * align

        out: Dict[str, torch.Tensor] = {}
        for name, (dims, tt, off) in tinfo.items():
            if not (name in exact or any(name.startswith(p) for p in prefixes)):
                continue
            ne = 1
            for d in dims:
                ne *= d
            bs, nb = bsize[tt]
            nbytes = (ne // bs) * nb
            f.seek(data_off + off)
            raw_bytes = f.read(nbytes)
            shape = list(reversed(dims))
            dev = dev_fn(name)
            keep_f32 = (
                len(shape) == 1
                or "norm" in name
                or "res_query" in name
                or "clip" in name
                or "rel_bias" in name
                or "conv.weight" in name
                or "gate_inp" in name
                or "exp_probs_b" in name
                or "loop_" in name
            )
            tgt_dt = torch.float32 if keep_f32 else default_dtype

            if tt == 20 and keep_iq4_exps and ("ffn_gate_up_exps" in name or "ffn_down_exps" in name):
                # Store raw IQ4_NL uint8 [E, rows, in_dim//32, 18] directly on owning GPU!
                iq4_shape = shape[:-1] + [shape[-1] // 32, 18]
                arr_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).copy().reshape(iq4_shape)
                out[name] = torch.from_numpy(arr_u8).to(dev)
            elif tt == 20:
                nblk = ne // 32
                raw_u8 = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy()).to(dev).view(nblk, 18)
                d_s = raw_u8[:, :2].contiguous().view(torch.float16).float()
                qs = raw_u8[:, 2:18]
                kv_t = get_kvals(dev)
                out_t = torch.empty((nblk, 32), device=dev, dtype=tgt_dt)
                out_t[:, :16] = (kv_t[(qs & 0x0F).long()] * d_s).to(tgt_dt)
                out_t[:, 16:] = (kv_t[(qs >> 4).long()] * d_s).to(tgt_dt)
                out[name] = out_t.reshape(shape)
                del raw_u8, d_s, qs
            elif tt == 8:
                nblk = ne // 32
                raw_u8 = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy()).to(dev).view(nblk, 34)
                d_s = raw_u8[:, :2].contiguous().view(torch.float16).float()
                qs = raw_u8[:, 2:].contiguous().view(torch.int8).float()
                out[name] = (qs * d_s).to(tgt_dt).reshape(shape)
                del raw_u8, d_s, qs
            elif tt == 40:
                # NVFP4: 64 elems / 36 bytes = 4x ue4m3 sub-block scales + 32x packed 4-bit E2M1 nibbles
                nblk = ne // 64
                raw_u8 = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy()).to(dev).view(nblk, 36)
                ue_lut, kv_mx = get_nvfp4_tables(dev)
                d_f32 = ue_lut[raw_u8[:, :4].long()].unsqueeze(-1)  # [nblk, 4, 1]
                qs = raw_u8[:, 4:36].view(nblk, 4, 8)
                out_t = torch.empty((nblk, 4, 16), device=dev, dtype=tgt_dt)
                out_t[:, :, :8] = (kv_mx[(qs & 0x0F).long()] * d_f32).to(tgt_dt)
                out_t[:, :, 8:] = (kv_mx[(qs >> 4).long()] * d_f32).to(tgt_dt)
                out[name] = out_t.reshape(shape)
                del raw_u8, d_f32, qs
            elif tt == 30:
                arr = np.frombuffer(raw_bytes, dtype=np.uint16).copy()
                out[name] = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape).to(device=dev, dtype=tgt_dt)
            elif tt == 0:
                arr = np.frombuffer(raw_bytes, dtype=np.float32).copy()
                out[name] = torch.from_numpy(arr.reshape(shape)).to(device=dev, dtype=tgt_dt)
            elif tt == 1:
                arr = np.frombuffer(raw_bytes, dtype=np.float16).copy()
                out[name] = torch.from_numpy(arr.reshape(shape)).to(device=dev, dtype=tgt_dt)
            else:
                out[name] = dequant_gguf_tensor(raw_bytes, dims, tt).to(device=dev, dtype=tgt_dt)

        # Fold any companion per-expert `.scale` tensors (e.g. NVFP4 `blk.i.ffn_*_exps.scale`) into `.weight`
        scale_keys = [k for k in list(out.keys()) if k.endswith(".scale")]
        for sk in scale_keys:
            wk = sk[:-6] + ".weight"
            if wk in out and out[wk].dtype != torch.uint8:
                s = out.pop(sk).to(device=out[wk].device, dtype=torch.float32)
                w = out[wk]
                if w.dim() == 3 and s.numel() == w.shape[0]:
                    out[wk] = (w.float() * s.view(-1, 1, 1)).to(w.dtype)
                elif s.numel() == 1:
                    out[wk] = (w.float() * s.item()).to(w.dtype)
    return kv, out


# ---------------------------------------------------------------------------
# 8. Live-Prefix Phase 1 Driver (0 GB Disk Cache!)
# ---------------------------------------------------------------------------

def decide_microbatch_plan(
    is_kl_anchor: bool,
    cpt_micro_idx: int,
    cpt_kl_beta: float,
    anchor_kl_beta: float,
    anchor_ce_weight: float,
    kl_every: int,
    shuf_kl_beta: float,
    shuf_kl_every: int,
    noeng_kl_beta: float,
    noeng_kl_every: int,
    has_engram: bool,
) -> dict:
    """Decide decoupled loss weights and whether frozen BASE ref forward pass is needed."""
    if is_kl_anchor:
        eff_ce_w = float(anchor_ce_weight)
        eff_kl_beta = float(anchor_kl_beta)
        do_shuf = False
        do_noeng = False
    else:
        eff_ce_w = 1.0
        do_cpt_kl = (cpt_kl_beta > 0.0) and (cpt_micro_idx % max(1, kl_every) == 0)
        eff_kl_beta = float(cpt_kl_beta) if do_cpt_kl else 0.0
        do_shuf = False
        do_noeng = False
        if has_engram and shuf_kl_beta > 0.0 and noeng_kl_beta > 0.0 and noeng_kl_every <= 0:
            cad = max(1, shuf_kl_every)
            if cpt_micro_idx % cad == 0:
                if (cpt_micro_idx // cad) % 2 == 0:
                    do_shuf = True
                else:
                    do_noeng = True
        else:
            if has_engram and shuf_kl_beta > 0.0 and (cpt_micro_idx % max(1, shuf_kl_every) == 0):
                do_shuf = True
            if noeng_kl_beta > 0.0:
                ncad = max(1, noeng_kl_every if noeng_kl_every > 0 else shuf_kl_every)
                if cpt_micro_idx % ncad == 0:
                    do_noeng = True
    need_base_ref = (eff_kl_beta > 0.0) or do_shuf or do_noeng
    return {
        "eff_ce_w": eff_ce_w,
        "eff_kl_beta": eff_kl_beta,
        "do_shuf_kl": do_shuf,
        "do_noeng_kl": do_noeng,
        "need_base_ref": need_base_ref,
    }


def run_live_prefix_mode(args) -> None:
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 1, "Need >= 1 CUDA GPU"
    dev_pre, layer_dev, dev_head = build_layer_device_map(n_gpu, live_prefix=True, layer_splits=args.layer_splits)
    dev_l5 = layer_dev[6]
    dev_l22 = layer_dev[22]

    # Auto-enable --quant-base ONLY when total VRAM < 75 GB (e.g. 2-GPU 3090+V100=56GB; NOT 1x 96GB Blackwell!)
    total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu)) / 1e9
    quant_base = args.quant_base or (total_vram_gb < 75.0 and not args.fp16_base)

    # Probe torch._grouped_mm on sm_80+ when requested (or auto on Blackwell/Hopper/Ampere)
    gmm_fwd = gmm_bwd = False
    if args.grouped_mm and not quant_base:
        # Check across all devices used
        probes = [probe_grouped_mm(torch.device(f"cuda:{i}")) for i in range(n_gpu)]
        gmm_fwd = all(p[0] for p in probes)
        gmm_bwd = all(p[1] for p in probes)
        if not gmm_fwd:
            print("[ResMoE-P1 LIVE] WARNING: --grouped-mm requested but unsupported on this GPU/PyTorch; falling back to Python loop", flush=True)

    use_bf16 = args.bf16 or gmm_fwd
    base_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    print(
        f"[ResMoE-P1 LIVE] n_gpu={n_gpu} ({total_vram_gb:.1f}GB) {gpu_names} | quant_base={quant_base} "
        f"base_dtype={base_dtype} grouped_mm=(base={gmm_fwd},res={gmm_bwd}) | "
        f"dev_pre={dev_pre} dev_l5={dev_l5} dev_l22={dev_l22} dev_head={dev_head} | bnb={HAS_BNB}",
        flush=True,
    )

    enc = load_inkling2_tiktoken(args.gguf)
    print(f"[ResMoE-P1 LIVE] Loaded exact Inkling-2-Mini Rust tiktoken from {args.gguf}", flush=True)

    # Load live mmap'd Engram tables
    use_eng1 = bool(args.engram1_gguf)
    use_eng2 = bool(args.engram2_gguf)
    tbl1 = LiveEngramTable(args.engram1_gguf, dev_l5) if use_eng1 else None
    tbl2 = LiveEngramTable(args.engram2_gguf, dev_l5) if use_eng2 else None

    # Load full 24-layer frozen Inkling-2-Mini across configured GPU map
    def _tdev(name: str) -> torch.device:
        if name in ("token_embd.weight", "token_embd_norm.weight"):
            return dev_pre
        if name.startswith("blk."):
            return layer_dev[int(name.split(".")[1])]
        return dev_head

    print(f"[ResMoE-P1 LIVE] Loading Inkling-2-Mini blk.0..23 + embd/head from {args.gguf}...", flush=True)
    kv, tensors = load_gguf_subset_gpu(
        args.gguf,
        prefixes=tuple(f"blk.{il}." for il in range(24)),
        exact=("token_embd.weight", "token_embd_norm.weight", "output_norm.weight", "output.weight", "output_res_query.weight"),
        dev_fn=_tdev,
        default_dtype=base_dtype,
        keep_iq4_exps=quant_base,
    )
    prefix = FrozenPrefixNoGrad(kv, tensors, device=dev_pre, dtype=base_dtype, use_grouped_mm=gmm_fwd)
    tail = Inkling2ResMoETail(
        kv,
        tensors,
        layer_dev=layer_dev,
        dev_head=dev_head,
        res_moe_experts=args.res_experts,
        res_moe_ff=args.res_ff,
        res_moe_topk=args.res_topk,
        res_moe_scale=args.res_scale,
        dtype=base_dtype,
        use_grouped_mm=gmm_fwd,
        use_grouped_mm_res=gmm_bwd,
    )
    del tensors
    torch.cuda.empty_cache()

    res_params = tail.res_moe_parameters()
    n_res_params = sum(p.numel() for p in res_params)
    vstr = " ".join(f"cuda:{i}={torch.cuda.memory_allocated(i)/1e9:.2f}GB" for i in range(n_gpu))
    print(
        f"[ResMoE-P1 LIVE] Built 48-layer live model in {time.time()-t0:.1f}s | "
        f"ResMoE L6..17 E={args.res_experts} I={args.res_ff} k={args.res_topk} ({n_res_params/1e6:.2f}M params) | {vstr}",
        flush=True,
    )

    # Gate 0A/0B & Live-Prefix/Live-Engram Parity Export Mode
    if args.export_parity_dir:
        os.makedirs(args.export_parity_dir, exist_ok=True)
        zero_gguf = os.path.join(args.export_parity_dir, f"resmoe_E{args.res_experts}_zero_q8_0.gguf")
        export_resmoe_gguf_q8_0(zero_gguf, tail, extra_meta={"res_moe.tag": f"gate0a_E{args.res_experts}_zero"})

        # Build test tokens: either from --parity-tokens-csv or sample prompt
        if args.parity_tokens_csv:
            tok_list = [int(x) for x in open(args.parity_tokens_csv).read().strip().split(",") if x.strip()]
        else:
            sample_txt = (
                "In modern GPU inference engines, batched prompt prefill groups routed MoE tokens by expert so each "
                "quantized weight matrix is read from HBM once per batch instead of once per token. "
            ) * 8 + "The capital of France is"
            tok_list = enc.encode(sample_txt, disallowed_special=())[: args.win_len]
        tok_np = np.array(tok_list, dtype=np.int32)[None, :]
        with open(os.path.join(args.export_parity_dir, "live_tokens.csv"), "w") as f:
            f.write(",".join(str(x) for x in tok_list))

        with torch.no_grad():
            h_pre, blk_pre = prefix(torch.from_numpy(tok_np))
            # Optional check against offline RKCE L5 dump if provided
            if args.rkce1 and args.blocks_path:
                h_ref_w, e1_ref_w, _, _ = load_rkce_windows(args.rkce1, 0, len(tok_list))
                h_ref = torch.from_numpy(h_ref_w[0, :, 0, :]).to(dev_pre, torch.float32)
                cos_h5 = F.cosine_similarity(h_pre[0], h_ref, dim=-1).mean().item()
                print(f"[LivePrefix vs C++ L5 RKCE] h_L5 cos = {cos_h5:.6f}", flush=True)
                if tbl1 is not None:
                    e1_live = tbl1.lookup(tok_np, dev_pre)[0]
                    e1_ref = torch.from_numpy(e1_ref_w[0]).to(dev_pre, torch.float32)
                    cos_e1 = F.cosine_similarity(e1_live, e1_ref, dim=-1).mean().item()
                    max_e1 = (e1_live - e1_ref).abs().max().item()
                    print(f"[LiveEngram w4b vs C++ RKCE] cos = {cos_e1:.6f}, max_abs = {max_e1:.5f}", flush=True)
            if args.rkce2 and tbl2 is not None:
                _, e2_ref_w, _, _ = load_rkce_windows(args.rkce2, 0, len(tok_list))
                e2_live = tbl2.lookup(tok_np, dev_pre)[0]
                e2_ref = torch.from_numpy(e2_ref_w[0]).to(dev_pre, torch.float32)
                cos_e2 = F.cosine_similarity(e2_live, e2_ref, dim=-1).mean().item()
                max_e2 = (e2_live - e2_ref).abs().max().item()
                print(f"[LiveEngram gem31 vs C++ RKCE] cos = {cos_e2:.6f}, max_abs = {max_e2:.5f}", flush=True)

            tail.set_res_moe_enabled(False)
            _, x_base, _ = tail.forward_hidden(h_pre.to(dev_l5), blk_pre.to(dev_l5), use_ckpt=False)
            lg_base = tail.project_logits(x_base)[0, -1].cpu().numpy()

            tail.set_res_moe_enabled(True)
            _, x_zero, _ = tail.forward_hidden(h_pre.to(dev_l5), blk_pre.to(dev_l5), use_ckpt=False)
            lg_zero = tail.project_logits(x_zero)[0, -1].cpu().numpy()
            id_diff = float(np.max(np.abs(lg_base - lg_zero)))
            print(f"[Gate 0A Live PyTorch E={args.res_experts}] max |base - zero_resmoe| = {id_diff:.8f}", flush=True)
            assert id_diff == 0.0, f"Gate 0A failed: {id_diff}"

            # Non-zero random weights for Gate 0B (strong on L17 + full L6..17)
            rng_g = torch.Generator(device="cpu").manual_seed(202612)
            for ip in range(tail.core_start, tail.core_end):
                rm = tail.layers[str(ip)].res_moe
                w_r = torch.randn(rm.res_ffn_down_exps.shape, generator=rng_g, dtype=torch.float32) * 0.015
                rm.res_ffn_down_exps.copy_(w_r.to(rm.res_ffn_down_exps.device))
            rand_gguf = os.path.join(args.export_parity_dir, f"resmoe_E{args.res_experts}_rand_q8_0.gguf")
            export_resmoe_gguf_q8_0(rand_gguf, tail, extra_meta={"res_moe.tag": f"gate0b_E{args.res_experts}_rand"})
            _, x_rand, _ = tail.forward_hidden(h_pre.to(dev_l5), blk_pre.to(dev_l5), use_ckpt=False)
            lg_rand = tail.project_logits(x_rand)[0, -1].cpu().numpy()
            print(f"[Gate 0B Live PyTorch E={args.res_experts}] max |rand - base| = {float(np.max(np.abs(lg_rand - lg_base))):.4f}", flush=True)

            lg_base.astype(np.float32).tofile(os.path.join(args.export_parity_dir, "py_live_base_logits.bin"))
            lg_rand.astype(np.float32).tofile(os.path.join(args.export_parity_dir, "py_live_rand_logits.bin"))
        return

    # Build L5 (and optional L22) dual-table RKAD v3 bridges
    d_host = tail.H
    b1_l5 = b2_l5 = None
    b1_l22 = b2_l22 = None
    mu1 = mu2 = None
    mu1_l5_t = mu2_l5_t = None
    mu1_l22_t = mu2_l22_t = None

    if use_eng1:
        b1_l5 = RookeryGatedBridge(
            tbl1.d_eng, d_host, 1, args.rank1, args.scale1, args.dropout, args.gate_bias,
            nonlinear_silu=True, channel_gate=True,
        ).to(dev_l5)
        if args.init_rkad1:
            mu1 = load_rkad_v3_into_bridge(args.init_rkad1, b1_l5, dev_l5)
        if mu1 is None:
            mu1 = np.zeros(tbl1.d_eng, dtype=np.float32)
        mu1_l5_t = torch.from_numpy(mu1).to(dev_l5, torch.float32)
        if args.enable_l22_engram:
            b1_l22 = RookeryGatedBridge(
                tbl1.d_eng, d_host, 1, args.l22_rank1, args.l22_scale1, args.dropout, args.gate_bias,
                nonlinear_silu=True, channel_gate=True,
            ).to(dev_l22)
            if args.init_l22_rkad1:
                load_rkad_v3_into_bridge(args.init_l22_rkad1, b1_l22, dev_l22)
            mu1_l22_t = torch.from_numpy(mu1).to(dev_l22, torch.float32)

    if use_eng2:
        b2_l5 = RookeryGatedBridge(
            tbl2.d_eng, d_host, 1, args.rank2, args.scale2, args.dropout, args.gate_bias,
            nonlinear_silu=True, channel_gate=True,
        ).to(dev_l5)
        if args.init_rkad2:
            mu2 = load_rkad_v3_into_bridge(args.init_rkad2, b2_l5, dev_l5)
        if mu2 is None:
            mu2 = np.zeros(tbl2.d_eng, dtype=np.float32)
        mu2_l5_t = torch.from_numpy(mu2).to(dev_l5, torch.float32)
        if args.enable_l22_engram:
            b2_l22 = RookeryGatedBridge(
                tbl2.d_eng, d_host, 1, args.l22_rank2, args.l22_scale2, args.dropout, args.gate_bias,
                nonlinear_silu=True, channel_gate=True,
            ).to(dev_l22)
            if args.init_l22_rkad2:
                load_rkad_v3_into_bridge(args.init_l22_rkad2, b2_l22, dev_l22)
            mu2_l22_t = torch.from_numpy(mu2).to(dev_l22, torch.float32)

    def inject_depth(h_3d: torch.Tensor, e1: Optional[torch.Tensor], e2: Optional[torch.Tensor],
                     br1, br2, m1_t, m2_t, shuf: bool = False):
        dev = h_3d.device
        B, S, H = h_3d.shape
        hf = h_3d.reshape(-1, 1, H)
        rel = torch.zeros((), device=dev, dtype=torch.float32)
        gms = []
        h_cur = hf
        if br1 is not None and e1 is not None:
            e1f = (e1.to(dev) - m1_t).reshape(-1, e1.shape[-1])
            if shuf:
                e1f = e1f[torch.randperm(e1f.shape[0], device=dev)]
            h_cur, r1, g1 = br1(h_cur, e1f, e1f, return_stats=True)
            rel = rel + r1
            gms.append(g1)
        if br2 is not None and e2 is not None:
            e2f = (e2.to(dev) - m2_t).reshape(-1, e2.shape[-1])
            if shuf:
                e2f = e2f[torch.randperm(e2f.shape[0], device=dev)]
            h_cur, r2, g2 = br2(h_cur, e2f, e2f, return_stats=True)
            rel = rel + r2
            gms.append(g2)
        gm = sum(gms) / float(len(gms)) if gms else torch.zeros((), device=dev, dtype=torch.float32)
        return h_cur.reshape(B, S, H), rel, gm

    # Build streaming mixed training corpus & held-out validation windows (1 or 2 domains!)
    assert args.corpus, "In --live-prefix mode, pass one or more --corpus path[:weight[:role]]"
    train_stream = MixedTokenStream(
        args.corpus,
        enc,
        win_len=args.win_len,
        seed=args.seed,
        separate_role_batches=args.separate_role_batches,
        anchor_prob=args.anchor_prob,
    )

    def _collect_val_batches(specs, n_win, seed_off):
        out_b: List[Tuple[np.ndarray, np.ndarray]] = []
        if specs:
            vs = MixedTokenStream(specs, enc, win_len=args.win_len, seed=args.seed + seed_off)
            for _ in range(max(1, n_win // args.batch_windows)):
                vx, vy, _ = vs.next_batch(args.batch_windows)
                out_b.append((vx, vy))
        else:
            for _ in range(max(1, n_win // args.batch_windows)):
                vx, vy, _ = train_stream.next_batch(args.batch_windows)
                out_b.append((vx, vy))
        return out_b

    val_suites: List[Tuple[str, List[Tuple[np.ndarray, np.ndarray]]]] = []
    val_batches = _collect_val_batches(args.val_corpus, args.val_windows, 777)
    val_suites.append((args.val_name, val_batches))
    if args.val_corpus2:
        n_win2 = args.val_windows2 if args.val_windows2 > 0 else args.val_windows
        val_batches2 = _collect_val_batches(args.val_corpus2, n_win2, 999)
        val_suites.append((args.val_name2, val_batches2))

    val_desc = " + ".join(
        f"{nm}:{len(bs)}b({sum(int((vy >= 0).sum()) for _, vy in bs):,}tok)" for nm, bs in val_suites
    )
    print(
        f"[ResMoE-P1 LIVE] Streaming {len(args.corpus)} corpora "
        f"(sep_roles={args.separate_role_batches}, p_anchor={train_stream.p_anchor:.2f}) | held-out val: {val_desc}",
        flush=True,
    )

    # Resolve decoupled loss hyperparams (backward-compatible when --separate-role-batches is omitted)
    if args.separate_role_batches:
        cpt_kl_beta = 0.0 if args.cpt_kl_beta is None else float(args.cpt_kl_beta)
        anchor_kl_beta = 2.0 if args.anchor_kl_beta is None else float(args.anchor_kl_beta)
        anchor_ce_weight = 0.0 if args.anchor_ce_weight is None else float(args.anchor_ce_weight)
    else:
        cpt_kl_beta = float(args.kl_beta) if args.cpt_kl_beta is None else float(args.cpt_kl_beta)
        anchor_kl_beta = float(args.kl_beta) * 2.0 if args.anchor_kl_beta is None else float(args.anchor_kl_beta)
        anchor_ce_weight = 0.25 if args.anchor_ce_weight is None else float(args.anchor_ce_weight)
    print(
        f"[ResMoE-P1 LIVE] Losses: cpt_kl={cpt_kl_beta:.2f} | anchor_kl={anchor_kl_beta:.2f} "
        f"(anchor_ce={anchor_ce_weight:.2f}) | shuf_kl={args.shuf_kl_beta:.2f} (every {args.shuf_kl_every}) | "
        f"noeng_kl={args.noeng_kl_beta:.2f} (every {args.noeng_kl_every or 'alt'})",
        flush=True,
    )

    all_bridges = [b for b in (b1_l5, b2_l5, b1_l22, b2_l22) if b is not None]

    @torch.no_grad()
    def eval_live_val(batches: List[Tuple[np.ndarray, np.ndarray]], use_engram: bool, shuf: bool, use_resmoe: bool):
        for b in all_bridges:
            b.eval()
        tail.set_res_moe_enabled(use_resmoe)
        tail.reset_router_usage()
        tot_nll, tot_tok, h1_ok = 0.0, 0, 0
        aux_sum, n_b = 0.0, 0
        for vx, vy in batches:
            h_pre, blk_pre = prefix(torch.from_numpy(vx))
            h_in = h_pre.to(dev_l5)
            blk_in = blk_pre.to(dev_l5)
            e1 = tbl1.lookup(vx, dev_l5) if (use_engram and tbl1 is not None) else None
            e2 = tbl2.lookup(vx, dev_l5) if (use_engram and tbl2 is not None) else None
            if use_engram and (b1_l5 is not None or b2_l5 is not None):
                h_in, _, _ = inject_depth(h_in, e1, e2, b1_l5, b2_l5, mu1_l5_t, mu2_l5_t, shuf=shuf)
            l22_fn = None
            if use_engram and args.enable_l22_engram and (b1_l22 is not None or b2_l22 is not None):
                def _l22(cur_22):
                    h22, _, _ = inject_depth(cur_22, e1, e2, b1_l22, b2_l22, mu1_l22_t, mu2_l22_t, shuf=shuf)
                    return h22
                l22_fn = _l22
            _, x_out, aux = tail.forward_hidden(h_in, blk_in, use_ckpt=False, l22_hook_fn=l22_fn)
            yb = torch.from_numpy(vy).to(dev_head)
            vm = yb >= 0
            # Chunked eval logits to stay ultra-lean on VRAM
            xv = x_out[vm]
            yv = yb[vm]
            for s in range(0, xv.shape[0], args.chunk_tokens):
                e = min(xv.shape[0], s + args.chunk_tokens)
                lg = tail.project_logits(xv[s:e])
                tot_nll += F.cross_entropy(lg, yv[s:e], reduction="sum").item()
                h1_ok += (lg.argmax(-1) == yv[s:e]).sum().item()
            tot_tok += int(yv.shape[0])
            aux_sum += float(aux.item())
            n_b += 1
        tail.set_res_moe_enabled(True)
        return tot_nll / max(1, tot_tok), 100.0 * h1_ok / max(1, tot_tok), aux_sum / max(1, n_b), tail.router_usage_summary()

    def run_4way_eval(label: str) -> Tuple[float, dict]:
        suite_metrics: Dict[str, dict] = {}
        nlls: List[float] = []
        for s_name, s_batches in val_suites:
            b_nll, b_h1, _, _ = eval_live_val(s_batches, use_engram=False, shuf=False, use_resmoe=False)
            rm_nll, rm_h1, _, _ = eval_live_val(s_batches, use_engram=False, shuf=False, use_resmoe=True)
            r_nll, r_h1, r_aux, r_u = eval_live_val(s_batches, use_engram=True, shuf=False, use_resmoe=True)
            s_nll, _, _, _ = eval_live_val(s_batches, use_engram=True, shuf=True, use_resmoe=True)
            tag_lbl = f"{label}/{s_name}" if len(val_suites) > 1 else label
            print(
                f"[{tag_lbl}] BASE={math.exp(b_nll):.3f} ({b_h1:.1f}%) | ResMoE-only={math.exp(rm_nll):.3f} ({rm_h1:.1f}%) | "
                f"REAL={math.exp(r_nll):.3f} (NLL={r_nll:.5f}, vs_BASE={r_nll-b_nll:+.5f}, top1={r_h1:.2f}%) | "
                f"SHUF-both={math.exp(s_nll):.3f} (shuf-real={s_nll-r_nll:+.5f}) | "
                f"aux={r_aux:.3f} ent={r_u['norm_entropy']:.3f} [{r_u['min_frac']:.3f},{r_u['max_frac']:.3f}]",
                flush=True,
            )
            suite_metrics[s_name] = {
                "base_ppl": math.exp(b_nll),
                "base_top1": b_h1,
                "resmoe_only_ppl": math.exp(rm_nll),
                "resmoe_only_top1": rm_h1,
                "real_nll": r_nll,
                "real_ppl": math.exp(r_nll),
                "shuf_both_ppl": math.exp(s_nll),
                "shuf_minus_real_nll": s_nll - r_nll,
                "top1": r_h1,
                "aux": r_aux,
                "router_usage": r_u,
            }
            nlls.append(r_nll)
        primary = dict(suite_metrics[val_suites[0][0]])
        if len(val_suites) > 1:
            primary["val_suites"] = suite_metrics
            primary["mean_real_nll"] = sum(nlls) / float(len(nlls))
        return sum(nlls) / float(len(nlls)), primary

    # Optimizer & Scheduler
    bridge_params = [p for b in all_bridges for p in b.parameters()]
    param_groups = [{"params": res_params, "lr": args.res_lr, "weight_decay": args.wd}]
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": args.bridge_lr, "weight_decay": args.wd})
    if HAS_BNB and not args.no_bnb:
        opt = bnb.optim.AdamW8bit(param_groups)
        opt_name = "bnb.AdamW8bit"
    elif args.opt_8bit or (not args.no_bnb and n_res_params >= 500_000_000):
        opt = BlockwiseInt8AdamW(param_groups)
        opt_name = "BlockwiseInt8AdamW(pure-PyTorch)"
    else:
        opt = torch.optim.AdamW(param_groups)
        opt_name = "AdamW(FP32)"
    print(
        f"[ResMoE-P1 LIVE] Optimizer={opt_name} | ResMoE={n_res_params/1e6:.2f}M (lr={args.res_lr}) "
        f"+ Bridges={sum(p.numel() for p in bridge_params)/1e6:.2f}M (lr={args.bridge_lr}, L22={args.enable_l22_engram})",
        flush=True,
    )

    total_opt_steps = max(1, args.max_steps)
    warmup_steps = max(2, min(100, int(0.05 * total_opt_steps)))

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_step = 0
    best_nll = 1e9
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        tail.load_res_moe_state_cpu(ckpt["res_moe"])
        for name, br in (("b1_l5", b1_l5), ("b2_l5", b2_l5), ("b1_l22", b1_l22), ("b2_l22", b2_l22)):
            if br is not None and name in ckpt["bridges"]:
                br.load_state_dict(ckpt["bridges"][name])
        if "opt" in ckpt and ckpt["opt"] is not None:
            opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt and ckpt["sched"] is not None:
            sched.load_state_dict(ckpt["sched"])
        if "stream" in ckpt:
            train_stream.load_state_dict(ckpt["stream"])
        start_step = int(ckpt["opt_step"])
        best_nll = float(ckpt.get("best_nll", 1e9))
        print(f"[ResMoE-P1 LIVE] Resumed from {args.resume} at opt_step={start_step}, best_nll={best_nll:.5f}", flush=True)

    def save_checkpoint(step_num: int, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        bridges_sd = {}
        for name, br in (("b1_l5", b1_l5), ("b2_l5", b2_l5), ("b1_l22", b1_l22), ("b2_l22", b2_l22)):
            if br is not None:
                bridges_sd[name] = {k: v.detach().cpu() for k, v in br.state_dict().items()}
        res_sd = tail.res_moe_state_cpu()
        if args.ckpt_weights_only:
            res_sd = {ip: {k: v.half() if k != "gate_inp" else v for k, v in sd.items()} for ip, sd in res_sd.items()}
        payload = {
            "opt_step": step_num,
            "best_nll": best_nll,
            "res_moe": res_sd,
            "bridges": bridges_sd,
            "sched": sched.state_dict(),
            "stream": train_stream.state_dict(),
        }
        if not args.ckpt_weights_only:
            payload["opt"] = opt.state_dict()
        torch.save(payload, path)
        print(f"[CKPT] Saved resumable checkpoint {path} (step={step_num}, weights_only={args.ckpt_weights_only})", flush=True)

    def export_artifacts(out_dir: str, tag: str, metrics: dict) -> None:
        os.makedirs(out_dir, exist_ok=True)
        out_gguf = os.path.join(out_dir, f"ink2_resmoe_L6_17_E{args.res_experts}_I{args.res_ff}_k{args.res_topk}_q8_0.gguf")
        export_resmoe_gguf_q8_0(
            out_gguf,
            tail,
            extra_meta={"res_moe.tag": tag, "res_moe.val_ppl": f"{metrics.get('real_ppl', 0.0):.4f}"},
        )
        if b1_l5 is not None:
            hooks1 = [(5, 0, mu1, b1_l5, args.delta_clip)]
            if b1_l22 is not None:
                hooks1.append((22, 0, mu1, b1_l22, args.delta_clip))
            p1 = os.path.join(out_dir, f"ink2_{'L5L22' if b1_l22 else 'L5'}_dual_o200k_w4b_{tag}_r{args.rank1}.rkad")
            man1 = {
                "schema": "rookery.engram.adapter.v3",
                "provider_arch": "inkling2",
                "provider_mode": "ngram_hash",
                "provider_fingerprint": "0xe56f49d426973486",
                "host_arch": "inkling2_loop",
                "host_n_layers": 24,
                "host_d_embd": d_host,
                "host_hc_mult": 1,
                "default_gate_bias": float(args.gate_bias),
                "calibration": f"{tag}_{'L5L22' if b1_l22 else 'L5'}_live_r{args.rank1}",
            }
            write_rkad_v3_multi(p1, hooks1, man1)
            print(f"[RKAD v3] Saved {p1} ({len(hooks1)} hook(s))", flush=True)
        if b2_l5 is not None:
            hooks2 = [(5, 0, mu2, b2_l5, args.delta_clip)]
            if b2_l22 is not None:
                hooks2.append((22, 0, mu2, b2_l22, args.delta_clip))
            p2 = os.path.join(out_dir, f"ink2_{'L5L22' if b2_l22 else 'L5'}_dual_o200k_gem31_{tag}_r{args.rank2}.rkad")
            man2 = {
                "schema": "rookery.engram.adapter.v3",
                "provider_arch": "gemma4",
                "provider_mode": "unigram_ple",
                "provider_fingerprint": "0xdd78f5d012bad715",
                "host_arch": "inkling2_loop",
                "host_n_layers": 24,
                "host_d_embd": d_host,
                "host_hc_mult": 1,
                "default_gate_bias": float(args.gate_bias),
                "calibration": f"{tag}_{'L5L22' if b2_l22 else 'L5'}_live_r{args.rank2}",
            }
            write_rkad_v3_multi(p2, hooks2, man2)
            print(f"[RKAD v3] Saved {p2} ({len(hooks2)} hook(s))", flush=True)

    # Step-0 4-way baseline validation
    init_nll, last_metrics = run_4way_eval("STEP 0 VAL")
    best_nll = min(best_nll, init_nll)

    for di in range(n_gpu):
        torch.cuda.reset_peak_memory_stats(di)

    t_train = time.time()
    toks_seen = 0
    cpt_ce_acc = anc_kl_acc = cpt_kl_acc = shuf_kl_acc = noeng_kl_acc = aux_acc = 0.0
    cpt_n = anc_n = cpt_kl_n = shuf_n = noeng_n = log_n = 0
    base_runs = base_skips = 0
    cpt_micro_idx = 0
    has_engram = (b1_l5 is not None or b2_l5 is not None)
    opt.zero_grad(set_to_none=True)
    tail.reset_router_usage()

    for opt_step in range(start_step + 1, total_opt_steps + 1):
        for b in all_bridges:
            b.train()
        tail.set_res_moe_enabled(True)

        for micro in range(args.grad_accum):
            bx, by, roles = train_stream.next_batch(args.batch_windows)
            is_kl_anchor = all(r == "kl_anchor" for r in roles)
            plan = decide_microbatch_plan(
                is_kl_anchor=is_kl_anchor,
                cpt_micro_idx=cpt_micro_idx,
                cpt_kl_beta=cpt_kl_beta,
                anchor_kl_beta=anchor_kl_beta,
                anchor_ce_weight=anchor_ce_weight,
                kl_every=args.kl_every,
                shuf_kl_beta=args.shuf_kl_beta,
                shuf_kl_every=args.shuf_kl_every,
                noeng_kl_beta=args.noeng_kl_beta,
                noeng_kl_every=args.noeng_kl_every,
                has_engram=has_engram,
            )
            if not is_kl_anchor:
                cpt_micro_idx += 1

            h_pre, blk_pre = prefix(torch.from_numpy(bx))
            h_pre_l5 = h_pre.to(dev_l5)
            blk_l5 = blk_pre.to(dev_l5)
            yb = torch.from_numpy(by).to(dev_head)
            vm = yb >= 0

            r_idx = r_prb = None
            if plan["need_base_ref"]:
                base_runs += 1
                with torch.no_grad():
                    tail.set_res_moe_enabled(False)
                    _, x_base, _ = tail.forward_hidden(h_pre_l5, blk_l5, use_ckpt=False)
                    r_idx, r_prb = tail.compute_ref_topk(x_base, k=args.kl_topk, chunk_tokens=args.chunk_tokens)
                    del x_base
                    tail.set_res_moe_enabled(True)
            else:
                base_skips += 1

            e1 = tbl1.lookup(bx, dev_l5) if tbl1 is not None else None
            e2 = tbl2.lookup(bx, dev_l5) if tbl2 is not None else None

            h_in = h_pre_l5
            rel_tot = torch.zeros((), device=dev_head, dtype=torch.float32)
            gm_val = 0.0
            if b1_l5 is not None or b2_l5 is not None:
                h_in, rel5, gm5 = inject_depth(h_pre_l5, e1, e2, b1_l5, b2_l5, mu1_l5_t, mu2_l5_t, shuf=False)
                rel_tot = rel_tot + rel5.to(dev_head)
                gm_val = float(gm5.item())

            l22_fn = None
            if args.enable_l22_engram and (b1_l22 is not None or b2_l22 is not None):
                rel22_box = []
                def _l22_train(cur_22):
                    h22, r22, _ = inject_depth(cur_22, e1, e2, b1_l22, b2_l22, mu1_l22_t, mu2_l22_t, shuf=False)
                    rel22_box.append(r22)
                    return h22
                l22_fn = _l22_train

            _, x_out, aux_loss = tail.forward_hidden(h_in, blk_l5, use_ckpt=True, l22_hook_fn=l22_fn)
            if l22_fn is not None and rel22_box:
                rel_tot = rel_tot + rel22_box[0].to(dev_head)

            eff_kl_beta = plan["eff_kl_beta"]
            eff_ce_w = plan["eff_ce_w"]
            loss_main, ce_v, kl_v = tail.chunked_ce_kl_loss(
                x_out,
                yb,
                ref_topk_idx=(r_idx if eff_kl_beta > 0.0 else None),
                ref_topk_probs=(r_prb if eff_kl_beta > 0.0 else None),
                kl_beta=eff_kl_beta,
                surprisal_alpha=args.surprisal_alpha,
                surprisal_thresh=args.surprisal_thresh,
                chunk_tokens=args.chunk_tokens,
                ce_weight=eff_ce_w,
            )
            loss = loss_main + args.aux_coef * aux_loss + args.delta_reg * rel_tot
            (loss / args.grad_accum).backward()
            aux_v = float(aux_loss.item())
            del x_out, loss_main, loss, aux_loss, h_in

            if plan["do_shuf_kl"]:
                h_shuf, _, _ = inject_depth(h_pre_l5, e1, e2, b1_l5, b2_l5, mu1_l5_t, mu2_l5_t, shuf=True)
                l22_shuf = None
                if args.enable_l22_engram and (b1_l22 is not None or b2_l22 is not None):
                    def _l22_s(cur_22):
                        h22, _, _ = inject_depth(cur_22, e1, e2, b1_l22, b2_l22, mu1_l22_t, mu2_l22_t, shuf=True)
                        return h22
                    l22_shuf = _l22_s
                _, x_shuf, _ = tail.forward_hidden(h_shuf, blk_l5, use_ckpt=True, l22_hook_fn=l22_shuf)
                shuf_kl = tail.chunked_kl_only_loss(x_shuf, vm, r_idx, r_prb, chunk_tokens=args.chunk_tokens)
                ((args.shuf_kl_beta * shuf_kl) / args.grad_accum).backward()
                shuf_kl_acc += float(shuf_kl.item())
                shuf_n += 1
                del x_shuf, shuf_kl, h_shuf

            if plan["do_noeng_kl"]:
                # ResMoE-only (L5 & L22 Engram scale=0) clamped back toward frozen BASE!
                _, x_noeng, _ = tail.forward_hidden(h_pre_l5, blk_l5, use_ckpt=True, l22_hook_fn=None)
                noeng_kl = tail.chunked_kl_only_loss(x_noeng, vm, r_idx, r_prb, chunk_tokens=args.chunk_tokens)
                ((args.noeng_kl_beta * noeng_kl) / args.grad_accum).backward()
                noeng_kl_acc += float(noeng_kl.item())
                noeng_n += 1
                del x_noeng, noeng_kl

            del h_pre, blk_pre, h_pre_l5, blk_l5, e1, e2, r_idx, r_prb
            if is_kl_anchor:
                anc_kl_acc += kl_v
                anc_n += 1
            else:
                cpt_ce_acc += ce_v
                cpt_n += 1
                if eff_kl_beta > 0.0:
                    cpt_kl_acc += kl_v
                    cpt_kl_n += 1
            aux_acc += aux_v
            log_n += 1
            toks_seen += int(vm.sum().item())

        torch.nn.utils.clip_grad_norm_(res_params + bridge_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if opt_step % max(1, args.log_every) == 0 or opt_step == 1 or opt_step == total_opt_steps:
            dt_s = time.time() - t_train
            tps = toks_seen / max(1e-3, dt_s)
            u = tail.router_usage_summary()
            vpeaks = ",".join(f"{torch.cuda.max_memory_allocated(i)/1e9:.1f}" for i in range(n_gpu))
            skip_pct = 100.0 * base_skips / max(1, base_runs + base_skips)
            cpt_ce_s = f"{cpt_ce_acc/cpt_n:.4f}" if cpt_n else "n/a"
            anc_kl_s = f"{anc_kl_acc/anc_n:.4f}" if anc_n else "n/a"
            shuf_s = f"{shuf_kl_acc/shuf_n:.4f}" if shuf_n else "n/a"
            noeng_s = f"{noeng_kl_acc/noeng_n:.4f}" if noeng_n else "n/a"
            ckl_s = f" ckl={cpt_kl_acc/cpt_kl_n:.4f}" if cpt_kl_n else ""
            print(
                f"  step {opt_step}/{total_opt_steps} | cpt_ce={cpt_ce_s}{ckl_s} anc_kl={anc_kl_s} "
                f"shuf_kl={shuf_s} noeng_kl={noeng_s} | aux={aux_acc/log_n:.3f} ent={u['norm_entropy']:.3f} "
                f"[{u['min_frac']:.3f},{u['max_frac']:.3f}] gm={gm_val:.3f} | skipBASE={skip_pct:.0f}% "
                f"{tps:.1f} tok/s ({toks_seen:,} tok) | peakVRAM=({vpeaks})GB ({dt_s:.0f}s)",
                flush=True,
            )

        if args.eval_every > 0 and opt_step % args.eval_every == 0:
            v_nll, last_metrics = run_4way_eval(f"STEP {opt_step} VAL")
            if v_nll < best_nll:
                best_nll = v_nll
                if args.out_dir and not args.no_export:
                    export_artifacts(args.out_dir, args.tag, last_metrics)
            tail.reset_router_usage()

        if args.save_every > 0 and opt_step % args.save_every == 0 and args.ckpt_path:
            save_checkpoint(opt_step, args.ckpt_path)

    # Final validation & optional export
    fin_nll, fin_metrics = run_4way_eval("FINAL LIVE VAL")
    vpeaks = [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(n_gpu)]
    dt_tot = time.time() - t_train
    print(
        f"[LIVE DONE] steps={total_opt_steps} toks={toks_seen:,} avg_tps={toks_seen/max(1e-3, dt_tot):.1f} tok/s "
        f"| peakVRAM={vpeaks} GB | elapsed={dt_tot:.1f}s",
        flush=True,
    )
    if args.out_dir and not args.no_export:
        export_artifacts(args.out_dir, args.tag, fin_metrics)
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump({"tag": args.tag, "steps": total_opt_steps, "toks": toks_seen, "peak_vram_gb": vpeaks, **fin_metrics}, f, indent=2)


# ---------------------------------------------------------------------------
# 9. Main Entry Point (Offline Phase 0 RKCE + Live Phase 1 Streaming)
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Frozen Inkling-2-Mini base GGUF")
    ap.add_argument("--live-prefix", action="store_true", help="Phase 1 live FrozenPrefixNoGrad streaming mode (0 GB disk cache!)")
    ap.add_argument("--quant-base", action="store_true", help="Keep frozen base MoE weights in IQ4_NL on GPU (3x less VRAM)")
    ap.add_argument("--fp16-base", action="store_true", help="Force FP16/BF16 frozen base MoE weights even on <75GB total VRAM")
    ap.add_argument("--bf16", action="store_true", help="Use BF16 for frozen base weights (auto-enabled with --grouped-mm)")
    ap.add_argument("--grouped-mm", action="store_true", help="Use torch._grouped_mm BF16 Tensor Core MoE dispatch on sm_80+ (auto fallback to loop)")
    ap.add_argument("--layer-splits", default="", help="Optional comma-separated layer cut points for GPU 1..N-1 (e.g. '6,12,18' or '11')")

    # Phase 0 offline RKCE args
    ap.add_argument("--blocks-path", default="", help="ROOKERY_DUMP_INK2_BLOCKS at L5 (offline mode)")
    ap.add_argument("--rkce1", default="", help="L5 western4b RKCE (offline mode or live parity check)")
    ap.add_argument("--rkce2", default="", help="L5 gem31 RKCE (offline mode or live parity check)")
    ap.add_argument("--parity-rkce", default="", help="L23 RKCE for exact 42-layer parity gate")

    # Phase 1 live Engram + mixed corpora args
    ap.add_argument("--engram1-gguf", default="", help="Live mmap Engram table 1 (e.g. inkling2_western_4b_iq4nl.gguf)")
    ap.add_argument("--engram2-gguf", default="", help="Live mmap Engram table 2 (e.g. gemma4_e4b_31bpca_aligned_inkling2_fp8.gguf)")
    ap.add_argument("--corpus", action="append", default=[], help="Streaming corpus spec 'path[:weight[:role]]' (repeatable)")
    ap.add_argument("--separate-role-batches", action="store_true", help="Never mix cpt and kl_anchor windows inside the same microbatch")
    ap.add_argument("--anchor-prob", type=float, default=-1.0, help="Override probability of kl_anchor microbatch when --separate-role-batches is set (<0 uses sum of kl_anchor weights)")
    ap.add_argument("--val-corpus", action="append", default=[], help="Primary held-out validation corpus spec (repeatable)")
    ap.add_argument("--val-name", default="code", help="Display name for primary validation suite when --val-corpus2 is used")
    ap.add_argument("--val-corpus2", action="append", default=[], help="Optional 2nd held-out validation corpus spec (e.g. factual wiki/QA)")
    ap.add_argument("--val-name2", default="factual", help="Display name for 2nd validation suite")
    ap.add_argument("--val-windows", type=int, default=16, help="Number of validation windows in live mode")
    ap.add_argument("--val-windows2", type=int, default=0, help="Number of validation windows for 2nd val suite (0 = same as --val-windows)")
    ap.add_argument("--max-steps", type=int, default=1000, help="Optimizer steps in live mode")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--ckpt-path", default="", help="Resumable checkpoint .pt path")
    ap.add_argument("--ckpt-weights-only", action="store_true", help="Save compact FP16 weights + stream cursor without FP32 AdamW state (saves ~13 GB disk)")
    ap.add_argument("--resume", default="", help="Resume from checkpoint .pt")
    ap.add_argument("--no-export", action="store_true", help="Skip writing GGUF/RKAD artifacts (for smoke tests)")
    ap.add_argument("--opt-8bit", action="store_true", help="Use pure-PyTorch BlockwiseInt8AdamW (4x less optimizer VRAM on sm_70/sm_86)")
    ap.add_argument("--no-bnb", action="store_true", help="Force FP32 torch.optim.AdamW")

    # Warm-start L5 & optional L22 dual-depth RKAD v3 hooks
    ap.add_argument("--init-rkad1", default="", help="Warm-start L5 western4b RKAD v3")
    ap.add_argument("--init-rkad2", default="", help="Warm-start L5 gem31 RKAD v3")
    ap.add_argument("--enable-l22-engram", action="store_true", help="Enable dual-depth L5 + L22 Engram hooks")
    ap.add_argument("--l22-rank1", type=int, default=512)
    ap.add_argument("--l22-rank2", type=int, default=384)
    ap.add_argument("--l22-scale1", type=float, default=0.5)
    ap.add_argument("--l22-scale2", type=float, default=0.35)
    ap.add_argument("--init-l22-rkad1", default="")
    ap.add_argument("--init-l22-rkad2", default="")

    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--max-windows", type=int, default=1000)

    # ResidualMoEBank config
    ap.add_argument("--res-experts", type=int, default=16)
    ap.add_argument("--res-ff", type=int, default=512)
    ap.add_argument("--res-topk", type=int, default=2)
    ap.add_argument("--res-scale", type=float, default=1.0)
    ap.add_argument("--aux-coef", type=float, default=0.01)

    # L5 dual-table RKAD v3 config
    ap.add_argument("--rank1", type=int, default=768)
    ap.add_argument("--rank2", type=int, default=512)
    ap.add_argument("--scale1", type=float, default=1.0)
    ap.add_argument("--scale2", type=float, default=0.7)
    ap.add_argument("--gate-bias", type=float, default=-2.0)
    ap.add_argument("--delta-clip", type=float, default=0.30)
    ap.add_argument("--dropout", type=float, default=0.05)

    # Optimization
    ap.add_argument("--res-lr", type=float, default=1.5e-4)
    ap.add_argument("--bridge-lr", type=float, default=3.0e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-windows", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=1.5, help="Legacy/offline KL weight (used as default cpt_kl_beta only when --separate-role-batches is off)")
    ap.add_argument("--cpt-kl-beta", type=float, default=None, help="KL weight vs BASE on cpt microbatches (defaults to 0.0 when --separate-role-batches is set)")
    ap.add_argument("--anchor-kl-beta", type=float, default=None, help="KL weight vs BASE on kl_anchor microbatches (defaults to 2.0 when --separate-role-batches is set)")
    ap.add_argument("--anchor-ce-weight", type=float, default=None, help="CE weight on kl_anchor microbatches (defaults to 0.0 when --separate-role-batches is set)")
    ap.add_argument("--kl-topk", type=int, default=32)
    ap.add_argument("--kl-every", type=int, default=1, help="Live mode: compute BASE top-K KL every N CPT micro-steps when cpt-kl-beta > 0")
    ap.add_argument("--shuf-kl-beta", type=float, default=0.5, help="Contrastive KL(p_SHUF || p_BASE) weight on CPT microbatches")
    ap.add_argument("--shuf-kl-every", type=int, default=4, help="Run contrastive negative-control KL every N CPT microbatches")
    ap.add_argument("--noeng-kl-beta", type=float, default=0.0, help="Contrastive KL(p_noeng || p_BASE) weight on CPT microbatches (L5/L22 Engram scale=0)")
    ap.add_argument("--noeng-kl-every", type=int, default=0, help="Cadence for noeng KL (0 = alternate cleanly with shuf KL on --shuf-kl-every cadence)")
    ap.add_argument("--delta-reg", type=float, default=0.01)
    ap.add_argument("--surprisal-alpha", type=float, default=1.5)
    ap.add_argument("--surprisal-thresh", type=float, default=1.5)
    ap.add_argument("--chunk-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261201)

    # Output & parity utility mode
    ap.add_argument("--out-dir", default="./out/v11-resmoe-p0")
    ap.add_argument("--tag", default="v11_resmoe_p0")
    ap.add_argument("--export-parity-dir", default="", help="Export Gate 0A (zero) + Gate 0B (rand) GGUFs + PyTorch logits and exit")
    ap.add_argument("--parity-tokens-csv", default="", help="Optional exact token CSV for live parity test")
    args = ap.parse_args()

    if args.live_prefix:
        run_live_prefix_mode(args)
        return

    # ---------------- Offline Phase 0 RKCE Mode (backward-compatible) ----------------
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 2, f"Need >= 2 visible CUDA GPUs, got {n_gpu}"
    _, layer_dev, dev_head = build_layer_device_map(n_gpu, live_prefix=False, layer_splits=args.layer_splits)
    dev0 = layer_dev[6]
    print(f"[ResMoE-P0] Offline RKCE mode across {n_gpu} GPUs | bnb={HAS_BNB}", flush=True)

    h1_w, e1_w, y1_w, m1 = load_rkce_windows(args.rkce1, 0, args.win_len)
    h2_w, e2_w, y2_w, m2 = load_rkce_windows(args.rkce2, 0, args.win_len)
    n_win = min(h1_w.shape[0], h2_w.shape[0], args.max_windows)
    h_w, y_w, e1_w, e2_w = h1_w[:n_win], y1_w[:n_win], e1_w[:n_win], e2_w[:n_win]
    assert np.array_equal(y_w, y2_w[:n_win]), "Target mismatch rkce1 vs rkce2!"
    d_host, hc = m1["d_host"], m1["hc"]
    assert m1["target_layer"] == 5 and m2["target_layer"] == 5

    raw_blk = np.memmap(args.blocks_path, dtype=np.float16, mode="r")
    blocks_w = raw_blk[: n_win * args.win_len * 1 * d_host].reshape(n_win, args.win_len, 1, d_host)
    val_mask = np.zeros(n_win, dtype=bool)
    val_mask[::12] = True
    tr_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]

    def _tensor_dev(name: str) -> torch.device:
        if name.startswith("blk."):
            return layer_dev[int(name.split(".")[1])]
        return dev_head

    kv, tensors = load_gguf_subset_gpu(
        args.gguf,
        prefixes=tuple(f"blk.{il}." for il in range(6, 24)),
        exact=("output_norm.weight", "output.weight", "output_res_query.weight"),
        dev_fn=_tensor_dev,
        default_dtype=torch.float16,
        keep_iq4_exps=args.quant_base,
    )
    tail = Inkling2ResMoETail(
        kv, tensors, layer_dev=layer_dev, dev_head=dev_head,
        res_moe_experts=args.res_experts, res_moe_ff=args.res_ff,
        res_moe_topk=args.res_topk, res_moe_scale=args.res_scale, dtype=torch.float16,
    )
    del tensors
    torch.cuda.empty_cache()

    res_params = tail.res_moe_parameters()
    if args.export_parity_dir:
        os.makedirs(args.export_parity_dir, exist_ok=True)
        export_resmoe_gguf_q8_0(os.path.join(args.export_parity_dir, "resmoe_zero_q8_0.gguf"), tail)
        with torch.no_grad():
            h0 = torch.from_numpy(h_w[:1]).to(device=dev0, dtype=torch.float32)[:, :, 0, :]
            b0 = torch.from_numpy(np.array(blocks_w[:1], copy=True)).to(device=dev0, dtype=torch.float32)
            tail.set_res_moe_enabled(False)
            _, xb, _ = tail.forward_hidden(h0, b0, use_ckpt=False)
            lb = tail.project_logits(xb)[0, -1].cpu().numpy()
            tail.set_res_moe_enabled(True)
            _, xz, _ = tail.forward_hidden(h0, b0, use_ckpt=False)
            lz = tail.project_logits(xz)[0, -1].cpu().numpy()
            assert float(np.max(np.abs(lb - lz))) == 0.0
            rng_gen = torch.Generator(device="cpu").manual_seed(12345)
            for ip in range(tail.core_start, tail.core_end):
                rm = tail.layers[str(ip)].res_moe
                w_rand = torch.randn(rm.res_ffn_down_exps.shape, generator=rng_gen, dtype=torch.float32) * 0.015
                rm.res_ffn_down_exps.copy_(w_rand.to(rm.res_ffn_down_exps.device))
            export_resmoe_gguf_q8_0(os.path.join(args.export_parity_dir, "resmoe_rand_q8_0.gguf"), tail)
            _, xr, _ = tail.forward_hidden(h0, b0, use_ckpt=False)
            lr = tail.project_logits(xr)[0, -1].cpu().numpy()
            lb.astype(np.float32).tofile(os.path.join(args.export_parity_dir, "py_win0_base_logits.bin"))
            lr.astype(np.float32).tofile(os.path.join(args.export_parity_dir, "py_win0_rand_logits.bin"))
            np.save(os.path.join(args.export_parity_dir, "win0_targets.npy"), y_w[0])
        return

    if args.parity_rkce:
        hp_w, _, yp_w, _ = load_rkce_windows(args.parity_rkce, 0, args.win_len)
        with torch.no_grad():
            h0 = torch.from_numpy(h_w[:1]).to(device=dev0, dtype=torch.float32)[:, :, 0, :]
            b0 = torch.from_numpy(np.array(blocks_w[:1], copy=True)).to(device=dev0, dtype=torch.float32)
            href = torch.from_numpy(hp_w[:1]).to(device=dev_head, dtype=torch.float32)[:, :, 0, :]
            yref = torch.from_numpy(yp_w[:1]).to(device=dev_head)
            hpy, xpy, _ = tail.forward_hidden(h0, b0, use_ckpt=False)
            lpy = tail.project_logits(xpy)
            xref = rmsnorm(href, tail.out_norm, tail.rms_eps).to(tail.lm_head.dtype)
            lref = tail.project_logits(xref)
            cos = F.cosine_similarity(hpy.reshape(-1, d_host), href.reshape(-1, d_host), dim=-1).mean().item()
            vm = yref >= 0
            nll_py = F.cross_entropy(lpy[vm], yref[vm]).item()
            nll_ref = F.cross_entropy(lref[vm], yref[vm]).item()
            print(f"[PARITY GATE 42-LAYER STEP-0] cos={cos:.6f}, NLL py={nll_py:.5f} vs ref={nll_ref:.5f}", flush=True)
            if cos < 0.990 or abs(nll_py - nll_ref) > 0.08:
                raise RuntimeError("PARITY GATE FAILED")

    mu1 = e1_w[tr_idx].astype(np.float32).reshape(-1, m1["d_eng"]).mean(axis=0)
    mu2 = e2_w[tr_idx].astype(np.float32).reshape(-1, m2["d_eng"]).mean(axis=0)
    mu1_t = torch.from_numpy(mu1).to(device=dev0, dtype=torch.float32)
    mu2_t = torch.from_numpy(mu2).to(device=dev0, dtype=torch.float32)
    b1 = RookeryGatedBridge(m1["d_eng"], d_host, hc, args.rank1, args.scale1, args.dropout, args.gate_bias, nonlinear_silu=True, channel_gate=True).to(dev0)
    b2 = RookeryGatedBridge(m2["d_eng"], d_host, hc, args.rank2, args.scale2, args.dropout, args.gate_bias, nonlinear_silu=True, channel_gate=True).to(dev0)

    def inject_l5(hb, e1b, e2b, shuf: bool = False):
        hf = hb.reshape(-1, hc, d_host)
        e1f = (e1b - mu1_t).reshape(-1, m1["d_eng"])
        e2f = (e2b - mu2_t).reshape(-1, m2["d_eng"])
        if shuf:
            e1f = e1f[torch.randperm(e1f.shape[0], device=dev0)]
            e2f = e2f[torch.randperm(e2f.shape[0], device=dev0)]
        h1, rel1, gm1 = b1(hf, e1f, e1f, return_stats=True)
        h2, rel2, gm2 = b2(h1, e2f, e2f, return_stats=True)
        return h2.reshape(hb.shape)[:, :, 0, :], (rel1 + rel2), 0.5 * (gm1 + gm2)

    @torch.no_grad()
    def eval_val(use_engram: bool = True, shuf: bool = False, use_resmoe: bool = True):
        b1.eval(); b2.eval()
        tail.set_res_moe_enabled(use_resmoe)
        tail.reset_router_usage()
        tot_nll, tot_tok, h1_ok = 0.0, 0, 0
        rel_sum, gm_sum, aux_sum, n_b = 0.0, 0.0, 0.0, 0
        for i in range(0, len(val_idx), args.batch_windows):
            idx = val_idx[i : i + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=dev0, dtype=torch.float32)
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(device=dev0, dtype=torch.float32)
            yb = torch.from_numpy(y_w[idx]).to(device=dev_head)
            if use_engram:
                e1b = torch.from_numpy(e1_w[idx]).to(device=dev0, dtype=torch.float32)
                e2b = torch.from_numpy(e2_w[idx]).to(device=dev0, dtype=torch.float32)
                h_in, rel, gm = inject_l5(hb, e1b, e2b, shuf=shuf)
            else:
                h_in, rel, gm = hb[:, :, 0, :], torch.tensor(0.0, device=dev0), torch.tensor(0.0, device=dev0)
            _, x_out, aux = tail.forward_hidden(h_in, blkb, use_ckpt=False)
            lg = tail.project_logits(x_out)
            vm = yb >= 0
            tot_nll += F.cross_entropy(lg[vm], yb[vm], reduction="sum").item()
            h1_ok += (lg[vm].argmax(-1) == yb[vm]).sum().item()
            tot_tok += int(vm.sum().item())
            rel_sum += float(rel.item()); gm_sum += float(gm.item()); aux_sum += float(aux.item()); n_b += 1
        tail.set_res_moe_enabled(True)
        return tot_nll / tot_tok, 100.0 * h1_ok / tot_tok, rel_sum / max(1, n_b), gm_sum / max(1, n_b), aux_sum / max(1, n_b), tail.router_usage_summary()

    base_nll, base_h1, _, _, _, _ = eval_val(False, False, False)
    print(f"[BASELINE VAL (exact BASE)] NLL={base_nll:.5f} PPL={math.exp(base_nll):.3f} top1={base_h1:.2f}%", flush=True)
    if args.init_rkad1:
        ml = load_rkad_v3_into_bridge(args.init_rkad1, b1, dev0)
        if ml is not None: mu1 = ml; mu1_t = torch.from_numpy(mu1).to(dev0, torch.float32)
    if args.init_rkad2:
        ml2 = load_rkad_v3_into_bridge(args.init_rkad2, b2, dev0)
        if ml2 is not None: mu2 = ml2; mu2_t = torch.from_numpy(mu2).to(dev0, torch.float32)

    ws_nll, ws_h1, ws_rel, ws_gm, _, _ = eval_val(True, False, True)
    ws_shuf, _, _, _, _, _ = eval_val(True, True, True)
    print(f"[WARM-START VAL] NLL={ws_nll:.5f} (PPL={math.exp(ws_nll):.3f}, shuf-real={ws_shuf-ws_nll:+.5f}, top1={ws_h1:.2f}%)", flush=True)

    K_kl = args.kl_topk
    ref_topk_idx = np.empty((n_win, args.win_len, K_kl), dtype=np.int32)
    ref_topk_probs = np.empty((n_win, args.win_len, K_kl), dtype=np.float16)
    tail.set_res_moe_enabled(False)
    with torch.no_grad():
        for i in range(0, len(tr_idx), max(args.batch_windows, 4)):
            idx = tr_idx[i : i + max(args.batch_windows, 4)]
            hb = torch.from_numpy(h_w[idx]).to(device=dev0, dtype=torch.float32)[:, :, 0, :]
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(device=dev0, dtype=torch.float32)
            _, x_out, _ = tail.forward_hidden(hb, blkb, use_ckpt=False)
            ti, tp = tail.compute_ref_topk(x_out, k=K_kl, chunk_tokens=args.chunk_tokens)
            for b_i, w_i in enumerate(idx):
                ref_topk_idx[w_i] = ti[b_i].cpu().numpy()
                ref_topk_probs[w_i] = tp[b_i].cpu().numpy()
    tail.set_res_moe_enabled(True)
    torch.cuda.empty_cache()

    bridge_params = list(b1.parameters()) + list(b2.parameters())
    param_groups = [
        {"params": res_params, "lr": args.res_lr, "weight_decay": args.wd},
        {"params": bridge_params, "lr": args.bridge_lr, "weight_decay": args.wd},
    ]
    opt = bnb.optim.AdamW8bit(param_groups) if (HAS_BNB and not args.no_bnb) else torch.optim.AdamW(param_groups)
    steps_per_ep = max(1, (len(tr_idx) + args.batch_windows * args.grad_accum - 1) // (args.batch_windows * args.grad_accum))
    total_steps = max(1, args.epochs * steps_per_ep)
    warmup_steps = max(4, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps)))),
    )

    best_nll = ws_nll
    best_res = tail.res_moe_state_cpu()
    best_b1 = {k: v.detach().cpu().clone() for k, v in b1.state_dict().items()}
    best_b2 = {k: v.detach().cpu().clone() for k, v in b2.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        b1.train(); b2.train(); tail.set_res_moe_enabled(True); tail.reset_router_usage()
        perm = tr_idx[np.random.permutation(len(tr_idx))]
        opt.zero_grad(set_to_none=True)
        accum = 0
        for step_i, start in enumerate(range(0, len(perm), args.batch_windows)):
            idx = perm[start : start + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(dev0, torch.float32)
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(dev0, torch.float32)
            e1b = torch.from_numpy(e1_w[idx]).to(dev0, torch.float32)
            e2b = torch.from_numpy(e2_w[idx]).to(dev0, torch.float32)
            yb = torch.from_numpy(y_w[idx]).to(dev_head)
            r_idx = torch.from_numpy(ref_topk_idx[idx]).to(dev_head)
            r_prb = torch.from_numpy(ref_topk_probs[idx]).to(dev_head)
            vm = yb >= 0

            h_in, rel, _ = inject_l5(hb, e1b, e2b, shuf=False)
            _, x_out, aux_loss = tail.forward_hidden(h_in, blkb, use_ckpt=True)
            loss_main, _, _ = tail.chunked_ce_kl_loss(x_out, yb, r_idx, r_prb, args.kl_beta, args.surprisal_alpha, args.surprisal_thresh, args.chunk_tokens)
            ((loss_main + args.aux_coef * aux_loss + args.delta_reg * rel.to(dev_head)) / args.grad_accum).backward()
            del x_out, loss_main, aux_loss, h_in
            if args.shuf_kl_beta > 0.0 and (step_i % max(1, args.shuf_kl_every) == 0):
                h_s, _, _ = inject_l5(hb, e1b, e2b, shuf=True)
                _, x_s, _ = tail.forward_hidden(h_s, blkb, use_ckpt=True)
                ((args.shuf_kl_beta * tail.chunked_kl_only_loss(x_s, vm, r_idx, r_prb, args.chunk_tokens)) / args.grad_accum).backward()
                del x_s, h_s
            accum += 1
            if accum >= args.grad_accum or (start + args.batch_windows >= len(perm)):
                torch.nn.utils.clip_grad_norm_(res_params + bridge_params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); accum = 0

        val_nll, val_h1, _, _, val_aux, val_u = eval_val(True, False, True)
        shuf_nll, _, _, _, _, _ = eval_val(True, True, True)
        noeng_nll, _, _, _, _, _ = eval_val(False, False, True)
        print(f"[EP {ep}/{args.epochs}] val_PPL={math.exp(val_nll):.3f} shuf-real={shuf_nll-val_nll:+.5f} resmoe_only={math.exp(noeng_nll):.3f} ent={val_u['norm_entropy']:.3f}", flush=True)
        if val_nll < best_nll:
            best_nll = val_nll
            best_res = tail.res_moe_state_cpu()
            best_b1 = {k: v.detach().cpu().clone() for k, v in b1.state_dict().items()}
            best_b2 = {k: v.detach().cpu().clone() for k, v in b2.state_dict().items()}

    tail.load_res_moe_state_cpu(best_res); b1.load_state_dict(best_b1); b2.load_state_dict(best_b2)
    os.makedirs(args.out_dir, exist_ok=True)
    export_resmoe_gguf_q8_0(os.path.join(args.out_dir, f"ink2_resmoe_L6_17_E{args.res_experts}_I{args.res_ff}_k{args.res_topk}_q8_0.gguf"), tail)
    write_rkad_v3(os.path.join(args.out_dir, f"ink2_L5_dual_o200k_w4b_{args.tag}_r{args.rank1}.rkad"), 5, 0, mu1, b1, {"schema": "rookery.engram.adapter.v3", "provider_arch": "inkling2", "provider_mode": "ngram_hash", "provider_fingerprint": "0xe56f49d426973486", "host_arch": "inkling2_loop", "host_n_layers": 24, "host_d_embd": d_host, "host_hc_mult": 1, "default_gate_bias": float(args.gate_bias), "calibration": f"{args.tag}_L5"}, args.delta_clip, None, None)
    write_rkad_v3(os.path.join(args.out_dir, f"ink2_L5_dual_o200k_gem31_{args.tag}_r{args.rank2}.rkad"), 5, 0, mu2, b2, {"schema": "rookery.engram.adapter.v3", "provider_arch": "gemma4", "provider_mode": "unigram_ple", "provider_fingerprint": "0xdd78f5d012bad715", "host_arch": "inkling2_loop", "host_n_layers": 24, "host_d_embd": d_host, "host_hc_mult": 1, "default_gate_bias": float(args.gate_bias), "calibration": f"{args.tag}_L5"}, args.delta_clip, None, None)


if __name__ == "__main__":
    main()
