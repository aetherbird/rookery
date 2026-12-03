#!/usr/bin/env python3
"""
Multi-layer Mid-Depth Engram Trainer for Gemma-4-26B-A4B (e.g. L14 -> blk.15..29 -> lm_head).
Uses exact per-layer SWA vs Global RoPE & head_dim matching gemma4.cu, gradient checkpointing,
and mandatory multi-layer parity gate against Rookery L29 dump.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_engram_midlayer import (
    RookeryGatedBridge,
    load_gguf_subset,
    load_provider_engram_kv,
    load_rkce_windows,
    rmsnorm,
    write_rkad_v3,
)


class Gemma4LayerExact(nn.Module):
    def __init__(self, kv: dict, tensors: dict, il: int, device: torch.device, dtype=torch.float16):
        super().__init__()
        apfx = "gemma4."
        pfx = f"blk.{il}."
        self.il = il
        self.dev = device
        self.H = int(kv.get(apfx + "embedding_length", 2816))
        swa_pat = kv.get(apfx + "attention.sliding_window_pattern", [])
        self.is_swa = bool(swa_pat[il]) if il < len(swa_pat) else True
        self.head_dim = int(tensors[pfx + "attn_q_norm.weight"].shape[0])
        self.n_head = int(tensors[pfx + "attn_q.weight"].shape[0]) // self.head_dim
        self.n_kv = int(tensors[pfx + "attn_k.weight"].shape[0]) // self.head_dim
        if self.is_swa:
            self.rope_dim = int(kv.get(apfx + "rope.dimension_count_swa", self.head_dim))
            self.rope_base = float(kv.get(apfx + "rope.freq_base_swa", 10000.0))
        else:
            self.rope_dim = int(kv.get(apfx + "rope.dimension_count", self.head_dim))
            self.rope_base = float(kv.get(apfx + "rope.freq_base", 1000000.0))
        self.rms_eps = float(kv.get(apfx + "attention.layer_norm_rms_epsilon", 1e-6))
        self.n_expert = int(kv.get(apfx + "expert_count", 128))
        self.n_expert_used = int(kv.get(apfx + "expert_used_count", 8))
        self.ff_exp = int(kv.get(apfx + "expert_feed_forward_length", 704))

        half_r = self.rope_dim // 2
        freqs = torch.tensor(
            [self.rope_base ** (-2.0 * i / float(self.rope_dim)) for i in range(half_r)],
            device=device,
            dtype=torch.float32,
        )
        rf_t = None if self.is_swa else tensors.get(pfx + "rope_freqs.weight", tensors.get("rope_freqs.weight"))
        if rf_t is not None:
            rf = rf_t[:half_r].to(device=device, dtype=torch.float32)
            inv_freq = torch.where(rf <= 1e20, freqs / rf.clamp(min=1e-12), torch.zeros_like(freqs))
        else:
            inv_freq = freqs
        self.register_buffer("inv_freq", inv_freq)

        def reg(name, t, dt=dtype):
            self.register_buffer(name, t.to(device=device, dtype=dt))

        reg("attn_norm", tensors[pfx + "attn_norm.weight"], torch.float32)
        reg("post_attn_norm", tensors[pfx + "post_attention_norm.weight"], torch.float32)
        reg("wq", tensors[pfx + "attn_q.weight"])
        reg("wk", tensors[pfx + "attn_k.weight"])
        if (pfx + "attn_v.weight") in tensors:
            reg("wv", tensors[pfx + "attn_v.weight"])
        else:
            self.wv = None
        reg("wo", tensors[pfx + "attn_output.weight"])
        reg("q_norm", tensors[pfx + "attn_q_norm.weight"], torch.float32)
        reg("k_norm", tensors[pfx + "attn_k_norm.weight"], torch.float32)

        reg("ffn_norm", tensors[pfx + "ffn_norm.weight"], torch.float32)
        reg("ffn_gate", tensors[pfx + "ffn_gate.weight"])
        reg("ffn_up", tensors[pfx + "ffn_up.weight"])
        reg("ffn_down", tensors[pfx + "ffn_down.weight"])
        reg("ffn_post_norm_1", tensors[pfx + "post_ffw_norm_1.weight"], torch.float32)

        reg("router_w", tensors[pfx + "ffn_gate_inp.weight"], torch.float32)
        reg("gate_inp_scale", tensors[pfx + "ffn_gate_inp.scale"], torch.float32)
        reg("pre_ffw_norm_2", tensors[pfx + "pre_ffw_norm_2.weight"], torch.float32)
        reg("ffn_post_norm_2", tensors[pfx + "post_ffw_norm_2.weight"], torch.float32)
        reg("ffn_post_norm", tensors[pfx + "post_ffw_norm.weight"], torch.float32)

        if (pfx + "ffn_gate_up_exps.weight") in tensors:
            reg("gu_exps", tensors[pfx + "ffn_gate_up_exps.weight"])
            self.gate_exps = self.up_exps = None
        else:
            self.gu_exps = None
            reg("gate_exps", tensors[pfx + "ffn_gate_exps.weight"])
            reg("up_exps", tensors[pfx + "ffn_up_exps.weight"])
        reg("dn_exps", tensors[pfx + "ffn_down_exps.weight"])
        if (pfx + "ffn_down_exps.scale") in tensors:
            reg("down_exps_scale", tensors[pfx + "ffn_down_exps.scale"], torch.float32)
        else:
            self.down_exps_scale = None
        if (pfx + "layer_output_scale.weight") in tensors:
            reg("layer_output_scale", tensors[pfx + "layer_output_scale.weight"].reshape(1), torch.float32)
        else:
            self.layer_output_scale = None

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        S = x.shape[1]
        half_d = self.head_dim // 2
        half_r = self.rope_dim // 2
        pos = torch.arange(S, device=x.device, dtype=torch.float32)
        ang = pos[:, None] * self.inv_freq[None, :]
        c = torch.cos(ang)[None, :, None, :]
        s = torch.sin(ang)[None, :, None, :]
        x0 = x[..., :half_r]
        x1 = x[..., half_d : half_d + half_r]
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
        if half_r < half_d:
            return torch.cat([y0, x[..., half_r:half_d], y1, x[..., half_d + half_r :]], dim=-1)
        return torch.cat([y0, y1], dim=-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, S, H = h.shape
        dt = self.wq.dtype
        xn = rmsnorm(h, self.attn_norm, self.rms_eps).to(dt)
        q = F.linear(xn, self.wq).float().view(B, S, self.n_head, self.head_dim)
        k = F.linear(xn, self.wk).float().view(B, S, self.n_kv, self.head_dim)
        v = (F.linear(xn, self.wv).float().view(B, S, self.n_kv, self.head_dim) if self.wv is not None else k)

        q = self._apply_rope(rmsnorm(q, self.q_norm, self.rms_eps))
        k = self._apply_rope(rmsnorm(k, self.k_norm, self.rms_eps))
        v = v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)

        gqa = self.n_head // self.n_kv
        k_exp = k.unsqueeze(3).expand(B, S, self.n_kv, gqa, self.head_dim).reshape(B, S, self.n_head, self.head_dim)
        v_exp = v.unsqueeze(3).expand(B, S, self.n_kv, gqa, self.head_dim).reshape(B, S, self.n_head, self.head_dim)
        # Gemma-4 uses scale=1.0 (QK-norm replaces 1/sqrt(d))
        scores = torch.einsum("bshd,bthd->bhst", q, k_exp)
        s_idx = torch.arange(S, device=h.device)[:, None]
        t_idx = torch.arange(S, device=h.device)[None, :]
        scores = scores.masked_fill((t_idx > s_idx)[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("bhst,bthd->bshd", probs, v_exp).reshape(B, S, self.n_head * self.head_dim).to(dt)
        o = F.linear(attn_out, self.wo).float()
        h = h + rmsnorm(o, self.post_attn_norm, self.rms_eps)

        # Parallel dense FFN + 128-expert GeGLU MoE
        xn1 = rmsnorm(h, self.ffn_norm, self.rms_eps).to(dt)
        g1 = F.linear(xn1, self.ffn_gate).float()
        u1 = F.linear(xn1, self.ffn_up).float()
        d1 = F.linear((F.gelu(g1, approximate="tanh") * u1).to(dt), self.ffn_down).float()
        o1 = rmsnorm(d1, self.ffn_post_norm_1, self.rms_eps)

        h_flat = h.reshape(-1, H)
        r_in = h_flat * torch.rsqrt(h_flat.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * self.gate_inp_scale * (1.0 / math.sqrt(float(H)))
        r_probs = torch.softmax(F.linear(r_in, self.router_w), dim=-1)
        top_w, top_ids = r_probs.topk(self.n_expert_used, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        if self.down_exps_scale is not None:
            top_w = top_w * self.down_exps_scale[top_ids]

        xn2_flat = rmsnorm(h_flat, self.pre_ffw_norm_2, self.rms_eps).to(dt)
        flat_tok = torch.arange(h_flat.shape[0], device=h.device).unsqueeze(1).expand_as(top_ids).reshape(-1)
        flat_exp = top_ids.reshape(-1)
        flat_w = top_w.reshape(-1)
        order = torch.argsort(flat_exp)
        s_tok, s_exp, s_w = flat_tok[order], flat_exp[order], flat_w[order]
        uniq_e, counts = torch.unique_consecutive(s_exp, return_counts=True)
        offsets = torch.cat([torch.zeros(1, device=h.device, dtype=counts.dtype), counts.cumsum(0)])
        routed = torch.zeros_like(h_flat)
        ff = self.ff_exp
        for idx, e_id in enumerate(uniq_e.tolist()):
            st, en = offsets[idx].item(), offsets[idx + 1].item()
            t_idx_e = s_tok[st:en]
            x_e = xn2_flat[t_idx_e]
            if self.gu_exps is not None:
                gu = F.linear(x_e, self.gu_exps[e_id]).float()
                ge, ue = gu[:, :ff], gu[:, ff:]
            else:
                ge = F.linear(x_e, self.gate_exps[e_id]).float()
                ue = F.linear(x_e, self.up_exps[e_id]).float()
            de = F.linear((F.gelu(ge, approximate="tanh") * ue).to(dt), self.dn_exps[e_id]).float()
            routed.index_add_(0, t_idx_e, de * s_w[st:en].unsqueeze(-1))

        o2 = rmsnorm(routed.view(B, S, H), self.ffn_post_norm_2, self.rms_eps)
        h = h + rmsnorm(o1 + o2, self.ffn_post_norm, self.rms_eps)
        if self.layer_output_scale is not None:
            h = h * self.layer_output_scale
        return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--rkce", required=True)
    ap.add_argument("--parity-rkce", default="")
    ap.add_argument("--src-layer", type=int, default=0)
    ap.add_argument("--provider-arch", required=True)
    ap.add_argument("--provider-mode", default="ngram_hash")
    ap.add_argument("--provider-fp", required=True)
    ap.add_argument("--pca-dim", type=int, default=0)
    ap.add_argument("--rank", type=int, default=768)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--gate-bias", type=float, default=-0.5)
    ap.add_argument("--delta-clip", type=float, default=0.35)
    ap.add_argument("--nonlinear-silu", action="store_true")
    ap.add_argument("--channel-gate", action="store_true")
    ap.add_argument("--ce-cap", type=float, default=8.0, help="Ignore OOD/prompt tokens with CE > ce_cap in CE loss (prevents RL-sharpened -it blowup)")
    ap.add_argument("--kl-beta", type=float, default=0.50)
    ap.add_argument("--shuf-kl-beta", type=float, default=1.0)
    ap.add_argument("--kl-every", type=int, default=4)
    ap.add_argument("--split-idx", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-windows", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="g4_26b_mid")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(20261130)
    np.random.seed(20261130)
    n_gpu = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if n_gpu >= 2 else dev0
    dev_head = torch.device("cuda:2") if n_gpu >= 3 else dev1

    h_w, e_w, y_w, meta = load_rkce_windows(args.rkce, args.src_layer, args.win_len)
    n_win = h_w.shape[0]
    tgt_l = int(meta["target_layer"])
    d_host, d_eng, hc = int(meta["d_host"]), int(meta["d_eng"]), int(meta["hc"])
    val_mask = np.zeros(n_win, dtype=bool)
    val_mask[::10] = True
    tr_idx, val_idx = np.where(~val_mask)[0], np.where(val_mask)[0]

    tail_ids = list(range(tgt_l + 1, 30))
    print(f"[G4Mid] Loaded {n_win}w x {args.win_len} @ L{tgt_l} -> blk.{tail_ids[0]}..{tail_ids[-1]} (d_host={d_host}, d_eng={d_eng})", flush=True)
    kv, tensors = load_gguf_subset(
        args.gguf,
        prefixes=tuple(f"blk.{il}." for il in tail_ids),
        exact=("output_norm.weight", "output.weight", "token_embd.weight", "rope_freqs.weight"),
    )
    split_idx = args.split_idx if n_gpu >= 2 else len(tail_ids)
    layers = nn.ModuleList([
        Gemma4LayerExact(kv, tensors, il, device=(dev0 if i < split_idx else dev1), dtype=torch.float16).eval()
        for i, il in enumerate(tail_ids)
    ])
    for p in layers.parameters():
        p.requires_grad_(False)
    out_norm = tensors["output_norm.weight"].to(device=dev_head, dtype=torch.float32)
    lm_head = (tensors["output.weight"] if "output.weight" in tensors else tensors["token_embd.weight"]).to(device=dev_head, dtype=torch.float16)
    rms_eps = float(kv.get("gemma4.attention.layer_norm_rms_epsilon", 1e-6))
    softcap = float(kv.get("gemma4.final_logit_softcapping", 30.0))
    del tensors
    torch.cuda.empty_cache()

    def forward_tail(h_in, use_ckpt=True):
        h = h_in[:, :, 0, :]
        for L in layers:
            if h.device != L.dev:
                h = h.to(L.dev)
            if use_ckpt and h.requires_grad:
                h = torch.utils.checkpoint.checkpoint(L, h, use_reentrant=False)
            else:
                h = L(h)
        if h.device != dev_head:
            h = h.to(dev_head)
        xn = rmsnorm(h, out_norm, rms_eps).to(lm_head.dtype)
        lg = F.linear(xn, lm_head).float()
        if softcap > 0.0:
            lg = softcap * torch.tanh(lg / softcap)
        return h, lg

    if args.parity_rkce:
        hp_w, _, yp_w, _ = load_rkce_windows(args.parity_rkce, 0, args.win_len)
        with torch.no_grad():
            h0 = torch.from_numpy(h_w[:1]).to(device=dev0, dtype=torch.float32)
            href = torch.from_numpy(hp_w[:1]).to(device=dev_head, dtype=torch.float32)[:, :, 0, :]
            yref = torch.from_numpy(yp_w[:1]).to(device=dev_head)
            hpy, lpy = forward_tail(h0, use_ckpt=False)
            lref = F.linear(rmsnorm(href, out_norm, rms_eps).to(lm_head.dtype), lm_head).float()
            if softcap > 0.0:
                lref = softcap * torch.tanh(lref / softcap)
            cos = F.cosine_similarity(hpy.reshape(-1, d_host), href.reshape(-1, d_host), dim=-1).mean().item()
            vm = yref >= 0
            nll_py = F.cross_entropy(lpy[vm], yref[vm]).item()
            nll_ref = F.cross_entropy(lref[vm], yref[vm]).item()
            print(f"[PARITY GATE G4-15L] cos={cos:.6f} NLL py={nll_py:.5f} vs ref={nll_ref:.5f} (diff={abs(nll_py-nll_ref):.5f})", flush=True)
            if cos < 0.990 or abs(nll_py - nll_ref) > 0.08:
                raise RuntimeError("PARITY GATE FAILED!")

    mu = e_w[tr_idx].astype(np.float32).reshape(-1, d_eng).mean(axis=0)
    mu_t = torch.from_numpy(mu).to(device=dev0, dtype=torch.float32)
    W_V = W_K = None
    d_in = d_eng
    if args.pca_dim > 0 and args.pca_dim < d_eng:
        with torch.no_grad():
            X = torch.from_numpy(e_w[tr_idx].reshape(-1, d_eng)[:: max(1, (len(tr_idx)*args.win_len)//32768)]).to(device=dev0, dtype=torch.float32) - mu_t
            evals, evecs = torch.linalg.eigh((X.T @ X) / float(X.shape[0]))
            idx = torch.argsort(evals, descending=True)
            evals, evecs = evals[idx], evecs[:, idx]
            k = min(args.pca_dim, int((evals > 1e-7).sum().item()))
            W_pca = (evecs[:, :k] * torch.rsqrt(evals[:k].clamp(min=1e-5)).unsqueeze(0)).T.contiguous()
            W_V = W_K = W_pca
            d_in = k
            print(f"[G4Mid] PCA {k}x{d_eng}", flush=True)

    bridge = RookeryGatedBridge(
        d_in, d_host, hc, args.rank, args.scale, 0.10, args.gate_bias,
        nonlinear_silu=args.nonlinear_silu, channel_gate=args.channel_gate,
    ).to(dev0)
    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_ep = max(1, (len(tr_idx) + args.batch_windows - 1) // args.batch_windows)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_ep, eta_min=args.lr * 0.05)

    @torch.no_grad()
    def eval_val(mode="real"):
        bridge.eval()
        tot_nll, tot_tok, h1 = 0.0, 0, 0
        for i in range(0, len(val_idx), args.batch_windows):
            idx = val_idx[i : i + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=dev0, dtype=torch.float32)
            yb = torch.from_numpy(y_w[idx]).to(device=dev_head)
            if mode == "base":
                h_in = hb
            else:
                ef = (torch.from_numpy(e_w[idx]).to(device=dev0, dtype=torch.float32) - mu_t).reshape(-1, d_eng)
                if mode == "shuf":
                    ef = ef[torch.randperm(ef.shape[0], device=dev0)]
                ev = F.linear(ef, W_V) if W_V is not None else ef
                h_in = bridge(hb.reshape(-1, hc, d_host), ev, ev).reshape(hb.shape)
            _, lg = forward_tail(h_in, use_ckpt=False)
            vm = yb >= 0
            tot_nll += F.cross_entropy(lg[vm], yb[vm], reduction="sum").item()
            h1 += (lg[vm].argmax(-1) == yb[vm]).sum().item()
            tot_tok += int(vm.sum().item())
        return tot_nll / tot_tok, 100.0 * h1 / tot_tok

    base_nll, base_h1 = eval_val("base")
    print(f"[BASE VAL] NLL={base_nll:.5f} PPL={math.exp(base_nll):.3f} top1={base_h1:.2f}%", flush=True)
    best_nll = base_nll
    best_sd = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        bridge.train()
        perm = tr_idx[np.random.permutation(len(tr_idx))]
        t_ep = time.time()
        for step_i, st in enumerate(range(0, len(perm), args.batch_windows)):
            idx = perm[st : st + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=dev0, dtype=torch.float32)
            ef = (torch.from_numpy(e_w[idx]).to(device=dev0, dtype=torch.float32) - mu_t).reshape(-1, d_eng)
            yb = torch.from_numpy(y_w[idx]).to(device=dev_head)
            vm = yb >= 0
            do_kl = (step_i % max(1, args.kl_every) == 0)
            blp = bp = None
            if do_kl:
                with torch.no_grad():
                    _, blg = forward_tail(hb, use_ckpt=False)
                    blp = F.log_softmax(blg[vm], dim=-1)
                    bp = blp.exp()
            ev = F.linear(ef, W_V) if W_V is not None else ef
            h_out, rel, _ = bridge(hb.reshape(-1, hc, d_host), ev, ev, return_stats=True)
            _, lg = forward_tail(h_out.reshape(hb.shape), use_ckpt=True)
            ce_v = F.cross_entropy(lg[vm], yb[vm], reduction="none")
            with torch.no_grad():
                w_s = 1.0 + 1.5 * torch.sigmoid(ce_v.detach() - 1.5)
                if args.ce_cap > 0.0:
                    w_s = w_s * (ce_v.detach() <= args.ce_cap).float()
                w_sum = w_s.mean().clamp(min=1e-6)
                w_s = w_s / w_sum
            ce = (ce_v * w_s).mean()
            loss = ce + 0.01 * rel.to(dev_head)
            if do_kl:
                kl = (bp * (blp - F.log_softmax(lg[vm], dim=-1))).sum(dim=-1).mean()
                loss = loss + args.kl_beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            del lg, loss, ce, h_out
            if do_kl and args.shuf_kl_beta > 0:
                ev_s = ev[torch.randperm(ev.shape[0], device=dev0)]
                hs = bridge(hb.reshape(-1, hc, d_host), ev_s, ev_s).reshape(hb.shape)
                _, lgs = forward_tail(hs, use_ckpt=True)
                shuf_loss = args.shuf_kl_beta * (bp * (blp - F.log_softmax(lgs[vm], dim=-1))).sum(dim=-1).mean()
                shuf_loss.backward()
                del lgs, shuf_loss, hs
            if do_kl:
                del blp, bp
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()
        vn, vh1 = eval_val("real")
        sn, _ = eval_val("shuf")
        print(f"[EP {ep}/{args.epochs}] val_PPL={math.exp(vn):.3f} (vs_BASE={vn-base_nll:+.5f}, top1={vh1:.2f}%) shuf-real={sn-vn:+.5f} ({time.time()-t_ep:.0f}s)", flush=True)
        if vn < best_nll and sn > vn:
            best_nll = vn
            best_sd = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}

    bridge.load_state_dict(best_sd)
    man = {
        "schema": "rookery.engram.adapter.v3",
        "provider_arch": args.provider_arch,
        "provider_mode": args.provider_mode,
        "provider_fingerprint": args.provider_fp,
        "host_arch": "gemma4",
        "host_n_layers": 30,
        "host_d_embd": d_host,
        "host_hc_mult": hc,
        "default_gate_bias": float(args.gate_bias),
        "calibration": f"{args.tag}_L{tgt_l}_r{args.rank}",
    }
    write_rkad_v3(args.out, tgt_l, args.src_layer, mu, bridge, man, args.delta_clip, W_V, W_K)
    print(f"[G4Mid] Saved {args.out} (best PPL={math.exp(best_nll):.3f} vs base {math.exp(base_nll):.3f}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
