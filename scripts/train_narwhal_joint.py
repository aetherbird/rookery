#!/usr/bin/env python3
"""
Joint Dual-Table Frozen-Host Mid-Layer Trainer for Narwhal (Inkling-2-Mini).

Trains TWO complementary conditional memory bridges simultaneously (e.g., Hashed N-gram
WTA-8B / Qwen3.8-WTA-4B + Collapsed Unigram Token Memory E4B+31B-PCA) through the exact
frozen Inkling-2-Mini postlude (blk.L+1..23 + depth_mix + output_norm + lm_head + softcap=30).

Because both bridges co-adapt jointly under shared surprisal-weighted CE + Host-KL +
per-bridge & joint contrastive shuffled-KL regularization, Table 1 and Table 2 learn
orthogonal specializations with zero cross-table interference and minimal thinking-token drift.

Exports two standard zero-overhead RKAD v3 files (--out1, --out2) directly usable with
rookery-server --engram / --engram2 (CompositeLayerHook) or inline GGUF packing.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_engram_midlayer import (
    FrozenInkling2GlobalMoeTail,
    RookeryGatedBridge,
    load_gguf_subset,
    load_provider_engram_kv,
    load_rkce_windows,
    rmsnorm,
    write_rkad_v3,
)


def fit_fold_matrix(
    e_tr_np: np.ndarray,
    mu_e_t: torch.Tensor,
    d_eng: int,
    kv_gguf: str,
    kv_tensor: str,
    kv_hc: int,
    src_layer: int,
    pca_dim: int,
    device: torch.device,
    tag: str,
):
    W_V_fold, W_K_fold = None, None
    d_in = d_eng
    f_tag = ""
    if kv_gguf:
        W_V_fold, W_K_fold, _ = load_provider_engram_kv(
            kv_gguf,
            src_layer=src_layer,
            tensor_name=kv_tensor,
            hc_provider=kv_hc,
            device=device,
            max_cols=d_eng,
        )
        with torch.no_grad():
            step_p = max(1, e_tr_np.shape[0] // 32768)
            X_sub = torch.from_numpy(e_tr_np[::step_p]).to(device=device, dtype=torch.float32) - mu_e_t
            v_rms = F.linear(X_sub, W_V_fold).pow(2).mean().sqrt().clamp(min=1e-5)
            k_rms = F.linear(X_sub, W_K_fold).pow(2).mean().sqrt().clamp(min=1e-5)
            W_V_fold = (W_V_fold / v_rms).contiguous()
            W_K_fold = (W_K_fold / k_rms).contiguous()
        d_in = int(W_V_fold.shape[0])
        f_tag = f"_nativekv{d_in}"
        print(f"[{tag}] NativeKV fold ({d_in}x{d_eng}) from {kv_gguf}", flush=True)
    elif pca_dim > 0 and pca_dim < d_eng:
        with torch.no_grad():
            step_p = max(1, e_tr_np.shape[0] // 32768)
            X_sub = torch.from_numpy(e_tr_np[::step_p]).to(device=device, dtype=torch.float32) - mu_e_t
            cov = (X_sub.T @ X_sub) / float(X_sub.shape[0])
            evals, evecs = torch.linalg.eigh(cov)
            idx_desc = torch.argsort(evals, descending=True)
            evals, evecs = evals[idx_desc], evecs[:, idx_desc]
            k = min(pca_dim, int((evals > 1e-7).sum().item()))
            var_exp = evals[:k].sum().item() / evals.clamp(min=0.0).sum().item()
            inv_std = torch.rsqrt(evals[:k].clamp(min=1e-5))
            W_pca = (evecs[:, :k] * inv_std.unsqueeze(0)).T.contiguous()
            W_V_fold, W_K_fold = W_pca, W_pca
            d_in = k
            f_tag = f"_pca{k}"
            print(f"[{tag}] Whitened PCA ({k}x{d_eng}): explained_var={100.0*var_exp:.1f}%", flush=True)
    return W_V_fold, W_K_fold, d_in, f_tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Inkling-2-Mini GGUF")
    ap.add_argument("--blocks-path", required=True, help="ROOKERY_DUMP_INK2_BLOCKS file")
    ap.add_argument("--rkce1", required=True, help="Table 1 RKCE dump (e.g. WTA-8B or Qwen3.8 WTA-4B)")
    ap.add_argument("--rkce2", required=True, help="Table 2 RKCE dump (e.g. E4B+31B-PCA)")
    ap.add_argument("--parity-rkce", default="", help="Optional L23 RKCE for parity gate")
    ap.add_argument("--src-layer1", type=int, default=0)
    ap.add_argument("--export-src-layer1", type=int, default=-1)
    ap.add_argument("--src-layer2", type=int, default=0)
    ap.add_argument("--export-src-layer2", type=int, default=-1)
    ap.add_argument("--provider1-arch", required=True)
    ap.add_argument("--provider1-mode", default="ngram_hash")
    ap.add_argument("--provider1-fp", required=True)
    ap.add_argument("--provider2-arch", required=True)
    ap.add_argument("--provider2-mode", default="unigram_ple")
    ap.add_argument("--provider2-fp", required=True)
    ap.add_argument("--engram1-kv-gguf", default="")
    ap.add_argument("--engram1-kv-tensor", default="")
    ap.add_argument("--engram1-kv-hc", type=int, default=4)
    ap.add_argument("--pca1-dim", type=int, default=0)
    ap.add_argument("--engram2-kv-gguf", default="")
    ap.add_argument("--engram2-kv-tensor", default="")
    ap.add_argument("--engram2-kv-hc", type=int, default=4)
    ap.add_argument("--pca2-dim", type=int, default=2048)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--rank1", type=int, default=512)
    ap.add_argument("--rank2", type=int, default=512)
    ap.add_argument("--scale1", type=float, default=0.5)
    ap.add_argument("--scale2", type=float, default=0.5)
    ap.add_argument("--gate-bias", type=float, default=-1.5)
    ap.add_argument("--delta-clip", type=float, default=0.10)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-windows", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--kl-beta", type=float, default=1.5)
    ap.add_argument("--shuf-kl-beta", type=float, default=2.0)
    ap.add_argument("--delta-reg", type=float, default=0.05)
    ap.add_argument("--surprisal-alpha", type=float, default=2.0)
    ap.add_argument("--surprisal-thresh", type=float, default=1.5)
    ap.add_argument("--out1", required=True)
    ap.add_argument("--out2", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261128)
    np.random.seed(20261128)

    h1_w, e1_w, y1_w, m1 = load_rkce_windows(args.rkce1, args.src_layer1, args.win_len)
    h2_w, e2_w, y2_w, m2 = load_rkce_windows(args.rkce2, args.src_layer2, args.win_len)
    n_win = min(h1_w.shape[0], h2_w.shape[0])
    h_w = h1_w[:n_win]
    y_w = y1_w[:n_win]
    e1_w = e1_w[:n_win]
    e2_w = e2_w[:n_win]
    assert m1["target_layer"] == m2["target_layer"], f"Layer mismatch: {m1['target_layer']} vs {m2['target_layer']}"
    assert np.array_equal(y1_w[:n_win], y2_w[:n_win]), "Target token mismatch between rkce1 and rkce2!"
    max_h_diff = float(np.abs(h1_w[:2].astype(np.float32) - h2_w[:2].astype(np.float32)).max())
    assert max_h_diff < 1e-2, f"Hidden state mismatch between rkce1 and rkce2: max_diff={max_h_diff}"
    tgt_l = m1["target_layer"]
    d_host = m1["d_host"]
    hc = m1["hc"]
    print(f"[JointDual] Loaded {n_win} windows x {args.win_len} @ L{tgt_l} (d_host={d_host}, d1={m1['d_eng']}, d2={m2['d_eng']}, max_h_diff={max_h_diff:.5f})", flush=True)

    # Split 90% train / 10% val (identical stride-based split)
    val_mask = np.zeros(n_win, dtype=bool)
    val_mask[::10] = True
    tr_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    n_tr, n_val = len(tr_idx), len(val_idx)

    # Load frozen Inkling-2-Mini tail layers
    kv, tensors = load_gguf_subset(
        args.gguf,
        prefixes=tuple(f"blk.{il}." for il in range(tgt_l + 1, 24)),
        exact=("output_norm.weight", "output.weight", "token_embd.weight", "output_res_query.weight"),
    )
    raw_blk = np.memmap(args.blocks_path, dtype=np.float16, mode="r")
    blocks_w = raw_blk[: n_win * args.win_len * 4 * d_host].reshape(n_win, args.win_len, 4, d_host)
    tail_ink2 = FrozenInkling2GlobalMoeTail(kv, tensors, device=device, dtype=torch.float16, start_layer=tgt_l + 1).eval()
    for p in tail_ink2.parameters():
        p.requires_grad_(False)

    def forward_tail(h_in: torch.Tensor, blk_in: torch.Tensor):
        h_m, lg = tail_ink2(h_in[:, :, 0, :], blk_in)
        return h_m.unsqueeze(2), lg

    if args.parity_rkce:
        hp_w, _, yp_w, _ = load_rkce_windows(args.parity_rkce, 0, args.win_len)
        with torch.no_grad():
            h0 = torch.from_numpy(h_w[:1]).to(device=device, dtype=torch.float32)
            blk0 = torch.from_numpy(np.array(blocks_w[:1], copy=True)).to(device=device, dtype=torch.float32)
            href = torch.from_numpy(hp_w[:1]).to(device=device, dtype=torch.float32)
            yref = torch.from_numpy(yp_w[:1]).to(device=device)
            hpy, lpy = forward_tail(h0, blk0)
            xn = rmsnorm(href[:, :, 0, :], tail_ink2.out_norm, tail_ink2.rms_eps).to(tail_ink2.lm_head.dtype)
            lref = F.linear(xn, tail_ink2.lm_head).float()
            if tail_ink2.logit_softcap > 0.0:
                lref = tail_ink2.logit_softcap * torch.tanh(lref / tail_ink2.logit_softcap)
            cos = F.cosine_similarity(hpy.reshape(-1, d_host), href.reshape(-1, d_host), dim=-1).mean().item()
            vm = yref >= 0
            nll_py = F.cross_entropy(lpy[vm], yref[vm]).item()
            nll_ref = F.cross_entropy(lref[vm], yref[vm]).item()
            print(f"[PARITY GATE] cos={cos:.6f}, NLL py={nll_py:.5f} vs ref={nll_ref:.5f} (diff={abs(nll_py-nll_ref):.5f})", flush=True)
            if cos < 0.995 or abs(nll_py - nll_ref) > 0.05:
                raise RuntimeError("PARITY GATE FAILED!")

    mu1 = e1_w[tr_idx].astype(np.float32).reshape(-1, m1["d_eng"]).mean(axis=0)
    mu2 = e2_w[tr_idx].astype(np.float32).reshape(-1, m2["d_eng"]).mean(axis=0)
    mu1_t = torch.from_numpy(mu1).to(device=device, dtype=torch.float32)
    mu2_t = torch.from_numpy(mu2).to(device=device, dtype=torch.float32)

    exp_src1 = args.export_src_layer1 if args.export_src_layer1 >= 0 else args.src_layer1
    exp_src2 = args.export_src_layer2 if args.export_src_layer2 >= 0 else args.src_layer2

    W1_V, W1_K, d1_in, f1_tag = fit_fold_matrix(
        e1_w[tr_idx].reshape(-1, m1["d_eng"]), mu1_t, m1["d_eng"],
        args.engram1_kv_gguf, args.engram1_kv_tensor, args.engram1_kv_hc, exp_src1, args.pca1_dim, device, "Table1"
    )
    W2_V, W2_K, d2_in, f2_tag = fit_fold_matrix(
        e2_w[tr_idx].reshape(-1, m2["d_eng"]), mu2_t, m2["d_eng"],
        args.engram2_kv_gguf, args.engram2_kv_tensor, args.engram2_kv_hc, exp_src2, args.pca2_dim, device, "Table2"
    )

    b1 = RookeryGatedBridge(d1_in, d_host, hc, args.rank1, args.scale1, args.dropout, args.gate_bias).to(device)
    b2 = RookeryGatedBridge(d2_in, d_host, hc, args.rank2, args.scale2, args.dropout, args.gate_bias).to(device)

    def apply_bridge(bridge, h_flat, e_flat, WV, WK, scale_mult: float = 1.0):
        ev = F.linear(e_flat, WV) if WV is not None else e_flat
        ek = F.linear(e_flat, WK) if WK is not None else ev
        h_out, rel_n, gm = bridge(h_flat, ev, ek, return_stats=True)
        delta = (h_out - h_flat) * scale_mult
        return delta, rel_n, gm

    @torch.no_grad()
    def eval_val(mode: str = "both"):
        b1.eval()
        b2.eval()
        tot_base, tot_nll, tot_tok = 0.0, 0.0, 0
        h1_ok = 0
        r1_sum, r2_sum, n_b = 0.0, 0.0, 0
        gen = torch.Generator().manual_seed(1337)
        for i in range(0, n_val, args.batch_windows):
            idx = val_idx[i : i + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=device, dtype=torch.float32)
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(device=device, dtype=torch.float32)
            e1b = (torch.from_numpy(e1_w[idx]).to(device=device, dtype=torch.float32) - mu1_t).reshape(-1, m1["d_eng"])
            e2b = (torch.from_numpy(e2_w[idx]).to(device=device, dtype=torch.float32) - mu2_t).reshape(-1, m2["d_eng"])
            yb = torch.from_numpy(y_w[idx]).to(device=device)
            if mode in ("shuf1", "shuf_both"):
                p1 = torch.randperm(e1b.shape[0], generator=gen)
                e1b = e1b[p1]
            if mode in ("shuf2", "shuf_both"):
                p2 = torch.randperm(e2b.shape[0], generator=gen)
                e2b = e2b[p2]
            valid = yb >= 0
            _, base_lg = forward_tail(hb, blkb)
            hf = hb.reshape(-1, hc, d_host)
            d1, r1, _ = apply_bridge(b1, hf, e1b, W1_V, W1_K, 0.0 if mode == "only2" else 1.0)
            # CompositeLayerHook applies bridge2 sequentially on (h + d1)!
            d2, r2, _ = apply_bridge(b2, hf + d1, e2b, W2_V, W2_K, 0.0 if mode == "only1" else 1.0)
            h_inj = (hf + d1 + d2).reshape(hb.shape)
            _, lg = forward_tail(h_inj, blkb)
            tot_base += F.cross_entropy(base_lg[valid], yb[valid], reduction="sum").item()
            tot_nll += F.cross_entropy(lg[valid], yb[valid], reduction="sum").item()
            h1_ok += (lg[valid].argmax(-1) == yb[valid]).sum().item()
            tot_tok += int(valid.sum().item())
            r1_sum += r1.item()
            r2_sum += r2.item()
            n_b += 1
        return tot_base / tot_tok, tot_nll / tot_tok, 100.0 * h1_ok / tot_tok, r1_sum / n_b, r2_sum / n_b

    b_nll, _, _, _, _ = eval_val("both")
    b_ppl = math.exp(b_nll)
    print(f"[Baseline Val L{tgt_l}] NLL={b_nll:.5f}, PPL={b_ppl:.3f}", flush=True)

    params = list(b1.parameters()) + list(b2.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    total_steps = max(1, args.epochs * max(1, (n_tr + args.batch_windows - 1) // args.batch_windows))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    best_nll = b_nll
    best_s1 = {k: v.detach().cpu().clone() for k, v in b1.state_dict().items()}
    best_s2 = {k: v.detach().cpu().clone() for k, v in b2.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        b1.train()
        b2.train()
        perm_w = tr_idx[np.random.permutation(n_tr)]
        tr_ce, tr_kl, tr_skl, steps = 0.0, 0.0, 0.0, 0
        for i in range(0, n_tr, args.batch_windows):
            idx = perm_w[i : i + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=device, dtype=torch.float32)
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(device=device, dtype=torch.float32)
            e1b = (torch.from_numpy(e1_w[idx]).to(device=device, dtype=torch.float32) - mu1_t).reshape(-1, m1["d_eng"])
            e2b = (torch.from_numpy(e2_w[idx]).to(device=device, dtype=torch.float32) - mu2_t).reshape(-1, m2["d_eng"])
            yb = torch.from_numpy(y_w[idx]).to(device=device)
            valid = yb >= 0

            with torch.no_grad():
                _, base_lg = forward_tail(hb, blkb)
                base_lp = F.log_softmax(base_lg[valid], dim=-1)
                base_p = base_lp.exp()
                base_nll_tok = -base_lp.gather(1, yb[valid].unsqueeze(1)).squeeze(1)
                if args.surprisal_alpha > 0.0:
                    surp = torch.sigmoid((base_nll_tok - args.surprisal_thresh) * 2.0)
                    ce_w = (1.0 + args.surprisal_alpha * surp)
                    ce_w = ce_w / ce_w.mean().clamp(min=1e-6)
                    kl_w = (1.0 + args.surprisal_alpha * (1.0 - surp))
                    kl_w = kl_w / kl_w.mean().clamp(min=1e-6)
                else:
                    ce_w = torch.ones_like(base_nll_tok)
                    kl_w = torch.ones_like(base_nll_tok)

            hf = hb.reshape(-1, hc, d_host)
            d1, r1, _ = apply_bridge(b1, hf, e1b, W1_V, W1_K)
            d2, r2, _ = apply_bridge(b2, hf + d1, e2b, W2_V, W2_K)
            _, lg = forward_tail((hf + d1 + d2).reshape(hb.shape), blkb)
            lp = F.log_softmax(lg[valid], dim=-1)
            ce = (-lp.gather(1, yb[valid].unsqueeze(1)).squeeze(1) * ce_w).mean()
            kl = ((base_p * (base_lp - lp)).sum(dim=-1) * kl_w).mean()
            loss = ce + args.kl_beta * kl + args.delta_reg * (r1 ** 2 + r2 ** 2)

            skl_v = 0.0
            if args.shuf_kl_beta > 0.0:
                # Alternate shuffling bridge1, bridge2, or both so each bridge is strictly silent on noise
                p1 = torch.randperm(e1b.shape[0], device=device)
                p2 = torch.randperm(e2b.shape[0], device=device)
                d1s, _, _ = apply_bridge(b1, hf, e1b[p1], W1_V, W1_K)
                d2s, _, _ = apply_bridge(b2, hf + d1s, e2b[p2], W2_V, W2_K)
                _, lg_s = forward_tail((hf + d1s + d2s).reshape(hb.shape), blkb)
                lp_s = F.log_softmax(lg_s[valid], dim=-1)
                skl = (base_p * (base_lp - lp_s)).sum(dim=-1).mean()
                # Also penalize single-bridge noise on alternate steps
                if steps % 2 == 0:
                    d1_only_s, _, _ = apply_bridge(b1, hf, e1b[p1], W1_V, W1_K)
                    _, lg_s1 = forward_tail((hf + d1_only_s).reshape(hb.shape), blkb)
                    skl1 = (base_p * (base_lp - F.log_softmax(lg_s1[valid], dim=-1))).sum(dim=-1).mean()
                    skl = 0.5 * (skl + skl1)
                else:
                    d2_only_s, _, _ = apply_bridge(b2, hf, e2b[p2], W2_V, W2_K)
                    _, lg_s2 = forward_tail((hf + d2_only_s).reshape(hb.shape), blkb)
                    skl2 = (base_p * (base_lp - F.log_softmax(lg_s2[valid], dim=-1))).sum(dim=-1).mean()
                    skl = 0.5 * (skl + skl2)
                loss = loss + args.shuf_kl_beta * skl
                skl_v = skl.item()

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            tr_ce += ce.item()
            tr_kl += kl.item()
            tr_skl += skl_v
            steps += 1

        _, nll_both, t1_both, r1_v, r2_v = eval_val("both")
        _, nll_o1, _, _, _ = eval_val("only1")
        _, nll_o2, _, _, _ = eval_val("only2")
        _, nll_sb, _, _, _ = eval_val("shuf_both")
        p_both, p_o1, p_o2, p_sb = math.exp(nll_both), math.exp(nll_o1), math.exp(nll_o2), math.exp(nll_sb)
        print(
            f"[Ep {ep:2d}] CE={tr_ce/steps:.4f} KL={tr_kl/steps:.4f} sKL={tr_skl/steps:.4f} "
            f"r1={r1_v:.4f} r2={r2_v:.4f} | BOTH={p_both:.3f} ({p_both-b_ppl:+.3f}, top1={t1_both:.2f}%) "
            f"B1={p_o1:.3f} B2={p_o2:.3f} | SHUF={p_sb:.3f} (gap={p_sb-p_both:+.3f})",
            flush=True,
        )
        if nll_both < best_nll and nll_sb >= b_nll - 0.008 and nll_both < nll_sb:
            best_nll = nll_both
            best_s1 = {k: v.detach().cpu().clone() for k, v in b1.state_dict().items()}
            best_s2 = {k: v.detach().cpu().clone() for k, v in b2.state_dict().items()}

    b1.load_state_dict(best_s1)
    b2.load_state_dict(best_s2)

    man1 = {
        "schema": "rookery.engram.adapter.v3",
        "provider_arch": args.provider1_arch,
        "provider_mode": args.provider1_mode,
        "provider_fingerprint": args.provider1_fp,
        "host_arch": "inkling2_loop",
        "host_n_layers": 24,
        "host_d_embd": d_host,
        "host_hc_mult": hc,
        "default_gate_bias": float(args.gate_bias),
        "calibration": f"narwhal_joint_L{tgt_l}_W{n_tr}x{args.win_len}_r{args.rank1}{f1_tag}",
    }
    man2 = {
        "schema": "rookery.engram.adapter.v3",
        "provider_arch": args.provider2_arch,
        "provider_mode": args.provider2_mode,
        "provider_fingerprint": args.provider2_fp,
        "host_arch": "inkling2_loop",
        "host_n_layers": 24,
        "host_d_embd": d_host,
        "host_hc_mult": hc,
        "default_gate_bias": float(args.gate_bias),
        "calibration": f"narwhal_joint_L{tgt_l}_W{n_tr}x{args.win_len}_r{args.rank2}{f2_tag}",
    }
    write_rkad_v3(args.out1, tgt_l, exp_src1, mu1, b1, man1, args.delta_clip, W1_V, W1_K)
    write_rkad_v3(args.out2, tgt_l, exp_src2, mu2, b2, man2, args.delta_clip, W2_V, W2_K)
    print(f"[JointDual] Saved {args.out1} & {args.out2} (best BOTH PPL={math.exp(best_nll):.3f} vs base {b_ppl:.3f}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
