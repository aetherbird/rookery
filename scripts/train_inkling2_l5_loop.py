#!/usr/bin/env python3
"""
Exact 3x-Looped-Core End-to-End Trainer for Inkling-2-Mini L5 Engram + Co-Adapted LoRA.

Differentiates cleanly from L5 (post-prelude, right before rt.d_prelude snapshot) through ALL
42 downstream logical layers of Inkling-2-Mini:
  - Pass 0: looped core blk.[6..17] (has_messages=False)
  - Pass 1: looped core blk.[6..17] (has_messages=True, reset cur = d_prelude)
  - Pass 2: looped core blk.[6..17] (has_messages=True, reset cur = d_prelude)
  - Postlude: blk.[18..23] -> output_depth_mix -> output_norm -> lm_head -> softcap=30

Splits the 18 physical layers across 2 GPUs (e.g. 2x V100-32GB: L6..L14 on dev0, L15..L23 + lm_head on dev1)
with gradient checkpointing per layer so full 3x-looped backprop fits comfortably in ~18 GiB/GPU.

Supports 3 matched scientific modes on identical windows/steps/seed:
  1. engram-only : widened L5 RKAD v3 bridge (single or dual table), zero host weight changes
  2. lora-only   : rank-r attention LoRA (wq, wk, wv, wo) on looped core L6..L17 (strict control!)
  3. lora+engram : joint L5 Engram bridge + looped core L6..L17 attention LoRA
"""
import argparse
import json
import math
import os
import struct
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


class LoRALinearDelta(nn.Module):
    """Low-rank delta B @ (A @ x) * (alpha / r), initialized to exact zero output."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, device: torch.device):
        super().__init__()
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x.float(), self.A), self.B) * self.scale


class Inkling2FullLayer(nn.Module):
    """Exact PyTorch replica of any Inkling-2-Mini physical layer ip in [6..23],
    including cross-pass loop control (msg_query + q/k/v/ffn ctrl_down/gain/forget),
    ip % 6 == 0 block-residual boundary reset, and optional attention q/k/v/o LoRA."""

    def __init__(
        self,
        kv: dict,
        tensors: dict,
        layer_idx: int,
        device: torch.device,
        dtype=torch.float16,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
    ):
        super().__init__()
        self.ip = layer_idx
        self.dev = device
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

        def reg(name, t, dt=dtype):
            self.register_buffer(name, t.to(device=device, dtype=dt))

        if self.is_swa:
            reg("attn_res_q", tensors[pfx + "attn_res_query.weight"].reshape(self.H), torch.float32)
            reg("attn_norm", tensors[pfx + "attn_norm.weight"], torch.float32)
        else:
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
        exp_b = tensors.get(pfx + "exp_probs_b.bias", torch.zeros(self.n_expert))
        reg("exp_bias", exp_b, torch.float32)
        reg("gu_exps", tensors[pfx + "ffn_gate_up_exps.weight"])
        reg("dn_exps", tensors[pfx + "ffn_down_exps.weight"])

        # Loop control weights (present for ip in [core_start, core_end))
        self.has_loop_ctrl = (pfx + "loop_msg_query.weight") in tensors
        if self.has_loop_ctrl:
            reg("msg_query", tensors[pfx + "loop_msg_query.weight"].reshape(4, self.H), torch.float32)
            for c, cname in enumerate(("q", "k", "v", "ffn")):
                cpfx = f"{pfx}loop_{cname}_ctrl_"
                reg(f"ctrl_down_{c}", tensors[cpfx + "down.weight"], torch.float32)
                reg(f"ctrl_gain_{c}", tensors[cpfx + "gain.weight"], torch.float32)
                reg(f"ctrl_forg_{c}", tensors[cpfx + "forget.weight"], torch.float32)

        # Optional attention LoRA (q, k, v, o)
        self.has_lora = lora_rank > 0
        if self.has_lora:
            d_q = self.n_head * self.head_dim
            d_kv = self.n_kv * self.head_dim
            self.lora_q = LoRALinearDelta(self.H, d_q, lora_rank, lora_alpha, device)
            self.lora_k = LoRALinearDelta(self.H, d_kv, lora_rank, lora_alpha, device)
            self.lora_v = LoRALinearDelta(self.H, d_kv, lora_rank, lora_alpha, device)
            self.lora_o = LoRALinearDelta(d_q, self.H, lora_rank, lora_alpha, device)

    def _depth_mix(self, blocks: torch.Tensor, cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        # blocks: [B, S, N, H], cur: [B, S, H]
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

    def _shortconv(self, x: torch.Tensor, w: torch.Tensor, dyn: torch.Tensor = None) -> torch.Tensor:
        B, S, C = x.shape
        x_pad = F.pad(x, (0, 0, 3, 0))
        s0 = x_pad[:, 0:S, :]
        s1 = x_pad[:, 1:S + 1, :]
        s2 = x_pad[:, 2:S + 2, :]
        xt = x_pad[:, 3:S + 3, :]
        acc = s0 * w[:, 0] + s1 * w[:, 1] + s2 * w[:, 2] + xt * w[:, 3]
        if dyn is not None:
            hd = C // self.n_kv
            d_exp = dyn.unsqueeze(3).expand(B, S, self.n_kv, hd, 4).reshape(B, S, C, 4)
            acc = acc + d_exp[..., 0] * xt + d_exp[..., 1] * s2 + d_exp[..., 2] * s1 + d_exp[..., 3] * s0
            inv_scale = 1.0 / 3.0
        else:
            inv_scale = 1.0 / math.sqrt(5.0)
        return (xt + acc) * inv_scale

    def _l2_clip(self, x: torch.Tensor, scale_w: torch.Tensor, thresh: float, apply_tau: bool) -> torch.Tensor:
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
        blocks: torch.Tensor,
        bank: torch.Tensor = None,
        bank_out: torch.Tensor = None,
    ):
        B, S, H = h.shape
        dt = self.wq.dtype
        inp_sa = h

        has_messages = (bank is not None and bank_out is not None and self.has_loop_ctrl)
        if has_messages:
            messages = self._depth_mix(bank, bank_out, self.msg_query)  # [B, S, 4, H]
        else:
            messages = None

        if self.is_swa:
            mixed1 = self._depth_mix(blocks, h, self.attn_res_q)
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
            mixed3 = self._depth_mix(blocks, h, self.attn_res_q)
            inp_q, inp_k, inp_v = mixed3[:, :, 0, :], mixed3[:, :, 1, :], mixed3[:, :, 2, :]
            if has_messages:
                inp_q = self._apply_ctrl(inp_q, messages[:, :, 0, :], 0)
                inp_k = self._apply_ctrl(inp_k, messages[:, :, 1, :], 1)
                inp_v = self._apply_ctrl(inp_v, messages[:, :, 2, :], 2)
            nq = rmsnorm(inp_q, self.q_norm, self.rms_eps).to(dt)
            nk = rmsnorm(inp_k, self.k_norm, self.rms_eps).to(dt)
            nv = rmsnorm(inp_v, self.v_norm, self.rms_eps).to(dt)
            k_dyn = F.linear(nk, self.wk_dyn).float().view(B, S, self.n_kv, 4)
            v_dyn = F.linear(nv, self.wv_dyn).float().view(B, S, self.n_kv, 4)

        q_flat = F.linear(nq, self.wq).float()
        k_raw = F.linear(nk, self.wk).float()
        v_raw = F.linear(nv, self.wv).float()
        if self.has_lora:
            q_flat = q_flat + self.lora_q(nq)
            k_raw = k_raw + self.lora_k(nk)
            v_raw = v_raw + self.lora_v(nv)

        q = q_flat.view(B, S, self.n_head, self.head_dim)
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
        if self.has_lora:
            wo_raw = wo_raw + self.lora_o(attn_out_g)

        # Block residual boundary update (exact match to inkling2_loop.cu lines 766-774)
        if self.ip % self.attn_res_block_size == 0:
            h = self._shortconv(wo_raw, self.attn_pconv, None)
            blocks = torch.cat([blocks, inp_sa.unsqueeze(2)], dim=2)
        else:
            h = inp_sa + self._shortconv(wo_raw, self.attn_pconv, None)

        # FFN Depth Mix + Loop Control + MoE
        ffn_x = self._depth_mix(blocks, h, self.ffn_res_q)
        if has_messages:
            ffn_x = self._apply_ctrl(ffn_x, messages[:, :, 3, :], 3)
        xn2 = rmsnorm(ffn_x, self.ffn_norm, self.rms_eps)
        xn2_flat = xn2.reshape(-1, H)
        xn2_dt = xn2_flat.to(dt)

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
        uniq_e, counts = torch.unique_consecutive(s_exp, return_counts=True)
        offsets = torch.cat([torch.zeros(1, device=h.device, dtype=counts.dtype), counts.cumsum(0)])
        routed_acc = torch.zeros_like(xn2_flat)
        ff = self.ff_exp
        for idx, e_id in enumerate(uniq_e.tolist()):
            st, en = offsets[idx].item(), offsets[idx + 1].item()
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
        return h, blocks


class Inkling2LoopedTail(nn.Module):
    """Exact 2-GPU pipelined L5 -> [6..17]x3 -> [18..23] -> output_depth_mix -> lm_head."""

    def __init__(
        self,
        kv: dict,
        tensors: dict,
        dev0: torch.device,
        dev1: torch.device,
        split_ip: int = 15,
        dtype=torch.float16,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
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
        self.dev0 = dev0
        self.dev1 = dev1
        self.split_ip = split_ip

        self.layers = nn.ModuleDict()
        for ip in range(self.core_start, 24):
            d = dev0 if ip < split_ip else dev1
            lr_ip = lora_rank if (self.core_start <= ip < self.core_end) else 0
            self.layers[str(ip)] = Inkling2FullLayer(
                kv, tensors, ip, device=d, dtype=dtype, lora_rank=lr_ip, lora_alpha=lora_alpha
            )

        self.register_buffer("out_res_q", tensors["output_res_query.weight"].reshape(self.H).to(device=dev1, dtype=torch.float32))
        self.register_buffer("out_norm", tensors["output_norm.weight"].to(device=dev1, dtype=torch.float32))
        self.register_buffer("lm_head", tensors["output.weight"][: self.n_vocab_unpadded].to(device=dev1, dtype=dtype))

    def lora_parameters(self):
        params = []
        for ip in range(self.core_start, self.core_end):
            L = self.layers[str(ip)]
            if L.has_lora:
                params.extend(L.lora_q.parameters())
                params.extend(L.lora_k.parameters())
                params.extend(L.lora_v.parameters())
                params.extend(L.lora_o.parameters())
        return params

    def _run_layer(self, ip: int, h: torch.Tensor, blocks: torch.Tensor, bank, bank_out, use_ckpt: bool):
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
        if use_ckpt and (h.requires_grad or L.has_lora):
            if bank is None:
                return torch.utils.checkpoint.checkpoint(
                    lambda _h, _b: L(_h, _b, None, None), h, blocks, use_reentrant=False
                )
            return torch.utils.checkpoint.checkpoint(
                lambda _h, _b, _bk, _bo: L(_h, _b, _bk, _bo), h, blocks, bank, bank_out, use_reentrant=False
            )
        return L(h, blocks, bank, bank_out)

    def forward(self, h_prelude: torch.Tensor, blocks_pre: torch.Tensor, use_ckpt: bool = True):
        # h_prelude: [B, S, H] on dev0; blocks_pre: [B, S, 1, H] on dev0
        n_pre_blk = self.core_start // self.attn_res_block_size  # 1
        n_bank = (self.core_end - self.core_start) // self.attn_res_block_size - 1  # 1
        bank = None
        bank_out = None
        cur = h_prelude
        blocks = blocks_pre

        for p in range(self.n_passes):
            if p > 0:
                bank = blocks[:, :, n_pre_blk + 1 : n_pre_blk + 1 + n_bank, :]
                bank_out = cur
                cur = h_prelude
                blocks = blocks_pre
            for ip in range(self.core_start, self.core_end):
                cur, blocks = self._run_layer(ip, cur, blocks, bank if p > 0 else None, bank_out if p > 0 else None, use_ckpt)

        # Postlude [18..23]
        for ip in range(self.core_end, 24):
            cur, blocks = self._run_layer(ip, cur, blocks, None, None, use_ckpt)

        # Output depth mix + norm + lm_head on dev1
        L23 = self.layers["23"]
        h_mixed = L23._depth_mix(blocks, cur, self.out_res_q)
        x_out = rmsnorm(h_mixed, self.out_norm, self.rms_eps).to(self.lm_head.dtype)
        logits = F.linear(x_out, self.lm_head).float()
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return h_mixed, logits


def write_rklo_v1(path: str, tail: Inkling2LoopedTail, meta: dict):
    """Compact binary LoRA sidecar for rookery-server --lora (RKLO v1).
    Header: magic b'RKLO', u32 version=1, u32 json_len, json bytes, u32 n_entries,
    then per entry: u32 layer_ip, u32 target_id (0=q,1=k,2=v,3=o), u32 in_dim, u32 out_dim, u32 rank, f32 scale,
    f16 A[rank, in_dim], f16 B[out_dim, rank]."""
    entries = []
    for ip in range(tail.core_start, tail.core_end):
        L = tail.layers[str(ip)]
        if not L.has_lora:
            continue
        for tid, mod in enumerate((L.lora_q, L.lora_k, L.lora_v, L.lora_o)):
            A_f16 = mod.A.detach().cpu().to(torch.float16).contiguous().numpy()
            B_f16 = mod.B.detach().cpu().to(torch.float16).contiguous().numpy()
            entries.append((ip, tid, A_f16.shape[1], B_f16.shape[0], mod.rank, mod.scale, A_f16, B_f16))
    jb = json.dumps(meta).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"RKLO")
        f.write(struct.pack("<II", 1, len(jb)))
        f.write(jb)
        f.write(struct.pack("<I", len(entries)))
        for ip, tid, in_d, out_d, r, sc, A_f16, B_f16 in entries:
            f.write(struct.pack("<IIIIIf", ip, tid, in_d, out_d, r, float(sc)))
            f.write(A_f16.tobytes())
            f.write(B_f16.tobytes())
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"[RKLO v1] Saved {path} ({len(entries)} LoRA matrices, {sz_mb:.2f} MiB)", flush=True)


def load_rkad_v3_into_bridge(path: str, bridge: RookeryGatedBridge, device: torch.device):
    """Warm-start RookeryGatedBridge (and return saved mu_e) from an existing RKAD v3 file."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"RKAD", f"Bad RKAD magic in {path}"
        ver, n_hooks, d_eng, d_host, rank_hdr, _ = struct.unpack("<6I", f.read(24))
        assert ver == 3 and n_hooks == 1, f"Unsupported RKAD v{ver} n_hooks={n_hooks}"
        mlen = struct.unpack("<I", f.read(4))[0]
        _ = f.read(mlen)
        tgt_l, src_l, sc, rank, hflags, dclip = struct.unpack("<2if2If", f.read(24))
        assert d_eng == bridge.A_v.shape[1] and d_host == bridge.d_host and rank == bridge.rank, (
            f"Shape mismatch loading {path}: ({d_eng},{d_host},{rank}) vs ({bridge.A_v.shape[1]},{bridge.d_host},{bridge.rank})"
        )
        mu_e = np.frombuffer(f.read(d_eng * 4), dtype=np.float32).copy() if (hflags & 1) else None
        av = np.frombuffer(f.read(bridge.A_v.numel() * 4), dtype=np.float32).reshape(bridge.A_v.shape).copy()
        bv = np.frombuffer(f.read(bridge.B_v.numel() * 4), dtype=np.float32).reshape(bridge.B_v.shape).copy()
        ak = np.frombuffer(f.read(bridge.A_k.numel() * 4), dtype=np.float32).reshape(bridge.A_k.shape).copy()
        bk = np.frombuffer(f.read(bridge.B_k.numel() * 4), dtype=np.float32).reshape(bridge.B_k.shape).copy()
        gw = np.frombuffer(f.read(bridge.gate_w.numel() * 4), dtype=np.float32).reshape(bridge.gate_w.shape).copy()
    with torch.no_grad():
        bridge.A_v.copy_(torch.from_numpy(av).to(device))
        bridge.B_v.copy_(torch.from_numpy(bv).to(device))
        bridge.A_k.copy_(torch.from_numpy(ak).to(device))
        bridge.B_k.copy_(torch.from_numpy(bk).to(device))
        bridge.gate_w.copy_(torch.from_numpy(gw).to(device))
    print(f"[WarmStart] Loaded RKAD v3 {path} (L{tgt_l}, rank={rank}, scale={sc:.3f}, clip={dclip:.3f})", flush=True)
    return mu_e


def fit_fold(e_tr_np, mu_t, d_eng, kv_gguf, kv_tensor, kv_hc, src_layer, pca_dim, device, tag):
    W_V, W_K = None, None
    d_in = d_eng
    ftag = ""
    if kv_gguf:
        W_V, W_K, _ = load_provider_engram_kv(
            kv_gguf, src_layer=src_layer, tensor_name=kv_tensor, hc_provider=kv_hc, device=device, max_cols=d_eng
        )
        with torch.no_grad():
            step_p = max(1, e_tr_np.shape[0] // 32768)
            X_sub = torch.from_numpy(e_tr_np[::step_p]).to(device=device, dtype=torch.float32) - mu_t
            v_rms = F.linear(X_sub, W_V).pow(2).mean().sqrt().clamp(min=1e-5)
            k_rms = F.linear(X_sub, W_K).pow(2).mean().sqrt().clamp(min=1e-5)
            W_V = (W_V / v_rms).contiguous()
            W_K = (W_K / k_rms).contiguous()
        d_in = int(W_V.shape[0])
        ftag = f"_nativekv{d_in}"
        print(f"[{tag}] NativeKV fold ({d_in}x{d_eng})", flush=True)
    elif pca_dim > 0 and pca_dim < d_eng:
        with torch.no_grad():
            step_p = max(1, e_tr_np.shape[0] // 32768)
            X_sub = torch.from_numpy(e_tr_np[::step_p]).to(device=device, dtype=torch.float32) - mu_t
            cov = (X_sub.T @ X_sub) / float(X_sub.shape[0])
            evals, evecs = torch.linalg.eigh(cov)
            idx = torch.argsort(evals, descending=True)
            evals, evecs = evals[idx], evecs[:, idx]
            k = min(pca_dim, int((evals > 1e-7).sum().item()))
            var_exp = evals[:k].sum().item() / evals.clamp(min=0.0).sum().item()
            inv_std = torch.rsqrt(evals[:k].clamp(min=1e-5))
            W_pca = (evecs[:, :k] * inv_std.unsqueeze(0)).T.contiguous()
            W_V, W_K = W_pca, W_pca
            d_in = k
            ftag = f"_pca{k}"
            print(f"[{tag}] Whitened PCA ({k}x{d_eng}): var={100.0 * var_exp:.1f}%", flush=True)
    return W_V, W_K, d_in, ftag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["engram-only", "lora-only", "lora+engram"], required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--blocks-path", required=True, help="ROOKERY_DUMP_INK2_BLOCKS at L5 (1 block/tok)")
    ap.add_argument("--rkce1", required=True, help="Primary L5 RKCE file")
    ap.add_argument("--rkce2", default="", help="Optional second L5 RKCE file for dual-table L5")
    ap.add_argument("--parity-rkce", default="", help="L23 RKCE for exact 42-layer parity gate")
    ap.add_argument("--src-layer1", type=int, default=0)
    ap.add_argument("--src-layer2", type=int, default=0)
    ap.add_argument("--provider1-arch", default="inkling2_western")
    ap.add_argument("--provider1-mode", default="ngram_hash")
    ap.add_argument("--provider1-fp", default="")
    ap.add_argument("--provider2-arch", default="gemma4")
    ap.add_argument("--provider2-mode", default="unigram_ple")
    ap.add_argument("--provider2-fp", default="")
    ap.add_argument("--pca1-dim", type=int, default=0)
    ap.add_argument("--pca2-dim", type=int, default=2048)
    ap.add_argument("--kv1-gguf", default="")
    ap.add_argument("--kv1-tensor", default="")
    ap.add_argument("--kv1-hc", type=int, default=4)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--rank1", type=int, default=1024)
    ap.add_argument("--rank2", type=int, default=512)
    ap.add_argument("--scale1", type=float, default=1.0)
    ap.add_argument("--scale2", type=float, default=0.5)
    ap.add_argument("--gate-bias", type=float, default=-0.5)
    ap.add_argument("--delta-clip", type=float, default=0.35)
    ap.add_argument("--nonlinear-silu", action="store_true", help="RKAD v3 bit 3: SiLU MLP bridge B @ silu(A @ e)")
    ap.add_argument("--channel-gate", action="store_true", help="RKAD v3 bit 4: per-channel context gate instead of scalar")
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-lr", type=float, default=2.0e-4)
    ap.add_argument("--bridge-lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-windows", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=0.25)
    ap.add_argument("--shuf-kl-beta", type=float, default=1.0)
    ap.add_argument("--zero-engram-kl-beta", type=float, default=0.0, help="Penalize KL(BASE || LoRA(e=0)) so LoRA stays lossless when Engram is silent")
    ap.add_argument("--kl-every", type=int, default=4, help="Compute BASE KL + shuf KL every N micro-steps for 3x faster 42-layer training")
    ap.add_argument("--delta-reg", type=float, default=0.01)
    ap.add_argument("--surprisal-alpha", type=float, default=1.5)
    ap.add_argument("--surprisal-thresh", type=float, default=1.5)
    ap.add_argument("--split-ip", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--init-rkad1", default="", help="Optional existing RKAD v3 to warm-start bridge 1")
    ap.add_argument("--init-rkad2", default="", help="Optional existing RKAD v3 to warm-start bridge 2")
    ap.add_argument("--out1", default="")
    ap.add_argument("--out2", default="")
    ap.add_argument("--out-lora", default="")
    ap.add_argument("--tag", default="l5_loop")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 2, f"Need 2 visible CUDA GPUs for 2-GPU pipeline, got {n_gpu}"
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    print(f"[L5Loop] mode={args.mode} dev0={torch.cuda.get_device_name(0)} dev1={torch.cuda.get_device_name(1)}", flush=True)

    h1_w, e1_w, y1_w, m1 = load_rkce_windows(args.rkce1, args.src_layer1, args.win_len)
    n_win = min(h1_w.shape[0], args.max_windows)
    h_w, y_w, e1_w = h1_w[:n_win], y1_w[:n_win], e1_w[:n_win]
    use_t2 = bool(args.rkce2) and args.mode != "lora-only"
    e2_w, m2 = None, None
    if use_t2:
        h2_w, e2_w, y2_w, m2 = load_rkce_windows(args.rkce2, args.src_layer2, args.win_len)
        n_win = min(n_win, h2_w.shape[0])
        h_w, y_w, e1_w, e2_w = h_w[:n_win], y_w[:n_win], e1_w[:n_win], e2_w[:n_win]
        assert np.array_equal(y_w, y2_w[:n_win]), "Target mismatch rkce1 vs rkce2!"

    d_host = m1["d_host"]
    hc = m1["hc"]
    assert m1["target_layer"] == 5, f"Expected L5 RKCE, got L{m1['target_layer']}"
    raw_blk = np.memmap(args.blocks_path, dtype=np.float16, mode="r")
    blocks_w = raw_blk[: n_win * args.win_len * 1 * d_host].reshape(n_win, args.win_len, 1, d_host)
    print(f"[L5Loop] Loaded {n_win} windows x {args.win_len} ({n_win*args.win_len:,} tok) @ L5 (d_host={d_host}, d1={m1['d_eng']})", flush=True)

    # 92% train / 8% val stride split
    val_mask = np.zeros(n_win, dtype=bool)
    val_mask[::12] = True
    tr_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    print(f"[L5Loop] Split: {len(tr_idx)} train windows, {len(val_idx)} val windows", flush=True)

    # Load physical layers 6..23 + output head
    print(f"[L5Loop] Dequantizing Inkling-2-Mini blk.6..23 from {args.gguf}...", flush=True)
    kv, tensors = load_gguf_subset(
        args.gguf,
        prefixes=tuple(f"blk.{il}." for il in range(6, 24)),
        exact=("output_norm.weight", "output.weight", "output_res_query.weight"),
    )
    use_lora = args.mode in ("lora-only", "lora+engram")
    tail = Inkling2LoopedTail(
        kv, tensors, dev0=dev0, dev1=dev1, split_ip=args.split_ip, dtype=torch.float16,
        lora_rank=(args.lora_rank if use_lora else 0), lora_alpha=args.lora_alpha,
    )
    del tensors
    torch.cuda.empty_cache()
    print(f"[L5Loop] Loaded 18 physical layers (42 logical layers) in {time.time()-t0:.1f}s | VRAM: "
          f"dev0={torch.cuda.memory_allocated(0)/1e9:.2f}GB dev1={torch.cuda.memory_allocated(1)/1e9:.2f}GB", flush=True)

    # PARITY GATE against Rookery C++ L23 output (zero silent math bugs!)
    if args.parity_rkce:
        hp_w, _, yp_w, _ = load_rkce_windows(args.parity_rkce, 0, args.win_len)
        with torch.no_grad():
            h0 = torch.from_numpy(h_w[:1]).to(device=dev0, dtype=torch.float32)[:, :, 0, :]
            b0 = torch.from_numpy(np.array(blocks_w[:1], copy=True)).to(device=dev0, dtype=torch.float32)
            href = torch.from_numpy(hp_w[:1]).to(device=dev1, dtype=torch.float32)[:, :, 0, :]
            yref = torch.from_numpy(yp_w[:1]).to(device=dev1)
            hpy, lpy = tail(h0, b0, use_ckpt=False)
            xn = rmsnorm(href, tail.out_norm, tail.rms_eps).to(tail.lm_head.dtype)
            lref = F.linear(xn, tail.lm_head).float()
            if tail.logit_softcap > 0.0:
                lref = tail.logit_softcap * torch.tanh(lref / tail.logit_softcap)
            cos = F.cosine_similarity(hpy.reshape(-1, d_host), href.reshape(-1, d_host), dim=-1).mean().item()
            vm = yref >= 0
            nll_py = F.cross_entropy(lpy[vm], yref[vm]).item()
            nll_ref = F.cross_entropy(lref[vm], yref[vm]).item()
            print(f"[PARITY GATE 42-LAYER LOOP] cos={cos:.6f}, NLL py={nll_py:.5f} vs ref={nll_ref:.5f} (diff={abs(nll_py-nll_ref):.5f})", flush=True)
            if cos < 0.990 or abs(nll_py - nll_ref) > 0.08:
                raise RuntimeError(f"PARITY GATE FAILED! cos={cos:.6f} diff={abs(nll_py-nll_ref):.5f}")

    # Build L5 Engram bridge(s) if enabled
    use_engram = args.mode in ("engram-only", "lora+engram")
    b1 = b2 = None
    mu1_t = mu2_t = W1_V = W1_K = W2_V = W2_K = None
    f1_tag = f2_tag = ""
    if use_engram:
        mu1 = e1_w[tr_idx].astype(np.float32).reshape(-1, m1["d_eng"]).mean(axis=0)
        mu1_t = torch.from_numpy(mu1).to(device=dev0, dtype=torch.float32)
        W1_V, W1_K, d1_in, f1_tag = fit_fold(
            e1_w[tr_idx].reshape(-1, m1["d_eng"]), mu1_t, m1["d_eng"],
            args.kv1_gguf, args.kv1_tensor, args.kv1_hc, args.src_layer1, args.pca1_dim, dev0, "Table1"
        )
        b1 = RookeryGatedBridge(
            d1_in, d_host, hc, args.rank1, args.scale1, args.dropout, args.gate_bias,
            nonlinear_silu=args.nonlinear_silu, channel_gate=args.channel_gate,
        ).to(dev0)
        if use_t2:
            mu2 = e2_w[tr_idx].astype(np.float32).reshape(-1, m2["d_eng"]).mean(axis=0)
            mu2_t = torch.from_numpy(mu2).to(device=dev0, dtype=torch.float32)
            W2_V, W2_K, d2_in, f2_tag = fit_fold(
                e2_w[tr_idx].reshape(-1, m2["d_eng"]), mu2_t, m2["d_eng"],
                "", "", 4, args.src_layer2, args.pca2_dim, dev0, "Table2"
            )
            b2 = RookeryGatedBridge(
                d2_in, d_host, hc, args.rank2, args.scale2, args.dropout, args.gate_bias,
                nonlinear_silu=args.nonlinear_silu, channel_gate=args.channel_gate,
            ).to(dev0)

    def inject_l5(hb, e1b, e2b, shuf: bool = False):
        if not use_engram:
            return hb[:, :, 0, :], torch.tensor(0.0, device=dev0), torch.tensor(0.0, device=dev0)
        hf = hb.reshape(-1, hc, d_host)
        e1f = (e1b - mu1_t).reshape(-1, m1["d_eng"])
        if shuf:
            e1f = e1f[torch.randperm(e1f.shape[0], device=dev0)]
        ev1 = F.linear(e1f, W1_V) if W1_V is not None else e1f
        ek1 = F.linear(e1f, W1_K) if W1_K is not None else ev1
        h1, rel1, gm1 = b1(hf, ev1, ek1, return_stats=True)
        d1 = h1 - hf
        h_cur = hf + d1
        rel = rel1
        gm = gm1
        if use_t2:
            e2f = (e2b - mu2_t).reshape(-1, m2["d_eng"])
            if shuf:
                e2f = e2f[torch.randperm(e2f.shape[0], device=dev0)]
            ev2 = F.linear(e2f, W2_V) if W2_V is not None else e2f
            ek2 = F.linear(e2f, W2_K) if W2_K is not None else ev2
            h2, rel2, gm2 = b2(h_cur, ev2, ek2, return_stats=True)
            h_cur = h2
            rel = rel + rel2
            gm = 0.5 * (gm1 + gm2)
        return h_cur.reshape(hb.shape)[:, :, 0, :], rel, gm

    # Pre-cache frozen BASE logits on validation set for exact delta tracking
    @torch.no_grad()
    def eval_val(shuf: bool = False):
        if b1 is not None: b1.eval()
        if b2 is not None: b2.eval()
        tot_nll, tot_tok, h1_ok = 0.0, 0, 0
        rel_sum, gm_sum, n_b = 0.0, 0.0, 0
        for i in range(0, len(val_idx), args.batch_windows):
            idx = val_idx[i : i + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=dev0, dtype=torch.float32)
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(device=dev0, dtype=torch.float32)
            e1b = torch.from_numpy(e1_w[idx]).to(device=dev0, dtype=torch.float32) if use_engram else None
            e2b = torch.from_numpy(e2_w[idx]).to(device=dev0, dtype=torch.float32) if use_t2 else None
            yb = torch.from_numpy(y_w[idx]).to(device=dev1)
            h_in, rel, gm = inject_l5(hb, e1b, e2b, shuf=shuf)
            _, lg = tail(h_in, blkb, use_ckpt=False)
            vm = yb >= 0
            tot_nll += F.cross_entropy(lg[vm], yb[vm], reduction="sum").item()
            h1_ok += (lg[vm].argmax(-1) == yb[vm]).sum().item()
            tot_tok += int(vm.sum().item())
            rel_sum += float(rel.item())
            gm_sum += float(gm.item())
            n_b += 1
        return tot_nll / tot_tok, 100.0 * h1_ok / tot_tok, rel_sum / max(1, n_b), gm_sum / max(1, n_b)

    # Zero-step baseline validation (exact unmodified BASE since bridge B=0 and LoRA B=0!)
    base_nll, base_h1, _, _ = eval_val(shuf=False)
    print(f"[BASELINE VAL (exact BASE)] NLL={base_nll:.5f} PPL={math.exp(base_nll):.3f} top1={base_h1:.2f}%", flush=True)
    if use_engram and (args.init_rkad1 or (use_t2 and args.init_rkad2)):
        if args.init_rkad1:
            assert W1_V is None and W1_K is None, "--init-rkad1 expects unfolded bridge (no --pca1-dim / --kv1-gguf)"
            mu_loaded = load_rkad_v3_into_bridge(args.init_rkad1, b1, dev0)
            if mu_loaded is not None:
                mu1 = mu_loaded
                mu1_t = torch.from_numpy(mu1).to(device=dev0, dtype=torch.float32)
        if use_t2 and args.init_rkad2:
            assert W2_V is None and W2_K is None, "--init-rkad2 expects unfolded bridge (set --pca2-dim 0)"
            mu_loaded2 = load_rkad_v3_into_bridge(args.init_rkad2, b2, dev0)
            if mu_loaded2 is not None:
                mu2 = mu_loaded2
                mu2_t = torch.from_numpy(mu2).to(device=dev0, dtype=torch.float32)
        ws_nll, ws_h1, ws_rel, ws_gm = eval_val(shuf=False)
        ws_shuf = eval_val(shuf=True)[0]
        print(f"[WARM-START VAL] NLL={ws_nll:.5f} (PPL={math.exp(ws_nll):.3f}, vs_BASE={ws_nll-base_nll:+.5f}, shuf-real={ws_shuf-ws_nll:+.5f}, top1={ws_h1:.2f}%) rel={ws_rel:.4f} gm={ws_gm:.3f}", flush=True)

    param_groups = []
    if use_engram:
        bp = list(b1.parameters()) + (list(b2.parameters()) if use_t2 else [])
        param_groups.append({"params": bp, "lr": args.bridge_lr, "weight_decay": args.wd})
    if use_lora:
        lp = tail.lora_parameters()
        print(f"[L5Loop] Trainable LoRA params: {sum(p.numel() for p in lp)/1e6:.2f}M (r={args.lora_rank})", flush=True)
        param_groups.append({"params": lp, "lr": args.lora_lr, "weight_decay": args.wd})
    if use_engram:
        bp_n = sum(p.numel() for p in b1.parameters()) + (sum(p.numel() for p in b2.parameters()) if use_t2 else 0)
        print(f"[L5Loop] Trainable Bridge params: {bp_n/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = max(1, (len(tr_idx) + args.batch_windows * args.grad_accum - 1) // (args.batch_windows * args.grad_accum))
    total_steps = max(1, args.epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    best_nll = base_nll
    best_b1 = {k: v.detach().cpu().clone() for k, v in b1.state_dict().items()} if b1 is not None else None
    best_b2 = {k: v.detach().cpu().clone() for k, v in b2.state_dict().items()} if b2 is not None else None
    best_lora = [p.detach().cpu().clone() for p in tail.lora_parameters()] if use_lora else None

    for ep in range(1, args.epochs + 1):
        if b1 is not None: b1.train()
        if b2 is not None: b2.train()
        perm = tr_idx[np.random.permutation(len(tr_idx))]
        opt.zero_grad(set_to_none=True)
        ep_ce, ep_kl, ep_n = 0.0, 0.0, 0
        t_ep = time.time()
        accum = 0

        for step_i, start in enumerate(range(0, len(perm), args.batch_windows)):
            idx = perm[start : start + args.batch_windows]
            hb = torch.from_numpy(h_w[idx]).to(device=dev0, dtype=torch.float32)
            blkb = torch.from_numpy(np.array(blocks_w[idx], copy=True)).to(device=dev0, dtype=torch.float32)
            e1b = torch.from_numpy(e1_w[idx]).to(device=dev0, dtype=torch.float32) if use_engram else None
            e2b = torch.from_numpy(e2_w[idx]).to(device=dev0, dtype=torch.float32) if use_t2 else None
            yb = torch.from_numpy(y_w[idx]).to(device=dev1)
            vm = yb >= 0

            do_kl = (step_i % max(1, args.kl_every) == 0) and (
                args.kl_beta > 0.0
                or (use_engram and args.shuf_kl_beta > 0.0)
                or (use_lora and use_engram and args.zero_engram_kl_beta > 0.0)
            )
            base_lp = base_p = None
            if do_kl:
                with torch.no_grad():
                    if use_lora:
                        saved_scales = []
                        for ip in range(tail.core_start, tail.core_end):
                            L = tail.layers[str(ip)]
                            for m in (L.lora_q, L.lora_k, L.lora_v, L.lora_o):
                                saved_scales.append((m, m.scale))
                                m.scale = 0.0
                    _, base_lg = tail(hb[:, :, 0, :], blkb, use_ckpt=False)
                    if use_lora:
                        for m, sc in saved_scales:
                            m.scale = sc
                    base_lp = F.log_softmax(base_lg[vm], dim=-1)
                    base_p = base_lp.exp()

            h_in, rel, gm = inject_l5(hb, e1b, e2b, shuf=False)
            _, lg = tail(h_in, blkb, use_ckpt=True)
            ce_vec = F.cross_entropy(lg[vm], yb[vm], reduction="none")
            with torch.no_grad():
                w_surp = 1.0 + args.surprisal_alpha * torch.sigmoid(ce_vec.detach() - args.surprisal_thresh)
                w_surp = w_surp / w_surp.mean().clamp(min=1e-6)
            loss_ce = (ce_vec * w_surp).mean()
            loss = loss_ce + args.delta_reg * rel.to(dev1)
            kl_val = 0.0
            if do_kl:
                lp = F.log_softmax(lg[vm], dim=-1)
                loss_kl = (base_p * (base_lp - lp)).sum(dim=-1).mean()
                kl_val = float(loss_kl.item())
                loss = loss + args.kl_beta * loss_kl
            (loss / args.grad_accum).backward()
            del lg, loss, loss_ce, h_in
            if do_kl and use_engram and args.shuf_kl_beta > 0.0:
                h_shuf, _, _ = inject_l5(hb, e1b, e2b, shuf=True)
                _, lg_shuf = tail(h_shuf, blkb, use_ckpt=True)
                lp_shuf = F.log_softmax(lg_shuf[vm], dim=-1)
                shuf_kl = (base_p * (base_lp - lp_shuf)).sum(dim=-1).mean()
                ((args.shuf_kl_beta * shuf_kl) / args.grad_accum).backward()
                del lg_shuf, lp_shuf, shuf_kl, h_shuf
            if do_kl and use_lora and use_engram and args.zero_engram_kl_beta > 0.0:
                _, lg_zero = tail(hb[:, :, 0, :], blkb, use_ckpt=True)
                lp_zero = F.log_softmax(lg_zero[vm], dim=-1)
                zero_kl = (base_p * (base_lp - lp_zero)).sum(dim=-1).mean()
                ((args.zero_engram_kl_beta * zero_kl) / args.grad_accum).backward()
                del lg_zero, lp_zero, zero_kl
            if do_kl:
                del base_lp, base_p
            accum += 1
            ep_ce += float(ce_vec.mean().item())
            ep_kl += kl_val
            ep_n += 1

            if accum >= args.grad_accum or (start + args.batch_windows >= len(perm)):
                all_p = [p for g in param_groups for p in g["params"]]
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0

            if (step_i + 1) % 30 == 0:
                print(f"  ep {ep} step {step_i+1}/{max(1, (len(perm)+args.batch_windows-1)//args.batch_windows)} | ce={ep_ce/ep_n:.4f} kl={ep_kl/ep_n:.4f} rel={rel.item():.4f} gm={gm.item():.3f} ({time.time()-t_ep:.0f}s)", flush=True)

        val_nll, val_h1, val_rel, val_gm = eval_val(shuf=False)
        shuf_nll = base_nll
        if use_engram:
            shuf_nll, _, _, _ = eval_val(shuf=True)
        delta_vs_base = val_nll - base_nll
        shuf_gap = shuf_nll - val_nll
        print(
            f"[EP {ep}/{args.epochs}] val_NLL={val_nll:.5f} (PPL={math.exp(val_nll):.3f}, vs_BASE={delta_vs_base:+.5f}, top1={val_h1:.2f}%) "
            f"| shuf_NLL={shuf_nll:.5f} (shuf-real={shuf_gap:+.5f}) | rel={val_rel:.4f} gm={val_gm:.3f} ({time.time()-t_ep:.0f}s)",
            flush=True,
        )
        if val_nll < best_nll:
            best_nll = val_nll
            if b1 is not None: best_b1 = {k: v.detach().cpu().clone() for k, v in b1.state_dict().items()}
            if b2 is not None: best_b2 = {k: v.detach().cpu().clone() for k, v in b2.state_dict().items()}
            if use_lora: best_lora = [p.detach().cpu().clone() for p in tail.lora_parameters()]

    # Restore best & export
    if b1 is not None and best_b1 is not None: b1.load_state_dict(best_b1)
    if b2 is not None and best_b2 is not None: b2.load_state_dict(best_b2)
    if use_lora and best_lora is not None:
        for p, bp in zip(tail.lora_parameters(), best_lora):
            p.data.copy_(bp.to(p.device))

    final_nll, final_h1, final_rel, final_gm = eval_val(shuf=False)
    final_shuf = eval_val(shuf=True)[0] if use_engram else final_nll
    print(
        f"[FINAL BEST] NLL={final_nll:.5f} (PPL={math.exp(final_nll):.3f}, vs_BASE={final_nll-base_nll:+.5f}, "
        f"PPL_pct={100*(math.exp(final_nll)/math.exp(base_nll)-1):+.2f}%, shuf-real={final_shuf-final_nll:+.5f}, top1={final_h1:.2f}%)",
        flush=True,
    )

    if use_engram and args.out1:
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
            "calibration": f"{args.tag}_L5_W{len(tr_idx)}x{args.win_len}_r{args.rank1}{f1_tag}",
        }
        write_rkad_v3(args.out1, 5, args.src_layer1, mu1, b1, man1, args.delta_clip, W1_V, W1_K)
        print(f"[RKAD v3] Saved {args.out1}", flush=True)
    if use_t2 and args.out2:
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
            "calibration": f"{args.tag}_L5_W{len(tr_idx)}x{args.win_len}_r{args.rank2}{f2_tag}",
        }
        write_rkad_v3(args.out2, 5, args.src_layer2, mu2, b2, man2, args.delta_clip, W2_V, W2_K)
        print(f"[RKAD v3] Saved {args.out2}", flush=True)
    if use_lora and args.out_lora:
        write_rklo_v1(
            args.out_lora,
            tail,
            meta={
                "schema": "rookery.lora.v1",
                "host_arch": "inkling2_loop",
                "mode": args.mode,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "layers": list(range(tail.core_start, tail.core_end)),
                "val_nll_base": base_nll,
                "val_nll_final": final_nll,
                "tag": args.tag,
            },
        )


if __name__ == "__main__":
    main()
