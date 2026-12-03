#pragma once

#include "core/model_interface.h"
#include "models/inkling2_loop_config.h"

namespace rookery {

// Canonical Inkling-2 / Inkling-2-Loop single-layer execution topology shared
// between CUDA (`Inkling2LoopModel`) and CPU/NPU (`Inkling2CpuModel`).
template <typename Ops>
inline void run_inkling2_layer(
    Ops & ops,
    const Inkling2Config & cfg,
    LayerHook * hook,
    int il,
    int ip,
    int T,
    int & n_blocks,
    bool has_messages) {

    ops.save_inp_sa(T);

    // 1. Cross-pass messages (when pass > 0)
    if (has_messages) {
        const int n_bank = (cfg.core_end - cfg.core_start) / cfg.attn_res_block_size - 1;
        ops.cross_pass_messages(ip, n_bank, T);
    }

    // 2. Attention inputs (Block Attention Residuals + Loop Control + RMSNorm + QKV + optional LoRA)
    ops.attn_inputs_and_qkv(ip, n_blocks, has_messages, T);

    // 3. Causal ShortConv (K/V) + L2 Clip / Log-Scale / Head RMSNorm + KV Write + Rel-Bias + Sink Attention
    ops.attn_conv_kv_and_flash(il, ip, T);

    // 4. Sigmoid Output Gate + Wo (+ optional LoRA)
    ops.attn_gate_and_wo(ip, T);

    // 5. Post-Attention ShortConv + Block Residual Update
    if (ip % cfg.attn_res_block_size == 0) {
        ops.post_attn_conv_push_block(il, ip, n_blocks, T);
        ++n_blocks;
    } else {
        ops.post_attn_conv_add_residual(il, ip, T);
    }

    // 6. FFN Depth Mix + Optional Loop Control + RMSNorm
    ops.ffn_inputs_and_norm(ip, n_blocks, has_messages, T);

    // 7. MoE Router + SiTU-GLU MoE + Post-FFN ShortConv + Residual
    ops.moe_and_post_conv(il, ip, T);

    // 8. Optional ResidualMoEBank sidecar
    ops.res_moe_if_enabled(ip, T);

    // 9. Optional debug hooks & post-layer injection hook (final physical layer hooks after output depth_mix)
    ops.on_layer_end(ip, n_blocks, T);
    if (hook != nullptr && ip != cfg.n_phys - 1 && hook->hooks_layer(ip)) {
        ops.invoke_layer_hook(ip, T, hook);
    }
}

// Canonical Inkling-2-Loop full core pass loop [0, n_passes) over [core_start, core_end).
template <typename Ops>
inline void run_inkling2_core_passes(
    Ops & ops,
    const Inkling2Config & cfg,
    LayerHook * hook,
    int T) {

    const int n_pre_blk = cfg.core_start / cfg.attn_res_block_size;
    const int n_bank    = (cfg.core_end - cfg.core_start) / cfg.attn_res_block_size - 1;
    int n_blocks = n_pre_blk;

    for (int pass = 0; pass < cfg.n_passes; ++pass) {
        if (pass > 0) {
            ops.prepare_next_core_pass(n_pre_blk, n_bank, T);
            n_blocks = n_pre_blk;
        }
        for (int ip = cfg.core_start; ip < cfg.core_end; ++ip) {
            const int il = inkling2_logical_slot(cfg, ip, pass);
            run_inkling2_layer(ops, cfg, hook, il, ip, T, n_blocks, pass > 0);
        }
    }
}

} // namespace rookery
