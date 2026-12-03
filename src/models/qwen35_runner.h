#pragma once

#include "core/model_interface.h"
#include "models/qwen35_config.h"

#include <cmath>

namespace rookery {

// Shared compile-time-polymorphic Qwen3.5 / Qwen3.5-MoE backbone layer topology.
// Used by both CUDA (Qwen35MoeModel) and CPU/NPU (Qwen35CpuModel) backends with zero
// virtual-dispatch overhead inside the per-layer loop, preserving CUDA Graphs, sm_60
// pure-FP16x2, multi-GPU pipeline split, ARM64 NEON, and RK3588 NPU paths verbatim.
template <typename Ops>
inline void run_qwen35_layers(Ops & ops,
                              const Qwen35Config & cfg,
                              LayerHook * hook,
                              int layer_start,
                              int layer_end,
                              int T) {
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const float gdn_scale  = 1.0f / std::sqrt(static_cast<float>(cfg.ssm_d_state));

    for (int il = layer_start; il < layer_end; ++il) {
        ops.attn_rmsnorm(il, T);
        if (cfg.is_recr[il]) {
            ops.gdn_branch(il, T, gdn_scale);
        } else {
            ops.gqa_branch(il, T, attn_scale);
        }
        ops.add_rmsnorm_post_attn(il, T);
        if (cfg.is_dense) {
            ops.dense_ffn(il, T);
        } else {
            ops.moe_ffn(il, T);
        }
        ops.add_residual(il, T);
        if (hook != nullptr && hook->hooks_layer(il)) {
            ops.invoke_layer_hook(il, T, hook);
        }
    }
}

} // namespace rookery
