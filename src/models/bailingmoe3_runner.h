#pragma once

#include "core/model_interface.h"
#include "models/bailingmoe3_config.h"

#include <cmath>

namespace rookery {

// Shared compile-time-polymorphic BailingMoE3 backbone layer topology (KDA + RoPE-576 Gated MLA,
// leading Dense SwiGLU + routed/shared MoE, fused next-layer residual+RMSNorm).
// Preserves CUDA Graphs, Pascal sm_60/sm_61 fused paths, multi-GPU pipeline split, ARM64 NEON,
// and RK3588 NPU dispatch with zero virtual-call overhead.
template <typename Ops>
inline void run_bailingmoe3_layers(Ops & ops,
                                   const BailingMoe3Config & cfg,
                                   LayerHook * hook,
                                   int layer_start,
                                   int layer_end,
                                   int T) {
    const float kda_scale = 1.0f / std::sqrt(static_cast<float>(cfg.kda_head_dim));
    const float mla_scale = 1.0f / std::sqrt(static_cast<float>(cfg.qk_head_dim_mla));

    bool attn_norm_ready = false;
    for (int il = layer_start; il < layer_end; ++il) {
        if (!attn_norm_ready) {
            ops.attn_rmsnorm(il, T);
        }
        attn_norm_ready = false;

        if (ops.is_kda(il)) {
            ops.kda_branch(il, T, kda_scale);
        } else {
            ops.mla_branch(il, T, mla_scale);
        }

        ops.add_rmsnorm_ffn(il, T);

        if (il < cfg.n_dense_lead) {
            ops.dense_ffn(il, T);
        } else {
            ops.moe_ffn(il, T);
        }

        const bool layer_hooked = (hook != nullptr && hook->hooks_layer(il));
        if (!layer_hooked && il + 1 < layer_end) {
            ops.add_rmsnorm_next_attn(il, il + 1, T);
            attn_norm_ready = true;
        } else {
            ops.add_residual(il, T);
            if (layer_hooked) {
                ops.invoke_layer_hook(il, T, hook);
            }
        }
    }
}

} // namespace rookery
