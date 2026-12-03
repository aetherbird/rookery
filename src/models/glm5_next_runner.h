#pragma once

#include "core/model_interface.h"
#include "models/glm5_next_config.h"

namespace rookery {

// Shared GLM-5-Next transformer layer loop parameterized by zero-overhead Ops
// (implemented by both CUDA Glm5NextModel and CPU/NPU Glm5NextCpuModel).
template <typename Ops>
inline void run_glm5_layers(Ops & ops,
                            const Glm5Config & cfg,
                            LayerHook * hook,
                            int layer_start,
                            int layer_end,
                            int T) {
    for (int il = layer_start; il < layer_end; ++il) {
        ops.mhc_pre_attn(il, T);

        if (ops.is_kda(il)) {
            ops.kda_block(il, T);
        } else {
            ops.mla_block(il, T);
        }

        ops.mhc_post_attn_pre_ffn(il, T);

        if (il < cfg.n_dense_lead) {
            ops.dense_ffn_block(il, T);
        } else {
            ops.moe_ffn_block(il, T);
        }

        ops.mhc_post_ffn(il, T);

        if (hook != nullptr && hook->hooks_layer(il)) {
            ops.invoke_layer_hook(il, T, hook);
        }
    }
}

} // namespace rookery
