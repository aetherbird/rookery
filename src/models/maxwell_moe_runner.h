#pragma once

#include "core/model_interface.h"
#include "models/maxwell_moe_config.h"

namespace rookery {

// Canonical Maxwell-MoE backbone layer loop shared between CUDA (`MaxwellMoeModel`)
// and CPU/NPU (`MaxwellMoeCpuModel`).
template <typename Ops>
inline void run_maxwell_layers(
    Ops & ops,
    const MaxwellConfig & cfg,
    LayerHook * hook,
    int layer_start,
    int layer_end,
    int T) {

    for (int il = layer_start; il < layer_end; ++il) {
        ops.mhc_pre_attn(il, T);
        ops.attn_qkv_and_kv_write(il, T);
        ops.attn_msa_or_dense(il, T);
        ops.attn_wo(il, T);

        ops.mhc_post_attn_pre_ffn(il, T);
        if (il < cfg.n_dense_lead) {
            ops.dense_ffn(il, T);
        } else {
            ops.moe_ffn(il, T);
        }

        const bool layer_hooked = (hook != nullptr && hook->hooks_layer(il));
        ops.mhc_post_ffn(il, T, layer_hooked);
        if (layer_hooked) {
            ops.invoke_layer_hook(il, T, hook);
        }
    }
}

} // namespace rookery
