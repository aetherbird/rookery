#pragma once

#include "core/model_interface.h"
#include "models/qwen4exp_config.h"

namespace rookery {

// Canonical Qwen4Exp backbone layer loop shared between CUDA (`Qwen4ExpModel`)
// and CPU/NPU (`Qwen4ExpCpuModel`).
template <typename Ops>
inline void run_qwen4exp_layers(
    Ops & ops,
    const Qwen4ExpConfig & cfg,
    LayerHook * hook,
    int layer_start,
    int layer_end,
    int T) {

    for (int il = layer_start; il < layer_end; ++il) {
        if (cfg.is_ple[static_cast<size_t>(il)]) {
            ops.ple_engram(il, T);
        }

        ops.hc_attn_mix(il, T);

        if (cfg.is_recr[static_cast<size_t>(il)]) {
            ops.gdn_branch(il, T);
        } else {
            ops.qsa_attn_branch(il, T);
        }

        ops.hc_attn_combine(il, T);

        ops.hc_ffn_mix(il, T);
        ops.moe_gated_shared_ffn(il, T);
        ops.hc_ffn_combine(il, T);

        if (hook != nullptr && hook->hooks_layer(il)) {
            ops.invoke_layer_hook(il, T, hook);
        }
    }
}

} // namespace rookery
