#pragma once

#include "core/model_interface.h"
#include "models/sensenova_loop_config.h"

namespace rookery {

// Shared SenseNova-Loop logical visit runner parameterized by zero-overhead Ops
// (implemented by both CUDA SenseNovaLoopModel and CPU/NPU SenseNovaLoopCpuModel).
template <typename Ops>
inline void run_sensenova_loop_visits(Ops & ops,
                                      const SenseNovaLoopConfig & cfg,
                                      LayerHook * hook,
                                      int visit_start,
                                      int visit_end,
                                      int T) {
    for (int v = visit_start; v < visit_end; ++v) {
        const int phys = cfg.plan[static_cast<size_t>(v)];
        const bool is_recr = cfg.phys_is_recr[static_cast<size_t>(phys)];
        const bool has_mhc = (phys >= cfg.mhc_start && phys < cfg.mhc_end);
        const bool has_hook = (hook != nullptr && hook->hooks_layer(v));

        ops.pre_attn_norm(v, phys, is_recr, has_mhc, T);

        if (is_recr) {
            ops.gdn_block(v, phys, T);
        } else {
            ops.gqa_block(v, phys, T);
        }

        ops.post_attn_pre_ffn(v, phys, has_mhc, T);
        ops.dense_ffn_block(v, phys, T);
        ops.post_ffn_merge(v, phys, has_mhc, has_hook, visit_end, T);

        if (has_hook) {
            ops.invoke_layer_hook(v, phys, has_mhc, T, hook);
        }
    }
}

} // namespace rookery
