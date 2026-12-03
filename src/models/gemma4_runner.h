#pragma once

#include "core/model_interface.h"
#include "models/gemma4_config.h"

#include <algorithm>

namespace rookery {

// Shared Gemma-4 transformer layer loop parameterized by a zero-overhead Ops struct
// (implemented by both CUDA Gemma4Model and CPU/NPU Gemma4CpuModel).
//
// Preserves:
//   - Early stop before shared-KV layers when (!compute_logits && hook == nullptr)
//   - Shared-KV prefill pruning (T_cur -> 1) at il == cfg.n_layer_kv_from_start when prune_prefill
//   - SWA / Full GQA attention (with optional k_eq_v and shared KV source)
//   - Dense GeGLU or parallel Dense + Sparse-MoE GeGLU FFN
//   - Optional Per-Layer Embedding (PLE) gating block
//   - Optional layer_output_scale (fused into post-norm on CUDA, separate scale pass on CPU)
//   - Optional post-layer LayerHook
template <typename Ops>
inline void run_gemma4_layers(Ops & ops,
                              const Gemma4Config & cfg,
                              LayerHook * hook,
                              int layer_start,
                              int layer_end,
                              int & T_cur,
                              bool prune_prefill,
                              bool compute_logits) {
    const int layer_limit = (!compute_logits && hook == nullptr)
        ? std::min(layer_end, cfg.n_layer_kv_from_start)
        : layer_end;

    for (int il = layer_start; il < layer_limit; ++il) {
        if (prune_prefill && il == cfg.n_layer_kv_from_start &&
            cfg.n_layer_kv_from_start < cfg.n_layers && T_cur > 1) {
            ops.prune_to_last_token(T_cur);
        }

        ops.attention_block(il, T_cur);

        if (ops.is_moe(il)) {
            ops.moe_ffn_block(il, T_cur);
        } else {
            ops.dense_ffn_block(il, T_cur);
        }

        if (cfg.n_embd_per_layer > 0) {
            ops.ple_block(il, T_cur);
        }

        ops.post_layer_scale(il, T_cur);

        ops.res_moe_block(il, T_cur);

        if (hook != nullptr && hook->hooks_layer(il)) {
            ops.invoke_layer_hook(il, T_cur, hook);
        }
    }
}

} // namespace rookery
