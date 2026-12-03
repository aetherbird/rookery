#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace rookery {

struct Gemma4Config {
    int   n_layers              = 35;
    int   n_embd                = 1536;
    int   n_vocab               = 262144;
    int   n_head                = 8;
    int   max_head_kv           = 1;
    int   head_dim_full         = 512;
    int   head_dim_swa          = 256;
    int   rope_dim_full         = 512;
    int   rope_dim_swa          = 256;
    float rope_freq_base_full   = 1000000.0f;
    float rope_freq_base_swa    = 10000.0f;
    float rope_scale_full       = 1.0f;
    float rms_eps               = 1e-6f;
    int   sliding_window        = 512;
    int   shared_kv_layers      = 0;
    int   n_layer_kv_from_start = 35; // layers [0..n_layer_kv_from_start) own KV caches
    int   n_embd_per_layer      = 0;
    int   n_expert              = 0;
    int   n_expert_used         = 0;
    int   n_ff_exp              = 0;
    int   res_moe_n_expert      = 0;
    int   res_moe_n_expert_used = 0;
    int   res_moe_layer_start   = 0;
    int   res_moe_ffn_dim       = 0;
    float final_logit_softcap   = 30.0f;
    int   max_ctx               = 8192;
    int   swa_slots             = 2048;
    KvCacheType kv_type         = KvCacheType::Q8_0;
    bool  kv_q8_0               = true;
    bool  tied_embeddings       = true;

    std::vector<int>  n_head_kv;  // [n_layers] (can vary per layer, e.g. 8 SWA / 1 Full on 12B)
    std::vector<int>  n_ff;       // [n_layers]
    std::vector<bool> is_swa;     // [n_layers]
    std::vector<int>  kv_source;  // [n_layers]: own layer index if < n_layer_kv_from_start, else shared source layer
    std::vector<int>  kv_cap;     // [n_layers]: ring capacity (swa+swa_slack for SWA, max_ctx for Full)
};

inline std::vector<int> gemma4_read_int_or_array(
    const GgufFile & meta, const std::string & key, int n_layers, int fallback) {
    std::vector<int> out(static_cast<size_t>(n_layers), fallback);
    if (!meta.has_kv(key)) return out;
    const auto & v = meta.kv(key);
    if (auto * vu = std::get_if<std::vector<uint64_t>>(&v.data)) {
        for (int i = 0; i < n_layers && i < static_cast<int>(vu->size()); ++i) {
            out[static_cast<size_t>(i)] = static_cast<int>((*vu)[static_cast<size_t>(i)]);
        }
    } else if (auto * vi = std::get_if<std::vector<int64_t>>(&v.data)) {
        for (int i = 0; i < n_layers && i < static_cast<int>(vi->size()); ++i) {
            out[static_cast<size_t>(i)] = static_cast<int>((*vi)[static_cast<size_t>(i)]);
        }
    } else {
        out.assign(static_cast<size_t>(n_layers), static_cast<int>(v.as_u64()));
    }
    return out;
}

inline Gemma4Config parse_gemma4_config(const ShardedGguf & sg,
                                        int max_ctx,
                                        KvCacheType kv_type,
                                        float rope_scale_full = 1.0f,
                                        int swa_slack = 4096) {
    const std::string arch = sg.get_str("general.architecture");
    if (arch != "gemma4") {
        throw std::runtime_error("parse_gemma4_config: expected general.architecture='gemma4', got '" + arch + "'");
    }

    const GgufFile & meta = sg.meta();
    Gemma4Config cfg;
    cfg.n_layers              = static_cast<int>(sg.get_u64("gemma4.block_count", 35));
    cfg.n_embd                = static_cast<int>(sg.get_u64("gemma4.embedding_length", 1536));
    cfg.n_head                = static_cast<int>(sg.get_u64("gemma4.attention.head_count", 8));
    cfg.head_dim_full         = static_cast<int>(sg.get_u64("gemma4.attention.key_length", 512));
    cfg.head_dim_swa          = static_cast<int>(sg.get_u64("gemma4.attention.key_length_swa", 256));
    cfg.rope_dim_full         = static_cast<int>(sg.get_u64("gemma4.rope.dimension_count", cfg.head_dim_full));
    cfg.rope_dim_swa          = static_cast<int>(sg.get_u64("gemma4.rope.dimension_count_swa", cfg.head_dim_swa));
    cfg.rope_freq_base_full   = static_cast<float>(sg.get_f64("gemma4.rope.freq_base", 1000000.0));
    cfg.rope_freq_base_swa    = static_cast<float>(sg.get_f64("gemma4.rope.freq_base_swa", 10000.0));
    cfg.rope_scale_full       = std::max(1.0f, rope_scale_full);
    cfg.rms_eps               = static_cast<float>(sg.get_f64("gemma4.attention.layer_norm_rms_epsilon", 1e-6));
    cfg.sliding_window        = static_cast<int>(sg.get_u64("gemma4.attention.sliding_window", 512));
    cfg.shared_kv_layers      = static_cast<int>(sg.get_u64("gemma4.attention.shared_kv_layers", 0));
    cfg.n_layer_kv_from_start = cfg.n_layers - cfg.shared_kv_layers;
    cfg.n_embd_per_layer      = static_cast<int>(sg.get_u64("gemma4.embedding_length_per_layer_input", 0));
    cfg.n_expert              = static_cast<int>(sg.get_u64("gemma4.expert_count", 0));
    cfg.n_expert_used         = static_cast<int>(sg.get_u64("gemma4.expert_used_count", 0));
    cfg.final_logit_softcap   = static_cast<float>(sg.get_f64("gemma4.final_logit_softcapping", 30.0));
    cfg.max_ctx               = max_ctx;
    cfg.swa_slots             = std::min(max_ctx, std::max(2048, cfg.sliding_window * 2));
    cfg.kv_type               = kv_type;
    cfg.kv_q8_0               = (kv_type != KvCacheType::F16);

    const auto tok_loc = sg.find_tensor("token_embd.weight");
    if (!tok_loc.info) {
        throw std::runtime_error("parse_gemma4_config: missing token_embd.weight");
    }
    cfg.n_vocab = static_cast<int>(tok_loc.info->ne[1]);
    cfg.tied_embeddings = (sg.find_tensor("output.weight").info == nullptr);

    if (meta.has_kv("gemma4.expert_feed_forward_length")) {
        auto ff_exp_arr = gemma4_read_int_or_array(meta, "gemma4.expert_feed_forward_length", cfg.n_layers, 0);
        cfg.n_ff_exp = ff_exp_arr.empty() ? 0 : ff_exp_arr[0];
    } else {
        cfg.n_ff_exp = 0;
    }

    cfg.res_moe_n_expert      = static_cast<int>(sg.get_u64("gemma4.res_moe.expert_count", 0));
    cfg.res_moe_n_expert_used = static_cast<int>(sg.get_u64("gemma4.res_moe.expert_used_count", 0));
    cfg.res_moe_layer_start   = static_cast<int>(sg.get_u64("gemma4.res_moe.layer_start", 0));
    cfg.res_moe_ffn_dim       = static_cast<int>(sg.get_u64("gemma4.res_moe.ffn_dim", cfg.n_ff_exp));

    cfg.n_head_kv = gemma4_read_int_or_array(meta, "gemma4.attention.head_count_kv", cfg.n_layers, 1);
    cfg.max_head_kv = 1;
    for (int k : cfg.n_head_kv) cfg.max_head_kv = std::max(cfg.max_head_kv, k);

    cfg.n_ff = gemma4_read_int_or_array(meta, "gemma4.feed_forward_length", cfg.n_layers, 6144);

    cfg.is_swa.assign(static_cast<size_t>(cfg.n_layers), true);
    if (meta.has_kv("gemma4.attention.sliding_window_pattern")) {
        const auto & pv = meta.kv("gemma4.attention.sliding_window_pattern");
        if (auto * vb = std::get_if<std::vector<bool>>(&pv.data)) {
            for (int il = 0; il < cfg.n_layers && il < static_cast<int>(vb->size()); ++il) {
                cfg.is_swa[static_cast<size_t>(il)] = (*vb)[static_cast<size_t>(il)];
            }
        } else if (auto * vu = std::get_if<std::vector<uint64_t>>(&pv.data)) {
            for (int il = 0; il < cfg.n_layers && il < static_cast<int>(vu->size()); ++il) {
                cfg.is_swa[static_cast<size_t>(il)] = ((*vu)[static_cast<size_t>(il)] != 0);
            }
        } else if (auto * vi = std::get_if<std::vector<int64_t>>(&pv.data)) {
            for (int il = 0; il < cfg.n_layers && il < static_cast<int>(vi->size()); ++il) {
                cfg.is_swa[static_cast<size_t>(il)] = ((*vi)[static_cast<size_t>(il)] != 0);
            }
        }
    }

    // KV sharing map & ring-buffer capacities:
    // Shared-KV layers reuse the most recent own-KV layer matching the same SWA/Full attention type.
    cfg.kv_source.resize(static_cast<size_t>(cfg.n_layers));
    cfg.kv_cap.resize(static_cast<size_t>(cfg.n_layers));
    for (int il = 0; il < cfg.n_layers; ++il) {
        if (il < cfg.n_layer_kv_from_start) {
            cfg.kv_source[static_cast<size_t>(il)] = il;
        } else {
            int src = 0;
            for (int j = cfg.n_layer_kv_from_start - 1; j >= 0; --j) {
                if (cfg.is_swa[static_cast<size_t>(j)] == cfg.is_swa[static_cast<size_t>(il)]) {
                    src = j;
                    break;
                }
            }
            cfg.kv_source[static_cast<size_t>(il)] = src;
        }
        cfg.kv_cap[static_cast<size_t>(il)] = (cfg.is_swa[static_cast<size_t>(il)] && cfg.sliding_window > 0)
            ? std::min(cfg.max_ctx, cfg.sliding_window + swa_slack)
            : cfg.max_ctx;
    }

    return cfg;
}

} // namespace rookery
