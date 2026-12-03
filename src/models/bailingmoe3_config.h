#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace rookery {

// Canonical GGUF configuration shared across CUDA and CPU/NPU backends for BailingMoE3
// (Ling-3.0-tiny / Ling-3.0-Flash / Ling-3.2-Air: KDA + RoPE-576 Gated MLA + Dense/MoE).
struct BailingMoe3Config {
    std::string        model_name           = "bailingmoe3";
    int                n_blocks             = 24;
    int                n_layers             = 24;
    int                n_dense_lead         = 1;
    int                n_nextn              = 0;
    int                n_embd               = 1536;
    int                n_ff_dense           = 4608;
    int                n_vocab              = 157184;
    int                n_head               = 16;
    int                kda_head_dim         = 128;
    float              kda_gate_lower_bound = -5.0f;
    int                q_lora_rank          = 0;     // 0 => direct attn_q; >0 => LoRA attn_q_a/attn_q_b
    int                kv_lora_rank         = 512;
    int                rope_dim             = 64;
    int                qk_head_dim_mla      = 192;   // qk_nope (128) + rope_dim (64)
    int                v_head_dim_mla       = 128;
    float              rope_freq_base       = 6000000.0f;
    int                n_expert             = 128;
    int                n_expert_used        = 8;
    int                n_expert_groups      = 0;     // >1 => DeepSeek-V3/BailingMoE3 grouped top-k routing
    int                n_group_used         = 0;
    int                n_ff_exp             = 512;
    int                n_ff_shexp           = 512;
    bool               expert_weights_norm  = true;
    float              expert_weights_scale = 2.5f;
    float              rms_eps              = 1e-6f;
    int                max_ctx              = 131072;
    KvCacheType        kv_type              = KvCacheType::Q8_0;
    bool               kv_q8_0              = true;

    std::vector<int>   head_count_kv;       // [n_blocks]: 0 = KDA, >0 = Gated MLA
    std::vector<float> swiglu_clamp_exp;    // [n_blocks]
    std::vector<float> swiglu_clamp_shexp;  // [n_blocks]
};

namespace detail {

template <typename T>
inline std::vector<T> bailing3_read_num_arr(const ShardedGguf & sg, const std::string & key, size_t n_def, T def_val) {
    std::vector<T> out(n_def, def_val);
    if (!sg.has_kv(key)) return out;
    const auto & kv = sg.kv(key);
    if (auto * v = std::get_if<std::vector<uint64_t>>(&kv.data)) {
        out.resize(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = static_cast<T>((*v)[i]);
    } else if (auto * v = std::get_if<std::vector<int64_t>>(&kv.data)) {
        out.resize(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = static_cast<T>((*v)[i]);
    } else if (auto * v = std::get_if<std::vector<double>>(&kv.data)) {
        out.resize(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = static_cast<T>((*v)[i]);
    } else if (auto * v = std::get_if<double>(&kv.data)) {
        out.assign(n_def, static_cast<T>(*v));
    }
    return out;
}

} // namespace detail

inline BailingMoe3Config parse_bailingmoe3_config(const ShardedGguf & sg, int max_ctx, KvCacheType kv_type) {
    const std::string arch = sg.get_str("general.architecture");
    if (arch != "bailingmoe3") {
        throw std::runtime_error("parse_bailingmoe3_config: expected bailingmoe3 GGUF, got: " + arch);
    }
    const std::string pfx = arch + ".";

    BailingMoe3Config cfg;
    cfg.model_name           = sg.get_str("general.name", "bailingmoe3");
    cfg.n_blocks             = static_cast<int>(sg.get_u64(pfx + "block_count", 24));
    cfg.n_nextn              = static_cast<int>(sg.get_u64(pfx + "nextn_predict_layers", 0));
    cfg.n_layers             = cfg.n_blocks - cfg.n_nextn;
    cfg.n_dense_lead         = static_cast<int>(sg.get_u64(pfx + "leading_dense_block_count", 1));
    cfg.n_embd               = static_cast<int>(sg.get_u64(pfx + "embedding_length", 1536));
    cfg.n_ff_dense           = static_cast<int>(sg.get_u64(pfx + "feed_forward_length", 4608));
    cfg.n_vocab              = static_cast<int>(sg.get_u64(pfx + "vocab_size", 0));
    if (cfg.n_vocab == 0) {
        const auto loc = sg.find_tensor("token_embd.weight");
        cfg.n_vocab = loc.info ? static_cast<int>(loc.info->ne[1]) : 157184;
    }
    cfg.n_head               = static_cast<int>(sg.get_u64(pfx + "attention.head_count", 16));
    cfg.kda_head_dim         = static_cast<int>(sg.get_u64(pfx + "kda.head_dim", 128));
    cfg.kda_gate_lower_bound = static_cast<float>(sg.get_f64(pfx + "kda.gate_lower_bound", -5.0));
    cfg.q_lora_rank          = static_cast<int>(sg.get_u64(pfx + "attention.q_lora_rank", 0));
    cfg.kv_lora_rank         = static_cast<int>(sg.get_u64(pfx + "attention.kv_lora_rank", 512));
    cfg.rope_dim             = static_cast<int>(sg.get_u64(pfx + "rope.dimension_count", 64));
    cfg.qk_head_dim_mla      = static_cast<int>(sg.get_u64(pfx + "attention.key_length_mla", 192));
    cfg.v_head_dim_mla       = static_cast<int>(sg.get_u64(pfx + "attention.value_length_mla", 128));
    cfg.rope_freq_base       = static_cast<float>(sg.get_f64(pfx + "rope.freq_base", 6000000.0));
    cfg.n_expert             = static_cast<int>(sg.get_u64(pfx + "expert_count", 128));
    cfg.n_expert_used        = static_cast<int>(sg.get_u64(pfx + "expert_used_count", 8));
    cfg.n_expert_groups      = static_cast<int>(sg.get_u64(pfx + "expert_group_count", 0));
    cfg.n_group_used         = static_cast<int>(sg.get_u64(pfx + "expert_group_used_count", 0));
    cfg.n_ff_exp             = static_cast<int>(sg.get_u64(pfx + "expert_feed_forward_length", 512));
    cfg.n_ff_shexp           = static_cast<int>(sg.get_u64(pfx + "expert_shared_feed_forward_length", cfg.n_ff_exp));
    cfg.expert_weights_norm  = sg.get_bool(pfx + "expert_weights_norm", true);
    cfg.expert_weights_scale = static_cast<float>(sg.get_f64(pfx + "expert_weights_scale", 2.5));
    if (cfg.expert_weights_scale == 0.0f) cfg.expert_weights_scale = 1.0f;
    cfg.rms_eps              = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-6));
    cfg.max_ctx              = max_ctx;
    cfg.kv_type              = kv_type;
    cfg.kv_q8_0              = (kv_type != KvCacheType::F16);

    cfg.head_count_kv      = detail::bailing3_read_num_arr<int>(sg, pfx + "attention.head_count_kv", cfg.n_blocks, 0);
    cfg.swiglu_clamp_exp   = detail::bailing3_read_num_arr<float>(sg, pfx + "swiglu_clamp_exp", cfg.n_blocks, 0.0f);
    cfg.swiglu_clamp_shexp = detail::bailing3_read_num_arr<float>(sg, pfx + "swiglu_clamp_shexp", cfg.n_blocks, 0.0f);

    if (cfg.kv_lora_rank != 512 || cfg.rope_dim != 64) {
        throw std::runtime_error("parse_bailingmoe3_config expects kv_lora_rank=512, rope_dim=64");
    }
    return cfg;
}

} // namespace rookery
