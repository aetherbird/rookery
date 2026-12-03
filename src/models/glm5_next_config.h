#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace rookery {

struct Glm5Config {
    int   n_blocks             = 46;
    int   n_layers             = 45;
    int   n_dense_lead         = 3;
    int   n_nextn              = 1;
    int   n_embd               = 4096;
    int   n_ff_dense           = 12288;
    int   n_vocab              = 154880;
    int   n_head               = 64;
    int   kda_head_dim         = 128;
    float kda_gate_lower_bound = -5.0f;
    int   q_lora_rank          = 1536;
    int   kv_lora_rank         = 512;
    int   qk_head_dim_mla      = 256;
    int   v_head_dim_mla       = 256;
    int   n_expert             = 288;
    int   n_expert_used        = 8;
    int   n_ff_exp             = 2048;
    int   n_ff_shexp           = 2048;
    bool  expert_weights_norm  = true;
    float expert_weights_scale = 2.5f;
    int   hc_mult              = 4;
    int   hc_sinkhorn_iters    = 20;
    float hc_eps               = 1e-6f;
    float rms_eps              = 1e-5f;
    int         max_ctx        = 8192;
    KvCacheType kv_type        = KvCacheType::Q8_0;
    bool        kv_q8_0        = true;

    std::vector<int>   head_count_kv;       // [n_blocks]: 0 = KDA, 1 = MLA
    std::vector<float> swiglu_clamp_exp;    // [n_blocks]
    std::vector<float> swiglu_clamp_shexp;  // [n_blocks]
};

template <typename T>
inline std::vector<T> glm5_read_num_arr(
    const ShardedGguf & sg, const std::string & key, size_t n_def, T def_val) {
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

inline Glm5Config parse_glm5_config(const ShardedGguf & sg, int max_ctx, KvCacheType kv_type) {
    const std::string arch = sg.get_str("general.architecture");
    if (arch != "glm5-next" && arch != "glm5next") {
        throw std::runtime_error("parse_glm5_config: expected glm5-next or glm5next GGUF, got: " + arch);
    }
    const std::string pfx = arch + ".";

    Glm5Config cfg;
    cfg.n_blocks             = static_cast<int>(sg.get_u64(pfx + "block_count", 46));
    cfg.n_nextn              = static_cast<int>(sg.get_u64(pfx + "nextn_predict_layers", 1));
    cfg.n_layers             = cfg.n_blocks - cfg.n_nextn;
    cfg.n_dense_lead         = static_cast<int>(sg.get_u64(pfx + "leading_dense_block_count", 3));
    cfg.n_embd               = static_cast<int>(sg.get_u64(pfx + "embedding_length", 4096));
    cfg.n_ff_dense           = static_cast<int>(sg.get_u64(pfx + "feed_forward_length", 12288));
    cfg.n_vocab              = static_cast<int>(sg.get_u64(pfx + "vocab_size", 0));
    if (cfg.n_vocab == 0) {
        auto loc = sg.find_tensor("token_embd.weight");
        if (loc.info) cfg.n_vocab = static_cast<int>(loc.info->ne[1]);
    }
    cfg.n_head               = static_cast<int>(sg.get_u64(pfx + "attention.head_count", 64));
    cfg.kda_head_dim         = static_cast<int>(sg.get_u64(pfx + "kda.head_dim", 128));
    cfg.kda_gate_lower_bound = static_cast<float>(sg.get_f64(pfx + "kda.gate_lower_bound", -5.0));
    cfg.q_lora_rank          = static_cast<int>(sg.get_u64(pfx + "attention.q_lora_rank", 1536));
    cfg.kv_lora_rank         = static_cast<int>(sg.get_u64(pfx + "attention.kv_lora_rank", 512));
    cfg.qk_head_dim_mla      = static_cast<int>(sg.get_u64(pfx + "attention.key_length_mla", 256));
    cfg.v_head_dim_mla       = static_cast<int>(sg.get_u64(pfx + "attention.value_length_mla", 256));
    cfg.n_expert             = static_cast<int>(sg.get_u64(pfx + "expert_count", 288));
    cfg.n_expert_used        = static_cast<int>(sg.get_u64(pfx + "expert_used_count", 8));
    cfg.n_ff_exp             = static_cast<int>(sg.get_u64(pfx + "expert_feed_forward_length", 2048));
    cfg.n_ff_shexp           = static_cast<int>(sg.get_u64(pfx + "expert_shared_feed_forward_length", 2048));
    cfg.expert_weights_norm  = sg.get_bool(pfx + "expert_weights_norm", true);
    cfg.expert_weights_scale = static_cast<float>(sg.get_f64(pfx + "expert_weights_scale", 2.5));
    cfg.hc_mult              = static_cast<int>(sg.get_u64(pfx + "hyper_connection.count", 4));
    cfg.hc_sinkhorn_iters    = static_cast<int>(sg.get_u64(pfx + "hyper_connection.sinkhorn_iterations", 20));
    cfg.hc_eps               = static_cast<float>(sg.get_f64(pfx + "hyper_connection.epsilon", 1e-6));
    cfg.rms_eps              = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-5));
    cfg.max_ctx              = max_ctx;
    cfg.kv_type              = kv_type;
    cfg.kv_q8_0              = (kv_type != KvCacheType::F16);

    cfg.head_count_kv      = glm5_read_num_arr<int>(sg, pfx + "attention.head_count_kv", static_cast<size_t>(cfg.n_blocks), 0);
    cfg.swiglu_clamp_exp   = glm5_read_num_arr<float>(sg, pfx + "swiglu_clamp_exp", static_cast<size_t>(cfg.n_blocks), 0.0f);
    cfg.swiglu_clamp_shexp = glm5_read_num_arr<float>(sg, pfx + "swiglu_clamp_shexp", static_cast<size_t>(cfg.n_blocks), 0.0f);

    return cfg;
}

} // namespace rookery
