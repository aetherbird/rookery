#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rookery {

// Canonical GGUF configuration shared across CUDA and CPU/NPU backends for Qwen3.5 / Qwen3.5-MoE.
struct Qwen35Config {
    std::string arch                 = "qwen35moe";
    std::string model_name           = "Qwen3.5";

    int         n_blocks             = 41;
    int         n_layers             = 40;
    int         n_nextn              = 1;
    int         n_embd               = 2048;
    int         n_vocab              = 248320;
    int         n_head               = 16;
    int         n_head_kv            = 2;
    int         head_dim             = 256;
    int         rope_dim             = 64;
    float       rope_freq_base       = 10000000.0f;
    float       rms_eps              = 1e-6f;

    // GDN linear-attention dimensions
    int         ssm_d_conv           = 4;
    int         ssm_d_state          = 128;
    int         ssm_n_group          = 16;   // n_k_heads
    int         ssm_dt_rank          = 32;   // n_v_heads
    int         ssm_d_inner          = 4096; // n_v_heads * head_v_dim
    int         full_attn_interval   = 4;

    // MoE / Dense FFN
    bool        is_dense             = false;
    int         n_ff                 = 0;
    int         n_expert             = 256;
    int         n_expert_used        = 8;
    int         n_ff_exp             = 512;
    int         n_ff_shexp           = 512;
    float       expert_weights_scale = 1.0f;

    int         max_ctx              = 65536;
    KvCacheType kv_type              = KvCacheType::Q8_0;
    bool        kv_q8_0              = true;

    std::vector<bool> is_recr; // [n_layers]: true = GDN, false = Full GQA
};

inline Qwen35Config parse_qwen35_config(const ShardedGguf & sg, int max_ctx, KvCacheType kv_type) {
    const std::string arch = sg.get_str("general.architecture", "qwen35moe");
    if (arch != "qwen35" && arch != "qwen35moe") {
        throw std::runtime_error("parse_qwen35_config: expected qwen35 or qwen35moe, got '" + arch + "'");
    }
    const std::string pfx = arch + ".";

    Qwen35Config cfg;
    cfg.arch               = arch;
    cfg.model_name         = sg.get_str("general.name", arch);
    cfg.is_dense           = (arch == "qwen35") || (sg.get_u64(pfx + "expert_count", 0) == 0);
    cfg.n_nextn            = static_cast<int>(sg.get_u64(pfx + "nextn_predict_layers", 0));
    cfg.n_blocks           = static_cast<int>(sg.get_u64(pfx + "block_count", cfg.is_dense ? 32 : 40));
    cfg.n_layers           = cfg.n_blocks;
    // Detect if block_count includes the MTP layer (e.g., 41 = 40 backbone + 1 nextn)
    if (cfg.n_nextn > 0 && cfg.n_blocks > cfg.n_nextn) {
        const std::string last_mtp  = "blk." + std::to_string(cfg.n_blocks - 1) + ".nextn.eh_proj.weight";
        const std::string last_norm = "blk." + std::to_string(cfg.n_blocks - 1) + ".attn_norm.weight";
        if (sg.find_tensor(last_mtp).info != nullptr || sg.find_tensor(last_norm).info == nullptr) {
            cfg.n_layers = cfg.n_blocks - cfg.n_nextn;
        }
    }

    cfg.n_embd             = static_cast<int>(sg.get_u64(pfx + "embedding_length", 2048));
    cfg.n_vocab            = static_cast<int>(sg.get_u64(pfx + "vocab_size", 0));
    if (cfg.n_vocab == 0) {
        const auto loc = sg.find_tensor("token_embd.weight");
        if (loc.info != nullptr) {
            cfg.n_vocab = static_cast<int>(loc.info->ne[1]);
        } else {
            cfg.n_vocab = 248320;
        }
    }
    cfg.n_head             = static_cast<int>(sg.get_u64(pfx + "attention.head_count", 16));
    cfg.n_head_kv          = static_cast<int>(sg.get_u64(pfx + "attention.head_count_kv", 2));
    cfg.head_dim           = static_cast<int>(sg.get_u64(pfx + "attention.key_length", 256));
    cfg.rope_dim           = static_cast<int>(sg.get_u64(pfx + "rope.dimension_count", 64));
    cfg.rope_freq_base     = static_cast<float>(sg.get_f64(pfx + "rope.freq_base", 10000000.0));
    cfg.rms_eps            = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-6));

    cfg.ssm_d_conv         = static_cast<int>(sg.get_u64(pfx + "ssm.conv_kernel", 4));
    cfg.ssm_d_state        = static_cast<int>(sg.get_u64(pfx + "ssm.state_size", 128));
    cfg.ssm_n_group        = static_cast<int>(sg.get_u64(pfx + "ssm.group_count", 16));
    cfg.ssm_dt_rank        = static_cast<int>(sg.get_u64(pfx + "ssm.time_step_rank", 32));
    cfg.ssm_d_inner        = static_cast<int>(sg.get_u64(pfx + "ssm.inner_size", cfg.ssm_dt_rank * cfg.ssm_d_state));
    cfg.full_attn_interval = static_cast<int>(sg.get_u64(pfx + "full_attention_interval", 4));

    if (cfg.is_dense) {
        cfg.n_ff                 = static_cast<int>(sg.get_u64(pfx + "feed_forward_length", 12288));
        cfg.n_expert             = 0;
        cfg.n_expert_used        = 0;
        cfg.n_ff_exp             = 0;
        cfg.n_ff_shexp           = 0;
        cfg.expert_weights_scale = 1.0f;
    } else {
        cfg.n_ff                 = 0;
        cfg.n_expert             = static_cast<int>(sg.get_u64(pfx + "expert_count", 256));
        cfg.n_expert_used        = static_cast<int>(sg.get_u64(pfx + "expert_used_count", 8));
        cfg.n_ff_exp             = static_cast<int>(sg.get_u64(pfx + "expert_feed_forward_length", 512));
        cfg.n_ff_shexp           = static_cast<int>(sg.get_u64(pfx + "expert_shared_feed_forward_length", 512));
        cfg.expert_weights_scale = static_cast<float>(sg.get_f64(pfx + "expert_weights_scale", 1.0));
    }

    cfg.max_ctx = max_ctx;
    cfg.kv_type = kv_type;
    cfg.kv_q8_0 = (kv_type != KvCacheType::F16);

    cfg.is_recr.resize(static_cast<size_t>(cfg.n_layers), true);
    for (int i = 0; i < cfg.n_layers; ++i) {
        cfg.is_recr[i] = ((i + 1) % cfg.full_attn_interval != 0);
    }

    if (cfg.head_dim != 256 || cfg.ssm_d_state != 128) {
        throw std::runtime_error("parse_qwen35_config expects head_dim=256 and ssm_d_state=128");
    }
    return cfg;
}

} // namespace rookery
