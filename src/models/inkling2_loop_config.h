#pragma once

#include "core/types.h"
#include "gguf/sharded.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rookery {

struct Inkling2Config {
    int   n_phys               = 24;
    int   n_slots              = 48; // logical KV/conv slots = n_phys + (n_passes - 1)*(core_end - core_start)
    int   core_start           = 6;
    int   core_end             = 18;
    int   n_passes             = 3;
    int   gate_rank            = 64;
    int   attn_res_block_size  = 6;

    int   n_embd               = 2304;
    int   n_head               = 24;
    int   n_head_kv            = 8;
    int   head_dim             = 128;
    int   n_expert             = 128;
    int   n_expert_used        = 8;
    int   n_ff_exp             = 1152;
    int   n_vocab_padded       = 201024;
    int   n_vocab_unpadded     = 200058;

    int   swa_window           = 1024;
    int   swa_cap              = 4096; // ring buffer size for SWA KV slots (allows up to 3072-tok prefix rollback!)
    int   n_conv               = 4;
    int   n_rel                = 16;
    int   n_rel_extent         = 1024;
    float qk_clip              = 22.627417f;
    float rel_clip             = 8.0f;
    int   log_scale_floor      = 8192;
    float log_scale_alpha      = 0.1f;
    float situ_beta            = 4.0f;
    float situ_linear_beta     = 25.0f;
    float expert_weights_scale = 8.0f;
    float logit_softcap        = 30.0f;
    float rms_eps              = 1e-6f;

    int         max_ctx        = 192000;
    KvCacheType kv_type        = KvCacheType::Q8_0;

    std::vector<bool> is_swa; // [n_phys]
};

struct Inkling2ConvCheckpoint {
    int pos = 0;
    std::vector<std::vector<float>> conv_k;
    std::vector<std::vector<float>> conv_v;
    std::vector<std::vector<float>> conv_attn;
    std::vector<std::vector<float>> conv_ffn;
};

inline int inkling2_logical_slot(const Inkling2Config & cfg, int ip, int pass) {
    if (pass == 0) return ip;
    return cfg.n_phys + (pass - 1) * (cfg.core_end - cfg.core_start) + (ip - cfg.core_start);
}

inline int inkling2_physical_layer(const Inkling2Config & cfg, int il) {
    if (il < cfg.n_phys) return il;
    return cfg.core_start + (il - cfg.n_phys) % (cfg.core_end - cfg.core_start);
}

inline Inkling2Config parse_inkling2_config(const ShardedGguf & sg, int max_ctx, KvCacheType kv_type) {
    const std::string arch = sg.get_str("general.architecture");
    if (arch != "inkling2_loop" && arch != "inkling2") {
        throw std::runtime_error("Expected inkling2_loop or inkling2 GGUF, got: " + arch);
    }
    const std::string pfx = arch + ".";

    auto read_first_int_or_u64 = [&](const std::string & key, int def) -> int {
        if (!sg.has_kv(key)) return def;
        const auto & kv = sg.kv(key);
        if (auto * v = std::get_if<uint64_t>(&kv.data)) return static_cast<int>(*v);
        if (auto * v = std::get_if<int64_t>(&kv.data))  return static_cast<int>(*v);
        if (auto * v = std::get_if<std::vector<uint64_t>>(&kv.data)) return v->empty() ? def : static_cast<int>((*v)[0]);
        if (auto * v = std::get_if<std::vector<int64_t>>(&kv.data))  return v->empty() ? def : static_cast<int>((*v)[0]);
        return def;
    };

    auto read_bool_arr = [&](const std::string & key, int n) -> std::vector<bool> {
        std::vector<bool> out(static_cast<size_t>(n), true);
        if (!sg.has_kv(key)) return out;
        const auto & kv = sg.kv(key);
        if (auto * v = std::get_if<std::vector<bool>>(&kv.data)) {
            out = *v;
        } else if (auto * v = std::get_if<std::vector<uint64_t>>(&kv.data)) {
            out.resize(v->size());
            for (size_t i = 0; i < v->size(); ++i) out[i] = ((*v)[i] != 0);
        } else if (auto * v = std::get_if<std::vector<int64_t>>(&kv.data)) {
            out.resize(v->size());
            for (size_t i = 0; i < v->size(); ++i) out[i] = ((*v)[i] != 0);
        }
        return out;
    };

    Inkling2Config cfg;
    cfg.n_phys               = static_cast<int>(sg.get_u64(pfx + "block_count", 24));
    cfg.n_embd               = static_cast<int>(sg.get_u64(pfx + "embedding_length", 2304));
    cfg.n_head               = read_first_int_or_u64(pfx + "attention.head_count", 24);
    cfg.n_head_kv            = read_first_int_or_u64(pfx + "attention.head_count_kv", 8);
    cfg.head_dim             = static_cast<int>(sg.get_u64(pfx + "attention.key_length", 128));
    cfg.n_expert             = static_cast<int>(sg.get_u64(pfx + "expert_count", 128));
    cfg.n_expert_used        = read_first_int_or_u64(pfx + "expert_used_count", 8);
    cfg.n_ff_exp             = read_first_int_or_u64(pfx + "expert_feed_forward_length", 1152);
    cfg.n_vocab_padded       = static_cast<int>(sg.get_u64(pfx + "vocab_size", 201024));
    cfg.n_vocab_unpadded     = static_cast<int>(sg.get_u64(pfx + "vocab_size_unpadded", 200058));
    cfg.attn_res_block_size  = static_cast<int>(sg.get_u64(pfx + "attn_res.block_size", 6));
    cfg.swa_window           = static_cast<int>(sg.get_u64(pfx + "attention.sliding_window", 1024));
    cfg.n_conv               = static_cast<int>(sg.get_u64(pfx + "shortconv.l_cache", 4));
    cfg.n_rel                = static_cast<int>(sg.get_u64(pfx + "attention.relative_length", 16));
    cfg.n_rel_extent         = static_cast<int>(sg.get_u64(pfx + "attention.relative_extent", 1024));
    cfg.qk_clip              = static_cast<float>(sg.get_f64(pfx + "attention.qk_clip", 22.627417));
    cfg.rel_clip             = static_cast<float>(sg.get_f64(pfx + "attention.relative_clip", 8.0));
    cfg.log_scale_floor      = static_cast<int>(sg.get_u64(pfx + "attention.log_scale_floor", 8192));
    cfg.log_scale_alpha      = static_cast<float>(sg.get_f64(pfx + "attention.log_scale_alpha", 0.1));
    cfg.situ_beta            = static_cast<float>(sg.get_f64(pfx + "activation.situ_beta", 4.0));
    cfg.situ_linear_beta     = static_cast<float>(sg.get_f64(pfx + "activation.situ_linear_beta", 25.0));
    cfg.expert_weights_scale = static_cast<float>(sg.get_f64(pfx + "expert_weights_scale", 8.0));
    cfg.logit_softcap        = static_cast<float>(sg.get_f64(pfx + "final_logit_softcapping", 30.0));
    cfg.rms_eps              = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-6));
    cfg.max_ctx              = max_ctx;
    cfg.kv_type              = kv_type;
    cfg.swa_cap              = std::min(max_ctx, std::max(cfg.swa_window * 4, 4096));
    cfg.is_swa               = read_bool_arr(pfx + "attention.sliding_window_pattern", cfg.n_phys);

    if (arch == "inkling2_loop") {
        cfg.core_start = static_cast<int>(sg.get_u64(pfx + "loop.start", 6));
        cfg.core_end   = static_cast<int>(sg.get_u64(pfx + "loop.end", 18));
        cfg.n_passes   = static_cast<int>(sg.get_u64(pfx + "loop.count", 3));
        cfg.gate_rank  = static_cast<int>(sg.get_u64(pfx + "loop.gate_rank", 64));
        cfg.n_slots    = cfg.n_phys + (cfg.n_passes - 1) * (cfg.core_end - cfg.core_start);
    } else {
        cfg.core_start = cfg.n_phys;
        cfg.core_end   = cfg.n_phys;
        cfg.n_passes   = 1;
        cfg.gate_rank  = 0;
        cfg.n_slots    = cfg.n_phys;
    }

    return cfg;
}

} // namespace rookery
