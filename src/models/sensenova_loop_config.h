#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rookery {

struct SenseNovaLoopConfig {
    int   n_phys               = 32;
    int   n_visits             = 56;
    int   n_nextn              = 1;

    int   loop_start           = 4;
    int   loop_end             = 28;
    int   loop_count           = 2;

    int   mhc_start            = 4;
    int   mhc_end              = 28;
    int   mhc_streams          = 2;
    int   mhc_iterations       = 20;
    bool  mhc_fixed_identity   = false;
    float mhc_pre_scale        = 1.0f;

    int   n_embd               = 4096;
    int   n_ff                 = 12288;
    int   n_vocab              = 248320;
    int   n_head               = 16;
    int   n_head_kv            = 4;
    int   head_dim             = 256;
    int   rope_dim             = 64;
    float rope_freq_base       = 10000000.0f;
    float rope_yarn_factor     = 2.0f;
    int   rope_orig_ctx        = 262144;
    float yarn_mscale          = 1.0f;
    float rms_eps              = 1e-6f;

    // GDN linear-attention dimensions
    int   ssm_d_conv           = 4;
    int   ssm_d_state          = 128;
    int   ssm_n_group          = 16;   // n_k_heads
    int   ssm_dt_rank          = 32;   // n_v_heads
    int   ssm_d_inner          = 4096; // n_v_heads * head_v_dim
    int   full_attn_interval   = 4;

    int         max_ctx        = 131072;
    KvCacheType kv_type        = KvCacheType::Q8_0;
    bool        kv_q8_0        = true;

    std::vector<int>  plan;         // [n_visits]: physical layer index per visit
    std::vector<bool> phys_is_recr; // [n_phys]
};

inline std::vector<float> compute_sensenova_yarn_inv_freq(
    int rope_dim, float base, float factor, int orig_ctx, float & out_mscale) {

    const int half = rope_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));
    if (factor <= 1.0f) {
        out_mscale = 1.0f;
        for (int i = 0; i < half; ++i) {
            inv_freq[static_cast<size_t>(i)] = static_cast<float>(std::pow(static_cast<double>(base), -2.0 * i / rope_dim));
        }
        return inv_freq;
    }

    constexpr double kPi       = 3.14159265358979323846;
    constexpr double beta_fast = 32.0;
    constexpr double beta_slow = 1.0;

    auto find_corr_dim = [&](double num_rot) -> double {
        return (rope_dim * std::log(static_cast<double>(orig_ctx) / (num_rot * 2.0 * kPi))) /
               (2.0 * std::log(static_cast<double>(base)));
    };

    const double low  = std::max(std::floor(find_corr_dim(beta_fast)), 0.0);
    const double high = std::min(std::ceil(find_corr_dim(beta_slow)), static_cast<double>(rope_dim - 1));
    const double span = (std::abs(high - low) < 1e-9) ? 0.001 : (high - low);

    out_mscale = static_cast<float>(0.1 * std::log(static_cast<double>(factor)) + 1.0);
    for (int i = 0; i < half; ++i) {
        const double freq_extrap = std::pow(static_cast<double>(base), -2.0 * i / rope_dim);
        const double freq_interp = freq_extrap / static_cast<double>(factor);
        double ramp = (static_cast<double>(i) - low) / span;
        ramp = std::max(0.0, std::min(1.0, ramp));
        inv_freq[static_cast<size_t>(i)] = static_cast<float>(freq_interp * ramp + freq_extrap * (1.0 - ramp));
    }
    return inv_freq;
}

inline SenseNovaLoopConfig parse_sensenova_loop_config(
    const ShardedGguf & sg, int max_ctx, KvCacheType kv_type) {

    const std::string arch = sg.get_str("general.architecture");
    if (arch != "sensenova_loop") {
        throw std::runtime_error("parse_sensenova_loop_config: expected sensenova_loop GGUF, got: " + arch);
    }
    const std::string pfx = arch + ".";

    SenseNovaLoopConfig cfg;
    const int block_count      = static_cast<int>(sg.get_u64(pfx + "block_count", 57));
    cfg.n_nextn                = static_cast<int>(sg.get_u64(pfx + "nextn_predict_layers", 0));
    cfg.loop_start             = static_cast<int>(sg.get_u64(pfx + "loop.start", 4));
    cfg.loop_end               = static_cast<int>(sg.get_u64(pfx + "loop.end", 28));
    cfg.loop_count             = static_cast<int>(sg.get_u64(pfx + "loop.count", 2));
    cfg.n_visits               = block_count - cfg.n_nextn;
    const int extra_visits     = (cfg.loop_count - 1) * (cfg.loop_end - cfg.loop_start);
    cfg.n_phys                 = cfg.n_visits - extra_visits;

    cfg.mhc_start              = static_cast<int>(sg.get_u64(pfx + "mhc.start", cfg.loop_start));
    cfg.mhc_end                = static_cast<int>(sg.get_u64(pfx + "mhc.end", cfg.loop_end));
    cfg.mhc_streams            = static_cast<int>(sg.get_u64(pfx + "mhc.streams", 2));
    cfg.mhc_iterations         = static_cast<int>(sg.get_u64(pfx + "mhc.iterations", 20));
    cfg.mhc_fixed_identity     = sg.get_bool(pfx + "mhc.fixed_identity", false);
    cfg.mhc_pre_scale          = static_cast<float>(sg.get_f64(pfx + "mhc.pre_scale", 1.0));
    if (cfg.mhc_streams != 2) {
        throw std::runtime_error("SenseNovaLoopConfig currently supports mhc.streams == 2");
    }

    cfg.n_embd                 = static_cast<int>(sg.get_u64(pfx + "embedding_length", 4096));
    cfg.n_ff                   = static_cast<int>(sg.get_u64(pfx + "feed_forward_length", 12288));
    cfg.n_vocab                = static_cast<int>(sg.get_u64(pfx + "vocab_size", 0));
    if (cfg.n_vocab == 0) {
        auto loc = sg.find_tensor("token_embd.weight");
        if (loc.info) cfg.n_vocab = static_cast<int>(loc.info->ne[1]);
    }
    cfg.n_head                 = static_cast<int>(sg.get_u64(pfx + "attention.head_count", 16));
    cfg.n_head_kv              = static_cast<int>(sg.get_u64(pfx + "attention.head_count_kv", 4));
    cfg.head_dim               = static_cast<int>(sg.get_u64(pfx + "attention.key_length", 256));
    cfg.rope_dim               = static_cast<int>(sg.get_u64(pfx + "rope.dimension_count", 64));
    cfg.rope_freq_base         = static_cast<float>(sg.get_f64(pfx + "rope.freq_base", 10000000.0));
    const std::string rope_sc  = sg.get_str(pfx + "rope.scaling.type", "none");
    cfg.rope_yarn_factor       = (rope_sc == "yarn") ? static_cast<float>(sg.get_f64(pfx + "rope.scaling.factor", 1.0)) : 1.0f;
    cfg.rope_orig_ctx          = static_cast<int>(sg.get_u64(pfx + "rope.scaling.original_context_length", 262144));
    cfg.rms_eps                = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-6));

    cfg.ssm_d_conv             = static_cast<int>(sg.get_u64(pfx + "ssm.conv_kernel", 4));
    cfg.ssm_d_state            = static_cast<int>(sg.get_u64(pfx + "ssm.state_size", 128));
    cfg.ssm_n_group            = static_cast<int>(sg.get_u64(pfx + "ssm.group_count", 16));
    cfg.ssm_dt_rank            = static_cast<int>(sg.get_u64(pfx + "ssm.time_step_rank", 32));
    cfg.ssm_d_inner            = static_cast<int>(sg.get_u64(pfx + "ssm.inner_size", 4096));
    cfg.full_attn_interval     = static_cast<int>(sg.get_u64(pfx + "full_attention_interval", 4));
    cfg.max_ctx                = max_ctx;
    cfg.kv_type                = kv_type;
    cfg.kv_q8_0                = (kv_type != KvCacheType::F16);

    cfg.plan.clear();
    for (int p = 0; p < cfg.loop_start; ++p) cfg.plan.push_back(p);
    for (int c = 0; c < cfg.loop_count; ++c) {
        for (int p = cfg.loop_start; p < cfg.loop_end; ++p) cfg.plan.push_back(p);
    }
    for (int p = cfg.loop_end; p < cfg.n_phys; ++p) cfg.plan.push_back(p);
    cfg.n_visits = static_cast<int>(cfg.plan.size());

    cfg.phys_is_recr.resize(static_cast<size_t>(cfg.n_phys));
    for (int p = 0; p < cfg.n_phys; ++p) {
        cfg.phys_is_recr[static_cast<size_t>(p)] = ((p + 1) % cfg.full_attn_interval != 0);
    }

    return cfg;
}

inline std::string sensenova_gguf_blk_prefix(
    const ShardedGguf & sg, const SenseNovaLoopConfig & cfg, int phys) {
    const int extra_visits = (cfg.loop_count - 1) * (cfg.loop_end - cfg.loop_start);
    const int shifted = (phys < cfg.loop_end) ? phys : (phys + extra_visits);
    const std::string sp = "blk." + std::to_string(shifted) + ".";
    if (sg.find_tensor(sp + "attn_norm.weight").info != nullptr) return sp;
    return "blk." + std::to_string(phys) + ".";
}

} // namespace rookery
