#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace rookery {

// Unified GGUF configuration shared across CUDA and CPU/NPU backends for the Raon-1 family:
//   - raon1 / raon1_mini: 4-stream RaonMHC (hc_scale), separate RDA + NoPE Gated MLA, SiTU-GLU Dense+MoE, effort steering
//   - raon1nano / raon1_nano: 4-stream RaonMHC (hc_chart), packed RDA + NoPE Gated MLA, Dense SwiGLU, Per-Layer Embeddings (PLE)
struct Raon1Config {
    std::string arch                 = "raon1";
    std::string model_name           = "Raon-1";
    bool        is_nano              = false;

    int         n_blocks             = 25;
    int         n_nextn              = 0;
    int         n_layers             = 25;
    int         n_dense_lead         = 1;
    int         n_embd               = 2560;
    int         n_ff_dense           = 12032;
    int         n_ff                 = 12032; // alias of n_ff_dense for legacy callers
    int         n_vocab              = 259840;
    int         n_head               = 40;    // max head count across layers

    int         rda_head_dim         = 128;
    int         rda_decay_rank       = 128;
    int         rda_conv_kernel      = 4;
    float       rda_gate_lower_bound = -5.0f;

    int         q_lora_rank          = 576;
    int         kv_lora_rank         = 512;
    int         qk_pe_dim            = 64;    // NoPE shared PE channels (no rotation!)
    int         qk_head_dim_mla      = 192;   // 128 nope + 64 pe
    int         v_head_dim_mla       = 128;

    int         n_expert             = 0;
    int         n_expert_used        = 0;
    int         n_ff_exp             = 0;
    int         n_ff_shexp           = 0;
    bool        expert_weights_norm  = true;
    float       expert_weights_scale = 1.0f;

    float       situ_beta            = 0.0f;  // >0 => SiTU-GLU; <=0 => standard SwiGLU
    float       situ_linear_beta     = 0.0f;

    int         hc_mult              = 4;
    float       hc_eps               = 1e-5f;
    float       hc_post_factor       = 2.0f;
    float       hc_magnitude         = 2.0f;  // alias of hc_post_factor
    float       rms_eps              = 1e-5f;
    float       mla_latent_rms_eps   = 1e-6f;

    int         n_embd_per_layer     = 0;     // >0 => Per-Layer Embeddings (raon1nano)
    bool        tied_embeddings      = false;

    int         max_ctx              = 16384;
    KvCacheType kv_type              = KvCacheType::Q8_0;
    bool        kv_q8_0              = true;

    std::vector<int> head_count;    // [n_layers]
    std::vector<int> head_count_kv; // [n_layers]: 0 = RDA, >0 = NoPE Gated MLA

    std::string default_reasoning_effort = "high";
    std::unordered_map<std::string, float> reasoning_effort_alpha;

    bool has_moe()  const { return n_expert > 0 && n_dense_lead < n_layers; }
    bool has_ple()  const { return n_embd_per_layer > 0; }
    bool has_situ() const { return situ_beta > 0.0f; }
};

namespace detail {

template <typename T>
inline std::vector<T> raon1_read_num_arr(const ShardedGguf & sg, const std::string & key, int expected_len, T fallback) {
    std::vector<T> out(static_cast<size_t>(expected_len), fallback);
    if (!sg.meta().has_kv(key)) return out;
    const auto & kv = sg.meta().kv(key);
    const auto & val = kv.data;
    if (auto * v = std::get_if<std::vector<int64_t>>(&val)) {
        for (size_t i = 0; i < v->size() && i < out.size(); ++i) out[i] = static_cast<T>((*v)[i]);
    } else if (auto * v = std::get_if<std::vector<uint64_t>>(&val)) {
        for (size_t i = 0; i < v->size() && i < out.size(); ++i) out[i] = static_cast<T>((*v)[i]);
    } else if (auto * v = std::get_if<std::vector<double>>(&val)) {
        for (size_t i = 0; i < v->size() && i < out.size(); ++i) out[i] = static_cast<T>((*v)[i]);
    } else {
        out.assign(static_cast<size_t>(expected_len), static_cast<T>(kv.as_u64()));
    }
    return out;
}

inline std::vector<std::string> raon1_read_str_arr(const ShardedGguf & sg, const std::string & key) {
    if (!sg.meta().has_kv(key)) return {};
    const auto & val = sg.meta().kv(key).data;
    if (auto * v = std::get_if<std::vector<std::string>>(&val)) return *v;
    return {};
}

} // namespace detail

inline Raon1Config parse_raon1_config(const ShardedGguf & sg, int max_ctx, KvCacheType kv_type) {
    const std::string arch = sg.get_str("general.architecture", "raon1");
    if (arch != "raon1" && arch != "raon1_mini" && arch != "raon1nano" && arch != "raon1_nano") {
        throw std::runtime_error("parse_raon1_config: unsupported general.architecture '" + arch + "'");
    }
    const bool is_nano = (arch == "raon1nano" || arch == "raon1_nano");
    const std::string pfx = arch + ".";

    Raon1Config cfg;
    cfg.arch       = arch;
    cfg.model_name = sg.get_str("general.name", is_nano ? "Raon-1-nano" : "Raon-1-mini");
    cfg.is_nano    = is_nano;

    cfg.n_blocks   = static_cast<int>(sg.get_u64(pfx + "block_count", 25));
    cfg.n_nextn    = static_cast<int>(sg.get_u64(pfx + "nextn_predict_layers", 0));
    cfg.n_layers   = cfg.n_blocks - cfg.n_nextn;
    cfg.n_embd     = static_cast<int>(sg.get_u64(pfx + "embedding_length", is_nano ? 1536 : 2560));
    cfg.n_ff_dense = static_cast<int>(sg.get_u64(pfx + "feed_forward_length", is_nano ? 6144 : 12032));
    cfg.n_ff       = cfg.n_ff_dense;
    cfg.n_vocab    = static_cast<int>(sg.get_u64(pfx + "vocab_size", 259840));

    cfg.rda_head_dim         = static_cast<int>(sg.get_u64(pfx + "kda.head_dim", 128));
    cfg.rda_decay_rank       = static_cast<int>(sg.get_u64(pfx + "ssm.time_step_rank", 128));
    cfg.rda_conv_kernel      = static_cast<int>(sg.get_u64(pfx + "ssm.conv_kernel", 4));
    cfg.rda_gate_lower_bound = static_cast<float>(sg.get_f64(pfx + "kda.gate_lower_bound", -5.0));

    cfg.q_lora_rank          = static_cast<int>(sg.get_u64(pfx + "attention.q_lora_rank", is_nano ? 512 : 576));
    cfg.kv_lora_rank         = static_cast<int>(sg.get_u64(pfx + "attention.kv_lora_rank", 512));
    cfg.qk_pe_dim            = static_cast<int>(sg.get_u64(pfx + "rope.dimension_count", 64));
    cfg.qk_head_dim_mla      = static_cast<int>(sg.get_u64(pfx + "attention.key_length_mla", 192));
    cfg.v_head_dim_mla       = static_cast<int>(sg.get_u64(pfx + "attention.value_length_mla", 128));

    cfg.n_expert             = static_cast<int>(sg.get_u64(pfx + "expert_count", is_nano ? 0 : 128));
    cfg.n_expert_used        = static_cast<int>(sg.get_u64(pfx + "expert_used_count", is_nano ? 0 : 6));
    cfg.n_ff_exp             = static_cast<int>(sg.get_u64(pfx + "expert_feed_forward_length", is_nano ? 0 : 1088));
    cfg.n_ff_shexp           = cfg.n_ff_exp * static_cast<int>(sg.get_u64(pfx + "expert_shared_count", is_nano ? 0 : 1));
    cfg.n_dense_lead         = (cfg.n_expert > 0)
        ? static_cast<int>(sg.get_u64(pfx + "leading_dense_block_count", 1))
        : cfg.n_layers;
    cfg.expert_weights_norm  = sg.get_bool(pfx + "expert_weights_norm", true);
    cfg.expert_weights_scale = static_cast<float>(sg.get_f64(pfx + "expert_weights_scale", 1.0));

    if (sg.meta().has_kv(pfx + "activation.situ_beta")) {
        cfg.situ_beta        = static_cast<float>(sg.get_f64(pfx + "activation.situ_beta", 0.0));
        cfg.situ_linear_beta = static_cast<float>(sg.get_f64(pfx + "activation.situ_linear_beta", 0.0));
    } else if (!is_nano) {
        cfg.situ_beta        = 4.0f;
        cfg.situ_linear_beta = 25.0f;
    }

    cfg.hc_mult              = static_cast<int>(sg.get_u64(pfx + "hyper_connection.count", 4));
    cfg.hc_eps               = static_cast<float>(sg.get_f64(pfx + "hyper_connection.epsilon", 1e-5));
    cfg.hc_post_factor       = static_cast<float>(sg.get_f64(pfx + "hyper_connection.magnitude", is_nano ? 1.0 : 2.0));
    cfg.hc_magnitude         = cfg.hc_post_factor;
    cfg.rms_eps              = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", is_nano ? 1e-6 : 1e-5));
    cfg.mla_latent_rms_eps   = static_cast<float>(sg.get_f64(pfx + "attention.latent_norm_rms_epsilon", 1e-6));

    cfg.n_embd_per_layer     = static_cast<int>(sg.get_u64(pfx + "embedding_length_per_layer_input", is_nano ? 256 : 0));

    cfg.max_ctx              = max_ctx;
    cfg.kv_type              = kv_type;
    cfg.kv_q8_0              = (kv_type != KvCacheType::F16);

    cfg.head_count           = detail::raon1_read_num_arr<int>(sg, pfx + "attention.head_count",    cfg.n_layers, is_nano ? 16 : 40);
    cfg.head_count_kv        = detail::raon1_read_num_arr<int>(sg, pfx + "attention.head_count_kv", cfg.n_layers, 0);
    cfg.n_head               = 1;
    for (int h : cfg.head_count) cfg.n_head = std::max(cfg.n_head, h);

    cfg.default_reasoning_effort = sg.get_str(pfx + "reasoning_effort.default", "high");
    const auto eff_names  = detail::raon1_read_str_arr(sg, pfx + "reasoning_effort.names");
    const auto eff_alphas = detail::raon1_read_num_arr<float>(sg, pfx + "reasoning_effort.alpha", static_cast<int>(eff_names.size()), 0.0f);
    cfg.reasoning_effort_alpha.clear();
    for (size_t i = 0; i < eff_names.size(); ++i) {
        cfg.reasoning_effort_alpha[eff_names[i]] = eff_alphas[i];
    }
    if (cfg.reasoning_effort_alpha.empty()) {
        cfg.reasoning_effort_alpha = {{"low", 0.3f}, {"medium", 0.1f}, {"high", 0.05f}, {"xhigh", 0.02f}, {"max", 0.0f}};
    }

    if (cfg.hc_mult != 4 || cfg.kv_lora_rank != 512 || cfg.qk_pe_dim != 64 || cfg.rda_head_dim != 128) {
        throw std::runtime_error("Raon1Config requires hc_mult=4, kv_lora_rank=512, qk_pe_dim=64, rda_head_dim=128");
    }
    return cfg;
}

} // namespace rookery
