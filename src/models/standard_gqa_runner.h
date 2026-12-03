#pragma once

#include "core/model_interface.h"
#include "gguf/sharded.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rookery {

// Canonical GGUF configuration shared across CUDA and CPU/NPU backends for standard GQA Transformers (qwen2, etc.).
struct StandardGqaConfig {
    int         n_layers       = 28;
    int         n_embd         = 1536;
    int         n_ff           = 8960;
    int         n_vocab        = 151936;
    int         n_head         = 12;
    int         n_head_kv      = 2;
    int         head_dim       = 128;
    float       rope_freq_base = 1000000.0f;
    float       rms_eps        = 1e-6f;
    int         max_ctx        = 32768;
    KvCacheType kv_type        = KvCacheType::Q8_0;
    std::string model_name;
};

inline StandardGqaConfig parse_standard_gqa_config(const ShardedGguf & sg,
                                                   int max_ctx,
                                                   KvCacheType kv_type) {
    const std::string arch = sg.get_str("general.architecture");
    if (arch != "qwen2") {
        throw std::runtime_error("StandardGqaRunner: expected qwen2 GGUF, got: " + arch);
    }
    const std::string pfx = arch + ".";
    StandardGqaConfig cfg;
    cfg.n_layers       = static_cast<int>(sg.get_u64(pfx + "block_count", 28));
    cfg.n_embd         = static_cast<int>(sg.get_u64(pfx + "embedding_length", 1536));
    cfg.n_ff           = static_cast<int>(sg.get_u64(pfx + "feed_forward_length", 8960));
    cfg.n_head         = static_cast<int>(sg.get_u64(pfx + "attention.head_count", 12));
    cfg.n_head_kv      = static_cast<int>(sg.get_u64(pfx + "attention.head_count_kv", 2));
    cfg.head_dim       = static_cast<int>(sg.get_u64(pfx + "attention.key_length", cfg.n_embd / cfg.n_head));
    cfg.rope_freq_base = static_cast<float>(sg.get_f64(pfx + "rope.freq_base", 1000000.0));
    cfg.rms_eps        = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-6));
    cfg.max_ctx        = max_ctx;
    cfg.kv_type        = kv_type;
    cfg.model_name     = sg.get_str("general.name", arch);
    if (cfg.head_dim != 128) {
        throw std::runtime_error("StandardGqaRunner currently expects head_dim=128, got: " + std::to_string(cfg.head_dim));
    }
    return cfg;
}

// Unified compile-time-polymorphic GQA Transformer runner shared across CUDA and CPU/NPU backends.
// `Ops` provides backend-native tensor storage, fused kernels, and optional CUDA Graph capture
// with zero virtual-dispatch overhead inside the per-layer forward loop.
template <typename Ops>
class StandardGqaRunner final : public IModel {
public:
    StandardGqaRunner() = default;
    ~StandardGqaRunner() override = default;

    StandardGqaRunner(const StandardGqaRunner &) = delete;
    StandardGqaRunner & operator=(const StandardGqaRunner &) = delete;

    void load(const ModelLoadOpts & opts) {
        arch_ = opts.arch.empty() ? "qwen2" : opts.arch;
        ops_.load(opts, cfg_);
    }

    const StandardGqaConfig & config() const { return cfg_; }
    const std::string & arch() const override { return arch_; }

    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family             = ChatFamily::Qwen2;
        c.is_cpu                  = Ops::kIsCpu;
        c.has_mtp                 = false;
        c.has_state_checkpoints   = false;
        c.max_ctx                 = cfg_.max_ctx;
        c.n_embd                  = cfg_.n_embd;
        c.hc_mult                 = 1;
        c.default_prefill_chunk   = ops_.default_prefill_chunk();
        c.enable_thinking_default = false;
        return c;
    }

    std::vector<int> layer_devices() const override { return ops_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }

    void set_layer_hook(LayerHook * hook) override {
        hook_ = hook;
        ops_.on_hook_changed(hook != nullptr);
    }
    void warmup_decode_graphs() override {
        ops_.warmup_decode_graphs([this]() { run_body_on_device_t1(); });
    }
    void reset_state() override { ops_.reset_state(); }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits,
                 bool compute_logits = true) override {
        const int T = static_cast<int>(tokens.size());
        if (T <= 0 || positions.size() != tokens.size()) {
            throw std::runtime_error("StandardGqaRunner::forward invalid T");
        }
        if (compute_logits) out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
        ops_.run_prefill(tokens.data(), positions.data(), T, compute_logits ? out_logits.data() : nullptr,
                         [this](int n_tok, const int32_t * pos_host) {
                             run_layers(n_tok, pos_host);
                         });
    }

    int32_t forward_decode_greedy(int32_t token, int32_t pos) override {
        return ops_.run_decode_greedy(token, pos, [this]() { run_body_on_device_t1(); });
    }

    void forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) override {
        out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
        ops_.run_decode_logits(token, pos, out_logits.data(), [this]() { run_body_on_device_t1(); });
    }

private:
    void run_layers(int T, const int32_t * pos_host) {
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        ops_.embed(T);
        bool attn_norm_ready = false;
        for (int il = 0; il < cfg_.n_layers; ++il) {
            ops_.begin_layer(il, T);
            if (!attn_norm_ready) {
                ops_.attn_rmsnorm(il, T);
            }
            attn_norm_ready = false;

            ops_.qkv_proj(il, T);
            ops_.rope_kv_write_and_attn(il, pos_host, T, attn_scale);
            ops_.o_proj(il, T);
            ops_.add_rmsnorm_ffn(il, T);
            ops_.swiglu_ffn(il, T);

            const bool hooked = (hook_ != nullptr && hook_->hooks_layer(il));
            if (il + 1 < cfg_.n_layers && !hooked && ops_.can_fuse_next_attn_norm(il, il + 1)) {
                ops_.add_rmsnorm_next_attn(il, il + 1, T);
                attn_norm_ready = true;
            } else {
                ops_.add_residual(il, T);
                if (hooked) {
                    ops_.invoke_layer_hook(il, T, hook_);
                }
            }
            ops_.end_layer(il, T);
        }
    }

    void run_body_on_device_t1() {
        run_layers(1, nullptr);
    }

    std::string       arch_ = "qwen2";
    StandardGqaConfig cfg_;
    LayerHook *       hook_ = nullptr;
    Ops               ops_;
};

} // namespace rookery
