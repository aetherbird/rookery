#pragma once

#include "core/model_interface.h"
#include "models/standard_gqa_runner.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rookery::cpu {

using Qwen2CpuConfig = rookery::StandardGqaConfig;

std::unique_ptr<rookery::IModel> create_qwen2_cpu_model(const rookery::ModelLoadOpts & opts);

// Backward-compatible wrapper around StandardGqaRunner<CpuStandardGqaOps> for tests/test_qwen2_forward.cpp.
class Qwen2CpuModel {
public:
    Qwen2CpuModel();
    ~Qwen2CpuModel();

    Qwen2CpuModel(const Qwen2CpuModel &) = delete;
    Qwen2CpuModel & operator=(const Qwen2CpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 32768,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void reset_state() { if (impl_) impl_->reset_state(); }
    bool has_mtp() const { return false; }
    void set_layer_hook(LayerHook * hook) { if (impl_) impl_->set_layer_hook(hook); }
    void warmup_decode_graphs() {}

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits) {
        impl_->forward(tokens, positions, out_logits, true);
    }

    int32_t forward_decode_greedy(int32_t token, int32_t pos) {
        return impl_->forward_decode_greedy(token, pos);
    }

    void forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
        impl_->forward_decode_logits(token, pos, out_logits);
    }

    const Qwen2CpuConfig & config() const { return cfg_; }
    int num_threads() const { return num_threads_; }
    std::vector<int> layer_devices() const { return impl_ ? impl_->layer_devices() : std::vector<int>{}; }

private:
    Qwen2CpuConfig                   cfg_;
    int                              num_threads_ = 1;
    std::unique_ptr<rookery::IModel> impl_;
};

} // namespace rookery::cpu
