#pragma once

#include "core/model_interface.h"
#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "gguf/sharded.h"
#include "models/maxwell_moe_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rookery::cpu {

struct MaxwellCpuLayerWeights {
    CpuTensor attn_norm, ffn_norm;
    CpuTensor wq, wk, wv, wo;
    CpuTensor attn_q_norm, attn_k_norm;
    CpuTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    CpuTensor hc_attn_fn, hc_attn_base, hc_attn_scale;
    CpuTensor hc_ffn_fn,  hc_ffn_base,  hc_ffn_scale;

    CpuTensor ffn_gate, ffn_up, ffn_down;

    CpuTensor ffn_gate_inp, ffn_exp_probs_b;
    CpuTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    CpuTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

class MaxwellMoeCpuModel {
public:
    MaxwellMoeCpuModel() = default;
    ~MaxwellMoeCpuModel() = default;

    MaxwellMoeCpuModel(const MaxwellMoeCpuModel &) = delete;
    MaxwellMoeCpuModel & operator=(const MaxwellMoeCpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 4096,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void set_layer_hook(LayerHook * hook) { hook_ = hook; }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits,
                 bool compute_logits = true);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const MaxwellConfig & config() const { return cfg_; }
    std::vector<int> layer_devices() const { return std::vector<int>(static_cast<size_t>(cfg_.n_layers), -1); }
    int n_threads() const { return pool_.num_threads(); }

private:
    CpuTensor bind_tensor(const std::string & name, bool required = true) const;
    void ensure_kv_capacity(int max_pos);
    void ensure_batch_buffers(int T);
    void run_forward(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, bool compute_logits);

    MaxwellConfig                       cfg_;
    ShardedGguf                         sg_;
    ThreadPool                          pool_;

    CpuTensor                           tok_embd_;
    CpuTensor                           hc_head_fn_, hc_head_base_, hc_head_scale_;
    CpuTensor                           output_norm_, output_;
    std::vector<MaxwellCpuLayerWeights> layers_;

    bool                                msa_enabled_ = false;
    int                                 kv_cap_      = 0;
    std::vector<std::vector<uint8_t>>   k_caches_;
    std::vector<std::vector<uint8_t>>   v_caches_;
    std::vector<std::vector<uint8_t>>   ik_caches_;

    int                                 max_alloc_T_ = 0;
    std::vector<float>                  inpL_, inpL_alt_;
    std::vector<float>                  mixes_, post_, comb_;
    std::vector<float>                  x_norm_, sub_out_;
    std::vector<float>                  q_, k_, v_, attn_out_;
    std::vector<float>                  iq_, ik_;
    std::vector<int32_t>                msa_blocks_, msa_kcnt_;
    std::vector<float>                  ffn_g_, ffn_u_;
    std::vector<float>                  router_;
    std::vector<int32_t>                top_ids_;
    std::vector<float>                  top_w_;

    LayerHook *                         hook_ = nullptr;
};

} // namespace rookery::cpu
