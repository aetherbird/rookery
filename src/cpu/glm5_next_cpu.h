#pragma once

#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "gguf/sharded.h"
#include "models/glm5_next_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rookery {

struct LayerHook;

namespace cpu {

struct Glm5CpuLayer {
    bool is_kda = false;

    CpuTensor attn_norm, ffn_norm;
    CpuTensor hc_attn_fn, hc_attn_base, hc_attn_scale;
    CpuTensor hc_ffn_fn,  hc_ffn_base,  hc_ffn_scale;

    // KDA linear-attention tensors
    CpuTensor wq, wk, wv, wo;
    CpuTensor ssm_conv_q, ssm_conv_k, ssm_conv_v;
    CpuTensor ssm_f_a, ssm_f_b, ssm_dt_bias, ssm_a;
    CpuTensor ssm_beta;
    CpuTensor ssm_g_a, ssm_g_b, ssm_norm;

    // MLA-512 attention tensors
    CpuTensor wq_a, attn_q_a_norm, wq_b;
    CpuTensor wkv_a_mqa, attn_kv_a_norm, wk_b, wv_b;

    // Dense FFN (il < n_dense_lead)
    CpuTensor ffn_gate, ffn_up, ffn_down;

    // MoE FFN (il >= n_dense_lead)
    CpuTensor ffn_gate_inp, ffn_exp_probs_b;
    CpuTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    CpuTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

class Glm5NextCpuModel {
public:
    Glm5NextCpuModel() = default;
    ~Glm5NextCpuModel() = default;

    Glm5NextCpuModel(const Glm5NextCpuModel &) = delete;
    Glm5NextCpuModel & operator=(const Glm5NextCpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 8192,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void reset_state();

    struct KdaCheckpoint {
        int pos = 0;
        std::vector<std::vector<float>> conv_q;
        std::vector<std::vector<float>> conv_k;
        std::vector<std::vector<float>> conv_v;
        std::vector<std::vector<float>> ssm;
    };
    void save_kda_checkpoint(KdaCheckpoint & out, int pos) const;
    void restore_kda_checkpoint(const KdaCheckpoint & cp);

    void set_layer_hook(LayerHook * hook) { hook_ = hook; }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits,
                 bool compute_logits = true);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const Glm5Config & config() const { return cfg_; }
    std::vector<int> layer_devices() const { return std::vector<int>(layers_.size(), -1); }

private:
    CpuTensor bind_tensor(const std::string & name, bool required = true) const;
    void ensure_batch_buffers(int T);
    void ensure_kv_capacity(int needed_pos);
    void run_forward(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, bool compute_logits);

    ShardedGguf               sg_;
    Glm5Config                cfg_;
    ThreadPool                pool_;
    LayerHook *               hook_ = nullptr;

    CpuTensor                 tok_embd_, output_norm_, output_;
    std::vector<Glm5CpuLayer> layers_;

    // Per-layer persistent state
    std::vector<std::vector<float>>   kda_conv_q_, kda_conv_k_, kda_conv_v_, kda_state_;
    int                               kv_cap_ = 0;
    std::vector<std::vector<uint8_t>> mla_kv_cache_;

    // Reusable scratch buffers
    int max_alloc_T_ = 0;
    std::vector<float>   inpL_, inpL_alt_, mixes_, post_, comb_, x_norm_, sub_out_;
    std::vector<float>   kda_q_, kda_k_, kda_v_, kda_qc_, kda_kc_, kda_vc_;
    std::vector<float>   kda_fa_, kda_g_, kda_beta_, kda_out_, kda_ga_, kda_gate_;
    std::vector<float>   mla_qr_, mla_q_, mla_qabs_, mla_kv_, mla_olat_, mla_o_;
    std::vector<float>   ffn_g_, ffn_u_, router_, top_w_, logits_buf_;
    std::vector<int32_t> top_ids_;
};

} // namespace cpu
} // namespace rookery
