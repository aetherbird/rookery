#pragma once

#include "core/model_interface.h"
#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "gguf/sharded.h"
#include "models/qwen4exp_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rookery::cpu {

struct Qwen4CpuLayerWeights {
    bool is_recr = false;
    bool is_ple  = false;

    // Low-rank mHC pre-attn & pre-ffn
    CpuTensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    CpuTensor hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject;

    // PLE Engram (blk.1 only)
    CpuTensor ple_key, ple_value;
    CpuTensor ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // GDN linear attention
    CpuTensor wqkv, wqkv_gate;
    CpuTensor ssm_conv1d, ssm_dt, ssm_a, ssm_alpha, ssm_beta, ssm_norm, ssm_out;

    // Full QSA attention
    CpuTensor wq, wk, wv, wo;
    CpuTensor attn_q_norm, attn_k_norm;
    CpuTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // MoE + Gated Shared Expert
    CpuTensor ffn_gate_inp;
    CpuTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    CpuTensor ffn_gate_inp_shexp;
    CpuTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

class Qwen4ExpCpuModel {
public:
    Qwen4ExpCpuModel() = default;
    ~Qwen4ExpCpuModel() = default;

    Qwen4ExpCpuModel(const Qwen4ExpCpuModel &) = delete;
    Qwen4ExpCpuModel & operator=(const Qwen4ExpCpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 65536,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void reset_state();

    using StateCheckpoint = Qwen4ExpStateCheckpoint;
    void save_checkpoint(StateCheckpoint & out, int pos) const;
    void restore_checkpoint(const StateCheckpoint & cp);

    void set_layer_hook(LayerHook * hook) { hook_ = hook; }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits,
                 bool compute_logits = true);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const Qwen4ExpConfig & config() const { return cfg_; }
    std::vector<int> layer_devices() const { return std::vector<int>(static_cast<size_t>(cfg_.n_layers), -1); }
    int n_threads() const { return pool_.num_threads(); }

private:
    CpuTensor bind_tensor(const std::string & name, bool required = true) const;
    void ensure_kv_capacity(int max_pos);
    void ensure_batch_buffers(int T);
    void run_hc_mix(const CpuTensor & w_norm, const CpuTensor & w_down,
                    const CpuTensor & w_up, const CpuTensor & w_inject, int T);
    void run_forward(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, bool compute_logits);

    Qwen4ExpConfig                    cfg_;
    ShardedGguf                       sg_;
    Qwen4PleHostTable                 ple_tbl_;
    std::vector<int32_t>              token_history_;
    ThreadPool                        pool_;

    CpuTensor                         tok_embd_;
    CpuTensor                         output_hc_norm_, output_hc_down_, output_hc_up_, output_;
    std::vector<Qwen4CpuLayerWeights> layers_;

    // Persistent recurrent & KV caches
    int                               kv_cap_ = 0;
    std::vector<std::vector<float>>   gdn_conv_;
    std::vector<std::vector<float>>   gdn_state_;
    std::vector<std::vector<float>>   ple_conv_;
    std::vector<std::vector<uint8_t>> k_cache_;
    std::vector<std::vector<uint8_t>> v_cache_;
    std::vector<std::vector<float>>   idx_k_raw_cache_;
    std::vector<std::vector<float>>   idx_k_pool_cache_;

    // Batch scratch
    int                               max_alloc_T_ = 0;
    std::vector<float>                res_hc_, hc_xn_, hc_lo_, hc_gate_, hc_inject_;
    std::vector<float>                cur_, sub_out_;
    std::vector<float>                ple_emb_, ple_key_, ple_query_, ple_val_, ple_gated_, ple_norm_;
    std::vector<float>                qkv_raw_, qkv_conv_, z_buf_, alpha_, beta_, gdn_out_;
    std::vector<float>                q_full_, q_, gate_, k_, v_, attn_out_;
    std::vector<float>                idx_q_, idx_k_;
    std::vector<int32_t>              sel_pos_, sel_len_;
    std::vector<float>                router_, shexp_gate_;
    std::vector<int32_t>              top_ids_;
    std::vector<float>                top_w_;

    LayerHook *                       hook_ = nullptr;
};

} // namespace rookery::cpu
