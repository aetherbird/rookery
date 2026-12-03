#pragma once

#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "gguf/sharded.h"
#include "models/sensenova_loop_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rookery {

struct LayerHook;

namespace cpu {

struct SenseNovaLoopCpuLayer {
    bool is_recr = false;
    bool has_mhc = false;

    CpuTensor attn_norm, post_attn_norm;

    // 2-stream mHC routers (present for physical layers in [mhc_start, mhc_end))
    CpuTensor hc_attn_w, hc_attn_b;
    CpuTensor hc_ffn_w, hc_ffn_b;

    // GDN linear attention
    CpuTensor wqkv_gate;      // fused [Q, K, V, Z]
    CpuTensor ssm_beta_alpha; // fused [beta, alpha]
    CpuTensor wqkv, wgate;    // fallback if unfused GGUF
    CpuTensor ssm_alpha, ssm_beta;
    CpuTensor ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;

    // Full GQA attention
    CpuTensor wq, wk, wv, wo;
    CpuTensor attn_q_norm, attn_k_norm;

    // Dense SwiGLU FFN
    CpuTensor ffn_gate, ffn_up, ffn_down;
};

class SenseNovaLoopCpuModel {
public:
    SenseNovaLoopCpuModel() = default;
    ~SenseNovaLoopCpuModel() = default;

    SenseNovaLoopCpuModel(const SenseNovaLoopCpuModel &) = delete;
    SenseNovaLoopCpuModel & operator=(const SenseNovaLoopCpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 8192,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void reset_state();

    struct GdnCheckpoint {
        int pos = 0;
        std::vector<std::vector<float>> conv;
        std::vector<std::vector<float>> ssm;
    };
    void save_gdn_checkpoint(GdnCheckpoint & out, int pos) const;
    void restore_gdn_checkpoint(const GdnCheckpoint & cp);

    void set_layer_hook(LayerHook * hook) { hook_ = hook; }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits,
                 bool compute_logits = true);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const SenseNovaLoopConfig & config() const { return cfg_; }
    std::vector<int> layer_devices() const { return std::vector<int>(static_cast<size_t>(cfg_.n_visits), -1); }

private:
    CpuTensor bind_tensor(const std::string & name, bool required = true) const;
    void ensure_batch_buffers(int T);
    void ensure_kv_capacity(int needed_pos);
    void run_forward(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, bool compute_logits);

    ShardedGguf                        sg_;
    SenseNovaLoopConfig                cfg_;
    ThreadPool                         pool_;
    LayerHook *                        hook_ = nullptr;

    CpuTensor                          tok_embd_, output_norm_, output_;
    std::vector<SenseNovaLoopCpuLayer> layers_;   // [n_phys]
    std::vector<float>                 inv_freq_; // [rope_dim / 2]

    // Per-logical-visit persistent state [n_visits]
    std::vector<std::vector<float>>    gdn_conv_;
    std::vector<std::vector<float>>    gdn_state_;
    int                                kv_cap_ = 0;
    std::vector<std::vector<uint8_t>>  k_cache_;
    std::vector<std::vector<uint8_t>>  v_cache_;

    // Reusable scratch buffers
    int max_alloc_T_ = 0;
    std::vector<float> cur_, res_, mhc_ctrl_, x_norm_, sub_out_;
    std::vector<float> qkvz_, qkv_conv_, ba_, alpha_, beta_, gdn_out_;
    std::vector<float> q_full_, q_buf_, gate_buf_, k_buf_, v_buf_, attn_out_;
    std::vector<float> ff_gate_, ff_up_, logits_buf_;
};

} // namespace cpu
} // namespace rookery
