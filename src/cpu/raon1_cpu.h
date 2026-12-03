#pragma once

#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "gguf/sharded.h"
#include "models/raon1_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rookery {

struct LayerHook;

namespace cpu {

using Raon1CpuConfig = rookery::Raon1Config;

struct Raon1CpuLayer {
    bool is_rda            = false;
    int  n_head            = 16;
    bool uses_hc_chart     = false;
    bool uses_packed_rda   = false;
    bool uses_fused_ffn_up = false;

    CpuTensor attn_norm, ffn_norm;

    // 4-stream Raon-mHC tensors (chart for raon1nano, scale for raon1_mini)
    CpuTensor hc_attn_fn, hc_attn_base, hc_attn_chart, hc_attn_scale;
    CpuTensor hc_ffn_fn,  hc_ffn_base,  hc_ffn_chart,  hc_ffn_scale;

    // RDA linear-attention tensors (packed raon1nano OR separate raon1_mini)
    CpuTensor wqkv;       // [n_embd, 4 * d_inner] = [q | k | v | g2]
    CpuTensor wq, wk, wv, ssm_g;
    CpuTensor ssm_conv1d; // [4, 3 * d_inner]      = [conv_q | conv_k | conv_v]
    CpuTensor ssm_conv_q, ssm_conv_k, ssm_conv_v;
    CpuTensor ssm_f_a;    // [n_embd, rank + 2*H] (packed) or [n_embd, rank] (separate)
    CpuTensor ssm_f_b;    // [rank, d_inner]
    CpuTensor ssm_dt_bias;// [d_inner]
    CpuTensor ssm_a;      // [n_head] (separate)
    CpuTensor ssm_beta, ssm_rda;
    CpuTensor ssm_norm;   // [head_dim]

    // NoPE Gated MLA tensors
    CpuTensor wq_a, attn_q_a_norm, wq_b;
    CpuTensor wkv_a_mqa, attn_kv_a_norm;
    CpuTensor wk_b, wv_b;
    CpuTensor attn_gate;

    // Attention output projection (common to RDA and MLA)
    CpuTensor wo;

    // Dense FFN (fused ffn_up split or separate ffn_gate/ffn_up)
    CpuTensor ffn_gate, ffn_up_half, ffn_down;

    // MoE FFN (raon1_mini, il >= n_dense_lead)
    CpuTensor ffn_gate_inp, ffn_exp_probs_b;
    CpuTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    CpuTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // Per-Layer Input (PLE) gating block (raon1nano)
    CpuTensor per_layer_inp_gate;  // [n_embd, n_ple] (pre-divided by hc_mult -> takes stream sum!)
    CpuTensor per_layer_proj;      // [n_ple, n_embd]
    CpuTensor per_layer_post_norm; // [n_embd]

    // Optional reasoning-effort steering vector [n_embd] F32 (raon1_mini)
    CpuTensor ffn_effort_steer;
};

// Native ARM64 NEON+sdot / x86 AVX2 CPU backend for KRAFTON/Raon-1-nano (raon1nano GGUF).
// Features zero-copy mmap with MADV_RANDOM NVMe PLE offload, 4-stream Raon-mHC,
// 18 RDA + 6 NoPE Gated MLA layers, fused T=1 SwiGLU FFN, RDA checkpoints, and LayerHook support.
class Raon1CpuModel {
public:
    Raon1CpuModel() = default;
    ~Raon1CpuModel() = default;

    Raon1CpuModel(const Raon1CpuModel &) = delete;
    Raon1CpuModel & operator=(const Raon1CpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 8192,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void load(const std::string & gguf_path,
              int max_ctx,
              bool kv_q8_0,
              int n_threads = 0) {
        load(gguf_path, max_ctx, kv_q8_0 ? KvCacheType::Q8_0 : KvCacheType::F16, n_threads);
    }

    void reset_state();

    struct RdaCheckpoint {
        int pos = 0;
        std::vector<std::vector<float>> conv_q;
        std::vector<std::vector<float>> conv_k;
        std::vector<std::vector<float>> conv_v;
        std::vector<std::vector<float>> ssm;
    };
    void save_rda_checkpoint(RdaCheckpoint & out, int pos) const;
    void restore_rda_checkpoint(const RdaCheckpoint & cp);

    bool has_mtp() const { return false; }
    void set_layer_hook(LayerHook * hook) { hook_ = hook; }
    void warmup_decode_graphs() {}
    void set_reasoning_effort(const std::string & effort);
    const std::string & reasoning_effort() const { return cur_effort_; }
    float reasoning_effort_alpha() const { return effort_alpha_; }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits,
                 bool compute_logits = true);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const Raon1CpuConfig & config() const { return cfg_; }
    std::vector<int> layer_devices() const { return std::vector<int>(layers_.size(), -1); }
    int num_threads() const { return pool_.num_threads(); }

private:
    CpuTensor bind_tensor(const std::string & name, bool required = true) const;
    void ensure_batch_buffers(int T);
    void ensure_kv_capacity(int needed_pos);
    void run_forward(const int32_t * tokens, const int32_t * positions, int T, float * out_logits, bool compute_logits);

    ShardedGguf                sg_;
    Raon1CpuConfig             cfg_;
    ThreadPool                 pool_;
    LayerHook *                hook_ = nullptr;

    CpuTensor                  tok_embd_;
    CpuTensor                  per_layer_tok_embd_;
    CpuTensor                  per_layer_model_proj_;
    CpuTensor                  per_layer_proj_norm_;
    CpuTensor                  output_norm_;
    CpuTensor                  output_;
    std::vector<Raon1CpuLayer> layers_;

    // Persistent RDA recurrent state (18 layers)
    std::vector<std::vector<float>> rda_conv_q_;
    std::vector<std::vector<float>> rda_conv_k_;
    std::vector<std::vector<float>> rda_conv_v_;
    std::vector<std::vector<float>> rda_state_;

    // Persistent MLA latent KV caches (6 layers, lazy-growing)
    int                               kv_cap_ = 0;
    std::vector<std::vector<uint8_t>> mla_kv_cache_;

    // Scratch activation buffers
    int max_alloc_T_ = 0;
    std::vector<float> cur_emb_;
    std::vector<float> stream_a_;
    std::vector<float> stream_b_;
    std::vector<float> hc_mixes_;
    std::vector<float> hc_post_;
    std::vector<float> hc_comb_;
    std::vector<float> x_norm_;
    std::vector<float> sub_out_;

    // PLE scratch
    std::vector<float> ple_raw_;
    std::vector<float> ple_proj_;
    std::vector<float> ple_buf_;
    std::vector<float> ple_sum_;
    std::vector<float> ple_gate_;

    // RDA scratch
    std::vector<float> rda_qkvg_;
    std::vector<float> rda_q_, rda_k_, rda_v_, rda_g2_;
    std::vector<float> rda_qc_, rda_kc_, rda_vc_;
    std::vector<float> rda_fab_, rda_fa_, rda_decay_, rda_beta_, rda_delta_, rda_out_;

    // MLA scratch
    std::vector<float> mla_qr_, mla_qall_, mla_qnope_, mla_qpe_, mla_qabs_, mla_q576_;
    std::vector<float> mla_kvall_, mla_olat_, mla_o_, mla_gate_;

    // Dense & MoE FFN scratch
    std::vector<float>   ffn_g_, ffn_u_;
    std::vector<float>   moe_router_, moe_top_w_;
    std::vector<int32_t> moe_top_ids_;
    std::vector<float>   moe_x_grp_, moe_g_grp_, moe_u_grp_, moe_y_grp_;

    // Reasoning effort state (raon1_mini)
    std::string cur_effort_   = "high";
    float       effort_alpha_ = 0.05f;

    // Reusable decode logits buffer
    std::vector<float> logits_buf_;
};

} // namespace cpu
} // namespace rookery
