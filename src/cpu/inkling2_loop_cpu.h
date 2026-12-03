#pragma once

#include "core/model_interface.h"
#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "gguf/sharded.h"
#include "models/inkling2_loop_config.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rookery::cpu {

struct Inkling2CpuLoopCtrlWeights {
    CpuTensor msg_query;      // [n_embd, 4] F32
    CpuTensor ctrl_down[4];   // [2*n_embd, gate_rank]
    CpuTensor ctrl_gain[4];   // [gate_rank, n_embd]
    CpuTensor ctrl_forget[4]; // [gate_rank, n_embd]
};

struct Inkling2CpuLayerWeights {
    bool is_swa = true;

    // Attention projections
    CpuTensor wq, wk, wv, wo, wqkv_gate;
    CpuTensor attn_q_clip, attn_sink_proj;
    CpuTensor attn_rel, attn_rel_bias, attn_rel_clip;

    // Short convolutions
    CpuTensor attn_k_conv, attn_v_conv, attn_post_conv, ffn_post_conv;
    CpuTensor attn_k_conv_proj, attn_v_conv_proj; // global layers only

    // Norms & Block Attention Residuals
    CpuTensor attn_norm; // SWA only
    CpuTensor attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm; // global only
    CpuTensor attn_res_query; // optional (absent on ip == 0)
    CpuTensor ffn_res_query;

    // MoE
    CpuTensor ffn_norm;
    CpuTensor ffn_gate_inp;
    CpuTensor ffn_exp_probs_b;
    CpuTensor ffn_gate_up_exps;
    CpuTensor ffn_down_exps;

    // Loop controller (only populated for ip in [core_start, core_end) when n_passes > 1)
    bool has_loop_ctrl = false;
    Inkling2CpuLoopCtrlWeights loop;

    // Optional runtime attention LoRA (RKLO v1: 0=q, 1=k, 2=v, 3=o)
    struct LoraSlot {
        std::vector<float> A; // [rank, in_dim]
        std::vector<float> B; // [out_dim, rank]
        int   in_dim  = 0;
        int   out_dim = 0;
        int   rank    = 0;
        float scale   = 0.0f;
    };
    LoraSlot lora[4];

    // Optional ResidualMoEBank sidecar (blk.{ip}.res_ffn_*)
    bool      has_res_moe = false;
    CpuTensor res_ffn_gate_inp;     // [H, E]
    CpuTensor res_ffn_gate_up_exps; // [H, 2*I, E]
    CpuTensor res_ffn_down_exps;    // [I, H, E]
};

class Inkling2CpuModel {
public:
    Inkling2CpuModel() = default;
    ~Inkling2CpuModel() = default;

    Inkling2CpuModel(const Inkling2CpuModel &) = delete;
    Inkling2CpuModel & operator=(const Inkling2CpuModel &) = delete;

    void load(const std::string & gguf_path,
              int max_ctx = 65536,
              KvCacheType kv_type = KvCacheType::Q8_0,
              int n_threads = 0);

    void reset_state();

    using ConvCheckpoint = Inkling2ConvCheckpoint;
    void save_conv_checkpoint(ConvCheckpoint & out, int pos) const;
    void restore_conv_checkpoint(const ConvCheckpoint & cp);

    int swa_safe_rollback_limit() const {
        return std::max(0, cfg_.swa_cap - cfg_.swa_window);
    }

    void set_layer_hook(LayerHook * hook) { hook_ = hook; }
    void load_lora(const std::string & rklo_path);
    void load_resmoe(const std::string & gguf_path, float scale = 1.0f);
    void set_resmoe_scale(float scale) { res_moe_scale_ = scale; }
    bool has_resmoe() const { return res_moe_layers_ > 0; }
    int  resmoe_layers() const { return res_moe_layers_; }
    int  resmoe_n_expert() const { return res_moe_n_expert_; }
    int  resmoe_k_used() const { return res_moe_k_used_; }
    int  resmoe_ff() const { return res_moe_ff_; }
    float resmoe_scale() const { return res_moe_scale_; }
    const std::string & resmoe_path() const { return res_moe_path_; }

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);

    void forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const Inkling2Config & config() const { return cfg_; }
    std::vector<int> layer_devices() const { return std::vector<int>(static_cast<size_t>(cfg_.n_phys), -1); }
    int n_threads() const { return pool_.num_threads(); }

private:
    void ensure_kv_capacity(int max_pos);
    void ensure_batch_buffers(int T);
    void run_forward(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, bool compute_logits);

    Inkling2Config                       cfg_;
    std::unique_ptr<ShardedGguf>         sg_;
    std::unique_ptr<ShardedGguf>         res_moe_sg_;
    ThreadPool                           pool_;

    CpuTensor                            tok_embd_, tok_norm_;
    CpuTensor                            output_res_query_, output_norm_, output_;
    std::vector<Inkling2CpuLayerWeights> layers_; // [n_phys]

    // Per-logical-slot KV caches & ShortConv states ([n_slots])
    int                                  kv_cap_ = 0; // global KV allocated capacity
    std::vector<std::vector<uint8_t>>    k_cache_;
    std::vector<std::vector<uint8_t>>    v_cache_;
    std::vector<std::vector<float>>      conv_k_;
    std::vector<std::vector<float>>      conv_v_;
    std::vector<std::vector<float>>      conv_attn_;
    std::vector<std::vector<float>>      conv_ffn_;

    // Batch scratch buffers
    int                                  max_alloc_T_ = 0;
    std::vector<float>                   cur_, inp_sa_, prelude_, bank_out_;
    std::vector<std::vector<float>>      blocks_;
    std::vector<std::vector<float>>      bank_;
    std::vector<float>                   mixed3_, messages_;
    std::vector<float>                   inputs_[3];
    std::vector<float>                   ctrl_in_, ctrl_hid_, ctrl_gain_, ctrl_forg_;

    std::vector<float>                   q_, k_raw_, v_raw_, k_, v_;
    std::vector<float>                   k_dyn_, v_dyn_, r_, sinks_, bias_table_;
    std::vector<float>                   attn_out_, attn_gate_, wo_raw_, sub_out_;

    std::vector<float>                   x_norm_, router_, moe_raw_, logits_padded_;
    std::vector<int32_t>                 top_ids_;
    std::vector<float>                   top_w_;
    std::vector<float>                   lora_tmp_;

    // Optional ResidualMoEBank sidecar metadata
    std::string                          res_moe_path_;
    int                                  res_moe_layers_   = 0;
    int                                  res_moe_n_expert_ = 0;
    int                                  res_moe_k_used_   = 0;
    int                                  res_moe_ff_       = 0;
    float                                res_moe_scale_    = 1.0f;

    LayerHook *                          hook_             = nullptr;
};

} // namespace rookery::cpu
