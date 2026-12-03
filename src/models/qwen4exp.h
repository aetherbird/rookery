#pragma once

#include "core/device.h"
#include "gguf/loader.h"
#include "gguf/sharded.h"
#include "core/model_interface.h"
#include "models/qwen4exp_config.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace rookery {

struct Qwen4LayerWeights {
    int  device  = 0;
    bool is_recr = false;
    bool is_ple  = false;

    // Low-rank mHC pre-attn & pre-ffn
    DeviceTensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    DeviceTensor hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject;

    // PLE Engram (blk.1 only)
    DeviceTensor ple_key, ple_value;
    DeviceTensor ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // GDN linear attention
    DeviceTensor wqkv, wqkv_gate;
    DeviceTensor ssm_conv1d, ssm_dt, ssm_a, ssm_alpha, ssm_beta, ssm_norm, ssm_out;

    // Full QSA attention
    DeviceTensor wq, wk, wv, wo;
    DeviceTensor attn_q_norm, attn_k_norm;
    DeviceTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // MoE + Gated Shared Expert
    DeviceTensor ffn_gate_inp;
    DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    DeviceTensor ffn_gate_inp_shexp;
    DeviceTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

class Qwen4ExpModel {
public:
    Qwen4ExpModel() = default;
    ~Qwen4ExpModel();

    Qwen4ExpModel(const Qwen4ExpModel &) = delete;
    Qwen4ExpModel & operator=(const Qwen4ExpModel &) = delete;

    void load(const std::string & gguf_path,
              const std::vector<int> & gpu_ids,
              const std::vector<float> & split_weights,
              int max_ctx = 65536,
              bool kv_q8_0 = true);

    void load(const std::string & gguf_path,
              const std::vector<int> & gpu_ids,
              const std::vector<float> & split_weights,
              int max_ctx,
              KvCacheType kv_type) {
        load(gguf_path, gpu_ids, split_weights, max_ctx, kv_type != KvCacheType::F16);
    }

    void reset_state();

    using StateCheckpoint = Qwen4ExpStateCheckpoint;
    void save_checkpoint(StateCheckpoint & out, int pos) const;
    void restore_checkpoint(const StateCheckpoint & cp);

    void set_layer_hook(LayerHook * hook) { hook_ = hook; invalidate_graphs(); }
    void set_use_cuda_graphs(bool enable) { use_cuda_graphs_ = enable; invalidate_graphs(); }
    void warmup_decode_graphs();

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const Qwen4ExpConfig & config() const { return cfg_; }
    std::vector<int> layer_devices() const {
        std::vector<int> out;
        out.reserve(layers_.size());
        for (const auto & L : layers_) out.push_back(L.device);
        return out;
    }

private:
    struct DevRuntime {
        int             device          = 0;
        int             layer_start     = 0;
        int             layer_end       = 0;
        bool            has_ple_layer   = false;
        cudaStream_t    stream          = nullptr;
        cudaEvent_t     done_event      = nullptr;
        cublasHandle_t  cublas          = nullptr;
        cudaGraphExec_t decode_graph_t1 = nullptr;

        // Wide mHC residual & mix scratch
        float *   d_res_hc     = nullptr; // [T, hc * H]
        float *   d_hc_xn      = nullptr; // [T, hc * H]
        float *   d_hc_lo      = nullptr; // [T, hc_lr]
        float *   d_hc_gate    = nullptr; // [T, hc * H]
        float *   d_hc_inject  = nullptr; // [T, hc]
        float *   d_cur        = nullptr; // [T, H]
        float *   d_sub_out    = nullptr; // [T, H]

        // PLE Engram scratch (allocated only on GPU owning a PLE layer)
        float *   d_ple_emb    = nullptr; // [T, n_heads * head_dim]
        float *   d_ple_key    = nullptr; // [T, hc * H]
        float *   d_ple_query  = nullptr; // [T, hc * H]
        float *   d_ple_val    = nullptr; // [T, H]
        float *   d_ple_gated  = nullptr; // [T, hc * H]
        float *   d_ple_norm   = nullptr; // [T, hc * H]

        // GDN scratch
        float *   d_qkv_raw    = nullptr; // [T, conv_dim]
        float *   d_qkv_conv   = nullptr; // [T, conv_dim]
        float *   d_z          = nullptr; // [T, d_inner]
        float *   d_alpha      = nullptr; // [T, n_v_heads]
        float *   d_beta       = nullptr; // [T, n_v_heads]
        float *   d_gdn_out    = nullptr; // [T, d_inner]

        // Full QSA attention scratch
        float *   d_q_full     = nullptr; // [T, n_head * 512]
        float *   d_q          = nullptr; // [T, n_head * 256]
        float *   d_gate       = nullptr; // [T, n_head * 256]
        float *   d_k          = nullptr; // [T, n_kv * 256]
        float *   d_v          = nullptr; // [T, n_kv * 256]
        float *   d_attn_out   = nullptr; // [T, n_head * 256]
        float *   d_idx_q      = nullptr; // [T, idx_n_head * 128]
        float *   d_idx_k      = nullptr; // [T, 128]
        int32_t * d_sel_pos    = nullptr; // [T, top_k + kpool]
        int32_t * d_sel_len    = nullptr; // [T]

        // MoE scratch
        float *   d_router     = nullptr; // [T, n_expert]
        float *   d_shexp_gate = nullptr; // [T]
        int32_t * d_top_ids    = nullptr; // [T, k_used]
        float *   d_top_w      = nullptr; // [T, k_used]

        int32_t * d_tokens     = nullptr;
        int32_t * d_pos        = nullptr;
        float *   d_logits     = nullptr; // [n_vocab] on last GPU
        int32_t * d_argmax     = nullptr; // [1] on last GPU

        void *    d_scratch     = nullptr;
        size_t    scratch_bytes = 0;
    };

    void compute_ple_host(const int32_t * tokens, const int32_t * positions, int T, std::vector<float> & out_emb);
    void run_hc_mix(DevRuntime & rt, const DeviceTensor & w_norm, const DeviceTensor & w_down,
                    const DeviceTensor & w_up, const DeviceTensor & w_inject, int T);
    void run_gpu_segment(size_t gi, int T, bool run_argmax, int kv_len_max = 0);
    void capture_decode_graphs();
    void invalidate_graphs() noexcept;

    Qwen4ExpConfig                   cfg_;
    ShardedGguf                      sg_;            // Kept open for mmap'd host-RAM PLE table!
    Qwen4PleHostTable                ple_tbl_;
    std::vector<int32_t>             token_history_; // [max_ctx] for PLE predecessor lookup
    std::vector<float>               h_ple_buf_;

    WeightPool                       pool_;
    DeviceTensor                     tok_embd_;
    DeviceTensor                     output_hc_norm_, output_hc_down_, output_hc_up_, output_;
    std::vector<Qwen4LayerWeights>   layers_;

    std::vector<float *>             gdn_conv_;
    std::vector<float *>             gdn_state_;
    std::vector<float *>             ple_conv_;
    std::vector<void *>              k_cache_;
    std::vector<void *>              v_cache_;
    std::vector<float *>             idx_k_raw_cache_;
    std::vector<float *>             idx_k_pool_cache_;

    std::vector<DevRuntime>          runtimes_;
    int                              max_batch_       = 512;
    bool                             use_cuda_graphs_ = true;
    bool                             graphs_ready_    = false;
    LayerHook *                      hook_            = nullptr;
};

} // namespace rookery
