#pragma once

#include "core/device.h"
#include "gguf/loader.h"
#include "gguf/sharded.h"
#include "core/model_interface.h"
#include "models/inkling2_loop_config.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace rookery {

struct Inkling2LoopCtrlWeights {
    DeviceTensor msg_query;        // [n_embd, 4] F32
    DeviceTensor ctrl_down[4];     // [2*n_embd, gate_rank] F32 (Q, K, V, FFN)
    DeviceTensor ctrl_gain[4];     // [gate_rank, n_embd] F32
    DeviceTensor ctrl_forget[4];   // [gate_rank, n_embd] F32
};

struct Inkling2LayerWeights {
    int  device = 0;
    bool is_swa = true;

    // Attention projections
    DeviceTensor wq, wk, wv, wo, wqkv_gate;
    DeviceTensor attn_q_clip, attn_sink_proj;
    DeviceTensor attn_rel, attn_rel_bias, attn_rel_clip;

    // Short convolutions
    DeviceTensor attn_k_conv, attn_v_conv, attn_post_conv, ffn_post_conv;
    DeviceTensor attn_k_conv_proj, attn_v_conv_proj; // global layers only

    // Norms & Block Attention Residuals
    DeviceTensor attn_norm; // SWA only
    DeviceTensor attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm; // global only
    DeviceTensor attn_res_query; // optional (absent on ip == 0)
    DeviceTensor ffn_res_query;

    // MoE
    DeviceTensor ffn_norm;
    DeviceTensor ffn_gate_inp;
    DeviceTensor ffn_exp_probs_b;
    DeviceTensor ffn_gate_up_exps;
    DeviceTensor ffn_down_exps;
    // Remote expert slice [split_e_, n_expert) on GPU 1 when expert_split_mode_ is active
    DeviceTensor ffn_gate_up_exps_r;
    DeviceTensor ffn_down_exps_r;

    // Loop controller (only populated for ip in [core_start, core_end))
    bool has_loop_ctrl = false;
    Inkling2LoopCtrlWeights loop;

    // Optional runtime attention LoRA (RKLO v1: 0=q, 1=k, 2=v, 3=o)
    struct LoraSlot {
        float * d_A    = nullptr; // [rank, in_dim] F32
        float * d_B    = nullptr; // [out_dim, rank] F32
        int     in_dim = 0;
        int     out_dim = 0;
        int     rank   = 0;
        float   scale  = 0.0f;
    };
    LoraSlot lora[4];

    // Optional ResidualMoEBank sidecar (blk.{ip}.res_ffn_*)
    bool         has_res_moe = false;
    DeviceTensor res_ffn_gate_inp;     // F32 [H, E]
    DeviceTensor res_ffn_gate_up_exps; // Q8_0 / IQ4_NL SoA [H, 2*I, E]
    DeviceTensor res_ffn_down_exps;    // Q8_0 / IQ4_NL SoA [I, H, E]
};

class Inkling2LoopModel {
public:
    Inkling2LoopModel() = default;
    ~Inkling2LoopModel();

    Inkling2LoopModel(const Inkling2LoopModel &) = delete;
    Inkling2LoopModel & operator=(const Inkling2LoopModel &) = delete;

    void load(const std::string & gguf_path,
              const std::vector<int> & gpu_ids,
              int max_ctx = 65536,
              KvCacheType kv_type = KvCacheType::Q8_0);

    void reset_state();

    using ConvCheckpoint = Inkling2ConvCheckpoint;
    void save_conv_checkpoint(ConvCheckpoint & out, int pos) const;
    void restore_conv_checkpoint(const ConvCheckpoint & cp);

    // Maximum tokens we can safely roll back in prefix cache without SWA ring-buffer wraparound
    int swa_safe_rollback_limit() const {
        return std::max(0, cfg_.swa_cap - cfg_.swa_window);
    }

    void set_layer_hook(LayerHook * hook) { hook_ = hook; invalidate_graphs(); }
    void load_lora(const std::string & rklo_path);
    void load_resmoe(const std::string & gguf_path, float scale = 1.0f);
    void set_resmoe_scale(float scale) { res_moe_scale_ = scale; invalidate_graphs(); }
    bool has_resmoe() const { return res_moe_layers_ > 0; }
    int  resmoe_layers() const { return res_moe_layers_; }
    int  resmoe_n_expert() const { return res_moe_n_expert_; }
    int  resmoe_k_used() const { return res_moe_k_used_; }
    int  resmoe_ff() const { return res_moe_ff_; }
    float resmoe_scale() const { return res_moe_scale_; }
    const std::string & resmoe_path() const { return res_moe_path_; }
    void set_use_cuda_graphs(bool enable) { use_cuda_graphs_ = enable; invalidate_graphs(); }
    void warmup_decode_graphs();

    void forward(const std::vector<int32_t> & tokens,
                 const std::vector<int32_t> & positions,
                 std::vector<float> & out_logits);

    int32_t forward_decode_greedy(int32_t token, int32_t pos);
    void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits);

    const Inkling2Config & config() const { return cfg_; }
    std::vector<int> layer_devices() const {
        std::vector<int> out;
        out.reserve(layers_.size());
        for (const auto & L : layers_) out.push_back(L.device);
        return out;
    }

private:
    static constexpr int MAX_BLOCKS = 8;
    static constexpr int MAX_BANK   = 4;

    struct DevRuntime {
        int            device     = 0;
        cudaStream_t   stream     = nullptr;
        cudaEvent_t    done_event = nullptr;
        cublasHandle_t cublas     = nullptr;

        // Activation / residual stream buffers ([max_batch_, n_embd])
        float * d_cur        = nullptr;
        float * d_inp_sa     = nullptr;
        float * d_ffn_inp    = nullptr;
        float * d_prelude    = nullptr;
        float * d_bank_out   = nullptr;
        float * d_blocks[MAX_BLOCKS] = {};
        float * d_bank[MAX_BANK]     = {};
        const float ** d_block_ptrs  = nullptr; // device array [MAX_BLOCKS]
        const float ** d_bank_ptrs   = nullptr; // device array [MAX_BANK]

        // Depth mix & loop controller scratch
        float * d_mixed3     = nullptr; // [3, max_batch_, n_embd]
        float * d_messages   = nullptr; // [4, max_batch_, n_embd]
        float * d_inputs[3]  = {};      // [max_batch_, n_embd]
        float * d_ctrl_in    = nullptr; // [max_batch_, 2*n_embd]
        float * d_ctrl_hid   = nullptr; // [max_batch_, gate_rank]
        float * d_ctrl_gain  = nullptr; // [max_batch_, n_embd]
        float * d_ctrl_forg  = nullptr; // [max_batch_, n_embd]

        // Attention scratch
        float * d_q          = nullptr; // [max_batch_, d_q]
        float * d_k_raw      = nullptr; // [max_batch_, d_kv]
        float * d_v_raw      = nullptr; // [max_batch_, d_kv]
        float * d_k          = nullptr; // [max_batch_, d_kv]
        float * d_v          = nullptr; // [max_batch_, d_kv]
        float * d_k_dyn      = nullptr; // [max_batch_, n_kv * 4]
        float * d_v_dyn      = nullptr; // [max_batch_, n_kv * 4]
        float * d_r          = nullptr; // [max_batch_, n_head * n_rel]
        float * d_sinks      = nullptr; // [max_batch_, n_head]
        float * d_bias_table = nullptr; // [max_batch_, n_head, n_extent + 1]
        float * d_attn_out   = nullptr; // [max_batch_, d_q]
        float * d_attn_gate  = nullptr; // [max_batch_, d_q]
        float * d_wo_raw     = nullptr; // [max_batch_, n_embd]
        float * d_sub_out    = nullptr; // [max_batch_, n_embd]

        // MoE scratch
        float *   d_x_norm   = nullptr; // [max_batch_, n_embd]
        float *   d_router   = nullptr; // [max_batch_, n_expert]
        int32_t * d_top_ids  = nullptr; // [max_batch_, n_expert_used]
        float *   d_top_w    = nullptr; // [max_batch_, n_expert_used]
        float *   d_moe_raw  = nullptr; // [max_batch_, n_embd]

        // IO buffers (on GPU 0)
        int32_t * d_tokens   = nullptr; // [max_batch_]
        int32_t * d_pos      = nullptr; // [max_batch_]
        float *   d_logits   = nullptr; // [n_vocab_padded]
        int32_t * d_argmax   = nullptr; // [1]

        void *  d_scratch     = nullptr;
        size_t  scratch_bytes = 0;
        float * d_lora_tmp    = nullptr; // [max_batch_, lora_max_rank_]

        // Concurrent asymmetric expert-split fields
        float *     d_remote_out = nullptr; // [max_batch_, n_embd] on GPU 0
        int32_t *   d_step_id    = nullptr; // [1] monotonic step counter for mapped-host spin-sync
        cudaEvent_t router_done  = nullptr; // GPU 0 -> GPU 1 prefill/non-graph router sync
    };

    void run_layer(DevRuntime & rt, int il, int ip, int T, int & n_blocks, bool has_messages, int kv_len_max, bool use_mapped_sync = false);
    void run_prelude(int T, int kv_len_max, bool use_mapped_sync = false);
    void run_core(int T, int kv_len_max, bool use_mapped_sync = false);
    void run_postlude_prefix(int T, int kv_len_max);
    void run_postlude_and_head(int T, bool run_argmax, int kv_len_max, bool use_mapped_sync = false);
    void run_head_only(bool run_argmax);
    void run_single_gpu_all(int T, bool run_argmax, int kv_len_max, bool use_mapped_sync = false);
    void capture_es_worker_graph();
    void capture_decode_graphs();
    void invalidate_graphs() noexcept;

    Inkling2Config                    cfg_;
    WeightPool                        pool_;
    DeviceTensor                      tok_embd_, tok_norm_;
    DeviceTensor                      output_res_query_, output_norm_, output_;
    std::vector<Inkling2LayerWeights> layers_; // [n_phys]

    // Per-logical-slot persistent state ([n_slots], allocated on slot's owning GPU)
    std::vector<int>     slot_device_;
    std::vector<void *>  k_cache_;
    std::vector<void *>  v_cache_;
    std::vector<float *> conv_k_;
    std::vector<float *> conv_v_;
    std::vector<float *> conv_attn_;
    std::vector<float *> conv_ffn_;

    // 1-GPU: runtimes_.size() == 1 (all layers on rt[0], 1 single CUDA Graph)
    // 2-GPU concurrent expert-split (expert_split_mode_): rt[0] = all 24 layers + KV + [0, split_e_) experts,
    //       rt[1] = cold tok_embd + [split_e_, n_expert) experts; 2 spin-synced CUDA Graphs on decode!
    // 2-GPU symmetric (postlude_split_ip_ < 0): rt[0] = prelude + postlude + embd/out, rt[1] = looped core (3 CUDA Graphs)
    // 2-GPU asymmetric (postlude_split_ip_ >= core_end): rt[0] = embd + [0, postlude_split_ip_), rt[1] = [postlude_split_ip_, n_phys) + out
    std::vector<DevRuntime> runtimes_;
    bool                    expert_split_mode_ = false;
    int                     split_e_           = 0;
    std::vector<int>        layer_split_e_;     // [n_phys]: [0, se) on GPU0, [se, n_expert) on GPU1; se == n_expert -> 100% GPU0!
    int                     postlude_split_ip_ = -1;
    cudaGraphExec_t         graph_all_         = nullptr; // 1-GPU or expert-split GPU0 main graph
    cudaGraphExec_t         graph_es_worker_   = nullptr; // expert-split GPU1 worker graph
    cudaGraphExec_t         graph_prelude_     = nullptr; // 2-GPU GPU0 (prelude, or prelude+core+postlude_prefix when asymmetric)
    cudaGraphExec_t         graph_core_        = nullptr; // 2-GPU GPU1 (symmetric mode only)
    cudaGraphExec_t         graph_postlude_    = nullptr; // 2-GPU postlude (GPU0 symmetric, GPU1 asymmetric)
    cudaGraphExec_t         graph_head_        = nullptr; // 2-GPU asymmetric lm_head on GPU0

    // Zero-copy mapped host slots for concurrent dual-GPU decode CUDA Graphs
    void *                  h_split_slots_     = nullptr;
    void *                  d_split_slots_0_   = nullptr;
    void *                  d_split_slots_1_   = nullptr;
    int32_t                 split_step_id_     = 0;

    int         max_batch_       = 256;
    int         lora_max_rank_   = 0;
    bool        has_any_lora_    = false;
    std::string res_moe_path_;
    int         res_moe_layers_   = 0;
    int         res_moe_n_expert_ = 0;
    int         res_moe_k_used_   = 0;
    int         res_moe_ff_       = 0;
    float       res_moe_scale_    = 1.0f;
    bool        use_cuda_graphs_ = true;
    bool        graphs_ready_    = false;
    LayerHook * hook_            = nullptr;
};

} // namespace rookery
