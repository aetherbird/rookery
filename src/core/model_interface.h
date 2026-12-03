#pragma once

#include "core/types.h"
#include "sampler/sampler.h"

#ifdef ROOKERY_ENABLE_CUDA
#include <cuda_runtime.h>
#else
using cudaStream_t = void *;
using cudaEvent_t  = void *;
#endif

#include <any>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rookery {

// Decoupled residual-stream injection hook implemented by EngramSidecar / CompositeLayerHook.
struct LayerHook {
    virtual ~LayerHook() = default;
    virtual bool hooks_layer(int /*layer_idx*/) const { return true; }
    virtual void on_post_layer(int layer_idx,
                               int device,
                               float * d_inpL,
                               int n_tokens,
                               int n_embd,
                               int hc,
                               cudaStream_t stream) = 0;
};

struct MtpStats {
    int steps    = 0;
    int accepted = 0;
    int emitted  = 0;
};

enum class ChatFamily {
    Maxwell,
    Glm5,
    Inkling2,
    Bailing3,
    Gemma4,
    Qwen2,
    Qwen3,
    Raon1,
};

struct ModelLoadOpts {
    std::string        model_path;
    std::string        arch;
    std::vector<int>   gpu_ids;
    std::vector<float> tensor_split;
    int                max_ctx      = 32768;
    KvCacheType        kv_type      = KvCacheType::Q8_0;
    float              rope_scale   = 1.0f;
    bool               use_mtp      = true;
    int                n_threads    = 0;
    bool               force_cpu    = false;
    std::string        lora_path;
    std::string        resmoe_path;
    float              resmoe_scale = 1.0f;
};

struct ModelCapabilities {
    ChatFamily  chat_family              = ChatFamily::Maxwell;
    bool        is_cpu                   = false;
    bool        has_mtp                  = false;
    bool        supports_sample_mtp      = false;
    bool        has_state_checkpoints    = false;
    size_t      max_checkpoints          = 32;
    int         max_ctx                  = 0;
    int         n_embd                   = 0;
    int         hc_mult                  = 1;
    size_t      default_prefill_chunk    = 512;
    bool        enable_thinking_default  = true;
    std::string default_reasoning_effort = "max";
};

struct ResMoeInfo {
    bool        active   = false;
    std::string path;
    int         layers   = 0;
    int         n_expert = 0;
    int         k_used   = 0;
    int         ff       = 0;
    float       scale    = 0.0f;
};

// Type-erased recurrent/conv/PLE prefix-cache checkpoint.
struct StateCheckpoint {
    int      pos = 0;
    std::any payload;
};

// Unified runtime interface over all CUDA and CPU/NPU model implementations.
class IModel {
public:
    virtual ~IModel() = default;

    virtual const std::string & arch() const = 0;
    virtual ModelCapabilities   caps() const = 0;
    virtual std::vector<int>    layer_devices() const = 0;
    virtual std::vector<std::string> extra_stop_tokens() const { return {}; }
    virtual int swa_safe_rollback_limit() const { return -1; }

    virtual void set_layer_hook(LayerHook * hook) = 0;
    virtual void warmup_decode_graphs() {}
    virtual void reset_state() {}

    virtual void forward(const std::vector<int32_t> & tokens,
                         const std::vector<int32_t> & positions,
                         std::vector<float> & out_logits,
                         bool compute_logits = true) = 0;
    virtual int32_t forward_decode_greedy(int32_t token, int32_t pos) = 0;
    virtual void    forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) = 0;

    virtual void save_checkpoint(StateCheckpoint & out, int pos) const {
        (void) out;
        (void) pos;
    }
    virtual void restore_checkpoint(const StateCheckpoint & cp) {
        (void) cp;
    }

    // Optional NextN MTP speculative decoding methods (used when caps().has_mtp == true).
    virtual int32_t mtp_prefill_chunk(const std::vector<int32_t> & next_tokens,
                                      const std::vector<int32_t> & positions) {
        (void) next_tokens;
        (void) positions;
        return 0;
    }
    virtual void mtp_prefill_chunk_logits(const std::vector<int32_t> & next_tokens,
                                          const std::vector<int32_t> & positions,
                                          std::vector<float> & out_logits) {
        (void) next_tokens;
        (void) positions;
        (void) out_logits;
    }
    virtual void decode_mtp_greedy_step(int32_t & cur_tok,
                                        int32_t & draft_tok,
                                        int32_t & cur_pos,
                                        std::vector<int32_t> & out_tokens,
                                        MtpStats & stats) {
        (void) cur_tok;
        (void) draft_tok;
        (void) cur_pos;
        (void) out_tokens;
        (void) stats;
    }
    virtual void decode_mtp_sample_step(int32_t & cur_tok,
                                        int32_t & draft_tok,
                                        Sampler::SparseDist & draft_q,
                                        int32_t & cur_pos,
                                        Sampler & sampler,
                                        std::vector<int32_t> & out_tokens,
                                        MtpStats & stats) {
        (void) cur_tok;
        (void) draft_tok;
        (void) draft_q;
        (void) cur_pos;
        (void) sampler;
        (void) out_tokens;
        (void) stats;
    }
    virtual void rollback_mtp_1tok() {}

    // Optional per-request / sidecar metadata hooks.
    virtual void        set_reasoning_effort(const std::string & effort) { (void) effort; }
    virtual float       reasoning_effort_alpha() const { return -1.0f; }
    virtual ResMoeInfo  resmoe_info() const { return {}; }
    virtual std::string lora_path() const { return {}; }
};

} // namespace rookery
