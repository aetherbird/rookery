#include "core/model_registry.h"

#include "cpu/bailingmoe3_cpu.h"
#include "cpu/gemma4_cpu.h"
#include "cpu/glm5_next_cpu.h"
#include "cpu/inkling2_loop_cpu.h"
#include "cpu/maxwell_moe_cpu.h"
#include "cpu/qwen2_cpu.h"
#include "cpu/qwen35_cpu.h"
#include "cpu/qwen4exp_cpu.h"
#include "cpu/raon1_cpu.h"
#include "cpu/rknpu_matmul.h"
#include "cpu/sensenova_loop_cpu.h"

#ifdef ROOKERY_ENABLE_CUDA
#include "models/bailingmoe3.h"
#include "models/gemma4.h"
#include "models/glm5_next.h"
#include "models/inkling2_loop.h"
#include "models/maxwell_moe.h"
#include "models/qwen2.h"
#include "models/qwen35_moe.h"
#include "models/qwen4exp.h"
#include "models/raon1_mini.h"
#include "models/sensenova_loop.h"
#endif

#include <stdexcept>
#include <utility>

namespace rookery {

namespace {

size_t cpu_default_prefill_chunk() {
    return rookery::cpu::RknpuEngine::instance().available() ? 1024 : 256;
}

// ============================================================================
// CPU / NPU IModel Adapters
// ============================================================================

class BailingMoe3CpuAdapter final : public IModel {
public:
    explicit BailingMoe3CpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Bailing3;
        c.is_cpu                = true;
        c.has_mtp               = m_.has_mtp();
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|role_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::BailingMoe3CpuModel::KdaCheckpoint cp;
        m_.save_kda_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_kda_checkpoint(std::any_cast<const cpu::BailingMoe3CpuModel::KdaCheckpoint &>(cp.payload));
    }

private:
    std::string               arch_;
    cpu::BailingMoe3CpuModel  m_;
};

class Gemma4CpuAdapter final : public IModel {
public:
    explicit Gemma4CpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Gemma4;
        c.is_cpu                = true;
        c.has_mtp               = m_.has_mtp();
        c.has_state_checkpoints = false;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<turn|>", "<eos>", "<|tool_response>"}; }
    int swa_safe_rollback_limit() const override { return m_.swa_safe_rollback_limit(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }

private:
    std::string          arch_;
    cpu::Gemma4CpuModel  m_;
};

class Qwen35CpuAdapter final : public IModel {
public:
    explicit Qwen35CpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Qwen3;
        c.is_cpu                = true;
        c.has_mtp               = false;
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::Qwen35CpuModel::GdnCheckpoint cp;
        m_.save_gdn_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_gdn_checkpoint(std::any_cast<const cpu::Qwen35CpuModel::GdnCheckpoint &>(cp.payload));
    }

private:
    std::string          arch_;
    cpu::Qwen35CpuModel  m_;
};

class Raon1CpuAdapter final : public IModel {
public:
    explicit Raon1CpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family              = ChatFamily::Raon1;
        c.is_cpu                   = true;
        c.has_mtp                  = false;
        c.has_state_checkpoints    = true;
        c.max_checkpoints          = 32;
        c.max_ctx                  = m_.config().max_ctx;
        c.n_embd                   = m_.config().n_embd;
        c.hc_mult                  = m_.config().hc_mult;
        c.default_prefill_chunk    = cpu_default_prefill_chunk();
        c.default_reasoning_effort = "high";
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::Raon1CpuModel::RdaCheckpoint cp;
        m_.save_rda_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_rda_checkpoint(std::any_cast<const cpu::Raon1CpuModel::RdaCheckpoint &>(cp.payload));
    }
    void set_reasoning_effort(const std::string & effort) override { m_.set_reasoning_effort(effort); }
    float reasoning_effort_alpha() const override { return m_.reasoning_effort_alpha(); }

private:
    std::string         arch_;
    cpu::Raon1CpuModel  m_;
};

class SenseNovaCpuAdapter final : public IModel {
public:
    explicit SenseNovaCpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Qwen3;
        c.is_cpu                = true;
        c.has_mtp               = false;
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::SenseNovaLoopCpuModel::GdnCheckpoint cp;
        m_.save_gdn_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_gdn_checkpoint(std::any_cast<const cpu::SenseNovaLoopCpuModel::GdnCheckpoint &>(cp.payload));
    }

private:
    std::string                 arch_;
    cpu::SenseNovaLoopCpuModel  m_;
};

class Glm5CpuAdapter final : public IModel {
public:
    explicit Glm5CpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Glm5;
        c.is_cpu                = true;
        c.has_mtp               = false;
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = m_.config().hc_mult;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|user|>", "<|observation|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::Glm5NextCpuModel::KdaCheckpoint cp;
        m_.save_kda_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_kda_checkpoint(std::any_cast<const cpu::Glm5NextCpuModel::KdaCheckpoint &>(cp.payload));
    }

private:
    std::string            arch_;
    cpu::Glm5NextCpuModel  m_;
};

class Inkling2CpuAdapter final : public IModel {
public:
    explicit Inkling2CpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch), lora_path_(opts.lora_path) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
        if (!opts.lora_path.empty()) m_.load_lora(opts.lora_path);
        if (!opts.resmoe_path.empty()) m_.load_resmoe(opts.resmoe_path, opts.resmoe_scale);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family              = ChatFamily::Inkling2;
        c.is_cpu                   = true;
        c.has_mtp                  = false;
        c.has_state_checkpoints    = true;
        c.max_checkpoints          = 64;
        c.max_ctx                  = m_.config().max_ctx;
        c.n_embd                   = m_.config().n_embd;
        c.hc_mult                  = 1;
        c.default_prefill_chunk    = cpu_default_prefill_chunk();
        c.default_reasoning_effort = "medium";
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    int swa_safe_rollback_limit() const override { return m_.swa_safe_rollback_limit(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::Inkling2CpuModel::ConvCheckpoint cp;
        m_.save_conv_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_conv_checkpoint(std::any_cast<const cpu::Inkling2CpuModel::ConvCheckpoint &>(cp.payload));
    }
    ResMoeInfo resmoe_info() const override {
        ResMoeInfo r;
        if (m_.has_resmoe()) {
            r.active   = true;
            r.path     = m_.resmoe_path();
            r.layers   = m_.resmoe_layers();
            r.n_expert = m_.resmoe_n_expert();
            r.k_used   = m_.resmoe_k_used();
            r.ff       = m_.resmoe_ff();
            r.scale    = m_.resmoe_scale();
        }
        return r;
    }
    std::string lora_path() const override { return lora_path_; }

private:
    std::string            arch_;
    std::string            lora_path_;
    cpu::Inkling2CpuModel  m_;
};

class MaxwellCpuAdapter final : public IModel {
public:
    explicit MaxwellCpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Maxwell;
        c.is_cpu                = true;
        c.has_mtp               = false;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = m_.config().hc_mult;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }

private:
    std::string              arch_;
    cpu::MaxwellMoeCpuModel  m_;
};

class Qwen4ExpCpuAdapter final : public IModel {
public:
    explicit Qwen4ExpCpuAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.max_ctx, opts.kv_type, opts.n_threads);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Qwen3;
        c.is_cpu                = true;
        c.has_mtp               = false;
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = m_.config().hc_mult;
        c.default_prefill_chunk = cpu_default_prefill_chunk();
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        cpu::Qwen4ExpCpuModel::StateCheckpoint cp;
        m_.save_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_checkpoint(std::any_cast<const cpu::Qwen4ExpCpuModel::StateCheckpoint &>(cp.payload));
    }

private:
    std::string            arch_;
    cpu::Qwen4ExpCpuModel  m_;
};

#ifdef ROOKERY_ENABLE_CUDA

// ============================================================================
// CUDA IModel Adapters
// ============================================================================

class MaxwellCudaAdapter final : public IModel {
public:
    explicit MaxwellCudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type, opts.use_mtp);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Maxwell;
        c.has_mtp               = m_.has_mtp();
        c.supports_sample_mtp   = false;
        c.has_state_checkpoints = false;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = m_.config().hc_mult;
        c.default_prefill_chunk = 512;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    int32_t mtp_prefill_chunk(const std::vector<int32_t> & nt, const std::vector<int32_t> & p) override {
        return m_.mtp_prefill_chunk(nt, p);
    }
    void decode_mtp_greedy_step(int32_t & ct, int32_t & dt, int32_t & cp,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_greedy_step(ct, dt, cp, out, st);
    }

private:
    std::string      arch_;
    MaxwellMoeModel  m_;
};

class Glm5CudaAdapter final : public IModel {
public:
    explicit Glm5CudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type, opts.use_mtp);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Glm5;
        c.has_mtp               = m_.has_mtp();
        c.supports_sample_mtp   = m_.has_mtp();
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = m_.config().hc_mult;
        c.default_prefill_chunk = 256;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|user|>", "<|observation|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        Glm5NextModel::KdaCheckpoint cp;
        m_.save_kda_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_kda_checkpoint(std::any_cast<const Glm5NextModel::KdaCheckpoint &>(cp.payload));
    }
    int32_t mtp_prefill_chunk(const std::vector<int32_t> & nt, const std::vector<int32_t> & p) override {
        return m_.mtp_prefill_chunk(nt, p);
    }
    void mtp_prefill_chunk_logits(const std::vector<int32_t> & nt, const std::vector<int32_t> & p, std::vector<float> & l) override {
        m_.mtp_prefill_chunk_logits(nt, p, l);
    }
    void decode_mtp_greedy_step(int32_t & ct, int32_t & dt, int32_t & cp,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_greedy_step(ct, dt, cp, out, st);
    }
    void decode_mtp_sample_step(int32_t & ct, int32_t & dt, Sampler::SparseDist & dq,
                                int32_t & cp, Sampler & sampler,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_sample_step(ct, dt, dq, cp, sampler, out, st);
    }
    void rollback_mtp_1tok() override { m_.rollback_kda_states(); }

private:
    std::string    arch_;
    Glm5NextModel  m_;
};

class Inkling2CudaAdapter final : public IModel {
public:
    explicit Inkling2CudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch), lora_path_(opts.lora_path) {
        m_.load(opts.model_path, opts.gpu_ids, opts.max_ctx, opts.kv_type);
        if (!opts.lora_path.empty()) m_.load_lora(opts.lora_path);
        if (!opts.resmoe_path.empty()) m_.load_resmoe(opts.resmoe_path, opts.resmoe_scale);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family              = ChatFamily::Inkling2;
        c.has_mtp                  = false;
        c.has_state_checkpoints    = true;
        c.max_checkpoints          = 64;
        c.max_ctx                  = m_.config().max_ctx;
        c.n_embd                   = m_.config().n_embd;
        c.hc_mult                  = 1;
        c.default_prefill_chunk    = 256;
        c.default_reasoning_effort = "medium";
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    int swa_safe_rollback_limit() const override { return m_.swa_safe_rollback_limit(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        Inkling2LoopModel::ConvCheckpoint cp;
        m_.save_conv_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_conv_checkpoint(std::any_cast<const Inkling2LoopModel::ConvCheckpoint &>(cp.payload));
    }
    ResMoeInfo resmoe_info() const override {
        ResMoeInfo r;
        if (m_.has_resmoe()) {
            r.active   = true;
            r.path     = m_.resmoe_path();
            r.layers   = m_.resmoe_layers();
            r.n_expert = m_.resmoe_n_expert();
            r.k_used   = m_.resmoe_k_used();
            r.ff       = m_.resmoe_ff();
            r.scale    = m_.resmoe_scale();
        }
        return r;
    }
    std::string lora_path() const override { return lora_path_; }

private:
    std::string        arch_;
    std::string        lora_path_;
    Inkling2LoopModel  m_;
};

class Qwen35CudaAdapter final : public IModel {
public:
    explicit Qwen35CudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type, opts.use_mtp);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Qwen3;
        c.has_mtp               = m_.has_mtp();
        c.supports_sample_mtp   = m_.has_mtp();
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = 512;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        Qwen35MoeModel::GdnCheckpoint cp;
        m_.save_gdn_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_gdn_checkpoint(std::any_cast<const Qwen35MoeModel::GdnCheckpoint &>(cp.payload));
    }
    int32_t mtp_prefill_chunk(const std::vector<int32_t> & nt, const std::vector<int32_t> & p) override {
        return m_.mtp_prefill_chunk(nt, p);
    }
    void mtp_prefill_chunk_logits(const std::vector<int32_t> & nt, const std::vector<int32_t> & p, std::vector<float> & l) override {
        m_.mtp_prefill_chunk_logits(nt, p, l);
    }
    void decode_mtp_greedy_step(int32_t & ct, int32_t & dt, int32_t & cp,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_greedy_step(ct, dt, cp, out, st);
    }
    void decode_mtp_sample_step(int32_t & ct, int32_t & dt, Sampler::SparseDist & dq,
                                int32_t & cp, Sampler & sampler,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_sample_step(ct, dt, dq, cp, sampler, out, st);
    }
    void rollback_mtp_1tok() override { m_.rollback_gdn_states(); }

private:
    std::string     arch_;
    Qwen35MoeModel  m_;
};

class SenseNovaCudaAdapter final : public IModel {
public:
    explicit SenseNovaCudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type, opts.use_mtp);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Qwen3;
        c.has_mtp               = m_.has_mtp();
        c.supports_sample_mtp   = m_.has_mtp();
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = 512;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        SenseNovaLoopModel::GdnCheckpoint cp;
        m_.save_gdn_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_gdn_checkpoint(std::any_cast<const SenseNovaLoopModel::GdnCheckpoint &>(cp.payload));
    }
    int32_t mtp_prefill_chunk(const std::vector<int32_t> & nt, const std::vector<int32_t> & p) override {
        return m_.mtp_prefill_chunk(nt, p);
    }
    void mtp_prefill_chunk_logits(const std::vector<int32_t> & nt, const std::vector<int32_t> & p, std::vector<float> & l) override {
        m_.mtp_prefill_chunk_logits(nt, p, l);
    }
    void decode_mtp_greedy_step(int32_t & ct, int32_t & dt, int32_t & cp,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_greedy_step(ct, dt, cp, out, st);
    }
    void decode_mtp_sample_step(int32_t & ct, int32_t & dt, Sampler::SparseDist & dq,
                                int32_t & cp, Sampler & sampler,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_sample_step(ct, dt, dq, cp, sampler, out, st);
    }
    void rollback_mtp_1tok() override { m_.rollback_gdn_states(); }

private:
    std::string         arch_;
    SenseNovaLoopModel  m_;
};

class Qwen4ExpCudaAdapter final : public IModel {
public:
    explicit Qwen4ExpCudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Qwen3;
        c.has_mtp               = false;
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = m_.config().hc_mult;
        c.default_prefill_chunk = 512;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        Qwen4ExpModel::StateCheckpoint cp;
        m_.save_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_checkpoint(std::any_cast<const Qwen4ExpModel::StateCheckpoint &>(cp.payload));
    }

private:
    std::string    arch_;
    Qwen4ExpModel  m_;
};

class BailingMoe3CudaAdapter final : public IModel {
public:
    explicit BailingMoe3CudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type, opts.use_mtp);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Bailing3;
        c.has_mtp               = m_.has_mtp();
        c.supports_sample_mtp   = m_.has_mtp();
        c.has_state_checkpoints = true;
        c.max_checkpoints       = 32;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = (m_.config().n_expert >= 256) ? 1024 : 512;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|role_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool /*compute_logits*/) override {
        m_.forward(t, p, l);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        BailingMoe3Model::KdaCheckpoint cp;
        m_.save_kda_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_kda_checkpoint(std::any_cast<const BailingMoe3Model::KdaCheckpoint &>(cp.payload));
    }
    int32_t mtp_prefill_chunk(const std::vector<int32_t> & nt, const std::vector<int32_t> & p) override {
        return m_.mtp_prefill_chunk(nt, p);
    }
    void mtp_prefill_chunk_logits(const std::vector<int32_t> & nt, const std::vector<int32_t> & p, std::vector<float> & l) override {
        m_.mtp_prefill_chunk_logits(nt, p, l);
    }
    void decode_mtp_greedy_step(int32_t & ct, int32_t & dt, int32_t & cp,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_greedy_step(ct, dt, cp, out, st);
    }
    void decode_mtp_sample_step(int32_t & ct, int32_t & dt, Sampler::SparseDist & dq,
                                int32_t & cp, Sampler & sampler,
                                std::vector<int32_t> & out, MtpStats & st) override {
        m_.decode_mtp_sample_step(ct, dt, dq, cp, sampler, out, st);
    }
    void rollback_mtp_1tok() override { m_.rollback_kda_states(); }

private:
    std::string       arch_;
    BailingMoe3Model  m_;
};

class Gemma4CudaAdapter final : public IModel {
public:
    explicit Gemma4CudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type, opts.rope_scale);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family           = ChatFamily::Gemma4;
        c.has_mtp               = false;
        c.has_state_checkpoints = false;
        c.max_ctx               = m_.config().max_ctx;
        c.n_embd                = m_.config().n_embd;
        c.hc_mult               = 1;
        c.default_prefill_chunk = 512;
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<turn|>", "<eos>", "<|tool_response>"}; }
    int swa_safe_rollback_limit() const override { return m_.swa_safe_rollback_limit(); }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }

private:
    std::string  arch_;
    Gemma4Model  m_;
};

class Raon1CudaAdapter final : public IModel {
public:
    explicit Raon1CudaAdapter(const ModelLoadOpts & opts) : arch_(opts.arch) {
        m_.load(opts.model_path, opts.gpu_ids, opts.tensor_split, opts.max_ctx, opts.kv_type);
    }
    const std::string & arch() const override { return arch_; }
    ModelCapabilities caps() const override {
        ModelCapabilities c;
        c.chat_family              = ChatFamily::Raon1;
        c.has_mtp                  = false;
        c.has_state_checkpoints    = true;
        c.max_checkpoints          = 32;
        c.max_ctx                  = m_.config().max_ctx;
        c.n_embd                   = m_.config().n_embd;
        c.hc_mult                  = m_.config().hc_mult;
        c.default_prefill_chunk    = 512;
        c.default_reasoning_effort = "high";
        return c;
    }
    std::vector<int> layer_devices() const override { return m_.layer_devices(); }
    std::vector<std::string> extra_stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    void set_layer_hook(LayerHook * h) override { m_.set_layer_hook(h); }
    void warmup_decode_graphs() override { m_.warmup_decode_graphs(); }
    void reset_state() override { m_.reset_state(); }
    void forward(const std::vector<int32_t> & t, const std::vector<int32_t> & p,
                 std::vector<float> & l, bool compute_logits) override {
        m_.forward(t, p, l, compute_logits);
    }
    int32_t forward_decode_greedy(int32_t t, int32_t p) override { return m_.forward_decode_greedy(t, p); }
    void forward_decode_logits(int32_t t, int32_t p, std::vector<float> & l) override { m_.forward_decode_logits(t, p, l); }
    void save_checkpoint(StateCheckpoint & out, int pos) const override {
        Raon1MiniModel::RdaCheckpoint cp;
        m_.save_rda_checkpoint(cp, pos);
        out.pos     = pos;
        out.payload = std::move(cp);
    }
    void restore_checkpoint(const StateCheckpoint & cp) override {
        m_.restore_rda_checkpoint(std::any_cast<const Raon1MiniModel::RdaCheckpoint &>(cp.payload));
    }
    void set_reasoning_effort(const std::string & effort) override { m_.set_reasoning_effort(effort); }
    float reasoning_effort_alpha() const override { return m_.reasoning_effort_alpha(); }

private:
    std::string     arch_;
    Raon1MiniModel  m_;
};

#endif // ROOKERY_ENABLE_CUDA

} // namespace

std::vector<std::string> supported_architectures(bool cpu_only) {
    (void) cpu_only;
    return {
        "bailingmoe3",
        "gemma4",
        "glm5-next",
        "inkling2_loop",
        "maxwell-moe",
        "qwen2",
        "qwen35",
        "qwen35moe",
        "qwen4exp",
        "raon1_mini",
        "raon1nano",
        "sensenova_loop",
    };
}

std::unique_ptr<IModel> create_model(const ModelLoadOpts & opts) {
    const std::string & a = opts.arch;
    const bool use_cpu = opts.force_cpu || opts.gpu_ids.empty();

#ifdef ROOKERY_ENABLE_CUDA
    if (a == "glm5-next" || a == "glm5next") {
        if (use_cpu) return std::make_unique<Glm5CpuAdapter>(opts);
        return std::make_unique<Glm5CudaAdapter>(opts);
    }
    if (a == "inkling2_loop" || a == "inkling2") {
        if (use_cpu) return std::make_unique<Inkling2CpuAdapter>(opts);
        return std::make_unique<Inkling2CudaAdapter>(opts);
    }
    if (a == "qwen35moe" || a == "qwen35") {
        if (use_cpu) return std::make_unique<Qwen35CpuAdapter>(opts);
        return std::make_unique<Qwen35CudaAdapter>(opts);
    }
    if (a == "sensenova_loop") {
        if (use_cpu) return std::make_unique<SenseNovaCpuAdapter>(opts);
        return std::make_unique<SenseNovaCudaAdapter>(opts);
    }
    if (a == "qwen4exp") {
        if (use_cpu) return std::make_unique<Qwen4ExpCpuAdapter>(opts);
        return std::make_unique<Qwen4ExpCudaAdapter>(opts);
    }
    if (a == "bailingmoe3") {
        if (use_cpu) return std::make_unique<BailingMoe3CpuAdapter>(opts);
        return std::make_unique<BailingMoe3CudaAdapter>(opts);
    }
    if (a == "gemma4") {
        if (use_cpu) return std::make_unique<Gemma4CpuAdapter>(opts);
        return std::make_unique<Gemma4CudaAdapter>(opts);
    }
    if (a == "qwen2") {
        if (use_cpu) return cpu::create_qwen2_cpu_model(opts);
        return create_qwen2_cuda_model(opts);
    }
    if (a == "raon1" || a == "raon1_mini" || a == "raon1nano" || a == "raon1_nano") {
        if (use_cpu) return std::make_unique<Raon1CpuAdapter>(opts);
        return std::make_unique<Raon1CudaAdapter>(opts);
    }
    if (a == "maxwell-moe") {
        if (use_cpu) return std::make_unique<MaxwellCpuAdapter>(opts);
        return std::make_unique<MaxwellCudaAdapter>(opts);
    }
    throw std::runtime_error("Unsupported model architecture: " + a);
#else
    (void) use_cpu;
    if (a == "bailingmoe3")                         return std::make_unique<BailingMoe3CpuAdapter>(opts);
    if (a == "gemma4")                              return std::make_unique<Gemma4CpuAdapter>(opts);
    if (a == "glm5-next" || a == "glm5next")        return std::make_unique<Glm5CpuAdapter>(opts);
    if (a == "inkling2_loop" || a == "inkling2")    return std::make_unique<Inkling2CpuAdapter>(opts);
    if (a == "maxwell-moe")                         return std::make_unique<MaxwellCpuAdapter>(opts);
    if (a == "qwen2")                               return cpu::create_qwen2_cpu_model(opts);
    if (a == "qwen35" || a == "qwen35moe")          return std::make_unique<Qwen35CpuAdapter>(opts);
    if (a == "qwen4exp")                            return std::make_unique<Qwen4ExpCpuAdapter>(opts);
    if (a == "raon1" || a == "raon1_mini" || a == "raon1nano" || a == "raon1_nano") {
        return std::make_unique<Raon1CpuAdapter>(opts);
    }
    if (a == "sensenova_loop")                      return std::make_unique<SenseNovaCpuAdapter>(opts);
    throw std::runtime_error("Unsupported model architecture: " + a);
#endif
}

} // namespace rookery
