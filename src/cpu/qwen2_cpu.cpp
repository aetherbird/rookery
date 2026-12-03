#include "cpu/qwen2_cpu.h"
#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"
#include "cpu/rknpu_matmul.h"
#include "engram/engram_sidecar.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace rookery::cpu {

namespace {

inline bool dt_needs_q8(DType dt) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return dt == DType::Q8_0 || dt == DType::Q5_0 || dt == DType::Q4_0;
#else
    return dt == DType::Q8_0;
#endif
}

inline bool dt_needs_q8k(DType dt) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return dt == DType::Q6_K || dt == DType::Q4_K || dt == DType::Q5_K;
#else
    return dt == DType::Q6_K;
#endif
}

class CpuStandardGqaOps {
public:
    static constexpr bool kIsCpu = true;

    CpuStandardGqaOps() = default;
    ~CpuStandardGqaOps() = default;
    CpuStandardGqaOps(const CpuStandardGqaOps &) = delete;
    CpuStandardGqaOps & operator=(const CpuStandardGqaOps &) = delete;

    void load(const ModelLoadOpts & opts, StandardGqaConfig & cfg) {
        const auto t0 = std::chrono::steady_clock::now();
        pool_.init(opts.n_threads);
        print_cpu_caps(pool_.num_threads());

        sg_ = ShardedGguf::open(opts.model_path);
        cfg = parse_standard_gqa_config(sg_, opts.max_ctx, opts.kv_type);
        cfg_ = &cfg;

        tok_embd_    = bind_tensor("token_embd.weight");
        output_norm_ = bind_tensor("output_norm.weight");
        output_      = bind_tensor("output.weight", false);
        if (!output_.valid()) output_ = tok_embd_;
        cfg.n_vocab = static_cast<int>(output_.ne[1]);

        layers_.clear();
        layers_.resize(static_cast<size_t>(cfg.n_layers));
        k_cache_q8_.resize(static_cast<size_t>(cfg.n_layers));
        v_cache_q8_.resize(static_cast<size_t>(cfg.n_layers));
        k_cache_q4_.resize(static_cast<size_t>(cfg.n_layers));
        v_cache_q4_.resize(static_cast<size_t>(cfg.n_layers));
        k_cache_f16_.resize(static_cast<size_t>(cfg.n_layers));
        v_cache_f16_.resize(static_cast<size_t>(cfg.n_layers));

        size_t kv_bytes_total = 0;
        const size_t kv_slots = static_cast<size_t>(cfg.n_head_kv) * static_cast<size_t>(cfg.max_ctx);

        for (int il = 0; il < cfg.n_layers; ++il) {
            auto & L = layers_[il];
            const std::string p = "blk." + std::to_string(il) + ".";

            L.attn_norm = bind_tensor(p + "attn_norm.weight");
            L.ffn_norm  = bind_tensor(p + "ffn_norm.weight");
            L.wq        = bind_tensor(p + "attn_q.weight");
            L.wk        = bind_tensor(p + "attn_k.weight");
            L.wv        = bind_tensor(p + "attn_v.weight");
            L.wo        = bind_tensor(p + "attn_output.weight");
            L.bq        = bind_tensor(p + "attn_q.bias", false);
            L.bk        = bind_tensor(p + "attn_k.bias", false);
            L.bv        = bind_tensor(p + "attn_v.bias", false);
            L.ffn_gate  = bind_tensor(p + "ffn_gate.weight");
            L.ffn_up    = bind_tensor(p + "ffn_up.weight");
            L.ffn_down  = bind_tensor(p + "ffn_down.weight");

            if (cfg.kv_type == KvCacheType::Q4_0) {
                k_cache_q4_[il].resize(kv_slots);
                v_cache_q4_[il].resize(kv_slots);
                kv_bytes_total += 2 * kv_slots * sizeof(CpuGqaKv128Q4Pos);
            } else if (cfg.kv_type == KvCacheType::Q8_0) {
                k_cache_q8_[il].resize(kv_slots);
                v_cache_q8_[il].resize(kv_slots);
                kv_bytes_total += 2 * kv_slots * sizeof(CpuGqaKv128Q8Pos);
            } else {
                k_cache_f16_[il].resize(kv_slots * static_cast<size_t>(cfg.head_dim));
                v_cache_f16_[il].resize(kv_slots * static_cast<size_t>(cfg.head_dim));
                kv_bytes_total += 2 * kv_slots * static_cast<size_t>(cfg.head_dim) * sizeof(uint16_t);
            }
        }

        logits_buf_.resize(static_cast<size_t>(cfg.n_vocab));
        ensure_batch_buffers(128);

        const auto t1 = std::chrono::steady_clock::now();
        std::printf("[Qwen2-CPU] Loaded %s (%d layers, n_embd=%d, n_ff=%d, heads=%d/%d, d=%d, vocab=%d, ctx=%d, kv=%s %.1f MiB, mmap=%.2f GiB, threads=%d) in %.2f s\n",
                    cfg.model_name.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                    cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_vocab,
                    cfg.max_ctx, kv_cache_type_name(cfg.kv_type),
                    static_cast<double>(kv_bytes_total) / (1024.0 * 1024.0),
                    static_cast<double>(sg_.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    pool_.num_threads(),
                    std::chrono::duration<double>(t1 - t0).count());
    }

    int num_threads() const { return pool_.num_threads(); }

    size_t default_prefill_chunk() const {
        return RknpuEngine::instance().available() ? 1024 : 256;
    }

    std::vector<int> layer_devices() const {
        return std::vector<int>(layers_.size(), -1);
    }

    void on_hook_changed(bool) {}
    void reset_state() {}

    template <typename RunBodyT1Fn>
    void warmup_decode_graphs(RunBodyT1Fn &&) {}

    void embed(int T) {
        embedding_lookup(tok_embd_, cur_tokens_, cur_.data(), cfg_->n_embd, T);
    }

    void begin_layer(int /*il*/, int /*T*/) {}

    void attn_rmsnorm(int il, int T) {
        rmsnorm(cur_.data(), static_cast<const float *>(layers_[il].attn_norm.ptr),
                x_norm_.data(), cfg_->n_embd, T, cfg_->rms_eps);
    }

    void qkv_proj(int il, int T) {
        const auto & L = layers_[il];
        const int q_dim  = cfg_->n_head * cfg_->head_dim;
        const int kv_dim = cfg_->n_head_kv * cfg_->head_dim;
        const bool use_direct = use_direct_quant(T);
        const bool need_q8  = use_direct && (dt_needs_q8(L.wq.dtype)  || dt_needs_q8(L.wk.dtype)  || dt_needs_q8(L.wv.dtype));
        const bool need_q8k = use_direct && (dt_needs_q8k(L.wq.dtype) || dt_needs_q8k(L.wk.dtype) || dt_needs_q8k(L.wv.dtype));
        if (need_q8)  quantize_rows_q8_0(pool_, x_norm_.data(), x_q8_.data(),  T, cfg_->n_embd);
        if (need_q8k) quantize_rows_q8_k(pool_, x_norm_.data(), x_q8k_.data(), T, cfg_->n_embd);

        const LinearSpec specs[3] = {
            {&L.wq, q_buf_.data()},
            {&L.wk, k_buf_.data()},
            {&L.wv, v_buf_.data()},
        };
        linear_multi(pool_, specs, 3, x_norm_.data(),
                     need_q8 ? x_q8_.data() : nullptr,
                     need_q8k ? x_q8k_.data() : nullptr, T);
        if (L.bq.valid()) add_bias_rows(q_buf_.data(), static_cast<const float *>(L.bq.ptr), T, q_dim);
        if (L.bk.valid()) add_bias_rows(k_buf_.data(), static_cast<const float *>(L.bk.ptr), T, kv_dim);
        if (L.bv.valid()) add_bias_rows(v_buf_.data(), static_cast<const float *>(L.bv.ptr), T, kv_dim);
    }

    void rope_kv_write_and_attn(int il, const int32_t * pos_host, int T, float attn_scale) {
        const int32_t * pos = pos_host ? pos_host : &t1_pos_;
        neox_rope_qk(q_buf_.data(), k_buf_.data(), pos,
                     T, cfg_->n_head, cfg_->n_head_kv, cfg_->head_dim, cfg_->rope_freq_base);
        void * k_ptr = (cfg_->kv_type == KvCacheType::Q4_0) ? static_cast<void *>(k_cache_q4_[il].data())
                     : (cfg_->kv_type == KvCacheType::Q8_0) ? static_cast<void *>(k_cache_q8_[il].data())
                                                            : static_cast<void *>(k_cache_f16_[il].data());
        void * v_ptr = (cfg_->kv_type == KvCacheType::Q4_0) ? static_cast<void *>(v_cache_q4_[il].data())
                     : (cfg_->kv_type == KvCacheType::Q8_0) ? static_cast<void *>(v_cache_q8_[il].data())
                                                            : static_cast<void *>(v_cache_f16_[il].data());
        gqa_kv_write_d128(k_buf_.data(), v_buf_.data(), pos,
                          k_ptr, v_ptr, cfg_->kv_type, T, cfg_->n_head_kv, cfg_->max_ctx);
        gqa_attn_d128(pool_, q_buf_.data(), k_ptr, v_ptr, cfg_->kv_type,
                      pos, attn_out_.data(),
                      T, cfg_->n_head, cfg_->n_head_kv, cfg_->max_ctx, attn_scale);
    }

    void o_proj(int il, int T) {
        linear(pool_, layers_[il].wo, attn_out_.data(), nullptr, nullptr, sub_out_.data(), T);
    }

    void add_rmsnorm_ffn(int il, int T) {
        add_rmsnorm(cur_.data(), sub_out_.data(), static_cast<const float *>(layers_[il].ffn_norm.ptr),
                    x_norm_.data(), cfg_->n_embd, T, cfg_->rms_eps);
    }

    void swiglu_ffn(int il, int T) {
        const auto & L = layers_[il];
        const bool use_direct = use_direct_quant(T);
        const bool need_q8  = use_direct && (dt_needs_q8(L.ffn_gate.dtype)  || dt_needs_q8(L.ffn_up.dtype));
        const bool need_q8k = use_direct && (dt_needs_q8k(L.ffn_gate.dtype) || dt_needs_q8k(L.ffn_up.dtype));
        if (need_q8)  quantize_rows_q8_0(pool_, x_norm_.data(), x_q8_.data(),  T, cfg_->n_embd);
        if (need_q8k) quantize_rows_q8_k(pool_, x_norm_.data(), x_q8k_.data(), T, cfg_->n_embd);

        if (T == 1 && (cfg_->n_ff % 256) == 0) {
            dense_ffn_swiglu_t1(pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                x_norm_.data(),
                                need_q8 ? x_q8_.data() : nullptr,
                                need_q8k ? x_q8k_.data() : nullptr,
                                sub_out_.data());
        } else if (!RknpuEngine::instance().gated_ffn(&pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                                      x_norm_.data(), sub_out_.data(), T, /*is_geglu=*/false)) {
            const LinearSpec specs[2] = {{&L.ffn_gate, ffn_g_.data()}, {&L.ffn_up, ffn_u_.data()}};
            linear_multi(pool_, specs, 2, x_norm_.data(),
                         need_q8 ? x_q8_.data() : nullptr,
                         need_q8k ? x_q8k_.data() : nullptr, T);
            silu_mul_mt(pool_, ffn_g_.data(), ffn_u_.data(), ffn_g_.data(), static_cast<size_t>(T) * cfg_->n_ff);
            linear(pool_, L.ffn_down, ffn_g_.data(), nullptr, nullptr, sub_out_.data(), T);
        }
    }

    bool can_fuse_next_attn_norm(int /*il*/, int /*next_il*/) const { return true; }

    void add_rmsnorm_next_attn(int /*il*/, int next_il, int T) {
        add_rmsnorm(cur_.data(), sub_out_.data(), static_cast<const float *>(layers_[next_il].attn_norm.ptr),
                    x_norm_.data(), cfg_->n_embd, T, cfg_->rms_eps);
    }

    void add_residual(int /*il*/, int T) {
        add_inplace(cur_.data(), sub_out_.data(), static_cast<size_t>(T) * cfg_->n_embd);
    }

    void invoke_layer_hook(int il, int T, LayerHook * hook) {
        hook->on_post_layer(il, -1, cur_.data(), T, cfg_->n_embd, 1, nullptr);
    }

    void end_layer(int /*il*/, int /*T*/) {}

    template <typename RunLayersFn>
    void run_prefill(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, RunLayersFn && run_layers) {
        ensure_batch_buffers(T);
        cur_tokens_ = tokens;
        run_layers(T, positions);
        if (out_logits) {
            const float * last_h = cur_.data() + static_cast<size_t>(T - 1) * cfg_->n_embd;
            rmsnorm(last_h, static_cast<const float *>(output_norm_.ptr), x_norm_.data(), cfg_->n_embd, 1, cfg_->rms_eps);
            linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
        }
    }

    template <typename RunBodyT1Fn>
    int32_t run_decode_greedy(int32_t token, int32_t pos, RunBodyT1Fn && run_body_t1) {
        run_decode_logits(token, pos, logits_buf_.data(), std::forward<RunBodyT1Fn>(run_body_t1));
        return argmax_f32(logits_buf_.data(), cfg_->n_vocab);
    }

    template <typename RunBodyT1Fn>
    void run_decode_logits(int32_t token, int32_t pos, float * out_logits, RunBodyT1Fn && run_body_t1) {
        ensure_batch_buffers(1);
        t1_tok_     = token;
        t1_pos_     = pos;
        cur_tokens_ = &t1_tok_;
        run_body_t1();
        rmsnorm(cur_.data(), static_cast<const float *>(output_norm_.ptr), x_norm_.data(), cfg_->n_embd, 1, cfg_->rms_eps);
        linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
    }

private:
    struct LayerWeights {
        CpuTensor attn_norm, ffn_norm;
        CpuTensor wq, wk, wv, wo;
        CpuTensor bq, bk, bv;
        CpuTensor ffn_gate, ffn_up, ffn_down;
    };

    static bool use_direct_quant(int T) {
#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512VNNI__)
        return T < 12;
#else
        (void) T;
        return true;
#endif
    }

    CpuTensor bind_tensor(const std::string & name, bool required = true) const {
        auto loc = sg_.find_tensor(name);
        if (!loc.info) {
            if (required) throw std::runtime_error("CpuStandardGqaOps: missing tensor " + name);
            return CpuTensor{};
        }
        CpuTensor t;
        t.ptr   = loc.data();
        t.dtype = loc.info->dtype;
        for (int i = 0; i < 4; ++i) t.ne[i] = loc.info->ne[i];
        t.nbytes = tensor_nbytes(t.dtype, t.ne[0], t.ne[1], t.ne[2], t.ne[3]);
        return t;
    }

    void ensure_batch_buffers(int T) {
        if (T <= max_alloc_T_) return;
        max_alloc_T_ = T;
        const int q_dim  = cfg_->n_head * cfg_->head_dim;
        const int kv_dim = cfg_->n_head_kv * cfg_->head_dim;
        const int max_k  = std::max({cfg_->n_embd, q_dim, cfg_->n_ff});

        cur_.resize(static_cast<size_t>(T) * cfg_->n_embd);
        x_norm_.resize(static_cast<size_t>(T) * cfg_->n_embd);
        sub_out_.resize(static_cast<size_t>(T) * cfg_->n_embd);
        x_q8_.resize(static_cast<size_t>(T) * (max_k >> 5));
        x_q8k_.resize(static_cast<size_t>(T) * (max_k >> 8));
        q_buf_.resize(static_cast<size_t>(T) * q_dim);
        k_buf_.resize(static_cast<size_t>(T) * kv_dim);
        v_buf_.resize(static_cast<size_t>(T) * kv_dim);
        attn_out_.resize(static_cast<size_t>(T) * q_dim);
        ffn_g_.resize(static_cast<size_t>(T) * cfg_->n_ff);
        ffn_u_.resize(static_cast<size_t>(T) * cfg_->n_ff);
    }

    const StandardGqaConfig * cfg_ = nullptr;
    ShardedGguf               sg_;
    ThreadPool                pool_;
    CpuTensor                 tok_embd_, output_norm_, output_;
    std::vector<LayerWeights> layers_;

    std::vector<std::vector<CpuGqaKv128Q8Pos>> k_cache_q8_, v_cache_q8_;
    std::vector<std::vector<CpuGqaKv128Q4Pos>> k_cache_q4_, v_cache_q4_;
    std::vector<std::vector<uint16_t>>         k_cache_f16_, v_cache_f16_;

    int                      max_alloc_T_ = 0;
    const int32_t *          cur_tokens_  = nullptr;
    int32_t                  t1_tok_      = 0;
    int32_t                  t1_pos_      = 0;
    std::vector<float>       cur_, x_norm_, sub_out_;
    std::vector<CpuActQ8_0>  x_q8_;
    std::vector<CpuActQ8_K>  x_q8k_;
    std::vector<float>       q_buf_, k_buf_, v_buf_, attn_out_;
    std::vector<float>       ffn_g_, ffn_u_;
    std::vector<float>       logits_buf_;
};

} // namespace

std::unique_ptr<rookery::IModel> create_qwen2_cpu_model(const rookery::ModelLoadOpts & opts) {
    auto m = std::make_unique<rookery::StandardGqaRunner<CpuStandardGqaOps>>();
    m->load(opts);
    return m;
}

Qwen2CpuModel::Qwen2CpuModel() = default;
Qwen2CpuModel::~Qwen2CpuModel() = default;

void Qwen2CpuModel::load(const std::string & gguf_path,
                         int max_ctx,
                         KvCacheType kv_type,
                         int n_threads) {
    rookery::ModelLoadOpts opts;
    opts.model_path = gguf_path;
    opts.arch       = "qwen2";
    opts.max_ctx    = max_ctx;
    opts.kv_type    = kv_type;
    opts.n_threads  = n_threads;
    opts.force_cpu  = true;
    auto runner = std::make_unique<rookery::StandardGqaRunner<CpuStandardGqaOps>>();
    runner->load(opts);
    cfg_         = runner->config();
    num_threads_ = (n_threads > 0) ? n_threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    impl_        = std::move(runner);
}

} // namespace rookery::cpu
