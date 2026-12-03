#include "models/qwen2.h"
#include "models/standard_gqa_runner.h"
#include "core/device.h"
#include "gguf/loader.h"
#include "kernels/kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace rookery {

namespace {

inline void cuda_ok(cudaError_t err, const char * msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
T * dev_alloc(int dev, size_t count) {
    cuda_ok(cudaSetDevice(dev), "qwen2 dev_alloc setDevice");
    T * p = nullptr;
    cuda_ok(cudaMalloc(&p, count * sizeof(T)), "qwen2 dev_alloc cudaMalloc");
    return p;
}

class CudaStandardGqaOps {
public:
    static constexpr bool kIsCpu = false;

    CudaStandardGqaOps() = default;
    ~CudaStandardGqaOps() {
        invalidate_graphs();
        for (size_t il = 0; il < k_cache_.size(); ++il) {
            if (il < layers_.size()) cudaSetDevice(layers_[il].device);
            if (k_cache_[il]) cudaFree(k_cache_[il]);
            if (v_cache_[il]) cudaFree(v_cache_[il]);
        }
        for (auto & rt : runtimes_) {
            cudaSetDevice(rt.device);
            if (rt.cublas)     cublasDestroy(rt.cublas);
            if (rt.stream)     cudaStreamDestroy(rt.stream);
            if (rt.done_event) cudaEventDestroy(rt.done_event);
            if (rt.d_cur)      cudaFree(rt.d_cur);
            if (rt.d_x_norm)   cudaFree(rt.d_x_norm);
            if (rt.d_sub_out)  cudaFree(rt.d_sub_out);
            if (rt.d_q)        cudaFree(rt.d_q);
            if (rt.d_k)        cudaFree(rt.d_k);
            if (rt.d_v)        cudaFree(rt.d_v);
            if (rt.d_attn_out) cudaFree(rt.d_attn_out);
            if (rt.d_ffn_g)    cudaFree(rt.d_ffn_g);
            if (rt.d_ffn_u)    cudaFree(rt.d_ffn_u);
            if (rt.d_tokens)   cudaFree(rt.d_tokens);
            if (rt.d_pos)      cudaFree(rt.d_pos);
            if (rt.d_logits)   cudaFree(rt.d_logits);
            if (rt.d_argmax)   cudaFree(rt.d_argmax);
            if (rt.d_scratch)  cudaFree(rt.d_scratch);
        }
    }

    CudaStandardGqaOps(const CudaStandardGqaOps &) = delete;
    CudaStandardGqaOps & operator=(const CudaStandardGqaOps &) = delete;

    void load(const ModelLoadOpts & opts, StandardGqaConfig & cfg) {
        if (opts.gpu_ids.empty()) {
            throw std::runtime_error("CudaStandardGqaOps::load: gpu_ids is empty");
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto sg = ShardedGguf::open(opts.model_path);
        cfg = parse_standard_gqa_config(sg, opts.max_ctx, opts.kv_type);
        cfg_ = &cfg;

        std::vector<float> sw = opts.tensor_split;
        if (sw.size() != opts.gpu_ids.size()) {
            sw.assign(opts.gpu_ids.size(), 1.0f);
        }
        const float sw_sum = std::accumulate(sw.begin(), sw.end(), 0.0f);

        runtimes_.resize(opts.gpu_ids.size());
        int cur_l = 0;
        for (size_t g = 0; g < opts.gpu_ids.size(); ++g) {
            int count = (g + 1 == opts.gpu_ids.size())
                ? (cfg.n_layers - cur_l)
                : static_cast<int>(std::round(cfg.n_layers * (sw[g] / sw_sum)));
            count = std::max(0, std::min(count, cfg.n_layers - cur_l));
            runtimes_[g].device      = opts.gpu_ids[g];
            runtimes_[g].layer_start = cur_l;
            runtimes_[g].layer_end   = cur_l + count;
            cur_l += count;
        }

        const int first_dev = opts.gpu_ids.front();
        const int last_dev  = opts.gpu_ids.back();

        auto upload_lin = [&](const std::string & name, int dev, bool required = true) -> DeviceTensor {
            return pool_.upload(sg, name, dev, false, required);
        };

        tok_embd_    = upload_lin("token_embd.weight", first_dev, true);
        output_norm_ = pool_.upload(sg, "output_norm.weight", last_dev, false, true);
        output_      = upload_lin("output.weight", last_dev, false);
        if (!output_.ptr) {
            output_ = (first_dev == last_dev) ? tok_embd_ : upload_lin("token_embd.weight", last_dev, true);
        }
        cfg.n_vocab = static_cast<int>(output_.ne[1]);

        layers_.resize(static_cast<size_t>(cfg.n_layers));
        layer_rt_.resize(static_cast<size_t>(cfg.n_layers), 0);
        k_cache_.resize(static_cast<size_t>(cfg.n_layers), nullptr);
        v_cache_.resize(static_cast<size_t>(cfg.n_layers), nullptr);

        const size_t kv_bytes = (cfg.kv_type == KvCacheType::Q8_0)
            ? static_cast<size_t>(cfg.max_ctx) * cfg.n_head_kv * (cfg.head_dim / 32) * sizeof(BlockQ8_0)
            : (cfg.kv_type == KvCacheType::Q4_0)
                ? static_cast<size_t>(cfg.max_ctx) * cfg.n_head_kv * (cfg.head_dim / 32) * sizeof(BlockQ4_0)
                : static_cast<size_t>(cfg.max_ctx) * cfg.n_head_kv * cfg.head_dim * sizeof(uint16_t);

        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            const int dev = runtimes_[gi].device;
            for (int il = runtimes_[gi].layer_start; il < runtimes_[gi].layer_end; ++il) {
                auto & L = layers_[il];
                layer_rt_[il] = gi;
                L.device = dev;
                const std::string p = "blk." + std::to_string(il) + ".";
                L.attn_norm = pool_.upload(sg, p + "attn_norm.weight", dev, false, true);
                L.ffn_norm  = pool_.upload(sg, p + "ffn_norm.weight",  dev, false, true);
                L.wq        = upload_lin(p + "attn_q.weight",      dev, true);
                L.wk        = upload_lin(p + "attn_k.weight",      dev, true);
                L.wv        = upload_lin(p + "attn_v.weight",      dev, true);
                L.wo        = upload_lin(p + "attn_output.weight", dev, true);
                L.bq        = pool_.upload(sg, p + "attn_q.bias",  dev, false, false);
                L.bk        = pool_.upload(sg, p + "attn_k.bias",  dev, false, false);
                L.bv        = pool_.upload(sg, p + "attn_v.bias",  dev, false, false);
                L.ffn_gate  = upload_lin(p + "ffn_gate.weight",    dev, true);
                L.ffn_up    = upload_lin(p + "ffn_up.weight",      dev, true);
                L.ffn_down  = upload_lin(p + "ffn_down.weight",    dev, true);

                cuda_ok(cudaSetDevice(dev), "qwen2 kv setDevice");
                cuda_ok(cudaMalloc(&k_cache_[il], kv_bytes), "qwen2 malloc k_cache");
                cuda_ok(cudaMalloc(&v_cache_[il], kv_bytes), "qwen2 malloc v_cache");
                cuda_ok(cudaMemset(k_cache_[il], 0, kv_bytes), "qwen2 zero k_cache");
                cuda_ok(cudaMemset(v_cache_[il], 0, kv_bytes), "qwen2 zero v_cache");
            }
        }
        pool_.release_staging();

        const int q_dim  = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_head_kv * cfg.head_dim;
        const size_t max_linear_f16 = static_cast<size_t>(std::max({cfg.n_vocab, cfg.n_ff, q_dim, cfg.n_embd})) *
                                      static_cast<size_t>(std::max({cfg.n_embd, cfg.n_ff, q_dim})) * sizeof(uint16_t);
        const size_t scratch_b = std::min<size_t>(std::max<size_t>(max_linear_f16 + (16ULL << 20), 64ULL << 20), 256ULL << 20);

        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            const int dev = rt.device;
            cuda_ok(cudaSetDevice(dev), "qwen2 rt setDevice");
            cuda_ok(cudaStreamCreate(&rt.stream), "qwen2 stream");
            cuda_ok(cudaEventCreateWithFlags(&rt.done_event, cudaEventDisableTiming), "qwen2 event");
            if (cublasCreate(&rt.cublas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("qwen2 cublasCreate");
            cublasSetStream(rt.cublas, rt.stream);

            rt.d_cur      = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * cfg.n_embd);
            rt.d_x_norm   = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * cfg.n_embd);
            rt.d_sub_out  = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * cfg.n_embd);
            rt.d_q        = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * q_dim);
            rt.d_k        = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * kv_dim);
            rt.d_v        = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * kv_dim);
            rt.d_attn_out = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * q_dim);
            rt.d_ffn_g    = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * cfg.n_ff);
            rt.d_ffn_u    = dev_alloc<float>(dev, static_cast<size_t>(max_batch_) * cfg.n_ff);
            rt.d_tokens   = dev_alloc<int32_t>(dev, static_cast<size_t>(max_batch_));
            rt.d_pos      = dev_alloc<int32_t>(dev, static_cast<size_t>(max_batch_));
            rt.scratch_bytes = scratch_b;
            cuda_ok(cudaMalloc(&rt.d_scratch, rt.scratch_bytes), "qwen2 malloc scratch");
            if (gi + 1 == runtimes_.size()) {
                rt.d_logits = dev_alloc<float>(dev, static_cast<size_t>(cfg.n_vocab));
                rt.d_argmax = dev_alloc<int32_t>(dev, 1);
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        std::printf("[Qwen2-CUDA] Loaded %s (%d layers, n_embd=%d, n_ff=%d, heads=%d/%d, d=%d, vocab=%d, ctx=%d, kv=%s) across %zu GPU(s) in %.2f s\n",
                    cfg.model_name.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                    cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_vocab,
                    cfg.max_ctx, kv_cache_type_name(cfg.kv_type), runtimes_.size(),
                    std::chrono::duration<double>(t1 - t0).count());
    }

    size_t default_prefill_chunk() const { return 512; }

    std::vector<int> layer_devices() const {
        std::vector<int> out(layers_.size());
        for (size_t i = 0; i < layers_.size(); ++i) out[i] = layers_[i].device;
        return out;
    }

    void on_hook_changed(bool has_hook) {
        has_hook_ = has_hook;
        invalidate_graphs();
    }
    void reset_state() {}

    void embed(int T) {
        auto & rt = runtimes_[0];
        cudaSetDevice(rt.device);
        if (is_kquant_dtype(tok_embd_.dtype)) {
            launch_embedding_kquant(tok_embd_, rt.d_tokens, rt.d_cur, cfg_->n_embd, 1, T, rt.stream);
        } else {
            launch_embedding_lookup(tok_embd_, rt.d_tokens, rt.d_cur, cfg_->n_embd, 1, T, rt.stream);
        }
        cur_gi_ = 0;
    }

    void begin_layer(int il, int T) {
        const size_t gi = layer_rt_[il];
        if (gi != cur_gi_) {
            auto & prev = runtimes_[cur_gi_];
            auto & next = runtimes_[gi];
            cudaSetDevice(prev.device);
            cudaEventRecord(prev.done_event, prev.stream);
            cudaSetDevice(next.device);
            cudaStreamWaitEvent(next.stream, prev.done_event, 0);
            cudaMemcpyPeerAsync(next.d_cur, next.device, prev.d_cur, prev.device,
                                static_cast<size_t>(T) * cfg_->n_embd * sizeof(float), next.stream);
            cur_gi_ = gi;
        }
    }

    void attn_rmsnorm(int il, int T) {
        auto & rt = runtimes_[cur_gi_];
        launch_rmsnorm(rt.d_cur, static_cast<const float *>(layers_[il].attn_norm.ptr),
                       rt.d_x_norm, cfg_->n_embd, T, cfg_->rms_eps, rt.stream);
    }

    void qkv_proj(int il, int T) {
        auto & rt = runtimes_[cur_gi_];
        const auto & L = layers_[il];
        run_linear(rt, L.wq, rt.d_x_norm, rt.d_q, T);
        run_linear(rt, L.wk, rt.d_x_norm, rt.d_k, T);
        run_linear(rt, L.wv, rt.d_x_norm, rt.d_v, T);
        if (L.bq.ptr) launch_add_bias_rows(rt.d_q, static_cast<const float *>(L.bq.ptr), T, cfg_->n_head * cfg_->head_dim, rt.stream);
        if (L.bk.ptr) launch_add_bias_rows(rt.d_k, static_cast<const float *>(L.bk.ptr), T, cfg_->n_head_kv * cfg_->head_dim, rt.stream);
        if (L.bv.ptr) launch_add_bias_rows(rt.d_v, static_cast<const float *>(L.bv.ptr), T, cfg_->n_head_kv * cfg_->head_dim, rt.stream);
    }

    void rope_kv_write_and_attn(int il, const int32_t * pos_host, int T, float attn_scale) {
        auto & rt = runtimes_[cur_gi_];
        launch_rope_neox(rt.d_q, rt.d_pos, T, cfg_->n_head, cfg_->head_dim, cfg_->rope_freq_base, rt.stream);
        launch_rope_neox(rt.d_k, rt.d_pos, T, cfg_->n_head_kv, cfg_->head_dim, cfg_->rope_freq_base, rt.stream);
        if (cfg_->kv_type == KvCacheType::Q8_0) {
            launch_kv_write_q8_0(rt.d_k, rt.d_v, k_cache_[il], v_cache_[il], rt.d_pos, T, cfg_->n_head_kv, cfg_->head_dim, rt.stream);
        } else if (cfg_->kv_type == KvCacheType::Q4_0) {
            launch_kv_write_q4_0(rt.d_k, rt.d_v, k_cache_[il], v_cache_[il], rt.d_pos, T, cfg_->n_head_kv, cfg_->head_dim, rt.stream);
        } else {
            launch_kv_write_f16(rt.d_k, rt.d_v, k_cache_[il], v_cache_[il], rt.d_pos, T, cfg_->n_head_kv, cfg_->head_dim, rt.stream);
        }
        int kv_len_max = 0;
        if (pos_host && T >= 8) {
            for (int t = 0; t < T; ++t) kv_len_max = std::max(kv_len_max, pos_host[t] + 1);
        }
        launch_gqa_attn(rt.d_q, k_cache_[il], v_cache_[il], cfg_->kv_type,
                        rt.d_pos, rt.d_attn_out, rt.d_scratch, T,
                        cfg_->n_head, cfg_->n_head_kv, cfg_->head_dim, attn_scale,
                        rt.stream, rt.cublas, rt.scratch_bytes, kv_len_max);
    }

    void o_proj(int il, int T) {
        auto & rt = runtimes_[cur_gi_];
        run_linear(rt, layers_[il].wo, rt.d_attn_out, rt.d_sub_out, T);
    }

    void add_rmsnorm_ffn(int il, int T) {
        auto & rt = runtimes_[cur_gi_];
        launch_add_rmsnorm(rt.d_cur, rt.d_sub_out, static_cast<const float *>(layers_[il].ffn_norm.ptr),
                           rt.d_x_norm, cfg_->n_embd, T, cfg_->rms_eps, rt.stream);
    }

    void swiglu_ffn(int il, int T) {
        auto & rt = runtimes_[cur_gi_];
        const auto & L = layers_[il];
        run_linear(rt, L.ffn_gate, rt.d_x_norm, rt.d_ffn_g, T);
        run_linear(rt, L.ffn_up,   rt.d_x_norm, rt.d_ffn_u, T);
        launch_silu_mul(rt.d_ffn_g, rt.d_ffn_u, rt.d_ffn_g, static_cast<int64_t>(T) * cfg_->n_ff, rt.stream);
        run_linear(rt, L.ffn_down, rt.d_ffn_g, rt.d_sub_out, T);
    }

    bool can_fuse_next_attn_norm(int il, int next_il) const {
        return layer_rt_[il] == layer_rt_[next_il];
    }

    void add_rmsnorm_next_attn(int /*il*/, int next_il, int T) {
        auto & rt = runtimes_[cur_gi_];
        launch_add_rmsnorm(rt.d_cur, rt.d_sub_out, static_cast<const float *>(layers_[next_il].attn_norm.ptr),
                           rt.d_x_norm, cfg_->n_embd, T, cfg_->rms_eps, rt.stream);
    }

    void add_residual(int /*il*/, int T) {
        auto & rt = runtimes_[cur_gi_];
        launch_add_inplace(rt.d_cur, rt.d_sub_out, static_cast<int64_t>(T) * cfg_->n_embd, rt.stream);
    }

    void invoke_layer_hook(int il, int T, LayerHook * hook) {
        auto & rt = runtimes_[cur_gi_];
        hook->on_post_layer(il, rt.device, rt.d_cur, T, cfg_->n_embd, 1, rt.stream);
    }

    void end_layer(int /*il*/, int /*T*/) {}

    template <typename RunLayersFn>
    void run_prefill(const int32_t * tokens, const int32_t * positions, int T,
                     float * out_logits, RunLayersFn && run_layers) {
        if (T > max_batch_) throw std::runtime_error("CudaStandardGqaOps: T exceeds max_batch_");
        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            cudaSetDevice(rt.device);
            if (gi == 0) {
                cudaMemcpyAsync(rt.d_tokens, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream);
            }
            cudaMemcpyAsync(rt.d_pos, positions, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream);
        }
        run_layers(T, positions);

        auto & last = runtimes_.back();
        cudaSetDevice(last.device);
        if (out_logits) {
            const float * d_last = last.d_cur + static_cast<size_t>(T - 1) * cfg_->n_embd;
            launch_rmsnorm(d_last, static_cast<const float *>(output_norm_.ptr),
                           last.d_x_norm, cfg_->n_embd, 1, cfg_->rms_eps, last.stream);
            run_linear(last, output_, last.d_x_norm, last.d_logits, 1);
            cudaMemcpyAsync(out_logits, last.d_logits, static_cast<size_t>(cfg_->n_vocab) * sizeof(float),
                            cudaMemcpyDeviceToHost, last.stream);
        }
        cuda_ok(cudaStreamSynchronize(last.stream), "qwen2 prefill sync");
    }

    template <typename RunBodyT1Fn>
    void warmup_decode_graphs(RunBodyT1Fn && run_body_t1) {
        if (runtimes_.size() != 1 || has_hook_) return; // single-GPU T=1 CUDA Graph capture
        ensure_t1_graph(std::forward<RunBodyT1Fn>(run_body_t1));
    }

    template <typename RunBodyT1Fn>
    int32_t run_decode_greedy(int32_t token, int32_t pos, RunBodyT1Fn && run_body_t1) {
        auto & rt0 = runtimes_[0];
        auto & last = runtimes_.back();
        if (runtimes_.size() == 1 && !has_hook_) {
            ensure_t1_graph(std::forward<RunBodyT1Fn>(run_body_t1));
            cudaSetDevice(rt0.device);
            cudaMemcpyAsync(rt0.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream);
            cudaMemcpyAsync(rt0.d_pos,    &pos,   sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream);
            cuda_ok(cudaGraphLaunch(decode_graph_t1_, rt0.stream), "qwen2 graph launch");
            int32_t res = 0;
            cudaMemcpyAsync(&res, last.d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, last.stream);
            cuda_ok(cudaStreamSynchronize(last.stream), "qwen2 graph decode sync");
            return res;
        }
        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            cudaSetDevice(rt.device);
            if (gi == 0) cudaMemcpyAsync(rt.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream);
            cudaMemcpyAsync(rt.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream);
        }
        run_body_t1();
        cudaSetDevice(last.device);
        launch_rmsnorm(last.d_cur, static_cast<const float *>(output_norm_.ptr),
                       last.d_x_norm, cfg_->n_embd, 1, cfg_->rms_eps, last.stream);
        run_linear(last, output_, last.d_x_norm, last.d_logits, 1);
        launch_argmax_f32(last.d_logits, last.d_argmax, cfg_->n_vocab, last.stream);
        int32_t res = 0;
        cudaMemcpyAsync(&res, last.d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, last.stream);
        cuda_ok(cudaStreamSynchronize(last.stream), "qwen2 decode sync");
        return res;
    }

    template <typename RunBodyT1Fn>
    void run_decode_logits(int32_t token, int32_t pos, float * out_logits, RunBodyT1Fn && run_body_t1) {
        auto & rt0 = runtimes_[0];
        auto & last = runtimes_.back();
        if (runtimes_.size() == 1 && !has_hook_) {
            ensure_t1_graph(std::forward<RunBodyT1Fn>(run_body_t1));
            cudaSetDevice(rt0.device);
            cudaMemcpyAsync(rt0.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream);
            cudaMemcpyAsync(rt0.d_pos,    &pos,   sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream);
            cuda_ok(cudaGraphLaunch(decode_graph_t1_, rt0.stream), "qwen2 graph logits launch");
            cudaMemcpyAsync(out_logits, last.d_logits, static_cast<size_t>(cfg_->n_vocab) * sizeof(float),
                            cudaMemcpyDeviceToHost, last.stream);
            cuda_ok(cudaStreamSynchronize(last.stream), "qwen2 graph logits sync");
            return;
        }
        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            cudaSetDevice(rt.device);
            if (gi == 0) cudaMemcpyAsync(rt.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream);
            cudaMemcpyAsync(rt.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream);
        }
        run_body_t1();
        cudaSetDevice(last.device);
        launch_rmsnorm(last.d_cur, static_cast<const float *>(output_norm_.ptr),
                       last.d_x_norm, cfg_->n_embd, 1, cfg_->rms_eps, last.stream);
        run_linear(last, output_, last.d_x_norm, last.d_logits, 1);
        cudaMemcpyAsync(out_logits, last.d_logits, static_cast<size_t>(cfg_->n_vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, last.stream);
        cuda_ok(cudaStreamSynchronize(last.stream), "qwen2 logits sync");
    }

private:
    struct LayerWeights {
        int          device = 0;
        DeviceTensor attn_norm, ffn_norm;
        DeviceTensor wq, wk, wv, wo;
        DeviceTensor bq, bk, bv;
        DeviceTensor ffn_gate, ffn_up, ffn_down;
    };

    struct GpuRuntime {
        int            device        = 0;
        int            layer_start   = 0;
        int            layer_end     = 0;
        cudaStream_t   stream        = nullptr;
        cudaEvent_t    done_event    = nullptr;
        cublasHandle_t cublas        = nullptr;
        float *        d_cur         = nullptr;
        float *        d_x_norm      = nullptr;
        float *        d_sub_out     = nullptr;
        float *        d_q           = nullptr;
        float *        d_k           = nullptr;
        float *        d_v           = nullptr;
        float *        d_attn_out    = nullptr;
        float *        d_ffn_g       = nullptr;
        float *        d_ffn_u       = nullptr;
        int32_t *      d_tokens      = nullptr;
        int32_t *      d_pos         = nullptr;
        float *        d_logits      = nullptr;
        int32_t *      d_argmax      = nullptr;
        void *         d_scratch     = nullptr;
        size_t         scratch_bytes = 0;
    };

    void run_linear(GpuRuntime & rt, const DeviceTensor & W, const float * d_x, float * d_y, int T) {
        if (is_kquant_dtype(W.dtype)) {
            launch_linear_kquant(rt.cublas, W, d_x, d_y, T, rt.d_scratch, rt.scratch_bytes, rt.stream);
        } else {
            launch_linear(rt.cublas, W, d_x, d_y, T, rt.d_scratch, rt.scratch_bytes, rt.stream);
        }
    }

    void invalidate_graphs() noexcept {
        if (decode_graph_t1_) {
            if (!runtimes_.empty()) cudaSetDevice(runtimes_[0].device);
            cudaGraphExecDestroy(decode_graph_t1_);
            decode_graph_t1_ = nullptr;
        }
    }

    template <typename RunBodyT1Fn>
    void ensure_t1_graph(RunBodyT1Fn && run_body_t1) {
        if (decode_graph_t1_ || runtimes_.size() != 1 || has_hook_) return;
        auto & rt = runtimes_[0];
        cudaSetDevice(rt.device);
        cuda_ok(cudaStreamSynchronize(rt.stream), "qwen2 graph presync");

        cudaGraph_t graph = nullptr;
        cuda_ok(cudaStreamBeginCapture(rt.stream, cudaStreamCaptureModeRelaxed), "qwen2 graph begin");
        run_body_t1();
        launch_rmsnorm(rt.d_cur, static_cast<const float *>(output_norm_.ptr),
                       rt.d_x_norm, cfg_->n_embd, 1, cfg_->rms_eps, rt.stream);
        run_linear(rt, output_, rt.d_x_norm, rt.d_logits, 1);
        launch_argmax_f32(rt.d_logits, rt.d_argmax, cfg_->n_vocab, rt.stream);
        cuda_ok(cudaStreamEndCapture(rt.stream, &graph), "qwen2 graph end");
        cuda_ok(cudaGraphInstantiate(&decode_graph_t1_, graph, nullptr, nullptr, 0), "qwen2 graph instantiate");
        cudaGraphDestroy(graph);
    }

    const StandardGqaConfig * cfg_ = nullptr;
    WeightPool                pool_;
    DeviceTensor              tok_embd_, output_norm_, output_;
    std::vector<LayerWeights> layers_;
    std::vector<size_t>       layer_rt_;
    std::vector<GpuRuntime>   runtimes_;
    std::vector<void *>       k_cache_;
    std::vector<void *>       v_cache_;
    cudaGraphExec_t           decode_graph_t1_ = nullptr;
    bool                      has_hook_        = false;
    size_t                    cur_gi_          = 0;
    int                       max_batch_       = 512;
};

} // namespace

std::unique_ptr<IModel> create_qwen2_cuda_model(const ModelLoadOpts & opts) {
    auto m = std::make_unique<StandardGqaRunner<CudaStandardGqaOps>>();
    m->load(opts);
    return m;
}

} // namespace rookery
