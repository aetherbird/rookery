#include "models/maxwell_moe.h"
#include "models/maxwell_moe_runner.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace rookery {

namespace {

inline void cuda_ok(cudaError_t err, const char * msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
T * dev_alloc(int dev, size_t count) {
    cuda_ok(cudaSetDevice(dev), "dev_alloc cudaSetDevice");
    T * ptr = nullptr;
    cuda_ok(cudaMalloc(&ptr, count * sizeof(T)), "dev_alloc cudaMalloc");
    return ptr;
}

// Replicate [T, n_embd] -> [T, hc_mult, n_embd] via coalesced float4 stores.
__global__ void broadcast_embd_hc_kernel(
    const float * __restrict__ src,
    float *       __restrict__ dst,
    int n_embd, int hc_mult) {
    const int t  = blockIdx.y;
    const int n4 = n_embd >> 2;
    const int i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4 *>(src + static_cast<size_t>(t) * n_embd)[i];
    for (int h = 0; h < hc_mult; ++h) {
        reinterpret_cast<float4 *>(dst + (static_cast<size_t>(t) * hc_mult + h) * n_embd)[i] = v;
    }
}

// ============================================================================
// Zero-Copy Mapped-Host Dual-Graph Spin-Sync Primitives (Concurrent Expert-Split)
// ============================================================================
struct alignas(64) ExpertSplitHostSlot {
    volatile int32_t go_flag;
    int32_t          _pad0[15];
    volatile int32_t done_flag;
    int32_t          _pad1[15];
    float            x[2 * 4096];    // [T<=2, n_embd<=4096]
    int32_t          top_ids[2 * 16];
    float            top_w[2 * 16];
    float            y[2 * 4096];    // [T<=2, n_embd<=4096]
};

__global__ void es_send_go_kernel(
    const float *         __restrict__ d_x,
    const int32_t *       __restrict__ d_ids,
    const float *         __restrict__ d_w,
    ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *       __restrict__ d_sid,
    int T, int n_embd, int k_used) {

    const int n4 = (T * n_embd) >> 2;
    const float4 * sx = reinterpret_cast<const float4 *>(d_x);
    float4 *       dx = reinterpret_cast<float4 *>(slot->x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dx[i] = sx[i];
    const int nk = T * k_used;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
        slot->top_ids[i] = d_ids[i];
        slot->top_w[i]   = d_w[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        slot->go_flag = *d_sid;
    }
}

__global__ void es_wait_go_copy_kernel(
    const ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *             __restrict__ d_sid,
    float *                     __restrict__ d_x,
    int32_t *                   __restrict__ d_ids,
    float *                     __restrict__ d_w,
    int T, int n_embd, int k_used) {

    if (threadIdx.x == 0) {
        const int32_t tgt = *d_sid;
        while (*static_cast<const volatile int32_t *>(&slot->go_flag) != tgt) {}
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = (T * n_embd) >> 2;
    const float4 * sx = reinterpret_cast<const float4 *>(slot->x);
    float4 *       dx = reinterpret_cast<float4 *>(d_x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dx[i] = sx[i];
    const int nk = T * k_used;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
        d_ids[i] = slot->top_ids[i];
        d_w[i]   = slot->top_w[i];
    }
}

__global__ void es_send_done_kernel(
    const float *         __restrict__ d_y,
    ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *       __restrict__ d_sid,
    int T, int n_embd) {

    const int n4 = (T * n_embd) >> 2;
    const float4 * sy = reinterpret_cast<const float4 *>(d_y);
    float4 *       dy = reinterpret_cast<float4 *>(slot->y);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dy[i] = sy[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        slot->done_flag = *d_sid;
    }
}

__global__ void es_wait_done_add_kernel(
    const ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *             __restrict__ d_sid,
    float *                     __restrict__ d_y,
    int T, int n_embd) {

    if (threadIdx.x == 0) {
        const int32_t tgt = *d_sid;
        while (*static_cast<const volatile int32_t *>(&slot->done_flag) != tgt) {}
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = (T * n_embd) >> 2;
    const float4 * sy = reinterpret_cast<const float4 *>(slot->y);
    float4 *       dy = reinterpret_cast<float4 *>(d_y);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = dy[i];
        const float4 b = sy[i];
        dy[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void es_wait_done_broadcast_hc_kernel(
    const ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *             __restrict__ d_sid,
    float *                     __restrict__ dst,
    int T, int n_embd, int hc_mult) {

    if (threadIdx.x == 0) {
        const int32_t tgt = *d_sid;
        while (*static_cast<const volatile int32_t *>(&slot->done_flag) != tgt) {}
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = n_embd >> 2;
    for (int t = 0; t < T; ++t) {
        const float4 * sy = reinterpret_cast<const float4 *>(slot->y + static_cast<size_t>(t) * n_embd);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = sy[i];
            for (int h = 0; h < hc_mult; ++h) {
                reinterpret_cast<float4 *>(dst + (static_cast<size_t>(t) * hc_mult + h) * n_embd)[i] = v;
            }
        }
    }
}

__global__ void es_add_vec_kernel(
    float *       __restrict__ dst,
    const float * __restrict__ src,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = reinterpret_cast<const float4 *>(dst)[i];
    const float4 b = reinterpret_cast<const float4 *>(src)[i];
    reinterpret_cast<float4 *>(dst)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void es_f32_to_f16_kernel(
    const float * __restrict__ src,
    __half *      __restrict__ dst,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<__half2 *>(dst)[i * 2 + 0] = h0;
    reinterpret_cast<__half2 *>(dst)[i * 2 + 1] = h1;
}

__global__ void es_f16_to_f32_kernel(
    const __half * __restrict__ src,
    float *        __restrict__ dst,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float2 f0 = __half22float2(reinterpret_cast<const __half2 *>(src)[i * 2 + 0]);
    const float2 f1 = __half22float2(reinterpret_cast<const __half2 *>(src)[i * 2 + 1]);
    reinterpret_cast<float4 *>(dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void es_add_f16_vec_kernel(
    float *        __restrict__ dst,
    const __half * __restrict__ src,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a  = reinterpret_cast<const float4 *>(dst)[i];
    const float2 f0 = __half22float2(reinterpret_cast<const __half2 *>(src)[i * 2 + 0]);
    const float2 f1 = __half22float2(reinterpret_cast<const __half2 *>(src)[i * 2 + 1]);
    reinterpret_cast<float4 *>(dst)[i] = make_float4(a.x + f0.x, a.y + f0.y, a.z + f1.x, a.w + f1.y);
}

} // namespace

void MaxwellMoeModel::invalidate_graphs() noexcept {
    for (auto & rt : runtimes_) {
        cudaSetDevice(rt.device);
        if (rt.decode_graph_t1)       { cudaGraphExecDestroy(rt.decode_graph_t1);       rt.decode_graph_t1       = nullptr; }
        if (rt.decode_graph_t2)       { cudaGraphExecDestroy(rt.decode_graph_t2);       rt.decode_graph_t2       = nullptr; }
        if (rt.decode_graph_t1_dense) { cudaGraphExecDestroy(rt.decode_graph_t1_dense); rt.decode_graph_t1_dense = nullptr; }
        if (rt.decode_graph_t2_dense) { cudaGraphExecDestroy(rt.decode_graph_t2_dense); rt.decode_graph_t2_dense = nullptr; }
    }
    if (!runtimes_.empty()) {
        if (embd_gi_ < runtimes_.size()) {
            cudaSetDevice(runtimes_[embd_gi_].device);
            if (graph_embd_t1_) { cudaGraphExecDestroy(graph_embd_t1_); graph_embd_t1_ = nullptr; }
            if (graph_embd_t2_) { cudaGraphExecDestroy(graph_embd_t2_); graph_embd_t2_ = nullptr; }
        }
        if (head_gi_ < runtimes_.size()) {
            cudaSetDevice(runtimes_[head_gi_].device);
            if (graph_head_t1_) { cudaGraphExecDestroy(graph_head_t1_); graph_head_t1_ = nullptr; }
            if (graph_head_t2_) { cudaGraphExecDestroy(graph_head_t2_); graph_head_t2_ = nullptr; }
        }
        if (mtp_gi_ < runtimes_.size()) {
            cudaSetDevice(runtimes_[mtp_gi_].device);
            if (graph_mtp_t1_) { cudaGraphExecDestroy(graph_mtp_t1_); graph_mtp_t1_ = nullptr; }
            if (graph_mtp_t2_) { cudaGraphExecDestroy(graph_mtp_t2_); graph_mtp_t2_ = nullptr; }
        }
        if (expert_split_mode_ && runtimes_.size() >= 2) {
            cudaSetDevice(runtimes_[1].device);
            if (graph_es_worker_t1_) { cudaGraphExecDestroy(graph_es_worker_t1_); graph_es_worker_t1_ = nullptr; }
            if (graph_es_worker_t2_) { cudaGraphExecDestroy(graph_es_worker_t2_); graph_es_worker_t2_ = nullptr; }
            if (graph_es_mtp_w_t1_)  { cudaGraphExecDestroy(graph_es_mtp_w_t1_);  graph_es_mtp_w_t1_  = nullptr; }
            if (graph_es_mtp_w_t2_)  { cudaGraphExecDestroy(graph_es_mtp_w_t2_);  graph_es_mtp_w_t2_  = nullptr; }
        }
    }
    graphs_t1_ready_ = false;
    graphs_t2_ready_ = false;
}

MaxwellMoeModel::~MaxwellMoeModel() {
    invalidate_graphs();
    for (size_t il = 0; il < k_caches_.size(); ++il) {
        if (il < layers_.size()) {
            cudaSetDevice(layers_[il].device);
            if (k_caches_[il]) cudaFree(k_caches_[il]);
            if (v_caches_[il]) cudaFree(v_caches_[il]);
            if (il < ik_caches_.size() && ik_caches_[il]) cudaFree(ik_caches_[il]);
        }
    }
    if (mtp_.loaded && mtp_gi_ < runtimes_.size()) {
        cudaSetDevice(runtimes_[mtp_gi_].device);
        if (k_cache_mtp_) cudaFree(k_cache_mtp_);
        if (v_cache_mtp_) cudaFree(v_cache_mtp_);
    }
    if (h_split_slots_) {
        cudaFreeHost(h_split_slots_);
        h_split_slots_   = nullptr;
        d_split_slots_0_ = nullptr;
        d_split_slots_1_ = nullptr;
    }
    for (auto & rt : runtimes_) {
        cudaSetDevice(rt.device);
        auto freep = [](void * p) { if (p) cudaFree(p); };
        freep(rt.d_inpL);
        freep(rt.d_inpL_alt);
        freep(rt.d_mixes);
        freep(rt.d_post);
        freep(rt.d_comb);
        freep(rt.d_x_norm);
        freep(rt.d_q);
        freep(rt.d_k);
        freep(rt.d_v);
        freep(rt.d_attn_out);
        freep(rt.d_sub_out);
        freep(rt.d_ffn_g);
        freep(rt.d_ffn_u);
        freep(rt.d_router);
        freep(rt.d_top_ids);
        freep(rt.d_top_w);
        freep(rt.d_tokens);
        freep(rt.d_pos);
        freep(rt.d_logits);
        freep(rt.d_argmax);
        freep(rt.d_scratch);
        freep(rt.d_iq);
        freep(rt.d_ik);
        freep(rt.d_msa_blocks);
        freep(rt.d_msa_kcnt);
        freep(rt.d_mtp_e);
        freep(rt.d_mtp_eh_in);
        freep(rt.d_mtp_inpL);
        freep(rt.d_mtp_alt);
        freep(rt.d_mtp_tok);
        freep(rt.d_mtp_pos);
        freep(rt.d_remote_out);
        freep(rt.d_step_id);
        if (rt.router_done) cudaEventDestroy(rt.router_done);
        if (rt.done_event) cudaEventDestroy(rt.done_event);
        if (rt.cublas) cublasDestroy(rt.cublas);
        if (rt.stream) cudaStreamDestroy(rt.stream);
    }
}

void MaxwellMoeModel::load(const std::string & gguf_path,
                           const std::vector<int> & gpu_ids,
                           const std::vector<float> & split_weights,
                           int max_ctx,
                           KvCacheType kv_type,
                           bool load_mtp) {
    if (gpu_ids.empty()) {
        throw std::runtime_error("MaxwellMoeModel::load requires at least 1 GPU");
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto gguf = GgufFile::open(gguf_path);
    cfg_ = parse_maxwell_config(gguf, max_ctx, kv_type);
    msa_enabled_ = (cfg_.max_ctx > cfg_.idx_dense_prefix);

    const size_t kv_bytes_per_layer = (kv_type == KvCacheType::Q8_0)
        ? static_cast<size_t>(cfg_.max_ctx) * cfg_.n_head_kv * (cfg_.head_dim / 32) * sizeof(BlockQ8_0)
        : (kv_type == KvCacheType::Q4_0)
            ? static_cast<size_t>(cfg_.max_ctx) * cfg_.n_head_kv * (cfg_.head_dim / 32) * sizeof(BlockQ4_0)
            : static_cast<size_t>(cfg_.max_ctx) * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
    const bool ik_q4_0 = (kv_type == KvCacheType::Q4_0);
    const size_t ik_bytes_per_layer = ik_q4_0
        ? static_cast<size_t>(cfg_.max_ctx) * (cfg_.idx_head_dim / 32) * sizeof(BlockQ4_0)
        : static_cast<size_t>(cfg_.max_ctx) * cfg_.idx_head_dim * sizeof(uint16_t);
    const bool will_load_mtp = load_mtp && cfg_.n_nextn > 0 &&
        (gguf.find_tensor("blk." + std::to_string(cfg_.n_layers) + ".nextn.eh_proj.weight") != nullptr);

    // Enable P2P access between adjacent GPUs when supported
    for (size_t i = 0; i < gpu_ids.size(); ++i) {
        for (size_t j = 0; j < gpu_ids.size(); ++j) {
            if (i == j) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, gpu_ids[i], gpu_ids[j]) == cudaSuccess && can) {
                cudaSetDevice(gpu_ids[i]);
                cudaDeviceEnablePeerAccess(gpu_ids[j], 0);
                cudaGetLastError();
            }
        }
    }

    runtimes_.resize(gpu_ids.size());
    std::vector<int> layer_dev(cfg_.n_layers, gpu_ids[0]);

    // Detect asymmetric dual-GPU topology (e.g. high-BW 16 GiB GPU0 + secondary 6 GiB GPU1):
    // Place cold token_embd on GPU1 (and share it with blk.45 MTP!), keep hot output lm_head on GPU0,
    // and maximize GPU0 layer count dynamically using real cudaMemGetInfo + exact tensor/KV sizes.
    asym_mode_         = false;
    expert_split_mode_ = false;
    split_e_           = 0;
    embd_gi_           = 0;
    head_gi_           = gpu_ids.size() - 1;
    mtp_gi_            = gpu_ids.size() - 1;

    if (gpu_ids.size() == 2) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        cudaSetDevice(gpu_ids[0]); cudaMemGetInfo(&free0, &tot0);
        cudaSetDevice(gpu_ids[1]); cudaMemGetInfo(&free1, &tot1);
        const int sm0 = device_sm_version(gpu_ids[0]);
        const int sm1 = device_sm_version(gpu_ids[1]);

        if (free0 > free1 * 14 / 10 || (sm0 == 60 && sm1 == 61)) {
            auto tbytes = [&](const std::string & name) -> size_t {
                const auto * info = gguf.find_tensor(name);
                return info ? info->nbytes : 0;
            };
            auto layer_bytes = [&](int il, bool is_dense, bool has_idx) -> size_t {
                const std::string p = "blk." + std::to_string(il) + ".";
                size_t b = tbytes(p + "attn_norm.weight") + tbytes(p + "ffn_norm.weight")
                         + tbytes(p + "attn_q.weight") + tbytes(p + "attn_k.weight")
                         + tbytes(p + "attn_v.weight") + tbytes(p + "attn_output.weight")
                         + tbytes(p + "attn_q_norm.weight") + tbytes(p + "attn_k_norm.weight")
                         + tbytes(p + "hc_attn_fn.weight") + tbytes(p + "hc_attn_base.weight") + tbytes(p + "hc_attn_scale.weight")
                         + tbytes(p + "hc_ffn_fn.weight") + tbytes(p + "hc_ffn_base.weight") + tbytes(p + "hc_ffn_scale.weight");
                if (has_idx) {
                    b += tbytes(p + "indexer.q_proj.weight") + tbytes(p + "indexer.k_proj.weight")
                       + tbytes(p + "indexer.q_norm.weight") + tbytes(p + "indexer.k_norm.weight");
                }
                if (is_dense) {
                    b += tbytes(p + "ffn_gate.weight") + tbytes(p + "ffn_up.weight") + tbytes(p + "ffn_down.weight");
                } else {
                    b += tbytes(p + "ffn_gate_inp.weight") + tbytes(p + "exp_probs_b.bias")
                       + tbytes(p + "ffn_gate_exps.weight") + tbytes(p + "ffn_up_exps.weight") + tbytes(p + "ffn_down_exps.weight")
                       + tbytes(p + "ffn_gate_shexp.weight") + tbytes(p + "ffn_up_shexp.weight") + tbytes(p + "ffn_down_shexp.weight");
                }
                return b + (1ULL << 20); // alignment padding
            };

            const size_t embd_b       = tbytes("token_embd.weight");
            const size_t out_b        = tbytes("output.weight") ? tbytes("output.weight") : embd_b;
            const size_t kv_per_l_tot = 2 * kv_bytes_per_layer + (msa_enabled_ ? ik_bytes_per_layer : 0);

            // Check eligibility for Concurrent Asymmetric Expert-Split (ALL layers + KV + MTP on GPU0,
            // experts [0, split_e_) on GPU0, experts [split_e_, n_expert) + cold token_embd on GPU1!)
            const char * es_env = std::getenv("ROOKERY_MAXWELL_EXPERT_SPLIT");
            const bool allow_es = (es_env == nullptr || std::atoi(es_env) != 0);
            const auto * g0_info = gguf.find_tensor("blk." + std::to_string(cfg_.n_dense_lead) + ".ffn_gate_exps.weight");
            const auto * d0_info = gguf.find_tensor("blk." + std::to_string(cfg_.n_dense_lead) + ".ffn_down_exps.weight");
            const bool es_quant_ok = allow_es && g0_info && d0_info &&
                                     g0_info->dtype == DType::Q3_K && d0_info->dtype == DType::Q4_K &&
                                     cfg_.n_embd <= 4096 && cfg_.n_expert_used <= 16 && cfg_.n_expert > 1;
            if (es_quant_ok) {
                size_t total_exp_b = 0;
                size_t non_exp_b   = out_b + tbytes("output_hc_fn.weight") + tbytes("output_norm.weight") + (4ULL << 20);
                for (int il = 0; il < cfg_.n_layers; ++il) {
                    const bool is_d = (il < cfg_.n_dense_lead);
                    size_t lb_i = layer_bytes(il, is_d, msa_enabled_);
                    if (!is_d) {
                        const std::string p = "blk." + std::to_string(il) + ".";
                        const size_t eb = tbytes(p + "ffn_gate_exps.weight")
                                        + tbytes(p + "ffn_up_exps.weight")
                                        + tbytes(p + "ffn_down_exps.weight");
                        total_exp_b += eb;
                        non_exp_b   += (lb_i > eb ? lb_i - eb : 0);
                    } else {
                        non_exp_b += lb_i;
                    }
                }
                if (will_load_mtp) {
                    const std::string p = "blk." + std::to_string(cfg_.n_layers) + ".";
                    const size_t eb = tbytes(p + "ffn_gate_exps.weight")
                                    + tbytes(p + "ffn_up_exps.weight")
                                    + tbytes(p + "ffn_down_exps.weight");
                    const size_t mtp_all = layer_bytes(cfg_.n_layers, false, false) + tbytes(p + "nextn.eh_proj.weight") + (4ULL << 20);
                    total_exp_b += eb;
                    non_exp_b   += (mtp_all > eb ? mtp_all - eb : 0);
                }

                const double bytes_per_e = static_cast<double>(total_exp_b) / static_cast<double>(cfg_.n_expert);
                const size_t kv0_all     = static_cast<size_t>(cfg_.n_layers) * kv_per_l_tot
                                         + (will_load_mtp ? 2 * kv_bytes_per_layer : 0);
                // GPU0 runtime (~240 MiB incl MTP) + cuBLAS/graphs (~200 MiB) + safety (~150 MiB)
                const size_t es_rt0 = (will_load_mtp ? 550ULL : 550ULL) << 20;
                // GPU1 has ZERO KV and minimal worker buffers (~76 MiB) + cuBLAS/graphs (~180 MiB) + safety (~80 MiB)
                const size_t es_rt1 = 336ULL << 20;
                const size_t es_load1 = std::max<size_t>(embd_b, 80ULL << 20) + (180ULL << 20);

                int max_se = -1;
                for (int se = cfg_.n_expert - 1; se >= 1; --se) {
                    const size_t w0 = non_exp_b + static_cast<size_t>(se * bytes_per_e);
                    if (w0 + kv0_all + es_rt0 <= free0) { max_se = se; break; }
                }
                int min_se = cfg_.n_expert;
                for (int se = 1; se < cfg_.n_expert; ++se) {
                    const size_t w1 = embd_b + static_cast<size_t>((cfg_.n_expert - se) * bytes_per_e);
                    if (w1 + std::max(es_rt1, es_load1) <= free1) { min_se = se; break; }
                }

                if (min_se <= max_se) {
                    // Hardware throughput balancing (bandwidth + SM count; accounting for shared expert on GPU0)
                    int bw0_w = 1, bw0_c = 1, bw1_w = 1, bw1_c = 1;
                    int sm0_n = 1, sm1_n = 1;
                    cudaDeviceGetAttribute(&bw0_w, cudaDevAttrGlobalMemoryBusWidth, gpu_ids[0]);
                    cudaDeviceGetAttribute(&bw0_c, cudaDevAttrMemoryClockRate, gpu_ids[0]);
                    cudaDeviceGetAttribute(&bw1_w, cudaDevAttrGlobalMemoryBusWidth, gpu_ids[1]);
                    cudaDeviceGetAttribute(&bw1_c, cudaDevAttrMemoryClockRate, gpu_ids[1]);
                    cudaDeviceGetAttribute(&sm0_n, cudaDevAttrMultiProcessorCount, gpu_ids[0]);
                    cudaDeviceGetAttribute(&sm1_n, cudaDevAttrMultiProcessorCount, gpu_ids[1]);
                    // Blend memory bandwidth ratio (decode-bound) and SM ratio (prefill-bound)
                    double bw0 = static_cast<double>(bw0_w) * static_cast<double>(bw0_c);
                    double bw1 = static_cast<double>(bw1_w) * static_cast<double>(bw1_c);
                    double r_bw = bw0 / std::max(1.0, bw1);
                    double r_sm = static_cast<double>(sm0_n) / std::max(1.0, static_cast<double>(sm1_n));
                    double r_eff = std::sqrt(r_bw * r_sm);
                    const double sh_eq = (cfg_.n_ff_exp > 0) ? (static_cast<double>(cfg_.n_ff_shexp) / cfg_.n_ff_exp) : 0.0;
                    const double ku    = static_cast<double>(cfg_.n_expert_used);
                    double f_ideal     = (r_eff * ku - sh_eq) / ((r_eff + 1.0) * ku);
                    f_ideal = std::max(0.1, std::min(0.95, f_ideal));
                    int ideal_se = static_cast<int>(std::round(f_ideal * cfg_.n_expert));
                    int chosen_se = std::max(min_se, std::min(max_se, ideal_se));
                    if (const char * ov = std::getenv("ROOKERY_MAXWELL_SPLIT_E")) {
                        int v = std::atoi(ov);
                        if (v >= 1 && v < cfg_.n_expert) chosen_se = v;
                    }

                    expert_split_mode_       = true;
                    split_e_                 = chosen_se;
                    embd_gi_                 = 1;
                    head_gi_                 = 0;
                    mtp_gi_                  = 0;
                    runtimes_[0].device      = gpu_ids[0];
                    runtimes_[0].layer_start = 0;
                    runtimes_[0].layer_end   = cfg_.n_layers;
                    runtimes_[1].device      = gpu_ids[1];
                    runtimes_[1].layer_start = 0;
                    runtimes_[1].layer_end   = 0;
                    for (int il = 0; il < cfg_.n_layers; ++il) layer_dev[il] = gpu_ids[0];
                }
            }

            if (!expert_split_mode_) {
                asym_mode_ = true;
                embd_gi_   = 1;
                head_gi_   = 0;
                mtp_gi_    = 1;

                std::vector<size_t> lb(cfg_.n_layers, 0);
                for (int il = 0; il < cfg_.n_layers; ++il) {
                    lb[il] = layer_bytes(il, il < cfg_.n_dense_lead, msa_enabled_);
                }
                const size_t mtp_b = will_load_mtp
                    ? (layer_bytes(cfg_.n_layers, false, false) + tbytes("blk." + std::to_string(cfg_.n_layers) + ".nextn.eh_proj.weight") + (4ULL << 20))
                    : 0;

                const size_t staging_peak0 = std::max<size_t>(out_b, 160ULL << 20);
                const size_t staging_peak1 = std::max<size_t>(embd_b, 160ULL << 20);
                // Runtime buffers (~150 MiB) + cuBLAS/CUDA graphs (~260 MiB) + safety headroom (~160 MiB)
                const size_t rt_margin0 = 560ULL << 20;
                const size_t rt_margin1 = (will_load_mtp ? 520ULL : 440ULL) << 20;
                const size_t load_margin0 = staging_peak0 + (220ULL << 20);
                const size_t load_margin1 = staging_peak1 + (220ULL << 20);

                int best_split = -1;
                for (int s = cfg_.n_layers - 1; s >= 1; --s) {
                    size_t w0 = out_b, w1 = embd_b + mtp_b;
                    for (int il = 0; il < s; ++il) w0 += lb[il];
                    for (int il = s; il < cfg_.n_layers; ++il) w1 += lb[il];
                    const size_t kv0 = static_cast<size_t>(s) * kv_per_l_tot;
                    const size_t kv1 = static_cast<size_t>(cfg_.n_layers - s) * kv_per_l_tot
                                     + (will_load_mtp ? 2 * kv_bytes_per_layer : 0);
                    const bool ok0 = (w0 + load_margin0 <= free0) && (w0 + kv0 + rt_margin0 <= free0);
                    const bool ok1 = (w1 + load_margin1 <= free1) && (w1 + kv1 + rt_margin1 <= free1);
                    if (ok0 && ok1) {
                        best_split = s;
                        break;
                    }
                }
                if (best_split < 0) {
                    int64_t best_slack = INT64_MIN;
                    const size_t rt_est0 = 380ULL << 20;
                    const size_t rt_est1 = (will_load_mtp ? 420ULL : 340ULL) << 20;
                    for (int s = cfg_.n_layers - 1; s >= 1; --s) {
                        size_t w0 = out_b, w1 = embd_b + mtp_b;
                        for (int il = 0; il < s; ++il) w0 += lb[il];
                        for (int il = s; il < cfg_.n_layers; ++il) w1 += lb[il];
                        const size_t kv0 = static_cast<size_t>(s) * kv_per_l_tot;
                        const size_t kv1 = static_cast<size_t>(cfg_.n_layers - s) * kv_per_l_tot
                                         + (will_load_mtp ? 2 * kv_bytes_per_layer : 0);
                        const int64_t s0 = static_cast<int64_t>(free0) - static_cast<int64_t>(std::max(w0 + load_margin0, w0 + kv0 + rt_est0));
                        const int64_t s1 = static_cast<int64_t>(free1) - static_cast<int64_t>(std::max(w1 + load_margin1, w1 + kv1 + rt_est1));
                        const int64_t slack = std::min(s0, s1);
                        if (slack > best_slack) { best_slack = slack; best_split = s; }
                    }
                }

                runtimes_[0].device      = gpu_ids[0];
                runtimes_[0].layer_start = 0;
                runtimes_[0].layer_end   = best_split;
                runtimes_[1].device      = gpu_ids[1];
                runtimes_[1].layer_start = best_split;
                runtimes_[1].layer_end   = cfg_.n_layers;
                for (int il = 0; il < cfg_.n_layers; ++il) {
                    layer_dev[il] = (il < best_split) ? gpu_ids[0] : gpu_ids[1];
                }
            }
        }
    }

    if (!asym_mode_ && !expert_split_mode_) {
        std::vector<float> sw = split_weights;
        if (sw.size() != gpu_ids.size()) sw.assign(gpu_ids.size(), 1.0f);
        const float sw_sum = std::accumulate(sw.begin(), sw.end(), 0.0f);

        int cur_l = 0;
        for (size_t g = 0; g < gpu_ids.size(); ++g) {
            int count = (g + 1 == gpu_ids.size())
                            ? (cfg_.n_layers - cur_l)
                            : static_cast<int>(std::round(cfg_.n_layers * (sw[g] / sw_sum)));
            count = std::max(0, std::min(count, cfg_.n_layers - cur_l));
            runtimes_[g].device      = gpu_ids[g];
            runtimes_[g].layer_start = cur_l;
            runtimes_[g].layer_end   = cur_l + count;
            for (int k = 0; k < count; ++k) layer_dev[cur_l++] = gpu_ids[g];
        }
    }

    const int embd_dev = runtimes_[embd_gi_].device;
    const int mtp_dev  = runtimes_[mtp_gi_].device;

    auto use_f16_for_dev = [](int /*dev*/) -> bool {
        return false;
    };

    auto load_layer_weights = [&](int il, int dev, bool is_dense, MaxwellLayerWeights & L) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool conv_bf16 = use_f16_for_dev(dev);
        L.device        = dev;
        L.attn_norm     = pool_.upload(gguf, p + "attn_norm.weight",   dev, conv_bf16);
        L.ffn_norm      = pool_.upload(gguf, p + "ffn_norm.weight",    dev, conv_bf16);
        L.wq            = pool_.upload(gguf, p + "attn_q.weight",      dev, conv_bf16);
        L.wk            = pool_.upload(gguf, p + "attn_k.weight",      dev, conv_bf16);
        L.wv            = pool_.upload(gguf, p + "attn_v.weight",      dev, conv_bf16);
        L.wo            = pool_.upload(gguf, p + "attn_output.weight", dev, conv_bf16);
        L.attn_q_norm   = pool_.upload(gguf, p + "attn_q_norm.weight", dev, conv_bf16);
        L.attn_k_norm   = pool_.upload(gguf, p + "attn_k_norm.weight", dev, conv_bf16);
        if (msa_enabled_ && il < cfg_.n_layers) {
            L.idx_q_proj = pool_.upload(gguf, p + "indexer.q_proj.weight", dev, conv_bf16, false);
            L.idx_k_proj = pool_.upload(gguf, p + "indexer.k_proj.weight", dev, conv_bf16, false);
            L.idx_q_norm = pool_.upload(gguf, p + "indexer.q_norm.weight", dev, conv_bf16, false);
            L.idx_k_norm = pool_.upload(gguf, p + "indexer.k_norm.weight", dev, conv_bf16, false);
        }

        L.hc_attn_fn    = pool_.upload(gguf, p + "hc_attn_fn.weight",    dev, conv_bf16);
        L.hc_attn_base  = pool_.upload(gguf, p + "hc_attn_base.weight",  dev, conv_bf16);
        L.hc_attn_scale = pool_.upload(gguf, p + "hc_attn_scale.weight", dev, conv_bf16);
        L.hc_ffn_fn     = pool_.upload(gguf, p + "hc_ffn_fn.weight",     dev, conv_bf16);
        L.hc_ffn_base   = pool_.upload(gguf, p + "hc_ffn_base.weight",   dev, conv_bf16);
        L.hc_ffn_scale  = pool_.upload(gguf, p + "hc_ffn_scale.weight",  dev, conv_bf16);

        if (is_dense) {
            L.ffn_gate = pool_.upload(gguf, p + "ffn_gate.weight", dev, conv_bf16);
            L.ffn_up   = pool_.upload(gguf, p + "ffn_up.weight",   dev, conv_bf16);
            L.ffn_down = pool_.upload(gguf, p + "ffn_down.weight", dev, conv_bf16);
        } else {
            L.ffn_gate_inp    = pool_.upload(gguf, p + "ffn_gate_inp.weight",    dev, conv_bf16);
            L.ffn_exp_probs_b = pool_.upload(gguf, p + "exp_probs_b.bias",       dev, conv_bf16);
            if (expert_split_mode_) {
                L.ffn_gate_exps = pool_.upload_expert_slice(gguf, p + "ffn_gate_exps.weight", dev, 0, split_e_, conv_bf16);
                L.ffn_up_exps   = pool_.upload_expert_slice(gguf, p + "ffn_up_exps.weight",   dev, 0, split_e_, conv_bf16);
                L.ffn_down_exps = pool_.upload_expert_slice(gguf, p + "ffn_down_exps.weight", dev, 0, split_e_, conv_bf16);
            } else {
                L.ffn_gate_exps = pool_.upload(gguf, p + "ffn_gate_exps.weight", dev, conv_bf16);
                L.ffn_up_exps   = pool_.upload(gguf, p + "ffn_up_exps.weight",   dev, conv_bf16);
                L.ffn_down_exps = pool_.upload(gguf, p + "ffn_down_exps.weight", dev, conv_bf16);
            }
            L.ffn_gate_shexp  = pool_.upload(gguf, p + "ffn_gate_shexp.weight",  dev, conv_bf16);
            L.ffn_up_shexp    = pool_.upload(gguf, p + "ffn_up_shexp.weight",    dev, conv_bf16);
            L.ffn_down_shexp  = pool_.upload(gguf, p + "ffn_down_shexp.weight",  dev, conv_bf16);
        }
    };

    layers_.resize(cfg_.n_layers);
    k_caches_.resize(cfg_.n_layers, nullptr);
    v_caches_.resize(cfg_.n_layers, nullptr);
    if (msa_enabled_) ik_caches_.resize(cfg_.n_layers, nullptr);

    // Parallel weight upload across all active GPUs
    std::vector<std::thread> load_threads;
    std::vector<std::exception_ptr> load_errs(runtimes_.size(), nullptr);
    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        load_threads.emplace_back([&, gi]() {
            try {
                const int dev = runtimes_[gi].device;
                const bool conv_bf16 = use_f16_for_dev(dev);
                cuda_ok(cudaSetDevice(dev), "maxwell load setDevice");

                if (gi == embd_gi_) {
                    tok_embd_ = pool_.upload(gguf, "token_embd.weight", dev, conv_bf16);
                }
                if (gi == head_gi_) {
                    output_ = pool_.upload(gguf, "output.weight", dev, conv_bf16, false);
                    if (!output_.valid()) {
                        output_ = pool_.upload(gguf, "token_embd.weight", dev, conv_bf16);
                    }
                }
                const size_t final_hc_gi = expert_split_mode_ ? 0 : (runtimes_.size() - 1);
                if (gi == final_hc_gi) {
                    hc_head_fn_    = pool_.upload(gguf, "output_hc_fn.weight",   dev, conv_bf16);
                    hc_head_base_  = pool_.upload(gguf, "output_hc_base.weight", dev, conv_bf16);
                    hc_head_scale_ = pool_.upload(gguf, "output_hc_scale.weight",dev, conv_bf16);
                    output_norm_   = pool_.upload(gguf, "output_norm.weight",    dev, conv_bf16);
                }

                for (int il = runtimes_[gi].layer_start; il < runtimes_[gi].layer_end; ++il) {
                    load_layer_weights(il, dev, il < cfg_.n_dense_lead, layers_[il]);
                }

                if (expert_split_mode_ && gi == 1) {
                    // Upload remote expert slice [split_e_, n_expert) to GPU 1!
                    for (int il = cfg_.n_dense_lead; il < cfg_.n_layers; ++il) {
                        const std::string p = "blk." + std::to_string(il) + ".";
                        layers_[il].ffn_gate_exps_r = pool_.upload_expert_slice(gguf, p + "ffn_gate_exps.weight", dev, split_e_, cfg_.n_expert, conv_bf16);
                        layers_[il].ffn_up_exps_r   = pool_.upload_expert_slice(gguf, p + "ffn_up_exps.weight",   dev, split_e_, cfg_.n_expert, conv_bf16);
                        layers_[il].ffn_down_exps_r = pool_.upload_expert_slice(gguf, p + "ffn_down_exps.weight", dev, split_e_, cfg_.n_expert, conv_bf16);
                    }
                    if (will_load_mtp) {
                        const std::string p = "blk." + std::to_string(cfg_.n_layers) + ".";
                        mtp_.layer.ffn_gate_exps_r = pool_.upload_expert_slice(gguf, p + "ffn_gate_exps.weight", dev, split_e_, cfg_.n_expert, conv_bf16);
                        mtp_.layer.ffn_up_exps_r   = pool_.upload_expert_slice(gguf, p + "ffn_up_exps.weight",   dev, split_e_, cfg_.n_expert, conv_bf16);
                        mtp_.layer.ffn_down_exps_r = pool_.upload_expert_slice(gguf, p + "ffn_down_exps.weight", dev, split_e_, cfg_.n_expert, conv_bf16);
                    }
                }

                if (will_load_mtp && gi == mtp_gi_) {
                    const int il = cfg_.n_layers;
                    const std::string p = "blk." + std::to_string(il) + ".";
                    load_layer_weights(il, dev, false, mtp_.layer);
                    mtp_.eh_proj          = pool_.upload(gguf, p + "nextn.eh_proj.weight",       dev, conv_bf16);
                    mtp_.enorm            = pool_.upload(gguf, p + "nextn.enorm.weight",         dev, conv_bf16);
                    mtp_.hnorm            = pool_.upload(gguf, p + "nextn.hnorm.weight",         dev, conv_bf16);
                    mtp_.shared_head_norm = pool_.upload(gguf, p + "layer_output_norm.weight",   dev, conv_bf16);
                    mtp_.hc_head_fn       = pool_.upload(gguf, p + "nextn.hc_head_fn.weight",    dev, conv_bf16);
                    mtp_.hc_head_base     = pool_.upload(gguf, p + "nextn.hc_head_base.weight",  dev, conv_bf16);
                    mtp_.hc_head_scale    = pool_.upload(gguf, p + "nextn.hc_head_scale.weight", dev, conv_bf16);
                    if (!expert_split_mode_) {
                        if (embd_dev == dev) {
                            mtp_.tok_embd = tok_embd_;
                        } else {
                            mtp_.tok_embd = pool_.upload(gguf, "token_embd.weight", dev, conv_bf16);
                        }
                    }
                    mtp_.loaded = true;
                }

                cuda_ok(cudaDeviceSynchronize(), "maxwell load sync");
            } catch (...) {
                load_errs[gi] = std::current_exception();
            }
        });
    }
    for (auto & th : load_threads) th.join();
    for (auto & ep : load_errs) if (ep) std::rethrow_exception(ep);
    if (expert_split_mode_ && mtp_.loaded) {
        mtp_.tok_embd = tok_embd_; // zero-copy reuse of cold token_embd on GPU 1!
    }

    // Release staging BEFORE allocating KV caches and runtime buffers (saves 320+ MiB peak VRAM!)
    pool_.release_staging();

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const int dev = layer_dev[il];
        cuda_ok(cudaSetDevice(dev), "kv alloc setDevice");
        cuda_ok(cudaMalloc(&k_caches_[il], kv_bytes_per_layer), "cudaMalloc k_cache");
        cuda_ok(cudaMalloc(&v_caches_[il], kv_bytes_per_layer), "cudaMalloc v_cache");
        if (msa_enabled_ && layers_[il].idx_k_proj.valid()) {
            cuda_ok(cudaMalloc(&ik_caches_[il], ik_bytes_per_layer), "cudaMalloc ik_cache");
        }
    }
    if (mtp_.loaded) {
        cuda_ok(cudaSetDevice(mtp_dev), "mtp kv setDevice");
        cuda_ok(cudaMalloc(&k_cache_mtp_, kv_bytes_per_layer), "cudaMalloc k_cache_mtp");
        cuda_ok(cudaMalloc(&v_cache_mtp_, kv_bytes_per_layer), "cudaMalloc v_cache_mtp");
        cuda_ok(cudaMemset(k_cache_mtp_, 0, kv_bytes_per_layer), "memset k_cache_mtp");
        cuda_ok(cudaMemset(v_cache_mtp_, 0, kv_bytes_per_layer), "memset v_cache_mtp");
    }

    const int Tmax   = max_batch_;
    const int q_dim  = cfg_.n_head * cfg_.head_dim;
    const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        const int dev = rt.device;
        const bool is_es_worker = (expert_split_mode_ && gi == 1);

        cuda_ok(cudaSetDevice(dev), "rt setDevice");
        cuda_ok(cudaStreamCreate(&rt.stream), "cudaStreamCreate");
        cuda_ok(cudaEventCreateWithFlags(&rt.done_event, cudaEventDisableTiming), "cudaEventCreate");
        if (cublasCreate(&rt.cublas) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
        if (device_has_tensor_cores(dev)) cublasSetMathMode(rt.cublas, CUBLAS_TENSOR_OP_MATH);

        if (is_es_worker) {
            // Minimal worker buffers on GPU 1 (zero KV, zero attn/mHC buffers!)
            rt.d_x_norm  = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_embd);
            rt.d_sub_out = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_embd);
            rt.d_top_ids = dev_alloc<int32_t>(dev, static_cast<size_t>(Tmax) * cfg_.n_expert_used);
            rt.d_top_w   = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_expert_used);
            rt.d_tokens  = dev_alloc<int32_t>(dev, Tmax);
            rt.d_mtp_tok = dev_alloc<int32_t>(dev, Tmax);
            rt.d_step_id = dev_alloc<int32_t>(dev, 1);
            rt.scratch_bytes = 64ULL << 20;
            rt.d_scratch = dev_alloc<uint8_t>(dev, rt.scratch_bytes);
            continue;
        }

        const bool has_dense = (rt.layer_start < cfg_.n_dense_lead && rt.layer_end > 0);
        const int  max_ff    = has_dense ? std::max(cfg_.n_ff_dense, cfg_.n_ff_shexp) : cfg_.n_ff_shexp;

        rt.d_inpL     = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult * cfg_.n_embd);
        rt.d_inpL_alt = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult * cfg_.n_embd);
        rt.d_mixes    = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * 24);
        rt.d_post     = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult);
        rt.d_comb     = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult * cfg_.hc_mult);
        rt.d_x_norm   = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_embd);
        rt.d_q        = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * q_dim);
        rt.d_k        = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * kv_dim);
        rt.d_v        = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * kv_dim);
        rt.d_attn_out = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * q_dim);
        rt.d_sub_out  = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_embd);
        rt.d_ffn_g    = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * max_ff);
        rt.d_ffn_u    = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * max_ff);
        rt.d_router   = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_expert);
        rt.d_top_ids  = dev_alloc<int32_t>(dev, static_cast<size_t>(Tmax) * cfg_.n_expert_used);
        rt.d_top_w    = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_expert_used);
        rt.d_tokens   = dev_alloc<int32_t>(dev, Tmax);
        rt.d_pos      = dev_alloc<int32_t>(dev, Tmax);
        if (gi == head_gi_) {
            rt.d_logits = dev_alloc<float>(dev, static_cast<size_t>(2) * cfg_.n_vocab);
            rt.d_argmax = dev_alloc<int32_t>(dev, 2);
        }
        if (gi == mtp_gi_ && mtp_.loaded) {
            rt.d_mtp_e     = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_embd);
            rt.d_mtp_eh_in = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult * 2 * cfg_.n_embd);
            rt.d_mtp_inpL  = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult * cfg_.n_embd);
            rt.d_mtp_alt   = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.hc_mult * cfg_.n_embd);
            rt.d_mtp_tok   = dev_alloc<int32_t>(dev, Tmax);
            rt.d_mtp_pos   = dev_alloc<int32_t>(dev, Tmax);
        }
        if (expert_split_mode_ && gi == 0) {
            rt.d_remote_out = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.n_embd);
            rt.d_step_id    = dev_alloc<int32_t>(dev, 1);
            cuda_ok(cudaEventCreateWithFlags(&rt.router_done, cudaEventDisableTiming), "router_done event");
        }
        rt.scratch_bytes = 64ULL << 20;
        rt.d_scratch = dev_alloc<uint8_t>(dev, rt.scratch_bytes);
        if (msa_enabled_) {
            const int k_max = cfg_.idx_prefix_blks + cfg_.idx_local_blks + cfg_.idx_top_k;
            rt.d_iq         = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.idx_n_head * cfg_.idx_head_dim);
            rt.d_ik         = dev_alloc<float>(dev, static_cast<size_t>(Tmax) * cfg_.idx_head_dim);
            rt.d_msa_blocks = dev_alloc<int32_t>(dev, static_cast<size_t>(Tmax) * cfg_.idx_n_head * k_max);
            rt.d_msa_kcnt   = dev_alloc<int32_t>(dev, Tmax);
        }
    }

    if (expert_split_mode_) {
        const int n_moe_bb = cfg_.n_layers - cfg_.n_dense_lead;
        split_slot_count_  = n_moe_bb + 3; // [0..n_moe_bb-1]: backbone MoE, [n_moe_bb]: MTP MoE, [+1]: bb embd, [+2]: mtp embd
        const size_t sb = static_cast<size_t>(split_slot_count_) * sizeof(ExpertSplitHostSlot);
        cuda_ok(cudaHostAlloc(&h_split_slots_, sb, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc split_slots");
        std::memset(h_split_slots_, 0, sb);
        cuda_ok(cudaSetDevice(runtimes_[0].device), "getDevPtr0 setDevice");
        cuda_ok(cudaHostGetDevicePointer(&d_split_slots_0_, h_split_slots_, 0), "cudaHostGetDevicePointer0");
        cuda_ok(cudaSetDevice(runtimes_[1].device), "getDevPtr1 setDevice");
        cuda_ok(cudaHostGetDevicePointer(&d_split_slots_1_, h_split_slots_, 0), "cudaHostGetDevicePointer1");
        split_step_id_ = 0;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    char mode_buf[96] = "";
    if (expert_split_mode_) {
        std::snprintf(mode_buf, sizeof(mode_buf), ", expert-split:%d/%d(concurrent)", split_e_, cfg_.n_expert - split_e_);
    } else if (asym_mode_) {
        std::snprintf(mode_buf, sizeof(mode_buf), ", asym:head@GPU0,embd@GPU1");
    }
    std::printf("Loaded Maxwell-V1-Flash (%d backbone%s, ctx=%d, kv=%s%s, SoA=LDG.128%s) in %.2f s\n",
                cfg_.n_layers, mtp_.loaded ? " + blk.45 MTP" : "", cfg_.max_ctx, kv_cache_type_name(cfg_.kv_type),
                (msa_enabled_ ? (ik_q4_0 ? ", ik=Q4_0" : ", ik=F16") : ""),
                mode_buf, sec);
    for (const auto & rt : runtimes_) {
        cudaSetDevice(rt.device);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::printf("  GPU%d: layers [%d..%d) (%2d layers), %.2f GiB weights, VRAM used %.2f / %.2f GiB\n",
                    rt.device, rt.layer_start, rt.layer_end, rt.layer_end - rt.layer_start,
                    static_cast<double>(pool_.bytes_on_device(rt.device)) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(tb - fb) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(tb) / (1024.0 * 1024.0 * 1024.0));
    }
}

void MaxwellMoeModel::run_head_on_head_gpu(int head_T, bool run_argmax) {
    auto & rt = runtimes_[head_gi_];
    cuda_ok(cudaSetDevice(rt.device), "head setDevice");
    launch_linear(rt.cublas, output_, rt.d_x_norm, rt.d_logits, head_T, rt.d_scratch, rt.scratch_bytes, rt.stream);
    if (run_argmax) {
        launch_argmax_f32_batch(rt.d_logits, rt.d_argmax, cfg_.n_vocab, head_T, rt.stream);
    }
}

void MaxwellMoeModel::run_gpu_segment(size_t gi, int T, bool run_argmax, bool logits_all_t, int kv_len_max,
                                      bool msa_dense_fast, bool use_mapped_sync) {
    auto & rt = runtimes_[gi];
    cuda_ok(cudaSetDevice(rt.device), "segment setDevice");

    const int   hc_dim   = cfg_.hc_mult * cfg_.n_embd;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    static const bool prof_env = (std::getenv("ROOKERY_PROFILE") != nullptr && std::atoi(std::getenv("ROOKERY_PROFILE")) > 0);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool do_prof = prof_env && (cudaStreamIsCapturing(rt.stream, &cap_st) == cudaSuccess) && (cap_st == cudaStreamCaptureStatusNone);
    double p_embd = 0, p_mhc = 0, p_qkv = 0, p_qkkv = 0, p_attn = 0, p_wo = 0, p_dense = 0, p_rtr = 0, p_moe = 0, p_head = 0;
    auto p_mark = [&]() -> std::chrono::steady_clock::time_point {
        if (do_prof) cudaStreamSynchronize(rt.stream);
        return std::chrono::steady_clock::now();
    };
    auto p_add = [&](double & acc, std::chrono::steady_clock::time_point & tprev) {
        if (!do_prof) return;
        cudaStreamSynchronize(rt.stream);
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tprev).count();
        tprev = now;
    };
    auto pt = p_mark();
    const int n_moe_bb  = cfg_.n_layers - cfg_.n_dense_lead;
    const int slot_embd = n_moe_bb + 1;

    if (gi == 0) {
        if (expert_split_mode_ && use_mapped_sync) {
            auto * slots0 = static_cast<ExpertSplitHostSlot *>(d_split_slots_0_);
            es_wait_done_broadcast_hc_kernel<<<1, 256, 0, rt.stream>>>(
                &slots0[slot_embd], rt.d_step_id, rt.d_inpL, T, cfg_.n_embd, cfg_.hc_mult);
        } else if (asym_mode_ || expert_split_mode_) {
            // rt.d_x_norm already holds [T, n_embd] copied from GPU1 tok_embd lookup!
            const int n4 = cfg_.n_embd >> 2;
            broadcast_embd_hc_kernel<<<dim3((n4 + 255) / 256, T), 256, 0, rt.stream>>>(
                rt.d_x_norm, rt.d_inpL, cfg_.n_embd, cfg_.hc_mult);
        } else {
            launch_embedding_lookup(tok_embd_, rt.d_tokens, rt.d_inpL, cfg_.n_embd, cfg_.hc_mult, T, rt.stream);
        }
        p_add(p_embd, pt);
    }

    struct CudaOps {
        MaxwellMoeModel * self;
        DevRuntime *      rt;
        size_t            gi;
        int               hc_dim;
        float             kq_scale;
        int               kv_len_max;
        bool              msa_dense_fast;
        bool              use_mapped_sync;
        bool              do_prof;
        bool              attn_mixes_ready;
        double *          p_mhc;
        double *          p_qkv;
        double *          p_qkkv;
        double *          p_attn;
        double *          p_wo;
        double *          p_dense;
        double *          p_rtr;
        double *          p_moe;
        std::chrono::steady_clock::time_point * pt;

        void add_t(double * acc) {
            if (!do_prof) return;
            cudaStreamSynchronize(rt->stream);
            auto now = std::chrono::steady_clock::now();
            *acc += std::chrono::duration<double, std::milli>(now - *pt).count();
            *pt = now;
        }

        void mhc_pre_attn(int il, int T_cur) {
            const auto & L   = self->layers_[il];
            const auto & cfg = self->cfg_;
            if (!attn_mixes_ready) {
                launch_hc_flat_rmsnorm_mix(rt->d_inpL, L.hc_attn_fn, rt->d_mixes, hc_dim, 24, T_cur, cfg.rms_eps, rt->stream);
            }
            attn_mixes_ready = false;
            launch_hc_sinkhorn_pre_rmsnorm(
                rt->d_inpL, rt->d_mixes,
                static_cast<const float *>(L.hc_attn_scale.ptr),
                static_cast<const float *>(L.hc_attn_base.ptr),
                static_cast<const float *>(L.attn_norm.ptr),
                rt->d_post, rt->d_comb, rt->d_x_norm,
                cfg.n_embd, T_cur, cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_eps, rt->stream);
            add_t(p_mhc);
        }

        void attn_qkv_and_kv_write(int il, int T_cur) {
            const auto & L   = self->layers_[il];
            const auto & cfg = self->cfg_;
            if (T_cur < 16 &&
                (L.wq.dtype == DType::Q8_0 || is_kquant_dtype(L.wq.dtype)) &&
                (L.wk.dtype == DType::Q8_0 || is_kquant_dtype(L.wk.dtype)) &&
                (L.wv.dtype == DType::Q8_0 || is_kquant_dtype(L.wv.dtype))) {
                const DeviceTensor * ws[3] = {&L.wq, &L.wk, &L.wv};
                float *              ys[3] = {rt->d_q, rt->d_k, rt->d_v};
                if (!try_launch_linear_multi_sm60_h2(ws, ys, 3, rt->d_x_norm, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream)) {
                    launch_quantize_q8_1(rt->d_x_norm, rt->d_scratch, cfg.n_embd, T_cur, rt->stream);
                    launch_linear_multi_prequant(ws, ys, 3, rt->d_scratch, T_cur, rt->stream);
                }
            } else {
                launch_linear(rt->cublas, L.wq, rt->d_x_norm, rt->d_q, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
                launch_linear(rt->cublas, L.wk, rt->d_x_norm, rt->d_k, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
                launch_linear(rt->cublas, L.wv, rt->d_x_norm, rt->d_v, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
            }
            add_t(p_qkv);

            launch_maxwell_qk_norm_rope_kv_write(
                rt->d_q, rt->d_k, rt->d_v,
                static_cast<const float *>(L.attn_q_norm.ptr),
                static_cast<const float *>(L.attn_k_norm.ptr),
                self->k_caches_[il], self->v_caches_[il], cfg.kv_type,
                rt->d_pos, T_cur, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_freq_base, rt->stream);
            add_t(p_qkkv);
        }

        void attn_msa_or_dense(int il, int T_cur) {
            const auto & L   = self->layers_[il];
            const auto & cfg = self->cfg_;
            if (self->msa_enabled_ && L.idx_k_proj.valid() && self->ik_caches_[il] != nullptr) {
                const bool ik_q4_0 = (cfg.kv_type == KvCacheType::Q4_0);
                launch_linear(rt->cublas, L.idx_k_proj, rt->d_x_norm, rt->d_ik, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
                launch_qk_norm_rope_neox(rt->d_ik, static_cast<const float *>(L.idx_k_norm.ptr),
                                         rt->d_pos, T_cur, 1, cfg.idx_head_dim, cfg.rms_eps, cfg.rope_freq_base, rt->stream);
                if (ik_q4_0) {
                    launch_idx_k_write_q4_0(rt->d_ik, self->ik_caches_[il], rt->d_pos, T_cur, cfg.idx_head_dim, rt->stream);
                } else {
                    launch_idx_k_write_f16(rt->d_ik, self->ik_caches_[il], rt->d_pos, T_cur, cfg.idx_head_dim, rt->stream);
                }

                if (msa_dense_fast || (kv_len_max > 0 && kv_len_max <= cfg.idx_dense_prefix)) {
                    launch_gqa_attn(rt->d_q, self->k_caches_[il], self->v_caches_[il], cfg.kv_type,
                                    rt->d_pos, rt->d_attn_out, rt->d_scratch, T_cur, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                    kq_scale, rt->stream, rt->cublas, rt->scratch_bytes, kv_len_max);
                } else {
                    launch_linear(rt->cublas, L.idx_q_proj, rt->d_x_norm, rt->d_iq, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
                    launch_qk_norm_rope_neox(rt->d_iq, static_cast<const float *>(L.idx_q_norm.ptr),
                                             rt->d_pos, T_cur, cfg.idx_n_head, cfg.idx_head_dim, cfg.rms_eps, cfg.rope_freq_base, rt->stream);

                    const int k_max = cfg.idx_prefix_blks + cfg.idx_local_blks + cfg.idx_top_k;
                    launch_msa_indexer_topk(
                        rt->d_iq, self->ik_caches_[il], ik_q4_0, rt->d_pos, rt->d_msa_blocks, rt->d_msa_kcnt, rt->d_scratch,
                        T_cur, cfg.max_ctx, cfg.idx_n_head, cfg.idx_blk_size, cfg.idx_prefix_blks, cfg.idx_local_blks,
                        k_max, cfg.idx_dense_prefix, rt->stream);

                    launch_gqa_attn_msa(
                        rt->d_q, self->k_caches_[il], self->v_caches_[il], cfg.kv_type,
                        rt->d_pos, rt->d_msa_blocks, rt->d_msa_kcnt,
                        rt->d_attn_out, rt->d_scratch, T_cur, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                        cfg.idx_blk_size, k_max, kq_scale, rt->stream);
                }
            } else {
                launch_gqa_attn(rt->d_q, self->k_caches_[il], self->v_caches_[il], cfg.kv_type,
                                rt->d_pos, rt->d_attn_out, rt->d_scratch, T_cur, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                kq_scale, rt->stream, rt->cublas, rt->scratch_bytes, kv_len_max);
            }
            add_t(p_attn);
        }

        void attn_wo(int il, int T_cur) {
            const auto & L = self->layers_[il];
            launch_linear(rt->cublas, L.wo, rt->d_attn_out, rt->d_sub_out, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
            add_t(p_wo);
        }

        void mhc_post_attn_pre_ffn(int il, int T_cur) {
            const auto & L   = self->layers_[il];
            const auto & cfg = self->cfg_;
            if (L.hc_ffn_fn.dtype == DType::BF16 || L.hc_ffn_fn.dtype == DType::F16) {
                launch_hc_post_flat_rmsnorm_mix(
                    rt->d_sub_out, rt->d_inpL, rt->d_post, rt->d_comb, rt->d_inpL_alt,
                    L.hc_ffn_fn, rt->d_mixes, cfg.n_embd, 24, T_cur, cfg.rms_eps, rt->stream);
            } else {
                launch_hc_post(rt->d_sub_out, rt->d_inpL, rt->d_post, rt->d_comb, rt->d_inpL_alt, cfg.n_embd, T_cur, rt->stream);
                launch_hc_flat_rmsnorm_mix(rt->d_inpL_alt, L.hc_ffn_fn, rt->d_mixes, hc_dim, 24, T_cur, cfg.rms_eps, rt->stream);
            }
            launch_hc_sinkhorn_pre_rmsnorm(
                rt->d_inpL_alt, rt->d_mixes,
                static_cast<const float *>(L.hc_ffn_scale.ptr),
                static_cast<const float *>(L.hc_ffn_base.ptr),
                static_cast<const float *>(L.ffn_norm.ptr),
                rt->d_post, rt->d_comb, rt->d_x_norm,
                cfg.n_embd, T_cur, cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_eps, rt->stream);
            add_t(p_mhc);
        }

        void dense_ffn(int il, int T_cur) {
            const auto & L   = self->layers_[il];
            const auto & cfg = self->cfg_;
            if (T_cur < 16 &&
                (L.ffn_gate.dtype == DType::Q8_0 || is_kquant_dtype(L.ffn_gate.dtype)) &&
                (L.ffn_up.dtype   == DType::Q8_0 || is_kquant_dtype(L.ffn_up.dtype))) {
                const DeviceTensor * ws[2] = {&L.ffn_gate, &L.ffn_up};
                float *              ys[2] = {rt->d_ffn_g, rt->d_ffn_u};
                if (!try_launch_linear_multi_sm60_h2(ws, ys, 2, rt->d_x_norm, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream)) {
                    launch_quantize_q8_1(rt->d_x_norm, rt->d_scratch, cfg.n_embd, T_cur, rt->stream);
                    launch_linear_multi_prequant(ws, ys, 2, rt->d_scratch, T_cur, rt->stream);
                }
            } else {
                launch_linear(rt->cublas, L.ffn_gate, rt->d_x_norm, rt->d_ffn_g, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
                launch_linear(rt->cublas, L.ffn_up,   rt->d_x_norm, rt->d_ffn_u, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
            }
            launch_silu_mul(rt->d_ffn_g, rt->d_ffn_u, rt->d_ffn_g, static_cast<int64_t>(T_cur) * cfg.n_ff_dense, rt->stream);
            launch_linear(rt->cublas, L.ffn_down, rt->d_ffn_g, rt->d_sub_out, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
            add_t(p_dense);
        }

        void moe_ffn(int il, int T_cur) {
            const auto & L   = self->layers_[il];
            const auto & cfg = self->cfg_;
            launch_linear(rt->cublas, L.ffn_gate_inp, rt->d_x_norm, rt->d_router, T_cur, rt->d_scratch, rt->scratch_bytes, rt->stream);
            launch_moe_route_sigmoid(
                rt->d_router, static_cast<const float *>(L.ffn_exp_probs_b.ptr),
                rt->d_top_ids, rt->d_top_w,
                T_cur, cfg.n_expert, cfg.n_expert_used, cfg.expert_weights_norm, cfg.expert_weights_scale, rt->stream);
            add_t(p_rtr);
            const bool use_q8_moe =
                (L.ffn_gate_exps.dtype == DType::Q8_0 && L.ffn_up_exps.dtype == DType::Q8_0 &&
                 L.ffn_down_exps.dtype == DType::Q8_0 && L.ffn_gate_shexp.dtype == DType::Q8_0 &&
                 L.ffn_up_shexp.dtype  == DType::Q8_0 && L.ffn_down_shexp.dtype == DType::Q8_0);
            if (self->expert_split_mode_ && gi == 0) {
                const int slot_idx = il - cfg.n_dense_lead;
                if (use_mapped_sync) {
                    auto * slots0 = static_cast<ExpertSplitHostSlot *>(self->d_split_slots_0_);
                    es_send_go_kernel<<<1, 256, 0, rt->stream>>>(
                        rt->d_x_norm, rt->d_top_ids, rt->d_top_w,
                        &slots0[slot_idx], rt->d_step_id, T_cur, cfg.n_embd, cfg.n_expert_used);
                    if (!try_launch_moe_q3k_q4k_fast(
                            rt->cublas,
                            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                            L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                            rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_sub_out,
                            rt->d_scratch, rt->scratch_bytes, T_cur, cfg.n_expert_used, 0.0f, 0.0f, rt->stream,
                            0, self->split_e_, true)) {
                        throw std::runtime_error("expert_split_mode: GPU0 fast MoE kernel rejected");
                    }
                    es_wait_done_add_kernel<<<1, 256, 0, rt->stream>>>(
                        &slots0[slot_idx], rt->d_step_id, rt->d_sub_out, T_cur, cfg.n_embd);
                } else {
                    auto & rt1 = self->runtimes_[1];
                    const DeviceTensor empty_dt;
                    const int n4 = (T_cur * cfg.n_embd) >> 2;
                    const bool use_f16_peer = (T_cur >= 16);
                    if (use_f16_peer) {
                        es_f32_to_f16_kernel<<<(n4 + 255) / 256, 256, 0, rt->stream>>>(
                            rt->d_x_norm, reinterpret_cast<__half *>(rt->d_remote_out), n4);
                    }
                    cuda_ok(cudaEventRecord(rt->router_done, rt->stream), "es router_done");

                    cuda_ok(cudaSetDevice(rt1.device), "es prefill gpu1");
                    cuda_ok(cudaStreamWaitEvent(rt1.stream, rt->router_done, 0), "es wait router");
                    if (use_f16_peer) {
                        cuda_ok(cudaMemcpyPeerAsync(rt1.d_sub_out, rt1.device, rt->d_remote_out, rt->device,
                                                    static_cast<size_t>(T_cur) * cfg.n_embd * sizeof(__half), rt1.stream), "es peer x16");
                        es_f16_to_f32_kernel<<<(n4 + 255) / 256, 256, 0, rt1.stream>>>(
                            reinterpret_cast<const __half *>(rt1.d_sub_out), rt1.d_x_norm, n4);
                    } else {
                        cuda_ok(cudaMemcpyPeerAsync(rt1.d_x_norm, rt1.device, rt->d_x_norm, rt->device,
                                                    static_cast<size_t>(T_cur) * cfg.n_embd * sizeof(float), rt1.stream), "es peer x");
                    }
                    cuda_ok(cudaMemcpyPeerAsync(rt1.d_top_ids, rt1.device, rt->d_top_ids, rt->device,
                                                static_cast<size_t>(T_cur) * cfg.n_expert_used * sizeof(int32_t), rt1.stream), "es peer ids");
                    cuda_ok(cudaMemcpyPeerAsync(rt1.d_top_w, rt1.device, rt->d_top_w, rt->device,
                                                static_cast<size_t>(T_cur) * cfg.n_expert_used * sizeof(float), rt1.stream), "es peer w");
                    if (!try_launch_moe_q3k_q4k_fast(
                            rt1.cublas,
                            L.ffn_gate_exps_r, L.ffn_up_exps_r, L.ffn_down_exps_r,
                            empty_dt, empty_dt, empty_dt,
                            rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, rt1.d_sub_out,
                            rt1.d_scratch, rt1.scratch_bytes, T_cur, cfg.n_expert_used, 0.0f, 0.0f, rt1.stream,
                            self->split_e_, cfg.n_expert, false)) {
                        throw std::runtime_error("expert_split_mode: GPU1 fast MoE kernel rejected");
                    }
                    if (use_f16_peer) {
                        es_f32_to_f16_kernel<<<(n4 + 255) / 256, 256, 0, rt1.stream>>>(
                            rt1.d_sub_out, reinterpret_cast<__half *>(rt1.d_x_norm), n4);
                        cuda_ok(cudaMemcpyPeerAsync(rt->d_remote_out, rt->device, rt1.d_x_norm, rt1.device,
                                                    static_cast<size_t>(T_cur) * cfg.n_embd * sizeof(__half), rt1.stream), "es peer y16");
                    } else {
                        cuda_ok(cudaMemcpyPeerAsync(rt->d_remote_out, rt->device, rt1.d_sub_out, rt1.device,
                                                    static_cast<size_t>(T_cur) * cfg.n_embd * sizeof(float), rt1.stream), "es peer y");
                    }
                    cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "es gpu1 done");

                    cuda_ok(cudaSetDevice(rt->device), "es prefill gpu0");
                    if (!try_launch_moe_q3k_q4k_fast(
                            rt->cublas,
                            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                            L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                            rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_sub_out,
                            rt->d_scratch, rt->scratch_bytes, T_cur, cfg.n_expert_used, 0.0f, 0.0f, rt->stream,
                            0, self->split_e_, true)) {
                        throw std::runtime_error("expert_split_mode: GPU0 fast MoE kernel rejected");
                    }
                    cuda_ok(cudaStreamWaitEvent(rt->stream, rt1.done_event, 0), "es wait gpu1");
                    if (use_f16_peer) {
                        es_add_f16_vec_kernel<<<(n4 + 255) / 256, 256, 0, rt->stream>>>(
                            rt->d_sub_out, reinterpret_cast<const __half *>(rt->d_remote_out), n4);
                    } else {
                        es_add_vec_kernel<<<(n4 + 255) / 256, 256, 0, rt->stream>>>(rt->d_sub_out, rt->d_remote_out, n4);
                    }
                }
            } else if (use_q8_moe) {
                launch_moe_ffn_q8_0_with_shared(
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                    L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                    rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_sub_out,
                    rt->d_scratch, T_cur, cfg.n_expert_used, rt->stream);
            } else {
                launch_moe_ffn_kquant_with_shared(
                    rt->cublas,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                    L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                    rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_sub_out,
                    rt->d_scratch, rt->scratch_bytes, T_cur, cfg.n_expert_used, 0.0f, 0.0f, rt->stream);
            }
            add_t(p_moe);
        }

        void mhc_post_ffn(int il, int T_cur, bool layer_hooked) {
            const auto & cfg = self->cfg_;
            if (!layer_hooked && (il + 1 < rt->layer_end) &&
                (self->layers_[il + 1].hc_attn_fn.dtype == DType::BF16 || self->layers_[il + 1].hc_attn_fn.dtype == DType::F16)) {
                launch_hc_post_flat_rmsnorm_mix(
                    rt->d_sub_out, rt->d_inpL_alt, rt->d_post, rt->d_comb, rt->d_inpL,
                    self->layers_[il + 1].hc_attn_fn, rt->d_mixes, cfg.n_embd, 24, T_cur, cfg.rms_eps, rt->stream);
                attn_mixes_ready = true;
            } else {
                launch_hc_post(rt->d_sub_out, rt->d_inpL_alt, rt->d_post, rt->d_comb, rt->d_inpL, cfg.n_embd, T_cur, rt->stream);
            }
            add_t(p_mhc);
        }

        void invoke_layer_hook(int il, int T_cur, LayerHook * hook) {
            hook->on_post_layer(il, rt->device, rt->d_inpL, T_cur, self->cfg_.n_embd, self->cfg_.hc_mult, rt->stream);
        }
    };

    CudaOps ops{this, &rt, gi, hc_dim, kq_scale, kv_len_max, msa_dense_fast, use_mapped_sync,
                do_prof, false, &p_mhc, &p_qkv, &p_qkkv, &p_attn, &p_wo, &p_dense, &p_rtr, &p_moe, &pt};
    run_maxwell_layers(ops, cfg_, hook_, rt.layer_start, rt.layer_end, T);

    // Final head collapse on last active layer GPU; if head_gi_ == gi, also run output_ + argmax here!
    const size_t final_hc_gi = expert_split_mode_ ? 0 : (runtimes_.size() - 1);
    if (gi == final_hc_gi) {
        const int   head_T    = logits_all_t ? T : 1;
        const float * head_in = logits_all_t ? rt.d_inpL : (rt.d_inpL + static_cast<size_t>(T - 1) * hc_dim);

        launch_hc_flat_rmsnorm_mix(head_in, hc_head_fn_, rt.d_mixes, hc_dim, 4, head_T, cfg_.rms_eps, rt.stream);
        launch_hc_head_rmsnorm(
            head_in, rt.d_mixes,
            static_cast<const float *>(hc_head_scale_.ptr),
            static_cast<const float *>(hc_head_base_.ptr),
            static_cast<const float *>(output_norm_.ptr),
            rt.d_x_norm, cfg_.n_embd, head_T, cfg_.hc_eps, cfg_.rms_eps, rt.stream);

        if (head_gi_ == gi) {
            launch_linear(rt.cublas, output_, rt.d_x_norm, rt.d_logits, head_T, rt.d_scratch, rt.scratch_bytes, rt.stream);
            if (run_argmax) {
                launch_argmax_f32_batch(rt.d_logits, rt.d_argmax, cfg_.n_vocab, head_T, rt.stream);
            }
        }
        p_add(p_head, pt);
    }

    if (do_prof) {
        const double tot = p_embd + p_mhc + p_qkv + p_qkkv + p_attn + p_wo + p_dense + p_rtr + p_moe + p_head;
        std::printf("[PROF GPU%d T=%d L=%d..%d] tot=%.2fms | embd=%.2f mHC=%.2f qkv=%.2f qkkv=%.2f attn=%.2f wo=%.2f dense=%.2f rtr=%.2f moe=%.2f head=%.2f\n",
                    rt.device, T, rt.layer_start, rt.layer_end, tot,
                    p_embd, p_mhc, p_qkv, p_qkkv, p_attn, p_wo, p_dense, p_rtr, p_moe, p_head);
    }
}

void MaxwellMoeModel::capture_es_worker_graph(int T, bool is_mtp) {
    auto & rt1 = runtimes_[1];
    cuda_ok(cudaSetDevice(rt1.device), "cap es worker setDevice");
    auto * slots1 = static_cast<ExpertSplitHostSlot *>(d_split_slots_1_);
    const int n_moe_bb      = cfg_.n_layers - cfg_.n_dense_lead;
    const int slot_mtp_moe  = n_moe_bb;
    const int slot_bb_embd  = n_moe_bb + 1;
    const int slot_mtp_embd = n_moe_bb + 2;
    const DeviceTensor empty_dt;

    cuda_ok(cudaStreamBeginCapture(rt1.stream, cudaStreamCaptureModeThreadLocal), "begin cap es worker");
    if (!is_mtp) {
        // 1. Cold token_embd lookup -> mapped host slot_bb_embd
        launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_x_norm, cfg_.n_embd, 1, T, rt1.stream);
        es_send_done_kernel<<<1, 256, 0, rt1.stream>>>(
            rt1.d_x_norm, &slots1[slot_bb_embd], rt1.d_step_id, T, cfg_.n_embd);

        // 2. All 42 backbone MoE layers [split_e_, n_expert)
        for (int il = cfg_.n_dense_lead; il < cfg_.n_layers; ++il) {
            const int slot_idx = il - cfg_.n_dense_lead;
            const auto & L = layers_[il];
            es_wait_go_copy_kernel<<<1, 256, 0, rt1.stream>>>(
                &slots1[slot_idx], rt1.d_step_id, rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w,
                T, cfg_.n_embd, cfg_.n_expert_used);
            if (!try_launch_moe_q3k_q4k_fast(
                    rt1.cublas,
                    L.ffn_gate_exps_r, L.ffn_up_exps_r, L.ffn_down_exps_r,
                    empty_dt, empty_dt, empty_dt,
                    rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, rt1.d_sub_out,
                    rt1.d_scratch, rt1.scratch_bytes, T, cfg_.n_expert_used, 0.0f, 0.0f, rt1.stream,
                    split_e_, cfg_.n_expert, false)) {
                throw std::runtime_error("capture_es_worker_graph: GPU1 MoE rejected");
            }
            es_send_done_kernel<<<1, 256, 0, rt1.stream>>>(
                rt1.d_sub_out, &slots1[slot_idx], rt1.d_step_id, T, cfg_.n_embd);
        }
    } else {
        // 1. MTP token_embd lookup -> mapped host slot_mtp_embd
        launch_embedding_lookup(mtp_.tok_embd, rt1.d_mtp_tok, rt1.d_x_norm, cfg_.n_embd, 1, T, rt1.stream);
        es_send_done_kernel<<<1, 256, 0, rt1.stream>>>(
            rt1.d_x_norm, &slots1[slot_mtp_embd], rt1.d_step_id, T, cfg_.n_embd);

        // 2. blk.45 MTP MoE [split_e_, n_expert)
        const auto & L = mtp_.layer;
        es_wait_go_copy_kernel<<<1, 256, 0, rt1.stream>>>(
            &slots1[slot_mtp_moe], rt1.d_step_id, rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w,
            T, cfg_.n_embd, cfg_.n_expert_used);
        if (!try_launch_moe_q3k_q4k_fast(
                rt1.cublas,
                L.ffn_gate_exps_r, L.ffn_up_exps_r, L.ffn_down_exps_r,
                empty_dt, empty_dt, empty_dt,
                rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, rt1.d_sub_out,
                rt1.d_scratch, rt1.scratch_bytes, T, cfg_.n_expert_used, 0.0f, 0.0f, rt1.stream,
                split_e_, cfg_.n_expert, false)) {
            throw std::runtime_error("capture_es_worker_graph: GPU1 MTP MoE rejected");
        }
        es_send_done_kernel<<<1, 256, 0, rt1.stream>>>(
            rt1.d_sub_out, &slots1[slot_mtp_moe], rt1.d_step_id, T, cfg_.n_embd);
    }

    cudaGraph_t g = nullptr;
    cuda_ok(cudaStreamEndCapture(rt1.stream, &g), "end cap es worker");
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "inst es worker");
    cudaGraphDestroy(g);
    if (!is_mtp) {
        if (T == 1) graph_es_worker_t1_ = exec;
        else        graph_es_worker_t2_ = exec;
    } else {
        if (T == 1) graph_es_mtp_w_t1_ = exec;
        else        graph_es_mtp_w_t2_ = exec;
    }
}

void MaxwellMoeModel::capture_decode_graphs(int T) {
    if (expert_split_mode_) {
        // 1. GPU 1 single worker graph (embd + all 42 MoE layers)
        capture_es_worker_graph(T, false);

        // 2. GPU 0 single main graph (all 45 layers + head + output + argmax!)
        auto & rt0 = runtimes_[0];
        cuda_ok(cudaSetDevice(rt0.device), "cap es0 setDevice");
        cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeThreadLocal), "begin cap es0");
        run_gpu_segment(0, T, true, T == 2, 0, false, true);
        cudaGraph_t graph = nullptr;
        cuda_ok(cudaStreamEndCapture(rt0.stream, &graph), "end cap es0");
        cudaGraphExec_t exec = nullptr;
        cuda_ok(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst es0");
        cudaGraphDestroy(graph);
        if (T == 1) rt0.decode_graph_t1 = exec;
        else        rt0.decode_graph_t2 = exec;

        if (msa_enabled_) {
            cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeThreadLocal), "begin cap es0 dense");
            run_gpu_segment(0, T, true, T == 2, 0, true, true);
            cudaGraph_t gd = nullptr;
            cuda_ok(cudaStreamEndCapture(rt0.stream, &gd), "end cap es0 dense");
            cudaGraphExec_t ed = nullptr;
            cuda_ok(cudaGraphInstantiate(&ed, gd, nullptr, nullptr, 0), "inst es0 dense");
            cudaGraphDestroy(gd);
            if (T == 1) rt0.decode_graph_t1_dense = ed;
            else        rt0.decode_graph_t2_dense = ed;
        }

        if (mtp_.loaded) {
            capture_es_worker_graph(T, true);
            cuda_ok(cudaSetDevice(rt0.device), "cap es mtp setDevice");
            cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeThreadLocal), "begin cap es mtp");
            run_mtp_body_on_last_gpu(rt0.d_inpL, T, 0, true);
            cudaGraph_t gm = nullptr;
            cuda_ok(cudaStreamEndCapture(rt0.stream, &gm), "end cap es mtp");
            cudaGraphExec_t em = nullptr;
            cuda_ok(cudaGraphInstantiate(&em, gm, nullptr, nullptr, 0), "inst es mtp");
            cudaGraphDestroy(gm);
            if (T == 1) graph_mtp_t1_ = em;
            else        graph_mtp_t2_ = em;
        }

        if (T == 1) graphs_t1_ready_ = true;
        else        graphs_t2_ready_ = true;
        return;
    }

    if (asym_mode_) {
        // 1. Cold token_embd lookup on GPU 1 (outputs [T, n_embd] into rt1.d_x_norm)
        auto & rt_e = runtimes_[embd_gi_];
        cuda_ok(cudaSetDevice(rt_e.device), "cap embd setDevice");
        cuda_ok(cudaStreamBeginCapture(rt_e.stream, cudaStreamCaptureModeGlobal), "begin cap embd");
        launch_embedding_lookup(tok_embd_, rt_e.d_tokens, rt_e.d_x_norm, cfg_.n_embd, 1, T, rt_e.stream);
        cudaGraph_t ge = nullptr;
        cuda_ok(cudaStreamEndCapture(rt_e.stream, &ge), "end cap embd");
        cudaGraphExec_t ee = nullptr;
        cuda_ok(cudaGraphInstantiate(&ee, ge, nullptr, nullptr, 0), "inst embd");
        cudaGraphDestroy(ge);
        if (T == 1) graph_embd_t1_ = ee; else graph_embd_t2_ = ee;
    }

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        cuda_ok(cudaSetDevice(rt.device), "capture setDevice");
        cuda_ok(cudaStreamBeginCapture(rt.stream, cudaStreamCaptureModeGlobal), "begin capture");
        run_gpu_segment(gi, T, true, T == 2, 0, false, false);
        cudaGraph_t graph = nullptr;
        cuda_ok(cudaStreamEndCapture(rt.stream, &graph), "end capture");
        cudaGraphExec_t exec = nullptr;
        cuda_ok(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        cudaGraphDestroy(graph);
        if (T == 1) rt.decode_graph_t1 = exec;
        else        rt.decode_graph_t2 = exec;

        if (msa_enabled_) {
            cuda_ok(cudaStreamBeginCapture(rt.stream, cudaStreamCaptureModeGlobal), "begin capture dense");
            run_gpu_segment(gi, T, true, T == 2, 0, true, false);
            cudaGraph_t gd = nullptr;
            cuda_ok(cudaStreamEndCapture(rt.stream, &gd), "end capture dense");
            cudaGraphExec_t ed = nullptr;
            cuda_ok(cudaGraphInstantiate(&ed, gd, nullptr, nullptr, 0), "instantiate graph dense");
            cudaGraphDestroy(gd);
            if (T == 1) rt.decode_graph_t1_dense = ed;
            else        rt.decode_graph_t2_dense = ed;
        }
    }

    if (asym_mode_) {
        // Hot output_ + argmax on GPU 0
        auto & rt_h = runtimes_[head_gi_];
        cuda_ok(cudaSetDevice(rt_h.device), "cap head setDevice");
        cuda_ok(cudaStreamBeginCapture(rt_h.stream, cudaStreamCaptureModeGlobal), "begin cap head");
        run_head_on_head_gpu(T, true);
        cudaGraph_t gh = nullptr;
        cuda_ok(cudaStreamEndCapture(rt_h.stream, &gh), "end cap head");
        cudaGraphExec_t eh = nullptr;
        cuda_ok(cudaGraphInstantiate(&eh, gh, nullptr, nullptr, 0), "inst head");
        cudaGraphDestroy(gh);
        if (T == 1) graph_head_t1_ = eh; else graph_head_t2_ = eh;
    }

    if (mtp_.loaded) {
        auto & rt_m = runtimes_[mtp_gi_];
        cuda_ok(cudaSetDevice(rt_m.device), "cap mtp setDevice");
        cuda_ok(cudaStreamBeginCapture(rt_m.stream, cudaStreamCaptureModeGlobal), "begin cap mtp");
        run_mtp_body_on_last_gpu(rt_m.d_inpL, T, 0, false);
        cudaGraph_t gm = nullptr;
        cuda_ok(cudaStreamEndCapture(rt_m.stream, &gm), "end cap mtp");
        cudaGraphExec_t em = nullptr;
        cuda_ok(cudaGraphInstantiate(&em, gm, nullptr, nullptr, 0), "inst mtp");
        cudaGraphDestroy(gm);
        if (T == 1) graph_mtp_t1_ = em; else graph_mtp_t2_ = em;
    }

    if (T == 1) graphs_t1_ready_ = true;
    else        graphs_t2_ready_ = true;
}

void MaxwellMoeModel::forward(const std::vector<int32_t> & tokens,
                              const std::vector<int32_t> & positions,
                              std::vector<float> & out_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T <= 0 || T > max_batch_ || positions.size() != tokens.size()) {
        throw std::runtime_error("MaxwellMoeModel::forward invalid batch size");
    }

    const int hc_dim = cfg_.hc_mult * cfg_.n_embd;
    int kv_len_max = 0;
    for (int32_t p : positions) if (p + 1 > kv_len_max) kv_len_max = p + 1;

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        cuda_ok(cudaSetDevice(rt.device), "forward setDevice");
        if (rt.d_pos) {
            cuda_ok(cudaMemcpyAsync(rt.d_pos, positions.data(), T * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, rt.stream), "copy pos");
        }
        if (gi == embd_gi_) {
            cuda_ok(cudaMemcpyAsync(rt.d_tokens, tokens.data(), T * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, rt.stream), "copy tokens");
        }
    }

    if (asym_mode_ || expert_split_mode_) {
        auto & rt_e = runtimes_[embd_gi_];
        auto & rt_0 = runtimes_[0];
        cuda_ok(cudaSetDevice(rt_e.device), "fwd embd setDevice");
        launch_embedding_lookup(tok_embd_, rt_e.d_tokens, rt_e.d_x_norm, cfg_.n_embd, 1, T, rt_e.stream);
        cuda_ok(cudaEventRecord(rt_e.done_event, rt_e.stream), "fwd embd event");
        cuda_ok(cudaSetDevice(rt_0.device), "fwd wait embd");
        cuda_ok(cudaStreamWaitEvent(rt_0.stream, rt_e.done_event, 0), "fwd wait embd ev");
        cuda_ok(cudaMemcpyPeerAsync(rt_0.d_x_norm, rt_0.device, rt_e.d_x_norm, rt_e.device,
                                    static_cast<size_t>(T) * cfg_.n_embd * sizeof(float), rt_0.stream), "fwd embd peer");
    }

    if (expert_split_mode_) {
        run_gpu_segment(0, T, false, false, kv_len_max, false, false);
    } else {
        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            if (gi > 0) {
                auto & src_rt = runtimes_[gi - 1];
                const size_t act_bytes = static_cast<size_t>(T) * hc_dim * sizeof(float);
                cuda_ok(cudaSetDevice(src_rt.device), "record src setDevice");
                cuda_ok(cudaEventRecord(src_rt.done_event, src_rt.stream), "eventRecord");
                cuda_ok(cudaSetDevice(rt.device), "wait dst setDevice");
                cuda_ok(cudaStreamWaitEvent(rt.stream, src_rt.done_event, 0), "streamWaitEvent");
                cuda_ok(cudaMemcpyPeerAsync(rt.d_inpL, rt.device, src_rt.d_inpL, src_rt.device,
                                            act_bytes, rt.stream), "peer transfer");
            }
            run_gpu_segment(gi, T, false, false, kv_len_max, false, false);
        }
    }

    if (asym_mode_) {
        auto & last_rt = runtimes_.back();
        auto & head_rt = runtimes_[head_gi_];
        cuda_ok(cudaSetDevice(last_rt.device), "fwd head src");
        cuda_ok(cudaEventRecord(last_rt.done_event, last_rt.stream), "fwd head ev");
        cuda_ok(cudaSetDevice(head_rt.device), "fwd head dst");
        cuda_ok(cudaStreamWaitEvent(head_rt.stream, last_rt.done_event, 0), "fwd head wait");
        cuda_ok(cudaMemcpyPeerAsync(head_rt.d_x_norm, head_rt.device, last_rt.d_x_norm, last_rt.device,
                                    static_cast<size_t>(cfg_.n_embd) * sizeof(float), head_rt.stream), "fwd head peer");
        run_head_on_head_gpu(1, false);
    }

    auto & head_rt = runtimes_[head_gi_];
    cuda_ok(cudaSetDevice(head_rt.device), "logits setDevice");
    out_logits.resize(cfg_.n_vocab);
    cuda_ok(cudaMemcpyAsync(out_logits.data(), head_rt.d_logits, cfg_.n_vocab * sizeof(float),
                            cudaMemcpyDeviceToHost, head_rt.stream), "copy logits");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "final sync");
}

int32_t MaxwellMoeModel::forward_decode_greedy(int32_t token, int32_t pos) {
    const int hc_dim = cfg_.hc_mult * cfg_.n_embd;

    if (use_cuda_graphs_ && !graphs_t1_ready_) {
        capture_decode_graphs(1);
    }

    if (expert_split_mode_) {
        auto & rt0 = runtimes_[0];
        auto & rt1 = runtimes_[1];
        const bool use_dense_g = msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix) && (rt0.decode_graph_t1_dense != nullptr);
        cudaGraphExec_t gexec0 = use_dense_g ? rt0.decode_graph_t1_dense : rt0.decode_graph_t1;
        if (use_cuda_graphs_ && gexec0 && graph_es_worker_t1_) {
            const int32_t sid = ++split_step_id_;
            cuda_ok(cudaSetDevice(rt1.device), "es t1 gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es tok");
            cuda_ok(cudaMemcpyAsync(rt1.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es sid1");
            cuda_ok(cudaGraphLaunch(graph_es_worker_t1_, rt1.stream), "es launch w1");

            cuda_ok(cudaSetDevice(rt0.device), "es t1 gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es pos");
            cuda_ok(cudaMemcpyAsync(rt0.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es sid0");
            cuda_ok(cudaGraphLaunch(gexec0, rt0.stream), "es launch g0");
        } else {
            cuda_ok(cudaSetDevice(rt1.device), "es ng t1 gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es tok");
            launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_x_norm, cfg_.n_embd, 1, 1, rt1.stream);
            cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "es ng embd ev");
            cuda_ok(cudaSetDevice(rt0.device), "es ng t1 gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es pos");
            cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "es ng wait embd");
            cuda_ok(cudaMemcpyPeerAsync(rt0.d_x_norm, rt0.device, rt1.d_x_norm, rt1.device,
                                        static_cast<size_t>(cfg_.n_embd) * sizeof(float), rt0.stream), "es ng embd peer");
            run_gpu_segment(0, 1, true, false, pos + 1, msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix), false);
        }
        int32_t next_tok = 0;
        cuda_ok(cudaSetDevice(rt0.device), "es argmax D2H");
        cuda_ok(cudaMemcpyAsync(&next_tok, rt0.d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, rt0.stream), "es argmax");
        cuda_ok(cudaStreamSynchronize(rt0.stream), "es decode sync");
        return next_tok;
    }

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        cuda_ok(cudaSetDevice(rt.device), "decode setDevice");
        cuda_ok(cudaMemcpyAsync(rt.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "pos");
        if (gi == embd_gi_) {
            cuda_ok(cudaMemcpyAsync(rt.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "tok");
        }
    }

    if (asym_mode_) {
        auto & rt_e = runtimes_[embd_gi_];
        auto & rt_0 = runtimes_[0];
        cuda_ok(cudaSetDevice(rt_e.device), "dec embd setDevice");
        if (use_cuda_graphs_ && graph_embd_t1_) {
            cuda_ok(cudaGraphLaunch(graph_embd_t1_, rt_e.stream), "graph embd t1");
        } else {
            launch_embedding_lookup(tok_embd_, rt_e.d_tokens, rt_e.d_x_norm, cfg_.n_embd, 1, 1, rt_e.stream);
        }
        cuda_ok(cudaEventRecord(rt_e.done_event, rt_e.stream), "dec embd ev");
        cuda_ok(cudaSetDevice(rt_0.device), "dec wait embd");
        cuda_ok(cudaStreamWaitEvent(rt_0.stream, rt_e.done_event, 0), "dec wait embd ev");
        cuda_ok(cudaMemcpyPeerAsync(rt_0.d_x_norm, rt_0.device, rt_e.d_x_norm, rt_e.device,
                                    static_cast<size_t>(cfg_.n_embd) * sizeof(float), rt_0.stream), "dec embd peer");
    }

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        if (gi > 0) {
            auto & src_rt = runtimes_[gi - 1];
            cuda_ok(cudaSetDevice(src_rt.device), "record src");
            cuda_ok(cudaEventRecord(src_rt.done_event, src_rt.stream), "eventRecord");
            cuda_ok(cudaSetDevice(rt.device), "wait dst");
            cuda_ok(cudaStreamWaitEvent(rt.stream, src_rt.done_event, 0), "streamWaitEvent");
            cuda_ok(cudaMemcpyPeerAsync(rt.d_inpL, rt.device, src_rt.d_inpL, src_rt.device,
                                        static_cast<size_t>(hc_dim) * sizeof(float), rt.stream), "peer");
        }
        cuda_ok(cudaSetDevice(rt.device), "launch setDevice");
        const bool use_dense_g = msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix) && (rt.decode_graph_t1_dense != nullptr);
        cudaGraphExec_t gexec = use_dense_g ? rt.decode_graph_t1_dense : rt.decode_graph_t1;
        if (use_cuda_graphs_ && gexec) {
            cuda_ok(cudaGraphLaunch(gexec, rt.stream), "cudaGraphLaunch t1");
        } else {
            run_gpu_segment(gi, 1, true, false, pos + 1, msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix), false);
        }
    }

    if (asym_mode_) {
        auto & last_rt = runtimes_.back();
        auto & head_rt = runtimes_[head_gi_];
        cuda_ok(cudaSetDevice(last_rt.device), "dec head src");
        cuda_ok(cudaEventRecord(last_rt.done_event, last_rt.stream), "dec head ev");
        cuda_ok(cudaSetDevice(head_rt.device), "dec head dst");
        cuda_ok(cudaStreamWaitEvent(head_rt.stream, last_rt.done_event, 0), "dec head wait");
        cuda_ok(cudaMemcpyPeerAsync(head_rt.d_x_norm, head_rt.device, last_rt.d_x_norm, last_rt.device,
                                    static_cast<size_t>(cfg_.n_embd) * sizeof(float), head_rt.stream), "dec head peer");
        if (use_cuda_graphs_ && graph_head_t1_) {
            cuda_ok(cudaGraphLaunch(graph_head_t1_, head_rt.stream), "graph head t1");
        } else {
            run_head_on_head_gpu(1, true);
        }
    }

    auto & head_rt = runtimes_[head_gi_];
    int32_t next_tok = 0;
    cuda_ok(cudaSetDevice(head_rt.device), "argmax D2H setDevice");
    cuda_ok(cudaMemcpyAsync(&next_tok, head_rt.d_argmax, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, head_rt.stream), "copy argmax");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "decode sync");
    return next_tok;
}

void MaxwellMoeModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    const int hc_dim = cfg_.hc_mult * cfg_.n_embd;

    if (use_cuda_graphs_ && !graphs_t1_ready_) {
        capture_decode_graphs(1);
    }

    if (expert_split_mode_) {
        auto & rt0 = runtimes_[0];
        auto & rt1 = runtimes_[1];
        const bool use_dense_g = msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix) && (rt0.decode_graph_t1_dense != nullptr);
        cudaGraphExec_t gexec0 = use_dense_g ? rt0.decode_graph_t1_dense : rt0.decode_graph_t1;
        if (use_cuda_graphs_ && gexec0 && graph_es_worker_t1_) {
            const int32_t sid = ++split_step_id_;
            cuda_ok(cudaSetDevice(rt1.device), "es_l t1 gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es_l tok");
            cuda_ok(cudaMemcpyAsync(rt1.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es_l sid1");
            cuda_ok(cudaGraphLaunch(graph_es_worker_t1_, rt1.stream), "es_l launch w1");

            cuda_ok(cudaSetDevice(rt0.device), "es_l t1 gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es_l pos");
            cuda_ok(cudaMemcpyAsync(rt0.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es_l sid0");
            cuda_ok(cudaGraphLaunch(gexec0, rt0.stream), "es_l launch g0");
        } else {
            cuda_ok(cudaSetDevice(rt1.device), "es_l ng gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es_l tok");
            launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_x_norm, cfg_.n_embd, 1, 1, rt1.stream);
            cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "es_l ng embd ev");
            cuda_ok(cudaSetDevice(rt0.device), "es_l ng gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es_l pos");
            cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "es_l ng wait embd");
            cuda_ok(cudaMemcpyPeerAsync(rt0.d_x_norm, rt0.device, rt1.d_x_norm, rt1.device,
                                        static_cast<size_t>(cfg_.n_embd) * sizeof(float), rt0.stream), "es_l ng embd peer");
            run_gpu_segment(0, 1, false, false, pos + 1, msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix), false);
        }
        out_logits.resize(cfg_.n_vocab);
        cuda_ok(cudaSetDevice(rt0.device), "es_l D2H");
        cuda_ok(cudaMemcpyAsync(out_logits.data(), rt0.d_logits, cfg_.n_vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, rt0.stream), "es_l logits");
        cuda_ok(cudaStreamSynchronize(rt0.stream), "es_l sync");
        return;
    }

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        cuda_ok(cudaSetDevice(rt.device), "decode_l setDevice");
        cuda_ok(cudaMemcpyAsync(rt.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "pos");
        if (gi == embd_gi_) {
            cuda_ok(cudaMemcpyAsync(rt.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "tok");
        }
    }

    if (asym_mode_) {
        auto & rt_e = runtimes_[embd_gi_];
        auto & rt_0 = runtimes_[0];
        cuda_ok(cudaSetDevice(rt_e.device), "decl embd setDevice");
        if (use_cuda_graphs_ && graph_embd_t1_) {
            cuda_ok(cudaGraphLaunch(graph_embd_t1_, rt_e.stream), "graph embd t1");
        } else {
            launch_embedding_lookup(tok_embd_, rt_e.d_tokens, rt_e.d_x_norm, cfg_.n_embd, 1, 1, rt_e.stream);
        }
        cuda_ok(cudaEventRecord(rt_e.done_event, rt_e.stream), "decl embd ev");
        cuda_ok(cudaSetDevice(rt_0.device), "decl wait embd");
        cuda_ok(cudaStreamWaitEvent(rt_0.stream, rt_e.done_event, 0), "decl wait embd ev");
        cuda_ok(cudaMemcpyPeerAsync(rt_0.d_x_norm, rt_0.device, rt_e.d_x_norm, rt_e.device,
                                    static_cast<size_t>(cfg_.n_embd) * sizeof(float), rt_0.stream), "decl embd peer");
    }

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        if (gi > 0) {
            auto & src_rt = runtimes_[gi - 1];
            cuda_ok(cudaSetDevice(src_rt.device), "record src");
            cuda_ok(cudaEventRecord(src_rt.done_event, src_rt.stream), "eventRecord");
            cuda_ok(cudaSetDevice(rt.device), "wait dst");
            cuda_ok(cudaStreamWaitEvent(rt.stream, src_rt.done_event, 0), "streamWaitEvent");
            cuda_ok(cudaMemcpyPeerAsync(rt.d_inpL, rt.device, src_rt.d_inpL, src_rt.device,
                                        static_cast<size_t>(hc_dim) * sizeof(float), rt.stream), "peer");
        }
        cuda_ok(cudaSetDevice(rt.device), "launch setDevice");
        const bool use_dense_g = msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix) && (rt.decode_graph_t1_dense != nullptr);
        cudaGraphExec_t gexec = use_dense_g ? rt.decode_graph_t1_dense : rt.decode_graph_t1;
        if (use_cuda_graphs_ && gexec) {
            cuda_ok(cudaGraphLaunch(gexec, rt.stream), "cudaGraphLaunch t1");
        } else {
            run_gpu_segment(gi, 1, false, false, pos + 1, msa_enabled_ && (pos + 1 <= cfg_.idx_dense_prefix), false);
        }
    }

    if (asym_mode_) {
        auto & last_rt = runtimes_.back();
        auto & head_rt = runtimes_[head_gi_];
        cuda_ok(cudaSetDevice(last_rt.device), "decl head src");
        cuda_ok(cudaEventRecord(last_rt.done_event, last_rt.stream), "decl head ev");
        cuda_ok(cudaSetDevice(head_rt.device), "decl head dst");
        cuda_ok(cudaStreamWaitEvent(head_rt.stream, last_rt.done_event, 0), "decl head wait");
        cuda_ok(cudaMemcpyPeerAsync(head_rt.d_x_norm, head_rt.device, last_rt.d_x_norm, last_rt.device,
                                    static_cast<size_t>(cfg_.n_embd) * sizeof(float), head_rt.stream), "decl head peer");
        if (use_cuda_graphs_ && graph_head_t1_) {
            cuda_ok(cudaGraphLaunch(graph_head_t1_, head_rt.stream), "graph head t1");
        } else {
            run_head_on_head_gpu(1, false);
        }
    }

    auto & head_rt = runtimes_[head_gi_];
    out_logits.resize(cfg_.n_vocab);
    cuda_ok(cudaSetDevice(head_rt.device), "logits D2H setDevice");
    cuda_ok(cudaMemcpyAsync(out_logits.data(), head_rt.d_logits, cfg_.n_vocab * sizeof(float),
                            cudaMemcpyDeviceToHost, head_rt.stream), "copy logits");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "decode_l sync");
}

void MaxwellMoeModel::warmup_decode_graphs() {
    if (!use_cuda_graphs_) return;
    if (!graphs_t1_ready_) capture_decode_graphs(1);
    if (mtp_.loaded && !graphs_t2_ready_) capture_decode_graphs(2);
}

void MaxwellMoeModel::run_mtp_body_on_last_gpu(const float * d_h_states, int T_mtp, int kv_len_max, bool use_mapped_sync) {
    auto & rt = runtimes_[mtp_gi_];
    cuda_ok(cudaSetDevice(rt.device), "mtp body setDevice");

    const int   hc_dim   = cfg_.hc_mult * cfg_.n_embd;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const auto & L       = mtp_.layer;
    const int n_moe_bb      = cfg_.n_layers - cfg_.n_dense_lead;
    const int slot_mtp_moe  = n_moe_bb;
    const int slot_mtp_embd = n_moe_bb + 2;

    // 1. e_norm + h_norm concat -> eh_proj -> d_mtp_inpL[T_mtp, 4, n_embd]
    if (expert_split_mode_) {
        if (use_mapped_sync) {
            auto * slots0 = static_cast<ExpertSplitHostSlot *>(d_split_slots_0_);
            es_wait_done_broadcast_hc_kernel<<<1, 256, 0, rt.stream>>>(
                &slots0[slot_mtp_embd], rt.d_step_id, rt.d_mtp_e, T_mtp, cfg_.n_embd, 1);
        } else {
            // Non-graph: rt.d_mtp_e already peer-copied from GPU1!
        }
    } else {
        launch_embedding_lookup(mtp_.tok_embd, rt.d_mtp_tok, rt.d_mtp_e, cfg_.n_embd, 1, T_mtp, rt.stream);
    }
    launch_mtp_eh_concat(
        rt.d_mtp_e, d_h_states,
        static_cast<const float *>(mtp_.enorm.ptr),
        static_cast<const float *>(mtp_.hnorm.ptr),
        rt.d_mtp_eh_in, cfg_.n_embd, cfg_.hc_mult, T_mtp, cfg_.rms_eps, rt.stream);
    launch_linear(rt.cublas, mtp_.eh_proj, rt.d_mtp_eh_in, rt.d_mtp_inpL,
                  T_mtp * cfg_.hc_mult, rt.d_scratch, rt.scratch_bytes, rt.stream);

    // 2. Attention sub-block (dense GQA, blk.45 KV cache): d_mtp_inpL -> d_mtp_alt
    launch_hc_flat_rmsnorm_mix(rt.d_mtp_inpL, L.hc_attn_fn, rt.d_mixes, hc_dim, 24, T_mtp, cfg_.rms_eps, rt.stream);
    launch_hc_sinkhorn_pre_rmsnorm(
        rt.d_mtp_inpL, rt.d_mixes,
        static_cast<const float *>(L.hc_attn_scale.ptr),
        static_cast<const float *>(L.hc_attn_base.ptr),
        static_cast<const float *>(L.attn_norm.ptr),
        rt.d_post, rt.d_comb, rt.d_x_norm,
        cfg_.n_embd, T_mtp, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, cfg_.rms_eps, rt.stream);

    if (T_mtp < 16 &&
        (L.wq.dtype == DType::Q8_0 || is_kquant_dtype(L.wq.dtype)) &&
        (L.wk.dtype == DType::Q8_0 || is_kquant_dtype(L.wk.dtype)) &&
        (L.wv.dtype == DType::Q8_0 || is_kquant_dtype(L.wv.dtype))) {
        const DeviceTensor * ws[3] = {&L.wq, &L.wk, &L.wv};
        float *              ys[3] = {rt.d_q, rt.d_k, rt.d_v};
        if (!try_launch_linear_multi_sm60_h2(ws, ys, 3, rt.d_x_norm, T_mtp, rt.d_scratch, rt.scratch_bytes, rt.stream)) {
            launch_quantize_q8_1(rt.d_x_norm, rt.d_scratch, cfg_.n_embd, T_mtp, rt.stream);
            launch_linear_multi_prequant(ws, ys, 3, rt.d_scratch, T_mtp, rt.stream);
        }
    } else {
        launch_linear(rt.cublas, L.wq, rt.d_x_norm, rt.d_q, T_mtp, rt.d_scratch, rt.scratch_bytes, rt.stream);
        launch_linear(rt.cublas, L.wk, rt.d_x_norm, rt.d_k, T_mtp, rt.d_scratch, rt.scratch_bytes, rt.stream);
        launch_linear(rt.cublas, L.wv, rt.d_x_norm, rt.d_v, T_mtp, rt.d_scratch, rt.scratch_bytes, rt.stream);
    }

    launch_maxwell_qk_norm_rope_kv_write(
        rt.d_q, rt.d_k, rt.d_v,
        static_cast<const float *>(L.attn_q_norm.ptr),
        static_cast<const float *>(L.attn_k_norm.ptr),
        k_cache_mtp_, v_cache_mtp_, cfg_.kv_type,
        rt.d_mtp_pos, T_mtp, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
        cfg_.rms_eps, cfg_.rope_freq_base, rt.stream);

    launch_gqa_attn(rt.d_q, k_cache_mtp_, v_cache_mtp_, cfg_.kv_type,
                    rt.d_mtp_pos, rt.d_attn_out, rt.d_scratch, T_mtp, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
                    kq_scale, rt.stream, rt.cublas, rt.scratch_bytes, kv_len_max);

    launch_linear(rt.cublas, L.wo, rt.d_attn_out, rt.d_sub_out, T_mtp, rt.d_scratch, rt.scratch_bytes, rt.stream);

    // 3. FFN MoE sub-block: d_mtp_alt -> d_mtp_inpL
    if (T_mtp <= 16 && (L.hc_ffn_fn.dtype == DType::BF16 || L.hc_ffn_fn.dtype == DType::F16)) {
        launch_hc_post_flat_rmsnorm_mix(
            rt.d_sub_out, rt.d_mtp_inpL, rt.d_post, rt.d_comb, rt.d_mtp_alt,
            L.hc_ffn_fn, rt.d_mixes, cfg_.n_embd, 24, T_mtp, cfg_.rms_eps, rt.stream);
    } else {
        launch_hc_post(rt.d_sub_out, rt.d_mtp_inpL, rt.d_post, rt.d_comb, rt.d_mtp_alt, cfg_.n_embd, T_mtp, rt.stream);
        launch_hc_flat_rmsnorm_mix(rt.d_mtp_alt, L.hc_ffn_fn, rt.d_mixes, hc_dim, 24, T_mtp, cfg_.rms_eps, rt.stream);
    }
    launch_hc_sinkhorn_pre_rmsnorm(
        rt.d_mtp_alt, rt.d_mixes,
        static_cast<const float *>(L.hc_ffn_scale.ptr),
        static_cast<const float *>(L.hc_ffn_base.ptr),
        static_cast<const float *>(L.ffn_norm.ptr),
        rt.d_post, rt.d_comb, rt.d_x_norm,
        cfg_.n_embd, T_mtp, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, cfg_.rms_eps, rt.stream);

    launch_linear(rt.cublas, L.ffn_gate_inp, rt.d_x_norm, rt.d_router, T_mtp, rt.d_scratch, rt.scratch_bytes, rt.stream);
    launch_moe_route_sigmoid(
        rt.d_router, static_cast<const float *>(L.ffn_exp_probs_b.ptr),
        rt.d_top_ids, rt.d_top_w,
        T_mtp, cfg_.n_expert, cfg_.n_expert_used, cfg_.expert_weights_norm, cfg_.expert_weights_scale, rt.stream);
    const bool use_q8_mtp_moe =
        (L.ffn_gate_exps.dtype == DType::Q8_0 && L.ffn_up_exps.dtype == DType::Q8_0 &&
         L.ffn_down_exps.dtype == DType::Q8_0 && L.ffn_gate_shexp.dtype == DType::Q8_0 &&
         L.ffn_up_shexp.dtype  == DType::Q8_0 && L.ffn_down_shexp.dtype == DType::Q8_0);
    if (expert_split_mode_) {
        if (use_mapped_sync) {
            auto * slots0 = static_cast<ExpertSplitHostSlot *>(d_split_slots_0_);
            es_send_go_kernel<<<1, 256, 0, rt.stream>>>(
                rt.d_x_norm, rt.d_top_ids, rt.d_top_w,
                &slots0[slot_mtp_moe], rt.d_step_id, T_mtp, cfg_.n_embd, cfg_.n_expert_used);
            if (!try_launch_moe_q3k_q4k_fast(
                    rt.cublas,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                    L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                    rt.d_x_norm, rt.d_top_ids, rt.d_top_w, rt.d_sub_out,
                    rt.d_scratch, rt.scratch_bytes, T_mtp, cfg_.n_expert_used, 0.0f, 0.0f, rt.stream,
                    0, split_e_, true)) {
                throw std::runtime_error("expert_split_mode: GPU0 MTP MoE rejected");
            }
            es_wait_done_add_kernel<<<1, 256, 0, rt.stream>>>(
                &slots0[slot_mtp_moe], rt.d_step_id, rt.d_sub_out, T_mtp, cfg_.n_embd);
        } else {
            auto & rt1 = runtimes_[1];
            const DeviceTensor empty_dt;
            cuda_ok(cudaEventRecord(rt.router_done, rt.stream), "es mtp router_done");
            cuda_ok(cudaSetDevice(rt1.device), "es mtp gpu1");
            cuda_ok(cudaStreamWaitEvent(rt1.stream, rt.router_done, 0), "es mtp wait router");
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_x_norm, rt1.device, rt.d_x_norm, rt.device,
                                        static_cast<size_t>(T_mtp) * cfg_.n_embd * sizeof(float), rt1.stream), "es mtp peer x");
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_top_ids, rt1.device, rt.d_top_ids, rt.device,
                                        static_cast<size_t>(T_mtp) * cfg_.n_expert_used * sizeof(int32_t), rt1.stream), "es mtp peer ids");
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_top_w, rt1.device, rt.d_top_w, rt.device,
                                        static_cast<size_t>(T_mtp) * cfg_.n_expert_used * sizeof(float), rt1.stream), "es mtp peer w");
            if (!try_launch_moe_q3k_q4k_fast(
                    rt1.cublas,
                    L.ffn_gate_exps_r, L.ffn_up_exps_r, L.ffn_down_exps_r,
                    empty_dt, empty_dt, empty_dt,
                    rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, rt1.d_sub_out,
                    rt1.d_scratch, rt1.scratch_bytes, T_mtp, cfg_.n_expert_used, 0.0f, 0.0f, rt1.stream,
                    split_e_, cfg_.n_expert, false)) {
                throw std::runtime_error("expert_split_mode: GPU1 MTP MoE rejected");
            }
            cuda_ok(cudaMemcpyPeerAsync(rt.d_remote_out, rt.device, rt1.d_sub_out, rt1.device,
                                        static_cast<size_t>(T_mtp) * cfg_.n_embd * sizeof(float), rt1.stream), "es mtp peer y");
            cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "es mtp gpu1 done");

            cuda_ok(cudaSetDevice(rt.device), "es mtp gpu0");
            if (!try_launch_moe_q3k_q4k_fast(
                    rt.cublas,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                    L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                    rt.d_x_norm, rt.d_top_ids, rt.d_top_w, rt.d_sub_out,
                    rt.d_scratch, rt.scratch_bytes, T_mtp, cfg_.n_expert_used, 0.0f, 0.0f, rt.stream,
                    0, split_e_, true)) {
                throw std::runtime_error("expert_split_mode: GPU0 MTP MoE rejected");
            }
            cuda_ok(cudaStreamWaitEvent(rt.stream, rt1.done_event, 0), "es mtp wait gpu1");
            const int n4 = (T_mtp * cfg_.n_embd) >> 2;
            es_add_vec_kernel<<<(n4 + 255) / 256, 256, 0, rt.stream>>>(rt.d_sub_out, rt.d_remote_out, n4);
        }
    } else if (use_q8_mtp_moe) {
        launch_moe_ffn_q8_0_with_shared(
            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
            L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
            rt.d_x_norm, rt.d_top_ids, rt.d_top_w, rt.d_sub_out,
            rt.d_scratch, T_mtp, cfg_.n_expert_used, rt.stream);
    } else {
        launch_moe_ffn_kquant_with_shared(
            rt.cublas,
            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
            L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
            rt.d_x_norm, rt.d_top_ids, rt.d_top_w, rt.d_sub_out,
            rt.d_scratch, rt.scratch_bytes, T_mtp, cfg_.n_expert_used, 0.0f, 0.0f, rt.stream);
    }

    launch_hc_post(rt.d_sub_out, rt.d_mtp_alt, rt.d_post, rt.d_comb, rt.d_mtp_inpL, cfg_.n_embd, T_mtp, rt.stream);

    // 4. MTP head collapse on last token -> rt.d_x_norm[0..n_embd)
    const float * last_h = rt.d_mtp_inpL + static_cast<size_t>(T_mtp - 1) * hc_dim;
    launch_hc_flat_rmsnorm_mix(last_h, mtp_.hc_head_fn, rt.d_mixes, hc_dim, 4, 1, cfg_.rms_eps, rt.stream);
    launch_hc_head_rmsnorm(
        last_h, rt.d_mixes,
        static_cast<const float *>(mtp_.hc_head_scale.ptr),
        static_cast<const float *>(mtp_.hc_head_base.ptr),
        static_cast<const float *>(mtp_.shared_head_norm.ptr),
        rt.d_x_norm, cfg_.n_embd, 1, cfg_.hc_eps, cfg_.rms_eps, rt.stream);

    if (head_gi_ == mtp_gi_) {
        launch_linear(rt.cublas, output_, rt.d_x_norm, rt.d_logits, 1, rt.d_scratch, rt.scratch_bytes, rt.stream);
        launch_argmax_f32_batch(rt.d_logits, rt.d_argmax, cfg_.n_vocab, 1, rt.stream);
    }
}

// Run blk.45 MTP layer for `T_mtp` (token, h_backbone) pairs and return greedy draft token for the last pair.
int32_t MaxwellMoeModel::run_mtp_on_last_gpu(const int32_t * h_tokens,
                                             const float * d_h_states,
                                             const int32_t * h_positions,
                                             int T_mtp) {
    auto & rt = runtimes_[mtp_gi_];

    if (expert_split_mode_) {
        auto & rt1 = runtimes_[1];
        cudaGraphExec_t gm0 = (T_mtp == 1) ? graph_mtp_t1_ : ((T_mtp == 2) ? graph_mtp_t2_ : nullptr);
        cudaGraphExec_t gm1 = (T_mtp == 1) ? graph_es_mtp_w_t1_ : ((T_mtp == 2) ? graph_es_mtp_w_t2_ : nullptr);
        if (use_cuda_graphs_ && d_h_states == rt.d_inpL && gm0 && gm1) {
            const int32_t sid = ++split_step_id_;
            cuda_ok(cudaSetDevice(rt1.device), "es mtp g1");
            cuda_ok(cudaMemcpyAsync(rt1.d_mtp_tok, h_tokens, T_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es mtp tok");
            cuda_ok(cudaMemcpyAsync(rt1.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es mtp sid1");
            cuda_ok(cudaGraphLaunch(gm1, rt1.stream), "es mtp launch w1");

            cuda_ok(cudaSetDevice(rt.device), "es mtp g0");
            cuda_ok(cudaMemcpyAsync(rt.d_mtp_pos, h_positions, T_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "es mtp pos");
            cuda_ok(cudaMemcpyAsync(rt.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "es mtp sid0");
            cuda_ok(cudaGraphLaunch(gm0, rt.stream), "es mtp launch g0");
        } else {
            cuda_ok(cudaSetDevice(rt1.device), "es mtp ng g1");
            cuda_ok(cudaMemcpyAsync(rt1.d_mtp_tok, h_tokens, T_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es mtp ng tok");
            launch_embedding_lookup(mtp_.tok_embd, rt1.d_mtp_tok, rt1.d_x_norm, cfg_.n_embd, 1, T_mtp, rt1.stream);
            cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "es mtp ng embd ev");

            cuda_ok(cudaSetDevice(rt.device), "es mtp ng g0");
            cuda_ok(cudaMemcpyAsync(rt.d_mtp_pos, h_positions, T_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "es mtp ng pos");
            cuda_ok(cudaStreamWaitEvent(rt.stream, rt1.done_event, 0), "es mtp ng wait embd");
            cuda_ok(cudaMemcpyPeerAsync(rt.d_mtp_e, rt.device, rt1.d_x_norm, rt1.device,
                                        static_cast<size_t>(T_mtp) * cfg_.n_embd * sizeof(float), rt.stream), "es mtp ng embd peer");
            int kv_len_max = 0;
            for (int i = 0; i < T_mtp; ++i) if (h_positions[i] + 1 > kv_len_max) kv_len_max = h_positions[i] + 1;
            run_mtp_body_on_last_gpu(d_h_states, T_mtp, kv_len_max, false);
        }
        int32_t draft_tok = 0;
        cuda_ok(cudaSetDevice(rt.device), "es mtp argmax");
        cuda_ok(cudaMemcpyAsync(&draft_tok, rt.d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, rt.stream), "es mtp D2H");
        cuda_ok(cudaStreamSynchronize(rt.stream), "es mtp sync");
        return draft_tok;
    }

    cuda_ok(cudaSetDevice(rt.device), "mtp setDevice");

    cuda_ok(cudaMemcpyAsync(rt.d_mtp_tok, h_tokens,    T_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "mtp tok");
    cuda_ok(cudaMemcpyAsync(rt.d_mtp_pos, h_positions, T_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "mtp pos");

    if (use_cuda_graphs_ && d_h_states == rt.d_inpL && T_mtp == 1 && graph_mtp_t1_) {
        cuda_ok(cudaGraphLaunch(graph_mtp_t1_, rt.stream), "graph mtp t1");
    } else if (use_cuda_graphs_ && d_h_states == rt.d_inpL && T_mtp == 2 && graph_mtp_t2_) {
        cuda_ok(cudaGraphLaunch(graph_mtp_t2_, rt.stream), "graph mtp t2");
    } else {
        int kv_len_max = 0;
        for (int i = 0; i < T_mtp; ++i) if (h_positions[i] + 1 > kv_len_max) kv_len_max = h_positions[i] + 1;
        run_mtp_body_on_last_gpu(d_h_states, T_mtp, kv_len_max, false);
    }

    if (asym_mode_) {
        auto & head_rt = runtimes_[head_gi_];
        cuda_ok(cudaSetDevice(rt.device), "mtp head src");
        cuda_ok(cudaEventRecord(rt.done_event, rt.stream), "mtp head ev");
        cuda_ok(cudaSetDevice(head_rt.device), "mtp head dst");
        cuda_ok(cudaStreamWaitEvent(head_rt.stream, rt.done_event, 0), "mtp head wait");
        cuda_ok(cudaMemcpyPeerAsync(head_rt.d_x_norm, head_rt.device, rt.d_x_norm, rt.device,
                                    static_cast<size_t>(cfg_.n_embd) * sizeof(float), head_rt.stream), "mtp head peer");
        if (use_cuda_graphs_ && graph_head_t1_) {
            cuda_ok(cudaGraphLaunch(graph_head_t1_, head_rt.stream), "mtp graph head t1");
        } else {
            run_head_on_head_gpu(1, true);
        }
    }

    auto & head_rt = runtimes_[head_gi_];
    int32_t draft_tok = 0;
    cuda_ok(cudaSetDevice(head_rt.device), "mtp argmax setDevice");
    cuda_ok(cudaMemcpyAsync(&draft_tok, head_rt.d_argmax, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, head_rt.stream), "mtp argmax D2H");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "mtp sync");
    return draft_tok;
}

int32_t MaxwellMoeModel::mtp_prefill_chunk(const std::vector<int32_t> & next_tokens,
                                           const std::vector<int32_t> & positions) {
    if (!mtp_.loaded) return 0;
    const int T = static_cast<int>(next_tokens.size());
    if (T <= 0 || T > max_batch_ || positions.size() != next_tokens.size()) {
        throw std::runtime_error("mtp_prefill_chunk: invalid batch size");
    }
    std::vector<int32_t> mtp_pos(T);
    for (int i = 0; i < T; ++i) mtp_pos[i] = positions[i] + mtp_pos_offset_;
    return run_mtp_on_last_gpu(next_tokens.data(), runtimes_[mtp_gi_].d_inpL, mtp_pos.data(), T);
}

int32_t MaxwellMoeModel::mtp_prefill_and_draft(const std::vector<int32_t> & prompt, int32_t tok0) {
    if (!mtp_.loaded) return tok0;
    const int T = static_cast<int>(prompt.size());
    std::vector<int32_t> next_toks(T);
    std::vector<int32_t> mtp_pos(T);
    for (int i = 0; i + 1 < T; ++i) next_toks[i] = prompt[i + 1];
    next_toks[T - 1] = tok0;
    for (int i = 0; i < T; ++i) mtp_pos[i] = i + mtp_pos_offset_;
    return run_mtp_on_last_gpu(next_toks.data(), runtimes_[mtp_gi_].d_inpL, mtp_pos.data(), T);
}

void MaxwellMoeModel::decode_mtp_greedy_step(int32_t & cur_tok,
                                             int32_t & draft_tok,
                                             int32_t & cur_pos,
                                             std::vector<int32_t> & out_emitted,
                                             MtpStats & stats) {
    const int hc_dim = cfg_.hc_mult * cfg_.n_embd;

    if (use_cuda_graphs_ && !graphs_t1_ready_) capture_decode_graphs(1);
    if (use_cuda_graphs_ && !graphs_t2_ready_) capture_decode_graphs(2);

    int32_t toks2[2] = {cur_tok, draft_tok};
    int32_t pos2[2]  = {cur_pos, cur_pos + 1};

    if (expert_split_mode_) {
        auto & rt0 = runtimes_[0];
        auto & rt1 = runtimes_[1];
        const bool use_dense_g = msa_enabled_ && (cur_pos + 2 <= cfg_.idx_dense_prefix) && (rt0.decode_graph_t2_dense != nullptr);
        cudaGraphExec_t gexec0 = use_dense_g ? rt0.decode_graph_t2_dense : rt0.decode_graph_t2;
        if (use_cuda_graphs_ && gexec0 && graph_es_worker_t2_) {
            const int32_t sid = ++split_step_id_;
            cuda_ok(cudaSetDevice(rt1.device), "es t2 gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, toks2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es tok2");
            cuda_ok(cudaMemcpyAsync(rt1.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es sid1");
            cuda_ok(cudaGraphLaunch(graph_es_worker_t2_, rt1.stream), "es launch w2");

            cuda_ok(cudaSetDevice(rt0.device), "es t2 gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_pos, pos2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es pos2");
            cuda_ok(cudaMemcpyAsync(rt0.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es sid0");
            cuda_ok(cudaGraphLaunch(gexec0, rt0.stream), "es launch g0 t2");
        } else {
            cuda_ok(cudaSetDevice(rt1.device), "es ng t2 gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, toks2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "es ng tok2");
            launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_x_norm, cfg_.n_embd, 1, 2, rt1.stream);
            cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "es ng t2 embd ev");
            cuda_ok(cudaSetDevice(rt0.device), "es ng t2 gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_pos, pos2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "es ng pos2");
            cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "es ng t2 wait embd");
            cuda_ok(cudaMemcpyPeerAsync(rt0.d_x_norm, rt0.device, rt1.d_x_norm, rt1.device,
                                        static_cast<size_t>(2) * cfg_.n_embd * sizeof(float), rt0.stream), "es ng t2 embd peer");
            run_gpu_segment(0, 2, true, true, cur_pos + 2, msa_enabled_ && (cur_pos + 2 <= cfg_.idx_dense_prefix), false);
        }
    } else {
        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            cuda_ok(cudaSetDevice(rt.device), "mtp_v setDevice");
            cuda_ok(cudaMemcpyAsync(rt.d_pos, pos2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "pos2");
            if (gi == embd_gi_) {
                cuda_ok(cudaMemcpyAsync(rt.d_tokens, toks2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, rt.stream), "tok2");
            }
        }

        if (asym_mode_) {
            auto & rt_e = runtimes_[embd_gi_];
            auto & rt_0 = runtimes_[0];
            cuda_ok(cudaSetDevice(rt_e.device), "mtp_v embd setDevice");
            if (use_cuda_graphs_ && graph_embd_t2_) {
                cuda_ok(cudaGraphLaunch(graph_embd_t2_, rt_e.stream), "graph embd t2");
            } else {
                launch_embedding_lookup(tok_embd_, rt_e.d_tokens, rt_e.d_x_norm, cfg_.n_embd, 1, 2, rt_e.stream);
            }
            cuda_ok(cudaEventRecord(rt_e.done_event, rt_e.stream), "mtp_v embd ev");
            cuda_ok(cudaSetDevice(rt_0.device), "mtp_v wait embd");
            cuda_ok(cudaStreamWaitEvent(rt_0.stream, rt_e.done_event, 0), "mtp_v wait embd ev");
            cuda_ok(cudaMemcpyPeerAsync(rt_0.d_x_norm, rt_0.device, rt_e.d_x_norm, rt_e.device,
                                        static_cast<size_t>(2) * cfg_.n_embd * sizeof(float), rt_0.stream), "mtp_v embd peer");
        }

        for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
            auto & rt = runtimes_[gi];
            if (gi > 0) {
                auto & src_rt = runtimes_[gi - 1];
                cuda_ok(cudaSetDevice(src_rt.device), "mtp_v rec");
                cuda_ok(cudaEventRecord(src_rt.done_event, src_rt.stream), "mtp_v event");
                cuda_ok(cudaSetDevice(rt.device), "mtp_v wait");
                cuda_ok(cudaStreamWaitEvent(rt.stream, src_rt.done_event, 0), "mtp_v waitEvent");
                cuda_ok(cudaMemcpyPeerAsync(rt.d_inpL, rt.device, src_rt.d_inpL, src_rt.device,
                                            static_cast<size_t>(2) * hc_dim * sizeof(float), rt.stream), "mtp_v peer");
            }
            cuda_ok(cudaSetDevice(rt.device), "mtp_v launch");
            const bool use_dense_g = msa_enabled_ && (cur_pos + 2 <= cfg_.idx_dense_prefix) && (rt.decode_graph_t2_dense != nullptr);
            cudaGraphExec_t gexec = use_dense_g ? rt.decode_graph_t2_dense : rt.decode_graph_t2;
            if (use_cuda_graphs_ && gexec) {
                cuda_ok(cudaGraphLaunch(gexec, rt.stream), "cudaGraphLaunch t2");
            } else {
                run_gpu_segment(gi, 2, true, true, cur_pos + 2, msa_enabled_ && (cur_pos + 2 <= cfg_.idx_dense_prefix), false);
            }
        }

        if (asym_mode_) {
            auto & last_rt = runtimes_.back();
            auto & head_rt = runtimes_[head_gi_];
            cuda_ok(cudaSetDevice(last_rt.device), "mtp_v head src");
            cuda_ok(cudaEventRecord(last_rt.done_event, last_rt.stream), "mtp_v head ev");
            cuda_ok(cudaSetDevice(head_rt.device), "mtp_v head dst");
            cuda_ok(cudaStreamWaitEvent(head_rt.stream, last_rt.done_event, 0), "mtp_v head wait");
            cuda_ok(cudaMemcpyPeerAsync(head_rt.d_x_norm, head_rt.device, last_rt.d_x_norm, last_rt.device,
                                        static_cast<size_t>(2) * cfg_.n_embd * sizeof(float), head_rt.stream), "mtp_v head peer");
            if (use_cuda_graphs_ && graph_head_t2_) {
                cuda_ok(cudaGraphLaunch(graph_head_t2_, head_rt.stream), "graph head t2");
            } else {
                run_head_on_head_gpu(2, true);
            }
        }
    }

    auto & mtp_rt  = runtimes_[mtp_gi_];
    auto & head_rt = runtimes_[head_gi_];
    int32_t pred[2] = {0, 0};
    cuda_ok(cudaSetDevice(head_rt.device), "mtp_v D2H");
    cuda_ok(cudaMemcpyAsync(pred, head_rt.d_argmax, 2 * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, head_rt.stream), "pred2");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "mtp_v sync");

    stats.steps += 1;

    if (pred[0] == draft_tok) {
        stats.accepted += 1;
        stats.emitted  += 2;
        out_emitted.push_back(draft_tok);
        out_emitted.push_back(pred[1]);

        int32_t mtp_t[2] = {draft_tok, pred[1]};
        int32_t mtp_p[2] = {cur_pos + mtp_pos_offset_, cur_pos + 1 + mtp_pos_offset_};
        int32_t next_draft = run_mtp_on_last_gpu(mtp_t, mtp_rt.d_inpL, mtp_p, 2);

        cur_tok   = pred[1];
        draft_tok = next_draft;
        cur_pos  += 2;
    } else {
        stats.emitted += 1;
        out_emitted.push_back(pred[0]);

        int32_t mtp_t[1] = {pred[0]};
        int32_t mtp_p[1] = {cur_pos + mtp_pos_offset_};
        int32_t next_draft = run_mtp_on_last_gpu(mtp_t, mtp_rt.d_inpL, mtp_p, 1);

        cur_tok   = pred[0];
        draft_tok = next_draft;
        cur_pos  += 1;
    }
}

} // namespace rookery
