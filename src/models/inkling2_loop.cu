#include "models/inkling2_loop.h"
#include "models/inkling2_loop_runner.h"
#include <cstring>
#include "kernels/kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <thread>

namespace rookery {

namespace {

inline void cuda_ok(cudaError_t err, const char * msg) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

template <typename T>
T * dev_alloc(int dev, size_t n) {
    cuda_ok(cudaSetDevice(dev), "inkling2 dev_alloc setDevice");
    T * p = nullptr;
    cuda_ok(cudaMalloc(&p, n * sizeof(T)), "inkling2 cudaMalloc");
    return p;
}

int read_first_int_or_u64(const ShardedGguf & sg, const std::string & key, int def_val) {
    if (!sg.has_kv(key)) return def_val;
    const auto & kv = sg.kv(key);
    if (auto * v = std::get_if<uint64_t>(&kv.data)) return static_cast<int>(*v);
    if (auto * v = std::get_if<int64_t>(&kv.data))  return static_cast<int>(*v);
    if (auto * v = std::get_if<std::vector<uint64_t>>(&kv.data)) return v->empty() ? def_val : static_cast<int>((*v)[0]);
    if (auto * v = std::get_if<std::vector<int64_t>>(&kv.data))  return v->empty() ? def_val : static_cast<int>((*v)[0]);
    return def_val;
}

struct alignas(64) Ink2ExpertSplitHostSlot {
    volatile int32_t go_flag;
    int32_t          _pad0[15];
    volatile int32_t done_flag;
    int32_t          _pad1[15];
    float            x[4096];
    int32_t          top_ids[16];
    float            top_w[16];
    float            y[4096];
};

__global__ void ink2_es_send_go_kernel(
    const float *             __restrict__ d_x,
    const int32_t *           __restrict__ d_ids,
    const float *             __restrict__ d_w,
    Ink2ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *           __restrict__ d_sid,
    int n_embd, int k_used) {
    const int n4 = n_embd >> 2;
    const float4 * sx = reinterpret_cast<const float4 *>(d_x);
    float4 *       dx = reinterpret_cast<float4 *>(slot->x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dx[i] = sx[i];
    for (int i = threadIdx.x; i < k_used; i += blockDim.x) {
        slot->top_ids[i] = d_ids[i];
        slot->top_w[i]   = d_w[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        slot->go_flag = *d_sid;
    }
}

__global__ void ink2_es_wait_go_copy_kernel(
    const Ink2ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *                 __restrict__ d_sid,
    float *                         __restrict__ d_x,
    int32_t *                       __restrict__ d_ids,
    float *                         __restrict__ d_w,
    int n_embd, int k_used) {
    if (threadIdx.x == 0) {
        const int32_t tgt = *d_sid;
        while (*static_cast<const volatile int32_t *>(&slot->go_flag) != tgt) {}
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = n_embd >> 2;
    const float4 * sx = reinterpret_cast<const float4 *>(slot->x);
    float4 *       dx = reinterpret_cast<float4 *>(d_x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dx[i] = sx[i];
    for (int i = threadIdx.x; i < k_used; i += blockDim.x) {
        d_ids[i] = slot->top_ids[i];
        d_w[i]   = slot->top_w[i];
    }
}

__global__ void ink2_es_send_done_kernel(
    const float *             __restrict__ d_y,
    Ink2ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *           __restrict__ d_sid,
    int n_embd) {
    const int n4 = n_embd >> 2;
    const float4 * sy = reinterpret_cast<const float4 *>(d_y);
    float4 *       dy = reinterpret_cast<float4 *>(slot->y);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dy[i] = sy[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        slot->done_flag = *d_sid;
    }
}

__global__ void ink2_es_wait_done_add_kernel(
    const Ink2ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *                 __restrict__ d_sid,
    float *                         __restrict__ d_y,
    int n_embd) {
    if (threadIdx.x == 0) {
        const int32_t tgt = *d_sid;
        while (*static_cast<const volatile int32_t *>(&slot->done_flag) != tgt) {}
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = n_embd >> 2;
    const float4 * sy = reinterpret_cast<const float4 *>(slot->y);
    float4 *       dy = reinterpret_cast<float4 *>(d_y);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = dy[i];
        const float4 b = sy[i];
        dy[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void ink2_es_wait_done_copy_kernel(
    const Ink2ExpertSplitHostSlot * __restrict__ slot,
    const int32_t *                 __restrict__ d_sid,
    float *                         __restrict__ d_dst,
    int n_embd) {
    if (threadIdx.x == 0) {
        const int32_t tgt = *d_sid;
        while (*static_cast<const volatile int32_t *>(&slot->done_flag) != tgt) {}
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = n_embd >> 2;
    const float4 * sy = reinterpret_cast<const float4 *>(slot->y);
    float4 *       dy = reinterpret_cast<float4 *>(d_dst);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dy[i] = sy[i];
}

__global__ void ink2_es_add_vec_kernel(
    float *       __restrict__ dst,
    const float * __restrict__ src,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = reinterpret_cast<const float4 *>(dst)[i];
    const float4 b = reinterpret_cast<const float4 *>(src)[i];
    reinterpret_cast<float4 *>(dst)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void ink2_es_f32_to_f16_kernel(
    const float * __restrict__ src,
    __half *      __restrict__ dst,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    reinterpret_cast<__half2 *>(dst)[i * 2 + 0] = __floats2half2_rn(v.x, v.y);
    reinterpret_cast<__half2 *>(dst)[i * 2 + 1] = __floats2half2_rn(v.z, v.w);
}

__global__ void ink2_es_f16_to_f32_kernel(
    const __half * __restrict__ src,
    float *        __restrict__ dst,
    int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float2 f0 = __half22float2(reinterpret_cast<const __half2 *>(src)[i * 2 + 0]);
    const float2 f1 = __half22float2(reinterpret_cast<const __half2 *>(src)[i * 2 + 1]);
    reinterpret_cast<float4 *>(dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void ink2_es_add_f16_vec_kernel(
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

struct Ink2ProfAcc {
    double depth = 0, ctrl = 0, qkv = 0, attn = 0, wo = 0, rtr = 0, moe_iq4 = 0, moe_q8 = 0, conv = 0, head = 0;
    int    n_layers = 0;
    void reset() { depth = ctrl = qkv = attn = wo = rtr = moe_iq4 = moe_q8 = conv = head = 0; n_layers = 0; }
    void print(const char * tag, int T) const {
        const double tot = depth + ctrl + qkv + attn + wo + rtr + moe_iq4 + moe_q8 + conv + head;
        std::printf("[PROF INK2 %s T=%d L=%d] tot=%.2fms | depth=%.2f ctrl=%.2f qkv=%.2f attn=%.2f wo=%.2f rtr=%.2f moe_iq4=%.2f moe_q8=%.2f conv=%.2f head=%.2f\n",
                    tag, T, n_layers, tot, depth, ctrl, qkv, attn, wo, rtr, moe_iq4, moe_q8, conv, head);
    }
};
thread_local Ink2ProfAcc g_ink2_prof;

} // namespace

void Inkling2LoopModel::invalidate_graphs() noexcept {
    const bool asym = (postlude_split_ip_ >= 0);
    if (!runtimes_.empty()) {
        cudaSetDevice(runtimes_[0].device);
        if (graph_all_)     { cudaGraphExecDestroy(graph_all_);     graph_all_     = nullptr; }
        if (graph_prelude_) { cudaGraphExecDestroy(graph_prelude_); graph_prelude_ = nullptr; }
        if (graph_head_)    { cudaGraphExecDestroy(graph_head_);    graph_head_    = nullptr; }
        if (!asym && graph_postlude_) {
            cudaGraphExecDestroy(graph_postlude_);
            graph_postlude_ = nullptr;
        }
    }
    if (runtimes_.size() >= 2) {
        cudaSetDevice(runtimes_[1].device);
        if (graph_es_worker_) { cudaGraphExecDestroy(graph_es_worker_); graph_es_worker_ = nullptr; }
        if (graph_core_) { cudaGraphExecDestroy(graph_core_); graph_core_ = nullptr; }
        if (asym && graph_postlude_) {
            cudaGraphExecDestroy(graph_postlude_);
            graph_postlude_ = nullptr;
        }
    }
    graphs_ready_ = false;
}

Inkling2LoopModel::~Inkling2LoopModel() {
    invalidate_graphs();
    auto freep = [](void * p) { if (p) cudaFree(p); };
    if (h_split_slots_) { cudaFreeHost(h_split_slots_); h_split_slots_ = nullptr; d_split_slots_0_ = d_split_slots_1_ = nullptr; }
    for (size_t il = 0; il < slot_device_.size(); ++il) {
        cudaSetDevice(slot_device_[il]);
        if (il < k_cache_.size())   freep(k_cache_[il]);
        if (il < v_cache_.size())   freep(v_cache_[il]);
        if (il < conv_k_.size())    freep(conv_k_[il]);
        if (il < conv_v_.size())    freep(conv_v_[il]);
        if (il < conv_attn_.size()) freep(conv_attn_[il]);
        if (il < conv_ffn_.size())  freep(conv_ffn_[il]);
    }
    for (auto & rt : runtimes_) {
        cudaSetDevice(rt.device);
        freep(rt.d_cur); freep(rt.d_inp_sa); freep(rt.d_ffn_inp);
        freep(rt.d_prelude); freep(rt.d_bank_out);
        for (int i = 0; i < MAX_BLOCKS; ++i) freep(rt.d_blocks[i]);
        for (int i = 0; i < MAX_BANK; ++i)   freep(rt.d_bank[i]);
        freep(rt.d_block_ptrs); freep(rt.d_bank_ptrs);
        freep(rt.d_mixed3); freep(rt.d_messages);
        for (int i = 0; i < 3; ++i) freep(rt.d_inputs[i]);
        freep(rt.d_ctrl_in); freep(rt.d_ctrl_hid); freep(rt.d_ctrl_gain); freep(rt.d_ctrl_forg);
        freep(rt.d_q); freep(rt.d_k_raw); freep(rt.d_v_raw); freep(rt.d_k); freep(rt.d_v);
        freep(rt.d_k_dyn); freep(rt.d_v_dyn); freep(rt.d_r); freep(rt.d_sinks);
        freep(rt.d_bias_table); freep(rt.d_attn_out); freep(rt.d_attn_gate);
        freep(rt.d_wo_raw); freep(rt.d_sub_out);
        freep(rt.d_x_norm); freep(rt.d_router); freep(rt.d_top_ids); freep(rt.d_top_w); freep(rt.d_moe_raw);
        freep(rt.d_tokens); freep(rt.d_pos); freep(rt.d_logits); freep(rt.d_argmax);
        freep(rt.d_scratch);
        freep(rt.d_lora_tmp);
        freep(rt.d_remote_out);
        freep(rt.d_step_id);
        if (rt.router_done) cudaEventDestroy(rt.router_done);
        if (rt.done_event) cudaEventDestroy(rt.done_event);
        if (rt.cublas)     cublasDestroy(rt.cublas);
        if (rt.stream)     cudaStreamDestroy(rt.stream);
    }
    for (auto & L : layers_) {
        cudaSetDevice(L.device);
        for (int t = 0; t < 4; ++t) {
            freep(L.lora[t].d_A);
            freep(L.lora[t].d_B);
        }
    }
}

void Inkling2LoopModel::load_lora(const std::string & rklo_path) {
    FILE * f = std::fopen(rklo_path.c_str(), "rb");
    if (!f) throw std::runtime_error("Inkling2 load_lora: failed to open " + rklo_path);
    char magic[4] = {};
    uint32_t ver = 0, jlen = 0, n_entries = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "RKLO", 4) != 0) {
        std::fclose(f);
        throw std::runtime_error("Inkling2 load_lora: bad magic in " + rklo_path);
    }
    if (std::fread(&ver, 4, 1, f) != 1 || ver != 1 || std::fread(&jlen, 4, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error("Inkling2 load_lora: unsupported version in " + rklo_path);
    }
    std::string meta_json(jlen, '\0');
    if (jlen > 0 && std::fread(meta_json.data(), 1, jlen, f) != jlen) {
        std::fclose(f);
        throw std::runtime_error("Inkling2 load_lora: truncated meta in " + rklo_path);
    }
    if (std::fread(&n_entries, 4, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error("Inkling2 load_lora: truncated count in " + rklo_path);
    }
    int max_r = 0;
    int loaded = 0;
    for (uint32_t e = 0; e < n_entries; ++e) {
        uint32_t ip = 0, tid = 0, in_d = 0, out_d = 0, rank = 0;
        float sc = 0.0f;
        if (std::fread(&ip, 4, 1, f) != 1 || std::fread(&tid, 4, 1, f) != 1 ||
            std::fread(&in_d, 4, 1, f) != 1 || std::fread(&out_d, 4, 1, f) != 1 ||
            std::fread(&rank, 4, 1, f) != 1 || std::fread(&sc, 4, 1, f) != 1) {
            std::fclose(f);
            throw std::runtime_error("Inkling2 load_lora: truncated entry header");
        }
        const size_t nA = static_cast<size_t>(rank) * in_d;
        const size_t nB = static_cast<size_t>(out_d) * rank;
        std::vector<uint16_t> hA16(nA), hB16(nB);
        if (std::fread(hA16.data(), 2, nA, f) != nA || std::fread(hB16.data(), 2, nB, f) != nB) {
            std::fclose(f);
            throw std::runtime_error("Inkling2 load_lora: truncated entry weights");
        }
        if (ip >= layers_.size() || tid >= 4) continue;
        std::vector<float> hA(nA), hB(nB);
        for (size_t i = 0; i < nA; ++i) hA[i] = __half2float(*reinterpret_cast<const __half *>(&hA16[i]));
        for (size_t i = 0; i < nB; ++i) hB[i] = __half2float(*reinterpret_cast<const __half *>(&hB16[i]));
        auto & L = layers_[ip];
        auto & slot = L.lora[tid];
        cuda_ok(cudaSetDevice(L.device), "lora setDevice");
        if (slot.d_A) cudaFree(slot.d_A);
        if (slot.d_B) cudaFree(slot.d_B);
        slot.d_A = dev_alloc<float>(L.device, nA);
        slot.d_B = dev_alloc<float>(L.device, nB);
        cuda_ok(cudaMemcpy(slot.d_A, hA.data(), nA * sizeof(float), cudaMemcpyHostToDevice), "lora H2D A");
        cuda_ok(cudaMemcpy(slot.d_B, hB.data(), nB * sizeof(float), cudaMemcpyHostToDevice), "lora H2D B");
        slot.in_dim = static_cast<int>(in_d);
        slot.out_dim = static_cast<int>(out_d);
        slot.rank = static_cast<int>(rank);
        slot.scale = sc;
        max_r = std::max(max_r, slot.rank);
        ++loaded;
    }
    std::fclose(f);
    if (max_r > lora_max_rank_) {
        lora_max_rank_ = max_r;
        for (auto & rt : runtimes_) {
            cuda_ok(cudaSetDevice(rt.device), "lora tmp setDevice");
            if (rt.d_lora_tmp) cudaFree(rt.d_lora_tmp);
            rt.d_lora_tmp = dev_alloc<float>(rt.device, static_cast<size_t>(max_batch_) * lora_max_rank_);
        }
    }
    has_any_lora_ = (loaded > 0);
    invalidate_graphs();
    std::printf("[Inkling2] Loaded RKLO v1 LoRA: %s (%d matrices, max_rank=%d)\n",
                rklo_path.c_str(), loaded, max_r);
}

void Inkling2LoopModel::load_resmoe(const std::string & gguf_path, float scale) {
    if (layers_.empty()) {
        throw std::runtime_error("Inkling2 load_resmoe: base model must be loaded first");
    }
    auto sg = ShardedGguf::open(gguf_path);
    int n_exp  = read_first_int_or_u64(sg, "res_moe.expert_count", 0);
    int k_used = read_first_int_or_u64(sg, "res_moe.expert_used_count", 2);
    int ff     = 0;
    int loaded = 0;
    size_t total_bytes = 0;
    DType exp_dtype = DType::Q8_0;

    for (int ip = 0; ip < cfg_.n_phys; ++ip) {
        const std::string p = "blk." + std::to_string(ip) + ".";
        const std::string n_gate = p + "res_ffn_gate_inp.weight";
        const std::string n_gu   = p + "res_ffn_gate_up_exps.weight";
        const std::string n_dn   = p + "res_ffn_down_exps.weight";
        if (!sg.find_tensor(n_gate).info) continue;

        auto & L = layers_[ip];
        L.res_ffn_gate_inp     = pool_.upload(sg, n_gate, L.device, false, true);
        L.res_ffn_gate_up_exps = pool_.upload(sg, n_gu,   L.device, false, true);
        L.res_ffn_down_exps    = pool_.upload(sg, n_dn,   L.device, false, true);

        const int l_exp = static_cast<int>(L.res_ffn_gate_up_exps.ne[2]);
        const int l_ff  = static_cast<int>(L.res_ffn_gate_up_exps.ne[1] / 2);
        if (n_exp == 0) n_exp = l_exp;
        if (ff == 0) {
            ff = l_ff;
            exp_dtype = L.res_ffn_gate_up_exps.dtype;
        }
        if (static_cast<int>(L.res_ffn_gate_inp.ne[0]) != cfg_.n_embd ||
            static_cast<int>(L.res_ffn_gate_inp.ne[1]) != n_exp ||
            static_cast<int>(L.res_ffn_gate_up_exps.ne[0]) != cfg_.n_embd ||
            static_cast<int>(L.res_ffn_gate_up_exps.ne[1]) != 2 * ff ||
            l_exp != n_exp ||
            static_cast<int>(L.res_ffn_down_exps.ne[0]) != ff ||
            static_cast<int>(L.res_ffn_down_exps.ne[1]) != cfg_.n_embd ||
            static_cast<int>(L.res_ffn_down_exps.ne[2]) != n_exp) {
            throw std::runtime_error("Inkling2 load_resmoe: shape mismatch at layer " + std::to_string(ip));
        }
        if ((ff & 31) != 0) {
            throw std::runtime_error("Inkling2 load_resmoe: expert intermediate_size must be divisible by 32");
        }
        L.has_res_moe = true;
        total_bytes += L.res_ffn_gate_inp.nbytes + L.res_ffn_gate_up_exps.nbytes + L.res_ffn_down_exps.nbytes;
        ++loaded;
    }

    pool_.release_staging();
    for (const auto & rt : runtimes_) {
        cuda_ok(cudaSetDevice(rt.device), "resmoe sync setDevice");
        cuda_ok(cudaDeviceSynchronize(), "resmoe load sync");
    }
    if (loaded == 0) {
        throw std::runtime_error("Inkling2 load_resmoe: no blk.{ip}.res_ffn_* tensors found in " + gguf_path);
    }
    if (n_exp > cfg_.n_expert || k_used <= 0 || k_used > n_exp || k_used > cfg_.n_expert_used) {
        throw std::runtime_error("Inkling2 load_resmoe: invalid (n_expert, k_used) for host scratch");
    }

    res_moe_path_     = gguf_path;
    res_moe_layers_   = loaded;
    res_moe_n_expert_ = n_exp;
    res_moe_k_used_   = k_used;
    res_moe_ff_       = ff;
    res_moe_scale_    = scale;
    invalidate_graphs();
    std::printf("[Inkling2] Loaded ResidualMoEBank: %s (%d phys layers, E=%d, k=%d, ff=%d, dtype=%s, scale=%.3f, %.2f MiB)\n",
                gguf_path.c_str(), loaded, n_exp, k_used, ff, dtype_traits(exp_dtype).name,
                scale, total_bytes / (1024.0 * 1024.0));
}

void Inkling2LoopModel::load(const std::string & gguf_path,
                             const std::vector<int> & gpu_ids,
                             int max_ctx,
                             KvCacheType kv_type) {
    if (gpu_ids.empty()) throw std::runtime_error("Inkling2LoopModel::load requires >= 1 GPU");

    const auto t0 = std::chrono::steady_clock::now();
    auto sg = ShardedGguf::open(gguf_path);
    const std::string arch = sg.get_str("general.architecture");
    cfg_ = parse_inkling2_config(sg, max_ctx, kv_type);

    // 1-GPU: all on gpu_ids[0].
    // 2+-GPU:
    //   - symmetric (postlude_split_ip_ < 0): GPU0 = prelude + postlude + embd/out, GPU1 = entire looped core
    //   - asymmetric (postlude_split_ip_ >= core_end): when GPU1 cannot fit the looped core (e.g. 16 GiB P100 +
    //     6 GiB GTX 1060), keep embd + prelude + looped core + [core_end, postlude_split_ip_) on GPU0 and place
    //     [postlude_split_ip_, n_phys) + output head on GPU1 (only 1 GPU-to-GPU hop per token!).
    const bool two_gpu = (gpu_ids.size() >= 2 && cfg_.n_passes > 1);
    expert_split_mode_ = false;
    split_e_           = 0;
    layer_split_e_.assign(cfg_.n_phys, cfg_.n_expert);
    postlude_split_ip_ = -1;
    runtimes_.resize(two_gpu ? 2 : 1);
    runtimes_[0].device = gpu_ids[0];
    if (two_gpu) runtimes_[1].device = gpu_ids[1];

    const int d_kv = cfg_.n_head_kv * cfg_.head_dim; // 1024
    auto kv_bytes_for = [&](int cap) -> size_t {
        if (kv_type == KvCacheType::Q8_0) return static_cast<size_t>(cap) * (d_kv / 32) * sizeof(BlockQ8_0);
        if (kv_type == KvCacheType::Q4_0) return static_cast<size_t>(cap) * (d_kv / 32) * sizeof(BlockQ4_0);
        return static_cast<size_t>(cap) * d_kv * sizeof(uint16_t);
    };

    const bool ctrl_f16 = (std::getenv("ROOKERY_INK2_CTRL_F32") == nullptr || std::atoi(std::getenv("ROOKERY_INK2_CTRL_F32")) == 0);

    if (two_gpu) {
        auto tbytes = [&](const std::string & name) -> size_t {
            auto loc = sg.find_tensor(name);
            return loc.info ? loc.info->nbytes : 0;
        };
        std::vector<size_t> layer_b(cfg_.n_phys, 0);
        size_t total_exp_b = 0;
        size_t non_exp_b   = 0;
        bool all_exps_sliceable = (cfg_.n_embd <= 4096 && cfg_.n_expert_used <= 16 && cfg_.n_expert > 1);
        for (int ip = 0; ip < cfg_.n_phys; ++ip) {
            const std::string p = "blk." + std::to_string(ip) + ".";
            size_t b = (ctrl_f16 ? 7ULL : 12ULL) * 1024 * 1024; // norms/convs/loop-ctrl overhead
            const size_t eb = tbytes(p + "ffn_gate_up_exps.weight") + tbytes(p + "ffn_down_exps.weight");
            const size_t ab = tbytes(p + "attn_q.weight") + tbytes(p + "attn_k.weight") + tbytes(p + "attn_v.weight")
                            + tbytes(p + "attn_output.weight") + tbytes(p + "attn_gate.weight");
            layer_b[ip]  = b + eb + ab;
            total_exp_b += eb;
            non_exp_b   += b + ab;
            auto loc_gu = sg.find_tensor(p + "ffn_gate_up_exps.weight");
            auto loc_dn = sg.find_tensor(p + "ffn_down_exps.weight");
            if (!loc_gu.info || !loc_dn.info ||
                !((loc_gu.info->dtype == DType::IQ4_NL && loc_dn.info->dtype == DType::IQ4_NL) ||
                  (loc_gu.info->dtype == DType::Q8_0   && loc_dn.info->dtype == DType::Q8_0))) {
                all_exps_sliceable = false;
            }
        }
        const size_t embd_b = tbytes("token_embd.weight");
        const size_t out_b  = tbytes("output.weight");
        non_exp_b += out_b;
        size_t core_b = 0;
        for (int ip = cfg_.core_start; ip < cfg_.core_end; ++ip) core_b += layer_b[ip];

        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        cudaSetDevice(runtimes_[0].device); cudaMemGetInfo(&free0, &tot0);
        cudaSetDevice(runtimes_[1].device); cudaMemGetInfo(&free1, &tot1);
        const int sm0 = device_sm_version(runtimes_[0].device);
        const int sm1 = device_sm_version(runtimes_[1].device);

        const size_t core_margin = 1400ULL * 1024 * 1024;
        const bool is_asym_hw = (free1 < core_b + core_margin) || (free0 > free1 * 14 / 10) || (sm0 != sm1);
        const bool allow_es   = (std::getenv("ROOKERY_INK2_EXPERT_SPLIT") == nullptr ||
                                 std::atoi(std::getenv("ROOKERY_INK2_EXPERT_SPLIT")) != 0);

        if (is_asym_hw && allow_es && all_exps_sliceable) {
            size_t kv0_all = 0;
            for (int il = 0; il < cfg_.n_slots; ++il) {
                const int ip = (il < cfg_.n_phys)
                    ? il : (cfg_.core_start + (il - cfg_.n_phys) % (cfg_.core_end - cfg_.core_start));
                kv0_all += 2 * kv_bytes_for(cfg_.is_swa[ip] ? cfg_.swa_cap : cfg_.max_ctx);
            }
            const double bytes_per_e = static_cast<double>(total_exp_b) / static_cast<double>(cfg_.n_expert);
            // GPU0 holds all 24 layers + 48 KV/conv slots + runtime (~460 MiB) + CUDA/cuBLAS/Graph (~240 MiB) + safety (~160 MiB)
            const size_t es_rt0   = 860ULL << 20;
            const size_t es_load0 = std::max<size_t>(out_b, 512ULL << 20) + (220ULL << 20);
            // GPU1 holds cold tok_embd + [split_e_, n_expert) + ZERO KV + minimal worker buffers (~360 MiB)
            const size_t es_rt1   = 360ULL << 20;
            const size_t es_load1 = std::max<size_t>(embd_b, 384ULL << 20) + (200ULL << 20);

            int max_se = -1;
            for (int se = cfg_.n_expert - 1; se >= 1; --se) {
                const size_t w0 = non_exp_b + static_cast<size_t>(se * bytes_per_e);
                if (w0 + kv0_all + es_rt0 <= free0 && w0 + es_load0 <= free0) { max_se = se; break; }
            }
            int min_se = cfg_.n_expert;
            for (int se = 1; se < cfg_.n_expert; ++se) {
                const size_t w1 = embd_b + static_cast<size_t>((cfg_.n_expert - se) * bytes_per_e);
                if (w1 + std::max(es_rt1, es_load1) <= free1) { min_se = se; break; }
            }

            // Core-priority planner: keep 3x-looped core [core_start, core_end) 100% on GPU0 when non-core fits GPU1!
            size_t core_exp_b = 0, nc_iq4_exp_b = 0, nc_q8_exp_b = 0;
            for (int ip = 0; ip < cfg_.n_phys; ++ip) {
                const std::string p = "blk." + std::to_string(ip) + ".";
                const size_t eb = tbytes(p + "ffn_gate_up_exps.weight") + tbytes(p + "ffn_down_exps.weight");
                if (ip >= cfg_.core_start && ip < cfg_.core_end) {
                    core_exp_b += eb;
                } else {
                    auto loc_gu = sg.find_tensor(p + "ffn_gate_up_exps.weight");
                    if (loc_gu.info && loc_gu.info->dtype == DType::Q8_0) nc_q8_exp_b += eb;
                    else                                                  nc_iq4_exp_b += eb;
                }
            }
            auto try_plan = [&](int core_e, int iq4_e, int q8_e) -> bool {
                const double inv_e = 1.0 / static_cast<double>(cfg_.n_expert);
                const size_t w0 = non_exp_b
                    + static_cast<size_t>(core_e * core_exp_b * inv_e)
                    + static_cast<size_t>(iq4_e  * nc_iq4_exp_b * inv_e)
                    + static_cast<size_t>(q8_e   * nc_q8_exp_b * inv_e);
                const size_t w1 = embd_b
                    + static_cast<size_t>((cfg_.n_expert - core_e) * core_exp_b * inv_e)
                    + static_cast<size_t>((cfg_.n_expert - iq4_e)  * nc_iq4_exp_b * inv_e)
                    + static_cast<size_t>((cfg_.n_expert - q8_e)   * nc_q8_exp_b * inv_e);
                return (w0 + kv0_all + es_rt0 <= free0) && (w0 + es_load0 <= free0) && (w1 + std::max(es_rt1, es_load1) <= free1);
            };

            int chosen_core = -1, chosen_iq4 = -1, chosen_q8 = -1;
            const char * ov_core = std::getenv("ROOKERY_INK2_CORE_E");
            const char * ov_iq4  = std::getenv("ROOKERY_INK2_IQ4_E");
            const char * ov_q8   = std::getenv("ROOKERY_INK2_Q8_E");
            const char * ov_all  = std::getenv("ROOKERY_INK2_SPLIT_E");

            if (ov_core || ov_iq4 || ov_q8) {
                chosen_core = ov_core ? std::atoi(ov_core) : cfg_.n_expert;
                chosen_iq4  = ov_iq4  ? std::atoi(ov_iq4)  : cfg_.n_expert;
                chosen_q8   = ov_q8   ? std::atoi(ov_q8)   : (cfg_.n_expert / 2);
            } else if (ov_all) {
                int v = std::max(1, std::min(cfg_.n_expert - 1, std::atoi(ov_all)));
                chosen_core = chosen_iq4 = chosen_q8 = v;
            } else {
                // Priority 1: if 100% of all 24 layers fit on GPU0 (only cold token_embd on GPU1), ZERO MoE syncs!
                if (try_plan(cfg_.n_expert, cfg_.n_expert, cfg_.n_expert)) {
                    chosen_core = chosen_iq4 = chosen_q8 = cfg_.n_expert;
                } else {
                    // Priority 1b: if 3x-looped core fits 100% on GPU0 while non-core still keeps >=70% on GPU0,
                    // eliminate all 36 core GPU-to-GPU syncs!
                    const int min_nc_for_full_core = (cfg_.n_expert * 70 + 99) / 100;
                    for (int nce = cfg_.n_expert - 1; nce >= min_nc_for_full_core; --nce) {
                        if (try_plan(cfg_.n_expert, nce, nce)) {
                            chosen_core = cfg_.n_expert;
                            chosen_iq4  = nce;
                            chosen_q8   = nce;
                            break;
                        }
                    }
                    // Priority 2: throughput-balanced concurrent expert-split across all 24 layers,
                    // giving 3x-looped core slightly higher share (+6%) and heavy Q8_0 layers full share on fast GPU0!
                    if (chosen_core < 0) {
                        int bw0_w = 1, bw0_c = 1, bw1_w = 1, bw1_c = 1, sm0_n = 1, sm1_n = 1;
                        cudaDeviceGetAttribute(&bw0_w, cudaDevAttrGlobalMemoryBusWidth, runtimes_[0].device);
                        cudaDeviceGetAttribute(&bw0_c, cudaDevAttrMemoryClockRate,      runtimes_[0].device);
                        cudaDeviceGetAttribute(&bw1_w, cudaDevAttrGlobalMemoryBusWidth, runtimes_[1].device);
                        cudaDeviceGetAttribute(&bw1_c, cudaDevAttrMemoryClockRate,      runtimes_[1].device);
                        cudaDeviceGetAttribute(&sm0_n, cudaDevAttrMultiProcessorCount,  runtimes_[0].device);
                        cudaDeviceGetAttribute(&sm1_n, cudaDevAttrMultiProcessorCount,  runtimes_[1].device);
                        const double r_bw  = (static_cast<double>(bw0_w) * bw0_c) / std::max(1.0, static_cast<double>(bw1_w) * bw1_c);
                        const double r_sm  = static_cast<double>(sm0_n) / std::max(1.0, static_cast<double>(sm1_n));
                        const double r_eff = std::sqrt(r_bw * r_sm);
                        const double f_id  = std::max(0.1, std::min(0.95, r_eff / (r_eff + 1.0)));
                        const int ideal_se = static_cast<int>(std::round(f_id * cfg_.n_expert));

                        for (int base_e = std::min(cfg_.n_expert - 1, ideal_se); base_e >= 1; --base_e) {
                            const int ce = std::min(cfg_.n_expert - 1, base_e + 8);
                            const int qe = base_e;
                            const int ie = std::max(1, base_e - 8);
                            if (try_plan(ce, ie, qe)) {
                                chosen_core = ce;
                                chosen_iq4  = ie;
                                chosen_q8   = qe;
                                break;
                            }
                        }
                        if (chosen_core < 0 && min_se <= max_se) {
                            int chosen_se = std::max(min_se, std::min(max_se, ideal_se));
                            chosen_core = chosen_iq4 = chosen_q8 = chosen_se;
                        }
                    }
                }
            }

            if (chosen_core > 0) {
                expert_split_mode_ = true;
                split_e_           = chosen_q8;
                for (int ip = 0; ip < cfg_.n_phys; ++ip) {
                    if (ip >= cfg_.core_start && ip < cfg_.core_end) {
                        layer_split_e_[ip] = chosen_core;
                    } else {
                        auto loc_gu = sg.find_tensor("blk." + std::to_string(ip) + ".ffn_gate_up_exps.weight");
                        layer_split_e_[ip] = (loc_gu.info && loc_gu.info->dtype == DType::Q8_0) ? chosen_q8 : chosen_iq4;
                    }
                }
            }
        }

        if (!expert_split_mode_ && free1 < core_b + core_margin) {
            // Pick largest split_ip in [core_end, n_phys-1] that fits both GPUs during both
            // weight upload (staging peak, freed before KV alloc) AND runtime (weights + KV + runtime).
            const size_t staging_peak0 = std::max<size_t>(out_b, 384ULL << 20);
            const size_t staging_peak1 = std::max<size_t>(embd_b, 384ULL << 20);
            const size_t load_margin0  = staging_peak0 + (220ULL << 20);
            const size_t load_margin1  = staging_peak1 + (220ULL << 20);
            const size_t rt_margin0    = 600ULL << 20;
            const size_t rt_margin1    = 580ULL << 20;
            int best_s = -1;
            for (int s = cfg_.n_phys - 1; s >= cfg_.core_end; --s) {
                size_t g0 = out_b, g1 = embd_b;
                for (int ip = 0; ip < s; ++ip) g0 += layer_b[ip];
                for (int ip = s; ip < cfg_.n_phys; ++ip) g1 += layer_b[ip];
                size_t kv0 = 0, kv1 = 0;
                for (int il = 0; il < cfg_.n_slots; ++il) {
                    const int ip = (il < cfg_.n_phys)
                        ? il : (cfg_.core_start + (il - cfg_.n_phys) % (cfg_.core_end - cfg_.core_start));
                    const size_t kb = 2 * kv_bytes_for(cfg_.is_swa[ip] ? cfg_.swa_cap : cfg_.max_ctx);
                    if (ip < s) kv0 += kb; else kv1 += kb;
                }
                const bool ok0 = (g0 + load_margin0 <= free0) && (g0 + kv0 + rt_margin0 <= free0);
                const bool ok1 = (g1 + load_margin1 <= free1) && (g1 + kv1 + rt_margin1 <= free1);
                if (ok0 && ok1) {
                    best_s = s;
                    break;
                }
            }
            if (best_s < 0) {
                // Fallback: maximize minimum remaining VRAM slack across both GPUs (including KV!)
                int64_t best_slack = INT64_MIN;
                const size_t rt_est = 460ULL << 20;
                for (int s = cfg_.n_phys - 1; s >= cfg_.core_end; --s) {
                    size_t g0 = out_b, g1 = embd_b;
                    for (int ip = 0; ip < s; ++ip) g0 += layer_b[ip];
                    for (int ip = s; ip < cfg_.n_phys; ++ip) g1 += layer_b[ip];
                    size_t kv0 = 0, kv1 = 0;
                    for (int il = 0; il < cfg_.n_slots; ++il) {
                        const int ip = (il < cfg_.n_phys)
                            ? il : (cfg_.core_start + (il - cfg_.n_phys) % (cfg_.core_end - cfg_.core_start));
                        const size_t kb = 2 * kv_bytes_for(cfg_.is_swa[ip] ? cfg_.swa_cap : cfg_.max_ctx);
                        if (ip < s) kv0 += kb; else kv1 += kb;
                    }
                    const int64_t s0 = static_cast<int64_t>(free0) - static_cast<int64_t>(std::max(g0 + load_margin0, g0 + kv0 + rt_est));
                    const int64_t s1 = static_cast<int64_t>(free1) - static_cast<int64_t>(std::max(g1 + load_margin1, g1 + kv1 + rt_est));
                    const int64_t slack = std::min(s0, s1);
                    if (slack > best_slack) { best_slack = slack; best_s = s; }
                }
            }
            postlude_split_ip_ = best_s;
        }

        int can01 = 0, can10 = 0;
        cudaDeviceCanAccessPeer(&can01, runtimes_[0].device, runtimes_[1].device);
        cudaDeviceCanAccessPeer(&can10, runtimes_[1].device, runtimes_[0].device);
        if (can01) { cudaSetDevice(runtimes_[0].device); cudaDeviceEnablePeerAccess(runtimes_[1].device, 0); cudaGetLastError(); }
        if (can10) { cudaSetDevice(runtimes_[1].device); cudaDeviceEnablePeerAccess(runtimes_[0].device, 0); cudaGetLastError(); }
    }

    const bool asym = (two_gpu && !expert_split_mode_ && postlude_split_ip_ >= 0);
    const size_t embd_rt_idx = (asym || expert_split_mode_) ? 1 : 0; // cold token_embd on GPU1 in asym/expert-split
    const size_t head_rt_idx = 0;                                    // hot output lm_head ALWAYS on GPU0!

    auto phys_dev = [&](int ip) -> int {
        if (!two_gpu || expert_split_mode_) return runtimes_[0].device;
        if (asym) {
            return (ip >= postlude_split_ip_) ? runtimes_[1].device : runtimes_[0].device;
        }
        return (ip >= cfg_.core_start && ip < cfg_.core_end) ? runtimes_[1].device : runtimes_[0].device;
    };

    layers_.resize(cfg_.n_phys);
    slot_device_.resize(cfg_.n_slots, runtimes_[0].device);
    k_cache_.assign(cfg_.n_slots, nullptr);
    v_cache_.assign(cfg_.n_slots, nullptr);
    conv_k_.assign(cfg_.n_slots, nullptr);
    conv_v_.assign(cfg_.n_slots, nullptr);
    conv_attn_.assign(cfg_.n_slots, nullptr);
    conv_ffn_.assign(cfg_.n_slots, nullptr);

    // Parallel weight upload across the 1 or 2 active GPUs
    std::vector<std::thread> load_threads;
    std::vector<std::exception_ptr> load_errs(runtimes_.size(), nullptr);
    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        load_threads.emplace_back([&, gi]() {
            try {
                const int dev = runtimes_[gi].device;
                cuda_ok(cudaSetDevice(dev), "inkling2 parallel load setDevice");

                if (gi == embd_rt_idx) {
                    tok_embd_         = pool_.upload(sg, "token_embd.weight",       dev, false);
                }
                if (gi == 0) {
                    tok_norm_         = pool_.upload(sg, "token_embd_norm.weight",  dev, false);
                }
                if (gi == (asym ? 1u : 0u)) {
                    output_res_query_ = pool_.upload(sg, "output_res_query.weight", dev, false);
                    output_norm_      = pool_.upload(sg, "output_norm.weight",      dev, false);
                }
                if (gi == head_rt_idx) {
                    output_           = pool_.upload(sg, "output.weight",           dev, false);
                }

                for (int ip = 0; ip < cfg_.n_phys; ++ip) {
                    if (phys_dev(ip) != dev) continue;
                    auto & L = layers_[ip];
                    const std::string p = "blk." + std::to_string(ip) + ".";
                    L.device = dev;
                    L.is_swa = cfg_.is_swa[ip];

                    L.wq              = pool_.upload(sg, p + "attn_q.weight",        dev, false);
                    L.wk              = pool_.upload(sg, p + "attn_k.weight",        dev, false);
                    L.wv              = pool_.upload(sg, p + "attn_v.weight",        dev, false);
                    L.wo              = pool_.upload(sg, p + "attn_output.weight",   dev, false);
                    L.wqkv_gate       = pool_.upload(sg, p + "attn_gate.weight",     dev, false);
                    L.attn_q_clip     = pool_.upload(sg, p + "attn_q_clip.weight",   dev, false);
                    L.attn_sink_proj  = pool_.upload(sg, p + "attn_sink_proj.weight",dev, false);
                    L.attn_rel        = pool_.upload(sg, p + "attn_rel.weight",      dev, false);
                    L.attn_rel_bias   = pool_.upload(sg, p + "attn_rel_bias.weight", dev, false);
                    L.attn_rel_clip   = pool_.upload(sg, p + "attn_rel_clip.weight", dev, false);
                    L.attn_k_conv     = pool_.upload(sg, p + "attn_k_conv.weight",   dev, false);
                    L.attn_v_conv     = pool_.upload(sg, p + "attn_v_conv.weight",   dev, false);
                    L.attn_post_conv  = pool_.upload(sg, p + "attn_post_conv.weight",dev, false);
                    L.ffn_post_conv   = pool_.upload(sg, p + "ffn_post_conv.weight", dev, false);

                    if (L.is_swa) {
                        L.attn_norm = pool_.upload(sg, p + "attn_norm.weight", dev, false);
                    } else {
                        L.attn_q_inp_norm  = pool_.upload(sg, p + "attn_q_inp_norm.weight",  dev, false);
                        L.attn_k_inp_norm  = pool_.upload(sg, p + "attn_k_inp_norm.weight",  dev, false);
                        L.attn_v_inp_norm  = pool_.upload(sg, p + "attn_v_inp_norm.weight",  dev, false);
                        L.attn_k_conv_proj = pool_.upload(sg, p + "attn_k_conv_proj.weight", dev, false);
                        L.attn_v_conv_proj = pool_.upload(sg, p + "attn_v_conv_proj.weight", dev, false);
                    }

                    if (ip > 0) {
                        L.attn_res_query = pool_.upload(sg, p + "attn_res_query.weight", dev, false);
                    }
                    L.ffn_res_query    = pool_.upload(sg, p + "ffn_res_query.weight",    dev, false);
                    L.ffn_norm         = pool_.upload(sg, p + "ffn_norm.weight",         dev, false);
                    L.ffn_gate_inp     = pool_.upload(sg, p + "ffn_gate_inp.weight",     dev, false);
                    L.ffn_exp_probs_b  = pool_.upload(sg, p + "exp_probs_b.bias",        dev, false, false);
                    if (expert_split_mode_ && layer_split_e_[ip] < cfg_.n_expert) {
                        const int se = layer_split_e_[ip];
                        L.ffn_gate_up_exps = pool_.upload_expert_slice(sg, p + "ffn_gate_up_exps.weight", dev, 0, se, false);
                        L.ffn_down_exps    = pool_.upload_expert_slice(sg, p + "ffn_down_exps.weight",    dev, 0, se, false);
                    } else {
                        L.ffn_gate_up_exps = pool_.upload(sg, p + "ffn_gate_up_exps.weight", dev, false);
                        L.ffn_down_exps    = pool_.upload(sg, p + "ffn_down_exps.weight",    dev, false);
                    }

                    if (ip >= cfg_.core_start && ip < cfg_.core_end && cfg_.n_passes > 1) {
                        L.has_loop_ctrl = true;
                        L.loop.msg_query = pool_.upload(sg, p + "loop_msg_query.weight", dev, false);
                        static const char * cnames[4] = {"q", "k", "v", "ffn"};
                        for (int c = 0; c < 4; ++c) {
                            const std::string cpfx = p + "loop_" + cnames[c] + "_ctrl_";
                            if (ctrl_f16) {
                                L.loop.ctrl_down[c]   = pool_.upload_as_f16(sg, cpfx + "down.weight",   dev);
                                L.loop.ctrl_gain[c]   = pool_.upload_as_f16(sg, cpfx + "gain.weight",   dev);
                                L.loop.ctrl_forget[c] = pool_.upload_as_f16(sg, cpfx + "forget.weight", dev);
                            } else {
                                L.loop.ctrl_down[c]   = pool_.upload(sg, cpfx + "down.weight",   dev, false);
                                L.loop.ctrl_gain[c]   = pool_.upload(sg, cpfx + "gain.weight",   dev, false);
                                L.loop.ctrl_forget[c] = pool_.upload(sg, cpfx + "forget.weight", dev, false);
                            }
                        }
                    }
                }

                if (expert_split_mode_ && gi == 1) {
                    for (int ip = 0; ip < cfg_.n_phys; ++ip) {
                        const int se = layer_split_e_[ip];
                        if (se >= cfg_.n_expert) continue;
                        const std::string p = "blk." + std::to_string(ip) + ".";
                        layers_[ip].ffn_gate_up_exps_r = pool_.upload_expert_slice(sg, p + "ffn_gate_up_exps.weight", dev, se, cfg_.n_expert, false);
                        layers_[ip].ffn_down_exps_r    = pool_.upload_expert_slice(sg, p + "ffn_down_exps.weight",    dev, se, cfg_.n_expert, false);
                    }
                }



                cuda_ok(cudaDeviceSynchronize(), "inkling2 load sync");
            } catch (...) {
                load_errs[gi] = std::current_exception();
            }
        });
    }
    for (auto & th : load_threads) th.join();
    for (auto & ep : load_errs) if (ep) std::rethrow_exception(ep);
    pool_.release_staging();

    // Allocate logical KV caches & ShortConv states AFTER staging is freed (saves ~722 MiB peak VRAM!)
    for (int il = 0; il < cfg_.n_slots; ++il) {
        const int ip = (il < cfg_.n_phys)
            ? il
            : (cfg_.core_start + (il - cfg_.n_phys) % (cfg_.core_end - cfg_.core_start));
        const int dev = phys_dev(ip);
        slot_device_[il] = dev;
        cuda_ok(cudaSetDevice(dev), "inkling2 kv alloc setDevice");
        const int cap = cfg_.is_swa[ip] ? cfg_.swa_cap : cfg_.max_ctx;
        const size_t kb = kv_bytes_for(cap);
        cuda_ok(cudaMalloc(&k_cache_[il], kb), "inkling2 malloc k_cache");
        cuda_ok(cudaMalloc(&v_cache_[il], kb), "inkling2 malloc v_cache");
        conv_k_[il]    = dev_alloc<float>(dev, static_cast<size_t>(cfg_.n_conv - 1) * d_kv);
        conv_v_[il]    = dev_alloc<float>(dev, static_cast<size_t>(cfg_.n_conv - 1) * d_kv);
        conv_attn_[il] = dev_alloc<float>(dev, static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd);
        conv_ffn_[il]  = dev_alloc<float>(dev, static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd);
    }

    // Allocate per-GPU runtime buffers & cuBLAS handles
    const int d_q      = cfg_.n_head * cfg_.head_dim; // 3072
    const int n_ext    = std::max(cfg_.swa_window, cfg_.n_rel_extent);
    const size_t B     = static_cast<size_t>(max_batch_);
    const size_t H     = static_cast<size_t>(cfg_.n_embd);
    const size_t scratch_b = 80ULL * 1024 * 1024; // 128 MiB: covers FlashAttn Global prefill + grouped MoE + Q8_0 cuBLAS

    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        auto & rt = runtimes_[gi];
        const int dev = rt.device;
        const bool is_es_worker = (expert_split_mode_ && gi == 1);
        cuda_ok(cudaSetDevice(dev), "inkling2 rt setDevice");
        cuda_ok(cudaStreamCreate(&rt.stream), "inkling2 stream");
        cuda_ok(cudaEventCreateWithFlags(&rt.done_event, cudaEventDisableTiming), "inkling2 event");
        if (cublasCreate(&rt.cublas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
        if (device_has_tensor_cores(dev)) cublasSetMathMode(rt.cublas, CUBLAS_TENSOR_OP_MATH);

        if (is_es_worker) {
            // Minimal worker buffers on GPU 1 (zero KV, zero attn/depth-mix/loop-ctrl buffers!)
            rt.d_inp_sa  = dev_alloc<float>(dev, B * H);
            rt.d_x_norm  = dev_alloc<float>(dev, B * H);
            rt.d_moe_raw = dev_alloc<float>(dev, B * H);
            rt.d_top_ids = dev_alloc<int32_t>(dev, B * cfg_.n_expert_used);
            rt.d_top_w   = dev_alloc<float>(dev, B * cfg_.n_expert_used);
            rt.d_tokens  = dev_alloc<int32_t>(dev, B);
            rt.d_step_id = dev_alloc<int32_t>(dev, 1);
            rt.scratch_bytes = 64ULL << 20;
            cuda_ok(cudaMalloc(&rt.d_scratch, rt.scratch_bytes), "inkling2 worker scratch");
            continue;
        }

        rt.d_cur      = dev_alloc<float>(dev, B * H);
        rt.d_inp_sa   = dev_alloc<float>(dev, B * H);
        rt.d_ffn_inp  = dev_alloc<float>(dev, B * H);
        rt.d_prelude  = dev_alloc<float>(dev, B * H);
        rt.d_bank_out = dev_alloc<float>(dev, B * H);
        for (int i = 0; i < MAX_BLOCKS; ++i) rt.d_blocks[i] = dev_alloc<float>(dev, B * H);
        for (int i = 0; i < MAX_BANK; ++i)   rt.d_bank[i]   = dev_alloc<float>(dev, B * H);

        cuda_ok(cudaMalloc(&rt.d_block_ptrs, MAX_BLOCKS * sizeof(const float *)), "malloc d_block_ptrs");
        cuda_ok(cudaMalloc(&rt.d_bank_ptrs,  MAX_BANK   * sizeof(const float *)), "malloc d_bank_ptrs");
        const float * h_blk_ptrs[MAX_BLOCKS];
        for (int i = 0; i < MAX_BLOCKS; ++i) h_blk_ptrs[i] = rt.d_blocks[i];
        const float * h_bnk_ptrs[MAX_BANK];
        for (int i = 0; i < MAX_BANK; ++i)   h_bnk_ptrs[i] = rt.d_bank[i];
        cuda_ok(cudaMemcpy(rt.d_block_ptrs, h_blk_ptrs, sizeof(h_blk_ptrs), cudaMemcpyHostToDevice), "copy d_block_ptrs");
        cuda_ok(cudaMemcpy(rt.d_bank_ptrs,  h_bnk_ptrs, sizeof(h_bnk_ptrs), cudaMemcpyHostToDevice), "copy d_bank_ptrs");

        rt.d_mixed3    = dev_alloc<float>(dev, 3 * B * H);
        rt.d_messages  = dev_alloc<float>(dev, 4 * B * H);
        for (int i = 0; i < 3; ++i) rt.d_inputs[i] = dev_alloc<float>(dev, B * H);
        rt.d_ctrl_in   = dev_alloc<float>(dev, B * 2 * H);
        rt.d_ctrl_hid  = dev_alloc<float>(dev, B * std::max(1, cfg_.gate_rank));
        rt.d_ctrl_gain = dev_alloc<float>(dev, B * H);
        rt.d_ctrl_forg = dev_alloc<float>(dev, B * H);

        rt.d_q          = dev_alloc<float>(dev, B * d_q);
        rt.d_k_raw      = dev_alloc<float>(dev, B * d_kv);
        rt.d_v_raw      = dev_alloc<float>(dev, B * d_kv);
        rt.d_k          = dev_alloc<float>(dev, B * d_kv);
        rt.d_v          = dev_alloc<float>(dev, B * d_kv);
        rt.d_k_dyn      = dev_alloc<float>(dev, B * cfg_.n_head_kv * cfg_.n_conv);
        rt.d_v_dyn      = dev_alloc<float>(dev, B * cfg_.n_head_kv * cfg_.n_conv);
        rt.d_r          = dev_alloc<float>(dev, B * cfg_.n_head * cfg_.n_rel);
        rt.d_sinks      = dev_alloc<float>(dev, B * cfg_.n_head);
        rt.d_bias_table = dev_alloc<float>(dev, B * cfg_.n_head * (n_ext + 1));
        rt.d_attn_out   = dev_alloc<float>(dev, B * d_q);
        rt.d_attn_gate  = dev_alloc<float>(dev, B * d_q);
        rt.d_wo_raw     = dev_alloc<float>(dev, B * H);
        rt.d_sub_out    = dev_alloc<float>(dev, B * H);

        rt.d_x_norm     = dev_alloc<float>(dev, B * H);
        rt.d_router     = dev_alloc<float>(dev, B * cfg_.n_expert);
        rt.d_top_ids    = dev_alloc<int32_t>(dev, B * cfg_.n_expert_used);
        rt.d_top_w      = dev_alloc<float>(dev, B * cfg_.n_expert_used);
        rt.d_moe_raw    = dev_alloc<float>(dev, B * H);

        rt.d_pos        = dev_alloc<int32_t>(dev, B);
        if (gi == embd_rt_idx) {
            rt.d_tokens = dev_alloc<int32_t>(dev, B);
        }
        if (gi == head_rt_idx) {
            rt.d_logits = dev_alloc<float>(dev, cfg_.n_vocab_padded);
            rt.d_argmax = dev_alloc<int32_t>(dev, 1);
        }

        if (expert_split_mode_ && gi == 0) {
            rt.d_remote_out = dev_alloc<float>(dev, B * H);
            rt.d_step_id    = dev_alloc<int32_t>(dev, 1);
            cuda_ok(cudaEventCreateWithFlags(&rt.router_done, cudaEventDisableTiming), "inkling2 router_done");
        }

        cuda_ok(cudaMalloc(&rt.d_scratch, scratch_b), "inkling2 malloc scratch");
        rt.scratch_bytes = scratch_b;
    }

    if (expert_split_mode_) {
        const size_t n_es_slots = static_cast<size_t>(cfg_.n_slots) + 1; // 48 logical MoE slots + 1 tok_embd slot
        const size_t slot_bytes = n_es_slots * sizeof(Ink2ExpertSplitHostSlot);
        cuda_ok(cudaSetDevice(runtimes_[0].device), "es host alloc setDevice0");
        cuda_ok(cudaHostAlloc(&h_split_slots_, slot_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "es cudaHostAlloc");
        std::memset(h_split_slots_, 0, slot_bytes);
        cuda_ok(cudaHostGetDevicePointer(&d_split_slots_0_, h_split_slots_, 0), "es getDevPtr0");
        cuda_ok(cudaSetDevice(runtimes_[1].device), "es host alloc setDevice1");
        cuda_ok(cudaHostGetDevicePointer(&d_split_slots_1_, h_split_slots_, 0), "es getDevPtr1");
        split_step_id_ = 0;
    }

    reset_state();

    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[Inkling2] Loaded %s (%d phys -> %d logical slots, core=[%d,%d)x%d) in %.2f s across %zu GPU(s):",
                arch.c_str(), cfg_.n_phys, cfg_.n_slots, cfg_.core_start, cfg_.core_end, cfg_.n_passes,
                sec, runtimes_.size());
    for (size_t gi = 0; gi < runtimes_.size(); ++gi) {
        std::printf(" GPU%d(%.2f GiB weights)", runtimes_[gi].device,
                    pool_.bytes_on_device(runtimes_[gi].device) / (1024.0 * 1024.0 * 1024.0));
    }
    if (runtimes_.size() >= 2) {
        if (expert_split_mode_) {
            const int c_e = (cfg_.core_start < cfg_.n_phys) ? layer_split_e_[cfg_.core_start] : cfg_.n_expert;
            const int p_e = layer_split_e_[0];
            const int q_e = layer_split_e_[cfg_.n_phys - 1];
            std::printf(" [expert-split:core=%d,iq4=%d,q8=%d/%d(concurrent)]", c_e, p_e, q_e, cfg_.n_expert);
        } else if (postlude_split_ip_ >= 0) {
            std::printf(" [asym:0..%d->%d..%d]", postlude_split_ip_ - 1, postlude_split_ip_, cfg_.n_phys - 1);
        } else {
            std::printf(" [sym:core-on-gpu1]");
        }
    }
    std::printf(" | ctx=%d (SWA cap=%d, KV=%s)\n", cfg_.max_ctx, cfg_.swa_cap, kv_cache_type_name(cfg_.kv_type));
    for (const auto & rt : runtimes_) {
        cudaSetDevice(rt.device);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::printf("  GPU%d: VRAM used %.2f / %.2f GiB (%.2f GiB free)\n",
                    rt.device,
                    static_cast<double>(tb - fb) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(tb) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(fb) / (1024.0 * 1024.0 * 1024.0));
    }
}

void Inkling2LoopModel::reset_state() {
    const int d_kv = cfg_.n_head_kv * cfg_.head_dim;
    const size_t kv_bytes   = static_cast<size_t>(cfg_.n_conv - 1) * d_kv * sizeof(float);
    const size_t embd_bytes = static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd * sizeof(float);
    for (int il = 0; il < cfg_.n_slots; ++il) {
        cuda_ok(cudaSetDevice(slot_device_[il]), "inkling2 reset setDevice");
        cuda_ok(cudaMemset(conv_k_[il],    0, kv_bytes),   "zero conv_k");
        cuda_ok(cudaMemset(conv_v_[il],    0, kv_bytes),   "zero conv_v");
        cuda_ok(cudaMemset(conv_attn_[il], 0, embd_bytes), "zero conv_attn");
        cuda_ok(cudaMemset(conv_ffn_[il],  0, embd_bytes), "zero conv_ffn");
    }
}

void Inkling2LoopModel::save_conv_checkpoint(ConvCheckpoint & out, int pos) const {
    const int d_kv = cfg_.n_head_kv * cfg_.head_dim;
    const size_t n_kv   = static_cast<size_t>(cfg_.n_conv - 1) * d_kv;
    const size_t n_embd = static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd;
    out.pos = pos;
    out.conv_k.resize(cfg_.n_slots);
    out.conv_v.resize(cfg_.n_slots);
    out.conv_attn.resize(cfg_.n_slots);
    out.conv_ffn.resize(cfg_.n_slots);
    for (int il = 0; il < cfg_.n_slots; ++il) {
        cuda_ok(cudaSetDevice(slot_device_[il]), "inkling2 save_cp setDevice");
        out.conv_k[il].resize(n_kv);
        out.conv_v[il].resize(n_kv);
        out.conv_attn[il].resize(n_embd);
        out.conv_ffn[il].resize(n_embd);
        cuda_ok(cudaMemcpy(out.conv_k[il].data(),    conv_k_[il],    n_kv   * sizeof(float), cudaMemcpyDeviceToHost), "save conv_k");
        cuda_ok(cudaMemcpy(out.conv_v[il].data(),    conv_v_[il],    n_kv   * sizeof(float), cudaMemcpyDeviceToHost), "save conv_v");
        cuda_ok(cudaMemcpy(out.conv_attn[il].data(), conv_attn_[il], n_embd * sizeof(float), cudaMemcpyDeviceToHost), "save conv_attn");
        cuda_ok(cudaMemcpy(out.conv_ffn[il].data(),  conv_ffn_[il],  n_embd * sizeof(float), cudaMemcpyDeviceToHost), "save conv_ffn");
    }
}

void Inkling2LoopModel::restore_conv_checkpoint(const ConvCheckpoint & cp) {
    const int d_kv = cfg_.n_head_kv * cfg_.head_dim;
    const size_t n_kv   = static_cast<size_t>(cfg_.n_conv - 1) * d_kv;
    const size_t n_embd = static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd;
    for (int il = 0; il < cfg_.n_slots; ++il) {
        cuda_ok(cudaSetDevice(slot_device_[il]), "inkling2 restore_cp setDevice");
        cuda_ok(cudaMemcpy(conv_k_[il],    cp.conv_k[il].data(),    n_kv   * sizeof(float), cudaMemcpyHostToDevice), "restore conv_k");
        cuda_ok(cudaMemcpy(conv_v_[il],    cp.conv_v[il].data(),    n_kv   * sizeof(float), cudaMemcpyHostToDevice), "restore conv_v");
        cuda_ok(cudaMemcpy(conv_attn_[il], cp.conv_attn[il].data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "restore conv_attn");
        cuda_ok(cudaMemcpy(conv_ffn_[il],  cp.conv_ffn[il].data(),  n_embd * sizeof(float), cudaMemcpyHostToDevice), "restore conv_ffn");
    }
}

void Inkling2LoopModel::run_layer(DevRuntime & rt, int il, int ip, int T, int & n_blocks, bool has_messages, int kv_len_max, bool use_mapped_sync) {
    static const bool prof_env = (std::getenv("ROOKERY_PROFILE") != nullptr && std::atoi(std::getenv("ROOKERY_PROFILE")) > 0);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool do_prof = prof_env && (cudaStreamIsCapturing(rt.stream, &cap_st) == cudaSuccess) && (cap_st == cudaStreamCaptureStatusNone);
    if (do_prof) {
        cudaStreamSynchronize(rt.stream);
        g_ink2_prof.n_layers++;
    }

    struct CudaOps {
        Inkling2LoopModel * self;
        DevRuntime *        rt;
        int                 kv_len_max;
        bool                use_mapped_sync;
        bool                do_prof;
        std::chrono::steady_clock::time_point pt;

        void p_add(double & acc) {
            if (!do_prof) return;
            cudaStreamSynchronize(rt->stream);
            auto now = std::chrono::steady_clock::now();
            acc += std::chrono::duration<double, std::milli>(now - pt).count();
            pt = now;
        }

        void apply_ctrl(const Inkling2LayerWeights & L, const float * d_in, int ctrl_idx, float * d_out, int T_cur) {
            const auto & cfg = self->cfg_;
            const int H = cfg.n_embd;
            const size_t TH = static_cast<size_t>(T_cur) * H;
            cudaStream_t st = rt->stream;
            const float * d_msg = rt->d_messages + static_cast<size_t>(ctrl_idx) * TH;
            launch_inkling2_rmsnorm_concat2(d_in, d_msg, rt->d_ctrl_in, H, T_cur, cfg.rms_eps, st);
            launch_linear(rt->cublas, L.loop.ctrl_down[ctrl_idx], rt->d_ctrl_in, rt->d_ctrl_hid, T_cur, rt->d_scratch, rt->scratch_bytes, st);
            if (T_cur < 16 &&
                (L.loop.ctrl_gain[ctrl_idx].dtype == DType::F32 || L.loop.ctrl_gain[ctrl_idx].dtype == DType::F16) &&
                L.loop.ctrl_forget[ctrl_idx].dtype == L.loop.ctrl_gain[ctrl_idx].dtype && (cfg.gate_rank & 7) == 0) {
                launch_inkling2_loop_ctrl_up_combine(
                    L.loop.ctrl_gain[ctrl_idx], L.loop.ctrl_forget[ctrl_idx],
                    rt->d_ctrl_hid, d_in, d_msg, d_out, T_cur, st);
            } else {
                launch_linear(rt->cublas, L.loop.ctrl_gain[ctrl_idx],   rt->d_ctrl_hid, rt->d_ctrl_gain, T_cur, rt->d_scratch, rt->scratch_bytes, st);
                launch_linear(rt->cublas, L.loop.ctrl_forget[ctrl_idx], rt->d_ctrl_hid, rt->d_ctrl_forg, T_cur, rt->d_scratch, rt->scratch_bytes, st);
                launch_inkling2_loop_combine(d_in, d_msg, rt->d_ctrl_gain, rt->d_ctrl_forg, d_out, static_cast<int64_t>(TH), st);
            }
        }

        void apply_lora(const Inkling2LayerWeights::LoraSlot & s, const float * x, float * y, int T_cur) {
            if (s.rank <= 0 || s.scale == 0.0f) return;
            const float one = 1.0f, zero = 0.0f, sc = s.scale;
            cublasSetStream(rt->cublas, rt->stream);
            cublasSgemm(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        s.rank, T_cur, s.in_dim,
                        &one, s.d_A, s.in_dim, x, s.in_dim,
                        &zero, rt->d_lora_tmp, s.rank);
            cublasSgemm(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        s.out_dim, T_cur, s.rank,
                        &sc, s.d_B, s.rank, rt->d_lora_tmp, s.rank,
                        &one, y, s.out_dim);
        }

        void save_inp_sa(int T_cur) {
            const size_t TH = static_cast<size_t>(T_cur) * self->cfg_.n_embd;
            cudaMemcpyAsync(rt->d_inp_sa, rt->d_cur, TH * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
        }

        void cross_pass_messages(int ip_cur, int n_bank, int T_cur) {
            const auto & L = self->layers_[ip_cur];
            launch_inkling2_depth_mix(rt->d_bank_ptrs, n_bank, rt->d_bank_out,
                                      static_cast<const float *>(L.loop.msg_query.ptr),
                                      rt->d_messages, self->cfg_.n_embd, 4, T_cur, self->cfg_.rms_eps, rt->stream);
            p_add(g_ink2_prof.depth);
        }

        void attn_inputs_and_qkv(int ip_cur, int n_blk, bool has_msg, int T_cur) {
            const auto & L   = self->layers_[ip_cur];
            const auto & cfg = self->cfg_;
            const int H      = cfg.n_embd;
            const size_t TH  = static_cast<size_t>(T_cur) * H;
            cudaStream_t st  = rt->stream;

            const float * inp_q = rt->d_cur;
            const float * inp_k = rt->d_cur;
            const float * inp_v = rt->d_cur;
            if (L.attn_res_query.valid()) {
                const int n_q = L.is_swa ? 1 : 3;
                launch_inkling2_depth_mix(rt->d_block_ptrs, n_blk, rt->d_cur,
                                          static_cast<const float *>(L.attn_res_query.ptr),
                                          rt->d_mixed3, H, n_q, T_cur, cfg.rms_eps, st);
                inp_q = rt->d_mixed3;
                inp_k = L.is_swa ? rt->d_mixed3 : (rt->d_mixed3 + TH);
                inp_v = L.is_swa ? rt->d_mixed3 : (rt->d_mixed3 + 2 * TH);
            }

            if (has_msg) {
                if (T_cur == 1 && (H & 127) == 0 && (H >> 2) <= 1024 && (cfg.gate_rank & 7) == 0 &&
                    (L.loop.ctrl_down[0].dtype == DType::F32 || L.loop.ctrl_down[0].dtype == DType::F16) &&
                    (L.loop.ctrl_gain[0].dtype == DType::F32 || L.loop.ctrl_gain[0].dtype == DType::F16)) {
                    launch_inkling2_loop_ctrl_qkv_decode(
                        inp_q, inp_k, inp_v,
                        rt->d_messages, rt->d_messages + TH, rt->d_messages + 2 * TH,
                        L.loop.ctrl_down, L.loop.ctrl_gain, L.loop.ctrl_forget,
                        rt->d_ctrl_in, rt->d_ctrl_hid,
                        rt->d_inputs[0], rt->d_inputs[1], rt->d_inputs[2],
                        H, cfg.gate_rank, cfg.rms_eps, st);
                } else {
                    apply_ctrl(L, inp_q, 0, rt->d_inputs[0], T_cur);
                    apply_ctrl(L, inp_k, 1, rt->d_inputs[1], T_cur);
                    apply_ctrl(L, inp_v, 2, rt->d_inputs[2], T_cur);
                }
                inp_q = rt->d_inputs[0];
                inp_k = rt->d_inputs[1];
                inp_v = rt->d_inputs[2];
            }
            p_add(g_ink2_prof.ctrl);

            float * norm_q = rt->d_inputs[0];
            float * norm_k = rt->d_inputs[1];
            float * norm_v = rt->d_inputs[2];
            const bool layer_has_lora = (L.lora[0].rank > 0 || L.lora[1].rank > 0 || L.lora[2].rank > 0 || L.lora[3].rank > 0);
            const bool sm60_q8_dec = (!layer_has_lora && T_cur < 16 && L.wq.dtype == DType::Q8_0 && L.wq.is_soa &&
                                      device_sm_version(rt->device) == 60 && (H & 127) == 0 && (H >> 2) <= 1024);
            if (sm60_q8_dec) {
                const bool shared_in = (L.is_swa && !has_msg);
                const float * wq_n = static_cast<const float *>(L.is_swa ? L.attn_norm.ptr : L.attn_q_inp_norm.ptr);
                const float * wk_n = static_cast<const float *>(L.is_swa ? L.attn_norm.ptr : L.attn_k_inp_norm.ptr);
                const float * wv_n = static_cast<const float *>(L.is_swa ? L.attn_norm.ptr : L.attn_v_inp_norm.ptr);
                const int n_in = shared_in ? 1 : 3;
                launch_inkling2_rmsnorm_quant_f16_contig(n_in, inp_q, inp_k, inp_v, wq_n, wk_n, wv_n,
                                                         rt->d_scratch, H, T_cur, cfg.rms_eps, st);
                const int ik = shared_in ? 0 : 1;
                const int iv = shared_in ? 0 : 2;
                if (!L.is_swa) {
                    const DeviceTensor * ws[8] = {&L.wq, &L.wqkv_gate, &L.wk, &L.wv, &L.attn_rel, &L.attn_sink_proj, &L.attn_k_conv_proj, &L.attn_v_conv_proj};
                    const int            ii[8] = {0, 0, ik, iv, 0, 0, ik, iv};
                    float *              ys[8] = {rt->d_q, rt->d_attn_gate, rt->d_k_raw, rt->d_v_raw, rt->d_r, rt->d_sinks, rt->d_k_dyn, rt->d_v_dyn};
                    launch_inkling2_qkv_fused_q8_0_h2(8, n_in, ws, ii, ys, rt->d_scratch, T_cur, st);
                } else {
                    const DeviceTensor * ws[6] = {&L.wq, &L.wqkv_gate, &L.wk, &L.wv, &L.attn_rel, &L.attn_sink_proj};
                    const int            ii[6] = {0, 0, ik, iv, 0, 0};
                    float *              ys[6] = {rt->d_q, rt->d_attn_gate, rt->d_k_raw, rt->d_v_raw, rt->d_r, rt->d_sinks};
                    launch_inkling2_qkv_fused_q8_0_h2(6, n_in, ws, ii, ys, rt->d_scratch, T_cur, st);
                }
            } else {
                if (L.is_swa && !has_msg) {
                    launch_inkling2_rmsnorm_fast(inp_q, static_cast<const float *>(L.attn_norm.ptr), norm_q, H, T_cur, cfg.rms_eps, st);
                    norm_k = norm_q;
                    norm_v = norm_q;
                } else if (L.is_swa) {
                    const auto * nw = static_cast<const float *>(L.attn_norm.ptr);
                    launch_inkling2_rmsnorm3_fast(inp_q, inp_k, inp_v, nw, nw, nw, norm_q, norm_k, norm_v, H, T_cur, cfg.rms_eps, st);
                } else {
                    launch_inkling2_rmsnorm3_fast(
                        inp_q, inp_k, inp_v,
                        static_cast<const float *>(L.attn_q_inp_norm.ptr),
                        static_cast<const float *>(L.attn_k_inp_norm.ptr),
                        static_cast<const float *>(L.attn_v_inp_norm.ptr),
                        norm_q, norm_k, norm_v, H, T_cur, cfg.rms_eps, st);
                }

                if (!layer_has_lora && T_cur < 16 && L.wq.dtype == DType::Q8_0 && L.wq.is_soa) {
                    launch_quantize_q8_1(norm_q, rt->d_scratch, H, T_cur, st);
                    if (norm_k == norm_q) {
                        const DeviceTensor * ws[6] = {&L.wq, &L.wqkv_gate, &L.wk, &L.wv, &L.attn_rel, &L.attn_sink_proj};
                        float *              ys[6] = {rt->d_q, rt->d_attn_gate, rt->d_k_raw, rt->d_v_raw, rt->d_r, rt->d_sinks};
                        launch_inkling2_qkv_fused_q8_0(6, ws, ys, rt->d_scratch, T_cur, st);
                    } else {
                        const DeviceTensor * ws_q[4] = {&L.wq, &L.wqkv_gate, &L.attn_rel, &L.attn_sink_proj};
                        float *              ys_q[4] = {rt->d_q, rt->d_attn_gate, rt->d_r, rt->d_sinks};
                        launch_inkling2_qkv_fused_q8_0(4, ws_q, ys_q, rt->d_scratch, T_cur, st);

                        launch_quantize_q8_1(norm_k, rt->d_scratch, H, T_cur, st);
                        if (!L.is_swa) {
                            const DeviceTensor * ws_k[2] = {&L.wk, &L.attn_k_conv_proj};
                            float *              ys_k[2] = {rt->d_k_raw, rt->d_k_dyn};
                            launch_inkling2_qkv_fused_q8_0(2, ws_k, ys_k, rt->d_scratch, T_cur, st);
                        } else {
                            launch_linear_q8_0_prequant(L.wk, rt->d_scratch, rt->d_k_raw, T_cur, st);
                        }

                        launch_quantize_q8_1(norm_v, rt->d_scratch, H, T_cur, st);
                        if (!L.is_swa) {
                            const DeviceTensor * ws_v[2] = {&L.wv, &L.attn_v_conv_proj};
                            float *              ys_v[2] = {rt->d_v_raw, rt->d_v_dyn};
                            launch_inkling2_qkv_fused_q8_0(2, ws_v, ys_v, rt->d_scratch, T_cur, st);
                        } else {
                            launch_linear_q8_0_prequant(L.wv, rt->d_scratch, rt->d_v_raw, T_cur, st);
                        }
                    }
                } else {
                    launch_inkling2_linear_sm60_or_default(rt->cublas, L.wq,             norm_q, rt->d_q,         T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    launch_inkling2_linear_sm60_or_default(rt->cublas, L.attn_rel,       norm_q, rt->d_r,         T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    launch_inkling2_linear_sm60_or_default(rt->cublas, L.attn_sink_proj, norm_q, rt->d_sinks,     T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    launch_inkling2_linear_sm60_or_default(rt->cublas, L.wqkv_gate,      norm_q, rt->d_attn_gate, T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    launch_inkling2_linear_sm60_or_default(rt->cublas, L.wk,             norm_k, rt->d_k_raw,     T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    launch_inkling2_linear_sm60_or_default(rt->cublas, L.wv,             norm_v, rt->d_v_raw,     T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    if (!L.is_swa) {
                        launch_inkling2_linear_sm60_or_default(rt->cublas, L.attn_k_conv_proj, norm_k, rt->d_k_dyn, T_cur, rt->d_scratch, rt->scratch_bytes, st);
                        launch_inkling2_linear_sm60_or_default(rt->cublas, L.attn_v_conv_proj, norm_v, rt->d_v_dyn, T_cur, rt->d_scratch, rt->scratch_bytes, st);
                    }
                    if (layer_has_lora) {
                        apply_lora(L.lora[0], norm_q, rt->d_q,     T_cur);
                        apply_lora(L.lora[1], norm_k, rt->d_k_raw, T_cur);
                        apply_lora(L.lora[2], norm_v, rt->d_v_raw, T_cur);
                    }
                }
            }
            p_add(g_ink2_prof.qkv);
        }

        void attn_conv_kv_and_flash(int il_cur, int ip_cur, int T_cur) {
            const auto & L   = self->layers_[ip_cur];
            const auto & cfg = self->cfg_;
            const int d_kv   = cfg.n_head_kv * cfg.head_dim;
            const int n_ext  = L.is_swa ? cfg.swa_window : cfg.n_rel_extent;
            const int cap    = L.is_swa ? cfg.swa_cap : cfg.max_ctx;
            const int swa_w  = L.is_swa ? cfg.swa_window : 0;
            cudaStream_t st  = rt->stream;

            const int32_t * tau_pos = L.is_swa ? nullptr : rt->d_pos;
            if (T_cur == 1 && cfg.kv_type != KvCacheType::F16 && cfg.head_dim == 128 && cfg.n_rel <= 32) {
                launch_inkling2_kv_conv_norm_write_t1(
                    rt->d_k_raw, static_cast<const float *>(L.attn_k_conv.ptr), L.is_swa ? nullptr : rt->d_k_dyn, self->conv_k_[il_cur],
                    rt->d_v_raw, static_cast<const float *>(L.attn_v_conv.ptr), L.is_swa ? nullptr : rt->d_v_dyn, self->conv_v_[il_cur],
                    self->k_cache_[il_cur], self->v_cache_[il_cur], cfg.kv_type, rt->d_pos,
                    cfg.n_head_kv, cfg.head_dim, cap, cfg.qk_clip, cfg.rms_eps, st);
                launch_inkling2_qr_l2_clip_fused_t1(
                    rt->d_q, static_cast<const float *>(L.attn_q_clip.ptr),
                    rt->d_r, static_cast<const float *>(L.attn_rel_clip.ptr),
                    tau_pos, cfg.qk_clip, cfg.rel_clip, static_cast<float>(cfg.log_scale_floor), cfg.log_scale_alpha,
                    cfg.n_head, cfg.head_dim, cfg.n_rel, st);
            } else {
                launch_inkling2_shortconv(rt->d_k_raw, static_cast<const float *>(L.attn_k_conv.ptr),
                                          L.is_swa ? nullptr : rt->d_k_dyn, self->conv_k_[il_cur], rt->d_k,
                                          T_cur, d_kv, cfg.n_head_kv, st);
                launch_inkling2_shortconv(rt->d_v_raw, static_cast<const float *>(L.attn_v_conv.ptr),
                                          L.is_swa ? nullptr : rt->d_v_dyn, self->conv_v_[il_cur], rt->d_v,
                                          T_cur, d_kv, cfg.n_head_kv, st);
                launch_inkling2_l2_clip(rt->d_q, static_cast<const float *>(L.attn_q_clip.ptr), tau_pos,
                                        cfg.qk_clip, static_cast<float>(cfg.log_scale_floor), cfg.log_scale_alpha,
                                        T_cur, cfg.n_head, cfg.head_dim, st);
                launch_inkling2_l2_clip(rt->d_k, nullptr, nullptr, cfg.qk_clip, 1.0f, 0.0f,
                                        T_cur, cfg.n_head_kv, cfg.head_dim, st);
                launch_inkling2_head_rmsnorm(rt->d_v, T_cur, cfg.n_head_kv, cfg.head_dim, cfg.rms_eps, st);
                launch_inkling2_l2_clip(rt->d_r, static_cast<const float *>(L.attn_rel_clip.ptr), tau_pos,
                                        cfg.rel_clip, static_cast<float>(cfg.log_scale_floor), cfg.log_scale_alpha,
                                        T_cur, cfg.n_head, cfg.n_rel, st);
                launch_inkling2_kv_write(rt->d_k, rt->d_v, self->k_cache_[il_cur], self->v_cache_[il_cur], cfg.kv_type,
                                         rt->d_pos, T_cur, cfg.n_head_kv, cfg.head_dim, cap, st);
            }
            launch_inkling2_rel_bias_table(rt->d_r, static_cast<const float *>(L.attn_rel_bias.ptr),
                                           rt->d_sinks, rt->d_bias_table, T_cur, cfg.n_head, cfg.n_rel, n_ext, st);
            launch_inkling2_attn(rt->d_q, self->k_cache_[il_cur], self->v_cache_[il_cur], cfg.kv_type,
                                 rt->d_bias_table, rt->d_pos, rt->d_attn_out,
                                 rt->d_scratch, rt->scratch_bytes,
                                 T_cur, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                 swa_w, n_ext, cap, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                                 rt->cublas, kv_len_max, st);
            p_add(g_ink2_prof.attn);
        }

        void attn_gate_and_wo(int ip_cur, int T_cur) {
            const auto & L   = self->layers_[ip_cur];
            const auto & cfg = self->cfg_;
            const int d_q    = cfg.n_head * cfg.head_dim;
            cudaStream_t st  = rt->stream;
            const bool layer_has_lora = (L.lora[0].rank > 0 || L.lora[1].rank > 0 || L.lora[2].rank > 0 || L.lora[3].rank > 0);
            if (!layer_has_lora && T_cur < 16 && L.wo.dtype == DType::Q8_0 && L.wo.is_soa) {
                if (device_sm_version(rt->device) == 60) {
                    launch_inkling2_sigmoid_gate_quant_f16_contig(rt->d_attn_out, rt->d_attn_gate, rt->d_scratch, d_q, T_cur, st);
                    launch_inkling2_gemv_q8_0_h2(L.wo, rt->d_scratch, rt->d_wo_raw, T_cur, st);
                } else {
                    launch_inkling2_sigmoid_gate_quant_q8_1(rt->d_attn_out, rt->d_attn_gate, rt->d_scratch, d_q, T_cur, st);
                    launch_linear_q8_0_prequant(L.wo, rt->d_scratch, rt->d_wo_raw, T_cur, st);
                }
            } else {
                launch_inkling2_sigmoid_gate_mul(rt->d_attn_out, rt->d_attn_gate, static_cast<int64_t>(T_cur) * d_q, st);
                launch_inkling2_linear_sm60_or_default(rt->cublas, L.wo, rt->d_attn_out, rt->d_wo_raw, T_cur, rt->d_scratch, rt->scratch_bytes, st);
                if (layer_has_lora) {
                    apply_lora(L.lora[3], rt->d_attn_out, rt->d_wo_raw, T_cur);
                }
            }
            p_add(g_ink2_prof.wo);
        }

        void post_attn_conv_push_block(int il_cur, int ip_cur, int blk_idx, int T_cur) {
            const auto & L  = self->layers_[ip_cur];
            const int H     = self->cfg_.n_embd;
            const size_t TH = static_cast<size_t>(T_cur) * H;
            launch_inkling2_shortconv(rt->d_wo_raw, static_cast<const float *>(L.attn_post_conv.ptr),
                                      nullptr, self->conv_attn_[il_cur], rt->d_cur, T_cur, H, 0, rt->stream, nullptr);
            cudaMemcpyAsync(rt->d_blocks[blk_idx], rt->d_inp_sa, TH * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            p_add(g_ink2_prof.conv);
        }

        void post_attn_conv_add_residual(int il_cur, int ip_cur, int T_cur) {
            const auto & L = self->layers_[ip_cur];
            const int H    = self->cfg_.n_embd;
            launch_inkling2_shortconv(rt->d_wo_raw, static_cast<const float *>(L.attn_post_conv.ptr),
                                      nullptr, self->conv_attn_[il_cur], rt->d_cur, T_cur, H, 0, rt->stream, rt->d_inp_sa);
            p_add(g_ink2_prof.conv);
        }

        void ffn_inputs_and_norm(int ip_cur, int n_blk, bool has_msg, int T_cur) {
            const auto & L   = self->layers_[ip_cur];
            const auto & cfg = self->cfg_;
            const int H      = cfg.n_embd;
            cudaStream_t st  = rt->stream;
            launch_inkling2_depth_mix(rt->d_block_ptrs, n_blk, rt->d_cur,
                                      static_cast<const float *>(L.ffn_res_query.ptr),
                                      rt->d_mixed3, H, 1, T_cur, cfg.rms_eps, st);
            p_add(g_ink2_prof.depth);
            const float * ffn_x = rt->d_mixed3;
            if (has_msg) {
                apply_ctrl(L, ffn_x, 3, rt->d_inputs[0], T_cur);
                ffn_x = rt->d_inputs[0];
            }
            p_add(g_ink2_prof.ctrl);
            launch_inkling2_rmsnorm_fast(ffn_x, static_cast<const float *>(L.ffn_norm.ptr), rt->d_x_norm, H, T_cur, cfg.rms_eps, st);
        }

        void moe_and_post_conv(int il_cur, int ip_cur, int T_cur) {
            const auto & L   = self->layers_[ip_cur];
            const auto & cfg = self->cfg_;
            const int H      = cfg.n_embd;
            cudaStream_t st  = rt->stream;
            if (T_cur < 16 && L.ffn_gate_inp.dtype == DType::F32 && (H & 3) == 0) {
                launch_inkling2_router_gemv_f32(L.ffn_gate_inp, rt->d_x_norm, rt->d_router, T_cur, st);
            } else {
                launch_linear(rt->cublas, L.ffn_gate_inp, rt->d_x_norm, rt->d_router, T_cur, rt->d_scratch, rt->scratch_bytes, st);
            }
            launch_inkling2_moe_route_sigmoid_fast(
                rt->d_router,
                L.ffn_exp_probs_b.valid() ? static_cast<const float *>(L.ffn_exp_probs_b.ptr) : nullptr,
                rt->d_top_ids, rt->d_top_w,
                T_cur, cfg.n_expert, cfg.n_expert_used, true, cfg.expert_weights_scale, st);
            p_add(g_ink2_prof.rtr);
            const int layer_se = (self->expert_split_mode_ && rt == &self->runtimes_[0]) ? self->layer_split_e_[ip_cur] : cfg.n_expert;
            if (layer_se < cfg.n_expert) {
                int es_slot = 0;
                if (ip_cur < cfg.core_start) {
                    es_slot = ip_cur;
                } else if (ip_cur < cfg.core_end) {
                    es_slot = (il_cur == ip_cur) ? ip_cur : (cfg.core_end + (il_cur - cfg.n_phys));
                } else {
                    es_slot = cfg.n_slots - (cfg.n_phys - ip_cur);
                }
                if (use_mapped_sync) {
                    auto * slots0 = static_cast<Ink2ExpertSplitHostSlot *>(self->d_split_slots_0_);
                    ink2_es_send_go_kernel<<<1, 256, 0, st>>>(
                        rt->d_x_norm, rt->d_top_ids, rt->d_top_w,
                        &slots0[es_slot], rt->d_step_id, H, cfg.n_expert_used);
                    launch_inkling2_moe_ffn(rt->cublas, L.ffn_gate_up_exps, L.ffn_down_exps,
                                            rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_moe_raw,
                                            rt->d_scratch, rt->scratch_bytes,
                                            T_cur, cfg.n_expert_used, cfg.situ_beta, cfg.situ_linear_beta, st,
                                            0, layer_se);
                    ink2_es_wait_done_add_kernel<<<1, 256, 0, st>>>(
                        &slots0[es_slot], rt->d_step_id, rt->d_moe_raw, H);
                } else {
                    auto & rt1 = self->runtimes_[1];
                    const int n4 = static_cast<int>((static_cast<size_t>(T_cur) * H) >> 2);
                    const bool use_f16_peer = (T_cur >= 16);
                    if (use_f16_peer) {
                        ink2_es_f32_to_f16_kernel<<<(n4 + 255) / 256, 256, 0, st>>>(
                            rt->d_x_norm, reinterpret_cast<__half *>(rt->d_remote_out), n4);
                    }
                    cuda_ok(cudaEventRecord(rt->router_done, st), "ink2 es router_done");

                    cuda_ok(cudaSetDevice(rt1.device), "ink2 es gpu1");
                    cuda_ok(cudaStreamWaitEvent(rt1.stream, rt->router_done, 0), "ink2 es wait router");
                    if (use_f16_peer) {
                        cuda_ok(cudaMemcpyPeerAsync(rt1.d_moe_raw, rt1.device, rt->d_remote_out, rt->device,
                                                    static_cast<size_t>(T_cur) * H * sizeof(__half), rt1.stream), "ink2 es peer x16");
                        ink2_es_f16_to_f32_kernel<<<(n4 + 255) / 256, 256, 0, rt1.stream>>>(
                            reinterpret_cast<const __half *>(rt1.d_moe_raw), rt1.d_x_norm, n4);
                    } else {
                        cuda_ok(cudaMemcpyPeerAsync(rt1.d_x_norm, rt1.device, rt->d_x_norm, rt->device,
                                                    static_cast<size_t>(T_cur) * H * sizeof(float), rt1.stream), "ink2 es peer x");
                    }
                    cuda_ok(cudaMemcpyPeerAsync(rt1.d_top_ids, rt1.device, rt->d_top_ids, rt->device,
                                                static_cast<size_t>(T_cur) * cfg.n_expert_used * sizeof(int32_t), rt1.stream), "ink2 es peer ids");
                    cuda_ok(cudaMemcpyPeerAsync(rt1.d_top_w, rt1.device, rt->d_top_w, rt->device,
                                                static_cast<size_t>(T_cur) * cfg.n_expert_used * sizeof(float), rt1.stream), "ink2 es peer w");
                    launch_inkling2_moe_ffn(rt1.cublas, L.ffn_gate_up_exps_r, L.ffn_down_exps_r,
                                            rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, rt1.d_moe_raw,
                                            rt1.d_scratch, rt1.scratch_bytes,
                                            T_cur, cfg.n_expert_used, cfg.situ_beta, cfg.situ_linear_beta, rt1.stream,
                                            layer_se, cfg.n_expert);
                    if (use_f16_peer) {
                        ink2_es_f32_to_f16_kernel<<<(n4 + 255) / 256, 256, 0, rt1.stream>>>(
                            rt1.d_moe_raw, reinterpret_cast<__half *>(rt1.d_x_norm), n4);
                        cuda_ok(cudaMemcpyPeerAsync(rt->d_remote_out, rt->device, rt1.d_x_norm, rt1.device,
                                                    static_cast<size_t>(T_cur) * H * sizeof(__half), rt1.stream), "ink2 es peer y16");
                    } else {
                        cuda_ok(cudaMemcpyPeerAsync(rt->d_remote_out, rt->device, rt1.d_moe_raw, rt1.device,
                                                    static_cast<size_t>(T_cur) * H * sizeof(float), rt1.stream), "ink2 es peer y");
                    }
                    cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "ink2 es gpu1 done");

                    cuda_ok(cudaSetDevice(rt->device), "ink2 es gpu0");
                    launch_inkling2_moe_ffn(rt->cublas, L.ffn_gate_up_exps, L.ffn_down_exps,
                                            rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_moe_raw,
                                            rt->d_scratch, rt->scratch_bytes,
                                            T_cur, cfg.n_expert_used, cfg.situ_beta, cfg.situ_linear_beta, st,
                                            0, layer_se);
                    cuda_ok(cudaStreamWaitEvent(st, rt1.done_event, 0), "ink2 es wait gpu1");
                    if (use_f16_peer) {
                        ink2_es_add_f16_vec_kernel<<<(n4 + 255) / 256, 256, 0, st>>>(
                            rt->d_moe_raw, reinterpret_cast<const __half *>(rt->d_remote_out), n4);
                    } else {
                        ink2_es_add_vec_kernel<<<(n4 + 255) / 256, 256, 0, st>>>(rt->d_moe_raw, rt->d_remote_out, n4);
                    }
                }
            } else {
                launch_inkling2_moe_ffn(rt->cublas, L.ffn_gate_up_exps, L.ffn_down_exps,
                                        rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_moe_raw,
                                        rt->d_scratch, rt->scratch_bytes,
                                        T_cur, cfg.n_expert_used, cfg.situ_beta, cfg.situ_linear_beta, st);
            }
            if (L.ffn_gate_up_exps.dtype == DType::Q8_0) p_add(g_ink2_prof.moe_q8);
            else                                         p_add(g_ink2_prof.moe_iq4);
            launch_inkling2_shortconv(rt->d_moe_raw, static_cast<const float *>(L.ffn_post_conv.ptr),
                                      nullptr, self->conv_ffn_[il_cur], rt->d_cur, T_cur, H, 0, st, rt->d_cur);
            p_add(g_ink2_prof.conv);
        }

        void res_moe_if_enabled(int ip_cur, int T_cur) {
            const auto & L   = self->layers_[ip_cur];
            const auto & cfg = self->cfg_;
            const int H      = cfg.n_embd;
            const size_t TH  = static_cast<size_t>(T_cur) * H;
            cudaStream_t st  = rt->stream;
            if (!L.has_res_moe || self->res_moe_scale_ == 0.0f) return;
            if (T_cur < 16 && L.res_ffn_gate_inp.dtype == DType::F32 && (H & 3) == 0) {
                launch_inkling2_router_gemv_f32(L.res_ffn_gate_inp, rt->d_x_norm, rt->d_router, T_cur, st);
            } else {
                launch_linear(rt->cublas, L.res_ffn_gate_inp, rt->d_x_norm, rt->d_router, T_cur, rt->d_scratch, rt->scratch_bytes, st);
            }
            launch_inkling2_moe_route_sigmoid_fast(
                rt->d_router, nullptr,
                rt->d_top_ids, rt->d_top_w,
                T_cur, self->res_moe_n_expert_, self->res_moe_k_used_, true, self->res_moe_scale_, st);
            launch_inkling2_moe_ffn(rt->cublas, L.res_ffn_gate_up_exps, L.res_ffn_down_exps,
                                    rt->d_x_norm, rt->d_top_ids, rt->d_top_w, rt->d_sub_out,
                                    rt->d_scratch, rt->scratch_bytes,
                                    T_cur, self->res_moe_k_used_, cfg.situ_beta, cfg.situ_linear_beta, st);
            launch_add_inplace(rt->d_cur, rt->d_sub_out, static_cast<int64_t>(TH), st);
        }

        void on_layer_end(int ip_cur, int n_blk, int T_cur) {
            static const char * s_blk_env = std::getenv("ROOKERY_DUMP_INK2_BLOCKS");
            if (!s_blk_env || s_blk_env[0] == '\0') return;
            const int H = self->cfg_.n_embd;
            static const char * s_blk_l_env = std::getenv("ROOKERY_DUMP_INK2_BLOCKS_LAYER");
            const int blk_target_ip = (s_blk_l_env && s_blk_l_env[0] != '\0') ? std::atoi(s_blk_l_env) : (self->cfg_.n_phys - 2);
            if (ip_cur != blk_target_ip) return;
            static FILE * s_blk_fp = nullptr;
            static std::string s_blk_name;
            if (!s_blk_fp || s_blk_name != s_blk_env) {
                if (s_blk_fp) std::fclose(s_blk_fp);
                s_blk_fp = std::fopen(s_blk_env, "wb");
                s_blk_name = s_blk_env;
            }
            if (s_blk_fp) {
                cudaStreamSynchronize(rt->stream);
                std::vector<float> tmp(static_cast<size_t>(T_cur) * H);
                std::vector<uint16_t> out_f16(static_cast<size_t>(T_cur) * n_blk * H);
                for (int b = 0; b < n_blk; ++b) {
                    cudaMemcpy(tmp.data(), rt->d_blocks[b], tmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int t = 0; t < T_cur; ++t) {
                        for (int d = 0; d < H; ++d) {
                            __half h16 = __float2half_rn(tmp[static_cast<size_t>(t) * H + d]);
                            out_f16[(static_cast<size_t>(t) * n_blk + b) * H + d] = *reinterpret_cast<uint16_t *>(&h16);
                        }
                    }
                }
                std::fwrite(out_f16.data(), sizeof(uint16_t), out_f16.size(), s_blk_fp);
                std::fflush(s_blk_fp);
            }
        }

        void invoke_layer_hook(int ip_cur, int T_cur, LayerHook * hook) {
            hook->on_post_layer(ip_cur, rt->device, rt->d_cur, T_cur, self->cfg_.n_embd, 1, rt->stream);
        }
    };

    CudaOps ops{this, &rt, kv_len_max, use_mapped_sync, do_prof, std::chrono::steady_clock::now()};
    run_inkling2_layer(ops, cfg_, hook_, il, ip, T, n_blocks, has_messages);
}

void Inkling2LoopModel::run_prelude(int T, int kv_len_max, bool use_mapped_sync) {
    auto & rt = runtimes_[0];
    cudaSetDevice(rt.device);
    const int H = cfg_.n_embd;
    if (expert_split_mode_ && use_mapped_sync) {
        auto * slots0 = static_cast<Ink2ExpertSplitHostSlot *>(d_split_slots_0_);
        ink2_es_wait_done_copy_kernel<<<1, 256, 0, rt.stream>>>(
            &slots0[cfg_.n_slots], rt.d_step_id, rt.d_inp_sa, H);
    } else if (!(expert_split_mode_ || (runtimes_.size() >= 2 && postlude_split_ip_ >= 0))) {
        launch_embedding_lookup(tok_embd_, rt.d_tokens, rt.d_inp_sa, H, 1, T, rt.stream);
    }
    launch_rmsnorm(rt.d_inp_sa, static_cast<const float *>(tok_norm_.ptr), rt.d_cur, H, T, cfg_.rms_eps, rt.stream);

    int n_blocks = 0;
    for (int ip = 0; ip < cfg_.core_start; ++ip) {
        run_layer(rt, ip, ip, T, n_blocks, false, kv_len_max, use_mapped_sync);
    }
    cudaMemcpyAsync(rt.d_prelude, rt.d_cur, static_cast<size_t>(T) * H * sizeof(float), cudaMemcpyDeviceToDevice, rt.stream);
}

void Inkling2LoopModel::run_core(int T, int kv_len_max, bool use_mapped_sync) {
    auto & rt = (runtimes_.size() >= 2 && !expert_split_mode_ && postlude_split_ip_ < 0) ? runtimes_[1] : runtimes_[0];
    cudaSetDevice(rt.device);
    const int H = cfg_.n_embd;
    const size_t TH_bytes = static_cast<size_t>(T) * H * sizeof(float);
    const int n_pre_blk   = cfg_.core_start / cfg_.attn_res_block_size;
    const int n_bank      = (cfg_.core_end - cfg_.core_start) / cfg_.attn_res_block_size - 1;

    int n_blocks = n_pre_blk;
    for (int pass = 0; pass < cfg_.n_passes; ++pass) {
        if (pass > 0) {
            for (int k = 0; k < n_bank; ++k) {
                cudaMemcpyAsync(rt.d_bank[k], rt.d_blocks[n_pre_blk + 1 + k], TH_bytes, cudaMemcpyDeviceToDevice, rt.stream);
            }
            cudaMemcpyAsync(rt.d_bank_out, rt.d_cur, TH_bytes, cudaMemcpyDeviceToDevice, rt.stream);
            cudaMemcpyAsync(rt.d_cur, rt.d_prelude, TH_bytes, cudaMemcpyDeviceToDevice, rt.stream);
            n_blocks = n_pre_blk;
        }
        for (int ip = cfg_.core_start; ip < cfg_.core_end; ++ip) {
            const int il = inkling2_logical_slot(cfg_, ip, pass);
            run_layer(rt, il, ip, T, n_blocks, pass > 0, kv_len_max, use_mapped_sync);
        }
    }
}

void Inkling2LoopModel::run_postlude_prefix(int T, int kv_len_max) {
    if (postlude_split_ip_ <= cfg_.core_end) return;
    auto & rt = runtimes_[0];
    cudaSetDevice(rt.device);
    int n_blocks = cfg_.core_end / cfg_.attn_res_block_size;
    for (int ip = cfg_.core_end; ip < postlude_split_ip_; ++ip) {
        run_layer(rt, ip, ip, T, n_blocks, false, kv_len_max, false);
    }
}

void Inkling2LoopModel::run_postlude_and_head(int T, bool run_argmax, int kv_len_max, bool use_mapped_sync) {
    const bool asym = (runtimes_.size() >= 2 && !expert_split_mode_ && postlude_split_ip_ >= 0);
    auto & rt = asym ? runtimes_[1] : runtimes_[0];
    cudaSetDevice(rt.device);
    const int H = cfg_.n_embd;
    const int start_ip = asym ? postlude_split_ip_ : cfg_.core_end;
    int n_blocks = (start_ip + cfg_.attn_res_block_size - 1) / cfg_.attn_res_block_size;

    for (int ip = start_ip; ip < cfg_.n_phys; ++ip) {
        run_layer(rt, ip, ip, T, n_blocks, false, kv_len_max, use_mapped_sync);
    }

    // Output depth mix + optional final-layer hook (post-depth-mix, directly before output_norm -> lm_head!)
    launch_inkling2_depth_mix(rt.d_block_ptrs, n_blocks, rt.d_cur,
                              static_cast<const float *>(output_res_query_.ptr),
                              rt.d_mixed3, H, 1, T, cfg_.rms_eps, rt.stream);
    if (hook_ != nullptr && hook_->hooks_layer(cfg_.n_phys - 1)) {
        hook_->on_post_layer(cfg_.n_phys - 1, rt.device, rt.d_mixed3, T, H, 1, rt.stream);
    }
    launch_rmsnorm(rt.d_mixed3 + static_cast<size_t>(T - 1) * H,
                   static_cast<const float *>(output_norm_.ptr),
                   rt.d_x_norm, H, 1, cfg_.rms_eps, rt.stream);
    if (!asym) {
        if (output_.dtype == DType::Q8_0 && output_.is_soa && device_sm_version(rt.device) == 60) {
            launch_inkling2_quant_f16_contig(rt.d_x_norm, rt.d_scratch, cfg_.n_embd, 1, rt.stream);
            launch_inkling2_gemv_q8_0_h2(output_, rt.d_scratch, rt.d_logits, 1, rt.stream);
        } else {
            launch_linear(rt.cublas, output_, rt.d_x_norm, rt.d_logits, 1, rt.d_scratch, rt.scratch_bytes, rt.stream);
        }
        launch_inkling2_logit_softcap(rt.d_logits, cfg_.n_vocab_unpadded, cfg_.logit_softcap, rt.stream);
        if (run_argmax) {
            launch_argmax_f32(rt.d_logits, rt.d_argmax, cfg_.n_vocab_unpadded, rt.stream);
        }
    }
}

void Inkling2LoopModel::run_head_only(bool run_argmax) {
    auto & rt = runtimes_[0];
    cudaSetDevice(rt.device);
    if (output_.dtype == DType::Q8_0 && output_.is_soa && device_sm_version(rt.device) == 60) {
        launch_inkling2_quant_f16_contig(rt.d_x_norm, rt.d_scratch, cfg_.n_embd, 1, rt.stream);
        launch_inkling2_gemv_q8_0_h2(output_, rt.d_scratch, rt.d_logits, 1, rt.stream);
    } else {
        launch_linear(rt.cublas, output_, rt.d_x_norm, rt.d_logits, 1, rt.d_scratch, rt.scratch_bytes, rt.stream);
    }
    launch_inkling2_logit_softcap(rt.d_logits, cfg_.n_vocab_unpadded, cfg_.logit_softcap, rt.stream);
    if (run_argmax) {
        launch_argmax_f32(rt.d_logits, rt.d_argmax, cfg_.n_vocab_unpadded, rt.stream);
    }
}

void Inkling2LoopModel::run_single_gpu_all(int T, bool run_argmax, int kv_len_max, bool use_mapped_sync) {
    run_prelude(T, kv_len_max, use_mapped_sync);
    run_core(T, kv_len_max, use_mapped_sync);
    run_postlude_and_head(T, run_argmax, kv_len_max, use_mapped_sync);
}

void Inkling2LoopModel::capture_es_worker_graph() {
    auto & rt1 = runtimes_[1];
    cuda_ok(cudaSetDevice(rt1.device), "cap ink2 es worker setDevice");
    cuda_ok(cudaStreamSynchronize(rt1.stream), "cap ink2 es worker sync");
    auto * slots1 = static_cast<Ink2ExpertSplitHostSlot *>(d_split_slots_1_);
    const int H = cfg_.n_embd;

    cudaGraph_t g = nullptr;
    cuda_ok(cudaStreamBeginCapture(rt1.stream, cudaStreamCaptureModeThreadLocal), "begin cap ink2 es worker");
    // 1. Cold token_embd lookup -> slot[cfg_.n_slots]
    launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_inp_sa, H, 1, 1, rt1.stream);
    ink2_es_send_done_kernel<<<1, 256, 0, rt1.stream>>>(
        rt1.d_inp_sa, &slots1[cfg_.n_slots], rt1.d_step_id, H);

    // 2. Only layers with layer_split_e_[ip] < n_expert participate on GPU 1!
    auto emit_worker_moe = [&](int es_slot, int ip) {
        const int se = layer_split_e_[ip];
        if (se >= cfg_.n_expert) return;
        const auto & L = layers_[ip];
        ink2_es_wait_go_copy_kernel<<<1, 256, 0, rt1.stream>>>(
            &slots1[es_slot], rt1.d_step_id, rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, H, cfg_.n_expert_used);
        launch_inkling2_moe_ffn(rt1.cublas, L.ffn_gate_up_exps_r, L.ffn_down_exps_r,
                                rt1.d_x_norm, rt1.d_top_ids, rt1.d_top_w, rt1.d_moe_raw,
                                rt1.d_scratch, rt1.scratch_bytes,
                                1, cfg_.n_expert_used, cfg_.situ_beta, cfg_.situ_linear_beta, rt1.stream,
                                se, cfg_.n_expert);
        ink2_es_send_done_kernel<<<1, 256, 0, rt1.stream>>>(
            rt1.d_moe_raw, &slots1[es_slot], rt1.d_step_id, H);
    };
    int cur_slot = 0;
    for (int ip = 0; ip < cfg_.core_start; ++ip) emit_worker_moe(cur_slot++, ip);
    for (int pass = 0; pass < cfg_.n_passes; ++pass) {
        for (int ip = cfg_.core_start; ip < cfg_.core_end; ++ip) emit_worker_moe(cur_slot++, ip);
    }
    for (int ip = cfg_.core_end; ip < cfg_.n_phys; ++ip) emit_worker_moe(cur_slot++, ip);

    cuda_ok(cudaStreamEndCapture(rt1.stream, &g), "end cap ink2 es worker");
    cuda_ok(cudaGraphInstantiate(&graph_es_worker_, g, nullptr, nullptr, 0), "inst ink2 es worker");
    cudaGraphDestroy(g);
}

void Inkling2LoopModel::capture_decode_graphs() {
    invalidate_graphs();
    if (!use_cuda_graphs_) return;

    if (expert_split_mode_) {
        capture_es_worker_graph();
        auto & rt0 = runtimes_[0];
        cuda_ok(cudaSetDevice(rt0.device), "cap ink2 es0 setDevice");
        cuda_ok(cudaStreamSynchronize(rt0.stream), "cap ink2 es0 sync");
        cudaGraph_t g = nullptr;
        cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeThreadLocal), "begin cap ink2 es0");
        run_single_gpu_all(1, true, 0, true);
        cuda_ok(cudaStreamEndCapture(rt0.stream, &g), "end cap ink2 es0");
        cuda_ok(cudaGraphInstantiate(&graph_all_, g, nullptr, nullptr, 0), "inst ink2 es0");
        cudaGraphDestroy(g);
        graphs_ready_ = true;
        return;
    }

    // Warm up cuBLAS/kernels on T=1 outside capture first? Graph capture is safe since T=1 uses pure CUDA kernels (no cuBLAS!).
    if (runtimes_.size() == 1) {
        auto & rt = runtimes_[0];
        cuda_ok(cudaSetDevice(rt.device), "capture 1gpu setDevice");
        cuda_ok(cudaStreamSynchronize(rt.stream), "pre-capture sync");
        cudaGraph_t g = nullptr;
        cuda_ok(cudaStreamBeginCapture(rt.stream, cudaStreamCaptureModeRelaxed), "begin capture all");
        run_single_gpu_all(1, true, 0, false);
        cuda_ok(cudaStreamEndCapture(rt.stream, &g), "end capture all");
        cuda_ok(cudaGraphInstantiate(&graph_all_, g, nullptr, nullptr, 0), "instantiate all");
        cudaGraphDestroy(g);
    } else if (postlude_split_ip_ >= 0) {
        auto & rt0 = runtimes_[0];
        auto & rt1 = runtimes_[1];
        cuda_ok(cudaSetDevice(rt0.device), "capture 2gpu-asym rt0");
        cuda_ok(cudaStreamSynchronize(rt0.stream), "sync rt0");
        {
            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeRelaxed), "begin prelude+core");
            run_prelude(1, 0);
            run_core(1, 0);
            run_postlude_prefix(1, 0);
            cuda_ok(cudaStreamEndCapture(rt0.stream, &g), "end prelude+core");
            cuda_ok(cudaGraphInstantiate(&graph_prelude_, g, nullptr, nullptr, 0), "inst prelude+core");
            cudaGraphDestroy(g);
        }
        {
            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeRelaxed), "begin head");
            run_head_only(true);
            cuda_ok(cudaStreamEndCapture(rt0.stream, &g), "end head");
            cuda_ok(cudaGraphInstantiate(&graph_head_, g, nullptr, nullptr, 0), "inst head");
            cudaGraphDestroy(g);
        }
        cuda_ok(cudaSetDevice(rt1.device), "capture 2gpu-asym rt1");
        cuda_ok(cudaStreamSynchronize(rt1.stream), "sync rt1");
        {
            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(rt1.stream, cudaStreamCaptureModeRelaxed), "begin postlude");
            run_postlude_and_head(1, true, 0);
            cuda_ok(cudaStreamEndCapture(rt1.stream, &g), "end postlude");
            cuda_ok(cudaGraphInstantiate(&graph_postlude_, g, nullptr, nullptr, 0), "inst postlude");
            cudaGraphDestroy(g);
        }
    } else {
        static const bool prof_env = (std::getenv("ROOKERY_PROFILE") != nullptr && std::atoi(std::getenv("ROOKERY_PROFILE")) > 0);
    if (prof_env) g_ink2_prof.reset();
    auto & rt0 = runtimes_[0];
        auto & rt1 = runtimes_[1];
        cuda_ok(cudaSetDevice(rt0.device), "capture 2gpu rt0");
        cuda_ok(cudaStreamSynchronize(rt0.stream), "sync rt0");
        {
            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeRelaxed), "begin prelude");
            run_prelude(1, 0);
            cuda_ok(cudaStreamEndCapture(rt0.stream, &g), "end prelude");
            cuda_ok(cudaGraphInstantiate(&graph_prelude_, g, nullptr, nullptr, 0), "inst prelude");
            cudaGraphDestroy(g);
        }
        {
            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(rt0.stream, cudaStreamCaptureModeRelaxed), "begin postlude");
            run_postlude_and_head(1, true, 0);
            cuda_ok(cudaStreamEndCapture(rt0.stream, &g), "end postlude");
            cuda_ok(cudaGraphInstantiate(&graph_postlude_, g, nullptr, nullptr, 0), "inst postlude");
            cudaGraphDestroy(g);
        }
        cuda_ok(cudaSetDevice(rt1.device), "capture 2gpu rt1");
        cuda_ok(cudaStreamSynchronize(rt1.stream), "sync rt1");
        {
            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(rt1.stream, cudaStreamCaptureModeRelaxed), "begin core");
            run_core(1, 0);
            cuda_ok(cudaStreamEndCapture(rt1.stream, &g), "end core");
            cuda_ok(cudaGraphInstantiate(&graph_core_, g, nullptr, nullptr, 0), "inst core");
            cudaGraphDestroy(g);
        }
    }
    graphs_ready_ = true;
}

void Inkling2LoopModel::warmup_decode_graphs() {
    if (!use_cuda_graphs_ || graphs_ready_) return;
    capture_decode_graphs();
}

void Inkling2LoopModel::forward(const std::vector<int32_t> & tokens,
                                const std::vector<int32_t> & positions,
                                std::vector<float> & out_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T == 0 || T != static_cast<int>(positions.size())) {
        throw std::runtime_error("Inkling2LoopModel::forward invalid token/pos sizes");
    }
    if (T > max_batch_) {
        throw std::runtime_error("Inkling2LoopModel::forward T > max_batch_");
    }

    int max_p = 0;
    for (int32_t p : positions) if (p > max_p) max_p = p;
    const int kv_len_max = max_p + 1;

    static const bool prof_env = (std::getenv("ROOKERY_PROFILE") != nullptr && std::atoi(std::getenv("ROOKERY_PROFILE")) > 0);
    if (prof_env) g_ink2_prof.reset();
    auto & rt0 = runtimes_[0];
    cuda_ok(cudaSetDevice(rt0.device), "fwd setDevice0");
    if (!(expert_split_mode_ || (runtimes_.size() >= 2 && postlude_split_ip_ >= 0))) {
        cuda_ok(cudaMemcpyAsync(rt0.d_tokens, tokens.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "copy tokens");
    }
    cuda_ok(cudaMemcpyAsync(rt0.d_pos, positions.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "copy pos0");

    if (expert_split_mode_) {
        auto & rt1 = runtimes_[1];
        const size_t TH_bytes = static_cast<size_t>(T) * cfg_.n_embd * sizeof(float);
        cuda_ok(cudaSetDevice(rt1.device), "fwd es setDevice1");
        cuda_ok(cudaMemcpyAsync(rt1.d_tokens, tokens.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "fwd es tok1");
        launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_inp_sa, cfg_.n_embd, 1, T, rt1.stream);
        cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "fwd es rec embd");

        cuda_ok(cudaSetDevice(rt0.device), "fwd es stage0");
        cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "fwd es wait embd");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_inp_sa, rt0.device, rt1.d_inp_sa, rt1.device, TH_bytes, rt0.stream), "fwd es hop embd");
        run_single_gpu_all(T, false, kv_len_max, false);
    } else if (runtimes_.size() == 1) {
        run_single_gpu_all(T, false, kv_len_max, false);
    } else if (postlude_split_ip_ >= 0) {
        auto & rt1 = runtimes_[1];
        const size_t H_bytes  = static_cast<size_t>(cfg_.n_embd) * sizeof(float);
        const size_t TH_bytes = static_cast<size_t>(T) * H_bytes;
        const int n_total_blk = (postlude_split_ip_ + cfg_.attn_res_block_size - 1) / cfg_.attn_res_block_size;

        // Cold token_embd lookup on GPU 1 -> peer copy to GPU 0
        cuda_ok(cudaSetDevice(rt1.device), "fwd asym setDevice1");
        cuda_ok(cudaMemcpyAsync(rt1.d_tokens, tokens.data(),    T * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "copy tokens1");
        cuda_ok(cudaMemcpyAsync(rt1.d_pos,    positions.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "copy pos1");
        launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_inp_sa, cfg_.n_embd, 1, T, rt1.stream);
        cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "fwd rec embd");

        // Stage 0: Prelude + Looped Core (all 3 passes!) + Postlude prefix on GPU 0
        cuda_ok(cudaSetDevice(rt0.device), "fwd asym stage0");
        cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "fwd wait embd");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_inp_sa, rt0.device, rt1.d_inp_sa, rt1.device, TH_bytes, rt0.stream), "fwd hop embd");
        run_prelude(T, kv_len_max);
        run_core(T, kv_len_max);
        run_postlude_prefix(T, kv_len_max);
        cuda_ok(cudaEventRecord(rt0.done_event, rt0.stream), "fwd rec pre+core");

        // Hop: GPU0 -> GPU1 (cur, blocks[0..n_total_blk-1])
        cuda_ok(cudaSetDevice(rt1.device), "asym hop setDevice1");
        cuda_ok(cudaStreamWaitEvent(rt1.stream, rt0.done_event, 0), "fwd wait pre+core");
        cuda_ok(cudaMemcpyPeerAsync(rt1.d_cur, rt1.device, rt0.d_cur, rt0.device, TH_bytes, rt1.stream), "asym hop cur");
        for (int b = 0; b < n_total_blk; ++b) {
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_blocks[b], rt1.device, rt0.d_blocks[b], rt0.device, TH_bytes, rt1.stream), "asym hop blk");
        }

        // Stage 1: Postlude tail + output depth_mix + output_norm on GPU 1 -> hop last-token x_norm (9 KB) to GPU 0
        run_postlude_and_head(T, false, kv_len_max);
        cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "fwd rec postlude");

        // Stage 2: Hot lm_head on GPU 0!
        cuda_ok(cudaSetDevice(rt0.device), "fwd asym head");
        cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "fwd wait postlude");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_x_norm, rt0.device, rt1.d_x_norm, rt1.device, H_bytes, rt0.stream), "fwd hop xnorm");
        run_head_only(false);
    } else {
        auto & rt1 = runtimes_[1];
        const size_t TH_bytes = static_cast<size_t>(T) * cfg_.n_embd * sizeof(float);
        const int n_pre_blk   = cfg_.core_start / cfg_.attn_res_block_size;
        const int n_core_blk  = (cfg_.core_end - cfg_.core_start) / cfg_.attn_res_block_size;

        cuda_ok(cudaSetDevice(rt1.device), "fwd setDevice1");
        cuda_ok(cudaMemcpyAsync(rt1.d_pos, positions.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "copy pos1");

        // Stage 0: Prelude on GPU 0
        run_prelude(T, kv_len_max);
        cuda_ok(cudaStreamSynchronize(rt0.stream), "sync prelude");

        // Hop 1: GPU0 -> GPU1 (cur, prelude, blocks[0..n_pre_blk-1])
        cuda_ok(cudaSetDevice(rt1.device), "hop1 setDevice1");
        cuda_ok(cudaMemcpyPeerAsync(rt1.d_cur,     rt1.device, rt0.d_cur,     rt0.device, TH_bytes, rt1.stream), "hop1 cur");
        cuda_ok(cudaMemcpyPeerAsync(rt1.d_prelude, rt1.device, rt0.d_prelude, rt0.device, TH_bytes, rt1.stream), "hop1 prelude");
        for (int b = 0; b < n_pre_blk; ++b) {
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_blocks[b], rt1.device, rt0.d_blocks[b], rt0.device, TH_bytes, rt1.stream), "hop1 blk");
        }

        // Stage 1: Looped core (3 passes!) on GPU 1
        run_core(T, kv_len_max);
        cuda_ok(cudaStreamSynchronize(rt1.stream), "sync core");

        // Hop 2: GPU1 -> GPU0 (cur, blocks[n_pre_blk .. n_pre_blk + n_core_blk - 1])
        cuda_ok(cudaSetDevice(rt0.device), "hop2 setDevice0");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_cur, rt0.device, rt1.d_cur, rt1.device, TH_bytes, rt0.stream), "hop2 cur");
        for (int b = 0; b < n_core_blk; ++b) {
            const int idx = n_pre_blk + b;
            cuda_ok(cudaMemcpyPeerAsync(rt0.d_blocks[idx], rt0.device, rt1.d_blocks[idx], rt1.device, TH_bytes, rt0.stream), "hop2 blk");
        }

        // Stage 2: Postlude + Output Head on GPU 0
        run_postlude_and_head(T, false, kv_len_max);
    }

    auto & head_rt = runtimes_[0];
    out_logits.resize(cfg_.n_vocab_unpadded);
    cuda_ok(cudaSetDevice(head_rt.device), "fwd readout setDevice");
    cuda_ok(cudaMemcpyAsync(out_logits.data(), head_rt.d_logits,
                            static_cast<size_t>(cfg_.n_vocab_unpadded) * sizeof(float),
                            cudaMemcpyDeviceToHost, head_rt.stream), "copy logits");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "fwd sync");
    if (prof_env && g_ink2_prof.n_layers > 0) g_ink2_prof.print("FWD", T);
}

int32_t Inkling2LoopModel::forward_decode_greedy(int32_t token, int32_t pos) {
    if (use_cuda_graphs_ && !graphs_ready_) {
        capture_decode_graphs();
    }

    static const bool prof_env = (std::getenv("ROOKERY_PROFILE") != nullptr && std::atoi(std::getenv("ROOKERY_PROFILE")) > 0);
    if (prof_env) g_ink2_prof.reset();
    auto & rt0 = runtimes_[0];
    cuda_ok(cudaSetDevice(rt0.device), "dec setDevice0");
    if (!(expert_split_mode_ || (runtimes_.size() >= 2 && postlude_split_ip_ >= 0))) {
        cuda_ok(cudaMemcpyAsync(rt0.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "dec tok");
    }
    cuda_ok(cudaMemcpyAsync(rt0.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "dec pos0");

    if (expert_split_mode_) {
        auto & rt1 = runtimes_[1];
        if (graphs_ready_ && graph_all_ && graph_es_worker_) {
            const int32_t sid = ++split_step_id_;
            cuda_ok(cudaSetDevice(rt1.device), "dec es gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "dec es tok1");
            cuda_ok(cudaMemcpyAsync(rt1.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "dec es sid1");
            cuda_ok(cudaGraphLaunch(graph_es_worker_, rt1.stream), "dec es launch w1");

            cuda_ok(cudaSetDevice(rt0.device), "dec es gpu0");
            cuda_ok(cudaMemcpyAsync(rt0.d_step_id, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, rt0.stream), "dec es sid0");
            cuda_ok(cudaGraphLaunch(graph_all_, rt0.stream), "dec es launch g0");
        } else {
            const size_t H_bytes = static_cast<size_t>(cfg_.n_embd) * sizeof(float);
            cuda_ok(cudaSetDevice(rt1.device), "dec es ng gpu1");
            cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "dec es ng tok1");
            launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_inp_sa, cfg_.n_embd, 1, 1, rt1.stream);
            cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "dec es ng embd ev");

            cuda_ok(cudaSetDevice(rt0.device), "dec es ng gpu0");
            cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "dec es ng wait embd");
            cuda_ok(cudaMemcpyPeerAsync(rt0.d_inp_sa, rt0.device, rt1.d_inp_sa, rt1.device, H_bytes, rt0.stream), "dec es ng hop embd");
            run_single_gpu_all(1, true, pos + 1, false);
        }
    } else if (runtimes_.size() == 1) {
        if (graphs_ready_ && graph_all_) {
            cuda_ok(cudaGraphLaunch(graph_all_, rt0.stream), "launch graph_all");
        } else {
            run_single_gpu_all(1, true, pos + 1, false);
        }
    } else if (postlude_split_ip_ >= 0) {
        auto & rt1 = runtimes_[1];
        const size_t H_bytes  = static_cast<size_t>(cfg_.n_embd) * sizeof(float);
        const int n_total_blk = (postlude_split_ip_ + cfg_.attn_res_block_size - 1) / cfg_.attn_res_block_size;

        // Cold token_embd lookup on GPU 1 (9 KB peer copy to GPU 0)
        cuda_ok(cudaSetDevice(rt1.device), "dec asym setDevice1");
        cuda_ok(cudaMemcpyAsync(rt1.d_tokens, &token, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "dec tok1");
        cuda_ok(cudaMemcpyAsync(rt1.d_pos,    &pos,   sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "dec pos1");
        launch_embedding_lookup(tok_embd_, rt1.d_tokens, rt1.d_inp_sa, cfg_.n_embd, 1, 1, rt1.stream);
        cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "dec rec embd");

        cuda_ok(cudaSetDevice(rt0.device), "dec asym stage0");
        cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "dec wait embd");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_inp_sa, rt0.device, rt1.d_inp_sa, rt1.device, H_bytes, rt0.stream), "dec hop embd");
        if (graphs_ready_ && graph_prelude_) {
            cuda_ok(cudaGraphLaunch(graph_prelude_, rt0.stream), "launch pre+core");
        } else {
            run_prelude(1, pos + 1);
            run_core(1, pos + 1);
            run_postlude_prefix(1, pos + 1);
        }
        cuda_ok(cudaEventRecord(rt0.done_event, rt0.stream), "rec pre+core");

        cuda_ok(cudaSetDevice(rt1.device), "dec asym stage1");
        cuda_ok(cudaStreamWaitEvent(rt1.stream, rt0.done_event, 0), "wait pre+core");
        cuda_ok(cudaMemcpyPeerAsync(rt1.d_cur, rt1.device, rt0.d_cur, rt0.device, H_bytes, rt1.stream), "dec asym cur");
        for (int b = 0; b < n_total_blk; ++b) {
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_blocks[b], rt1.device, rt0.d_blocks[b], rt0.device, H_bytes, rt1.stream), "dec asym blk");
        }
        if (graphs_ready_ && graph_postlude_) {
            cuda_ok(cudaGraphLaunch(graph_postlude_, rt1.stream), "launch postlude");
        } else {
            run_postlude_and_head(1, true, pos + 1);
        }
        cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "rec postlude");

        // Hot lm_head on GPU 0 (732 GB/s HBM2!)
        cuda_ok(cudaSetDevice(rt0.device), "dec asym head");
        cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "wait postlude");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_x_norm, rt0.device, rt1.d_x_norm, rt1.device, H_bytes, rt0.stream), "dec hop xnorm");
        if (graphs_ready_ && graph_head_) {
            cuda_ok(cudaGraphLaunch(graph_head_, rt0.stream), "launch head");
        } else {
            run_head_only(true);
        }
    } else {
        auto & rt1 = runtimes_[1];
        const size_t H_bytes  = static_cast<size_t>(cfg_.n_embd) * sizeof(float);
        const int n_pre_blk   = cfg_.core_start / cfg_.attn_res_block_size;
        const int n_core_blk  = (cfg_.core_end - cfg_.core_start) / cfg_.attn_res_block_size;

        cuda_ok(cudaSetDevice(rt1.device), "dec setDevice1");
        cuda_ok(cudaMemcpyAsync(rt1.d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt1.stream), "dec pos1");

        cuda_ok(cudaSetDevice(rt0.device), "dec stage0");
        if (graphs_ready_ && graph_prelude_) cuda_ok(cudaGraphLaunch(graph_prelude_, rt0.stream), "launch prelude");
        else run_prelude(1, pos + 1);
        cuda_ok(cudaEventRecord(rt0.done_event, rt0.stream), "rec prelude");

        cuda_ok(cudaSetDevice(rt1.device), "dec stage1");
        cuda_ok(cudaStreamWaitEvent(rt1.stream, rt0.done_event, 0), "wait prelude");
        cuda_ok(cudaMemcpyPeerAsync(rt1.d_cur,     rt1.device, rt0.d_cur,     rt0.device, H_bytes, rt1.stream), "dec hop1 cur");
        cuda_ok(cudaMemcpyPeerAsync(rt1.d_prelude, rt1.device, rt0.d_prelude, rt0.device, H_bytes, rt1.stream), "dec hop1 pre");
        for (int b = 0; b < n_pre_blk; ++b) {
            cuda_ok(cudaMemcpyPeerAsync(rt1.d_blocks[b], rt1.device, rt0.d_blocks[b], rt0.device, H_bytes, rt1.stream), "dec hop1 blk");
        }
        if (graphs_ready_ && graph_core_) cuda_ok(cudaGraphLaunch(graph_core_, rt1.stream), "launch core");
        else run_core(1, pos + 1);
        cuda_ok(cudaEventRecord(rt1.done_event, rt1.stream), "rec core");

        cuda_ok(cudaSetDevice(rt0.device), "dec stage2");
        cuda_ok(cudaStreamWaitEvent(rt0.stream, rt1.done_event, 0), "wait core");
        cuda_ok(cudaMemcpyPeerAsync(rt0.d_cur, rt0.device, rt1.d_cur, rt1.device, H_bytes, rt0.stream), "dec hop2 cur");
        for (int b = 0; b < n_core_blk; ++b) {
            const int idx = n_pre_blk + b;
            cuda_ok(cudaMemcpyPeerAsync(rt0.d_blocks[idx], rt0.device, rt1.d_blocks[idx], rt1.device, H_bytes, rt0.stream), "dec hop2 blk");
        }
        if (graphs_ready_ && graph_postlude_) cuda_ok(cudaGraphLaunch(graph_postlude_, rt0.stream), "launch postlude");
        else run_postlude_and_head(1, true, pos + 1);
    }

    auto & head_rt = runtimes_[0];
    int32_t next_tok = 0;
    cuda_ok(cudaSetDevice(head_rt.device), "dec readout");
    cuda_ok(cudaMemcpyAsync(&next_tok, head_rt.d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, head_rt.stream), "copy argmax");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "dec sync");
    if (prof_env && g_ink2_prof.n_layers > 0) g_ink2_prof.print("DEC", 1);
    return next_tok;
}

void Inkling2LoopModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    forward_decode_greedy(token, pos);
    auto & head_rt = runtimes_[0];
    out_logits.resize(cfg_.n_vocab_unpadded);
    cuda_ok(cudaSetDevice(head_rt.device), "dec logits setDevice");
    cuda_ok(cudaMemcpyAsync(out_logits.data(), head_rt.d_logits,
                            static_cast<size_t>(cfg_.n_vocab_unpadded) * sizeof(float),
                            cudaMemcpyDeviceToHost, head_rt.stream), "dec copy logits");
    cuda_ok(cudaStreamSynchronize(head_rt.stream), "dec logits sync");
}

} // namespace rookery
