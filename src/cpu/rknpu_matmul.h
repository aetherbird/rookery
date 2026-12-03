#pragma once

#include "cpu/cpu_kernels.h"
#include "cpu/cpu_pool.h"

#include <cstddef>
#include <cstdint>

namespace rookery::cpu {

enum class RknpuPrec {
    Auto,
    Int8,
    Bf16,
};

struct RknpuStats {
    uint64_t calls          = 0;
    uint64_t cache_hits     = 0;
    uint64_t cache_misses   = 0;
    uint64_t cache_evicts   = 0;
    uint64_t total_ops      = 0;
    double   submit_ms      = 0.0;
    double   pack_w_ms      = 0.0;
    double   act_prep_ms    = 0.0;
    double   out_dequant_ms = 0.0;
    size_t   resident_bytes = 0;
    size_t   budget_bytes   = 0;
    int      active_domains = 0;
};

// Direct zero-dependency RK3588 NPU DRM matmul engine (targets kernel rknpu driver on /dev/dri/renderD*).
// Compiles to a lightweight no-op stub on non-aarch64-Linux platforms with zero external dependencies.
//
// Features:
//   - Row-major activation A[T, K] and row-major output C[T, N] (zero host scatter/de-tile).
//   - 3-core parallel BY_N dispatch (all 3 RK3588 NPU cores in one DRM submit ioctl).
//   - Partial cache-line-aligned DMA BO sync (avoids flushing unused scratch capacity).
//   - INT8 W8A8 (up to ~2.6 TOPS) with NEON Block-256 Walsh-Hadamard outlier smoothing (FWHT)
//     + per-row activation scale + per-channel weight scale.
//   - BF16 -> FP32 (up to ~1.15 TFLOPS) with zero quantization error and full FP32 dynamic range.
//   - Fused Gated FFN (gate+up concatenated into one 3-core NPU dispatch -> L1-resident SwiGLU/GeGLU
//     + FWHT256 + quantize directly into down-proj input -> down-proj on NPU).
//   - Multi-domain IOMMU support + bounded LRU resident packed weight cache keyed by content fingerprint.
//
// Environment controls:
//   ROOKERY_NPU=auto|1|0             (default: auto - enabled when RK3588 rknpu DRM device is present)
//   ROOKERY_NPU_PREC=auto|int8|bf16  (default: auto -> int8 + FWHT256)
//   ROOKERY_NPU_FWHT=1|0             (default: 1 - orthogonal 256-pt Hadamard rotation for INT8)
//   ROOKERY_NPU_MIN_M=<int>          (default: 16 - minimum batch tokens T to offload)
//   ROOKERY_NPU_CACHE_MB=<int>       (default: auto based on MemAvailable)
//   ROOKERY_NPU_STATS=1              (print summary telemetry at exit / on demand)
class RknpuEngine {
public:
    static RknpuEngine & instance();

    // Fast lock-free availability check (safe on hot T=1 decode path).
    bool available() const noexcept;

    // Minimum batch size T eligible for NPU offload.
    int min_batch() const noexcept;

    // Returns true if (W, T) meets hardware alignment, shape, and batch thresholds.
    bool should_offload(const CpuTensor & W, int T) const noexcept;

    // Single linear projection: Y[T, N] = X[T, K] * W[N, K]^T.
    // Returns true if executed on NPU, false if caller should fall back to CPU.
    bool linear(ThreadPool & pool, const CpuTensor & W, const float * x, float * y, int T);

    // Multi-projection sharing ONE input X[T, K]: prepares/rotates/syncs A once across eligible specs.
    // Any small non-NPU specs in the batch fall back cleanly to CPU.
    bool linear_multi(ThreadPool & pool, const LinearSpec * specs, int n_specs, const float * x, int T);

    // Fused Gated FFN on NPU:
    //   out[T, H] = W_down @ act(W_gate @ x, W_up @ x)
    // Packs [W_gate; W_up] per-core interleaved into ONE single 3-core NPU dispatch, fuses
    // SwiGLU (is_geglu=false) or GeGLU-tanh (is_geglu=true) + FWHT256 + quantize in L1d cache
    // directly into W_down's activation buffer (zero intermediate DRAM traffic!), then runs W_down.
    // Passing pool == nullptr runs host glue on the calling thread (safe for concurrent CPU+NPU MoE!).
    bool gated_ffn(ThreadPool * pool,
                   const CpuTensor & W_gate,
                   const CpuTensor & W_up,
                   const CpuTensor & W_down,
                   const float * x,
                   float * out,
                   int T,
                   bool is_geglu,
                   float swiglu_clamp = 0.0f,
                   int min_m_override = 0);

    // Pre-pack [W_gate; W_up] + W_down in parallel across all CPU cores if resident cache has room
    // (respecting `reserve_bytes` so MoE experts never evict dense/attention weights).
    // Returns true if the expert is now resident in NPU cache (either already cached or freshly packed).
    bool ensure_gated_ffn_cached(ThreadPool & pool,
                                 const CpuTensor & W_gate,
                                 const CpuTensor & W_up,
                                 const CpuTensor & W_down,
                                 size_t reserve_bytes = 0);

    // Batched per-head projection: y[t, h, m] = sum_k x[t, h, k] * W[h, m, k]
    // where W has shape [K, M, n_heads]. Offloads all heads in one lock acquisition.
    bool batched_head_proj(ThreadPool & pool,
                           const CpuTensor & W,
                           const float * x,
                           float * y,
                           int T);

    // RK3588 NPU BF16 Flash-Attention for MLA (d_k=576, d_v=512, Q8_0 / Q4_0 / F16 KV cache).
    // Uses dedicated tiny reusable BOs on Domain 0 (never evicts static linear weights).
    bool flash_attn_mla(ThreadPool & pool,
                        const float * q576,
                        const void * kv_cache,
                        KvCacheType kv_type,
                        const int32_t * pos,
                        float * out,
                        int T,
                        int n_heads,
                        float scale);

    // RK3588 NPU BF16 Flash-Attention for GQA / SWA (head_dim=256/512, Q8_0 / Q4_0 / F16 KV cache).
    bool flash_attn_gqa(ThreadPool & pool,
                        const float * q,
                        const void * k_cache,
                        const void * v_cache,
                        KvCacheType kv_type,
                        const int32_t * pos,
                        float * out,
                        int T,
                        int n_head,
                        int n_kv,
                        int head_dim,
                        int max_slots,
                        int swa_window);

    // Clear resident weight cache (e.g. between tests or model switches).
    void clear_cache();

    // Telemetry snapshot & formatted report.
    RknpuStats stats() const;
    void print_stats() const;

private:
    RknpuEngine();
    ~RknpuEngine();
    RknpuEngine(const RknpuEngine &) = delete;
    RknpuEngine & operator=(const RknpuEngine &) = delete;

    struct Impl;
    Impl * impl_ = nullptr;
};

} // namespace rookery::cpu
