#include "core/device.h"
#include "kernels/kernels.h"
#include "kernels/q8_1_act.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace rookery {

namespace {

constexpr float kSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCoefA   = 0.044715f;

__device__ __forceinline__ float g4_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kGeluCoefA * x * x)));
}

__device__ __forceinline__ float g4_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float g4_warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// ============================================================================
// 1. Elementwise / Normalization / PLE / Activation / Softcap Kernels
// ============================================================================

__global__ void g4_scale_inplace_kernel(float * __restrict__ x, int64_t n, float scale) {
    const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i  = i4 * 4;
    if (i + 3 < n) {
        float4 v = reinterpret_cast<float4 *>(x)[i4];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        reinterpret_cast<float4 *>(x)[i4] = v;
    } else {
        for (int64_t j = i; j < n && j < i + 4; ++j) x[j] *= scale;
    }
}

__global__ void g4_scale_dev_inplace_kernel(float * __restrict__ x, const float * __restrict__ d_scale, int64_t n) {
    const float scale = __ldg(d_scale);
    const int64_t i4  = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i   = i4 * 4;
    if (i + 3 < n) {
        float4 v = reinterpret_cast<float4 *>(x)[i4];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        reinterpret_cast<float4 *>(x)[i4] = v;
    } else {
        for (int64_t j = i; j < n && j < i + 4; ++j) x[j] *= scale;
    }
}

// Fused PLE combine:
//   proj[t, il, c] -> rmsnorm(eps = rms_eps * n_embd) * proj_norm_w[c] * (1/sqrt(2))
//                   + raw_ple[t, il, c] * (sqrt(ple_dim) / sqrt(2))
__global__ void g4_ple_combine_kernel(
    const float * __restrict__ proj,
    const float * __restrict__ raw_ple,
    const float * __restrict__ proj_norm_w,
    float *       __restrict__ ple_out,
    int n_layers, int ple_dim, float proj_eps,
    float proj_norm_scale, float tok_ple_scale) {

    const int il = blockIdx.x;
    const int t  = blockIdx.y;
    const size_t row_off = (static_cast<size_t>(t) * n_layers + il) * ple_dim;
    const float * pr = proj    + row_off;
    const float * rr = raw_ple + row_off;
    float *       yr = ple_out + row_off;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < ple_dim; i += blockDim.x) {
        const float v = pr[i];
        ss += v * v;
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(ple_dim) + proj_eps);
    }
    __syncthreads();
    const float inv_rms = smem[0] * proj_norm_scale;

    for (int i = threadIdx.x; i < ple_dim; i += blockDim.x) {
        yr[i] = pr[i] * inv_rms * __ldg(&proj_norm_w[i]) + rr[i] * tok_ple_scale;
    }
}

__global__ void g4_geglu_kernel(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    float *       __restrict__ out,
    int64_t n) {

    const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i  = i4 * 4;
    if (i + 3 < n) {
        const float4 g = reinterpret_cast<const float4 *>(gate)[i4];
        const float4 u = reinterpret_cast<const float4 *>(up)[i4];
        reinterpret_cast<float4 *>(out)[i4] = make_float4(
            g4_gelu_tanh(g.x) * u.x,
            g4_gelu_tanh(g.y) * u.y,
            g4_gelu_tanh(g.z) * u.z,
            g4_gelu_tanh(g.w) * u.w);
    } else {
        for (int64_t j = i; j < n && j < i + 4; ++j) {
            out[j] = g4_gelu_tanh(gate[j]) * up[j];
        }
    }
}

__global__ void g4_ple_gate_gelu_mul_kernel(
    float *       __restrict__ gate,    // [T, ple_dim] in-place
    const float * __restrict__ ple,     // [T_full, n_layers, ple_dim]
    int T, int n_layers, int il, int ple_dim, int ple_tok_off) {

    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= ple_dim) return;
    const size_t g_idx = static_cast<size_t>(t) * ple_dim + c;
    const size_t p_idx = (static_cast<size_t>(ple_tok_off + t) * n_layers + il) * ple_dim + c;
    gate[g_idx] = g4_gelu_tanh(gate[g_idx]) * __ldg(&ple[p_idx]);
}

// Fast T=1 F16 PLE Gate GEMV + GeGLU * ple[il]:
//   gate[r] = gelu_tanh(dot(W_gate[r, :], x[:])) * ple[ple_tok_off, il, r]
// Requires H % 8 == 0. One warp per output row, 8 warps per block.
__global__ void g4_ple_f16_gate_mul_kernel(
    const __half * __restrict__ w_gate,
    const float *  __restrict__ x,
    const float *  __restrict__ ple,
    float *        __restrict__ gate_out,
    int H, int ple_dim, int n_layers, int il, int ple_tok_off) {

    const int row = blockIdx.x * 8 + threadIdx.y;
    if (row >= ple_dim) return;
    const int lane = threadIdx.x;
    const int H8   = H >> 3;
    const float4 * w4 = reinterpret_cast<const float4 *>(w_gate + static_cast<size_t>(row) * H);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);

    float acc = 0.0f;
    for (int i = lane; i < H8; i += 32) {
        const float4 wv = __ldg(&w4[i]);
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&wv);
        const float4 xv0 = __ldg(&x4[i * 2]);
        const float4 xv1 = __ldg(&x4[i * 2 + 1]);
        const float2 w0 = __half22float2(h2[0]);
        const float2 w1 = __half22float2(h2[1]);
        const float2 w2 = __half22float2(h2[2]);
        const float2 w3 = __half22float2(h2[3]);
        acc = fmaf(w0.x, xv0.x, fmaf(w0.y, xv0.y, acc));
        acc = fmaf(w1.x, xv0.z, fmaf(w1.y, xv0.w, acc));
        acc = fmaf(w2.x, xv1.x, fmaf(w2.y, xv1.y, acc));
        acc = fmaf(w3.x, xv1.z, fmaf(w3.y, xv1.w, acc));
    }
    acc = g4_warp_sum(acc);
    if (lane == 0) {
        const size_t p_idx = (static_cast<size_t>(ple_tok_off) * n_layers + il) * ple_dim + row;
        gate_out[row] = g4_gelu_tanh(acc) * __ldg(&ple[p_idx]);
    }
}

// Fast T=1 F16 PLE Proj GEMV: out[r] = dot(W_proj[r, :], gate[:])
// Requires ple_dim % 8 == 0 and ple_dim <= 1024. One warp per output row, 8 warps per block.
__global__ void g4_ple_f16_proj_kernel(
    const __half * __restrict__ w_proj,
    const float *  __restrict__ gate,
    float *        __restrict__ out,
    int H, int ple_dim) {

    __shared__ float sg[1024];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int i = tid; i < ple_dim; i += 256) {
        sg[i] = gate[i];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + threadIdx.y;
    if (row >= H) return;
    const int lane = threadIdx.x;
    const int P8   = ple_dim >> 3;
    const float4 * w4 = reinterpret_cast<const float4 *>(w_proj + static_cast<size_t>(row) * ple_dim);

    float acc = 0.0f;
    for (int i = lane; i < P8; i += 32) {
        const float4 wv = __ldg(&w4[i]);
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&wv);
        const int base = i * 8;
        const float2 w0 = __half22float2(h2[0]);
        const float2 w1 = __half22float2(h2[1]);
        const float2 w2 = __half22float2(h2[2]);
        const float2 w3 = __half22float2(h2[3]);
        acc = fmaf(w0.x, sg[base + 0], fmaf(w0.y, sg[base + 1], acc));
        acc = fmaf(w1.x, sg[base + 2], fmaf(w1.y, sg[base + 3], acc));
        acc = fmaf(w2.x, sg[base + 4], fmaf(w2.y, sg[base + 5], acc));
        acc = fmaf(w3.x, sg[base + 6], fmaf(w3.y, sg[base + 7], acc));
    }
    acc = g4_warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

// Fused Post-RMSNorm + Residual Add + Optional Layer Scalar:
//   out[r, i] = (res[r, i] + rmsnorm(sub[r], norm_w, eps)[i]) * (d_layer_scale ? d_layer_scale[0] : 1.0f)
__global__ void g4_post_norm_add_scale_kernel(
    const float * __restrict__ res,
    const float * __restrict__ sub,
    const float * __restrict__ norm_w,
    const float * __restrict__ d_layer_scale,
    float *       __restrict__ out,
    int dim, float eps) {

    const int row = blockIdx.x;
    const float * rr = res + static_cast<size_t>(row) * dim;
    const float * sr = sub + static_cast<size_t>(row) * dim;
    float *       yr = out + static_cast<size_t>(row) * dim;

    float ss = 0.0f;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4 * s4 = reinterpret_cast<const float4 *>(sr);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 v = s4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float v = sr[i];
            ss += v * v;
        }
    }

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    const float lscale  = d_layer_scale ? __ldg(d_layer_scale) : 1.0f;

    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4 * r4 = reinterpret_cast<const float4 *>(rr);
        const float4 * s4 = reinterpret_cast<const float4 *>(sr);
        const float4 * w4 = reinterpret_cast<const float4 *>(norm_w);
        float4 *       y4 = reinterpret_cast<float4 *>(yr);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 rv = r4[i];
            const float4 sv = s4[i];
            const float4 wv = __ldg(&w4[i]);
            y4[i] = make_float4(
                (rv.x + sv.x * inv_rms * wv.x) * lscale,
                (rv.y + sv.y * inv_rms * wv.y) * lscale,
                (rv.z + sv.z * inv_rms * wv.z) * lscale,
                (rv.w + sv.w * inv_rms * wv.w) * lscale);
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            yr[i] = (rr[i] + sr[i] * inv_rms * __ldg(&norm_w[i])) * lscale;
        }
    }
}

__global__ void g4_logit_softcap_kernel(float * __restrict__ x, int64_t n, float cap) {
    const float inv_cap = 1.0f / cap;
    const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i  = i4 * 4;
    if (i + 3 < n) {
        float4 v = reinterpret_cast<float4 *>(x)[i4];
        v.x = cap * tanhf(v.x * inv_cap);
        v.y = cap * tanhf(v.y * inv_cap);
        v.z = cap * tanhf(v.z * inv_cap);
        v.w = cap * tanhf(v.w * inv_cap);
        reinterpret_cast<float4 *>(x)[i4] = v;
    } else {
        for (int64_t j = i; j < n && j < i + 4; ++j) {
            x[j] = cap * tanhf(x[j] * inv_cap);
        }
    }
}

// ============================================================================
// 2. Per-Head RMSNorm + Proportional NeoX RoPE + Unweighted V-Norm + KV Write
// ============================================================================

// 1 CTA (256 threads) per (t, head): supports head_dim = 256 (SWA) and 512 (Full)!
__global__ void g4_qk_norm_rope_neox_kernel(
    float *         __restrict__ x,          // [T, n_heads, head_dim]
    const float *   __restrict__ norm_w,     // [head_dim] or nullptr
    const float *   __restrict__ rope_freqs, // [head_dim/2] divisor or nullptr
    const int32_t * __restrict__ pos,        // [T]
    int n_heads, int head_dim, int rope_dim,
    float rms_eps, float freq_base, float rope_scale) {

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const float p_scaled = static_cast<float>(pos[t]) / rope_scale;
    float * hptr = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = hptr[i];
        ss += v * v;
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const int half_d = head_dim >> 1;
    const int half_r = rope_dim >> 1;
    for (int i = threadIdx.x; i < half_d; i += blockDim.x) {
        const float x0 = hptr[i]          * inv_rms * (norm_w ? __ldg(&norm_w[i])          : 1.0f);
        const float x1 = hptr[i + half_d] * inv_rms * (norm_w ? __ldg(&norm_w[i + half_d]) : 1.0f);
        if (i < half_r) {
            const float ffac = rope_freqs ? __ldg(&rope_freqs[i]) : 1.0f;
            if (ffac > 1e20f) {
                hptr[i]          = x0;
                hptr[i + half_d] = x1;
            } else {
                const float theta = p_scaled * powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim)) / ffac;
                float s, c;
                sincosf(theta, &s, &c);
                hptr[i]          = x0 * c - x1 * s;
                hptr[i + half_d] = x0 * s + x1 * c;
            }
        } else {
            hptr[i]          = x0;
            hptr[i + half_d] = x1;
        }
    }
}

// Unweighted per-head V RMSNorm + K/V cache write (16B-aligned SoA Q8_0, SoA Q4_0, or F16!)
// Ring-buffer indexing: slot = pos % kv_cap (enables SWA ring buffer for 128K-1M context!)
// Q8_0 SoA layout: [0 .. kv_cap * n_kv * head_dim) int8_t qs + uint16_t d[kv_cap * n_kv * (head_dim/32)]
// Q4_0 SoA layout: [0 .. kv_cap * n_kv * (head_dim/2)) uint8_t qs + uint16_t d[kv_cap * n_kv * (head_dim/32)]
template <KvCacheType KV_TYPE>
__global__ void g4_vnorm_kv_write_kernel(
    const float *   __restrict__ k_in,     // [T, n_kv, head_dim] (already normed + RoPE'd)
    const float *   __restrict__ v_in,     // [T, n_kv, head_dim] (raw)
    void *          __restrict__ k_cache,
    void *          __restrict__ v_cache,
    const int32_t * __restrict__ pos,      // [T]
    int n_kv, int head_dim, int kv_cap, float rms_eps) {

    const int kvh  = blockIdx.x;
    const int t    = blockIdx.y;
    const int p    = pos[t];
    const int slot = p % kv_cap;
    const size_t src_off = (static_cast<size_t>(t) * n_kv + kvh) * head_dim;
    const float * kr = k_in + src_off;
    const float * vr = v_in + src_off;

    // 1. Compute V RMS across head_dim
    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = vr[i];
        ss += v * v;
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
    }
    __syncthreads();
    const float v_inv_rms = smem[0];

    if constexpr (KV_TYPE == KvCacheType::Q8_0) {
        const int n_blks  = head_dim >> 5;
        const int n_warps = blockDim.x >> 5;
        const size_t qs_total = static_cast<size_t>(kv_cap) * n_kv * head_dim;
        auto * k_qs = static_cast<int8_t *>(k_cache);
        auto * k_d  = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(k_cache) + qs_total);
        auto * v_qs = static_cast<int8_t *>(v_cache);
        auto * v_d  = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(v_cache) + qs_total);
        const size_t dst_blk_base = (static_cast<size_t>(slot) * n_kv + kvh) * n_blks;

        for (int b = warp; b < n_blks; b += n_warps) {
            const int d = b * 32 + lane;
            const size_t q_off = (dst_blk_base + b) * 32 + lane;
            {
                const float kv = kr[d];
                const float am = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(kv)), 0);
                const float sc = am * (1.0f / 127.0f);
                const float isc = (sc > 0.0f) ? (127.0f / am) : 0.0f;
                if (lane == 0) {
                    __half dh = __float2half_rn(sc);
                    k_d[dst_blk_base + b] = *reinterpret_cast<uint16_t *>(&dh);
                }
                k_qs[q_off] = static_cast<int8_t>(__float2int_rn(kv * isc));
            }
            {
                const float vv = vr[d] * v_inv_rms;
                const float am = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(vv)), 0);
                const float sc = am * (1.0f / 127.0f);
                const float isc = (sc > 0.0f) ? (127.0f / am) : 0.0f;
                if (lane == 0) {
                    __half dh = __float2half_rn(sc);
                    v_d[dst_blk_base + b] = *reinterpret_cast<uint16_t *>(&dh);
                }
                v_qs[q_off] = static_cast<int8_t>(__float2int_rn(vv * isc));
            }
        }
    } else if constexpr (KV_TYPE == KvCacheType::Q4_0) {
        const int n_blks  = head_dim >> 5;
        const int n_warps = blockDim.x >> 5;
        const size_t qs_total = static_cast<size_t>(kv_cap) * n_kv * (head_dim >> 1);
        auto * k_qs = static_cast<uint8_t *>(k_cache);
        auto * k_d  = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(k_cache) + qs_total);
        auto * v_qs = static_cast<uint8_t *>(v_cache);
        auto * v_d  = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(v_cache) + qs_total);
        const size_t dst_blk_base = (static_cast<size_t>(slot) * n_kv + kvh) * n_blks;

        for (int b = warp; b < n_blks; b += n_warps) {
            const int d = b * 32 + lane;
            {
                const float kv = kr[d];
                const float am = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(kv)), 0);
                const float sc = am * (1.0f / 7.0f);
                const float isc = (am > 0.0f) ? (7.0f / am) : 0.0f;
                int q = __float2int_rn(kv * isc) + 8;
                q = (q < 0) ? 0 : ((q > 15) ? 15 : q);
                const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
                if (lane < 16) {
                    k_qs[(dst_blk_base + b) * 16 + lane] = static_cast<uint8_t>(q | (q_hi << 4));
                }
                if (lane == 0) {
                    __half dh = __float2half_rn(sc);
                    k_d[dst_blk_base + b] = *reinterpret_cast<uint16_t *>(&dh);
                }
            }
            {
                const float vv = vr[d] * v_inv_rms;
                const float am = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(vv)), 0);
                const float sc = am * (1.0f / 7.0f);
                const float isc = (am > 0.0f) ? (7.0f / am) : 0.0f;
                int q = __float2int_rn(vv * isc) + 8;
                q = (q < 0) ? 0 : ((q > 15) ? 15 : q);
                const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
                if (lane < 16) {
                    v_qs[(dst_blk_base + b) * 16 + lane] = static_cast<uint8_t>(q | (q_hi << 4));
                }
                if (lane == 0) {
                    __half dh = __float2half_rn(sc);
                    v_d[dst_blk_base + b] = *reinterpret_cast<uint16_t *>(&dh);
                }
            }
        }
    } else {
        auto * kc = static_cast<__half *>(k_cache);
        auto * vc = static_cast<__half *>(v_cache);
        const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kvh) * head_dim;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            kc[dst_off + i] = __float2half_rn(kr[i]);
            vc[dst_off + i] = __float2half_rn(vr[i] * v_inv_rms);
        }
    }
}

// ============================================================================
// 3. Tiled FlashAttention Prefill (head_dim = 256 SWA or 512 Full, scale = 1.0)
// ============================================================================

template <typename TDst>
__global__ void g4_q_pack_kernel(
    const float * __restrict__ q,
    TDst *        __restrict__ q_out,
    int T, int n_head, int n_kv, int head_dim) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(T) * n_head * head_dim;
    if (idx >= tot) return;
    const int d   = static_cast<int>(idx % head_dim);
    const int rem = static_cast<int>(idx / head_dim);
    const int h   = rem % n_head;
    const int t   = rem / n_head;
    const int gqa = n_head / n_kv;
    const int kvh = h / gqa;
    const int g   = h % gqa;
    const size_t dst = ((static_cast<size_t>(kvh) * T + t) * gqa + g) * head_dim + d;
    if constexpr (std::is_same_v<TDst, __half>) {
        q_out[dst] = __float2half_rn(q[idx]);
    } else {
        q_out[dst] = q[idx];
    }
}

__global__ void g4_init_flash_ml_kernel(float * __restrict__ d_m, float * __restrict__ d_l, int M_tot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M_tot) {
        d_m[i] = -FLT_MAX;
        d_l[i] = 0.0f;
    }
}

template <KvCacheType KV_TYPE, typename TDst>
__global__ void g4_dequant_kv_tile_kernel(
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    TDst *       __restrict__ k_out,
    TDst *       __restrict__ v_out,
    int k0, int kc, int n_kv, int head_dim, int kv_cap) {

    const int kvh  = blockIdx.x;
    const int kp   = blockIdx.y;
    const int slot = (k0 + kp) % kv_cap;
    const size_t dst_base = (static_cast<size_t>(kvh) * kc + kp) * head_dim;

    if constexpr (KV_TYPE == KvCacheType::Q8_0) {
        const int n_blks  = head_dim >> 5;
        const int lane    = threadIdx.x;
        const int warp    = threadIdx.y;
        const int n_warps = blockDim.y;
        const size_t qs_total = static_cast<size_t>(kv_cap) * n_kv * head_dim;
        const auto * k_qs = static_cast<const int8_t *>(k_cache);
        const auto * k_d  = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(k_cache) + qs_total);
        const auto * v_qs = static_cast<const int8_t *>(v_cache);
        const auto * v_d  = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(v_cache) + qs_total);
        const size_t b0   = (static_cast<size_t>(slot) * n_kv + kvh) * n_blks;

        for (int b = warp; b < n_blks; b += n_warps) {
            __half kd_h, vd_h;
            *reinterpret_cast<uint16_t *>(&kd_h) = __ldg(&k_d[b0 + b]);
            *reinterpret_cast<uint16_t *>(&vd_h) = __ldg(&v_d[b0 + b]);
            const size_t q_off = (b0 + b) * 32 + lane;
            const float kv = __half2float(kd_h) * static_cast<float>(__ldg(&k_qs[q_off]));
            const float vv = __half2float(vd_h) * static_cast<float>(__ldg(&v_qs[q_off]));
            const int d = b * 32 + lane;
            if constexpr (std::is_same_v<TDst, __half>) {
                k_out[dst_base + d] = __float2half_rn(kv);
                v_out[dst_base + d] = __float2half_rn(vv);
            } else {
                k_out[dst_base + d] = kv;
                v_out[dst_base + d] = vv;
            }
        }
    } else if constexpr (KV_TYPE == KvCacheType::Q4_0) {
        const int n_blks  = head_dim >> 5;
        const int lane    = threadIdx.x;
        const int warp    = threadIdx.y;
        const int n_warps = blockDim.y;
        const int j       = lane & 15;
        const int hi      = lane >> 4;
        const size_t qs_total = static_cast<size_t>(kv_cap) * n_kv * (head_dim >> 1);
        const auto * k_qs = static_cast<const uint8_t *>(k_cache);
        const auto * k_d  = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(k_cache) + qs_total);
        const auto * v_qs = static_cast<const uint8_t *>(v_cache);
        const auto * v_d  = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(v_cache) + qs_total);
        const size_t b0   = (static_cast<size_t>(slot) * n_kv + kvh) * n_blks;

        for (int b = warp; b < n_blks; b += n_warps) {
            __half kd_h, vd_h;
            *reinterpret_cast<uint16_t *>(&kd_h) = __ldg(&k_d[b0 + b]);
            *reinterpret_cast<uint16_t *>(&vd_h) = __ldg(&v_d[b0 + b]);
            const uint8_t kb = __ldg(&k_qs[(b0 + b) * 16 + j]);
            const uint8_t vb = __ldg(&v_qs[(b0 + b) * 16 + j]);
            const int kq = static_cast<int>(hi ? (kb >> 4) : (kb & 0x0Fu)) - 8;
            const int vq = static_cast<int>(hi ? (vb >> 4) : (vb & 0x0Fu)) - 8;
            const float kv = __half2float(kd_h) * static_cast<float>(kq);
            const float vv = __half2float(vd_h) * static_cast<float>(vq);
            const int d = b * 32 + lane;
            if constexpr (std::is_same_v<TDst, __half>) {
                k_out[dst_base + d] = __float2half_rn(kv);
                v_out[dst_base + d] = __float2half_rn(vv);
            } else {
                k_out[dst_base + d] = kv;
                v_out[dst_base + d] = vv;
            }
        }
    } else {
        const auto * kc_h = static_cast<const __half *>(k_cache);
        const auto * vc_h = static_cast<const __half *>(v_cache);
        const size_t src  = (static_cast<size_t>(slot) * n_kv + kvh) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const __half kh = __ldg(&kc_h[src + d]);
            const __half vh = __ldg(&vc_h[src + d]);
            if constexpr (std::is_same_v<TDst, __half>) {
                k_out[dst_base + d] = kh;
                v_out[dst_base + d] = vh;
            } else {
                k_out[dst_base + d] = __half2float(kh);
                v_out[dst_base + d] = __half2float(vh);
            }
        }
    }
}

template <typename TS, typename TP>
__global__ void g4_flash_softmax_swa_rescale_kernel(
    const TS *      __restrict__ s_tile, // [n_kv * tc * gqa, kc]
    TP *            __restrict__ p_tile, // [n_kv * tc * gqa, kc]
    const int32_t * __restrict__ pos,    // [T]
    float *         __restrict__ d_m,    // [n_kv * T * gqa]
    float *         __restrict__ d_l,    // [n_kv * T * gqa]
    float *         __restrict__ d_oacc, // [n_kv * T * gqa, head_dim]
    int T, int t_start, int tc, int n_head, int n_kv, int head_dim,
    int k0, int kc, int swa_window) {

    const int srow = blockIdx.x; // 0 .. n_kv * tc * gqa - 1
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gqa  = n_head / n_kv;
    const int M_cur = tc * gqa;
    const int kvh  = srow / M_cur;
    const int rem  = srow - kvh * M_cur;
    const int t    = t_start + rem / gqa;
    const int g    = rem % gqa;
    const int row  = (kvh * T + t) * gqa + g;
    const int q_pos = pos[t];
    const int k_min = (swa_window > 0) ? (q_pos - swa_window + 1) : 0;

    const TS * s_row = s_tile + static_cast<size_t>(srow) * kc;
    TP *       p_row = p_tile + static_cast<size_t>(srow) * kc;

    float tmax = -FLT_MAX;
    for (int j = tid; j < kc; j += blockDim.x) {
        const int kp = k0 + j;
        if (kp >= k_min && kp <= q_pos) {
            const float v = std::is_same_v<TS, __half> ? __half2float(s_row[j]) : static_cast<float>(s_row[j]);
            tmax = fmaxf(tmax, v);
        }
    }
    __shared__ float s_red[8];
    tmax = g4_warp_max(tmax);
    if (lane == 0) s_red[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < 8) ? s_red[lane] : -FLT_MAX;
        mv = g4_warp_max(mv);
        if (lane == 0) s_red[0] = mv;
    }
    __syncthreads();
    const float tile_max = s_red[0];

    const float m_old = d_m[row];
    const float l_old = d_l[row];

    if (tile_max == -FLT_MAX) {
        for (int j = tid; j < kc; j += blockDim.x) {
            if constexpr (std::is_same_v<TP, __half>) p_row[j] = __float2half_rn(0.0f);
            else                                       p_row[j] = 0.0f;
        }
        return;
    }

    const float m_new = fmaxf(m_old, tile_max);
    const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);

    float lsum = 0.0f;
    for (int j = tid; j < kc; j += blockDim.x) {
        const int kp = k0 + j;
        float e = 0.0f;
        if (kp >= k_min && kp <= q_pos) {
            const float v = std::is_same_v<TS, __half> ? __half2float(s_row[j]) : static_cast<float>(s_row[j]);
            e = expf(v - m_new);
        }
        lsum += e;
        if constexpr (std::is_same_v<TP, __half>) p_row[j] = __float2half_rn(e);
        else                                       p_row[j] = e;
    }
    lsum = g4_warp_sum(lsum);
    if (lane == 0) s_red[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float lv = (lane < 8) ? s_red[lane] : 0.0f;
        lv = g4_warp_sum(lv);
        if (lane == 0) s_red[0] = lv;
    }
    __syncthreads();
    if (tid == 0) {
        d_m[row] = m_new;
        d_l[row] = l_old * alpha + s_red[0];
    }

    if (m_old != -FLT_MAX && alpha != 1.0f) {
        float * orow = d_oacc + static_cast<size_t>(row) * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) orow[d] *= alpha;
    }
}

__global__ void g4_accum_f16_slice_to_f32_kernel(
    const __half * __restrict__ src,   // [n_kv, tc * gqa, head_dim]
    float *        __restrict__ dst,   // [n_kv, T  * gqa, head_dim]
    int T, int t_start, int tc, int gqa, int n_kv, int head_dim) {

    const int M_cur = tc * gqa;
    const int64_t tot2 = (static_cast<int64_t>(n_kv) * M_cur * head_dim) >> 1;
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i2 >= tot2) return;
    const int hd2 = head_dim >> 1;
    const int d2  = static_cast<int>(i2 % hd2);
    const int srow = static_cast<int>(i2 / hd2);
    const int kvh = srow / M_cur;
    const int rem = srow - kvh * M_cur;
    const int drow = kvh * (T * gqa) + t_start * gqa + rem;

    const float2 a = __half22float2(reinterpret_cast<const __half2 *>(src)[i2]);
    float2 b = reinterpret_cast<float2 *>(dst + static_cast<size_t>(drow) * head_dim)[d2];
    b.x += a.x; b.y += a.y;
    reinterpret_cast<float2 *>(dst + static_cast<size_t>(drow) * head_dim)[d2] = b;
}

__global__ void g4_flash_finalize_unpack_kernel(
    const float * __restrict__ d_oacc, // [n_kv, T, gqa, head_dim]
    const float * __restrict__ d_l,    // [n_kv * T * gqa]
    float *       __restrict__ out,    // [T, n_head, head_dim]
    int T, int n_head, int n_kv, int head_dim) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(T) * n_head * head_dim;
    if (idx >= tot) return;
    const int d   = static_cast<int>(idx % head_dim);
    const int rem = static_cast<int>(idx / head_dim);
    const int h   = rem % n_head;
    const int t   = rem / n_head;
    const int gqa = n_head / n_kv;
    const int kvh = h / gqa;
    const int g   = h % gqa;
    const size_t row = (static_cast<size_t>(kvh) * T + t) * gqa + g;
    const float lval = d_l[row];
    const float inv_l = (lval > 0.0f) ? (1.0f / lval) : 0.0f;
    out[idx] = d_oacc[row * head_dim + d] * inv_l;
}

// ============================================================================
// 4. Coalesced Shared-KV Split-K MQA/GQA FlashDecode (head_dim = 256 or 512!)
//    1 CTA loads P_TILE=8 KV positions ONCE into smem for ALL gqa (8) Q heads!
// ============================================================================

template <int HEAD_DIM, int SPLITS>
__global__ __launch_bounds__(256) void g4_mqa_q8_decode_kernel(
    const float *   __restrict__ q_in,     // [T, n_head, HEAD_DIM]
    const void *    __restrict__ k_cache,  // SoA Q8_0: [max_ctx, n_kv, HEAD_DIM] int8 + [max_ctx, n_kv, NB] fp16
    const void *    __restrict__ v_cache,
    const int32_t * __restrict__ pos,      // [T]
    float *         __restrict__ part_m,   // [T, n_head, SPLITS]
    float *         __restrict__ part_l,   // [T, n_head, SPLITS]
    float *         __restrict__ part_o,   // [T, n_head, SPLITS, HEAD_DIM]
    int n_head, int n_kv, int kv_cap, int swa_window) {

    constexpr int NB        = HEAD_DIM / 32; // 8 (D=256) or 16 (D=512)
    constexpr int K_ITER    = NB / 4;        // 2 (D=256) or 4 (D=512)
    constexpr int OV_ELEMS  = HEAD_DIM / 32; // 8 (D=256) or 16 (D=512)
    constexpr int H_PER_BLK = 8;
    constexpr int P_TILE    = 8;

    __shared__ int32_t s_k_qs[P_TILE][NB][8];
    __shared__ float   s_k_d [P_TILE][NB];
    __shared__ int32_t s_v_qs[P_TILE][NB][8];
    __shared__ float   s_v_d [P_TILE][NB];

    const int gqa   = n_head / n_kv;
    const int kvh   = blockIdx.x / ((gqa + H_PER_BLK - 1) / H_PER_BLK);
    const int g_blk = blockIdx.x % ((gqa + H_PER_BLK - 1) / H_PER_BLK);
    const int s     = blockIdx.y;
    const int t     = blockIdx.z;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int tid  = warp * 32 + lane;
    const int g    = g_blk * H_PER_BLK + warp;
    const bool valid_h = (kvh < n_kv) && (g < gqa);
    const int h    = kvh * gqa + g;

    const int q_pos  = pos[t];
    const int p_min  = (swa_window > 0 && q_pos - swa_window + 1 > 0) ? (q_pos - swa_window + 1) : 0;
    const int p_end  = q_pos + 1;
    const int span   = p_end - p_min;
    const int chunk  = (span + SPLITS - 1) / SPLITS;
    const int p0     = p_min + s * chunk;
    const int p1     = (p0 + chunk < p_end) ? (p0 + chunk) : p_end;

    const int grp = lane >> 3; // 0..3
    const int sub = lane & 7;  // 0..7

    int32_t q_i32[K_ITER];
    float   q_d  [K_ITER];
    #pragma unroll
    for (int k = 0; k < K_ITER; ++k) { q_i32[k] = 0; q_d[k] = 0.0f; }

    if (valid_h && p0 < p1) {
        const float * qp = q_in + (static_cast<size_t>(t) * n_head + h) * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < K_ITER; ++k) {
            const int b = grp + 4 * k;
            const float4 qv = __ldg(reinterpret_cast<const float4 *>(qp + b * 32 + sub * 4));
            float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const float d     = am * (1.0f / 127.0f);
            const float inv_d = (d > 0.0f) ? (127.0f / am) : 0.0f;
            q_d[k] = d;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(qv.x * inv_d)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(qv.y * inv_d)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(qv.z * inv_d)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(qv.w * inv_d)));
            q_i32[k] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float ov[OV_ELEMS];
    #pragma unroll
    for (int i = 0; i < OV_ELEMS; ++i) ov[i] = 0.0f;

    const size_t qs_total = static_cast<size_t>(kv_cap) * n_kv * HEAD_DIM;
    const auto * k_qs4 = static_cast<const int4 *>(k_cache);
    const auto * k_d   = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(k_cache) + qs_total);
    const auto * v_qs4 = static_cast<const int4 *>(v_cache);
    const auto * v_d   = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(v_cache) + qs_total);
    int4 * sk_i4 = reinterpret_cast<int4 *>(s_k_qs);
    int4 * sv_i4 = reinterpret_cast<int4 *>(s_v_qs);

    for (int p = p0; p < p1; p += P_TILE) {
        const int n_p    = (p + P_TILE < p1) ? P_TILE : (p1 - p);
        const int tot_i4 = n_p * (NB * 2); // 100% coalesced 128-bit LDG.128!
        for (int idx = tid; idx < tot_i4; idx += 256) {
            const int c    = idx & (NB * 2 - 1);
            const int pi   = idx / (NB * 2);
            const int slot = (p + pi) % kv_cap;
            const size_t row_i4 = (static_cast<size_t>(slot) * n_kv + kvh) * (NB * 2) + c;
            sk_i4[idx] = __ldg(&k_qs4[row_i4]);
            sv_i4[idx] = __ldg(&v_qs4[row_i4]);
        }
        const int tot_d = n_p * NB;
        if (tid < tot_d) {
            const int b    = tid & (NB - 1);
            const int pi   = tid / NB;
            const int slot = (p + pi) % kv_cap;
            const size_t bidx = (static_cast<size_t>(slot) * n_kv + kvh) * NB + b;
            __half kdh, vdh;
            *reinterpret_cast<uint16_t *>(&kdh) = __ldg(&k_d[bidx]);
            *reinterpret_cast<uint16_t *>(&vdh) = __ldg(&v_d[bidx]);
            s_k_d[pi][b] = __half2float(kdh);
            s_v_d[pi][b] = __half2float(vdh);
        }
        __syncthreads();

        if (valid_h) {
            float scores[P_TILE];
            float m_tile = -FLT_MAX;
            #pragma unroll
            for (int pi = 0; pi < P_TILE; ++pi) {
                if (pi < n_p) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < K_ITER; ++k) {
                        const int b = grp + 4 * k;
                        const int dp = dp4a_s32(q_i32[k], s_k_qs[pi][b][sub], 0);
                        dot += (q_d[k] * s_k_d[pi][b]) * static_cast<float>(dp);
                    }
                    dot = g4_warp_sum(dot);
                    const float sc = __shfl_sync(0xffffffffu, dot, 0);
                    scores[pi] = sc;
                    m_tile = fmaxf(m_tile, sc);
                } else {
                    scores[pi] = -FLT_MAX;
                }
            }

            if (m_tile > m_i - 20.0f) {
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                l_i *= alpha;
                #pragma unroll
                for (int i = 0; i < OV_ELEMS; ++i) ov[i] *= alpha;

                #pragma unroll
                for (int pi = 0; pi < P_TILE; ++pi) {
                    const float sc = scores[pi];
                    if (sc > m_new - 18.0f) {
                        const float beta = expf(sc - m_new);
                        l_i += beta;
                        #pragma unroll
                        for (int k = 0; k < K_ITER; ++k) {
                            const int b = grp + 4 * k;
                            const int32_t v4 = s_v_qs[pi][b][sub];
                            const float c = beta * s_v_d[pi][b];
                            ov[k * 4 + 0] += c * static_cast<float>(static_cast<int8_t>(v4));
                            ov[k * 4 + 1] += c * static_cast<float>(static_cast<int8_t>(v4 >> 8));
                            ov[k * 4 + 2] += c * static_cast<float>(static_cast<int8_t>(v4 >> 16));
                            ov[k * 4 + 3] += c * static_cast<float>(static_cast<int8_t>(v4 >> 24));
                        }
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        const size_t slot = (static_cast<size_t>(t) * n_head + h) * SPLITS + s;
        if (lane == 0) {
            part_m[slot] = m_i;
            part_l[slot] = l_i;
        }
        float * op = part_o + slot * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < K_ITER; ++k) {
            const int b = grp + 4 * k;
            *reinterpret_cast<float4 *>(op + b * 32 + sub * 4) =
                make_float4(ov[k * 4 + 0], ov[k * 4 + 1], ov[k * 4 + 2], ov[k * 4 + 3]);
        }
    }
}

template <int HEAD_DIM, int SPLITS>
__global__ __launch_bounds__(256) void g4_mqa_q4_decode_kernel(
    const float *   __restrict__ q_in,
    const void *    __restrict__ k_cache, // SoA Q4_0: [kv_cap, n_kv, HEAD_DIM/2] u8 + [kv_cap, n_kv, NB] fp16
    const void *    __restrict__ v_cache,
    const int32_t * __restrict__ pos,
    float *         __restrict__ part_m,
    float *         __restrict__ part_l,
    float *         __restrict__ part_o,
    int n_head, int n_kv, int kv_cap, int swa_window) {

    constexpr int NB        = HEAD_DIM / 32; // 8 (D=256) or 16 (D=512)
    constexpr int K_ITER    = NB / 4;        // 2 (D=256) or 4 (D=512)
    constexpr int OV_ELEMS  = HEAD_DIM / 32; // 8 (D=256) or 16 (D=512)
    constexpr int H_PER_BLK = 8;
    constexpr int P_TILE    = 8;

    __shared__ uint32_t s_k_qs[P_TILE][NB][4];
    __shared__ float    s_k_d [P_TILE][NB];
    __shared__ uint32_t s_v_qs[P_TILE][NB][4];
    __shared__ float    s_v_d [P_TILE][NB];

    const int gqa   = n_head / n_kv;
    const int kvh   = blockIdx.x / ((gqa + H_PER_BLK - 1) / H_PER_BLK);
    const int g_blk = blockIdx.x % ((gqa + H_PER_BLK - 1) / H_PER_BLK);
    const int s     = blockIdx.y;
    const int t     = blockIdx.z;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..blockDim.y-1
    const int tid  = warp * 32 + lane;
    const int nthr = blockDim.y * 32;
    const int g    = g_blk * H_PER_BLK + warp;
    const bool valid_h = (kvh < n_kv) && (g < gqa);
    const int h    = kvh * gqa + g;

    const int q_pos  = pos[t];
    const int p_min  = (swa_window > 0 && q_pos - swa_window + 1 > 0) ? (q_pos - swa_window + 1) : 0;
    const int p_end  = q_pos + 1;
    const int span   = p_end - p_min;
    const int chunk  = (span + SPLITS - 1) / SPLITS;
    const int p0     = p_min + s * chunk;
    const int p1     = (p0 + chunk < p_end) ? (p0 + chunk) : p_end;

    const int grp = lane >> 3; // 0..3
    const int sub = lane & 7;  // 0..7 (0..3 = low nibbles 0..15, 4..7 = high nibbles 16..31)
    const int w_idx = sub & 3;
    const int shift = (sub >> 2) * 4;

    float q_f[OV_ELEMS];
    #pragma unroll
    for (int i = 0; i < OV_ELEMS; ++i) q_f[i] = 0.0f;
    if (valid_h && p0 < p1) {
        const float * qp = q_in + (static_cast<size_t>(t) * n_head + h) * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < K_ITER; ++k) {
            const int b = grp + 4 * k;
            const float4 qv = __ldg(reinterpret_cast<const float4 *>(qp + b * 32 + sub * 4));
            q_f[k * 4 + 0] = qv.x;
            q_f[k * 4 + 1] = qv.y;
            q_f[k * 4 + 2] = qv.z;
            q_f[k * 4 + 3] = qv.w;
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float ov[OV_ELEMS];
    #pragma unroll
    for (int i = 0; i < OV_ELEMS; ++i) ov[i] = 0.0f;

    const size_t qs_total = static_cast<size_t>(kv_cap) * n_kv * (HEAD_DIM >> 1);
    const auto * k_qs4 = static_cast<const int4 *>(k_cache);
    const auto * k_d   = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(k_cache) + qs_total);
    const auto * v_qs4 = static_cast<const int4 *>(v_cache);
    const auto * v_d   = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(v_cache) + qs_total);
    int4 * sk_i4 = reinterpret_cast<int4 *>(s_k_qs);
    int4 * sv_i4 = reinterpret_cast<int4 *>(s_v_qs);

    int slot_base = (p0 < p1) ? (p0 % kv_cap) : 0;
    for (int p = p0; p < p1; p += P_TILE) {
        const int n_p    = (p + P_TILE < p1) ? P_TILE : (p1 - p);
        const int tot_i4 = n_p * NB; // 1 int4 (16B) per Q4_0 block!
        for (int idx = tid; idx < tot_i4; idx += nthr) {
            const int b  = idx & (NB - 1);
            const int pi = idx / NB;
            int slot = slot_base + pi;
            if (slot >= kv_cap) slot -= kv_cap;
            const size_t bidx = (static_cast<size_t>(slot) * n_kv + kvh) * NB + b;
            sk_i4[idx] = __ldg(&k_qs4[bidx]);
            sv_i4[idx] = __ldg(&v_qs4[bidx]);
            __half kdh, vdh;
            *reinterpret_cast<uint16_t *>(&kdh) = __ldg(&k_d[bidx]);
            *reinterpret_cast<uint16_t *>(&vdh) = __ldg(&v_d[bidx]);
            s_k_d[pi][b] = __half2float(kdh);
            s_v_d[pi][b] = __half2float(vdh);
        }
        slot_base += P_TILE;
        if (slot_base >= kv_cap) slot_base -= kv_cap;
        __syncthreads();

        if (valid_h) {
            float scores[P_TILE];
            float m_tile = -FLT_MAX;
            #pragma unroll
            for (int pi = 0; pi < P_TILE; ++pi) {
                if (pi < n_p) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < K_ITER; ++k) {
                        const int b = grp + 4 * k;
                        const uint32_t w = s_k_qs[pi][b][w_idx] >> shift;
                        const float d0 = static_cast<float>(static_cast<int>(w & 0xFu) - 8);
                        const float d1 = static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8);
                        const float d2 = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
                        const float d3 = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
                        dot += s_k_d[pi][b] * (d0 * q_f[k * 4 + 0] + d1 * q_f[k * 4 + 1] +
                                               d2 * q_f[k * 4 + 2] + d3 * q_f[k * 4 + 3]);
                    }
                    dot = g4_warp_sum(dot);
                    const float sc = __shfl_sync(0xffffffffu, dot, 0);
                    scores[pi] = sc;
                    m_tile = fmaxf(m_tile, sc);
                } else {
                    scores[pi] = -FLT_MAX;
                }
            }

            if (m_tile > m_i - 20.0f) {
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                l_i *= alpha;
                #pragma unroll
                for (int i = 0; i < OV_ELEMS; ++i) ov[i] *= alpha;

                #pragma unroll
                for (int pi = 0; pi < P_TILE; ++pi) {
                    const float sc = scores[pi];
                    if (sc > m_new - 18.0f) {
                        const float beta = expf(sc - m_new);
                        l_i += beta;
                        #pragma unroll
                        for (int k = 0; k < K_ITER; ++k) {
                            const int b = grp + 4 * k;
                            const uint32_t w = s_v_qs[pi][b][w_idx] >> shift;
                            const float c = beta * s_v_d[pi][b];
                            ov[k * 4 + 0] += c * static_cast<float>(static_cast<int>(w & 0xFu) - 8);
                            ov[k * 4 + 1] += c * static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8);
                            ov[k * 4 + 2] += c * static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
                            ov[k * 4 + 3] += c * static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
                        }
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        const size_t slot = (static_cast<size_t>(t) * n_head + h) * SPLITS + s;
        if (lane == 0) {
            part_m[slot] = m_i;
            part_l[slot] = l_i;
        }
        float * op = part_o + slot * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < K_ITER; ++k) {
            const int b = grp + 4 * k;
            *reinterpret_cast<float4 *>(op + b * 32 + sub * 4) =
                make_float4(ov[k * 4 + 0], ov[k * 4 + 1], ov[k * 4 + 2], ov[k * 4 + 3]);
        }
    }
}

template <int HEAD_DIM, int SPLITS>
__global__ __launch_bounds__(256) void g4_mqa_f16_decode_kernel(
    const float *   __restrict__ q_in,
    const __half *  __restrict__ k_cache,
    const __half *  __restrict__ v_cache,
    const int32_t * __restrict__ pos,
    float *         __restrict__ part_m,
    float *         __restrict__ part_l,
    float *         __restrict__ part_o,
    int n_head, int n_kv, int kv_cap, int swa_window) {

    constexpr int H_PER_BLK = 8;
    constexpr int P_TILE    = 8;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32; // 8 or 16

    __shared__ __half s_k[P_TILE][HEAD_DIM];
    __shared__ __half s_v[P_TILE][HEAD_DIM];

    const int gqa   = n_head / n_kv;
    const int kvh   = blockIdx.x / ((gqa + H_PER_BLK - 1) / H_PER_BLK);
    const int g_blk = blockIdx.x % ((gqa + H_PER_BLK - 1) / H_PER_BLK);
    const int s     = blockIdx.y;
    const int t     = blockIdx.z;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int g    = g_blk * H_PER_BLK + warp;
    const bool valid_h = (kvh < n_kv) && (g < gqa);
    const int h    = kvh * gqa + g;

    const int q_pos = pos[t];
    const int p_min = (swa_window > 0 && q_pos - swa_window + 1 > 0) ? (q_pos - swa_window + 1) : 0;
    const int p_end = q_pos + 1;
    const int span  = p_end - p_min;
    const int chunk = (span + SPLITS - 1) / SPLITS;
    const int p0    = p_min + s * chunk;
    const int p1    = (p0 + chunk < p_end) ? (p0 + chunk) : p_end;

    float qv[ELEMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; ++i) qv[i] = 0.0f;
    if (valid_h && p0 < p1) {
        const float * qp = q_in + (static_cast<size_t>(t) * n_head + h) * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            qv[i] = __ldg(&qp[i * 32 + lane]);
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float ov[ELEMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; ++i) ov[i] = 0.0f;

    for (int p = p0; p < p1; p += P_TILE) {
        const int n_p    = (p + P_TILE < p1) ? P_TILE : (p1 - p);
        const int tot_i4 = n_p * (HEAD_DIM / 8); // 8 halfs per int4
        for (int idx = tid; idx < tot_i4; idx += 256) {
            const int c    = idx % (HEAD_DIM / 8);
            const int pi   = idx / (HEAD_DIM / 8);
            const int slot = (p + pi) % kv_cap;
            const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * HEAD_DIM;
            reinterpret_cast<int4 *>(s_k[pi])[c] = __ldg(&reinterpret_cast<const int4 *>(k_cache + base)[c]);
            reinterpret_cast<int4 *>(s_v[pi])[c] = __ldg(&reinterpret_cast<const int4 *>(v_cache + base)[c]);
        }
        __syncthreads();

        if (valid_h) {
            for (int pi = 0; pi < n_p; ++pi) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    dot += qv[i] * __half2float(s_k[pi][i * 32 + lane]);
                }
                dot = g4_warp_sum(dot);
                const float sc = __shfl_sync(0xffffffffu, dot, 0);
                const float m_new = fmaxf(m_i, sc);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                const float beta  = expf(sc - m_new);
                l_i = l_i * alpha + beta;
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    ov[i] = ov[i] * alpha + beta * __half2float(s_v[pi][i * 32 + lane]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        const size_t slot = (static_cast<size_t>(t) * n_head + h) * SPLITS + s;
        if (lane == 0) {
            part_m[slot] = m_i;
            part_l[slot] = l_i;
        }
        float * op = part_o + slot * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            op[i * 32 + lane] = ov[i];
        }
    }
}

template <int SPLITS>
__global__ void g4_splitk_reduce_kernel(
    const float * __restrict__ part_m, // [T, n_head, SPLITS]
    const float * __restrict__ part_l, // [T, n_head, SPLITS]
    const float * __restrict__ part_o, // [T, n_head, SPLITS, head_dim]
    float *       __restrict__ out,    // [T, n_head, head_dim]
    int n_head, int head_dim) {

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * n_head + h) * SPLITS;

    __shared__ float s_w[SPLITS];
    __shared__ float s_inv_l;

    if (threadIdx.x == 0) {
        float m_max = -FLT_MAX;
        for (int s = 0; s < SPLITS; ++s) {
            const float ms = part_m[base + s];
            if (ms > m_max) m_max = ms;
        }
        float l_tot = 0.0f;
        for (int s = 0; s < SPLITS; ++s) {
            const float ms = part_m[base + s];
            const float ls = part_l[base + s];
            const float w  = (ms > -FLT_MAX * 0.5f && ls > 0.0f) ? expf(ms - m_max) : 0.0f;
            s_w[s] = w;
            l_tot += w * ls;
        }
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    float * y = out + (static_cast<size_t>(t) * n_head + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < SPLITS; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                acc += w * part_o[(base + s) * head_dim + d];
            }
        }
        y[d] = acc * inv_l;
    }
}

// ============================================================================
// 5. Fast sm_60 FP16 cublasHgemm Prefill for Q6_K SoA & F16 Weights
// ============================================================================

__global__ void g4_dequant_q6_k_soa_f16_kernel(
    const uint8_t *  __restrict__ ql,
    const uint8_t *  __restrict__ qh,
    const int8_t *   __restrict__ scales,
    const uint16_t * __restrict__ d_arr,
    __half *         __restrict__ dst,
    int64_t n_blocks) {

    const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (bi >= n_blocks) return;
    const int l  = threadIdx.x;
    const int is = l >> 4;
    __half dh;
    *reinterpret_cast<uint16_t *>(&dh) = __ldg(&d_arr[bi]);
    const float dw = __half2float(dh);
    const int8_t * sc_b = scales + bi * 16;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t ql0 = __ldg(&ql[bi * 128 + h * 64 + l]);
        const uint32_t ql1 = __ldg(&ql[bi * 128 + h * 64 + 32 + l]);
        const uint32_t qhv = __ldg(&qh[bi * 64  + h * 32 + l]);

        const int q1 = static_cast<int>((ql0 & 0xFu) | ((qhv & 0x03u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0xFu) | ((qhv & 0x0Cu) << 2)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4)   |  (qhv & 0x30u))       - 32;
        const int q4 = static_cast<int>((ql1 >> 4)   | ((qhv >> 2) & 0x30u)) - 32;

        const float sc0 = dw * static_cast<float>(__ldg(&sc_b[h * 8 + is + 0]));
        const float sc2 = dw * static_cast<float>(__ldg(&sc_b[h * 8 + is + 2]));
        const float sc4 = dw * static_cast<float>(__ldg(&sc_b[h * 8 + is + 4]));
        const float sc6 = dw * static_cast<float>(__ldg(&sc_b[h * 8 + is + 6]));

        __half * out = dst + bi * 256 + h * 128;
        out[0  + l] = __float2half_rn(sc0 * static_cast<float>(q1));
        out[32 + l] = __float2half_rn(sc2 * static_cast<float>(q2));
        out[64 + l] = __float2half_rn(sc4 * static_cast<float>(q3));
        out[96 + l] = __float2half_rn(sc6 * static_cast<float>(q4));
    }
}

__global__ void g4_f16_to_f32_vec_kernel(const __half * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i  = i2 * 2;
    if (i + 1 < n) {
        reinterpret_cast<float2 *>(dst)[i2] = __half22float2(reinterpret_cast<const __half2 *>(src)[i2]);
    } else if (i < n) {
        dst[i] = __half2float(src[i]);
    }
}

// ============================================================================
// 6. High-Throughput SoA Q4_0 Weight Kernels (Embedding, Decode GEMV, Prefill GEMM)
//    - sm_60 (P100): IEEE-754 0x6400 nibble->half2 + block-normalized __hfma2 GEMV & cublasHgemm
//    - sm_61+ (GTX 1060 / Volta / Ampere): hardware dp4a_s32 Q4_0 x Q8_1 GEMV & Hgemm/Sgemm/TC
//    - sm_50/52 (Maxwell): clean FP32 GEMV & cublasSgemm
// ============================================================================

__global__ void g4_embedding_q4_0_soa_kernel(
    const uint8_t *  __restrict__ W_qs,
    const uint16_t * __restrict__ W_sc,
    const int32_t *  __restrict__ tokens,
    float *          __restrict__ out,
    int n_embd) {

    const int t = blockIdx.x;
    const int tok = tokens[t];
    const int nb_row = n_embd >> 5;
    const size_t row_b0 = static_cast<size_t>(tok) * nb_row;
    float * dst = out + static_cast<size_t>(t) * n_embd;

    const int lane    = threadIdx.x & 31;
    const int warp    = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int j       = lane & 15;
    const int hi      = lane >> 4;

    for (int b = warp; b < nb_row; b += n_warps) {
        __half dh;
        *reinterpret_cast<uint16_t *>(&dh) = __ldg(&W_sc[row_b0 + b]);
        const uint8_t qbyte = __ldg(&W_qs[(row_b0 + b) * 16 + j]);
        const int q = static_cast<int>(hi ? (qbyte >> 4) : (qbyte & 0x0Fu)) - 8;
        dst[b * 32 + lane] = __half2float(dh) * static_cast<float>(q);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
__device__ __forceinline__ __half2 g4_u32_to_h2(uint32_t u) {
    __half2 h;
    *reinterpret_cast<uint32_t *>(&h) = u;
    return h;
}

__device__ __forceinline__ uint32_t g4_lop3_and_or(uint32_t a, uint32_t mask, uint32_t bias) {
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(mask), "r"(bias));
    return res;
}

__device__ __forceinline__ float g4_q4_0_dot_h2(
    const int4 & w4, uint16_t wd_bits,
    const __half2 * p_xl0, const __half2 * p_xh0,
    const __half2 * p_xl1, const __half2 * p_xh1,
    float dx, float dy) {
    constexpr uint32_t MASK = 0x03C003C0u;
    constexpr uint32_t BIAS = 0x3C003C00u;
    __half wd_h;
    *reinterpret_cast<uint16_t *>(&wd_h) = wd_bits;
    __half2 s0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 s1 = __floats2half2_rn(0.0f, 0.0f);
    auto mac4 = [&](uint32_t w, __half2 xa0, __half2 xa1, __half2 xb0, __half2 xb1) {
        const uint32_t p0 = g4_lop3_and_or(w << 6, MASK, BIAS);
        const uint32_t p1 = g4_lop3_and_or(w >> 2, MASK, BIAS);
        const uint32_t p2 = g4_lop3_and_or(w << 2, MASK, BIAS);
        const uint32_t p3 = g4_lop3_and_or(w >> 6, MASK, BIAS);
        s0 = __hfma2(g4_u32_to_h2(p0), xa0, s0);
        s1 = __hfma2(g4_u32_to_h2(p1), xa1, s1);
        s0 = __hfma2(g4_u32_to_h2(p2), xb0, s0);
        s1 = __hfma2(g4_u32_to_h2(p3), xb1, s1);
    };
    mac4(static_cast<uint32_t>(w4.x), p_xl0[0], p_xl0[1], p_xh0[0], p_xh0[1]);
    mac4(static_cast<uint32_t>(w4.y), p_xl0[2], p_xl0[3], p_xh0[2], p_xh0[3]);
    mac4(static_cast<uint32_t>(w4.z), p_xl1[0], p_xl1[1], p_xh1[0], p_xh1[1]);
    mac4(static_cast<uint32_t>(w4.w), p_xl1[2], p_xl1[3], p_xh1[2], p_xh1[3]);
    const __half2 hsum = __hadd2(s0, s1);
    return (__half2float(wd_h) * dx) * ((__low2float(hsum) + __high2float(hsum)) - dy);
}
#endif

// 4-threads/block 100%-coalesced int4-store Q4_0 SoA -> FP16 dequantizer for prefill cublasHgemm!
__global__ void g4_dequant_q4_0_soa_f16_coalesced_kernel(
    const uint2 *    __restrict__ W_qs_u2,
    const uint16_t * __restrict__ W_sc,
    int4 *           __restrict__ dst_i4,
    int64_t n_blocks) {

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b   = tid >> 2;
    const int     q   = static_cast<int>(tid & 3);
    if (b >= n_blocks) return;

    const uint2 w2 = __ldg(&W_qs_u2[b * 2 + (q & 1)]);
    __half dh;
    *reinterpret_cast<uint16_t *>(&dh) = __ldg(&W_sc[b]);
    const float d = __half2float(dh);

    int4 out_val;
    auto * h2 = reinterpret_cast<__half2 *>(&out_val);
#if __CUDA_ARCH__ >= 600
    const __half2 d16  = __floats2half2_rn(16.0f * d, 16.0f * d);
    const __half2 dm24 = __floats2half2_rn(-24.0f * d, -24.0f * d);
    if ((q & 2) == 0) {
        const uint32_t p0 = ((w2.x <<  6) & 0x03C0u) | ((w2.x << 14) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p1 = ((w2.x >> 10) & 0x03C0u) | ((w2.x >>  2) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p2 = ((w2.y <<  6) & 0x03C0u) | ((w2.y << 14) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p3 = ((w2.y >> 10) & 0x03C0u) | ((w2.y >>  2) & 0x03C00000u) | 0x3C003C00u;
        h2[0] = __hfma2(g4_u32_to_h2(p0), d16, dm24);
        h2[1] = __hfma2(g4_u32_to_h2(p1), d16, dm24);
        h2[2] = __hfma2(g4_u32_to_h2(p2), d16, dm24);
        h2[3] = __hfma2(g4_u32_to_h2(p3), d16, dm24);
    } else {
        const uint32_t p0 = ((w2.x <<  2) & 0x03C0u) | ((w2.x << 10) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p1 = ((w2.x >> 14) & 0x03C0u) | ((w2.x >>  6) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p2 = ((w2.y <<  2) & 0x03C0u) | ((w2.y << 10) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p3 = ((w2.y >> 14) & 0x03C0u) | ((w2.y >>  6) & 0x03C00000u) | 0x3C003C00u;
        h2[0] = __hfma2(g4_u32_to_h2(p0), d16, dm24);
        h2[1] = __hfma2(g4_u32_to_h2(p1), d16, dm24);
        h2[2] = __hfma2(g4_u32_to_h2(p2), d16, dm24);
        h2[3] = __hfma2(g4_u32_to_h2(p3), d16, dm24);
    }
#else
    const int sh = (q & 2) ? 4 : 0;
    h2[0] = __floats2half2_rn((static_cast<float>((w2.x >> ( 0 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.x >> ( 8 + sh)) & 0xFu) - 8.0f) * d);
    h2[1] = __floats2half2_rn((static_cast<float>((w2.x >> (16 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.x >> (24 + sh)) & 0xFu) - 8.0f) * d);
    h2[2] = __floats2half2_rn((static_cast<float>((w2.y >> ( 0 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.y >> ( 8 + sh)) & 0xFu) - 8.0f) * d);
    h2[3] = __floats2half2_rn((static_cast<float>((w2.y >> (16 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.y >> (24 + sh)) & 0xFu) - 8.0f) * d);
#endif
    dst_i4[tid] = out_val;
}

// Vectorized 128-bit LDG.128 / STG.128 SoA Q4_0 -> F16/F32 dequantizer (1 block = 32 elems per thread)
template <typename TDst>
__global__ void g4_dequant_q4_0_soa_kernel(
    const int4 *     __restrict__ W_qs4,
    const uint16_t * __restrict__ W_sc,
    TDst *           __restrict__ dst,
    int64_t n_blocks) {

    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;

    const int4 w4 = __ldg(&W_qs4[b]);
    __half dh;
    *reinterpret_cast<uint16_t *>(&dh) = __ldg(&W_sc[b]);

    if constexpr (std::is_same_v<TDst, __half>) {
#if __CUDA_ARCH__ >= 600
        const __half2 d2    = __half2half2(dh);
        const __half2 c1032 = __floats2half2_rn(1032.0f, 1032.0f);
        auto unpack4 = [&](uint32_t w, __half2 & lo01, __half2 & lo23, __half2 & hi01, __half2 & hi23) {
            const uint32_t lo = w & 0x0F0F0F0Fu;
            const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
            lo01 = __hmul2(__hsub2(g4_u32_to_h2(__byte_perm(lo, 0x64u, 0x4140u)), c1032), d2);
            lo23 = __hmul2(__hsub2(g4_u32_to_h2(__byte_perm(lo, 0x64u, 0x4342u)), c1032), d2);
            hi01 = __hmul2(__hsub2(g4_u32_to_h2(__byte_perm(hi, 0x64u, 0x4140u)), c1032), d2);
            hi23 = __hmul2(__hsub2(g4_u32_to_h2(__byte_perm(hi, 0x64u, 0x4342u)), c1032), d2);
        };
        __half2 l0, l1, l2, l3, l4, l5, l6, l7;
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4(static_cast<uint32_t>(w4.x), l0, l1, h0, h1);
        unpack4(static_cast<uint32_t>(w4.y), l2, l3, h2, h3);
        unpack4(static_cast<uint32_t>(w4.z), l4, l5, h4, h5);
        unpack4(static_cast<uint32_t>(w4.w), l6, l7, h6, h7);

        int4 o0, o1, o2, o3;
        auto * p0 = reinterpret_cast<__half2 *>(&o0); p0[0] = l0; p0[1] = l1; p0[2] = l2; p0[3] = l3;
        auto * p1 = reinterpret_cast<__half2 *>(&o1); p1[0] = l4; p1[1] = l5; p1[2] = l6; p1[3] = l7;
        auto * p2 = reinterpret_cast<__half2 *>(&o2); p2[0] = h0; p2[1] = h1; p2[2] = h2; p2[3] = h3;
        auto * p3 = reinterpret_cast<__half2 *>(&o3); p3[0] = h4; p3[1] = h5; p3[2] = h6; p3[3] = h7;
        auto * dst4 = reinterpret_cast<int4 *>(dst);
        dst4[b * 4 + 0] = o0;
        dst4[b * 4 + 1] = o1;
        dst4[b * 4 + 2] = o2;
        dst4[b * 4 + 3] = o3;
#else
        const float d = __half2float(dh);
        const uint8_t * qb = reinterpret_cast<const uint8_t *>(&w4);
        for (int j = 0; j < 16; ++j) {
            dst[b * 32 + j]      = __float2half_rn(d * static_cast<float>(static_cast<int>(qb[j] & 0x0Fu) - 8));
            dst[b * 32 + j + 16] = __float2half_rn(d * static_cast<float>(static_cast<int>(qb[j] >> 4) - 8));
        }
#endif
    } else {
        const float d = __half2float(dh);
        const uint32_t ws[4] = {
            static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
            static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
        };
        auto * dst4 = reinterpret_cast<float4 *>(dst + b * 32);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ws[k];
            dst4[k] = make_float4(
                d * static_cast<float>(static_cast<int>(w & 0xFu) - 8),
                d * static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8),
                d * static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8),
                d * static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8));
            dst4[k + 4] = make_float4(
                d * static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8),
                d * static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8),
                d * static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8),
                d * static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8));
        }
    }
}

// Pre-normalize activation X[T, K] ONCE into block-normalized __half2 [-1, 1] in stride-2 pairs
// (x[0],x[2]), (x[1],x[3]), ... + per-block float scale (16*am).
// Pairs with the exact zero-PRMT 0x3C003C00 nibble-to-FP16x2 unpack (1.0 + q/16.0),
// storing float2 X_ds = { 16 * am, 1.5 * sum(x_n) } so inner dot loops need ZERO __hsub2!
__global__ void g4_quantize_x_h2_kernel(
    const float * __restrict__ X,
    __half2 *     __restrict__ X_h2, // [total_blocks, 16]
    float2 *      __restrict__ X_ds, // [total_blocks] = { 16 * am, 1.5 * sum(xn) }
    int total_blocks) {

    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    const int lane = threadIdx.x;
    const float xv = __ldg(&X[static_cast<size_t>(b) * 32 + lane]);
    const float am = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(xv)), 0);
    const float inv_am = (am > 0.0f) ? (1.0f / am) : 0.0f;
    const float xn = xv * inv_am;
    const float xsum = g4_warp_sum(xn);
    const float xn_p2 = __shfl_down_sync(0xffffffffu, xn, 2);
    if ((lane & 2) == 0) {
        const int slot = ((lane >> 2) << 1) | (lane & 1);
        X_h2[static_cast<size_t>(b) * 16 + slot] = __floats2half2_rn(xn, xn_p2);
    }
    if (lane == 0) {
        X_ds[b] = make_float2(am * 16.0f, xsum * 1.5f);
    }
}

// Fused RMSNorm + Q4_0-h2 activation prep (eliminates separate rmsnorm launch & global d_norm round-trip!)
// 1 CTA per token row, 256 threads (8 warps); handles any H % 32 == 0.
__global__ void g4_rmsnorm_quantize_x_h2_kernel(
    const float * __restrict__ X,      // [T, H]
    const float * __restrict__ norm_w, // [H]
    __half2 *     __restrict__ X_h2,   // [T, K_blocks * 16]
    float2 *      __restrict__ X_ds,   // [T, K_blocks]
    int H, float eps) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * xr = X + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    const int H4 = H >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    for (int i = tid; i < H4; i += blockDim.x) {
        const float4 v = __ldg(&x4[i]);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const int K_blocks = H >> 5;
    const int n_warps = blockDim.x >> 5;
    __half2 * yh2_t = X_h2 + static_cast<size_t>(t) * K_blocks * 16;
    float2 *  yds_t = X_ds + static_cast<size_t>(t) * K_blocks;

    for (int b = warp; b < K_blocks; b += n_warps) {
        const int idx = b * 32 + lane;
        const float xv = __ldg(&xr[idx]) * inv_rms * __ldg(&norm_w[idx]);
        const float am = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(xv)), 0);
        const float inv_am = (am > 0.0f) ? (1.0f / am) : 0.0f;
        const float xn = xv * inv_am;
        const float xsum = g4_warp_sum(xn);
        const float xn_p2 = __shfl_down_sync(0xffffffffu, xn, 2);
        if ((lane & 2) == 0) {
            const int slot = ((lane >> 2) << 1) | (lane & 1);
            yh2_t[static_cast<size_t>(b) * 16 + slot] = __floats2half2_rn(xn, xn_p2);
        }
        if (lane == 0) {
            yds_t[b] = make_float2(am * 16.0f, xsum * 1.5f);
        }
    }
}

// sm_60 (P100) Tiled-SMEM LDG.128/LDS.128 Zero-PRMT Zero-HSUB2 SoA Q4_0 GEMV (2 rows/warp!)
__global__ __launch_bounds__(256, 4) void g4_gemv_q4_0_soa_sm60_h2_kernel(
    const int4 *     __restrict__ W_qs, // [N, K_blocks] int4 (16B/block)
    const uint16_t * __restrict__ W_sc, // [N, K_blocks] fp16
    const int4 *     __restrict__ X_h2, // [T, K_blocks * 4] int4 (= 16 half2/block)
    const float2 *   __restrict__ X_ds, // [T, K_blocks] = { 16 * am, 1.5 * sum(xn) }
    float *          __restrict__ Y,    // [T, N]
    int K_blocks, int N, int T) {

    constexpr int KB_TILE = 128;
    // Bank-conflict-free SoA SMEM: s_x[c][tb] with +1 int4 padding -> 0 conflicts on BOTH store & LDS.128 load!
    __shared__ int4  s_x[4][KB_TILE + 1];
    __shared__ float s_dx[KB_TILE];
    __shared__ float s_dy[KB_TILE];

    const int t = blockIdx.y;
    if (t >= T) return;

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    const int row1 = row0 + 1;
    const bool has_r0 = (row0 < N);
    const bool has_r1 = (row1 < N);

    const int4 *     w_q_r0 = W_qs + static_cast<size_t>(has_r0 ? row0 : 0) * K_blocks;
    const uint16_t * w_s_r0 = W_sc + static_cast<size_t>(has_r0 ? row0 : 0) * K_blocks;
    const int4 *     w_q_r1 = W_qs + static_cast<size_t>(has_r1 ? row1 : 0) * K_blocks;
    const uint16_t * w_s_r1 = W_sc + static_cast<size_t>(has_r1 ? row1 : 0) * K_blocks;
    const int4 *     x_h2_t = X_h2 + static_cast<size_t>(t) * K_blocks * 4;
    const float2 *   x_ds_t = X_ds + static_cast<size_t>(t) * K_blocks;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kb0 = 0; kb0 < K_blocks; kb0 += KB_TILE) {
        const int kb_n   = (kb0 + KB_TILE <= K_blocks) ? KB_TILE : (K_blocks - kb0);
        const int tot_i4 = kb_n * 4;
        const int4 * src_x = x_h2_t + kb0 * 4;
        for (int i = tid; i < tot_i4; i += nthr) {
            s_x[i & 3][i >> 2] = __ldg(&src_x[i]);
        }
        for (int i = tid; i < kb_n; i += nthr) {
            const float2 dsv = __ldg(&x_ds_t[kb0 + i]);
            s_dx[i] = dsv.x;
            s_dy[i] = dsv.y;
        }
        __syncthreads();

        if (has_r0) {
            for (int tb = lane; tb < kb_n; tb += 32) {
                const int b = kb0 + tb;
                const float dx = s_dx[tb];
                const float dy = s_dy[tb];

#if __CUDA_ARCH__ >= 600
                const int4 xl0 = s_x[0][tb], xh0 = s_x[2][tb];
                const int4 xl1 = s_x[1][tb], xh1 = s_x[3][tb];
                const auto * p_xl0 = reinterpret_cast<const __half2 *>(&xl0);
                const auto * p_xh0 = reinterpret_cast<const __half2 *>(&xh0);
                const auto * p_xl1 = reinterpret_cast<const __half2 *>(&xl1);
                const auto * p_xh1 = reinterpret_cast<const __half2 *>(&xh1);

                const int4 w4_0 = __ldg(&w_q_r0[b]);
                const uint16_t ws_0 = __ldg(&w_s_r0[b]);
                const int4 w4_1 = has_r1 ? __ldg(&w_q_r1[b]) : make_int4(0, 0, 0, 0);
                const uint16_t ws_1 = has_r1 ? __ldg(&w_s_r1[b]) : 0;
                acc0 += g4_q4_0_dot_h2(w4_0, ws_0, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
                if (has_r1) acc1 += g4_q4_0_dot_h2(w4_1, ws_1, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
#else
                const int4 xv[4] = { s_x[0][tb], s_x[1][tb], s_x[2][tb], s_x[3][tb] };
                const __half2 * sx = reinterpret_cast<const __half2 *>(xv);
                auto dot_blk = [&](const int4 & w4, uint16_t wd_bits) -> float {
                    __half wd_h;
                    *reinterpret_cast<uint16_t *>(&wd_h) = wd_bits;
                    const uint32_t ws[4] = {
                        static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                        static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                    };
                    float bsum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t w = ws[k];
                        const float2 xl0 = __half22float2(sx[k * 2 + 0]);
                        const float2 xl1 = __half22float2(sx[k * 2 + 1]);
                        const float2 xh0 = __half22float2(sx[k * 2 + 8]);
                        const float2 xh1 = __half22float2(sx[k * 2 + 9]);
                        bsum += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                        bsum += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                        bsum += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                        bsum += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                        bsum += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                        bsum += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                        bsum += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                        bsum += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
                    }
                    return (__half2float(wd_h) * dx) * bsum;
                };
                acc0 += dot_blk(__ldg(&w_q_r0[b]), __ldg(&w_s_r0[b]));
                if (has_r1) acc1 += dot_blk(__ldg(&w_q_r1[b]), __ldg(&w_s_r1[b]));
#endif
            }
        }
        if (kb0 + KB_TILE < K_blocks) __syncthreads();
    }

    if (has_r0) {
        acc0 = g4_warp_sum(acc0);
        if (has_r1) acc1 = g4_warp_sum(acc1);
        if (lane == 0) {
            Y[static_cast<size_t>(t) * N + row0] = acc0;
            if (has_r1) Y[static_cast<size_t>(t) * N + row1] = acc1;
        }
    }
}

// Single-launch Multi-Matrix Q4_0 GEMV on sm_60 (Q+K+V in ONE launch, ZERO local-memory stack, ZERO __hsub2!)
__global__ __launch_bounds__(256, 4) void g4_gemv_multi_q4_0_soa_sm60_h2_kernel(
    const int4 *     __restrict__ W0_qs, const uint16_t * __restrict__ W0_sc, float * __restrict__ Y0, int M0,
    const int4 *     __restrict__ W1_qs, const uint16_t * __restrict__ W1_sc, float * __restrict__ Y1, int M1,
    const int4 *     __restrict__ W2_qs, const uint16_t * __restrict__ W2_sc, float * __restrict__ Y2, int M2,
    const int4 *     __restrict__ X_h2,
    const float2 *   __restrict__ X_ds,
    int K_blocks, int T) {

    constexpr int KB_TILE = 128;
    __shared__ int4  s_x[4][KB_TILE + 1];
    __shared__ float s_dx[KB_TILE];
    __shared__ float s_dy[KB_TILE];

    const int t = blockIdx.y;
    if (t >= T) return;

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int lane = threadIdx.x;
    const int g_row0   = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    const int m01      = M0 + M1;
    const int tot_rows = m01 + M2;

    const bool has_r0 = (g_row0 < tot_rows);
    const int4 *     w_q_r0 = W0_qs;
    const uint16_t * w_s_r0 = W0_sc;
    float *          y_r0   = Y0;
    int              m_r0   = M0;
    int              r0     = g_row0;
    if (g_row0 >= m01) {
        w_q_r0 = W2_qs; w_s_r0 = W2_sc; y_r0 = Y2; m_r0 = M2; r0 = g_row0 - m01;
    } else if (g_row0 >= M0) {
        w_q_r0 = W1_qs; w_s_r0 = W1_sc; y_r0 = Y1; m_r0 = M1; r0 = g_row0 - M0;
    }

    const int g_row1  = g_row0 + 1;
    const bool has_r1 = (g_row1 < tot_rows);
    const int4 *     w_q_r1 = W0_qs;
    const uint16_t * w_s_r1 = W0_sc;
    float *          y_r1   = Y0;
    int              m_r1   = M0;
    int              r1     = g_row1;
    if (g_row1 >= m01) {
        w_q_r1 = W2_qs; w_s_r1 = W2_sc; y_r1 = Y2; m_r1 = M2; r1 = g_row1 - m01;
    } else if (g_row1 >= M0) {
        w_q_r1 = W1_qs; w_s_r1 = W1_sc; y_r1 = Y1; m_r1 = M1; r1 = g_row1 - M0;
    }

    if (has_r0) { w_q_r0 += static_cast<size_t>(r0) * K_blocks; w_s_r0 += static_cast<size_t>(r0) * K_blocks; }
    if (has_r1) { w_q_r1 += static_cast<size_t>(r1) * K_blocks; w_s_r1 += static_cast<size_t>(r1) * K_blocks; }

    const int4 *   x_h2_t = X_h2 + static_cast<size_t>(t) * K_blocks * 4;
    const float2 * x_ds_t = X_ds + static_cast<size_t>(t) * K_blocks;

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kb0 = 0; kb0 < K_blocks; kb0 += KB_TILE) {
        const int kb_n   = (kb0 + KB_TILE <= K_blocks) ? KB_TILE : (K_blocks - kb0);
        const int tot_i4 = kb_n * 4;
        const int4 * src_x = x_h2_t + kb0 * 4;
        for (int i = tid; i < tot_i4; i += nthr) {
            s_x[i & 3][i >> 2] = __ldg(&src_x[i]);
        }
        for (int i = tid; i < kb_n; i += nthr) {
            const float2 dsv = __ldg(&x_ds_t[kb0 + i]);
            s_dx[i] = dsv.x;
            s_dy[i] = dsv.y;
        }
        __syncthreads();

        if (has_r0) {
            for (int tb = lane; tb < kb_n; tb += 32) {
                const int b = kb0 + tb;
                const float dx = s_dx[tb];
                const float dy = s_dy[tb];

#if __CUDA_ARCH__ >= 600
                const int4 xl0 = s_x[0][tb], xh0 = s_x[2][tb];
                const int4 xl1 = s_x[1][tb], xh1 = s_x[3][tb];
                const auto * p_xl0 = reinterpret_cast<const __half2 *>(&xl0);
                const auto * p_xh0 = reinterpret_cast<const __half2 *>(&xh0);
                const auto * p_xl1 = reinterpret_cast<const __half2 *>(&xl1);
                const auto * p_xh1 = reinterpret_cast<const __half2 *>(&xh1);

                const int4 w4_0 = __ldg(&w_q_r0[b]);
                const uint16_t ws_0 = __ldg(&w_s_r0[b]);
                const int4 w4_1 = has_r1 ? __ldg(&w_q_r1[b]) : make_int4(0, 0, 0, 0);
                const uint16_t ws_1 = has_r1 ? __ldg(&w_s_r1[b]) : 0;
                acc0 += g4_q4_0_dot_h2(w4_0, ws_0, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
                if (has_r1) acc1 += g4_q4_0_dot_h2(w4_1, ws_1, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
#else
                const int4 xv[4] = { s_x[0][tb], s_x[1][tb], s_x[2][tb], s_x[3][tb] };
                const __half2 * sx = reinterpret_cast<const __half2 *>(xv);
                auto dot_blk = [&](const int4 & w4, uint16_t wd_bits) -> float {
                    __half wd_h;
                    *reinterpret_cast<uint16_t *>(&wd_h) = wd_bits;
                    const uint32_t ws[4] = {
                        static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                        static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                    };
                    float bsum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t w = ws[k];
                        const float2 xl0 = __half22float2(sx[k * 2 + 0]);
                        const float2 xl1 = __half22float2(sx[k * 2 + 1]);
                        const float2 xh0 = __half22float2(sx[k * 2 + 8]);
                        const float2 xh1 = __half22float2(sx[k * 2 + 9]);
                        bsum += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                        bsum += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                        bsum += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                        bsum += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                        bsum += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                        bsum += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                        bsum += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                        bsum += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
                    }
                    return (__half2float(wd_h) * dx) * bsum;
                };
                acc0 += dot_blk(__ldg(&w_q_r0[b]), __ldg(&w_s_r0[b]));
                if (has_r1) acc1 += dot_blk(__ldg(&w_q_r1[b]), __ldg(&w_s_r1[b]));
#endif
            }
        }
        if (kb0 + KB_TILE < K_blocks) __syncthreads();
    }

    if (has_r0) {
        acc0 = g4_warp_sum(acc0);
        if (has_r1) acc1 = g4_warp_sum(acc1);
        if (lane == 0) {
            y_r0[static_cast<size_t>(t) * m_r0 + r0] = acc0;
            if (has_r1) y_r1[static_cast<size_t>(t) * m_r1 + r1] = acc1;
        }
    }
}

// FUSED sm_60 Q4_0 Gate + Up + GeGLU + Direct Q4_0 Input-Prep (16 warps = 32 outputs = 1 down block!)
// Zero-__hsub2 + launch_bounds(512, 2) -> <= 64 regs -> 2 CTAs/SM = 32 warps/SM on P100!
__global__ __launch_bounds__(512, 2) void g4_ffn_gate_up_geglu_prep_q4_0_sm60_kernel(
    const int4 *     __restrict__ G_qs,
    const uint16_t * __restrict__ G_sc,
    const int4 *     __restrict__ U_qs,
    const uint16_t * __restrict__ U_sc,
    const int4 *     __restrict__ X_h2,
    const float2 *   __restrict__ X_ds,
    __half2 *        __restrict__ out_h2,
    float2 *         __restrict__ out_ds,
    int K_blocks, int ff, int T) {

    constexpr int KB_TILE = 128;
    __shared__ int4  s_x[4][KB_TILE + 1];
    __shared__ float s_dx[KB_TILE];
    __shared__ float s_dy[KB_TILE];
    __shared__ float s_act[32];

    const int t = blockIdx.y;
    if (t >= T) return;

    const int warp   = threadIdx.y; // 0..15
    const int lane   = threadIdx.x; // 0..31
    const int tid    = warp * 32 + lane;
    const int blk_ff = blockIdx.x;
    const int row0   = blk_ff * 32 + warp * 2;
    const int row1   = row0 + 1;

    const int4 *   x_h2_t = X_h2 + static_cast<size_t>(t) * K_blocks * 4;
    const float2 * x_ds_t = X_ds + static_cast<size_t>(t) * K_blocks;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

    for (int kb0 = 0; kb0 < K_blocks; kb0 += KB_TILE) {
        const int kb_n   = (kb0 + KB_TILE <= K_blocks) ? KB_TILE : (K_blocks - kb0);
        const int tot_i4 = kb_n * 4;
        const int4 * src_x = x_h2_t + kb0 * 4;
        if (tid < tot_i4) {
            s_x[tid & 3][tid >> 2] = __ldg(&src_x[tid]);
        }
        if (tid < kb_n) {
            const float2 dsv = __ldg(&x_ds_t[kb0 + tid]);
            s_dx[tid] = dsv.x;
            s_dy[tid] = dsv.y;
        }
        __syncthreads();

        for (int tb = lane; tb < kb_n; tb += 32) {
            const int b = kb0 + tb;
            const float dx = s_dx[tb];
            const float dy = s_dy[tb];

#if __CUDA_ARCH__ >= 600
            const int4 xl0 = s_x[0][tb], xh0 = s_x[2][tb];
            const int4 xl1 = s_x[1][tb], xh1 = s_x[3][tb];
            const auto * p_xl0 = reinterpret_cast<const __half2 *>(&xl0);
            const auto * p_xh0 = reinterpret_cast<const __half2 *>(&xh0);
            const auto * p_xl1 = reinterpret_cast<const __half2 *>(&xl1);
            const auto * p_xh1 = reinterpret_cast<const __half2 *>(&xh1);

            const size_t idx0 = static_cast<size_t>(row0) * K_blocks + b;
            const size_t idx1 = static_cast<size_t>(row1) * K_blocks + b;
            const int4 wg0 = __ldg(&G_qs[idx0]), wu0 = __ldg(&U_qs[idx0]);
            const uint16_t sg0 = __ldg(&G_sc[idx0]), su0 = __ldg(&U_sc[idx0]);
            const int4 wg1 = __ldg(&G_qs[idx1]), wu1 = __ldg(&U_qs[idx1]);
            const uint16_t sg1 = __ldg(&G_sc[idx1]), su1 = __ldg(&U_sc[idx1]);
            g0 += g4_q4_0_dot_h2(wg0, sg0, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            u0 += g4_q4_0_dot_h2(wu0, su0, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            g1 += g4_q4_0_dot_h2(wg1, sg1, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            u1 += g4_q4_0_dot_h2(wu1, su1, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
#else
            const int4 xv[4] = { s_x[0][tb], s_x[1][tb], s_x[2][tb], s_x[3][tb] };
            const __half2 * sx = reinterpret_cast<const __half2 *>(xv);
            auto dot_blk = [&](const int4 & w4, uint16_t wd_bits) -> float {
                __half wd_h;
                *reinterpret_cast<uint16_t *>(&wd_h) = wd_bits;
                const uint32_t ws[4] = {
                    static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                    static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                };
                float bsum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t w = ws[k];
                    const float2 xl0 = __half22float2(sx[k * 2 + 0]);
                    const float2 xl1 = __half22float2(sx[k * 2 + 1]);
                    const float2 xh0 = __half22float2(sx[k * 2 + 8]);
                    const float2 xh1 = __half22float2(sx[k * 2 + 9]);
                    bsum += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                    bsum += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                    bsum += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                    bsum += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                    bsum += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                    bsum += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                    bsum += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                    bsum += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
                }
                return (__half2float(wd_h) * dx) * bsum;
            };
            const size_t idx0 = static_cast<size_t>(row0) * K_blocks + b;
            const size_t idx1 = static_cast<size_t>(row1) * K_blocks + b;
            g0 += dot_blk(__ldg(&G_qs[idx0]), __ldg(&G_sc[idx0]));
            g1 += dot_blk(__ldg(&G_qs[idx1]), __ldg(&G_sc[idx1]));
            u0 += dot_blk(__ldg(&U_qs[idx0]), __ldg(&U_sc[idx0]));
            u1 += dot_blk(__ldg(&U_qs[idx1]), __ldg(&U_sc[idx1]));
#endif
        }
        if (kb0 + KB_TILE < K_blocks) __syncthreads();
    }

    g0 = g4_warp_sum(g0); g1 = g4_warp_sum(g1);
    u0 = g4_warp_sum(u0); u1 = g4_warp_sum(u1);
    if (lane == 0) {
        s_act[warp * 2 + 0] = g4_gelu_tanh(g0) * u0;
        s_act[warp * 2 + 1] = g4_gelu_tanh(g1) * u1;
    }
    __syncthreads();

    if (warp == 0) {
        const int ff_blks = ff >> 5;
        const int b_out   = t * ff_blks + blk_ff;
        const float xv    = s_act[lane];
        const float am    = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(xv)), 0);
        const float inv   = (am > 0.0f) ? (1.0f / am) : 0.0f;
        const float xn    = xv * inv;
        const float xsum  = g4_warp_sum(xn);
        const float xn_p2 = __shfl_down_sync(0xffffffffu, xn, 2);
        if ((lane & 2) == 0) {
            const int slot = ((lane >> 2) << 1) | (lane & 1);
            out_h2[static_cast<size_t>(b_out) * 16 + slot] = __floats2half2_rn(xn, xn_p2);
        }
        if (lane == 0) {
            out_ds[b_out] = make_float2(am * 16.0f, xsum * 1.5f);
        }
    }
}

__global__ void g4_geglu_f16_inplace_kernel(
    __half *       __restrict__ gate,
    const __half * __restrict__ up,
    int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i  = i2 * 2;
    if (i + 1 < n) {
        const float2 g = __half22float2(reinterpret_cast<const __half2 *>(gate)[i2]);
        const float2 u = __half22float2(reinterpret_cast<const __half2 *>(up)[i2]);
        reinterpret_cast<__half2 *>(gate)[i2] = __floats2half2_rn(g4_gelu_tanh(g.x) * u.x, g4_gelu_tanh(g.y) * u.y);
    } else if (i < n) {
        gate[i] = __float2half_rn(g4_gelu_tanh(__half2float(gate[i])) * __half2float(up[i]));
    }
}

// sm_61+ (GTX 1060 / Volta / Ampere) hardware dp4a_s32 SoA Q4_0 x Q8_1 GEMV (100% coalesced LDG.128!)
__global__ void g4_gemv_q4_0_soa_dp4a_kernel(
    const int4 *          __restrict__ W_qs, // [N, K_blocks] int4
    const uint16_t *      __restrict__ W_sc, // [N, K_blocks] fp16
    const BlockQ8_1_Act * __restrict__ X,    // [T, K_blocks]
    float *               __restrict__ Y,    // [T, N]
    int K_blocks, int N, int T) {

    extern __shared__ BlockQ8_1_Act s_x[];
    const int t    = blockIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int n_i4 = (K_blocks * static_cast<int>(sizeof(BlockQ8_1_Act))) / 16;
    const int4 * src = reinterpret_cast<const int4 *>(X + static_cast<size_t>(t) * K_blocks);
    int4 *       dst = reinterpret_cast<int4 *>(s_x);
    for (int i = tid; i < n_i4; i += nthr) dst[i] = src[i];
    __syncthreads();

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N || t >= T) return;

    const int lane = threadIdx.x;
    const int4 *     w_q_row = W_qs + static_cast<size_t>(row) * K_blocks;
    const uint16_t * w_s_row = W_sc + static_cast<size_t>(row) * K_blocks;

    float acc = 0.0f;
    for (int b = lane; b < K_blocks; b += 32) {
        const int4 w4 = __ldg(&w_q_row[b]);
        const int4 xlo = reinterpret_cast<const int4 *>(s_x[b].qs)[0];
        const int4 xhi = reinterpret_cast<const int4 *>(s_x[b].qs)[1];

        int sumi = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.x) & 0x0F0F0F0Fu), xlo.x, 0);
        sumi     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.y) & 0x0F0F0F0Fu), xlo.y, sumi);
        sumi     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.z) & 0x0F0F0F0Fu), xlo.z, sumi);
        sumi     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.w) & 0x0F0F0F0Fu), xlo.w, sumi);
        sumi     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.x) >> 4) & 0x0F0F0F0Fu), xhi.x, sumi);
        sumi     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.y) >> 4) & 0x0F0F0F0Fu), xhi.y, sumi);
        sumi     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.z) >> 4) & 0x0F0F0F0Fu), xhi.z, sumi);
        sumi     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.w) >> 4) & 0x0F0F0F0Fu), xhi.w, sumi);
        sumi    -= 8 * (s_x[b].s0 + s_x[b].s1);

        __half wd_h;
        *reinterpret_cast<uint16_t *>(&wd_h) = __ldg(&w_s_row[b]);
        acc += (__half2float(wd_h) * s_x[b].d) * static_cast<float>(sumi);
    }

    acc = g4_warp_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(t) * N + row] = acc;
}

// Generic FP32 SoA Q4_0 GEMV fallback (Maxwell sm_50/52 or very large K > smem limit)
__global__ void g4_gemv_q4_0_soa_f32_kernel(
    const int4 *     __restrict__ W_qs,
    const uint16_t * __restrict__ W_sc,
    const float *    __restrict__ X,
    float *          __restrict__ Y,
    int K_blocks, int N, int T) {

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int t   = blockIdx.y;
    if (row >= N || t >= T) return;

    const int lane = threadIdx.x;
    const int4 *     w_q_row = W_qs + static_cast<size_t>(row) * K_blocks;
    const uint16_t * w_s_row = W_sc + static_cast<size_t>(row) * K_blocks;
    const float *    x_row   = X + static_cast<size_t>(t) * (K_blocks * 32);

    float acc = 0.0f;
    for (int b = lane; b < K_blocks; b += 32) {
        const int4 w4 = __ldg(&w_q_row[b]);
        __half wd_h;
        *reinterpret_cast<uint16_t *>(&wd_h) = __ldg(&w_s_row[b]);
        const uint32_t ws[4] = {
            static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
            static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
        };
        const float4 * x4 = reinterpret_cast<const float4 *>(x_row + b * 32);
        float bsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ws[k];
            const float4 xl = __ldg(&x4[k]);
            const float4 xh = __ldg(&x4[k + 4]);
            bsum += static_cast<float>(static_cast<int>(w & 0xFu) - 8) * xl.x;
            bsum += static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8) * xl.y;
            bsum += static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * xl.z;
            bsum += static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * xl.w;
            bsum += static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8) * xh.x;
            bsum += static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * xh.y;
            bsum += static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * xh.z;
            bsum += static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * xh.w;
        }
        acc += __half2float(wd_h) * bsum;
    }

    acc = g4_warp_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(t) * N + row] = acc;
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_gemma4_embedding_q4_0(
    const DeviceTensor & tok_embd, const int32_t * d_tokens, float * d_out,
    int n_embd, int n_tokens, cudaStream_t stream) {

    if (tok_embd.dtype != DType::Q4_0 || !tok_embd.is_soa) {
        throw std::runtime_error("launch_gemma4_embedding_q4_0: expected SoA Q4_0 tensor");
    }
    g4_embedding_q4_0_soa_kernel<<<n_tokens, 256, 0, stream>>>(
        static_cast<const uint8_t *>(tok_embd.ptr),
        static_cast<const uint16_t *>(tok_embd.scales_ptr),
        d_tokens, d_out, n_embd);
}

bool try_launch_gemma4_linear_q4_0(
    cublasHandle_t cublas, const DeviceTensor & W,
    const float * d_x, float * d_y, int T,
    void * d_scratch, size_t scratch_bytes, cudaStream_t stream) {

    if (W.dtype != DType::Q4_0 || !W.is_soa) return false;
    const int K = static_cast<int>(W.ne[0]);
    const int M = static_cast<int>(W.ne[1]);
    const int K_blocks = K >> 5;
    const int sm = device_sm_version(W.device);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };

    // Prefill GEMM (T >= 16)
    if (T >= 16 && cublas != nullptr) {
        cublasSetStream(cublas, stream);
        if (sm == 60 || sm >= 70) {
            const size_t xf16_b = align256(static_cast<size_t>(T) * K * sizeof(__half));
            const size_t yf16_b = (sm == 60) ? align256(static_cast<size_t>(T) * M * sizeof(__half)) : 0;
            if (xf16_b + yf16_b + static_cast<size_t>(K) * sizeof(__half) <= scratch_bytes) {
                auto * base  = static_cast<uint8_t *>(d_scratch);
                auto * d_x16 = reinterpret_cast<__half *>(base);
                auto * d_y16 = reinterpret_cast<__half *>(base + xf16_b);
                auto * d_w16 = reinterpret_cast<__half *>(base + xf16_b + yf16_b);
                const size_t rem = scratch_bytes - xf16_b - yf16_b;
                int chunk_m = std::max(1, std::min(M, static_cast<int>(rem / (static_cast<size_t>(K) * sizeof(__half)))));
                if (chunk_m < M && chunk_m >= 128) chunk_m &= ~127; // Keep cublasHgemm M and d_y16+m0 128-aligned!

                launch_cast_f32_to_f16(d_x, d_x16, static_cast<int64_t>(T) * K, stream);
                const __half h_one = __float2half_rn(1.0f), h_zero = __float2half_rn(0.0f);
                const float  f_one = 1.0f, f_zero = 0.0f;
                const auto * qs4 = static_cast<const int4 *>(W.ptr);
                const auto * sc  = static_cast<const uint16_t *>(W.scales_ptr);

                for (int m0 = 0; m0 < M; m0 += chunk_m) {
                    const int cm = std::min(chunk_m, M - m0);
                    const int64_t b0   = static_cast<int64_t>(m0) * K_blocks;
                    const int64_t nblk = static_cast<int64_t>(cm) * K_blocks;
                    const int64_t grid = (nblk * 4 + 255) / 256;
                    g4_dequant_q4_0_soa_f16_coalesced_kernel<<<static_cast<unsigned int>(grid), 256, 0, stream>>>(
                        reinterpret_cast<const uint2 *>(qs4 + b0), sc + b0,
                        reinterpret_cast<int4 *>(d_w16), nblk);
                    if (sm == 60) {
                        cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    cm, T, K, &h_one, d_w16, K, d_x16, K, &h_zero, d_y16 + m0, M);
                    } else {
                        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     cm, T, K, &f_one,
                                     d_w16, CUDA_R_16F, K, d_x16, CUDA_R_16F, K,
                                     &f_zero, d_y + m0, CUDA_R_32F, M,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                }
                if (sm == 60) {
                    const int64_t ny = static_cast<int64_t>(T) * M;
                    g4_f16_to_f32_vec_kernel<<<static_cast<int>(((ny + 1) / 2 + 255) / 256), 256, 0, stream>>>(d_y16, d_y, ny);
                }
                return true;
            }
        } else if (static_cast<size_t>(K) * sizeof(float) <= scratch_bytes) {
            auto * d_wf32 = static_cast<float *>(d_scratch);
            int chunk_m = std::max(1, std::min(M, static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(float)))));
            if (chunk_m < M && chunk_m >= 128) chunk_m &= ~127;
            const float f_one = 1.0f, f_zero = 0.0f;
            const auto * qs4 = static_cast<const int4 *>(W.ptr);
            const auto * sc  = static_cast<const uint16_t *>(W.scales_ptr);

            for (int m0 = 0; m0 < M; m0 += chunk_m) {
                const int cm = std::min(chunk_m, M - m0);
                const int64_t b0   = static_cast<int64_t>(m0) * K_blocks;
                const int64_t nblk = static_cast<int64_t>(cm) * K_blocks;
                const int64_t grid = (nblk + 255) / 256;
                g4_dequant_q4_0_soa_kernel<float><<<static_cast<unsigned int>(grid), 256, 0, stream>>>(
                    qs4 + b0, sc + b0, d_wf32, nblk);
                cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            cm, T, K, &f_one, d_wf32, K, d_x, K, &f_zero, d_y + m0, M);
            }
            return true;
        }
    }

    // Decode GEMV (T < 16)
    if (sm == 60 && d_scratch != nullptr) {
        const size_t xh2_b = align256(static_cast<size_t>(T) * K_blocks * 16 * sizeof(__half2));
        const size_t xds_b = align256(static_cast<size_t>(T) * K_blocks * sizeof(float2));
        if (xh2_b + xds_b <= scratch_bytes) {
            auto * d_xh2 = reinterpret_cast<__half2 *>(d_scratch);
            auto * d_xds = reinterpret_cast<float2 *>(static_cast<uint8_t *>(d_scratch) + xh2_b);
            const int tot_b = T * K_blocks;
            g4_quantize_x_h2_kernel<<<(tot_b + 7) / 8, dim3(32, 8), 0, stream>>>(d_x, d_xh2, d_xds, tot_b);
            const int wpb = (M <= 1024) ? 4 : 8;
            const int rows_per_blk = wpb * 2;
            g4_gemv_q4_0_soa_sm60_h2_kernel<<<dim3((M + rows_per_blk - 1) / rows_per_blk, T), dim3(32, wpb), 0, stream>>>(
                static_cast<const int4 *>(W.ptr), static_cast<const uint16_t *>(W.scales_ptr),
                reinterpret_cast<const int4 *>(d_xh2), d_xds, d_y, K_blocks, M, T);
            return true;
        }
    } else if (sm >= 61 && d_scratch != nullptr) {
        const int wpb = (M <= 640 || K_blocks > 256) ? 4 : 8;
        const size_t q8_b = static_cast<size_t>(T) * K_blocks * sizeof(BlockQ8_1_Act);
        const size_t smem = static_cast<size_t>(K_blocks) * sizeof(BlockQ8_1_Act);
        if (q8_b <= scratch_bytes && smem <= 48 * 1024) {
            launch_quantize_q8_1(d_x, d_scratch, K, T, stream);
            g4_gemv_q4_0_soa_dp4a_kernel<<<dim3((M + wpb - 1) / wpb, T), dim3(32, wpb), smem, stream>>>(
                static_cast<const int4 *>(W.ptr), static_cast<const uint16_t *>(W.scales_ptr),
                static_cast<const BlockQ8_1_Act *>(d_scratch), d_y, K_blocks, M, T);
            return true;
        }
    }

    const int wpb = (M <= 640) ? 4 : 8;
    g4_gemv_q4_0_soa_f32_kernel<<<dim3((M + wpb - 1) / wpb, T), dim3(32, wpb), 0, stream>>>(
        static_cast<const int4 *>(W.ptr), static_cast<const uint16_t *>(W.scales_ptr),
        d_x, d_y, K_blocks, M, T);
    return true;
}

bool try_launch_gemma4_linear_multi_q4_0(
    const DeviceTensor * const * Ws, float * const * Ys, int n_mat,
    const float * d_x, int T,
    void * d_scratch, size_t scratch_bytes, cudaStream_t stream,
    const float * d_pre_norm_w, float rms_eps) {

    if (n_mat <= 0 || n_mat > 3 || T >= 16) return false;
    const int K = static_cast<int>(Ws[0]->ne[0]);
    const int K_blocks = K >> 5;
    const int sm = device_sm_version(Ws[0]->device);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    for (int i = 0; i < n_mat; ++i) {
        if (!Ws[i] || Ws[i]->dtype != DType::Q4_0 || !Ws[i]->is_soa || static_cast<int>(Ws[i]->ne[0]) != K) {
            return false;
        }
    }

    if (sm == 60 && d_scratch != nullptr) {
        const size_t xh2_b = align256(static_cast<size_t>(T) * K_blocks * 16 * sizeof(__half2));
        const size_t xds_b = align256(static_cast<size_t>(T) * K_blocks * sizeof(float2));
        if (xh2_b + xds_b <= scratch_bytes) {
            auto * d_xh2 = reinterpret_cast<__half2 *>(d_scratch);
            auto * d_xds = reinterpret_cast<float2 *>(static_cast<uint8_t *>(d_scratch) + xh2_b);
            if (d_pre_norm_w != nullptr && (K & 31) == 0) {
                g4_rmsnorm_quantize_x_h2_kernel<<<T, 256, 0, stream>>>(d_x, d_pre_norm_w, d_xh2, d_xds, K, rms_eps);
            } else {
                const int tot_b = T * K_blocks;
                g4_quantize_x_h2_kernel<<<(tot_b + 7) / 8, dim3(32, 8), 0, stream>>>(d_x, d_xh2, d_xds, tot_b);
            }
            const auto * w0_q = static_cast<const int4 *>(Ws[0]->ptr);
            const auto * w0_s = static_cast<const uint16_t *>(Ws[0]->scales_ptr);
            float *      y0   = Ys[0];
            const int    m0   = static_cast<int>(Ws[0]->ne[1]);
            const auto * w1_q = (n_mat > 1) ? static_cast<const int4 *>(Ws[1]->ptr) : w0_q;
            const auto * w1_s = (n_mat > 1) ? static_cast<const uint16_t *>(Ws[1]->scales_ptr) : w0_s;
            float *      y1   = (n_mat > 1) ? Ys[1] : y0;
            const int    m1   = (n_mat > 1) ? static_cast<int>(Ws[1]->ne[1]) : 0;
            const auto * w2_q = (n_mat > 2) ? static_cast<const int4 *>(Ws[2]->ptr) : w0_q;
            const auto * w2_s = (n_mat > 2) ? static_cast<const uint16_t *>(Ws[2]->scales_ptr) : w0_s;
            float *      y2   = (n_mat > 2) ? Ys[2] : y0;
            const int    m2   = (n_mat > 2) ? static_cast<int>(Ws[2]->ne[1]) : 0;
            const int tot_rows = m0 + m1 + m2;
            constexpr int wpb = 8;
            constexpr int rows_per_blk = wpb * 2;
            g4_gemv_multi_q4_0_soa_sm60_h2_kernel<<<dim3((tot_rows + rows_per_blk - 1) / rows_per_blk, T), dim3(32, wpb), 0, stream>>>(
                w0_q, w0_s, y0, m0, w1_q, w1_s, y1, m1, w2_q, w2_s, y2, m2,
                reinterpret_cast<const int4 *>(d_xh2), d_xds, K_blocks, T);
            return true;
        }
    } else if (sm >= 61 && d_scratch != nullptr) {
        if (d_pre_norm_w != nullptr) return false;
        const size_t q8_b = static_cast<size_t>(T) * K_blocks * sizeof(BlockQ8_1_Act);
        const size_t smem = static_cast<size_t>(K_blocks) * sizeof(BlockQ8_1_Act);
        if (q8_b <= scratch_bytes && smem <= 48 * 1024) {
            launch_quantize_q8_1(d_x, d_scratch, K, T, stream);
            for (int i = 0; i < n_mat; ++i) {
                const int M = static_cast<int>(Ws[i]->ne[1]);
                const int wpb = (M <= 640 || K_blocks > 256) ? 4 : 8;
                g4_gemv_q4_0_soa_dp4a_kernel<<<dim3((M + wpb - 1) / wpb, T), dim3(32, wpb), smem, stream>>>(
                    static_cast<const int4 *>(Ws[i]->ptr), static_cast<const uint16_t *>(Ws[i]->scales_ptr),
                    static_cast<const BlockQ8_1_Act *>(d_scratch), Ys[i], K_blocks, M, T);
            }
            return true;
        }
    }

    if (d_pre_norm_w != nullptr) return false;
    for (int i = 0; i < n_mat; ++i) {
        try_launch_gemma4_linear_q4_0(nullptr, *Ws[i], d_x, Ys[i], T, d_scratch, scratch_bytes, stream);
    }
    return true;
}

bool try_launch_gemma4_ffn_q4_0_sm60(
    cublasHandle_t cublas,
    const DeviceTensor & W_gate, const DeviceTensor & W_up, const DeviceTensor & W_down,
    const float * d_x, float * d_out, int T,
    void * d_scratch, size_t scratch_bytes, cudaStream_t stream,
    const float * d_pre_norm_w, float rms_eps) {

    if (d_scratch == nullptr || device_sm_version(W_gate.device) != 60) return false;
    if (W_gate.dtype != DType::Q4_0 || !W_gate.is_soa ||
        W_up.dtype   != DType::Q4_0 || !W_up.is_soa   ||
        W_down.dtype != DType::Q4_0 || !W_down.is_soa) {
        return false;
    }
    const int K  = static_cast<int>(W_gate.ne[0]);
    const int ff = static_cast<int>(W_gate.ne[1]);
    if ((K & 31) != 0 || (ff & 31) != 0) return false;
    const int K_blocks = K >> 5;
    const int ff_blks  = ff >> 5;
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    auto * base = static_cast<uint8_t *>(d_scratch);

    if (T < 16) {
        const size_t xh2_b = align256(static_cast<size_t>(T) * K_blocks * 16 * sizeof(__half2));
        const size_t xds_b = align256(static_cast<size_t>(T) * K_blocks * sizeof(float2));
        const size_t ah2_b = align256(static_cast<size_t>(T) * ff_blks  * 16 * sizeof(__half2));
        const size_t ads_b = align256(static_cast<size_t>(T) * ff_blks  * sizeof(float2));
        if (xh2_b + xds_b + ah2_b + ads_b > scratch_bytes) return false;

        size_t off = 0;
        auto * d_xh2 = reinterpret_cast<__half2 *>(base + off); off += xh2_b;
        auto * d_xds = reinterpret_cast<float2 *> (base + off); off += xds_b;
        auto * d_ah2 = reinterpret_cast<__half2 *>(base + off); off += ah2_b;
        auto * d_ads = reinterpret_cast<float2 *> (base + off);

        if (d_pre_norm_w != nullptr) {
            g4_rmsnorm_quantize_x_h2_kernel<<<T, 256, 0, stream>>>(d_x, d_pre_norm_w, d_xh2, d_xds, K, rms_eps);
        } else {
            const int tot_xb = T * K_blocks;
            g4_quantize_x_h2_kernel<<<(tot_xb + 7) / 8, dim3(32, 8), 0, stream>>>(d_x, d_xh2, d_xds, tot_xb);
        }
        g4_ffn_gate_up_geglu_prep_q4_0_sm60_kernel<<<dim3(ff_blks, T), dim3(32, 16), 0, stream>>>(
            static_cast<const int4 *>(W_gate.ptr), static_cast<const uint16_t *>(W_gate.scales_ptr),
            static_cast<const int4 *>(W_up.ptr),   static_cast<const uint16_t *>(W_up.scales_ptr),
            reinterpret_cast<const int4 *>(d_xh2), d_xds, d_ah2, d_ads, K_blocks, ff, T);
        constexpr int wpb = 8;
        constexpr int rpb = wpb * 2;
        g4_gemv_q4_0_soa_sm60_h2_kernel<<<dim3((K + rpb - 1) / rpb, T), dim3(32, wpb), 0, stream>>>(
            static_cast<const int4 *>(W_down.ptr), static_cast<const uint16_t *>(W_down.scales_ptr),
            reinterpret_cast<const int4 *>(d_ah2), d_ads, d_out, ff_blks, K, T);
        return true;
    }

    if (d_pre_norm_w != nullptr) return false;

    // Pure-FP16 cublasHgemm FFN Prefill (T >= 16) on sm_60: eliminates intermediate F16<->F32 & F32 GeGLU!
    if (cublas == nullptr) return false;
    const size_t x_b = align256(static_cast<size_t>(T) * K  * sizeof(__half));
    const size_t g_b = align256(static_cast<size_t>(T) * ff * sizeof(__half));
    const size_t u_b = g_b;
    const size_t min_w = static_cast<size_t>(std::max(K, ff)) * 256 * sizeof(__half);
    if (x_b + g_b + u_b + min_w > scratch_bytes) return false;

    auto * d_x16 = reinterpret_cast<__half *>(base);
    auto * d_g16 = reinterpret_cast<__half *>(base + x_b);
    auto * d_u16 = reinterpret_cast<__half *>(base + x_b + g_b);
    auto * d_w16 = reinterpret_cast<__half *>(base + x_b + g_b + u_b);
    const size_t w_cap = scratch_bytes - (x_b + g_b + u_b);

    launch_cast_f32_to_f16(d_x, d_x16, static_cast<int64_t>(T) * K, stream);
    cublasSetStream(cublas, stream);
    const __half h_one = __float2half_rn(1.0f), h_zero = __float2half_rn(0.0f);

    auto run_q4_hgemm = [&](const DeviceTensor & W, const __half * X16, __half * Y16, __half * W16, size_t cap) {
        const int Kin = static_cast<int>(W.ne[0]);
        const int M   = static_cast<int>(W.ne[1]);
        const int kb  = Kin >> 5;
        int chunk_m = std::max(1, std::min(M, static_cast<int>(cap / (static_cast<size_t>(Kin) * sizeof(__half)))));
        if (chunk_m < M && chunk_m >= 128) chunk_m &= ~127;
        const auto * qs4 = static_cast<const int4 *>(W.ptr);
        const auto * sc  = static_cast<const uint16_t *>(W.scales_ptr);
        for (int m0 = 0; m0 < M; m0 += chunk_m) {
            const int cm = std::min(chunk_m, M - m0);
            const int64_t b0   = static_cast<int64_t>(m0) * kb;
            const int64_t nblk = static_cast<int64_t>(cm) * kb;
            g4_dequant_q4_0_soa_f16_coalesced_kernel<<<static_cast<unsigned int>((nblk * 4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2 *>(qs4 + b0), sc + b0,
                reinterpret_cast<int4 *>(W16), nblk);
            cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        cm, T, Kin, &h_one, W16, Kin, X16, Kin, &h_zero, Y16 + m0, M);
        }
    };

    run_q4_hgemm(W_gate, d_x16, d_g16, d_w16, w_cap);
    run_q4_hgemm(W_up,   d_x16, d_u16, d_w16, w_cap);
    const int64_t nf = static_cast<int64_t>(T) * ff;
    g4_geglu_f16_inplace_kernel<<<static_cast<int>(((nf + 1) / 2 + 255) / 256), 256, 0, stream>>>(d_g16, d_u16, nf);
    // Reuse d_x16 as output FP16 buffer [T, K] and d_u16..end as W_down FP16 buffer!
    run_q4_hgemm(W_down, d_g16, d_x16, d_u16, scratch_bytes - (x_b + g_b));
    const int64_t ny = static_cast<int64_t>(T) * K;
    g4_f16_to_f32_vec_kernel<<<static_cast<int>(((ny + 1) / 2 + 255) / 256), 256, 0, stream>>>(d_x16, d_out, ny);
    return true;
}

bool try_launch_gemma4_linear_sm60_f16(
    cublasHandle_t cublas, const DeviceTensor & W,
    const float * d_x, float * d_y, int T,
    void * d_scratch, size_t scratch_bytes, cudaStream_t stream) {

    if (cublas == nullptr || T < 16 || device_sm_version(W.device) != 60) return false;
    const bool is_q6k = (W.dtype == DType::Q6_K && W.is_soa);
    const bool is_f16 = (W.dtype == DType::F16);
    if (!is_q6k && !is_f16) return false;

    const int K = static_cast<int>(W.ne[0]);
    const int M = static_cast<int>(W.ne[1]);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    const size_t xf16_b = align256(static_cast<size_t>(T) * K * sizeof(__half));
    const size_t yf16_b = align256(static_cast<size_t>(T) * M * sizeof(__half));
    const size_t need_w = is_q6k ? static_cast<size_t>(K) * sizeof(__half) : 0;
    if (xf16_b + yf16_b + need_w > scratch_bytes) return false;

    auto * base  = static_cast<uint8_t *>(d_scratch);
    auto * d_x16 = reinterpret_cast<__half *>(base);
    auto * d_y16 = reinterpret_cast<__half *>(base + xf16_b);

    launch_cast_f32_to_f16(d_x, d_x16, static_cast<int64_t>(T) * K, stream);
    cublasSetStream(cublas, stream);
    const __half h_one = __float2half_rn(1.0f), h_zero = __float2half_rn(0.0f);

    if (is_f16) {
        cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    M, T, K,
                    &h_one,  static_cast<const __half *>(W.ptr), K,
                    d_x16, K,
                    &h_zero, d_y16, M);
    } else {
        auto * d_w16 = reinterpret_cast<__half *>(base + xf16_b + yf16_b);
        const size_t rem = scratch_bytes - xf16_b - yf16_b;
        const int chunk_m = std::max(1, std::min(M, static_cast<int>(rem / (static_cast<size_t>(K) * sizeof(__half)))));
        const int nb_row = K >> 8;
        constexpr int wpb = 8;
        const auto * ql = static_cast<const uint8_t *>(W.ptr);
        const auto * qh = static_cast<const uint8_t *>(W.aux_ptr);
        const auto * sc = static_cast<const int8_t *>(W.scales_ptr);
        const auto * d  = static_cast<const uint16_t *>(W.d_ptr);
        for (int m0 = 0; m0 < M; m0 += chunk_m) {
            const int cm = std::min(chunk_m, M - m0);
            const int64_t b0   = static_cast<int64_t>(m0) * nb_row;
            const int64_t nblk = static_cast<int64_t>(cm) * nb_row;
            g4_dequant_q6_k_soa_f16_kernel<<<(nblk + wpb - 1) / wpb, dim3(32, wpb), 0, stream>>>(
                ql + b0 * 128, qh + b0 * 64, sc + b0 * 16, d + b0, d_w16, nblk);
            cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        cm, T, K,
                        &h_one,  d_w16, K,
                        d_x16, K,
                        &h_zero, d_y16 + m0, M);
        }
    }

    const int64_t ny = static_cast<int64_t>(T) * M;
    g4_f16_to_f32_vec_kernel<<<static_cast<int>(((ny + 1) / 2 + 255) / 256), 256, 0, stream>>>(d_y16, d_y, ny);
    return true;
}

void launch_gemma4_scale(float * d_x, int64_t n, float scale, cudaStream_t stream) {
    const int64_t n4 = (n + 3) >> 2;
    g4_scale_inplace_kernel<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(d_x, n, scale);
}

void launch_gemma4_scale_dev(float * d_x, const float * d_scale, int64_t n, cudaStream_t stream) {
    const int64_t n4 = (n + 3) >> 2;
    g4_scale_dev_inplace_kernel<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(d_x, d_scale, n);
}

void launch_gemma4_ple_combine(
    const float * d_proj, const float * d_raw_ple, const float * d_proj_norm_w,
    float * d_ple_out, int T, int n_layers, int n_embd, int ple_dim,
    float rms_eps, cudaStream_t stream) {

    const float proj_eps        = rms_eps * static_cast<float>(n_embd);
    const float proj_norm_scale = 1.0f / std::sqrt(2.0f);
    const float tok_ple_scale   = std::sqrt(static_cast<float>(ple_dim)) / std::sqrt(2.0f);
    g4_ple_combine_kernel<<<dim3(n_layers, T), 256, 0, stream>>>(
        d_proj, d_raw_ple, d_proj_norm_w, d_ple_out,
        n_layers, ple_dim, proj_eps, proj_norm_scale, tok_ple_scale);
}

void launch_gemma4_geglu(const float * d_gate, const float * d_up, float * d_out, int64_t n, cudaStream_t stream) {
    const int64_t n4 = (n + 3) >> 2;
    g4_geglu_kernel<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(d_gate, d_up, d_out, n);
}

void launch_gemma4_ple_gate_gelu_mul(
    float * d_gate, const float * d_ple,
    int T, int n_layers, int il, int ple_dim, int ple_tok_off, cudaStream_t stream) {
    g4_ple_gate_gelu_mul_kernel<<<dim3((ple_dim + 255) / 256, T), 256, 0, stream>>>(
        d_gate, d_ple, T, n_layers, il, ple_dim, ple_tok_off);
}

void launch_gemma4_ple_f16_t1(
    const void * d_w_gate_f16, const void * d_w_proj_f16,
    const float * d_x, const float * d_ple,
    float * d_gate_tmp, float * d_out,
    int H, int ple_dim, int n_layers, int il, int ple_tok_off, cudaStream_t stream) {

    const dim3 blk(32, 8);
    g4_ple_f16_gate_mul_kernel<<<(ple_dim + 7) / 8, blk, 0, stream>>>(
        static_cast<const __half *>(d_w_gate_f16), d_x, d_ple, d_gate_tmp,
        H, ple_dim, n_layers, il, ple_tok_off);
    g4_ple_f16_proj_kernel<<<(H + 7) / 8, blk, 0, stream>>>(
        static_cast<const __half *>(d_w_proj_f16), d_gate_tmp, d_out,
        H, ple_dim);
}

void launch_gemma4_post_norm_add_scale(
    const float * d_res, const float * d_sub, const float * d_norm_w,
    const float * d_layer_scale, float * d_out,
    int dim, int n_rows, float eps, cudaStream_t stream) {
    g4_post_norm_add_scale_kernel<<<n_rows, 256, 0, stream>>>(
        d_res, d_sub, d_norm_w, d_layer_scale, d_out, dim, eps);
}

void launch_gemma4_logit_softcap(float * d_logits, int64_t n, float cap, cudaStream_t stream) {
    if (cap <= 0.0f) return;
    const int64_t n4 = (n + 3) >> 2;
    g4_logit_softcap_kernel<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(d_logits, n, cap);
}

void launch_gemma4_qkv_norm_rope_kv_write(
    float * d_q, float * d_k, const float * d_v,
    const float * d_q_norm_w, const float * d_k_norm_w, const float * d_rope_freqs,
    void * d_k_cache, void * d_v_cache, KvCacheType kv_type,
    const int32_t * d_pos, int T, int n_head, int n_kv,
    int head_dim, int rope_dim, int kv_cap, float rms_eps, float freq_base,
    float rope_scale, bool has_kv, cudaStream_t stream) {

    g4_qk_norm_rope_neox_kernel<<<dim3(n_head, T), 256, 0, stream>>>(
        d_q, d_q_norm_w, d_rope_freqs, d_pos, n_head, head_dim, rope_dim, rms_eps, freq_base, rope_scale);

    if (!has_kv) return;

    g4_qk_norm_rope_neox_kernel<<<dim3(n_kv, T), 256, 0, stream>>>(
        d_k, d_k_norm_w, d_rope_freqs, d_pos, n_kv, head_dim, rope_dim, rms_eps, freq_base, rope_scale);

    if (kv_type == KvCacheType::Q8_0) {
        g4_vnorm_kv_write_kernel<KvCacheType::Q8_0><<<dim3(n_kv, T), 256, 0, stream>>>(
            d_k, d_v, d_k_cache, d_v_cache, d_pos, n_kv, head_dim, kv_cap, rms_eps);
    } else if (kv_type == KvCacheType::Q4_0) {
        g4_vnorm_kv_write_kernel<KvCacheType::Q4_0><<<dim3(n_kv, T), 256, 0, stream>>>(
            d_k, d_v, d_k_cache, d_v_cache, d_pos, n_kv, head_dim, kv_cap, rms_eps);
    } else {
        g4_vnorm_kv_write_kernel<KvCacheType::F16><<<dim3(n_kv, T), 256, 0, stream>>>(
            d_k, d_v, d_k_cache, d_v_cache, d_pos, n_kv, head_dim, kv_cap, rms_eps);
    }
}

void launch_gemma4_attn(
    cublasHandle_t cublas,
    const float * d_q, const void * d_k_cache, const void * d_v_cache, KvCacheType kv_type,
    const int32_t * d_pos, float * d_out,
    void * d_scratch, size_t scratch_bytes,
    int T, int n_head, int n_kv, int head_dim, int kv_cap,
    int swa_window, int pos_min, int pos_max, cudaStream_t stream) {

    int dev = 0;
    cudaGetDevice(&dev);
    const int sm = device_sm_version(dev);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };

    // A. Tiled FlashAttention Prefill (T >= 8) with Causal + SWA Active-Query Tile Pruning!
    if (T >= 8 && cublas != nullptr && pos_max >= 0) {
        const int gqa      = n_head / n_kv;
        const int M_per_kv = T * gqa;
        const int M_tot    = n_kv * M_per_kv;
        const int k_start  = (swa_window > 0 && pos_min - swa_window + 1 > 0) ? (pos_min - swa_window + 1) : 0;
        const int k_end    = pos_max + 1;
        const bool contig_pos = (pos_max - pos_min == T - 1);

        const bool use_fp16 = (sm == 60 || sm >= 70);
        const size_t elem_b = use_fp16 ? sizeof(__half) : sizeof(float);

        const size_t q_b   = align256(static_cast<size_t>(M_tot) * head_dim * elem_b);
        const size_t oa_b  = align256(static_cast<size_t>(M_tot) * head_dim * sizeof(float));
        const size_t ot_b  = (sm == 60) ? align256(static_cast<size_t>(M_tot) * head_dim * sizeof(__half)) : 0;
        const size_t ml_b  = align256(static_cast<size_t>(M_tot) * sizeof(float));

        int BK = 256;
        auto calc_bk_bytes = [&](int bk) {
            const size_t kv_t = align256(static_cast<size_t>(n_kv) * bk * head_dim * elem_b);
            const size_t s_t  = align256(static_cast<size_t>(M_tot) * bk * elem_b);
            return q_b + 2 * kv_t + 2 * s_t + oa_b + ot_b + 2 * ml_b;
        };
        if (calc_bk_bytes(BK) > scratch_bytes) BK = 128;
        const size_t kv_b  = align256(static_cast<size_t>(n_kv) * BK * head_dim * elem_b);
        const size_t s_b   = align256(static_cast<size_t>(M_tot) * BK * elem_b);
        const size_t p_b   = s_b;

        if (q_b + 2 * kv_b + s_b + p_b + oa_b + ot_b + 2 * ml_b <= scratch_bytes) {
            auto * base = static_cast<uint8_t *>(d_scratch);
            size_t off = 0;
            uint8_t * q_raw  = base + off; off += q_b;
            uint8_t * k_raw  = base + off; off += kv_b;
            uint8_t * v_raw  = base + off; off += kv_b;
            uint8_t * s_raw  = base + off; off += s_b;
            uint8_t * p_raw  = base + off; off += p_b;
            auto *    d_oacc = reinterpret_cast<float *>(base + off); off += oa_b;
            auto *    d_ot16 = reinterpret_cast<__half *>(base + off); off += ot_b;
            auto *    d_m    = reinterpret_cast<float *>(base + off); off += ml_b;
            auto *    d_l    = reinterpret_cast<float *>(base + off); off += ml_b;

            const int64_t q_tot = static_cast<int64_t>(T) * n_head * head_dim;
            g4_init_flash_ml_kernel<<<(M_tot + 255) / 256, 256, 0, stream>>>(d_m, d_l, M_tot);
            cudaMemsetAsync(d_oacc, 0, static_cast<size_t>(M_tot) * head_dim * sizeof(float), stream);
            cublasSetStream(cublas, stream);

            if (use_fp16) {
                auto * q16 = reinterpret_cast<__half *>(q_raw);
                auto * k16 = reinterpret_cast<__half *>(k_raw);
                auto * v16 = reinterpret_cast<__half *>(v_raw);
                auto * s16 = reinterpret_cast<__half *>(s_raw);
                auto * p16 = reinterpret_cast<__half *>(p_raw);
                g4_q_pack_kernel<__half><<<static_cast<int>((q_tot + 255) / 256), 256, 0, stream>>>(
                    d_q, q16, T, n_head, n_kv, head_dim);

                const __half h_one = __float2half_rn(1.0f), h_zero = __float2half_rn(0.0f);
                const float  f_one = 1.0f, f_zero = 0.0f;

                for (int k0 = k_start; k0 < k_end; k0 += BK) {
                    const int kc = std::min(BK, k_end - k0);
                    const int t_start = contig_pos ? std::max(0, k0 - pos_min) : 0;
                    const int t_end   = (contig_pos && swa_window > 0)
                        ? std::min(T, k0 + kc - 1 + swa_window - pos_min) : T;
                    const int tc = t_end - t_start;
                    if (tc <= 0) continue;
                    const int M_cur = tc * gqa;

                    if (kv_type == KvCacheType::Q8_0) {
                        g4_dequant_kv_tile_kernel<KvCacheType::Q8_0, __half><<<dim3(n_kv, kc), dim3(32, 8), 0, stream>>>(
                            d_k_cache, d_v_cache, k16, v16, k0, kc, n_kv, head_dim, kv_cap);
                    } else if (kv_type == KvCacheType::Q4_0) {
                        g4_dequant_kv_tile_kernel<KvCacheType::Q4_0, __half><<<dim3(n_kv, kc), dim3(32, 8), 0, stream>>>(
                            d_k_cache, d_v_cache, k16, v16, k0, kc, n_kv, head_dim, kv_cap);
                    } else {
                        g4_dequant_kv_tile_kernel<KvCacheType::F16, __half><<<dim3(n_kv, kc), 256, 0, stream>>>(
                            d_k_cache, d_v_cache, k16, v16, k0, kc, n_kv, head_dim, kv_cap);
                    }

                    const __half * q_slice = q16 + static_cast<size_t>(t_start) * gqa * head_dim;
                    if (sm == 60) {
                        cublasHgemmStridedBatched(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            kc, M_cur, head_dim,
                            &h_one,
                            k16, head_dim, static_cast<long long>(kc) * head_dim,
                            q_slice, head_dim, static_cast<long long>(M_per_kv) * head_dim,
                            &h_zero,
                            s16, kc, static_cast<long long>(M_cur) * kc,
                            n_kv);
                    } else {
                        cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            kc, M_cur, head_dim,
                            &f_one,
                            k16, CUDA_R_16F, head_dim, static_cast<long long>(kc) * head_dim,
                            q_slice, CUDA_R_16F, head_dim, static_cast<long long>(M_per_kv) * head_dim,
                            &f_zero,
                            s16, CUDA_R_16F, kc, static_cast<long long>(M_cur) * kc,
                            n_kv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }

                    g4_flash_softmax_swa_rescale_kernel<__half, __half><<<n_kv * M_cur, 256, 0, stream>>>(
                        s16, p16, d_pos, d_m, d_l, d_oacc, T, t_start, tc, n_head, n_kv, head_dim, k0, kc, swa_window);

                    if (sm == 60) {
                        cublasHgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            head_dim, M_cur, kc,
                            &h_one,
                            v16, head_dim, static_cast<long long>(kc) * head_dim,
                            p16, kc, static_cast<long long>(M_cur) * kc,
                            &h_zero,
                            d_ot16, head_dim, static_cast<long long>(M_cur) * head_dim,
                            n_kv);
                        const int64_t o_n2 = (static_cast<int64_t>(n_kv) * M_cur * head_dim) >> 1;
                        g4_accum_f16_slice_to_f32_kernel<<<static_cast<int>((o_n2 + 255) / 256), 256, 0, stream>>>(
                            d_ot16, d_oacc, T, t_start, tc, gqa, n_kv, head_dim);
                    } else {
                        float * o_slice = d_oacc + static_cast<size_t>(t_start) * gqa * head_dim;
                        cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            head_dim, M_cur, kc,
                            &f_one,
                            v16, CUDA_R_16F, head_dim, static_cast<long long>(kc) * head_dim,
                            p16, CUDA_R_16F, kc, static_cast<long long>(M_cur) * kc,
                            &f_one,
                            o_slice, CUDA_R_32F, head_dim, static_cast<long long>(M_per_kv) * head_dim,
                            n_kv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                }
            } else {
                // Maxwell sm_50/52 & Pascal sm_61: native FP32 cublasSgemmStridedBatched
                auto * q32 = reinterpret_cast<float *>(q_raw);
                auto * k32 = reinterpret_cast<float *>(k_raw);
                auto * v32 = reinterpret_cast<float *>(v_raw);
                auto * s32 = reinterpret_cast<float *>(s_raw);
                auto * p32 = reinterpret_cast<float *>(p_raw);
                g4_q_pack_kernel<float><<<static_cast<int>((q_tot + 255) / 256), 256, 0, stream>>>(
                    d_q, q32, T, n_head, n_kv, head_dim);

                const float f_one = 1.0f, f_zero = 0.0f;
                for (int k0 = k_start; k0 < k_end; k0 += BK) {
                    const int kc = std::min(BK, k_end - k0);
                    const int t_start = contig_pos ? std::max(0, k0 - pos_min) : 0;
                    const int t_end   = (contig_pos && swa_window > 0)
                        ? std::min(T, k0 + kc - 1 + swa_window - pos_min) : T;
                    const int tc = t_end - t_start;
                    if (tc <= 0) continue;
                    const int M_cur = tc * gqa;

                    if (kv_type == KvCacheType::Q8_0) {
                        g4_dequant_kv_tile_kernel<KvCacheType::Q8_0, float><<<dim3(n_kv, kc), dim3(32, 8), 0, stream>>>(
                            d_k_cache, d_v_cache, k32, v32, k0, kc, n_kv, head_dim, kv_cap);
                    } else if (kv_type == KvCacheType::Q4_0) {
                        g4_dequant_kv_tile_kernel<KvCacheType::Q4_0, float><<<dim3(n_kv, kc), dim3(32, 8), 0, stream>>>(
                            d_k_cache, d_v_cache, k32, v32, k0, kc, n_kv, head_dim, kv_cap);
                    } else {
                        g4_dequant_kv_tile_kernel<KvCacheType::F16, float><<<dim3(n_kv, kc), 256, 0, stream>>>(
                            d_k_cache, d_v_cache, k32, v32, k0, kc, n_kv, head_dim, kv_cap);
                    }

                    const float * q_slice = q32 + static_cast<size_t>(t_start) * gqa * head_dim;
                    cublasSgemmStridedBatched(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        kc, M_cur, head_dim,
                        &f_one,
                        k32, head_dim, static_cast<long long>(kc) * head_dim,
                        q_slice, head_dim, static_cast<long long>(M_per_kv) * head_dim,
                        &f_zero,
                        s32, kc, static_cast<long long>(M_cur) * kc,
                        n_kv);

                    g4_flash_softmax_swa_rescale_kernel<float, float><<<n_kv * M_cur, 256, 0, stream>>>(
                        s32, p32, d_pos, d_m, d_l, d_oacc, T, t_start, tc, n_head, n_kv, head_dim, k0, kc, swa_window);

                    float * o_slice = d_oacc + static_cast<size_t>(t_start) * gqa * head_dim;
                    cublasSgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        head_dim, M_cur, kc,
                        &f_one,
                        v32, head_dim, static_cast<long long>(kc) * head_dim,
                        p32, kc, static_cast<long long>(M_cur) * kc,
                        &f_one,
                        o_slice, head_dim, static_cast<long long>(M_per_kv) * head_dim,
                        n_kv);
                }
            }

            g4_flash_finalize_unpack_kernel<<<static_cast<int>((q_tot + 255) / 256), 256, 0, stream>>>(
                d_oacc, d_l, d_out, T, n_head, n_kv, head_dim);
            return;
        }
    }

    // B. Coalesced Shared-KV Split-K MQA/GQA Decode (CUDA-Graph-safe, fixed SPLITS!)
    auto run_decode = [&](auto d_tag, auto s_tag) {
        constexpr int HD = decltype(d_tag)::value;
        constexpr int SP = decltype(s_tag)::value;
        const size_t pm_b = align256(static_cast<size_t>(T) * n_head * SP * sizeof(float));
        const size_t pl_b = pm_b;
        const size_t po_b = align256(static_cast<size_t>(T) * n_head * SP * HD * sizeof(float));
        if (pm_b + pl_b + po_b > scratch_bytes) {
            throw std::runtime_error("launch_gemma4_attn: scratch_bytes too small for split-K decode");
        }
        auto * base = static_cast<uint8_t *>(d_scratch);
        auto * pm   = reinterpret_cast<float *>(base);
        auto * pl   = reinterpret_cast<float *>(base + pm_b);
        auto * po   = reinterpret_cast<float *>(base + pm_b + pl_b);

        const int gqa = n_head / n_kv;
        const int g_blks = (gqa + 7) / 8;
        dim3 grid(n_kv * g_blks, SP, T);
        if (kv_type == KvCacheType::Q8_0) {
            g4_mqa_q8_decode_kernel<HD, SP><<<grid, dim3(32, 8), 0, stream>>>(
                d_q, d_k_cache, d_v_cache,
                d_pos, pm, pl, po, n_head, n_kv, kv_cap, swa_window);
        } else if (kv_type == KvCacheType::Q4_0) {
            const int wpb_q4 = std::min(gqa, 8);
            g4_mqa_q4_decode_kernel<HD, SP><<<grid, dim3(32, wpb_q4), 0, stream>>>(
                d_q, d_k_cache, d_v_cache,
                d_pos, pm, pl, po, n_head, n_kv, kv_cap, swa_window);
        } else {
            g4_mqa_f16_decode_kernel<HD, SP><<<grid, dim3(32, 8), 0, stream>>>(
                d_q, static_cast<const __half *>(d_k_cache), static_cast<const __half *>(d_v_cache),
                d_pos, pm, pl, po, n_head, n_kv, kv_cap, swa_window);
        }
        g4_splitk_reduce_kernel<SP><<<dim3(n_head, T), 256, 0, stream>>>(pm, pl, po, d_out, n_head, HD);
    };

    const bool q4_small_gqa = (kv_type == KvCacheType::Q4_0 && (n_head / n_kv) <= 4);
    if (head_dim == 256) {
        if (swa_window > 0) {
            if (q4_small_gqa) run_decode(std::integral_constant<int, 256>{}, std::integral_constant<int, 32>{});
            else              run_decode(std::integral_constant<int, 256>{}, std::integral_constant<int, 16>{});
        } else {
            run_decode(std::integral_constant<int, 256>{}, std::integral_constant<int, 64>{});
        }
    } else if (head_dim == 512) {
        if (swa_window > 0) {
            if (q4_small_gqa) run_decode(std::integral_constant<int, 512>{}, std::integral_constant<int, 32>{});
            else              run_decode(std::integral_constant<int, 512>{}, std::integral_constant<int, 16>{});
        } else {
            run_decode(std::integral_constant<int, 512>{}, std::integral_constant<int, 64>{});
        }
    } else {
        throw std::runtime_error("launch_gemma4_attn: unsupported head_dim (expected 256 or 512)");
    }
}

namespace {

__device__ __forceinline__ float g4_half_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t *>(&h) = bits;
    return __half2float(h);
}

__global__ void g4_router_norm_scale_kernel(
    const float * __restrict__ x,
    const float * __restrict__ gate_inp_scale,
    float *       __restrict__ out,
    int H, float inv_sqrt_h, float eps) {

    const int t = blockIdx.x;
    const float * xr = x   + static_cast<size_t>(t) * H;
    float *       yr = out + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = xr[i];
            ss += v * v;
        }
    }

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps) * inv_sqrt_h;
    }
    __syncthreads();
    const float s = smem[0];

    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        const float4 * g4 = gate_inp_scale ? reinterpret_cast<const float4 *>(gate_inp_scale) : nullptr;
        float4 *       y4 = reinterpret_cast<float4 *>(yr);
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 g = g4 ? __ldg(&g4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            y4[i] = make_float4(v.x * s * g.x, v.y * s * g.y, v.z * s * g.z, v.w * s * g.w);
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float g = gate_inp_scale ? __ldg(&gate_inp_scale[i]) : 1.0f;
            yr[i] = xr[i] * s * g;
        }
    }
}

__global__ void g4_scale_top_w_kernel(
    const int32_t * __restrict__ top_ids,
    const float *   __restrict__ top_w,
    const float *   __restrict__ down_scale,
    float *         __restrict__ eff_w,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int eid = top_ids[i];
    eff_w[i] = top_w[i] * __ldg(&down_scale[eid]);
}

struct G4TileDesc {
    int32_t eid;
    int32_t start;
    int32_t count;
};

__global__ void g4_moe_group_tokens_kernel(
    const int32_t * __restrict__ top_ids,
    int32_t *       __restrict__ exp_offsets,
    int32_t *       __restrict__ sorted_pairs,
    int total_pairs, int n_expert, int k_used) {

    extern __shared__ int32_t s_cnt[];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_expert; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += blockDim.x) {
        const int eid = top_ids[i];
        if (eid >= 0 && eid < n_expert) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < n_expert; ++e) {
            const int c = s_cnt[e];
            exp_offsets[e] = sum;
            s_cnt[e] = sum;
            sum += c;
        }
        exp_offsets[n_expert] = sum;
    }
    __syncthreads();
    for (int i = tid; i < total_pairs; i += blockDim.x) {
        const int eid = top_ids[i];
        if (eid >= 0 && eid < n_expert) {
            const int dst = atomicAdd(&s_cnt[eid], 1);
            sorted_pairs[dst] = ((i / k_used) << 4) | (i % k_used);
        }
    }
}

__global__ void g4_moe_build_tiles_kernel(
    const int32_t * __restrict__ exp_offsets,
    G4TileDesc *    __restrict__ tiles,
    int32_t *       __restrict__ n_tiles_out,
    int n_expert, int BT) {
    if (threadIdx.x != 0) return;
    int nt = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int s  = exp_offsets[e];
        const int en = exp_offsets[e + 1];
        for (int p = s; p < en; p += BT) {
            const int cnt = (p + BT < en) ? BT : (en - p);
            tiles[nt++] = {e, p, cnt};
        }
    }
    *n_tiles_out = nt;
}

__global__ void g4_moe_gate_up_geglu_decode_q8_0_kernel(
    const int4 *          __restrict__ g_q,
    const uint16_t *      __restrict__ g_s,
    const int4 *          __restrict__ u_q,
    const uint16_t *      __restrict__ u_s,
    const BlockQ8_1_Act * __restrict__ x_q8,
    const int32_t *       __restrict__ top_ids,
    float *               __restrict__ act,
    int K_blocks, int ff, int k_used, size_t exp_sc_stride, size_t u_extra) {

    extern __shared__ BlockQ8_1_Act s_x[];
    const int t    = blockIdx.z;
    const int slot = blockIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;

    const int n_i4 = (K_blocks * static_cast<int>(sizeof(BlockQ8_1_Act))) / 16;
    const int4 * src = reinterpret_cast<const int4 *>(x_q8 + static_cast<size_t>(t) * K_blocks);
    int4 *       dst = reinterpret_cast<int4 *>(s_x);
    for (int i = tid; i < n_i4; i += nthr) dst[i] = src[i];
    __syncthreads();

    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff) return;
    const int lane = threadIdx.x;
    const int eid  = top_ids[t * k_used + slot];

    const size_t g_off = static_cast<size_t>(eid) * exp_sc_stride + static_cast<size_t>(row) * K_blocks;
    const size_t u_off = g_off + u_extra;

    const int4 *     gq_row = g_q + g_off * 2;
    const uint16_t * gs_row = g_s + g_off;
    const int4 *     uq_row = u_q + u_off * 2;
    const uint16_t * us_row = u_s + u_off;

    const int blk_in_warp = lane >> 1;
    const int half_in_blk = lane & 1;

    float ag = 0.0f, au = 0.0f;
    for (int b = blk_in_warp; b < K_blocks; b += 16) {
        const int4  x4 = reinterpret_cast<const int4 *>(s_x[b].qs)[half_in_blk];
        const float xd = s_x[b].d;
        {
            const int4 gw = __ldg(&gq_row[b * 2 + half_in_blk]);
            int sg = dp4a_s32(gw.x, x4.x, dp4a_s32(gw.y, x4.y, dp4a_s32(gw.z, x4.z, dp4a_s32(gw.w, x4.w, 0))));
            ag += (g4_half_bits_to_f32(__ldg(&gs_row[b])) * xd) * static_cast<float>(sg);
        }
        {
            const int4 uw = __ldg(&uq_row[b * 2 + half_in_blk]);
            int su = dp4a_s32(uw.x, x4.x, dp4a_s32(uw.y, x4.y, dp4a_s32(uw.z, x4.z, dp4a_s32(uw.w, x4.w, 0))));
            au += (g4_half_bits_to_f32(__ldg(&us_row[b])) * xd) * static_cast<float>(su);
        }
    }
    ag = g4_warp_sum(ag);
    au = g4_warp_sum(au);
    if (lane == 0) {
        act[(static_cast<size_t>(t) * k_used + slot) * ff + row] = g4_gelu_tanh(ag) * au;
    }
}

__global__ void g4_moe_down_decode_q8_0_kernel(
    const int4 *          __restrict__ dn_q,
    const uint16_t *      __restrict__ dn_s,
    const BlockQ8_1_Act * __restrict__ act_q8,
    const int32_t *       __restrict__ top_ids,
    const float *         __restrict__ eff_w,
    float *               __restrict__ out,
    int ff_blocks, int n_embd, int k_used) {

    extern __shared__ BlockQ8_1_Act s_a[];
    const int t    = blockIdx.y;
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int lane = threadIdx.x;
    const int blk_in_warp = lane >> 1;
    const int half_in_blk = lane & 1;
    const int n_i4 = (ff_blocks * static_cast<int>(sizeof(BlockQ8_1_Act))) / 16;

    float total = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const int4 * src = reinterpret_cast<const int4 *>(act_q8 + (static_cast<size_t>(t) * k_used + slot) * ff_blocks);
        int4 *       dst = reinterpret_cast<int4 *>(s_a);
        for (int i = tid; i < n_i4; i += nthr) dst[i] = src[i];
        __syncthreads();

        if (row < n_embd) {
            const int   eid = top_ids[t * k_used + slot];
            const float ew  = eff_w  [t * k_used + slot];
            const size_t row_off = (static_cast<size_t>(eid) * n_embd + row) * ff_blocks;
            const int4 *     dq = dn_q + row_off * 2;
            const uint16_t * ds = dn_s + row_off;

            float acc = 0.0f;
            for (int b = blk_in_warp; b < ff_blocks; b += 16) {
                const int4 w4 = __ldg(&dq[b * 2 + half_in_blk]);
                const int4 a4 = reinterpret_cast<const int4 *>(s_a[b].qs)[half_in_blk];
                int si = dp4a_s32(w4.x, a4.x, dp4a_s32(w4.y, a4.y, dp4a_s32(w4.z, a4.z, dp4a_s32(w4.w, a4.w, 0))));
                acc += (g4_half_bits_to_f32(__ldg(&ds[b])) * s_a[b].d) * static_cast<float>(si);
            }
            total += ew * g4_warp_sum(acc);
        }
        __syncthreads();
    }
    if (row < n_embd && lane == 0) out[static_cast<size_t>(t) * n_embd + row] = total;
}

template <int BT, int KT>
__global__ void g4_moe_gate_up_grouped_q8_0_ktiled_kernel(
    const int4 *          __restrict__ g_q,
    const uint16_t *      __restrict__ g_s,
    const int4 *          __restrict__ u_q,
    const uint16_t *      __restrict__ u_s,
    const BlockQ8_1_Act * __restrict__ x_q8,
    const G4TileDesc *    __restrict__ tiles,
    const int32_t *       __restrict__ n_tiles_ptr,
    const int32_t *       __restrict__ sorted_pairs,
    float *               __restrict__ act,
    int K_blocks, int ff, int k_used, size_t exp_sc_stride, size_t u_extra) {

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const G4TileDesc td = tiles[tile_idx];
    const int eid   = td.eid;
    const int start = td.start;
    const int end   = td.start + td.count;

    extern __shared__ uint8_t smem_raw[];
    __shared__ int32_t s_pairs[BT];
    auto * s_xq = reinterpret_cast<int4 *>(smem_raw);
    auto * s_xd = reinterpret_cast<float *>(s_xq + KT * BT * 2);

    const int tid    = threadIdx.x;
    const int nthr   = blockDim.x;
    const int row    = blockIdx.x * (nthr >> 2) + (tid >> 2);
    const int sub    = tid & 3;
    const int b_lane = sub >> 1;
    const int hb     = sub & 1;

    const size_t g_off = static_cast<size_t>(eid) * exp_sc_stride + static_cast<size_t>(row) * K_blocks;
    const size_t u_off = g_off + u_extra;
    const int4 *     gq = g_q + g_off * 2;
    const uint16_t * gs = g_s + g_off;
    const int4 *     uq = u_q + u_off * 2;
    const uint16_t * us = u_s + u_off;

    for (int base_i = start; base_i < end; base_i += BT) {
        const int n_tile = (base_i + BT < end) ? BT : (end - base_i);
        if (tid < n_tile) s_pairs[tid] = sorted_pairs[base_i + tid];
        __syncthreads();

        float ag[BT], au[BT];
        #pragma unroll
        for (int j = 0; j < BT; ++j) { ag[j] = 0.0f; au[j] = 0.0f; }

        for (int k0 = 0; k0 < K_blocks; k0 += KT) {
            const int kc = (k0 + KT < K_blocks) ? KT : (K_blocks - k0);
            const int tot_i4 = kc * BT * 2;
            for (int idx = tid; idx < tot_i4; idx += nthr) {
                const int c   = idx & 1;
                const int rem = idx >> 1;
                const int j   = rem % BT;
                const int bk  = rem / BT;
                if (j < n_tile) {
                    const int tok = s_pairs[j] >> 4;
                    s_xq[idx] = reinterpret_cast<const int4 *>(x_q8[static_cast<size_t>(tok) * K_blocks + k0 + bk].qs)[c];
                } else {
                    s_xq[idx] = make_int4(0, 0, 0, 0);
                }
            }
            const int tot_d = kc * BT;
            for (int idx = tid; idx < tot_d; idx += nthr) {
                const int j  = idx % BT;
                const int bk = idx / BT;
                s_xd[idx] = (j < n_tile) ? x_q8[static_cast<size_t>(s_pairs[j] >> 4) * K_blocks + k0 + bk].d : 0.0f;
            }
            __syncthreads();

            if (row < ff) {
                for (int bk = b_lane; bk < kc; bk += 2) {
                    const int b = k0 + bk;
                    const int4 gw = __ldg(&gq[b * 2 + hb]);
                    const int4 uw = __ldg(&uq[b * 2 + hb]);
                    const float gd = g4_half_bits_to_f32(__ldg(&gs[b]));
                    const float ud = g4_half_bits_to_f32(__ldg(&us[b]));
                    const int4 *  xk = s_xq + bk * BT * 2 + hb;
                    const float * dk = s_xd + bk * BT;
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const int4 x4 = xk[j * 2];
                        int sg = dp4a_s32(gw.x, x4.x, dp4a_s32(gw.y, x4.y, dp4a_s32(gw.z, x4.z, dp4a_s32(gw.w, x4.w, 0))));
                        int su = dp4a_s32(uw.x, x4.x, dp4a_s32(uw.y, x4.y, dp4a_s32(uw.z, x4.z, dp4a_s32(uw.w, x4.w, 0))));
                        const float dj = dk[j];
                        ag[j] += (gd * dj) * static_cast<float>(sg);
                        au[j] += (ud * dj) * static_cast<float>(su);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < BT; ++j) {
            float gv = ag[j], uv = au[j];
            gv += __shfl_xor_sync(0xffffffffu, gv, 2, 4);
            uv += __shfl_xor_sync(0xffffffffu, uv, 2, 4);
            gv += __shfl_xor_sync(0xffffffffu, gv, 1, 4);
            uv += __shfl_xor_sync(0xffffffffu, uv, 1, 4);
            if (row < ff && sub == 0 && j < n_tile) {
                const int pair = s_pairs[j];
                const int tok  = pair >> 4;
                const int slot = pair & 15;
                act[(static_cast<size_t>(tok) * k_used + slot) * ff + row] = g4_gelu_tanh(gv) * uv;
            }
        }
        __syncthreads();
    }
}

template <int BT, int KT>
__global__ void g4_moe_down_grouped_q8_0_ktiled_kernel(
    const int4 *          __restrict__ dn_q,
    const uint16_t *      __restrict__ dn_s,
    const BlockQ8_1_Act * __restrict__ a_q8,
    const float *         __restrict__ eff_w,
    const G4TileDesc *    __restrict__ tiles,
    const int32_t *       __restrict__ n_tiles_ptr,
    const int32_t *       __restrict__ sorted_pairs,
    float *               __restrict__ down_slots,
    int ff_blks, int K, int k_used) {

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const G4TileDesc td = tiles[tile_idx];
    const int eid   = td.eid;
    const int start = td.start;
    const int end   = td.start + td.count;

    extern __shared__ uint8_t smem_raw[];
    __shared__ int32_t s_pairs[BT];
    __shared__ float   s_tw[BT];
    auto * s_aq = reinterpret_cast<int4 *>(smem_raw);
    auto * s_ad = reinterpret_cast<float *>(s_aq + KT * BT * 2);

    const int tid    = threadIdx.x;
    const int nthr   = blockDim.x;
    const int row    = blockIdx.x * (nthr >> 2) + (tid >> 2);
    const int sub    = tid & 3;
    const int b_lane = sub >> 1;
    const int hb     = sub & 1;

    const size_t exp_stride = static_cast<size_t>(K) * ff_blks;
    const size_t d_off      = static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(row) * ff_blks;
    const int4 *     dq = dn_q + d_off * 2;
    const uint16_t * ds = dn_s + d_off;

    for (int base_i = start; base_i < end; base_i += BT) {
        const int n_tile = (base_i + BT < end) ? BT : (end - base_i);
        if (tid < n_tile) {
            const int pair = sorted_pairs[base_i + tid];
            s_pairs[tid] = pair;
            const int tok = pair >> 4, slot = pair & 15;
            s_tw[tid] = eff_w[static_cast<size_t>(tok) * k_used + slot];
        }
        __syncthreads();

        float acc[BT];
        #pragma unroll
        for (int j = 0; j < BT; ++j) acc[j] = 0.0f;

        for (int k0 = 0; k0 < ff_blks; k0 += KT) {
            const int kc = (k0 + KT < ff_blks) ? KT : (ff_blks - k0);
            const int tot_i4 = kc * BT * 2;
            for (int idx = tid; idx < tot_i4; idx += nthr) {
                const int c   = idx & 1;
                const int rem = idx >> 1;
                const int j   = rem % BT;
                const int bk  = rem / BT;
                if (j < n_tile) {
                    const int pair = s_pairs[j];
                    const int tok = pair >> 4, slot = pair & 15;
                    s_aq[idx] = reinterpret_cast<const int4 *>(
                        a_q8[(static_cast<size_t>(tok) * k_used + slot) * ff_blks + k0 + bk].qs)[c];
                } else {
                    s_aq[idx] = make_int4(0, 0, 0, 0);
                }
            }
            const int tot_d = kc * BT;
            for (int idx = tid; idx < tot_d; idx += nthr) {
                const int j  = idx % BT;
                const int bk = idx / BT;
                if (j < n_tile) {
                    const int pair = s_pairs[j];
                    const int tok = pair >> 4, slot = pair & 15;
                    s_ad[idx] = a_q8[(static_cast<size_t>(tok) * k_used + slot) * ff_blks + k0 + bk].d;
                } else {
                    s_ad[idx] = 0.0f;
                }
            }
            __syncthreads();

            if (row < K) {
                for (int bk = b_lane; bk < kc; bk += 2) {
                    const int b = k0 + bk;
                    const int4 dw = __ldg(&dq[b * 2 + hb]);
                    const float dd = g4_half_bits_to_f32(__ldg(&ds[b]));
                    const int4 *  ak = s_aq + bk * BT * 2 + hb;
                    const float * dk = s_ad + bk * BT;
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const int4 a4 = ak[j * 2];
                        int s = dp4a_s32(dw.x, a4.x, dp4a_s32(dw.y, a4.y, dp4a_s32(dw.z, a4.z, dp4a_s32(dw.w, a4.w, 0))));
                        acc[j] += (dd * dk[j]) * static_cast<float>(s);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < BT; ++j) {
            float v = acc[j];
            v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
            if (row < K && sub == 0 && j < n_tile) {
                const int pair = s_pairs[j];
                const int tok = pair >> 4, slot = pair & 15;
                down_slots[(static_cast<size_t>(tok) * k_used + slot) * K + row] = s_tw[j] * v;
            }
        }
        __syncthreads();
    }
}

__global__ void g4_reduce_slots_kernel(
    const float * __restrict__ slots, float * __restrict__ out, int n_embd, int k_used) {
    if ((n_embd & 3) == 0) {
        const int K4 = n_embd >> 2;
        const int i  = blockIdx.x * blockDim.x + threadIdx.x;
        const int t  = blockIdx.y;
        if (i >= K4) return;
        const float4 * base = reinterpret_cast<const float4 *>(slots + static_cast<size_t>(t) * k_used * n_embd) + i;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < k_used; ++s) {
            const float4 v = base[static_cast<size_t>(s) * K4];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        reinterpret_cast<float4 *>(out + static_cast<size_t>(t) * n_embd)[i] = sum;
        return;
    }
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd) return;
    const float * base = slots + static_cast<size_t>(t) * k_used * n_embd + d;
    float sum = 0.0f;
    for (int s = 0; s < k_used; ++s) sum += base[static_cast<size_t>(s) * n_embd];
    out[static_cast<size_t>(t) * n_embd + d] = sum;
}

// ============================================================================
// Gemma-4 MoE Q4_0 SoA Kernels (sm_60 native FP16x2 zero-PRMT/HSUB2 + sm_61+ dp4a)
// ============================================================================

// Fused Router Norm + Scale directly to FP16 (1 CTA per token, 256 threads)
__global__ void g4_router_norm_scale_f16_kernel(
    const float * __restrict__ x,
    const float * __restrict__ gate_inp_scale,
    __half2 *     __restrict__ out_h2, // [T, H/2]
    int H, float inv_sqrt_h, float eps) {

    const int t = blockIdx.x;
    const float * xr = x + static_cast<size_t>(t) * H;
    __half2 *     yr = out_h2 + static_cast<size_t>(t) * (H >> 1);

    float ss = 0.0f;
    const int H4 = H >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    for (int i = threadIdx.x; i < H4; i += blockDim.x) {
        const float4 v = __ldg(&x4[i]);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    ss = g4_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = g4_warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps) * inv_sqrt_h;
    }
    __syncthreads();
    const float s = smem[0];

    const float4 * g4 = gate_inp_scale ? reinterpret_cast<const float4 *>(gate_inp_scale) : nullptr;
    for (int i = threadIdx.x; i < H4; i += blockDim.x) {
        const float4 v = __ldg(&x4[i]);
        const float4 g = g4 ? __ldg(&g4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        yr[i * 2 + 0] = __floats2half2_rn(v.x * s * g.x, v.y * s * g.y);
        yr[i * 2 + 1] = __floats2half2_rn(v.z * s * g.z, v.w * s * g.w);
    }
}

// Fast sm_60 FP16x2 Router GEMV: [T, H] x [n_expert, H]^T -> [T, n_expert]
// 1 warp per expert, 4 warps/CTA -> 32 CTAs for 128 experts; caches x_h2 in SMEM (5.6 KB for H=2816).
__global__ void g4_router_gemv_f16_h2_kernel(
    const int4 * __restrict__ W_f16,  // [n_expert, H/8] int4 (= 8 half = 4 half2)
    const int4 * __restrict__ X_h2,   // [T, H/8] int4
    float *      __restrict__ out,    // [T, n_expert]
    int H8, int n_expert) {

    extern __shared__ int4 s_rx[];
    const int t    = blockIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int4 * x_t = X_h2 + static_cast<size_t>(t) * H8;
    for (int i = tid; i < H8; i += nthr) s_rx[i] = __ldg(&x_t[i]);
    __syncthreads();

    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_expert) return;
    const int lane = threadIdx.x;
    const int4 * w_row = W_f16 + static_cast<size_t>(row) * H8;

#if __CUDA_ARCH__ >= 600
    __half2 acc0 = __floats2half2_rn(0.0f, 0.0f);
    __half2 acc1 = __floats2half2_rn(0.0f, 0.0f);
    for (int i = lane; i < H8; i += 32) {
        const int4 wv = __ldg(&w_row[i]);
        const int4 xv = s_rx[i];
        const auto * wh = reinterpret_cast<const __half2 *>(&wv);
        const auto * xh = reinterpret_cast<const __half2 *>(&xv);
        acc0 = __hfma2(wh[0], xh[0], acc0);
        acc1 = __hfma2(wh[1], xh[1], acc1);
        acc0 = __hfma2(wh[2], xh[2], acc0);
        acc1 = __hfma2(wh[3], xh[3], acc1);
    }
    const __half2 htot = __hadd2(acc0, acc1);
    float acc = g4_warp_sum(__low2float(htot) + __high2float(htot));
#else
    float acc = 0.0f;
    for (int i = lane; i < H8; i += 32) {
        const int4 wv = __ldg(&w_row[i]);
        const int4 xv = s_rx[i];
        const auto * wh = reinterpret_cast<const __half2 *>(&wv);
        const auto * xh = reinterpret_cast<const __half2 *>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 wf = __half22float2(wh[k]);
            const float2 xf = __half22float2(xh[k]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = g4_warp_sum(acc);
#endif
    if (lane == 0) out[static_cast<size_t>(t) * n_expert + row] = acc;
}

// Fused MoE post-combine:
//   comb = rmsnorm(ff_mlp, post_norm_1) + rmsnorm(ff_moe, post_norm_2)
//   cur  = (attn_res + rmsnorm(comb, post_norm)) * (layer_scale ? *layer_scale : 1.0f)
// Replaces 3 separate full-vector norm/add kernels with ONE single pass!
__global__ void g4_moe_post_combine_kernel(
    const float * __restrict__ attn_res,
    const float * __restrict__ ff_mlp,
    const float * __restrict__ ff_moe,
    const float * __restrict__ post_norm_1,
    const float * __restrict__ post_norm_2,
    const float * __restrict__ post_norm,
    const float * __restrict__ d_layer_scale,
    float *       __restrict__ cur_out,
    int H, float eps) {

    extern __shared__ float s_comb[];
    __shared__ float s_red[16];

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4   = H >> 2;
    const size_t off4 = static_cast<size_t>(t) * H4;

    const float4 * mlp4 = reinterpret_cast<const float4 *>(ff_mlp) + off4;
    const float4 * moe4 = reinterpret_cast<const float4 *>(ff_moe) + off4;

    // Pass 1: RMS of ff_mlp and ff_moe simultaneously
    float ss1 = 0.0f, ss2 = 0.0f;
    for (int i = tid; i < H4; i += blockDim.x) {
        const float4 a = mlp4[i];
        const float4 b = moe4[i];
        ss1 += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        ss2 += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
    ss1 = g4_warp_sum(ss1);
    ss2 = g4_warp_sum(ss2);
    if (lane == 0) { s_red[warp] = ss1; s_red[8 + warp] = ss2; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (lane < 8) ? s_red[lane]     : 0.0f;
        float t2 = (lane < 8) ? s_red[8 + lane] : 0.0f;
        t1 = g4_warp_sum(t1);
        t2 = g4_warp_sum(t2);
        if (lane == 0) {
            s_red[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
            s_red[1] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    const float inv1 = s_red[0];
    const float inv2 = s_red[1];

    // Pass 2: comb = norm1(mlp) + norm2(moe) -> store in SMEM & accumulate ss_comb
    const float4 * w1_4 = reinterpret_cast<const float4 *>(post_norm_1);
    const float4 * w2_4 = reinterpret_cast<const float4 *>(post_norm_2);
    float4 * sc4 = reinterpret_cast<float4 *>(s_comb);
    float ssc = 0.0f;
    for (int i = tid; i < H4; i += blockDim.x) {
        const float4 a  = mlp4[i];
        const float4 b  = moe4[i];
        const float4 w1 = __ldg(&w1_4[i]);
        const float4 w2 = __ldg(&w2_4[i]);
        const float4 c = make_float4(
            a.x * inv1 * w1.x + b.x * inv2 * w2.x,
            a.y * inv1 * w1.y + b.y * inv2 * w2.y,
            a.z * inv1 * w1.z + b.z * inv2 * w2.z,
            a.w * inv1 * w1.w + b.w * inv2 * w2.w);
        sc4[i] = c;
        ssc += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
    }
    ssc = g4_warp_sum(ssc);
    if (lane == 0) s_red[warp] = ssc;
    __syncthreads();
    if (warp == 0) {
        float tc = (lane < 8) ? s_red[lane] : 0.0f;
        tc = g4_warp_sum(tc);
        if (lane == 0) s_red[0] = rsqrtf(tc / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float invc   = s_red[0];
    const float lscale = d_layer_scale ? __ldg(d_layer_scale) : 1.0f;

    // Pass 3: cur = (attn_res + comb * invc * post_norm) * lscale
    const float4 * res4 = reinterpret_cast<const float4 *>(attn_res) + off4;
    const float4 * wp4  = reinterpret_cast<const float4 *>(post_norm);
    float4 *       out4 = reinterpret_cast<float4 *>(cur_out) + off4;
    for (int i = tid; i < H4; i += blockDim.x) {
        const float4 r = res4[i];
        const float4 c = sc4[i];
        const float4 w = __ldg(&wp4[i]);
        out4[i] = make_float4(
            (r.x + c.x * invc * w.x) * lscale,
            (r.y + c.y * invc * w.y) * lscale,
            (r.z + c.z * invc * w.z) * lscale,
            (r.w + c.w * invc * w.w) * lscale);
    }
}

// Decode (T < 16) on sm_60: Fused MoE Gate+Up+GeGLU+Direct Q4_0-h2 Act Prep (ZERO __hsub2, <=64 regs!)
// 1 CTA = 32 output rows (= 1 down Q4_0 block), 8 warps = 4 rows/warp.
__global__ __launch_bounds__(256, 4) void g4_moe_gate_up_geglu_prep_q4_0_sm60_kernel(
    const int4 *     __restrict__ g_q,
    const uint16_t * __restrict__ g_s,
    const int4 *     __restrict__ u_q,
    const uint16_t * __restrict__ u_s,
    const int4 *     __restrict__ x_h2,   // [T, K_blocks * 4]
    const float2 *   __restrict__ x_ds,   // [T, K_blocks]
    const int32_t *  __restrict__ top_ids,
    __half2 *        __restrict__ act_h2, // [T * k_used, ff_blks * 16]
    float2 *         __restrict__ act_ds, // [T * k_used, ff_blks]
    int K_blocks, int ff, int k_used, size_t exp_sc_stride, size_t u_extra) {

    constexpr int KB_TILE = 128;
    __shared__ int4  s_x[4][KB_TILE + 1];
    __shared__ float s_dx[KB_TILE];
    __shared__ float s_dy[KB_TILE];
    __shared__ float s_act[32];

    const int t      = blockIdx.z;
    const int slot   = blockIdx.y;
    const int blk_ff = blockIdx.x;
    const int warp   = threadIdx.y; // 0..7
    const int lane   = threadIdx.x; // 0..31
    const int tid    = warp * 32 + lane;
    const int nthr   = blockDim.y * 32;

    const int eid    = top_ids[t * k_used + slot];
    const int r_base = blk_ff * 32 + warp * 4;
    const int4 *   x_h2_t = x_h2 + static_cast<size_t>(t) * K_blocks * 4;
    const float2 * x_ds_t = x_ds + static_cast<size_t>(t) * K_blocks;

    const size_t e_base = static_cast<size_t>(eid) * exp_sc_stride;
    const size_t g_off0 = e_base + static_cast<size_t>(r_base + 0) * K_blocks;
    const size_t g_off1 = g_off0 + K_blocks;
    const size_t g_off2 = g_off1 + K_blocks;
    const size_t g_off3 = g_off2 + K_blocks;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int kb0 = 0; kb0 < K_blocks; kb0 += KB_TILE) {
        const int kb_n   = (kb0 + KB_TILE <= K_blocks) ? KB_TILE : (K_blocks - kb0);
        const int tot_i4 = kb_n * 4;
        const int4 * src_x = x_h2_t + kb0 * 4;
        for (int i = tid; i < tot_i4; i += nthr) s_x[i & 3][i >> 2] = __ldg(&src_x[i]);
        for (int i = tid; i < kb_n;   i += nthr) {
            const float2 dsv = __ldg(&x_ds_t[kb0 + i]);
            s_dx[i] = dsv.x;
            s_dy[i] = dsv.y;
        }
        __syncthreads();

        for (int tb = lane; tb < kb_n; tb += 32) {
            const int b = kb0 + tb;
            const float dx = s_dx[tb];
            const float dy = s_dy[tb];
#if __CUDA_ARCH__ >= 600
            const int4 xl0 = s_x[0][tb], xh0 = s_x[2][tb];
            const int4 xl1 = s_x[1][tb], xh1 = s_x[3][tb];
            const auto * p_xl0 = reinterpret_cast<const __half2 *>(&xl0);
            const auto * p_xh0 = reinterpret_cast<const __half2 *>(&xh0);
            const auto * p_xl1 = reinterpret_cast<const __half2 *>(&xl1);
            const auto * p_xh1 = reinterpret_cast<const __half2 *>(&xh1);

            const int4 wg0 = __ldg(&g_q[g_off0 + b]), wu0 = __ldg(&u_q[g_off0 + u_extra + b]);
            const uint16_t sg0 = __ldg(&g_s[g_off0 + b]), su0 = __ldg(&u_s[g_off0 + u_extra + b]);
            g0 += g4_q4_0_dot_h2(wg0, sg0, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            u0 += g4_q4_0_dot_h2(wu0, su0, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);

            const int4 wg1 = __ldg(&g_q[g_off1 + b]), wu1 = __ldg(&u_q[g_off1 + u_extra + b]);
            const uint16_t sg1 = __ldg(&g_s[g_off1 + b]), su1 = __ldg(&u_s[g_off1 + u_extra + b]);
            g1 += g4_q4_0_dot_h2(wg1, sg1, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            u1 += g4_q4_0_dot_h2(wu1, su1, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);

            const int4 wg2 = __ldg(&g_q[g_off2 + b]), wu2 = __ldg(&u_q[g_off2 + u_extra + b]);
            const uint16_t sg2 = __ldg(&g_s[g_off2 + b]), su2 = __ldg(&u_s[g_off2 + u_extra + b]);
            g2 += g4_q4_0_dot_h2(wg2, sg2, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            u2 += g4_q4_0_dot_h2(wu2, su2, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);

            const int4 wg3 = __ldg(&g_q[g_off3 + b]), wu3 = __ldg(&u_q[g_off3 + u_extra + b]);
            const uint16_t sg3 = __ldg(&g_s[g_off3 + b]), su3 = __ldg(&u_s[g_off3 + u_extra + b]);
            g3 += g4_q4_0_dot_h2(wg3, sg3, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
            u3 += g4_q4_0_dot_h2(wu3, su3, p_xl0, p_xh0, p_xl1, p_xh1, dx, dy);
#else
            const int4 xv[4] = { s_x[0][tb], s_x[1][tb], s_x[2][tb], s_x[3][tb] };
            const __half2 * sx = reinterpret_cast<const __half2 *>(xv);
            auto dot_blk = [&](const int4 & w4, uint16_t wd_bits) -> float {
                __half wd_h;
                *reinterpret_cast<uint16_t *>(&wd_h) = wd_bits;
                const uint32_t ws[4] = {
                    static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                    static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                };
                float bsum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t w = ws[k];
                    const float2 xl0 = __half22float2(sx[k * 2 + 0]);
                    const float2 xl1 = __half22float2(sx[k * 2 + 1]);
                    const float2 xh0 = __half22float2(sx[k * 2 + 8]);
                    const float2 xh1 = __half22float2(sx[k * 2 + 9]);
                    bsum += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                    bsum += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                    bsum += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                    bsum += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                    bsum += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                    bsum += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                    bsum += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                    bsum += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
                }
                return (__half2float(wd_h) * dx) * bsum;
            };
            g0 += dot_blk(__ldg(&g_q[g_off0 + b]), __ldg(&g_s[g_off0 + b]));
            g1 += dot_blk(__ldg(&g_q[g_off1 + b]), __ldg(&g_s[g_off1 + b]));
            g2 += dot_blk(__ldg(&g_q[g_off2 + b]), __ldg(&g_s[g_off2 + b]));
            g3 += dot_blk(__ldg(&g_q[g_off3 + b]), __ldg(&g_s[g_off3 + b]));
            u0 += dot_blk(__ldg(&u_q[g_off0 + u_extra + b]), __ldg(&u_s[g_off0 + u_extra + b]));
            u1 += dot_blk(__ldg(&u_q[g_off1 + u_extra + b]), __ldg(&u_s[g_off1 + u_extra + b]));
            u2 += dot_blk(__ldg(&u_q[g_off2 + u_extra + b]), __ldg(&u_s[g_off2 + u_extra + b]));
            u3 += dot_blk(__ldg(&u_q[g_off3 + u_extra + b]), __ldg(&u_s[g_off3 + u_extra + b]));
#endif
        }
        if (kb0 + KB_TILE < K_blocks) __syncthreads();
    }

    g0 = g4_warp_sum(g0); g1 = g4_warp_sum(g1); g2 = g4_warp_sum(g2); g3 = g4_warp_sum(g3);
    u0 = g4_warp_sum(u0); u1 = g4_warp_sum(u1); u2 = g4_warp_sum(u2); u3 = g4_warp_sum(u3);
    if (lane == 0) {
        s_act[warp * 4 + 0] = g4_gelu_tanh(g0) * u0;
        s_act[warp * 4 + 1] = g4_gelu_tanh(g1) * u1;
        s_act[warp * 4 + 2] = g4_gelu_tanh(g2) * u2;
        s_act[warp * 4 + 3] = g4_gelu_tanh(g3) * u3;
    }
    __syncthreads();

    if (warp == 0) {
        const int ff_blks = ff >> 5;
        const size_t b_out = (static_cast<size_t>(t) * k_used + slot) * ff_blks + blk_ff;
        const float xv    = s_act[lane];
        const float am    = __shfl_sync(0xffffffffu, g4_warp_max(fabsf(xv)), 0);
        const float inv   = (am > 0.0f) ? (1.0f / am) : 0.0f;
        const float xn    = xv * inv;
        const float xsum  = g4_warp_sum(xn);
        const float xn_p2 = __shfl_down_sync(0xffffffffu, xn, 2);
        if ((lane & 2) == 0) {
            const int pslot = ((lane >> 2) << 1) | (lane & 1);
            act_h2[b_out * 16 + pslot] = __floats2half2_rn(xn, xn_p2);
        }
        if (lane == 0) act_ds[b_out] = make_float2(am * 16.0f, xsum * 1.5f);
    }
}

// Decode (T < 16) on sm_60: Fused Single-Pass All-Slots MoE Down Q4_0 SoA GEMV
// Bank-conflict-free SoA SMEM + flattened (slot, b) loop across all 32 lanes (0 idle lanes when ff_blks=22!)
__global__ __launch_bounds__(256, 4) void g4_moe_down_q4_0_sm60_h2_kernel(
    const int4 *     __restrict__ dn_q,
    const uint16_t * __restrict__ dn_s,
    const int4 *     __restrict__ act_h2,  // [T * k_used, ff_blks * 4]
    const float2 *   __restrict__ act_ds,  // [T * k_used, ff_blks]
    const int32_t *  __restrict__ top_ids,
    const float *    __restrict__ eff_w,
    float *          __restrict__ out,
    int ff_blks, int n_embd, int k_used) {

    extern __shared__ uint8_t smem_raw[];
    const int tot_blks = k_used * ff_blks;
    const int stride   = tot_blks | 1; // odd int4 stride -> 0 SMEM bank conflicts on BOTH store & load!
    auto * s_a     = reinterpret_cast<int4 *>(smem_raw);
    auto * s_ebase = reinterpret_cast<size_t *>(s_a + 4 * stride);
    auto * s_dx    = reinterpret_cast<float *>(s_ebase + k_used);
    auto * s_dy    = reinterpret_cast<float *>(s_dx + tot_blks);
    auto * s_slot  = reinterpret_cast<uint16_t *>(s_dy + tot_blks);
    auto * s_b     = reinterpret_cast<uint16_t *>(s_slot + tot_blks);

    const int t    = blockIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int lane = threadIdx.x;
    const size_t exp_stride = static_cast<size_t>(n_embd) * ff_blks;

    const int4 *   src_a  = act_h2 + static_cast<size_t>(t) * tot_blks * 4;
    const float2 * src_ds = act_ds + static_cast<size_t>(t) * tot_blks;
    for (int i = tid; i < tot_blks * 4; i += nthr) {
        s_a[(i & 3) * stride + (i >> 2)] = __ldg(&src_a[i]);
    }
    for (int i = tid; i < tot_blks; i += nthr) {
        const int slot = i / ff_blks;
        const int b    = i - slot * ff_blks;
        const float2 dsv = __ldg(&src_ds[i]);
        const float  ew  = __ldg(&eff_w[t * k_used + slot]);
        s_dx[i]   = dsv.x * ew;
        s_dy[i]   = dsv.y;
        s_slot[i] = static_cast<uint16_t>(slot);
        s_b[i]    = static_cast<uint16_t>(b);
    }
    if (tid < k_used) {
        s_ebase[tid] = static_cast<size_t>(top_ids[t * k_used + tid]) * exp_stride;
    }
    __syncthreads();

    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    const int row1 = row0 + 1;
    const bool has_r0 = (row0 < n_embd);
    const bool has_r1 = (row1 < n_embd);
    if (!has_r0) return;

    const size_t r0_row = static_cast<size_t>(row0) * ff_blks;
    const size_t r1_row = r0_row + ff_blks;
    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int idx = lane; idx < tot_blks; idx += 32) {
        const int slot = s_slot[idx];
        const int b    = s_b[idx];
        const size_t ebase  = s_ebase[slot] + b;
        const size_t r0_off = ebase + r0_row;
        const size_t r1_off = ebase + r1_row;
        const float dx = s_dx[idx];
        const float dy = s_dy[idx];
#if __CUDA_ARCH__ >= 600
        const int4 al0 = s_a[0 * stride + idx], ah0 = s_a[2 * stride + idx];
        const int4 al1 = s_a[1 * stride + idx], ah1 = s_a[3 * stride + idx];
        const auto * p_al0 = reinterpret_cast<const __half2 *>(&al0);
        const auto * p_ah0 = reinterpret_cast<const __half2 *>(&ah0);
        const auto * p_al1 = reinterpret_cast<const __half2 *>(&al1);
        const auto * p_ah1 = reinterpret_cast<const __half2 *>(&ah1);

        const int4 w4_0 = __ldg(&dn_q[r0_off]);
        const uint16_t ws_0 = __ldg(&dn_s[r0_off]);
        const int4 w4_1 = has_r1 ? __ldg(&dn_q[r1_off]) : make_int4(0, 0, 0, 0);
        const uint16_t ws_1 = has_r1 ? __ldg(&dn_s[r1_off]) : 0;
        total0 += g4_q4_0_dot_h2(w4_0, ws_0, p_al0, p_ah0, p_al1, p_ah1, dx, dy);
        if (has_r1) total1 += g4_q4_0_dot_h2(w4_1, ws_1, p_al0, p_ah0, p_al1, p_ah1, dx, dy);
#else
        const int4 av[4] = { s_a[0 * stride + idx], s_a[1 * stride + idx], s_a[2 * stride + idx], s_a[3 * stride + idx] };
        const __half2 * sa = reinterpret_cast<const __half2 *>(av);
        auto dot_blk = [&](const int4 & w4, uint16_t wd_bits) -> float {
            __half wd_h;
            *reinterpret_cast<uint16_t *>(&wd_h) = wd_bits;
            const uint32_t ws[4] = {
                static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
            };
            float bsum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = ws[k];
                const float2 xl0 = __half22float2(sa[k * 2 + 0]);
                const float2 xl1 = __half22float2(sa[k * 2 + 1]);
                const float2 xh0 = __half22float2(sa[k * 2 + 8]);
                const float2 xh1 = __half22float2(sa[k * 2 + 9]);
                bsum += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                bsum += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                bsum += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                bsum += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                bsum += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                bsum += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                bsum += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                bsum += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
            }
            return (__half2float(wd_h) * dx) * bsum;
        };
        total0 += dot_blk(__ldg(&dn_q[r0_off]), __ldg(&dn_s[r0_off]));
        if (has_r1) total1 += dot_blk(__ldg(&dn_q[r1_off]), __ldg(&dn_s[r1_off]));
#endif
    }

    total0 = g4_warp_sum(total0);
    if (has_r1) total1 = g4_warp_sum(total1);
    if (lane == 0) {
        out[static_cast<size_t>(t) * n_embd + row0] = total0;
        if (has_r1) out[static_cast<size_t>(t) * n_embd + row1] = total1;
    }
}

// Helper kernels for high-throughput sm_60 cublasHgemm MoE prefill (T >= 32)
__global__ void g4_moe_gather_x_f16_kernel(
    const float *   __restrict__ x,            // [T, K]
    const int32_t * __restrict__ sorted_pairs, // [total_pairs]
    __half *        __restrict__ x_sorted_f16, // [total_pairs, K]
    int K, int total_pairs) {

    const int p = blockIdx.y;
    if (p >= total_pairs) return;
    const int tok = sorted_pairs[p] >> 4;
    const int i4  = blockIdx.x * blockDim.x + threadIdx.x;
    const int K4  = K >> 2;
    if (i4 >= K4) return;
    const float4 v = __ldg(&reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok) * K)[i4]);
    __half2 * dst = reinterpret_cast<__half2 *>(x_sorted_f16 + static_cast<size_t>(p) * K);
    dst[i4 * 2 + 0] = __floats2half2_rn(v.x, v.y);
    dst[i4 * 2 + 1] = __floats2half2_rn(v.z, v.w);
}

// Batched Q4_0 SoA -> FP16 dequant for a list of active expert IDs (4 threads/block, 100% coalesced int4 stores!)
// Each 256-thread CTA dequantizes 64 Q4_0 blocks (= 2048 FP16 elements = 4 KB) with native sm_60 FP16x2 FMA.
__global__ void g4_moe_dequant_q4_0_batch_f16_kernel(
    const uint2 *    __restrict__ W_qs_u2,  // [n_expert * exp_blocks * 2] (8 bytes = half of Q4_0 block)
    const uint16_t * __restrict__ W_sc,     // [n_expert * exp_blocks]
    const int32_t *  __restrict__ batch_eids,
    int4 *           __restrict__ out_i4,   // [n_batch * exp_blocks * 4] (16 bytes = 8 FP16 elements)
    int64_t exp_blocks, int n_batch) {

    const int64_t tid  = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t gblk = tid >> 2;
    const int     q    = static_cast<int>(tid & 3); // 0: lo[0..7], 1: lo[8..15], 2: hi[16..23], 3: hi[24..31]
    const int64_t tot  = exp_blocks * n_batch;
    if (gblk >= tot) return;
    const int bi     = static_cast<int>(gblk / exp_blocks);
    const int64_t lb = gblk - static_cast<int64_t>(bi) * exp_blocks;
    const int eid    = batch_eids[bi];
    const int64_t sb = static_cast<int64_t>(eid) * exp_blocks + lb;

    const uint2 w2 = __ldg(&W_qs_u2[sb * 2 + (q & 1)]);
    __half dh;
    *reinterpret_cast<uint16_t *>(&dh) = __ldg(&W_sc[sb]);

    int4 out_val;
    auto * h2 = reinterpret_cast<__half2 *>(&out_val);
#if __CUDA_ARCH__ >= 600
    const float d = __half2float(dh);
    const __half2 d16  = __floats2half2_rn(16.0f * d, 16.0f * d);
    const __half2 dm24 = __floats2half2_rn(-24.0f * d, -24.0f * d);
    if ((q & 2) == 0) {
        const uint32_t p0 = ((w2.x <<  6) & 0x03C0u) | ((w2.x << 14) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p1 = ((w2.x >> 10) & 0x03C0u) | ((w2.x >>  2) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p2 = ((w2.y <<  6) & 0x03C0u) | ((w2.y << 14) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p3 = ((w2.y >> 10) & 0x03C0u) | ((w2.y >>  2) & 0x03C00000u) | 0x3C003C00u;
        h2[0] = __hfma2(g4_u32_to_h2(p0), d16, dm24);
        h2[1] = __hfma2(g4_u32_to_h2(p1), d16, dm24);
        h2[2] = __hfma2(g4_u32_to_h2(p2), d16, dm24);
        h2[3] = __hfma2(g4_u32_to_h2(p3), d16, dm24);
    } else {
        const uint32_t p0 = ((w2.x <<  2) & 0x03C0u) | ((w2.x << 10) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p1 = ((w2.x >> 14) & 0x03C0u) | ((w2.x >>  6) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p2 = ((w2.y <<  2) & 0x03C0u) | ((w2.y << 10) & 0x03C00000u) | 0x3C003C00u;
        const uint32_t p3 = ((w2.y >> 14) & 0x03C0u) | ((w2.y >>  6) & 0x03C00000u) | 0x3C003C00u;
        h2[0] = __hfma2(g4_u32_to_h2(p0), d16, dm24);
        h2[1] = __hfma2(g4_u32_to_h2(p1), d16, dm24);
        h2[2] = __hfma2(g4_u32_to_h2(p2), d16, dm24);
        h2[3] = __hfma2(g4_u32_to_h2(p3), d16, dm24);
    }
#else
    const float d = __half2float(dh);
    const int sh = (q & 2) ? 4 : 0;
    h2[0] = __floats2half2_rn((static_cast<float>((w2.x >> ( 0 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.x >> ( 8 + sh)) & 0xFu) - 8.0f) * d);
    h2[1] = __floats2half2_rn((static_cast<float>((w2.x >> (16 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.x >> (24 + sh)) & 0xFu) - 8.0f) * d);
    h2[2] = __floats2half2_rn((static_cast<float>((w2.y >> ( 0 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.y >> ( 8 + sh)) & 0xFu) - 8.0f) * d);
    h2[3] = __floats2half2_rn((static_cast<float>((w2.y >> (16 + sh)) & 0xFu) - 8.0f) * d,
                              (static_cast<float>((w2.y >> (24 + sh)) & 0xFu) - 8.0f) * d);
#endif
    out_i4[tid] = out_val;
}

// Fused GeGLU on packed FP16 [total_pairs, 2*ff] -> [total_pairs, ff]
__global__ void g4_moe_geglu_f16_pairs_kernel(
    const __half * __restrict__ gu_f16, // [total_pairs, 2*ff]
    __half *       __restrict__ a_f16,  // [total_pairs, ff]
    int ff, int total_pairs) {

    const int p  = blockIdx.y;
    const int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ff2 = ff >> 1;
    if (p >= total_pairs || i2 >= ff2) return;
    const __half2 * g_ptr = reinterpret_cast<const __half2 *>(gu_f16 + static_cast<size_t>(p) * (2 * ff));
    const __half2 * u_ptr = g_ptr + ff2;
    const float2 g = __half22float2(g_ptr[i2]);
    const float2 u = __half22float2(u_ptr[i2]);
    reinterpret_cast<__half2 *>(a_f16 + static_cast<size_t>(p) * ff)[i2] =
        __floats2half2_rn(g4_gelu_tanh(g.x) * u.x, g4_gelu_tanh(g.y) * u.y);
}

// Scatter-reduce sorted FP16 expert outputs [total_pairs, K] -> F32 d_out[T, K]
__global__ void g4_moe_scatter_f16_to_slots_kernel(
    const __half *  __restrict__ d_sorted_f16, // [total_pairs, K]
    const int32_t * __restrict__ sorted_pairs, // [total_pairs]
    const float *   __restrict__ eff_w,        // [T * k_used]
    float *         __restrict__ down_slots,   // [T * k_used, K]
    int K, int k_used, int total_pairs) {

    const int p  = blockIdx.y;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int K4 = K >> 2;
    if (p >= total_pairs || i4 >= K4) return;
    const int pair = sorted_pairs[p];
    const int tok  = pair >> 4;
    const int slot = pair & 15;
    const int ts   = tok * k_used + slot;
    const float w  = __ldg(&eff_w[ts]);
    const __half2 * src = reinterpret_cast<const __half2 *>(d_sorted_f16 + static_cast<size_t>(p) * K) + i4 * 2;
    const float2 v0 = __half22float2(src[0]);
    const float2 v1 = __half22float2(src[1]);
    reinterpret_cast<float4 *>(down_slots + static_cast<size_t>(ts) * K)[i4] =
        make_float4(v0.x * w, v0.y * w, v1.x * w, v1.y * w);
}

// Zero-scratch fallback scatter-add when down_slots doesn't fit in scratch_bytes
__global__ void g4_moe_scatter_add_f16_kernel(
    const __half *  __restrict__ d_sorted_f16, // [total_pairs, K]
    const int32_t * __restrict__ sorted_pairs, // [total_pairs]
    const float *   __restrict__ eff_w,        // [T * k_used]
    float *         __restrict__ d_out,        // [T, K] (pre-zeroed)
    int K, int k_used, int total_pairs) {

    const int p  = blockIdx.y;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int K4 = K >> 2;
    if (p >= total_pairs || i4 >= K4) return;
    const int pair = sorted_pairs[p];
    const int tok  = pair >> 4;
    const int slot = pair & 15;
    const int ts   = tok * k_used + slot;
    const float w  = __ldg(&eff_w[ts]);
    const __half2 * src = reinterpret_cast<const __half2 *>(d_sorted_f16 + static_cast<size_t>(p) * K) + i4 * 2;
    const float2 v0 = __half22float2(src[0]);
    const float2 v1 = __half22float2(src[1]);
    float * dst = d_out + static_cast<size_t>(tok) * K + i4 * 4;
    atomicAdd(&dst[0], v0.x * w);
    atomicAdd(&dst[1], v0.y * w);
    atomicAdd(&dst[2], v1.x * w);
    atomicAdd(&dst[3], v1.y * w);
}

// Decode (T < 16) on sm_61+: Hardware dp4a_s32 SoA Q4_0 MoE Gate+Up+GeGLU
__global__ void g4_moe_gate_up_geglu_decode_q4_0_dp4a_kernel(
    const int4 *          __restrict__ g_q,
    const uint16_t *      __restrict__ g_s,
    const int4 *          __restrict__ u_q,
    const uint16_t *      __restrict__ u_s,
    const BlockQ8_1_Act * __restrict__ x_q8,
    const int32_t *       __restrict__ top_ids,
    float *               __restrict__ act,
    int K_blocks, int ff, int k_used, size_t exp_sc_stride, size_t u_extra) {

    extern __shared__ BlockQ8_1_Act s_x[];
    const int t    = blockIdx.z;
    const int slot = blockIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int n_i4 = (K_blocks * static_cast<int>(sizeof(BlockQ8_1_Act))) / 16;
    const int4 * src = reinterpret_cast<const int4 *>(x_q8 + static_cast<size_t>(t) * K_blocks);
    int4 *       dst = reinterpret_cast<int4 *>(s_x);
    for (int i = tid; i < n_i4; i += nthr) dst[i] = src[i];
    __syncthreads();

    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff) return;
    const int lane = threadIdx.x;
    const int eid  = top_ids[t * k_used + slot];
    const size_t g_off = static_cast<size_t>(eid) * exp_sc_stride + static_cast<size_t>(row) * K_blocks;
    const size_t u_off = g_off + u_extra;

    float ag = 0.0f, au = 0.0f;
    for (int b = lane; b < K_blocks; b += 32) {
        const int4 xlo = reinterpret_cast<const int4 *>(s_x[b].qs)[0];
        const int4 xhi = reinterpret_cast<const int4 *>(s_x[b].qs)[1];
        const int  s8  = 8 * (s_x[b].s0 + s_x[b].s1);
        const float xd = s_x[b].d;
        auto q4_dot = [&](const int4 & w4) -> int {
            int s = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.x) & 0x0F0F0F0Fu), xlo.x, 0);
            s     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.y) & 0x0F0F0F0Fu), xlo.y, s);
            s     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.z) & 0x0F0F0F0Fu), xlo.z, s);
            s     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.w) & 0x0F0F0F0Fu), xlo.w, s);
            s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.x) >> 4) & 0x0F0F0F0Fu), xhi.x, s);
            s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.y) >> 4) & 0x0F0F0F0Fu), xhi.y, s);
            s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.z) >> 4) & 0x0F0F0F0Fu), xhi.z, s);
            s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.w) >> 4) & 0x0F0F0F0Fu), xhi.w, s);
            return s - s8;
        };
        ag += (g4_half_bits_to_f32(__ldg(&g_s[g_off + b])) * xd) * static_cast<float>(q4_dot(__ldg(&g_q[g_off + b])));
        au += (g4_half_bits_to_f32(__ldg(&u_s[u_off + b])) * xd) * static_cast<float>(q4_dot(__ldg(&u_q[u_off + b])));
    }
    ag = g4_warp_sum(ag);
    au = g4_warp_sum(au);
    if (lane == 0) act[(static_cast<size_t>(t) * k_used + slot) * ff + row] = g4_gelu_tanh(ag) * au;
}

__global__ void g4_moe_down_decode_q4_0_dp4a_kernel(
    const int4 *          __restrict__ dn_q,
    const uint16_t *      __restrict__ dn_s,
    const BlockQ8_1_Act * __restrict__ act_q8,
    const int32_t *       __restrict__ top_ids,
    const float *         __restrict__ eff_w,
    float *               __restrict__ out,
    int ff_blks, int n_embd, int k_used) {

    extern __shared__ BlockQ8_1_Act s_a[];
    const int t    = blockIdx.y;
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int nthr = blockDim.y * 32;
    const int lane = threadIdx.x;
    const int n_i4 = (ff_blks * static_cast<int>(sizeof(BlockQ8_1_Act))) / 16;

    float total = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const int4 * src = reinterpret_cast<const int4 *>(act_q8 + (static_cast<size_t>(t) * k_used + slot) * ff_blks);
        int4 *       dst = reinterpret_cast<int4 *>(s_a);
        for (int i = tid; i < n_i4; i += nthr) dst[i] = src[i];
        __syncthreads();

        if (row < n_embd) {
            const int   eid = top_ids[t * k_used + slot];
            const float ew  = eff_w  [t * k_used + slot];
            const size_t row_off = (static_cast<size_t>(eid) * n_embd + row) * ff_blks;
            float acc = 0.0f;
            for (int b = lane; b < ff_blks; b += 32) {
                const int4 w4  = __ldg(&dn_q[row_off + b]);
                const int4 alo = reinterpret_cast<const int4 *>(s_a[b].qs)[0];
                const int4 ahi = reinterpret_cast<const int4 *>(s_a[b].qs)[1];
                int s = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.x) & 0x0F0F0F0Fu), alo.x, 0);
                s     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.y) & 0x0F0F0F0Fu), alo.y, s);
                s     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.z) & 0x0F0F0F0Fu), alo.z, s);
                s     = dp4a_s32(static_cast<int>(static_cast<uint32_t>(w4.w) & 0x0F0F0F0Fu), alo.w, s);
                s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.x) >> 4) & 0x0F0F0F0Fu), ahi.x, s);
                s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.y) >> 4) & 0x0F0F0F0Fu), ahi.y, s);
                s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.z) >> 4) & 0x0F0F0F0Fu), ahi.z, s);
                s     = dp4a_s32(static_cast<int>((static_cast<uint32_t>(w4.w) >> 4) & 0x0F0F0F0Fu), ahi.w, s);
                s    -= 8 * (s_a[b].s0 + s_a[b].s1);
                acc  += (g4_half_bits_to_f32(__ldg(&dn_s[row_off + b])) * s_a[b].d) * static_cast<float>(s);
            }
            total += ew * g4_warp_sum(acc);
        }
        __syncthreads();
    }
    if (row < n_embd && lane == 0) out[static_cast<size_t>(t) * n_embd + row] = total;
}

// Prefill (T >= 16) on sm_60: Grouped K-Tiled Q4_0 SoA Gate+Up+GeGLU (ZERO __hsub2, 0-conflict LDS.128, BT=16!)
template <int BT, int KT>
__global__ __launch_bounds__(128, 6) void g4_moe_gate_up_grouped_q4_0_sm60_h2_kernel(
    const int4 *       __restrict__ g_q,
    const uint16_t *   __restrict__ g_s,
    const int4 *       __restrict__ u_q,
    const uint16_t *   __restrict__ u_s,
    const int4 *       __restrict__ x_h2, // [T, K_blocks * 4]
    const float2 *     __restrict__ x_ds, // [T, K_blocks]
    const G4TileDesc * __restrict__ tiles,
    const int32_t *    __restrict__ n_tiles_ptr,
    const int32_t *    __restrict__ sorted_pairs,
    float *            __restrict__ act,
    int K_blocks, int ff, int k_used, size_t exp_sc_stride, size_t u_extra) {

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const G4TileDesc td = tiles[tile_idx];
    const int eid   = td.eid;
    const int start = td.start;
    const int end   = td.start + td.count;

    constexpr int BK_STRIDE = BT * 4 + 1; // +1 int4 padding -> 0 SMEM bank conflicts across sub=0..3!
    extern __shared__ uint8_t smem_raw[];
    __shared__ int32_t s_pairs[BT];
    auto * s_xq = reinterpret_cast<int4 *>(smem_raw); // [KT][BK_STRIDE]
    auto * s_xd = reinterpret_cast<float2 *>(s_xq + KT * BK_STRIDE); // [KT][BT]

    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    // 4 threads per output row -> 32 rows per 128-thread CTA
    const int row  = blockIdx.x * (nthr >> 2) + (tid >> 2);
    const int sub  = tid & 3; // 0..3

    const size_t g_off = static_cast<size_t>(eid) * exp_sc_stride + static_cast<size_t>(row) * K_blocks;
    const size_t u_off = g_off + u_extra;

    for (int base_i = start; base_i < end; base_i += BT) {
        const int n_tile = (base_i + BT < end) ? BT : (end - base_i);
        if (tid < n_tile) s_pairs[tid] = sorted_pairs[base_i + tid];
        __syncthreads();

        float ag[BT], au[BT];
        #pragma unroll
        for (int j = 0; j < BT; ++j) { ag[j] = 0.0f; au[j] = 0.0f; }

        for (int k0 = 0; k0 < K_blocks; k0 += KT) {
            const int kc = (k0 + KT < K_blocks) ? KT : (K_blocks - k0);
            const int tot_i4 = kc * BT * 4;
            for (int idx = tid; idx < tot_i4; idx += nthr) {
                const int c   = idx & 3;
                const int rem = idx >> 2;
                const int j   = rem % BT;
                const int bk  = rem / BT;
                int4 v = make_int4(0, 0, 0, 0);
                if (j < n_tile) {
                    const int tok = s_pairs[j] >> 4;
                    v = __ldg(&x_h2[(static_cast<size_t>(tok) * K_blocks + k0 + bk) * 4 + c]);
                }
                s_xq[bk * BK_STRIDE + j * 4 + c] = v;
            }
            const int tot_d = kc * BT;
            for (int idx = tid; idx < tot_d; idx += nthr) {
                const int j  = idx % BT;
                const int bk = idx / BT;
                s_xd[idx] = (j < n_tile) ? __ldg(&x_ds[static_cast<size_t>(s_pairs[j] >> 4) * K_blocks + k0 + bk])
                                         : make_float2(0.0f, 0.0f);
            }
            __syncthreads();

            if (row < ff) {
                for (int bk = sub; bk < kc; bk += 4) {
                    const int b = k0 + bk;
                    const int4 *   xk = s_xq + bk * BK_STRIDE;
                    const float2 * dk = s_xd + bk * BT;
#if __CUDA_ARCH__ >= 600
                    // Unpack 16 raw half2 (1 + q/16) ONCE per weight (ZERO __hsub2!), reuse across all BT tokens!
                    auto accum_weight = [&](const int4 & w4, float wd, float acc[BT]) {
                        __half2 hw[16];
                        const uint32_t ws[4] = {
                            static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                            static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                        };
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t w = ws[k];
                            hw[k * 2 + 0] = g4_u32_to_h2(g4_lop3_and_or(w << 6, 0x03C003C0u, 0x3C003C00u));
                            hw[k * 2 + 1] = g4_u32_to_h2(g4_lop3_and_or(w >> 2, 0x03C003C0u, 0x3C003C00u));
                            hw[k * 2 + 8] = g4_u32_to_h2(g4_lop3_and_or(w << 2, 0x03C003C0u, 0x3C003C00u));
                            hw[k * 2 + 9] = g4_u32_to_h2(g4_lop3_and_or(w >> 6, 0x03C003C0u, 0x3C003C00u));
                        }
                        #pragma unroll
                        for (int j = 0; j < BT; ++j) {
                            const int4 x0 = xk[j * 4 + 0];
                            const int4 x1 = xk[j * 4 + 1];
                            const int4 x2 = xk[j * 4 + 2];
                            const int4 x3 = xk[j * 4 + 3];
                            const auto * h0 = reinterpret_cast<const __half2 *>(&x0);
                            const auto * h1 = reinterpret_cast<const __half2 *>(&x1);
                            const auto * h2 = reinterpret_cast<const __half2 *>(&x2);
                            const auto * h3 = reinterpret_cast<const __half2 *>(&x3);
                            __half2 s0 = __hmul2(hw[0], h0[0]);
                            __half2 s1 = __hmul2(hw[1], h0[1]);
                            s0 = __hfma2(hw[2],  h0[2], s0); s1 = __hfma2(hw[3],  h0[3], s1);
                            s0 = __hfma2(hw[4],  h1[0], s0); s1 = __hfma2(hw[5],  h1[1], s1);
                            s0 = __hfma2(hw[6],  h1[2], s0); s1 = __hfma2(hw[7],  h1[3], s1);
                            s0 = __hfma2(hw[8],  h2[0], s0); s1 = __hfma2(hw[9],  h2[1], s1);
                            s0 = __hfma2(hw[10], h2[2], s0); s1 = __hfma2(hw[11], h2[3], s1);
                            s0 = __hfma2(hw[12], h3[0], s0); s1 = __hfma2(hw[13], h3[1], s1);
                            s0 = __hfma2(hw[14], h3[2], s0); s1 = __hfma2(hw[15], h3[3], s1);
                            const __half2 st = __hadd2(s0, s1);
                            const float2 dj = dk[j];
                            acc[j] += (wd * dj.x) * ((__low2float(st) + __high2float(st)) - dj.y);
                        }
                    };
                    accum_weight(__ldg(&g_q[g_off + b]), g4_half_bits_to_f32(__ldg(&g_s[g_off + b])), ag);
                    accum_weight(__ldg(&u_q[u_off + b]), g4_half_bits_to_f32(__ldg(&u_s[u_off + b])), au);
#else
                    const int4 gw = __ldg(&g_q[g_off + b]);
                    const int4 uw = __ldg(&u_q[u_off + b]);
                    const float gd = g4_half_bits_to_f32(__ldg(&g_s[g_off + b]));
                    const float ud = g4_half_bits_to_f32(__ldg(&u_s[u_off + b]));
                    auto dot_fb = [&](const int4 & w4, const __half2 * xh) -> float {
                        const uint32_t ws[4] = {
                            static_cast<uint32_t>(w4.x), static_cast<uint32_t>(w4.y),
                            static_cast<uint32_t>(w4.z), static_cast<uint32_t>(w4.w)
                        };
                        float bs = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t w = ws[k];
                            const float2 xl0 = __half22float2(xh[k * 2 + 0]);
                            const float2 xl1 = __half22float2(xh[k * 2 + 1]);
                            const float2 xh0 = __half22float2(xh[k * 2 + 8]);
                            const float2 xh1 = __half22float2(xh[k * 2 + 9]);
                            bs += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                            bs += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                            bs += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                            bs += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                            bs += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                            bs += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                            bs += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                            bs += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
                        }
                        return bs;
                    };
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const auto * xh = reinterpret_cast<const __half2 *>(xk + j * 4);
                        const float dj = dk[j].x;
                        ag[j] += (gd * dj) * dot_fb(gw, xh);
                        au[j] += (ud * dj) * dot_fb(uw, xh);
                    }
#endif
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < BT; ++j) {
            float gv = ag[j], uv = au[j];
            gv += __shfl_xor_sync(0xffffffffu, gv, 2, 4);
            uv += __shfl_xor_sync(0xffffffffu, uv, 2, 4);
            gv += __shfl_xor_sync(0xffffffffu, gv, 1, 4);
            uv += __shfl_xor_sync(0xffffffffu, uv, 1, 4);
            if (row < ff && sub == 0 && j < n_tile) {
                const int pair = s_pairs[j];
                const int tok  = pair >> 4;
                const int slot = pair & 15;
                act[(static_cast<size_t>(tok) * k_used + slot) * ff + row] = g4_gelu_tanh(gv) * uv;
            }
        }
        __syncthreads();
    }
}

template <int BT, int KT>
__global__ __launch_bounds__(128, 8) void g4_moe_down_grouped_q4_0_sm60_h2_kernel(
    const int4 *       __restrict__ dn_q,
    const uint16_t *   __restrict__ dn_s,
    const int4 *       __restrict__ a_h2,
    const float2 *     __restrict__ a_ds,
    const float *      __restrict__ eff_w,
    const G4TileDesc * __restrict__ tiles,
    const int32_t *    __restrict__ n_tiles_ptr,
    const int32_t *    __restrict__ sorted_pairs,
    float *            __restrict__ down_slots,
    int ff_blks, int K, int k_used) {

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const G4TileDesc td = tiles[tile_idx];
    const int eid   = td.eid;
    const int start = td.start;
    const int end   = td.start + td.count;

    constexpr int BK_STRIDE = BT * 4 + 1;
    extern __shared__ uint8_t smem_raw[];
    __shared__ int32_t s_pairs[BT];
    __shared__ float   s_tw[BT];
    auto * s_aq = reinterpret_cast<int4 *>(smem_raw);
    auto * s_ad = reinterpret_cast<float2 *>(s_aq + KT * BK_STRIDE);

    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    const int row  = blockIdx.x * (nthr >> 2) + (tid >> 2);
    const int sub  = tid & 3;

    const size_t d_off = (static_cast<size_t>(eid) * K + row) * ff_blks;

    for (int base_i = start; base_i < end; base_i += BT) {
        const int n_tile = (base_i + BT < end) ? BT : (end - base_i);
        if (tid < n_tile) {
            const int pair = sorted_pairs[base_i + tid];
            s_pairs[tid] = pair;
            const int tok = pair >> 4, slot = pair & 15;
            s_tw[tid] = eff_w[static_cast<size_t>(tok) * k_used + slot];
        }
        __syncthreads();

        float acc[BT];
        #pragma unroll
        for (int j = 0; j < BT; ++j) acc[j] = 0.0f;

        for (int k0 = 0; k0 < ff_blks; k0 += KT) {
            const int kc = (k0 + KT < ff_blks) ? KT : (ff_blks - k0);
            const int tot_i4 = kc * BT * 4;
            for (int idx = tid; idx < tot_i4; idx += nthr) {
                const int c   = idx & 3;
                const int rem = idx >> 2;
                const int j   = rem % BT;
                const int bk  = rem / BT;
                int4 v = make_int4(0, 0, 0, 0);
                if (j < n_tile) {
                    const int pair = s_pairs[j];
                    const int tok = pair >> 4, slot = pair & 15;
                    v = __ldg(&a_h2[((static_cast<size_t>(tok) * k_used + slot) * ff_blks + k0 + bk) * 4 + c]);
                }
                s_aq[bk * BK_STRIDE + j * 4 + c] = v;
            }
            const int tot_d = kc * BT;
            for (int idx = tid; idx < tot_d; idx += nthr) {
                const int j  = idx % BT;
                const int bk = idx / BT;
                if (j < n_tile) {
                    const int pair = s_pairs[j];
                    const int tok = pair >> 4, slot = pair & 15;
                    s_ad[idx] = __ldg(&a_ds[(static_cast<size_t>(tok) * k_used + slot) * ff_blks + k0 + bk]);
                } else {
                    s_ad[idx] = make_float2(0.0f, 0.0f);
                }
            }
            __syncthreads();

            if (row < K) {
                for (int bk = sub; bk < kc; bk += 4) {
                    const int b = k0 + bk;
                    const int4 dw = __ldg(&dn_q[d_off + b]);
                    const float dd = g4_half_bits_to_f32(__ldg(&dn_s[d_off + b]));
                    const int4 *   ak = s_aq + bk * BK_STRIDE;
                    const float2 * dk = s_ad + bk * BT;
#if __CUDA_ARCH__ >= 600
                    __half2 dh[16];
                    const uint32_t ws[4] = {
                        static_cast<uint32_t>(dw.x), static_cast<uint32_t>(dw.y),
                        static_cast<uint32_t>(dw.z), static_cast<uint32_t>(dw.w)
                    };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t w = ws[k];
                        dh[k * 2 + 0] = g4_u32_to_h2(g4_lop3_and_or(w << 6, 0x03C003C0u, 0x3C003C00u));
                        dh[k * 2 + 1] = g4_u32_to_h2(g4_lop3_and_or(w >> 2, 0x03C003C0u, 0x3C003C00u));
                        dh[k * 2 + 8] = g4_u32_to_h2(g4_lop3_and_or(w << 2, 0x03C003C0u, 0x3C003C00u));
                        dh[k * 2 + 9] = g4_u32_to_h2(g4_lop3_and_or(w >> 6, 0x03C003C0u, 0x3C003C00u));
                    }
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const int4 a0 = ak[j * 4 + 0];
                        const int4 a1 = ak[j * 4 + 1];
                        const int4 a2 = ak[j * 4 + 2];
                        const int4 a3 = ak[j * 4 + 3];
                        const auto * h0 = reinterpret_cast<const __half2 *>(&a0);
                        const auto * h1 = reinterpret_cast<const __half2 *>(&a1);
                        const auto * h2 = reinterpret_cast<const __half2 *>(&a2);
                        const auto * h3 = reinterpret_cast<const __half2 *>(&a3);
                        __half2 s0 = __hmul2(dh[0], h0[0]);
                        __half2 s1 = __hmul2(dh[1], h0[1]);
                        s0 = __hfma2(dh[2],  h0[2], s0); s1 = __hfma2(dh[3],  h0[3], s1);
                        s0 = __hfma2(dh[4],  h1[0], s0); s1 = __hfma2(dh[5],  h1[1], s1);
                        s0 = __hfma2(dh[6],  h1[2], s0); s1 = __hfma2(dh[7],  h1[3], s1);
                        s0 = __hfma2(dh[8],  h2[0], s0); s1 = __hfma2(dh[9],  h2[1], s1);
                        s0 = __hfma2(dh[10], h2[2], s0); s1 = __hfma2(dh[11], h2[3], s1);
                        s0 = __hfma2(dh[12], h3[0], s0); s1 = __hfma2(dh[13], h3[1], s1);
                        s0 = __hfma2(dh[14], h3[2], s0); s1 = __hfma2(dh[15], h3[3], s1);
                        const __half2 st = __hadd2(s0, s1);
                        const float2 dj = dk[j];
                        acc[j] += (dd * dj.x) * ((__low2float(st) + __high2float(st)) - dj.y);
                    }
#else
                    const uint32_t ws[4] = {
                        static_cast<uint32_t>(dw.x), static_cast<uint32_t>(dw.y),
                        static_cast<uint32_t>(dw.z), static_cast<uint32_t>(dw.w)
                    };
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const auto * ah = reinterpret_cast<const __half2 *>(ak + j * 4);
                        float bs = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t w = ws[k];
                            const float2 xl0 = __half22float2(ah[k * 2 + 0]);
                            const float2 xl1 = __half22float2(ah[k * 2 + 1]);
                            const float2 xh0 = __half22float2(ah[k * 2 + 8]);
                            const float2 xh1 = __half22float2(ah[k * 2 + 9]);
                            bs += (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * 0.0625f * xl0.x;
                            bs += (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * 0.0625f * xl0.y;
                            bs += (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * 0.0625f * xl1.x;
                            bs += (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * 0.0625f * xl1.y;
                            bs += (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * 0.0625f * xh0.x;
                            bs += (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * 0.0625f * xh0.y;
                            bs += (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * 0.0625f * xh1.x;
                            bs += (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * 0.0625f * xh1.y;
                        }
                        acc[j] += (dd * dk[j].x) * bs;
                    }
#endif
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < BT; ++j) {
            float v = acc[j];
            v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
            if (row < K && sub == 0 && j < n_tile) {
                const int pair = s_pairs[j];
                const int tok = pair >> 4, slot = pair & 15;
                down_slots[(static_cast<size_t>(tok) * k_used + slot) * K + row] = s_tw[j] * v;
            }
        }
        __syncthreads();
    }
}

// Prefill (T >= 16) on sm_61+: Grouped K-Tiled Q4_0 SoA dp4a MoE
template <int BT, int KT>
__global__ void g4_moe_gate_up_grouped_q4_0_dp4a_kernel(
    const int4 *          __restrict__ g_q,
    const uint16_t *      __restrict__ g_s,
    const int4 *          __restrict__ u_q,
    const uint16_t *      __restrict__ u_s,
    const BlockQ8_1_Act * __restrict__ x_q8,
    const G4TileDesc *    __restrict__ tiles,
    const int32_t *       __restrict__ n_tiles_ptr,
    const int32_t *       __restrict__ sorted_pairs,
    float *               __restrict__ act,
    int K_blocks, int ff, int k_used, size_t exp_sc_stride, size_t u_extra) {

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const G4TileDesc td = tiles[tile_idx];
    const int eid   = td.eid;
    const int start = td.start;
    const int end   = td.start + td.count;

    extern __shared__ uint8_t smem_raw[];
    __shared__ int32_t s_pairs[BT];
    auto * s_xq = reinterpret_cast<int4 *>(smem_raw);
    auto * s_xd = reinterpret_cast<float *>(s_xq + KT * BT * 2);
    auto * s_xs = reinterpret_cast<int32_t *>(s_xd + KT * BT);

    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    const int row  = blockIdx.x * (nthr >> 2) + (tid >> 2);
    const int sub  = tid & 3;
    const size_t g_off = static_cast<size_t>(eid) * exp_sc_stride + static_cast<size_t>(row) * K_blocks;
    const size_t u_off = g_off + u_extra;

    for (int base_i = start; base_i < end; base_i += BT) {
        const int n_tile = (base_i + BT < end) ? BT : (end - base_i);
        if (tid < n_tile) s_pairs[tid] = sorted_pairs[base_i + tid];
        __syncthreads();

        float ag[BT], au[BT];
        #pragma unroll
        for (int j = 0; j < BT; ++j) { ag[j] = 0.0f; au[j] = 0.0f; }

        for (int k0 = 0; k0 < K_blocks; k0 += KT) {
            const int kc = (k0 + KT < K_blocks) ? KT : (K_blocks - k0);
            const int tot_i4 = kc * BT * 2;
            for (int idx = tid; idx < tot_i4; idx += nthr) {
                const int c   = idx & 1;
                const int rem = idx >> 1;
                const int j   = rem % BT;
                const int bk  = rem / BT;
                if (j < n_tile) {
                    const int tok = s_pairs[j] >> 4;
                    s_xq[idx] = reinterpret_cast<const int4 *>(x_q8[static_cast<size_t>(tok) * K_blocks + k0 + bk].qs)[c];
                } else {
                    s_xq[idx] = make_int4(0, 0, 0, 0);
                }
            }
            const int tot_d = kc * BT;
            for (int idx = tid; idx < tot_d; idx += nthr) {
                const int j  = idx % BT;
                const int bk = idx / BT;
                if (j < n_tile) {
                    const auto & xb = x_q8[static_cast<size_t>(s_pairs[j] >> 4) * K_blocks + k0 + bk];
                    s_xd[idx] = xb.d;
                    s_xs[idx] = 8 * (xb.s0 + xb.s1);
                } else {
                    s_xd[idx] = 0.0f;
                    s_xs[idx] = 0;
                }
            }
            __syncthreads();

            if (row < ff) {
                for (int bk = sub; bk < kc; bk += 4) {
                    const int b = k0 + bk;
                    const int4 gw = __ldg(&g_q[g_off + b]);
                    const int4 uw = __ldg(&u_q[u_off + b]);
                    const float gd = g4_half_bits_to_f32(__ldg(&g_s[g_off + b]));
                    const float ud = g4_half_bits_to_f32(__ldg(&u_s[u_off + b]));
                    const int4 *    xk = s_xq + bk * BT * 2;
                    const float *   dk = s_xd + bk * BT;
                    const int32_t * sk = s_xs + bk * BT;
                    const int gl0 = static_cast<int>(static_cast<uint32_t>(gw.x) & 0x0F0F0F0Fu);
                    const int gl1 = static_cast<int>(static_cast<uint32_t>(gw.y) & 0x0F0F0F0Fu);
                    const int gl2 = static_cast<int>(static_cast<uint32_t>(gw.z) & 0x0F0F0F0Fu);
                    const int gl3 = static_cast<int>(static_cast<uint32_t>(gw.w) & 0x0F0F0F0Fu);
                    const int gh0 = static_cast<int>((static_cast<uint32_t>(gw.x) >> 4) & 0x0F0F0F0Fu);
                    const int gh1 = static_cast<int>((static_cast<uint32_t>(gw.y) >> 4) & 0x0F0F0F0Fu);
                    const int gh2 = static_cast<int>((static_cast<uint32_t>(gw.z) >> 4) & 0x0F0F0F0Fu);
                    const int gh3 = static_cast<int>((static_cast<uint32_t>(gw.w) >> 4) & 0x0F0F0F0Fu);
                    const int ul0 = static_cast<int>(static_cast<uint32_t>(uw.x) & 0x0F0F0F0Fu);
                    const int ul1 = static_cast<int>(static_cast<uint32_t>(uw.y) & 0x0F0F0F0Fu);
                    const int ul2 = static_cast<int>(static_cast<uint32_t>(uw.z) & 0x0F0F0F0Fu);
                    const int ul3 = static_cast<int>(static_cast<uint32_t>(uw.w) & 0x0F0F0F0Fu);
                    const int uh0 = static_cast<int>((static_cast<uint32_t>(uw.x) >> 4) & 0x0F0F0F0Fu);
                    const int uh1 = static_cast<int>((static_cast<uint32_t>(uw.y) >> 4) & 0x0F0F0F0Fu);
                    const int uh2 = static_cast<int>((static_cast<uint32_t>(uw.z) >> 4) & 0x0F0F0F0Fu);
                    const int uh3 = static_cast<int>((static_cast<uint32_t>(uw.w) >> 4) & 0x0F0F0F0Fu);
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const int4 xlo = xk[j * 2 + 0], xhi = xk[j * 2 + 1];
                        const int s8 = sk[j];
                        int sg = dp4a_s32(gl0, xlo.x, dp4a_s32(gl1, xlo.y, dp4a_s32(gl2, xlo.z, dp4a_s32(gl3, xlo.w, 0))));
                        sg     = dp4a_s32(gh0, xhi.x, dp4a_s32(gh1, xhi.y, dp4a_s32(gh2, xhi.z, dp4a_s32(gh3, xhi.w, sg)))) - s8;
                        int su = dp4a_s32(ul0, xlo.x, dp4a_s32(ul1, xlo.y, dp4a_s32(ul2, xlo.z, dp4a_s32(ul3, xlo.w, 0))));
                        su     = dp4a_s32(uh0, xhi.x, dp4a_s32(uh1, xhi.y, dp4a_s32(uh2, xhi.z, dp4a_s32(uh3, xhi.w, su)))) - s8;
                        const float dj = dk[j];
                        ag[j] += (gd * dj) * static_cast<float>(sg);
                        au[j] += (ud * dj) * static_cast<float>(su);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < BT; ++j) {
            float gv = ag[j], uv = au[j];
            gv += __shfl_xor_sync(0xffffffffu, gv, 2, 4);
            uv += __shfl_xor_sync(0xffffffffu, uv, 2, 4);
            gv += __shfl_xor_sync(0xffffffffu, gv, 1, 4);
            uv += __shfl_xor_sync(0xffffffffu, uv, 1, 4);
            if (row < ff && sub == 0 && j < n_tile) {
                const int pair = s_pairs[j];
                const int tok = pair >> 4, slot = pair & 15;
                act[(static_cast<size_t>(tok) * k_used + slot) * ff + row] = g4_gelu_tanh(gv) * uv;
            }
        }
        __syncthreads();
    }
}

template <int BT, int KT>
__global__ void g4_moe_down_grouped_q4_0_dp4a_kernel(
    const int4 *          __restrict__ dn_q,
    const uint16_t *      __restrict__ dn_s,
    const BlockQ8_1_Act * __restrict__ a_q8,
    const float *         __restrict__ eff_w,
    const G4TileDesc *    __restrict__ tiles,
    const int32_t *       __restrict__ n_tiles_ptr,
    const int32_t *       __restrict__ sorted_pairs,
    float *               __restrict__ down_slots,
    int ff_blks, int K, int k_used) {

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const G4TileDesc td = tiles[tile_idx];
    const int eid   = td.eid;
    const int start = td.start;
    const int end   = td.start + td.count;

    extern __shared__ uint8_t smem_raw[];
    __shared__ int32_t s_pairs[BT];
    __shared__ float   s_tw[BT];
    auto * s_aq = reinterpret_cast<int4 *>(smem_raw);
    auto * s_ad = reinterpret_cast<float *>(s_aq + KT * BT * 2);
    auto * s_as = reinterpret_cast<int32_t *>(s_ad + KT * BT);

    const int tid  = threadIdx.x;
    const int nthr = blockDim.x;
    const int row  = blockIdx.x * (nthr >> 2) + (tid >> 2);
    const int sub  = tid & 3;
    const size_t d_off = (static_cast<size_t>(eid) * K + row) * ff_blks;

    for (int base_i = start; base_i < end; base_i += BT) {
        const int n_tile = (base_i + BT < end) ? BT : (end - base_i);
        if (tid < n_tile) {
            const int pair = sorted_pairs[base_i + tid];
            s_pairs[tid] = pair;
            const int tok = pair >> 4, slot = pair & 15;
            s_tw[tid] = eff_w[static_cast<size_t>(tok) * k_used + slot];
        }
        __syncthreads();

        float acc[BT];
        #pragma unroll
        for (int j = 0; j < BT; ++j) acc[j] = 0.0f;

        for (int k0 = 0; k0 < ff_blks; k0 += KT) {
            const int kc = (k0 + KT < ff_blks) ? KT : (ff_blks - k0);
            const int tot_i4 = kc * BT * 2;
            for (int idx = tid; idx < tot_i4; idx += nthr) {
                const int c   = idx & 1;
                const int rem = idx >> 1;
                const int j   = rem % BT;
                const int bk  = rem / BT;
                if (j < n_tile) {
                    const int pair = s_pairs[j];
                    const int tok = pair >> 4, slot = pair & 15;
                    s_aq[idx] = reinterpret_cast<const int4 *>(
                        a_q8[(static_cast<size_t>(tok) * k_used + slot) * ff_blks + k0 + bk].qs)[c];
                } else {
                    s_aq[idx] = make_int4(0, 0, 0, 0);
                }
            }
            const int tot_d = kc * BT;
            for (int idx = tid; idx < tot_d; idx += nthr) {
                const int j  = idx % BT;
                const int bk = idx / BT;
                if (j < n_tile) {
                    const int pair = s_pairs[j];
                    const int tok = pair >> 4, slot = pair & 15;
                    const auto & ab = a_q8[(static_cast<size_t>(tok) * k_used + slot) * ff_blks + k0 + bk];
                    s_ad[idx] = ab.d;
                    s_as[idx] = 8 * (ab.s0 + ab.s1);
                } else {
                    s_ad[idx] = 0.0f;
                    s_as[idx] = 0;
                }
            }
            __syncthreads();

            if (row < K) {
                for (int bk = sub; bk < kc; bk += 4) {
                    const int b = k0 + bk;
                    const int4 dw = __ldg(&dn_q[d_off + b]);
                    const float dd = g4_half_bits_to_f32(__ldg(&dn_s[d_off + b]));
                    const int4 *    ak = s_aq + bk * BT * 2;
                    const float *   dk = s_ad + bk * BT;
                    const int32_t * sk = s_as + bk * BT;
                    const int dl0 = static_cast<int>(static_cast<uint32_t>(dw.x) & 0x0F0F0F0Fu);
                    const int dl1 = static_cast<int>(static_cast<uint32_t>(dw.y) & 0x0F0F0F0Fu);
                    const int dl2 = static_cast<int>(static_cast<uint32_t>(dw.z) & 0x0F0F0F0Fu);
                    const int dl3 = static_cast<int>(static_cast<uint32_t>(dw.w) & 0x0F0F0F0Fu);
                    const int dh0 = static_cast<int>((static_cast<uint32_t>(dw.x) >> 4) & 0x0F0F0F0Fu);
                    const int dh1 = static_cast<int>((static_cast<uint32_t>(dw.y) >> 4) & 0x0F0F0F0Fu);
                    const int dh2 = static_cast<int>((static_cast<uint32_t>(dw.z) >> 4) & 0x0F0F0F0Fu);
                    const int dh3 = static_cast<int>((static_cast<uint32_t>(dw.w) >> 4) & 0x0F0F0F0Fu);
                    #pragma unroll
                    for (int j = 0; j < BT; ++j) {
                        const int4 alo = ak[j * 2 + 0], ahi = ak[j * 2 + 1];
                        int s = dp4a_s32(dl0, alo.x, dp4a_s32(dl1, alo.y, dp4a_s32(dl2, alo.z, dp4a_s32(dl3, alo.w, 0))));
                        s     = dp4a_s32(dh0, ahi.x, dp4a_s32(dh1, ahi.y, dp4a_s32(dh2, ahi.z, dp4a_s32(dh3, ahi.w, s)))) - sk[j];
                        acc[j] += (dd * dk[j]) * static_cast<float>(s);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < BT; ++j) {
            float v = acc[j];
            v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
            if (row < K && sub == 0 && j < n_tile) {
                const int pair = s_pairs[j];
                const int tok = pair >> 4, slot = pair & 15;
                down_slots[(static_cast<size_t>(tok) * k_used + slot) * K + row] = s_tw[j] * v;
            }
        }
        __syncthreads();
    }
}

__global__ void g4_scale_top_w_inplace_kernel(
    const int32_t * __restrict__ top_ids,
    const float *   __restrict__ exp_scale,
    float *         __restrict__ top_w,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) top_w[i] *= __ldg(&exp_scale[top_ids[i]]);
}

// Fused Softmax + Top-K + Renormalize + down_exps_scale (1 warp per token, n_expert <= 512, k_used <= 16)
__global__ void g4_route_softmax_scale_kernel(
    const float * __restrict__ router,     // [T, n_expert]
    const float * __restrict__ exp_scale,  // [n_expert] or nullptr
    int32_t *     __restrict__ top_ids,    // [T, k_used]
    float *       __restrict__ top_w,      // [T, k_used]
    int n_expert, int k_used) {

    const int t    = blockIdx.x;
    const int lane = threadIdx.x;
    const float * r_t = router + static_cast<size_t>(t) * n_expert;

    __shared__ float   s_val[512];
    __shared__ int32_t s_ids[16];
    __shared__ float   s_w[16];

    float lmax = -FLT_MAX;
    for (int i = lane; i < n_expert; i += 32) {
        const float v = __ldg(&r_t[i]);
        s_val[i] = v;
        lmax = fmaxf(lmax, v);
    }
    const float rmax = __shfl_sync(0xffffffffu, g4_warp_max(lmax), 0);
    __syncwarp();

    float w_sum = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        float bv = -FLT_MAX;
        int   bi = n_expert;
        for (int i = lane; i < n_expert; i += 32) {
            const float v = s_val[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_ids[k] = bi;
            const float ew = expf(bv - rmax);
            s_w[k] = ew;
            w_sum += ew;
            s_val[bi] = -FLT_MAX;
        }
        __syncwarp();
    }
    const float inv_sum = __shfl_sync(0xffffffffu, (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f, 0);
    if (lane < k_used) {
        const int id = s_ids[lane];
        float w = s_w[lane] * inv_sum;
        if (exp_scale != nullptr) w *= __ldg(&exp_scale[id]);
        top_ids[t * k_used + lane] = id;
        top_w  [t * k_used + lane] = w;
    }
}

} // namespace

void launch_gemma4_router_norm_scale(
    const float * d_x, const float * d_gate_inp_scale, float * d_out,
    int H, int T, float eps, cudaStream_t stream) {
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    g4_router_norm_scale_kernel<<<T, 256, 0, stream>>>(
        d_x, d_gate_inp_scale, d_out, H, inv_sqrt_h, eps);
}

void launch_gemma4_router_norm_gemv_f16(
    const float * d_x, const float * d_gate_inp_scale,
    const DeviceTensor & gate_inp_f16, float * d_router,
    void * d_scratch, size_t scratch_bytes,
    int H, int T, float eps, cudaStream_t stream) {
    const int n_expert = static_cast<int>(gate_inp_f16.ne[1]);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    const size_t xh2_b = static_cast<size_t>(T) * H * sizeof(__half);
    const size_t smem  = static_cast<size_t>(H) * sizeof(__half);
    if (d_scratch != nullptr && xh2_b <= scratch_bytes && smem <= 45056 && (H & 7) == 0) {
        auto * d_xh2 = reinterpret_cast<__half2 *>(d_scratch);
        g4_router_norm_scale_f16_kernel<<<T, 256, 0, stream>>>(
            d_x, d_gate_inp_scale, d_xh2, H, inv_sqrt_h, eps);
        constexpr int wpb = 4;
        g4_router_gemv_f16_h2_kernel<<<dim3((n_expert + wpb - 1) / wpb, T), dim3(32, wpb), smem, stream>>>(
            static_cast<const int4 *>(gate_inp_f16.ptr),
            reinterpret_cast<const int4 *>(d_xh2),
            d_router, H >> 3, n_expert);
        return;
    }
    throw std::runtime_error("launch_gemma4_router_norm_gemv_f16: invalid alignment or scratch size");
}

void launch_gemma4_moe_post_combine(
    const float * d_attn_res, const float * d_ff_mlp, const float * d_ff_moe,
    const float * d_post_norm_1, const float * d_post_norm_2, const float * d_post_norm,
    const float * d_layer_scale, float * d_cur,
    int H, int T, float eps, cudaStream_t stream) {
    const size_t smem = static_cast<size_t>(H) * sizeof(float);
    g4_moe_post_combine_kernel<<<T, 256, smem, stream>>>(
        d_attn_res, d_ff_mlp, d_ff_moe,
        d_post_norm_1, d_post_norm_2, d_post_norm,
        d_layer_scale, d_cur, H, eps);
}

void launch_gemma4_route_softmax_scale(
    const float * d_router, const float * d_down_exps_scale,
    int32_t * d_top_ids, float * d_top_w,
    int T, int n_expert, int k_used, cudaStream_t stream) {
    if (n_expert <= 512 && k_used <= 16) {
        g4_route_softmax_scale_kernel<<<T, 32, 0, stream>>>(
            d_router, d_down_exps_scale, d_top_ids, d_top_w, n_expert, k_used);
        return;
    }
    launch_moe_route_softmax(d_router, d_top_ids, d_top_w, T, n_expert, k_used, true, 1.0f, stream);
    if (d_down_exps_scale != nullptr) {
        const int n_tw = T * k_used;
        g4_scale_top_w_inplace_kernel<<<(n_tw + 255) / 256, 256, 0, stream>>>(
            d_top_ids, d_down_exps_scale, d_top_w, n_tw);
    }
}

void launch_gemma4_moe_ffn(
    cublasHandle_t cublas,
    const DeviceTensor & gate_up_exps,
    const DeviceTensor & gate_exps,
    const DeviceTensor & up_exps,
    const DeviceTensor & down_exps,
    const DeviceTensor & down_exps_scale,
    const float * d_x, const int32_t * d_top_ids, const float * d_top_w,
    float * d_out, void * d_scratch, size_t scratch_bytes,
    int T, int k_used, cudaStream_t stream,
    const float * d_pre_norm_w, float rms_eps) {

    const bool fused_gu = gate_up_exps.valid();
    const DeviceTensor & ref_gu = fused_gu ? gate_up_exps : gate_exps;

    const bool is_q8 = (fused_gu
        ? (gate_up_exps.dtype == DType::Q8_0 && gate_up_exps.is_soa)
        : (gate_exps.valid() && up_exps.valid() &&
           gate_exps.dtype == DType::Q8_0 && gate_exps.is_soa &&
           up_exps.dtype   == DType::Q8_0 && up_exps.is_soa))
        && (down_exps.dtype == DType::Q8_0 && down_exps.is_soa);

    const bool is_q4_0 = (fused_gu
        ? (gate_up_exps.dtype == DType::Q4_0 && gate_up_exps.is_soa)
        : (gate_exps.valid() && up_exps.valid() &&
           gate_exps.dtype == DType::Q4_0 && gate_exps.is_soa &&
           up_exps.dtype   == DType::Q4_0 && up_exps.is_soa))
        && (down_exps.dtype == DType::Q4_0 && down_exps.is_soa);

    if (!is_q8 && !is_q4_0) {
        throw std::runtime_error("launch_gemma4_moe_ffn: requires Q8_0 SoA or Q4_0 SoA expert weights");
    }

    const int K        = static_cast<int>(ref_gu.ne[0]);
    const int ff       = static_cast<int>(fused_gu ? (gate_up_exps.ne[1] / 2) : gate_exps.ne[1]);
    const int n_expert = static_cast<int>(ref_gu.ne[2]);
    const int K_blocks = K >> 5;
    const int ff_blks  = ff >> 5;
    const int sm       = device_sm_version(ref_gu.device);

    const int4 *     gq = static_cast<const int4 *>(ref_gu.ptr);
    const uint16_t * gs = static_cast<const uint16_t *>(ref_gu.scales_ptr);
    const int4 *     uq = fused_gu ? gq : static_cast<const int4 *>(up_exps.ptr);
    const uint16_t * us = fused_gu ? gs : static_cast<const uint16_t *>(up_exps.scales_ptr);
    const size_t exp_sc_stride = static_cast<size_t>(fused_gu ? (2 * ff) : ff) * K_blocks;
    const size_t u_extra       = fused_gu ? (static_cast<size_t>(ff) * K_blocks) : 0;

    const int4 *     dn_q = static_cast<const int4 *>(down_exps.ptr);
    const uint16_t * dn_s = static_cast<const uint16_t *>(down_exps.scales_ptr);

    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    auto * base = static_cast<uint8_t *>(d_scratch);
    size_t off = 0;

    const float * eff_w = d_top_w;
    if (down_exps_scale.valid()) {
        auto * eff_buf = reinterpret_cast<float *>(base + off);
        const int n_tw = T * k_used;
        off += align256(static_cast<size_t>(n_tw) * sizeof(float));
        g4_scale_top_w_kernel<<<(n_tw + 255) / 256, 256, 0, stream>>>(
            d_top_ids, d_top_w, static_cast<const float *>(down_exps_scale.ptr), eff_buf, n_tw);
        eff_w = eff_buf;
    }

    if (is_q4_0) {
        if (sm == 60) {
            // Decode (T < 16): fused zero-PRMT/HSUB2 FP16x2 Gate+Up+GeGLU+Prep + flattened SoA all-slots Down!
            const int tot_dn_blks = k_used * ff_blks;
            const int dn_stride   = tot_dn_blks | 1;
            const size_t dn_smem  = static_cast<size_t>(4 * dn_stride) * sizeof(int4)
                                  + static_cast<size_t>(k_used) * sizeof(size_t)
                                  + static_cast<size_t>(tot_dn_blks) * (2 * sizeof(float) + 2 * sizeof(uint16_t));
            if (T < 16 && (ff & 31) == 0 && dn_smem <= 45056) {
                const size_t xh2_b = align256(static_cast<size_t>(T) * K_blocks * 16 * sizeof(__half2));
                const size_t xds_b = align256(static_cast<size_t>(T) * K_blocks * sizeof(float2));
                const size_t ah2_b = align256(static_cast<size_t>(T) * k_used * ff_blks * 16 * sizeof(__half2));
                const size_t ads_b = align256(static_cast<size_t>(T) * k_used * ff_blks * sizeof(float2));
                if (off + xh2_b + xds_b + ah2_b + ads_b <= scratch_bytes) {
                    auto * d_xh2 = reinterpret_cast<__half2 *>(base + off); off += xh2_b;
                    auto * d_xds = reinterpret_cast<float2 *> (base + off); off += xds_b;
                    auto * d_ah2 = reinterpret_cast<__half2 *>(base + off); off += ah2_b;
                    auto * d_ads = reinterpret_cast<float2 *> (base + off);

                    if (d_pre_norm_w != nullptr) {
                        g4_rmsnorm_quantize_x_h2_kernel<<<T, 256, 0, stream>>>(d_x, d_pre_norm_w, d_xh2, d_xds, K, rms_eps);
                    } else {
                        const int tot_xb = T * K_blocks;
                        g4_quantize_x_h2_kernel<<<(tot_xb + 7) / 8, dim3(32, 8), 0, stream>>>(d_x, d_xh2, d_xds, tot_xb);
                    }
                    g4_moe_gate_up_geglu_prep_q4_0_sm60_kernel
                        <<<dim3(ff_blks, k_used, T), dim3(32, 8), 0, stream>>>(
                            gq, gs, uq, us,
                            reinterpret_cast<const int4 *>(d_xh2), d_xds, d_top_ids,
                            d_ah2, d_ads, K_blocks, ff, k_used, exp_sc_stride, u_extra);
                    constexpr int wpb_dn = 8;
                    constexpr int rpb_dn = wpb_dn * 2;
                    g4_moe_down_q4_0_sm60_h2_kernel
                        <<<dim3((K + rpb_dn - 1) / rpb_dn, T), dim3(32, wpb_dn), dn_smem, stream>>>(
                            dn_q, dn_s, reinterpret_cast<const int4 *>(d_ah2), d_ads,
                            d_top_ids, eff_w, d_out, ff_blks, K, k_used);
                    return;
                }
            }

            // Very large-batch Prefill (T >= 1024) on sm_60: Batched Q4_0->FP16 dequant + cublasHgemm
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool not_capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
            if (T >= 1024 && fused_gu && cublas != nullptr && not_capturing && d_pre_norm_w == nullptr &&
                n_expert <= 512 && k_used <= 16 && (K & 3) == 0 && (ff & 1) == 0) {
                const int total_pairs = T * k_used;
                const size_t off_b  = align256(static_cast<size_t>(n_expert + 1) * sizeof(int32_t));
                const size_t sp_b   = align256(static_cast<size_t>(total_pairs) * sizeof(int32_t));
                const size_t be_b   = align256(static_cast<size_t>(n_expert) * sizeof(int32_t));
                const size_t xsf_b  = align256(static_cast<size_t>(total_pairs) * K * sizeof(__half));
                const size_t guf_b  = align256(static_cast<size_t>(total_pairs) * (2 * ff) * sizeof(__half));
                const size_t af_b   = align256(static_cast<size_t>(total_pairs) * ff * sizeof(__half));
                const size_t sl_b   = align256(static_cast<size_t>(total_pairs) * K * sizeof(float));
                const size_t exp_gu_f16_b = static_cast<size_t>(2 * ff) * K * sizeof(__half);
                const size_t exp_dn_f16_b = static_cast<size_t>(K) * ff * sizeof(__half);

                // Phase 1 needs: off_b + sp_b + be_b + xsf_b + guf_b + W_gu_batch (>= 1 expert)
                // Phase 2 needs: off_b + sp_b + be_b + af_b + xsf_b(reused as D_f16) + W_dn_batch (>= 1 expert)
                // Phase 3 needs: off_b + sp_b + be_b + xsf_b(D_f16) + sl_b
                const size_t meta_b = off + off_b + sp_b + be_b;
                const size_t need_p1 = meta_b + xsf_b + guf_b + exp_gu_f16_b;
                const size_t need_p2 = meta_b + xsf_b + af_b  + exp_dn_f16_b;
                if (af_b <= xsf_b && need_p1 <= scratch_bytes && need_p2 <= scratch_bytes) {
                    auto * exp_offsets  = reinterpret_cast<int32_t *>(base + off);
                    auto * sorted_pairs = reinterpret_cast<int32_t *>(base + off + off_b);
                    auto * d_batch_eids = reinterpret_cast<int32_t *>(base + off + off_b + sp_b);
                    auto * d_x_or_d_f16 = reinterpret_cast<__half *>(base + meta_b); // [total_pairs, K] FP16 (reused for A_f16!)
                    auto * d_gu_or_a    = reinterpret_cast<__half *>(base + meta_b + xsf_b);

                    g4_moe_group_tokens_kernel<<<1, 256, static_cast<size_t>(n_expert) * sizeof(int32_t), stream>>>(
                        d_top_ids, exp_offsets, sorted_pairs, total_pairs, n_expert, k_used);

                    int32_t h_offsets[513];
                    cudaMemcpyAsync(h_offsets, exp_offsets, static_cast<size_t>(n_expert + 1) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream);
                    g4_moe_gather_x_f16_kernel<<<dim3(((K >> 2) + 255) / 256, total_pairs), 256, 0, stream>>>(
                        d_x, sorted_pairs, d_x_or_d_f16, K, total_pairs);
                    cudaStreamSynchronize(stream);

                    int32_t active_eids[512];
                    int n_active = 0;
                    for (int e = 0; e < n_expert; ++e) {
                        if (h_offsets[e + 1] > h_offsets[e]) active_eids[n_active++] = e;
                    }

                    cublasSetStream(cublas, stream);
                    const __half h_one = __float2half_rn(1.0f), h_zero = __float2half_rn(0.0f);

                    // Phase 1: Batched Gate+Up Q4_0->FP16 dequant + cublasHgemm
                    auto * d_w_gu = reinterpret_cast<__half *>(base + meta_b + xsf_b + guf_b);
                    const int max_b_gu = std::max(1, static_cast<int>((scratch_bytes - (meta_b + xsf_b + guf_b)) / exp_gu_f16_b));
                    const int64_t gu_exp_blks = static_cast<int64_t>(2 * ff) * K_blocks;
                    for (int i0 = 0; i0 < n_active; i0 += max_b_gu) {
                        const int nb = std::min(max_b_gu, n_active - i0);
                        cudaMemcpyAsync(d_batch_eids, active_eids + i0, static_cast<size_t>(nb) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream);
                        const int64_t tot_blks = gu_exp_blks * nb;
                        g4_moe_dequant_q4_0_batch_f16_kernel<<<static_cast<unsigned int>((tot_blks * 4 + 255) / 256), 256, 0, stream>>>(
                            reinterpret_cast<const uint2 *>(gq), gs, d_batch_eids,
                            reinterpret_cast<int4 *>(d_w_gu), gu_exp_blks, nb);
                        for (int bi = 0; bi < nb; ++bi) {
                            const int eid = active_eids[i0 + bi];
                            const int s   = h_offsets[eid];
                            const int cnt = h_offsets[eid + 1] - s;
                            const __half * W_e = d_w_gu + static_cast<size_t>(bi) * (2 * ff) * K;
                            const __half * X_e = d_x_or_d_f16 + static_cast<size_t>(s) * K;
                            __half *       Y_e = d_gu_or_a    + static_cast<size_t>(s) * (2 * ff);
                            cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        2 * ff, cnt, K, &h_one, W_e, K, X_e, K, &h_zero, Y_e, 2 * ff);
                        }
                    }

                    // Phase 2: GeGLU + Batched Down Q4_0->FP16 dequant + cublasHgemm
                    __half * d_a_f16 = d_x_or_d_f16;
                    g4_moe_geglu_f16_pairs_kernel<<<dim3(((ff >> 1) + 255) / 256, total_pairs), 256, 0, stream>>>(
                        d_gu_or_a, d_a_f16, ff, total_pairs);

                    __half * d_d_f16 = reinterpret_cast<__half *>(base + meta_b + af_b);
                    __half * d_w_dn  = reinterpret_cast<__half *>(base + meta_b + af_b + xsf_b);
                    const int max_b_dn = std::max(1, static_cast<int>((scratch_bytes - (meta_b + af_b + xsf_b)) / exp_dn_f16_b));
                    const int64_t dn_exp_blks = static_cast<int64_t>(K) * ff_blks;
                    for (int i0 = 0; i0 < n_active; i0 += max_b_dn) {
                        const int nb = std::min(max_b_dn, n_active - i0);
                        cudaMemcpyAsync(d_batch_eids, active_eids + i0, static_cast<size_t>(nb) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream);
                        const int64_t tot_blks = dn_exp_blks * nb;
                        g4_moe_dequant_q4_0_batch_f16_kernel<<<static_cast<unsigned int>((tot_blks * 4 + 255) / 256), 256, 0, stream>>>(
                            reinterpret_cast<const uint2 *>(dn_q), dn_s, d_batch_eids,
                            reinterpret_cast<int4 *>(d_w_dn), dn_exp_blks, nb);
                        for (int bi = 0; bi < nb; ++bi) {
                            const int eid = active_eids[i0 + bi];
                            const int s   = h_offsets[eid];
                            const int cnt = h_offsets[eid + 1] - s;
                            const __half * W_e = d_w_dn  + static_cast<size_t>(bi) * K * ff;
                            const __half * A_e = d_a_f16 + static_cast<size_t>(s) * ff;
                            __half *       D_e = d_d_f16 + static_cast<size_t>(s) * K;
                            cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        K, cnt, ff, &h_one, W_e, ff, A_e, ff, &h_zero, D_e, K);
                        }
                    }

                    // Phase 3: Scatter D_f16 -> F32 d_out[T, K] (deterministic down_slots if scratch allows, else atomicAdd)
                    if (meta_b + af_b + xsf_b + sl_b <= scratch_bytes) {
                        auto * down_slots = reinterpret_cast<float *>(base + meta_b + af_b + xsf_b);
                        g4_moe_scatter_f16_to_slots_kernel<<<dim3(((K >> 2) + 255) / 256, total_pairs), 256, 0, stream>>>(
                            d_d_f16, sorted_pairs, eff_w, down_slots, K, k_used, total_pairs);
                        g4_reduce_slots_kernel<<<dim3(((K >> 2) + 255) / 256, T), 256, 0, stream>>>(
                            down_slots, d_out, K, k_used);
                    } else {
                        cudaMemsetAsync(d_out, 0, static_cast<size_t>(T) * K * sizeof(float), stream);
                        g4_moe_scatter_add_f16_kernel<<<dim3(((K >> 2) + 255) / 256, total_pairs), 256, 0, stream>>>(
                            d_d_f16, sorted_pairs, eff_w, d_out, K, k_used, total_pairs);
                    }
                    return;
                }
            }

            // Prefill (T >= 16) on sm_60: grouped K-tiled zero-HBM-dequant FP16x2 Q4_0 MoE (BT=16, 0-conflict LDS.128)!
            constexpr int BT_GU = 16, KT_GU = 8;
            constexpr int BT_DN = 16, KT_DN = 8;
            const size_t xh2_b = align256(static_cast<size_t>(T) * K_blocks * 16 * sizeof(__half2));
            const size_t xds_b = align256(static_cast<size_t>(T) * K_blocks * sizeof(float2));
            const size_t act_b = align256(static_cast<size_t>(T) * k_used * ff * sizeof(float));
            const size_t ah2_b = align256(static_cast<size_t>(T) * k_used * ff_blks * 16 * sizeof(__half2));
            const size_t ads_b = align256(static_cast<size_t>(T) * k_used * ff_blks * sizeof(float2));
            const int max_tiles_gu = (T * k_used + BT_GU - 1) / BT_GU + n_expert;
            const int max_tiles_dn = (T * k_used + BT_DN - 1) / BT_DN + n_expert;
            const size_t off_b = align256(static_cast<size_t>(n_expert + 1) * sizeof(int32_t));
            const size_t sp_b  = align256(static_cast<size_t>(T) * k_used * sizeof(int32_t));
            const size_t tl_b  = align256(static_cast<size_t>(std::max(max_tiles_gu, max_tiles_dn)) * sizeof(G4TileDesc));
            const size_t nt_b  = 256;
            const size_t sl_b  = align256(static_cast<size_t>(T) * k_used * K * sizeof(float));
            const size_t persist_b = off + off_b + sp_b + tl_b + nt_b + ah2_b + ads_b;
            const size_t peak_ovl  = std::max(xh2_b + xds_b + act_b, sl_b);
            const size_t smem_gu   = static_cast<size_t>(KT_GU) * ((BT_GU * 4 + 1) * sizeof(int4) + BT_GU * sizeof(float2));
            const size_t smem_dn   = static_cast<size_t>(KT_DN) * ((BT_DN * 4 + 1) * sizeof(int4) + BT_DN * sizeof(float2));

            if (T >= 16 && n_expert <= 512 && k_used <= 16 &&
                smem_gu <= 45056 && smem_dn <= 45056 && (persist_b + peak_ovl <= scratch_bytes)) {
                auto * exp_offsets  = reinterpret_cast<int32_t *>(base + off);
                auto * sorted_pairs = reinterpret_cast<int32_t *>(base + off + off_b);
                auto * tiles        = reinterpret_cast<G4TileDesc *>(base + off + off_b + sp_b);
                auto * n_tiles_ptr  = reinterpret_cast<int32_t *>(base + off + off_b + sp_b + tl_b);
                auto * d_ah2        = reinterpret_cast<__half2 *>(base + off + off_b + sp_b + tl_b + nt_b);
                auto * d_ads        = reinterpret_cast<float2 *>(base + off + off_b + sp_b + tl_b + nt_b + ah2_b);
                auto * ovl          = base + persist_b;

                auto * d_xh2 = reinterpret_cast<__half2 *>(ovl);
                auto * d_xds = reinterpret_cast<float2 *>(ovl + xh2_b);
                auto * act   = reinterpret_cast<float *>(ovl + xh2_b + xds_b);

                const int tot_xb = T * K_blocks;
                g4_quantize_x_h2_kernel<<<(tot_xb + 7) / 8, dim3(32, 8), 0, stream>>>(d_x, d_xh2, d_xds, tot_xb);
                g4_moe_group_tokens_kernel<<<1, 256, static_cast<size_t>(n_expert) * sizeof(int32_t), stream>>>(
                    d_top_ids, exp_offsets, sorted_pairs, T * k_used, n_expert, k_used);
                g4_moe_build_tiles_kernel<<<1, 1, 0, stream>>>(exp_offsets, tiles, n_tiles_ptr, n_expert, BT_GU);

                g4_moe_gate_up_grouped_q4_0_sm60_h2_kernel<BT_GU, KT_GU>
                    <<<dim3((ff + 31) / 32, max_tiles_gu), 128, smem_gu, stream>>>(
                        gq, gs, uq, us, reinterpret_cast<const int4 *>(d_xh2), d_xds,
                        tiles, n_tiles_ptr, sorted_pairs, act, K_blocks, ff, k_used, exp_sc_stride, u_extra);

                const int tot_ab = T * k_used * ff_blks;
                g4_quantize_x_h2_kernel<<<(tot_ab + 7) / 8, dim3(32, 8), 0, stream>>>(act, d_ah2, d_ads, tot_ab);

                g4_moe_build_tiles_kernel<<<1, 1, 0, stream>>>(exp_offsets, tiles, n_tiles_ptr, n_expert, BT_DN);
                auto * down_slots = reinterpret_cast<float *>(ovl);
                g4_moe_down_grouped_q4_0_sm60_h2_kernel<BT_DN, KT_DN>
                    <<<dim3((K + 31) / 32, max_tiles_dn), 128, smem_dn, stream>>>(
                        dn_q, dn_s, reinterpret_cast<const int4 *>(d_ah2), d_ads, eff_w,
                        tiles, n_tiles_ptr, sorted_pairs, down_slots, ff_blks, K, k_used);

                g4_reduce_slots_kernel<<<dim3((((K & 3) == 0 ? (K >> 2) : K) + 255) / 256, T), 256, 0, stream>>>(
                    down_slots, d_out, K, k_used);
                return;
            }
        }

        // sm_61+ (or fallback) Q4_0 SoA dp4a MoE path
        auto * xq8 = reinterpret_cast<BlockQ8_1_Act *>(base + off); off += align256(static_cast<size_t>(T) * K_blocks * sizeof(BlockQ8_1_Act));
        auto * act = reinterpret_cast<float *>        (base + off); off += align256(static_cast<size_t>(T) * k_used * ff * sizeof(float));
        auto * aq8 = reinterpret_cast<BlockQ8_1_Act *>(base + off); off += align256(static_cast<size_t>(T) * k_used * ff_blks * sizeof(BlockQ8_1_Act));
        if (off > scratch_bytes) {
            throw std::runtime_error("launch_gemma4_moe_ffn(Q4_0): scratch overflow");
        }
        void * rest = base + off;
        const size_t rem_b = scratch_bytes - off;
        launch_quantize_q8_1(d_x, xq8, K, T, stream);

        constexpr int BT = 16, KT = 12;
        const size_t smem_kt   = static_cast<size_t>(KT) * BT * (2 * sizeof(int4) + sizeof(float) + sizeof(int32_t));
        const int    max_tiles = (T * k_used + BT - 1) / BT + n_expert;
        const size_t off_b     = align256(static_cast<size_t>(n_expert + 1) * sizeof(int32_t));
        const size_t sp_b      = align256(static_cast<size_t>(T) * k_used * sizeof(int32_t));
        const size_t tl_b      = align256(static_cast<size_t>(max_tiles) * sizeof(G4TileDesc));
        const size_t nt_b      = 256;
        const size_t sl_b      = align256(static_cast<size_t>(T) * k_used * K * sizeof(float));
        if (T >= 16 && n_expert <= 512 && k_used <= 16 &&
            smem_kt <= 45056 && (off_b + sp_b + tl_b + nt_b + sl_b <= rem_b)) {
            auto * rbase        = static_cast<uint8_t *>(rest);
            auto * exp_offsets  = reinterpret_cast<int32_t *>(rbase);
            auto * sorted_pairs = reinterpret_cast<int32_t *>(rbase + off_b);
            auto * tiles        = reinterpret_cast<G4TileDesc *>(rbase + off_b + sp_b);
            auto * n_tiles_ptr  = reinterpret_cast<int32_t *>(rbase + off_b + sp_b + tl_b);
            auto * down_slots   = reinterpret_cast<float   *>(rbase + off_b + sp_b + tl_b + nt_b);

            g4_moe_group_tokens_kernel<<<1, 256, static_cast<size_t>(n_expert) * sizeof(int32_t), stream>>>(
                d_top_ids, exp_offsets, sorted_pairs, T * k_used, n_expert, k_used);
            g4_moe_build_tiles_kernel<<<1, 1, 0, stream>>>(exp_offsets, tiles, n_tiles_ptr, n_expert, BT);

            g4_moe_gate_up_grouped_q4_0_dp4a_kernel<BT, KT>
                <<<dim3((ff + 31) / 32, max_tiles), 128, smem_kt, stream>>>(
                    gq, gs, uq, us, xq8, tiles, n_tiles_ptr, sorted_pairs, act,
                    K_blocks, ff, k_used, exp_sc_stride, u_extra);
            launch_quantize_q8_1(act, aq8, k_used * ff, T, stream);
            g4_moe_down_grouped_q4_0_dp4a_kernel<BT, KT>
                <<<dim3((K + 31) / 32, max_tiles), 128, smem_kt, stream>>>(
                    dn_q, dn_s, aq8, eff_w, tiles, n_tiles_ptr, sorted_pairs, down_slots,
                    ff_blks, K, k_used);
            g4_reduce_slots_kernel<<<dim3((((K & 3) == 0 ? (K >> 2) : K) + 255) / 256, T), 256, 0, stream>>>(
                down_slots, d_out, K, k_used);
            return;
        }

        constexpr int wpb = 8;
        const size_t dec_gu_smem = static_cast<size_t>(K_blocks) * sizeof(BlockQ8_1_Act);
        g4_moe_gate_up_geglu_decode_q4_0_dp4a_kernel<<<dim3((ff + wpb - 1) / wpb, k_used, T), dim3(32, wpb), dec_gu_smem, stream>>>(
            gq, gs, uq, us, xq8, d_top_ids, act, K_blocks, ff, k_used, exp_sc_stride, u_extra);
        launch_quantize_q8_1(act, aq8, k_used * ff, T, stream);
        const size_t dec_dn_smem = static_cast<size_t>(ff_blks) * sizeof(BlockQ8_1_Act);
        g4_moe_down_decode_q4_0_dp4a_kernel<<<dim3((K + wpb - 1) / wpb, T), dim3(32, wpb), dec_dn_smem, stream>>>(
            dn_q, dn_s, aq8, d_top_ids, eff_w, d_out, ff_blks, K, k_used);
        return;
    }

    auto * xq8 = reinterpret_cast<BlockQ8_1_Act *>(base + off); off += align256(static_cast<size_t>(T) * K_blocks * sizeof(BlockQ8_1_Act));
    auto * act = reinterpret_cast<float *>        (base + off); off += align256(static_cast<size_t>(T) * k_used * ff * sizeof(float));
    auto * aq8 = reinterpret_cast<BlockQ8_1_Act *>(base + off); off += align256(static_cast<size_t>(T) * k_used * ff_blks * sizeof(BlockQ8_1_Act));
    if (off > scratch_bytes) {
        throw std::runtime_error("launch_gemma4_moe_ffn: scratch overflow for Q8_1 activations");
    }
    void * rest = base + off;
    const size_t rem_b = scratch_bytes - off;

    launch_quantize_q8_1(d_x, xq8, K, T, stream);

    constexpr int BT = 16, KT = 12;
    const size_t smem_kt   = static_cast<size_t>(KT) * BT * (2 * sizeof(int4) + sizeof(float));
    const int    max_tiles = (T * k_used + BT - 1) / BT + n_expert;
    const size_t off_b     = align256(static_cast<size_t>(n_expert + 1) * sizeof(int32_t));
    const size_t sp_b      = align256(static_cast<size_t>(T) * k_used * sizeof(int32_t));
    const size_t tl_b      = align256(static_cast<size_t>(max_tiles) * sizeof(G4TileDesc));
    const size_t nt_b      = 256;
    const size_t sl_b      = align256(static_cast<size_t>(T) * k_used * K * sizeof(float));

    if (T >= 16 && n_expert <= 512 && k_used <= 16 &&
        smem_kt <= 45056 && (off_b + sp_b + tl_b + nt_b + sl_b <= rem_b)) {
        auto * rbase        = static_cast<uint8_t *>(rest);
        auto * exp_offsets  = reinterpret_cast<int32_t *>(rbase);
        auto * sorted_pairs = reinterpret_cast<int32_t *>(rbase + off_b);
        auto * tiles        = reinterpret_cast<G4TileDesc *>(rbase + off_b + sp_b);
        auto * n_tiles_ptr  = reinterpret_cast<int32_t *>(rbase + off_b + sp_b + tl_b);
        auto * down_slots   = reinterpret_cast<float   *>(rbase + off_b + sp_b + tl_b + nt_b);

        g4_moe_group_tokens_kernel<<<1, 256, static_cast<size_t>(n_expert) * sizeof(int32_t), stream>>>(
            d_top_ids, exp_offsets, sorted_pairs, T * k_used, n_expert, k_used);
        g4_moe_build_tiles_kernel<<<1, 1, 0, stream>>>(
            exp_offsets, tiles, n_tiles_ptr, n_expert, BT);

        g4_moe_gate_up_grouped_q8_0_ktiled_kernel<BT, KT>
            <<<dim3((ff + 31) / 32, max_tiles), 128, smem_kt, stream>>>(
                gq, gs, uq, us, xq8, tiles, n_tiles_ptr, sorted_pairs, act,
                K_blocks, ff, k_used, exp_sc_stride, u_extra);

        launch_quantize_q8_1(act, aq8, k_used * ff, T, stream);

        g4_moe_down_grouped_q8_0_ktiled_kernel<BT, KT>
            <<<dim3((K + 31) / 32, max_tiles), 128, smem_kt, stream>>>(
                dn_q, dn_s, aq8, eff_w, tiles, n_tiles_ptr, sorted_pairs, down_slots,
                ff_blks, K, k_used);

        g4_reduce_slots_kernel<<<dim3((((K & 3) == 0 ? (K >> 2) : K) + 255) / 256, T), 256, 0, stream>>>(
            down_slots, d_out, K, k_used);
        return;
    }

    constexpr int wpb = 8;
    const size_t dec_gu_smem = static_cast<size_t>(K_blocks) * sizeof(BlockQ8_1_Act);
    g4_moe_gate_up_geglu_decode_q8_0_kernel<<<dim3((ff + wpb - 1) / wpb, k_used, T), dim3(32, wpb), dec_gu_smem, stream>>>(
        gq, gs, uq, us, xq8, d_top_ids, act, K_blocks, ff, k_used, exp_sc_stride, u_extra);

    launch_quantize_q8_1(act, aq8, k_used * ff, T, stream);

    const size_t dec_dn_smem = static_cast<size_t>(ff_blks) * sizeof(BlockQ8_1_Act);
    g4_moe_down_decode_q8_0_kernel<<<dim3((K + wpb - 1) / wpb, T), dim3(32, wpb), dec_dn_smem, stream>>>(
        dn_q, dn_s, aq8, d_top_ids, eff_w, d_out, ff_blks, K, k_used);
}

} // namespace rookery
