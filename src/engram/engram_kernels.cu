#include "engram/engram_table.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace rookery {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Step 1 (low-rank): z[T, rank] = e_raw[T, d_engram] @ A^T  where A is [rank, d_engram]
// If d_params != nullptr and d_params[t].scale == 0.0f, returns immediately (zero-cost per-token disable inside CUDA Graphs!).
__global__ void engram_matvec_f32_kernel(
    const float *               __restrict__ x,   // [T, K]
    const float *               __restrict__ W,   // [M, K]
    float *                     __restrict__ y,   // [T, M]
    const EngramRuntimeParams * __restrict__ d_params, // [T] or nullptr
    int M, int K) {

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int t   = blockIdx.y;
    if (row >= M) return;
    if (d_params != nullptr && d_params[t].scale == 0.0f) return;

    const int lane = threadIdx.x;
    const float * xp = x + static_cast<size_t>(t) * K;
    const float * wp = W + static_cast<size_t>(row) * K;

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const float4 * xp4 = reinterpret_cast<const float4 *>(xp);
        const float4 * wp4 = reinterpret_cast<const float4 *>(wp);
        const int K4 = K >> 2;
        for (int k = lane; k < K4; k += 32) {
            const float4 xv = xp4[k];
            const float4 wv = __ldg(&wp4[k]);
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc += xp[k] * __ldg(&wp[k]);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[static_cast<size_t>(t) * M + row] = acc;
}

// FP16-weight low-rank matvec: z[T, M] = x[T, K] @ W_f16[M, K]^T (FP32 accumulation).
// Optional fused SiLU activation (apply_silu=true) for non-linear 2-layer MLP Engram bridges (RKAD v3 bit 3).
// Halves adapter VRAM & memory bandwidth (8x __half per 16B __ldg when K % 8 == 0).
__global__ void engram_matvec_f16_kernel(
    const float *               __restrict__ x,   // [T, K]
    const uint16_t *            __restrict__ W,   // [M, K] (IEEE FP16)
    float *                     __restrict__ y,   // [T, M]
    const EngramRuntimeParams * __restrict__ d_params, // [T] or nullptr
    int M, int K, bool apply_silu) {

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int t   = blockIdx.y;
    if (row >= M) return;
    if (d_params != nullptr && d_params[t].scale == 0.0f) return;

    const int lane = threadIdx.x;
    const float *    xp = x + static_cast<size_t>(t) * K;
    const uint16_t * wp = W + static_cast<size_t>(row) * K;

    float acc = 0.0f;
    if ((K & 7) == 0) {
        const float4 * xp4 = reinterpret_cast<const float4 *>(xp);
        const uint4 *  wp8 = reinterpret_cast<const uint4 *>(wp);
        const int K8 = K >> 3;
        for (int k = lane; k < K8; k += 32) {
            const float4 x0 = xp4[k * 2 + 0];
            const float4 x1 = xp4[k * 2 + 1];
            const uint4  w8 = __ldg(&wp8[k]);
            const __half2 * h2 = reinterpret_cast<const __half2 *>(&w8);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            const float2 f2 = __half22float2(h2[2]);
            const float2 f3 = __half22float2(h2[3]);
            acc = fmaf(x0.x, f0.x, acc);
            acc = fmaf(x0.y, f0.y, acc);
            acc = fmaf(x0.z, f1.x, acc);
            acc = fmaf(x0.w, f1.y, acc);
            acc = fmaf(x1.x, f2.x, acc);
            acc = fmaf(x1.y, f2.y, acc);
            acc = fmaf(x1.z, f3.x, acc);
            acc = fmaf(x1.w, f3.y, acc);
        }
    } else {
        const __half * wh = reinterpret_cast<const __half *>(wp);
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(xp[k], __half2float(__ldg(&wh[k])), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (apply_silu) acc = acc / (1.0f + expf(-acc));
        y[static_cast<size_t>(t) * M + row] = acc;
    }
}

// Step 2: Gated or direct residual injection into mHC streams d_inpL[T, hc, d_host].
// Reads per-token CUDA-Graph-safe EngramRuntimeParams d_params[t]:
//   - p.scale == 0.0f: exact bit-for-bit no-op (no CUDA Graph recapture needed!)
//   - p.gate_bias: additive logit bias inside sigmoid gate
//   - p.delta_clip_ratio > 0: clamps |g| so ||g * v||_rms <= ratio * ||h||_rms
__global__ void engram_gated_inject_kernel(
    float *                     __restrict__ d_inpL,   // [T, hc, d_host]
    const float *               __restrict__ d_val,    // [T, d_host]
    const float *               __restrict__ d_key,    // [T, d_host] or nullptr
    const float *               __restrict__ d_gate_w, // [hc, d_host] or nullptr
    const EngramRuntimeParams * __restrict__ d_params, // [T]
    int d_host,
    int hc,
    float rms_eps,
    bool channel_gate) {

    const int s   = blockIdx.x; // 0..hc-1
    const int t   = blockIdx.y;
    const EngramRuntimeParams p = d_params[t];
    if (p.scale == 0.0f) return;

    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float * h = d_inpL + (static_cast<size_t>(t) * hc + s) * d_host;
    const float * v = d_val + static_cast<size_t>(t) * d_host;

    __shared__ float s_h[8], s_k[8], s_v[8], s_dot[8];
    const bool need_gate = (d_key != nullptr);
    const bool need_clip = (p.delta_clip_ratio > 0.0f);

    if (channel_gate && need_gate) {
        const float * k  = d_key + static_cast<size_t>(t) * d_host;
        const float * gw = d_gate_w ? (d_gate_w + static_cast<size_t>(s) * d_host) : nullptr;
        float h_ss = 0.0f, k_ss = 0.0f;
        for (int d = tid; d < d_host; d += 256) {
            const float hv = h[d];
            const float kv = k[d];
            h_ss = fmaf(hv, hv, h_ss);
            k_ss = fmaf(kv, kv, k_ss);
        }
        h_ss = warp_sum(h_ss);
        k_ss = warp_sum(k_ss);
        if (lane == 0) { s_h[warp] = h_ss; s_k[warp] = k_ss; }
        __syncthreads();
        if (warp == 0) {
            const float hs = warp_sum((lane < 8) ? s_h[lane] : 0.0f);
            const float ks = warp_sum((lane < 8) ? s_k[lane] : 0.0f);
            if (lane == 0) {
                s_h[0] = rsqrtf(hs / static_cast<float>(d_host) + rms_eps);
                s_k[0] = rsqrtf(ks / static_cast<float>(d_host) + rms_eps);
                s_v[0] = sqrtf(hs / static_cast<float>(d_host) + rms_eps);
            }
        }
        __syncthreads();
        const float inv_h = s_h[0];
        const float inv_k = s_k[0];
        const float h_rms = s_v[0];
        float clip_mult = 1.0f;
        if (need_clip) {
            float dv_ss = 0.0f;
            for (int d = tid; d < d_host; d += 256) {
                const float w = gw ? gw[d] : 1.0f;
                const float logit = (h[d] * inv_h) * (k[d] * inv_k) * w + p.gate_bias;
                const float gc = p.scale / (1.0f + expf(-logit));
                const float dv = gc * v[d];
                dv_ss = fmaf(dv, dv, dv_ss);
            }
            dv_ss = warp_sum(dv_ss);
            if (lane == 0) s_dot[warp] = dv_ss;
            __syncthreads();
            if (warp == 0) {
                const float ds = warp_sum((lane < 8) ? s_dot[lane] : 0.0f);
                if (lane == 0) {
                    const float dv_rms = sqrtf(ds / static_cast<float>(d_host) + rms_eps);
                    const float max_d  = p.delta_clip_ratio * h_rms;
                    s_dot[0] = (dv_rms > max_d && dv_rms > 1e-6f) ? (max_d / dv_rms) : 1.0f;
                }
            }
            __syncthreads();
            clip_mult = s_dot[0];
        }
        const float eff_scale = p.scale * clip_mult;
        for (int d = tid; d < d_host; d += 256) {
            const float w = gw ? gw[d] : 1.0f;
            const float logit = (h[d] * inv_h) * (k[d] * inv_k) * w + p.gate_bias;
            const float gc = eff_scale / (1.0f + expf(-logit));
            h[d] += gc * v[d];
        }
        return;
    }

    float g = p.scale;

    if (need_gate || need_clip) {
        const float * k  = need_gate ? (d_key + static_cast<size_t>(t) * d_host) : nullptr;
        const float * gw = (need_gate && d_gate_w) ? (d_gate_w + static_cast<size_t>(s) * d_host) : nullptr;
        float h_ss = 0.0f, k_ss = 0.0f, v_ss = 0.0f, raw_dot = 0.0f;
        for (int d = tid; d < d_host; d += 256) {
            const float hv = h[d];
            h_ss = fmaf(hv, hv, h_ss);
            if (need_gate) {
                const float kv = k[d];
                k_ss = fmaf(kv, kv, k_ss);
                const float w = gw ? gw[d] : 1.0f;
                raw_dot = fmaf(hv * kv, w, raw_dot);
            }
            if (need_clip) {
                const float vv = v[d];
                v_ss = fmaf(vv, vv, v_ss);
            }
        }
        h_ss = warp_sum(h_ss);
        if (need_gate) {
            k_ss    = warp_sum(k_ss);
            raw_dot = warp_sum(raw_dot);
        }
        if (need_clip) v_ss = warp_sum(v_ss);

        if (lane == 0) {
            s_h[warp]   = h_ss;
            s_k[warp]   = k_ss;
            s_v[warp]   = v_ss;
            s_dot[warp] = raw_dot;
        }
        __syncthreads();

        if (warp == 0) {
            const float hs = warp_sum((lane < 8) ? s_h[lane] : 0.0f);
            const float ks = need_gate ? warp_sum((lane < 8) ? s_k[lane] : 0.0f) : 0.0f;
            const float vs = need_clip ? warp_sum((lane < 8) ? s_v[lane] : 0.0f) : 0.0f;
            const float dt = need_gate ? warp_sum((lane < 8) ? s_dot[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                float g_out = p.scale;
                if (need_gate) {
                    const float inv_h  = rsqrtf(hs / static_cast<float>(d_host) + rms_eps);
                    const float inv_k  = rsqrtf(ks / static_cast<float>(d_host) + rms_eps);
                    const float scaled = (dt * inv_h * inv_k) * rsqrtf(static_cast<float>(d_host));
                    const float mag    = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
                    const float sgn    = (scaled >= 0.0f) ? 1.0f : -1.0f;
                    const float sig    = 1.0f / (1.0f + expf(-(sgn * mag + p.gate_bias)));
                    g_out = p.scale * sig;
                }
                if (need_clip) {
                    const float h_rms = sqrtf(hs / static_cast<float>(d_host) + rms_eps);
                    const float v_rms = sqrtf(vs / static_cast<float>(d_host) + rms_eps);
                    const float max_g = p.delta_clip_ratio * h_rms / fmaxf(v_rms, 1e-6f);
                    if (fabsf(g_out) > max_g) g_out = copysignf(max_g, g_out);
                }
                s_dot[0] = g_out;
            }
        }
        __syncthreads();
        g = s_dot[0];
    }

    for (int d = tid; d < d_host; d += 256) {
        h[d] += g * v[d];
    }
}

// Compute mean across hc streams: out[T, d_host] = mean_s d_inpL[T, s, d_host] (for calibration dumps)
__global__ void engram_mean_streams_kernel(
    const float * __restrict__ d_inpL,
    float *       __restrict__ d_out,
    int d_host, int hc) {

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= d_host) return;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) {
        sum += d_inpL[(static_cast<size_t>(t) * hc + s) * d_host + d];
    }
    d_out[static_cast<size_t>(t) * d_host + d] = sum / static_cast<float>(hc);
}

} // namespace

void launch_engram_matvec_f32(
    const float * d_x, const float * d_W, float * d_y,
    const EngramRuntimeParams * d_params,
    int T, int M, int K, cudaStream_t stream) {
    constexpr int wpb = 8;
    dim3 grid((M + wpb - 1) / wpb, T);
    dim3 block(32, wpb);
    engram_matvec_f32_kernel<<<grid, block, 0, stream>>>(d_x, d_W, d_y, d_params, M, K);
}

void launch_engram_matvec_f16(
    const float * d_x, const uint16_t * d_W, float * d_y,
    const EngramRuntimeParams * d_params,
    int T, int M, int K, cudaStream_t stream, bool apply_silu) {
    constexpr int wpb = 8;
    dim3 grid((M + wpb - 1) / wpb, T);
    dim3 block(32, wpb);
    engram_matvec_f16_kernel<<<grid, block, 0, stream>>>(d_x, d_W, d_y, d_params, M, K, apply_silu);
}

void launch_engram_gated_inject(
    float * d_inpL, const float * d_val, const float * d_key, const float * d_gate_w,
    const EngramRuntimeParams * d_params, int T, int d_host, int hc, float rms_eps, cudaStream_t stream,
    bool channel_gate) {
    dim3 grid(hc, T);
    engram_gated_inject_kernel<<<grid, 256, 0, stream>>>(
        d_inpL, d_val, d_key, d_gate_w, d_params, d_host, hc, rms_eps, channel_gate);
}

void launch_engram_mean_streams(
    const float * d_inpL, float * d_out, int T, int d_host, int hc, cudaStream_t stream) {
    dim3 grid((d_host + 255) / 256, T);
    engram_mean_streams_kernel<<<grid, 256, 0, stream>>>(d_inpL, d_out, d_host, hc);
}

} // namespace rookery
