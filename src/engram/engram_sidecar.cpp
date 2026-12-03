#include "engram/engram_sidecar.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace rookery {

inline bool is_ws_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

namespace {

inline uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t t = 14 - exp;
        uint32_t half_m = (mant + (1u << (t - 1))) >> t;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t rounded = (mant + 0x00000FFFu + ((mant >> 13) & 1u));
    if (rounded & 0x00800000u) { rounded = 0; ++exp; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu); }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

#ifdef ROOKERY_ENABLE_CUDA
inline void cuda_ok(cudaError_t err, const char * msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
T * dev_alloc(int dev, size_t n) {
    cuda_ok(cudaSetDevice(dev), "engram dev_alloc setDevice");
    T * p = nullptr;
    cuda_ok(cudaMalloc(&p, n * sizeof(T)), "engram cudaMalloc");
    return p;
}

template <typename T>
T * pin_alloc(size_t n) {
    T * p = nullptr;
    cuda_ok(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault), "engram cudaHostAlloc");
    return p;
}
#endif

} // namespace

// ============================================================================
// Portable CPU Engram Kernels (ARM64 NEON + x86_64 AVX2/FMA vectorized)
// ============================================================================

#if defined(__AVX2__) && defined(__FMA__)
static inline float avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

void engram_cpu_sub_mu_e(float * x, const float * mu_e, int T, int d_eng) {
    if (!x || !mu_e || T <= 0 || d_eng <= 0) return;
    for (int t = 0; t < T; ++t) {
        float * dst = x + static_cast<size_t>(t) * d_eng;
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; d + 8 <= d_eng; d += 8) {
            vst1q_f32(dst + d + 0, vsubq_f32(vld1q_f32(dst + d + 0), vld1q_f32(mu_e + d + 0)));
            vst1q_f32(dst + d + 4, vsubq_f32(vld1q_f32(dst + d + 4), vld1q_f32(mu_e + d + 4)));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; d + 16 <= d_eng; d += 16) {
            _mm256_storeu_ps(dst + d + 0, _mm256_sub_ps(_mm256_loadu_ps(dst + d + 0), _mm256_loadu_ps(mu_e + d + 0)));
            _mm256_storeu_ps(dst + d + 8, _mm256_sub_ps(_mm256_loadu_ps(dst + d + 8), _mm256_loadu_ps(mu_e + d + 8)));
        }
        for (; d + 8 <= d_eng; d += 8) {
            _mm256_storeu_ps(dst + d, _mm256_sub_ps(_mm256_loadu_ps(dst + d), _mm256_loadu_ps(mu_e + d)));
        }
#endif
        for (; d < d_eng; ++d) dst[d] -= mu_e[d];
    }
}

void engram_cpu_matvec_f32(
    const float * x, const float * W, float * y,
    const EngramRuntimeParams * params,
    int T, int M, int K) {

    if (!x || !W || !y || T <= 0 || M <= 0 || K <= 0) return;

#if defined(__aarch64__) && defined(__ARM_NEON)
    // Prefill 4x4 register-tiled path when >= 4 consecutive tokens are active
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const bool all_active = (params == nullptr) ||
            (params[t + 0].scale != 0.0f && params[t + 1].scale != 0.0f &&
             params[t + 2].scale != 0.0f && params[t + 3].scale != 0.0f);
        if (!all_active) {
            for (int ti = 0; ti < 4; ++ti) {
                if (params != nullptr && params[t + ti].scale == 0.0f) continue;
                const float * xp = x + static_cast<size_t>(t + ti) * K;
                float *       yp = y + static_cast<size_t>(t + ti) * M;
                int r = 0;
                for (; r + 4 <= M; r += 4) {
                    const float * w0 = W + static_cast<size_t>(r + 0) * K;
                    const float * w1 = W + static_cast<size_t>(r + 1) * K;
                    const float * w2 = W + static_cast<size_t>(r + 2) * K;
                    const float * w3 = W + static_cast<size_t>(r + 3) * K;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    int k = 0;
                    for (; k + 4 <= K; k += 4) {
                        const float32x4_t xv = vld1q_f32(xp + k);
                        a0 = vfmaq_f32(a0, xv, vld1q_f32(w0 + k));
                        a1 = vfmaq_f32(a1, xv, vld1q_f32(w1 + k));
                        a2 = vfmaq_f32(a2, xv, vld1q_f32(w2 + k));
                        a3 = vfmaq_f32(a3, xv, vld1q_f32(w3 + k));
                    }
                    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                    for (; k < K; ++k) {
                        const float xv = xp[k];
                        s0 += xv * w0[k]; s1 += xv * w1[k]; s2 += xv * w2[k]; s3 += xv * w3[k];
                    }
                    yp[r + 0] = s0; yp[r + 1] = s1; yp[r + 2] = s2; yp[r + 3] = s3;
                }
                for (; r < M; ++r) {
                    const float * wr = W + static_cast<size_t>(r) * K;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        a0 = vfmaq_f32(a0, vld1q_f32(xp + k + 0), vld1q_f32(wr + k + 0));
                        a1 = vfmaq_f32(a1, vld1q_f32(xp + k + 4), vld1q_f32(wr + k + 4));
                    }
                    float s = vaddvq_f32(vaddq_f32(a0, a1));
                    for (; k < K; ++k) s += xp[k] * wr[k];
                    yp[r] = s;
                }
            }
            continue;
        }

        const float * x0 = x + static_cast<size_t>(t + 0) * K;
        const float * x1 = x + static_cast<size_t>(t + 1) * K;
        const float * x2 = x + static_cast<size_t>(t + 2) * K;
        const float * x3 = x + static_cast<size_t>(t + 3) * K;
        float * y0 = y + static_cast<size_t>(t + 0) * M;
        float * y1 = y + static_cast<size_t>(t + 1) * M;
        float * y2 = y + static_cast<size_t>(t + 2) * M;
        float * y3 = y + static_cast<size_t>(t + 3) * M;

        int r = 0;
        for (; r + 4 <= M; r += 4) {
            const float * w0 = W + static_cast<size_t>(r + 0) * K;
            const float * w1 = W + static_cast<size_t>(r + 1) * K;
            const float * w2 = W + static_cast<size_t>(r + 2) * K;
            const float * w3 = W + static_cast<size_t>(r + 3) * K;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vx0 = vld1q_f32(x0 + k);
                const float32x4_t vx1 = vld1q_f32(x1 + k);
                const float32x4_t vx2 = vld1q_f32(x2 + k);
                const float32x4_t vx3 = vld1q_f32(x3 + k);
                const float32x4_t vw0 = vld1q_f32(w0 + k);
                const float32x4_t vw1 = vld1q_f32(w1 + k);
                const float32x4_t vw2 = vld1q_f32(w2 + k);
                const float32x4_t vw3 = vld1q_f32(w3 + k);
                c00 = vfmaq_f32(c00, vw0, vx0); c01 = vfmaq_f32(c01, vw0, vx1); c02 = vfmaq_f32(c02, vw0, vx2); c03 = vfmaq_f32(c03, vw0, vx3);
                c10 = vfmaq_f32(c10, vw1, vx0); c11 = vfmaq_f32(c11, vw1, vx1); c12 = vfmaq_f32(c12, vw1, vx2); c13 = vfmaq_f32(c13, vw1, vx3);
                c20 = vfmaq_f32(c20, vw2, vx0); c21 = vfmaq_f32(c21, vw2, vx1); c22 = vfmaq_f32(c22, vw2, vx2); c23 = vfmaq_f32(c23, vw2, vx3);
                c30 = vfmaq_f32(c30, vw3, vx0); c31 = vfmaq_f32(c31, vw3, vx1); c32 = vfmaq_f32(c32, vw3, vx2); c33 = vfmaq_f32(c33, vw3, vx3);
            }
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(c00, c10), vpaddq_f32(c20, c30));
            float32x4_t r1 = vpaddq_f32(vpaddq_f32(c01, c11), vpaddq_f32(c21, c31));
            float32x4_t r2 = vpaddq_f32(vpaddq_f32(c02, c12), vpaddq_f32(c22, c32));
            float32x4_t r3 = vpaddq_f32(vpaddq_f32(c03, c13), vpaddq_f32(c23, c33));
            vst1q_f32(y0 + r, r0);
            vst1q_f32(y1 + r, r1);
            vst1q_f32(y2 + r, r2);
            vst1q_f32(y3 + r, r3);
            for (; k < K; ++k) {
                const float wv0 = w0[k], wv1 = w1[k], wv2 = w2[k], wv3 = w3[k];
                y0[r + 0] += wv0 * x0[k]; y0[r + 1] += wv1 * x0[k]; y0[r + 2] += wv2 * x0[k]; y0[r + 3] += wv3 * x0[k];
                y1[r + 0] += wv0 * x1[k]; y1[r + 1] += wv1 * x1[k]; y1[r + 2] += wv2 * x1[k]; y1[r + 3] += wv3 * x1[k];
                y2[r + 0] += wv0 * x2[k]; y2[r + 1] += wv1 * x2[k]; y2[r + 2] += wv2 * x2[k]; y2[r + 3] += wv3 * x2[k];
                y3[r + 0] += wv0 * x3[k]; y3[r + 1] += wv1 * x3[k]; y3[r + 2] += wv2 * x3[k]; y3[r + 3] += wv3 * x3[k];
            }
        }
        for (; r < M; ++r) {
            const float * wr = W + static_cast<size_t>(r) * K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t wv = vld1q_f32(wr + k);
                a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + k));
                a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + k));
                a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + k));
                a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + k));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (; k < K; ++k) {
                const float wv = wr[k];
                s0 += wv * x0[k]; s1 += wv * x1[k]; s2 += wv * x2[k]; s3 += wv * x3[k];
            }
            y0[r] = s0; y1[r] = s1; y2[r] = s2; y3[r] = s3;
        }
    }
    for (; t < T; ++t) {
        if (params != nullptr && params[t].scale == 0.0f) continue;
        const float * xp = x + static_cast<size_t>(t) * K;
        float *       yp = y + static_cast<size_t>(t) * M;
        int r = 0;
        for (; r + 4 <= M; r += 4) {
            const float * w0 = W + static_cast<size_t>(r + 0) * K;
            const float * w1 = W + static_cast<size_t>(r + 1) * K;
            const float * w2 = W + static_cast<size_t>(r + 2) * K;
            const float * w3 = W + static_cast<size_t>(r + 3) * K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t xv = vld1q_f32(xp + k);
                a0 = vfmaq_f32(a0, xv, vld1q_f32(w0 + k));
                a1 = vfmaq_f32(a1, xv, vld1q_f32(w1 + k));
                a2 = vfmaq_f32(a2, xv, vld1q_f32(w2 + k));
                a3 = vfmaq_f32(a3, xv, vld1q_f32(w3 + k));
            }
            float32x4_t res = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            vst1q_f32(yp + r, res);
            for (; k < K; ++k) {
                const float xv = xp[k];
                yp[r + 0] += xv * w0[k]; yp[r + 1] += xv * w1[k];
                yp[r + 2] += xv * w2[k]; yp[r + 3] += xv * w3[k];
            }
        }
        for (; r < M; ++r) {
            const float * wr = W + static_cast<size_t>(r) * K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(xp + k + 0), vld1q_f32(wr + k + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(xp + k + 4), vld1q_f32(wr + k + 4));
            }
            float s = vaddvq_f32(vaddq_f32(a0, a1));
            for (; k < K; ++k) s += xp[k] * wr[k];
            yp[r] = s;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    // Haswell-clean AVX2/FMA path: 4-row x 2-token prefill microkernel (11 YMMs -> zero spills)
    // and 4-row decode microkernel, with per-token scale==0 early skip.
    auto matvec_1tok = [&](const float * xp, float * yp) {
        int r = 0;
        for (; r + 4 <= M; r += 4) {
            const float * w0 = W + static_cast<size_t>(r + 0) * K;
            const float * w1 = W + static_cast<size_t>(r + 1) * K;
            const float * w2 = W + static_cast<size_t>(r + 2) * K;
            const float * w3 = W + static_cast<size_t>(r + 3) * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 xv = _mm256_loadu_ps(xp + k);
                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + k), a0);
                a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w1 + k), a1);
                a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w2 + k), a2);
                a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w3 + k), a3);
            }
            float s0 = avx2_hsum_ps(a0), s1 = avx2_hsum_ps(a1);
            float s2 = avx2_hsum_ps(a2), s3 = avx2_hsum_ps(a3);
            for (; k < K; ++k) {
                const float xv = xp[k];
                s0 += xv * w0[k]; s1 += xv * w1[k]; s2 += xv * w2[k]; s3 += xv * w3[k];
            }
            yp[r + 0] = s0; yp[r + 1] = s1; yp[r + 2] = s2; yp[r + 3] = s3;
        }
        for (; r < M; ++r) {
            const float * wr = W + static_cast<size_t>(r) * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp + k + 0), _mm256_loadu_ps(wr + k + 0), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp + k + 8), _mm256_loadu_ps(wr + k + 8), a1);
            }
            for (; k + 8 <= K; k += 8) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp + k), _mm256_loadu_ps(wr + k), a0);
            }
            float s = avx2_hsum_ps(_mm256_add_ps(a0, a1));
            for (; k < K; ++k) s += xp[k] * wr[k];
            yp[r] = s;
        }
    };

    int t = 0;
    for (; t + 2 <= T; t += 2) {
        const bool a0_act = (params == nullptr) || (params[t + 0].scale != 0.0f);
        const bool a1_act = (params == nullptr) || (params[t + 1].scale != 0.0f);
        if (!(a0_act && a1_act)) {
            if (a0_act) matvec_1tok(x + static_cast<size_t>(t + 0) * K, y + static_cast<size_t>(t + 0) * M);
            if (a1_act) matvec_1tok(x + static_cast<size_t>(t + 1) * K, y + static_cast<size_t>(t + 1) * M);
            continue;
        }
        const float * x0 = x + static_cast<size_t>(t + 0) * K;
        const float * x1 = x + static_cast<size_t>(t + 1) * K;
        float *       y0 = y + static_cast<size_t>(t + 0) * M;
        float *       y1 = y + static_cast<size_t>(t + 1) * M;
        int r = 0;
        for (; r + 4 <= M; r += 4) {
            const float * w0 = W + static_cast<size_t>(r + 0) * K;
            const float * w1 = W + static_cast<size_t>(r + 1) * K;
            const float * w2 = W + static_cast<size_t>(r + 2) * K;
            const float * w3 = W + static_cast<size_t>(r + 3) * K;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                const __m256 vw0 = _mm256_loadu_ps(w0 + k);
                c00 = _mm256_fmadd_ps(vw0, vx0, c00); c01 = _mm256_fmadd_ps(vw0, vx1, c01);
                const __m256 vw1 = _mm256_loadu_ps(w1 + k);
                c10 = _mm256_fmadd_ps(vw1, vx0, c10); c11 = _mm256_fmadd_ps(vw1, vx1, c11);
                const __m256 vw2 = _mm256_loadu_ps(w2 + k);
                c20 = _mm256_fmadd_ps(vw2, vx0, c20); c21 = _mm256_fmadd_ps(vw2, vx1, c21);
                const __m256 vw3 = _mm256_loadu_ps(w3 + k);
                c30 = _mm256_fmadd_ps(vw3, vx0, c30); c31 = _mm256_fmadd_ps(vw3, vx1, c31);
            }
            float s00 = avx2_hsum_ps(c00), s01 = avx2_hsum_ps(c01);
            float s10 = avx2_hsum_ps(c10), s11 = avx2_hsum_ps(c11);
            float s20 = avx2_hsum_ps(c20), s21 = avx2_hsum_ps(c21);
            float s30 = avx2_hsum_ps(c30), s31 = avx2_hsum_ps(c31);
            for (; k < K; ++k) {
                const float xv0 = x0[k], xv1 = x1[k];
                const float wv0 = w0[k], wv1 = w1[k], wv2 = w2[k], wv3 = w3[k];
                s00 += wv0 * xv0; s01 += wv0 * xv1;
                s10 += wv1 * xv0; s11 += wv1 * xv1;
                s20 += wv2 * xv0; s21 += wv2 * xv1;
                s30 += wv3 * xv0; s31 += wv3 * xv1;
            }
            y0[r + 0] = s00; y0[r + 1] = s10; y0[r + 2] = s20; y0[r + 3] = s30;
            y1[r + 0] = s01; y1[r + 1] = s11; y1[r + 2] = s21; y1[r + 3] = s31;
        }
        for (; r < M; ++r) {
            const float * wr = W + static_cast<size_t>(r) * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vw = _mm256_loadu_ps(wr + k);
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + k), a1);
            }
            float s0 = avx2_hsum_ps(a0), s1 = avx2_hsum_ps(a1);
            for (; k < K; ++k) {
                const float wv = wr[k];
                s0 += wv * x0[k]; s1 += wv * x1[k];
            }
            y0[r] = s0; y1[r] = s1;
        }
    }
    for (; t < T; ++t) {
        if (params != nullptr && params[t].scale == 0.0f) continue;
        matvec_1tok(x + static_cast<size_t>(t) * K, y + static_cast<size_t>(t) * M);
    }
#else
    // Portable scalar path
    for (int t = 0; t < T; ++t) {
        if (params != nullptr && params[t].scale == 0.0f) continue;
        const float * xp = x + static_cast<size_t>(t) * K;
        float *       yp = y + static_cast<size_t>(t) * M;
        for (int r = 0; r < M; ++r) {
            const float * wr = W + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += xp[k] * wr[k];
            yp[r] = acc;
        }
    }
#endif
}

void engram_cpu_gated_inject(
    float * inpL, const float * val, const float * key, const float * gate_w,
    const EngramRuntimeParams * params,
    int T, int d_host, int hc, float rms_eps) {

    if (!inpL || !val || !params || T <= 0 || d_host <= 0 || hc <= 0) return;
    const float inv_d      = 1.0f / static_cast<float>(d_host);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_host));
    const bool  need_gate  = (key != nullptr);

    auto sum_sq = [&](const float * p) -> float {
        float ss = 0.0f;
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (; d + 8 <= d_host; d += 8) {
            const float32x4_t v0 = vld1q_f32(p + d + 0);
            const float32x4_t v1 = vld1q_f32(p + d + 4);
            a0 = vfmaq_f32(a0, v0, v0);
            a1 = vfmaq_f32(a1, v1, v1);
        }
        ss = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (; d + 16 <= d_host; d += 16) {
            const __m256 v0 = _mm256_loadu_ps(p + d + 0);
            const __m256 v1 = _mm256_loadu_ps(p + d + 8);
            a0 = _mm256_fmadd_ps(v0, v0, a0);
            a1 = _mm256_fmadd_ps(v1, v1, a1);
        }
        for (; d + 8 <= d_host; d += 8) {
            const __m256 v0 = _mm256_loadu_ps(p + d);
            a0 = _mm256_fmadd_ps(v0, v0, a0);
        }
        ss = avx2_hsum_ps(_mm256_add_ps(a0, a1));
#endif
        for (; d < d_host; ++d) ss += p[d] * p[d];
        return ss;
    };

    for (int t = 0; t < T; ++t) {
        const EngramRuntimeParams p = params[t];
        if (p.scale == 0.0f) continue;

        const bool need_clip = (p.delta_clip_ratio > 0.0f);
        const float * v = val + static_cast<size_t>(t) * d_host;
        const float * k = need_gate ? (key + static_cast<size_t>(t) * d_host) : nullptr;

        const float inv_k = need_gate ? (1.0f / std::sqrt(sum_sq(k) * inv_d + rms_eps)) : 0.0f;
        const float v_rms = need_clip ? std::sqrt(sum_sq(v) * inv_d + rms_eps) : 0.0f;

        for (int s = 0; s < hc; ++s) {
            float * h = inpL + (static_cast<size_t>(t) * hc + s) * d_host;
            float g = p.scale;

            if (need_gate || need_clip) {
                const float h_ss = sum_sq(h);
                if (need_gate) {
                    const float inv_h = 1.0f / std::sqrt(h_ss * inv_d + rms_eps);
                    const float * gw  = gate_w ? (gate_w + static_cast<size_t>(s) * d_host) : nullptr;
                    float dot = 0.0f;
                    int d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    if (gw) {
                        for (; d + 8 <= d_host; d += 8) {
                            a0 = vfmaq_f32(a0, vmulq_f32(vld1q_f32(h + d + 0), vld1q_f32(k + d + 0)), vld1q_f32(gw + d + 0));
                            a1 = vfmaq_f32(a1, vmulq_f32(vld1q_f32(h + d + 4), vld1q_f32(k + d + 4)), vld1q_f32(gw + d + 4));
                        }
                    } else {
                        for (; d + 8 <= d_host; d += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(h + d + 0), vld1q_f32(k + d + 0));
                            a1 = vfmaq_f32(a1, vld1q_f32(h + d + 4), vld1q_f32(k + d + 4));
                        }
                    }
                    dot = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__AVX2__) && defined(__FMA__)
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    if (gw) {
                        for (; d + 16 <= d_host; d += 16) {
                            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(h + d + 0), _mm256_loadu_ps(k + d + 0)), _mm256_loadu_ps(gw + d + 0), a0);
                            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(h + d + 8), _mm256_loadu_ps(k + d + 8)), _mm256_loadu_ps(gw + d + 8), a1);
                        }
                        for (; d + 8 <= d_host; d += 8) {
                            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(h + d), _mm256_loadu_ps(k + d)), _mm256_loadu_ps(gw + d), a0);
                        }
                    } else {
                        for (; d + 16 <= d_host; d += 16) {
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(h + d + 0), _mm256_loadu_ps(k + d + 0), a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(h + d + 8), _mm256_loadu_ps(k + d + 8), a1);
                        }
                        for (; d + 8 <= d_host; d += 8) {
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(h + d), _mm256_loadu_ps(k + d), a0);
                        }
                    }
                    dot = avx2_hsum_ps(_mm256_add_ps(a0, a1));
#endif
                    if (gw) {
                        for (; d < d_host; ++d) dot += h[d] * k[d] * gw[d];
                    } else {
                        for (; d < d_host; ++d) dot += h[d] * k[d];
                    }
                    dot *= (inv_h * inv_k);
                    const float scaled = dot * inv_sqrt_d;
                    const float mag    = std::sqrt(std::max(std::fabs(scaled), 1e-6f));
                    const float sgn    = (scaled >= 0.0f) ? 1.0f : -1.0f;
                    const float sig    = 1.0f / (1.0f + std::exp(-(sgn * mag + p.gate_bias)));
                    g = p.scale * sig;
                }
                if (need_clip) {
                    const float h_rms = std::sqrt(h_ss * inv_d + rms_eps);
                    const float max_g = p.delta_clip_ratio * h_rms / std::max(v_rms, 1e-6f);
                    if (std::fabs(g) > max_g) g = std::copysign(max_g, g);
                }
            }

            int d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float32x4_t vg = vdupq_n_f32(g);
            for (; d + 8 <= d_host; d += 8) {
                vst1q_f32(h + d + 0, vfmaq_f32(vld1q_f32(h + d + 0), vld1q_f32(v + d + 0), vg));
                vst1q_f32(h + d + 4, vfmaq_f32(vld1q_f32(h + d + 4), vld1q_f32(v + d + 4), vg));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vg = _mm256_set1_ps(g);
            for (; d + 16 <= d_host; d += 16) {
                _mm256_storeu_ps(h + d + 0, _mm256_fmadd_ps(_mm256_loadu_ps(v + d + 0), vg, _mm256_loadu_ps(h + d + 0)));
                _mm256_storeu_ps(h + d + 8, _mm256_fmadd_ps(_mm256_loadu_ps(v + d + 8), vg, _mm256_loadu_ps(h + d + 8)));
            }
            for (; d + 8 <= d_host; d += 8) {
                _mm256_storeu_ps(h + d, _mm256_fmadd_ps(_mm256_loadu_ps(v + d), vg, _mm256_loadu_ps(h + d)));
            }
#endif
            for (; d < d_host; ++d) h[d] += g * v[d];
        }
    }
}

void engram_cpu_mean_streams(const float * inpL, float * out, int T, int d_host, int hc) {
    if (!inpL || !out || T <= 0 || d_host <= 0 || hc <= 0) return;
    if (hc == 1) {
        std::memcpy(out, inpL, static_cast<size_t>(T) * d_host * sizeof(float));
        return;
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int t = 0; t < T; ++t) {
        float * dst = out + static_cast<size_t>(t) * d_host;
        std::memcpy(dst, inpL + static_cast<size_t>(t) * hc * d_host, static_cast<size_t>(d_host) * sizeof(float));
        for (int s = 1; s < hc; ++s) {
            const float * src = inpL + (static_cast<size_t>(t) * hc + s) * d_host;
            for (int d = 0; d < d_host; ++d) dst[d] += src[d];
        }
        for (int d = 0; d < d_host; ++d) dst[d] *= inv_hc;
    }
}

// Find the LATEST BPE pre-tokenizer-safe cut offset in [min_cut, max_cut] so encoding text[cut:]
// produces exact suffix token IDs identical to encoding full text[0:].
// Scanning backwards keeps the active tail as short as possible for incremental caching!
// If no whitespace/newline boundary exists and the uncommitted tail exceeds `max_uncommitted` bytes
// (e.g. long CJK runs, base64, minified JSON), falls back to the latest valid UTF-8 codepoint boundary
// so memory & retokenization stay strictly O(1) bounded.
size_t EngramSidecar::find_safe_bpe_cut(const std::string & text, size_t min_cut, size_t max_cut, size_t max_uncommitted) {
    if (min_cut == 0 || min_cut > max_cut || max_cut >= text.size()) return 0;

    // Pass 1: clean start-of-line right after '\n' (not followed by whitespace)
    for (size_t p = max_cut; p >= min_cut; --p) {
        if (text[p - 1] == '\n' && !is_ws_char(text[p])) {
            return p;
        }
        if (p == min_cut) break;
    }
    // Pass 2: single leading space before a non-whitespace token (GPT-2/Llama3/DeepSeek BPE attaches ' ' to next word)
    for (size_t p = max_cut; p >= min_cut; --p) {
        if (text[p] == ' ' && !is_ws_char(text[p - 1]) && (p + 1 < text.size()) && !is_ws_char(text[p + 1])) {
            return p;
        }
        if (p == min_cut) break;
    }
    // Pass 3 (bounded-tail fallback for space-less text): if uncommitted suffix exceeds max_uncommitted bytes,
    // cut at the latest valid UTF-8 codepoint boundary (not a continuation byte 10xxxxxx).
    const size_t committed_bytes = min_cut - 1;
    if (max_uncommitted > 0 && text.size() > committed_bytes + max_uncommitted) {
        for (size_t p = max_cut; p >= min_cut; --p) {
            const unsigned char b = static_cast<unsigned char>(text[p]);
            if ((b & 0xC0u) != 0x80u) {
                return p;
            }
            if (p == min_cut) break;
        }
    }
    return 0;
}
EngramAdapterManifest validate_rkad_v3_manifest(
    const std::string & manifest_json,
    const EngramConfig & table_cfg,
    const std::string & host_arch,
    int host_n_layers,
    int d_host,
    int hc) {

    nlohmann::json j;
    try {
        j = nlohmann::json::parse(manifest_json);
    } catch (const std::exception & e) {
        throw std::runtime_error(std::string("RKAD v3 invalid manifest JSON: ") + e.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error("RKAD v3 manifest must be a JSON object");
    }

    EngramAdapterManifest m;
    m.format_version       = 3;
    m.schema               = j.value("schema", "");
    m.provider_arch        = j.value("provider_arch", "");
    m.provider_mode        = j.value("provider_mode", "");
    m.provider_ngram_size  = j.value("provider_ngram_size", 0);
    m.provider_n_cols      = j.value("provider_n_cols", 0);
    m.provider_head_dim    = j.value("provider_head_dim", 0);
    m.provider_fingerprint = j.value("provider_fingerprint", "");
    m.host_arch            = j.value("host_arch", "");
    m.host_n_layers        = j.value("host_n_layers", 0);
    m.host_d_embd          = j.value("host_d_embd", 0);
    m.host_hc_mult         = j.value("host_hc_mult", 0);
    m.default_gate_bias    = j.value("default_gate_bias", 0.0f);
    m.calibration          = j.value("calibration", "");
    m.rkex_id              = j.value("rkex_id", j.value("rkex_fingerprint", j.value("rkex", "")));
    m.rkim_id              = j.value("rkim_id", j.value("rkim_fingerprint", j.value("rkim", "")));

    if (m.schema.rfind("rookery.engram.adapter.v3", 0) != 0) {
        throw std::runtime_error("RKAD v3 unsupported manifest schema: '" + m.schema + "'");
    }
    if (!m.provider_arch.empty() && !table_cfg.arch.empty() && m.provider_arch != table_cfg.arch) {
        throw std::runtime_error("RKAD v3 provider_arch mismatch: adapter expects '" + m.provider_arch +
                                 "', loaded Engram table is '" + table_cfg.arch + "'");
    }
    const std::string expected_mode = (table_cfg.mode == EngramMode::NGRAM_HASH) ? "ngram_hash" : "unigram_ple";
    if (!m.provider_mode.empty() && m.provider_mode != expected_mode) {
        throw std::runtime_error("RKAD v3 provider_mode mismatch: adapter expects '" + m.provider_mode +
                                 "', loaded Engram table is '" + expected_mode + "'");
    }
    if (m.provider_ngram_size > 0 && m.provider_ngram_size != table_cfg.ngram_size) {
        throw std::runtime_error("RKAD v3 provider_ngram_size mismatch: adapter=" + std::to_string(m.provider_ngram_size) +
                                 ", table=" + std::to_string(table_cfg.ngram_size));
    }
    if (m.provider_n_cols > 0 && m.provider_n_cols != table_cfg.n_cols) {
        throw std::runtime_error("RKAD v3 provider_n_cols mismatch: adapter=" + std::to_string(m.provider_n_cols) +
                                 ", table=" + std::to_string(table_cfg.n_cols));
    }
    if (m.provider_head_dim > 0 && m.provider_head_dim != table_cfg.head_dim) {
        throw std::runtime_error("RKAD v3 provider_head_dim mismatch: adapter=" + std::to_string(m.provider_head_dim) +
                                 ", table=" + std::to_string(table_cfg.head_dim));
    }
    if (!m.provider_fingerprint.empty() && table_cfg.fingerprint != 0) {
        const std::string actual_fp = table_cfg.fingerprint_hex();
        if (m.provider_fingerprint != actual_fp) {
            throw std::runtime_error("RKAD v3 provider_fingerprint mismatch: adapter expects " + m.provider_fingerprint +
                                     ", loaded Engram table has " + actual_fp +
                                     " (incompatible hash spec, tokenizer, or table dimensions)");
        }
    }
    if (!m.host_arch.empty() && !host_arch.empty() && m.host_arch != host_arch) {
        throw std::runtime_error("RKAD v3 host_arch mismatch: adapter expects '" + m.host_arch +
                                 "', host model is '" + host_arch + "'");
    }
    if (m.host_n_layers > 0 && host_n_layers > 0 && m.host_n_layers != host_n_layers) {
        throw std::runtime_error("RKAD v3 host_n_layers mismatch: adapter expects " + std::to_string(m.host_n_layers) +
                                 ", host model has " + std::to_string(host_n_layers));
    }
    if (m.host_d_embd > 0 && m.host_d_embd != d_host) {
        throw std::runtime_error("RKAD v3 host_d_embd mismatch: adapter expects " + std::to_string(m.host_d_embd) +
                                 ", host model has " + std::to_string(d_host));
    }
    if (m.host_hc_mult > 0 && m.host_hc_mult != hc) {
        throw std::runtime_error("RKAD v3 host_hc_mult mismatch: adapter expects " + std::to_string(m.host_hc_mult) +
                                 ", host model has " + std::to_string(hc));
    }
    return m;
}

struct EngramSidecar::AsyncGatherWorker {
    EngramSidecar * owner = nullptr;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_hook;
    std::condition_variable cv_done;
    std::thread th;
    bool stop = false;
    uint64_t gen = 0;

    explicit AsyncGatherWorker(EngramSidecar * o) : owner(o) {
        th = std::thread([this]() { run_loop(); });
    }

    ~AsyncGatherWorker() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_start.notify_one();
        if (th.joinable()) th.join();
    }

    void run_loop() {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&]() { return stop || gen != my_gen; });
                if (stop) return;
                my_gen = gen;
            }
            const int T = owner->async_pending_T_;
            double total_gather_us = 0.0;
            double total_h2d_us    = 0.0;
            // Issue batched async OS NVMe prefetch for ALL active hooks up front on the background thread
            // so prepare_step() never blocks on io_uring_enter / process_madvise!
            for (int hi : owner->hook_order_) {
                if (owner->async_hook_state_[hi] >= 2) {
                    owner->table_.prefetch_rows(owner->scratch_hook_rows_[hi].data(),
                                                static_cast<int>(owner->scratch_hook_rows_[hi].size()));
                }
            }
            for (int hi : owner->hook_order_) {
                const uint8_t st = owner->async_hook_state_[hi];
                if (st != 0) {
                    owner->execute_hook_gather_and_h2d(static_cast<size_t>(hi), T, st, total_gather_us, total_h2d_us);
                }
                owner->hook_ready_[hi].store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(mtx);
                }
                cv_hook.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                owner->async_last_gather_us_ = total_gather_us;
                owner->async_last_h2d_us_    = total_h2d_us;
                owner->async_job_active_.store(false, std::memory_order_release);
            }
            cv_hook.notify_all();
            cv_done.notify_all();
        }
    }
};

EngramSidecar::EngramSidecar() = default;

EngramSidecar::~EngramSidecar() {
    flush_async();
    async_worker_.reset();
    close_calibration_dump();
    close_tail_ce_dump();
    free_gpu_buffers();
}

void EngramSidecar::set_async_overlap_mode(int mode) {
    flush_async();
    async_overlap_mode_ = (mode < 0) ? -1 : (mode == 0 ? 0 : 1);
}

void EngramSidecar::fold_async_stats_if_done() {
    if (async_stats_pending_ && !async_job_active_.load(std::memory_order_acquire)) {
        prof_.gather_dequant_us += async_last_gather_us_;
        prof_.h2d_submit_us     += async_last_h2d_us_;
        async_last_gather_us_    = 0.0;
        async_last_h2d_us_       = 0.0;
        async_stats_pending_     = false;
    }
}

void EngramSidecar::flush_async() {
    if (async_job_active_.load(std::memory_order_acquire) && async_worker_) {
        std::unique_lock<std::mutex> lk(async_worker_->mtx);
        async_worker_->cv_done.wait(lk, [&]() {
            return !async_job_active_.load(std::memory_order_acquire);
        });
    }
    fold_async_stats_if_done();
}

void EngramSidecar::execute_hook_gather_and_h2d(size_t hi, int T, uint8_t state,
                                                double & gather_us, double & h2d_us) {
    auto & hk = hooks_[hi];
    const int d_eng = table_.cfg().engram_dim();
    if (state >= 2) {
        const auto tg0 = std::chrono::steady_clock::now();
        float * eng_buf = hk.engram_host_buf();
        table_.gather_dequant_f32(scratch_hook_rows_[hi].data(), scratch_hook_valid_[hi].data(), T, eng_buf);
        // Never subtract mu_E when dumping calibration vectors (prevents double-centering!)
        if (!hk.h_mu_e.empty() && dump_fp_ == nullptr && ce_fp_ == nullptr) {
            engram_cpu_sub_mu_e(eng_buf, hk.h_mu_e.data(), T, d_eng);
        }
        const auto tg1 = std::chrono::steady_clock::now();
        gather_us += std::chrono::duration<double, std::micro>(tg1 - tg0).count();
    }
#ifdef ROOKERY_ENABLE_CUDA
    if (!hk.is_cpu() && state >= 1) {
        const auto th0 = std::chrono::steady_clock::now();
        cuda_ok(cudaSetDevice(hk.device), "engram async upload setDevice");
        cuda_ok(cudaMemcpyAsync(hk.d_params, hk.h_params_pin,
                                static_cast<size_t>(T) * sizeof(EngramRuntimeParams),
                                cudaMemcpyHostToDevice, hk.h2d_stream),
                "engram async params H2D");
        if (state >= 2) {
            cuda_ok(cudaMemcpyAsync(hk.d_engram_in, hk.h_engram_pin,
                                    static_cast<size_t>(T) * d_eng * sizeof(float),
                                    cudaMemcpyHostToDevice, hk.h2d_stream),
                    "engram async H2D copy");
        }
        cuda_ok(cudaStreamSynchronize(hk.h2d_stream), "engram async h2d sync");
        const auto th1 = std::chrono::steady_clock::now();
        h2d_us += std::chrono::duration<double, std::micro>(th1 - th0).count();
    }
#else
    (void) h2d_us;
#endif
}

void EngramSidecar::launch_async_gather(int T) {
    if (!async_worker_) {
        async_worker_ = std::make_unique<AsyncGatherWorker>(this);
    }
    async_pending_T_      = T;
    async_last_gather_us_ = 0.0;
    async_last_h2d_us_    = 0.0;
    async_stats_pending_  = true;
    for (size_t i = 0; i < hook_ready_n_; ++i) {
        hook_ready_[i].store(async_hook_state_[i] == 0, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(async_worker_->mtx);
        async_job_active_.store(true, std::memory_order_release);
        ++async_worker_->gen;
    }
    async_worker_->cv_start.notify_one();
    prof_.async_steps += 1;
}

void EngramSidecar::wait_for_hook_ready(int hi) {
    if (!async_worker_ || hi < 0 || static_cast<size_t>(hi) >= hook_ready_n_) return;
    if (hook_ready_[hi].load(std::memory_order_acquire)) return;
    const auto tw0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(async_worker_->mtx);
        async_worker_->cv_hook.wait(lk, [&]() {
            return hook_ready_[hi].load(std::memory_order_acquire) ||
                   !async_job_active_.load(std::memory_order_acquire);
        });
    }
    const auto tw1 = std::chrono::steady_clock::now();
    prof_.async_wait_us += std::chrono::duration<double, std::micro>(tw1 - tw0).count();
}

void EngramSidecar::free_gpu_buffers() noexcept {
    flush_async();
#ifdef ROOKERY_ENABLE_CUDA
    for (auto & hk : hooks_) {
        if (hk.is_cpu()) continue;
        cudaSetDevice(hk.device);
        auto freep = [](void * p) { if (p) cudaFree(p); };
        freep(hk.d_Av);
        freep(hk.d_Bv);
        freep(hk.d_Ak);
        freep(hk.d_Bk);
        freep(hk.d_gatew);
        freep(hk.d_engram_in);
        freep(hk.d_params);
        freep(hk.d_mid);
        freep(hk.d_val);
        freep(hk.d_key);
        freep(hk.d_hmean);
        if (hk.h_engram_pin) cudaFreeHost(hk.h_engram_pin);
        if (hk.h_params_pin) cudaFreeHost(hk.h_params_pin);
        if (hk.h2d_stream)   cudaStreamDestroy(hk.h2d_stream);
        if (hk.ev_start) cudaEventDestroy(hk.ev_start);
        if (hk.ev_stop)  cudaEventDestroy(hk.ev_stop);
    }
#endif
    hooks_.clear();
    layer_to_hook_.clear();
}

void EngramSidecar::init(const std::string & engram_path,
                         const BpeTokenizer * host_tokenizer,
                         const std::vector<int> & layer_to_device,
                         int d_host,
                         int hc,
                         int max_batch,
                         const std::string & adapter_path,
                         float global_scale,
                         const std::vector<int> & override_host_layers,
                         const std::string & host_arch) {
    free_gpu_buffers();

    host_tok_             = host_tokenizer;
    host_arch_            = host_arch;
    d_host_               = d_host;
    hc_                   = hc;
    max_batch_            = max_batch;
    default_params_       = EngramRuntimeParams{};
    default_params_.scale = global_scale;
    manifest_             = EngramAdapterManifest{};
    seq_states_.clear();

    table_.open(engram_path);
    same_tokenizer_ = (host_tok_ != nullptr && table_.has_tokenizer() &&
                       host_tok_->matches_vocab(table_.tokenizer()));
    if (same_tokenizer_) {
        std::printf("  [EngramSidecar] Identical host/table vocab (%zu tokens) -> O(1) direct token-ID passthrough enabled!\n",
                    host_tok_->vocab_size());
    }
    layer_to_hook_.assign(layer_to_device.size(), -1);

    if (!adapter_path.empty()) {
        load_rkad_adapter(adapter_path, layer_to_device);
        if (manifest_.default_gate_bias != 0.0f) {
            default_params_.gate_bias = manifest_.default_gate_bias;
        }
    } else {
        init_zero_shot_projection(layer_to_device, override_host_layers);
    }

    // Allocate staging/scratch buffers: CPU vectors for device < 0, fixed-address pinned+device for GPU
    const int d_eng = table_.cfg().engram_dim();
    for (size_t i = 0; i < hooks_.size(); ++i) {
        auto & hk = hooks_[i];
        if (hk.is_cpu()) {
            hk.ensure_cpu_batch(max_batch_, d_eng, d_host_);
            std::fill(hk.h_engram_cpu.begin(), hk.h_engram_cpu.end(), 0.0f);
            std::fill(hk.h_params_cpu.begin(), hk.h_params_cpu.end(), EngramRuntimeParams{0.0f, 0.0f, 0.0f, 0.0f});
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            hk.h_engram_pin = pin_alloc<float>(static_cast<size_t>(max_batch_) * d_eng);
            hk.d_engram_in  = dev_alloc<float>(hk.device, static_cast<size_t>(max_batch_) * d_eng);
            hk.h_params_pin = pin_alloc<EngramRuntimeParams>(static_cast<size_t>(max_batch_));
            hk.d_params     = dev_alloc<EngramRuntimeParams>(hk.device, static_cast<size_t>(max_batch_));
            hk.d_mid        = dev_alloc<float>(hk.device, static_cast<size_t>(max_batch_) * std::max(hk.rank, 1));
            hk.d_val        = dev_alloc<float>(hk.device, static_cast<size_t>(max_batch_) * d_host_);
            if (hk.d_Ak != nullptr) {
                hk.d_key = dev_alloc<float>(hk.device, static_cast<size_t>(max_batch_) * d_host_);
            }
            hk.d_hmean = dev_alloc<float>(hk.device, static_cast<size_t>(max_batch_) * d_host_);
            cuda_ok(cudaSetDevice(hk.device), "engram memset setDevice");
            cuda_ok(cudaStreamCreateWithFlags(&hk.h2d_stream, cudaStreamNonBlocking), "engram h2d stream");
            cuda_ok(cudaEventCreate(&hk.ev_start), "engram event start");
            cuda_ok(cudaEventCreate(&hk.ev_stop),  "engram event stop");
            cuda_ok(cudaMemset(hk.d_engram_in, 0, static_cast<size_t>(max_batch_) * d_eng * sizeof(float)), "engram memset");
            for (int t = 0; t < max_batch_; ++t) {
                hk.h_params_pin[t] = EngramRuntimeParams{0.0f, 0.0f, 0.0f, 0.0f};
            }
            cuda_ok(cudaMemcpy(hk.d_params, hk.h_params_pin,
                               static_cast<size_t>(max_batch_) * sizeof(EngramRuntimeParams),
                               cudaMemcpyHostToDevice), "engram params init");
        }
#endif
        layer_to_hook_[hk.target_host_layer] = static_cast<int>(i);
    }

    scratch_hook_rows_.resize(hooks_.size());
    scratch_hook_valid_.resize(hooks_.size());

    // Build ascending host-layer execution order for progressive per-hook async completion
    hook_order_.resize(hooks_.size());
    for (size_t i = 0; i < hooks_.size(); ++i) hook_order_[i] = static_cast<int>(i);
    std::sort(hook_order_.begin(), hook_order_.end(), [&](int a, int b) {
        return hooks_[a].target_host_layer < hooks_[b].target_host_layer;
    });
    hook_ready_n_ = hooks_.size();
    hook_ready_   = std::make_unique<std::atomic<bool>[]>(std::max<size_t>(1, hook_ready_n_));
    for (size_t i = 0; i < std::max<size_t>(1, hook_ready_n_); ++i) {
        hook_ready_[i].store(true, std::memory_order_relaxed);
    }
    async_hook_state_.assign(hooks_.size(), 0);
    if (const char * ev = std::getenv("ROOKERY_ENGRAM_ASYNC_OVERLAP")) {
        if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0) {
            async_overlap_mode_ = 0;
        } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 || std::strcmp(ev, "true") == 0) {
            async_overlap_mode_ = 1;
        } else {
            async_overlap_mode_ = -1;
        }
    } else {
        async_overlap_mode_ = -1;
    }

    std::printf("EngramSidecar attached: %zu hook(s), d_engram=%d -> d_host=%d, global_scale=%.4f, gate_bias=%.3f, mode=%s (RKAD v%u%s)\n",
                hooks_.size(), d_eng, d_host_, default_params_.scale, default_params_.gate_bias,
                adapter_path.empty() ? "zero-shot-ortho" : adapter_path.c_str(),
                manifest_.format_version,
                manifest_.calibration.empty() ? "" : (", " + manifest_.calibration).c_str());
    for (size_t i = 0; i < hooks_.size(); ++i) {
        if (hooks_[i].is_cpu()) {
            std::printf("  hook[%zu]: engram_layer=%d -> host_layer=%d (CPU, rank=%d, gated=%s, centered=%s, scale=%.4f, clip=%.3f)\n",
                        i, hooks_[i].src_engram_layer, hooks_[i].target_host_layer,
                        hooks_[i].rank, hooks_[i].has_gate() ? "yes" : "no",
                        hooks_[i].h_mu_e.empty() ? "no" : "yes",
                        hooks_[i].scale, hooks_[i].default_delta_clip);
        } else {
            std::printf("  hook[%zu]: engram_layer=%d -> host_layer=%d (GPU%d, rank=%d, gated=%s, centered=%s, scale=%.4f, clip=%.3f)\n",
                        i, hooks_[i].src_engram_layer, hooks_[i].target_host_layer, hooks_[i].device,
                        hooks_[i].rank, hooks_[i].has_gate() ? "yes" : "no",
                        hooks_[i].h_mu_e.empty() ? "no" : "yes",
                        hooks_[i].scale, hooks_[i].default_delta_clip);
        }
    }

    // Compute deterministic 64-bit FNV-1a adapter fingerprint for prefix-cache invalidation.
    adapter_path_ = adapter_path;
    // Compute deterministic fingerprints over adapter metadata/content, .rkex/.rkim artifact identity,
    // and exact target hook layer placement so any swap/re-hook invalidates prefix cache!
    {
        auto mix_into = [](uint64_t & h, const void * p, size_t n) {
            const auto * b = static_cast<const uint8_t *>(p);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(b[i]);
                h *= 1099511628211ULL;
            }
        };
        auto mix_str = [&](uint64_t & h, const std::string & s) {
            const uint64_t sz = static_cast<uint64_t>(s.size());
            mix_into(h, &sz, sizeof(sz));
            if (!s.empty()) mix_into(h, s.data(), s.size());
        };
        auto mix_u64 = [&](uint64_t & h, uint64_t v) { mix_into(h, &v, sizeof(v)); };
        auto mix_f32 = [&](uint64_t & h, float v) {
            if (v == 0.0f) v = 0.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            mix_into(h, &bits, sizeof(bits));
        };

        // 1. Exact hook-set / layer placement fingerprint
        uint64_t hl_fp = 14695981039346656037ULL;
        mix_u64(hl_fp, static_cast<uint64_t>(hooks_.size()));
        for (const auto & hk : hooks_) {
            mix_u64(hl_fp, static_cast<uint64_t>(hk.target_host_layer));
            mix_u64(hl_fp, static_cast<uint64_t>(hk.src_engram_layer));
            mix_u64(hl_fp, static_cast<uint64_t>(hk.rank));
            mix_f32(hl_fp, hk.scale);
            mix_f32(hl_fp, hk.default_delta_clip);
            const uint8_t flags = static_cast<uint8_t>(
                (hk.has_gate() ? 1u : 0u) |
                (!hk.h_mu_e.empty() ? 2u : 0u) |
                (hk.nonlinear_silu ? 4u : 0u) |
                (hk.channel_gate ? 8u : 0u));
            mix_into(hl_fp, &flags, 1);
        }
        hook_layers_fingerprint_ = hl_fp;

        // 2. Artifact identity fingerprint (.rkex/.rkim + RKAD v3 manifest JSON)
        uint64_t art_fp = 14695981039346656037ULL;
        mix_u64(art_fp, manifest_.format_version);
        mix_str(art_fp, manifest_.schema);
        mix_str(art_fp, manifest_.calibration);
        mix_str(art_fp, manifest_.rkex_id);
        mix_str(art_fp, manifest_.rkim_id);
        mix_str(art_fp, manifest_json_);
        artifact_identity_fingerprint_ = art_fp;

        // 3. Full adapter fingerprint (includes path, manifest, hooks, and file content sample when on disk)
        uint64_t h = 14695981039346656037ULL;
        mix_str(h, adapter_path_);
        mix_u64(h, manifest_.format_version);
        mix_str(h, manifest_.schema);
        mix_str(h, manifest_.provider_fingerprint);
        mix_str(h, manifest_.calibration);
        mix_str(h, manifest_.rkex_id);
        mix_str(h, manifest_.rkim_id);
        mix_u64(h, hl_fp);
        mix_u64(h, art_fp);
        if (!adapter_path_.empty()) {
            FILE * afp = std::fopen(adapter_path_.c_str(), "rb");
            if (afp) {
                std::fseek(afp, 0, SEEK_END);
                const long fsz = std::ftell(afp);
                if (fsz > 0) {
                    mix_u64(h, static_cast<uint64_t>(fsz));
                    const size_t n_read = std::min<size_t>(static_cast<size_t>(fsz), 65536u);
                    std::vector<uint8_t> buf(n_read);
                    std::fseek(afp, 0, SEEK_SET);
                    if (std::fread(buf.data(), 1, n_read, afp) == n_read) {
                        mix_into(h, buf.data(), n_read);
                    }
                    if (static_cast<size_t>(fsz) > n_read) {
                        std::fseek(afp, fsz - static_cast<long>(std::min<size_t>(static_cast<size_t>(fsz), 4096u)), SEEK_SET);
                        const size_t tail_n = std::min<size_t>(static_cast<size_t>(fsz), 4096u);
                        if (std::fread(buf.data(), 1, tail_n, afp) == tail_n) {
                            mix_into(h, buf.data(), tail_n);
                        }
                    }
                }
                std::fclose(afp);
            }
        }
        adapter_fingerprint_ = h;
    }
}

void EngramSidecar::init_zero_shot_projection(const std::vector<int> & layer_to_device,
                                              const std::vector<int> & override_host_layers) {
    const int n_host = static_cast<int>(layer_to_device.size());
    const int n_eng  = std::max(1, table_.cfg().n_layers);
    const int d_eng  = table_.cfg().engram_dim();
    constexpr int kDefaultRank = 128;

    std::vector<int> targets = override_host_layers;
    if (targets.empty()) {
        if (!table_.cfg().source_layers.empty()) {
            for (int sl : table_.cfg().source_layers) {
                int hl = std::clamp(sl, 0, n_host - 1);
                targets.push_back(hl);
            }
        } else {
            for (int e = 0; e < std::min(n_eng, 4); ++e) {
                targets.push_back(std::clamp((e + 1) * n_host / (std::min(n_eng, 4) + 1), 0, n_host - 1));
            }
        }
    }

    hooks_.resize(targets.size());
    std::mt19937 rng(20261123u);
    const float std_a = 1.0f / std::sqrt(static_cast<float>(d_eng));
    const float std_b = 1.0f / std::sqrt(static_cast<float>(kDefaultRank));
    std::normal_distribution<float> dist_a(0.0f, std_a);
    std::normal_distribution<float> dist_b(0.0f, std_b);

    std::vector<float> h_A(static_cast<size_t>(kDefaultRank) * d_eng);
    std::vector<float> h_B(static_cast<size_t>(d_host_) * kDefaultRank);

    for (size_t i = 0; i < targets.size(); ++i) {
        auto & hk = hooks_[i];
        hk.target_host_layer = std::clamp(targets[i], 0, n_host - 1);
        hk.src_engram_layer  = static_cast<int>(i) % n_eng;
#ifdef ROOKERY_ENABLE_CUDA
        hk.device            = layer_to_device[hk.target_host_layer];
#else
        hk.device            = -1;
#endif
        hk.scale             = 1.0f;
        hk.rank              = kDefaultRank;

        for (float & v : h_A) v = dist_a(rng);
        for (float & v : h_B) v = dist_b(rng);

        if (hk.is_cpu()) {
            hk.h_Av = h_A;
            hk.h_Bv = h_B;
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            std::vector<uint16_t> h_A16(h_A.size()), h_B16(h_B.size());
            for (size_t k = 0; k < h_A.size(); ++k) h_A16[k] = f32_to_f16_bits(h_A[k]);
            for (size_t k = 0; k < h_B.size(); ++k) h_B16[k] = f32_to_f16_bits(h_B[k]);
            hk.d_Av = dev_alloc<uint16_t>(hk.device, h_A16.size());
            hk.d_Bv = dev_alloc<uint16_t>(hk.device, h_B16.size());
            cuda_ok(cudaMemcpy(hk.d_Av, h_A16.data(), h_A16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy zero-shot A16");
            cuda_ok(cudaMemcpy(hk.d_Bv, h_B16.data(), h_B16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy zero-shot B16");
        }
#endif
    }
}

void EngramSidecar::load_rkad_adapter(const std::string & adapter_path,
                                      const std::vector<int> & layer_to_device) {
    FILE * fp = std::fopen(adapter_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Failed to open Engram adapter: " + adapter_path);

    char magic[4]{};
    uint32_t hdr[6]{}; // version, n_hooks, d_engram, d_host, default_rank, has_gate_or_flags
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "RKAD", 4) != 0 ||
        std::fread(hdr, sizeof(uint32_t), 6, fp) != 6) {
        std::fclose(fp);
        throw std::runtime_error("Invalid RKAD adapter header in: " + adapter_path);
    }

    const uint32_t version  = hdr[0];
    const uint32_t n_hooks  = hdr[1];
    const uint32_t d_engram = hdr[2];
    const uint32_t d_host   = hdr[3];
    const uint32_t rank_hdr = hdr[4];
    const uint32_t has_gate_hdr = hdr[5];

    if ((version != 1 && version != 2 && version != 3) ||
        static_cast<int>(d_engram) != table_.cfg().engram_dim() ||
        static_cast<int>(d_host) != d_host_) {
        std::fclose(fp);
        throw std::runtime_error("RKAD adapter version/dimension mismatch (v" + std::to_string(version) +
                                 ", d_engram=" + std::to_string(d_engram) +
                                 " vs table " + std::to_string(table_.cfg().engram_dim()) +
                                 ", d_host=" + std::to_string(d_host) +
                                 " vs host " + std::to_string(d_host_) + ")");
    }

    const int n_host = static_cast<int>(layer_to_device.size());
    const int n_eng  = std::max(1, table_.cfg().n_layers);

    manifest_.format_version = version;
    if (version >= 3) {
        uint32_t manifest_len = 0;
        if (std::fread(&manifest_len, sizeof(uint32_t), 1, fp) != 1 || manifest_len > 1024u * 1024u) {
            std::fclose(fp);
            throw std::runtime_error("Invalid RKAD v3 manifest length in: " + adapter_path);
        }
        std::string manifest_str(manifest_len, '\0');
        if (manifest_len > 0 && std::fread(manifest_str.data(), 1, manifest_len, fp) != manifest_len) {
            std::fclose(fp);
            throw std::runtime_error("Unexpected EOF reading RKAD v3 manifest JSON");
        }
        try {
            manifest_ = validate_rkad_v3_manifest(manifest_str, table_.cfg(), host_arch_, n_host, d_host_, hc_);
            manifest_json_ = std::move(manifest_str);
        } catch (...) {
            std::fclose(fp);
            throw;
        }
    }

    hooks_.resize(n_hooks);

    auto read_weights_f16 = [&](int dev, size_t n_elems, std::vector<float> & cpu_dst, uint16_t *& gpu_dst) {
        std::vector<float> tmp(n_elems);
        if (std::fread(tmp.data(), sizeof(float), n_elems, fp) != n_elems) {
            std::fclose(fp);
            throw std::runtime_error("Unexpected EOF reading RKAD adapter weights");
        }
        if (dev < 0) {
            cpu_dst = std::move(tmp);
            gpu_dst = nullptr;
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            std::vector<uint16_t> tmp16(n_elems);
            for (size_t k = 0; k < n_elems; ++k) tmp16[k] = f32_to_f16_bits(tmp[k]);
            gpu_dst = dev_alloc<uint16_t>(dev, n_elems);
            cuda_ok(cudaMemcpy(gpu_dst, tmp16.data(), n_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload RKAD weight f16");
        }
#endif
    };

    auto read_weights_f32 = [&](int dev, size_t n_elems, std::vector<float> & cpu_dst, float *& gpu_dst) {
        std::vector<float> tmp(n_elems);
        if (std::fread(tmp.data(), sizeof(float), n_elems, fp) != n_elems) {
            std::fclose(fp);
            throw std::runtime_error("Unexpected EOF reading RKAD adapter weights");
        }
        if (dev < 0) {
            cpu_dst = std::move(tmp);
            gpu_dst = nullptr;
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            gpu_dst = dev_alloc<float>(dev, n_elems);
            cuda_ok(cudaMemcpy(gpu_dst, tmp.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice), "upload RKAD weight f32");
        }
#endif
    };

    for (uint32_t i = 0; i < n_hooks; ++i) {
        int32_t  meta_i[2]{};
        float    scale      = 1.0f;
        uint32_t hook_rank  = rank_hdr;
        bool     has_mu_e   = (version >= 2);
        bool     has_gate   = (has_gate_hdr != 0);
        bool     nonlinear_silu = false;
        bool     channel_gate   = false;
        float    delta_clip = 0.0f;

        if (std::fread(meta_i, sizeof(int32_t), 2, fp) != 2 || std::fread(&scale, sizeof(float), 1, fp) != 1) {
            std::fclose(fp);
            throw std::runtime_error("Unexpected EOF reading RKAD hook metadata");
        }
        if (version >= 3) {
            uint32_t h_extra[2]{}; // hook_rank, hook_flags (bit0=mu_e, bit1=gate, bit2=delta_clip, bit3=silu, bit4=ch_gate)
            if (std::fread(h_extra, sizeof(uint32_t), 2, fp) != 2 ||
                std::fread(&delta_clip, sizeof(float), 1, fp) != 1) {
                std::fclose(fp);
                throw std::runtime_error("Unexpected EOF reading RKAD v3 hook extension metadata");
            }
            hook_rank      = h_extra[0];
            has_mu_e       = (h_extra[1] & 1u) != 0;
            has_gate       = (h_extra[1] & 2u) != 0;
            if ((h_extra[1] & 4u) == 0) delta_clip = 0.0f;
            nonlinear_silu = (h_extra[1] & 8u) != 0;
            channel_gate   = (h_extra[1] & 16u) != 0;

            // Strict bounds checking in v3 (no silent clamping!)
            if (meta_i[0] < 0 || meta_i[0] >= n_host) {
                std::fclose(fp);
                throw std::runtime_error("RKAD v3 hook[" + std::to_string(i) + "] target_host_layer=" +
                                         std::to_string(meta_i[0]) + " out of range [0, " + std::to_string(n_host) + ")");
            }
            if (meta_i[1] < 0 || meta_i[1] >= n_eng) {
                std::fclose(fp);
                throw std::runtime_error("RKAD v3 hook[" + std::to_string(i) + "] src_engram_layer=" +
                                         std::to_string(meta_i[1]) + " out of range [0, " + std::to_string(n_eng) + ")");
            }
        }

        auto & hk = hooks_[i];
        hk.target_host_layer  = std::clamp(meta_i[0], 0, n_host - 1);
        hk.src_engram_layer   = std::clamp(meta_i[1], 0, n_eng - 1);
#ifdef ROOKERY_ENABLE_CUDA
        hk.device             = layer_to_device[hk.target_host_layer];
#else
        hk.device             = -1;
#endif
        hk.scale              = scale;
        hk.default_delta_clip = delta_clip;
        hk.nonlinear_silu     = nonlinear_silu;
        hk.channel_gate       = channel_gate;
        hk.rank               = static_cast<int>(hook_rank);
        hk.h_mu_e.clear();

        if (has_mu_e) {
            hk.h_mu_e.resize(d_engram);
            if (std::fread(hk.h_mu_e.data(), sizeof(float), d_engram, fp) != d_engram) {
                std::fclose(fp);
                throw std::runtime_error("Unexpected EOF reading RKAD mu_E vector");
            }
        }

        if (hook_rank == 0) {
            read_weights_f16(hk.device, static_cast<size_t>(d_host) * d_engram, hk.h_Av, hk.d_Av);
        } else {
            read_weights_f16(hk.device, static_cast<size_t>(hook_rank) * d_engram, hk.h_Av, hk.d_Av);
            read_weights_f16(hk.device, static_cast<size_t>(d_host) * hook_rank, hk.h_Bv, hk.d_Bv);
        }
        if (has_gate) {
            if (hook_rank == 0) {
                read_weights_f16(hk.device, static_cast<size_t>(d_host) * d_engram, hk.h_Ak, hk.d_Ak);
            } else {
                read_weights_f16(hk.device, static_cast<size_t>(hook_rank) * d_engram, hk.h_Ak, hk.d_Ak);
                read_weights_f16(hk.device, static_cast<size_t>(d_host) * hook_rank, hk.h_Bk, hk.d_Bk);
            }
            read_weights_f32(hk.device, static_cast<size_t>(hc_) * d_host, hk.h_gatew, hk.d_gatew);
        }
    }
    std::fclose(fp);
}

void EngramSidecar::enable_calibration_dump(const std::string & out_path, bool dump_delta) {
    flush_async();
    close_calibration_dump();
    dump_delta_ = dump_delta;
    delta_next_to_hook_.assign(layer_to_hook_.size(), -1);
    dump_h_prev_.assign(hooks_.size(), {});
    if (dump_delta_) {
        for (size_t i = 0; i < hooks_.size(); ++i) {
            const int next_l = hooks_[i].target_host_layer + 1;
            if (next_l < static_cast<int>(delta_next_to_hook_.size())) {
                delta_next_to_hook_[next_l] = static_cast<int>(i);
            }
        }
    }

    dump_fp_ = std::fopen(out_path.c_str(), "wb");
    if (!dump_fp_) throw std::runtime_error("Failed to open calibration dump path: " + out_path);

    const char magic[4] = {'R', 'K', 'P', 'R'};
    uint32_t hdr[4] = {1u, static_cast<uint32_t>(hooks_.size()),
                       static_cast<uint32_t>(table_.cfg().engram_dim()), static_cast<uint32_t>(d_host_)};
    uint64_t zero_cnt = 0;
    std::fwrite(magic, 1, 4, dump_fp_);
    std::fwrite(hdr, sizeof(uint32_t), 4, dump_fp_);
    std::fwrite(&zero_cnt, sizeof(uint64_t), 1, dump_fp_);
    for (const auto & hk : hooks_) {
        int32_t pair[2] = {hk.target_host_layer, hk.src_engram_layer};
        std::fwrite(pair, sizeof(int32_t), 2, dump_fp_);
    }
    dump_records_ = 0;
    std::printf("EngramSidecar calibration pair dump enabled (mode=%s) -> %s\n",
                dump_delta_ ? "delta(H_{L+1}-H_L)" : "state(H_L)", out_path.c_str());
}

void EngramSidecar::close_calibration_dump() {
    if (!dump_fp_) return;
    std::fseek(dump_fp_, 20, SEEK_SET);
    std::fwrite(&dump_records_, sizeof(uint64_t), 1, dump_fp_);
    std::fclose(dump_fp_);
    dump_fp_ = nullptr;
    std::printf("EngramSidecar calibration dump closed (%llu paired token records written)\n",
                static_cast<unsigned long long>(dump_records_));
}

void EngramSidecar::enable_tail_ce_dump(const std::string & out_path, int target_host_layer, int src_engram_layer) {
    flush_async();
    close_tail_ce_dump();
    ce_target_layer_ = target_host_layer;
    ce_src_layer_    = src_engram_layer;
    ce_tokens_       = 0;
    ce_seq_state_.clear();

    ce_fp_ = std::fopen(out_path.c_str(), "wb");
    if (!ce_fp_) throw std::runtime_error("Failed to open tail-CE dump path: " + out_path);

    const int n_dump_layers = (ce_src_layer_ >= 0) ? 1 : std::max(1, table_.cfg().n_layers);
    const char magic[4] = {'R', 'K', 'C', 'E'};
    uint32_t hdr[6] = {
        1u,
        static_cast<uint32_t>(n_dump_layers),
        static_cast<uint32_t>(table_.cfg().engram_dim()),
        static_cast<uint32_t>(d_host_),
        static_cast<uint32_t>(hc_),
        static_cast<uint32_t>(target_host_layer)
    };
    uint64_t zero_tok = 0;
    std::fwrite(magic, 1, 4, ce_fp_);
    std::fwrite(hdr, sizeof(uint32_t), 6, ce_fp_);
    std::fwrite(&zero_tok, sizeof(uint64_t), 1, ce_fp_);
    std::printf("EngramSidecar tail-CE dump enabled (layer=%d, src_layer=%d, n_eng_layers=%u, d_engram=%u, hc=%u, d_host=%u) -> %s\n",
                target_host_layer, ce_src_layer_, hdr[1], hdr[2], hdr[4], hdr[3], out_path.c_str());
}

void EngramSidecar::close_tail_ce_dump() {
    if (!ce_fp_) return;
    std::fseek(ce_fp_, 28, SEEK_SET);
    std::fwrite(&ce_tokens_, sizeof(uint64_t), 1, ce_fp_);
    std::fclose(ce_fp_);
    ce_fp_ = nullptr;
    std::printf("EngramSidecar tail-CE dump closed (%llu tokens written)\n",
                static_cast<unsigned long long>(ce_tokens_));
}

void EngramSidecar::advance_seq_state(EngramSeqState & st,
                                      const std::vector<int32_t> & host_tokens,
                                      int start_pos,
                                      std::vector<int32_t> & out_src_window,
                                      std::vector<int32_t> & out_aligned_pos) const {
    const int T = static_cast<int>(host_tokens.size());
    out_aligned_pos.assign(T, 0);
    out_src_window.clear();

    if (start_pos == 0) {
        st.clear();
    } else if (start_pos < static_cast<int>(st.host_byte_ends.size()) ||
               start_pos < static_cast<int>(st.src_seq_cache.size())) {
        st.rollback_to(start_pos);
    }

    if (host_tok_ == nullptr || !table_.has_tokenizer() || same_tokenizer_) {
        // Direct token-ID passthrough: emit only the minimal O(T + ngram_size) window
        // so long-context (256K-1M) decode never copies the full sequence history!
        const int n_ctx_need = std::max(0, table_.cfg().ngram_size - 1);
        const int base = static_cast<int>(st.src_seq_cache.size());
        for (int i = 0; i < T; ++i) {
            st.src_seq_cache.push_back(host_tokens[i]);
        }
        const int win_start = std::max(0, base - n_ctx_need);
        const int win_end   = base + T;
        out_src_window.assign(st.src_seq_cache.begin() + win_start,
                              st.src_seq_cache.begin() + win_end);
        for (int i = 0; i < T; ++i) {
            out_aligned_pos[i] = (base - win_start) + i;
        }
        return;
    }

    const int n_ctx_need = std::max(1, table_.cfg().ngram_size - 1);
    for (int i = 0; i < T; ++i) {
        st.rolling_text.append(host_tok_->decode_token(host_tokens[i]));
        st.host_byte_ends.push_back(st.rolling_text.size());
    }

    const size_t committed_bytes = st.committed_src_ends.empty() ? 0 : st.committed_src_ends.back();
    const std::string tail_text  = (committed_bytes > 0) ? st.rolling_text.substr(committed_bytes) : st.rolling_text;
    const auto tail_src = table_.tokenizer().encode(tail_text, false, false);
    const int n_tail = static_cast<int>(tail_src.size());

    // Build absolute byte ends for tail tokens (O(1) per token via cached token_byte_len!)
    std::vector<size_t> tail_ends(n_tail);
    {
        size_t cb = committed_bytes;
        for (int j = 0; j < n_tail; ++j) {
            cb += table_.tokenizer().token_byte_len(tail_src[j]);
            tail_ends[j] = cb;
        }
    }

    // Build compact source window = [last (ngram_size - 1) committed tokens] + [tail_src]
    const int n_comm = static_cast<int>(st.committed_src_tokens.size());
    const int prefix_take = std::min(n_comm, n_ctx_need);
    out_src_window.reserve(static_cast<size_t>(prefix_take + n_tail));
    for (int k = n_comm - prefix_take; k < n_comm; ++k) {
        out_src_window.push_back(st.committed_src_tokens[k]);
    }
    for (int j = 0; j < n_tail; ++j) {
        out_src_window.push_back(tail_src[j]);
    }

    // Align each incoming host token's byte end to its owning source token in `out_src_window`
    int j = 0;
    for (int i = 0; i < T; ++i) {
        const size_t target_b = st.host_byte_ends[start_pos + i];
        while (j + 1 < n_tail && tail_ends[j] < target_b) ++j;
        out_aligned_pos[i] = (n_tail > 0) ? (prefix_take + j) : std::max(0, prefix_take - 1);
    }

    // Advance boundary-anchored commit cursor: keep a 48-byte safety guard behind rolling_text.size(),
    // and commit everything strictly up to the LATEST pre-tokenizer-safe BPE cut <= end - 48!
    // If space-less text exceeds kMaxUncommittedTail bytes without a whitespace cut, commit up to the
    // latest provider token boundary <= max_c so memory & retokenization remain strictly O(1) bounded.
    constexpr size_t kCommitGuard = 48;
    constexpr size_t kMaxUncommittedTail = 1024;
    if (st.rolling_text.size() > committed_bytes + kCommitGuard + 16) {
        const size_t min_c = committed_bytes + 1;
        const size_t max_c = st.rolling_text.size() - kCommitGuard;
        const size_t cut = find_safe_bpe_cut(st.rolling_text, min_c, max_c, kMaxUncommittedTail);
        int commit_k = -1;
        if (cut > committed_bytes) {
            for (int k = 0; k < n_tail; ++k) {
                if (tail_ends[k] == cut) { commit_k = k; break; }
                if (tail_ends[k] > cut) break;
            }
            // Fallback when bounded-tail UTF-8 cut landed inside a multi-char space-less BPE token:
            // commit up to the latest complete source token ending <= cut.
            if (commit_k < 0 && st.rolling_text.size() > committed_bytes + kMaxUncommittedTail) {
                for (int k = 0; k < n_tail; ++k) {
                    if (tail_ends[k] <= cut) commit_k = k;
                    else break;
                }
            }
        }
        if (commit_k >= 0) {
            for (int k = 0; k <= commit_k; ++k) {
                st.committed_src_tokens.push_back(tail_src[k]);
                st.committed_src_ends.push_back(tail_ends[k]);
            }
        }
    }
}

void EngramSidecar::set_tail_ce_targets(const std::vector<int32_t> & targets,
                                        const std::vector<int32_t> & host_tokens,
                                        int start_pos) {
    if (!ce_fp_) return;
    const int T      = static_cast<int>(host_tokens.size());
    const int n_eng  = std::max(1, table_.cfg().n_layers);
    const int e_beg  = (ce_src_layer_ >= 0 && ce_src_layer_ < n_eng) ? ce_src_layer_ : 0;
    const int e_end  = (ce_src_layer_ >= 0 && ce_src_layer_ < n_eng) ? (ce_src_layer_ + 1) : n_eng;
    const int n_dump = e_end - e_beg;
    const int d_eng  = table_.cfg().engram_dim();
    const int n_cols = table_.cfg().n_cols;

    ce_cur_targets_ = targets;
    if (mask_special_tokens_ && host_tok_ != nullptr) {
        for (int i = 0; i < T && i < static_cast<int>(ce_cur_targets_.size()); ++i) {
            if (host_tok_->is_special_token(host_tokens[i])) ce_cur_targets_[i] = -1;
        }
    }
    if (start_pos == 0) ce_seq_state_.clear();

    // Strictly causal per-token source addressing using the production incremental commit cache!
    std::vector<std::vector<int32_t>> layer_rows(n_dump, std::vector<int32_t>(static_cast<size_t>(T) * n_cols));
    std::vector<std::vector<float>>   layer_val(n_dump,  std::vector<float>(static_cast<size_t>(T) * n_cols));
    std::vector<int32_t> s_win, s_pos, s_ids;
    std::vector<float>   s_val;

    for (int i = 0; i < T; ++i) {
        advance_seq_state(ce_seq_state_, {host_tokens[i]}, start_pos + i, s_win, s_pos);
        for (int idx = 0; idx < n_dump; ++idx) {
            const int e = e_beg + idx;
            table_.hash_tokens(e, s_win, s_pos[0], 1, s_ids, s_val);
            std::memcpy(layer_rows[idx].data() + static_cast<size_t>(i) * n_cols, s_ids.data(), n_cols * sizeof(int32_t));
            std::memcpy(layer_val[idx].data()  + static_cast<size_t>(i) * n_cols, s_val.data(), n_cols * sizeof(float));
        }
    }

    ce_cur_e_f16_.assign(n_dump, std::vector<uint16_t>(static_cast<size_t>(T) * d_eng));
    std::vector<float> tmp_e(static_cast<size_t>(T) * d_eng);
    for (int idx = 0; idx < n_dump; ++idx) {
        table_.prefetch_rows(layer_rows[idx].data(), static_cast<int>(layer_rows[idx].size()));
        table_.gather_dequant_f32(layer_rows[idx].data(), layer_val[idx].data(), T, tmp_e.data());
        for (size_t k = 0; k < tmp_e.size(); ++k) ce_cur_e_f16_[idx][k] = f32_to_f16_bits(tmp_e[k]);
    }
}

bool EngramSidecar::verify_incremental_addressing(const std::vector<int32_t> & host_tokens,
                                                  int & out_tokens_checked,
                                                  int & out_src_tok_matches,
                                                  int & out_hash_col_matches,
                                                  int & out_hash_col_total,
                                                  bool verbose) {
    flush_async();
    out_tokens_checked   = 0;
    out_src_tok_matches  = 0;
    out_hash_col_matches = 0;
    out_hash_col_total   = 0;
    if (!host_tok_ || !table_.has_tokenizer() || host_tokens.empty()) return false;

    const int n_tok  = static_cast<int>(host_tokens.size());
    const int n_cols = table_.cfg().n_cols;
    const int n_eng  = std::max(1, table_.cfg().n_layers);

    // 1. Non-causal full-sequence reference (just to report lookahead skew)
    std::string full_text;
    std::vector<size_t> host_ends(n_tok);
    for (int i = 0; i < n_tok; ++i) {
        full_text.append(host_tok_->decode_token(host_tokens[i]));
        host_ends[i] = full_text.size();
    }
    const auto full_src = table_.tokenizer().encode(full_text, false, false);
    std::vector<size_t> full_src_ends(full_src.size());
    {
        size_t cb = 0;
        for (size_t j = 0; j < full_src.size(); ++j) {
            cb += table_.tokenizer().token_byte_len(full_src[j]);
            full_src_ends[j] = cb;
        }
    }
    std::vector<int> full_aligned(n_tok, 0);
    {
        int j = 0;
        for (int i = 0; i < n_tok; ++i) {
            while (j + 1 < static_cast<int>(full_src.size()) && full_src_ends[j] < host_ends[i]) ++j;
            full_aligned[i] = full_src.empty() ? 0 : j;
        }
    }

    // 2. Compare PRODUCTION incremental commit cache (`advance_seq_state`) token-by-token
    //    against the exact CAUSAL full-prefix oracle!
    EngramSeqState inc_st;
    std::string oracle_text;
    std::vector<int32_t> inc_win, inc_pos, ref_ids, inc_ids;
    std::vector<float>   ref_val, inc_val;
    int shown_mismatches = 0;
    int committed_steps  = 0;
    int noncausal_skew   = 0;
    size_t sum_tail_bytes = 0;

    for (int i = 0; i < n_tok; ++i) {
        oracle_text.append(host_tok_->decode_token(host_tokens[i]));
        const auto causal_full_src = table_.tokenizer().encode(oracle_text, false, false);
        const int  causal_idx      = std::max(0, static_cast<int>(causal_full_src.size()) - 1);

        const int32_t full_nc_tok = full_src.empty()        ? -1 : full_src[full_aligned[i]];
        const int32_t causal_tok  = causal_full_src.empty() ? -1 : causal_full_src[causal_idx];
        if (full_nc_tok != causal_tok) ++noncausal_skew;

        const size_t comm_before = inc_st.committed_src_ends.empty() ? 0 : inc_st.committed_src_ends.back();
        if (comm_before > 0) ++committed_steps;
        sum_tail_bytes += (oracle_text.size() - comm_before);

        advance_seq_state(inc_st, {host_tokens[i]}, i, inc_win, inc_pos);
        const int inc_idx = inc_pos[0];

        ++out_tokens_checked;
        const int32_t inc_tok = inc_win.empty() ? -1 : inc_win[inc_idx];
        if (causal_tok == inc_tok) ++out_src_tok_matches;

        for (int e = 0; e < n_eng; ++e) {
            table_.hash_tokens(e, causal_full_src, causal_idx, 1, ref_ids, ref_val);
            table_.hash_tokens(e, inc_win,         inc_idx,    1, inc_ids, inc_val);
            for (int c = 0; c < n_cols; ++c) {
                ++out_hash_col_total;
                if (ref_ids[c] == inc_ids[c] && ref_val[c] == inc_val[c]) {
                    ++out_hash_col_matches;
                } else if (verbose && shown_mismatches < 10) {
                    ++shown_mismatches;
                    std::printf("  [MISMATCH] pos=%d layer=%d col=%d comm_bytes=%zu causal_tok=%d('%s') inc_tok=%d('%s') ref_row=%d inc_row=%d\n",
                                i, e, c, comm_before, causal_tok, table_.tokenizer().decode_token(causal_tok).c_str(),
                                inc_tok, table_.tokenizer().decode_token(inc_tok).c_str(), ref_ids[c], inc_ids[c]);
                }
            }
        }
    }

    if (verbose) {
        std::printf("  (incremental commit cache active on %d / %d tokens, avg tail=%.1f bytes; non-causal prefill skew: %d / %d = %.2f%%)\n",
                    committed_steps, n_tok, static_cast<double>(sum_tail_bytes) / std::max(1, n_tok),
                    noncausal_skew, n_tok, 100.0 * noncausal_skew / std::max(1, n_tok));
    }

    return (out_src_tok_matches == out_tokens_checked) && (out_hash_col_matches == out_hash_col_total);
}

void EngramSidecar::prepare_step(const std::vector<int32_t> & host_tokens, int start_pos) {
    prepare_step(host_tokens, start_pos, default_params_, 0);
}

void EngramSidecar::prepare_step(const std::vector<int32_t> & host_tokens,
                                 int start_pos,
                                 const EngramRuntimeParams & params,
                                 int seq_id) {
    flush_async();
    const int T = static_cast<int>(host_tokens.size());
    if (T <= 0 || hooks_.empty()) return;

    const auto tp0 = std::chrono::steady_clock::now();

    auto & st = seq_states_[seq_id];
    advance_seq_state(st, host_tokens, start_pos, scratch_src_win_, scratch_aligned_pos_);

    const auto tp1 = std::chrono::steady_clock::now();

    const int d_eng  = table_.cfg().engram_dim();
    const int n_cols = table_.cfg().n_cols;

    // 1. Populate per-token runtime controls, hash active hooks, & fire non-blocking prefetches up front
    bool any_hook_gather = false;
    bool has_late_hook   = false;
    bool has_gpu_hook    = false;
    int  max_active_rows = 0;
    async_hook_state_.assign(hooks_.size(), 0);

    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        auto & hk = hooks_[hi];
        if (hk.scale == 0.0f && dump_fp_ == nullptr) continue;

        if (hk.is_cpu()) {
            hk.ensure_cpu_batch(T, d_eng, d_host_);
        } else if (T > max_batch_) {
            throw std::runtime_error("EngramSidecar::prepare_step batch T=" + std::to_string(T) +
                                     " exceeds GPU max_batch=" + std::to_string(max_batch_));
        }
        EngramRuntimeParams * par_buf = hk.params_host_buf();

        const float eff_scale = params.scale * hk.scale;
        const float eff_clip  = (params.delta_clip_ratio > 0.0f) ? params.delta_clip_ratio : hk.default_delta_clip;
        bool any_active = false;
        for (int t = 0; t < T; ++t) {
            const float tok_scale = resolve_token_scale(host_tokens[t], eff_scale);
            par_buf[t] = EngramRuntimeParams{tok_scale, params.gate_bias, eff_clip, 0.0f};
            if (tok_scale != 0.0f) any_active = true;
        }

        const bool need_gather = (any_active || dump_fp_ != nullptr);
        if (need_gather) {
            scratch_hook_rows_[hi].resize(static_cast<size_t>(T) * n_cols);
            scratch_hook_valid_[hi].resize(static_cast<size_t>(T) * n_cols);
            for (int i = 0; i < T; ++i) {
                table_.hash_tokens(hk.src_engram_layer, scratch_src_win_, scratch_aligned_pos_[i], 1,
                                   scratch_single_ids_, scratch_single_valid_);
                std::memcpy(scratch_hook_rows_[hi].data() + static_cast<size_t>(i) * n_cols,
                            scratch_single_ids_.data(), n_cols * sizeof(int32_t));
                std::memcpy(scratch_hook_valid_[hi].data() + static_cast<size_t>(i) * n_cols,
                            scratch_single_valid_.data(), n_cols * sizeof(float));
            }
            const int n_rows_h = static_cast<int>(scratch_hook_rows_[hi].size());
            async_hook_state_[hi] = 2;
            any_hook_gather = true;
            max_active_rows = std::max(max_active_rows, n_rows_h);
            if (hk.target_host_layer >= 1) has_late_hook = true;
            if (!hk.is_cpu()) has_gpu_hook = true;
        } else if (!hk.is_cpu()) {
            // GPU hook with zeroed params still needs params uploaded so graph kernels early-exit
            async_hook_state_[hi] = 1;
            has_gpu_hook = true;
        }
    }

    // Decide whether to overlap cold NVMe prefetch + gather + H2D asynchronously with host layers 0..L-1:
    // - Never async when scale==0 (no gather needed), during dumps, or during CUDA-graphed GPU T=1 decode.
    // - In auto mode, only trigger when NVMe prefetch is active and at least one hook sits at layer >= 1,
    //   keeping the warm-RAM T=1 hot path 100% inline with zero thread wakeups!
    const bool allow_gpu_async = !has_gpu_hook || (T > 1) || !cuda_graphs_enabled_;
    const bool auto_trigger    = table_.should_nvme_prefetch(max_active_rows) && has_late_hook;
    const bool use_async       = any_hook_gather && (dump_fp_ == nullptr) && (ce_fp_ == nullptr) &&
                                 allow_gpu_async && (async_overlap_mode_ != 0) &&
                                 (async_overlap_mode_ > 0 || auto_trigger);

    if (use_async) {
        const auto tp2 = std::chrono::steady_clock::now();
        launch_async_gather(T);
        prof_.steps += 1;
        prof_.tokens += static_cast<uint64_t>(T);
        prof_.tokenize_align_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();
        prof_.hash_prefetch_us  += std::chrono::duration<double, std::micro>(tp2 - tp1).count();
        return;
    }

    // Synchronous path: issue non-blocking prefetches for all active hooks up front before gathering
    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        if (async_hook_state_[hi] < 2) continue;
        table_.prefetch_rows(scratch_hook_rows_[hi].data(), static_cast<int>(scratch_hook_rows_[hi].size()));
    }

    const auto tp2 = std::chrono::steady_clock::now();

    // 2. Synchronous inline gather + dequant (+ optional RKAD v2/v3 mean-centering)
    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        if (async_hook_state_[hi] < 2) continue;
        auto & hk = hooks_[hi];
        float * eng_buf = hk.engram_host_buf();
        table_.gather_dequant_f32(scratch_hook_rows_[hi].data(), scratch_hook_valid_[hi].data(), T, eng_buf);
        // Never subtract mu_E when dumping calibration vectors (prevents double-centering!)
        if (!hk.h_mu_e.empty() && dump_fp_ == nullptr && ce_fp_ == nullptr) {
            engram_cpu_sub_mu_e(eng_buf, hk.h_mu_e.data(), T, d_eng);
        }
    }

    const auto tp3 = std::chrono::steady_clock::now();

    // 3. Upload fixed-address params & Engram inputs on each GPU hook's dedicated non-blocking H2D stream,
    //    then explicitly synchronize H2D completion before returning (skipped for CPU hooks).
#ifdef ROOKERY_ENABLE_CUDA
    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        auto & hk = hooks_[hi];
        if (hk.is_cpu() || async_hook_state_[hi] == 0) continue;
        cuda_ok(cudaSetDevice(hk.device), "engram upload setDevice");
        cuda_ok(cudaMemcpyAsync(hk.d_params, hk.h_params_pin,
                                static_cast<size_t>(T) * sizeof(EngramRuntimeParams),
                                cudaMemcpyHostToDevice, hk.h2d_stream),
                "engram params H2D");
        if (async_hook_state_[hi] >= 2) {
            cuda_ok(cudaMemcpyAsync(hk.d_engram_in, hk.h_engram_pin,
                                    static_cast<size_t>(T) * d_eng * sizeof(float),
                                    cudaMemcpyHostToDevice, hk.h2d_stream),
                    "engram H2D copy");
        }
    }
    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        auto & hk = hooks_[hi];
        if (hk.is_cpu() || async_hook_state_[hi] == 0) continue;
        cuda_ok(cudaSetDevice(hk.device), "engram sync setDevice");
        cuda_ok(cudaStreamSynchronize(hk.h2d_stream), "engram h2d sync");
    }
#endif

    const auto tp4 = std::chrono::steady_clock::now();
    prof_.steps += 1;
    prof_.tokens += static_cast<uint64_t>(T);
    prof_.tokenize_align_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();
    prof_.hash_prefetch_us  += std::chrono::duration<double, std::micro>(tp2 - tp1).count();
    prof_.gather_dequant_us += std::chrono::duration<double, std::micro>(tp3 - tp2).count();
    prof_.h2d_submit_us     += std::chrono::duration<double, std::micro>(tp4 - tp3).count();
}

void EngramSidecar::prepare_batch_step(const std::vector<int> & seq_ids,
                                       const std::vector<int32_t> & host_tokens,
                                       const std::vector<int32_t> & positions,
                                       const std::vector<EngramRuntimeParams> & per_token_params) {
    flush_async();
    const int T = static_cast<int>(host_tokens.size());
    if (T <= 0 || hooks_.empty()) return;
    if (static_cast<int>(seq_ids.size()) != T ||
        static_cast<int>(positions.size()) != T ||
        static_cast<int>(per_token_params.size()) != T) {
        throw std::runtime_error("EngramSidecar::prepare_batch_step size mismatch");
    }

    const auto tp0 = std::chrono::steady_clock::now();
    const int d_eng  = table_.cfg().engram_dim();
    const int n_cols = table_.cfg().n_cols;

    bool any_hook_gather = false;
    bool has_late_hook   = false;
    bool has_gpu_hook    = false;
    int  max_active_rows = 0;
    async_hook_state_.assign(hooks_.size(), 0);

    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        auto & hk = hooks_[hi];
        if (hk.scale == 0.0f) continue;
        if (hk.is_cpu()) {
            hk.ensure_cpu_batch(T, d_eng, d_host_);
        } else if (T > max_batch_) {
            throw std::runtime_error("EngramSidecar::prepare_step batch T=" + std::to_string(T) +
                                     " exceeds GPU max_batch=" + std::to_string(max_batch_));
        }
        EngramRuntimeParams * par_buf = hk.params_host_buf();
        bool any_active = false;
        for (int t = 0; t < T; ++t) {
            const float eff_scale = resolve_token_scale(host_tokens[t], per_token_params[t].scale * hk.scale);
            const float eff_clip  = (per_token_params[t].delta_clip_ratio > 0.0f)
                ? per_token_params[t].delta_clip_ratio : hk.default_delta_clip;
            par_buf[t] = EngramRuntimeParams{eff_scale, per_token_params[t].gate_bias, eff_clip, 0.0f};
            if (eff_scale != 0.0f) any_active = true;
        }
        if (any_active) {
            scratch_hook_rows_[hi].resize(static_cast<size_t>(T) * n_cols);
            scratch_hook_valid_[hi].resize(static_cast<size_t>(T) * n_cols);
            async_hook_state_[hi] = 2;
            any_hook_gather = true;
            max_active_rows = std::max(max_active_rows, T * n_cols);
            if (hk.target_host_layer >= 1) has_late_hook = true;
            if (!hk.is_cpu()) has_gpu_hook = true;
        } else if (!hk.is_cpu()) {
            async_hook_state_[hi] = 1;
            has_gpu_hook = true;
        }
    }

    std::vector<int32_t> s_win, s_pos;
    for (int t = 0; t < T; ++t) {
        auto & st = seq_states_[seq_ids[t]];
        advance_seq_state(st, {host_tokens[t]}, positions[t], s_win, s_pos);
        for (size_t hi = 0; hi < hooks_.size(); ++hi) {
            if (async_hook_state_[hi] < 2) continue;
            table_.hash_tokens(hooks_[hi].src_engram_layer, s_win, s_pos[0], 1,
                               scratch_single_ids_, scratch_single_valid_);
            std::memcpy(scratch_hook_rows_[hi].data() + static_cast<size_t>(t) * n_cols,
                        scratch_single_ids_.data(), n_cols * sizeof(int32_t));
            std::memcpy(scratch_hook_valid_[hi].data() + static_cast<size_t>(t) * n_cols,
                        scratch_single_valid_.data(), n_cols * sizeof(float));
        }
    }

    const auto tp1 = std::chrono::steady_clock::now();

    const bool allow_gpu_async = !has_gpu_hook || (T > 1) || !cuda_graphs_enabled_;
    const bool auto_trigger    = table_.should_nvme_prefetch(max_active_rows) && has_late_hook;
    const bool use_async       = any_hook_gather && (dump_fp_ == nullptr) && (ce_fp_ == nullptr) &&
                                 allow_gpu_async && (async_overlap_mode_ != 0) &&
                                 (async_overlap_mode_ > 0 || auto_trigger);

    if (use_async) {
        launch_async_gather(T);
        prof_.steps += 1;
        prof_.tokens += static_cast<uint64_t>(T);
        prof_.tokenize_align_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();
        return;
    }

    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        if (async_hook_state_[hi] < 2) continue;
        table_.prefetch_rows(scratch_hook_rows_[hi].data(), static_cast<int>(scratch_hook_rows_[hi].size()));
    }

    const auto tp2 = std::chrono::steady_clock::now();

    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        auto & hk = hooks_[hi];
        if (async_hook_state_[hi] == 0) continue;
        if (async_hook_state_[hi] >= 2) {
            float * eng_buf = hk.engram_host_buf();
            table_.gather_dequant_f32(scratch_hook_rows_[hi].data(), scratch_hook_valid_[hi].data(), T, eng_buf);
            if (!hk.h_mu_e.empty()) {
                engram_cpu_sub_mu_e(eng_buf, hk.h_mu_e.data(), T, d_eng);
            }
        }
#ifdef ROOKERY_ENABLE_CUDA
        if (!hk.is_cpu()) {
            cuda_ok(cudaSetDevice(hk.device), "engram batch upload setDevice");
            cuda_ok(cudaMemcpyAsync(hk.d_params, hk.h_params_pin,
                                    static_cast<size_t>(T) * sizeof(EngramRuntimeParams),
                                    cudaMemcpyHostToDevice, hk.h2d_stream),
                    "engram batch params H2D");
            if (async_hook_state_[hi] >= 2) {
                cuda_ok(cudaMemcpyAsync(hk.d_engram_in, hk.h_engram_pin,
                                        static_cast<size_t>(T) * d_eng * sizeof(float),
                                        cudaMemcpyHostToDevice, hk.h2d_stream),
                        "engram batch H2D");
            }
        }
#endif
    }
#ifdef ROOKERY_ENABLE_CUDA
    for (size_t hi = 0; hi < hooks_.size(); ++hi) {
        auto & hk = hooks_[hi];
        if (hk.is_cpu() || async_hook_state_[hi] == 0) continue;
        cuda_ok(cudaSetDevice(hk.device), "engram batch sync setDevice");
        cuda_ok(cudaStreamSynchronize(hk.h2d_stream), "engram batch h2d sync");
    }
#endif

    const auto tp3 = std::chrono::steady_clock::now();
    prof_.steps += 1;
    prof_.tokens += static_cast<uint64_t>(T);
    prof_.tokenize_align_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();
    prof_.hash_prefetch_us  += std::chrono::duration<double, std::micro>(tp2 - tp1).count();
    prof_.gather_dequant_us += std::chrono::duration<double, std::micro>(tp3 - tp2).count();
}

void EngramSidecar::on_post_layer(int layer_idx, int device, float * d_inpL, int n_tokens, int n_embd, int hc, cudaStream_t stream) {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_to_hook_.size()) return;
    (void) stream;

    const int  d_eng  = table_.cfg().engram_dim();
#ifdef ROOKERY_ENABLE_CUDA
    const bool on_cpu = (device < 0);
#else
    (void) device;
    const bool on_cpu = true;
#endif

    // Optional RKCE tail-CE dump at target layer
    if (ce_fp_ != nullptr && layer_idx == ce_target_layer_) {
        const size_t n_h = static_cast<size_t>(n_tokens) * hc * n_embd;
        ce_h_tmp_.resize(n_h);
        if (on_cpu) {
            std::memcpy(ce_h_tmp_.data(), d_inpL, n_h * sizeof(float));
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            cuda_ok(cudaMemcpyAsync(ce_h_tmp_.data(), d_inpL, n_h * sizeof(float), cudaMemcpyDeviceToHost, stream), "engram ce D2H");
            cuda_ok(cudaStreamSynchronize(stream), "engram ce sync");
        }
#endif

        std::vector<uint16_t> h_f16(n_h);
        for (size_t k = 0; k < n_h; ++k) h_f16[k] = f32_to_f16_bits(ce_h_tmp_[k]);

        const int32_t nt = n_tokens;
        std::fwrite(&nt, sizeof(int32_t), 1, ce_fp_);
        std::fwrite(ce_cur_targets_.data(), sizeof(int32_t), n_tokens, ce_fp_);
        std::fwrite(h_f16.data(), sizeof(uint16_t), n_h, ce_fp_);
        for (const auto & ef : ce_cur_e_f16_) {
            std::fwrite(ef.data(), sizeof(uint16_t), ef.size(), ce_fp_);
        }
        ce_tokens_ += static_cast<uint64_t>(n_tokens);
    }

    // If dump_delta_ is active and this layer is L+1 for some hook, compute H_{L+1} - H_L and write pair!
    if (dump_fp_ != nullptr && dump_delta_ &&
        layer_idx < static_cast<int>(delta_next_to_hook_.size()) && delta_next_to_hook_[layer_idx] >= 0) {
        const int hi_prev = delta_next_to_hook_[layer_idx];
        auto & hk_prev = hooks_[hi_prev];
        dump_h_tmp_.resize(static_cast<size_t>(n_tokens) * n_embd);
        if (on_cpu) {
            engram_cpu_mean_streams(d_inpL, dump_h_tmp_.data(), n_tokens, n_embd, hc);
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            float * d_tmp = (device == hk_prev.device) ? hk_prev.d_hmean : dev_alloc<float>(device, static_cast<size_t>(n_tokens) * n_embd);
            launch_engram_mean_streams(d_inpL, d_tmp, n_tokens, n_embd, hc, stream);
            cuda_ok(cudaMemcpyAsync(dump_h_tmp_.data(), d_tmp,
                                    static_cast<size_t>(n_tokens) * n_embd * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream), "engram delta D2H");
            cuda_ok(cudaStreamSynchronize(stream), "engram delta sync");
            if (device != hk_prev.device) cudaFree(d_tmp);
        }
#endif

        const auto & h0 = dump_h_prev_[hi_prev];
        if (h0.size() == dump_h_tmp_.size()) {
            for (size_t k = 0; k < dump_h_tmp_.size(); ++k) dump_h_tmp_[k] -= h0[k];
            const int32_t rec_hdr[2] = {hi_prev, n_tokens};
            std::fwrite(rec_hdr, sizeof(int32_t), 2, dump_fp_);
            std::fwrite(hk_prev.engram_host_buf(), sizeof(float), static_cast<size_t>(n_tokens) * d_eng, dump_fp_);
            std::fwrite(dump_h_tmp_.data(), sizeof(float), static_cast<size_t>(n_tokens) * n_embd, dump_fp_);
            dump_records_ += static_cast<uint64_t>(n_tokens);
        }
    }

    const int hi = layer_to_hook_[layer_idx];
    if (hi < 0) return;

    auto & hk = hooks_[hi];

    // If an asynchronous cold-NVMe gather was kicked off in prepare_step(), lazily join ONLY this hook here!
    // Fast path when background gather already completed during layers 0..L-1: single acquire load, zero lock!
#ifdef ROOKERY_ENABLE_CUDA
    if (!on_cpu && stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            cuda_graphs_enabled_ = true;
            flush_async();
        }
    }
#endif
    if (async_job_active_.load(std::memory_order_acquire) &&
        static_cast<size_t>(hi) < hook_ready_n_ &&
        !hook_ready_[hi].load(std::memory_order_acquire)) {
        wait_for_hook_ready(hi);
    }
    fold_async_stats_if_done();

    // Optional calibration pair dump (before injection, so target hidden state is unperturbed!)
    if (dump_fp_ != nullptr) {
        dump_h_tmp_.resize(static_cast<size_t>(n_tokens) * n_embd);
        if (on_cpu) {
            engram_cpu_mean_streams(d_inpL, dump_h_tmp_.data(), n_tokens, n_embd, hc);
        }
#ifdef ROOKERY_ENABLE_CUDA
        else {
            launch_engram_mean_streams(d_inpL, hk.d_hmean, n_tokens, n_embd, hc, stream);
            cuda_ok(cudaMemcpyAsync(dump_h_tmp_.data(), hk.d_hmean,
                                    static_cast<size_t>(n_tokens) * n_embd * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream), "engram dump D2H");
            cuda_ok(cudaStreamSynchronize(stream), "engram dump sync");
        }
#endif

        if (dump_delta_) {
            dump_h_prev_[hi] = dump_h_tmp_;
        } else {
            const int32_t rec_hdr[2] = {hi, n_tokens};
            std::fwrite(rec_hdr, sizeof(int32_t), 2, dump_fp_);
            std::fwrite(hk.engram_host_buf(), sizeof(float), static_cast<size_t>(n_tokens) * d_eng, dump_fp_);
            std::fwrite(dump_h_tmp_.data(), sizeof(float), static_cast<size_t>(n_tokens) * n_embd, dump_fp_);
            dump_records_ += static_cast<uint64_t>(n_tokens);
        }
    }

    // Permanently disabled hook (e.g. auto-gated off in adapter file): skip completely
    if (hk.scale == 0.0f) return;

    if (hk.is_cpu() || on_cpu) {
        const auto tp0 = std::chrono::steady_clock::now();
        hk.ensure_cpu_batch(n_tokens, d_eng, n_embd);

        const float *               e_in   = hk.h_engram_cpu.data();
        const EngramRuntimeParams * params = hk.h_params_cpu.data();
        float *                     mid    = hk.h_mid_cpu.data();
        float *                     val    = hk.h_val_cpu.data();

        if (hk.rank == 0) {
            engram_cpu_matvec_f32(e_in, hk.h_Av.data(), val, params, n_tokens, n_embd, d_eng);
        } else {
            engram_cpu_matvec_f32(e_in, hk.h_Av.data(), mid, params, n_tokens, hk.rank, d_eng);
            if (hk.nonlinear_silu) {
                const size_t n_mid = static_cast<size_t>(n_tokens) * hk.rank;
                for (size_t i = 0; i < n_mid; ++i) mid[i] = mid[i] / (1.0f + std::exp(-mid[i]));
            }
            engram_cpu_matvec_f32(mid,  hk.h_Bv.data(), val, params, n_tokens, n_embd,  hk.rank);
        }

        const float * key = nullptr;
        if (!hk.h_Ak.empty()) {
            float * key_mut = hk.h_key_cpu.data();
            if (hk.rank == 0) {
                engram_cpu_matvec_f32(e_in, hk.h_Ak.data(), key_mut, params, n_tokens, n_embd, d_eng);
            } else {
                engram_cpu_matvec_f32(e_in, hk.h_Ak.data(), mid,     params, n_tokens, hk.rank, d_eng);
                if (hk.nonlinear_silu) {
                    const size_t n_mid = static_cast<size_t>(n_tokens) * hk.rank;
                    for (size_t i = 0; i < n_mid; ++i) mid[i] = mid[i] / (1.0f + std::exp(-mid[i]));
                }
                engram_cpu_matvec_f32(mid,  hk.h_Bk.data(), key_mut, params, n_tokens, n_embd,  hk.rank);
            }
            key = key_mut;
        }

        const float * gate_w = hk.h_gatew.empty() ? nullptr : hk.h_gatew.data();
        if (hk.channel_gate && key != nullptr) {
            const float inv_d = 1.0f / static_cast<float>(n_embd);
            for (int t = 0; t < n_tokens; ++t) {
                const auto & p = params[t];
                if (p.scale == 0.0f) continue;
                const float * v = val + static_cast<size_t>(t) * n_embd;
                const float * k = key + static_cast<size_t>(t) * n_embd;
                float k_ss = 0.0f;
                for (int d = 0; d < n_embd; ++d) k_ss += k[d] * k[d];
                const float inv_k = 1.0f / std::sqrt(k_ss * inv_d + 1e-6f);
                for (int s = 0; s < hc; ++s) {
                    float * h = d_inpL + (static_cast<size_t>(t) * hc + s) * n_embd;
                    const float * gw = gate_w ? (gate_w + static_cast<size_t>(s) * n_embd) : nullptr;
                    float h_ss = 0.0f;
                    for (int d = 0; d < n_embd; ++d) h_ss += h[d] * h[d];
                    const float h_rms = std::sqrt(h_ss * inv_d + 1e-6f);
                    const float inv_h = 1.0f / h_rms;
                    float clip_mult = 1.0f;
                    if (p.delta_clip_ratio > 0.0f) {
                        float dv_ss = 0.0f;
                        for (int d = 0; d < n_embd; ++d) {
                            const float w = gw ? gw[d] : 1.0f;
                            const float gc = p.scale / (1.0f + std::exp(-((h[d] * inv_h) * (k[d] * inv_k) * w + p.gate_bias)));
                            const float dv = gc * v[d];
                            dv_ss += dv * dv;
                        }
                        const float dv_rms = std::sqrt(dv_ss * inv_d + 1e-6f);
                        const float max_d = p.delta_clip_ratio * h_rms;
                        if (dv_rms > max_d && dv_rms > 1e-6f) clip_mult = max_d / dv_rms;
                    }
                    const float eff_scale = p.scale * clip_mult;
                    for (int d = 0; d < n_embd; ++d) {
                        const float w = gw ? gw[d] : 1.0f;
                        const float gc = eff_scale / (1.0f + std::exp(-((h[d] * inv_h) * (k[d] * inv_k) * w + p.gate_bias)));
                        h[d] += gc * v[d];
                    }
                }
            }
        } else {
            engram_cpu_gated_inject(d_inpL, val, key, gate_w, params, n_tokens, n_embd, hc, 1e-6f);
        }

        const auto tp1 = std::chrono::steady_clock::now();
        prof_.cpu_hook_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();
        prof_.cpu_hook_calls += 1;
        return;
    }

#ifdef ROOKERY_ENABLE_CUDA
    if (gpu_profile_) cudaEventRecord(hk.ev_start, stream);

    // Always capture fixed-address kernels reading hk.d_params[t] so per-request enable/disable/scale/clip
    // works dynamically WITHOUT ever invalidating or recapturing CUDA Graphs!
    if (hk.rank == 0) {
        launch_engram_matvec_f16(hk.d_engram_in, hk.d_Av, hk.d_val, hk.d_params, n_tokens, n_embd, d_eng, stream, false);
    } else {
        launch_engram_matvec_f16(hk.d_engram_in, hk.d_Av, hk.d_mid, hk.d_params, n_tokens, hk.rank, d_eng, stream, hk.nonlinear_silu);
        launch_engram_matvec_f16(hk.d_mid,       hk.d_Bv, hk.d_val, hk.d_params, n_tokens, n_embd, hk.rank, stream, false);
    }

    if (hk.d_Ak != nullptr && hk.d_key != nullptr) {
        if (hk.rank == 0) {
            launch_engram_matvec_f16(hk.d_engram_in, hk.d_Ak, hk.d_key, hk.d_params, n_tokens, n_embd, d_eng, stream, false);
        } else {
            launch_engram_matvec_f16(hk.d_engram_in, hk.d_Ak, hk.d_mid, hk.d_params, n_tokens, hk.rank, d_eng, stream, hk.nonlinear_silu);
            launch_engram_matvec_f16(hk.d_mid,       hk.d_Bk, hk.d_key, hk.d_params, n_tokens, n_embd, hk.rank, stream, false);
        }
    }

    launch_engram_gated_inject(d_inpL, hk.d_val, hk.d_key, hk.d_gatew,
                               hk.d_params, n_tokens, n_embd, hc, 1e-6f, stream, hk.channel_gate);

    if (gpu_profile_) {
        cudaEventRecord(hk.ev_stop, stream);
        cudaEventSynchronize(hk.ev_stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, hk.ev_start, hk.ev_stop);
        prof_.gpu_hook_us += static_cast<double>(ms) * 1000.0;
        prof_.gpu_hook_calls += 1;
    }
#endif
}

std::vector<EngramSidecar::EngramHookInfo> EngramSidecar::hook_infos() const {
    std::vector<EngramHookInfo> out;
    out.reserve(hooks_.size());
    const int d_eng = table_.cfg().engram_dim();
    for (const auto & hk : hooks_) {
        out.push_back(EngramHookInfo{hk.target_host_layer, hk.src_engram_layer, d_eng, hk.scale});
    }
    return out;
}

void EngramSidecar::extract_seq_cpu(const std::vector<int32_t> & host_tokens,
                                    int hi,
                                    std::vector<float> & out_e,
                                    std::vector<float> & out_scale) {
    if (hi < 0 || static_cast<size_t>(hi) >= hooks_.size()) {
        throw std::out_of_range("EngramSidecar::extract_seq_cpu: hook index out of range");
    }
    const int T = static_cast<int>(host_tokens.size());
    const int d_eng = table_.cfg().engram_dim();
    const int n_cols = table_.cfg().n_cols;
    const auto & hk = hooks_[static_cast<size_t>(hi)];

    out_e.assign(static_cast<size_t>(T) * d_eng, 0.0f);
    out_scale.assign(static_cast<size_t>(T), 0.0f);
    if (T <= 0) return;

    auto & st = seq_states_[0];
    std::vector<int32_t> src_win;
    std::vector<int32_t> aligned_pos;
    advance_seq_state(st, host_tokens, 0, src_win, aligned_pos);

    std::vector<int32_t> rows(static_cast<size_t>(T) * n_cols, 0);
    std::vector<float>   valid(static_cast<size_t>(T) * n_cols, 0.0f);
    std::vector<int32_t> single_ids;
    std::vector<float>   single_valid;
    for (int i = 0; i < T; ++i) {
        table_.hash_tokens(hk.src_engram_layer, src_win, aligned_pos[i], 1, single_ids, single_valid);
        std::memcpy(rows.data()  + static_cast<size_t>(i) * n_cols, single_ids.data(),   n_cols * sizeof(int32_t));
        std::memcpy(valid.data() + static_cast<size_t>(i) * n_cols, single_valid.data(), n_cols * sizeof(float));
    }

    bool any_active = false;
    for (int t = 0; t < T; ++t) {
        const float s = resolve_token_scale(host_tokens[t], hk.scale);
        out_scale[static_cast<size_t>(t)] = s;
        if (s != 0.0f) any_active = true;
    }

    if (any_active) {
        table_.prefetch_rows(rows.data(), static_cast<int>(rows.size()));
        table_.gather_dequant_f32(rows.data(), valid.data(), T, out_e.data());
        if (!hk.h_mu_e.empty()) {
            engram_cpu_sub_mu_e(out_e.data(), hk.h_mu_e.data(), T, d_eng);
        }
    }
}

} // namespace rookery
