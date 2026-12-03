#include "cpu/raon1_cpu.h"
#include "cpu/rknpu_matmul.h"
#include "engram/engram_sidecar.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/mman.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace rookery::cpu {

namespace {

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

#if defined(__aarch64__) && defined(__ARM_NEON)
// Fast vector exp(x) accurate to ~2e-6 on [-80, 80] (Ceph / Cephes degree-5 polynomial)
inline float32x4_t vexpq_f32_fast(float32x4_t x) {
    const float32x4_t vhi = vdupq_n_f32(88.3762626647949f);
    const float32x4_t vlo = vdupq_n_f32(-88.3762626647949f);
    x = vminq_f32(vmaxq_f32(x, vlo), vhi);
    const float32x4_t vlog2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t vln2hi = vdupq_n_f32(0.693359375f);
    const float32x4_t vln2lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vlog2e));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, vln2hi), fx, vln2lo);
    float32x4_t p  = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    float32x4_t y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), vmulq_f32(r, r), p);
    int32x4_t emm = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(emm));
}

inline float32x4_t vsigmoidq_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t d   = vaddq_f32(one, vexpq_f32_fast(vnegq_f32(x)));
    return vdivq_f32(one, d);
}
#endif

inline float logsigmoid_f32(float x) {
    return (x >= 0.0f) ? -std::log1p(std::exp(-x)) : (x - std::log1p(std::exp(x)));
}

inline float raon_situ_act(float g, float u, float beta, float linear_beta) {
    const float a = beta * std::tanh(g / beta) * fast_sigmoid(g);
    const float b = (linear_beta > 0.0f) ? (linear_beta * std::tanh(u / linear_beta)) : u;
    return a * b;
}

inline size_t mla_kv_pos_bytes(KvCacheType kv_type) {
    if (kv_type == KvCacheType::Q8_0) return sizeof(CpuMlaKv576Q8Pos); // 640 B
    if (kv_type == KvCacheType::Q4_0) return sizeof(CpuMlaKv576Q4Pos); // 384 B
    return 576 * sizeof(uint16_t);                                     // 1152 B (F16)
}

// Compute 4-stream Raon-mHC closed-form Helmert chart (raon1_mini: hc_scale[4] + hc_base[17]) + aggregate + RMSNorm.
void raon_mhc_pre_scale_and_norm(
    const float * stream,        // [T, 4, H]
    const float * mixes_raw,     // [T, 17] = W_fn @ flat_stream
    const float * hc_scale,      // [4] = (a_pre, a_post, a_z, eta)
    const float * hc_base,       // [17]
    const float * norm_w,        // [H]
    float * post_out,            // [T, 4]
    float * comb_out,            // [T, 16] (comb[dst + 4*src])
    float * x_norm_out,          // [T, H]
    int T, int H, float hc_eps, float post_factor, float rms_eps) {

    const int flat_dim = 4 * H;
    constexpr float inv_s2  = 0.7071067811865475f;
    constexpr float inv_s6  = 0.4082482904638630f;
    constexpr float inv_s12 = 0.2886751345948129f;
    const float Q[4][3] = {
        {  inv_s2,   inv_s6,        inv_s12 },
        { -inv_s2,   inv_s6,        inv_s12 },
        {  0.0f,    -2.0f * inv_s6, inv_s12 },
        {  0.0f,     0.0f,         -3.0f * inv_s12 }
    };

    const float a_pre  = hc_scale[0];
    const float a_post = hc_scale[1];
    const float a_z    = hc_scale[2];
    const float eta    = hc_scale[3];
    const float gamma  = fast_sigmoid(eta);
    const float om_gam = 1.0f - gamma;

    for (int t = 0; t < T; ++t) {
        const float * s_t = stream + static_cast<size_t>(t) * flat_dim;
        float ss = 0.0f;
        for (int d = 0; d < flat_dim; ++d) ss += s_t[d] * s_t[d];
        const float inv_flat = 1.0f / std::sqrt(ss / static_cast<float>(flat_dim) + hc_eps);

        const float * m_raw = mixes_raw + static_cast<size_t>(t) * 17;
        float m[17];
        for (int i = 0; i < 17; ++i) m[i] = m_raw[i] * inv_flat;

        float pre[4];
        float * post = post_out + static_cast<size_t>(t) * 4;
        for (int i = 0; i < 4; ++i) {
            pre[i]  = fast_sigmoid(a_pre * m[i] + hc_base[i]);
            post[i] = post_factor * fast_sigmoid(a_post * m[4 + i] + hc_base[4 + i]);
        }

        float tz[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                tz[r][c] = a_z * m[8 + r * 3 + c] + hc_base[8 + r * 3 + c];
            }
        }
        float tmp[4][3];
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 3; ++k) {
                tmp[i][k] = Q[i][0] * tz[0][k] + Q[i][1] * tz[1][k] + Q[i][2] * tz[2][k];
            }
        }
        float E[4][4];
        float rho = 0.0f;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                const float eij = tmp[i][0] * Q[j][0] + tmp[i][1] * Q[j][1] + tmp[i][2] * Q[j][2];
                E[i][j] = eij;
                const float inv_b = (i == j) ? 1.6f : 8.0f;
                rho = std::max(rho, -eij * inv_b);
            }
        }
        const float inv_1prho = 1.0f / (1.0f + rho);
        float * comb = comb_out + static_cast<size_t>(t) * 16;
        for (int dst = 0; dst < 4; ++dst) {
            for (int src = 0; src < 4; ++src) {
                const float bij = (dst == src) ? 0.625f : 0.125f;
                const float phi = bij + E[dst][src] * inv_1prho;
                comb[dst + 4 * src] = ((dst == src) ? om_gam : 0.0f) + gamma * phi;
            }
        }

        const float * s0 = s_t + static_cast<size_t>(0) * H;
        const float * s1 = s_t + static_cast<size_t>(1) * H;
        const float * s2 = s_t + static_cast<size_t>(2) * H;
        const float * s3 = s_t + static_cast<size_t>(3) * H;
        float * dst = x_norm_out + static_cast<size_t>(t) * H;
        float agg_ss = 0.0f;
        for (int i = 0; i < H; ++i) {
            const float v = pre[0] * s0[i] + pre[1] * s1[i] + pre[2] * s2[i] + pre[3] * s3[i];
            dst[i] = v;
            agg_ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(agg_ss / static_cast<float>(H) + rms_eps);
        for (int i = 0; i < H; ++i) dst[i] = dst[i] * inv_rms * norm_w[i];
    }
}

// Compute 4-stream Raon-mHC selector chart + weighted stream aggregate + RMSNorm.
// mixes_in[T, 17] = W_fn @ flat_stream (BEFORE RMS division and base addition).
void raon_mhc_pre_and_norm(
    const float * stream,        // [T, 4, H]
    const float * mixes_raw,     // [T, 17] = W_fn @ flat_stream
    const float * hc_base,       // [17]
    const float * hc_chart,      // [304] = K[16,17] | r[16] | c0[16]
    const float * norm_w,        // [H]
    float * post_out,            // [T, 4]
    float * comb_out,            // [T, 16] (comb[dst + 4*src])
    float * x_norm_out,          // [T, H]
    int T, int H, float hc_eps, float hc_mag, float rms_eps) {

    const int flat_dim = 4 * H;
    const float * K  = hc_chart;
    const float * r  = hc_chart + 16 * 17;
    const float * c0 = hc_chart + 16 * 17 + 16;

    for (int t = 0; t < T; ++t) {
        const float * s_t = stream + static_cast<size_t>(t) * flat_dim;
        // 1. RMS of flat 4-stream vector
        float ss = 0.0f;
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (; d + 8 <= flat_dim; d += 8) {
            const float32x4_t v0 = vld1q_f32(s_t + d);
            const float32x4_t v1 = vld1q_f32(s_t + d + 4);
            a0 = vfmaq_f32(a0, v0, v0);
            a1 = vfmaq_f32(a1, v1, v1);
        }
        ss = vaddvq_f32(vaddq_f32(a0, a1));
#endif
        for (; d < flat_dim; ++d) ss += s_t[d] * s_t[d];
        const float inv_flat = 1.0f / std::sqrt(ss / static_cast<float>(flat_dim) + hc_eps);

        // 2. Folded mixes = raw * inv_flat + base
        const float * m_raw = mixes_raw + static_cast<size_t>(t) * 17;
        float mixes[17];
        for (int i = 0; i < 17; ++i) mixes[i] = m_raw[i] * inv_flat + hc_base[i];

        float pre[4];
        float * post = post_out + static_cast<size_t>(t) * 4;
        for (int i = 0; i < 4; ++i) {
            pre[i]  = fast_sigmoid(mixes[i]);
            post[i] = hc_mag * fast_sigmoid(mixes[4 + i]);
        }

        // 3. Chart: e[k] = K[k] . mixes, rho = 1 + max(e * r), comb = c0 + e / rho
        float e[16];
        float max_er = -1e30f;
        for (int k = 0; k < 16; ++k) {
            const float * rk = K + k * 17;
            float acc = 0.0f;
            for (int m = 8; m < 17; ++m) acc += rk[m] * mixes[m]; // cols 0..7 of K are identically zero
            e[k] = acc;
            const float er = acc * r[k];
            if (er > max_er) max_er = er;
        }
        const float inv_rho = 1.0f / (1.0f + std::max(0.0f, max_er));
        float * comb = comb_out + static_cast<size_t>(t) * 16;
        for (int k = 0; k < 16; ++k) comb[k] = c0[k] + e[k] * inv_rho;

        // 4. Weighted stream aggregate + RMSNorm in two cache-resident passes
        const float * s0 = s_t + static_cast<size_t>(0) * H;
        const float * s1 = s_t + static_cast<size_t>(1) * H;
        const float * s2 = s_t + static_cast<size_t>(2) * H;
        const float * s3 = s_t + static_cast<size_t>(3) * H;
        float * dst = x_norm_out + static_cast<size_t>(t) * H;

        float agg_ss = 0.0f;
        int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t vp0 = vdupq_n_f32(pre[0]), vp1 = vdupq_n_f32(pre[1]);
        const float32x4_t vp2 = vdupq_n_f32(pre[2]), vp3 = vdupq_n_f32(pre[3]);
        float32x4_t n0 = vdupq_n_f32(0.0f), n1 = vdupq_n_f32(0.0f);
        for (; i + 8 <= H; i += 8) {
            float32x4_t y0 = vmulq_f32(vld1q_f32(s0 + i), vp0);
            y0 = vfmaq_f32(y0, vld1q_f32(s1 + i), vp1);
            y0 = vfmaq_f32(y0, vld1q_f32(s2 + i), vp2);
            y0 = vfmaq_f32(y0, vld1q_f32(s3 + i), vp3);
            vst1q_f32(dst + i, y0);
            n0 = vfmaq_f32(n0, y0, y0);

            float32x4_t y1 = vmulq_f32(vld1q_f32(s0 + i + 4), vp0);
            y1 = vfmaq_f32(y1, vld1q_f32(s1 + i + 4), vp1);
            y1 = vfmaq_f32(y1, vld1q_f32(s2 + i + 4), vp2);
            y1 = vfmaq_f32(y1, vld1q_f32(s3 + i + 4), vp3);
            vst1q_f32(dst + i + 4, y1);
            n1 = vfmaq_f32(n1, y1, y1);
        }
        agg_ss = vaddvq_f32(vaddq_f32(n0, n1));
#endif
        for (; i < H; ++i) {
            const float v = pre[0] * s0[i] + pre[1] * s1[i] + pre[2] * s2[i] + pre[3] * s3[i];
            dst[i] = v;
            agg_ss += v * v;
        }

        const float inv_rms = 1.0f / std::sqrt(agg_ss / static_cast<float>(H) + rms_eps);
        i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t vinv = vdupq_n_f32(inv_rms);
        for (; i + 8 <= H; i += 8) {
            vst1q_f32(dst + i + 0, vmulq_f32(vmulq_f32(vld1q_f32(dst + i + 0), vinv), vld1q_f32(norm_w + i + 0)));
            vst1q_f32(dst + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(dst + i + 4), vinv), vld1q_f32(norm_w + i + 4)));
        }
#endif
        for (; i < H; ++i) dst[i] = dst[i] * inv_rms * norm_w[i];
    }
}

// 4-stream Raon-mHC residual mixing + branch write-back:
// dst[t, d, :] = sum_{s=0..3} comb[t, d + 4*s] * src[t, s, :] + post[t, d] * branch[t, :]
void raon_mhc_post_mix(
    const float * src,    // [T, 4, H]
    const float * branch, // [T, H]
    const float * post,   // [T, 4]
    const float * comb,   // [T, 16]
    float * dst,          // [T, 4, H]
    int T, int H,
    const float * steer = nullptr,
    float steer_alpha = 0.0f) {

    const bool has_steer = (steer != nullptr && steer_alpha != 0.0f);
    for (int t = 0; t < T; ++t) {
        const float * s0 = src + (static_cast<size_t>(t) * 4 + 0) * H;
        const float * s1 = src + (static_cast<size_t>(t) * 4 + 1) * H;
        const float * s2 = src + (static_cast<size_t>(t) * 4 + 2) * H;
        const float * s3 = src + (static_cast<size_t>(t) * 4 + 3) * H;
        const float * br = branch + static_cast<size_t>(t) * H;
        const float * pt = post   + static_cast<size_t>(t) * 4;
        const float * cb = comb   + static_cast<size_t>(t) * 16;
        float * o0 = dst + (static_cast<size_t>(t) * 4 + 0) * H;
        float * o1 = dst + (static_cast<size_t>(t) * 4 + 1) * H;
        float * o2 = dst + (static_cast<size_t>(t) * 4 + 2) * H;
        float * o3 = dst + (static_cast<size_t>(t) * 4 + 3) * H;

        // Single-pass load of s0..s3 and br -> 4x lower memory read traffic!
        int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (!has_steer) {
            const float32x4_t c00 = vdupq_n_f32(cb[0]),  c01 = vdupq_n_f32(cb[4]),  c02 = vdupq_n_f32(cb[8]),  c03 = vdupq_n_f32(cb[12]), p0 = vdupq_n_f32(pt[0]);
            const float32x4_t c10 = vdupq_n_f32(cb[1]),  c11 = vdupq_n_f32(cb[5]),  c12 = vdupq_n_f32(cb[9]),  c13 = vdupq_n_f32(cb[13]), p1 = vdupq_n_f32(pt[1]);
            const float32x4_t c20 = vdupq_n_f32(cb[2]),  c21 = vdupq_n_f32(cb[6]),  c22 = vdupq_n_f32(cb[10]), c23 = vdupq_n_f32(cb[14]), p2 = vdupq_n_f32(pt[2]);
            const float32x4_t c30 = vdupq_n_f32(cb[3]),  c31 = vdupq_n_f32(cb[7]),  c32 = vdupq_n_f32(cb[11]), c33 = vdupq_n_f32(cb[15]), p3 = vdupq_n_f32(pt[3]);
            for (; i + 4 <= H; i += 4) {
                const float32x4_t v0 = vld1q_f32(s0 + i);
                const float32x4_t v1 = vld1q_f32(s1 + i);
                const float32x4_t v2 = vld1q_f32(s2 + i);
                const float32x4_t v3 = vld1q_f32(s3 + i);
                const float32x4_t vb = vld1q_f32(br + i);
                vst1q_f32(o0 + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(v0, c00), v1, c01), v2, c02), v3, c03), vb, p0));
                vst1q_f32(o1 + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(v0, c10), v1, c11), v2, c12), v3, c13), vb, p1));
                vst1q_f32(o2 + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(v0, c20), v1, c21), v2, c22), v3, c23), vb, p2));
                vst1q_f32(o3 + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(v0, c30), v1, c31), v2, c32), v3, c33), vb, p3));
            }
        }
#endif
        for (; i < H; ++i) {
            const float v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
            const float vb = has_steer ? (br[i] + steer_alpha * steer[i]) : br[i];
            o0[i] = cb[0] * v0 + cb[4] * v1 + cb[8]  * v2 + cb[12] * v3 + pt[0] * vb;
            o1[i] = cb[1] * v0 + cb[5] * v1 + cb[9]  * v2 + cb[13] * v3 + pt[1] * vb;
            o2[i] = cb[2] * v0 + cb[6] * v1 + cb[10] * v2 + cb[14] * v3 + pt[2] * vb;
            o3[i] = cb[3] * v0 + cb[7] * v1 + cb[11] * v2 + cb[15] * v3 + pt[3] * vb;
        }
    }
}

void sigmoid_gate_mul_inplace(float * y, const float * gate, size_t n) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(y + i + 0, vmulq_f32(vld1q_f32(y + i + 0), vsigmoidq_f32_fast(vld1q_f32(gate + i + 0))));
        vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(y + i + 4), vsigmoidq_f32_fast(vld1q_f32(gate + i + 4))));
    }
#endif
    for (; i < n; ++i) {
        y[i] *= fast_sigmoid(gate[i]);
    }
}

} // namespace

CpuTensor Raon1CpuModel::bind_tensor(const std::string & name, bool required) const {
    const auto loc = sg_.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("Raon1CpuModel: missing tensor '" + name + "'");
        return CpuTensor{};
    }
    CpuTensor t;
    t.ptr    = loc.data();
    t.dtype  = loc.info->dtype;
    t.nbytes = loc.info->nbytes;
    for (int d = 0; d < 4; ++d) t.ne[d] = loc.info->ne[d];
    return t;
}

void Raon1CpuModel::set_reasoning_effort(const std::string & effort) {
    static constexpr float kNoThinkingAlpha = 0.1f;
    std::string eff = effort.empty() ? cfg_.default_reasoning_effort : effort;
    float alpha = 0.0f;
    if (eff == "none") {
        auto it = cfg_.reasoning_effort_alpha.find("none");
        alpha = (it != cfg_.reasoning_effort_alpha.end() && it->second > 0.0f) ? it->second : kNoThinkingAlpha;
    } else {
        auto it = cfg_.reasoning_effort_alpha.find(eff);
        if (it != cfg_.reasoning_effort_alpha.end()) {
            alpha = it->second;
        } else {
            eff = cfg_.default_reasoning_effort;
            auto dit = cfg_.reasoning_effort_alpha.find(eff);
            alpha = (dit != cfg_.reasoning_effort_alpha.end()) ? dit->second : 0.05f;
        }
    }
    effort_alpha_ = alpha;
    cur_effort_   = eff;
}

void Raon1CpuModel::load(const std::string & gguf_path,
                         int max_ctx,
                         KvCacheType kv_type,
                         int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    sg_ = ShardedGguf::open(gguf_path);
    cfg_ = parse_raon1_config(sg_, max_ctx, kv_type);
    set_reasoning_effort(cfg_.default_reasoning_effort);
    pool_.init(n_threads);

    tok_embd_    = bind_tensor("token_embd.weight");
    cfg_.n_vocab = static_cast<int>(tok_embd_.ne[1]);
    output_norm_ = bind_tensor("output_norm.weight");
    output_      = bind_tensor("output.weight", false);
    if (!output_.valid()) {
        output_ = tok_embd_;
        cfg_.tied_embeddings = true;
    } else {
        cfg_.tied_embeddings = false;
        cfg_.n_vocab = static_cast<int>(output_.ne[1]);
    }

    if (cfg_.has_ple()) {
        per_layer_tok_embd_   = bind_tensor("per_layer_token_embd.weight");
        per_layer_model_proj_ = bind_tensor("per_layer_model_proj.weight");
        per_layer_proj_norm_  = bind_tensor("per_layer_proj_norm.weight");
        // Offload multi-hundred-MB PLE table cleanly on NVMe without 128 KiB sequential readahead thrashing!
        if (per_layer_tok_embd_.ptr && per_layer_tok_embd_.nbytes > 0) {
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(per_layer_tok_embd_.ptr) & ~uintptr_t(4095);
            const size_t plen = per_layer_tok_embd_.nbytes + (reinterpret_cast<uintptr_t>(per_layer_tok_embd_.ptr) - p0);
            madvise(reinterpret_cast<void *>(p0), plen, MADV_RANDOM);
        }
    }

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    rda_conv_q_.resize(static_cast<size_t>(cfg_.n_layers));
    rda_conv_k_.resize(static_cast<size_t>(cfg_.n_layers));
    rda_conv_v_.resize(static_cast<size_t>(cfg_.n_layers));
    rda_state_.resize(static_cast<size_t>(cfg_.n_layers));
    mla_kv_cache_.resize(static_cast<size_t>(cfg_.n_layers));

    kv_cap_ = std::min(cfg_.max_ctx, 2048);
    int n_rda = 0, n_mla = 0;
    size_t kv_bytes_total = 0;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto & L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.is_rda = (cfg_.head_count_kv[il] == 0);
        L.n_head = cfg_.head_count[il];

        L.attn_norm     = bind_tensor(p + "attn_norm.weight");
        L.ffn_norm      = bind_tensor(p + "ffn_norm.weight");
        L.hc_attn_fn    = bind_tensor(p + "hc_attn_fn.weight");
        L.hc_attn_base  = bind_tensor(p + "hc_attn_base.weight");
        L.hc_attn_chart = bind_tensor(p + "hc_attn_chart.weight", false);
        L.uses_hc_chart = L.hc_attn_chart.valid();
        if (!L.uses_hc_chart) {
            L.hc_attn_scale = bind_tensor(p + "hc_attn_scale.weight");
        }
        L.hc_ffn_fn   = bind_tensor(p + "hc_ffn_fn.weight");
        L.hc_ffn_base = bind_tensor(p + "hc_ffn_base.weight");
        if (L.uses_hc_chart) {
            L.hc_ffn_chart = bind_tensor(p + "hc_ffn_chart.weight");
        } else {
            L.hc_ffn_scale = bind_tensor(p + "hc_ffn_scale.weight");
        }

        if (L.is_rda) {
            ++n_rda;
            L.wqkv = bind_tensor(p + "attn_qkv.weight", false);
            L.uses_packed_rda = L.wqkv.valid();
            L.ssm_f_a     = bind_tensor(p + "ssm_f_a.weight");
            L.ssm_f_b     = bind_tensor(p + "ssm_f_b.weight");
            L.ssm_dt_bias = bind_tensor(p + "ssm_dt.bias");
            L.ssm_norm    = bind_tensor(p + "ssm_norm.weight");
            L.wo          = bind_tensor(p + "attn_output.weight");
            if (L.uses_packed_rda) {
                L.ssm_conv1d = bind_tensor(p + "ssm_conv1d.weight");
            } else {
                L.wq         = bind_tensor(p + "attn_q.weight");
                L.wk         = bind_tensor(p + "attn_k.weight");
                L.wv         = bind_tensor(p + "attn_v.weight");
                L.ssm_g      = bind_tensor(p + "ssm_g.weight");
                L.ssm_conv_q = bind_tensor(p + "ssm_conv1d_q.weight");
                L.ssm_conv_k = bind_tensor(p + "ssm_conv1d_k.weight");
                L.ssm_conv_v = bind_tensor(p + "ssm_conv1d_v.weight");
                L.ssm_a      = bind_tensor(p + "ssm_a");
                L.ssm_beta   = bind_tensor(p + "ssm_beta.weight");
                L.ssm_rda    = bind_tensor(p + "ssm_rda.weight");
            }

            const int d_inner = L.n_head * cfg_.rda_head_dim;
            const size_t conv_n = static_cast<size_t>(cfg_.rda_conv_kernel - 1) * d_inner;
            const size_t ssm_n  = static_cast<size_t>(L.n_head) * cfg_.rda_head_dim * cfg_.rda_head_dim;
            rda_conv_q_[il].assign(conv_n, 0.0f);
            rda_conv_k_[il].assign(conv_n, 0.0f);
            rda_conv_v_[il].assign(conv_n, 0.0f);
            rda_state_[il].assign(ssm_n, 0.0f);
        } else {
            ++n_mla;
            L.wq_a           = bind_tensor(p + "attn_q_a.weight");
            L.attn_q_a_norm  = bind_tensor(p + "attn_q_a_norm.weight");
            L.wq_b           = bind_tensor(p + "attn_q_b.weight");
            L.wkv_a_mqa      = bind_tensor(p + "attn_kv_a_mqa.weight");
            L.attn_kv_a_norm = bind_tensor(p + "attn_kv_a_norm.weight");
            L.wk_b           = bind_tensor(p + "attn_k_b.weight");
            L.wv_b           = bind_tensor(p + "attn_v_b.weight");
            L.attn_gate      = bind_tensor(p + "attn_gate.weight");
            L.wo             = bind_tensor(p + "attn_output.weight");

            const size_t kv_b = static_cast<size_t>(kv_cap_) * mla_kv_pos_bytes(cfg_.kv_type);
            mla_kv_cache_[il].assign(kv_b, 0);
            kv_bytes_total += kv_b;
        }

        if (il < cfg_.n_dense_lead) {
            L.ffn_gate = bind_tensor(p + "ffn_gate.weight", false);
            if (L.ffn_gate.valid()) {
                L.ffn_up_half = bind_tensor(p + "ffn_up.weight");
            } else {
                L.uses_fused_ffn_up = true;
                // Zero-copy split of fused ffn_up [n_embd, 2*n_ff] into [ffn_gate | ffn_up_half]
                const CpuTensor ffn_up_fused = bind_tensor(p + "ffn_up.weight");
                const size_t half_bytes = ffn_up_fused.nbytes / 2;
                L.ffn_gate = ffn_up_fused;
                L.ffn_gate.ne[1]  = static_cast<uint64_t>(cfg_.n_ff_dense);
                L.ffn_gate.nbytes = half_bytes;

                L.ffn_up_half = ffn_up_fused;
                L.ffn_up_half.ptr    = static_cast<const uint8_t *>(ffn_up_fused.ptr) + half_bytes;
                L.ffn_up_half.ne[1]  = static_cast<uint64_t>(cfg_.n_ff_dense);
                L.ffn_up_half.nbytes = half_bytes;
            }
            L.ffn_down = bind_tensor(p + "ffn_down.weight");
        } else {
            L.ffn_gate_inp    = bind_tensor(p + "ffn_gate_inp.weight");
            L.ffn_exp_probs_b = bind_tensor(p + "exp_probs_b.bias");
            L.ffn_gate_exps   = bind_tensor(p + "ffn_gate_exps.weight");
            L.ffn_up_exps     = bind_tensor(p + "ffn_up_exps.weight");
            L.ffn_down_exps   = bind_tensor(p + "ffn_down_exps.weight");
            L.ffn_gate_shexp  = bind_tensor(p + "ffn_gate_shexp.weight", false);
            L.ffn_up_shexp    = bind_tensor(p + "ffn_up_shexp.weight",   false);
            L.ffn_down_shexp  = bind_tensor(p + "ffn_down_shexp.weight", false);
        }
        L.ffn_effort_steer = bind_tensor(p + "ffn_effort_steer.weight", false);

        if (cfg_.has_ple()) {
            L.per_layer_inp_gate  = bind_tensor(p + "inp_gate.weight");
            L.per_layer_proj      = bind_tensor(p + "proj.weight");
            L.per_layer_post_norm = bind_tensor(p + "post_norm.weight");
        }
    }

    logits_buf_.resize(static_cast<size_t>(cfg_.n_vocab));
    ensure_batch_buffers(1);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[raon1-cpu] Loaded %s in %.2f s (zero-copy mmap): L=%d (%d RDA + %d MLA, %d dense + %d MoE[%d/%d], hc=%d, ple=%d [%.0f MiB NVMe-random]) "
                "H=%d F=%d V=%d ctx=%d (kv=%s %.1f MiB) threads=%d\n",
                cfg_.model_name.c_str(), load_s, cfg_.n_layers, n_rda, n_mla,
                cfg_.n_dense_lead, cfg_.n_layers - cfg_.n_dense_lead,
                cfg_.n_expert_used, cfg_.n_expert, cfg_.hc_mult, cfg_.n_embd_per_layer,
                per_layer_tok_embd_.nbytes / (1024.0 * 1024.0),
                cfg_.n_embd, cfg_.n_ff_dense, cfg_.n_vocab, cfg_.max_ctx,
                kv_cache_type_name(cfg_.kv_type), kv_bytes_total / (1024.0 * 1024.0),
                pool_.num_threads());
    std::fflush(stdout);
}

void Raon1CpuModel::reset_state() {
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (layers_[il].is_rda) {
            std::fill(rda_conv_q_[il].begin(), rda_conv_q_[il].end(), 0.0f);
            std::fill(rda_conv_k_[il].begin(), rda_conv_k_[il].end(), 0.0f);
            std::fill(rda_conv_v_[il].begin(), rda_conv_v_[il].end(), 0.0f);
            std::fill(rda_state_[il].begin(),  rda_state_[il].end(),  0.0f);
        } else {
            std::memset(mla_kv_cache_[il].data(), 0, mla_kv_cache_[il].size());
        }
    }
}

void Raon1CpuModel::save_rda_checkpoint(RdaCheckpoint & out, int pos) const {
    out.pos = pos;
    out.conv_q.resize(static_cast<size_t>(cfg_.n_layers));
    out.conv_k.resize(static_cast<size_t>(cfg_.n_layers));
    out.conv_v.resize(static_cast<size_t>(cfg_.n_layers));
    out.ssm.resize(static_cast<size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_rda) continue;
        out.conv_q[il] = rda_conv_q_[il];
        out.conv_k[il] = rda_conv_k_[il];
        out.conv_v[il] = rda_conv_v_[il];
        out.ssm[il]    = rda_state_[il];
    }
}

void Raon1CpuModel::restore_rda_checkpoint(const RdaCheckpoint & cp) {
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_rda) continue;
        if (il < static_cast<int>(cp.conv_q.size()) && !cp.conv_q[il].empty()) {
            rda_conv_q_[il] = cp.conv_q[il];
            rda_conv_k_[il] = cp.conv_k[il];
            rda_conv_v_[il] = cp.conv_v[il];
            rda_state_[il]  = cp.ssm[il];
        }
    }
}

void Raon1CpuModel::ensure_kv_capacity(int needed_pos) {
    if (needed_pos < kv_cap_) return;
    if (needed_pos >= cfg_.max_ctx) {
        throw std::runtime_error("Raon1CpuModel: position " + std::to_string(needed_pos) +
                                 " >= max_ctx " + std::to_string(cfg_.max_ctx));
    }
    int new_cap = kv_cap_;
    while (new_cap <= needed_pos) new_cap = std::min(cfg_.max_ctx, new_cap * 2);
    const size_t new_b = static_cast<size_t>(new_cap) * mla_kv_pos_bytes(cfg_.kv_type);
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_rda) mla_kv_cache_[il].resize(new_b, 0);
    }
    kv_cap_ = new_cap;
}

void Raon1CpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    max_alloc_T_ = T;

    const int H = cfg_.n_embd;
    int max_rda_h = 1, max_mla_h = 1;
    for (const auto & L : layers_) {
        if (L.is_rda) max_rda_h = std::max(max_rda_h, L.n_head);
        else          max_mla_h = std::max(max_mla_h, L.n_head);
    }
    const int d_rda = max_rda_h * cfg_.rda_head_dim;

    cur_emb_.resize(static_cast<size_t>(T) * H);
    stream_a_.resize(static_cast<size_t>(T) * cfg_.hc_mult * H);
    stream_b_.resize(static_cast<size_t>(T) * cfg_.hc_mult * H);
    hc_mixes_.resize(static_cast<size_t>(T) * 17);
    hc_post_.resize(static_cast<size_t>(T) * cfg_.hc_mult);
    hc_comb_.resize(static_cast<size_t>(T) * 16);
    x_norm_.resize(static_cast<size_t>(T) * H);
    sub_out_.resize(static_cast<size_t>(T) * H);

    if (cfg_.n_embd_per_layer > 0) {
        const size_t ple_tot = static_cast<size_t>(T) * cfg_.n_layers * cfg_.n_embd_per_layer;
        ple_raw_.resize(ple_tot);
        ple_proj_.resize(ple_tot);
        ple_buf_.resize(ple_tot);
        ple_sum_.resize(static_cast<size_t>(T) * H);
        ple_gate_.resize(static_cast<size_t>(T) * cfg_.n_embd_per_layer);
    }

    rda_qkvg_.resize(static_cast<size_t>(T) * 4 * d_rda);
    rda_q_.resize(static_cast<size_t>(T) * d_rda);
    rda_k_.resize(static_cast<size_t>(T) * d_rda);
    rda_v_.resize(static_cast<size_t>(T) * d_rda);
    rda_g2_.resize(static_cast<size_t>(T) * d_rda);
    rda_qc_.resize(static_cast<size_t>(T) * d_rda);
    rda_kc_.resize(static_cast<size_t>(T) * d_rda);
    rda_vc_.resize(static_cast<size_t>(T) * d_rda);
    rda_fab_.resize(static_cast<size_t>(T) * (cfg_.rda_decay_rank + 2 * max_rda_h));
    rda_fa_.resize(static_cast<size_t>(T) * cfg_.rda_decay_rank);
    rda_decay_.resize(static_cast<size_t>(T) * d_rda);
    rda_beta_.resize(static_cast<size_t>(T) * max_rda_h);
    rda_delta_.resize(static_cast<size_t>(T) * max_rda_h);
    rda_out_.resize(static_cast<size_t>(T) * d_rda);

    mla_qr_.resize(static_cast<size_t>(T) * cfg_.q_lora_rank);
    mla_qall_.resize(static_cast<size_t>(T) * max_mla_h * cfg_.qk_head_dim_mla);
    mla_qnope_.resize(static_cast<size_t>(T) * max_mla_h * (cfg_.qk_head_dim_mla - cfg_.qk_pe_dim));
    mla_qpe_.resize(static_cast<size_t>(T) * max_mla_h * cfg_.qk_pe_dim);
    mla_qabs_.resize(static_cast<size_t>(T) * max_mla_h * cfg_.kv_lora_rank);
    mla_q576_.resize(static_cast<size_t>(T) * max_mla_h * (cfg_.kv_lora_rank + cfg_.qk_pe_dim));
    mla_kvall_.resize(static_cast<size_t>(T) * (cfg_.kv_lora_rank + cfg_.qk_pe_dim));
    mla_olat_.resize(static_cast<size_t>(T) * max_mla_h * cfg_.kv_lora_rank);
    mla_o_.resize(static_cast<size_t>(T) * max_mla_h * cfg_.v_head_dim_mla);
    mla_gate_.resize(static_cast<size_t>(T) * max_mla_h * cfg_.v_head_dim_mla);

    const int max_ff = std::max({cfg_.n_ff_dense, cfg_.n_ff_shexp, cfg_.n_ff_exp, 1});
    ffn_g_.resize(static_cast<size_t>(T) * max_ff);
    ffn_u_.resize(static_cast<size_t>(T) * max_ff);
    if (cfg_.has_moe()) {
        moe_router_.resize(static_cast<size_t>(T) * cfg_.n_expert);
        moe_top_ids_.resize(static_cast<size_t>(T) * cfg_.n_expert_used);
        moe_top_w_.resize(static_cast<size_t>(T) * cfg_.n_expert_used);
        moe_x_grp_.resize(static_cast<size_t>(T) * H);
        moe_g_grp_.resize(static_cast<size_t>(T) * cfg_.n_ff_exp);
        moe_u_grp_.resize(static_cast<size_t>(T) * cfg_.n_ff_exp);
        moe_y_grp_.resize(static_cast<size_t>(T) * H);
    }
}

void Raon1CpuModel::run_forward(const int32_t * tokens,
                                const int32_t * positions,
                                int T,
                                float * out_logits,
                                bool compute_logits) {
    if (T <= 0) return;
    int max_pos = positions[0];
    for (int t = 1; t < T; ++t) max_pos = std::max(max_pos, positions[t]);
    ensure_kv_capacity(max_pos);
    ensure_batch_buffers(T);

    const int H = cfg_.n_embd;
    const float rda_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.rda_head_dim));
    const float mla_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim_mla));

    const bool prof = (std::getenv("ROOKERY_PROFILE") != nullptr);
    double ms_emb = 0, ms_mhc = 0, ms_rda_p = 0, ms_rda_r = 0, ms_mla_p = 0, ms_mla_a = 0, ms_ffn = 0, ms_ple = 0, ms_head = 0;
    auto mark = [&](double & acc, auto fn) {
        if (!prof) { fn(); return; }
        const auto a = std::chrono::steady_clock::now();
        fn();
        const auto b = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(b - a).count();
    };

    float * s_cur = stream_a_.data();
    float * s_nxt = stream_b_.data();

    // 1. Embedding lookup + 4-stream broadcast + model-level Per-Layer Embeddings (PLE)
    mark(ms_emb, [&]() {
        embedding_lookup_slice_mt(pool_, tok_embd_, tokens, cur_emb_.data(), 0, H, T);
        for (int t = 0; t < T; ++t) {
            const float * e = cur_emb_.data() + static_cast<size_t>(t) * H;
            for (int s = 0; s < cfg_.hc_mult; ++s) {
                std::memcpy(s_cur + (static_cast<size_t>(t) * cfg_.hc_mult + s) * H, e, static_cast<size_t>(H) * sizeof(float));
            }
        }
        if (cfg_.n_embd_per_layer > 0) {
            const int ple_dim = cfg_.n_embd_per_layer;
            const int ple_tot = cfg_.n_layers * ple_dim;
            embedding_lookup_slice_mt(pool_, per_layer_tok_embd_, tokens, ple_raw_.data(), 0, ple_tot, T, true);
            linear(pool_, per_layer_model_proj_, cur_emb_.data(), nullptr, nullptr, ple_proj_.data(), T);
            // Passing n_embd=1 matches Raon-1-nano: (RMSNorm(W_mp @ e, rms_eps) + sqrt(ple_dim) * raw) / sqrt(2)
            if (T >= 4 && pool_.num_threads() > 1) {
                pool_.parallel_for(T, [&](int t0, int t1, int) {
                    const size_t off = static_cast<size_t>(t0) * ple_tot;
                    gemma4_ple_combine(ple_proj_.data() + off, ple_raw_.data() + off,
                                       static_cast<const float *>(per_layer_proj_norm_.ptr),
                                       ple_buf_.data() + off, t1 - t0, cfg_.n_layers, ple_dim,
                                       cfg_.rms_eps, 1);
                });
            } else {
                gemma4_ple_combine(ple_proj_.data(), ple_raw_.data(),
                                   static_cast<const float *>(per_layer_proj_norm_.ptr),
                                   ple_buf_.data(), T, cfg_.n_layers, ple_dim,
                                   cfg_.rms_eps, 1);
            }
        }
    });

    auto run_mhc_pre = [&](bool uses_chart, const CpuTensor & fn, const CpuTensor & base,
                           const CpuTensor & chart, const CpuTensor & scale, const CpuTensor & norm) {
        linear(pool_, fn, s_cur, nullptr, nullptr, hc_mixes_.data(), T);
        const auto * bp = static_cast<const float *>(base.ptr);
        const auto * np = static_cast<const float *>(norm.ptr);
        if (uses_chart) {
            const auto * cp = static_cast<const float *>(chart.ptr);
            if (T >= 4 && pool_.num_threads() > 1) {
                pool_.parallel_for(T, [&](int t0, int t1, int) {
                    raon_mhc_pre_and_norm(
                        s_cur + static_cast<size_t>(t0) * 4 * H,
                        hc_mixes_.data() + static_cast<size_t>(t0) * 17,
                        bp, cp, np,
                        hc_post_.data() + static_cast<size_t>(t0) * 4,
                        hc_comb_.data() + static_cast<size_t>(t0) * 16,
                        x_norm_.data()  + static_cast<size_t>(t0) * H,
                        t1 - t0, H, cfg_.hc_eps, cfg_.hc_post_factor, cfg_.rms_eps);
                });
            } else {
                raon_mhc_pre_and_norm(s_cur, hc_mixes_.data(), bp, cp, np,
                                      hc_post_.data(), hc_comb_.data(), x_norm_.data(),
                                      T, H, cfg_.hc_eps, cfg_.hc_post_factor, cfg_.rms_eps);
            }
        } else {
            const auto * sp = static_cast<const float *>(scale.ptr);
            if (T >= 4 && pool_.num_threads() > 1) {
                pool_.parallel_for(T, [&](int t0, int t1, int) {
                    raon_mhc_pre_scale_and_norm(
                        s_cur + static_cast<size_t>(t0) * 4 * H,
                        hc_mixes_.data() + static_cast<size_t>(t0) * 17,
                        sp, bp, np,
                        hc_post_.data() + static_cast<size_t>(t0) * 4,
                        hc_comb_.data() + static_cast<size_t>(t0) * 16,
                        x_norm_.data()  + static_cast<size_t>(t0) * H,
                        t1 - t0, H, cfg_.hc_eps, cfg_.hc_post_factor, cfg_.rms_eps);
                });
            } else {
                raon_mhc_pre_scale_and_norm(s_cur, hc_mixes_.data(), sp, bp, np,
                                            hc_post_.data(), hc_comb_.data(), x_norm_.data(),
                                            T, H, cfg_.hc_eps, cfg_.hc_post_factor, cfg_.rms_eps);
            }
        }
    };
    auto run_mhc_post = [&](const float * steer = nullptr, float steer_alpha = 0.0f) {
        if (T >= 4 && pool_.num_threads() > 1) {
            pool_.parallel_for(T, [&](int t0, int t1, int) {
                raon_mhc_post_mix(
                    s_cur + static_cast<size_t>(t0) * 4 * H,
                    sub_out_.data() + static_cast<size_t>(t0) * H,
                    hc_post_.data() + static_cast<size_t>(t0) * 4,
                    hc_comb_.data() + static_cast<size_t>(t0) * 16,
                    s_nxt + static_cast<size_t>(t0) * 4 * H,
                    t1 - t0, H, steer, steer_alpha);
            });
        } else {
            raon_mhc_post_mix(s_cur, sub_out_.data(), hc_post_.data(), hc_comb_.data(), s_nxt, T, H, steer, steer_alpha);
        }
        std::swap(s_cur, s_nxt);
    };

    auto apply_situ_mt = [&](float * g, const float * u, size_t n) {
        const float sb = cfg_.situ_beta;
        const float lb = cfg_.situ_linear_beta;
        if (n >= 4096 && pool_.num_threads() > 1) {
            pool_.parallel_for(static_cast<int>(n), [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) g[i] = raon_situ_act(g[i], u[i], sb, lb);
            });
        } else {
            for (size_t i = 0; i < n; ++i) g[i] = raon_situ_act(g[i], u[i], sb, lb);
        }
    };

    // 2. Decoder layers
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto & L = layers_[il];

        // --- Site 1: Attention Raon-mHC pre + aggregate + attn_norm ---
        mark(ms_mhc, [&]() {
            run_mhc_pre(L.uses_hc_chart, L.hc_attn_fn, L.hc_attn_base, L.hc_attn_chart, L.hc_attn_scale, L.attn_norm);
        });

        // --- Attention branch: RDA or NoPE Gated MLA ---
        if (L.is_rda) {
            const int n_h = L.n_head;
            const int hd  = cfg_.rda_head_dim;
            const int d_inner = n_h * hd;
            const int rank = cfg_.rda_decay_rank;

            if (L.uses_packed_rda) {
                const int fab_dim = rank + 2 * n_h;
                mark(ms_rda_p, [&]() {
                    const LinearSpec specs[2] = {
                        {&L.wqkv,    rda_qkvg_.data()},
                        {&L.ssm_f_a, rda_fab_.data()},
                    };
                    linear_multi(pool_, specs, 2, x_norm_.data(), nullptr, nullptr, T);

                    auto deint_slice = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            const float * r4 = rda_qkvg_.data() + static_cast<size_t>(t) * 4 * d_inner;
                            std::memcpy(rda_q_.data()  + static_cast<size_t>(t) * d_inner, r4 + 0 * d_inner, static_cast<size_t>(d_inner) * sizeof(float));
                            std::memcpy(rda_k_.data()  + static_cast<size_t>(t) * d_inner, r4 + 1 * d_inner, static_cast<size_t>(d_inner) * sizeof(float));
                            std::memcpy(rda_v_.data()  + static_cast<size_t>(t) * d_inner, r4 + 2 * d_inner, static_cast<size_t>(d_inner) * sizeof(float));
                            std::memcpy(rda_g2_.data() + static_cast<size_t>(t) * d_inner, r4 + 3 * d_inner, static_cast<size_t>(d_inner) * sizeof(float));
                            std::memcpy(rda_fa_.data() + static_cast<size_t>(t) * rank,
                                        rda_fab_.data() + static_cast<size_t>(t) * fab_dim,
                                        static_cast<size_t>(rank) * sizeof(float));
                        }
                    };
                    if (T >= 32 && pool_.num_compute_threads() > 1) {
                        std::atomic<int> next_t{0};
                        pool_.parallel_compute([&](int, int) {
                            while (true) {
                                const int t0 = next_t.fetch_add(16, std::memory_order_relaxed);
                                if (t0 >= T) break;
                                deint_slice(t0, std::min(T, t0 + 16));
                            }
                        });
                    } else {
                        deint_slice(0, T);
                    }
                    linear(pool_, L.ssm_f_b, rda_fa_.data(), nullptr, nullptr, rda_decay_.data(), T);
                });

                mark(ms_rda_r, [&]() {
                    const float * conv_w = static_cast<const float *>(L.ssm_conv1d.ptr);
                    ssm_conv1d_silu_qkv_l2(
                        pool_,
                        rda_q_.data(), rda_k_.data(), rda_v_.data(),
                        conv_w + 0 * static_cast<size_t>(d_inner) * 4,
                        conv_w + 1 * static_cast<size_t>(d_inner) * 4,
                        conv_w + 2 * static_cast<size_t>(d_inner) * 4,
                        rda_conv_q_[il].data(), rda_conv_k_[il].data(), rda_conv_v_[il].data(),
                        rda_qc_.data(), rda_kc_.data(), rda_vc_.data(),
                        T, n_h, 1e-6f);

                    const float * dt_b = static_cast<const float *>(L.ssm_dt_bias.ptr);
                    const float lb = cfg_.rda_gate_lower_bound;
                    auto rda_gate_slice = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            float * dg = rda_decay_.data() + static_cast<size_t>(t) * d_inner;
                            int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                            const float32x4_t vlb = vdupq_n_f32(lb);
                            for (; i + 8 <= d_inner; i += 8) {
                                vst1q_f32(dg + i + 0, vmulq_f32(vlb, vsigmoidq_f32_fast(vaddq_f32(vld1q_f32(dg + i + 0), vld1q_f32(dt_b + i + 0)))));
                                vst1q_f32(dg + i + 4, vmulq_f32(vlb, vsigmoidq_f32_fast(vaddq_f32(vld1q_f32(dg + i + 4), vld1q_f32(dt_b + i + 4)))));
                            }
#endif
                            for (; i < d_inner; ++i) dg[i] = lb * fast_sigmoid(dg[i] + dt_b[i]);

                            const float * fb = rda_fab_.data() + static_cast<size_t>(t) * fab_dim;
                            for (int h = 0; h < n_h; ++h) {
                                const float b_raw  = fb[rank + h];
                                const float bw_raw = fb[rank + n_h + h];
                                rda_beta_[static_cast<size_t>(t) * n_h + h] = fast_sigmoid(b_raw);
                                const float ratio = std::exp(logsigmoid_f32(bw_raw) - logsigmoid_f32(b_raw));
                                float * vh = rda_vc_.data() + (static_cast<size_t>(t) * n_h + h) * hd;
                                scale_inplace(vh, static_cast<size_t>(hd), ratio);
                            }
                        }
                    };
                    if (T >= 4 && pool_.num_threads() > 1) {
                        pool_.parallel_for(T, [&](int t0, int t1, int) { rda_gate_slice(t0, t1); });
                    } else {
                        rda_gate_slice(0, T);
                    }
                });
            } else {
                mark(ms_rda_p, [&]() {
                    const LinearSpec specs[7] = {
                        {&L.wq,       rda_q_.data()},
                        {&L.wk,       rda_k_.data()},
                        {&L.wv,       rda_v_.data()},
                        {&L.ssm_g,    rda_g2_.data()},
                        {&L.ssm_beta, rda_beta_.data()},
                        {&L.ssm_rda,  rda_delta_.data()},
                        {&L.ssm_f_a,  rda_fa_.data()},
                    };
                    linear_multi(pool_, specs, 4, x_norm_.data(), nullptr, nullptr, T);
                    linear_multi(pool_, specs + 4, 3, x_norm_.data(), nullptr, nullptr, T);
                    linear(pool_, L.ssm_f_b, rda_fa_.data(), nullptr, nullptr, rda_decay_.data(), T);
                });

                mark(ms_rda_r, [&]() {
                    ssm_conv1d_silu_qkv_l2(
                        pool_,
                        rda_q_.data(), rda_k_.data(), rda_v_.data(),
                        static_cast<const float *>(L.ssm_conv_q.ptr),
                        static_cast<const float *>(L.ssm_conv_k.ptr),
                        static_cast<const float *>(L.ssm_conv_v.ptr),
                        rda_conv_q_[il].data(), rda_conv_k_[il].data(), rda_conv_v_[il].data(),
                        rda_qc_.data(), rda_kc_.data(), rda_vc_.data(),
                        T, n_h, 1e-6f);

                    const float * dt_b  = static_cast<const float *>(L.ssm_dt_bias.ptr);
                    const float * ssm_a = static_cast<const float *>(L.ssm_a.ptr);
                    const float lb = cfg_.rda_gate_lower_bound;
                    for (int t = 0; t < T; ++t) {
                        for (int h = 0; h < n_h; ++h) {
                            const float exp_a = -ssm_a[h];
                            const size_t th = static_cast<size_t>(t) * n_h + h;
                            float * dg = rda_decay_.data() + th * hd;
                            const float * db = dt_b + static_cast<size_t>(h) * hd;
                            for (int d = 0; d < hd; ++d) {
                                dg[d] = lb * fast_sigmoid(exp_a * (dg[d] + db[d]));
                            }
                            const float b_raw = rda_beta_[th];
                            const float w_raw = rda_delta_[th];
                            rda_beta_[th] = fast_sigmoid(b_raw);
                            const float ratio = std::exp(logsigmoid_f32(b_raw + w_raw) - logsigmoid_f32(b_raw));
                            scale_inplace(rda_vc_.data() + th * hd, static_cast<size_t>(hd), ratio);
                        }
                    }
                });
            }

            mark(ms_rda_r, [&]() {
                gated_delta_net_d128(
                    pool_,
                    rda_qc_.data(), rda_kc_.data(), rda_vc_.data(),
                    rda_decay_.data(), rda_beta_.data(),
                    rda_state_[il].data(), rda_out_.data(),
                    T, n_h, rda_scale);

                rms_norm_sigmoid_gate_d128(
                    pool_, rda_out_.data(), static_cast<const float *>(L.ssm_norm.ptr),
                    rda_g2_.data(), T, n_h, cfg_.rms_eps);
            });

            mark(ms_rda_p, [&]() {
                linear(pool_, L.wo, rda_out_.data(), nullptr, nullptr, sub_out_.data(), T);
            });
        } else {
            const int n_h = L.n_head;
            const int qk_nope = cfg_.qk_head_dim_mla - cfg_.qk_pe_dim;

            mark(ms_mla_p, [&]() {
                const LinearSpec specs[3] = {
                    {&L.wq_a,      mla_qr_.data()},
                    {&L.wkv_a_mqa, mla_kvall_.data()},
                    {&L.attn_gate, mla_gate_.data()},
                };
                linear_multi(pool_, specs, 3, x_norm_.data(), nullptr, nullptr, T);
                rmsnorm(mla_qr_.data(), static_cast<const float *>(L.attn_q_a_norm.ptr),
                        mla_qr_.data(), cfg_.q_lora_rank, T, cfg_.mla_latent_rms_eps);
                linear(pool_, L.wq_b, mla_qr_.data(), nullptr, nullptr, mla_qall_.data(), T);
            });

            mark(ms_mla_a, [&]() {
                // rope_freq_base <= 0.0f selects exact NoPE mode (zero rotation on q_pe & k_pe)
                mla_rope_split_q(mla_qall_.data(), positions, mla_qnope_.data(), mla_qpe_.data(),
                                 T, n_h, qk_nope, cfg_.qk_pe_dim, 0.0f);
                mla_kv_norm_rope_write_576(mla_kvall_.data(), static_cast<const float *>(L.attn_kv_a_norm.ptr),
                                           positions, mla_kv_cache_[il].data(), cfg_.kv_type,
                                           T, cfg_.mla_latent_rms_eps, 0.0f);
                batched_head_proj(pool_, L.wk_b, mla_qnope_.data(), mla_qabs_.data(), T);
                mla_concat_q576(mla_qabs_.data(), mla_qpe_.data(), mla_q576_.data(), T, n_h);

                mla_attn_d576_v512(pool_, mla_q576_.data(), mla_kv_cache_[il].data(), cfg_.kv_type,
                                   positions, mla_olat_.data(), T, n_h, mla_scale);
                batched_head_proj(pool_, L.wv_b, mla_olat_.data(), mla_o_.data(), T);
                const size_t n_mo = static_cast<size_t>(T) * n_h * cfg_.v_head_dim_mla;
                if (T >= 4 && pool_.num_threads() > 1) {
                    pool_.parallel_for(T, [&](int t0, int t1, int) {
                        const size_t stride = static_cast<size_t>(n_h) * cfg_.v_head_dim_mla;
                        sigmoid_gate_mul_inplace(mla_o_.data() + static_cast<size_t>(t0) * stride,
                                                 mla_gate_.data() + static_cast<size_t>(t0) * stride,
                                                 static_cast<size_t>(t1 - t0) * stride);
                    });
                } else {
                    sigmoid_gate_mul_inplace(mla_o_.data(), mla_gate_.data(), n_mo);
                }
            });

            mark(ms_mla_p, [&]() {
                linear(pool_, L.wo, mla_o_.data(), nullptr, nullptr, sub_out_.data(), T);
            });
        }

        // --- Site 1 write-back + Site 2 FFN Raon-mHC pre + ffn_norm ---
        mark(ms_mhc, [&]() {
            run_mhc_post();
            run_mhc_pre(L.uses_hc_chart, L.hc_ffn_fn, L.hc_ffn_base, L.hc_ffn_chart, L.hc_ffn_scale, L.ffn_norm);
        });

        // --- FFN branch: Dense (SwiGLU / SiTU-GLU) or MoE SiTU-GLU ---
        if (il < cfg_.n_dense_lead) {
            mark(ms_ffn, [&]() {
                if (!cfg_.has_situ() && T == 1 && (cfg_.n_ff_dense & 31) == 0 &&
                    (L.ffn_down.dtype != DType::Q6_K || (cfg_.n_ff_dense & 255) == 0)) {
                    dense_ffn_swiglu_t1(pool_, L.ffn_gate, L.ffn_up_half, L.ffn_down,
                                        x_norm_.data(), nullptr, nullptr, sub_out_.data());
                } else if (!cfg_.has_situ() &&
                           RknpuEngine::instance().gated_ffn(&pool_, L.ffn_gate, L.ffn_up_half, L.ffn_down,
                                                             x_norm_.data(), sub_out_.data(), T, /*is_geglu=*/false)) {
                    // executed on RK3588 NPU
                } else {
                    const LinearSpec specs[2] = {{&L.ffn_gate, ffn_g_.data()}, {&L.ffn_up_half, ffn_u_.data()}};
                    linear_multi(pool_, specs, 2, x_norm_.data(), nullptr, nullptr, T);
                    if (cfg_.has_situ()) {
                        apply_situ_mt(ffn_g_.data(), ffn_u_.data(), static_cast<size_t>(T) * cfg_.n_ff_dense);
                    } else {
                        silu_mul_mt(pool_, ffn_g_.data(), ffn_u_.data(), ffn_g_.data(), static_cast<size_t>(T) * cfg_.n_ff_dense);
                    }
                    linear(pool_, L.ffn_down, ffn_g_.data(), nullptr, nullptr, sub_out_.data(), T);
                }
            });
        } else {
            mark(ms_ffn, [&]() {
                // 1. Router (sigmoid top-k)
                linear(pool_, L.ffn_gate_inp, x_norm_.data(), nullptr, nullptr, moe_router_.data(), T);
                moe_route_sigmoid(
                    moe_router_.data(),
                    L.ffn_exp_probs_b.valid() ? static_cast<const float *>(L.ffn_exp_probs_b.ptr) : nullptr,
                    moe_top_ids_.data(), moe_top_w_.data(),
                    T, cfg_.n_expert, cfg_.n_expert_used,
                    cfg_.expert_weights_norm, cfg_.expert_weights_scale, 1, 1);

                // 2. Shared expert (writes directly into sub_out_)
                if (L.ffn_gate_shexp.valid() && L.ffn_up_shexp.valid() && L.ffn_down_shexp.valid()) {
                    const int ff_sh = static_cast<int>(L.ffn_gate_shexp.ne[1]);
                    const LinearSpec sh_specs[2] = {{&L.ffn_gate_shexp, ffn_g_.data()}, {&L.ffn_up_shexp, ffn_u_.data()}};
                    linear_multi(pool_, sh_specs, 2, x_norm_.data(), nullptr, nullptr, T);
                    if (cfg_.has_situ()) {
                        apply_situ_mt(ffn_g_.data(), ffn_u_.data(), static_cast<size_t>(T) * ff_sh);
                    } else {
                        silu_mul_mt(pool_, ffn_g_.data(), ffn_u_.data(), ffn_g_.data(), static_cast<size_t>(T) * ff_sh);
                    }
                    linear(pool_, L.ffn_down_shexp, ffn_g_.data(), nullptr, nullptr, sub_out_.data(), T);
                } else {
                    std::fill(sub_out_.begin(), sub_out_.begin() + static_cast<size_t>(T) * H, 0.0f);
                }

                // 3. Routed experts (grouped by expert ID, supports ALL 16 CPU quantized & FP dtypes!)
                const int ff_exp = static_cast<int>(L.ffn_gate_exps.ne[1]);
                const int k_used = cfg_.n_expert_used;
                const auto tr_g = dtype_traits(L.ffn_gate_exps.dtype);
                const auto tr_u = dtype_traits(L.ffn_up_exps.dtype);
                const auto tr_d = dtype_traits(L.ffn_down_exps.dtype);
                const size_t g_eb = (static_cast<size_t>(H) / tr_g.block_elems) * tr_g.block_bytes * ff_exp;
                const size_t u_eb = (static_cast<size_t>(H) / tr_u.block_elems) * tr_u.block_bytes * ff_exp;
                const size_t d_eb = (static_cast<size_t>(ff_exp) / tr_d.block_elems) * tr_d.block_bytes * H;
                const auto * g_base = static_cast<const uint8_t *>(L.ffn_gate_exps.ptr);
                const auto * u_base = static_cast<const uint8_t *>(L.ffn_up_exps.ptr);
                const auto * d_base = static_cast<const uint8_t *>(L.ffn_down_exps.ptr);

                std::vector<std::vector<std::pair<int, float>>> buckets(static_cast<size_t>(cfg_.n_expert));
                for (int t = 0; t < T; ++t) {
                    for (int s = 0; s < k_used; ++s) {
                        const int e = moe_top_ids_[static_cast<size_t>(t) * k_used + s];
                        const float w = moe_top_w_[static_cast<size_t>(t) * k_used + s];
                        buckets[static_cast<size_t>(e)].push_back({t, w});
                    }
                }
                for (int e = 0; e < cfg_.n_expert; ++e) {
                    const auto & b = buckets[static_cast<size_t>(e)];
                    if (b.empty()) continue;
                    const int nb = static_cast<int>(b.size());
                    for (int i = 0; i < nb; ++i) {
                        std::memcpy(moe_x_grp_.data() + static_cast<size_t>(i) * H,
                                    x_norm_.data() + static_cast<size_t>(b[i].first) * H,
                                    static_cast<size_t>(H) * sizeof(float));
                    }
                    CpuTensor Wg{g_base + static_cast<size_t>(e) * g_eb, L.ffn_gate_exps.dtype, {static_cast<uint64_t>(H), static_cast<uint64_t>(ff_exp), 1, 1}, g_eb};
                    CpuTensor Wu{u_base + static_cast<size_t>(e) * u_eb, L.ffn_up_exps.dtype,   {static_cast<uint64_t>(H), static_cast<uint64_t>(ff_exp), 1, 1}, u_eb};
                    CpuTensor Wd{d_base + static_cast<size_t>(e) * d_eb, L.ffn_down_exps.dtype, {static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(H), 1, 1}, d_eb};
                    const LinearSpec es[2] = {{&Wg, moe_g_grp_.data()}, {&Wu, moe_u_grp_.data()}};
                    linear_multi(pool_, es, 2, moe_x_grp_.data(), nullptr, nullptr, nb);
                    if (cfg_.has_situ()) {
                        apply_situ_mt(moe_g_grp_.data(), moe_u_grp_.data(), static_cast<size_t>(nb) * ff_exp);
                    } else {
                        silu_mul_mt(pool_, moe_g_grp_.data(), moe_u_grp_.data(), moe_g_grp_.data(), static_cast<size_t>(nb) * ff_exp);
                    }
                    linear(pool_, Wd, moe_g_grp_.data(), nullptr, nullptr, moe_y_grp_.data(), nb);
                    for (int i = 0; i < nb; ++i) {
                        const float * src_y = moe_y_grp_.data() + static_cast<size_t>(i) * H;
                        float * dst_y = sub_out_.data() + static_cast<size_t>(b[i].first) * H;
                        const float w = b[i].second;
                        for (int c = 0; c < H; ++c) dst_y[c] += w * src_y[c];
                    }
                }
            });
        }

        // --- Site 2 write-back (+ optional reasoning-effort steering!) ---
        mark(ms_mhc, [&]() {
            const float * steer_ptr = L.ffn_effort_steer.valid()
                ? static_cast<const float *>(L.ffn_effort_steer.ptr)
                : nullptr;
            run_mhc_post(steer_ptr, effort_alpha_);
        });

        // --- Per-Layer Input (PLE) Gating Block (post-MLP, added to every stream) ---
        // Note: inp_gate.weight already has 1/hc_mult folded in by converter, so it takes the stream SUM!
        if (cfg_.n_embd_per_layer > 0) {
            mark(ms_ple, [&]() {
                const int ple_dim = cfg_.n_embd_per_layer;
                auto sum_streams_slice = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const float * s0 = s_cur + (static_cast<size_t>(t) * 4 + 0) * H;
                        const float * s1 = s_cur + (static_cast<size_t>(t) * 4 + 1) * H;
                        const float * s2 = s_cur + (static_cast<size_t>(t) * 4 + 2) * H;
                        const float * s3 = s_cur + (static_cast<size_t>(t) * 4 + 3) * H;
                        float * dst = ple_sum_.data() + static_cast<size_t>(t) * H;
                        int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        for (; i + 4 <= H; i += 4) {
                            float32x4_t v = vaddq_f32(vaddq_f32(vld1q_f32(s0 + i), vld1q_f32(s1 + i)),
                                                      vaddq_f32(vld1q_f32(s2 + i), vld1q_f32(s3 + i)));
                            vst1q_f32(dst + i, v);
                        }
#endif
                        for (; i < H; ++i) dst[i] = s0[i] + s1[i] + s2[i] + s3[i];
                    }
                };
                if (T >= 4 && pool_.num_threads() > 1) {
                    pool_.parallel_for(T, [&](int t0, int t1, int) { sum_streams_slice(t0, t1); });
                } else {
                    sum_streams_slice(0, T);
                }

                linear(pool_, L.per_layer_inp_gate, ple_sum_.data(), nullptr, nullptr, ple_gate_.data(), T);
                auto geglu_slice = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const float * ple_il = ple_buf_.data() + (static_cast<size_t>(t) * cfg_.n_layers + il) * ple_dim;
                        geglu_tanh_mul(ple_gate_.data() + static_cast<size_t>(t) * ple_dim, ple_il, static_cast<size_t>(ple_dim));
                    }
                };
                if (T >= 8 && pool_.num_threads() > 1) {
                    pool_.parallel_for(T, [&](int t0, int t1, int) { geglu_slice(t0, t1); });
                } else {
                    geglu_slice(0, T);
                }
                linear(pool_, L.per_layer_proj, ple_gate_.data(), nullptr, nullptr, sub_out_.data(), T);

                const float * pn_w = static_cast<const float *>(L.per_layer_post_norm.ptr);
                auto norm_add_slice = [&](int t0, int t1) {
                    rmsnorm(sub_out_.data() + static_cast<size_t>(t0) * H, pn_w,
                            sub_out_.data() + static_cast<size_t>(t0) * H, H, t1 - t0, cfg_.rms_eps);
                    for (int t = t0; t < t1; ++t) {
                        const float * delta = sub_out_.data() + static_cast<size_t>(t) * H;
                        for (int s = 0; s < cfg_.hc_mult; ++s) {
                            add_inplace(s_cur + (static_cast<size_t>(t) * cfg_.hc_mult + s) * H, delta, static_cast<size_t>(H));
                        }
                    }
                };
                if (T >= 4 && pool_.num_threads() > 1) {
                    pool_.parallel_for(T, [&](int t0, int t1, int) { norm_add_slice(t0, t1); });
                } else {
                    norm_add_slice(0, T);
                }
            });
        }

        // --- Optional LayerHook (Engram / PLE sidecar, receives all 4 streams!) ---
        if (hook_ != nullptr && hook_->hooks_layer(il)) {
            hook_->on_post_layer(il, -1, s_cur, T, H, cfg_.hc_mult, nullptr);
        }
    }

    // 3. Final stream mean -> output_norm -> tied LM head (last token only)
    if (compute_logits && out_logits != nullptr) {
        mark(ms_head, [&]() {
            const float * s_last = s_cur + static_cast<size_t>(T - 1) * cfg_.hc_mult * H;
            const float inv_hc = 1.0f / static_cast<float>(cfg_.hc_mult);
            for (int i = 0; i < H; ++i) {
                x_norm_[i] = (s_last[0 * H + i] + s_last[1 * H + i] + s_last[2 * H + i] + s_last[3 * H + i]) * inv_hc;
            }
            rmsnorm(x_norm_.data(), static_cast<const float *>(output_norm_.ptr), x_norm_.data(), H, 1, cfg_.rms_eps);
            linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
        });
    }

    if (prof) {
        const double tot = ms_emb + ms_mhc + ms_rda_p + ms_rda_r + ms_mla_p + ms_mla_a + ms_ffn + ms_ple + ms_head;
        std::printf("  [PROF R1N T=%d] emb=%.2f mhc=%.2f rda_p=%.2f rda_r=%.2f mla_p=%.2f mla_a=%.2f ffn=%.2f ple=%.2f head=%.2f | tot=%.2f ms (%.1f tok/s)\n",
                    T, ms_emb, ms_mhc, ms_rda_p, ms_rda_r, ms_mla_p, ms_mla_a, ms_ffn, ms_ple, ms_head,
                    tot, (tot > 0.0) ? (T * 1000.0 / tot) : 0.0);
    }
}

void Raon1CpuModel::forward(const std::vector<int32_t> & tokens,
                            const std::vector<int32_t> & positions,
                            std::vector<float> & out_logits,
                            bool compute_logits) {
    if (tokens.size() != positions.size()) {
        throw std::runtime_error("Raon1CpuModel::forward: tokens.size() != positions.size()");
    }
    if (compute_logits) {
        out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    }
    run_forward(tokens.data(), positions.data(), static_cast<int>(tokens.size()),
                compute_logits ? out_logits.data() : nullptr, compute_logits);
}

int32_t Raon1CpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    run_forward(&token, &pos, 1, logits_buf_.data(), true);
    return argmax_f32(logits_buf_.data(), cfg_.n_vocab);
}

void Raon1CpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
