#include "cpu/inkling2_loop_cpu.h"
#include "models/inkling2_loop_runner.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <variant>

namespace rookery::cpu {

namespace {

CpuTensor view_tensor(const ShardedGguf & sg, const std::string & name, bool required = true) {
    auto loc = sg.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("Inkling2CpuModel missing tensor: " + name);
        return {};
    }
    CpuTensor t;
    t.ptr    = loc.data();
    t.dtype  = loc.info->dtype;
    t.nbytes = loc.info->nbytes;
    for (int i = 0; i < 4; ++i) t.ne[i] = loc.info->ne[i];
    return t;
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

size_t kv_bytes_per_pos(int d_kv, KvCacheType kv_type) {
    if (kv_type == KvCacheType::Q8_0) {
        return static_cast<size_t>(d_kv / 32) * (32 + sizeof(uint16_t));
    }
    if (kv_type == KvCacheType::Q4_0) {
        return static_cast<size_t>(d_kv / 32) * (16 + sizeof(uint16_t));
    }
    return static_cast<size_t>(d_kv) * sizeof(uint16_t);
}

void inkling2_depth_mix_cpu(
    const std::vector<std::vector<float>> & blocks,
    int n_blocks,
    const float * cur,
    const float * query, // [n_q, H]
    float * out,         // [n_q, T, H]
    int H, int n_q, int T, float eps) {

    const int n_st = n_blocks + 1;
    std::vector<float> inv_rms(static_cast<size_t>(n_st));
    std::vector<float> w(static_cast<size_t>(n_st));
    const float scale = 1.0f / std::sqrt(static_cast<float>(H));

    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < n_st; ++s) {
            const float * sp = (s < n_blocks)
                ? (blocks[static_cast<size_t>(s)].data() + static_cast<size_t>(t) * H)
                : (cur + static_cast<size_t>(t) * H);
            float ss = 0.0f;
            for (int d = 0; d < H; ++d) ss += sp[d] * sp[d];
            inv_rms[static_cast<size_t>(s)] = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
        }

        for (int q = 0; q < n_q; ++q) {
            const float * qr = query + static_cast<size_t>(q) * H;
            float mx = -FLT_MAX;
            for (int s = 0; s < n_st; ++s) {
                const float * sp = (s < n_blocks)
                    ? (blocks[static_cast<size_t>(s)].data() + static_cast<size_t>(t) * H)
                    : (cur + static_cast<size_t>(t) * H);
                float dot = 0.0f;
                for (int d = 0; d < H; ++d) dot += sp[d] * qr[d];
                const float sc = dot * inv_rms[static_cast<size_t>(s)] * scale;
                w[static_cast<size_t>(s)] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int s = 0; s < n_st; ++s) {
                w[static_cast<size_t>(s)] = std::exp(w[static_cast<size_t>(s)] - mx);
                sum += w[static_cast<size_t>(s)];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int s = 0; s < n_st; ++s) {
                w[static_cast<size_t>(s)] *= inv_sum * inv_rms[static_cast<size_t>(s)];
            }

            float * dst = out + (static_cast<size_t>(q) * T + t) * H;
            std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
            for (int s = 0; s < n_st; ++s) {
                const float * sp = (s < n_blocks)
                    ? (blocks[static_cast<size_t>(s)].data() + static_cast<size_t>(t) * H)
                    : (cur + static_cast<size_t>(t) * H);
                const float ws = w[static_cast<size_t>(s)];
                for (int d = 0; d < H; ++d) dst[d] += ws * sp[d];
            }
        }
    }
}

void inkling2_rmsnorm_concat2_cpu(
    const float * a, const float * b, float * out, int H, int T, float eps) {
    for (int t = 0; t < T; ++t) {
        const float * ar = a + static_cast<size_t>(t) * H;
        const float * br = b + static_cast<size_t>(t) * H;
        float * dr = out + static_cast<size_t>(t) * (2 * H);
        float ssa = 0.0f, ssb = 0.0f;
        for (int d = 0; d < H; ++d) {
            ssa += ar[d] * ar[d];
            ssb += br[d] * br[d];
        }
        const float ia = 1.0f / std::sqrt(ssa / static_cast<float>(H) + eps);
        const float ib = 1.0f / std::sqrt(ssb / static_cast<float>(H) + eps);
        for (int d = 0; d < H; ++d) dr[d]     = ar[d] * ia;
        for (int d = 0; d < H; ++d) dr[H + d] = br[d] * ib;
    }
}

void inkling2_loop_combine_cpu(
    const float * cur, const float * msg,
    const float * gain_pre, const float * forget_pre,
    float * out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float c = cur[i];
        const float g = std::tanh(gain_pre[i]);
        const float f = std::tanh(forget_pre[i]);
        out[i] = (c - f * c) + g * msg[i];
    }
}

void inkling2_shortconv_cpu(
    const float * x,      // [T, C]
    const float * w,      // [C, 4]
    const float * dyn,    // optional [T, n_head_kv, 4]
    float * state,        // [3, C]
    float * out,          // [T, C]
    const float * res,    // optional [T, C]
    int T, int C, int n_head_kv) {

    const int head_dim = (dyn && n_head_kv > 0) ? (C / n_head_kv) : 1;
    const float inv_scale = dyn ? (1.0f / 3.0f) : (1.0f / std::sqrt(5.0f));

    for (int c = 0; c < C; ++c) {
        float s0 = state[0 * C + c];
        float s1 = state[1 * C + c];
        float s2 = state[2 * C + c];

        const float w0 = w[c * 4 + 0];
        const float w1 = w[c * 4 + 1];
        const float w2 = w[c * 4 + 2];
        const float w3 = w[c * 4 + 3];
        const int h = dyn ? (c / head_dim) : 0;

        for (int t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(t) * C + c;
            const float xt = x[idx];
            float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
            if (dyn) {
                const float * dt = dyn + (static_cast<size_t>(t) * n_head_kv + h) * 4;
                acc += dt[0] * xt + dt[1] * s2 + dt[2] * s1 + dt[3] * s0;
            }
            const float yv = (xt + acc) * inv_scale;
            out[idx] = res ? (res[idx] + yv) : yv;
            s0 = s1;
            s1 = s2;
            s2 = xt;
        }

        state[0 * C + c] = s0;
        state[1 * C + c] = s1;
        state[2 * C + c] = s2;
    }
}

void inkling2_l2_clip_cpu(
    float * x, const float * scale, const int32_t * pos,
    float threshold, float log_floor, float log_alpha,
    int T, int n_head, int head_dim) {

    for (int t = 0; t < T; ++t) {
        float tau = 1.0f;
        if (pos != nullptr) {
            const float ratio = std::max(1.0f, static_cast<float>(pos[t] + 1) / log_floor);
            tau = 1.0f + log_alpha * std::log(ratio);
        }
        for (int h = 0; h < n_head; ++h) {
            float * row = x + (static_cast<size_t>(t) * n_head + h) * head_dim;
            const float * sr = scale ? (scale + static_cast<size_t>(h) * head_dim) : nullptr;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float v = row[d];
                if (sr) v *= sr[d];
                row[d] = v;
                ss += v * v;
            }
            const float norm = std::sqrt(ss) + 1e-6f;
            const float mul  = std::min(1.0f, threshold / norm) * tau;
            for (int d = 0; d < head_dim; ++d) row[d] *= mul;
        }
    }
}

void inkling2_head_rmsnorm_cpu(float * x, int T, int n_head, int head_dim, float eps) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            float * row = x + (static_cast<size_t>(t) * n_head + h) * head_dim;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) ss += row[d] * row[d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) row[d] *= inv;
        }
    }
}

void inkling2_rel_bias_table_cpu(
    ThreadPool & pool,
    const float * r, const float * rel_bias, const float * sinks, float * bias_table,
    int T, int n_head, int n_rel, int n_ext) {

    const int M = T * n_head;
    pool.parallel_for(M, [&](int m0, int m1, int /*tid*/) {
        for (int m = m0; m < m1; ++m) {
            const float * rp = r + static_cast<size_t>(m) * n_rel;
            const float sink = sinks[m];
            float * bt = bias_table + static_cast<size_t>(m) * (n_ext + 1);
            for (int d = 0; d < n_ext; ++d) {
                const float * bp = rel_bias + static_cast<size_t>(d) * n_rel;
                float val = 0.0f;
                for (int k = 0; k < n_rel; ++k) val += rp[k] * bp[k];
                bt[d] = val - sink;
            }
            bt[n_ext] = -sink;
        }
    });
}

// Per-position interleaved block KV storage on CPU (contiguous per [pos, kvh]):
//   F16:  uint16_t[head_dim] per (pos, kvh)
//   Q8_0: [int8_t qs[head_dim], uint16_t sc[head_dim/32]] per (pos, kvh)
//   Q4_0: [uint8_t qs[head_dim/2], uint16_t sc[head_dim/32]] per (pos, kvh)
void inkling2_kv_write_cpu(
    const float * k, const float * v,
    uint8_t * k_cache, uint8_t * v_cache, KvCacheType kv_type,
    const int32_t * pos, int T, int n_kv, int head_dim, int cap) {

    const int d_kv = n_kv * head_dim;
    const size_t pos_bytes = kv_bytes_per_pos(d_kv, kv_type);
    const size_t head_bytes = pos_bytes / static_cast<size_t>(n_kv);
    const int n_blk = head_dim / 32;

    auto write_vec = [&](const float * src, uint8_t * dst) {
        if (kv_type == KvCacheType::F16) {
            auto * out = reinterpret_cast<uint16_t *>(dst);
            for (int d = 0; d < head_dim; ++d) out[d] = f32_to_f16(src[d]);
        } else if (kv_type == KvCacheType::Q8_0) {
            auto * qs = reinterpret_cast<int8_t *>(dst);
            auto * sc = reinterpret_cast<uint16_t *>(dst + head_dim);
            for (int b = 0; b < n_blk; ++b) {
                const float * xb = src + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
                const float d = amax / 127.0f;
                const float inv = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                sc[b] = f32_to_f16(d);
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::nearbyint(xb[i] * inv));
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                    qs[b * 32 + i] = static_cast<int8_t>(q);
                }
            }
        } else {
            auto * qs = dst;
            auto * sc = reinterpret_cast<uint16_t *>(dst + (head_dim / 2));
            for (int b = 0; b < n_blk; ++b) {
                const float * xb = src + b * 32;
                float max_v = 0.0f, amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float ab = std::fabs(xb[i]);
                    if (ab > amax) { amax = ab; max_v = xb[i]; }
                }
                const float d  = max_v * (-0.125f);
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                sc[b] = f32_to_f16(d);
                for (int i = 0; i < 16; ++i) {
                    int q0 = static_cast<int>(std::floor(xb[2 * i + 0] * id + 8.5f));
                    int q1 = static_cast<int>(std::floor(xb[2 * i + 1] * id + 8.5f));
                    q0 = std::clamp(q0, 0, 15);
                    q1 = std::clamp(q1, 0, 15);
                    qs[b * 16 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        }
    };

    for (int t = 0; t < T; ++t) {
        const int slot = pos[t] % cap;
        uint8_t * kp = k_cache + static_cast<size_t>(slot) * pos_bytes;
        uint8_t * vp = v_cache + static_cast<size_t>(slot) * pos_bytes;
        for (int h = 0; h < n_kv; ++h) {
            const float * ks = k + (static_cast<size_t>(t) * n_kv + h) * head_dim;
            const float * vs = v + (static_cast<size_t>(t) * n_kv + h) * head_dim;
            write_vec(ks, kp + static_cast<size_t>(h) * head_bytes);
            write_vec(vs, vp + static_cast<size_t>(h) * head_bytes);
        }
    }
}

void dequant_kv_head(const uint8_t * src, KvCacheType kv_type, int head_dim, float * dst) {
    const int n_blk = head_dim / 32;
    if (kv_type == KvCacheType::F16) {
        const auto * in = reinterpret_cast<const uint16_t *>(src);
        for (int d = 0; d < head_dim; ++d) dst[d] = f16_to_f32(in[d]);
    } else if (kv_type == KvCacheType::Q8_0) {
        const auto * qs = reinterpret_cast<const int8_t *>(src);
        const auto * sc = reinterpret_cast<const uint16_t *>(src + head_dim);
        for (int b = 0; b < n_blk; ++b) {
            const float d = f16_to_f32(sc[b]);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * static_cast<float>(qs[b * 32 + i]);
        }
    } else {
        const auto * qs = src;
        const auto * sc = reinterpret_cast<const uint16_t *>(src + (head_dim / 2));
        for (int b = 0; b < n_blk; ++b) {
            const float d = f16_to_f32(sc[b]);
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = qs[b * 16 + i];
                dst[b * 32 + 2 * i + 0] = d * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                dst[b * 32 + 2 * i + 1] = d * static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8);
            }
        }
    }
}

void inkling2_attn_cpu(
    ThreadPool & pool,
    const float * q,
    const uint8_t * k_cache, const uint8_t * v_cache, KvCacheType kv_type,
    const float * bias_table, const int32_t * pos,
    float * out,
    int T, int n_head, int n_kv, int head_dim,
    int swa_window, int n_ext, int cap, float scale) {

    const int d_kv = n_kv * head_dim;
    const size_t pos_bytes  = kv_bytes_per_pos(d_kv, kv_type);
    const size_t head_bytes = pos_bytes / static_cast<size_t>(n_kv);
    const int gqa = n_head / n_kv;
    const int total_tasks = T * n_head;

    pool.parallel_for(total_tasks, [&](int task0, int task1, int /*tid*/) {
        std::vector<float> kv_buf(static_cast<size_t>(head_dim));
        std::vector<float> vv_buf(static_cast<size_t>(head_dim));
        std::vector<float> q_scaled(static_cast<size_t>(head_dim));
        std::vector<float> acc(static_cast<size_t>(head_dim));

        for (int task = task0; task < task1; ++task) {
            const int t   = task / n_head;
            const int h   = task % n_head;
            const int kvh = h / gqa;
            const int maxp  = pos[t];
            const int p_min = (swa_window > 0 && maxp >= swa_window) ? (maxp - swa_window + 1) : 0;

            const float * q_row = q + (static_cast<size_t>(t) * n_head + h) * head_dim;
            for (int d = 0; d < head_dim; ++d) q_scaled[d] = q_row[d] * scale;

            const float * b_row = bias_table + (static_cast<size_t>(t) * n_head + h) * (n_ext + 1);

            // Virtual zero-value attention sink at logit = 0.0f
            float m_i = 0.0f;
            float l_i = 1.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int p = p_min; p <= maxp; ++p) {
                const int slot = (swa_window > 0) ? (p % cap) : p;
                const uint8_t * kp = k_cache + static_cast<size_t>(slot) * pos_bytes + static_cast<size_t>(kvh) * head_bytes;
                const uint8_t * vp = v_cache + static_cast<size_t>(slot) * pos_bytes + static_cast<size_t>(kvh) * head_bytes;
                dequant_kv_head(kp, kv_type, head_dim, kv_buf.data());
                dequant_kv_head(vp, kv_type, head_dim, vv_buf.data());

                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_scaled[d] * kv_buf[d];

                const int dist = maxp - p;
                const int bidx = (dist >= 0 && dist < n_ext) ? dist : n_ext;
                const float score = dot + b_row[bidx];

                const float m_new = std::max(m_i, score);
                const float alpha = std::exp(m_i - m_new);
                const float beta  = std::exp(score - m_new);
                l_i = l_i * alpha + beta;
                for (int d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + beta * vv_buf[d];
                }
                m_i = m_new;
            }

            float * dst = out + (static_cast<size_t>(t) * n_head + h) * head_dim;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            for (int d = 0; d < head_dim; ++d) dst[d] = acc[d] * inv_l;
        }
    });
}

inline float situ_act(float g, float u, float beta, float lb) {
    const float a = beta * std::tanh(g / beta) * (1.0f / (1.0f + std::exp(-g)));
    const float b = (lb > 0.0f) ? (lb * std::tanh(u / lb)) : u;
    return a * b;
}

void inkling2_moe_ffn_cpu(
    ThreadPool & pool,
    const CpuTensor & gate_up_exps, // [H, 2*ff, E]
    const CpuTensor & down_exps,    // [ff, H, E]
    const float * x,                // [T, H]
    const int32_t * top_ids,        // [T, k]
    const float * top_w,            // [T, k]
    float * out,                    // [T, H]
    int T, int k, float beta, float lb) {

    const int H  = static_cast<int>(gate_up_exps.ne[0]);
    const int ff = static_cast<int>(gate_up_exps.ne[1] / 2);
    const int E  = static_cast<int>(gate_up_exps.ne[2]);

    const auto tr_gu = dtype_traits(gate_up_exps.dtype);
    const auto tr_dn = dtype_traits(down_exps.dtype);
    const size_t gu_exp_bytes = (static_cast<size_t>(H) / tr_gu.block_elems) * tr_gu.block_bytes * static_cast<size_t>(2 * ff);
    const size_t dn_exp_bytes = (static_cast<size_t>(ff) / tr_dn.block_elems) * tr_dn.block_bytes * static_cast<size_t>(H);

    const auto * gu_base = static_cast<const uint8_t *>(gate_up_exps.ptr);
    const auto * dn_base = static_cast<const uint8_t *>(down_exps.ptr);

    std::memset(out, 0, static_cast<size_t>(T) * H * sizeof(float));

    // Group active (t, slot) pairs by expert id for batched linear calls
    struct Assign { int t; float w; };
    std::vector<std::vector<Assign>> by_exp(static_cast<size_t>(E));
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k; ++j) {
            const int eid = top_ids[t * k + j];
            if (eid >= 0 && eid < E) {
                by_exp[static_cast<size_t>(eid)].push_back({t, top_w[t * k + j]});
            }
        }
    }

    std::vector<float> x_grp, gu_out, act, dn_out;
    for (int e = 0; e < E; ++e) {
        const auto & grp = by_exp[static_cast<size_t>(e)];
        if (grp.empty()) continue;
        const int ne = static_cast<int>(grp.size());

        x_grp.resize(static_cast<size_t>(ne) * H);
        for (int i = 0; i < ne; ++i) {
            std::memcpy(x_grp.data() + static_cast<size_t>(i) * H,
                        x + static_cast<size_t>(grp[static_cast<size_t>(i)].t) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }

        CpuTensor w_gu;
        w_gu.ptr    = gu_base + static_cast<size_t>(e) * gu_exp_bytes;
        w_gu.dtype  = gate_up_exps.dtype;
        w_gu.ne[0]  = static_cast<uint64_t>(H);
        w_gu.ne[1]  = static_cast<uint64_t>(2 * ff);
        w_gu.nbytes = gu_exp_bytes;

        gu_out.resize(static_cast<size_t>(ne) * (2 * ff));
        linear(pool, w_gu, x_grp.data(), nullptr, nullptr, gu_out.data(), ne);

        act.resize(static_cast<size_t>(ne) * ff);
        for (int i = 0; i < ne; ++i) {
            const float * g_ptr = gu_out.data() + static_cast<size_t>(i) * (2 * ff);
            const float * u_ptr = g_ptr + ff;
            float * a_ptr = act.data() + static_cast<size_t>(i) * ff;
            for (int r = 0; r < ff; ++r) {
                a_ptr[r] = situ_act(g_ptr[r], u_ptr[r], beta, lb);
            }
        }

        CpuTensor w_dn;
        w_dn.ptr    = dn_base + static_cast<size_t>(e) * dn_exp_bytes;
        w_dn.dtype  = down_exps.dtype;
        w_dn.ne[0]  = static_cast<uint64_t>(ff);
        w_dn.ne[1]  = static_cast<uint64_t>(H);
        w_dn.nbytes = dn_exp_bytes;

        dn_out.resize(static_cast<size_t>(ne) * H);
        linear(pool, w_dn, act.data(), nullptr, nullptr, dn_out.data(), ne);

        for (int i = 0; i < ne; ++i) {
            const float w = grp[static_cast<size_t>(i)].w;
            const float * src = dn_out.data() + static_cast<size_t>(i) * H;
            float * dst = out + static_cast<size_t>(grp[static_cast<size_t>(i)].t) * H;
            for (int d = 0; d < H; ++d) dst[d] += w * src[d];
        }
    }
}

void apply_lora_cpu(
    const Inkling2CpuLayerWeights::LoraSlot & s,
    const float * x, float * y, int T,
    std::vector<float> & tmp) {
    if (s.rank <= 0 || s.scale == 0.0f) return;
    tmp.resize(static_cast<size_t>(T) * s.rank);
    for (int t = 0; t < T; ++t) {
        const float * xr = x + static_cast<size_t>(t) * s.in_dim;
        float * mr = tmp.data() + static_cast<size_t>(t) * s.rank;
        for (int r = 0; r < s.rank; ++r) {
            const float * Ar = s.A.data() + static_cast<size_t>(r) * s.in_dim;
            float acc = 0.0f;
            for (int i = 0; i < s.in_dim; ++i) acc += Ar[i] * xr[i];
            mr[r] = acc;
        }
        float * yr = y + static_cast<size_t>(t) * s.out_dim;
        for (int o = 0; o < s.out_dim; ++o) {
            const float * Bo = s.B.data() + static_cast<size_t>(o) * s.rank;
            float acc = 0.0f;
            for (int r = 0; r < s.rank; ++r) acc += Bo[r] * mr[r];
            yr[o] += s.scale * acc;
        }
    }
}

} // namespace

void Inkling2CpuModel::load(const std::string & gguf_path,
                            int max_ctx,
                            KvCacheType kv_type,
                            int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    sg_ = std::make_unique<ShardedGguf>(ShardedGguf::open(gguf_path));
    const std::string arch = sg_->get_str("general.architecture");
    cfg_ = parse_inkling2_config(*sg_, max_ctx, kv_type);

    pool_.init(n_threads);

    tok_embd_         = view_tensor(*sg_, "token_embd.weight");
    tok_norm_         = view_tensor(*sg_, "token_embd_norm.weight");
    output_res_query_ = view_tensor(*sg_, "output_res_query.weight");
    output_norm_      = view_tensor(*sg_, "output_norm.weight");
    output_           = view_tensor(*sg_, "output.weight");

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.n_phys));
    for (int ip = 0; ip < cfg_.n_phys; ++ip) {
        auto & L = layers_[static_cast<size_t>(ip)];
        const std::string p = "blk." + std::to_string(ip) + ".";
        L.is_swa = cfg_.is_swa[static_cast<size_t>(ip)];

        L.wq             = view_tensor(*sg_, p + "attn_q.weight");
        L.wk             = view_tensor(*sg_, p + "attn_k.weight");
        L.wv             = view_tensor(*sg_, p + "attn_v.weight");
        L.wo             = view_tensor(*sg_, p + "attn_output.weight");
        L.wqkv_gate      = view_tensor(*sg_, p + "attn_gate.weight");
        L.attn_q_clip    = view_tensor(*sg_, p + "attn_q_clip.weight");
        L.attn_sink_proj = view_tensor(*sg_, p + "attn_sink_proj.weight");
        L.attn_rel       = view_tensor(*sg_, p + "attn_rel.weight");
        L.attn_rel_bias  = view_tensor(*sg_, p + "attn_rel_bias.weight");
        L.attn_rel_clip  = view_tensor(*sg_, p + "attn_rel_clip.weight");
        L.attn_k_conv    = view_tensor(*sg_, p + "attn_k_conv.weight");
        L.attn_v_conv    = view_tensor(*sg_, p + "attn_v_conv.weight");
        L.attn_post_conv = view_tensor(*sg_, p + "attn_post_conv.weight");
        L.ffn_post_conv  = view_tensor(*sg_, p + "ffn_post_conv.weight");

        if (L.is_swa) {
            L.attn_norm = view_tensor(*sg_, p + "attn_norm.weight");
        } else {
            L.attn_q_inp_norm  = view_tensor(*sg_, p + "attn_q_inp_norm.weight");
            L.attn_k_inp_norm  = view_tensor(*sg_, p + "attn_k_inp_norm.weight");
            L.attn_v_inp_norm  = view_tensor(*sg_, p + "attn_v_inp_norm.weight");
            L.attn_k_conv_proj = view_tensor(*sg_, p + "attn_k_conv_proj.weight");
            L.attn_v_conv_proj = view_tensor(*sg_, p + "attn_v_conv_proj.weight");
        }

        if (ip > 0) {
            L.attn_res_query = view_tensor(*sg_, p + "attn_res_query.weight");
        }
        L.ffn_res_query    = view_tensor(*sg_, p + "ffn_res_query.weight");
        L.ffn_norm         = view_tensor(*sg_, p + "ffn_norm.weight");
        L.ffn_gate_inp     = view_tensor(*sg_, p + "ffn_gate_inp.weight");
        L.ffn_exp_probs_b  = view_tensor(*sg_, p + "exp_probs_b.bias", false);
        L.ffn_gate_up_exps = view_tensor(*sg_, p + "ffn_gate_up_exps.weight");
        L.ffn_down_exps    = view_tensor(*sg_, p + "ffn_down_exps.weight");

        if (ip >= cfg_.core_start && ip < cfg_.core_end && cfg_.n_passes > 1) {
            L.has_loop_ctrl = true;
            L.loop.msg_query = view_tensor(*sg_, p + "loop_msg_query.weight");
            static const char * cnames[4] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < 4; ++c) {
                const std::string cpfx = p + "loop_" + cnames[c] + "_ctrl_";
                L.loop.ctrl_down[c]   = view_tensor(*sg_, cpfx + "down.weight");
                L.loop.ctrl_gain[c]   = view_tensor(*sg_, cpfx + "gain.weight");
                L.loop.ctrl_forget[c] = view_tensor(*sg_, cpfx + "forget.weight");
            }
        }
    }

    // Allocate logical slot KV caches (SWA fixed ring swa_cap, Global grows lazily) & ShortConv states
    const int d_kv = cfg_.n_head_kv * cfg_.head_dim;
    const size_t bpp = kv_bytes_per_pos(d_kv, cfg_.kv_type);
    kv_cap_ = std::min(cfg_.max_ctx, 256);

    k_cache_.assign(static_cast<size_t>(cfg_.n_slots), {});
    v_cache_.assign(static_cast<size_t>(cfg_.n_slots), {});
    conv_k_.assign(static_cast<size_t>(cfg_.n_slots), std::vector<float>(static_cast<size_t>(cfg_.n_conv - 1) * d_kv, 0.0f));
    conv_v_.assign(static_cast<size_t>(cfg_.n_slots), std::vector<float>(static_cast<size_t>(cfg_.n_conv - 1) * d_kv, 0.0f));
    conv_attn_.assign(static_cast<size_t>(cfg_.n_slots), std::vector<float>(static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd, 0.0f));
    conv_ffn_.assign(static_cast<size_t>(cfg_.n_slots), std::vector<float>(static_cast<size_t>(cfg_.n_conv - 1) * cfg_.n_embd, 0.0f));

    for (int il = 0; il < cfg_.n_slots; ++il) {
        const int ip = inkling2_physical_layer(cfg_, il);
        const int cap = cfg_.is_swa[static_cast<size_t>(ip)] ? cfg_.swa_cap : kv_cap_;
        k_cache_[static_cast<size_t>(il)].assign(static_cast<size_t>(cap) * bpp, 0);
        v_cache_[static_cast<size_t>(il)].assign(static_cast<size_t>(cap) * bpp, 0);
    }

    logits_padded_.resize(static_cast<size_t>(cfg_.n_vocab_padded));

    const int n_blk_slots = std::max(8, cfg_.n_phys / std::max(1, cfg_.attn_res_block_size) + 4);
    const int n_bnk_slots = std::max(4, (cfg_.core_end - cfg_.core_start) / std::max(1, cfg_.attn_res_block_size) + 2);
    blocks_.resize(static_cast<size_t>(n_blk_slots));
    bank_.resize(static_cast<size_t>(n_bnk_slots));

    reset_state();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Inkling2-CPU] Loaded %s (%d phys -> %d logical slots, core=[%d,%d)x%d) in %.2f s | threads=%d | ctx=%d (SWA cap=%d, KV=%s)\n",
                arch.c_str(), cfg_.n_phys, cfg_.n_slots, cfg_.core_start, cfg_.core_end, cfg_.n_passes,
                sec, pool_.num_threads(), cfg_.max_ctx, cfg_.swa_cap, kv_cache_type_name(cfg_.kv_type));
}

void Inkling2CpuModel::reset_state() {
    for (int il = 0; il < cfg_.n_slots; ++il) {
        std::fill(conv_k_[static_cast<size_t>(il)].begin(),    conv_k_[static_cast<size_t>(il)].end(),    0.0f);
        std::fill(conv_v_[static_cast<size_t>(il)].begin(),    conv_v_[static_cast<size_t>(il)].end(),    0.0f);
        std::fill(conv_attn_[static_cast<size_t>(il)].begin(), conv_attn_[static_cast<size_t>(il)].end(), 0.0f);
        std::fill(conv_ffn_[static_cast<size_t>(il)].begin(),  conv_ffn_[static_cast<size_t>(il)].end(),  0.0f);
    }
}

void Inkling2CpuModel::save_conv_checkpoint(ConvCheckpoint & out, int pos) const {
    out.pos       = pos;
    out.conv_k    = conv_k_;
    out.conv_v    = conv_v_;
    out.conv_attn = conv_attn_;
    out.conv_ffn  = conv_ffn_;
}

void Inkling2CpuModel::restore_conv_checkpoint(const ConvCheckpoint & cp) {
    if (static_cast<int>(cp.conv_k.size()) != cfg_.n_slots) {
        throw std::runtime_error("Inkling2CpuModel::restore_conv_checkpoint slot count mismatch");
    }
    conv_k_    = cp.conv_k;
    conv_v_    = cp.conv_v;
    conv_attn_ = cp.conv_attn;
    conv_ffn_  = cp.conv_ffn;
}

void Inkling2CpuModel::load_lora(const std::string & rklo_path) {
    FILE * f = std::fopen(rklo_path.c_str(), "rb");
    if (!f) throw std::runtime_error("Inkling2-CPU load_lora: failed to open " + rklo_path);
    char magic[4] = {};
    uint32_t ver = 0, jlen = 0, n_entries = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "RKLO", 4) != 0) {
        std::fclose(f);
        throw std::runtime_error("Inkling2-CPU load_lora: bad magic in " + rklo_path);
    }
    if (std::fread(&ver, 4, 1, f) != 1 || ver != 1 || std::fread(&jlen, 4, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error("Inkling2-CPU load_lora: unsupported version in " + rklo_path);
    }
    if (jlen > 0 && std::fseek(f, static_cast<long>(jlen), SEEK_CUR) != 0) {
        std::fclose(f);
        throw std::runtime_error("Inkling2-CPU load_lora: truncated meta in " + rklo_path);
    }
    if (std::fread(&n_entries, 4, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error("Inkling2-CPU load_lora: truncated count in " + rklo_path);
    }
    int max_r = 0, loaded = 0;
    for (uint32_t e = 0; e < n_entries; ++e) {
        uint32_t ip = 0, tid = 0, in_d = 0, out_d = 0, rank = 0;
        float sc = 0.0f;
        if (std::fread(&ip, 4, 1, f) != 1 || std::fread(&tid, 4, 1, f) != 1 ||
            std::fread(&in_d, 4, 1, f) != 1 || std::fread(&out_d, 4, 1, f) != 1 ||
            std::fread(&rank, 4, 1, f) != 1 || std::fread(&sc, 4, 1, f) != 1) {
            std::fclose(f);
            throw std::runtime_error("Inkling2-CPU load_lora: truncated entry header");
        }
        const size_t nA = static_cast<size_t>(rank) * in_d;
        const size_t nB = static_cast<size_t>(out_d) * rank;
        std::vector<uint16_t> hA16(nA), hB16(nB);
        if (std::fread(hA16.data(), 2, nA, f) != nA || std::fread(hB16.data(), 2, nB, f) != nB) {
            std::fclose(f);
            throw std::runtime_error("Inkling2-CPU load_lora: truncated entry weights");
        }
        if (ip >= layers_.size() || tid >= 4) continue;
        auto & slot = layers_[ip].lora[tid];
        slot.A.resize(nA);
        slot.B.resize(nB);
        for (size_t i = 0; i < nA; ++i) slot.A[i] = f16_to_f32(hA16[i]);
        for (size_t i = 0; i < nB; ++i) slot.B[i] = f16_to_f32(hB16[i]);
        slot.in_dim  = static_cast<int>(in_d);
        slot.out_dim = static_cast<int>(out_d);
        slot.rank    = static_cast<int>(rank);
        slot.scale   = sc;
        max_r = std::max(max_r, slot.rank);
        ++loaded;
    }
    std::fclose(f);
    std::printf("[Inkling2-CPU] Loaded RKLO v1 LoRA: %s (%d matrices, max_rank=%d)\n",
                rklo_path.c_str(), loaded, max_r);
}

void Inkling2CpuModel::load_resmoe(const std::string & gguf_path, float scale) {
    if (layers_.empty()) {
        throw std::runtime_error("Inkling2-CPU load_resmoe: base model must be loaded first");
    }
    auto sg = std::make_unique<ShardedGguf>(ShardedGguf::open(gguf_path));
    int n_exp  = read_first_int_or_u64(*sg, "res_moe.expert_count", 0);
    int k_used = read_first_int_or_u64(*sg, "res_moe.expert_used_count", 2);
    int ff     = 0;
    int loaded = 0;
    size_t total_bytes = 0;
    DType exp_dtype = DType::Q8_0;

    for (int ip = 0; ip < cfg_.n_phys; ++ip) {
        const std::string p = "blk." + std::to_string(ip) + ".";
        const std::string n_gate = p + "res_ffn_gate_inp.weight";
        const std::string n_gu   = p + "res_ffn_gate_up_exps.weight";
        const std::string n_dn   = p + "res_ffn_down_exps.weight";
        if (!sg->find_tensor(n_gate).info) continue;

        auto & L = layers_[static_cast<size_t>(ip)];
        L.res_ffn_gate_inp     = view_tensor(*sg, n_gate);
        L.res_ffn_gate_up_exps = view_tensor(*sg, n_gu);
        L.res_ffn_down_exps    = view_tensor(*sg, n_dn);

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
            throw std::runtime_error("Inkling2-CPU load_resmoe: shape mismatch at layer " + std::to_string(ip));
        }
        if ((ff & 31) != 0) {
            throw std::runtime_error("Inkling2-CPU load_resmoe: expert intermediate_size must be divisible by 32");
        }
        L.has_res_moe = true;
        total_bytes += L.res_ffn_gate_inp.nbytes + L.res_ffn_gate_up_exps.nbytes + L.res_ffn_down_exps.nbytes;
        ++loaded;
    }

    if (loaded == 0) {
        throw std::runtime_error("Inkling2-CPU load_resmoe: no blk.{ip}.res_ffn_* tensors found in " + gguf_path);
    }
    if (n_exp > cfg_.n_expert || k_used <= 0 || k_used > n_exp || k_used > cfg_.n_expert_used) {
        throw std::runtime_error("Inkling2-CPU load_resmoe: invalid (n_expert, k_used)");
    }

    res_moe_sg_       = std::move(sg);
    res_moe_path_     = gguf_path;
    res_moe_layers_   = loaded;
    res_moe_n_expert_ = n_exp;
    res_moe_k_used_   = k_used;
    res_moe_ff_       = ff;
    res_moe_scale_    = scale;
    std::printf("[Inkling2-CPU] Loaded ResidualMoEBank: %s (%d phys layers, E=%d, k=%d, ff=%d, dtype=%s, scale=%.3f, %.2f MiB)\n",
                gguf_path.c_str(), loaded, n_exp, k_used, ff, dtype_traits(exp_dtype).name,
                scale, total_bytes / (1024.0 * 1024.0));
}

void Inkling2CpuModel::ensure_kv_capacity(int max_pos) {
    if (max_pos < kv_cap_) return;
    if (max_pos >= cfg_.max_ctx) {
        throw std::runtime_error("Inkling2CpuModel position " + std::to_string(max_pos) +
                                 " exceeds max_ctx " + std::to_string(cfg_.max_ctx));
    }
    int new_cap = std::max(kv_cap_, 256);
    while (new_cap <= max_pos) new_cap = std::min(cfg_.max_ctx, new_cap * 2);
    const size_t bpp = kv_bytes_per_pos(cfg_.n_head_kv * cfg_.head_dim, cfg_.kv_type);
    for (int il = 0; il < cfg_.n_slots; ++il) {
        const int ip = inkling2_physical_layer(cfg_, il);
        if (!cfg_.is_swa[static_cast<size_t>(ip)]) {
            k_cache_[static_cast<size_t>(il)].resize(static_cast<size_t>(new_cap) * bpp, 0);
            v_cache_[static_cast<size_t>(il)].resize(static_cast<size_t>(new_cap) * bpp, 0);
        }
    }
    kv_cap_ = new_cap;
}

void Inkling2CpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    const size_t Ts    = static_cast<size_t>(T);
    const size_t H     = static_cast<size_t>(cfg_.n_embd);
    const size_t d_q   = static_cast<size_t>(cfg_.n_head * cfg_.head_dim);
    const size_t d_kv  = static_cast<size_t>(cfg_.n_head_kv * cfg_.head_dim);
    const size_t n_ext = static_cast<size_t>(std::max(cfg_.swa_window, cfg_.n_rel_extent));

    cur_.resize(Ts * H);
    inp_sa_.resize(Ts * H);
    prelude_.resize(Ts * H);
    bank_out_.resize(Ts * H);
    for (auto & b : blocks_) b.resize(Ts * H);
    for (auto & b : bank_)   b.resize(Ts * H);

    mixed3_.resize(3 * Ts * H);
    messages_.resize(4 * Ts * H);
    for (int i = 0; i < 3; ++i) inputs_[i].resize(Ts * H);
    ctrl_in_.resize(Ts * 2 * H);
    ctrl_hid_.resize(Ts * static_cast<size_t>(std::max(1, cfg_.gate_rank)));
    ctrl_gain_.resize(Ts * H);
    ctrl_forg_.resize(Ts * H);

    q_.resize(Ts * d_q);
    k_raw_.resize(Ts * d_kv);
    v_raw_.resize(Ts * d_kv);
    k_.resize(Ts * d_kv);
    v_.resize(Ts * d_kv);
    k_dyn_.resize(Ts * static_cast<size_t>(cfg_.n_head_kv * cfg_.n_conv));
    v_dyn_.resize(Ts * static_cast<size_t>(cfg_.n_head_kv * cfg_.n_conv));
    r_.resize(Ts * static_cast<size_t>(cfg_.n_head * cfg_.n_rel));
    sinks_.resize(Ts * static_cast<size_t>(cfg_.n_head));
    bias_table_.resize(Ts * static_cast<size_t>(cfg_.n_head) * (n_ext + 1));
    attn_out_.resize(Ts * d_q);
    attn_gate_.resize(Ts * d_q);
    wo_raw_.resize(Ts * H);
    sub_out_.resize(Ts * H);

    x_norm_.resize(Ts * H);
    router_.resize(Ts * static_cast<size_t>(cfg_.n_expert));
    top_ids_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
    top_w_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
    moe_raw_.resize(Ts * H);

    max_alloc_T_ = T;
}

void Inkling2CpuModel::run_forward(
    const int32_t * tokens, const int32_t * positions, int T,
    float * out_logits, bool compute_logits) {

    if (T <= 0) return;
    int max_pos = positions[0];
    for (int t = 1; t < T; ++t) max_pos = std::max(max_pos, positions[t]);
    ensure_kv_capacity(max_pos);
    ensure_batch_buffers(T);

    const int H = cfg_.n_embd;
    const size_t TH = static_cast<size_t>(T) * H;

    embedding_lookup(tok_embd_, tokens, inp_sa_.data(), H, T);
    rmsnorm(inp_sa_.data(), static_cast<const float *>(tok_norm_.ptr), cur_.data(), H, T, cfg_.rms_eps);

    struct CpuOps {
        Inkling2CpuModel * self;
        const int32_t *    positions;

        void apply_ctrl(const Inkling2CpuLayerWeights & L, const float * in, int ctrl_idx, float * out, int T_cur) {
            const auto & cfg = self->cfg_;
            const int H_ = cfg.n_embd;
            const size_t TH_ = static_cast<size_t>(T_cur) * H_;
            const float * msg = self->messages_.data() + static_cast<size_t>(ctrl_idx) * TH_;
            inkling2_rmsnorm_concat2_cpu(in, msg, self->ctrl_in_.data(), H_, T_cur, cfg.rms_eps);
            linear(self->pool_, L.loop.ctrl_down[ctrl_idx], self->ctrl_in_.data(), nullptr, nullptr, self->ctrl_hid_.data(), T_cur);
            const LinearSpec specs[2] = {
                {&L.loop.ctrl_gain[ctrl_idx],   self->ctrl_gain_.data()},
                {&L.loop.ctrl_forget[ctrl_idx], self->ctrl_forg_.data()},
            };
            linear_multi(self->pool_, specs, 2, self->ctrl_hid_.data(), nullptr, nullptr, T_cur);
            inkling2_loop_combine_cpu(in, msg, self->ctrl_gain_.data(), self->ctrl_forg_.data(), out, TH_);
        }

        void save_inp_sa(int T_cur) {
            std::memcpy(self->inp_sa_.data(), self->cur_.data(),
                        static_cast<size_t>(T_cur) * self->cfg_.n_embd * sizeof(float));
        }

        void cross_pass_messages(int ip, int n_bank, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(ip)];
            inkling2_depth_mix_cpu(self->bank_, n_bank, self->bank_out_.data(),
                                   static_cast<const float *>(L.loop.msg_query.ptr),
                                   self->messages_.data(), self->cfg_.n_embd, 4, T_cur, self->cfg_.rms_eps);
        }

        void attn_inputs_and_qkv(int ip, int n_blk, bool has_msg, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(ip)];
            const auto & cfg = self->cfg_;
            const int H_     = cfg.n_embd;
            const size_t TH_ = static_cast<size_t>(T_cur) * H_;

            const float * inp_q = self->cur_.data();
            const float * inp_k = self->cur_.data();
            const float * inp_v = self->cur_.data();
            if (L.attn_res_query.valid()) {
                const int n_q = L.is_swa ? 1 : 3;
                inkling2_depth_mix_cpu(self->blocks_, n_blk, self->cur_.data(),
                                       static_cast<const float *>(L.attn_res_query.ptr),
                                       self->mixed3_.data(), H_, n_q, T_cur, cfg.rms_eps);
                inp_q = self->mixed3_.data();
                inp_k = L.is_swa ? self->mixed3_.data() : (self->mixed3_.data() + TH_);
                inp_v = L.is_swa ? self->mixed3_.data() : (self->mixed3_.data() + 2 * TH_);
            }

            if (has_msg) {
                apply_ctrl(L, inp_q, 0, self->inputs_[0].data(), T_cur);
                apply_ctrl(L, inp_k, 1, self->inputs_[1].data(), T_cur);
                apply_ctrl(L, inp_v, 2, self->inputs_[2].data(), T_cur);
                inp_q = self->inputs_[0].data();
                inp_k = self->inputs_[1].data();
                inp_v = self->inputs_[2].data();
            }

            float * norm_q = self->inputs_[0].data();
            float * norm_k = self->inputs_[1].data();
            float * norm_v = self->inputs_[2].data();

            if (L.is_swa && !has_msg) {
                rmsnorm(inp_q, static_cast<const float *>(L.attn_norm.ptr), norm_q, H_, T_cur, cfg.rms_eps);
                const LinearSpec specs[6] = {
                    {&L.wq,             self->q_.data()},
                    {&L.wqkv_gate,      self->attn_gate_.data()},
                    {&L.wk,             self->k_raw_.data()},
                    {&L.wv,             self->v_raw_.data()},
                    {&L.attn_rel,       self->r_.data()},
                    {&L.attn_sink_proj, self->sinks_.data()},
                };
                linear_multi(self->pool_, specs, 6, norm_q, nullptr, nullptr, T_cur);
                norm_k = norm_q;
                norm_v = norm_q;
            } else {
                const float * wq_n = static_cast<const float *>(L.is_swa ? L.attn_norm.ptr : L.attn_q_inp_norm.ptr);
                const float * wk_n = static_cast<const float *>(L.is_swa ? L.attn_norm.ptr : L.attn_k_inp_norm.ptr);
                const float * wv_n = static_cast<const float *>(L.is_swa ? L.attn_norm.ptr : L.attn_v_inp_norm.ptr);
                rmsnorm(inp_q, wq_n, norm_q, H_, T_cur, cfg.rms_eps);
                rmsnorm(inp_k, wk_n, norm_k, H_, T_cur, cfg.rms_eps);
                rmsnorm(inp_v, wv_n, norm_v, H_, T_cur, cfg.rms_eps);

                const LinearSpec specs_q[4] = {
                    {&L.wq,             self->q_.data()},
                    {&L.wqkv_gate,      self->attn_gate_.data()},
                    {&L.attn_rel,       self->r_.data()},
                    {&L.attn_sink_proj, self->sinks_.data()},
                };
                linear_multi(self->pool_, specs_q, 4, norm_q, nullptr, nullptr, T_cur);

                if (!L.is_swa) {
                    const LinearSpec specs_k[2] = {
                        {&L.wk,               self->k_raw_.data()},
                        {&L.attn_k_conv_proj, self->k_dyn_.data()},
                    };
                    linear_multi(self->pool_, specs_k, 2, norm_k, nullptr, nullptr, T_cur);
                    const LinearSpec specs_v[2] = {
                        {&L.wv,               self->v_raw_.data()},
                        {&L.attn_v_conv_proj, self->v_dyn_.data()},
                    };
                    linear_multi(self->pool_, specs_v, 2, norm_v, nullptr, nullptr, T_cur);
                } else {
                    linear(self->pool_, L.wk, norm_k, nullptr, nullptr, self->k_raw_.data(), T_cur);
                    linear(self->pool_, L.wv, norm_v, nullptr, nullptr, self->v_raw_.data(), T_cur);
                }
            }

            apply_lora_cpu(L.lora[0], norm_q, self->q_.data(),     T_cur, self->lora_tmp_);
            apply_lora_cpu(L.lora[1], norm_k, self->k_raw_.data(), T_cur, self->lora_tmp_);
            apply_lora_cpu(L.lora[2], norm_v, self->v_raw_.data(), T_cur, self->lora_tmp_);
        }

        void attn_conv_kv_and_flash(int il, int ip, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(ip)];
            const auto & cfg = self->cfg_;
            const int d_kv   = cfg.n_head_kv * cfg.head_dim;
            const int n_ext  = L.is_swa ? cfg.swa_window : cfg.n_rel_extent;
            const int cap    = L.is_swa ? cfg.swa_cap : self->kv_cap_;
            const int swa_w  = L.is_swa ? cfg.swa_window : 0;
            const int32_t * tau_pos = L.is_swa ? nullptr : positions;

            inkling2_shortconv_cpu(self->k_raw_.data(), static_cast<const float *>(L.attn_k_conv.ptr),
                                   L.is_swa ? nullptr : self->k_dyn_.data(),
                                   self->conv_k_[static_cast<size_t>(il)].data(), self->k_.data(),
                                   nullptr, T_cur, d_kv, cfg.n_head_kv);
            inkling2_shortconv_cpu(self->v_raw_.data(), static_cast<const float *>(L.attn_v_conv.ptr),
                                   L.is_swa ? nullptr : self->v_dyn_.data(),
                                   self->conv_v_[static_cast<size_t>(il)].data(), self->v_.data(),
                                   nullptr, T_cur, d_kv, cfg.n_head_kv);
            inkling2_l2_clip_cpu(self->q_.data(), static_cast<const float *>(L.attn_q_clip.ptr), tau_pos,
                                 cfg.qk_clip, static_cast<float>(cfg.log_scale_floor), cfg.log_scale_alpha,
                                 T_cur, cfg.n_head, cfg.head_dim);
            inkling2_l2_clip_cpu(self->k_.data(), nullptr, nullptr, cfg.qk_clip, 1.0f, 0.0f,
                                 T_cur, cfg.n_head_kv, cfg.head_dim);
            inkling2_head_rmsnorm_cpu(self->v_.data(), T_cur, cfg.n_head_kv, cfg.head_dim, cfg.rms_eps);
            inkling2_l2_clip_cpu(self->r_.data(), static_cast<const float *>(L.attn_rel_clip.ptr), tau_pos,
                                 cfg.rel_clip, static_cast<float>(cfg.log_scale_floor), cfg.log_scale_alpha,
                                 T_cur, cfg.n_head, cfg.n_rel);
            inkling2_kv_write_cpu(self->k_.data(), self->v_.data(),
                                  self->k_cache_[static_cast<size_t>(il)].data(),
                                  self->v_cache_[static_cast<size_t>(il)].data(),
                                  cfg.kv_type, positions, T_cur, cfg.n_head_kv, cfg.head_dim, cap);
            inkling2_rel_bias_table_cpu(self->pool_, self->r_.data(),
                                        static_cast<const float *>(L.attn_rel_bias.ptr),
                                        self->sinks_.data(), self->bias_table_.data(),
                                        T_cur, cfg.n_head, cfg.n_rel, n_ext);
            inkling2_attn_cpu(self->pool_, self->q_.data(),
                              self->k_cache_[static_cast<size_t>(il)].data(),
                              self->v_cache_[static_cast<size_t>(il)].data(),
                              cfg.kv_type, self->bias_table_.data(), positions,
                              self->attn_out_.data(),
                              T_cur, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                              swa_w, n_ext, cap, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));
        }

        void attn_gate_and_wo(int ip, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(ip)];
            const size_t n = static_cast<size_t>(T_cur) * self->cfg_.n_head * self->cfg_.head_dim;
            for (size_t i = 0; i < n; ++i) {
                self->attn_out_[i] *= 1.0f / (1.0f + std::exp(-self->attn_gate_[i]));
            }
            linear(self->pool_, L.wo, self->attn_out_.data(), nullptr, nullptr, self->wo_raw_.data(), T_cur);
            apply_lora_cpu(L.lora[3], self->attn_out_.data(), self->wo_raw_.data(), T_cur, self->lora_tmp_);
        }

        void post_attn_conv_push_block(int il, int ip, int blk_idx, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(ip)];
            const int H_ = self->cfg_.n_embd;
            inkling2_shortconv_cpu(self->wo_raw_.data(), static_cast<const float *>(L.attn_post_conv.ptr),
                                   nullptr, self->conv_attn_[static_cast<size_t>(il)].data(),
                                   self->cur_.data(), nullptr, T_cur, H_, 0);
            std::memcpy(self->blocks_[static_cast<size_t>(blk_idx)].data(), self->inp_sa_.data(),
                        static_cast<size_t>(T_cur) * H_ * sizeof(float));
        }

        void post_attn_conv_add_residual(int il, int ip, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(ip)];
            const int H_ = self->cfg_.n_embd;
            inkling2_shortconv_cpu(self->wo_raw_.data(), static_cast<const float *>(L.attn_post_conv.ptr),
                                   nullptr, self->conv_attn_[static_cast<size_t>(il)].data(),
                                   self->cur_.data(), self->inp_sa_.data(), T_cur, H_, 0);
        }

        void ffn_inputs_and_norm(int ip, int n_blk, bool has_msg, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(ip)];
            const auto & cfg = self->cfg_;
            const int H_     = cfg.n_embd;
            inkling2_depth_mix_cpu(self->blocks_, n_blk, self->cur_.data(),
                                   static_cast<const float *>(L.ffn_res_query.ptr),
                                   self->mixed3_.data(), H_, 1, T_cur, cfg.rms_eps);
            const float * ffn_x = self->mixed3_.data();
            if (has_msg) {
                apply_ctrl(L, ffn_x, 3, self->inputs_[0].data(), T_cur);
                ffn_x = self->inputs_[0].data();
            }
            rmsnorm(ffn_x, static_cast<const float *>(L.ffn_norm.ptr), self->x_norm_.data(), H_, T_cur, cfg.rms_eps);
        }

        void moe_and_post_conv(int il, int ip, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(ip)];
            const auto & cfg = self->cfg_;
            const int H_     = cfg.n_embd;
            linear(self->pool_, L.ffn_gate_inp, self->x_norm_.data(), nullptr, nullptr, self->router_.data(), T_cur);
            moe_route_sigmoid(
                self->router_.data(),
                L.ffn_exp_probs_b.valid() ? static_cast<const float *>(L.ffn_exp_probs_b.ptr) : nullptr,
                self->top_ids_.data(), self->top_w_.data(),
                T_cur, cfg.n_expert, cfg.n_expert_used, true, cfg.expert_weights_scale, 0, 0);
            inkling2_moe_ffn_cpu(self->pool_, L.ffn_gate_up_exps, L.ffn_down_exps,
                                 self->x_norm_.data(), self->top_ids_.data(), self->top_w_.data(),
                                 self->moe_raw_.data(), T_cur, cfg.n_expert_used,
                                 cfg.situ_beta, cfg.situ_linear_beta);
            inkling2_shortconv_cpu(self->moe_raw_.data(), static_cast<const float *>(L.ffn_post_conv.ptr),
                                   nullptr, self->conv_ffn_[static_cast<size_t>(il)].data(),
                                   self->cur_.data(), self->cur_.data(), T_cur, H_, 0);
        }

        void res_moe_if_enabled(int ip, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(ip)];
            const auto & cfg = self->cfg_;
            if (!L.has_res_moe || self->res_moe_scale_ == 0.0f) return;
            linear(self->pool_, L.res_ffn_gate_inp, self->x_norm_.data(), nullptr, nullptr, self->router_.data(), T_cur);
            moe_route_sigmoid(
                self->router_.data(), nullptr,
                self->top_ids_.data(), self->top_w_.data(),
                T_cur, self->res_moe_n_expert_, self->res_moe_k_used_, true, self->res_moe_scale_, 0, 0);
            inkling2_moe_ffn_cpu(self->pool_, L.res_ffn_gate_up_exps, L.res_ffn_down_exps,
                                 self->x_norm_.data(), self->top_ids_.data(), self->top_w_.data(),
                                 self->sub_out_.data(), T_cur, self->res_moe_k_used_,
                                 cfg.situ_beta, cfg.situ_linear_beta);
            add_inplace(self->cur_.data(), self->sub_out_.data(), static_cast<size_t>(T_cur) * cfg.n_embd);
        }

        void on_layer_end(int /*ip*/, int /*n_blk*/, int /*T_cur*/) {}

        void invoke_layer_hook(int ip, int T_cur, LayerHook * hook) {
            hook->on_post_layer(ip, -1, self->cur_.data(), T_cur, self->cfg_.n_embd, 1, nullptr);
        }

        void prepare_next_core_pass(int n_pre_blk, int n_bank, int T_cur) {
            const size_t bytes = static_cast<size_t>(T_cur) * self->cfg_.n_embd * sizeof(float);
            for (int k = 0; k < n_bank; ++k) {
                std::memcpy(self->bank_[static_cast<size_t>(k)].data(),
                            self->blocks_[static_cast<size_t>(n_pre_blk + 1 + k)].data(), bytes);
            }
            std::memcpy(self->bank_out_.data(), self->cur_.data(),     bytes);
            std::memcpy(self->cur_.data(),      self->prelude_.data(), bytes);
        }
    };

    CpuOps ops{this, positions};

    // 1. Prelude [0, core_start)
    int n_blocks = 0;
    for (int ip = 0; ip < cfg_.core_start; ++ip) {
        run_inkling2_layer(ops, cfg_, hook_, ip, ip, T, n_blocks, false);
    }
    std::memcpy(prelude_.data(), cur_.data(), TH * sizeof(float));

    // 2. Looped Core [core_start, core_end) x n_passes
    if (cfg_.core_start < cfg_.core_end) {
        run_inkling2_core_passes(ops, cfg_, hook_, T);
        n_blocks = (cfg_.core_end + cfg_.attn_res_block_size - 1) / cfg_.attn_res_block_size;
    }

    // 3. Postlude [core_end, n_phys)
    for (int ip = cfg_.core_end; ip < cfg_.n_phys; ++ip) {
        run_inkling2_layer(ops, cfg_, hook_, ip, ip, T, n_blocks, false);
    }

    // 4. Output depth mix + optional final-layer hook + RMSNorm + lm_head + softcap
    inkling2_depth_mix_cpu(blocks_, n_blocks, cur_.data(),
                           static_cast<const float *>(output_res_query_.ptr),
                           mixed3_.data(), H, 1, T, cfg_.rms_eps);
    if (hook_ != nullptr && hook_->hooks_layer(cfg_.n_phys - 1)) {
        hook_->on_post_layer(cfg_.n_phys - 1, -1, mixed3_.data(), T, H, 1, nullptr);
    }

    if (compute_logits && out_logits != nullptr) {
        rmsnorm(mixed3_.data() + static_cast<size_t>(T - 1) * H,
                static_cast<const float *>(output_norm_.ptr),
                x_norm_.data(), H, 1, cfg_.rms_eps);
        linear(pool_, output_, x_norm_.data(), nullptr, nullptr, logits_padded_.data(), 1);
        softcap_tanh(logits_padded_.data(), cfg_.n_vocab_unpadded, cfg_.logit_softcap);
        std::memcpy(out_logits, logits_padded_.data(),
                    static_cast<size_t>(cfg_.n_vocab_unpadded) * sizeof(float));
    }
}

void Inkling2CpuModel::forward(const std::vector<int32_t> & tokens,
                               const std::vector<int32_t> & positions,
                               std::vector<float> & out_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T == 0 || T != static_cast<int>(positions.size())) {
        throw std::runtime_error("Inkling2CpuModel::forward invalid token/pos sizes");
    }
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab_unpadded));
    run_forward(tokens.data(), positions.data(), T, out_logits.data(), true);
}

int32_t Inkling2CpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    std::vector<float> logits(static_cast<size_t>(cfg_.n_vocab_unpadded));
    run_forward(&token, &pos, 1, logits.data(), true);
    int32_t best = 0;
    float best_v = logits[0];
    for (int i = 1; i < cfg_.n_vocab_unpadded; ++i) {
        if (logits[static_cast<size_t>(i)] > best_v) {
            best_v = logits[static_cast<size_t>(i)];
            best   = i;
        }
    }
    return best;
}

void Inkling2CpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab_unpadded));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
