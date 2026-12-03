#include "cpu/maxwell_moe_cpu.h"
#include "cpu/rknpu_matmul.h"
#include "models/maxwell_moe_runner.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace rookery::cpu {

namespace {

size_t kv_elem_bytes_d128(KvCacheType kv_type) {
    if (kv_type == KvCacheType::Q8_0) return sizeof(CpuGqaKv128Q8Pos);
    if (kv_type == KvCacheType::Q4_0) return sizeof(CpuGqaKv128Q4Pos);
    return 128 * sizeof(uint16_t);
}

size_t ik_pos_bytes(int idx_dim, bool ik_q4_0) {
    if (ik_q4_0) return static_cast<size_t>(idx_dim / 32) * sizeof(BlockQ4_0);
    return static_cast<size_t>(idx_dim) * sizeof(uint16_t);
}

void qk_norm_rope_neox_cpu(
    float * x, const float * norm_w, const int32_t * pos,
    int T, int n_heads, int head_dim, float rms_eps, float freq_base) {

    const int half = head_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] = std::pow(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    }

    for (int t = 0; t < T; ++t) {
        const float p = static_cast<float>(pos[t]);
        for (int h = 0; h < n_heads; ++h) {
            float * row = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) ss += row[d] * row[d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + rms_eps);
            if (norm_w) {
                for (int d = 0; d < head_dim; ++d) row[d] *= inv * norm_w[d];
            } else {
                for (int d = 0; d < head_dim; ++d) row[d] *= inv;
            }
            for (int i = 0; i < half; ++i) {
                const float theta = p * inv_freq[static_cast<size_t>(i)];
                const float c = std::cos(theta);
                const float s = std::sin(theta);
                const float x0 = row[i];
                const float x1 = row[i + half];
                row[i]        = x0 * c - x1 * s;
                row[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

void hc_head_rmsnorm4_cpu(
    const float * inpL, const float * mixes,
    const float * hc_scale, const float * hc_base, const float * out_norm_w,
    float * out, int n_embd, int T, float hc_eps, float rms_eps) {

    const float sc = hc_scale[0];
    for (int t = 0; t < T; ++t) {
        float pre[4];
        const float * m = mixes + static_cast<size_t>(t) * 4;
        for (int s = 0; s < 4; ++s) {
            pre[s] = 1.0f / (1.0f + std::exp(-(m[s] * sc + hc_base[s]))) + hc_eps;
        }
        const float * r0 = inpL + (static_cast<size_t>(t) * 4 + 0) * n_embd;
        const float * r1 = inpL + (static_cast<size_t>(t) * 4 + 1) * n_embd;
        const float * r2 = inpL + (static_cast<size_t>(t) * 4 + 2) * n_embd;
        const float * r3 = inpL + (static_cast<size_t>(t) * 4 + 3) * n_embd;
        float * yo = out + static_cast<size_t>(t) * n_embd;

        float ss = 0.0f;
        for (int i = 0; i < n_embd; ++i) {
            const float v = pre[0] * r0[i] + pre[1] * r1[i] + pre[2] * r2[i] + pre[3] * r3[i];
            yo[i] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n_embd) + rms_eps);
        for (int i = 0; i < n_embd; ++i) {
            yo[i] = yo[i] * inv * (out_norm_w ? out_norm_w[i] : 1.0f);
        }
    }
}

void msa_idx_k_write_cpu(
    const float * ik, uint8_t * ik_cache, bool ik_q4_0,
    const int32_t * pos, int T, int idx_dim) {

    const int n_blk = idx_dim / 32;
    for (int t = 0; t < T; ++t) {
        const int p = pos[t];
        const float * src = ik + static_cast<size_t>(t) * idx_dim;
        if (ik_q4_0) {
            auto * dst = reinterpret_cast<BlockQ4_0 *>(ik_cache) + static_cast<size_t>(p) * n_blk;
            for (int b = 0; b < n_blk; ++b) {
                const float * xb = src + b * 32;
                float max_v = 0.0f, amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float ab = std::fabs(xb[i]);
                    if (ab > amax) { amax = ab; max_v = xb[i]; }
                }
                const float d  = max_v * (-0.125f);
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                dst[b].d = f32_to_f16(d);
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::clamp(static_cast<int>(std::floor(xb[2 * i + 0] * id + 8.5f)), 0, 15);
                    int q1 = std::clamp(static_cast<int>(std::floor(xb[2 * i + 1] * id + 8.5f)), 0, 15);
                    dst[b].qs[i] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        } else {
            auto * dst = reinterpret_cast<uint16_t *>(ik_cache) + static_cast<size_t>(p) * idx_dim;
            for (int d = 0; d < idx_dim; ++d) dst[d] = f32_to_f16(src[d]);
        }
    }
}

void msa_indexer_topk_cpu(
    ThreadPool & pool,
    const float * iq, const uint8_t * ik_cache, bool ik_q4_0,
    const int32_t * pos, int32_t * out_blocks, int32_t * out_kcnt,
    int T, int n_idx_heads, int idx_dim, int blk_size, int prefix_blks, int local_blks,
    int k_max, int dense_prefix_tokens) {

    const int n_blk_d = idx_dim / 32;

    for (int t = 0; t < T; ++t) {
        const int p = pos[t];
        if (p < dense_prefix_tokens) {
            out_kcnt[t] = 0;
            continue;
        }
        const int kv_len = p + 1;
        const int nblk   = (kv_len + blk_size - 1) / blk_size;
        const int cur_b  = p / blk_size;
        const int K      = std::min(k_max, nblk);
        out_kcnt[t] = K;

        pool.parallel_for(n_idx_heads, [&](int h0, int h1, int /*tid*/) {
            std::vector<float> scores(static_cast<size_t>(nblk));
            for (int h = h0; h < h1; ++h) {
                const float * qh = iq + (static_cast<size_t>(t) * n_idx_heads + h) * idx_dim;
                for (int b = 0; b < nblk; ++b) {
                    if (b < prefix_blks || (b <= cur_b && b > cur_b - local_blks)) {
                        scores[static_cast<size_t>(b)] = 1e30f;
                        continue;
                    }
                    const int p_start = b * blk_size;
                    const int p_end   = std::min(p_start + blk_size, kv_len);
                    float best = -FLT_MAX;
                    for (int kp = p_start; kp < p_end; ++kp) {
                        float dot = 0.0f;
                        if (ik_q4_0) {
                            const auto * kb = reinterpret_cast<const BlockQ4_0 *>(ik_cache) + static_cast<size_t>(kp) * n_blk_d;
                            for (int bi = 0; bi < n_blk_d; ++bi) {
                                const float kd = f16_to_f32(kb[bi].d);
                                float s = 0.0f;
                                for (int i = 0; i < 16; ++i) {
                                    const uint8_t byte = kb[bi].qs[i];
                                    s += qh[bi * 32 + 2 * i + 0] * static_cast<float>(static_cast<int>( byte       & 0xFu) - 8);
                                    s += qh[bi * 32 + 2 * i + 1] * static_cast<float>(static_cast<int>((byte >> 4) & 0xFu) - 8);
                                }
                                dot += kd * s;
                            }
                        } else {
                            const auto * kf = reinterpret_cast<const uint16_t *>(ik_cache) + static_cast<size_t>(kp) * idx_dim;
                            for (int d = 0; d < idx_dim; ++d) dot += qh[d] * f16_to_f32(kf[d]);
                        }
                        if (dot > best) best = dot;
                    }
                    scores[static_cast<size_t>(b)] = best;
                }

                int32_t * dst = out_blocks + (static_cast<size_t>(t) * n_idx_heads + h) * k_max;
                for (int ki = 0; ki < K; ++ki) {
                    float best_v = -FLT_MAX;
                    int   best_i = 0;
                    for (int b = 0; b < nblk; ++b) {
                        if (scores[static_cast<size_t>(b)] > best_v) {
                            best_v = scores[static_cast<size_t>(b)];
                            best_i = b;
                        }
                    }
                    dst[ki] = best_i;
                    scores[static_cast<size_t>(best_i)] = -FLT_MAX;
                }
            }
        });
    }
}

void dequant_gqa128_entry(const void * cache, KvCacheType kv_type, size_t idx, float * dst) {
    if (kv_type == KvCacheType::Q8_0) {
        const auto & e = static_cast<const CpuGqaKv128Q8Pos *>(cache)[idx];
        for (int b = 0; b < 4; ++b) {
            const float d = e.d[b];
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * static_cast<float>(e.qs[b * 32 + i]);
        }
    } else if (kv_type == KvCacheType::Q4_0) {
        const auto & e = static_cast<const CpuGqaKv128Q4Pos *>(cache)[idx];
        for (int b = 0; b < 4; ++b) {
            const float d = e.d[b];
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = e.qs[b * 16 + i];
                dst[b * 32 + i]      = d * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                dst[b * 32 + i + 16] = d * static_cast<float>(static_cast<int>(byte >> 4)    - 8);
            }
        }
    } else {
        const auto * src = static_cast<const uint16_t *>(cache) + idx * 128;
        for (int d = 0; d < 128; ++d) dst[d] = f16_to_f32(src[d]);
    }
}

void gqa_attn_d128_msa_cpu(
    ThreadPool & pool,
    const float * q,
    const void * k_cache, const void * v_cache, KvCacheType kv_type,
    const int32_t * pos, const int32_t * msa_blocks, const int32_t * msa_kcnt,
    float * out,
    int T, int n_head, int n_kv, int kv_cap, int blk_size, int k_max, float scale) {

    const int gqa = n_head / n_kv;
    const int total = T * n_head;

    pool.parallel_for(total, [&](int task0, int task1, int /*tid*/) {
        float qs[128], kv[128], vv[128], acc[128];
        for (int task = task0; task < task1; ++task) {
            const int t   = task / n_head;
            const int h   = task % n_head;
            const int kvh = h / gqa;
            const int kv_len = pos[t] + 1;
            const int k_sel  = msa_kcnt[t];

            const float * qr = q + (static_cast<size_t>(t) * n_head + h) * 128;
            for (int d = 0; d < 128; ++d) qs[d] = qr[d] * scale;

            float m_i = -FLT_MAX;
            float l_i = 0.0f;
            std::memset(acc, 0, sizeof(acc));

            auto attend_p = [&](int p) {
                const size_t idx = static_cast<size_t>(kvh) * kv_cap + p;
                dequant_gqa128_entry(k_cache, kv_type, idx, kv);
                dequant_gqa128_entry(v_cache, kv_type, idx, vv);
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) dot += qs[d] * kv[d];
                const float m_new = std::max(m_i, dot);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : std::exp(m_i - m_new);
                const float beta  = std::exp(dot - m_new);
                l_i = l_i * alpha + beta;
                for (int d = 0; d < 128; ++d) acc[d] = acc[d] * alpha + beta * vv[d];
                m_i = m_new;
            };

            if (k_sel == 0) {
                for (int p = 0; p < kv_len; ++p) attend_p(p);
            } else {
                const int32_t * blks = msa_blocks + (static_cast<size_t>(t) * n_kv + kvh) * k_max;
                for (int bi = 0; bi < k_sel; ++bi) {
                    const int p0 = blks[bi] * blk_size;
                    const int p1 = std::min(p0 + blk_size, kv_len);
                    for (int p = p0; p < p1; ++p) attend_p(p);
                }
            }

            float * dst = out + (static_cast<size_t>(t) * n_head + h) * 128;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            for (int d = 0; d < 128; ++d) dst[d] = acc[d] * inv_l;
        }
    });
}

} // namespace

CpuTensor MaxwellMoeCpuModel::bind_tensor(const std::string & name, bool required) const {
    const auto loc = sg_.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("MaxwellMoeCpuModel: missing tensor '" + name + "'");
        return CpuTensor{};
    }
    CpuTensor t;
    t.ptr    = loc.data();
    t.dtype  = loc.info->dtype;
    t.nbytes = loc.info->nbytes;
    for (int d = 0; d < 4; ++d) t.ne[d] = loc.info->ne[d];
    return t;
}

void MaxwellMoeCpuModel::load(const std::string & gguf_path,
                              int max_ctx,
                              KvCacheType kv_type,
                              int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    sg_  = ShardedGguf::open(gguf_path);
    cfg_ = parse_maxwell_config(sg_, max_ctx, kv_type);
    msa_enabled_ = (cfg_.max_ctx > cfg_.idx_dense_prefix);
    pool_.init(n_threads);

    tok_embd_      = bind_tensor("token_embd.weight");
    output_        = bind_tensor("output.weight", false);
    if (!output_.valid()) output_ = tok_embd_;
    hc_head_fn_    = bind_tensor("output_hc_fn.weight");
    hc_head_base_  = bind_tensor("output_hc_base.weight");
    hc_head_scale_ = bind_tensor("output_hc_scale.weight");
    output_norm_   = bind_tensor("output_norm.weight");

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto & L = layers_[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";

        L.attn_norm   = bind_tensor(p + "attn_norm.weight");
        L.ffn_norm    = bind_tensor(p + "ffn_norm.weight");
        L.wq          = bind_tensor(p + "attn_q.weight");
        L.wk          = bind_tensor(p + "attn_k.weight");
        L.wv          = bind_tensor(p + "attn_v.weight");
        L.wo          = bind_tensor(p + "attn_output.weight");
        L.attn_q_norm = bind_tensor(p + "attn_q_norm.weight");
        L.attn_k_norm = bind_tensor(p + "attn_k_norm.weight");

        if (msa_enabled_) {
            L.idx_q_proj = bind_tensor(p + "indexer.q_proj.weight", false);
            L.idx_k_proj = bind_tensor(p + "indexer.k_proj.weight", false);
            L.idx_q_norm = bind_tensor(p + "indexer.q_norm.weight", false);
            L.idx_k_norm = bind_tensor(p + "indexer.k_norm.weight", false);
        }

        L.hc_attn_fn    = bind_tensor(p + "hc_attn_fn.weight");
        L.hc_attn_base  = bind_tensor(p + "hc_attn_base.weight");
        L.hc_attn_scale = bind_tensor(p + "hc_attn_scale.weight");
        L.hc_ffn_fn     = bind_tensor(p + "hc_ffn_fn.weight");
        L.hc_ffn_base   = bind_tensor(p + "hc_ffn_base.weight");
        L.hc_ffn_scale  = bind_tensor(p + "hc_ffn_scale.weight");

        if (il < cfg_.n_dense_lead) {
            L.ffn_gate = bind_tensor(p + "ffn_gate.weight");
            L.ffn_up   = bind_tensor(p + "ffn_up.weight");
            L.ffn_down = bind_tensor(p + "ffn_down.weight");
        } else {
            L.ffn_gate_inp    = bind_tensor(p + "ffn_gate_inp.weight");
            L.ffn_exp_probs_b = bind_tensor(p + "exp_probs_b.bias");
            L.ffn_gate_exps   = bind_tensor(p + "ffn_gate_exps.weight");
            L.ffn_up_exps     = bind_tensor(p + "ffn_up_exps.weight");
            L.ffn_down_exps   = bind_tensor(p + "ffn_down_exps.weight");
            L.ffn_gate_shexp  = bind_tensor(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp    = bind_tensor(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp  = bind_tensor(p + "ffn_down_shexp.weight");
        }
    }

    if (cfg_.n_head_kv <= 0 || cfg_.idx_head_dim <= 0 || cfg_.max_ctx <= 0) {
        throw std::runtime_error("MaxwellMoeCpuModel: invalid model dimensions");
    }
    kv_cap_ = std::max(1, std::min(cfg_.max_ctx, 256));
    const size_t elem_b = kv_elem_bytes_d128(cfg_.kv_type);
    const size_t kv_b   = static_cast<size_t>(cfg_.n_head_kv) * static_cast<size_t>(kv_cap_) * elem_b;
    const bool ik_q4_0  = (cfg_.kv_type == KvCacheType::Q4_0);
    const size_t ik_b   = static_cast<size_t>(kv_cap_) * ik_pos_bytes(cfg_.idx_head_dim, ik_q4_0);

    k_caches_.resize(static_cast<size_t>(cfg_.n_layers));
    v_caches_.resize(static_cast<size_t>(cfg_.n_layers));
    ik_caches_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        k_caches_[static_cast<size_t>(il)].assign(kv_b, 0);
        v_caches_[static_cast<size_t>(il)].assign(kv_b, 0);
        if (msa_enabled_ && layers_[static_cast<size_t>(il)].idx_k_proj.valid()) {
            ik_caches_[static_cast<size_t>(il)].assign(ik_b, 0);
        }
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[MaxwellMoE-CPU] Loaded (%d layers: %d dense + %d MoE[%d/%d], H=%d, hc=%d, MSA=%s, ctx=%d, kv=%s, threads=%d) in %.2f s\n",
                cfg_.n_layers, cfg_.n_dense_lead, cfg_.n_layers - cfg_.n_dense_lead,
                cfg_.n_expert_used, cfg_.n_expert, cfg_.n_embd, cfg_.hc_mult,
                msa_enabled_ ? "on" : "dense", cfg_.max_ctx, kv_cache_type_name(cfg_.kv_type),
                pool_.num_threads(), sec);
}

void MaxwellMoeCpuModel::ensure_kv_capacity(int max_pos) {
    if (max_pos < kv_cap_) return;
    if (max_pos >= cfg_.max_ctx) {
        throw std::runtime_error("MaxwellMoeCpuModel position exceeds max_ctx");
    }
    int new_cap = std::max(kv_cap_, 256);
    while (new_cap <= max_pos) new_cap = std::min(cfg_.max_ctx, new_cap * 2);

    const size_t elem_b = kv_elem_bytes_d128(cfg_.kv_type);
    const bool ik_q4_0  = (cfg_.kv_type == KvCacheType::Q4_0);
    const size_t ik_bpp = ik_pos_bytes(cfg_.idx_head_dim, ik_q4_0);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto re_stride = [&](std::vector<uint8_t> & buf) {
            std::vector<uint8_t> nb(static_cast<size_t>(cfg_.n_head_kv) * new_cap * elem_b, 0);
            for (int h = 0; h < cfg_.n_head_kv; ++h) {
                std::memcpy(nb.data() + static_cast<size_t>(h) * new_cap * elem_b,
                            buf.data() + static_cast<size_t>(h) * kv_cap_ * elem_b,
                            static_cast<size_t>(kv_cap_) * elem_b);
            }
            buf.swap(nb);
        };
        re_stride(k_caches_[static_cast<size_t>(il)]);
        re_stride(v_caches_[static_cast<size_t>(il)]);
        if (!ik_caches_[static_cast<size_t>(il)].empty()) {
            ik_caches_[static_cast<size_t>(il)].resize(static_cast<size_t>(new_cap) * ik_bpp, 0);
        }
    }
    kv_cap_ = new_cap;
}

void MaxwellMoeCpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    const size_t Ts     = static_cast<size_t>(T);
    const size_t H      = static_cast<size_t>(cfg_.n_embd);
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_mult) * H;
    const size_t d_q    = static_cast<size_t>(cfg_.n_head * cfg_.head_dim);
    const size_t d_kv   = static_cast<size_t>(cfg_.n_head_kv * cfg_.head_dim);

    inpL_.resize(Ts * hc_dim);
    inpL_alt_.resize(Ts * hc_dim);
    mixes_.resize(Ts * 24);
    post_.resize(Ts * 4);
    comb_.resize(Ts * 16);
    x_norm_.resize(Ts * H);
    sub_out_.resize(Ts * H);
    q_.resize(Ts * d_q);
    k_.resize(Ts * d_kv);
    v_.resize(Ts * d_kv);
    attn_out_.resize(Ts * d_q);
    ffn_g_.resize(Ts * static_cast<size_t>(cfg_.n_ff_dense));
    ffn_u_.resize(Ts * static_cast<size_t>(cfg_.n_ff_dense));
    if (cfg_.n_expert > 0) {
        router_.resize(Ts * static_cast<size_t>(cfg_.n_expert));
        top_ids_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
        top_w_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
    }
    if (msa_enabled_) {
        const size_t k_max = static_cast<size_t>(cfg_.idx_prefix_blks + cfg_.idx_local_blks + cfg_.idx_top_k);
        iq_.resize(Ts * static_cast<size_t>(cfg_.idx_n_head * cfg_.idx_head_dim));
        ik_.resize(Ts * static_cast<size_t>(cfg_.idx_head_dim));
        msa_blocks_.resize(Ts * static_cast<size_t>(cfg_.idx_n_head) * k_max);
        msa_kcnt_.resize(Ts);
    }
    max_alloc_T_ = T;
}

void MaxwellMoeCpuModel::run_forward(
    const int32_t * tokens, const int32_t * positions, int T,
    float * out_logits, bool compute_logits) {

    if (T <= 0) return;
    int max_pos = positions[0];
    for (int t = 1; t < T; ++t) max_pos = std::max(max_pos, positions[t]);
    ensure_kv_capacity(max_pos);
    ensure_batch_buffers(T);

    const int   H        = cfg_.n_embd;
    const int   hc_dim   = cfg_.hc_mult * H;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    embedding_lookup(tok_embd_, tokens, x_norm_.data(), H, T);
    for (int t = 0; t < T; ++t) {
        const float * src = x_norm_.data() + static_cast<size_t>(t) * H;
        for (int s = 0; s < cfg_.hc_mult; ++s) {
            std::memcpy(inpL_.data() + (static_cast<size_t>(t) * cfg_.hc_mult + s) * H,
                        src, static_cast<size_t>(H) * sizeof(float));
        }
    }

    struct CpuOps {
        MaxwellMoeCpuModel * self;
        const int32_t *      positions;
        int                  hc_dim;
        float                kq_scale;
        int                  max_pos;

        void mhc_pre_attn(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            hc_flat_rmsnorm_mix(self->pool_, self->inpL_.data(), L.hc_attn_fn,
                                self->mixes_.data(), hc_dim, 24, T_cur, cfg.rms_eps);
            hc_sinkhorn4_pre_rmsnorm(
                self->inpL_.data(), self->mixes_.data(),
                static_cast<const float *>(L.hc_attn_scale.ptr),
                static_cast<const float *>(L.hc_attn_base.ptr),
                static_cast<const float *>(L.attn_norm.ptr),
                self->post_.data(), self->comb_.data(), self->x_norm_.data(),
                cfg.n_embd, T_cur, cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_eps);
        }

        void attn_qkv_and_kv_write(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            const LinearSpec specs[3] = {
                {&L.wq, self->q_.data()},
                {&L.wk, self->k_.data()},
                {&L.wv, self->v_.data()},
            };
            linear_multi(self->pool_, specs, 3, self->x_norm_.data(), nullptr, nullptr, T_cur);
            qk_norm_rope_neox_cpu(self->q_.data(), static_cast<const float *>(L.attn_q_norm.ptr),
                                  positions, T_cur, cfg.n_head, cfg.head_dim, cfg.rms_eps, cfg.rope_freq_base);
            qk_norm_rope_neox_cpu(self->k_.data(), static_cast<const float *>(L.attn_k_norm.ptr),
                                  positions, T_cur, cfg.n_head_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_freq_base);
            gqa_kv_write_d128(self->k_.data(), self->v_.data(), positions,
                              self->k_caches_[static_cast<size_t>(il)].data(),
                              self->v_caches_[static_cast<size_t>(il)].data(),
                              cfg.kv_type, T_cur, cfg.n_head_kv, self->kv_cap_);
        }

        void attn_msa_or_dense(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            if (self->msa_enabled_ && L.idx_k_proj.valid() && !self->ik_caches_[static_cast<size_t>(il)].empty()) {
                const bool ik_q4_0 = (cfg.kv_type == KvCacheType::Q4_0);
                linear(self->pool_, L.idx_k_proj, self->x_norm_.data(), nullptr, nullptr, self->ik_.data(), T_cur);
                qk_norm_rope_neox_cpu(self->ik_.data(), static_cast<const float *>(L.idx_k_norm.ptr),
                                      positions, T_cur, 1, cfg.idx_head_dim, cfg.rms_eps, cfg.rope_freq_base);
                msa_idx_k_write_cpu(self->ik_.data(), self->ik_caches_[static_cast<size_t>(il)].data(),
                                    ik_q4_0, positions, T_cur, cfg.idx_head_dim);

                if (max_pos + 1 <= cfg.idx_dense_prefix) {
                    gqa_attn_d128(self->pool_, self->q_.data(),
                                  self->k_caches_[static_cast<size_t>(il)].data(),
                                  self->v_caches_[static_cast<size_t>(il)].data(),
                                  cfg.kv_type, positions, self->attn_out_.data(),
                                  T_cur, cfg.n_head, cfg.n_head_kv, self->kv_cap_, kq_scale);
                } else {
                    linear(self->pool_, L.idx_q_proj, self->x_norm_.data(), nullptr, nullptr, self->iq_.data(), T_cur);
                    qk_norm_rope_neox_cpu(self->iq_.data(), static_cast<const float *>(L.idx_q_norm.ptr),
                                          positions, T_cur, cfg.idx_n_head, cfg.idx_head_dim, cfg.rms_eps, cfg.rope_freq_base);
                    const int k_max = cfg.idx_prefix_blks + cfg.idx_local_blks + cfg.idx_top_k;
                    msa_indexer_topk_cpu(self->pool_, self->iq_.data(),
                                         self->ik_caches_[static_cast<size_t>(il)].data(), ik_q4_0,
                                         positions, self->msa_blocks_.data(), self->msa_kcnt_.data(),
                                         T_cur, cfg.idx_n_head, cfg.idx_head_dim, cfg.idx_blk_size,
                                         cfg.idx_prefix_blks, cfg.idx_local_blks, k_max, cfg.idx_dense_prefix);
                    gqa_attn_d128_msa_cpu(self->pool_, self->q_.data(),
                                          self->k_caches_[static_cast<size_t>(il)].data(),
                                          self->v_caches_[static_cast<size_t>(il)].data(),
                                          cfg.kv_type, positions, self->msa_blocks_.data(), self->msa_kcnt_.data(),
                                          self->attn_out_.data(), T_cur, cfg.n_head, cfg.n_head_kv,
                                          self->kv_cap_, cfg.idx_blk_size, k_max, kq_scale);
                }
            } else {
                gqa_attn_d128(self->pool_, self->q_.data(),
                              self->k_caches_[static_cast<size_t>(il)].data(),
                              self->v_caches_[static_cast<size_t>(il)].data(),
                              cfg.kv_type, positions, self->attn_out_.data(),
                              T_cur, cfg.n_head, cfg.n_head_kv, self->kv_cap_, kq_scale);
            }
        }

        void attn_wo(int il, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(il)];
            linear(self->pool_, L.wo, self->attn_out_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
        }

        void mhc_post_attn_pre_ffn(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            hc_post4(self->sub_out_.data(), self->inpL_.data(),
                     self->post_.data(), self->comb_.data(), self->inpL_alt_.data(), cfg.n_embd, T_cur);
            hc_flat_rmsnorm_mix(self->pool_, self->inpL_alt_.data(), L.hc_ffn_fn,
                                self->mixes_.data(), hc_dim, 24, T_cur, cfg.rms_eps);
            hc_sinkhorn4_pre_rmsnorm(
                self->inpL_alt_.data(), self->mixes_.data(),
                static_cast<const float *>(L.hc_ffn_scale.ptr),
                static_cast<const float *>(L.hc_ffn_base.ptr),
                static_cast<const float *>(L.ffn_norm.ptr),
                self->post_.data(), self->comb_.data(), self->x_norm_.data(),
                cfg.n_embd, T_cur, cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_eps);
        }

        void dense_ffn(int il, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(il)];
            if (T_cur == 1 && (self->cfg_.n_ff_dense & 31) == 0 && (L.ffn_down.dtype != DType::Q6_K || (self->cfg_.n_ff_dense & 255) == 0)) {
                dense_ffn_swiglu_t1(self->pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                    self->x_norm_.data(), nullptr, nullptr, self->sub_out_.data());
            } else if (!RknpuEngine::instance().gated_ffn(&self->pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                                          self->x_norm_.data(), self->sub_out_.data(), T_cur, false)) {
                const LinearSpec specs[2] = {{&L.ffn_gate, self->ffn_g_.data()}, {&L.ffn_up, self->ffn_u_.data()}};
                linear_multi(self->pool_, specs, 2, self->x_norm_.data(), nullptr, nullptr, T_cur);
                silu_mul_mt(self->pool_, self->ffn_g_.data(), self->ffn_u_.data(), self->ffn_g_.data(),
                            static_cast<size_t>(T_cur) * self->cfg_.n_ff_dense);
                linear(self->pool_, L.ffn_down, self->ffn_g_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
            }
        }

        void moe_ffn(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            linear(self->pool_, L.ffn_gate_inp, self->x_norm_.data(), nullptr, nullptr, self->router_.data(), T_cur);
            moe_route_sigmoid(
                self->router_.data(), static_cast<const float *>(L.ffn_exp_probs_b.ptr),
                self->top_ids_.data(), self->top_w_.data(),
                T_cur, cfg.n_expert, cfg.n_expert_used, cfg.expert_weights_norm, cfg.expert_weights_scale, 0, 0);
            moe_ffn_with_shared(
                self->pool_,
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                self->x_norm_.data(), nullptr, nullptr,
                self->top_ids_.data(), self->top_w_.data(),
                self->sub_out_.data(), T_cur, cfg.n_expert_used, 0.0f, 0.0f);
        }

        void mhc_post_ffn(int /*il*/, int T_cur, bool /*layer_hooked*/) {
            hc_post4(self->sub_out_.data(), self->inpL_alt_.data(),
                     self->post_.data(), self->comb_.data(), self->inpL_.data(), self->cfg_.n_embd, T_cur);
        }

        void invoke_layer_hook(int il, int T_cur, LayerHook * hook) {
            hook->on_post_layer(il, -1, self->inpL_.data(), T_cur, self->cfg_.n_embd, self->cfg_.hc_mult, nullptr);
        }
    };

    CpuOps ops{this, positions, hc_dim, kq_scale, max_pos};
    run_maxwell_layers(ops, cfg_, hook_, 0, cfg_.n_layers, T);

    if (compute_logits && out_logits != nullptr) {
        const float * head_in = inpL_.data() + static_cast<size_t>(T - 1) * hc_dim;
        hc_flat_rmsnorm_mix(pool_, head_in, hc_head_fn_, mixes_.data(), hc_dim, 4, 1, cfg_.rms_eps);
        hc_head_rmsnorm4_cpu(head_in, mixes_.data(),
                             static_cast<const float *>(hc_head_scale_.ptr),
                             static_cast<const float *>(hc_head_base_.ptr),
                             static_cast<const float *>(output_norm_.ptr),
                             x_norm_.data(), H, 1, cfg_.hc_eps, cfg_.rms_eps);
        linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
    }
}

void MaxwellMoeCpuModel::forward(const std::vector<int32_t> & tokens,
                                 const std::vector<int32_t> & positions,
                                 std::vector<float> & out_logits,
                                 bool compute_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T == 0 || T != static_cast<int>(positions.size())) {
        throw std::runtime_error("MaxwellMoeCpuModel::forward invalid token/pos sizes");
    }
    if (compute_logits) out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(tokens.data(), positions.data(), T, compute_logits ? out_logits.data() : nullptr, compute_logits);
}

int32_t MaxwellMoeCpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    std::vector<float> logits(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, logits.data(), true);
    return argmax_f32(logits.data(), cfg_.n_vocab);
}

void MaxwellMoeCpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
