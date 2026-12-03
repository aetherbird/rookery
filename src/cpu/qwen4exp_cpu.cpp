#include "cpu/qwen4exp_cpu.h"
#include "models/qwen4exp_runner.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace rookery::cpu {

namespace {

void hc_grouped_rmsnorm_cpu(
    const float * x, const float * w, float * out, int H, int hc, int T, float eps) {
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * H;
            const float * xr = x + off;
            const float * wr = w + static_cast<size_t>(s) * H;
            float * orow = out + off;
            float ss = 0.0f;
            for (int d = 0; d < H; ++d) ss += xr[d] * xr[d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) orow[d] = xr[d] * inv * wr[d];
        }
    }
}

void scale_silu_inplace_cpu(float * x, float scale, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i] * scale;
        x[i] = v / (1.0f + std::exp(-v));
    }
}

void hc_pre_gated_mean_cpu(
    const float * xn, const float * gate, float * mixed, int H, int hc, int T) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int t = 0; t < T; ++t) {
        float * dst = mixed + static_cast<size_t>(t) * H;
        std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
        for (int s = 0; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * H;
            const float * xr = xn + off;
            const float * gr = gate + off;
            for (int d = 0; d < H; ++d) {
                dst[d] += xr[d] / (1.0f + std::exp(-gr[d]));
            }
        }
        for (int d = 0; d < H; ++d) dst[d] *= inv_hc;
    }
}

void hc_combine_cpu(
    float * res_hc, const float * block_out, const float * inject,
    float inject_scale, int H, int hc, int T) {
    for (int t = 0; t < T; ++t) {
        const float * bo = block_out + static_cast<size_t>(t) * H;
        const float * inj = inject + static_cast<size_t>(t) * hc;
        for (int s = 0; s < hc; ++s) {
            const float w = 2.0f / (1.0f + std::exp(-(inj[s] * inject_scale)));
            float * dst = res_hc + (static_cast<size_t>(t) * hc + s) * H;
            for (int d = 0; d < H; ++d) dst[d] += bo[d] * w;
        }
    }
}

void ple_gate_value_cpu(
    const float * key, const float * query, const float * value,
    float * gated, int H, int hc, int T) {
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    for (int t = 0; t < T; ++t) {
        const float * vr = value + static_cast<size_t>(t) * H;
        for (int s = 0; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * H;
            const float * kr = key + off;
            const float * qr = query + off;
            float dot = 0.0f;
            for (int d = 0; d < H; ++d) dot += kr[d] * qr[d];
            const float sc  = dot * inv_sqrt_h;
            const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
            const float g   = 1.0f / (1.0f + std::exp(-(sgn * mag)));
            float * gr = gated + off;
            for (int d = 0; d < H; ++d) gr[d] = vr[d] * g;
        }
    }
}

void ple_dilated_conv1d_silu_add_cpu(
    const float * norm_in, const float * conv_w, float * conv_state,
    const float * gated, float * res_hc,
    int hc_dim, int kern, int dil, int T) {

    const int hist = (kern - 1) * dil;
    std::vector<float> hbuf(static_cast<size_t>(hist));
    for (int c = 0; c < hc_dim; ++c) {
        const float * wc = conv_w + static_cast<size_t>(c) * kern;
        for (int i = 0; i < hist; ++i) {
            hbuf[static_cast<size_t>(i)] = conv_state[static_cast<size_t>(i) * hc_dim + c];
        }
        for (int t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(t) * hc_dim + c;
            const float x_cur = norm_in[idx];
            float acc = 0.0f;
            for (int k = 0; k < kern - 1; ++k) {
                const int lag = (kern - 1 - k) * dil;
                acc += wc[k] * hbuf[static_cast<size_t>(hist - lag)];
            }
            acc += wc[kern - 1] * x_cur;
            const float conv_silu = acc / (1.0f + std::exp(-acc));
            res_hc[idx] += gated[idx] + conv_silu;
            for (int i = 0; i < hist - 1; ++i) hbuf[static_cast<size_t>(i)] = hbuf[static_cast<size_t>(i + 1)];
            if (hist > 0) hbuf[static_cast<size_t>(hist - 1)] = x_cur;
        }
        for (int i = 0; i < hist; ++i) {
            conv_state[static_cast<size_t>(i) * hc_dim + c] = hbuf[static_cast<size_t>(i)];
        }
    }
}

void q4_gdn_conv1d_silu_l2_cpu(
    ThreadPool & pool,
    const float * qkv_raw, const float * conv_w, float * conv_state, float * qkv_conv,
    int T, int n_k_heads, int n_v_heads, int d_state, float eps) {

    const int conv_dim = (2 * n_k_heads + n_v_heads) * d_state;
    pool.parallel_for(conv_dim, [&](int c0, int c1, int /*tid*/) {
        for (int c = c0; c < c1; ++c) {
            float s0 = conv_state[0 * conv_dim + c];
            float s1 = conv_state[1 * conv_dim + c];
            float s2 = conv_state[2 * conv_dim + c];
            const float w0 = conv_w[c * 4 + 0];
            const float w1 = conv_w[c * 4 + 1];
            const float w2 = conv_w[c * 4 + 2];
            const float w3 = conv_w[c * 4 + 3];
            for (int t = 0; t < T; ++t) {
                const size_t idx = static_cast<size_t>(t) * conv_dim + c;
                const float x = qkv_raw[idx];
                const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
                qkv_conv[idx] = acc / (1.0f + std::exp(-acc));
                s0 = s1; s1 = s2; s2 = x;
            }
            conv_state[0 * conv_dim + c] = s0;
            conv_state[1 * conv_dim + c] = s1;
            conv_state[2 * conv_dim + c] = s2;
        }
    });

    const int n_qk = 2 * n_k_heads;
    const float eps2 = eps * eps;
    for (int t = 0; t < T; ++t) {
        float * row = qkv_conv + static_cast<size_t>(t) * conv_dim;
        for (int qk_h = 0; qk_h < n_qk; ++qk_h) {
            float * x = row + static_cast<size_t>(qk_h) * d_state;
            float ss = 0.0f;
            for (int d = 0; d < d_state; ++d) ss += x[d] * x[d];
            const float inv = 1.0f / std::sqrt(std::max(ss, eps2));
            for (int d = 0; d < d_state; ++d) x[d] *= inv;
        }
    }
}

void q4_gdn_gate_beta_cpu(
    float * alpha, const float * dt_bias, const float * ssm_a, float * beta,
    int T, int n_v_heads) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_v_heads; ++h) {
            const size_t off = static_cast<size_t>(t) * n_v_heads + h;
            const float x = alpha[off] + dt_bias[h];
            const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
            alpha[off] = sp * ssm_a[h];
            beta[off]  = 1.0f / (1.0f + std::exp(-beta[off]));
        }
    }
}

void q4_gdn_recurrence_cpu(
    ThreadPool & pool,
    const float * qkv_conv, const float * g, const float * beta,
    float * state, float * out,
    int T, int n_k_heads, int n_v_heads, int d_state, float scale) {

    const int row_stride = (2 * n_k_heads + n_v_heads) * d_state;
    pool.parallel_for(n_v_heads, [&](int h0, int h1, int /*tid*/) {
        for (int h = h0; h < h1; ++h) {
            const int kh = h % n_k_heads;
            const int q_base = kh * d_state;
            const int k_base = (n_k_heads + kh) * d_state;
            const int v_base = (2 * n_k_heads + h) * d_state;
            float * S = state + static_cast<size_t>(h) * d_state * d_state;

            for (int t = 0; t < T; ++t) {
                const float * row = qkv_conv + static_cast<size_t>(t) * row_stride;
                const float * qt  = row + q_base;
                const float * kt  = row + k_base;
                const float * vt  = row + v_base;
                const float d_dec = std::exp(g[static_cast<size_t>(t) * n_v_heads + h]);
                const float bval  = beta[static_cast<size_t>(t) * n_v_heads + h];
                float * oh = out + (static_cast<size_t>(t) * n_v_heads + h) * d_state;

                for (int col = 0; col < d_state; ++col) {
                    float * s_col = S + static_cast<size_t>(col) * d_state;
                    float kv = 0.0f;
                    for (int i = 0; i < d_state; ++i) {
                        s_col[i] *= d_dec;
                        kv += s_col[i] * kt[i];
                    }
                    const float delta = (vt[col] - kv) * bval;
                    float o_val = 0.0f;
                    for (int i = 0; i < d_state; ++i) {
                        s_col[i] += delta * kt[i];
                        o_val += s_col[i] * qt[i];
                    }
                    oh[col] = o_val * scale;
                }
            }
        }
    });
}

void partial_neox_rope_vec(float * x, int rope_dim, float pos, float freq_base) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq  = std::pow(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float theta = pos * freq;
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

void qsa_k_raw_write_and_pool_cpu(
    const float * k_raw, float * k_raw_cache, float * k_pool_cache,
    const float * k_norm_w, const int32_t * pos,
    int T, int idx_dim, int kpool, int rope_dim, float rms_eps, float freq_base) {

    for (int t = 0; t < T; ++t) {
        const int p = pos[t];
        std::memcpy(k_raw_cache + static_cast<size_t>(p) * idx_dim,
                    k_raw + static_cast<size_t>(t) * idx_dim,
                    static_cast<size_t>(idx_dim) * sizeof(float));
    }

    const float inv_kp = 1.0f / static_cast<float>(kpool);
    for (int t = 0; t < T; ++t) {
        const int p = pos[t];
        if (((p + 1) % kpool) != 0) continue;
        const int b  = p / kpool;
        const int p0 = b * kpool;
        float * dst = k_pool_cache + static_cast<size_t>(b) * idx_dim;
        float ss = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            float acc = 0.0f;
            for (int m = 0; m < kpool; ++m) acc += k_raw_cache[static_cast<size_t>(p0 + m) * idx_dim + d];
            const float v = acc * inv_kp;
            dst[d] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(idx_dim) + rms_eps);
        for (int d = 0; d < idx_dim; ++d) dst[d] *= inv * k_norm_w[d];
        partial_neox_rope_vec(dst, rope_dim, static_cast<float>(p0), freq_base);
    }
}

void qsa_q_norm_rope_cpu(
    float * q, const float * q_norm_w, const int32_t * pos,
    int T, int n_idx_h, int idx_dim, int rope_dim, float rms_eps, float freq_base) {

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_idx_h; ++h) {
            float * dst = q + (static_cast<size_t>(t) * n_idx_h + h) * idx_dim;
            float ss = 0.0f;
            for (int d = 0; d < idx_dim; ++d) ss += dst[d] * dst[d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(idx_dim) + rms_eps);
            for (int d = 0; d < idx_dim; ++d) dst[d] *= inv * q_norm_w[d];
            partial_neox_rope_vec(dst, rope_dim, static_cast<float>(pos[t]), freq_base);
        }
    }
}

void qsa_select_topk_cpu(
    ThreadPool & pool,
    const float * q_idx, const float * k_pool_cache, const int32_t * pos,
    int32_t * sel_pos, int32_t * sel_len,
    int T, int n_idx_h, int idx_dim, int kpool, int top_k) {

    const int n_top   = top_k / kpool;
    const int max_sel = top_k + kpool;
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(idx_dim));

    pool.parallel_for(T, [&](int t0, int t1, int /*tid*/) {
        std::vector<float> scores;
        std::vector<int>   order;
        for (int t = t0; t < t1; ++t) {
            const int p     = pos[t];
            const int n_vis = (p + 1) / kpool;
            if (n_vis <= n_top) {
                sel_len[t] = -1;
                continue;
            }
            scores.resize(static_cast<size_t>(n_vis));
            for (int b = 0; b < n_vis; ++b) {
                const float * kp = k_pool_cache + static_cast<size_t>(b) * idx_dim;
                float total = 0.0f;
                for (int h = 0; h < n_idx_h; ++h) {
                    const float * qp = q_idx + (static_cast<size_t>(t) * n_idx_h + h) * idx_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_dim; ++d) dot += qp[d] * kp[d];
                    if (dot > 0.0f) total += dot * inv_s;
                }
                scores[static_cast<size_t>(b)] = total;
            }

            order.resize(static_cast<size_t>(n_vis));
            for (int b = 0; b < n_vis; ++b) order[static_cast<size_t>(b)] = b;
            std::partial_sort(order.begin(), order.begin() + n_top, order.end(), [&](int a, int b) {
                if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)]) {
                    return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
                }
                return a < b;
            });

            int32_t * dst = sel_pos + static_cast<size_t>(t) * max_sel;
            int out_len = 0;
            for (int i = 0; i < n_top; ++i) {
                const int p0 = order[static_cast<size_t>(i)] * kpool;
                for (int m = 0; m < kpool; ++m) dst[out_len++] = p0 + m;
            }
            for (int tp = n_vis * kpool; tp <= p; ++tp) {
                dst[out_len++] = tp;
            }
            sel_len[t] = out_len;
        }
    });
}

void q4_qgate_split_norm_rope_d256_cpu(
    const float * q_full, const float * q_norm_w, const int32_t * pos,
    float * q_out, float * gate_out,
    int T, int n_head, int rope_dim, float rms_eps, float freq_base) {

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            const float * src_q = q_full + (static_cast<size_t>(t) * n_head + h) * 512;
            const float * src_g = src_q + 256;
            float * dst_q = q_out    + (static_cast<size_t>(t) * n_head + h) * 256;
            float * dst_g = gate_out + (static_cast<size_t>(t) * n_head + h) * 256;

            float ss = 0.0f;
            for (int d = 0; d < 256; ++d) {
                ss += src_q[d] * src_q[d];
                dst_g[d] = src_g[d];
            }
            const float inv = 1.0f / std::sqrt(ss * (1.0f / 256.0f) + rms_eps);
            for (int d = 0; d < 256; ++d) dst_q[d] = src_q[d] * inv * q_norm_w[d];
            partial_neox_rope_vec(dst_q, rope_dim, static_cast<float>(pos[t]), freq_base);
        }
    }
}

void q4_k_norm_rope_d256_cpu(
    float * k, const float * k_norm_w, const int32_t * pos,
    int T, int n_head_kv, int rope_dim, float rms_eps, float freq_base) {

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head_kv; ++h) {
            float * dst = k + (static_cast<size_t>(t) * n_head_kv + h) * 256;
            float ss = 0.0f;
            for (int d = 0; d < 256; ++d) ss += dst[d] * dst[d];
            const float inv = 1.0f / std::sqrt(ss * (1.0f / 256.0f) + rms_eps);
            for (int d = 0; d < 256; ++d) dst[d] *= inv * k_norm_w[d];
            partial_neox_rope_vec(dst, rope_dim, static_cast<float>(pos[t]), freq_base);
        }
    }
}

} // namespace

CpuTensor Qwen4ExpCpuModel::bind_tensor(const std::string & name, bool required) const {
    const auto loc = sg_.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("Qwen4ExpCpuModel: missing tensor '" + name + "'");
        return CpuTensor{};
    }
    CpuTensor t;
    t.ptr    = loc.data();
    t.dtype  = loc.info->dtype;
    t.nbytes = loc.info->nbytes;
    for (int d = 0; d < 4; ++d) t.ne[d] = loc.info->ne[d];
    return t;
}

void Qwen4ExpCpuModel::load(const std::string & gguf_path,
                            int max_ctx,
                            KvCacheType kv_type,
                            int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    sg_  = ShardedGguf::open(gguf_path);
    const std::string arch = sg_.get_str("general.architecture", "qwen4exp");
    cfg_ = parse_qwen4exp_config(sg_, max_ctx, kv_type, &ple_tbl_);
    pool_.init(n_threads);

    tok_embd_       = bind_tensor("token_embd.weight");
    output_hc_norm_ = bind_tensor("output_hc_norm.weight");
    output_hc_down_ = bind_tensor("output_hc_down.weight");
    output_hc_up_   = bind_tensor("output_hc_up.weight");
    output_         = bind_tensor("output.weight", false);
    if (!output_.valid()) output_ = tok_embd_;

    const int conv_dim = 2 * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner;
    const int hc_dim   = cfg_.hc_mult * cfg_.n_embd;
    const int ple_hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size;

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    gdn_conv_.assign(static_cast<size_t>(cfg_.n_layers), {});
    gdn_state_.assign(static_cast<size_t>(cfg_.n_layers), {});
    ple_conv_.assign(static_cast<size_t>(cfg_.n_layers), {});
    k_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    v_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    idx_k_raw_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    idx_k_pool_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});

    kv_cap_ = std::min(cfg_.max_ctx, 256);
    const size_t kv_row_b   = gqa_d256_kv_row_bytes(cfg_.n_head_kv, cfg_.kv_type);
    const size_t idx_raw_n  = static_cast<size_t>(kv_cap_) * cfg_.idx_head_dim;
    const size_t idx_pool_n = static_cast<size_t>((kv_cap_ + cfg_.idx_kpool - 1) / cfg_.idx_kpool) * cfg_.idx_head_dim;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto & L = layers_[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.is_recr = cfg_.is_recr[static_cast<size_t>(il)];
        L.is_ple  = cfg_.is_ple[static_cast<size_t>(il)];

        L.hc_attn_norm   = bind_tensor(p + "hc_attn_norm.weight");
        L.hc_attn_down   = bind_tensor(p + "hc_attn_down.weight");
        L.hc_attn_up     = bind_tensor(p + "hc_attn_up.weight");
        L.hc_attn_inject = bind_tensor(p + "hc_attn_inject.weight");

        L.hc_ffn_norm    = bind_tensor(p + "hc_ffn_norm.weight");
        L.hc_ffn_down    = bind_tensor(p + "hc_ffn_down.weight");
        L.hc_ffn_up      = bind_tensor(p + "hc_ffn_up.weight");
        L.hc_ffn_inject  = bind_tensor(p + "hc_ffn_inject.weight");

        if (L.is_ple) {
            L.ple_key        = bind_tensor(p + "ple_key.weight");
            L.ple_value      = bind_tensor(p + "ple_value.weight");
            L.ple_norm_key   = bind_tensor(p + "ple_norm_key.weight");
            L.ple_norm_query = bind_tensor(p + "ple_norm_query.weight");
            L.ple_norm_conv  = bind_tensor(p + "ple_norm_conv.weight");
            L.ple_conv1d     = bind_tensor(p + "ple_conv1d.weight");
            ple_conv_[static_cast<size_t>(il)].assign(static_cast<size_t>(ple_hist) * hc_dim, 0.0f);
        }

        if (L.is_recr) {
            L.wqkv       = bind_tensor(p + "attn_qkv.weight");
            L.wqkv_gate  = bind_tensor(p + "attn_gate.weight");
            L.ssm_conv1d = bind_tensor(p + "ssm_conv1d.weight");
            L.ssm_dt     = bind_tensor(p + "ssm_dt.bias");
            L.ssm_a      = bind_tensor(p + "ssm_a");
            L.ssm_alpha  = bind_tensor(p + "ssm_alpha.weight");
            L.ssm_beta   = bind_tensor(p + "ssm_beta.weight");
            L.ssm_norm   = bind_tensor(p + "ssm_norm.weight");
            L.ssm_out    = bind_tensor(p + "ssm_out.weight");

            gdn_conv_[static_cast<size_t>(il)].assign(static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_dim, 0.0f);
            gdn_state_[static_cast<size_t>(il)].assign(static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state, 0.0f);
        } else {
            L.wq          = bind_tensor(p + "attn_q.weight");
            L.wk          = bind_tensor(p + "attn_k.weight");
            L.wv          = bind_tensor(p + "attn_v.weight");
            L.wo          = bind_tensor(p + "attn_output.weight");
            L.attn_q_norm = bind_tensor(p + "attn_q_norm.weight");
            L.attn_k_norm = bind_tensor(p + "attn_k_norm.weight");

            L.idx_q_proj  = bind_tensor(p + "indexer.q_proj.weight");
            L.idx_k_proj  = bind_tensor(p + "indexer.k_proj.weight");
            L.idx_q_norm  = bind_tensor(p + "indexer.q_norm.weight");
            L.idx_k_norm  = bind_tensor(p + "indexer.k_norm.weight");

            k_cache_[static_cast<size_t>(il)].assign(static_cast<size_t>(kv_cap_) * kv_row_b, 0);
            v_cache_[static_cast<size_t>(il)].assign(static_cast<size_t>(kv_cap_) * kv_row_b, 0);
            idx_k_raw_cache_[static_cast<size_t>(il)].assign(idx_raw_n, 0.0f);
            idx_k_pool_cache_[static_cast<size_t>(il)].assign(idx_pool_n, 0.0f);
        }

        L.ffn_gate_inp       = bind_tensor(p + "ffn_gate_inp.weight");
        L.ffn_gate_exps      = bind_tensor(p + "ffn_gate_exps.weight");
        L.ffn_up_exps        = bind_tensor(p + "ffn_up_exps.weight");
        L.ffn_down_exps      = bind_tensor(p + "ffn_down_exps.weight");
        L.ffn_gate_inp_shexp = bind_tensor(p + "ffn_gate_inp_shexp.weight");
        L.ffn_gate_shexp     = bind_tensor(p + "ffn_gate_shexp.weight");
        L.ffn_up_shexp       = bind_tensor(p + "ffn_up_shexp.weight");
        L.ffn_down_shexp     = bind_tensor(p + "ffn_down_shexp.weight");
    }

    token_history_.assign(static_cast<size_t>(cfg_.max_ctx), -1);
    reset_state();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Qwen4Exp-CPU] Loaded %s (%d layers, hc=%d, QSA top_k=%d, PLE=%s, ctx=%d, kv=%s, threads=%d) in %.2f s\n",
                arch.c_str(), cfg_.n_layers, cfg_.hc_mult, cfg_.idx_top_k,
                ple_tbl_.valid() ? dtype_traits(ple_tbl_.dtype).name : "none",
                cfg_.max_ctx, kv_cache_type_name(cfg_.kv_type), pool_.num_threads(), sec);
}

void Qwen4ExpCpuModel::reset_state() {
    for (int il = 0; il < cfg_.n_layers; ++il) {
        std::fill(gdn_conv_[static_cast<size_t>(il)].begin(),  gdn_conv_[static_cast<size_t>(il)].end(),  0.0f);
        std::fill(gdn_state_[static_cast<size_t>(il)].begin(), gdn_state_[static_cast<size_t>(il)].end(), 0.0f);
        std::fill(ple_conv_[static_cast<size_t>(il)].begin(),  ple_conv_[static_cast<size_t>(il)].end(),  0.0f);
    }
    std::fill(token_history_.begin(), token_history_.end(), -1);
}

void Qwen4ExpCpuModel::save_checkpoint(StateCheckpoint & out, int pos) const {
    out.pos       = pos;
    out.gdn_conv  = gdn_conv_;
    out.gdn_ssm   = gdn_state_;
    out.ple_conv  = ple_conv_;
    const size_t n_copy = std::min<size_t>(static_cast<size_t>(std::max(0, pos)), token_history_.size());
    out.prev_tokens.assign(token_history_.begin(), token_history_.begin() + n_copy);
}

void Qwen4ExpCpuModel::restore_checkpoint(const StateCheckpoint & cp) {
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (layers_[static_cast<size_t>(il)].is_recr && !cp.gdn_conv[static_cast<size_t>(il)].empty()) {
            gdn_conv_[static_cast<size_t>(il)]  = cp.gdn_conv[static_cast<size_t>(il)];
            gdn_state_[static_cast<size_t>(il)] = cp.gdn_ssm[static_cast<size_t>(il)];
        }
        if (layers_[static_cast<size_t>(il)].is_ple && !cp.ple_conv[static_cast<size_t>(il)].empty()) {
            ple_conv_[static_cast<size_t>(il)] = cp.ple_conv[static_cast<size_t>(il)];
        }
    }
    std::fill(token_history_.begin(), token_history_.end(), -1);
    const size_t n_copy = std::min(cp.prev_tokens.size(), token_history_.size());
    std::copy_n(cp.prev_tokens.begin(), n_copy, token_history_.begin());
}

void Qwen4ExpCpuModel::ensure_kv_capacity(int max_pos) {
    if (max_pos < kv_cap_) return;
    if (max_pos >= cfg_.max_ctx) {
        throw std::runtime_error("Qwen4ExpCpuModel position exceeds max_ctx");
    }
    int new_cap = std::max(kv_cap_, 256);
    while (new_cap <= max_pos) new_cap = std::min(cfg_.max_ctx, new_cap * 2);
    const size_t kv_row_b   = gqa_d256_kv_row_bytes(cfg_.n_head_kv, cfg_.kv_type);
    const size_t idx_raw_n  = static_cast<size_t>(new_cap) * cfg_.idx_head_dim;
    const size_t idx_pool_n = static_cast<size_t>((new_cap + cfg_.idx_kpool - 1) / cfg_.idx_kpool) * cfg_.idx_head_dim;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[static_cast<size_t>(il)].is_recr) {
            k_cache_[static_cast<size_t>(il)].resize(static_cast<size_t>(new_cap) * kv_row_b, 0);
            v_cache_[static_cast<size_t>(il)].resize(static_cast<size_t>(new_cap) * kv_row_b, 0);
            idx_k_raw_cache_[static_cast<size_t>(il)].resize(idx_raw_n, 0.0f);
            idx_k_pool_cache_[static_cast<size_t>(il)].resize(idx_pool_n, 0.0f);
        }
    }
    kv_cap_ = new_cap;
}

void Qwen4ExpCpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    const size_t Ts       = static_cast<size_t>(T);
    const size_t H        = static_cast<size_t>(cfg_.n_embd);
    const size_t hc       = static_cast<size_t>(cfg_.hc_mult);
    const size_t hc_dim   = hc * H;
    const size_t conv_dim = static_cast<size_t>(2 * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner);
    const size_t d_q      = static_cast<size_t>(cfg_.n_head * cfg_.head_dim);
    const size_t d_kv     = static_cast<size_t>(cfg_.n_head_kv * cfg_.head_dim);
    const size_t max_sel  = static_cast<size_t>(cfg_.idx_top_k + cfg_.idx_kpool);

    res_hc_.resize(Ts * hc_dim);
    hc_xn_.resize(Ts * hc_dim);
    hc_lo_.resize(Ts * static_cast<size_t>(cfg_.hc_low_rank));
    hc_gate_.resize(Ts * hc_dim);
    hc_inject_.resize(Ts * hc);
    cur_.resize(Ts * H);
    sub_out_.resize(Ts * H);

    if (ple_tbl_.valid()) {
        ple_emb_.resize(Ts * static_cast<size_t>(cfg_.ple_n_heads * cfg_.ple_head_dim));
        ple_key_.resize(Ts * hc_dim);
        ple_query_.resize(Ts * hc_dim);
        ple_val_.resize(Ts * H);
        ple_gated_.resize(Ts * hc_dim);
        ple_norm_.resize(Ts * hc_dim);
    }

    qkv_raw_.resize(Ts * conv_dim);
    qkv_conv_.resize(Ts * conv_dim);
    z_buf_.resize(Ts * static_cast<size_t>(cfg_.ssm_d_inner));
    alpha_.resize(Ts * static_cast<size_t>(cfg_.ssm_dt_rank));
    beta_.resize(Ts * static_cast<size_t>(cfg_.ssm_dt_rank));
    gdn_out_.resize(Ts * static_cast<size_t>(cfg_.ssm_d_inner));

    q_full_.resize(Ts * d_q * 2);
    q_.resize(Ts * d_q);
    gate_.resize(Ts * d_q);
    k_.resize(Ts * d_kv);
    v_.resize(Ts * d_kv);
    attn_out_.resize(Ts * d_q);
    idx_q_.resize(Ts * static_cast<size_t>(cfg_.idx_n_head * cfg_.idx_head_dim));
    idx_k_.resize(Ts * static_cast<size_t>(cfg_.idx_head_dim));
    sel_pos_.resize(Ts * max_sel);
    sel_len_.resize(Ts);

    router_.resize(Ts * static_cast<size_t>(cfg_.n_expert));
    shexp_gate_.resize(Ts);
    top_ids_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
    top_w_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));

    max_alloc_T_ = T;
}

void Qwen4ExpCpuModel::run_hc_mix(
    const CpuTensor & w_norm, const CpuTensor & w_down,
    const CpuTensor & w_up, const CpuTensor & w_inject, int T) {

    const int H = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    hc_grouped_rmsnorm_cpu(res_hc_.data(), static_cast<const float *>(w_norm.ptr), hc_xn_.data(), H, hc, T, cfg_.rms_eps);
    linear(pool_, w_down, hc_xn_.data(), nullptr, nullptr, hc_lo_.data(), T);
    scale_silu_inplace_cpu(hc_lo_.data(), inv_hc, static_cast<size_t>(T) * cfg_.hc_low_rank);
    linear(pool_, w_up, hc_lo_.data(), nullptr, nullptr, hc_gate_.data(), T);
    hc_pre_gated_mean_cpu(hc_xn_.data(), hc_gate_.data(), cur_.data(), H, hc, T);
    if (w_inject.valid()) {
        linear(pool_, w_inject, hc_xn_.data(), nullptr, nullptr, hc_inject_.data(), T);
    }
}

void Qwen4ExpCpuModel::run_forward(
    const int32_t * tokens, const int32_t * positions, int T,
    float * out_logits, bool compute_logits) {

    if (T <= 0) return;
    int max_pos = positions[0];
    for (int t = 1; t < T; ++t) max_pos = std::max(max_pos, positions[t]);
    ensure_kv_capacity(max_pos);
    ensure_batch_buffers(T);

    if (ple_tbl_.valid()) {
        qwen4_compute_ple_host(cfg_, ple_tbl_, token_history_, tokens, positions, T, ple_emb_);
    }

    const int H      = cfg_.n_embd;
    const int hc     = cfg_.hc_mult;
    const int hc_dim = hc * H;

    embedding_lookup(tok_embd_, tokens, cur_.data(), H, T);
    for (int t = 0; t < T; ++t) {
        const float * src = cur_.data() + static_cast<size_t>(t) * H;
        for (int s = 0; s < hc; ++s) {
            std::memcpy(res_hc_.data() + (static_cast<size_t>(t) * hc + s) * H,
                        src, static_cast<size_t>(H) * sizeof(float));
        }
    }

    struct CpuOps {
        Qwen4ExpCpuModel * self;
        const int32_t *    positions;

        void ple_engram(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            if (!self->ple_tbl_.valid()) return;
            const int H_      = cfg.n_embd;
            const int hc_     = cfg.hc_mult;
            const int hc_dim_ = hc_ * H_;
            const LinearSpec specs[2] = {
                {&L.ple_key,   self->ple_key_.data()},
                {&L.ple_value, self->ple_val_.data()},
            };
            linear_multi(self->pool_, specs, 2, self->ple_emb_.data(), nullptr, nullptr, T_cur);
            hc_grouped_rmsnorm_cpu(self->ple_key_.data(), static_cast<const float *>(L.ple_norm_key.ptr),
                                   self->ple_key_.data(), H_, hc_, T_cur, cfg.rms_eps);
            hc_grouped_rmsnorm_cpu(self->res_hc_.data(), static_cast<const float *>(L.ple_norm_query.ptr),
                                   self->ple_query_.data(), H_, hc_, T_cur, cfg.rms_eps);
            ple_gate_value_cpu(self->ple_key_.data(), self->ple_query_.data(), self->ple_val_.data(),
                               self->ple_gated_.data(), H_, hc_, T_cur);
            hc_grouped_rmsnorm_cpu(self->ple_gated_.data(), static_cast<const float *>(L.ple_norm_conv.ptr),
                                   self->ple_norm_.data(), H_, hc_, T_cur, cfg.rms_eps);
            ple_dilated_conv1d_silu_add_cpu(self->ple_norm_.data(), static_cast<const float *>(L.ple_conv1d.ptr),
                                            self->ple_conv_[static_cast<size_t>(il)].data(),
                                            self->ple_gated_.data(), self->res_hc_.data(),
                                            hc_dim_, cfg.ple_conv_kernel, cfg.ple_ngram_size, T_cur);
        }

        void hc_attn_mix(int il, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(il)];
            self->run_hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, T_cur);
        }

        void gdn_branch(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            const float gdn_sc = 1.0f / std::sqrt(static_cast<float>(cfg.ssm_d_state));
            const LinearSpec specs[4] = {
                {&L.wqkv,      self->qkv_raw_.data()},
                {&L.wqkv_gate, self->z_buf_.data()},
                {&L.ssm_alpha, self->alpha_.data()},
                {&L.ssm_beta,  self->beta_.data()},
            };
            linear_multi(self->pool_, specs, 4, self->cur_.data(), nullptr, nullptr, T_cur);
            q4_gdn_conv1d_silu_l2_cpu(self->pool_, self->qkv_raw_.data(),
                                      static_cast<const float *>(L.ssm_conv1d.ptr),
                                      self->gdn_conv_[static_cast<size_t>(il)].data(),
                                      self->qkv_conv_.data(),
                                      T_cur, cfg.ssm_n_group, cfg.ssm_dt_rank, cfg.ssm_d_state, cfg.rms_eps);
            q4_gdn_gate_beta_cpu(self->alpha_.data(),
                                 static_cast<const float *>(L.ssm_dt.ptr),
                                 static_cast<const float *>(L.ssm_a.ptr),
                                 self->beta_.data(), T_cur, cfg.ssm_dt_rank);
            q4_gdn_recurrence_cpu(self->pool_, self->qkv_conv_.data(), self->alpha_.data(), self->beta_.data(),
                                  self->gdn_state_[static_cast<size_t>(il)].data(), self->gdn_out_.data(),
                                  T_cur, cfg.ssm_n_group, cfg.ssm_dt_rank, cfg.ssm_d_state, gdn_sc);
            rms_norm_sigmoid_gate_d128(self->pool_, self->gdn_out_.data(),
                                       static_cast<const float *>(L.ssm_norm.ptr),
                                       self->z_buf_.data(), T_cur, cfg.ssm_dt_rank, cfg.rms_eps);
            linear(self->pool_, L.ssm_out, self->gdn_out_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
        }

        void qsa_attn_branch(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            const int max_sel = cfg.idx_top_k + cfg.idx_kpool;
            const float attn_sc = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            const size_t d_q = static_cast<size_t>(cfg.n_head * cfg.head_dim);

            const LinearSpec specs[5] = {
                {&L.idx_k_proj, self->idx_k_.data()},
                {&L.idx_q_proj, self->idx_q_.data()},
                {&L.wq,         self->q_full_.data()},
                {&L.wk,         self->k_.data()},
                {&L.wv,         self->v_.data()},
            };
            linear_multi(self->pool_, specs, 5, self->cur_.data(), nullptr, nullptr, T_cur);

            qsa_k_raw_write_and_pool_cpu(self->idx_k_.data(),
                                         self->idx_k_raw_cache_[static_cast<size_t>(il)].data(),
                                         self->idx_k_pool_cache_[static_cast<size_t>(il)].data(),
                                         static_cast<const float *>(L.idx_k_norm.ptr),
                                         positions, T_cur, cfg.idx_head_dim, cfg.idx_kpool,
                                         cfg.rope_dim, cfg.rms_eps, cfg.rope_freq_base);
            qsa_q_norm_rope_cpu(self->idx_q_.data(), static_cast<const float *>(L.idx_q_norm.ptr),
                                positions, T_cur, cfg.idx_n_head, cfg.idx_head_dim,
                                cfg.rope_dim, cfg.rms_eps, cfg.rope_freq_base);
            qsa_select_topk_cpu(self->pool_, self->idx_q_.data(),
                                self->idx_k_pool_cache_[static_cast<size_t>(il)].data(),
                                positions, self->sel_pos_.data(), self->sel_len_.data(),
                                T_cur, cfg.idx_n_head, cfg.idx_head_dim, cfg.idx_kpool, cfg.idx_top_k);

            q4_qgate_split_norm_rope_d256_cpu(self->q_full_.data(), static_cast<const float *>(L.attn_q_norm.ptr),
                                              positions, self->q_.data(), self->gate_.data(),
                                              T_cur, cfg.n_head, cfg.rope_dim, cfg.rms_eps, cfg.rope_freq_base);
            q4_k_norm_rope_d256_cpu(self->k_.data(), static_cast<const float *>(L.attn_k_norm.ptr),
                                    positions, T_cur, cfg.n_head_kv, cfg.rope_dim, cfg.rms_eps, cfg.rope_freq_base);
            gqa_kv_write_d256(self->k_.data(), self->v_.data(), positions,
                              self->k_cache_[static_cast<size_t>(il)].data(),
                              self->v_cache_[static_cast<size_t>(il)].data(),
                              cfg.kv_type, T_cur, cfg.n_head_kv);
            gqa_attn_d256(self->pool_, self->q_.data(),
                          self->k_cache_[static_cast<size_t>(il)].data(),
                          self->v_cache_[static_cast<size_t>(il)].data(),
                          cfg.kv_type, positions, self->attn_out_.data(),
                          T_cur, cfg.n_head, cfg.n_head_kv, attn_sc,
                          self->sel_pos_.data(), self->sel_len_.data(), max_sel);

            const size_t n_o = static_cast<size_t>(T_cur) * d_q;
            for (size_t i = 0; i < n_o; ++i) {
                self->attn_out_[i] *= 1.0f / (1.0f + std::exp(-self->gate_[i]));
            }
            linear(self->pool_, L.wo, self->attn_out_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
        }

        void hc_attn_combine(int /*il*/, int T_cur) {
            const auto & cfg = self->cfg_;
            hc_combine_cpu(self->res_hc_.data(), self->sub_out_.data(), self->hc_inject_.data(),
                           1.0f / static_cast<float>(cfg.hc_mult), cfg.n_embd, cfg.hc_mult, T_cur);
        }

        void hc_ffn_mix(int il, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(il)];
            self->run_hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, T_cur);
        }

        void moe_gated_shared_ffn(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            const LinearSpec specs[2] = {
                {&L.ffn_gate_inp,       self->router_.data()},
                {&L.ffn_gate_inp_shexp, self->shexp_gate_.data()},
            };
            linear_multi(self->pool_, specs, 2, self->cur_.data(), nullptr, nullptr, T_cur);
            moe_route_softmax(self->router_.data(), self->top_ids_.data(), self->top_w_.data(),
                              T_cur, cfg.n_expert, cfg.n_expert_used, true, cfg.expert_weights_scale);
            moe_ffn_with_shared(self->pool_,
                                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                                L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                                self->cur_.data(), nullptr, nullptr,
                                self->top_ids_.data(), self->top_w_.data(),
                                self->sub_out_.data(), T_cur, cfg.n_expert_used, 0.0f, 0.0f,
                                self->shexp_gate_.data());
        }

        void hc_ffn_combine(int /*il*/, int T_cur) {
            const auto & cfg = self->cfg_;
            hc_combine_cpu(self->res_hc_.data(), self->sub_out_.data(), self->hc_inject_.data(),
                           1.0f / static_cast<float>(cfg.hc_mult), cfg.n_embd, cfg.hc_mult, T_cur);
        }

        void invoke_layer_hook(int il, int T_cur, LayerHook * hook) {
            hook->on_post_layer(il, -1, self->res_hc_.data(), T_cur, self->cfg_.n_embd, self->cfg_.hc_mult, nullptr);
        }
    };

    CpuOps ops{this, positions};
    run_qwen4exp_layers(ops, cfg_, hook_, 0, cfg_.n_layers, T);

    if (compute_logits && out_logits != nullptr) {
        const float inv_hc = 1.0f / static_cast<float>(hc);
        const float * last_hc = res_hc_.data() + static_cast<size_t>(T - 1) * hc_dim;
        hc_grouped_rmsnorm_cpu(last_hc, static_cast<const float *>(output_hc_norm_.ptr), hc_xn_.data(), H, hc, 1, cfg_.rms_eps);
        linear(pool_, output_hc_down_, hc_xn_.data(), nullptr, nullptr, hc_lo_.data(), 1);
        scale_silu_inplace_cpu(hc_lo_.data(), inv_hc, static_cast<size_t>(cfg_.hc_low_rank));
        linear(pool_, output_hc_up_, hc_lo_.data(), nullptr, nullptr, hc_gate_.data(), 1);
        hc_pre_gated_mean_cpu(hc_xn_.data(), hc_gate_.data(), cur_.data(), H, hc, 1);
        linear(pool_, output_, cur_.data(), nullptr, nullptr, out_logits, 1);
    }
}

void Qwen4ExpCpuModel::forward(const std::vector<int32_t> & tokens,
                               const std::vector<int32_t> & positions,
                               std::vector<float> & out_logits,
                               bool compute_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T == 0 || T != static_cast<int>(positions.size())) {
        throw std::runtime_error("Qwen4ExpCpuModel::forward invalid token/pos sizes");
    }
    if (compute_logits) out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(tokens.data(), positions.data(), T, compute_logits ? out_logits.data() : nullptr, compute_logits);
}

int32_t Qwen4ExpCpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    std::vector<float> logits(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, logits.data(), true);
    return argmax_f32(logits.data(), cfg_.n_vocab);
}

void Qwen4ExpCpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
