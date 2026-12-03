#include "cpu/sensenova_loop_cpu.h"
#include "cpu/rknpu_matmul.h"
#include "models/sensenova_loop_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace rookery::cpu {

namespace {

inline float sn_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sn_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline void sn_sinkhorn_2x2(
    float a, float b, float c, float d,
    int iterations, bool fixed_identity,
    float & m00, float & m01, float & m10, float & m11) {

    if (fixed_identity) {
        m00 = 1.0f; m01 = 0.0f; m10 = 0.0f; m11 = 1.0f;
        return;
    }
    for (int it = 0; it < iterations; ++it) {
        const float mr0 = std::max(a, b);
        const float lr0 = mr0 + std::log(std::exp(a - mr0) + std::exp(b - mr0));
        a -= lr0; b -= lr0;

        const float mr1 = std::max(c, d);
        const float lr1 = mr1 + std::log(std::exp(c - mr1) + std::exp(d - mr1));
        c -= lr1; d -= lr1;

        const float mc0 = std::max(a, c);
        const float lc0 = mc0 + std::log(std::exp(a - mc0) + std::exp(c - mc0));
        a -= lc0; c -= lc0;

        const float mc1 = std::max(b, d);
        const float lc1 = mc1 + std::log(std::exp(b - mc1) + std::exp(d - mc1));
        b -= lc1; d -= lc1;
    }
    m00 = std::exp(a); m01 = std::exp(b); m10 = std::exp(c); m11 = std::exp(d);
}

inline void sn_mhc2_pre_rmsnorm(
    const float * res, const CpuTensor & hc_w, const float * hc_b, const float * norm_w,
    float * ctrl_out, float * x_norm_out,
    int H, int T, int sinkhorn_iters, bool fixed_identity, float pre_scale, float rms_eps,
    ThreadPool & pool) {

    const int H2 = 2 * H;
    std::vector<float> flat_norm(static_cast<size_t>(T) * H2);
    for (int t = 0; t < T; ++t) {
        const float * src = res + static_cast<size_t>(t) * H2;
        float *       dst = flat_norm.data() + static_cast<size_t>(t) * H2;
        double ss = 0.0;
        for (int i = 0; i < H2; ++i) ss += static_cast<double>(src[i]) * src[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H2)) + 1e-6f);
        for (int i = 0; i < H2; ++i) dst[i] = src[i] * inv;
    }

    std::vector<float> logits(static_cast<size_t>(T) * 8);
    linear(pool, hc_w, flat_norm.data(), nullptr, nullptr, logits.data(), T);

    for (int t = 0; t < T; ++t) {
        float lg[8];
        for (int j = 0; j < 8; ++j) lg[j] = logits[static_cast<size_t>(t) * 8 + j] + hc_b[j];

        const float pre0  = sn_sigmoid(lg[0]) * pre_scale;
        const float pre1  = sn_sigmoid(lg[1]) * pre_scale;
        const float post0 = 2.0f * sn_sigmoid(lg[2]);
        const float post1 = 2.0f * sn_sigmoid(lg[3]);
        float m00, m01, m10, m11;
        sn_sinkhorn_2x2(lg[4], lg[5], lg[6], lg[7], sinkhorn_iters, fixed_identity, m00, m01, m10, m11);

        float * ct = ctrl_out + static_cast<size_t>(t) * 6;
        ct[0] = post0; ct[1] = post1;
        ct[2] = m00;   ct[3] = m01;
        ct[4] = m10;   ct[5] = m11;

        const float * r0 = res + static_cast<size_t>(t) * H2;
        const float * r1 = r0 + H;
        float *       yn = x_norm_out + static_cast<size_t>(t) * H;
        double ss = 0.0;
        for (int d = 0; d < H; ++d) {
            const float v = pre0 * r0[d] + pre1 * r1[d];
            yn[d] = v;
            ss += static_cast<double>(v) * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + rms_eps);
        for (int d = 0; d < H; ++d) yn[d] *= inv * norm_w[d];
    }
}

inline void sn_mhc2_merge(
    float * res, const float * branch, const float * ctrl, int H, int T) {
    for (int t = 0; t < T; ++t) {
        const float * ct = ctrl + static_cast<size_t>(t) * 6;
        const float p0 = ct[0], p1 = ct[1];
        const float m00 = ct[2], m01 = ct[3], m10 = ct[4], m11 = ct[5];
        float * r0 = res + static_cast<size_t>(t) * 2 * H;
        float * r1 = r0 + H;
        const float * br = branch + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            const float a = r0[d], b = r1[d], c = br[d];
            r0[d] = m00 * a + m01 * b + p0 * c;
            r1[d] = m10 * a + m11 * b + p1 * c;
        }
    }
}

inline void sn_mhc2_merge_leave(
    const float * res, const float * branch, const float * ctrl, float * cur_out, int H, int T) {
    for (int t = 0; t < T; ++t) {
        const float * ct = ctrl + static_cast<size_t>(t) * 6;
        const float c0 = 0.5f * (ct[2] + ct[4]);
        const float c1 = 0.5f * (ct[3] + ct[5]);
        const float cb = 0.5f * (ct[0] + ct[1]);
        const float * r0 = res + static_cast<size_t>(t) * 2 * H;
        const float * r1 = r0 + H;
        const float * br = branch + static_cast<size_t>(t) * H;
        float *       yo = cur_out + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            yo[d] = c0 * r0[d] + c1 * r1[d] + cb * br[d];
        }
    }
}

inline void sn_gdn_conv_silu_l2_recurrence(
    ThreadPool & pool,
    const float * qkvz, int x_stride,
    const float * conv_w, float * conv_state, float * qkv_conv,
    const float * g, const float * beta,
    float * ssm_state, float * out,
    int T, int n_k_heads, int n_v_heads, float eps, float scale) {

    const int C = (2 * n_k_heads + n_v_heads) * 128;

    // 1. Causal depthwise conv1d (kernel=4) + SiLU
    pool.parallel_for_blocked(C, 64, [&](int c0, int c1, int) {
        for (int c = c0; c < c1; ++c) {
            float s0 = conv_state[0 * C + c];
            float s1 = conv_state[1 * C + c];
            float s2 = conv_state[2 * C + c];
            const float w0 = conv_w[c * 4 + 0];
            const float w1 = conv_w[c * 4 + 1];
            const float w2 = conv_w[c * 4 + 2];
            const float w3 = conv_w[c * 4 + 3];
            for (int t = 0; t < T; ++t) {
                const float xt = qkvz[static_cast<size_t>(t) * x_stride + c];
                const float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
                qkv_conv[static_cast<size_t>(t) * C + c] = sn_silu(acc);
                s0 = s1; s1 = s2; s2 = xt;
            }
            conv_state[0 * C + c] = s0;
            conv_state[1 * C + c] = s1;
            conv_state[2 * C + c] = s2;
        }
    });

    // 2. Per-head L2-norm on Q and K heads
    const int n_qk = 2 * n_k_heads;
    for (int t = 0; t < T; ++t) {
        float * row = qkv_conv + static_cast<size_t>(t) * C;
        for (int h = 0; h < n_qk; ++h) {
            float * hp = row + h * 128;
            float ss = 0.0f;
            for (int d = 0; d < 128; ++d) ss += hp[d] * hp[d];
            const float inv = 1.0f / std::sqrt(std::max(ss, eps * eps));
            for (int d = 0; d < 128; ++d) hp[d] *= inv;
        }
    }

    // 3. GDN Delta-Rule recurrence (parallel across n_v_heads)
    pool.parallel_for(n_v_heads, [&](int h0, int h1, int) {
        for (int h = h0; h < h1; ++h) {
            const int kh = h % n_k_heads;
            const int q_base = kh * 128;
            const int k_base = (n_k_heads + kh) * 128;
            const int v_base = (2 * n_k_heads + h) * 128;
            float * S = ssm_state + static_cast<size_t>(h) * 128 * 128; // [col, row]

            for (int t = 0; t < T; ++t) {
                const float * row = qkv_conv + static_cast<size_t>(t) * C;
                const float * qt  = row + q_base;
                const float * kt  = row + k_base;
                const float * vt  = row + v_base;
                const float dval  = std::exp(g[static_cast<size_t>(t) * n_v_heads + h]);
                const float bval  = beta[static_cast<size_t>(t) * n_v_heads + h];
                float * ot = out + (static_cast<size_t>(t) * n_v_heads + h) * 128;

                for (int col = 0; col < 128; ++col) {
                    float * sc = S + static_cast<size_t>(col) * 128;
                    float kv = 0.0f;
                    for (int r = 0; r < 128; ++r) {
                        sc[r] *= dval;
                        kv += sc[r] * kt[r];
                    }
                    const float delta = (vt[col] - kv) * bval;
                    float attn = 0.0f;
                    for (int r = 0; r < 128; ++r) {
                        sc[r] += kt[r] * delta;
                        attn += sc[r] * qt[r];
                    }
                    ot[col] = attn * scale;
                }
            }
        }
    });
}

} // namespace

CpuTensor SenseNovaLoopCpuModel::bind_tensor(const std::string & name, bool required) const {
    const auto loc = sg_.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("SenseNovaLoopCpuModel: missing tensor '" + name + "'");
        return CpuTensor{};
    }
    CpuTensor t;
    t.ptr    = loc.data();
    t.dtype  = loc.info->dtype;
    t.nbytes = loc.info->nbytes;
    for (int d = 0; d < 4; ++d) t.ne[d] = loc.info->ne[d];
    return t;
}

void SenseNovaLoopCpuModel::load(const std::string & gguf_path,
                                 int max_ctx,
                                 KvCacheType kv_type,
                                 int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    sg_  = ShardedGguf::open(gguf_path);
    cfg_ = parse_sensenova_loop_config(sg_, max_ctx, kv_type);
    pool_.init(n_threads);

    inv_freq_ = compute_sensenova_yarn_inv_freq(
        cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rope_yarn_factor, cfg_.rope_orig_ctx, cfg_.yarn_mscale);

    tok_embd_    = bind_tensor("token_embd.weight");
    output_norm_ = bind_tensor("output_norm.weight");
    output_      = bind_tensor("output.weight", false);
    if (!output_.valid()) output_ = tok_embd_;

    layers_.resize(static_cast<size_t>(cfg_.n_phys));
    for (int il = 0; il < cfg_.n_phys; ++il) {
        auto & L = layers_[static_cast<size_t>(il)];
        const std::string p = sensenova_gguf_blk_prefix(sg_, cfg_, il);
        L.is_recr = cfg_.phys_is_recr[static_cast<size_t>(il)];
        L.has_mhc = (il >= cfg_.mhc_start && il < cfg_.mhc_end);

        L.attn_norm      = bind_tensor(p + "attn_norm.weight");
        L.post_attn_norm = bind_tensor(p + "post_attention_norm.weight");

        if (L.has_mhc) {
            L.hc_attn_w = bind_tensor(p + "hc_attn_fn.weight");
            L.hc_attn_b = bind_tensor(p + "hc_attn_fn.bias");
            L.hc_ffn_w  = bind_tensor(p + "hc_ffn_fn.weight");
            L.hc_ffn_b  = bind_tensor(p + "hc_ffn_fn.bias");
        }

        if (L.is_recr) {
            L.wqkv_gate      = bind_tensor(p + "attn_qkv_gate.weight",  false);
            L.ssm_beta_alpha = bind_tensor(p + "ssm_beta_alpha.weight", false);
            if (!L.wqkv_gate.valid()) {
                L.wqkv  = bind_tensor(p + "attn_qkv.weight");
                L.wgate = bind_tensor(p + "attn_gate.weight");
            }
            if (!L.ssm_beta_alpha.valid()) {
                L.ssm_alpha = bind_tensor(p + "ssm_alpha.weight");
                L.ssm_beta  = bind_tensor(p + "ssm_beta.weight");
            }
            L.ssm_conv1d = bind_tensor(p + "ssm_conv1d.weight");
            L.ssm_dt     = bind_tensor(p + "ssm_dt.bias");
            L.ssm_a      = bind_tensor(p + "ssm_a");
            L.ssm_norm   = bind_tensor(p + "ssm_norm.weight");
            L.ssm_out    = bind_tensor(p + "ssm_out.weight");
        } else {
            L.wq          = bind_tensor(p + "attn_q.weight");
            L.wk          = bind_tensor(p + "attn_k.weight");
            L.wv          = bind_tensor(p + "attn_v.weight");
            L.wo          = bind_tensor(p + "attn_output.weight");
            L.attn_q_norm = bind_tensor(p + "attn_q_norm.weight");
            L.attn_k_norm = bind_tensor(p + "attn_k_norm.weight");
        }

        L.ffn_gate = bind_tensor(p + "ffn_gate.weight");
        L.ffn_up   = bind_tensor(p + "ffn_up.weight");
        L.ffn_down = bind_tensor(p + "ffn_down.weight");
    }

    const int conv_dim  = 2 * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner;
    const size_t conv_n = static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_dim;
    const size_t ssm_n  = static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state;
    const size_t kv_row = gqa_d256_kv_row_bytes(cfg_.n_head_kv, cfg_.kv_type);
    kv_cap_ = std::min(cfg_.max_ctx, 2048);

    gdn_conv_.resize(static_cast<size_t>(cfg_.n_visits));
    gdn_state_.resize(static_cast<size_t>(cfg_.n_visits));
    k_cache_.resize(static_cast<size_t>(cfg_.n_visits));
    v_cache_.resize(static_cast<size_t>(cfg_.n_visits));
    for (int v = 0; v < cfg_.n_visits; ++v) {
        const int phys = cfg_.plan[static_cast<size_t>(v)];
        if (cfg_.phys_is_recr[static_cast<size_t>(phys)]) {
            gdn_conv_[static_cast<size_t>(v)].assign(conv_n, 0.0f);
            gdn_state_[static_cast<size_t>(v)].assign(ssm_n, 0.0f);
        } else {
            k_cache_[static_cast<size_t>(v)].assign(static_cast<size_t>(kv_cap_) * kv_row, 0);
            v_cache_[static_cast<size_t>(v)].assign(static_cast<size_t>(kv_cap_) * kv_row, 0);
        }
    }

    logits_buf_.resize(static_cast<size_t>(cfg_.n_vocab));
    ensure_batch_buffers(1);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[SenseNovaLoop-CPU] Loaded %s (%d phys -> %d visits, loop=[%d..%d)x%d, mhc=[%d..%d), H=%d, heads=%d/%d, ctx=%d, kv=%s, threads=%d) in %.2f s\n",
                sg_.get_str("general.name", "SenseNova-Loop").c_str(),
                cfg_.n_phys, cfg_.n_visits, cfg_.loop_start, cfg_.loop_end, cfg_.loop_count,
                cfg_.mhc_start, cfg_.mhc_end, cfg_.n_embd, cfg_.n_head, cfg_.n_head_kv,
                cfg_.max_ctx, kv_cache_type_name(cfg_.kv_type), pool_.num_threads(), load_s);
    std::fflush(stdout);
}

void SenseNovaLoopCpuModel::reset_state() {
    for (auto & v : gdn_conv_)  std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : gdn_state_) std::fill(v.begin(), v.end(), 0.0f);
}

void SenseNovaLoopCpuModel::save_gdn_checkpoint(GdnCheckpoint & out, int pos) const {
    out.pos  = pos;
    out.conv = gdn_conv_;
    out.ssm  = gdn_state_;
}

void SenseNovaLoopCpuModel::restore_gdn_checkpoint(const GdnCheckpoint & cp) {
    gdn_conv_  = cp.conv;
    gdn_state_ = cp.ssm;
}

void SenseNovaLoopCpuModel::ensure_kv_capacity(int needed_pos) {
    if (needed_pos < kv_cap_) return;
    if (needed_pos >= cfg_.max_ctx) {
        throw std::runtime_error("SenseNovaLoopCpuModel: position exceeds max_ctx");
    }
    int new_cap = kv_cap_;
    while (new_cap <= needed_pos) new_cap = std::min(cfg_.max_ctx, new_cap * 2);
    const size_t kv_row = gqa_d256_kv_row_bytes(cfg_.n_head_kv, cfg_.kv_type);
    for (int v = 0; v < cfg_.n_visits; ++v) {
        if (!k_cache_[static_cast<size_t>(v)].empty()) {
            k_cache_[static_cast<size_t>(v)].resize(static_cast<size_t>(new_cap) * kv_row, 0);
            v_cache_[static_cast<size_t>(v)].resize(static_cast<size_t>(new_cap) * kv_row, 0);
        }
    }
    kv_cap_ = new_cap;
}

void SenseNovaLoopCpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    const size_t Ts       = static_cast<size_t>(T);
    const size_t H        = static_cast<size_t>(cfg_.n_embd);
    const size_t conv_dim = static_cast<size_t>(2 * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner);
    const size_t qkvz_dim = conv_dim + static_cast<size_t>(cfg_.ssm_d_inner);
    const size_t d_q      = static_cast<size_t>(cfg_.n_head * cfg_.head_dim);
    const size_t d_kv     = static_cast<size_t>(cfg_.n_head_kv * cfg_.head_dim);

    cur_.resize(Ts * H);
    res_.resize(Ts * 2 * H);
    mhc_ctrl_.resize(Ts * 6);
    x_norm_.resize(Ts * H);
    sub_out_.resize(Ts * H);

    qkvz_.resize(Ts * qkvz_dim);
    qkv_conv_.resize(Ts * conv_dim);
    ba_.resize(Ts * static_cast<size_t>(2 * cfg_.ssm_dt_rank));
    alpha_.resize(Ts * static_cast<size_t>(cfg_.ssm_dt_rank));
    beta_.resize(Ts * static_cast<size_t>(cfg_.ssm_dt_rank));
    gdn_out_.resize(Ts * static_cast<size_t>(cfg_.ssm_d_inner));

    q_full_.resize(Ts * 2 * d_q);
    q_buf_.resize(Ts * d_q);
    gate_buf_.resize(Ts * d_q);
    k_buf_.resize(Ts * d_kv);
    v_buf_.resize(Ts * d_kv);
    attn_out_.resize(Ts * d_q);

    ff_gate_.resize(Ts * static_cast<size_t>(cfg_.n_ff));
    ff_up_.resize(Ts * static_cast<size_t>(cfg_.n_ff));
    max_alloc_T_ = T;
}

void SenseNovaLoopCpuModel::run_forward(
    const int32_t * tokens, const int32_t * positions, int T,
    float * out_logits, bool compute_logits) {

    if (T <= 0) return;
    int max_pos = positions[0];
    for (int t = 1; t < T; ++t) max_pos = std::max(max_pos, positions[t]);
    ensure_kv_capacity(max_pos);
    ensure_batch_buffers(T);

    const int H          = cfg_.n_embd;
    const int conv_dim   = 2 * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner;
    const int qkvz_dim   = conv_dim + cfg_.ssm_d_inner;
    const float attn_sc  = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const float gdn_sc   = 1.0f / std::sqrt(static_cast<float>(cfg_.ssm_d_state));

    embedding_lookup(tok_embd_, tokens, cur_.data(), H, T);

    struct CpuOps {
        SenseNovaLoopCpuModel * self;
        const int32_t * positions;
        int H, conv_dim, qkvz_dim;
        float attn_sc, gdn_sc;

        void pre_attn_norm(int /*v*/, int phys, bool /*is_recr*/, bool has_mhc, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(phys)];
            const auto & cfg = self->cfg_;
            if (has_mhc) {
                if (phys == cfg.mhc_start) {
                    for (int t = 0; t < T_cur; ++t) {
                        const float * src = self->cur_.data() + static_cast<size_t>(t) * H;
                        float * r0 = self->res_.data() + static_cast<size_t>(t) * 2 * H;
                        std::memcpy(r0,     src, static_cast<size_t>(H) * sizeof(float));
                        std::memcpy(r0 + H, src, static_cast<size_t>(H) * sizeof(float));
                    }
                }
                sn_mhc2_pre_rmsnorm(
                    self->res_.data(), L.hc_attn_w,
                    static_cast<const float *>(L.hc_attn_b.ptr),
                    static_cast<const float *>(L.attn_norm.ptr),
                    self->mhc_ctrl_.data(), self->x_norm_.data(),
                    H, T_cur, cfg.mhc_iterations, cfg.mhc_fixed_identity,
                    cfg.mhc_pre_scale, cfg.rms_eps, self->pool_);
            } else {
                rmsnorm(self->cur_.data(), static_cast<const float *>(L.attn_norm.ptr),
                        self->x_norm_.data(), H, T_cur, cfg.rms_eps);
            }
        }

        void gdn_block(int v, int phys, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(phys)];
            const auto & cfg = self->cfg_;
            const int n_v    = cfg.ssm_dt_rank;

            if (L.wqkv_gate.valid() && L.ssm_beta_alpha.valid()) {
                const LinearSpec specs[2] = {
                    {&L.wqkv_gate,      self->qkvz_.data()},
                    {&L.ssm_beta_alpha, self->ba_.data()},
                };
                linear_multi(self->pool_, specs, 2, self->x_norm_.data(), nullptr, nullptr, T_cur);
                const float * dt_b = static_cast<const float *>(L.ssm_dt.ptr);
                const float * sa   = static_cast<const float *>(L.ssm_a.ptr);
                for (int t = 0; t < T_cur; ++t) {
                    const float * row = self->ba_.data() + static_cast<size_t>(t) * (2 * n_v);
                    for (int h = 0; h < n_v; ++h) {
                        const float b_raw = row[h];
                        const float a_raw = row[n_v + h] + dt_b[h];
                        const float sp    = (a_raw > 20.0f) ? a_raw : std::log1p(std::exp(a_raw));
                        self->alpha_[static_cast<size_t>(t) * n_v + h] = sp * sa[h];
                        self->beta_[static_cast<size_t>(t) * n_v + h]  = sn_sigmoid(b_raw);
                    }
                }
            } else {
                std::vector<float> tmp_qkv(static_cast<size_t>(T_cur) * conv_dim);
                std::vector<float> tmp_z(static_cast<size_t>(T_cur) * static_cast<size_t>(cfg.ssm_d_inner));
                const LinearSpec specs[4] = {
                    {&L.wqkv,      tmp_qkv.data()},
                    {&L.wgate,     tmp_z.data()},
                    {&L.ssm_alpha, self->alpha_.data()},
                    {&L.ssm_beta,  self->beta_.data()},
                };
                linear_multi(self->pool_, specs, 4, self->x_norm_.data(), nullptr, nullptr, T_cur);
                for (int t = 0; t < T_cur; ++t) {
                    float * dst = self->qkvz_.data() + static_cast<size_t>(t) * qkvz_dim;
                    std::memcpy(dst, tmp_qkv.data() + static_cast<size_t>(t) * conv_dim,
                                static_cast<size_t>(conv_dim) * sizeof(float));
                    std::memcpy(dst + conv_dim, tmp_z.data() + static_cast<size_t>(t) * static_cast<size_t>(cfg.ssm_d_inner),
                                static_cast<size_t>(cfg.ssm_d_inner) * sizeof(float));
                }
                const float * dt_b = static_cast<const float *>(L.ssm_dt.ptr);
                const float * sa   = static_cast<const float *>(L.ssm_a.ptr);
                for (int t = 0; t < T_cur; ++t) {
                    for (int h = 0; h < n_v; ++h) {
                        const size_t off  = static_cast<size_t>(t) * n_v + h;
                        const float a_raw = self->alpha_[off] + dt_b[h];
                        const float sp    = (a_raw > 20.0f) ? a_raw : std::log1p(std::exp(a_raw));
                        self->alpha_[off] = sp * sa[h];
                        self->beta_[off]  = sn_sigmoid(self->beta_[off]);
                    }
                }
            }

            sn_gdn_conv_silu_l2_recurrence(
                self->pool_,
                self->qkvz_.data(), qkvz_dim,
                static_cast<const float *>(L.ssm_conv1d.ptr),
                self->gdn_conv_[static_cast<size_t>(v)].data(),
                self->qkv_conv_.data(),
                self->alpha_.data(), self->beta_.data(),
                self->gdn_state_[static_cast<size_t>(v)].data(),
                self->gdn_out_.data(),
                T_cur, cfg.ssm_n_group, cfg.ssm_dt_rank, cfg.rms_eps, gdn_sc);

            // Strided RMSNorm(o, ssm_norm) * SiLU(z)
            const float * nw = static_cast<const float *>(L.ssm_norm.ptr);
            for (int t = 0; t < T_cur; ++t) {
                const float * z_row = self->qkvz_.data() + static_cast<size_t>(t) * qkvz_dim + conv_dim;
                for (int h = 0; h < n_v; ++h) {
                    float * oh = self->gdn_out_.data() + (static_cast<size_t>(t) * n_v + h) * 128;
                    const float * zh = z_row + h * 128;
                    double ss = 0.0;
                    for (int d = 0; d < 128; ++d) ss += static_cast<double>(oh[d]) * oh[d];
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + cfg.rms_eps);
                    for (int d = 0; d < 128; ++d) oh[d] = oh[d] * inv * nw[d] * sn_silu(zh[d]);
                }
            }

            linear(self->pool_, L.ssm_out, self->gdn_out_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
        }

        void gqa_block(int v, int phys, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(phys)];
            const auto & cfg = self->cfg_;
            const int hd     = cfg.head_dim; // 256
            const int half_r = cfg.rope_dim / 2;
            const float ms   = cfg.yarn_mscale;

            const LinearSpec specs[3] = {
                {&L.wq, self->q_full_.data()},
                {&L.wk, self->k_buf_.data()},
                {&L.wv, self->v_buf_.data()},
            };
            linear_multi(self->pool_, specs, 3, self->x_norm_.data(), nullptr, nullptr, T_cur);

            const float * qnw = static_cast<const float *>(L.attn_q_norm.ptr);
            const float * knw = static_cast<const float *>(L.attn_k_norm.ptr);
            for (int t = 0; t < T_cur; ++t) {
                const float p = static_cast<float>(positions[t]);
                for (int h = 0; h < cfg.n_head; ++h) {
                    const float * src_q = self->q_full_.data() + (static_cast<size_t>(t) * cfg.n_head + h) * (2 * hd);
                    const float * src_g = src_q + hd;
                    float * dst_q = self->q_buf_.data()    + (static_cast<size_t>(t) * cfg.n_head + h) * hd;
                    float * dst_g = self->gate_buf_.data() + (static_cast<size_t>(t) * cfg.n_head + h) * hd;
                    std::memcpy(dst_g, src_g, static_cast<size_t>(hd) * sizeof(float));
                    double ss = 0.0;
                    for (int d = 0; d < hd; ++d) ss += static_cast<double>(src_q[d]) * src_q[d];
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + cfg.rms_eps);
                    for (int d = 0; d < hd; ++d) dst_q[d] = src_q[d] * inv * qnw[d];
                    for (int d = 0; d < half_r; ++d) {
                        const float ang = p * self->inv_freq_[static_cast<size_t>(d)];
                        const float c = std::cos(ang) * ms;
                        const float s = std::sin(ang) * ms;
                        const float x0 = dst_q[d], x1 = dst_q[d + half_r];
                        dst_q[d]          = x0 * c - x1 * s;
                        dst_q[d + half_r] = x0 * s + x1 * c;
                    }
                }
                for (int kh = 0; kh < cfg.n_head_kv; ++kh) {
                    float * kp = self->k_buf_.data() + (static_cast<size_t>(t) * cfg.n_head_kv + kh) * hd;
                    double ss = 0.0;
                    for (int d = 0; d < hd; ++d) ss += static_cast<double>(kp[d]) * kp[d];
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + cfg.rms_eps);
                    for (int d = 0; d < hd; ++d) kp[d] *= inv * knw[d];
                    for (int d = 0; d < half_r; ++d) {
                        const float ang = p * self->inv_freq_[static_cast<size_t>(d)];
                        const float c = std::cos(ang) * ms;
                        const float s = std::sin(ang) * ms;
                        const float x0 = kp[d], x1 = kp[d + half_r];
                        kp[d]          = x0 * c - x1 * s;
                        kp[d + half_r] = x0 * s + x1 * c;
                    }
                }
            }

            gqa_kv_write_d256(
                self->k_buf_.data(), self->v_buf_.data(), positions,
                self->k_cache_[static_cast<size_t>(v)].data(),
                self->v_cache_[static_cast<size_t>(v)].data(),
                cfg.kv_type, T_cur, cfg.n_head_kv);

            gqa_attn_d256(
                self->pool_, self->q_buf_.data(),
                self->k_cache_[static_cast<size_t>(v)].data(),
                self->v_cache_[static_cast<size_t>(v)].data(),
                cfg.kv_type, positions, self->attn_out_.data(),
                T_cur, cfg.n_head, cfg.n_head_kv, attn_sc);

            const size_t n_gate = static_cast<size_t>(T_cur) * cfg.n_head * hd;
            for (size_t i = 0; i < n_gate; ++i) {
                self->attn_out_[i] *= sn_sigmoid(self->gate_buf_[i]);
            }

            linear(self->pool_, L.wo, self->attn_out_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
        }

        void post_attn_pre_ffn(int /*v*/, int phys, bool has_mhc, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(phys)];
            const auto & cfg = self->cfg_;
            if (has_mhc) {
                sn_mhc2_merge(self->res_.data(), self->sub_out_.data(), self->mhc_ctrl_.data(), H, T_cur);
                sn_mhc2_pre_rmsnorm(
                    self->res_.data(), L.hc_ffn_w,
                    static_cast<const float *>(L.hc_ffn_b.ptr),
                    static_cast<const float *>(L.post_attn_norm.ptr),
                    self->mhc_ctrl_.data(), self->x_norm_.data(),
                    H, T_cur, cfg.mhc_iterations, cfg.mhc_fixed_identity,
                    cfg.mhc_pre_scale, cfg.rms_eps, self->pool_);
            } else {
                add_rmsnorm(self->cur_.data(), self->sub_out_.data(),
                            static_cast<const float *>(L.post_attn_norm.ptr),
                            self->x_norm_.data(), H, T_cur, cfg.rms_eps);
            }
        }

        void dense_ffn_block(int /*v*/, int phys, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(phys)];
            if (T_cur == 1 && (self->cfg_.n_ff & 31) == 0 && (L.ffn_down.dtype != DType::Q6_K || (self->cfg_.n_ff & 255) == 0)) {
                dense_ffn_swiglu_t1(self->pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                    self->x_norm_.data(), nullptr, nullptr, self->sub_out_.data());
            } else if (!RknpuEngine::instance().gated_ffn(&self->pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                                          self->x_norm_.data(), self->sub_out_.data(), T_cur, /*is_geglu=*/false)) {
                const LinearSpec specs[2] = {{&L.ffn_gate, self->ff_gate_.data()}, {&L.ffn_up, self->ff_up_.data()}};
                linear_multi(self->pool_, specs, 2, self->x_norm_.data(), nullptr, nullptr, T_cur);
                silu_mul_mt(self->pool_, self->ff_gate_.data(), self->ff_up_.data(), self->ff_gate_.data(),
                            static_cast<size_t>(T_cur) * self->cfg_.n_ff);
                linear(self->pool_, L.ffn_down, self->ff_gate_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
            }
        }

        void post_ffn_merge(int /*v*/, int phys, bool has_mhc, bool /*has_hook*/, int /*visit_end*/, int T_cur) {
            if (has_mhc) {
                if (phys == self->cfg_.mhc_end - 1) {
                    sn_mhc2_merge_leave(self->res_.data(), self->sub_out_.data(), self->mhc_ctrl_.data(),
                                        self->cur_.data(), H, T_cur);
                } else {
                    sn_mhc2_merge(self->res_.data(), self->sub_out_.data(), self->mhc_ctrl_.data(), H, T_cur);
                }
            } else {
                add_inplace(self->cur_.data(), self->sub_out_.data(), static_cast<size_t>(T_cur) * H);
            }
        }

        void invoke_layer_hook(int v, int phys, bool has_mhc, int T_cur, LayerHook * hook) {
            if (has_mhc && phys != self->cfg_.mhc_end - 1) {
                hook->on_post_layer(v, -1, self->res_.data(), T_cur, H, self->cfg_.mhc_streams, nullptr);
            } else {
                hook->on_post_layer(v, -1, self->cur_.data(), T_cur, H, 1, nullptr);
            }
        }
    };

    CpuOps ops{this, positions, H, conv_dim, qkvz_dim, attn_sc, gdn_sc};
    run_sensenova_loop_visits(ops, cfg_, hook_, 0, cfg_.n_visits, T);

    if (compute_logits && out_logits != nullptr) {
        const float * last_h = cur_.data() + static_cast<size_t>(T - 1) * H;
        rmsnorm(last_h, static_cast<const float *>(output_norm_.ptr), x_norm_.data(), H, 1, cfg_.rms_eps);
        linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
    }
}

void SenseNovaLoopCpuModel::forward(const std::vector<int32_t> & tokens,
                                    const std::vector<int32_t> & positions,
                                    std::vector<float> & out_logits,
                                    bool compute_logits) {
    if (tokens.size() != positions.size()) {
        throw std::runtime_error("SenseNovaLoopCpuModel::forward: tokens.size() != positions.size()");
    }
    if (compute_logits) out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(tokens.data(), positions.data(), static_cast<int>(tokens.size()),
                compute_logits ? out_logits.data() : nullptr, compute_logits);
}

int32_t SenseNovaLoopCpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    run_forward(&token, &pos, 1, logits_buf_.data(), true);
    return argmax_f32(logits_buf_.data(), cfg_.n_vocab);
}

void SenseNovaLoopCpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
