#include "cpu/glm5_next_cpu.h"
#include "cpu/rknpu_matmul.h"
#include "models/glm5_next_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace rookery::cpu {

CpuTensor Glm5NextCpuModel::bind_tensor(const std::string & name, bool required) const {
    const auto loc = sg_.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("Glm5NextCpuModel: missing tensor '" + name + "'");
        return CpuTensor{};
    }
    CpuTensor t;
    t.ptr    = loc.data();
    t.dtype  = loc.info->dtype;
    t.nbytes = loc.info->nbytes;
    for (int d = 0; d < 4; ++d) t.ne[d] = loc.info->ne[d];
    return t;
}

void Glm5NextCpuModel::load(const std::string & gguf_path,
                            int max_ctx,
                            KvCacheType kv_type,
                            int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    sg_  = ShardedGguf::open(gguf_path);
    cfg_ = parse_glm5_config(sg_, max_ctx, kv_type);
    pool_.init(n_threads);

    tok_embd_    = bind_tensor("token_embd.weight");
    output_norm_ = bind_tensor("output_norm.weight");
    output_      = bind_tensor("output.weight", false);
    if (!output_.valid()) output_ = tok_embd_;

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_conv_q_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_conv_k_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_conv_v_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_state_.resize(static_cast<size_t>(cfg_.n_layers));
    mla_kv_cache_.resize(static_cast<size_t>(cfg_.n_layers));

    const int d_inner     = cfg_.n_head * cfg_.kda_head_dim;
    const size_t conv_n   = static_cast<size_t>(3) * d_inner;
    const size_t ssm_n    = static_cast<size_t>(cfg_.n_head) * cfg_.kda_head_dim * cfg_.kda_head_dim;
    const size_t kv_bpp   = mla_d512_kv_bytes_per_pos(cfg_.kv_type);
    kv_cap_ = std::min(cfg_.max_ctx, 2048);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto & L = layers_[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.is_kda = (il < static_cast<int>(cfg_.head_count_kv.size()) && cfg_.head_count_kv[static_cast<size_t>(il)] == 0);

        L.attn_norm     = bind_tensor(p + "attn_norm.weight");
        L.ffn_norm      = bind_tensor(p + "ffn_norm.weight");
        L.hc_attn_fn    = bind_tensor(p + "hc_attn_fn.weight");
        L.hc_attn_base  = bind_tensor(p + "hc_attn_base.weight");
        L.hc_attn_scale = bind_tensor(p + "hc_attn_scale.weight");
        L.hc_ffn_fn     = bind_tensor(p + "hc_ffn_fn.weight");
        L.hc_ffn_base   = bind_tensor(p + "hc_ffn_base.weight");
        L.hc_ffn_scale  = bind_tensor(p + "hc_ffn_scale.weight");

        if (L.is_kda) {
            L.wq          = bind_tensor(p + "attn_q.weight");
            L.wk          = bind_tensor(p + "attn_k.weight");
            L.wv          = bind_tensor(p + "attn_v.weight");
            L.wo          = bind_tensor(p + "attn_output.weight");
            L.ssm_conv_q  = bind_tensor(p + "ssm_conv1d_q.weight");
            L.ssm_conv_k  = bind_tensor(p + "ssm_conv1d_k.weight");
            L.ssm_conv_v  = bind_tensor(p + "ssm_conv1d_v.weight");
            L.ssm_f_a     = bind_tensor(p + "ssm_f_a.weight");
            L.ssm_f_b     = bind_tensor(p + "ssm_f_b.weight");
            L.ssm_dt_bias = bind_tensor(p + "ssm_dt.bias");
            L.ssm_a       = bind_tensor(p + "ssm_a");
            L.ssm_beta    = bind_tensor(p + "ssm_beta.weight");
            L.ssm_g_a     = bind_tensor(p + "ssm_g_a.weight");
            L.ssm_g_b     = bind_tensor(p + "ssm_g_b.weight");
            L.ssm_norm    = bind_tensor(p + "ssm_norm.weight");

            kda_conv_q_[static_cast<size_t>(il)].assign(conv_n, 0.0f);
            kda_conv_k_[static_cast<size_t>(il)].assign(conv_n, 0.0f);
            kda_conv_v_[static_cast<size_t>(il)].assign(conv_n, 0.0f);
            kda_state_[static_cast<size_t>(il)].assign(ssm_n, 0.0f);
        } else {
            L.wq_a           = bind_tensor(p + "attn_q_a.weight");
            L.attn_q_a_norm  = bind_tensor(p + "attn_q_a_norm.weight");
            L.wq_b           = bind_tensor(p + "attn_q_b.weight");
            L.wkv_a_mqa      = bind_tensor(p + "attn_kv_a_mqa.weight");
            L.attn_kv_a_norm = bind_tensor(p + "attn_kv_a_norm.weight");
            L.wk_b           = bind_tensor(p + "attn_k_b.weight");
            L.wv_b           = bind_tensor(p + "attn_v_b.weight");
            L.wo             = bind_tensor(p + "attn_output.weight");

            mla_kv_cache_[static_cast<size_t>(il)].assign(static_cast<size_t>(kv_cap_) * kv_bpp, 0);
        }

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

    logits_buf_.resize(static_cast<size_t>(cfg_.n_vocab));
    ensure_batch_buffers(1);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[GLM5-Next-CPU] Loaded %s (%d layers: %d dense + %d MoE[%d/%d], H=%d, hc=%d, ctx=%d, kv=%s, threads=%d) in %.2f s\n",
                sg_.get_str("general.name", "GLM-5-Next").c_str(),
                cfg_.n_layers, cfg_.n_dense_lead, cfg_.n_layers - cfg_.n_dense_lead,
                cfg_.n_expert_used, cfg_.n_expert, cfg_.n_embd, cfg_.hc_mult,
                cfg_.max_ctx, kv_cache_type_name(cfg_.kv_type), pool_.num_threads(), load_s);
    std::fflush(stdout);
}

void Glm5NextCpuModel::reset_state() {
    for (auto & v : kda_conv_q_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : kda_conv_k_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : kda_conv_v_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : kda_state_)  std::fill(v.begin(), v.end(), 0.0f);
}

void Glm5NextCpuModel::save_kda_checkpoint(KdaCheckpoint & out, int pos) const {
    out.pos    = pos;
    out.conv_q = kda_conv_q_;
    out.conv_k = kda_conv_k_;
    out.conv_v = kda_conv_v_;
    out.ssm    = kda_state_;
}

void Glm5NextCpuModel::restore_kda_checkpoint(const KdaCheckpoint & cp) {
    kda_conv_q_ = cp.conv_q;
    kda_conv_k_ = cp.conv_k;
    kda_conv_v_ = cp.conv_v;
    kda_state_  = cp.ssm;
}

void Glm5NextCpuModel::ensure_kv_capacity(int needed_pos) {
    if (needed_pos < kv_cap_) return;
    if (needed_pos >= cfg_.max_ctx) {
        throw std::runtime_error("Glm5NextCpuModel: position exceeds max_ctx");
    }
    int new_cap = kv_cap_;
    while (new_cap <= needed_pos) new_cap = std::min(cfg_.max_ctx, new_cap * 2);
    const size_t kv_bpp = mla_d512_kv_bytes_per_pos(cfg_.kv_type);
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!mla_kv_cache_[static_cast<size_t>(il)].empty()) {
            mla_kv_cache_[static_cast<size_t>(il)].resize(static_cast<size_t>(new_cap) * kv_bpp, 0);
        }
    }
    kv_cap_ = new_cap;
}

void Glm5NextCpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    const size_t Ts      = static_cast<size_t>(T);
    const size_t H       = static_cast<size_t>(cfg_.n_embd);
    const size_t hc_dim  = static_cast<size_t>(cfg_.hc_mult) * H;
    const size_t d_inner = static_cast<size_t>(cfg_.n_head) * static_cast<size_t>(cfg_.kda_head_dim);

    size_t max_fa = 128, max_ga = static_cast<size_t>(cfg_.kv_lora_rank);
    for (const auto & L : layers_) {
        if (L.is_kda) {
            if (L.ssm_f_a.valid()) max_fa = std::max(max_fa, static_cast<size_t>(L.ssm_f_a.ne[1]));
            if (L.ssm_g_a.valid()) max_ga = std::max(max_ga, static_cast<size_t>(L.ssm_g_a.ne[1]));
        }
    }

    inpL_.resize(Ts * hc_dim);
    inpL_alt_.resize(Ts * hc_dim);
    mixes_.resize(Ts * 24);
    post_.resize(Ts * static_cast<size_t>(cfg_.hc_mult));
    comb_.resize(Ts * static_cast<size_t>(cfg_.hc_mult * cfg_.hc_mult));
    x_norm_.resize(Ts * H);
    sub_out_.resize(Ts * H);

    kda_q_.resize(Ts * d_inner);
    kda_k_.resize(Ts * d_inner);
    kda_v_.resize(Ts * d_inner);
    kda_qc_.resize(Ts * d_inner);
    kda_kc_.resize(Ts * d_inner);
    kda_vc_.resize(Ts * d_inner);
    kda_fa_.resize(Ts * max_fa);
    kda_g_.resize(Ts * d_inner);
    kda_beta_.resize(Ts * static_cast<size_t>(cfg_.n_head));
    kda_out_.resize(Ts * d_inner);
    kda_ga_.resize(Ts * max_ga);
    kda_gate_.resize(Ts * d_inner);

    mla_qr_.resize(Ts * static_cast<size_t>(cfg_.q_lora_rank));
    mla_q_.resize(Ts * static_cast<size_t>(cfg_.n_head * cfg_.qk_head_dim_mla));
    mla_qabs_.resize(Ts * static_cast<size_t>(cfg_.n_head * cfg_.kv_lora_rank));
    mla_kv_.resize(Ts * static_cast<size_t>(cfg_.kv_lora_rank));
    mla_olat_.resize(Ts * static_cast<size_t>(cfg_.n_head * cfg_.kv_lora_rank));
    mla_o_.resize(Ts * static_cast<size_t>(cfg_.n_head * cfg_.v_head_dim_mla));

    ffn_g_.resize(Ts * static_cast<size_t>(cfg_.n_ff_dense));
    ffn_u_.resize(Ts * static_cast<size_t>(cfg_.n_ff_dense));
    if (cfg_.n_expert > 0) {
        router_.resize(Ts * static_cast<size_t>(cfg_.n_expert));
        top_ids_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
        top_w_.resize(Ts * static_cast<size_t>(cfg_.n_expert_used));
    }
    max_alloc_T_ = T;
}

void Glm5NextCpuModel::run_forward(
    const int32_t * tokens, const int32_t * positions, int T,
    float * out_logits, bool compute_logits) {

    if (T <= 0) return;
    int max_pos = positions[0];
    for (int t = 1; t < T; ++t) max_pos = std::max(max_pos, positions[t]);
    ensure_kv_capacity(max_pos);
    ensure_batch_buffers(T);

    const int   hc_dim    = cfg_.hc_mult * cfg_.n_embd;
    const float kda_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.kda_head_dim));
    const float mla_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim_mla));

    embedding_lookup(tok_embd_, tokens, x_norm_.data(), cfg_.n_embd, T);
    for (int t = 0; t < T; ++t) {
        const float * src = x_norm_.data() + static_cast<size_t>(t) * cfg_.n_embd;
        for (int s = 0; s < cfg_.hc_mult; ++s) {
            std::memcpy(inpL_.data() + (static_cast<size_t>(t) * cfg_.hc_mult + s) * cfg_.n_embd,
                        src, static_cast<size_t>(cfg_.n_embd) * sizeof(float));
        }
    }

    struct CpuOps {
        Glm5NextCpuModel * self;
        const int32_t * positions;
        int hc_dim;
        float kda_scale;
        float mla_scale;

        bool is_kda(int il) const {
            return self->layers_[static_cast<size_t>(il)].is_kda;
        }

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

        void kda_block(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            const LinearSpec specs[6] = {
                {&L.wq,       self->kda_q_.data()},
                {&L.wk,       self->kda_k_.data()},
                {&L.wv,       self->kda_v_.data()},
                {&L.ssm_f_a,  self->kda_fa_.data()},
                {&L.ssm_beta, self->kda_beta_.data()},
                {&L.ssm_g_a,  self->kda_ga_.data()},
            };
            linear_multi(self->pool_, specs, 6, self->x_norm_.data(), nullptr, nullptr, T_cur);

            ssm_conv1d_silu_qkv_l2(
                self->pool_,
                self->kda_q_.data(), self->kda_k_.data(), self->kda_v_.data(),
                static_cast<const float *>(L.ssm_conv_q.ptr),
                static_cast<const float *>(L.ssm_conv_k.ptr),
                static_cast<const float *>(L.ssm_conv_v.ptr),
                self->kda_conv_q_[static_cast<size_t>(il)].data(),
                self->kda_conv_k_[static_cast<size_t>(il)].data(),
                self->kda_conv_v_[static_cast<size_t>(il)].data(),
                self->kda_qc_.data(), self->kda_kc_.data(), self->kda_vc_.data(),
                T_cur, cfg.n_head, 1e-6f);

            linear(self->pool_, L.ssm_f_b, self->kda_fa_.data(), nullptr, nullptr, self->kda_g_.data(), T_cur);
            kda_gate_and_beta(
                self->pool_,
                self->kda_g_.data(),
                static_cast<const float *>(L.ssm_dt_bias.ptr),
                static_cast<const float *>(L.ssm_a.ptr),
                self->kda_beta_.data(),
                cfg.kda_gate_lower_bound, T_cur, cfg.n_head, cfg.kda_head_dim,
                /*negate_a=*/true);

            gated_delta_net_d128(
                self->pool_,
                self->kda_qc_.data(), self->kda_kc_.data(), self->kda_vc_.data(),
                self->kda_g_.data(), self->kda_beta_.data(),
                self->kda_state_[static_cast<size_t>(il)].data(),
                self->kda_out_.data(),
                T_cur, cfg.n_head, kda_scale);

            linear(self->pool_, L.ssm_g_b, self->kda_ga_.data(), nullptr, nullptr, self->kda_gate_.data(), T_cur);
            rms_norm_sigmoid_gate_d128(
                self->pool_, self->kda_out_.data(),
                static_cast<const float *>(L.ssm_norm.ptr),
                self->kda_gate_.data(), T_cur, cfg.n_head, cfg.rms_eps);
            linear(self->pool_, L.wo, self->kda_out_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
        }

        void mla_block(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            const LinearSpec specs[2] = {
                {&L.wq_a,      self->mla_qr_.data()},
                {&L.wkv_a_mqa, self->mla_kv_.data()},
            };
            linear_multi(self->pool_, specs, 2, self->x_norm_.data(), nullptr, nullptr, T_cur);
            rmsnorm(self->mla_qr_.data(), static_cast<const float *>(L.attn_q_a_norm.ptr),
                    self->mla_qr_.data(), cfg.q_lora_rank, T_cur, cfg.rms_eps);
            linear(self->pool_, L.wq_b, self->mla_qr_.data(), nullptr, nullptr, self->mla_q_.data(), T_cur);
            rmsnorm(self->mla_kv_.data(), static_cast<const float *>(L.attn_kv_a_norm.ptr),
                    self->mla_kv_.data(), cfg.kv_lora_rank, T_cur, cfg.rms_eps);

            mla_d512_kv_write(self->mla_kv_.data(), positions,
                              self->mla_kv_cache_[static_cast<size_t>(il)].data(),
                              cfg.kv_type, T_cur);

            batched_head_proj(self->pool_, L.wk_b, self->mla_q_.data(), self->mla_qabs_.data(), T_cur);
            mla_attn_d512(self->pool_, self->mla_qabs_.data(),
                          self->mla_kv_cache_[static_cast<size_t>(il)].data(),
                          cfg.kv_type, positions, self->mla_olat_.data(),
                          T_cur, cfg.n_head, mla_scale);
            batched_head_proj(self->pool_, L.wv_b, self->mla_olat_.data(), self->mla_o_.data(), T_cur);
            linear(self->pool_, L.wo, self->mla_o_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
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

        void dense_ffn_block(int il, int T_cur) {
            const auto & L = self->layers_[static_cast<size_t>(il)];
            if (T_cur == 1 && (self->cfg_.n_ff_dense & 31) == 0 && (L.ffn_down.dtype != DType::Q6_K || (self->cfg_.n_ff_dense & 255) == 0)) {
                dense_ffn_swiglu_t1(self->pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                    self->x_norm_.data(), nullptr, nullptr, self->sub_out_.data());
            } else if (!RknpuEngine::instance().gated_ffn(&self->pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                                          self->x_norm_.data(), self->sub_out_.data(), T_cur, /*is_geglu=*/false)) {
                const LinearSpec specs[2] = {{&L.ffn_gate, self->ffn_g_.data()}, {&L.ffn_up, self->ffn_u_.data()}};
                linear_multi(self->pool_, specs, 2, self->x_norm_.data(), nullptr, nullptr, T_cur);
                silu_mul_mt(self->pool_, self->ffn_g_.data(), self->ffn_u_.data(), self->ffn_g_.data(),
                            static_cast<size_t>(T_cur) * self->cfg_.n_ff_dense);
                linear(self->pool_, L.ffn_down, self->ffn_g_.data(), nullptr, nullptr, self->sub_out_.data(), T_cur);
            }
        }

        void moe_ffn_block(int il, int T_cur) {
            const auto & L   = self->layers_[static_cast<size_t>(il)];
            const auto & cfg = self->cfg_;
            linear(self->pool_, L.ffn_gate_inp, self->x_norm_.data(), nullptr, nullptr, self->router_.data(), T_cur);
            moe_route_sigmoid(
                self->router_.data(), static_cast<const float *>(L.ffn_exp_probs_b.ptr),
                self->top_ids_.data(), self->top_w_.data(),
                T_cur, cfg.n_expert, cfg.n_expert_used, cfg.expert_weights_norm, cfg.expert_weights_scale, 0, 0);
            const float c_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[static_cast<size_t>(il)] : 0.0f;
            const float c_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[static_cast<size_t>(il)] : 0.0f;
            moe_ffn_with_shared(
                self->pool_,
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                self->x_norm_.data(), nullptr, nullptr,
                self->top_ids_.data(), self->top_w_.data(),
                self->sub_out_.data(), T_cur, cfg.n_expert_used, c_exp, c_sh);
        }

        void mhc_post_ffn(int /*il*/, int T_cur) {
            hc_post4(self->sub_out_.data(), self->inpL_alt_.data(),
                     self->post_.data(), self->comb_.data(), self->inpL_.data(), self->cfg_.n_embd, T_cur);
        }

        void invoke_layer_hook(int il, int T_cur, LayerHook * hook) {
            hook->on_post_layer(il, -1, self->inpL_.data(), T_cur, self->cfg_.n_embd, self->cfg_.hc_mult, nullptr);
        }
    };

    CpuOps ops{this, positions, hc_dim, kda_scale, mla_scale};
    run_glm5_layers(ops, cfg_, hook_, 0, cfg_.n_layers, T);

    if (compute_logits && out_logits != nullptr) {
        const float * head_in = inpL_.data() + static_cast<size_t>(T - 1) * hc_dim;
        hc_mean4_rmsnorm(head_in, static_cast<const float *>(output_norm_.ptr),
                         x_norm_.data(), cfg_.n_embd, 1, cfg_.rms_eps);
        linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
    }
}

void Glm5NextCpuModel::forward(const std::vector<int32_t> & tokens,
                               const std::vector<int32_t> & positions,
                               std::vector<float> & out_logits,
                               bool compute_logits) {
    if (tokens.size() != positions.size()) {
        throw std::runtime_error("Glm5NextCpuModel::forward: tokens.size() != positions.size()");
    }
    if (compute_logits) out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(tokens.data(), positions.data(), static_cast<int>(tokens.size()),
                compute_logits ? out_logits.data() : nullptr, compute_logits);
}

int32_t Glm5NextCpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    run_forward(&token, &pos, 1, logits_buf_.data(), true);
    return argmax_f32(logits_buf_.data(), cfg_.n_vocab);
}

void Glm5NextCpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
