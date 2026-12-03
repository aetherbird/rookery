#include "cpu/bailingmoe3_cpu.h"
#include "cpu/rknpu_matmul.h"
#include "engram/engram_sidecar.h"
#include "models/bailingmoe3_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace rookery::cpu {

namespace {

template <typename Fn>
inline void b3_cpu_prof_mark(bool prof, double & acc, Fn && fn) {
    if (!prof) { fn(); return; }
    const auto a = std::chrono::steady_clock::now();
    fn();
    const auto b = std::chrono::steady_clock::now();
    acc += std::chrono::duration<double, std::milli>(b - a).count();
}

} // namespace

CpuTensor BailingMoe3CpuModel::bind_tensor(const std::string & name, bool required) const {
    auto loc = sg_.find_tensor(name);
    if (!loc.info) {
        if (required) throw std::runtime_error("BailingMoe3CpuModel: missing tensor " + name);
        return CpuTensor{};
    }
    CpuTensor t;
    t.ptr   = loc.data();
    t.dtype = loc.info->dtype;
    for (int i = 0; i < 4; ++i) t.ne[i] = loc.info->ne[i];
    t.nbytes = tensor_nbytes(t.dtype, t.ne[0], t.ne[1], t.ne[2], t.ne[3]);
    return t;
}

void BailingMoe3CpuModel::load(const std::string & gguf_path,
                               int max_ctx,
                               KvCacheType kv_type,
                               int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    pool_.init(n_threads);
    print_cpu_caps(pool_.num_threads());

    sg_  = ShardedGguf::open(gguf_path);
    cfg_ = parse_bailingmoe3_config(sg_, max_ctx, kv_type);

    tok_embd_    = bind_tensor("token_embd.weight");
    output_norm_ = bind_tensor("output_norm.weight");
    output_      = bind_tensor("output.weight", false);
    if (!output_.valid()) output_ = tok_embd_;

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_conv_q_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_conv_k_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_conv_v_.resize(static_cast<size_t>(cfg_.n_layers));
    kda_state_.resize(static_cast<size_t>(cfg_.n_layers));
    mla_kv_q8_.resize(static_cast<size_t>(cfg_.n_layers));
    mla_kv_q4_.resize(static_cast<size_t>(cfg_.n_layers));
    mla_kv_f16_.resize(static_cast<size_t>(cfg_.n_layers));

    const int d_inner = cfg_.n_head * cfg_.kda_head_dim;
    const size_t conv_n = static_cast<size_t>(3) * d_inner;
    const size_t ssm_n  = static_cast<size_t>(cfg_.n_head) * cfg_.kda_head_dim * cfg_.kda_head_dim;
    size_t kv_bytes_total = 0;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto & L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.is_kda    = (il < static_cast<int>(cfg_.head_count_kv.size()) && cfg_.head_count_kv[il] == 0);
        L.attn_norm = bind_tensor(p + "attn_norm.weight");
        L.ffn_norm  = bind_tensor(p + "ffn_norm.weight");

        if (L.is_kda) {
            L.wq          = bind_tensor(p + "attn_q.weight");
            L.wk          = bind_tensor(p + "attn_k.weight");
            L.wv          = bind_tensor(p + "attn_v.weight");
            L.wo          = bind_tensor(p + "attn_output.weight");
            L.ssm_conv_q  = bind_tensor(p + "ssm_conv1d_q.weight");
            L.ssm_conv_k  = bind_tensor(p + "ssm_conv1d_k.weight");
            L.ssm_conv_v  = bind_tensor(p + "ssm_conv1d_v.weight");
            L.ssm_f_a     = bind_tensor(p + "ssm_f_a.weight");
            L.ssm_dt_bias = bind_tensor(p + "ssm_dt.bias");
            L.ssm_a       = bind_tensor(p + "ssm_a");
            L.ssm_beta    = bind_tensor(p + "ssm_beta.weight");
            L.ssm_g_a     = bind_tensor(p + "ssm_g_a.weight");
            L.ssm_norm    = bind_tensor(p + "ssm_norm.weight");

            kda_conv_q_[il].assign(conv_n, 0.0f);
            kda_conv_k_[il].assign(conv_n, 0.0f);
            kda_conv_v_[il].assign(conv_n, 0.0f);
            kda_state_[il].assign(ssm_n, 0.0f);
        } else {
            if (cfg_.q_lora_rank > 0) {
                L.wq_a          = bind_tensor(p + "attn_q_a.weight");
                L.attn_q_a_norm = bind_tensor(p + "attn_q_a_norm.weight");
                L.wq_b          = bind_tensor(p + "attn_q_b.weight");
            } else {
                L.wq            = bind_tensor(p + "attn_q.weight");
            }
            L.wkv_a_mqa      = bind_tensor(p + "attn_kv_a_mqa.weight");
            L.attn_kv_a_norm = bind_tensor(p + "attn_kv_a_norm.weight");
            L.wk_b           = bind_tensor(p + "attn_k_b.weight");
            L.wv_b           = bind_tensor(p + "attn_v_b.weight");
            L.attn_gate      = bind_tensor(p + "attn_gate.weight");
            L.wo             = bind_tensor(p + "attn_output.weight");

            if (kv_type == KvCacheType::Q8_0) {
                mla_kv_q8_[il].resize(static_cast<size_t>(cfg_.max_ctx));
                kv_bytes_total += static_cast<size_t>(cfg_.max_ctx) * sizeof(CpuMlaKv576Q8Pos);
            } else if (kv_type == KvCacheType::Q4_0) {
                mla_kv_q4_[il].resize(static_cast<size_t>(cfg_.max_ctx));
                kv_bytes_total += static_cast<size_t>(cfg_.max_ctx) * sizeof(CpuMlaKv576Q4Pos);
            } else {
                mla_kv_f16_[il].resize(static_cast<size_t>(cfg_.max_ctx) * 576);
                kv_bytes_total += static_cast<size_t>(cfg_.max_ctx) * 576 * sizeof(uint16_t);
            }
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
    ensure_batch_buffers(128);
    reset_state();

    const auto t1 = std::chrono::steady_clock::now();
    std::printf("[BailingMoE3-CPU] Loaded %s (%d layers: %d dense + %d MoE[%d/%d grp=%d/%d], n_embd=%d, n_head=%d, q_lora=%d, ctx=%d, kv=%s %.1f MiB, mmap=%.2f GiB, threads=%d) in %.2f s\n",
                sg_.get_str("general.name", "bailingmoe3").c_str(),
                cfg_.n_layers, cfg_.n_dense_lead, cfg_.n_layers - cfg_.n_dense_lead,
                cfg_.n_expert_used, cfg_.n_expert, cfg_.n_group_used, cfg_.n_expert_groups,
                cfg_.n_embd, cfg_.n_head, cfg_.q_lora_rank,
                cfg_.max_ctx, kv_cache_type_name(cfg_.kv_type),
                static_cast<double>(kv_bytes_total) / (1024.0 * 1024.0),
                static_cast<double>(sg_.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                pool_.num_threads(),
                std::chrono::duration<double>(t1 - t0).count());
}

void BailingMoe3CpuModel::reset_state() {
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_kda) continue;
        std::fill(kda_conv_q_[il].begin(), kda_conv_q_[il].end(), 0.0f);
        std::fill(kda_conv_k_[il].begin(), kda_conv_k_[il].end(), 0.0f);
        std::fill(kda_conv_v_[il].begin(), kda_conv_v_[il].end(), 0.0f);
        std::fill(kda_state_[il].begin(),  kda_state_[il].end(),  0.0f);
    }
}

void BailingMoe3CpuModel::save_kda_checkpoint(KdaCheckpoint & out, int pos) const {
    out.pos = pos;
    out.conv_q.resize(static_cast<size_t>(cfg_.n_layers));
    out.conv_k.resize(static_cast<size_t>(cfg_.n_layers));
    out.conv_v.resize(static_cast<size_t>(cfg_.n_layers));
    out.ssm.resize(static_cast<size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_kda) continue;
        out.conv_q[il] = kda_conv_q_[il];
        out.conv_k[il] = kda_conv_k_[il];
        out.conv_v[il] = kda_conv_v_[il];
        out.ssm[il]    = kda_state_[il];
    }
}

void BailingMoe3CpuModel::restore_kda_checkpoint(const KdaCheckpoint & cp) {
    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_kda) continue;
        kda_conv_q_[il] = cp.conv_q[il];
        kda_conv_k_[il] = cp.conv_k[il];
        kda_conv_v_[il] = cp.conv_v[il];
        kda_state_[il]  = cp.ssm[il];
    }
}

void BailingMoe3CpuModel::ensure_batch_buffers(int T) {
    if (T <= max_alloc_T_) return;
    max_alloc_T_ = T;

    const int d_inner  = cfg_.n_head * cfg_.kda_head_dim;
    const int qk_nope  = cfg_.qk_head_dim_mla - cfg_.rope_dim;
    const int kv_tot   = cfg_.kv_lora_rank + cfg_.rope_dim;

    cur_.resize(static_cast<size_t>(T) * cfg_.n_embd);
    x_norm_.resize(static_cast<size_t>(T) * cfg_.n_embd);
    sub_out_.resize(static_cast<size_t>(T) * cfg_.n_embd);
    x_q8_.resize(static_cast<size_t>(T) * std::max({cfg_.n_embd, d_inner, cfg_.n_ff_dense}) / 32);
    x_q8k_.resize(static_cast<size_t>(T) * std::max({cfg_.n_embd, d_inner, cfg_.n_ff_dense}) / 256);

    kda_q_.resize(static_cast<size_t>(T) * d_inner);
    kda_k_.resize(static_cast<size_t>(T) * d_inner);
    kda_v_.resize(static_cast<size_t>(T) * d_inner);
    kda_qc_.resize(static_cast<size_t>(T) * d_inner);
    kda_kc_.resize(static_cast<size_t>(T) * d_inner);
    kda_vc_.resize(static_cast<size_t>(T) * d_inner);
    kda_g_.resize(static_cast<size_t>(T) * d_inner);
    kda_beta_.resize(static_cast<size_t>(T) * cfg_.n_head);
    kda_out_.resize(static_cast<size_t>(T) * d_inner);
    kda_gate_.resize(static_cast<size_t>(T) * d_inner);

    mla_qr_.resize(static_cast<size_t>(T) * std::max(1, cfg_.q_lora_rank));
    mla_qall_.resize(static_cast<size_t>(T) * cfg_.n_head * cfg_.qk_head_dim_mla);
    mla_qnope_.resize(static_cast<size_t>(T) * cfg_.n_head * qk_nope);
    mla_qpe_.resize(static_cast<size_t>(T) * cfg_.n_head * cfg_.rope_dim);
    mla_qabs_.resize(static_cast<size_t>(T) * cfg_.n_head * cfg_.kv_lora_rank);
    mla_q576_.resize(static_cast<size_t>(T) * cfg_.n_head * kv_tot);
    mla_kvall_.resize(static_cast<size_t>(T) * kv_tot);
    mla_olat_.resize(static_cast<size_t>(T) * cfg_.n_head * cfg_.kv_lora_rank);
    mla_o_.resize(static_cast<size_t>(T) * cfg_.n_head * cfg_.v_head_dim_mla);
    mla_gate_.resize(static_cast<size_t>(T) * cfg_.n_head);

    ffn_g_.resize(static_cast<size_t>(T) * cfg_.n_ff_dense);
    ffn_u_.resize(static_cast<size_t>(T) * cfg_.n_ff_dense);
    router_.resize(static_cast<size_t>(T) * cfg_.n_expert);
    top_ids_.resize(static_cast<size_t>(T) * cfg_.n_expert_used);
    top_w_.resize(static_cast<size_t>(T) * cfg_.n_expert_used);
}

void BailingMoe3CpuModel::run_forward(const int32_t * tokens, const int32_t * positions, int T, float * out_logits, bool compute_logits) {
    ensure_batch_buffers(T);

    const int qk_nope = cfg_.qk_head_dim_mla - cfg_.rope_dim;

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512VNNI__)
    const bool use_direct = (T < 12);
#else
    const bool use_direct = true;
#endif

    const bool prof = (std::getenv("ROOKERY_PROFILE") != nullptr);
    double ms_kda_proj = 0, ms_kda_conv = 0, ms_kda_rec = 0, ms_kda_out = 0;
    double ms_mla_proj = 0, ms_mla_prep = 0, ms_mla_attn = 0, ms_mla_out = 0;
    double ms_dense = 0, ms_router = 0, ms_moe = 0, ms_head = 0, ms_norm = 0;
    auto mark = [&](double & acc, auto fn) { b3_cpu_prof_mark(prof, acc, fn); };

    embedding_lookup(tok_embd_, tokens, cur_.data(), cfg_.n_embd, T);

    struct CpuOps {
        BailingMoe3CpuModel & self;
        const int32_t *       positions;
        int                   qk_nope;
        bool                  use_direct;
        bool                  prof;
        double &              ms_kda_proj;
        double &              ms_kda_conv;
        double &              ms_kda_rec;
        double &              ms_kda_out;
        double &              ms_mla_proj;
        double &              ms_mla_prep;
        double &              ms_mla_attn;
        double &              ms_mla_out;
        double &              ms_dense;
        double &              ms_router;
        double &              ms_moe;
        double &              ms_norm;

        static bool dt_needs_q8(DType dt) {
            return dt == DType::Q8_0 || dt == DType::Q5_0 || dt == DType::Q4_0 || dt == DType::IQ4_NL;
        }
        static bool dt_needs_q8k(DType dt) {
            return dt == DType::Q6_K || dt == DType::Q5_K || dt == DType::Q4_K ||
                   dt == DType::Q3_K || dt == DType::Q2_K ||
                   dt == DType::IQ4_XS || dt == DType::IQ3_S || dt == DType::IQ3_XXS || dt == DType::IQ2_S;
        }

        bool is_kda(int il) const { return self.layers_[il].is_kda; }

        void attn_rmsnorm(int il, int T_cur) const {
            const auto & L = self.layers_[il];
            b3_cpu_prof_mark(prof, ms_norm, [&]() {
                rmsnorm(self.cur_.data(), static_cast<const float *>(L.attn_norm.ptr), self.x_norm_.data(), self.cfg_.n_embd, T_cur, self.cfg_.rms_eps);
            });
        }

        void kda_branch(int il, int T_cur, float kda_scale) const {
            const auto & L = self.layers_[il];
            b3_cpu_prof_mark(prof, ms_kda_proj, [&]() {
                const bool npu_on = RknpuEngine::instance().available() && (T_cur >= RknpuEngine::instance().min_batch());
                const bool need_q8  = !npu_on && use_direct && (dt_needs_q8(L.wq.dtype) || dt_needs_q8(L.wk.dtype) || dt_needs_q8(L.wv.dtype) ||
                                                                dt_needs_q8(L.ssm_f_a.dtype) || dt_needs_q8(L.ssm_beta.dtype) || dt_needs_q8(L.ssm_g_a.dtype));
                const bool need_q8k = !npu_on && use_direct && (dt_needs_q8k(L.wq.dtype) || dt_needs_q8k(L.wk.dtype) || dt_needs_q8k(L.wv.dtype) ||
                                                                dt_needs_q8k(L.ssm_f_a.dtype) || dt_needs_q8k(L.ssm_beta.dtype) || dt_needs_q8k(L.ssm_g_a.dtype));
                if (need_q8)  quantize_rows_q8_0(self.pool_, self.x_norm_.data(), self.x_q8_.data(),  T_cur, self.cfg_.n_embd);
                if (need_q8k) quantize_rows_q8_k(self.pool_, self.x_norm_.data(), self.x_q8k_.data(), T_cur, self.cfg_.n_embd);

                const LinearSpec specs[6] = {
                    {&L.wq,       self.kda_q_.data()},
                    {&L.wk,       self.kda_k_.data()},
                    {&L.wv,       self.kda_v_.data()},
                    {&L.ssm_f_a,  self.kda_g_.data()},
                    {&L.ssm_beta, self.kda_beta_.data()},
                    {&L.ssm_g_a,  self.kda_gate_.data()},
                };
                linear_multi(self.pool_, specs, 6, self.x_norm_.data(), need_q8 ? self.x_q8_.data() : nullptr, need_q8k ? self.x_q8k_.data() : nullptr, T_cur);
            });

            b3_cpu_prof_mark(prof, ms_kda_conv, [&]() {
                ssm_conv1d_silu_qkv_l2(
                    self.pool_,
                    self.kda_q_.data(), self.kda_k_.data(), self.kda_v_.data(),
                    static_cast<const float *>(L.ssm_conv_q.ptr),
                    static_cast<const float *>(L.ssm_conv_k.ptr),
                    static_cast<const float *>(L.ssm_conv_v.ptr),
                    self.kda_conv_q_[il].data(), self.kda_conv_k_[il].data(), self.kda_conv_v_[il].data(),
                    self.kda_qc_.data(), self.kda_kc_.data(), self.kda_vc_.data(),
                    T_cur, self.cfg_.n_head, self.cfg_.rms_eps);
                kda_gate_and_beta(
                    self.pool_,
                    self.kda_g_.data(), static_cast<const float *>(L.ssm_dt_bias.ptr),
                    static_cast<const float *>(L.ssm_a.ptr), self.kda_beta_.data(),
                    self.cfg_.kda_gate_lower_bound, T_cur, self.cfg_.n_head, self.cfg_.kda_head_dim, /*negate_a=*/false);
            });

            b3_cpu_prof_mark(prof, ms_kda_rec, [&]() {
                gated_delta_net_d128(
                    self.pool_,
                    self.kda_qc_.data(), self.kda_kc_.data(), self.kda_vc_.data(), self.kda_g_.data(), self.kda_beta_.data(),
                    self.kda_state_[il].data(), self.kda_out_.data(), T_cur, self.cfg_.n_head, kda_scale);
            });

            b3_cpu_prof_mark(prof, ms_kda_out, [&]() {
                rms_norm_sigmoid_gate_d128(self.pool_, self.kda_out_.data(), static_cast<const float *>(L.ssm_norm.ptr),
                                           self.kda_gate_.data(), T_cur, self.cfg_.n_head, self.cfg_.rms_eps);
                linear(self.pool_, L.wo, self.kda_out_.data(), nullptr, nullptr, self.sub_out_.data(), T_cur);
            });
        }

        void mla_branch(int il, int T_cur, float mla_scale) const {
            const auto & L = self.layers_[il];
            b3_cpu_prof_mark(prof, ms_mla_proj, [&]() {
                const CpuTensor & wq_first = (self.cfg_.q_lora_rank > 0) ? L.wq_a : L.wq;
                float * q_first_out        = (self.cfg_.q_lora_rank > 0) ? self.mla_qr_.data() : self.mla_qall_.data();
                const bool npu_on   = RknpuEngine::instance().available() && (T_cur >= RknpuEngine::instance().min_batch());
                const bool need_q8  = !npu_on && use_direct && (dt_needs_q8(wq_first.dtype) || dt_needs_q8(L.wkv_a_mqa.dtype) || dt_needs_q8(L.attn_gate.dtype));
                const bool need_q8k = !npu_on && use_direct && (dt_needs_q8k(wq_first.dtype) || dt_needs_q8k(L.wkv_a_mqa.dtype) || dt_needs_q8k(L.attn_gate.dtype));
                if (need_q8)  quantize_rows_q8_0(self.pool_, self.x_norm_.data(), self.x_q8_.data(),  T_cur, self.cfg_.n_embd);
                if (need_q8k) quantize_rows_q8_k(self.pool_, self.x_norm_.data(), self.x_q8k_.data(), T_cur, self.cfg_.n_embd);

                const LinearSpec specs[3] = {
                    {&wq_first,    q_first_out},
                    {&L.wkv_a_mqa, self.mla_kvall_.data()},
                    {&L.attn_gate, self.mla_gate_.data()},
                };
                linear_multi(self.pool_, specs, 3, self.x_norm_.data(), need_q8 ? self.x_q8_.data() : nullptr, need_q8k ? self.x_q8k_.data() : nullptr, T_cur);
                if (self.cfg_.q_lora_rank > 0) {
                    rmsnorm(self.mla_qr_.data(), static_cast<const float *>(L.attn_q_a_norm.ptr), self.mla_qr_.data(), self.cfg_.q_lora_rank, T_cur, self.cfg_.rms_eps);
                    linear(self.pool_, L.wq_b, self.mla_qr_.data(), nullptr, nullptr, self.mla_qall_.data(), T_cur);
                }
            });

            void * kv_ptr = (self.cfg_.kv_type == KvCacheType::Q8_0) ? static_cast<void *>(self.mla_kv_q8_[il].data())
                          : (self.cfg_.kv_type == KvCacheType::Q4_0) ? static_cast<void *>(self.mla_kv_q4_[il].data())
                                                                     : static_cast<void *>(self.mla_kv_f16_[il].data());
            b3_cpu_prof_mark(prof, ms_mla_prep, [&]() {
                mla_rope_split_q(self.mla_qall_.data(), positions, self.mla_qnope_.data(), self.mla_qpe_.data(),
                                 T_cur, self.cfg_.n_head, qk_nope, self.cfg_.rope_dim, self.cfg_.rope_freq_base);
                mla_kv_norm_rope_write_576(self.mla_kvall_.data(), static_cast<const float *>(L.attn_kv_a_norm.ptr),
                                           positions, kv_ptr, self.cfg_.kv_type,
                                           T_cur, self.cfg_.rms_eps, self.cfg_.rope_freq_base);
                batched_head_proj(self.pool_, L.wk_b, self.mla_qnope_.data(), self.mla_qabs_.data(), T_cur);
                mla_concat_q576(self.mla_qabs_.data(), self.mla_qpe_.data(), self.mla_q576_.data(), T_cur, self.cfg_.n_head);
            });

            b3_cpu_prof_mark(prof, ms_mla_attn, [&]() {
                mla_attn_d576_v512(self.pool_, self.mla_q576_.data(), kv_ptr, self.cfg_.kv_type,
                                   positions, self.mla_olat_.data(), T_cur, self.cfg_.n_head, mla_scale);
            });

            b3_cpu_prof_mark(prof, ms_mla_out, [&]() {
                batched_head_proj(self.pool_, L.wv_b, self.mla_olat_.data(), self.mla_o_.data(), T_cur);
                mla_head_sigmoid_gate(self.mla_o_.data(), self.mla_gate_.data(), T_cur, self.cfg_.n_head, self.cfg_.v_head_dim_mla);
                linear(self.pool_, L.wo, self.mla_o_.data(), nullptr, nullptr, self.sub_out_.data(), T_cur);
            });
        }

        void add_rmsnorm_ffn(int il, int T_cur) const {
            const auto & L = self.layers_[il];
            b3_cpu_prof_mark(prof, ms_norm, [&]() {
                add_rmsnorm(self.cur_.data(), self.sub_out_.data(), static_cast<const float *>(L.ffn_norm.ptr), self.x_norm_.data(), self.cfg_.n_embd, T_cur, self.cfg_.rms_eps);
            });
        }

        void dense_ffn(int il, int T_cur) const {
            const auto & L = self.layers_[il];
            b3_cpu_prof_mark(prof, ms_dense, [&]() {
                if (T_cur == 1 && (self.cfg_.n_ff_dense % 256) == 0) {
                    const bool need_q8  = use_direct && (dt_needs_q8(L.ffn_gate.dtype) || dt_needs_q8(L.ffn_up.dtype));
                    const bool need_q8k = use_direct && (dt_needs_q8k(L.ffn_gate.dtype) || dt_needs_q8k(L.ffn_up.dtype));
                    if (need_q8)  quantize_rows_q8_0(self.pool_, self.x_norm_.data(), self.x_q8_.data(),  T_cur, self.cfg_.n_embd);
                    if (need_q8k) quantize_rows_q8_k(self.pool_, self.x_norm_.data(), self.x_q8k_.data(), T_cur, self.cfg_.n_embd);
                    dense_ffn_swiglu_t1(self.pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                        self.x_norm_.data(),
                                        need_q8 ? self.x_q8_.data() : nullptr,
                                        need_q8k ? self.x_q8k_.data() : nullptr,
                                        self.sub_out_.data());
                } else if (!RknpuEngine::instance().gated_ffn(&self.pool_, L.ffn_gate, L.ffn_up, L.ffn_down,
                                                              self.x_norm_.data(), self.sub_out_.data(), T_cur, /*is_geglu=*/false)) {
                    const bool need_q8  = use_direct && (dt_needs_q8(L.ffn_gate.dtype) || dt_needs_q8(L.ffn_up.dtype));
                    const bool need_q8k = use_direct && (dt_needs_q8k(L.ffn_gate.dtype) || dt_needs_q8k(L.ffn_up.dtype));
                    if (need_q8)  quantize_rows_q8_0(self.pool_, self.x_norm_.data(), self.x_q8_.data(),  T_cur, self.cfg_.n_embd);
                    if (need_q8k) quantize_rows_q8_k(self.pool_, self.x_norm_.data(), self.x_q8k_.data(), T_cur, self.cfg_.n_embd);
                    const LinearSpec specs[2] = {{&L.ffn_gate, self.ffn_g_.data()}, {&L.ffn_up, self.ffn_u_.data()}};
                    linear_multi(self.pool_, specs, 2, self.x_norm_.data(), need_q8 ? self.x_q8_.data() : nullptr, need_q8k ? self.x_q8k_.data() : nullptr, T_cur);
                    silu_mul_mt(self.pool_, self.ffn_g_.data(), self.ffn_u_.data(), self.ffn_g_.data(), static_cast<size_t>(T_cur) * self.cfg_.n_ff_dense);
                    linear(self.pool_, L.ffn_down, self.ffn_g_.data(), nullptr, nullptr, self.sub_out_.data(), T_cur);
                }
            });
        }

        void moe_ffn(int il, int T_cur) const {
            const auto & L = self.layers_[il];
            b3_cpu_prof_mark(prof, ms_router, [&]() {
                linear(self.pool_, L.ffn_gate_inp, self.x_norm_.data(), nullptr, nullptr, self.router_.data(), T_cur);
                moe_route_sigmoid(
                    self.router_.data(), static_cast<const float *>(L.ffn_exp_probs_b.ptr),
                    self.top_ids_.data(), self.top_w_.data(),
                    T_cur, self.cfg_.n_expert, self.cfg_.n_expert_used, self.cfg_.expert_weights_norm, self.cfg_.expert_weights_scale,
                    self.cfg_.n_expert_groups, self.cfg_.n_group_used);
            });
            b3_cpu_prof_mark(prof, ms_moe, [&]() {
                const bool need_q8  = (dt_needs_q8(L.ffn_gate_exps.dtype) || dt_needs_q8(L.ffn_up_exps.dtype) ||
                                       dt_needs_q8(L.ffn_gate_shexp.dtype) || dt_needs_q8(L.ffn_up_shexp.dtype));
                const bool need_q8k = (dt_needs_q8k(L.ffn_gate_exps.dtype) || dt_needs_q8k(L.ffn_up_exps.dtype) ||
                                       dt_needs_q8k(L.ffn_gate_shexp.dtype) || dt_needs_q8k(L.ffn_up_shexp.dtype));
                if (need_q8)  quantize_rows_q8_0(self.pool_, self.x_norm_.data(), self.x_q8_.data(),  T_cur, self.cfg_.n_embd);
                if (need_q8k) quantize_rows_q8_k(self.pool_, self.x_norm_.data(), self.x_q8k_.data(), T_cur, self.cfg_.n_embd);
                const float c_exp = (il < static_cast<int>(self.cfg_.swiglu_clamp_exp.size())) ? self.cfg_.swiglu_clamp_exp[il] : 0.0f;
                const float c_sh  = (il < static_cast<int>(self.cfg_.swiglu_clamp_shexp.size())) ? self.cfg_.swiglu_clamp_shexp[il] : 0.0f;
                moe_ffn_with_shared(
                    self.pool_,
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                    L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
                    self.x_norm_.data(), need_q8 ? self.x_q8_.data() : nullptr, need_q8k ? self.x_q8k_.data() : nullptr,
                    self.top_ids_.data(), self.top_w_.data(), self.sub_out_.data(),
                    T_cur, self.cfg_.n_expert_used, c_exp, c_sh);
            });
        }

        void add_rmsnorm_next_attn(int /*il*/, int next_il, int T_cur) const {
            b3_cpu_prof_mark(prof, ms_norm, [&]() {
                add_rmsnorm(self.cur_.data(), self.sub_out_.data(), static_cast<const float *>(self.layers_[next_il].attn_norm.ptr),
                            self.x_norm_.data(), self.cfg_.n_embd, T_cur, self.cfg_.rms_eps);
            });
        }

        void add_residual(int /*il*/, int T_cur) const {
            b3_cpu_prof_mark(prof, ms_norm, [&]() {
                add_inplace(self.cur_.data(), self.sub_out_.data(), static_cast<size_t>(T_cur) * self.cfg_.n_embd);
            });
        }

        void invoke_layer_hook(int il, int T_cur, LayerHook * hook) const {
            hook->on_post_layer(il, -1, self.cur_.data(), T_cur, self.cfg_.n_embd, 1, nullptr);
        }
    };

    CpuOps ops{*this, positions, qk_nope, use_direct, prof,
               ms_kda_proj, ms_kda_conv, ms_kda_rec, ms_kda_out,
               ms_mla_proj, ms_mla_prep, ms_mla_attn, ms_mla_out,
               ms_dense, ms_router, ms_moe, ms_norm};
    run_bailingmoe3_layers(ops, cfg_, hook_, 0, cfg_.n_layers, T);

    if (compute_logits && out_logits != nullptr) {
        mark(ms_head, [&]() {
            const float * last_h = cur_.data() + static_cast<size_t>(T - 1) * cfg_.n_embd;
            rmsnorm(last_h, static_cast<const float *>(output_norm_.ptr), x_norm_.data(), cfg_.n_embd, 1, cfg_.rms_eps);
            linear(pool_, output_, x_norm_.data(), nullptr, nullptr, out_logits, 1);
        });
    }

    if (prof) {
        const double tot = ms_norm + ms_kda_proj + ms_kda_conv + ms_kda_rec + ms_kda_out +
                           ms_mla_proj + ms_mla_prep + ms_mla_attn + ms_mla_out +
                           ms_dense + ms_router + ms_moe + ms_head;
        std::printf("  [PROF CPU T=%d] norm=%.2f kda(p=%.2f c=%.2f r=%.2f o=%.2f) mla(p=%.2f pr=%.2f a=%.2f o=%.2f) dense=%.2f rtr=%.2f moe=%.2f head=%.2f | tot=%.2f ms (%.1f tok/s)\n",
                    T, ms_norm,
                    ms_kda_proj, ms_kda_conv, ms_kda_rec, ms_kda_out,
                    ms_mla_proj, ms_mla_prep, ms_mla_attn, ms_mla_out,
                    ms_dense, ms_router, ms_moe, ms_head, tot, (tot > 0.0) ? (T * 1000.0 / tot) : 0.0);
    }
}

void BailingMoe3CpuModel::forward(const std::vector<int32_t> & tokens,
                                  const std::vector<int32_t> & positions,
                                  std::vector<float> & out_logits,
                                  bool compute_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T <= 0 || positions.size() != tokens.size()) {
        throw std::runtime_error("BailingMoe3CpuModel::forward invalid T");
    }
    if (compute_logits) {
        out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    }
    run_forward(tokens.data(), positions.data(), T, compute_logits ? out_logits.data() : nullptr, compute_logits);
}

int32_t BailingMoe3CpuModel::forward_decode_greedy(int32_t token, int32_t pos) {
    run_forward(&token, &pos, 1, logits_buf_.data(), true);
    return argmax_f32(logits_buf_.data(), cfg_.n_vocab);
}

void BailingMoe3CpuModel::forward_decode_logits(int32_t token, int32_t pos, std::vector<float> & out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
    run_forward(&token, &pos, 1, out_logits.data(), true);
}

} // namespace rookery::cpu
