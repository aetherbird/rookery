#pragma once

#include "core/types.h"
#include "gguf/sharded.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace rookery {

struct Qwen4ExpConfig {
    int   n_layers             = 48;
    int   n_embd               = 2560;
    int   n_vocab              = 248320;
    int   n_head               = 24;
    int   n_head_kv            = 2;
    int   head_dim             = 256;
    int   rope_dim             = 64;
    float rope_freq_base       = 10000000.0f;
    float rms_eps              = 1e-6f;

    // GDN linear-attention
    int   ssm_d_conv           = 4;
    int   ssm_d_state          = 128;
    int   ssm_n_group          = 16;   // n_k_heads
    int   ssm_dt_rank          = 48;   // n_v_heads
    int   ssm_d_inner          = 6144; // n_v_heads * 128
    int   full_attn_interval   = 4;

    // MoE
    int   n_expert             = 512;
    int   n_expert_used        = 10;
    int   n_ff_exp             = 640;
    int   n_ff_shexp           = 640;
    float expert_weights_scale = 1.0f;

    // Low-rank mHC
    int   hc_mult              = 4;
    int   hc_low_rank          = 320;

    // QSA sparse indexer
    int   idx_n_head           = 4;
    int   idx_head_dim         = 128;
    int   idx_top_k            = 2048;
    int   idx_kpool            = 4;

    // PLE n-gram Engram (host RAM mmap'd multi-dtype table!)
    int   ple_ngram_size       = 3;
    int   ple_heads_per_ngram  = 8;
    int   ple_n_heads          = 16;
    int   ple_head_dim         = 160;
    int   ple_conv_kernel      = 4;
    int32_t ple_eos_token_id   = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    int         max_ctx        = 262144;
    bool        kv_q8_0        = true;
    KvCacheType kv_type        = KvCacheType::Q8_0;

    std::vector<bool> is_recr; // [n_layers]: true = GDN, false = Full QSA
    std::vector<bool> is_ple;  // [n_layers]: true on blk.1
};

struct Qwen4ExpStateCheckpoint {
    int pos = 0;
    std::vector<std::vector<float>> gdn_conv;
    std::vector<std::vector<float>> gdn_ssm;
    std::vector<std::vector<float>> ple_conv;
    std::vector<int32_t>            prev_tokens; // token history [0..pos-1] for PLE n-gram hashing
};

struct Qwen4PleHostTable {
    const uint8_t * bytes     = nullptr;
    DType           dtype     = DType::Q8_0;
    size_t          row_bytes = 0;
    float           scale     = 1.0f;

    bool valid() const { return bytes != nullptr; }
};

namespace qwen4_ple_detail {

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float e8m0_to_f32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static constexpr int8_t kPleIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static constexpr int8_t kPleMXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

struct PleBlockQ4_0   { uint16_t d; uint8_t qs[16]; };
struct PleBlockQ4_1   { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct PleBlockQ5_0   { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct PleBlockQ5_1   { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct PleBlockIQ4_NL { uint16_t d; uint8_t qs[16]; };
struct PleBlockMXFP4  { uint8_t e; uint8_t qs[16]; };
struct PleBlockQ4_K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct PleBlockQ5_K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct PleBlockQ6_K   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

static_assert(sizeof(PleBlockQ4_0)   == 18, "PleBlockQ4_0 size");
static_assert(sizeof(PleBlockQ4_1)   == 20, "PleBlockQ4_1 size");
static_assert(sizeof(PleBlockQ5_0)   == 22, "PleBlockQ5_0 size");
static_assert(sizeof(PleBlockQ5_1)   == 24, "PleBlockQ5_1 size");
static_assert(sizeof(PleBlockIQ4_NL) == 18, "PleBlockIQ4_NL size");
static_assert(sizeof(PleBlockMXFP4)  == 17, "PleBlockMXFP4 size");
static_assert(sizeof(PleBlockQ4_K)   == 144, "PleBlockQ4_K size");
static_assert(sizeof(PleBlockQ5_K)   == 176, "PleBlockQ5_K size");
static_assert(sizeof(PleBlockQ6_K)   == 210, "PleBlockQ6_K size");

inline void ple_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

} // namespace qwen4_ple_detail

inline bool qwen4_ple_dtype_supported(DType dt) {
    switch (dt) {
        case DType::Q8_0:
        case DType::Q4_0:
        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::IQ4_NL:
        case DType::MXFP4:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::F16:
        case DType::BF16:
        case DType::F32:
            return true;
        default:
            return false;
    }
}

inline void qwen4_dequant_ple_row(const uint8_t * src, DType dt, int hdim, float scale, float * dst) {
    using namespace qwen4_ple_detail;
    switch (dt) {
        case DType::Q8_0: {
            const auto * blks = reinterpret_cast<const BlockQ8_0 *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                const int8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int k = 0; k < 32; ++k) out[k] = d * static_cast<float>(qs[k]);
            }
            return;
        }
        case DType::IQ4_NL: {
            const auto * blks = reinterpret_cast<const PleBlockIQ4_NL *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                const uint8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * static_cast<float>(kPleIQ4NL[qs[j] & 0x0Fu]);
                    out[j + 16] = d * static_cast<float>(kPleIQ4NL[qs[j] >> 4]);
                }
            }
            return;
        }
        case DType::Q4_0: {
            const auto * blks = reinterpret_cast<const PleBlockQ4_0 *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                const uint8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8);
                    out[j + 16] = d * static_cast<float>(static_cast<int>(qs[j] >> 4)    - 8);
                }
            }
            return;
        }
        case DType::Q4_1: {
            const auto * blks = reinterpret_cast<const PleBlockQ4_1 *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                const float m = fp16_bits_to_f32(blks[b].m) * scale;
                const uint8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * static_cast<float>(qs[j] & 0x0Fu) + m;
                    out[j + 16] = d * static_cast<float>(qs[j] >> 4)    + m;
                }
            }
            return;
        }
        case DType::Q5_0: {
            const auto * blks = reinterpret_cast<const PleBlockQ5_0 *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                uint32_t qh = 0;
                std::memcpy(&qh, blks[b].qh, 4);
                const uint8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                    const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh_0) - 16;
                    const int x1 = static_cast<int>((qs[j] >> 4)    | xh_1) - 16;
                    out[j]      = d * static_cast<float>(x0);
                    out[j + 16] = d * static_cast<float>(x1);
                }
            }
            return;
        }
        case DType::Q5_1: {
            const auto * blks = reinterpret_cast<const PleBlockQ5_1 *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                const float m = fp16_bits_to_f32(blks[b].m) * scale;
                uint32_t qh = 0;
                std::memcpy(&qh, blks[b].qh, 4);
                const uint8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                    const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh_0);
                    const int x1 = static_cast<int>((qs[j] >> 4)    | xh_1);
                    out[j]      = d * static_cast<float>(x0) + m;
                    out[j + 16] = d * static_cast<float>(x1) + m;
                }
            }
            return;
        }
        case DType::MXFP4: {
            const auto * blks = reinterpret_cast<const PleBlockMXFP4 *>(src);
            const int nb = hdim / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = e8m0_to_f32_half(blks[b].e) * scale;
                const uint8_t * qs = blks[b].qs;
                float * out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * static_cast<float>(kPleMXFP4[qs[j] & 0x0Fu]);
                    out[j + 16] = d * static_cast<float>(kPleMXFP4[qs[j] >> 4]);
                }
            }
            return;
        }
        case DType::Q4_K: {
            const auto * blks = reinterpret_cast<const PleBlockQ4_K *>(src);
            const int nb = hdim / 256;
            for (int b = 0; b < nb; ++b) {
                const float d    = fp16_bits_to_f32(blks[b].d) * scale;
                const float dmin = fp16_bits_to_f32(blks[b].dmin) * scale;
                const uint8_t * q = blks[b].qs;
                float * y = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    ple_get_scale_min_k4(is + 0, blks[b].scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    ple_get_scale_min_k4(is + 1, blks[b].scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) y[j + l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4)    - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case DType::Q5_K: {
            const auto * blks = reinterpret_cast<const PleBlockQ5_K *>(src);
            const int nb = hdim / 256;
            for (int b = 0; b < nb; ++b) {
                const float d    = fp16_bits_to_f32(blks[b].d) * scale;
                const float dmin = fp16_bits_to_f32(blks[b].dmin) * scale;
                const uint8_t * ql = blks[b].qs;
                const uint8_t * qh = blks[b].qh;
                float * y = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    ple_get_scale_min_k4(is + 0, blks[b].scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    ple_get_scale_min_k4(is + 1, blks[b].scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) {
                        y[j + l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        y[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case DType::Q6_K: {
            const auto * blks = reinterpret_cast<const PleBlockQ6_K *>(src);
            const int nb = hdim / 256;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(blks[b].d) * scale;
                const uint8_t * ql = blks[b].ql;
                const uint8_t * qh = blks[b].qh;
                const int8_t *  sc = blks[b].scales;
                float * y = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case DType::F16: {
            const auto * p = reinterpret_cast<const uint16_t *>(src);
            for (int k = 0; k < hdim; ++k) dst[k] = fp16_bits_to_f32(p[k]) * scale;
            return;
        }
        case DType::BF16: {
            const auto * p = reinterpret_cast<const uint16_t *>(src);
            for (int k = 0; k < hdim; ++k) dst[k] = bf16_bits_to_f32(p[k]) * scale;
            return;
        }
        case DType::F32: {
            const auto * p = reinterpret_cast<const float *>(src);
            for (int k = 0; k < hdim; ++k) dst[k] = p[k] * scale;
            return;
        }
        default:
            throw std::runtime_error("Qwen4Exp: unsupported PLE dtype in qwen4_dequant_ple_row");
    }
}

inline Qwen4ExpConfig parse_qwen4exp_config(const ShardedGguf & sg, int max_ctx, KvCacheType kv_type,
                                            Qwen4PleHostTable * out_ple = nullptr) {
    auto get_u64_vec = [&](const std::string & key) -> std::vector<uint64_t> {
        std::vector<uint64_t> out;
        if (!sg.has_kv(key)) return out;
        const auto & v = sg.kv(key);
        if (auto * a = std::get_if<std::vector<uint64_t>>(&v.data)) return *a;
        if (auto * a = std::get_if<std::vector<int64_t>>(&v.data)) {
            out.reserve(a->size());
            for (int64_t x : *a) out.push_back(static_cast<uint64_t>(x));
        }
        return out;
    };

    const std::string arch = sg.get_str("general.architecture", "qwen4exp");
    const std::string pfx  = arch + ".";

    Qwen4ExpConfig cfg;
    cfg.n_layers             = static_cast<int>(sg.get_u64(pfx + "block_count", 48));
    cfg.n_embd               = static_cast<int>(sg.get_u64(pfx + "embedding_length", 2560));
    cfg.n_head               = static_cast<int>(sg.get_u64(pfx + "attention.head_count", 24));
    cfg.n_head_kv            = static_cast<int>(sg.get_u64(pfx + "attention.head_count_kv", 2));
    cfg.head_dim             = static_cast<int>(sg.get_u64(pfx + "attention.key_length", 256));
    cfg.rope_dim             = static_cast<int>(sg.get_u64(pfx + "rope.dimension_count", 64));
    cfg.rope_freq_base       = static_cast<float>(sg.get_f64(pfx + "rope.freq_base", 10000000.0));
    cfg.rms_eps              = static_cast<float>(sg.get_f64(pfx + "attention.layer_norm_rms_epsilon", 1e-6));

    cfg.ssm_d_conv           = static_cast<int>(sg.get_u64(pfx + "ssm.conv_kernel", 4));
    cfg.ssm_d_state          = static_cast<int>(sg.get_u64(pfx + "ssm.state_size", 128));
    cfg.ssm_n_group          = static_cast<int>(sg.get_u64(pfx + "ssm.group_count", 16));
    cfg.ssm_dt_rank          = static_cast<int>(sg.get_u64(pfx + "ssm.time_step_rank", 48));
    cfg.ssm_d_inner          = static_cast<int>(sg.get_u64(pfx + "ssm.inner_size", 6144));
    cfg.full_attn_interval   = static_cast<int>(sg.get_u64(pfx + "full_attention_interval", 4));

    cfg.n_expert             = static_cast<int>(sg.get_u64(pfx + "expert_count", 512));
    cfg.n_expert_used        = static_cast<int>(sg.get_u64(pfx + "expert_used_count", 10));
    cfg.n_ff_exp             = static_cast<int>(sg.get_u64(pfx + "expert_feed_forward_length", 640));
    cfg.n_ff_shexp           = static_cast<int>(sg.get_u64(pfx + "expert_shared_feed_forward_length", 640));
    cfg.expert_weights_scale = static_cast<float>(sg.get_f64(pfx + "expert_weights_scale", 1.0));

    cfg.hc_mult              = static_cast<int>(sg.get_u64(pfx + "hyper_connection.count", 4));
    cfg.hc_low_rank          = static_cast<int>(sg.get_u64(pfx + "hyper_connection.low_rank", 320));

    cfg.idx_n_head           = static_cast<int>(sg.get_u64(pfx + "attention.indexer.head_count", 4));
    cfg.idx_head_dim         = static_cast<int>(sg.get_u64(pfx + "attention.indexer.key_length", 128));
    cfg.idx_top_k            = static_cast<int>(sg.get_u64(pfx + "attention.indexer.top_k", 2048));
    cfg.idx_kpool            = 4;
    const auto cr = get_u64_vec(pfx + "attention.compress_ratios");
    for (uint64_t r : cr) if (r > 0) { cfg.idx_kpool = static_cast<int>(r); break; }

    cfg.ple_ngram_size       = static_cast<int>(sg.get_u64(pfx + "ple.ngram_size", 3));
    cfg.ple_heads_per_ngram  = static_cast<int>(sg.get_u64(pfx + "ple.heads_per_ngram", 8));
    cfg.ple_n_heads          = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
    cfg.ple_head_dim         = static_cast<int>(sg.get_u64(pfx + "embedding_length_per_layer_input", 160));
    cfg.ple_conv_kernel      = static_cast<int>(sg.get_u64(pfx + "ple.conv_kernel", 4));
    cfg.ple_eos_token_id     = static_cast<int32_t>(sg.get_u64(pfx + "ple.eos_token_id", 248044));
    cfg.ple_multipliers      = get_u64_vec(pfx + "ple.layer_multipliers");
    cfg.ple_head_offsets     = get_u64_vec(pfx + "ple.head_offsets");
    cfg.ple_head_vocab_sizes = get_u64_vec(pfx + "ple.head_vocab_sizes");

    cfg.max_ctx              = max_ctx;
    cfg.kv_type              = kv_type;
    cfg.kv_q8_0              = (kv_type != KvCacheType::F16);

    auto emb_loc = sg.find_tensor("token_embd.weight");
    if (!emb_loc.info) throw std::runtime_error("token_embd.weight missing");
    cfg.n_vocab = static_cast<int>(emb_loc.info->ne[1]);

    if (out_ple != nullptr) {
        *out_ple = Qwen4PleHostTable{};
        auto ple_loc = sg.find_tensor("per_layer_token_embd.weight");
        if (ple_loc.info) {
            out_ple->dtype = ple_loc.info->dtype;
            const auto tr = dtype_traits(out_ple->dtype);
            if (!qwen4_ple_dtype_supported(out_ple->dtype) || tr.block_bytes == 0 ||
                (cfg.ple_head_dim % static_cast<int>(tr.block_elems)) != 0) {
                throw std::runtime_error(std::string("Qwen4Exp: unsupported per_layer_token_embd.weight dtype ") + tr.name);
            }
            out_ple->bytes     = static_cast<const uint8_t *>(ple_loc.data());
            out_ple->row_bytes = static_cast<size_t>(cfg.ple_head_dim / static_cast<int>(tr.block_elems)) * tr.block_bytes;
            auto ple_sc = sg.find_tensor("per_layer_token_embd.scale");
            if (ple_sc.info) {
                std::memcpy(&out_ple->scale, ple_sc.data(), sizeof(float));
            }
        }
    }

    cfg.is_recr.assign(static_cast<size_t>(cfg.n_layers), false);
    for (int il = 0; il < cfg.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        cfg.is_recr[static_cast<size_t>(il)] = (sg.find_tensor(p + "ssm_conv1d.weight").info != nullptr);
    }

    cfg.is_ple.assign(static_cast<size_t>(cfg.n_layers), false);
    const auto ple_layers = get_u64_vec(pfx + "ple.layers");
    for (uint64_t l : ple_layers) {
        if (l < static_cast<uint64_t>(cfg.n_layers)) cfg.is_ple[static_cast<size_t>(l)] = true;
    }

    return cfg;
}

inline void qwen4_compute_ple_host(
    const Qwen4ExpConfig & cfg,
    const Qwen4PleHostTable & ple,
    std::vector<int32_t> & token_history,
    const int32_t * tokens,
    const int32_t * positions,
    int T,
    std::vector<float> & out_emb) {

    if (!ple.valid()) return;
    const int n_gram   = cfg.ple_ngram_size;
    const int n_heads  = cfg.ple_n_heads;
    const int per_gram = cfg.ple_heads_per_ngram;
    const int hdim     = cfg.ple_head_dim;
    const int32_t eos  = cfg.ple_eos_token_id;
    const int emb_dim  = n_heads * hdim;

    out_emb.resize(static_cast<size_t>(T) * emb_dim);

    for (int i = 0; i < T; ++i) {
        const int p = positions[i];
        if (p >= 0 && p < static_cast<int>(token_history.size())) token_history[static_cast<size_t>(p)] = tokens[i];
    }

    int64_t ctx[8];
    for (int i = 0; i < T; ++i) {
        const int p = positions[i];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const int32_t t = (cut || p - s < 0 || p - s >= static_cast<int>(token_history.size()))
                ? -1 : token_history[static_cast<size_t>(p - s)];
            cut = cut || (t < 0) || (t == eos);
            ctx[s] = cut ? eos : t;
        }

        float * dst_tok = out_emb.data() + static_cast<size_t>(i) * emb_dim;
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_multipliers[static_cast<size_t>(j)];
            }
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h_i = base + g;
                const uint64_t row = (mixed % cfg.ple_head_vocab_sizes[static_cast<size_t>(h_i)])
                                   + cfg.ple_head_offsets[static_cast<size_t>(h_i)];
                const uint8_t * row_ptr = ple.bytes + row * ple.row_bytes;
                float * dst_h = dst_tok + static_cast<size_t>(h_i) * hdim;
                qwen4_dequant_ple_row(row_ptr, ple.dtype, hdim, ple.scale, dst_h);
            }
        }
    }
}

} // namespace rookery
