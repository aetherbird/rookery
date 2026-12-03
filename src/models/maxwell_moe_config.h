#pragma once

#include "core/types.h"

#include <stdexcept>
#include <string>

namespace rookery {

struct MaxwellConfig {
    int   n_blocks             = 46;
    int   n_layers             = 45;
    int   n_dense_lead         = 3;
    int   n_nextn              = 1;
    int   n_embd               = 2048;
    int   n_ff_dense           = 6144;
    int   n_vocab              = 200704;
    int   n_head               = 32;
    int   n_head_kv            = 4;
    int   head_dim             = 128;
    int   n_expert             = 256;
    int   n_expert_used        = 12;
    int   n_expert_shared      = 1;
    int   n_ff_exp             = 512;
    int   n_ff_shexp           = 1024;
    bool  expert_weights_norm  = true;
    float expert_weights_scale = 1.0f;
    int   hc_mult              = 4;
    int   hc_sinkhorn_iters    = 20;
    float hc_eps               = 1e-6f;
    float rms_eps              = 1e-6f;
    float rope_freq_base       = 20000000.0f;
    int         max_ctx        = 4096;
    KvCacheType kv_type        = KvCacheType::Q8_0;
    // MSA block-sparse attention params
    int   idx_n_head           = 4;
    int   idx_head_dim         = 128;
    int   idx_top_k            = 16;
    int   idx_blk_size         = 128;
    int   idx_local_blks       = 8;
    int   idx_prefix_blks      = 8;
    int   idx_dense_prefix     = 16384;
};

template <typename GgufT>
inline MaxwellConfig parse_maxwell_config(const GgufT & gguf, int max_ctx, KvCacheType kv_type) {
    if (gguf.get_str("general.architecture") != "maxwell-moe") {
        throw std::runtime_error("Expected maxwell-moe GGUF, got: " + gguf.get_str("general.architecture"));
    }

    MaxwellConfig cfg;
    cfg.n_blocks             = static_cast<int>(gguf.get_u64("maxwell-moe.block_count", 46));
    cfg.n_nextn              = static_cast<int>(gguf.get_u64("maxwell-moe.nextn_predict_layers", 1));
    cfg.n_layers             = cfg.n_blocks - cfg.n_nextn;
    cfg.n_dense_lead         = static_cast<int>(gguf.get_u64("maxwell-moe.leading_dense_block_count", 3));
    cfg.n_embd               = static_cast<int>(gguf.get_u64("maxwell-moe.embedding_length", 2048));
    cfg.n_ff_dense           = static_cast<int>(gguf.get_u64("maxwell-moe.feed_forward_length", 6144));
    cfg.n_vocab              = static_cast<int>(gguf.get_u64("maxwell-moe.vocab_size", 200704));
    cfg.n_head               = static_cast<int>(gguf.get_u64("maxwell-moe.attention.head_count", 32));
    cfg.n_head_kv            = static_cast<int>(gguf.get_u64("maxwell-moe.attention.head_count_kv", 4));
    cfg.head_dim             = static_cast<int>(gguf.get_u64("maxwell-moe.attention.key_length", 128));
    cfg.n_expert             = static_cast<int>(gguf.get_u64("maxwell-moe.expert_count", 256));
    cfg.n_expert_used        = static_cast<int>(gguf.get_u64("maxwell-moe.expert_used_count", 12));
    cfg.n_expert_shared      = static_cast<int>(gguf.get_u64("maxwell-moe.expert_shared_count", 1));
    cfg.n_ff_exp             = static_cast<int>(gguf.get_u64("maxwell-moe.expert_feed_forward_length", 512));
    cfg.n_ff_shexp           = static_cast<int>(gguf.get_u64("maxwell-moe.expert_shared_feed_forward_length", 1024));
    cfg.expert_weights_norm  = gguf.get_bool("maxwell-moe.expert_weights_norm", true);
    cfg.expert_weights_scale = static_cast<float>(gguf.get_f64("maxwell-moe.expert_weights_scale", 1.0));
    cfg.hc_mult              = static_cast<int>(gguf.get_u64("maxwell-moe.hyper_connection.count", 4));
    cfg.hc_sinkhorn_iters    = static_cast<int>(gguf.get_u64("maxwell-moe.hyper_connection.sinkhorn_iterations", 20));
    cfg.hc_eps               = static_cast<float>(gguf.get_f64("maxwell-moe.hyper_connection.epsilon", 1e-6));
    cfg.rms_eps              = static_cast<float>(gguf.get_f64("maxwell-moe.attention.layer_norm_rms_epsilon", 1e-6));
    cfg.rope_freq_base       = static_cast<float>(gguf.get_f64("maxwell-moe.rope.freq_base", 20000000.0));
    cfg.max_ctx              = max_ctx;
    cfg.kv_type              = kv_type;
    cfg.idx_n_head           = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.head_count", 4));
    cfg.idx_head_dim         = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.key_length", 128));
    cfg.idx_top_k            = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.top_k", 16));
    cfg.idx_blk_size         = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.block_size", 128));
    cfg.idx_local_blks       = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.local_blocks", 8));
    cfg.idx_prefix_blks      = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.prefix_blocks", 8));
    cfg.idx_dense_prefix     = static_cast<int>(gguf.get_u64("maxwell-moe.attention.indexer.dense_prefix_tokens", 16384));
    return cfg;
}

} // namespace rookery
