#pragma once

#include "core/model_interface.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rookery {

// Canonical per-sidecar memory injection identity for prefix-cache validation.
// Covers all 5 required invalidation axes:
//   1. Provider identity + Engram table content fingerprint (catches same-provider table swaps!)
//   2. Adapter fingerprint + .rkex/.rkim/manifest artifact identity
//   3. Hook set / target layer placement
//   4. Addressing / tokenizer configuration version
//   5. Runtime scale, gate_bias, delta_clip_ratio, and shuffle_salt
struct EngramMemoryKey {
    uint64_t provider_fingerprint          = 0;
    uint64_t table_content_fingerprint     = 0;
    uint64_t adapter_fingerprint           = 0;
    uint64_t artifact_identity_fingerprint = 0;
    uint64_t hook_layers_fingerprint       = 0;
    uint64_t addressing_fingerprint        = 0;
    uint64_t shuffle_salt                  = 0;
    float    scale                         = 0.0f;
    float    gate_bias                     = 0.0f;
    float    delta_clip_ratio              = 0.0f;

    static uint32_t canonical_f32_bits(float v) {
        if (v == 0.0f) v = 0.0f; // normalize -0.0f -> +0.0f
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }

    bool operator==(const EngramMemoryKey & o) const {
        return provider_fingerprint          == o.provider_fingerprint &&
               table_content_fingerprint     == o.table_content_fingerprint &&
               adapter_fingerprint           == o.adapter_fingerprint &&
               artifact_identity_fingerprint == o.artifact_identity_fingerprint &&
               hook_layers_fingerprint       == o.hook_layers_fingerprint &&
               addressing_fingerprint        == o.addressing_fingerprint &&
               shuffle_salt                  == o.shuffle_salt &&
               canonical_f32_bits(scale)            == canonical_f32_bits(o.scale) &&
               canonical_f32_bits(gate_bias)        == canonical_f32_bits(o.gate_bias) &&
               canonical_f32_bits(delta_clip_ratio) == canonical_f32_bits(o.delta_clip_ratio);
    }
    bool operator!=(const EngramMemoryKey & o) const { return !(*this == o); }
};

// Complete injection-affecting state identity for prefix/KV/recurrent/loop cache validity.
// Any change to Engram/Engram2 (provider, adapter, scale, gate_bias, delta_clip, shuffle_salt),
// ResidualMoEBank (path, scale), LoRA path, or reasoning-effort alpha invalidates cached prefix state.
struct MemoryStateKey {
    std::vector<EngramMemoryKey> engrams;
    std::string                  resmoe_path;
    float                        resmoe_scale           = 0.0f;
    std::string                  lora_path;
    float                        reasoning_effort_alpha = -1.0f;

    uint64_t fingerprint() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix_bytes = [&](const void * p, size_t n) {
            const auto * b = static_cast<const uint8_t *>(p);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(b[i]);
                h *= 1099511628211ULL;
            }
        };
        auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
        auto mix_f32 = [&](float v) {
            const uint32_t b = EngramMemoryKey::canonical_f32_bits(v);
            mix_bytes(&b, sizeof(b));
        };
        auto mix_str = [&](const std::string & s) {
            mix_u64(static_cast<uint64_t>(s.size()));
            if (!s.empty()) mix_bytes(s.data(), s.size());
        };

        mix_u64(static_cast<uint64_t>(engrams.size()));
        for (const auto & e : engrams) {
            mix_u64(e.provider_fingerprint);
            mix_u64(e.table_content_fingerprint);
            mix_u64(e.adapter_fingerprint);
            mix_u64(e.artifact_identity_fingerprint);
            mix_u64(e.hook_layers_fingerprint);
            mix_u64(e.addressing_fingerprint);
            mix_u64(e.shuffle_salt);
            mix_f32(e.scale);
            mix_f32(e.gate_bias);
            mix_f32(e.delta_clip_ratio);
        }
        mix_str(resmoe_path);
        mix_f32(resmoe_scale);
        mix_str(lora_path);
        mix_f32(reasoning_effort_alpha);
        return h;
    }

    bool operator==(const MemoryStateKey & o) const {
        return engrams == o.engrams &&
               resmoe_path == o.resmoe_path &&
               EngramMemoryKey::canonical_f32_bits(resmoe_scale) ==
                   EngramMemoryKey::canonical_f32_bits(o.resmoe_scale) &&
               lora_path == o.lora_path &&
               EngramMemoryKey::canonical_f32_bits(reasoning_effort_alpha) ==
                   EngramMemoryKey::canonical_f32_bits(o.reasoning_effort_alpha);
    }
    bool operator!=(const MemoryStateKey & o) const { return !(*this == o); }
};

// Server prefix-cache state & deterministic invalidation/rollback controller.
struct PrefixCacheState {
    std::vector<int32_t>         cached_tokens;
    std::vector<StateCheckpoint> checkpoints;
    bool                         has_memory_key     = false;
    MemoryStateKey               memory_key;
    uint64_t                     memory_fingerprint = 0;
    size_t                       mtp_kv_valid_len   = 0;
    int32_t                      mtp_last_next_tok  = -1;
    int                          engram_seq_id      = 0;

    struct ReusePlan {
        size_t                  common          = 0;
        size_t                  max_reuse       = 0;
        size_t                  reuse_pos       = 0;
        bool                    memory_mismatch = false;
        bool                    needs_reset     = false;
        const StateCheckpoint * restored_cp     = nullptr;
    };

    void invalidate() {
        cached_tokens.clear();
        checkpoints.clear();
        has_memory_key     = false;
        memory_key         = MemoryStateKey{};
        memory_fingerprint = 0;
        mtp_kv_valid_len   = 0;
        mtp_last_next_tok  = -1;
    }

    void prune_checkpoints_after(int pos) {
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(),
                           [pos](const StateCheckpoint & cp) { return cp.pos > pos; }),
            checkpoints.end());
    }

    void save_checkpoint(StateCheckpoint cp, size_t max_checkpoints = 32) {
        if (cp.pos <= 0) return;
        for (auto & existing : checkpoints) {
            if (existing.pos == cp.pos) {
                existing.payload = std::move(cp.payload);
                return;
            }
        }
        if (checkpoints.size() >= max_checkpoints && checkpoints.size() >= 3) {
            size_t drop_idx = 1;
            int min_gap = INT_MAX;
            for (size_t i = 1; i + 1 < checkpoints.size(); ++i) {
                const int gap = checkpoints[i + 1].pos - checkpoints[i - 1].pos;
                if (gap < min_gap) {
                    min_gap = gap;
                    drop_idx = i;
                }
            }
            checkpoints.erase(checkpoints.begin() + static_cast<ptrdiff_t>(drop_idx));
        }
        auto it = std::lower_bound(checkpoints.begin(), checkpoints.end(), cp.pos,
                                   [](const StateCheckpoint & a, int p) { return a.pos < p; });
        checkpoints.insert(it, std::move(cp));
    }

    // Plans prefix reuse for `prompt_ids` under `cur_mem`.
    // Enforces strict invalidation on any memory-state mismatch and prunes any checkpoints past `reuse_pos`.
    ReusePlan plan_reuse(const std::vector<int32_t> & prompt_ids,
                         const MemoryStateKey & cur_mem,
                         bool has_state_checkpoints,
                         int swa_safe_rollback_limit,
                         bool run_mtp) {
        ReusePlan plan;
        const uint64_t cur_fp = cur_mem.fingerprint();
        const bool memory_ok = has_memory_key &&
                               (memory_fingerprint == cur_fp) &&
                               (memory_key == cur_mem);
        if (!memory_ok) {
            plan.memory_mismatch = has_memory_key;
            plan.needs_reset     = true;
            invalidate();
            return plan;
        }

        if (!prompt_ids.empty()) {
            const size_t lim = std::min(cached_tokens.size(), prompt_ids.size());
            while (plan.common < lim && cached_tokens[plan.common] == prompt_ids[plan.common]) {
                ++plan.common;
            }
        }

        // Always run at least 1 token to produce fresh logits; for MTP, position p also depends on token[p+1].
        if (!prompt_ids.empty() && plan.common > 0) {
            plan.max_reuse = std::min(plan.common, prompt_ids.size() - 1);
            if (run_mtp) {
                const bool next_matches_mtp =
                    (plan.common == cached_tokens.size() && plan.common < prompt_ids.size() &&
                     mtp_last_next_tok >= 0 && prompt_ids[plan.common] == mtp_last_next_tok);
                const size_t mtp_lim = next_matches_mtp ? plan.common
                                                        : ((plan.common >= 2) ? (plan.common - 1) : 0);
                plan.max_reuse = std::min(plan.max_reuse, std::min(mtp_lim, mtp_kv_valid_len));
            }
        }

        const size_t cached_n = cached_tokens.size();
        auto swa_safe = [&](size_t target_pos) -> bool {
            if (swa_safe_rollback_limit < 0) return true;
            const size_t safe_lim = static_cast<size_t>(swa_safe_rollback_limit);
            return cached_n <= target_pos || (cached_n - target_pos) < safe_lim;
        };

        if (has_state_checkpoints) {
            const StateCheckpoint * best = nullptr;
            for (const auto & cp : checkpoints) {
                if (cp.pos > 0 &&
                    static_cast<size_t>(cp.pos) <= plan.max_reuse &&
                    swa_safe(static_cast<size_t>(cp.pos))) {
                    best = &cp;
                }
            }
            if (best != nullptr) {
                plan.reuse_pos   = static_cast<size_t>(best->pos);
                plan.restored_cp = best;
            } else {
                plan.reuse_pos   = 0;
                plan.needs_reset = true;
            }
            prune_checkpoints_after(static_cast<int>(plan.reuse_pos));
        } else if (swa_safe_rollback_limit >= 0) {
            if (plan.max_reuse > 0 && swa_safe(plan.max_reuse)) {
                plan.reuse_pos = plan.max_reuse;
            } else {
                plan.reuse_pos   = 0;
                plan.needs_reset = true;
            }
        } else {
            plan.reuse_pos   = plan.max_reuse;
            plan.needs_reset = (plan.reuse_pos == 0);
        }

        return plan;
    }

    void commit(std::vector<int32_t> tokens,
                const MemoryStateKey & cur_mem,
                size_t new_mtp_kv_valid_len,
                int32_t new_mtp_last_next_tok) {
        cached_tokens      = std::move(tokens);
        has_memory_key     = true;
        memory_key         = cur_mem;
        memory_fingerprint = cur_mem.fingerprint();
        mtp_kv_valid_len   = new_mtp_kv_valid_len;
        mtp_last_next_tok  = new_mtp_last_next_tok;
    }
};

} // namespace rookery
