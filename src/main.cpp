#include "core/device.h"
#include "core/model_interface.h"
#include "core/model_registry.h"
#include "core/prefix_cache.h"
#include "engram/engram_sidecar.h"
#include "gguf/reader.h"
#include "gguf/sharded.h"
#include "sampler/sampler.h"
#include "server/chat_template.h"
#include "tokenizer/bpe.h"

#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;

static std::vector<float> parse_csv_floats(const std::string & s) {
    std::vector<float> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stof(item));
    }
    return out;
}

static std::vector<int> parse_csv_ints(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

// Returns the largest prefix length <= max_len that does NOT split a multi-byte UTF-8 sequence.
static size_t utf8_safe_prefix_len(const std::string & s, size_t max_len) {
    size_t n = std::min(max_len, s.size());
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && (n - i) < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
    }
    if (i > 0) {
        unsigned char lead = static_cast<unsigned char>(s[i - 1]);
        size_t need = 1;
        if ((lead & 0xE0) == 0xC0)      need = 2;
        else if ((lead & 0xF0) == 0xE0) need = 3;
        else if ((lead & 0xF8) == 0xF0) need = 4;
        if (need > 1 && (n - (i - 1)) < need) {
            return i - 1;
        }
    }
    return n;
}

static std::string safe_json_dump(const json & j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

static std::vector<std::string> parse_stop_strings(const json & j) {
    std::vector<std::string> out;
    if (!j.contains("stop")) return out;
    const auto & s = j["stop"];
    if (s.is_string()) {
        auto v = s.get<std::string>();
        if (!v.empty()) out.push_back(std::move(v));
    } else if (s.is_array()) {
        for (const auto & item : s) {
            if (item.is_string()) {
                auto v = item.get<std::string>();
                if (!v.empty()) out.push_back(std::move(v));
            }
        }
    }
    return out;
}

static size_t find_earliest_stop(const std::string & s, const std::vector<std::string> & stops) {
    size_t best = std::string::npos;
    for (const auto & st : stops) {
        size_t pos = s.find(st);
        if (pos < best) best = pos;
    }
    return best;
}

struct ServerEngine {
    std::string                      arch;
    std::unique_ptr<rookery::IModel> model;
    rookery::ModelCapabilities       caps;
    rookery::PrefixCacheState        cache;

    size_t prefill_chunk() const {
        if (const char * env = std::getenv("ROOKERY_PREFILL_CHUNK")) {
            const int v = std::atoi(env);
            if (v >= 32 && v <= 4096) return static_cast<size_t>(v);
        }
        return caps.default_prefill_chunk;
    }

    void save_state_checkpoint(int pos) {
        if (!caps.has_state_checkpoints || pos <= 0) return;
        rookery::StateCheckpoint cp;
        model->save_checkpoint(cp, pos);
        cache.save_checkpoint(std::move(cp), caps.max_checkpoints);
    }
};

struct GenResult {
    std::vector<int32_t> tokens;
    bool   hit_max_tokens   = false;
    size_t reused_tokens    = 0;
    size_t prefilled_tokens = 0;
    double pp_ms            = 0.0;
    double tg_ms            = 0.0;
};

struct EngramRequestConfig {
    std::vector<rookery::EngramRuntimeParams> params;
    std::vector<uint64_t>                     shuffle_salts;
};

static EngramRequestConfig parse_engram_request(
    const json & j,
    const std::vector<rookery::EngramSidecar *> & engrams,
    const std::vector<uint64_t> & default_salts) {
    EngramRequestConfig cfg;
    cfg.params.reserve(engrams.size());
    cfg.shuffle_salts.reserve(engrams.size());
    for (size_t i = 0; i < engrams.size(); ++i) {
        rookery::EngramRuntimeParams ep = engrams[i] ? engrams[i]->default_params() : rookery::EngramRuntimeParams{};
        uint64_t salt = (i < default_salts.size()) ? default_salts[i] : 0;
        const char * k_sc = (i == 0) ? "engram_scale" : "engram_scale2";
        const char * k_gb = (i == 0) ? "engram_gate_bias" : "engram_gate_bias2";
        const char * k_dc = (i == 0) ? "engram_delta_clip" : "engram_delta_clip2";
        const char * k_ss = (i == 0) ? "engram_shuffle_salt" : "engram_shuffle_salt2";
        if (j.contains(k_sc) && j[k_sc].is_number()) ep.scale = j[k_sc].get<float>();
        if (j.contains(k_gb) && j[k_gb].is_number()) ep.gate_bias = j[k_gb].get<float>();
        if (j.contains(k_dc) && j[k_dc].is_number()) ep.delta_clip_ratio = j[k_dc].get<float>();
        if (j.contains(k_ss)) {
            if (j[k_ss].is_number_unsigned())      salt = j[k_ss].get<uint64_t>();
            else if (j[k_ss].is_number_integer())  salt = static_cast<uint64_t>(j[k_ss].get<int64_t>());
            else if (j[k_ss].is_string())          salt = std::strtoull(j[k_ss].get<std::string>().c_str(), nullptr, 0);
        }
        cfg.params.push_back(ep);
        cfg.shuffle_salts.push_back(salt);
    }
    return cfg;
}

static rookery::MemoryStateKey build_memory_state_key(
    const ServerEngine & engine,
    const std::vector<rookery::EngramSidecar *> & engrams,
    const EngramRequestConfig & erc) {
    rookery::MemoryStateKey key;
    key.engrams.reserve(engrams.size());
    for (size_t i = 0; i < engrams.size(); ++i) {
        rookery::EngramMemoryKey ek;
        if (engrams[i]) {
            ek.provider_fingerprint          = engrams[i]->table().fingerprint();
            ek.table_content_fingerprint     = engrams[i]->table().content_fingerprint();
            ek.adapter_fingerprint           = engrams[i]->adapter_fingerprint();
            ek.artifact_identity_fingerprint = engrams[i]->artifact_identity_fingerprint();
            ek.hook_layers_fingerprint       = engrams[i]->hook_layers_fingerprint();
            ek.addressing_fingerprint        = engrams[i]->table().addressing_fingerprint();
        }
        ek.shuffle_salt     = (i < erc.shuffle_salts.size()) ? erc.shuffle_salts[i] : 0;
        if (i < erc.params.size()) {
            ek.scale            = erc.params[i].scale;
            ek.gate_bias        = erc.params[i].gate_bias;
            ek.delta_clip_ratio = erc.params[i].delta_clip_ratio;
        }
        key.engrams.push_back(ek);
    }
    const auto rm = engine.model->resmoe_info();
    if (rm.active) {
        key.resmoe_path  = rm.path;
        key.resmoe_scale = rm.scale;
    }
    key.lora_path              = engine.model->lora_path();
    key.reasoning_effort_alpha = engine.model->reasoning_effort_alpha();
    return key;
}

static GenResult run_generation(
    ServerEngine & engine,
    const rookery::BpeTokenizer & tokenizer,
    const std::vector<rookery::EngramSidecar *> & engrams,
    const EngramRequestConfig & erc,
    const std::vector<int32_t> & prompt_ids,
    const rookery::SamplingParams & sp,
    int max_tokens,
    bool use_mtp,
    const std::function<bool(int32_t)> & on_token,
    const std::function<bool()> & on_prefill_progress = nullptr) {

    GenResult gr;
    const size_t chunk = engine.prefill_chunk();
    rookery::Sampler sampler(sp);
    const bool run_mtp = use_mtp && engine.caps.has_mtp && !prompt_ids.empty() &&
                         !sampler.has_penalties() &&
                         (sampler.is_greedy() || engine.caps.supports_sample_mtp);

    for (size_t ei = 0; ei < engrams.size(); ++ei) {
        if (engrams[ei] && ei < erc.shuffle_salts.size()) {
            engrams[ei]->set_shuffle_salt(erc.shuffle_salts[ei]);
        }
    }

    // Prompt Prefix Cache with deterministic MemoryStateKey invalidation across all memory/sidecar knobs.
    const auto mem_key = build_memory_state_key(engine, engrams, erc);
    const auto plan = engine.cache.plan_reuse(
        prompt_ids, mem_key, engine.caps.has_state_checkpoints,
        engine.model->swa_safe_rollback_limit(), run_mtp);

    if (plan.restored_cp != nullptr) {
        engine.model->restore_checkpoint(*plan.restored_cp);
    } else if (plan.needs_reset) {
        engine.model->reset_state();
    }

    const size_t reuse_pos = plan.reuse_pos;
    gr.reused_tokens    = reuse_pos;
    gr.prefilled_tokens = prompt_ids.size() - reuse_pos;

    // Sequence-state lifecycle for EngramSidecar: release evicted sequence state on cold start
    // (reuse_pos == 0) and assign a fresh seq_id; on valid prefix-cache reuse keep the active seq_id
    // (prepare_step rolls back EngramSeqState cleanly to reuse_pos).
    if (!engrams.empty() && reuse_pos == 0) {
        for (auto * sc : engrams) sc->release_sequence(engine.cache.engram_seq_id);
        engine.cache.engram_seq_id += 1;
    }
    const int cur_engram_seq_id = engine.cache.engram_seq_id;

    std::vector<int32_t> pos(prompt_ids.size());
    std::iota(pos.begin(), pos.end(), 0);

    std::vector<float> logits;
    const auto t_pp0 = std::chrono::steady_clock::now();
    size_t last_off = reuse_pos;
    for (size_t off = reuse_pos; off < prompt_ids.size(); off += chunk) {
        last_off = off;
        size_t len = std::min(chunk, prompt_ids.size() - off);
        std::vector<int32_t> pt(prompt_ids.begin() + static_cast<ptrdiff_t>(off),
                                prompt_ids.begin() + static_cast<ptrdiff_t>(off + len));
        std::vector<int32_t> pp(pos.begin() + static_cast<ptrdiff_t>(off),
                                pos.begin() + static_cast<ptrdiff_t>(off + len));
        for (size_t ei = 0; ei < engrams.size(); ++ei) {
            engrams[ei]->prepare_step(pt, static_cast<int>(off), erc.params[ei], cur_engram_seq_id);
        }
        engine.model->forward(pt, pp, logits, /*compute_logits=*/(off + len >= prompt_ids.size()));
        if (run_mtp && off + len < prompt_ids.size()) {
            std::vector<int32_t> next_t(len);
            for (size_t k = 0; k < len; ++k) next_t[k] = prompt_ids[off + k + 1];
            engine.model->mtp_prefill_chunk(next_t, pp);
        }
        if (engine.caps.has_state_checkpoints && off + len < prompt_ids.size() &&
            (((off + len) % 1024 == 0) || (off + len + chunk >= prompt_ids.size()))) {
            engine.save_state_checkpoint(static_cast<int>(off + len));
        }
        if (on_prefill_progress && !on_prefill_progress()) {
            const size_t done_pos = off + len;
            std::vector<int32_t> partial(prompt_ids.begin(), prompt_ids.begin() + static_cast<ptrdiff_t>(done_pos));
            const size_t mtp_len = (run_mtp && done_pos < prompt_ids.size())
                ? done_pos
                : std::min(engine.cache.mtp_kv_valid_len, reuse_pos);
            engine.cache.commit(std::move(partial), mem_key, mtp_len, -1);
            if (engine.caps.has_state_checkpoints) engine.save_state_checkpoint(static_cast<int>(done_pos));
            gr.pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
            return gr;
        }
    }
    if (engine.caps.has_state_checkpoints && !prompt_ids.empty()) {
        engine.save_state_checkpoint(static_cast<int>(prompt_ids.size()));
    }
    const auto t_pp1 = std::chrono::steady_clock::now();
    gr.pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

    std::vector<int32_t> processed_tokens = prompt_ids;
    int32_t cur_tok = sampler.sample(logits);
    int32_t cur_pos = static_cast<int32_t>(prompt_ids.size());
    bool mtp_ran_decode = false;

    const auto t_tg0 = std::chrono::steady_clock::now();
    if (!tokenizer.is_stop_token(cur_tok) && max_tokens > 0) {
        sampler.observe_token(cur_tok);
        gr.tokens.push_back(cur_tok);
        bool keep_going = !on_token || on_token(cur_tok);
        if (static_cast<int>(gr.tokens.size()) >= max_tokens) {
            gr.hit_max_tokens = true;
            keep_going = false;
        }

        if (keep_going && run_mtp) {
            mtp_ran_decode = true;
            const size_t last_len = prompt_ids.size() - last_off;
            std::vector<int32_t> next_t(last_len);
            std::vector<int32_t> last_p(last_len);
            for (size_t k = 0; k + 1 < last_len; ++k) {
                next_t[k] = prompt_ids[last_off + k + 1];
                last_p[k] = static_cast<int32_t>(last_off + k);
            }
            next_t[last_len - 1] = cur_tok;
            last_p[last_len - 1] = static_cast<int32_t>(prompt_ids.size() - 1);

            int32_t draft = 0;
            rookery::Sampler::SparseDist draft_q;
            if (sampler.is_greedy()) {
                draft = engine.model->mtp_prefill_chunk(next_t, last_p);
            } else {
                std::vector<float> mtp_logits;
                engine.model->mtp_prefill_chunk_logits(next_t, last_p, mtp_logits);
                draft_q = sampler.filtered_distribution(mtp_logits.data(), static_cast<int>(mtp_logits.size()));
                draft   = sampler.sample_dist(draft_q);
            }

            rookery::MtpStats ms{};
            size_t next_gen_ckpt = 128;
            while (static_cast<int>(gr.tokens.size()) < max_tokens && cur_pos + 2 < engine.caps.max_ctx) {
                if (engine.caps.has_state_checkpoints &&
                    (static_cast<int>(gr.tokens.size()) + 2 >= max_tokens || gr.tokens.size() >= next_gen_ckpt)) {
                    engine.save_state_checkpoint(cur_pos);
                    if (gr.tokens.size() >= next_gen_ckpt) next_gen_ckpt = gr.tokens.size() + 128;
                }
                for (size_t ei = 0; ei < engrams.size(); ++ei) {
                    engrams[ei]->prepare_step({cur_tok, draft}, cur_pos, erc.params[ei], cur_engram_seq_id);
                }
                const int32_t old_cur   = cur_tok;
                const int32_t old_draft = draft;
                const int32_t old_pos   = cur_pos;
                std::vector<int32_t> step_out;
                if (sampler.is_greedy()) {
                    engine.model->decode_mtp_greedy_step(cur_tok, draft, cur_pos, step_out, ms);
                } else {
                    engine.model->decode_mtp_sample_step(cur_tok, draft, draft_q, cur_pos, sampler, step_out, ms);
                }
                processed_tokens.push_back(old_cur);
                if (cur_pos == old_pos + 2 && !step_out.empty() && tokenizer.is_stop_token(step_out[0])) {
                    engine.model->rollback_mtp_1tok();
                    cur_pos = old_pos + 1;
                    cur_tok = step_out[0];
                    break;
                }
                if (cur_pos == old_pos + 2) processed_tokens.push_back(old_draft);
                bool stopped = false;
                for (int32_t tid : step_out) {
                    if (tokenizer.is_stop_token(tid)) { stopped = true; break; }
                    gr.tokens.push_back(tid);
                    if (on_token && !on_token(tid)) { stopped = true; break; }
                    if (static_cast<int>(gr.tokens.size()) >= max_tokens) {
                        gr.hit_max_tokens = true;
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
            }
        } else if (keep_going) {
            while (static_cast<int>(gr.tokens.size()) < max_tokens && cur_pos + 1 < engine.caps.max_ctx) {
                for (size_t ei = 0; ei < engrams.size(); ++ei) {
                    engrams[ei]->prepare_step({cur_tok}, cur_pos, erc.params[ei], cur_engram_seq_id);
                }
                const int32_t fed_tok = cur_tok;
                if (sampler.is_greedy()) {
                    cur_tok = engine.model->forward_decode_greedy(cur_tok, cur_pos++);
                } else {
                    engine.model->forward_decode_logits(cur_tok, cur_pos++, logits);
                    cur_tok = sampler.sample(logits);
                }
                processed_tokens.push_back(fed_tok);
                if (tokenizer.is_stop_token(cur_tok)) break;
                sampler.observe_token(cur_tok);
                gr.tokens.push_back(cur_tok);
                if (on_token && !on_token(cur_tok)) break;
                if (static_cast<int>(gr.tokens.size()) >= max_tokens) {
                    gr.hit_max_tokens = true;
                    break;
                }
            }
        }
    }
    const auto t_tg1 = std::chrono::steady_clock::now();
    gr.tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();

    const size_t new_mtp_len = run_mtp
        ? (mtp_ran_decode ? static_cast<size_t>(cur_pos) : last_off)
        : std::min(engine.cache.mtp_kv_valid_len, reuse_pos);
    const int32_t new_mtp_tok = (run_mtp && mtp_ran_decode) ? cur_tok : -1;
    engine.cache.commit(std::move(processed_tokens), mem_key, new_mtp_len, new_mtp_tok);
    if (engine.caps.has_state_checkpoints && cur_pos > static_cast<int32_t>(prompt_ids.size())) {
        engine.save_state_checkpoint(cur_pos);
    }

    const double pp_tps = (gr.pp_ms > 0.0) ? (gr.prefilled_tokens * 1000.0 / gr.pp_ms) : 0.0;
    const double tg_tps = (gr.tg_ms > 0.0) ? (gr.tokens.size() * 1000.0 / gr.tg_ms) : 0.0;
    std::printf("[req] prompt=%zu common=%zu max_reuse=%zu reused=%zu prefilled=%zu (%.1f ms, %.1f tok/s) | gen=%zu (%.1f ms, %.1f tok/s)%s\n",
                prompt_ids.size(), plan.common, plan.max_reuse, gr.reused_tokens, gr.prefilled_tokens,
                gr.pp_ms, pp_tps, gr.tokens.size(), gr.tg_ms, tg_tps,
                plan.memory_mismatch ? " [cache-invalidated: memory-state-change]" : "");
    std::fflush(stdout);
    return gr;
}

static std::string render_chat_prompt(
    rookery::ChatFamily family,
    const json & messages,
    const json & tools,
    bool enable_thinking,
    const std::string & reasoning_effort) {
    using CF = rookery::ChatFamily;
    switch (family) {
        case CF::Glm5:     return rookery::render_glm5_chat_prompt(messages, tools, enable_thinking, reasoning_effort);
        case CF::Inkling2: return rookery::render_inkling2_chat_prompt(messages, tools, enable_thinking, reasoning_effort);
        case CF::Bailing3: return rookery::render_bailing3_chat_prompt(messages, tools, enable_thinking);
        case CF::Gemma4:   return rookery::render_gemma4_chat_prompt(messages, tools, enable_thinking);
        case CF::Qwen2:    return rookery::render_qwen2_chat_prompt(messages, tools);
        case CF::Raon1:    return rookery::render_raon1_chat_prompt(messages, tools, enable_thinking);
        case CF::Qwen3:    return rookery::render_qwen3_chat_prompt(messages, tools, enable_thinking);
        case CF::Maxwell:  return rookery::render_maxwell_chat_prompt(messages, tools, enable_thinking);
    }
    return rookery::render_maxwell_chat_prompt(messages, tools, enable_thinking);
}

static auto parse_chat_output(rookery::ChatFamily family, const std::string & raw, bool in_think) {
    using CF = rookery::ChatFamily;
    if (family == CF::Glm5 || family == CF::Bailing3) return rookery::parse_glm5_output(raw, in_think);
    if (family == CF::Inkling2) return rookery::parse_inkling2_output(in_think ? raw : ("<|content_text|>" + raw));
    if (family == CF::Gemma4)   return rookery::parse_gemma4_output(raw, in_think);
    if (family == CF::Qwen2)    return rookery::parse_qwen2_output(raw);
    return rookery::parse_maxwell_output(raw, in_think);
}

int main(int argc, char ** argv) {
    rookery::ModelLoadOpts load_opts;
    std::string engram_path;
    std::string engram_adapter_path;
    float       engram_scale = -1.0f;
    float       engram_gate_bias = 0.0f;
    bool        engram_gate_bias_set = false;
    uint64_t    engram_shuffle_salt = 0;
    std::vector<int> engram_layers;
    std::string engram2_path;
    std::string engram2_adapter_path;
    float       engram2_scale = -1.0f;
    float       engram2_gate_bias = 0.0f;
    bool        engram2_gate_bias_set = false;
    uint64_t    engram2_shuffle_salt = 0;
    std::vector<int> engram2_layers;
    std::string host  = "127.0.0.1";
    int         port  = 8080;
    std::string alias;
    bool        kv_type_k_set = false;
    rookery::SamplingParams default_sampling;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };

        if (a == "-m" || a == "--model")            load_opts.model_path = next();
        else if (a == "--lora")                     load_opts.lora_path = next();
        else if (a == "--resmoe")                   load_opts.resmoe_path = next();
        else if (a == "--resmoe-scale")             load_opts.resmoe_scale = std::strtof(next().c_str(), nullptr);
        else if (a == "--engram")                   engram_path = next();
        else if (a == "--engram-adapter")           engram_adapter_path = next();
        else if (a == "--engram-scale")             engram_scale = std::strtof(next().c_str(), nullptr);
        else if (a == "--engram-gate-bias")         { engram_gate_bias = std::strtof(next().c_str(), nullptr); engram_gate_bias_set = true; }
        else if (a == "--engram-shuffle-salt")      engram_shuffle_salt = std::strtoull(next().c_str(), nullptr, 0);
        else if (a == "--engram-layers")            engram_layers = parse_csv_ints(next());
        else if (a == "--engram2")                  engram2_path = next();
        else if (a == "--engram-adapter2")          engram2_adapter_path = next();
        else if (a == "--engram-scale2")            engram2_scale = std::strtof(next().c_str(), nullptr);
        else if (a == "--engram-gate-bias2")        { engram2_gate_bias = std::strtof(next().c_str(), nullptr); engram2_gate_bias_set = true; }
        else if (a == "--engram-shuffle-salt2")     engram2_shuffle_salt = std::strtoull(next().c_str(), nullptr, 0);
        else if (a == "--engram-layers2")           engram2_layers = parse_csv_ints(next());
        else if (a == "--host")                     host = next();
        else if (a == "--port")                     port = std::atoi(next().c_str());
        else if (a == "--alias")                    alias = next();
        else if (a == "-c" || a == "--ctx-size")    load_opts.max_ctx = std::atoi(next().c_str());
        else if (a == "-t" || a == "--threads")     load_opts.n_threads = std::atoi(next().c_str());
        else if (a == "--cpu")                      load_opts.force_cpu = true;
        else if (a == "--tensor-split" || a == "-ts") load_opts.tensor_split = parse_csv_floats(next());
        else if (a == "--gpus")                     load_opts.gpu_ids = parse_csv_ints(next());
        else if (a == "--cache-type-k" || a == "-ctk") {
            load_opts.kv_type = rookery::parse_kv_cache_type(next());
            kv_type_k_set = true;
        } else if (a == "--cache-type-v" || a == "-ctv") {
            const auto vt = rookery::parse_kv_cache_type(next());
            if (!kv_type_k_set) load_opts.kv_type = vt;
        }
        else if (a == "--temp")                     default_sampling.temperature = std::strtof(next().c_str(), nullptr);
        else if (a == "--top-p")                    default_sampling.top_p = std::strtof(next().c_str(), nullptr);
        else if (a == "--top-k")                    default_sampling.top_k = std::atoi(next().c_str());
        else if (a == "--presence-penalty")         default_sampling.presence_penalty = std::strtof(next().c_str(), nullptr);
        else if (a == "--frequency-penalty")        default_sampling.frequency_penalty = std::strtof(next().c_str(), nullptr);
        else if (a == "--repeat-penalty" || a == "--repetition-penalty")
            default_sampling.repetition_penalty = std::strtof(next().c_str(), nullptr);
        else if (a == "--penalty-last-n" || a == "--repeat-last-n")
            default_sampling.penalty_last_n = std::atoi(next().c_str());
        else if (a == "--rope-scale")               load_opts.rope_scale = std::strtof(next().c_str(), nullptr);
        else if (a == "--no-mtp")                   load_opts.use_mtp = false;
        else if (a == "--mtp")                      load_opts.use_mtp = true;
        // Accepted drop-in llama-swap compatibility flags:
        else if (a == "-ngl" || a == "--n-gpu-layers" || a == "-np" || a == "--parallel" ||
                 a == "--flash-attn" || a == "-fa" || a == "--reasoning-format" || a == "--timeout" ||
                 a == "--spec-type" || a == "--spec-draft-n-max" || a == "-ot" || a == "-ub" || a == "-b") {
            (void) next();
        } else if (a == "--jinja" || a == "--no-mmproj" || a == "--no-warmup") {
            // no-arg flag
        }
    }

    if (load_opts.model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <model.gguf> [--host 127.0.0.1] [--port 8080] [--alias name] [-c 32768] [--tensor-split 11,12,12,10]\n", argv[0]);
        return 1;
    }

    auto topo = rookery::discover_topology();
    rookery::print_topology(topo);

    if (load_opts.gpu_ids.empty()) {
        const size_t n = load_opts.tensor_split.empty()
            ? topo.gpus.size()
            : std::min(load_opts.tensor_split.size(), topo.gpus.size());
        for (size_t i = 0; i < n; ++i) load_opts.gpu_ids.push_back(static_cast<int>(i));
    }

    std::atomic<bool> ready{false};
    std::mutex        infer_mu;

    httplib::Server svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_idle_interval(0, 100000);
    rookery::BpeTokenizer                 tokenizer;
    ServerEngine                          engine;
    rookery::EngramSidecar                engram_sidecar;
    rookery::EngramSidecar                engram_sidecar2;
    rookery::CompositeLayerHook           engram_composite;
    std::vector<rookery::EngramSidecar *> engram_ptrs;
    std::vector<uint64_t>                 engram_default_salts;
    std::string                           model_alias = alias;

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        if (!ready.load()) {
            res.status = 503;
            res.set_content(R"({"status":"loading model"})", "application/json");
            return;
        }
        json body = {{"status", "ok"}, {"arch", engine.arch}};
        auto describe_engram = [](const rookery::EngramSidecar * sc) -> json {
            return {
                {"provider_arch", sc->table().cfg().arch},
                {"provider_fingerprint", sc->table().fingerprint_hex()},
                {"rkad_version", sc->manifest().format_version},
                {"calibration", sc->manifest().calibration},
                {"default_scale", sc->default_params().scale},
                {"hooks", sc->num_hooks()}
            };
        };
        if (!engram_ptrs.empty()) {
            body["engram"] = describe_engram(engram_ptrs[0]);
            if (engram_ptrs.size() > 1) {
                body["engram2"] = describe_engram(engram_ptrs[1]);
            }
        }
        const auto rm = engine.model->resmoe_info();
        if (rm.active) {
            body["resmoe"] = {
                {"path", rm.path},
                {"layers", rm.layers},
                {"n_expert", rm.n_expert},
                {"k_used", rm.k_used},
                {"ff", rm.ff},
                {"scale", rm.scale}
            };
        }
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        json body = {
            {"object", "list"},
            {"data", json::array({{
                {"id", model_alias},
                {"object", "model"},
                {"owned_by", "rookery"}
            }})}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
        try {
            auto j = json::parse(req.body);
            auto ids = tokenizer.encode(j.value("content", ""), j.value("add_special", tokenizer.add_bos_default()), true);
            res.set_content(json({{"tokens", ids}}).dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/v1/completions", [&](const httplib::Request & req, httplib::Response & res) {
        if (!ready.load()) {
            res.status = 503;
            res.set_content(R"({"error":"model loading"})", "application/json");
            return;
        }
        try {
            const auto j = json::parse(req.body);
            const std::string prompt_str = (j.contains("prompt") && j["prompt"].is_string()) ? j["prompt"].get<std::string>() : "";
            const int max_tokens = (j.contains("max_tokens") && j["max_tokens"].is_number_integer()) ? j["max_tokens"].get<int>() : 256;
            rookery::SamplingParams sp = default_sampling;
            sp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            if (j.contains("temperature") && j["temperature"].is_number()) sp.temperature = j["temperature"].get<float>();
            if (j.contains("top_p") && j["top_p"].is_number())             sp.top_p = j["top_p"].get<float>();
            if (j.contains("top_k") && j["top_k"].is_number())             sp.top_k = j["top_k"].get<int>();
            if (j.contains("seed") && j["seed"].is_number_integer())       sp.seed = j["seed"].get<uint64_t>();
            if (j.contains("presence_penalty") && j["presence_penalty"].is_number())
                sp.presence_penalty = j["presence_penalty"].get<float>();
            if (j.contains("frequency_penalty") && j["frequency_penalty"].is_number())
                sp.frequency_penalty = j["frequency_penalty"].get<float>();
            if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number())
                sp.repetition_penalty = j["repetition_penalty"].get<float>();
            else if (j.contains("repeat_penalty") && j["repeat_penalty"].is_number())
                sp.repetition_penalty = j["repeat_penalty"].get<float>();
            if (j.contains("penalty_last_n") && j["penalty_last_n"].is_number_integer())
                sp.penalty_last_n = j["penalty_last_n"].get<int>();
            else if (j.contains("repeat_last_n") && j["repeat_last_n"].is_number_integer())
                sp.penalty_last_n = j["repeat_last_n"].get<int>();

            const auto prompt_ids = tokenizer.encode(prompt_str, tokenizer.add_bos_default(), true);
            const auto stop_strs  = parse_stop_strings(j);
            const auto erc        = parse_engram_request(j, engram_ptrs, engram_default_salts);
            std::string acc_text;
            std::lock_guard<std::mutex> lock(infer_mu);
            auto gr = run_generation(engine, tokenizer, engram_ptrs, erc, prompt_ids, sp, max_tokens, load_opts.use_mtp,
                stop_strs.empty() ? std::function<bool(int32_t)>(nullptr) : std::function<bool(int32_t)>([&](int32_t tid) -> bool {
                    acc_text += tokenizer.decode_token(tid);
                    return find_earliest_stop(acc_text, stop_strs) == std::string::npos;
                }));

            std::string text = stop_strs.empty() ? tokenizer.decode(gr.tokens, false) : acc_text;
            if (!stop_strs.empty()) {
                size_t sp_pos = find_earliest_stop(text, stop_strs);
                if (sp_pos != std::string::npos) text.resize(sp_pos);
            }
            const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            json out = {
                {"id", "cmpl-rookery"},
                {"object", "text_completion"},
                {"created", now_s},
                {"model", model_alias},
                {"choices", json::array({{
                    {"index", 0},
                    {"text", text},
                    {"finish_reason", gr.hit_max_tokens ? "length" : "stop"}
                }})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gr.tokens.size()},
                    {"total_tokens", prompt_ids.size() + gr.tokens.size()},
                    {"prompt_tokens_details", {{"cached_tokens", gr.reused_tokens}}}
                }},
                {"timings", {
                    {"cache_n", gr.reused_tokens},
                    {"prompt_n", gr.prefilled_tokens},
                    {"prompt_ms", gr.pp_ms},
                    {"prompt_per_second", gr.pp_ms > 0 ? gr.prefilled_tokens * 1000.0 / gr.pp_ms : 0.0},
                    {"predicted_n", gr.tokens.size()},
                    {"predicted_ms", gr.tg_ms},
                    {"predicted_per_second", gr.tg_ms > 0 ? gr.tokens.size() * 1000.0 / gr.tg_ms : 0.0}
                }}
            };
            res.set_content(safe_json_dump(out), "application/json");
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        if (!ready.load()) {
            res.status = 503;
            res.set_content(R"({"error":"model loading"})", "application/json");
            return;
        }
        try {
            const auto j = json::parse(req.body);
            const bool stream = (j.contains("stream") && j["stream"].is_boolean()) ? j["stream"].get<bool>() : false;
            int max_tokens = engine.caps.max_ctx;
            if (j.contains("max_tokens") && j["max_tokens"].is_number_integer()) {
                const int req_mt = j["max_tokens"].get<int>();
                if (req_mt > 0) max_tokens = req_mt;
            } else if (j.contains("max_completion_tokens") && j["max_completion_tokens"].is_number_integer()) {
                const int req_mt = j["max_completion_tokens"].get<int>();
                if (req_mt > 0) max_tokens = req_mt;
            }
            bool enable_thinking = engine.caps.enable_thinking_default;
            std::string reasoning_effort = engine.caps.default_reasoning_effort;
            if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
                reasoning_effort = j["reasoning_effort"].get<std::string>();
            }
            if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
                if (j["chat_template_kwargs"].contains("enable_thinking") && j["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
                    enable_thinking = j["chat_template_kwargs"]["enable_thinking"].get<bool>();
                }
                if (j["chat_template_kwargs"].contains("reasoning_effort") && j["chat_template_kwargs"]["reasoning_effort"].is_string()) {
                    reasoning_effort = j["chat_template_kwargs"]["reasoning_effort"].get<std::string>();
                }
            }
            if (engine.caps.chat_family == rookery::ChatFamily::Raon1) {
                if (reasoning_effort == "none") enable_thinking = false;
                else if (!enable_thinking)      reasoning_effort = "none";
            }

            rookery::SamplingParams sp = default_sampling;
            sp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            if (j.contains("temperature") && j["temperature"].is_number()) sp.temperature = j["temperature"].get<float>();
            if (j.contains("top_p") && j["top_p"].is_number())             sp.top_p = j["top_p"].get<float>();
            if (j.contains("top_k") && j["top_k"].is_number())             sp.top_k = j["top_k"].get<int>();
            if (j.contains("seed") && j["seed"].is_number_integer())       sp.seed = j["seed"].get<uint64_t>();
            if (j.contains("presence_penalty") && j["presence_penalty"].is_number())
                sp.presence_penalty = j["presence_penalty"].get<float>();
            if (j.contains("frequency_penalty") && j["frequency_penalty"].is_number())
                sp.frequency_penalty = j["frequency_penalty"].get<float>();
            if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number())
                sp.repetition_penalty = j["repetition_penalty"].get<float>();
            else if (j.contains("repeat_penalty") && j["repeat_penalty"].is_number())
                sp.repetition_penalty = j["repeat_penalty"].get<float>();
            if (j.contains("penalty_last_n") && j["penalty_last_n"].is_number_integer())
                sp.penalty_last_n = j["penalty_last_n"].get<int>();
            else if (j.contains("repeat_last_n") && j["repeat_last_n"].is_number_integer())
                sp.penalty_last_n = j["repeat_last_n"].get<int>();

            const json tools = j.contains("tools") ? j["tools"] : json::array();
            const auto stop_strs = parse_stop_strings(j);
            const std::string prompt_str = render_chat_prompt(
                engine.caps.chat_family, j.at("messages"), tools, enable_thinking, reasoning_effort);
            const auto prompt_ids = tokenizer.encode(prompt_str, tokenizer.add_bos_default(), true);
            const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const auto erc = parse_engram_request(j, engram_ptrs, engram_default_salts);

            if (!stream) {
                std::lock_guard<std::mutex> lock(infer_mu);
                engine.model->set_reasoning_effort(reasoning_effort);
                std::string acc_raw;
                int gen_step_cnt = 0;
                auto gr = run_generation(engine, tokenizer, engram_ptrs, erc, prompt_ids, sp, max_tokens, load_opts.use_mtp,
                    [&](int32_t tid) -> bool {
                        if ((++gen_step_cnt & 15) == 0 && req.is_connection_closed()) {
                            return false;
                        }
                        if (!stop_strs.empty()) {
                            acc_raw += tokenizer.decode_token(tid);
                            return find_earliest_stop(acc_raw, stop_strs) == std::string::npos;
                        }
                        return true;
                    },
                    [&]() -> bool {
                        return !req.is_connection_closed();
                    });

                std::string raw_text = stop_strs.empty() ? tokenizer.decode(gr.tokens, false) : acc_raw;
                if (!stop_strs.empty()) {
                    size_t sp_pos = find_earliest_stop(raw_text, stop_strs);
                    if (sp_pos != std::string::npos) raw_text.resize(sp_pos);
                }
                auto parsed = parse_chat_output(engine.caps.chat_family, raw_text, enable_thinking);
                std::string finish = !parsed.tool_calls.empty() ? "tool_calls"
                                   : (gr.hit_max_tokens ? "length" : "stop");

                json msg = {{"role", "assistant"}, {"content", parsed.content}};
                if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
                if (!parsed.tool_calls.empty())        msg["tool_calls"]        = parsed.tool_calls;

                json out = {
                    {"id", "chatcmpl-rookery"},
                    {"object", "chat.completion"},
                    {"created", now_s},
                    {"model", model_alias},
                    {"choices", json::array({{
                        {"index", 0},
                        {"message", msg},
                        {"finish_reason", finish}
                    }})},
                    {"usage", {
                        {"prompt_tokens", prompt_ids.size()},
                        {"completion_tokens", gr.tokens.size()},
                        {"total_tokens", prompt_ids.size() + gr.tokens.size()},
                        {"prompt_tokens_details", {{"cached_tokens", gr.reused_tokens}}}
                    }},
                    {"timings", {
                        {"cache_n", gr.reused_tokens},
                        {"prompt_n", gr.prefilled_tokens},
                        {"prompt_ms", gr.pp_ms},
                        {"prompt_per_second", gr.pp_ms > 0 ? gr.prefilled_tokens * 1000.0 / gr.pp_ms : 0.0},
                        {"predicted_n", gr.tokens.size()},
                        {"predicted_ms", gr.tg_ms},
                        {"predicted_per_second", gr.tg_ms > 0 ? gr.tokens.size() * 1000.0 / gr.tg_ms : 0.0}
                    }}
                };
                res.set_content(safe_json_dump(out), "application/json");
            } else {
                res.set_header("Cache-Control", "no-cache");
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [&, prompt_ids, sp, max_tokens, enable_thinking, reasoning_effort, now_s, stop_strs, erc](size_t, httplib::DataSink & sink) -> bool {
                        try {
                            std::lock_guard<std::mutex> lock(infer_mu);
                            engine.model->set_reasoning_effort(reasoning_effort);

                            auto send_chunk = [&](const json & delta, const json & finish_r) -> bool {
                                json ch = {
                                    {"id", "chatcmpl-rookery"},
                                    {"object", "chat.completion.chunk"},
                                    {"created", now_s},
                                    {"model", model_alias},
                                    {"choices", json::array({{
                                        {"index", 0},
                                        {"delta", delta},
                                        {"finish_reason", finish_r}
                                    }})}
                                };
                                std::string s = "data: " + safe_json_dump(ch) + "\n\n";
                                return sink.write(s.data(), s.size());
                            };

                            if (!send_chunk({{"role", "assistant"}}, nullptr)) { sink.done(); return true; }

                            const auto fam = engine.caps.chat_family;
                            bool in_think = enable_thinking;
                            bool in_tool  = false;
                            bool has_tools = false;
                            bool hit_stop_str = false;
                            int  ink_state = enable_thinking ? 0 : 2;
                            int  ink_tool_idx = 0;
                            rookery::Gemma4StreamSplitter gemma4_splitter(enable_thinking);
                            size_t max_stop_len = 0;
                            for (const auto & st : stop_strs) max_stop_len = std::max(max_stop_len, st.size());
                            std::string pending;

                            auto flush_stream = [&](bool is_final) -> bool {
                                if (fam == rookery::ChatFamily::Inkling2) {
                                    static const std::string kThink = "<|content_thinking|>";
                                    static const std::string kText  = "<|content_text|>";
                                    static const std::string kTool  = "<|content_invoke_tool_json|>";
                                    static const std::string kEnd   = "<|end_message|>";
                                    while (true) {
                                        if (ink_state == 0) {
                                            size_t p_th = pending.find(kThink);
                                            size_t p_tx = pending.find(kText);
                                            size_t p_tl = pending.find(kTool);
                                            size_t p_min = std::min(p_th, std::min(p_tx, p_tl));
                                            if (p_min != std::string::npos) {
                                                if (p_min == p_th) { pending.erase(0, p_min + kThink.size()); ink_state = 1; }
                                                else if (p_min == p_tx) { pending.erase(0, p_min + kText.size()); ink_state = 2; }
                                                else { pending.erase(0, p_min + kTool.size()); ink_state = 3; }
                                                continue;
                                            }
                                            if (!is_final && !sink.is_writable()) return false;
                                            return true;
                                        }
                                        if (ink_state == 1 || ink_state == 2) {
                                            if (ink_state == 2 && !stop_strs.empty()) {
                                                size_t sp_pos = find_earliest_stop(pending, stop_strs);
                                                if (sp_pos != std::string::npos) {
                                                    std::string chunk_s = pending.substr(0, sp_pos);
                                                    pending.clear();
                                                    hit_stop_str = true;
                                                    if (!chunk_s.empty() && !send_chunk({{"content", chunk_s}}, nullptr)) return false;
                                                    return false;
                                                }
                                            }
                                            size_t ep_pos = pending.find(kEnd);
                                            const char * field = (ink_state == 1) ? "reasoning_content" : "content";
                                            if (ep_pos != std::string::npos) {
                                                std::string seg = pending.substr(0, ep_pos);
                                                pending.erase(0, ep_pos + kEnd.size());
                                                ink_state = 0;
                                                if (!seg.empty() && !send_chunk({{field, seg}}, nullptr)) return false;
                                                continue;
                                            }
                                            if (is_final) {
                                                if (!pending.empty() && !send_chunk({{field, pending}}, nullptr)) return false;
                                                pending.clear();
                                                return !hit_stop_str;
                                            }
                                            const size_t hold = std::max<size_t>(kEnd.size(), max_stop_len);
                                            if (pending.size() > hold) {
                                                size_t n = utf8_safe_prefix_len(pending, pending.size() - hold);
                                                if (n > 0) {
                                                    if (!send_chunk({{field, pending.substr(0, n)}}, nullptr)) return false;
                                                    pending.erase(0, n);
                                                }
                                            }
                                            return true;
                                        }
                                        if (ink_state == 3) {
                                            size_t ep_pos = pending.find(kEnd);
                                            if (ep_pos != std::string::npos || is_final) {
                                                std::string body = (ep_pos != std::string::npos) ? pending.substr(0, ep_pos) : pending;
                                                if (ep_pos != std::string::npos) pending.erase(0, ep_pos + kEnd.size());
                                                else pending.clear();
                                                ink_state = 0;
                                                try {
                                                    json tj = json::parse(body);
                                                    std::string fname = tj.value("name", "");
                                                    json args = tj.contains("args") ? tj["args"] : (tj.contains("arguments") ? tj["arguments"] : json::object());
                                                    std::string args_s = args.is_string() ? args.get<std::string>() : args.dump();
                                                    has_tools = true;
                                                    json tc = {
                                                        {"index", ink_tool_idx++},
                                                        {"id", rookery::next_tool_call_id()},
                                                        {"type", "function"},
                                                        {"function", {{"name", fname}, {"arguments", args_s}}}
                                                    };
                                                    if (!send_chunk({{"tool_calls", json::array({tc})}}, nullptr)) return false;
                                                } catch (...) {}
                                                if (ep_pos != std::string::npos) continue;
                                            }
                                            if (!is_final && !sink.is_writable()) return false;
                                            return true;
                                        }
                                    }
                                }
                                if (!stop_strs.empty() && !in_tool) {
                                    size_t sp_pos = find_earliest_stop(pending, stop_strs);
                                    if (sp_pos != std::string::npos) {
                                        pending.resize(sp_pos);
                                        hit_stop_str = true;
                                        is_final = true;
                                    }
                                }
                                if (fam == rookery::ChatFamily::Gemma4) {
                                    const bool ok = gemma4_splitter.flush(
                                        pending, is_final, max_stop_len,
                                        [&](const char * field, const std::string & s) -> bool {
                                            return send_chunk({{field, s}}, nullptr);
                                        },
                                        [&](const json & tc) -> bool {
                                            has_tools = true;
                                            return send_chunk({{"tool_calls", json::array({tc})}}, nullptr);
                                        },
                                        utf8_safe_prefix_len);
                                    return ok && !hit_stop_str;
                                }
                                if (in_think) {
                                    const char * end_tag = "</think>";
                                    const size_t end_len = 8;
                                    size_t end_t = pending.find(end_tag);
                                    size_t tc_t  = pending.find("<tool_call>");
                                    const size_t hold = std::max<size_t>(11, max_stop_len);
                                    if (end_t != std::string::npos && (tc_t == std::string::npos || end_t < tc_t)) {
                                        std::string r = pending.substr(0, end_t);
                                        if (!r.empty() && !send_chunk({{"reasoning_content", r}}, nullptr)) return false;
                                        pending.erase(0, end_t + end_len);
                                        if (fam != rookery::ChatFamily::Glm5 && fam != rookery::ChatFamily::Bailing3) {
                                            while (!pending.empty() && pending.front() == '\n') pending.erase(pending.begin());
                                        }
                                        in_think = false;
                                    } else if (tc_t != std::string::npos) {
                                        if (tc_t > 0 && !send_chunk({{"reasoning_content", pending.substr(0, tc_t)}}, nullptr)) return false;
                                        pending.erase(0, tc_t);
                                        in_think = false;
                                        in_tool  = true;
                                    } else if (is_final) {
                                        if (!pending.empty() && !send_chunk({{"reasoning_content", pending}}, nullptr)) return false;
                                        pending.clear();
                                        return !hit_stop_str;
                                    } else if (pending.size() > hold) {
                                        size_t n = utf8_safe_prefix_len(pending, pending.size() - hold);
                                        if (n > 0) {
                                            if (!send_chunk({{"reasoning_content", pending.substr(0, n)}}, nullptr)) return false;
                                            pending.erase(0, n);
                                        }
                                        return true;
                                    }
                                }
                                if (!in_think && !in_tool) {
                                    size_t tc = pending.find("<tool_call>");
                                    const size_t hold = std::max<size_t>(11, max_stop_len);
                                    if (tc != std::string::npos) {
                                        if (tc > 0 && !send_chunk({{"content", pending.substr(0, tc)}}, nullptr)) return false;
                                        pending.erase(0, tc);
                                        in_tool = true;
                                    } else if (is_final) {
                                        if (!pending.empty() && !send_chunk({{"content", pending}}, nullptr)) return false;
                                        pending.clear();
                                        return !hit_stop_str;
                                    } else if (pending.size() > hold) {
                                        size_t n = utf8_safe_prefix_len(pending, pending.size() - hold);
                                        if (n > 0) {
                                            if (!send_chunk({{"content", pending.substr(0, n)}}, nullptr)) return false;
                                            pending.erase(0, n);
                                        }
                                    }
                                }
                                if (in_tool && !is_final && !sink.is_writable()) return false;
                                return !hit_stop_str;
                            };

                            auto gr = run_generation(engine, tokenizer, engram_ptrs, erc, prompt_ids, sp, max_tokens, load_opts.use_mtp,
                                [&](int32_t tid) -> bool {
                                    if (!sink.is_writable()) return false;
                                    pending += tokenizer.decode_token(tid);
                                    return flush_stream(false);
                                },
                                [&]() -> bool {
                                    if (!sink.is_writable()) return false;
                                    static const char kPing[] = ": keepalive\n\n";
                                    return sink.write(kPing, sizeof(kPing) - 1);
                                });

                            flush_stream(true);
                            if (in_tool && !pending.empty()) {
                                auto parsed = parse_chat_output(fam, pending, false);
                                if (!parsed.tool_calls.empty()) {
                                    has_tools = true;
                                    json indexed = json::array();
                                    for (size_t ti = 0; ti < parsed.tool_calls.size(); ++ti) {
                                        json tc = parsed.tool_calls[ti];
                                        tc["index"] = static_cast<int>(ti);
                                        indexed.push_back(std::move(tc));
                                    }
                                    send_chunk({{"tool_calls", indexed}}, nullptr);
                                }
                            }

                            std::string finish = has_tools ? "tool_calls" : (gr.hit_max_tokens ? "length" : "stop");
                            json final_ch = {
                                {"id", "chatcmpl-rookery"},
                                {"object", "chat.completion.chunk"},
                                {"created", now_s},
                                {"model", model_alias},
                                {"choices", json::array({{
                                    {"index", 0},
                                    {"delta", json::object()},
                                    {"finish_reason", finish}
                                }})},
                                {"usage", {
                                    {"prompt_tokens", prompt_ids.size()},
                                    {"completion_tokens", gr.tokens.size()},
                                    {"total_tokens", prompt_ids.size() + gr.tokens.size()},
                                    {"prompt_tokens_details", {{"cached_tokens", gr.reused_tokens}}}
                                }},
                                {"timings", {
                                    {"cache_n", gr.reused_tokens},
                                    {"prompt_n", gr.prefilled_tokens},
                                    {"prompt_ms", gr.pp_ms},
                                    {"prompt_per_second", gr.pp_ms > 0 ? gr.prefilled_tokens * 1000.0 / gr.pp_ms : 0.0},
                                    {"predicted_n", gr.tokens.size()},
                                    {"predicted_ms", gr.tg_ms},
                                    {"predicted_per_second", gr.tg_ms > 0 ? gr.tokens.size() * 1000.0 / gr.tg_ms : 0.0}
                                }}
                            };
                            std::string fs = "data: " + safe_json_dump(final_ch) + "\n\n";
                            sink.write(fs.data(), fs.size());
                            static const char kDone[] = "data: [DONE]\n\n";
                            sink.write(kDone, sizeof(kDone) - 1);
                            sink.done();
                        } catch (const std::exception & e) {
                            std::fprintf(stderr, "[sse error] %s\n", e.what());
                            std::fflush(stderr);
                            sink.done();
                        }
                        return true;
                    });
            }
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    {
        auto sg = rookery::ShardedGguf::open(load_opts.model_path);
        load_opts.arch = sg.get_str("general.architecture");
        if (model_alias.empty()) model_alias = sg.get_str("general.name", "rookery-model");
        tokenizer.load(sg.meta());
    }

    engine.arch  = load_opts.arch;
    engine.model = rookery::create_model(load_opts);
    engine.caps  = engine.model->caps();
    for (const auto & st : engine.model->extra_stop_tokens()) {
        tokenizer.add_stop_token(st);
    }

    const int engram_max_batch = std::max<int>(512, static_cast<int>(engine.prefill_chunk()));
    if (!engram_path.empty()) {
        const float eff_scale = (engram_scale >= 0.0f) ? engram_scale : (engram_adapter_path.empty() ? 0.0f : 1.0f);
        engram_sidecar.init(engram_path, &tokenizer, engine.model->layer_devices(),
                            engine.caps.n_embd, engine.caps.hc_mult,
                            engram_max_batch, engram_adapter_path, eff_scale, engram_layers, engine.arch);
        if (engram_gate_bias_set) engram_sidecar.set_gate_bias(engram_gate_bias);
        if (engram_shuffle_salt != 0) engram_sidecar.set_shuffle_salt(engram_shuffle_salt);
        engram_ptrs.push_back(&engram_sidecar);
        engram_default_salts.push_back(engram_shuffle_salt);
    }
    if (!engram2_path.empty()) {
        const float eff_scale2 = (engram2_scale >= 0.0f) ? engram2_scale : (engram2_adapter_path.empty() ? 0.0f : 1.0f);
        engram_sidecar2.init(engram2_path, &tokenizer, engine.model->layer_devices(),
                             engine.caps.n_embd, engine.caps.hc_mult,
                             engram_max_batch, engram2_adapter_path, eff_scale2, engram2_layers, engine.arch);
        if (engram2_gate_bias_set) engram_sidecar2.set_gate_bias(engram2_gate_bias);
        if (engram2_shuffle_salt != 0) engram_sidecar2.set_shuffle_salt(engram2_shuffle_salt);
        engram_ptrs.push_back(&engram_sidecar2);
        engram_default_salts.push_back(engram2_shuffle_salt);
    }
    if (engram_ptrs.size() == 1) {
        engine.model->set_layer_hook(engram_ptrs[0]);
    } else if (engram_ptrs.size() > 1) {
        for (auto * sc : engram_ptrs) engram_composite.add(sc);
        engine.model->set_layer_hook(&engram_composite);
    }
    engine.model->warmup_decode_graphs();
    ready.store(true);

    std::string engram_summary = "off";
    if (engram_ptrs.size() == 1) {
        engram_summary = engram_ptrs[0]->table().cfg().arch;
    } else if (engram_ptrs.size() > 1) {
        engram_summary = engram_ptrs[0]->table().cfg().arch + "+" + engram_ptrs[1]->table().cfg().arch;
    }
    std::printf("rookery-server listening on http://%s:%d (arch=%s, alias=%s, ctx=%d, mtp=%s, engram=%s)\n",
                host.c_str(), port, engine.arch.c_str(), model_alias.c_str(), load_opts.max_ctx,
                (load_opts.use_mtp && engine.caps.has_mtp) ? "on" : "off",
                engram_summary.c_str());
    std::fflush(stdout);
    svr.listen(host, port);
    return 0;
}
