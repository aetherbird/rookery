#include "cpu/raon1_cpu.h"
#include "engram/engram_sidecar.h"
#include "gguf/sharded.h"
#include "server/chat_template.h"
#include "tokenizer/bpe.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int> parse_csv_ints(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "The capital of France is";
    int n_threads = 0;
    int max_ctx = 4096;
    int max_gen = 32;
    rookery::KvCacheType kv_type = rookery::KvCacheType::Q8_0;
    std::vector<int> bench_pp;
    bool use_chat = false;
    bool think_mode = false;
    std::string engram_path;
    std::string engram_adapter;
    float engram_scale = 0.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if ((a == "-n" || a == "--n-predict") && i + 1 < argc) max_gen = std::stoi(argv[++i]);
        else if (a == "--kv-f16") kv_type = rookery::KvCacheType::F16;
        else if (a == "--kv-q4")  kv_type = rookery::KvCacheType::Q4_0;
        else if (a == "--bench-pp" && i + 1 < argc) bench_pp = parse_csv_ints(argv[++i]);
        else if (a == "--chat") use_chat = true;
        else if (a == "--think") think_mode = true;
        else if (a == "--engram" && i + 1 < argc) engram_path = argv[++i];
        else if (a == "--engram-adapter" && i + 1 < argc) engram_adapter = argv[++i];
        else if (a == "--engram-scale" && i + 1 < argc) engram_scale = std::stof(argv[++i]);
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <raon1nano.gguf> [-t 4] [-c 4096] [-n 32] [--kv-f16|--kv-q4] [--bench-pp 128,512] [--chat] [--think] [-p prompt]\n", argv[0]);
        return 1;
    }

    auto sg = rookery::ShardedGguf::open(model_path);
    rookery::BpeTokenizer tok;
    tok.load(sg.meta());
    tok.add_stop_token("<|im_end|>");
    tok.add_stop_token("<|endoftext|>");

    rookery::cpu::Raon1CpuModel model;
    model.load(model_path, max_ctx, kv_type, n_threads);

    rookery::EngramSidecar sidecar;
    bool use_engram = !engram_path.empty();
    if (use_engram) {
        sidecar.init(engram_path, &tok, model.layer_devices(),
                     model.config().n_embd, model.config().hc_mult,
                     512, engram_adapter, engram_scale, {}, "raon1nano");
        model.set_layer_hook(&sidecar);
    }

    if (!bench_pp.empty()) {
        for (int pp : bench_pp) {
            model.reset_state();
            std::vector<int32_t> tids(static_cast<size_t>(pp), 100);
            std::vector<int32_t> pos(static_cast<size_t>(pp));
            for (int i = 0; i < pp; ++i) pos[i] = i;
            std::vector<float> logits;
            const auto t0 = std::chrono::steady_clock::now();
            if (use_engram) sidecar.prepare_step(tids, 0);
            model.forward(tids, pos, logits, true);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("[BENCH] pp%-4d : %8.2f ms | %8.2f tok/s\n", pp, ms, pp * 1000.0 / ms);
        }
        return 0;
    }

    std::string full_prompt = prompt;
    if (use_chat) {
        nlohmann::json msgs = nlohmann::json::array({{{"role", "user"}, {"content", prompt}}});
        full_prompt = rookery::render_raon1_chat_prompt(msgs, nlohmann::json::array(), think_mode);
    }
    const auto ids = tok.encode(full_prompt, false, true);
    std::printf("Prompt (%zu tok):", ids.size());
    for (int32_t id : ids) std::printf(" %d", id);
    std::printf("\n");

    std::vector<int32_t> pos(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) pos[i] = static_cast<int32_t>(i);
    std::vector<float> logits;

    const auto tp0 = std::chrono::steady_clock::now();
    if (use_engram) sidecar.prepare_step(ids, 0);
    model.forward(ids, pos, logits, true);
    const auto tp1 = std::chrono::steady_clock::now();
    const double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    std::printf("Prefill %zu tok: %.2f ms (%.1f tok/s)\n", ids.size(), pp_ms, ids.size() * 1000.0 / pp_ms);

    // Top-5 logits
    std::vector<int> idx(logits.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    std::printf("Top-5 logits:\n");
    for (int k = 0; k < 5; ++k) {
        std::printf("  #%d id=%d (%s) logit=%.4f\n", k + 1, idx[k], tok.decode_token(idx[k]).c_str(), logits[idx[k]]);
    }

    int32_t next_tok = idx[0];
    std::string out = tok.decode_token(next_tok);
    int cur_pos = static_cast<int>(ids.size());
    int gen_cnt = 0;
    const auto td0 = std::chrono::steady_clock::now();
    for (int step = 1; step < max_gen; ++step) {
        if (tok.is_stop_token(next_tok)) break;
        if (use_engram) sidecar.prepare_step({next_tok}, cur_pos);
        next_tok = model.forward_decode_greedy(next_tok, cur_pos);
        ++cur_pos;
        ++gen_cnt;
        if (tok.is_stop_token(next_tok)) break;
        out += tok.decode_token(next_tok);
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    if (gen_cnt > 0) {
        std::printf("Decode %d tok: %.2f ms (%.2f tok/s)\n", gen_cnt, dec_ms, gen_cnt * 1000.0 / dec_ms);
    }
    std::printf("Output: %s%s\n", use_chat ? "" : prompt.c_str(), out.c_str());
    return 0;
}
