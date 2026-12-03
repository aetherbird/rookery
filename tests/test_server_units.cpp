#include "core/device.h"
#include "core/model_interface.h"
#include "core/model_registry.h"
#include "core/prefix_cache.h"
#include "cpu/cpu_kernels.h"
#include "cpu/rknpu_matmul.h"
#include "engram/engram_sidecar.h"
#include "gguf/reader.h"
#include "sampler/sampler.h"
#include "server/chat_template.h"
#include "tokenizer/bpe.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define ROOKERY_CHECK(cond) do { \
    if (!(cond)) { \
        std::fflush(stdout); \
        std::fprintf(stderr, "ROOKERY_CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::fflush(stderr); \
        std::abort(); \
    } \
} while (0)

static void test_chat_parser() {
    // 1. Normal thinking + answer
    {
        auto p = rookery::parse_maxwell_output("Let me think.\n</think>\n\nThe sky is blue.", true);
        assert(p.reasoning_content == "Let me think.");
        assert(p.content == "The sky is blue.");
        assert(p.tool_calls.empty());
    }
    // 2. Truncated mid-think (hit max_tokens before </think>)
    {
        auto p = rookery::parse_maxwell_output("Still thinking about physics...", true);
        assert(p.reasoning_content == "Still thinking about physics...");
        assert(p.content.empty());
        assert(p.tool_calls.empty());
    }
    // 3. Omitted </parameter> regression test (upstream llama.cpp qwen3-coder XML leak bug!)
    {
        const std::string raw =
            "Plan it.\n</think>\n\n<tool_call>\n<function=todo>\n"
            "<parameter=action>\ncreate\n"
            "<parameter=items>\n[{\"id\": 1, \"title\": \"fix\"}]\n</parameter>\n"
            "</function>\n</tool_call>";
        auto p = rookery::parse_maxwell_output(raw, true);
        assert(p.reasoning_content == "Plan it.");
        assert(p.content.empty());
        assert(p.tool_calls.size() == 1);
        assert(p.tool_calls[0]["function"]["name"] == "todo");
        auto args = nlohmann::json::parse(p.tool_calls[0]["function"]["arguments"].get<std::string>());
        assert(args["action"] == "create");
        assert(args["items"].is_array() && args["items"].size() == 1);
    }
    // 4. Qwen2 / Qwen2.5 Instruct ChatML rendering & JSON tool-call parsing
    {
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "user"}, {"content", "What is 2+2?"}}
        });
        std::string prompt = rookery::render_qwen2_chat_prompt(msgs, nlohmann::json());
        assert(prompt.find("<|im_start|>system\nYou are Qwen") == 0);
        assert(prompt.find("<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n") != std::string::npos);
        assert(prompt.find("<think>") == std::string::npos);

        nlohmann::json tools = nlohmann::json::array({
            {{"type", "function"}, {"function", {{"name", "get_weather"}, {"parameters", {{"type", "object"}}}}}}
        });
        std::string tprompt = rookery::render_qwen2_chat_prompt(msgs, tools);
        assert(tprompt.find("<tools>") != std::string::npos);
        assert(tprompt.find("get_weather") != std::string::npos);

        auto p_plain = rookery::parse_qwen2_output("4.");
        assert(p_plain.content == "4.");
        assert(p_plain.reasoning_content.empty());
        assert(p_plain.tool_calls.empty());

        auto p_tool = rookery::parse_qwen2_output(
            "Checking now.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>");
        assert(p_tool.content == "Checking now.");
        assert(p_tool.tool_calls.size() == 1);
        assert(p_tool.tool_calls[0]["function"]["name"] == "get_weather");
        auto targs = nlohmann::json::parse(p_tool.tool_calls[0]["function"]["arguments"].get<std::string>());
        assert(targs["city"] == "Paris");
    }
    std::printf("[PASS] chat_template & XML-leak-safe tool parser unit tests\n");
}

static void test_engram_rkad_v3_contract() {
    rookery::EngramConfig cfg;
    cfg.arch        = "deepseek41";
    cfg.mode        = rookery::EngramMode::NGRAM_HASH;
    cfg.n_layers    = 2;
    cfg.ngram_size  = 4;
    cfg.n_cols      = 24;
    cfg.head_dim    = 256;
    cfg.fingerprint = 0x123456789abcdef0ULL;

    const std::string valid_json = R"({
        "schema": "rookery.engram.adapter.v3",
        "provider_arch": "deepseek41",
        "provider_mode": "ngram_hash",
        "provider_ngram_size": 4,
        "provider_n_cols": 24,
        "provider_head_dim": 256,
        "provider_fingerprint": "0x123456789abcdef0",
        "host_arch": "maxwell-moe",
        "host_n_layers": 45,
        "host_d_embd": 2048,
        "host_hc_mult": 4,
        "calibration": "level3_ce_kl"
    })";

    // 1. Valid manifest passes and parses all fields
    auto m = rookery::validate_rkad_v3_manifest(valid_json, cfg, "maxwell-moe", 45, 2048, 4);
    assert(m.format_version == 3);
    assert(m.provider_arch == "deepseek41");
    assert(m.host_arch == "maxwell-moe");
    assert(m.calibration == "level3_ce_kl");

    // 2. Every contract violation must throw std::runtime_error
    auto expect_throw = [&](auto fn, const char * label) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error &) { threw = true; }
        if (!threw) {
            std::fprintf(stderr, "[FAIL] Expected contract rejection for: %s\n", label);
            std::abort();
        }
    };

    expect_throw([&]() { rookery::validate_rkad_v3_manifest(valid_json, cfg, "qwen35moe", 45, 2048, 4); }, "host_arch");
    expect_throw([&]() { rookery::validate_rkad_v3_manifest(valid_json, cfg, "maxwell-moe", 40, 2048, 4); }, "host_n_layers");
    expect_throw([&]() { rookery::validate_rkad_v3_manifest(valid_json, cfg, "maxwell-moe", 45, 4096, 4); }, "host_d_embd");
    expect_throw([&]() { rookery::validate_rkad_v3_manifest(valid_json, cfg, "maxwell-moe", 45, 2048, 1); }, "host_hc_mult");

    auto bad_fp_cfg = cfg;
    bad_fp_cfg.fingerprint = 0xdeadbeefcafebabeULL;
    expect_throw([&]() { rookery::validate_rkad_v3_manifest(valid_json, bad_fp_cfg, "maxwell-moe", 45, 2048, 4); }, "provider_fingerprint");

    auto bad_arch_cfg = cfg;
    bad_arch_cfg.arch = "hy_v4_flash";
    expect_throw([&]() { rookery::validate_rkad_v3_manifest(valid_json, bad_arch_cfg, "maxwell-moe", 45, 2048, 4); }, "provider_arch");

    // 3. Per-sequence rollback_to across every position + divergent continuation
    rookery::EngramSeqState st;
    st.rolling_text = "hello world foo bar";
    st.host_byte_ends = {5, 11, 15, 19};
    st.committed_src_tokens = {10, 20};
    st.committed_src_ends   = {5, 11};
    st.rollback_to(2);
    assert(st.rolling_text == "hello world");
    assert(st.host_byte_ends.size() == 2);
    assert(st.committed_src_tokens.empty()); // rolled back safely due to 64B rollback margin
    st.rollback_to(0);
    assert(st.rolling_text.empty());

    // 4. Property-based tests for find_safe_bpe_cut:
    //    (a) Normal whitespace & newline boundaries
    {
        const std::string s = "first line\nsecond line third";
        const size_t cut = rookery::EngramSidecar::find_safe_bpe_cut(s, 1, s.size() - 5, 1024);
        assert(cut > 0 && (s[cut] == ' ' || s[cut - 1] == '\n'));
    }
    //    (b) Space-less base64 / minified JSON bounded-tail fallback
    {
        const std::string b64(2500, 'A');
        const size_t cut_short = rookery::EngramSidecar::find_safe_bpe_cut(b64.substr(0, 500), 1, 450, 1024);
        assert(cut_short == 0); // below max_uncommitted: waits for real boundary
        const size_t cut_long = rookery::EngramSidecar::find_safe_bpe_cut(b64, 1, 2400, 1024);
        assert(cut_long == 2400); // exceeds max_uncommitted: bounds uncommitted tail!
    }
    //    (c) Multi-byte UTF-8 space-less CJK & emoji: cut must NEVER land on a continuation byte (10xxxxxx)
    {
        std::string cjk;
        for (int i = 0; i < 600; ++i) cjk += "\xe4\xbd\xa0\xe5\xa5\xbd\xf0\x9f\x9a\x80"; // 10 bytes per repeat = 6000 B
        for (size_t max_c = 1500; max_c < 1530; ++max_c) {
            const size_t cut = rookery::EngramSidecar::find_safe_bpe_cut(cjk, 1, max_c, 1024);
            assert(cut >= 1 && cut <= max_c);
            const unsigned char b = static_cast<unsigned char>(cjk[cut]);
            assert((b & 0xC0u) != 0x80u); // guaranteed valid UTF-8 codepoint boundary!
        }
    }
    //    (d) Arbitrary-position rollback on long multi-byte stream
    {
        rookery::EngramSeqState s2;
        std::string txt;
        std::vector<size_t> ends;
        for (int i = 0; i < 200; ++i) {
            txt += "tok" + std::to_string(i) + " ";
            ends.push_back(txt.size());
        }
        for (int rp = 0; rp <= 200; rp += 17) {
            s2.rolling_text = txt;
            s2.host_byte_ends = ends;
            s2.committed_src_tokens = {1, 2, 3, 4, 5};
            s2.committed_src_ends   = {10, 50, 100, 300, 600};
            s2.rollback_to(rp);
            assert(static_cast<int>(s2.host_byte_ends.size()) == rp);
            if (rp == 0) {
                assert(s2.rolling_text.empty());
                assert(s2.committed_src_tokens.empty());
            } else {
                assert(s2.rolling_text.size() == ends[rp - 1]);
                if (!s2.committed_src_ends.empty()) {
                    assert(s2.committed_src_ends.back() + 64 <= s2.rolling_text.size());
                }
            }
        }
    }
    //    (e) release_sequence / clear_all_sequences lifecycle
    {
        rookery::EngramSidecar sc;
        assert(sc.active_sequences() == 0);
        sc.release_sequence(42);
        sc.clear_all_sequences();
        assert(sc.active_sequences() == 0);
    }

    std::printf("[PASS] RKAD v3 manifest contract, BPE cut bounds & EngramSeqState unit tests\n");
}

static void test_kv_cache_types() {
    static_assert(sizeof(rookery::BlockQ8_0) == 34, "BlockQ8_0 size");
    static_assert(sizeof(rookery::BlockQ4_0) == 18, "BlockQ4_0 size");
    assert(rookery::parse_kv_cache_type("f16")  == rookery::KvCacheType::F16);
    assert(rookery::parse_kv_cache_type("F16")  == rookery::KvCacheType::F16);
    assert(rookery::parse_kv_cache_type("q8_0") == rookery::KvCacheType::Q8_0);
    assert(rookery::parse_kv_cache_type("q4_0") == rookery::KvCacheType::Q4_0);
    assert(rookery::parse_kv_cache_type("Q4_0") == rookery::KvCacheType::Q4_0);
    assert(std::string(rookery::kv_cache_type_name(rookery::KvCacheType::Q4_0)) == "Q4_0");
    std::printf("[PASS] KvCacheType & BlockQ4_0 unit tests\n");
}

static void test_cpu_quant_kernels() {
    rookery::cpu::ThreadPool pool;
    pool.init(2);

    const int K = 256;
    const int M = 10;
    const int T_list[2] = {1, 16}; // exercises both direct decode and FMA prefill paths!

    std::vector<float> x(16 * K);
    for (int i = 0; i < 16 * K; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.137f) * 1.5f;
    }

    const rookery::DType dtypes[] = {
        rookery::DType::F32,  rookery::DType::F16,  rookery::DType::BF16,
        rookery::DType::Q8_0, rookery::DType::Q4_0, rookery::DType::Q5_0,
        rookery::DType::Q2_K, rookery::DType::Q3_K, rookery::DType::Q4_K,
        rookery::DType::Q5_K, rookery::DType::Q6_K,
        rookery::DType::IQ4_NL, rookery::DType::IQ4_XS,
        rookery::DType::IQ2_S, rookery::DType::IQ3_S, rookery::DType::IQ3_XXS,
    };

    uint32_t rng = 0x12345678u;
    auto next_byte = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<uint8_t>((rng >> 16) & 0xFFu);
    };

    for (rookery::DType dt : dtypes) {
        const auto tr = rookery::dtype_traits(dt);
        const size_t row_bytes = (static_cast<size_t>(K) / tr.block_elems) * tr.block_bytes;
        std::vector<uint8_t> raw(static_cast<size_t>(M) * row_bytes);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = next_byte();

        // Populate finite FP16/BF16/F32 scales so no NaN/Inf blocks occur
        for (int r = 0; r < M; ++r) {
            uint8_t * rp = raw.data() + static_cast<size_t>(r) * row_bytes;
            if (dt == rookery::DType::F32) {
                auto * fp = reinterpret_cast<float *>(rp);
                for (int k = 0; k < K; ++k) fp[k] = std::cos(static_cast<float>(r * K + k) * 0.07f);
            } else if (dt == rookery::DType::F16) {
                auto * hp = reinterpret_cast<uint16_t *>(rp);
                for (int k = 0; k < K; ++k) hp[k] = rookery::cpu::f32_to_f16(std::cos(static_cast<float>(r * K + k) * 0.07f));
            } else if (dt == rookery::DType::BF16) {
                auto * bp = reinterpret_cast<uint16_t *>(rp);
                for (int k = 0; k < K; ++k) {
                    float v = std::cos(static_cast<float>(r * K + k) * 0.07f);
                    uint32_t bits; std::memcpy(&bits, &v, 4);
                    bp[k] = static_cast<uint16_t>(bits >> 16);
                }
            } else {
                const int nb = K / static_cast<int>(tr.block_elems);
                for (int b = 0; b < nb; ++b) {
                    uint8_t * bp = rp + static_cast<size_t>(b) * tr.block_bytes;
                    const uint16_t sc = rookery::cpu::f32_to_f16(0.05f + 0.01f * ((r + b) % 7));
                    if (dt == rookery::DType::Q6_K) {
                        std::memcpy(bp + 208, &sc, 2);
                    } else if (dt == rookery::DType::Q3_K) {
                        std::memcpy(bp + 108, &sc, 2);
                    } else if (dt == rookery::DType::Q2_K) {
                        const uint16_t sm = rookery::cpu::f32_to_f16(0.03f + 0.005f * ((r + b) % 5));
                        std::memcpy(bp + 80, &sc, 2);
                        std::memcpy(bp + 82, &sm, 2);
                    } else if (dt == rookery::DType::Q4_K || dt == rookery::DType::Q5_K) {
                        const uint16_t sm = rookery::cpu::f32_to_f16(0.03f + 0.005f * ((r + b) % 5));
                        std::memcpy(bp + 0, &sc, 2);
                        std::memcpy(bp + 2, &sm, 2);
                    } else {
                        std::memcpy(bp + 0, &sc, 2);
                    }
                }
            }
        }

        // Reference FP32 weights via dequant_row_to_f32
        std::vector<float> W_f32(static_cast<size_t>(M) * K);
        for (int r = 0; r < M; ++r) {
            rookery::cpu::dequant_row_to_f32(dt, raw.data() + static_cast<size_t>(r) * row_bytes, K, W_f32.data() + static_cast<size_t>(r) * K);
        }

        rookery::cpu::CpuTensor W{raw.data(), dt, {static_cast<uint64_t>(K), static_cast<uint64_t>(M), 1, 1}, raw.size()};

        for (int T : T_list) {
            std::vector<float> y(static_cast<size_t>(T) * M, 0.0f);
            rookery::cpu::linear(pool, W, x.data(), nullptr, nullptr, y.data(), T);

            float max_rel = 0.0f;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < M; ++r) {
                    double ref = 0.0;
                    double norm = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double wv = W_f32[static_cast<size_t>(r) * K + k];
                        const double xv = x[static_cast<size_t>(t) * K + k];
                        ref  += wv * xv;
                        norm += std::fabs(wv * xv);
                    }
                    const float rel = static_cast<float>(std::fabs(y[static_cast<size_t>(t) * M + r] - ref) / std::max(norm, 1e-6));
                    if (rel > max_rel) max_rel = rel;
                }
            }
            // Float weights and AVX2 FP32-FMA prefill (T>=12) match FP32 ref to ~1e-6;
            // Q8_0/Q8_K activation-quantized paths (decode T=1, and ARM64 sdot / portable prefill) match within < 0.02 relative to L1 norm.
            const bool is_float_dt = (dt == rookery::DType::F32 || dt == rookery::DType::F16 || dt == rookery::DType::BF16);
#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512VNNI__)
            const bool fma_prefill = (T >= 12);
#else
            const bool fma_prefill = false;
#endif
            const float tol = (is_float_dt || fma_prefill) ? 1e-4f : 0.02f;
            if (!(max_rel < tol)) {
                std::fprintf(stderr, "[FAIL] CPU quant kernel %s T=%d max_rel=%g >= %g\n", tr.name, T, max_rel, tol);
                std::abort();
            }
        }
    }

    // Verify GeGLU-tanh and softcap
    std::vector<float> g = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 3.0f, -3.0f, 1.25f, 0.75f};
    std::vector<float> u = { 1.0f,  2.0f, 3.0f, 4.0f, 5.0f, 6.0f,  7.0f, 8.0f,  9.0f};
    std::vector<float> g_ref(g.size());
    for (size_t i = 0; i < g.size(); ++i) {
        g_ref[i] = 0.5f * g[i] * (1.0f + std::tanh(0.7978845608028654f * g[i] * (1.0f + 0.044715f * g[i] * g[i]))) * u[i];
    }
    rookery::cpu::geglu_tanh_mul(g.data(), u.data(), g.size());
    for (size_t i = 0; i < g.size(); ++i) {
        assert(std::fabs(g[i] - g_ref[i]) < 1e-4f);
    }

    std::vector<float> lg = {-100.0f, -15.0f, 0.0f, 15.0f, 100.0f, 30.0f, -30.0f, 5.0f, -5.0f};
    std::vector<float> lg_ref(lg.size());
    for (size_t i = 0; i < lg.size(); ++i) lg_ref[i] = 30.0f * std::tanh(lg[i] / 30.0f);
    rookery::cpu::softcap_tanh(lg.data(), static_cast<int>(lg.size()), 30.0f);
    for (size_t i = 0; i < lg.size(); ++i) {
        assert(std::fabs(lg[i] - lg_ref[i]) < 1e-4f);
    }

    // Verify GQA d128 attention across F16, Q8_0, and Q4_0 KV caches
    {
        const int n_head = 12, n_kv = 2, max_ctx = 32, seq_len = 16;
        std::vector<float> q(seq_len * n_head * 128);
        std::vector<float> k(seq_len * n_kv * 128);
        std::vector<float> v(seq_len * n_kv * 128);
        std::vector<int32_t> pos(seq_len);
        for (int i = 0; i < seq_len; ++i) pos[i] = i;
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.031f);
        for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(static_cast<float>(i) * 0.027f);
        for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(static_cast<float>(i) * 0.019f + 0.5f);

        std::vector<uint16_t> k_f16(n_kv * max_ctx * 128), v_f16(n_kv * max_ctx * 128);
        std::vector<rookery::cpu::CpuGqaKv128Q8Pos> k_q8(n_kv * max_ctx), v_q8(n_kv * max_ctx);
        std::vector<rookery::cpu::CpuGqaKv128Q4Pos> k_q4(n_kv * max_ctx), v_q4(n_kv * max_ctx);
        const float sc = 1.0f / std::sqrt(128.0f);

        std::vector<float> out_f16(seq_len * n_head * 128), out_q8(out_f16.size()), out_q4(out_f16.size());
        rookery::cpu::gqa_kv_write_d128(k.data(), v.data(), pos.data(), k_f16.data(), v_f16.data(), rookery::KvCacheType::F16, seq_len, n_kv, max_ctx);
        rookery::cpu::gqa_attn_d128(pool, q.data(), k_f16.data(), v_f16.data(), rookery::KvCacheType::F16, pos.data(), out_f16.data(), seq_len, n_head, n_kv, max_ctx, sc);

        rookery::cpu::gqa_kv_write_d128(k.data(), v.data(), pos.data(), k_q8.data(), v_q8.data(), rookery::KvCacheType::Q8_0, seq_len, n_kv, max_ctx);
        rookery::cpu::gqa_attn_d128(pool, q.data(), k_q8.data(), v_q8.data(), rookery::KvCacheType::Q8_0, pos.data(), out_q8.data(), seq_len, n_head, n_kv, max_ctx, sc);

        rookery::cpu::gqa_kv_write_d128(k.data(), v.data(), pos.data(), k_q4.data(), v_q4.data(), rookery::KvCacheType::Q4_0, seq_len, n_kv, max_ctx);
        rookery::cpu::gqa_attn_d128(pool, q.data(), k_q4.data(), v_q4.data(), rookery::KvCacheType::Q4_0, pos.data(), out_q4.data(), seq_len, n_head, n_kv, max_ctx, sc);

        float max_e_q8 = 0.0f, max_e_q4 = 0.0f;
        for (size_t i = 0; i < out_f16.size(); ++i) {
            max_e_q8 = std::max(max_e_q8, std::fabs(out_f16[i] - out_q8[i]));
            max_e_q4 = std::max(max_e_q4, std::fabs(out_f16[i] - out_q4[i]));
        }
        assert(max_e_q8 < 0.02f);
        assert(max_e_q4 < 0.15f);
        std::printf("[PASS] CPU GQA d128 attention (F16 vs Q8_0 max_err=%.4f, Q4_0 max_err=%.4f)\n", max_e_q8, max_e_q4);
    }

    // Verify Gemma 4 thought-channel prompt rendering, non-streaming parse, and byte-by-byte SSE splitter
    {
        rookery::json msgs = rookery::json::array({
            {{"role", "user"}, {"content", "Hi"}},
        });
        const std::string p_off = rookery::render_gemma4_chat_prompt(msgs, false);
        assert(p_off.find("<|turn>model\n") != std::string::npos);
        assert(p_off.find("<|channel>thought") == std::string::npos);
        const std::string p_on = rookery::render_gemma4_chat_prompt(msgs, true);
        assert(p_on.find("<|turn>model\n<|channel>thought\n") != std::string::npos);
        assert(p_on.find("<channel|>") == std::string::npos);

        auto p1 = rookery::parse_gemma4_output("<|channel>thought\n<channel|>The Seine flows through Paris.", false);
        assert(p1.reasoning_content.empty());
        assert(p1.content == "The Seine flows through Paris.");

        auto p2 = rookery::parse_gemma4_output("step 1\nstep 2<channel|>\nAnswer.", true);
        assert(p2.reasoning_content == "step 1\nstep 2");
        assert(p2.content == "Answer.");

        // Gemma-4 tool declarations, multi-turn tool call/response rendering, and nested argument parsing
        {
            using json = rookery::json;
            json tools = json::array({
                {{"type", "function"}, {"function", {
                    {"name", "run_cmd"},
                    {"description", "Execute a shell command"},
                    {"parameters", {
                        {"type", "object"},
                        {"properties", {
                            {"cmd", {{"type", "string"}, {"description", "Command"}}},
                            {"timeout", {{"type", "integer"}}}
                        }},
                        {"required", json::array({"cmd"})}
                    }}
                }}}
            });
            json tmsgs = json::array({
                {{"role", "user"}, {"content", "Check files"}},
                {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                    {{"id", "c1"}, {"type", "function"}, {"function", {{"name", "run_cmd"}, {"arguments", "{\"cmd\":\"ls -la\",\"timeout\":10}"}}}}
                })}},
                {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "{\"ok\":true,\"out\":\"foo,bar\"}"}}
            });
            const std::string tp = rookery::render_gemma4_chat_prompt(tmsgs, tools, true);
            assert(tp.find("<|tool>declaration:run_cmd{") != std::string::npos);
            assert(tp.find("cmd:<|\"|>ls -la<|\"|>") != std::string::npos);
            assert(tp.find("<|tool_call>call:run_cmd{") != std::string::npos);
            assert(tp.find("<|tool_response>response:run_cmd{ok:true,out:<|\"|>foo,bar<|\"|>}<tool_response|>") != std::string::npos);

            const std::string raw_tc =
                "Checking.\n<channel|>Running command.<|tool_call>call:run_cmd{"
                "cmd:<|\"|>printf 'a, {b: c}'<|\"|>,tags:[<|\"|>x<|\"|>,<|\"|>y<|\"|>],timeout:15}<tool_call|>";
            auto ptc = rookery::parse_gemma4_output(raw_tc, true);
            assert(ptc.reasoning_content == "Checking.");
            assert(ptc.content == "Running command.");
            assert(ptc.tool_calls.size() == 1);
            assert(ptc.tool_calls[0]["function"]["name"] == "run_cmd");
            auto pargs = json::parse(ptc.tool_calls[0]["function"]["arguments"].get<std::string>());
            assert(pargs["cmd"] == "printf 'a, {b: c}'");
            assert(pargs["timeout"] == 15);
            assert(pargs["tags"].is_array() && pargs["tags"].size() == 2 && pargs["tags"][1] == "y");

            rookery::Gemma4StreamSplitter tsp(true);
            std::string pend, sc, sr;
            std::vector<json> stc;
            auto safe_p = [](const std::string &, size_t n) { return n; };
            for (char ch : raw_tc) {
                pend.push_back(ch);
                assert(tsp.flush(
                    pend, false, 0,
                    [&](const char * f, const std::string & v) {
                        if (std::string(f) == "content") sc += v;
                        else sr += v;
                        return true;
                    },
                    [&](const json & tc) { stc.push_back(tc); return true; },
                    safe_p));
            }
            assert(tsp.flush(
                pend, true, 0,
                [&](const char * f, const std::string & v) {
                    if (std::string(f) == "content") sc += v;
                    else sr += v;
                    return true;
                },
                [&](const json & tc) { stc.push_back(tc); return true; },
                safe_p));
            assert(sr == "Checking.");
            assert(sc == "Running command.");
            assert(stc.size() == 1 && stc[0]["function"]["name"] == "run_cmd");
        }

        // Fuzz byte-by-byte streaming split (including empty thought emitted when enable_thinking=false!)
        auto run_stream = [](const std::string & raw, bool started_in_think, size_t chunk_sz) {
            rookery::Gemma4StreamSplitter sp(started_in_think);
            std::string pending, out_c, out_r;
            auto safe_pfx = [](const std::string &, size_t n) { return n; };
            auto emit = [&](const char * field, const std::string & s) -> bool {
                if (std::string(field) == "content") out_c += s;
                else out_r += s;
                return true;
            };
            for (size_t i = 0; i < raw.size(); i += chunk_sz) {
                pending += raw.substr(i, std::min(chunk_sz, raw.size() - i));
                assert(sp.flush(pending, false, 0, emit, safe_pfx));
            }
            assert(sp.flush(pending, true, 0, emit, safe_pfx));
            return std::make_pair(out_r, out_c);
        };
        for (size_t csz : {size_t(1), size_t(3), size_t(7), size_t(32)}) {
            auto [r0, c0] = run_stream("<|channel>thought\n<channel|>The Seine flows through Paris.", false, csz);
            assert(r0.empty());
            assert(c0 == "The Seine flows through Paris.");

            auto [r1, c1] = run_stream("plan A<channel|>\nFinal reply.", true, csz);
            assert(r1 == "plan A");
            assert(c1 == "Final reply.");

            auto [r2, c2] = run_stream("Prefix <|channel>thought\nsecret<channel|>Suffix.", false, csz);
            assert(r2 == "secret");
            assert(c2 == "Prefix Suffix.");
        }
    }

    // Verify CPU Q4_0 KV cache accuracy vs F16 reference (Gemma 4 GQA + BailingMoE3 MLA)
    {
        const int n_head = 8, n_kv = 2, hd = 256, max_slots = 64, seq_len = 24;
        std::vector<float> q(static_cast<size_t>(n_head) * hd);
        std::vector<float> k_seq(static_cast<size_t>(seq_len) * n_kv * hd);
        std::vector<float> v_seq(static_cast<size_t>(seq_len) * n_kv * hd);
        std::vector<int32_t> pos(seq_len);
        for (int i = 0; i < seq_len; ++i) pos[i] = i;
        for (size_t i = 0; i < q.size(); ++i)     q[i]     = 0.3f * std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < k_seq.size(); ++i) k_seq[i] = 0.4f * std::cos(static_cast<float>(i) * 0.09f);
        for (size_t i = 0; i < v_seq.size(); ++i) v_seq[i] = 0.5f * std::sin(static_cast<float>(i) * 0.07f + 0.3f);

        const size_t f16_bytes = static_cast<size_t>(max_slots) * n_kv * hd * sizeof(uint16_t);
        const size_t q8_stride = static_cast<size_t>(hd) + (((static_cast<size_t>(hd >> 5) * 2u) + 31u) & ~size_t(31));
        const size_t q4_stride = static_cast<size_t>(hd >> 1) + (((static_cast<size_t>(hd >> 5) * 2u) + 31u) & ~size_t(31));
        std::vector<uint8_t> kf(f16_bytes, 0), vf(f16_bytes, 0);
        std::vector<uint8_t> k8(static_cast<size_t>(max_slots) * n_kv * q8_stride, 0), v8(k8.size(), 0);
        std::vector<uint8_t> k4(static_cast<size_t>(max_slots) * n_kv * q4_stride, 0), v4(k4.size(), 0);

        rookery::cpu::gemma4_vnorm_kv_write(k_seq.data(), v_seq.data(), kf.data(), vf.data(), rookery::KvCacheType::F16,  pos.data(), seq_len, n_kv, hd, max_slots, false, 1e-6f);
        rookery::cpu::gemma4_vnorm_kv_write(k_seq.data(), v_seq.data(), k8.data(), v8.data(), rookery::KvCacheType::Q8_0, pos.data(), seq_len, n_kv, hd, max_slots, false, 1e-6f);
        rookery::cpu::gemma4_vnorm_kv_write(k_seq.data(), v_seq.data(), k4.data(), v4.data(), rookery::KvCacheType::Q4_0, pos.data(), seq_len, n_kv, hd, max_slots, false, 1e-6f);

        int32_t qpos = seq_len - 1;
        std::vector<float> out_f(q.size()), out_8(q.size()), out_4(q.size());
        rookery::cpu::gemma4_gqa_attn(pool, q.data(), kf.data(), vf.data(), rookery::KvCacheType::F16,  &qpos, out_f.data(), 1, n_head, n_kv, hd, max_slots, 0);
        rookery::cpu::gemma4_gqa_attn(pool, q.data(), k8.data(), v8.data(), rookery::KvCacheType::Q8_0, &qpos, out_8.data(), 1, n_head, n_kv, hd, max_slots, 0);
        rookery::cpu::gemma4_gqa_attn(pool, q.data(), k4.data(), v4.data(), rookery::KvCacheType::Q4_0, &qpos, out_4.data(), 1, n_head, n_kv, hd, max_slots, 0);

        auto cos_sim = [](const std::vector<float> & a, const std::vector<float> & b) {
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        assert(cos_sim(out_f, out_8) > 0.999);
        assert(cos_sim(out_f, out_4) > 0.970);

        // MLA Q4_0 KV accuracy vs F16
        const int mla_h = 8;
        std::vector<float> mla_kv_in(static_cast<size_t>(seq_len) * 576);
        std::vector<float> mla_nw(512, 1.0f);
        std::vector<float> mla_q(static_cast<size_t>(mla_h) * 576);
        for (size_t i = 0; i < mla_kv_in.size(); ++i) mla_kv_in[i] = 0.4f * std::cos(static_cast<float>(i) * 0.05f);
        for (size_t i = 0; i < mla_q.size(); ++i)     mla_q[i]     = 0.3f * std::sin(static_cast<float>(i) * 0.11f);

        std::vector<uint16_t> mla_f(static_cast<size_t>(max_slots) * 576, 0);
        std::vector<rookery::cpu::CpuMlaKv576Q8Pos> mla_8(max_slots);
        std::vector<rookery::cpu::CpuMlaKv576Q4Pos> mla_4(max_slots);
        rookery::cpu::mla_kv_norm_rope_write_576(mla_kv_in.data(), mla_nw.data(), pos.data(), mla_f.data(), rookery::KvCacheType::F16,  seq_len, 1e-6f, 10000.0f);
        rookery::cpu::mla_kv_norm_rope_write_576(mla_kv_in.data(), mla_nw.data(), pos.data(), mla_8.data(), rookery::KvCacheType::Q8_0, seq_len, 1e-6f, 10000.0f);
        rookery::cpu::mla_kv_norm_rope_write_576(mla_kv_in.data(), mla_nw.data(), pos.data(), mla_4.data(), rookery::KvCacheType::Q4_0, seq_len, 1e-6f, 10000.0f);

        std::vector<float> mo_f(static_cast<size_t>(mla_h) * 512), mo_8(mo_f.size()), mo_4(mo_f.size());
        const float sc = 1.0f / std::sqrt(192.0f);
        rookery::cpu::mla_attn_d576_v512(pool, mla_q.data(), mla_f.data(), rookery::KvCacheType::F16,  &qpos, mo_f.data(), 1, mla_h, sc);
        rookery::cpu::mla_attn_d576_v512(pool, mla_q.data(), mla_8.data(), rookery::KvCacheType::Q8_0, &qpos, mo_8.data(), 1, mla_h, sc);
        rookery::cpu::mla_attn_d576_v512(pool, mla_q.data(), mla_4.data(), rookery::KvCacheType::Q4_0, &qpos, mo_4.data(), 1, mla_h, sc);
        assert(cos_sim(mo_f, mo_8) > 0.999);
        assert(cos_sim(mo_f, mo_4) > 0.990);
    }

    std::printf("[PASS] CPU quantized kernels (16 dtypes, decode & prefill), Q4_0 KV, Gemma 4 stream filter, GeGLU-tanh, softcap unit tests\n");
}

static void test_raon1_chat_template() {
    using json = nlohmann::json;
    json msgs = json::array({
        {{"role", "system"}, {"content", "Be helpful."}},
        {{"role", "user"}, {"content", "Hi"}},
        {{"role", "assistant"}, {"reasoning_content", "plan"}, {"content", "Hello!"}},
        {{"role", "user"}, {"content", "Next"}}
    });
    const std::string p_think = rookery::render_raon1_chat_prompt(msgs, json::array(), true);
    assert(p_think.find("<|im_start|>system\nBe helpful.<|im_end|>\n") != std::string::npos);
    assert(p_think.find("<|im_start|>assistant\n<think>\nplan\n</think>\n\nHello!<|im_end|>\n") != std::string::npos);
    assert(p_think.ends_with("<|im_start|>assistant\n<think>\n"));

    const std::string p_nothink = rookery::render_raon1_chat_prompt(msgs, json::array(), false);
    assert(p_nothink.ends_with("<|im_start|>assistant\n<think></think>\n\n"));

    auto parsed = rookery::parse_maxwell_output("thought\n</think>\n\nAnswer", true);
    assert(parsed.reasoning_content == "thought");
    assert(parsed.content == "Answer");
    std::printf("[PASS] Raon-1-mini chat template unit tests\n");
}

static void test_gpt4o_inkling2_pretokenizer() {
    // Verify GPT-4o / o200k_base / Inkling-2 pretokenizer preserves punctuation+newline
    // tokens (e.g. "):\n"), whitespace+newline runs, CamelCase splits, and contractions.
    const auto p1 = rookery::BpeTokenizer::pretokenize_gpt4o("def fooBar(x=123456):\n    return don't\n\n");
    const std::vector<std::string> exp1 = {
        "def", " foo", "Bar", "(x", "=", "123", "456", "):\n", "   ", " return", " don't", "\n\n"
    };
    assert(p1 == exp1);

    // Trailing '/' attaches to punctuation; CJK + ASCII uppercase splits cleanly
    const auto p2 = rookery::BpeTokenizer::pretokenize_gpt4o("a // b\r\n");
    const std::vector<std::string> exp2 = {"a", " //", " b", "\r\n"};
    assert(p2 == exp2);

    std::printf("[PASS] GPT-4o / Inkling-2 pretokenizer unit tests\n");
}

static void test_cpu_engram_sidecar() {
    // 1. engram_cpu_sub_mu_e (odd tail length)
    {
        const int T = 5, D = 37;
        std::vector<float> x(T * D), mu(D), ref(T * D);
        for (int i = 0; i < T * D; ++i) x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.17f);
        for (int d = 0; d < D; ++d)     mu[d] = 0.1f * std::cos(static_cast<float>(d) * 0.31f);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < D; ++d)
                ref[t * D + d] = x[t * D + d] - mu[d];
        rookery::engram_cpu_sub_mu_e(x.data(), mu.data(), T, D);
        for (int i = 0; i < T * D; ++i) assert(std::fabs(x[i] - ref[i]) < 1e-6f);
    }

    // 2. engram_cpu_matvec_f32 (decode T=1, prefill T=5, mixed active/inactive T=8, odd M & K)
    {
        auto check_matvec = [](int T, int M, int K, bool mask_some) {
            std::vector<float> x(static_cast<size_t>(T) * K);
            std::vector<float> W(static_cast<size_t>(M) * K);
            std::vector<float> y(static_cast<size_t>(T) * M, 123.456f);
            std::vector<float> ref(static_cast<size_t>(T) * M, 123.456f);
            std::vector<rookery::EngramRuntimeParams> params(T);
            for (size_t i = 0; i < x.size(); ++i) x[i] = 0.5f * std::sin(static_cast<float>(i) * 0.07f);
            for (size_t i = 0; i < W.size(); ++i) W[i] = 0.3f * std::cos(static_cast<float>(i) * 0.11f);
            for (int t = 0; t < T; ++t) {
                params[t] = rookery::EngramRuntimeParams{
                    (mask_some && (t == 1 || t == 5)) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0f
                };
            }
            for (int t = 0; t < T; ++t) {
                if (params[t].scale == 0.0f) continue;
                for (int r = 0; r < M; ++r) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc += x[t * K + k] * W[r * K + k];
                    ref[t * M + r] = acc;
                }
            }
            rookery::engram_cpu_matvec_f32(x.data(), W.data(), y.data(), params.data(), T, M, K);
            float max_err = 0.0f;
            for (size_t i = 0; i < y.size(); ++i) {
                max_err = std::max(max_err, std::fabs(y[i] - ref[i]));
            }
            assert(max_err < 1e-4f);
        };
        check_matvec(1, 19, 37, false);
        check_matvec(5, 19, 37, false);
        check_matvec(8, 32, 64, true);
        check_matvec(9, 64, 128, true);
    }

    // 3. engram_cpu_gated_inject (hc=1 & hc=4, scale=0 no-op, ungated, gated+gate_w+bias+delta_clip)
    {
        auto check_inject = [](int T, int d_host, int hc, bool use_key, bool use_gw, float clip_ratio) {
            std::vector<float> inpL(static_cast<size_t>(T) * hc * d_host);
            std::vector<float> val(static_cast<size_t>(T) * d_host);
            std::vector<float> key(static_cast<size_t>(T) * d_host);
            std::vector<float> gw(static_cast<size_t>(hc) * d_host);
            std::vector<rookery::EngramRuntimeParams> params(T);
            for (size_t i = 0; i < inpL.size(); ++i) inpL[i] = 0.4f * std::sin(static_cast<float>(i) * 0.13f);
            for (size_t i = 0; i < val.size(); ++i)  val[i]  = 1.2f * std::cos(static_cast<float>(i) * 0.09f);
            for (size_t i = 0; i < key.size(); ++i)  key[i]  = 0.7f * std::sin(static_cast<float>(i) * 0.05f + 0.2f);
            for (size_t i = 0; i < gw.size(); ++i)   gw[i]   = 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.19f);
            for (int t = 0; t < T; ++t) {
                params[t] = rookery::EngramRuntimeParams{
                    (t == 2) ? 0.0f : (0.6f + 0.1f * t),
                    -0.35f,
                    clip_ratio,
                    0.0f
                };
            }

            std::vector<float> ref = inpL;
            const float eps = 1e-6f;
            const float inv_d = 1.0f / static_cast<float>(d_host);
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_host));
            for (int t = 0; t < T; ++t) {
                if (params[t].scale == 0.0f) continue;
                const float * v = val.data() + t * d_host;
                const float * k = use_key ? (key.data() + t * d_host) : nullptr;
                float k_ss = 0.0f, v_ss = 0.0f;
                if (use_key) for (int d = 0; d < d_host; ++d) k_ss += k[d] * k[d];
                for (int d = 0; d < d_host; ++d) v_ss += v[d] * v[d];
                const float inv_k = use_key ? (1.0f / std::sqrt(k_ss * inv_d + eps)) : 0.0f;
                const float v_rms = std::sqrt(v_ss * inv_d + eps);
                for (int s = 0; s < hc; ++s) {
                    float * h = ref.data() + (t * hc + s) * d_host;
                    float h_ss = 0.0f;
                    for (int d = 0; d < d_host; ++d) h_ss += h[d] * h[d];
                    float g = params[t].scale;
                    if (use_key) {
                        const float inv_h = 1.0f / std::sqrt(h_ss * inv_d + eps);
                        float dot = 0.0f;
                        for (int d = 0; d < d_host; ++d) {
                            dot += h[d] * k[d] * (use_gw ? gw[s * d_host + d] : 1.0f);
                        }
                        dot *= (inv_h * inv_k);
                        const float scaled = dot * inv_sqrt_d;
                        const float mag = std::sqrt(std::max(std::fabs(scaled), 1e-6f));
                        const float sgn = (scaled >= 0.0f) ? 1.0f : -1.0f;
                        g = params[t].scale / (1.0f + std::exp(-(sgn * mag + params[t].gate_bias)));
                    }
                    if (clip_ratio > 0.0f) {
                        const float h_rms = std::sqrt(h_ss * inv_d + eps);
                        const float max_g = clip_ratio * h_rms / std::max(v_rms, 1e-6f);
                        if (std::fabs(g) > max_g) g = std::copysign(max_g, g);
                    }
                    for (int d = 0; d < d_host; ++d) h[d] += g * v[d];
                }
            }

            std::vector<float> orig_t2(inpL.begin() + 2 * hc * d_host, inpL.begin() + 3 * hc * d_host);
            rookery::engram_cpu_gated_inject(
                inpL.data(), val.data(), use_key ? key.data() : nullptr,
                use_gw ? gw.data() : nullptr, params.data(), T, d_host, hc, eps);
            // Token 2 (scale == 0) must be bit-for-bit untouched
            for (int i = 0; i < hc * d_host; ++i) {
                assert(inpL[2 * hc * d_host + i] == orig_t2[i]);
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < inpL.size(); ++i) {
                max_err = std::max(max_err, std::fabs(inpL[i] - ref[i]));
            }
            assert(max_err < 1e-5f);
        };
        check_inject(5, 67, 1, false, false, 0.0f);
        check_inject(5, 67, 1, true,  false, 0.0f);
        check_inject(6, 128, 4, true, true,  0.0f);
        check_inject(6, 128, 4, true, true,  0.05f);
    }

    // 4. engram_cpu_mean_streams (hc=1 and hc=4)
    {
        const int T = 3, D = 16, hc = 4;
        std::vector<float> in(T * hc * D), out(T * D, 0.0f);
        for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(i % 13) * 0.25f;
        rookery::engram_cpu_mean_streams(in.data(), out.data(), T, D, hc);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int c = 0; c < hc; ++c) s += in[(t * hc + c) * D + d];
                assert(std::fabs(out[t * D + d] - s / hc) < 1e-6f);
            }
        }
    }

    // 5. End-to-end synthetic GGUF (IQ4_NL + Q8_0) + RKAD v3 + EngramSidecar + CompositeLayerHook on CPU
    {
        auto fp32_to_fp16 = [](float f) -> uint16_t {
            uint32_t x = 0;
            std::memcpy(&x, &f, 4);
            const uint32_t sign = (x >> 16) & 0x8000u;
            const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
            const uint32_t mant = x & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
        };

        auto write_synthetic_engram_gguf = [&](const std::string & path, rookery::DType dtype) {
            FILE * fp = std::fopen(path.c_str(), "wb");
            assert(fp != nullptr);
            auto w_u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
            auto w_u64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, fp); };
            auto w_str = [&](const std::string & s) {
                w_u64(s.size());
                std::fwrite(s.data(), 1, s.size(), fp);
            };
            auto w_kv_str = [&](const std::string & k, const std::string & v) {
                w_str(k);
                w_u32(static_cast<uint32_t>(rookery::GgufValType::STRING));
                w_str(v);
            };
            auto w_kv_u64 = [&](const std::string & k, uint64_t v) {
                w_str(k);
                w_u32(static_cast<uint32_t>(rookery::GgufValType::UINT64));
                w_u64(v);
            };
            auto w_kv_arr_u32 = [&](const std::string & k, const std::vector<uint32_t> & v) {
                w_str(k);
                w_u32(static_cast<uint32_t>(rookery::GgufValType::ARRAY));
                w_u32(static_cast<uint32_t>(rookery::GgufValType::UINT32));
                w_u64(v.size());
                for (uint32_t x : v) w_u32(x);
            };
            auto w_kv_arr_u64 = [&](const std::string & k, const std::vector<uint64_t> & v) {
                w_str(k);
                w_u32(static_cast<uint32_t>(rookery::GgufValType::ARRAY));
                w_u32(static_cast<uint32_t>(rookery::GgufValType::UINT64));
                w_u64(v.size());
                for (uint64_t x : v) w_u64(x);
            };

            const uint64_t head_dim = 32;
            const uint64_t total_rows = 64;
            // 2 source layers, ngram_size=3, heads_per_ngram=2 -> n_cols=4, engram_dim=128
            std::fwrite("GGUF", 1, 4, fp);
            w_u32(3); // GGUF v3
            w_u64(1); // n_tensors
            w_u64(8); // n_kv

            w_kv_str("general.architecture", "unit_eng");
            w_kv_u64("unit_eng.ple.ngram_size", 3);
            w_kv_u64("unit_eng.ple.heads_per_ngram", 2);
            w_kv_u64("unit_eng.embedding_length_per_layer_input", head_dim);
            w_kv_arr_u32("unit_eng.ple.layers", {1, 3});
            w_kv_arr_u64("unit_eng.ple.layer_multipliers", {17ULL, 31ULL, 53ULL, 19ULL, 37ULL, 59ULL});
            w_kv_arr_u32("unit_eng.ple.head_offsets",     {0, 8, 16, 24, 32, 40, 48, 56});
            w_kv_arr_u32("unit_eng.ple.head_vocab_sizes", {7, 7, 7, 7, 7, 7, 7, 7});

            // Tensor info: per_layer_token_embd.weight [head_dim, total_rows]
            w_str("per_layer_token_embd.weight");
            w_u32(2);
            w_u64(head_dim);
            w_u64(total_rows);
            w_u32(static_cast<uint32_t>(dtype));
            w_u64(0); // offset = 0

            // Pad to 32-byte alignment
            long pos = std::ftell(fp);
            size_t pad = (32 - (pos % 32)) % 32;
            std::vector<uint8_t> zeros(pad, 0);
            if (pad > 0) std::fwrite(zeros.data(), 1, pad, fp);

            // Write deterministic quantized payload
            if (dtype == rookery::DType::IQ4_NL) {
                for (uint64_t r = 0; r < total_rows; ++r) {
                    uint8_t blk[18]{};
                    uint16_t dh = fp32_to_fp16(0.02f * static_cast<float>((r % 5) + 1));
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 16; ++j) {
                        uint8_t lo = static_cast<uint8_t>((r * 3 + j) & 0xFu);
                        uint8_t hi = static_cast<uint8_t>((r * 5 + j + 7) & 0xFu);
                        blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                    std::fwrite(blk, 1, sizeof(blk), fp);
                }
            } else if (dtype == rookery::DType::Q8_0) {
                for (uint64_t r = 0; r < total_rows; ++r) {
                    rookery::BlockQ8_0 blk{};
                    blk.d = fp32_to_fp16(0.015f * static_cast<float>((r % 4) + 1));
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>(((static_cast<int>(r * 7 + j * 3) % 127) - 63));
                    }
                    std::fwrite(&blk, sizeof(blk), 1, fp);
                }
            }
            std::fclose(fp);
        };

        const std::string gguf_iq4 = "/tmp/rookery_unit_engram_iq4nl.gguf";
        const std::string gguf_q8  = "/tmp/rookery_unit_engram_q8.gguf";
        const std::string rkad_p   = "/tmp/rookery_unit_engram.rkad";
        write_synthetic_engram_gguf(gguf_iq4, rookery::DType::IQ4_NL);
        write_synthetic_engram_gguf(gguf_q8,  rookery::DType::Q8_0);

        // Verify EngramTable gather_dequant_f32 produces unit-RMS per-head embeddings for IQ4_NL and Q8_0
        rookery::EngramTable tbl_iq4;
        tbl_iq4.open(gguf_iq4);
        assert(tbl_iq4.cfg().engram_dim() == 128);
        {
            std::vector<int32_t> rids;
            std::vector<float> valid;
            tbl_iq4.hash_tokens(0, {5, 12, 7, 3}, 0, 4, rids, valid);
            std::vector<float> out(4 * 128, 0.0f);
            tbl_iq4.gather_dequant_f32(rids.data(), valid.data(), 4, out.data());
            for (int t = 0; t < 4; ++t) {
                for (int c = 0; c < 4; ++c) {
                    float ss = 0.0f;
                    for (int d = 0; d < 32; ++d) {
                        float v = out[t * 128 + c * 32 + d];
                        ss += v * v;
                    }
                    const float rms = std::sqrt(ss / 32.0f);
                    assert(std::fabs(rms - 1.0f) < 1e-3f);
                }
            }
        }

        // Write valid RKAD v3 adapter matching tbl_iq4: 2 hooks (layer 1 gated+centered+clipped, layer 3 ungated+centered)
        const int d_eng = 128, d_host = 64, rank = 16, n_host_layers = 4;
        {
            nlohmann::json manifest = {
                {"schema", "rookery.engram.adapter.v3"},
                {"provider_arch", tbl_iq4.cfg().arch},
                {"provider_mode", "ngram_hash"},
                {"provider_ngram_size", tbl_iq4.cfg().ngram_size},
                {"provider_n_cols", tbl_iq4.cfg().n_cols},
                {"provider_head_dim", tbl_iq4.cfg().head_dim},
                {"provider_fingerprint", tbl_iq4.cfg().fingerprint_hex()},
                {"host_arch", "bailingmoe3"},
                {"host_n_layers", n_host_layers},
                {"host_d_embd", d_host},
                {"host_hc_mult", 1},
                {"calibration", "unit_test_cpu"},
                {"default_gate_bias", -0.25f}
            };
            const std::string mstr = manifest.dump();
            FILE * fp = std::fopen(rkad_p.c_str(), "wb");
            assert(fp != nullptr);
            std::fwrite("RKAD", 1, 4, fp);
            const uint32_t hdr[6] = {3u, 2u, static_cast<uint32_t>(d_eng), static_cast<uint32_t>(d_host), static_cast<uint32_t>(rank), 1u};
            std::fwrite(hdr, sizeof(uint32_t), 6, fp);
            const uint32_t mlen = static_cast<uint32_t>(mstr.size());
            std::fwrite(&mlen, sizeof(uint32_t), 1, fp);
            std::fwrite(mstr.data(), 1, mlen, fp);

            auto write_pattern = [&](size_t n, float amp, float phase) {
                std::vector<float> w(n);
                for (size_t i = 0; i < n; ++i) w[i] = amp * std::sin(static_cast<float>(i) * 0.13f + phase);
                std::fwrite(w.data(), sizeof(float), n, fp);
            };
            // Hook 0: target_host=1, src=0, scale=0.8, rank=16, flags=mu_e|gate|delta_clip (7), clip=0.25
            {
                const int32_t mi[2] = {1, 0};
                const float sc = 0.8f, dc = 0.25f;
                const uint32_t ex[2] = {static_cast<uint32_t>(rank), 7u};
                std::fwrite(mi, sizeof(int32_t), 2, fp);
                std::fwrite(&sc, sizeof(float), 1, fp);
                std::fwrite(ex, sizeof(uint32_t), 2, fp);
                std::fwrite(&dc, sizeof(float), 1, fp);
                write_pattern(d_eng, 0.05f, 0.1f);        // mu_E
                write_pattern(rank * d_eng, 0.1f, 0.2f);  // A_v
                write_pattern(d_host * rank, 0.1f, 0.3f); // B_v
                write_pattern(rank * d_eng, 0.1f, 0.4f);  // A_k
                write_pattern(d_host * rank, 0.1f, 0.5f); // B_k
                write_pattern(d_host, 1.0f, 0.6f);        // gate_w
            }
            // Hook 1: target_host=3, src=1, scale=0.5, rank=0 (dense W_v), flags=mu_e (1), clip=0
            {
                const int32_t mi[2] = {3, 1};
                const float sc = 0.5f, dc = 0.0f;
                const uint32_t ex[2] = {0u, 1u};
                std::fwrite(mi, sizeof(int32_t), 2, fp);
                std::fwrite(&sc, sizeof(float), 1, fp);
                std::fwrite(ex, sizeof(uint32_t), 2, fp);
                std::fwrite(&dc, sizeof(float), 1, fp);
                write_pattern(d_eng, 0.03f, 0.7f);          // mu_E
                write_pattern(d_host * d_eng, 0.05f, 0.8f); // dense W_v
            }
            std::fclose(fp);
        }

        const std::vector<int> cpu_devs(n_host_layers, -1);
        rookery::EngramSidecar sc1;
        sc1.init(gguf_iq4, nullptr, cpu_devs, d_host, 1, 32, rkad_p, 1.0f, {}, "bailingmoe3");
        assert(sc1.hooks_layer(1));
        assert(sc1.hooks_layer(3));
        assert(!sc1.hooks_layer(0));
        assert(!sc1.hooks_layer(2));

        // Active prefill step (T=5) modifies hidden state at layers 1 and 3
        std::vector<float> h_orig(5 * d_host);
        for (size_t i = 0; i < h_orig.size(); ++i) h_orig[i] = 0.5f * std::cos(static_cast<float>(i) * 0.11f);
        std::vector<float> h1 = h_orig;
        sc1.prepare_step({5, 12, 7, 3, 9}, 0);
        sc1.on_post_layer(1, -1, h1.data(), 5, d_host, 1, nullptr);
        float diff1 = 0.0f;
        for (size_t i = 0; i < h1.size(); ++i) diff1 = std::max(diff1, std::fabs(h1[i] - h_orig[i]));
        assert(diff1 > 1e-4f);

        std::vector<float> h3 = h1;
        sc1.on_post_layer(3, -1, h3.data(), 5, d_host, 1, nullptr);
        float diff3 = 0.0f;
        for (size_t i = 0; i < h3.size(); ++i) diff3 = std::max(diff3, std::fabs(h3[i] - h1[i]));
        assert(diff3 > 1e-4f);
        assert(sc1.profile_stats().cpu_hook_calls == 2);

        // Runtime scale == 0.0f must be an exact bit-for-bit no-op
        std::vector<float> h_zero = h_orig;
        sc1.prepare_step({5, 12, 7, 3, 9}, 0, rookery::EngramRuntimeParams{0.0f, 0.0f, 0.0f, 0.0f}, 0);
        sc1.on_post_layer(1, -1, h_zero.data(), 5, d_host, 1, nullptr);
        sc1.on_post_layer(3, -1, h_zero.data(), 5, d_host, 1, nullptr);
        assert(h_zero == h_orig);

        // Continuous-batching prepare_batch_step with mixed active/inactive tokens
        std::vector<float> h_batch(4 * d_host);
        for (size_t i = 0; i < h_batch.size(); ++i) h_batch[i] = 0.3f * std::sin(static_cast<float>(i) * 0.09f);
        std::vector<float> h_batch_ref = h_batch;
        std::vector<rookery::EngramRuntimeParams> bp = {
            {1.0f, -0.25f, 0.0f, 0.0f},
            {0.0f, -0.25f, 0.0f, 0.0f},
            {1.0f, -0.25f, 0.0f, 0.0f},
            {1.0f, -0.25f, 0.0f, 0.0f}
        };
        sc1.prepare_batch_step({0, 1, 0, 2}, {5, 8, 12, 4}, {0, 0, 1, 0}, bp);
        sc1.on_post_layer(1, -1, h_batch.data(), 4, d_host, 1, nullptr);
        // Slot 1 (scale == 0) untouched; active slots modified
        for (int d = 0; d < d_host; ++d) assert(h_batch[1 * d_host + d] == h_batch_ref[1 * d_host + d]);
        float diff_slot0 = 0.0f;
        for (int d = 0; d < d_host; ++d) diff_slot0 = std::max(diff_slot0, std::fabs(h_batch[d] - h_batch_ref[d]));
        assert(diff_slot0 > 1e-4f);

        // Dual-table CompositeLayerHook (IQ4_NL RKAD v3 + Q8_0 zero-shot)
        rookery::EngramSidecar sc2;
        sc2.init(gguf_q8, nullptr, cpu_devs, d_host, 1, 32, "", 0.2f, {1}, "bailingmoe3");
        rookery::CompositeLayerHook comp;
        comp.add(&sc1);
        comp.add(&sc2);
        assert(comp.hooks_layer(1));
        assert(comp.hooks_layer(3));
        assert(!comp.hooks_layer(0));
        sc1.prepare_step({5, 12}, 0);
        sc2.prepare_step({5, 12}, 0);
        std::vector<float> h_comp(2 * d_host, 0.5f);
        std::vector<float> h_seq = h_comp;
        comp.on_post_layer(1, -1, h_comp.data(), 2, d_host, 1, nullptr);
        sc1.on_post_layer(1, -1, h_seq.data(), 2, d_host, 1, nullptr);
        sc2.on_post_layer(1, -1, h_seq.data(), 2, d_host, 1, nullptr);
        for (size_t i = 0; i < h_comp.size(); ++i) assert(std::fabs(h_comp[i] - h_seq[i]) < 1e-6f);

        // Live EngramSidecar fingerprints + same-provider table swap + rollback/divergent-continuation + shuffle_salt contract
        ROOKERY_CHECK(sc1.adapter_fingerprint() != 0);
        ROOKERY_CHECK(sc2.adapter_fingerprint() != 0);
        ROOKERY_CHECK(sc1.adapter_fingerprint() != sc2.adapter_fingerprint());
        ROOKERY_CHECK(sc1.hook_layers_fingerprint() != 0);
        ROOKERY_CHECK(sc1.hook_layers_fingerprint() != sc2.hook_layers_fingerprint());
        ROOKERY_CHECK(sc1.table().fingerprint() == sc2.table().fingerprint()); // same provider!
        ROOKERY_CHECK(sc1.table().content_fingerprint() != sc2.table().content_fingerprint()); // different table content!
        ROOKERY_CHECK(sc1.table().addressing_fingerprint() != 0);
        {
            // Same-provider, same-dtype, same-size table swap (flip weight bytes in a cloned GGUF):
            // provider_fingerprint MUST stay equal while content_fingerprint MUST differ and invalidate prefix cache!
            const std::string gguf_iq4_b = "/tmp/rookery_unit_engram_iq4nl_swap.gguf";
            {
                FILE * fsrc = std::fopen(gguf_iq4.c_str(), "rb");
                ROOKERY_CHECK(fsrc != nullptr);
                std::fseek(fsrc, 0, SEEK_END);
                const long sz = std::ftell(fsrc);
                std::fseek(fsrc, 0, SEEK_SET);
                std::vector<uint8_t> raw(static_cast<size_t>(sz));
                ROOKERY_CHECK(std::fread(raw.data(), 1, raw.size(), fsrc) == raw.size());
                std::fclose(fsrc);
                // Mutate payload bytes near the end of the table tensor (zero change to GGUF header/metadata!)
                raw[raw.size() - 5] ^= 0x5Au;
                raw[raw.size() - 3] ^= 0xA5u;
                FILE * fdst = std::fopen(gguf_iq4_b.c_str(), "wb");
                ROOKERY_CHECK(fdst != nullptr);
                ROOKERY_CHECK(std::fwrite(raw.data(), 1, raw.size(), fdst) == raw.size());
                std::fclose(fdst);
            }
            rookery::EngramTable tbl_swap;
            tbl_swap.open(gguf_iq4_b);
            ROOKERY_CHECK(tbl_swap.fingerprint() == sc1.table().fingerprint());
            ROOKERY_CHECK(tbl_swap.addressing_fingerprint() == sc1.table().addressing_fingerprint());
            ROOKERY_CHECK(tbl_swap.content_fingerprint() != sc1.table().content_fingerprint());

            rookery::MemoryStateKey mk_a, mk_b;
            rookery::EngramMemoryKey ek_a;
            ek_a.provider_fingerprint          = sc1.table().fingerprint();
            ek_a.table_content_fingerprint     = sc1.table().content_fingerprint();
            ek_a.adapter_fingerprint           = sc1.adapter_fingerprint();
            ek_a.artifact_identity_fingerprint = sc1.artifact_identity_fingerprint();
            ek_a.hook_layers_fingerprint       = sc1.hook_layers_fingerprint();
            ek_a.addressing_fingerprint        = sc1.table().addressing_fingerprint();
            ek_a.scale                         = 1.0f;
            mk_a.engrams.push_back(ek_a);
            mk_b = mk_a;
            mk_b.engrams[0].table_content_fingerprint = tbl_swap.content_fingerprint();
            ROOKERY_CHECK(mk_a != mk_b && mk_a.fingerprint() != mk_b.fingerprint());

            rookery::PrefixCacheState pcs;
            pcs.commit({5, 8, 12, 19}, mk_a, 4, 21);
            pcs.save_checkpoint(rookery::StateCheckpoint{3, std::string("cp3")});
            auto plan_swap = pcs.plan_reuse({5, 8, 12, 19}, mk_b, true, -1, false);
            ROOKERY_CHECK(plan_swap.memory_mismatch && plan_swap.needs_reset && plan_swap.reuse_pos == 0 && pcs.checkpoints.empty());
            std::remove(gguf_iq4_b.c_str());
        }
        {
            sc1.set_shuffle_salt(0);
            std::vector<float> h_clean(4 * d_host, 0.75f);
            sc1.prepare_step({5, 8, 12, 19}, 0, rookery::EngramRuntimeParams{1.0f, 0.0f, 0.0f, 0.0f}, 100);
            sc1.on_post_layer(1, -1, h_clean.data(), 4, d_host, 1, nullptr);

            // Divergent sequence {5,8,12,27} then rollback to pos=2 and continue {12,19}: MUST match h_clean[2..3]
            std::vector<float> h_div(2 * d_host, 0.75f);
            sc1.prepare_step({5, 8, 12, 27}, 0, rookery::EngramRuntimeParams{1.0f, 0.0f, 0.0f, 0.0f}, 101);
            sc1.prepare_step({12, 19}, 2, rookery::EngramRuntimeParams{1.0f, 0.0f, 0.0f, 0.0f}, 101);
            sc1.on_post_layer(1, -1, h_div.data(), 2, d_host, 1, nullptr);
            for (int i = 0; i < 2 * d_host; ++i) {
                ROOKERY_CHECK(std::fabs(h_div[i] - h_clean[2 * d_host + i]) < 1e-6f);
            }

            // Different shuffle_salt produces strictly different injection (requiring prefix-cache invalidation!)
            sc1.set_shuffle_salt(0xDEADBEEFULL);
            std::vector<float> h_shuf(4 * d_host, 0.75f);
            sc1.prepare_step({5, 8, 12, 19}, 0, rookery::EngramRuntimeParams{1.0f, 0.0f, 0.0f, 0.0f}, 102);
            sc1.on_post_layer(1, -1, h_shuf.data(), 4, d_host, 1, nullptr);
            float max_shuf_diff = 0.0f;
            for (int i = 0; i < 4 * d_host; ++i) {
                max_shuf_diff = std::max(max_shuf_diff, std::fabs(h_shuf[i] - h_clean[i]));
            }
            ROOKERY_CHECK(max_shuf_diff > 1e-4f);
            sc1.set_shuffle_salt(0);
        }

        std::remove(gguf_iq4.c_str());
        std::remove(gguf_q8.c_str());
        std::remove(rkad_p.c_str());
    }

    std::printf("[PASS] CPU EngramSidecar (NEON matvec, gated inject, IQ4_NL/Q8_0 table, RKAD v3, CompositeLayerHook) unit tests\n");
}

static void test_engram_nvme_async() {
    auto fp32_to_fp16 = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
    };

    const std::string gguf_path = "/tmp/rookery_unit_engram_async.gguf";
    {
        FILE * fp = std::fopen(gguf_path.c_str(), "wb");
        assert(fp != nullptr);
        auto w_u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
        auto w_u64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, fp); };
        auto w_str = [&](const std::string & s) {
            w_u64(s.size());
            std::fwrite(s.data(), 1, s.size(), fp);
        };
        auto w_kv_str = [&](const std::string & k, const std::string & v) {
            w_str(k);
            w_u32(static_cast<uint32_t>(rookery::GgufValType::STRING));
            w_str(v);
        };
        auto w_kv_u64 = [&](const std::string & k, uint64_t v) {
            w_str(k);
            w_u32(static_cast<uint32_t>(rookery::GgufValType::UINT64));
            w_u64(v);
        };
        auto w_kv_arr_u32 = [&](const std::string & k, const std::vector<uint32_t> & v) {
            w_str(k);
            w_u32(static_cast<uint32_t>(rookery::GgufValType::ARRAY));
            w_u32(static_cast<uint32_t>(rookery::GgufValType::UINT32));
            w_u64(v.size());
            for (uint32_t x : v) w_u32(x);
        };
        auto w_kv_arr_u64 = [&](const std::string & k, const std::vector<uint64_t> & v) {
            w_str(k);
            w_u32(static_cast<uint32_t>(rookery::GgufValType::ARRAY));
            w_u32(static_cast<uint32_t>(rookery::GgufValType::UINT64));
            w_u64(v.size());
            for (uint64_t x : v) w_u64(x);
        };

        // 2 layers, ngram=3, heads_per_ngram=4 -> n_cols=8, head_dim=64 -> engram_dim=512
        const uint64_t head_dim = 64;
        const uint64_t total_rows = 2048;
        std::fwrite("GGUF", 1, 4, fp);
        w_u32(3);
        w_u64(1);
        w_u64(8);
        w_kv_str("general.architecture", "unit_async");
        w_kv_u64("unit_async.ple.ngram_size", 3);
        w_kv_u64("unit_async.ple.heads_per_ngram", 4);
        w_kv_u64("unit_async.embedding_length_per_layer_input", head_dim);
        w_kv_arr_u32("unit_async.ple.layers", {2, 6});
        w_kv_arr_u64("unit_async.ple.layer_multipliers", {17ULL, 31ULL, 53ULL, 19ULL, 37ULL, 59ULL});
        w_kv_arr_u32("unit_async.ple.head_offsets",     {0, 128, 256, 384, 512, 640, 768, 896,
                                                         1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920});
        w_kv_arr_u32("unit_async.ple.head_vocab_sizes", {127, 127, 127, 127, 127, 127, 127, 127,
                                                         127, 127, 127, 127, 127, 127, 127, 127});

        w_str("per_layer_token_embd.weight");
        w_u32(2);
        w_u64(head_dim);
        w_u64(total_rows);
        w_u32(static_cast<uint32_t>(rookery::DType::IQ4_NL));
        w_u64(0);

        long pos = std::ftell(fp);
        size_t pad = (32 - (pos % 32)) % 32;
        std::vector<uint8_t> zeros(pad, 0);
        if (pad > 0) std::fwrite(zeros.data(), 1, pad, fp);

        // 2 IQ4_NL blocks per row (head_dim=64 -> 36 bytes/row)
        for (uint64_t r = 0; r < total_rows; ++r) {
            for (int b = 0; b < 2; ++b) {
                uint8_t blk[18]{};
                uint16_t dh = fp32_to_fp16(0.02f * static_cast<float>(((r + b) % 7) + 1));
                std::memcpy(blk, &dh, 2);
                for (int j = 0; j < 16; ++j) {
                    uint8_t lo = static_cast<uint8_t>((r * 3 + b * 5 + j) & 0xFu);
                    uint8_t hi = static_cast<uint8_t>((r * 7 + b * 11 + j + 3) & 0xFu);
                    blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
                std::fwrite(blk, 1, sizeof(blk), fp);
            }
        }
        std::fclose(fp);
    }

    const int n_host_layers = 8;
    const int d_host = 64;
    const std::vector<int> cpu_devs(n_host_layers, -1);

    rookery::EngramSidecar sc;
    sc.init(gguf_path, nullptr, cpu_devs, d_host, 1, 64, "", 0.5f, {2, 6}, "bailingmoe3");

    // 1. Verify RAM-ratio auto-gating protects warm-RAM T=1 and T=32 hot paths
    auto & tbl = sc.mutable_table();
    tbl.set_nvme_prefetch_mode(-1); // auto
    assert(!tbl.table_exceeds_ram());
    assert(!tbl.should_nvme_prefetch(8));   // T=1 warm RAM -> ZERO syscalls!
    assert(!tbl.should_nvme_prefetch(64));  // small RAM-resident table skips OS madvise (parallel GatherPool handles >=64!)
    tbl.set_nvme_prefetch_mode(1);
    assert(tbl.should_nvme_prefetch(1));
    tbl.set_nvme_prefetch_mode(0);
    assert(!tbl.should_nvme_prefetch(256));

    // 2. Compare bit-for-bit parity across:
    //    (A) baseline sync (nvme_prefetch=0, threads=1, async=0)
    //    (B) batched async prefetch + parallel gather (nvme_prefetch=1, threads=4, async=0)
    //    (C) full async layer overlap (nvme_prefetch=1, threads=4, async=1)
    std::vector<int32_t> toks(16);
    for (int i = 0; i < 16; ++i) toks[i] = 10 + i * 7;
    std::vector<float> h_init(16 * d_host);
    for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = 0.35f * std::sin(static_cast<float>(i) * 0.11f);

    auto run_config = [&](int nvme_mode, int threads, int async_mode) -> std::vector<float> {
        tbl.set_nvme_prefetch_mode(nvme_mode);
        tbl.set_parallel_threads(threads);
        sc.set_async_overlap_mode(async_mode);
        sc.reset_profile();
        std::vector<float> h = h_init;
        sc.prepare_step(toks, 0);
        sc.on_post_layer(2, -1, h.data(), 16, d_host, 1, nullptr);
        sc.on_post_layer(6, -1, h.data(), 16, d_host, 1, nullptr);
        sc.flush_async();
        return h;
    };

    const auto h_base   = run_config(0, 1, 0);
    assert(sc.profile().async_steps == 0);
    const auto h_par    = run_config(1, 4, 0);
    assert(sc.profile().async_steps == 0);
    const auto h_async  = run_config(1, 4, 1);
    assert(sc.profile().async_steps == 1);

    assert(h_base == h_par);
    assert(h_base == h_async);

    // 3. Verify scale == 0 skips async completely and leaves hidden state untouched
    {
        tbl.set_nvme_prefetch_mode(1);
        sc.set_async_overlap_mode(1);
        sc.reset_profile();
        std::vector<float> h = h_init;
        sc.prepare_step(toks, 0, rookery::EngramRuntimeParams{0.0f, 0.0f, 0.0f, 0.0f}, 0);
        assert(sc.profile().async_steps == 0);
        sc.on_post_layer(2, -1, h.data(), 16, d_host, 1, nullptr);
        sc.on_post_layer(6, -1, h.data(), 16, d_host, 1, nullptr);
        assert(h == h_init);
    }

    // 4. Verify back-to-back prepare_step without intervening on_post_layer flushes cleanly
    {
        tbl.set_nvme_prefetch_mode(1);
        sc.set_async_overlap_mode(1);
        sc.prepare_step({5, 11, 17, 23}, 0);
        sc.prepare_step(toks, 0); // must flush prior async job cleanly before overwriting scratch
        std::vector<float> h = h_init;
        sc.on_post_layer(2, -1, h.data(), 16, d_host, 1, nullptr);
        sc.on_post_layer(6, -1, h.data(), 16, d_host, 1, nullptr);
        sc.flush_async();
        assert(h == h_base);
    }

    // 5. Verify prepare_batch_step with async overlap matches sync bit-for-bit
    {
        std::vector<int> sids = {0, 1, 0, 2, 1, 3, 2, 0};
        std::vector<int32_t> btoks = {5, 12, 9, 31, 4, 19, 27, 8};
        std::vector<int32_t> bpos  = {0, 0, 1, 0, 1, 0, 1, 2};
        std::vector<rookery::EngramRuntimeParams> bp(8, rookery::EngramRuntimeParams{1.0f, 0.0f, 0.0f, 0.0f});
        bp[3].scale = 0.0f;
        std::vector<float> hb_init(8 * d_host, 0.25f);

        sc.clear_all_sequences();
        tbl.set_nvme_prefetch_mode(0);
        tbl.set_parallel_threads(1);
        sc.set_async_overlap_mode(0);
        std::vector<float> hb_sync = hb_init;
        sc.prepare_batch_step(sids, btoks, bpos, bp);
        sc.on_post_layer(2, -1, hb_sync.data(), 8, d_host, 1, nullptr);
        sc.on_post_layer(6, -1, hb_sync.data(), 8, d_host, 1, nullptr);

        sc.clear_all_sequences();
        tbl.set_nvme_prefetch_mode(1);
        tbl.set_parallel_threads(4);
        sc.set_async_overlap_mode(1);
        std::vector<float> hb_async = hb_init;
        sc.prepare_batch_step(sids, btoks, bpos, bp);
        sc.on_post_layer(2, -1, hb_async.data(), 8, d_host, 1, nullptr);
        sc.on_post_layer(6, -1, hb_async.data(), 8, d_host, 1, nullptr);
        sc.flush_async();

        assert(hb_sync == hb_async);
        // Slot 3 (scale == 0) untouched
        for (int d = 0; d < d_host; ++d) assert(hb_async[3 * d_host + d] == 0.25f);
    }

    std::remove(gguf_path.c_str());
    std::printf("[PASS] Engram async NVMe prefetch (%s), persistent parallel gather & layer-overlap unit tests\n",
                tbl.nvme_prefetch_backend_name());
}

static void test_sampler_penalties() {
    // 1. Default zero-overhead greedy parity
    {
        rookery::SamplingParams sp;
        sp.temperature = 0.0f;
        rookery::Sampler s(sp);
        assert(!s.has_penalties());
        assert(s.is_greedy());
        std::vector<float> logits = {1.0f, 5.0f, 4.0f, -2.0f};
        assert(s.sample(logits) == 1);
        s.observe_token(1);
        assert(s.sample(logits) == 1);
    }
    // 2. Presence penalty flips argmax once token is observed
    {
        rookery::SamplingParams sp;
        sp.temperature      = 0.0f;
        sp.presence_penalty = 1.5f;
        rookery::Sampler s(sp);
        assert(s.has_penalties());
        assert(!s.is_greedy());
        std::vector<float> logits = {1.0f, 5.0f, 4.0f, -2.0f};
        assert(s.sample(logits) == 1);
        s.observe_token(1); // 5.0 - 1.5 = 3.5 < 4.0
        assert(s.sample(logits) == 2);
    }
    // 3. Frequency penalty scales with count and expires outside penalty_last_n window
    {
        rookery::SamplingParams sp;
        sp.temperature       = 0.0f;
        sp.frequency_penalty = 0.6f;
        sp.penalty_last_n    = 2;
        rookery::Sampler s(sp);
        std::vector<float> logits = {0.0f, 5.0f, 4.0f, 0.0f};
        s.observe_token(1); // cnt[1]=1 -> 4.4 > 4.0
        assert(s.sample(logits) == 1);
        s.observe_token(1); // cnt[1]=2 -> 3.8 < 4.0
        assert(s.sample(logits) == 2);
        s.observe_token(3); // window=[1,3], cnt[1]=1 -> 4.4 > 4.0
        assert(s.sample(logits) == 1);
    }
    // 4. Repetition penalty handles both positive (divide) and negative (multiply) logits
    {
        rookery::SamplingParams sp;
        sp.temperature        = 0.0f;
        sp.repetition_penalty = 2.0f;
        rookery::Sampler s(sp);
        std::vector<float> pos_logits = {1.0f, 5.0f, 3.0f};
        s.observe_token(1); // 5.0 / 2.0 = 2.5 < 3.0
        assert(s.sample(pos_logits) == 2);

        s.reset_history();
        std::vector<float> neg_logits = {-5.0f, -2.0f, -3.0f};
        s.observe_token(1); // -2.0 * 2.0 = -4.0 < -3.0
        assert(s.sample(neg_logits) == 2);
    }
    std::printf("[PASS] Sampler presence/frequency/repetition penalty unit tests\n");
}

static void test_rknpu_engine() {
    auto & npu = rookery::cpu::RknpuEngine::instance();
    rookery::cpu::ThreadPool pool(4);
    if (!npu.available()) {
        rookery::cpu::CpuTensor dummy{};
        assert(!npu.should_offload(dummy, 32));
        assert(!npu.linear(pool, dummy, nullptr, nullptr, 32));
        assert(!npu.gated_ffn(&pool, dummy, dummy, dummy, nullptr, nullptr, 32, false));
        assert(!npu.ensure_gated_ffn_cached(pool, dummy, dummy, dummy));
        assert(!npu.batched_head_proj(pool, dummy, nullptr, nullptr, 32));
        assert(!npu.flash_attn_mla(pool, nullptr, nullptr, rookery::KvCacheType::Q8_0, nullptr, nullptr, 32, 4, 1.0f));
        assert(!npu.flash_attn_gqa(pool, nullptr, nullptr, nullptr, rookery::KvCacheType::Q8_0, nullptr, nullptr, 32, 8, 2, 256, 64, 0));
        std::printf("[PASS] RK3588 NPU stub contract unit tests (no rknpu device)\n");
        return;
    }

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    // 1. linear + linear_multi (including small CPU fallback spec)
    {
        const int T = 32, K = 512, N1 = 256, N2 = 384, N3 = 32;
        std::vector<float> x(T * K), w1(N1 * K), w2(N2 * K), w3(N3 * K);
        for (size_t i = 0; i < x.size(); ++i)  x[i]  = 0.5f * std::sin(static_cast<float>(i) * 0.07f);
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = 0.25f * std::cos(static_cast<float>(i) * 0.03f);
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = 0.25f * std::sin(static_cast<float>(i) * 0.05f);
        for (size_t i = 0; i < w3.size(); ++i) w3[i] = 0.25f * std::cos(static_cast<float>(i) * 0.09f);

        rookery::cpu::CpuTensor tw1{w1.data(), rookery::DType::F32, {K, N1, 1, 1}, w1.size() * 4};
        rookery::cpu::CpuTensor tw2{w2.data(), rookery::DType::F32, {K, N2, 1, 1}, w2.size() * 4};
        rookery::cpu::CpuTensor tw3{w3.data(), rookery::DType::F32, {K, N3, 1, 1}, w3.size() * 4};

        auto ref_mm = [&](const std::vector<float> & W, int N) {
            std::vector<float> y(T * N, 0.0f);
            for (int t = 0; t < T; ++t)
                for (int n = 0; n < N; ++n) {
                    float s = 0.0f;
                    for (int k = 0; k < K; ++k) s += x[t * K + k] * W[n * K + k];
                    y[t * N + n] = s;
                }
            return y;
        };

        std::vector<float> y1(T * N1), y2(T * N2), y3(T * N3);
        assert(npu.linear(pool, tw1, x.data(), y1.data(), T));
        assert(rel_l2(y1, ref_mm(w1, N1)) < 0.02);

        const rookery::cpu::LinearSpec specs[3] = {{&tw1, y1.data()}, {&tw2, y2.data()}, {&tw3, y3.data()}};
        assert(npu.linear_multi(pool, specs, 3, x.data(), T));
        assert(rel_l2(y1, ref_mm(w1, N1)) < 0.02);
        assert(rel_l2(y2, ref_mm(w2, N2)) < 0.02);
        assert(rel_l2(y3, ref_mm(w3, N3)) < 1e-4); // small spec runs exact CPU fallback
    }

    // 2. gated_ffn (SwiGLU + GeGLU-tanh + ensure_gated_ffn_cached)
    {
        const int T = 32, H = 512, F = 512;
        std::vector<float> x(T * H), wg(F * H), wu(F * H), wd(H * F);
        for (size_t i = 0; i < x.size(); ++i)  x[i]  = 0.4f * std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < wg.size(); ++i) wg[i] = 0.15f * std::cos(static_cast<float>(i) * 0.04f);
        for (size_t i = 0; i < wu.size(); ++i) wu[i] = 0.15f * std::sin(static_cast<float>(i) * 0.06f);
        for (size_t i = 0; i < wd.size(); ++i) wd[i] = 0.15f * std::cos(static_cast<float>(i) * 0.08f);

        rookery::cpu::CpuTensor twg{wg.data(), rookery::DType::F32, {H, F, 1, 1}, wg.size() * 4};
        rookery::cpu::CpuTensor twu{wu.data(), rookery::DType::F32, {H, F, 1, 1}, wu.size() * 4};
        rookery::cpu::CpuTensor twd{wd.data(), rookery::DType::F32, {F, H, 1, 1}, wd.size() * 4};
        assert(npu.ensure_gated_ffn_cached(pool, twg, twu, twd, 0));

        for (int mode = 0; mode < 2; ++mode) {
            const bool is_geglu = (mode == 1);
            std::vector<float> ref(T * H, 0.0f);
            for (int t = 0; t < T; ++t) {
                std::vector<float> hid(F);
                for (int f = 0; f < F; ++f) {
                    float g = 0.0f, u = 0.0f;
                    for (int h = 0; h < H; ++h) {
                        g += x[t * H + h] * wg[f * H + h];
                        u += x[t * H + h] * wu[f * H + h];
                    }
                    if (is_geglu) {
                        const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
                        hid[f] = 0.5f * g * (1.0f + std::tanh(c)) * u;
                    } else {
                        hid[f] = (g / (1.0f + std::exp(-g))) * u;
                    }
                }
                for (int h = 0; h < H; ++h) {
                    float s = 0.0f;
                    for (int f = 0; f < F; ++f) s += hid[f] * wd[h * F + f];
                    ref[t * H + h] = s;
                }
            }
            std::vector<float> out(T * H, 0.0f);
            assert(npu.gated_ffn(&pool, twg, twu, twd, x.data(), out.data(), T, is_geglu, 0.0f));
            assert(rel_l2(out, ref) < 0.025);
        }
    }

    // 3. batched_head_proj (K=128, M=512, n_heads=4)
    {
        const int T = 32, K = 128, M = 512, NH = 4;
        std::vector<float> x(T * NH * K), w(NH * M * K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.5f * std::sin(static_cast<float>(i) * 0.09f);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.2f * std::cos(static_cast<float>(i) * 0.05f);
        rookery::cpu::CpuTensor tw{w.data(), rookery::DType::F32, {K, M, NH, 1}, w.size() * 4};

        std::vector<float> ref(T * NH * M, 0.0f), out(T * NH * M, 0.0f);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < NH; ++h)
                for (int m = 0; m < M; ++m) {
                    float s = 0.0f;
                    for (int k = 0; k < K; ++k) s += x[(t * NH + h) * K + k] * w[(h * M + m) * K + k];
                    ref[(t * NH + h) * M + m] = s;
                }
        assert(npu.batched_head_proj(pool, tw, x.data(), out.data(), T));
        assert(rel_l2(out, ref) < 0.01);
    }

    // 4. flash_attn_mla (T=64, n_heads=8, d_k=576, d_v=512, Q8_0 KV, causal)
    {
        const int T = 64, NH = 8, DK = 576, DV = 512;
        const float scale = 1.0f / std::sqrt(192.0f);
        std::vector<float> q(T * NH * DK), kv_f32(T * DK);
        std::vector<int32_t> pos(T);
        std::vector<rookery::cpu::CpuMlaKv576Q8Pos> kvc(T);
        for (int t = 0; t < T; ++t) pos[t] = t;
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.5f * std::sin(static_cast<float>(i) * 0.11f);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < DK; ++d) kv_f32[t * DK + d] = 0.4f * std::cos(static_cast<float>(t * DK + d) * 0.07f);
            std::vector<rookery::cpu::CpuActQ8_0> q8(DK / 32);
            rookery::cpu::quantize_row_q8_0(kv_f32.data() + t * DK, q8.data(), DK);
            for (int b = 0; b < 18; ++b) {
                std::memcpy(kvc[t].qs + b * 32, q8[b].qs, 32);
                kvc[t].d[b] = rookery::cpu::f32_to_f16(q8[b].d);
            }
        }
        std::vector<float> ref(T * NH * DV, 0.0f), out(T * NH * DV, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < NH; ++h) {
                std::vector<float> sc(t + 1);
                float mx = -1e30f;
                for (int p = 0; p <= t; ++p) {
                    float s = 0.0f;
                    for (int d = 0; d < DK; ++d) s += q[(t * NH + h) * DK + d] * kv_f32[p * DK + d];
                    sc[p] = s * scale;
                    mx = std::max(mx, sc[p]);
                }
                float l = 0.0f;
                for (int p = 0; p <= t; ++p) { sc[p] = std::exp(sc[p] - mx); l += sc[p]; }
                for (int d = 0; d < DV; ++d) {
                    float acc = 0.0f;
                    for (int p = 0; p <= t; ++p) acc += (sc[p] / l) * kv_f32[p * DK + d];
                    ref[(t * NH + h) * DV + d] = acc;
                }
            }
        }
        assert(npu.flash_attn_mla(pool, q.data(), kvc.data(), rookery::KvCacheType::Q8_0, pos.data(), out.data(), T, NH, scale));
        const double err_mla = rel_l2(out, ref);
        assert(err_mla < 0.03);
    }

    // 5. flash_attn_gqa (T=64, n_head=8, n_kv=2, head_dim=256, Q8_0 KV, full + SWA=32)
    {
        const int T = 64, NH = 8, NKV = 2, HD = 256, GQA = NH / NKV;
        const size_t q8_stride = static_cast<size_t>(HD) + (((static_cast<size_t>(HD >> 5) * 2u) + 31u) & ~size_t(31));
        std::vector<float> q(T * NH * HD), kf(T * NKV * HD), vf(T * NKV * HD);
        std::vector<uint8_t> k_cache(T * NKV * q8_stride, 0), v_cache(T * NKV * q8_stride, 0);
        std::vector<int32_t> pos(T);
        for (int t = 0; t < T; ++t) pos[t] = t;
        for (size_t i = 0; i < q.size(); ++i)  q[i]  = 0.35f * std::sin(static_cast<float>(i) * 0.09f);
        for (size_t i = 0; i < kf.size(); ++i) kf[i] = 0.35f * std::cos(static_cast<float>(i) * 0.07f);
        for (size_t i = 0; i < vf.size(); ++i) vf[i] = 0.35f * std::sin(static_cast<float>(i) * 0.13f);
        for (int t = 0; t < T; ++t) {
            for (int kvh = 0; kvh < NKV; ++kvh) {
                const size_t idx = static_cast<size_t>(t) * NKV + kvh;
                std::vector<rookery::cpu::CpuActQ8_0> qk(HD / 32), qv(HD / 32);
                rookery::cpu::quantize_row_q8_0(kf.data() + idx * HD, qk.data(), HD);
                rookery::cpu::quantize_row_q8_0(vf.data() + idx * HD, qv.data(), HD);
                auto * kp = k_cache.data() + idx * q8_stride;
                auto * vp = v_cache.data() + idx * q8_stride;
                auto * kd = reinterpret_cast<uint16_t *>(kp + HD);
                auto * vd = reinterpret_cast<uint16_t *>(vp + HD);
                for (int b = 0; b < HD / 32; ++b) {
                    std::memcpy(kp + b * 32, qk[b].qs, 32); kd[b] = rookery::cpu::f32_to_f16(qk[b].d);
                    std::memcpy(vp + b * 32, qv[b].qs, 32); vd[b] = rookery::cpu::f32_to_f16(qv[b].d);
                }
            }
        }
        for (int swa : {0, 32}) {
            std::vector<float> ref(T * NH * HD, 0.0f), out(T * NH * HD, 0.0f);
            for (int t = 0; t < T; ++t) {
                const int p0 = (swa > 0 && t - swa + 1 > 0) ? (t - swa + 1) : 0;
                for (int h = 0; h < NH; ++h) {
                    const int kvh = h / GQA;
                    std::vector<float> sc(t - p0 + 1);
                    float mx = -1e30f;
                    for (int p = p0; p <= t; ++p) {
                        float s = 0.0f;
                        for (int d = 0; d < HD; ++d) s += q[(t * NH + h) * HD + d] * kf[(p * NKV + kvh) * HD + d];
                        sc[p - p0] = s;
                        mx = std::max(mx, s);
                    }
                    float l = 0.0f;
                    for (float & v : sc) { v = std::exp(v - mx); l += v; }
                    for (int d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (int p = p0; p <= t; ++p) acc += (sc[p - p0] / l) * vf[(p * NKV + kvh) * HD + d];
                        ref[(t * NH + h) * HD + d] = acc;
                    }
                }
            }
            assert(npu.flash_attn_gqa(pool, q.data(), k_cache.data(), v_cache.data(), rookery::KvCacheType::Q8_0,
                                      pos.data(), out.data(), T, NH, NKV, HD, T, swa));
            const double err_gqa = rel_l2(out, ref);
            assert(err_gqa < 0.03);
        }
    }

    npu.clear_cache();
    std::printf("[PASS] RK3588 NPU engine (linear, linear_multi, gated_ffn SwiGLU/GeGLU, batched_head_proj, Flash-Attn MLA & GQA/SWA) unit tests\n");
}

static void test_prefix_cache_memory_invalidation_and_registry() {
    using namespace rookery;

    auto make_key = [](float scale, float gate_bias, float delta_clip, uint64_t salt,
                       uint64_t prov_fp = 0x1111222233334444ULL,
                       uint64_t adap_fp = 0xAAAABBBBCCCCDDDDULL,
                       const std::string & resmoe_path = "", float resmoe_scale = 0.0f) {
        MemoryStateKey k;
        EngramMemoryKey ek;
        ek.provider_fingerprint = prov_fp;
        ek.adapter_fingerprint  = adap_fp;
        ek.shuffle_salt         = salt;
        ek.scale                = scale;
        ek.gate_bias            = gate_bias;
        ek.delta_clip_ratio     = delta_clip;
        k.engrams.push_back(ek);
        k.resmoe_path  = resmoe_path;
        k.resmoe_scale = resmoe_scale;
        return k;
    };

    // 1. Fingerprint determinism & -0.0f normalization
    {
        auto k_pos = make_key(0.0f, 0.0f, 0.0f, 0);
        auto k_neg = make_key(-0.0f, -0.0f, -0.0f, 0);
        ROOKERY_CHECK(k_pos == k_neg);
        ROOKERY_CHECK(k_pos.fingerprint() == k_neg.fingerprint());

        ROOKERY_CHECK(make_key(0.0f, 0.0f, 0.0f, 0).fingerprint() != make_key(1.0f, 0.0f, 0.0f, 0).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0).fingerprint() != make_key(1.0f, -1.5f, 0.0f, 0).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0).fingerprint() != make_key(1.0f, 0.0f, 0.15f, 0).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0).fingerprint() != make_key(1.0f, 0.0f, 0.0f, 0xDEADBEEFULL).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0, 1, 2).fingerprint() != make_key(1.0f, 0.0f, 0.0f, 0, 99, 2).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0, 1, 2).fingerprint() != make_key(1.0f, 0.0f, 0.0f, 0, 1, 99).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0, 1, 2, "rm.gguf", 1.0f).fingerprint() !=
                      make_key(1.0f, 0.0f, 0.0f, 0, 1, 2, "rm.gguf", 0.5f).fingerprint());
        ROOKERY_CHECK(make_key(1.0f, 0.0f, 0.0f, 0, 1, 2, "rm_a.gguf", 1.0f).fingerprint() !=
                      make_key(1.0f, 0.0f, 0.0f, 0, 1, 2, "rm_b.gguf", 1.0f).fingerprint());
    }

    const std::vector<int32_t> seq_abcde = {10, 20, 30, 40, 50};
    const std::vector<int32_t> seq_abcxy = {10, 20, 30, 99, 100};

    auto seed_cache = [&](PrefixCacheState & st, const MemoryStateKey & k) {
        st.invalidate();
        st.commit(seq_abcde, k, seq_abcde.size(), 51);
        st.save_checkpoint(StateCheckpoint{3, std::string("cp_abc")});
        st.save_checkpoint(StateCheckpoint{5, std::string("cp_abcde")});
        ROOKERY_CHECK(st.checkpoints.size() == 2);
    };

    // 2. scale=0 -> scale=1 MUST refuse reuse & wipe checkpoints
    {
        PrefixCacheState st;
        seed_cache(st, make_key(0.0f, 0.0f, 0.0f, 0));
        auto p = st.plan_reuse(seq_abcde, make_key(1.0f, 0.0f, 0.0f, 0), true, -1, false);
        ROOKERY_CHECK(p.memory_mismatch);
        ROOKERY_CHECK(p.needs_reset);
        ROOKERY_CHECK(p.reuse_pos == 0);
        ROOKERY_CHECK(p.restored_cp == nullptr);
        ROOKERY_CHECK(st.checkpoints.empty());
        ROOKERY_CHECK(st.cached_tokens.empty());
    }

    // 3. scale=1 -> scale=0 MUST refuse reuse & wipe checkpoints
    {
        PrefixCacheState st;
        seed_cache(st, make_key(1.0f, 0.0f, 0.0f, 0));
        auto p = st.plan_reuse(seq_abcde, make_key(0.0f, 0.0f, 0.0f, 0), true, -1, false);
        ROOKERY_CHECK(p.memory_mismatch);
        ROOKERY_CHECK(p.needs_reset);
        ROOKERY_CHECK(p.reuse_pos == 0);
        ROOKERY_CHECK(st.checkpoints.empty());
    }

    // 4. Different shuffle_salt MUST refuse reuse
    {
        PrefixCacheState st;
        seed_cache(st, make_key(1.0f, 0.0f, 0.0f, 0));
        auto p = st.plan_reuse(seq_abcde, make_key(1.0f, 0.0f, 0.0f, 0xDEADBEEFULL), true, -1, false);
        ROOKERY_CHECK(p.memory_mismatch);
        ROOKERY_CHECK(p.reuse_pos == 0);
        ROOKERY_CHECK(st.checkpoints.empty());
    }

    // 5. Different gate_bias or delta_clip MUST refuse reuse
    {
        PrefixCacheState st;
        seed_cache(st, make_key(1.0f, -1.0f, 0.2f, 0));
        auto p1 = st.plan_reuse(seq_abcde, make_key(1.0f, -2.0f, 0.2f, 0), true, -1, false);
        ROOKERY_CHECK(p1.memory_mismatch && p1.reuse_pos == 0 && st.checkpoints.empty());

        seed_cache(st, make_key(1.0f, -1.0f, 0.2f, 0));
        auto p2 = st.plan_reuse(seq_abcde, make_key(1.0f, -1.0f, 0.1f, 0), true, -1, false);
        ROOKERY_CHECK(p2.memory_mismatch && p2.reuse_pos == 0 && st.checkpoints.empty());
    }

    // 6. Different table content (same-provider swap), artifact (.rkex/.rkim), hook layers, addressing config, or resmoe MUST refuse reuse
    {
        PrefixCacheState st;
        const auto base_k = make_key(1.0f, 0.0f, 0.0f, 0, 1, 2);

        // 6a. Same-provider table swap (provider_fingerprint equal, table_content_fingerprint differs)
        {
            auto k_swap = base_k;
            k_swap.engrams[0].table_content_fingerprint = 0xCAFEBABE12345678ULL;
            seed_cache(st, base_k);
            auto p = st.plan_reuse(seq_abcde, k_swap, true, -1, false);
            ROOKERY_CHECK(p.memory_mismatch && p.needs_reset && p.reuse_pos == 0 && st.checkpoints.empty());
        }
        // 6b. Adapter / provider / .rkex/.rkim artifact identity swap
        {
            auto k_prov = base_k; k_prov.engrams[0].provider_fingerprint = 999;
            seed_cache(st, base_k);
            auto p1 = st.plan_reuse(seq_abcde, k_prov, true, -1, false);
            ROOKERY_CHECK(p1.memory_mismatch && p1.reuse_pos == 0 && st.checkpoints.empty());

            auto k_adap = base_k; k_adap.engrams[0].adapter_fingerprint = 888;
            seed_cache(st, base_k);
            auto p2 = st.plan_reuse(seq_abcde, k_adap, true, -1, false);
            ROOKERY_CHECK(p2.memory_mismatch && p2.reuse_pos == 0 && st.checkpoints.empty());

            auto k_art = base_k; k_art.engrams[0].artifact_identity_fingerprint = 0x7777ULL;
            seed_cache(st, base_k);
            auto p3 = st.plan_reuse(seq_abcde, k_art, true, -1, false);
            ROOKERY_CHECK(p3.memory_mismatch && p3.reuse_pos == 0 && st.checkpoints.empty());
        }
        // 6c. Hook-set / target layer placement swap & addressing/tokenizer config swap
        {
            auto k_hl = base_k; k_hl.engrams[0].hook_layers_fingerprint = 0x4242ULL;
            seed_cache(st, base_k);
            auto p1 = st.plan_reuse(seq_abcde, k_hl, true, -1, false);
            ROOKERY_CHECK(p1.memory_mismatch && p1.reuse_pos == 0 && st.checkpoints.empty());

            auto k_addr = base_k; k_addr.engrams[0].addressing_fingerprint = 0x9191ULL;
            seed_cache(st, base_k);
            auto p2 = st.plan_reuse(seq_abcde, k_addr, true, -1, false);
            ROOKERY_CHECK(p2.memory_mismatch && p2.reuse_pos == 0 && st.checkpoints.empty());
        }
        // 6d. ResMoE scale swap
        {
            seed_cache(st, make_key(1.0f, 0.0f, 0.0f, 0, 1, 2, "/tmp/rm.gguf", 1.0f));
            auto p = st.plan_reuse(seq_abcde, make_key(1.0f, 0.0f, 0.0f, 0, 1, 2, "/tmp/rm.gguf", 0.0f), true, -1, false);
            ROOKERY_CHECK(p.memory_mismatch && p.reuse_pos == 0 && st.checkpoints.empty());
        }
    }

    // 7. Rollback + divergent continuation MUST prune checkpoints > reuse_pos and NEVER reuse stale branch
    {
        PrefixCacheState st;
        const auto k = make_key(1.0f, -1.5f, 0.25f, 0);
        seed_cache(st, k);

        // Request 2 diverges after pos 3: [10,20,30,99,100]
        auto p_div = st.plan_reuse(seq_abcxy, k, true, -1, false);
        ROOKERY_CHECK(!p_div.memory_mismatch);
        ROOKERY_CHECK(p_div.common == 3);
        ROOKERY_CHECK(p_div.reuse_pos == 3);
        ROOKERY_CHECK(p_div.restored_cp != nullptr);
        ROOKERY_CHECK(std::any_cast<std::string>(p_div.restored_cp->payload) == "cp_abc");
        // Checkpoint at pos=5 from [10,20,30,40,50] MUST have been pruned!
        ROOKERY_CHECK(st.checkpoints.size() == 1 && st.checkpoints[0].pos == 3);

        // Commit divergent branch & save its pos=5 checkpoint
        st.commit(seq_abcxy, k, seq_abcxy.size(), -1);
        st.save_checkpoint(StateCheckpoint{5, std::string("cp_abcxy")});

        // Request 3 returns to [10,20,30,40,50]: MUST only match pos=3, NEVER reuse pos=5 from abcxy!
        auto p_back = st.plan_reuse(seq_abcde, k, true, -1, false);
        ROOKERY_CHECK(!p_back.memory_mismatch);
        ROOKERY_CHECK(p_back.common == 3);
        ROOKERY_CHECK(p_back.reuse_pos == 3);
        ROOKERY_CHECK(p_back.restored_cp != nullptr);
        ROOKERY_CHECK(std::any_cast<std::string>(p_back.restored_cp->payload) == "cp_abc");
        ROOKERY_CHECK(st.checkpoints.size() == 1 && st.checkpoints[0].pos == 3);
    }

    // 8. SWA safe rollback limit enforcement (refuse rollback deeper than SWA ring capacity)
    {
        PrefixCacheState st;
        const auto k = make_key(0.0f, 0.0f, 0.0f, 0);
        std::vector<int32_t> long_seq(200, 7);
        std::vector<int32_t> short_div = {7, 7, 7, 7, 7, 99};
        st.commit(long_seq, k, 0, -1);
        st.save_checkpoint(StateCheckpoint{5, std::string("cp_5")});
        // Rollback distance = 200 - 5 = 195 >= safe_lim(64) -> MUST refuse reuse!
        auto p = st.plan_reuse(short_div, k, true, 64, false);
        ROOKERY_CHECK(!p.memory_mismatch);
        ROOKERY_CHECK(p.needs_reset);
        ROOKERY_CHECK(p.reuse_pos == 0);
        ROOKERY_CHECK(st.checkpoints.empty());
    }

    // 9. ModelRegistry sanity check
    {
        auto archs = supported_architectures(true);
        ROOKERY_CHECK(!archs.empty());
        ModelLoadOpts bad;
        bad.arch = "nonexistent_test_arch_xyz";
        bool threw = false;
        try {
            (void) create_model(bad);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        ROOKERY_CHECK(threw);
    }

    std::printf("[PASS] Prefix-cache memory invalidation (scale/salt/gate_bias/delta_clip/resmoe/rollback/SWA) & ModelRegistry unit tests\n");
}

static void test_unified_standard_gqa_qwen2() {
    using namespace rookery;

    const int n_layers = 2;
    const int n_embd   = 256;
    const int n_head   = 2;
    const int n_kv     = 1;
    const int head_dim = 128;
    const int n_ff     = 512;
    const int n_vocab  = 64;
    const int q_dim    = n_head * head_dim;
    const int kv_dim   = n_kv * head_dim;

    auto fp32_to_fp16 = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
    };

    auto write_synthetic_qwen2 = [&](const std::string & path, bool use_f16) {
        struct SynTensor {
            std::string           name;
            std::vector<uint64_t> dims;
            DType                 dtype;
            std::vector<uint8_t>  bytes;
        };
        std::vector<SynTensor> tensors;

        auto add_f32_1d = [&](const std::string & name, int n, float base_val, float step) {
            SynTensor t;
            t.name  = name;
            t.dims  = {static_cast<uint64_t>(n)};
            t.dtype = DType::F32;
            t.bytes.resize(static_cast<size_t>(n) * sizeof(float));
            auto * p = reinterpret_cast<float *>(t.bytes.data());
            for (int i = 0; i < n; ++i) p[i] = base_val + step * std::sin(0.13f * static_cast<float>(i + 1));
            tensors.push_back(std::move(t));
        };

        auto add_mat_2d = [&](const std::string & name, int K, int M, uint32_t seed) {
            ROOKERY_CHECK((K % 32) == 0);
            SynTensor t;
            t.name = name;
            t.dims = {static_cast<uint64_t>(K), static_cast<uint64_t>(M)};
            uint32_t rng = seed;
            auto next_i8 = [&]() -> int8_t {
                rng = rng * 1664525u + 1013904223u;
                return static_cast<int8_t>(static_cast<int>((rng >> 24) % 31) - 15);
            };
            if (use_f16) {
                t.dtype = DType::F16;
                t.bytes.resize(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t));
                auto * p = reinterpret_cast<uint16_t *>(t.bytes.data());
                for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) {
                    p[i] = fp32_to_fp16(0.015f * static_cast<float>(next_i8()));
                }
            } else {
                t.dtype = DType::Q8_0;
                const size_t nblk = static_cast<size_t>(M) * static_cast<size_t>(K / 32);
                t.bytes.resize(nblk * sizeof(BlockQ8_0));
                auto * blks = reinterpret_cast<BlockQ8_0 *>(t.bytes.data());
                const uint16_t scale_h = fp32_to_fp16(0.015f);
                for (size_t b = 0; b < nblk; ++b) {
                    blks[b].d = scale_h;
                    for (int j = 0; j < 32; ++j) blks[b].qs[j] = next_i8();
                }
            }
            tensors.push_back(std::move(t));
        };

        add_mat_2d("token_embd.weight", n_embd, n_vocab, 101u);
        add_f32_1d("output_norm.weight", n_embd, 1.0f, 0.05f);
        add_mat_2d("output.weight", n_embd, n_vocab, 202u);

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = 1000u + static_cast<uint32_t>(il) * 100u;
            add_f32_1d(p + "attn_norm.weight", n_embd, 1.0f, 0.04f);
            add_f32_1d(p + "ffn_norm.weight",  n_embd, 1.0f, -0.04f);
            add_mat_2d(p + "attn_q.weight",      n_embd, q_dim,  s + 1);
            add_mat_2d(p + "attn_k.weight",      n_embd, kv_dim, s + 2);
            add_mat_2d(p + "attn_v.weight",      n_embd, kv_dim, s + 3);
            add_mat_2d(p + "attn_output.weight", q_dim,  n_embd, s + 4);
            add_f32_1d(p + "attn_q.bias", q_dim,  0.01f, 0.02f);
            add_f32_1d(p + "attn_k.bias", kv_dim, -0.01f, 0.015f);
            add_f32_1d(p + "attn_v.bias", kv_dim, 0.005f, 0.01f);
            add_mat_2d(p + "ffn_gate.weight", n_embd, n_ff,   s + 5);
            add_mat_2d(p + "ffn_up.weight",   n_embd, n_ff,   s + 6);
            add_mat_2d(p + "ffn_down.weight", n_ff,   n_embd, s + 7);
        }

        FILE * fp = std::fopen(path.c_str(), "wb");
        ROOKERY_CHECK(fp != nullptr);
        auto w_u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
        auto w_u64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, fp); };
        auto w_f32 = [&](float v)    { std::fwrite(&v, 4, 1, fp); };
        auto w_str = [&](const std::string & s) {
            w_u64(s.size());
            std::fwrite(s.data(), 1, s.size(), fp);
        };
        auto w_kv_str = [&](const std::string & k, const std::string & v) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::STRING)); w_str(v);
        };
        auto w_kv_u64 = [&](const std::string & k, uint64_t v) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::UINT64)); w_u64(v);
        };
        auto w_kv_f32 = [&](const std::string & k, float v) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::FLOAT32)); w_f32(v);
        };

        const char magic[4] = {'G', 'G', 'U', 'F'};
        std::fwrite(magic, 1, 4, fp);
        w_u32(3u);
        w_u64(static_cast<uint64_t>(tensors.size()));
        w_u64(10u);

        w_kv_str("general.architecture", "qwen2");
        w_kv_str("general.name", use_f16 ? "unit-qwen2-f16" : "unit-qwen2-q8");
        w_kv_u64("qwen2.block_count", n_layers);
        w_kv_u64("qwen2.embedding_length", n_embd);
        w_kv_u64("qwen2.feed_forward_length", n_ff);
        w_kv_u64("qwen2.attention.head_count", n_head);
        w_kv_u64("qwen2.attention.head_count_kv", n_kv);
        w_kv_u64("qwen2.attention.key_length", head_dim);
        w_kv_f32("qwen2.rope.freq_base", 1000000.0f);
        w_kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);

        std::vector<uint64_t> offsets(tensors.size(), 0);
        uint64_t cur_off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            offsets[i] = cur_off;
            const uint64_t sz = tensors[i].bytes.size();
            cur_off += (sz + 31u) & ~uint64_t(31u);
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            w_str(tensors[i].name);
            w_u32(static_cast<uint32_t>(tensors[i].dims.size()));
            for (uint64_t d : tensors[i].dims) w_u64(d);
            w_u32(static_cast<uint32_t>(tensors[i].dtype));
            w_u64(offsets[i]);
        }
        const long pos_now = std::ftell(fp);
        const long pad = (32 - (pos_now % 32)) % 32;
        for (long i = 0; i < pad; ++i) { uint8_t z = 0; std::fwrite(&z, 1, 1, fp); }
        for (size_t i = 0; i < tensors.size(); ++i) {
            std::fwrite(tensors[i].bytes.data(), 1, tensors[i].bytes.size(), fp);
            const size_t tpad = (32 - (tensors[i].bytes.size() % 32)) % 32;
            for (size_t j = 0; j < tpad; ++j) { uint8_t z = 0; std::fwrite(&z, 1, 1, fp); }
        }
        std::fclose(fp);
    };

    const std::string gguf_f16 = "/tmp/rookery_unit_qwen2_f16.gguf";
    const std::string gguf_q8  = "/tmp/rookery_unit_qwen2_q8.gguf";
    write_synthetic_qwen2(gguf_f16, true);
    write_synthetic_qwen2(gguf_q8,  false);

    const std::vector<int32_t> prompt_short = {3, 17, 42, 9}; // T=4 (exercises Split-K MSA path on CUDA)
    const std::vector<int32_t> pos_short    = {0, 1, 2, 3};
    const std::vector<int32_t> prompt_long  = {3, 17, 42, 9, 12, 25, 31, 5, 19, 27}; // T=10 (exercises T>=8 FlashAttention on CUDA)
    const std::vector<int32_t> pos_long     = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    struct CountingHook final : LayerHook {
        int calls = 0;
        int last_T = 0;
        bool hooks_layer(int il) const override { return il == 0; }
        void on_post_layer(int, int, float *, int T, int, int, cudaStream_t) override {
            calls++;
            last_T = T;
        }
    };

    auto run_and_check = [&](const std::string & path, KvCacheType kvt,
                             const std::vector<int32_t> & prompt, const std::vector<int32_t> & pos,
                             float max_rel_l2, bool test_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = path;
        cpu_o.arch       = "qwen2";
        cpu_o.max_ctx    = 128;
        cpu_o.kv_type    = kvt;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;
        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu);
        CountingHook chook;
        if (test_hook) cm->set_layer_hook(&chook);
        std::vector<float> c_pp, c_d1;
        cm->forward(prompt, pos, c_pp, true);
        ROOKERY_CHECK(c_pp.size() == static_cast<size_t>(n_vocab));
        int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        int32_t ct1 = cm->forward_decode_greedy(ct0, static_cast<int32_t>(prompt.size()));
        cm->forward_decode_logits(ct1, static_cast<int32_t>(prompt.size()) + 1, c_d1);
        ROOKERY_CHECK(ct0 >= 0 && ct0 < n_vocab && ct1 >= 0 && ct1 < n_vocab);
        if (test_hook) {
            ROOKERY_CHECK(chook.calls == 3 && chook.last_T == 1);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu);
            gm->warmup_decode_graphs();
            CountingHook ghook;
            if (test_hook) gm->set_layer_hook(&ghook); // also tests graph invalidation + re-capture!

            std::vector<float> g_pp, g_d1;
            gm->forward(prompt, pos, g_pp, true);
            int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            int32_t gt1 = gm->forward_decode_greedy(gt0, static_cast<int32_t>(prompt.size()));
            gm->forward_decode_logits(gt1, static_cast<int32_t>(prompt.size()) + 1, g_d1);
            if (test_hook) {
                ROOKERY_CHECK(ghook.calls == 3 && ghook.last_T == 1);
                gm->set_layer_hook(nullptr);
            }

            auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                    num += d * d;
                    den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                }
                return std::sqrt(num / std::max(den, 1e-12));
            };
            float max_pp = 0.0f, max_d1 = 0.0f;
            for (int i = 0; i < n_vocab; ++i) {
                max_pp = std::max(max_pp, std::fabs(c_pp[i] - g_pp[i]));
                max_d1 = std::max(max_d1, std::fabs(c_d1[i] - g_d1[i]));
            }
            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            std::printf("  [Qwen2 CPU-vs-CUDA %s kv=%s T=%zu] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        (path == gguf_f16) ? "F16" : "Q8_0", kv_cache_type_name(kvt), prompt.size(),
                        max_pp, max_d1, rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < max_rel_l2);
            ROOKERY_CHECK(rl2_d1 < max_rel_l2);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);
        }
#else
        (void) max_rel_l2;
#endif
    };

    run_and_check(gguf_f16, KvCacheType::F16,  prompt_short, pos_short, 0.002f, true);
    run_and_check(gguf_f16, KvCacheType::F16,  prompt_long,  pos_long,  0.002f, false);
    run_and_check(gguf_f16, KvCacheType::Q8_0, prompt_long,  pos_long,  0.015f, false);
    run_and_check(gguf_q8,  KvCacheType::Q8_0, prompt_long,  pos_long,  0.045f, false);
    run_and_check(gguf_q8,  KvCacheType::Q4_0, prompt_long,  pos_long,  0.120f, false);

    std::remove(gguf_f16.c_str());
    std::remove(gguf_q8.c_str());
    std::printf("[PASS] Unified StandardGqaRunner<Ops> (qwen2 CPU%s synthetic GGUF parity) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_raon1_cpu_cuda_parity() {
    using namespace rookery;

    auto fp32_to_fp16 = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
    };

    struct SynTensor {
        std::string           name;
        std::vector<uint64_t> dims;
        DType                 dtype;
        std::vector<uint8_t>  bytes;
    };

    auto fill_f32 = [](std::vector<SynTensor> & ts, const std::string & name,
                       std::vector<uint64_t> dims, float base_v, float amp, uint32_t seed) {
        size_t n = 1;
        for (uint64_t d : dims) n *= static_cast<size_t>(d);
        SynTensor t{name, std::move(dims), DType::F32, std::vector<uint8_t>(n * sizeof(float))};
        auto * p = reinterpret_cast<float *>(t.bytes.data());
        uint32_t rng = seed;
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float u = static_cast<float>(static_cast<int>((rng >> 23) & 31) - 15) / 15.0f;
            p[i] = base_v + amp * u;
        }
        ts.push_back(std::move(t));
    };

    auto fill_f16 = [&](std::vector<SynTensor> & ts, const std::string & name,
                        std::vector<uint64_t> dims, float scale, uint32_t seed) {
        size_t n = 1;
        for (uint64_t d : dims) n *= static_cast<size_t>(d);
        SynTensor t{name, std::move(dims), DType::F16, std::vector<uint8_t>(n * sizeof(uint16_t))};
        auto * p = reinterpret_cast<uint16_t *>(t.bytes.data());
        uint32_t rng = seed;
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const int v = static_cast<int>((rng >> 24) % 31) - 15;
            p[i] = fp32_to_fp16(scale * static_cast<float>(v));
        }
        ts.push_back(std::move(t));
    };

    struct KvWriter {
        FILE * fp = nullptr;
        void w_u32(uint32_t v) { std::fwrite(&v, 4, 1, fp); }
        void w_u64(uint64_t v) { std::fwrite(&v, 8, 1, fp); }
        void w_f32(float v)    { std::fwrite(&v, 4, 1, fp); }
        void w_str(const std::string & s) { w_u64(s.size()); std::fwrite(s.data(), 1, s.size(), fp); }
        void kv_str(const std::string & k, const std::string & v) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::STRING)); w_str(v);
        }
        void kv_u64(const std::string & k, uint64_t v) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::UINT64)); w_u64(v);
        }
        void kv_f32(const std::string & k, float v) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::FLOAT32)); w_f32(v);
        }
        void kv_u64_arr(const std::string & k, const std::vector<uint64_t> & vals) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::ARRAY));
            w_u32(static_cast<uint32_t>(GgufValType::UINT64)); w_u64(vals.size());
            for (uint64_t v : vals) w_u64(v);
        }
        void kv_str_arr(const std::string & k, const std::vector<std::string> & vals) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::ARRAY));
            w_u32(static_cast<uint32_t>(GgufValType::STRING)); w_u64(vals.size());
            for (const auto & s : vals) w_str(s);
        }
        void kv_f32_arr(const std::string & k, const std::vector<float> & vals) {
            w_str(k); w_u32(static_cast<uint32_t>(GgufValType::ARRAY));
            w_u32(static_cast<uint32_t>(GgufValType::FLOAT32)); w_u64(vals.size());
            for (float v : vals) w_f32(v);
        }
        void write_tensors(const std::vector<SynTensor> & ts) {
            std::vector<uint64_t> offs(ts.size(), 0);
            uint64_t cur = 0;
            for (size_t i = 0; i < ts.size(); ++i) {
                offs[i] = cur;
                cur += (ts[i].bytes.size() + 31u) & ~uint64_t(31u);
            }
            for (size_t i = 0; i < ts.size(); ++i) {
                w_str(ts[i].name);
                w_u32(static_cast<uint32_t>(ts[i].dims.size()));
                for (uint64_t d : ts[i].dims) w_u64(d);
                w_u32(static_cast<uint32_t>(ts[i].dtype));
                w_u64(offs[i]);
            }
            const long pnow = std::ftell(fp);
            const long pad = (32 - (pnow % 32)) % 32;
            for (long i = 0; i < pad; ++i) { uint8_t z = 0; std::fwrite(&z, 1, 1, fp); }
            for (size_t i = 0; i < ts.size(); ++i) {
                std::fwrite(ts[i].bytes.data(), 1, ts[i].bytes.size(), fp);
                const size_t tp = (32 - (ts[i].bytes.size() % 32)) % 32;
                for (size_t j = 0; j < tp; ++j) { uint8_t z = 0; std::fwrite(&z, 1, 1, fp); }
            }
        }
    };

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    struct RaonHook final : LayerHook {
        int calls = 0;
        int last_hc = 0;
        bool hooks_layer(int il) const override { return il == 0; }
        void on_post_layer(int, int, float *, int, int, int hc, cudaStream_t) override {
            calls++;
            last_hc = hc;
        }
    };

    const int n_vocab = 64;
    const int n_embd  = 128;
    const int n_ff    = 256;
    const int q_rank  = 64;
    const int kv_rank = 512;
    const int qk_pe   = 64;
    const int qk_mla  = 192;
    const int v_mla   = 128;
    const int rda_hd  = 128;
    const int rda_rk  = 32;

    // ------------------------------------------------------------------------
    // Case A: Unified raon1nano (Dense SwiGLU + PLE + hc_chart + packed RDA + heterogeneous heads 2/4 + tied embd)
    // ------------------------------------------------------------------------
    const std::string p_nano = "/tmp/rookery_unit_raon1nano.gguf";
    {
        const int n_layers = 2;
        const int ple_dim  = 64;
        const int rda_h    = 2;
        const int mla_h    = 4;
        const int d_rda    = rda_h * rda_hd;
        std::vector<SynTensor> ts;

        fill_f16(ts, "token_embd.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_vocab)}, 0.02f, 11u);
        fill_f32(ts, "output_norm.weight", {static_cast<uint64_t>(n_embd)}, 1.0f, 0.05f, 12u);
        fill_f16(ts, "per_layer_token_embd.weight", {static_cast<uint64_t>(n_layers * ple_dim), static_cast<uint64_t>(n_vocab)}, 0.02f, 13u);
        fill_f16(ts, "per_layer_model_proj.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_layers * ple_dim)}, 0.015f, 14u);
        fill_f32(ts, "per_layer_proj_norm.weight",  {static_cast<uint64_t>(ple_dim)}, 1.0f, 0.04f, 15u);

        auto add_chart = [&](const std::string & name, uint32_t seed) {
            // Valid chart: K[16,17] (small values on cols 8..16), r[16] positive, c0[16] doubly-stochastic-ish
            SynTensor t{name, {304u}, DType::F32, std::vector<uint8_t>(304u * sizeof(float), 0)};
            auto * p = reinterpret_cast<float *>(t.bytes.data());
            uint32_t rng = seed;
            for (int k = 0; k < 16; ++k) {
                for (int m = 8; m < 17; ++m) {
                    rng = rng * 1664525u + 1013904223u;
                    p[k * 17 + m] = 0.01f * static_cast<float>(static_cast<int>((rng >> 24) % 11) - 5);
                }
                p[16 * 17 + k] = 1.2f;
                const int dst = k % 4, src = k / 4;
                p[16 * 17 + 16 + k] = (dst == src) ? 0.7f : 0.1f;
            }
            ts.push_back(std::move(t));
        };

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = 200u + static_cast<uint32_t>(il) * 100u;
            fill_f32(ts, p + "attn_norm.weight", {static_cast<uint64_t>(n_embd)}, 1.0f, 0.04f, s + 1);
            fill_f32(ts, p + "ffn_norm.weight",  {static_cast<uint64_t>(n_embd)}, 1.0f, 0.04f, s + 2);
            fill_f16(ts, p + "hc_attn_fn.weight", {static_cast<uint64_t>(4 * n_embd), 17u}, 0.01f, s + 3);
            fill_f32(ts, p + "hc_attn_base.weight", {17u}, 0.0f, 0.1f, s + 4);
            add_chart(p + "hc_attn_chart.weight", s + 5);
            fill_f16(ts, p + "hc_ffn_fn.weight",  {static_cast<uint64_t>(4 * n_embd), 17u}, 0.01f, s + 6);
            fill_f32(ts, p + "hc_ffn_base.weight",  {17u}, 0.0f, 0.1f, s + 7);
            add_chart(p + "hc_ffn_chart.weight",  s + 8);

            if (il == 0) {
                fill_f16(ts, p + "attn_qkv.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(4 * d_rda)}, 0.012f, s + 10);
                fill_f32(ts, p + "ssm_conv1d.weight", {4u, static_cast<uint64_t>(3 * d_rda)}, 0.15f, 0.05f, s + 11);
                fill_f16(ts, p + "ssm_f_a.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(rda_rk + 2 * rda_h)}, 0.015f, s + 12);
                fill_f16(ts, p + "ssm_f_b.weight", {static_cast<uint64_t>(rda_rk), static_cast<uint64_t>(d_rda)}, 0.015f, s + 13);
                fill_f32(ts, p + "ssm_dt.bias", {static_cast<uint64_t>(d_rda)}, -0.2f, 0.1f, s + 14);
                fill_f32(ts, p + "ssm_norm.weight", {static_cast<uint64_t>(rda_hd)}, 1.0f, 0.03f, s + 15);
                fill_f16(ts, p + "attn_output.weight", {static_cast<uint64_t>(d_rda), static_cast<uint64_t>(n_embd)}, 0.012f, s + 16);
            } else {
                fill_f16(ts, p + "attn_q_a.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(q_rank)}, 0.015f, s + 20);
                fill_f32(ts, p + "attn_q_a_norm.weight", {static_cast<uint64_t>(q_rank)}, 1.0f, 0.03f, s + 21);
                fill_f16(ts, p + "attn_q_b.weight", {static_cast<uint64_t>(q_rank), static_cast<uint64_t>(mla_h * qk_mla)}, 0.012f, s + 22);
                fill_f16(ts, p + "attn_kv_a_mqa.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(kv_rank + qk_pe)}, 0.012f, s + 23);
                fill_f32(ts, p + "attn_kv_a_norm.weight", {static_cast<uint64_t>(kv_rank)}, 1.0f, 0.03f, s + 24);
                fill_f16(ts, p + "attn_k_b.weight", {static_cast<uint64_t>(qk_mla - qk_pe), static_cast<uint64_t>(kv_rank), static_cast<uint64_t>(mla_h)}, 0.01f, s + 25);
                fill_f16(ts, p + "attn_v_b.weight", {static_cast<uint64_t>(kv_rank), static_cast<uint64_t>(v_mla), static_cast<uint64_t>(mla_h)}, 0.01f, s + 26);
                fill_f16(ts, p + "attn_gate.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(mla_h * v_mla)}, 0.012f, s + 27);
                fill_f16(ts, p + "attn_output.weight", {static_cast<uint64_t>(mla_h * v_mla), static_cast<uint64_t>(n_embd)}, 0.012f, s + 28);
            }
            fill_f16(ts, p + "ffn_up.weight",   {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(2 * n_ff)}, 0.012f, s + 30);
            fill_f16(ts, p + "ffn_down.weight", {static_cast<uint64_t>(n_ff),   static_cast<uint64_t>(n_embd)}, 0.012f, s + 31);
            fill_f16(ts, p + "inp_gate.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(ple_dim)}, 0.012f, s + 32);
            fill_f16(ts, p + "proj.weight",     {static_cast<uint64_t>(ple_dim), static_cast<uint64_t>(n_embd)}, 0.012f, s + 33);
            fill_f32(ts, p + "post_norm.weight",{static_cast<uint64_t>(n_embd)}, 1.0f, 0.03f, s + 34);
        }

        KvWriter kw{std::fopen(p_nano.c_str(), "wb")};
        ROOKERY_CHECK(kw.fp != nullptr);
        std::fwrite("GGUF", 1, 4, kw.fp);
        kw.w_u32(3u);
        kw.w_u64(ts.size());
        kw.w_u64(24u);
        kw.kv_str("general.architecture", "raon1nano");
        kw.kv_str("general.name", "unit-raon1nano");
        kw.kv_u64("raon1nano.block_count", n_layers);
        kw.kv_u64("raon1nano.nextn_predict_layers", 0);
        kw.kv_u64("raon1nano.embedding_length", n_embd);
        kw.kv_u64("raon1nano.feed_forward_length", n_ff);
        kw.kv_u64("raon1nano.vocab_size", n_vocab);
        kw.kv_u64("raon1nano.hyper_connection.count", 4);
        kw.kv_f32("raon1nano.hyper_connection.epsilon", 1e-5f);
        kw.kv_f32("raon1nano.hyper_connection.magnitude", 1.0f);
        kw.kv_f32("raon1nano.attention.layer_norm_rms_epsilon", 1e-6f);
        kw.kv_f32("raon1nano.attention.latent_norm_rms_epsilon", 1e-6f);
        kw.kv_u64("raon1nano.kda.head_dim", rda_hd);
        kw.kv_u64("raon1nano.ssm.time_step_rank", rda_rk);
        kw.kv_u64("raon1nano.ssm.conv_kernel", 4);
        kw.kv_f32("raon1nano.kda.gate_lower_bound", -5.0f);
        kw.kv_u64("raon1nano.attention.q_lora_rank", q_rank);
        kw.kv_u64("raon1nano.attention.kv_lora_rank", kv_rank);
        kw.kv_u64("raon1nano.rope.dimension_count", qk_pe);
        kw.kv_u64("raon1nano.attention.key_length_mla", qk_mla);
        kw.kv_u64("raon1nano.attention.value_length_mla", v_mla);
        kw.kv_u64("raon1nano.embedding_length_per_layer_input", ple_dim);
        kw.kv_u64_arr("raon1nano.attention.head_count", {static_cast<uint64_t>(rda_h), static_cast<uint64_t>(mla_h)});
        kw.kv_u64_arr("raon1nano.attention.head_count_kv", {0u, 1u});
        kw.write_tensors(ts);
        std::fclose(kw.fp);
    }

    // ------------------------------------------------------------------------
    // Case B: Unified raon1_mini (MoE SiTU-GLU + hc_scale + separate RDA + effort steer + untied output)
    // ------------------------------------------------------------------------
    const std::string p_mini = "/tmp/rookery_unit_raon1mini.gguf";
    {
        const int n_layers = 2;
        const int n_head   = 2;
        const int d_rda    = n_head * rda_hd;
        const int n_exp    = 4;
        const int k_used   = 2;
        const int ff_exp   = 128;
        const int ff_sh    = 128;
        std::vector<SynTensor> ts;

        fill_f16(ts, "token_embd.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_vocab)}, 0.02f, 51u);
        fill_f32(ts, "output_norm.weight", {static_cast<uint64_t>(n_embd)}, 1.0f, 0.05f, 52u);
        fill_f16(ts, "output.weight",     {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_vocab)}, 0.02f, 53u);

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = 600u + static_cast<uint32_t>(il) * 100u;
            fill_f32(ts, p + "attn_norm.weight", {static_cast<uint64_t>(n_embd)}, 1.0f, 0.04f, s + 1);
            fill_f32(ts, p + "ffn_norm.weight",  {static_cast<uint64_t>(n_embd)}, 1.0f, 0.04f, s + 2);
            fill_f16(ts, p + "hc_attn_fn.weight",    {static_cast<uint64_t>(4 * n_embd), 17u}, 0.01f, s + 3);
            fill_f32(ts, p + "hc_attn_scale.weight", {4u}, 0.1f, 0.05f, s + 4);
            fill_f32(ts, p + "hc_attn_base.weight",  {17u}, 0.0f, 0.1f, s + 5);
            fill_f16(ts, p + "hc_ffn_fn.weight",     {static_cast<uint64_t>(4 * n_embd), 17u}, 0.01f, s + 6);
            fill_f32(ts, p + "hc_ffn_scale.weight",  {4u}, 0.1f, 0.05f, s + 7);
            fill_f32(ts, p + "hc_ffn_base.weight",   {17u}, 0.0f, 0.1f, s + 8);

            if (il == 0) {
                fill_f16(ts, p + "attn_q.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(d_rda)}, 0.012f, s + 10);
                fill_f16(ts, p + "attn_k.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(d_rda)}, 0.012f, s + 11);
                fill_f16(ts, p + "attn_v.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(d_rda)}, 0.012f, s + 12);
                fill_f16(ts, p + "ssm_g.weight",  {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(d_rda)}, 0.012f, s + 13);
                fill_f32(ts, p + "ssm_conv1d_q.weight", {4u, static_cast<uint64_t>(d_rda)}, 0.15f, 0.05f, s + 14);
                fill_f32(ts, p + "ssm_conv1d_k.weight", {4u, static_cast<uint64_t>(d_rda)}, 0.15f, 0.05f, s + 15);
                fill_f32(ts, p + "ssm_conv1d_v.weight", {4u, static_cast<uint64_t>(d_rda)}, 0.15f, 0.05f, s + 16);
                fill_f16(ts, p + "ssm_f_a.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(rda_rk)}, 0.015f, s + 17);
                fill_f16(ts, p + "ssm_f_b.weight", {static_cast<uint64_t>(rda_rk), static_cast<uint64_t>(d_rda)}, 0.015f, s + 18);
                fill_f32(ts, p + "ssm_dt.bias", {static_cast<uint64_t>(d_rda)}, -0.2f, 0.1f, s + 19);
                fill_f32(ts, p + "ssm_a",       {static_cast<uint64_t>(n_head)}, -1.0f, 0.2f, s + 20);
                fill_f16(ts, p + "ssm_beta.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_head)}, 0.015f, s + 21);
                fill_f16(ts, p + "ssm_rda.weight",  {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_head)}, 0.015f, s + 22);
                fill_f32(ts, p + "ssm_norm.weight", {static_cast<uint64_t>(rda_hd)}, 1.0f, 0.03f, s + 23);
                fill_f16(ts, p + "attn_output.weight", {static_cast<uint64_t>(d_rda), static_cast<uint64_t>(n_embd)}, 0.012f, s + 24);
                // Layer 0: Dense SiTU-GLU
                fill_f16(ts, p + "ffn_gate.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_ff)}, 0.012f, s + 30);
                fill_f16(ts, p + "ffn_up.weight",   {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_ff)}, 0.012f, s + 31);
                fill_f16(ts, p + "ffn_down.weight", {static_cast<uint64_t>(n_ff),   static_cast<uint64_t>(n_embd)}, 0.012f, s + 32);
            } else {
                fill_f16(ts, p + "attn_q_a.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(q_rank)}, 0.015f, s + 20);
                fill_f32(ts, p + "attn_q_a_norm.weight", {static_cast<uint64_t>(q_rank)}, 1.0f, 0.03f, s + 21);
                fill_f16(ts, p + "attn_q_b.weight", {static_cast<uint64_t>(q_rank), static_cast<uint64_t>(n_head * qk_mla)}, 0.012f, s + 22);
                fill_f16(ts, p + "attn_kv_a_mqa.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(kv_rank + qk_pe)}, 0.012f, s + 23);
                fill_f32(ts, p + "attn_kv_a_norm.weight", {static_cast<uint64_t>(kv_rank)}, 1.0f, 0.03f, s + 24);
                fill_f16(ts, p + "attn_k_b.weight", {static_cast<uint64_t>(qk_mla - qk_pe), static_cast<uint64_t>(kv_rank), static_cast<uint64_t>(n_head)}, 0.01f, s + 25);
                fill_f16(ts, p + "attn_v_b.weight", {static_cast<uint64_t>(kv_rank), static_cast<uint64_t>(v_mla), static_cast<uint64_t>(n_head)}, 0.01f, s + 26);
                fill_f16(ts, p + "attn_gate.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_head * v_mla)}, 0.012f, s + 27);
                fill_f16(ts, p + "attn_output.weight", {static_cast<uint64_t>(n_head * v_mla), static_cast<uint64_t>(n_embd)}, 0.012f, s + 28);
                // Layer 1: MoE SiTU-GLU + shared expert + effort steering
                fill_f32(ts, p + "ffn_gate_inp.weight", {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_exp)}, 0.0f, 0.15f, s + 30);
                fill_f32(ts, p + "exp_probs_b.bias",    {static_cast<uint64_t>(n_exp)}, 0.0f, 0.05f, s + 31);
                fill_f16(ts, p + "ffn_gate_exps.weight",{static_cast<uint64_t>(n_embd), static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(n_exp)}, 0.012f, s + 32);
                fill_f16(ts, p + "ffn_up_exps.weight",  {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(n_exp)}, 0.012f, s + 33);
                fill_f16(ts, p + "ffn_down_exps.weight",{static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_exp)}, 0.012f, s + 34);
                fill_f16(ts, p + "ffn_gate_shexp.weight",{static_cast<uint64_t>(n_embd), static_cast<uint64_t>(ff_sh)}, 0.012f, s + 35);
                fill_f16(ts, p + "ffn_up_shexp.weight",  {static_cast<uint64_t>(n_embd), static_cast<uint64_t>(ff_sh)}, 0.012f, s + 36);
                fill_f16(ts, p + "ffn_down_shexp.weight",{static_cast<uint64_t>(ff_sh),  static_cast<uint64_t>(n_embd)}, 0.012f, s + 37);
                fill_f32(ts, p + "ffn_effort_steer.weight", {static_cast<uint64_t>(n_embd)}, 0.0f, 0.5f, s + 38);
            }
        }

        KvWriter kw{std::fopen(p_mini.c_str(), "wb")};
        ROOKERY_CHECK(kw.fp != nullptr);
        std::fwrite("GGUF", 1, 4, kw.fp);
        kw.w_u32(3u);
        kw.w_u64(ts.size());
        kw.w_u64(33u);
        kw.kv_str("general.architecture", "raon1");
        kw.kv_str("general.name", "unit-raon1mini");
        kw.kv_u64("raon1.block_count", n_layers);
        kw.kv_u64("raon1.leading_dense_block_count", 1);
        kw.kv_u64("raon1.embedding_length", n_embd);
        kw.kv_u64("raon1.feed_forward_length", n_ff);
        kw.kv_u64("raon1.vocab_size", n_vocab);
        kw.kv_u64("raon1.attention.head_count", n_head);
        kw.kv_u64_arr("raon1.attention.head_count_kv", {0u, 1u});
        kw.kv_u64("raon1.kda.head_dim", rda_hd);
        kw.kv_u64("raon1.ssm.time_step_rank", rda_rk);
        kw.kv_u64("raon1.ssm.conv_kernel", 4);
        kw.kv_f32("raon1.kda.gate_lower_bound", -5.0f);
        kw.kv_u64("raon1.attention.q_lora_rank", q_rank);
        kw.kv_u64("raon1.attention.kv_lora_rank", kv_rank);
        kw.kv_u64("raon1.rope.dimension_count", qk_pe);
        kw.kv_u64("raon1.attention.key_length_mla", qk_mla);
        kw.kv_u64("raon1.attention.value_length_mla", v_mla);
        kw.kv_u64("raon1.expert_count", n_exp);
        kw.kv_u64("raon1.expert_used_count", k_used);
        kw.kv_u64("raon1.expert_feed_forward_length", ff_exp);
        kw.kv_u64("raon1.expert_shared_count", 1);
        kw.kv_f32("raon1.expert_weights_scale", 1.0f);
        kw.kv_f32("raon1.activation.situ_beta", 4.0f);
        kw.kv_f32("raon1.activation.situ_linear_beta", 25.0f);
        kw.kv_u64("raon1.hyper_connection.count", 4);
        kw.kv_f32("raon1.hyper_connection.epsilon", 1e-5f);
        kw.kv_f32("raon1.hyper_connection.magnitude", 2.0f);
        kw.kv_f32("raon1.attention.layer_norm_rms_epsilon", 1e-5f);
        kw.kv_f32("raon1.attention.latent_norm_rms_epsilon", 1e-6f);
        kw.kv_str("raon1.reasoning_effort.default", "high");
        kw.kv_str_arr("raon1.reasoning_effort.names", {"low", "high", "max"});
        kw.kv_f32_arr("raon1.reasoning_effort.alpha", {0.5f, 0.1f, 0.0f});
        kw.write_tensors(ts);
        std::fclose(kw.fp);
    }

    const std::vector<int32_t> prompt = {2, 11, 29, 7, 15, 38};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5};

    auto verify_variant = [&](const std::string & arch, const std::string & path, bool check_effort) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = path;
        cpu_o.arch       = arch;
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = KvCacheType::F16;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;
        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu && cm->caps().has_state_checkpoints && cm->caps().hc_mult == 4);

        // Prefill + Checkpoint save/diverge/restore parity + Decode on CPU
        std::vector<float> c_pp4, c_pp, c_d1, c_restored;
        cm->forward({2, 11, 29, 7}, {0, 1, 2, 3}, c_pp4, false);
        StateCheckpoint c_cp;
        cm->save_checkpoint(c_cp, 4);
        // Diverge on bogus tokens at pos 4..5
        cm->forward({50, 51}, {4, 5}, c_pp4, false);
        // Restore checkpoint at pos 4 and continue true suffix {15, 38}
        cm->restore_checkpoint(c_cp);
        cm->forward({15, 38}, {4, 5}, c_restored, true);

        // Fresh full prefill {2,11,29,7,15,38} MUST match checkpoint-restored logits!
        cm->reset_state();
        cm->forward(prompt, pos, c_pp, true);
        ROOKERY_CHECK(rel_l2(c_pp, c_restored) < 1e-5);

        int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        int32_t ct1 = cm->forward_decode_greedy(ct0, 6);
        cm->forward_decode_logits(ct1, 7, c_d1);

        // LayerHook(hc=4) check on CPU
        RaonHook chook;
        cm->set_layer_hook(&chook);
        cm->reset_state();
        std::vector<float> c_hk;
        cm->forward(prompt, pos, c_hk, true);
        ROOKERY_CHECK(chook.calls == 1 && chook.last_hc == 4);
        cm->set_layer_hook(nullptr);

        // Optional reasoning-effort steering check on CPU
        std::vector<float> c_low, c_max;
        if (check_effort) {
            cm->set_reasoning_effort("low");
            cm->reset_state();
            cm->forward(prompt, pos, c_low, true);
            cm->set_reasoning_effort("max");
            cm->reset_state();
            cm->forward(prompt, pos, c_max, true);
            ROOKERY_CHECK(rel_l2(c_low, c_max) > 1e-3);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu && gm->caps().has_state_checkpoints);
            gm->warmup_decode_graphs();

            // Checkpoint save/diverge/restore parity on CUDA
            std::vector<float> g_pp4, g_restored, g_pp, g_d1;
            gm->forward({2, 11, 29, 7}, {0, 1, 2, 3}, g_pp4, false);
            StateCheckpoint g_cp;
            gm->save_checkpoint(g_cp, 4);
            gm->forward({50, 51}, {4, 5}, g_pp4, false);
            gm->restore_checkpoint(g_cp);
            gm->forward({15, 38}, {4, 5}, g_restored, true);

            gm->reset_state();
            gm->forward(prompt, pos, g_pp, true);
            ROOKERY_CHECK(rel_l2(g_pp, g_restored) < 1e-4);

            int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            int32_t gt1 = gm->forward_decode_greedy(gt0, 6);
            gm->forward_decode_logits(gt1, 7, g_d1);

            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            std::printf("  [Raon1 CPU-vs-CUDA %s kv=F16] rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        arch.c_str(), rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < 0.003);
            ROOKERY_CHECK(rl2_d1 < 0.003);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            // LayerHook(hc=4) check on CUDA (including bypass of static graph!)
            RaonHook ghook;
            gm->set_layer_hook(&ghook);
            gm->reset_state();
            std::vector<float> g_hk;
            gm->forward(prompt, pos, g_hk, true);
            (void) gm->forward_decode_greedy(gt0, 6);
            ROOKERY_CHECK(ghook.calls == 2 && ghook.last_hc == 4);
            gm->set_layer_hook(nullptr);

            if (check_effort) {
                std::vector<float> g_low, g_max;
                gm->set_reasoning_effort("low");
                gm->reset_state();
                gm->forward(prompt, pos, g_low, true);
                gm->set_reasoning_effort("max");
                gm->reset_state();
                gm->forward(prompt, pos, g_max, true);
                ROOKERY_CHECK(rel_l2(c_low, g_low) < 0.003);
                ROOKERY_CHECK(rel_l2(c_max, g_max) < 0.003);
            }
        }
#endif
    };

    verify_variant("raon1nano",  p_nano, false);
    verify_variant("raon1_mini", p_mini, true);

    std::remove(p_nano.c_str());
    std::remove(p_mini.c_str());
    std::printf("[PASS] Unified Raon1 (raon1nano Dense+PLE & raon1_mini MoE+SiTU CPU%s parity + RDA checkpoints + effort steer) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_qwen35_cpu_cuda_parity() {
    using namespace rookery;

    struct MiniGgufWriter {
        std::vector<uint8_t> buf;
        void w_u32(uint32_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { w_str(k); w_u32(6); w_f32(v); }
        void pad32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };

    struct TensorRec {
        std::string           name;
        std::vector<uint64_t> ne;
        uint32_t              ggml_type;
        std::vector<uint8_t>  bytes;
    };

    auto make_f32 = [](size_t n, uint32_t seed, float scale = 0.08f, float bias = 0.0f) {
        std::vector<float> out(n);
        uint64_t s = seed ? seed : 1ULL;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u) - 0.5f;
            out[i] = bias + u * 2.0f * scale;
        }
        return out;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(float));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
        auto * dst = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return out;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK(v.size() % 32 == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> out(nb * sizeof(BlockQ8_0));
        auto * dst = reinterpret_cast<BlockQ8_0 *>(out.data());
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b * 32 + j]));
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            dst[b].d = cpu::f32_to_f16(d);
            for (int j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrintf(v[b * 32 + j] * id));
                dst[b].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        return out;
    };

    const int H          = 256;
    const int V          = 64;
    const int n_layers   = 2;
    const int n_head     = 4;
    const int n_head_kv  = 2;
    const int head_dim   = 256;
    const int rope_dim   = 64;
    const int d_q        = n_head * head_dim;    // 1024
    const int d_kv       = n_head_kv * head_dim; // 512
    const int ssm_conv   = 4;
    const int ssm_state  = 128;
    const int ssm_group  = 2;                    // n_k_heads
    const int ssm_dtrank = 4;                    // n_v_heads
    const int ssm_inner  = ssm_dtrank * ssm_state; // 512
    const int conv_dim   = (2 * ssm_group + ssm_dtrank) * ssm_state; // 1024

    auto build_qwen35_gguf = [&](const std::string & path, bool is_moe) {
        const std::string arch = is_moe ? "qwen35moe" : "qwen35";
        const std::string pfx  = arch + ".";
        std::vector<TensorRec> tensors;
        uint32_t seed = is_moe ? 9101u : 7101u;

        auto add_f32 = [&](const std::string & name, std::vector<uint64_t> ne, float sc, float bias = 0.0f) {
            size_t tot = 1; for (auto x : ne) tot *= x;
            tensors.push_back({name, std::move(ne), 0u, pack_f32(make_f32(tot, seed += 13u, sc, bias))});
        };
        auto add_w = [&](const std::string & name, std::vector<uint64_t> ne, float sc) {
            size_t tot = 1; for (auto x : ne) tot *= x;
            auto v = make_f32(tot, seed += 17u, sc);
            if (is_moe) tensors.push_back({name, std::move(ne), 8u, pack_q8_0(v)});
            else        tensors.push_back({name, std::move(ne), 1u, pack_f16(v)});
        };

        add_w  ("token_embd.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(V)}, 0.14f);
        add_f32("output_norm.weight", {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
        add_w  ("output.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(V)}, 0.10f);

        for (int il = 0; il < n_layers; ++il) {
            const std::string lp = "blk." + std::to_string(il) + ".";
            add_f32(lp + "attn_norm.weight",           {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
            add_f32(lp + "post_attention_norm.weight", {static_cast<uint64_t>(H)}, 0.05f, 1.0f);

            if (il == 0) {
                // Layer 0: GDN linear attention
                add_w  (lp + "attn_qkv.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(conv_dim)}, 0.07f);
                add_w  (lp + "attn_gate.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(ssm_inner)}, 0.07f);
                add_f32(lp + "ssm_conv1d.weight", {static_cast<uint64_t>(ssm_conv), static_cast<uint64_t>(conv_dim)}, 0.15f, 0.25f);
                add_f32(lp + "ssm_dt.bias",       {static_cast<uint64_t>(ssm_dtrank)}, 0.10f, -0.3f);
                add_f32(lp + "ssm_a",             {static_cast<uint64_t>(ssm_dtrank)}, 0.08f, -0.55f);
                add_w  (lp + "ssm_alpha.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(ssm_dtrank)}, 0.07f);
                add_w  (lp + "ssm_beta.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(ssm_dtrank)}, 0.07f);
                add_f32(lp + "ssm_norm.weight",   {static_cast<uint64_t>(ssm_state)}, 0.05f, 1.0f);
                add_w  (lp + "ssm_out.weight",    {static_cast<uint64_t>(ssm_inner), static_cast<uint64_t>(H)}, 0.07f);
            } else {
                // Layer 1: Full GQA (head_dim=256, partial RoPE=64, gated output)
                add_w  (lp + "attn_q.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * d_q)}, 0.07f);
                add_w  (lp + "attn_k.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(d_kv)},    0.07f);
                add_w  (lp + "attn_v.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(d_kv)},    0.07f);
                add_w  (lp + "attn_output.weight", {static_cast<uint64_t>(d_q), static_cast<uint64_t>(H)},     0.07f);
                add_f32(lp + "attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, 0.05f, 1.0f);
                add_f32(lp + "attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, 0.05f, 1.0f);
            }

            if (!is_moe) {
                const uint64_t n_ff = 512;
                add_w(lp + "ffn_gate.weight", {static_cast<uint64_t>(H), n_ff}, 0.07f);
                add_w(lp + "ffn_up.weight",   {static_cast<uint64_t>(H), n_ff}, 0.07f);
                add_w(lp + "ffn_down.weight", {n_ff, static_cast<uint64_t>(H)}, 0.07f);
            } else {
                const uint64_t n_exp = 4, ff_e = 256, ff_sh = 256;
                add_f32(lp + "ffn_gate_inp.weight",       {static_cast<uint64_t>(H), n_exp}, 0.12f);
                add_w  (lp + "ffn_gate_exps.weight",      {static_cast<uint64_t>(H), ff_e, n_exp}, 0.07f);
                add_w  (lp + "ffn_up_exps.weight",        {static_cast<uint64_t>(H), ff_e, n_exp}, 0.07f);
                add_w  (lp + "ffn_down_exps.weight",      {ff_e, static_cast<uint64_t>(H), n_exp}, 0.07f);
                add_f32(lp + "ffn_gate_inp_shexp.weight", {static_cast<uint64_t>(H), 1u},    0.12f);
                add_w  (lp + "ffn_gate_shexp.weight",     {static_cast<uint64_t>(H), ff_sh}, 0.07f);
                add_w  (lp + "ffn_up_shexp.weight",       {static_cast<uint64_t>(H), ff_sh}, 0.07f);
                add_w  (lp + "ffn_down_shexp.weight",     {ff_sh, static_cast<uint64_t>(H)}, 0.07f);
            }
        }

        MiniGgufWriter kw;
        kw.buf.insert(kw.buf.end(), {'G', 'G', 'U', 'F'});
        kw.w_u32(3u);
        kw.w_u64(tensors.size());
        kw.w_u64(is_moe ? 23u : 19u);

        kw.kv_str("general.architecture", arch);
        kw.kv_str("general.name", is_moe ? "Synthetic-Qwen35-MoE" : "Synthetic-Qwen35-Dense");
        kw.kv_u32(pfx + "block_count", n_layers);
        kw.kv_u32(pfx + "nextn_predict_layers", 0);
        kw.kv_u32(pfx + "embedding_length", H);
        kw.kv_u32(pfx + "vocab_size", V);
        kw.kv_u32(pfx + "attention.head_count", n_head);
        kw.kv_u32(pfx + "attention.head_count_kv", n_head_kv);
        kw.kv_u32(pfx + "attention.key_length", head_dim);
        kw.kv_u32(pfx + "rope.dimension_count", rope_dim);
        kw.kv_f32(pfx + "rope.freq_base", 10000000.0f);
        kw.kv_f32(pfx + "attention.layer_norm_rms_epsilon", 1e-6f);
        kw.kv_u32(pfx + "ssm.conv_kernel", ssm_conv);
        kw.kv_u32(pfx + "ssm.state_size", ssm_state);
        kw.kv_u32(pfx + "ssm.group_count", ssm_group);
        kw.kv_u32(pfx + "ssm.time_step_rank", ssm_dtrank);
        kw.kv_u32(pfx + "ssm.inner_size", ssm_inner);
        kw.kv_u32(pfx + "full_attention_interval", 2);
        if (!is_moe) {
            kw.kv_u32(pfx + "feed_forward_length", 512);
        } else {
            kw.kv_u32(pfx + "expert_count", 4);
            kw.kv_u32(pfx + "expert_used_count", 2);
            kw.kv_u32(pfx + "expert_feed_forward_length", 256);
            kw.kv_u32(pfx + "expert_shared_feed_forward_length", 256);
            kw.kv_f32(pfx + "expert_weights_scale", 1.0f);
        }

        uint64_t data_off = 0;
        for (const auto & t : tensors) {
            kw.w_str(t.name);
            kw.w_u32(static_cast<uint32_t>(t.ne.size()));
            for (auto d : t.ne) kw.w_u64(d);
            kw.w_u32(t.ggml_type);
            kw.w_u64(data_off);
            data_off += ((t.bytes.size() + 31u) & ~size_t(31));
        }
        kw.pad32();
        for (const auto & t : tensors) {
            kw.buf.insert(kw.buf.end(), t.bytes.begin(), t.bytes.end());
            kw.pad32();
        }
        std::ofstream ofs(path, std::ios::binary);
        ROOKERY_CHECK(ofs.good());
        ofs.write(reinterpret_cast<const char *>(kw.buf.data()), static_cast<std::streamsize>(kw.buf.size()));
        ROOKERY_CHECK(ofs.good());
    };

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        ROOKERY_CHECK(a.size() == b.size() && !a.empty());
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            ROOKERY_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };

    struct Q35Hook final : public LayerHook {
        int calls = 0;
        bool hooks_layer(int il) const override { return il == 1; }
        void on_post_layer(int, int, float *, int, int, int, cudaStream_t) override { ++calls; }
    };

    const std::string p_dense = "/tmp/rookery_test_qwen35_dense.gguf";
    const std::string p_moe   = "/tmp/rookery_test_qwen35_moe.gguf";
    build_qwen35_gguf(p_dense, false);
    build_qwen35_gguf(p_moe,   true);

    // T=8 prompt exercises BOTH FlashAttention prefill (T>=8) and grouped MoE prefill (T>=8),
    // followed by T=1 decode (Split-K + CUDA Graph + fused dense_ffn_swiglu_t1)!
    const std::vector<int32_t> prompt = {1, 5, 13, 27, 42, 9, 18, 33};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7};

    auto verify = [&](const std::string & arch, const std::string & path,
                      KvCacheType kv_type, double tol_pp, double tol_d1, bool check_cp_and_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = path;
        cpu_o.arch       = arch;
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = kv_type;
        cpu_o.n_threads  = 2;
        cpu_o.force_cpu  = true;

        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu && cm->caps().has_state_checkpoints);

        std::vector<float> c_pp, c_d1;
        if (check_cp_and_hook) {
            std::vector<float> c_tmp, c_restored;
            cm->forward({1, 5, 13, 27}, {0, 1, 2, 3}, c_tmp, false);
            StateCheckpoint cp;
            cm->save_checkpoint(cp, 4);
            cm->forward({60, 61}, {4, 5}, c_tmp, false);
            cm->restore_checkpoint(cp);
            cm->forward({42, 9, 18, 33}, {4, 5, 6, 7}, c_restored, true);

            cm->reset_state();
            cm->forward(prompt, pos, c_pp, true);
            ROOKERY_CHECK(rel_l2(c_pp, c_restored) < 1e-4);
        } else {
            cm->forward(prompt, pos, c_pp, true);
        }

        const int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        const int32_t ct1 = cm->forward_decode_greedy(ct0, 8);
        cm->forward_decode_logits(ct1, 9, c_d1);

        if (check_cp_and_hook) {
            Q35Hook chook;
            cm->set_layer_hook(&chook);
            cm->reset_state();
            std::vector<float> c_hk;
            cm->forward(prompt, pos, c_hk, true);
            (void) cm->forward_decode_greedy(ct0, 8);
            ROOKERY_CHECK(chook.calls == 2);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu && gm->caps().has_state_checkpoints);
            gm->warmup_decode_graphs();

            std::vector<float> g_pp, g_d1;
            if (check_cp_and_hook) {
                std::vector<float> g_tmp, g_restored, g_ref44;
                gm->forward({1, 5, 13, 27}, {0, 1, 2, 3}, g_tmp, false);
                StateCheckpoint gcp;
                gm->save_checkpoint(gcp, 4);
                gm->forward({60, 61}, {4, 5}, g_tmp, false);
                gm->restore_checkpoint(gcp);
                gm->forward({42, 9, 18, 33}, {4, 5, 6, 7}, g_restored, true);

                gm->reset_state();
                gm->forward({1, 5, 13, 27}, {0, 1, 2, 3}, g_tmp, false);
                gm->forward({42, 9, 18, 33}, {4, 5, 6, 7}, g_ref44, true);

                gm->reset_state();
                gm->forward(prompt, pos, g_pp, true);
                const double cp_exact = rel_l2(g_ref44, g_restored);
                const double cp_chunk = rel_l2(g_pp, g_restored);
                std::printf("  [Qwen35 CUDA GDN checkpoint %-9s kv=%-4s] exact_44=%.6f vs_T8=%.6f\n",
                            arch.c_str(), kv_cache_type_name(kv_type), cp_exact, cp_chunk);
                std::fflush(stdout);
                ROOKERY_CHECK(cp_exact < 1e-5);
                ROOKERY_CHECK(cp_chunk < (kv_type == KvCacheType::F16 ? 0.002 : 0.015));
            } else {
                gm->forward(prompt, pos, g_pp, true);
            }

            const int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            const int32_t gt1 = gm->forward_decode_greedy(gt0, 8);
            gm->forward_decode_logits(gt1, 9, g_d1);

            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            const double ma_pp  = max_abs(c_pp, g_pp);
            const double ma_d1  = max_abs(c_d1, g_d1);
            std::printf("  [Qwen35 CPU-vs-CUDA %-9s kv=%-4s] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        arch.c_str(), kv_cache_type_name(kv_type), ma_pp, ma_d1, rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < tol_pp);
            ROOKERY_CHECK(rl2_d1 < tol_d1);
            if (kv_type == KvCacheType::F16) {
                ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);
            }

            if (check_cp_and_hook) {
                Q35Hook ghook;
                gm->set_layer_hook(&ghook);
                gm->reset_state();
                std::vector<float> g_hk;
                gm->forward(prompt, pos, g_hk, true);
                (void) gm->forward_decode_greedy(gt0, 8);
                ROOKERY_CHECK(ghook.calls == 2);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify("qwen35",    p_dense, KvCacheType::F16,  0.003, 0.003, true);
    verify("qwen35",    p_dense, KvCacheType::Q8_0, 0.020, 0.025, false);
    verify("qwen35",    p_dense, KvCacheType::Q4_0, 0.120, 0.140, false);
    verify("qwen35moe", p_moe,   KvCacheType::Q8_0, 0.035, 0.040, true);
    verify("qwen35moe", p_moe,   KvCacheType::Q4_0, 0.120, 0.140, false);

    std::remove(p_dense.c_str());
    std::remove(p_moe.c_str());
    std::printf("[PASS] Unified Qwen3.5 (qwen35 Dense & qwen35moe MoE CPU%s parity + Q4_0/Q8_0/F16 KV + GDN checkpoints) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_bailingmoe3_cpu_cuda_parity() {
    using namespace rookery;

    struct MiniGgufWriter {
        std::vector<uint8_t> buf;
        void w_u32(uint32_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { w_str(k); w_u32(6); w_f32(v); }
        void kv_bool(const std::string & k, bool v)               { w_str(k); w_u32(7); buf.push_back(v ? 1 : 0); }
        void kv_u32_arr(const std::string & k, const std::vector<uint32_t> & v) {
            w_str(k); w_u32(9); w_u32(4); w_u64(v.size());
            for (uint32_t x : v) w_u32(x);
        }
        void kv_f32_arr(const std::string & k, const std::vector<float> & v) {
            w_str(k); w_u32(9); w_u32(6); w_u64(v.size());
            for (float x : v) w_f32(x);
        }
        void pad32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };

    struct TensorRec {
        std::string           name;
        std::vector<uint64_t> ne;
        uint32_t              ggml_type;
        std::vector<uint8_t>  bytes;
    };

    auto make_f32 = [](size_t n, uint32_t seed, float scale = 0.08f, float bias = 0.0f) {
        std::vector<float> out(n);
        uint64_t s = seed ? seed : 1ULL;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u) - 0.5f;
            out[i] = bias + u * 2.0f * scale;
        }
        return out;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(float));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
        auto * dst = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return out;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK(v.size() % 32 == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> out(nb * sizeof(BlockQ8_0));
        auto * dst = reinterpret_cast<BlockQ8_0 *>(out.data());
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b * 32 + j]));
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            dst[b].d = cpu::f32_to_f16(d);
            for (int j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrintf(v[b * 32 + j] * id));
                dst[b].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        return out;
    };

    const int H          = 256;
    const int V          = 64;
    const int n_layers   = 2;
    const int n_head     = 4;
    const int kda_hd     = 128;
    const int d_inner    = n_head * kda_hd; // 512
    const int kv_lora    = 512;
    const int rope_dim   = 64;
    const int qk_nope    = 128;
    const int qk_mla     = qk_nope + rope_dim; // 192
    const int v_mla      = 128;
    const int n_ff_dense = 512;
    const int n_expert   = 4;
    const int k_used     = 2;
    const int ff_exp     = 256;
    const int ff_shexp   = 256;

    auto build_b3_gguf = [&](const std::string & path, int q_lora_rank) {
        std::vector<TensorRec> tensors;
        uint32_t seed = (q_lora_rank > 0) ? 5501u : 3301u;

        auto add_f32 = [&](const std::string & name, std::vector<uint64_t> ne, float sc, float bias = 0.0f) {
            size_t tot = 1; for (auto x : ne) tot *= x;
            tensors.push_back({name, std::move(ne), 0u, pack_f32(make_f32(tot, seed += 13u, sc, bias))});
        };
        auto add_f16 = [&](const std::string & name, std::vector<uint64_t> ne, float sc) {
            size_t tot = 1; for (auto x : ne) tot *= x;
            tensors.push_back({name, std::move(ne), 1u, pack_f16(make_f32(tot, seed += 19u, sc))});
        };
        auto add_q8 = [&](const std::string & name, std::vector<uint64_t> ne, float sc) {
            size_t tot = 1; for (auto x : ne) tot *= x;
            tensors.push_back({name, std::move(ne), 8u, pack_q8_0(make_f32(tot, seed += 17u, sc))});
        };

        add_q8 ("token_embd.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(V)}, 0.14f);
        add_f32("output_norm.weight", {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
        add_q8 ("output.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(V)}, 0.10f);

        // Layer 0: KDA + Dense SwiGLU
        {
            const std::string lp = "blk.0.";
            add_f32(lp + "attn_norm.weight",     {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
            add_f32(lp + "ffn_norm.weight",      {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
            add_q8 (lp + "attn_q.weight",        {static_cast<uint64_t>(H), static_cast<uint64_t>(d_inner)}, 0.07f);
            add_q8 (lp + "attn_k.weight",        {static_cast<uint64_t>(H), static_cast<uint64_t>(d_inner)}, 0.07f);
            add_q8 (lp + "attn_v.weight",        {static_cast<uint64_t>(H), static_cast<uint64_t>(d_inner)}, 0.07f);
            add_q8 (lp + "attn_output.weight",   {static_cast<uint64_t>(d_inner), static_cast<uint64_t>(H)}, 0.07f);
            add_f32(lp + "ssm_conv1d_q.weight",  {4u, static_cast<uint64_t>(d_inner)}, 0.15f, 0.25f);
            add_f32(lp + "ssm_conv1d_k.weight",  {4u, static_cast<uint64_t>(d_inner)}, 0.15f, 0.25f);
            add_f32(lp + "ssm_conv1d_v.weight",  {4u, static_cast<uint64_t>(d_inner)}, 0.15f, 0.25f);
            add_q8 (lp + "ssm_f_a.weight",       {static_cast<uint64_t>(H), static_cast<uint64_t>(d_inner)}, 0.07f);
            add_f32(lp + "ssm_dt.bias",          {static_cast<uint64_t>(d_inner)}, 0.10f, -0.3f);
            add_f32(lp + "ssm_a",                {static_cast<uint64_t>(n_head)},  0.08f, 0.55f);
            add_q8 (lp + "ssm_beta.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(n_head)},  0.07f);
            add_q8 (lp + "ssm_g_a.weight",       {static_cast<uint64_t>(H), static_cast<uint64_t>(d_inner)}, 0.07f);
            add_f32(lp + "ssm_norm.weight",      {static_cast<uint64_t>(kda_hd)},  0.05f, 1.0f);
            add_q8 (lp + "ffn_gate.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_dense)}, 0.07f);
            add_q8 (lp + "ffn_up.weight",        {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_dense)}, 0.07f);
            add_q8 (lp + "ffn_down.weight",      {static_cast<uint64_t>(n_ff_dense), static_cast<uint64_t>(H)}, 0.07f);
        }

        // Layer 1: RoPE-576 Gated MLA + Sigmoid MoE + Shared Expert
        {
            const std::string lp = "blk.1.";
            add_f32(lp + "attn_norm.weight",       {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
            add_f32(lp + "ffn_norm.weight",        {static_cast<uint64_t>(H)}, 0.05f, 1.0f);
            if (q_lora_rank > 0) {
                add_q8 (lp + "attn_q_a.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(q_lora_rank)}, 0.07f);
                add_f32(lp + "attn_q_a_norm.weight", {static_cast<uint64_t>(q_lora_rank)}, 0.05f, 1.0f);
                add_q8 (lp + "attn_q_b.weight",      {static_cast<uint64_t>(q_lora_rank), static_cast<uint64_t>(n_head * qk_mla)}, 0.07f);
            } else {
                add_q8 (lp + "attn_q.weight",        {static_cast<uint64_t>(H), static_cast<uint64_t>(n_head * qk_mla)}, 0.07f);
            }
            add_q8 (lp + "attn_kv_a_mqa.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_lora + rope_dim)}, 0.07f);
            add_f32(lp + "attn_kv_a_norm.weight",  {static_cast<uint64_t>(kv_lora)}, 0.05f, 1.0f);
            add_f16(lp + "attn_k_b.weight",        {static_cast<uint64_t>(qk_nope), static_cast<uint64_t>(kv_lora), static_cast<uint64_t>(n_head)}, 0.06f);
            add_f16(lp + "attn_v_b.weight",        {static_cast<uint64_t>(kv_lora), static_cast<uint64_t>(v_mla),   static_cast<uint64_t>(n_head)}, 0.06f);
            add_q8 (lp + "attn_gate.weight",       {static_cast<uint64_t>(H), static_cast<uint64_t>(n_head)}, 0.07f);
            add_q8 (lp + "attn_output.weight",     {static_cast<uint64_t>(n_head * v_mla), static_cast<uint64_t>(H)}, 0.07f);

            add_f32(lp + "ffn_gate_inp.weight",    {static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, 0.12f);
            add_f32(lp + "exp_probs_b.bias",       {static_cast<uint64_t>(n_expert)}, 0.05f, 0.0f);
            add_q8 (lp + "ffn_gate_exps.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(n_expert)}, 0.07f);
            add_q8 (lp + "ffn_up_exps.weight",     {static_cast<uint64_t>(H), static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(n_expert)}, 0.07f);
            add_q8 (lp + "ffn_down_exps.weight",   {static_cast<uint64_t>(ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, 0.07f);
            add_q8 (lp + "ffn_gate_shexp.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(ff_shexp)}, 0.07f);
            add_q8 (lp + "ffn_up_shexp.weight",    {static_cast<uint64_t>(H), static_cast<uint64_t>(ff_shexp)}, 0.07f);
            add_q8 (lp + "ffn_down_shexp.weight",  {static_cast<uint64_t>(ff_shexp), static_cast<uint64_t>(H)}, 0.07f);
        }

        MiniGgufWriter kw;
        kw.buf.insert(kw.buf.end(), {'G', 'G', 'U', 'F'});
        kw.w_u32(3u);
        kw.w_u64(tensors.size());
        kw.w_u64(30u);

        const std::string pfx = "bailingmoe3.";
        kw.kv_str("general.architecture", "bailingmoe3");
        kw.kv_str("general.name", q_lora_rank > 0 ? "Synthetic-BailingMoE3-LoRA" : "Synthetic-BailingMoE3-Direct");
        kw.kv_u32(pfx + "block_count", n_layers);
        kw.kv_u32(pfx + "nextn_predict_layers", 0);
        kw.kv_u32(pfx + "leading_dense_block_count", 1);
        kw.kv_u32(pfx + "embedding_length", H);
        kw.kv_u32(pfx + "feed_forward_length", n_ff_dense);
        kw.kv_u32(pfx + "vocab_size", V);
        kw.kv_u32(pfx + "attention.head_count", n_head);
        kw.kv_u32(pfx + "kda.head_dim", kda_hd);
        kw.kv_f32(pfx + "kda.gate_lower_bound", -5.0f);
        kw.kv_u32(pfx + "attention.q_lora_rank", static_cast<uint32_t>(q_lora_rank));
        kw.kv_u32(pfx + "attention.kv_lora_rank", kv_lora);
        kw.kv_u32(pfx + "rope.dimension_count", rope_dim);
        kw.kv_u32(pfx + "attention.key_length_mla", qk_mla);
        kw.kv_u32(pfx + "attention.value_length_mla", v_mla);
        kw.kv_f32(pfx + "rope.freq_base", 6000000.0f);
        kw.kv_u32(pfx + "expert_count", n_expert);
        kw.kv_u32(pfx + "expert_used_count", k_used);
        kw.kv_u32(pfx + "expert_group_count", 0);
        kw.kv_u32(pfx + "expert_group_used_count", 0);
        kw.kv_u32(pfx + "expert_feed_forward_length", ff_exp);
        kw.kv_u32(pfx + "expert_shared_feed_forward_length", ff_shexp);
        kw.kv_bool(pfx + "expert_weights_norm", true);
        kw.kv_f32(pfx + "expert_weights_scale", 2.5f);
        kw.kv_f32(pfx + "attention.layer_norm_rms_epsilon", 1e-6f);
        kw.kv_u32_arr(pfx + "attention.head_count_kv", {0u, 1u});
        kw.kv_f32_arr(pfx + "swiglu_clamp_exp",   {0.0f, 7.0f});
        kw.kv_f32_arr(pfx + "swiglu_clamp_shexp", {0.0f, 7.0f});
        kw.kv_u32(pfx + "context_length", 64);

        uint64_t data_off = 0;
        for (const auto & t : tensors) {
            kw.w_str(t.name);
            kw.w_u32(static_cast<uint32_t>(t.ne.size()));
            for (auto d : t.ne) kw.w_u64(d);
            kw.w_u32(t.ggml_type);
            kw.w_u64(data_off);
            data_off += ((t.bytes.size() + 31u) & ~size_t(31));
        }
        kw.pad32();
        for (const auto & t : tensors) {
            kw.buf.insert(kw.buf.end(), t.bytes.begin(), t.bytes.end());
            kw.pad32();
        }
        std::ofstream ofs(path, std::ios::binary);
        ROOKERY_CHECK(ofs.good());
        ofs.write(reinterpret_cast<const char *>(kw.buf.data()), static_cast<std::streamsize>(kw.buf.size()));
        ROOKERY_CHECK(ofs.good());
    };

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        ROOKERY_CHECK(a.size() == b.size() && !a.empty());
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            ROOKERY_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };

    struct B3Hook final : public LayerHook {
        int calls = 0;
        bool hooks_layer(int il) const override { return il == 0; }
        void on_post_layer(int, int, float *, int, int, int, cudaStream_t) override { ++calls; }
    };

    const std::string p_direct = "/tmp/rookery_test_bailingmoe3_direct.gguf";
    const std::string p_lora   = "/tmp/rookery_test_bailingmoe3_lora.gguf";
    build_b3_gguf(p_direct, 0);
    build_b3_gguf(p_lora,   128);

    const std::vector<int32_t> prompt = {2, 9, 17, 31, 45, 11, 23, 52};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7};

    auto verify = [&](const std::string & tag, const std::string & path,
                      KvCacheType kv_type, double tol_pp, double tol_d1, bool check_cp_and_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = path;
        cpu_o.arch       = "bailingmoe3";
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = kv_type;
        cpu_o.n_threads  = 2;
        cpu_o.force_cpu  = true;

        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu && cm->caps().has_state_checkpoints);

        std::vector<float> c_pp, c_d1;
        if (check_cp_and_hook) {
            std::vector<float> c_tmp, c_restored, c_ref44;
            cm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, c_tmp, false);
            StateCheckpoint cp;
            cm->save_checkpoint(cp, 4);
            cm->forward({60, 61}, {4, 5}, c_tmp, false);
            cm->restore_checkpoint(cp);
            cm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, c_restored, true);

            cm->reset_state();
            cm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, c_tmp, false);
            cm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, c_ref44, true);
            ROOKERY_CHECK(rel_l2(c_ref44, c_restored) < 1e-5);

            cm->reset_state();
            cm->forward(prompt, pos, c_pp, true);
            std::printf("  [BailingMoE3 CPU KDA checkpoint %-6s kv=%-4s] exact_44=%.6f vs_T8=%.6f\n",
                        tag.c_str(), kv_cache_type_name(kv_type), rel_l2(c_ref44, c_restored), rel_l2(c_pp, c_restored));
            std::fflush(stdout);
            ROOKERY_CHECK(rel_l2(c_pp, c_restored) < 0.01);
        } else {
            cm->forward(prompt, pos, c_pp, true);
        }

        const int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        const int32_t ct1 = cm->forward_decode_greedy(ct0, 8);
        cm->forward_decode_logits(ct1, 9, c_d1);

        if (check_cp_and_hook) {
            B3Hook chook;
            cm->set_layer_hook(&chook);
            cm->reset_state();
            std::vector<float> c_hk;
            cm->forward(prompt, pos, c_hk, true);
            (void) cm->forward_decode_greedy(ct0, 8);
            ROOKERY_CHECK(chook.calls == 2);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu && gm->caps().has_state_checkpoints);
            gm->warmup_decode_graphs();

            std::vector<float> g_pp, g_d1;
            if (check_cp_and_hook) {
                std::vector<float> g_tmp, g_restored, g_ref44;
                gm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, g_tmp, false);
                StateCheckpoint gcp;
                gm->save_checkpoint(gcp, 4);
                gm->forward({60, 61}, {4, 5}, g_tmp, false);
                gm->restore_checkpoint(gcp);
                gm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, g_restored, true);

                gm->reset_state();
                gm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, g_tmp, false);
                gm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, g_ref44, true);

                gm->reset_state();
                gm->forward(prompt, pos, g_pp, true);
                const double cp_exact = rel_l2(g_ref44, g_restored);
                const double cp_chunk = rel_l2(g_pp, g_restored);
                std::printf("  [BailingMoE3 CUDA KDA checkpoint %-6s kv=%-4s] exact_44=%.6f vs_T8=%.6f\n",
                            tag.c_str(), kv_cache_type_name(kv_type), cp_exact, cp_chunk);
                std::fflush(stdout);
                ROOKERY_CHECK(cp_exact < 1e-5);
                ROOKERY_CHECK(cp_chunk < 0.015);
            } else {
                gm->forward(prompt, pos, g_pp, true);
            }

            const int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            const int32_t gt1 = gm->forward_decode_greedy(gt0, 8);
            gm->forward_decode_logits(gt1, 9, g_d1);

            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            const double ma_pp  = max_abs(c_pp, g_pp);
            const double ma_d1  = max_abs(c_d1, g_d1);
            std::printf("  [BailingMoE3 CPU-vs-CUDA %-6s kv=%-4s] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        tag.c_str(), kv_cache_type_name(kv_type), ma_pp, ma_d1, rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < tol_pp);
            ROOKERY_CHECK(rl2_d1 < tol_d1);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            if (check_cp_and_hook) {
                B3Hook ghook;
                gm->set_layer_hook(&ghook);
                gm->reset_state();
                std::vector<float> g_hk;
                gm->forward(prompt, pos, g_hk, true);
                (void) gm->forward_decode_greedy(gt0, 8);
                ROOKERY_CHECK(ghook.calls == 2);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify("direct", p_direct, KvCacheType::F16,  0.030, 0.030, true);
    verify("direct", p_direct, KvCacheType::Q8_0, 0.030, 0.030, false);
    verify("direct", p_direct, KvCacheType::Q4_0, 0.045, 0.045, false);
    verify("qlora",  p_lora,   KvCacheType::Q4_0, 0.045, 0.045, true);

    std::remove(p_direct.c_str());
    std::remove(p_lora.c_str());
    std::printf("[PASS] Unified BailingMoE3 (KDA + RoPE-576 MLA + Dense/MoE CPU%s parity + Q4_0/Q8_0/F16 KV + KDA checkpoints) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_gemma4_cpu_cuda_parity() {
    using namespace rookery;

    struct MiniGgufWriter {
        std::vector<uint8_t> buf;
        void w_u32(uint32_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { w_str(k); w_u32(6); w_f32(v); }
        void kv_u32_arr(const std::string & k, const std::vector<uint32_t> & v) {
            w_str(k); w_u32(9); w_u32(4); w_u64(v.size());
            for (uint32_t x : v) w_u32(x);
        }
        void kv_bool_arr(const std::string & k, const std::vector<bool> & v) {
            w_str(k); w_u32(9); w_u32(7); w_u64(v.size());
            for (bool b : v) buf.push_back(b ? 1 : 0);
        }
        void pad32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };

    struct TensorRec {
        std::string           name;
        std::vector<uint64_t> ne;
        uint32_t              ggml_type;
        std::vector<uint8_t>  bytes;
    };

    auto make_f32 = [](size_t n, uint32_t seed, float scale = 0.06f, float bias = 0.0f) {
        std::vector<float> out(n);
        uint64_t s = seed ? seed : 1ULL;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u) - 0.5f;
            out[i] = bias + u * 2.0f * scale;
        }
        return out;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(float));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
        auto * dst = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return out;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK(v.size() % 32 == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> out(nb * sizeof(BlockQ8_0));
        auto * dst = reinterpret_cast<BlockQ8_0 *>(out.data());
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b * 32 + j]));
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            dst[b].d = cpu::f32_to_f16(d);
            for (int j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrintf(v[b * 32 + j] * id));
                dst[b].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        return out;
    };

    const int H          = 256;
    const int V          = 64;
    const int n_head     = 4;
    const int hd_swa     = 256;
    const int hd_full    = 512;
    const int rope_swa   = 256;
    const int rope_full  = 512;
    const int swa_win    = 4;

    auto write_g4_gguf = [&](const std::string & path, bool is_moe) {
        const int n_layers    = is_moe ? 2 : 4;
        const int shared_kv   = is_moe ? 0 : 2;
        const int n_own_kv    = n_layers - shared_kv;
        const int ple_dim     = is_moe ? 0 : 64;
        const int n_ff        = is_moe ? 256 : 512;
        const int n_expert    = is_moe ? 4 : 0;
        const int n_exp_used  = is_moe ? 2 : 0;
        const int n_ff_exp    = is_moe ? 256 : 0;
        const std::vector<bool> is_swa = is_moe
            ? std::vector<bool>{true, false}
            : std::vector<bool>{true, false, true, false};
        const std::vector<uint32_t> n_head_kv = is_moe
            ? std::vector<uint32_t>{2, 1}
            : std::vector<uint32_t>{2, 1, 2, 1};

        std::vector<TensorRec> ts;
        auto add_f32 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc, float bias = 0.0f) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 0u, pack_f32(make_f32(tot, seed, sc, bias))});
        };
        auto add_f16 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 1u, pack_f16(make_f32(tot, seed, sc, 0.0f))});
        };
        auto add_q8 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 8u, pack_q8_0(make_f32(tot, seed, sc, 0.0f))});
        };

        const uint32_t base = is_moe ? 9100u : 8100u;
        {
            auto emb = make_f32(static_cast<size_t>(H) * V, base + 1, 0.04f, 0.0f);
            if (is_moe) {
                for (int v = 0; v < V; ++v) {
                    for (int d = 0; d < 8; ++d) emb[static_cast<size_t>(v) * H + d] += 0.06f;
                }
            }
            ts.push_back({"token_embd.weight", {uint64_t(H), uint64_t(V)}, 1u, pack_f16(emb)});
        }
        add_f32("output_norm.weight", {uint64_t(H)}, base + 2, 0.05f, 1.0f);
        if (is_moe) {
            add_f16("output.weight", {uint64_t(H), uint64_t(V)}, base + 3, 0.04f);
        }
        if (ple_dim > 0) {
            const uint64_t ple_tot = static_cast<uint64_t>(n_layers * ple_dim);
            add_f16("per_layer_token_embd.weight", {ple_tot, uint64_t(V)}, base + 4, 0.04f);
            add_f16("per_layer_model_proj.weight", {uint64_t(H), ple_tot}, base + 5, 0.04f);
            add_f32("per_layer_proj_norm.weight",  {uint64_t(ple_dim)},    base + 6, 0.05f, 1.0f);
        }

        // Proportional NeoX RoPE frequencies for full-attention layers (first 25% rotated, rest unrotated 1e30)
        {
            std::vector<float> rf(static_cast<size_t>(rope_full / 2), 1e30f);
            for (int i = 0; i < rope_full / 8; ++i) rf[static_cast<size_t>(i)] = 1.0f;
            ts.push_back({"rope_freqs.weight", {uint64_t(rope_full / 2)}, 0u, pack_f32(rf)});
        }

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = base + 100u * static_cast<uint32_t>(il + 1);
            const bool swa    = is_swa[static_cast<size_t>(il)];
            const bool has_kv = (il < n_own_kv);
            const int hd      = swa ? hd_swa : hd_full;
            const int n_kv    = static_cast<int>(n_head_kv[static_cast<size_t>(il)]);

            add_f32(p + "attn_norm.weight",           {uint64_t(H)}, s + 1, 0.05f, 1.0f);
            add_f16(p + "attn_q.weight",              {uint64_t(H), uint64_t(n_head * hd)}, s + 2, 0.04f);
            if (has_kv) {
                add_f16(p + "attn_k.weight",          {uint64_t(H), uint64_t(n_kv * hd)}, s + 3, 0.04f);
                // Exercise k_eq_v alternative attention on full-attn layer of MoE variant (no attn_v.weight)
                if (!(is_moe && !swa)) {
                    add_f16(p + "attn_v.weight",      {uint64_t(H), uint64_t(n_kv * hd)}, s + 4, 0.04f);
                }
                add_f32(p + "attn_k_norm.weight",     {uint64_t(hd)}, s + 5, 0.05f, 1.0f);
            }
            add_f32(p + "attn_q_norm.weight",         {uint64_t(hd)}, s + 6, 0.05f, 1.0f);
            add_f16(p + "attn_output.weight",         {uint64_t(n_head * hd), uint64_t(H)}, s + 7, 0.04f);
            add_f32(p + "post_attention_norm.weight", {uint64_t(H)}, s + 8, 0.05f, 1.0f);

            add_f32(p + "ffn_norm.weight",            {uint64_t(H)}, s + 10, 0.05f, 1.0f);
            add_f16(p + "ffn_gate.weight",            {uint64_t(H), uint64_t(n_ff)}, s + 11, 0.04f);
            add_f16(p + "ffn_up.weight",              {uint64_t(H), uint64_t(n_ff)}, s + 12, 0.04f);
            add_f16(p + "ffn_down.weight",            {uint64_t(n_ff), uint64_t(H)}, s + 13, 0.04f);
            add_f32(p + "post_ffw_norm.weight",       {uint64_t(H)}, s + 14, 0.05f, 1.0f);

            if (is_moe) {
                add_f32(p + "pre_ffw_norm_2.weight",  {uint64_t(H)}, s + 20, 0.05f, 1.0f);
                add_f32(p + "post_ffw_norm_1.weight", {uint64_t(H)}, s + 21, 0.05f, 1.0f);
                add_f32(p + "post_ffw_norm_2.weight", {uint64_t(H)}, s + 22, 0.05f, 1.0f);
                {
                    auto rw = make_f32(static_cast<size_t>(H) * n_expert, s + 23, 0.25f, 0.0f);
                    // Trained-like non-degenerate routing margin across layers so 4-bit KV noise does not flip near-tie experts
                    const float anchor[4] = {1.8f, 0.9f, -0.9f, -1.8f};
                    for (int e = 0; e < n_expert; ++e) {
                        const float a = anchor[(e + il) % 4];
                        for (int d = 0; d < 8; ++d) {
                            rw[static_cast<size_t>(e) * H + d] += a;
                        }
                    }
                    ts.push_back({p + "ffn_gate_inp.weight", {uint64_t(H), uint64_t(n_expert)}, 1u, pack_f16(rw)});
                }
                add_f32(p + "ffn_gate_inp.scale",     {uint64_t(H)}, s + 24, 0.05f, 1.0f);
                add_q8 (p + "ffn_gate_up_exps.weight",{uint64_t(H), uint64_t(2 * n_ff_exp), uint64_t(n_expert)}, s + 25, 0.04f);
                add_q8 (p + "ffn_down_exps.weight",   {uint64_t(n_ff_exp), uint64_t(H), uint64_t(n_expert)}, s + 26, 0.04f);
                add_f32(p + "ffn_down_exps.scale",    {uint64_t(n_expert)}, s + 27, 0.08f, 0.9f);
            }

            if (ple_dim > 0) {
                add_f16(p + "inp_gate.weight",        {uint64_t(H), uint64_t(ple_dim)}, s + 30, 0.04f);
                add_f16(p + "proj.weight",            {uint64_t(ple_dim), uint64_t(H)}, s + 31, 0.04f);
                add_f32(p + "post_norm.weight",       {uint64_t(H)}, s + 32, 0.05f, 1.0f);
            }

            // Per-layer scalar output scale
            std::vector<float> lsc = {0.92f + 0.02f * static_cast<float>(il)};
            ts.push_back({p + "layer_output_scale.weight", {1u}, 0u, pack_f32(lsc)});
        }

        MiniGgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(20);
        w.kv_str("general.architecture", "gemma4");
        w.kv_str("general.name", is_moe ? "unit-gemma4-moe" : "unit-gemma4-dense-ple");
        w.kv_u32("gemma4.block_count", static_cast<uint32_t>(n_layers));
        w.kv_u32("gemma4.embedding_length", static_cast<uint32_t>(H));
        w.kv_u32("gemma4.attention.head_count", static_cast<uint32_t>(n_head));
        w.kv_u32_arr("gemma4.attention.head_count_kv", n_head_kv);
        w.kv_u32("gemma4.attention.key_length", static_cast<uint32_t>(hd_full));
        w.kv_u32("gemma4.attention.key_length_swa", static_cast<uint32_t>(hd_swa));
        w.kv_u32("gemma4.rope.dimension_count", static_cast<uint32_t>(rope_full));
        w.kv_u32("gemma4.rope.dimension_count_swa", static_cast<uint32_t>(rope_swa));
        w.kv_f32("gemma4.rope.freq_base", 1000000.0f);
        w.kv_f32("gemma4.rope.freq_base_swa", 10000.0f);
        w.kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_u32("gemma4.attention.sliding_window", static_cast<uint32_t>(swa_win));
        w.kv_bool_arr("gemma4.attention.sliding_window_pattern", is_swa);
        w.kv_u32("gemma4.attention.shared_kv_layers", static_cast<uint32_t>(shared_kv));
        w.kv_u32("gemma4.embedding_length_per_layer_input", static_cast<uint32_t>(ple_dim));
        w.kv_u32("gemma4.feed_forward_length", static_cast<uint32_t>(n_ff));
        w.kv_u32("gemma4.expert_count", static_cast<uint32_t>(n_expert));
        w.kv_u32("gemma4.expert_used_count", static_cast<uint32_t>(n_exp_used));
        w.kv_u32("gemma4.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        w.kv_f32("gemma4.final_logit_softcapping", 30.0f);

        // Fix exact KV count (22 keys written above)
        const uint64_t kv_cnt = 22;
        std::memcpy(w.buf.data() + 16, &kv_cnt, sizeof(kv_cnt));

        uint64_t off = 0;
        for (const auto & t : ts) {
            w.w_str(t.name);
            w.w_u32(static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) w.w_u64(d);
            w.w_u32(t.ggml_type);
            w.w_u64(off);
            off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
        }
        w.pad32();
        for (const auto & t : ts) {
            w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
            w.pad32();
        }
        std::ofstream ofs(path, std::ios::binary);
        ROOKERY_CHECK(ofs.good());
        ofs.write(reinterpret_cast<const char *>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
        ROOKERY_CHECK(ofs.good());
    };

    const std::string p_dense = "/tmp/rookery_unit_gemma4_dense_ple.gguf";
    const std::string p_moe   = "/tmp/rookery_unit_gemma4_moe.gguf";
    write_g4_gguf(p_dense, false);
    write_g4_gguf(p_moe,   true);

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        }
        return m;
    };

    struct G4Hook final : LayerHook {
        int target_layer = 0;
        int calls        = 0;
        int first_T      = 0;
        int last_T       = 0;
        explicit G4Hook(int il) : target_layer(il) {}
        bool hooks_layer(int il) const override { return il == target_layer; }
        void on_post_layer(int, int, float *, int T, int, int, cudaStream_t) override {
            if (calls == 0) first_T = T;
            last_T = T;
            ++calls;
        }
    };

    const std::vector<int32_t> prompt = {3, 14, 27, 8, 51, 19, 42, 6};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7};

    auto verify = [&](const std::string & tag, const std::string & path, KvCacheType kv_type,
                      double tol_pp, double tol_d1, int hook_layer, bool check_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = path;
        cpu_o.arch       = "gemma4";
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = kv_type;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;
        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu && cm->caps().n_embd == H);

        // Verify !compute_logits prefill fast-path (skips shared-KV tail when hook == nullptr) + full prefill + decode
        std::vector<float> c_no_logits, c_pp, c_d1;
        cm->forward({3, 14, 27, 8}, {0, 1, 2, 3}, c_no_logits, false);
        cm->reset_state();
        cm->forward(prompt, pos, c_pp, true);
        ROOKERY_CHECK(static_cast<int>(c_pp.size()) == V);
        for (float v : c_pp) ROOKERY_CHECK(std::isfinite(v));

        const int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        const int32_t ct1 = cm->forward_decode_greedy(ct0, 8);
        cm->forward_decode_logits(ct1, 9, c_d1);
        ROOKERY_CHECK(static_cast<int>(c_d1.size()) == V);
        for (float v : c_d1) ROOKERY_CHECK(std::isfinite(v));

        if (check_hook) {
            G4Hook chook(hook_layer);
            cm->set_layer_hook(&chook);
            cm->reset_state();
            std::vector<float> c_hk;
            cm->forward(prompt, pos, c_hk, true);
            (void) cm->forward_decode_greedy(ct0, 8);
            // Must NOT prune T=8 -> 1 before hook_layer even when hook_layer is a shared-KV layer!
            ROOKERY_CHECK(chook.calls == 2 && chook.first_T == static_cast<int>(prompt.size()) && chook.last_T == 1);
            // Logits with identity hook must match pruned prefill logits closely!
            ROOKERY_CHECK(rel_l2(c_pp, c_hk) < 1e-4);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu && gm->caps().n_embd == H);
            gm->warmup_decode_graphs();

            std::vector<float> g_no_logits, g_pp, g_d1;
            gm->forward({3, 14, 27, 8}, {0, 1, 2, 3}, g_no_logits, false);
            gm->reset_state();
            gm->forward(prompt, pos, g_pp, true);
            const int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            const int32_t gt1 = gm->forward_decode_greedy(gt0, 8);
            gm->forward_decode_logits(gt1, 9, g_d1);

            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            const double ma_pp  = max_abs(c_pp, g_pp);
            const double ma_d1  = max_abs(c_d1, g_d1);
            std::printf("  [Gemma4 CPU-vs-CUDA %-9s kv=%-4s] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        tag.c_str(), kv_cache_type_name(kv_type), ma_pp, ma_d1, rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < tol_pp);
            ROOKERY_CHECK(rl2_d1 < tol_d1);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            if (check_hook) {
                G4Hook ghook(hook_layer);
                gm->set_layer_hook(&ghook);
                gm->reset_state();
                std::vector<float> g_hk;
                gm->forward(prompt, pos, g_hk, true);
                (void) gm->forward_decode_greedy(gt0, 8);
                ROOKERY_CHECK(ghook.calls == 2 && ghook.first_T == static_cast<int>(prompt.size()) && ghook.last_T == 1);
                const double hk_err = rel_l2(g_pp, g_hk);
                std::printf("  [Gemma4 CUDA hook parity  %-9s kv=%-4s] pruned_vs_unpruned_rel_l2=%.6f\n",
                            tag.c_str(), kv_cache_type_name(kv_type), hk_err);
                std::fflush(stdout);
                ROOKERY_CHECK(hk_err < 2e-3);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify("dense_ple", p_dense, KvCacheType::F16,  0.010, 0.010, 3, true);
    verify("dense_ple", p_dense, KvCacheType::Q8_0, 0.025, 0.025, 3, false);
    verify("dense_ple", p_dense, KvCacheType::Q4_0, 0.060, 0.060, 3, false);
    verify("moe_26b",   p_moe,   KvCacheType::F16,  0.025, 0.025, 1, true);
    verify("moe_26b",   p_moe,   KvCacheType::Q8_0, 0.035, 0.060, 1, false);
    verify("moe_26b",   p_moe,   KvCacheType::Q4_0, 0.080, 0.100, 1, false);

    std::remove(p_dense.c_str());
    std::remove(p_moe.c_str());
    std::printf("[PASS] Unified Gemma4 (Dense+PLE+SharedKV & MoE-26B+k_eq_v CPU%s parity + Q4_0/Q8_0/F16 KV + LayerHook) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_sensenova_loop_cpu_cuda_parity() {
    using namespace rookery;

    struct MiniGgufWriter {
        std::vector<uint8_t> buf;
        void w_u32(uint32_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { w_str(k); w_u32(6); w_f32(v); }
        void kv_bool(const std::string & k, bool v)               { w_str(k); w_u32(7); buf.push_back(v ? 1 : 0); }
        void pad32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };

    struct TensorRec {
        std::string           name;
        std::vector<uint64_t> ne;
        uint32_t              ggml_type;
        std::vector<uint8_t>  bytes;
    };

    auto make_f32 = [](size_t n, uint32_t seed, float scale = 0.06f, float bias = 0.0f) {
        std::vector<float> out(n);
        uint64_t s = seed ? seed : 1ULL;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u) - 0.5f;
            out[i] = bias + u * 2.0f * scale;
        }
        return out;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(float));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
        auto * dst = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return out;
    };

    const int H          = 256;
    const int n_ff       = 512;
    const int V          = 64;
    const int n_phys     = 4;
    const int loop_start = 1;
    const int loop_end   = 3;
    const int loop_count = 2; // plan = [0, 1, 2, 1, 2, 3] => 6 visits!
    const int n_visits   = 6;
    const int n_head     = 4;
    const int n_head_kv  = 2;
    const int head_dim   = 256;
    const int rope_dim   = 64;
    const int d_conv     = 4;
    const int d_state    = 128;
    const int n_group    = 2;
    const int dt_rank    = 4;
    const int d_inner    = 512; // dt_rank * d_state
    const int conv_dim   = 2 * n_group * d_state + d_inner; // 1024
    const int qkvz_dim   = conv_dim + d_inner;              // 1536

    const std::string p_sn = "/tmp/rookery_unit_sensenova_loop.gguf";
    {
        std::vector<TensorRec> ts;
        auto add_f32 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc, float bias = 0.0f) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 0u, pack_f32(make_f32(tot, seed, sc, bias))});
        };
        auto add_f16 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 1u, pack_f16(make_f32(tot, seed, sc, 0.0f))});
        };

        add_f16("token_embd.weight",  {uint64_t(H), uint64_t(V)}, 5101u, 0.08f);
        add_f32("output_norm.weight", {uint64_t(H)}, 5102u, 0.05f, 1.0f);
        add_f16("output.weight",      {uint64_t(H), uint64_t(V)}, 5103u, 0.08f);

        for (int phys = 0; phys < n_phys; ++phys) {
            const std::string p = "blk." + std::to_string(phys) + ".";
            const uint32_t s = 5200u + static_cast<uint32_t>(phys) * 100u;
            const bool is_recr = ((phys + 1) % 2 != 0); // phys 0,2 = GDN; phys 1,3 = Full QGate-GQA d256
            const bool has_mhc = (phys >= loop_start && phys < loop_end); // phys 1,2 = mHC-2

            add_f32(p + "attn_norm.weight",           {uint64_t(H)}, s + 1, 0.05f, 1.0f);
            add_f32(p + "post_attention_norm.weight", {uint64_t(H)}, s + 2, 0.05f, 1.0f);

            if (has_mhc) {
                add_f32(p + "hc_attn_fn.weight", {uint64_t(2 * H), 8u}, s + 3, 0.04f, 0.0f);
                add_f32(p + "hc_attn_fn.bias",   {8u},                  s + 4, 0.08f, 0.0f);
                add_f32(p + "hc_ffn_fn.weight",  {uint64_t(2 * H), 8u}, s + 5, 0.04f, 0.0f);
                add_f32(p + "hc_ffn_fn.bias",    {8u},                  s + 6, 0.08f, 0.0f);
            }

            if (is_recr) {
                add_f16(p + "attn_qkv_gate.weight",  {uint64_t(H), uint64_t(qkvz_dim)}, s + 10, 0.04f);
                add_f16(p + "ssm_beta_alpha.weight", {uint64_t(H), uint64_t(2 * dt_rank)}, s + 11, 0.05f);
                add_f32(p + "ssm_conv1d.weight",     {uint64_t(d_conv), uint64_t(conv_dim)}, s + 12, 0.15f, 0.10f);
                add_f32(p + "ssm_dt.bias",           {uint64_t(dt_rank)}, s + 13, 0.2f, -0.3f);
                add_f32(p + "ssm_a",                 {uint64_t(dt_rank)}, s + 14, 0.2f, -0.8f);
                add_f32(p + "ssm_norm.weight",       {uint64_t(d_state)}, s + 15, 0.05f, 1.0f);
                add_f16(p + "ssm_out.weight",        {uint64_t(d_inner), uint64_t(H)}, s + 16, 0.04f);
            } else {
                add_f16(p + "attn_q.weight",      {uint64_t(H), uint64_t(n_head * 2 * head_dim)}, s + 20, 0.04f);
                add_f16(p + "attn_k.weight",      {uint64_t(H), uint64_t(n_head_kv * head_dim)},  s + 21, 0.04f);
                add_f16(p + "attn_v.weight",      {uint64_t(H), uint64_t(n_head_kv * head_dim)},  s + 22, 0.04f);
                add_f16(p + "attn_output.weight", {uint64_t(n_head * head_dim), uint64_t(H)},     s + 23, 0.04f);
                add_f32(p + "attn_q_norm.weight", {uint64_t(head_dim)}, s + 24, 0.05f, 1.0f);
                add_f32(p + "attn_k_norm.weight", {uint64_t(head_dim)}, s + 25, 0.05f, 1.0f);
            }

            add_f16(p + "ffn_gate.weight", {uint64_t(H), uint64_t(n_ff)}, s + 30, 0.04f);
            add_f16(p + "ffn_up.weight",   {uint64_t(H), uint64_t(n_ff)}, s + 31, 0.04f);
            add_f16(p + "ffn_down.weight", {uint64_t(n_ff), uint64_t(H)}, s + 32, 0.04f);
        }

        MiniGgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(0); // patched below
        w.kv_str ("general.architecture", "sensenova_loop");
        w.kv_str ("general.name", "unit-sensenova-loop");
        w.kv_u32 ("sensenova_loop.block_count", static_cast<uint32_t>(n_visits));
        w.kv_u32 ("sensenova_loop.nextn_predict_layers", 0);
        w.kv_u32 ("sensenova_loop.loop.start", static_cast<uint32_t>(loop_start));
        w.kv_u32 ("sensenova_loop.loop.end", static_cast<uint32_t>(loop_end));
        w.kv_u32 ("sensenova_loop.loop.count", static_cast<uint32_t>(loop_count));
        w.kv_u32 ("sensenova_loop.mhc.start", static_cast<uint32_t>(loop_start));
        w.kv_u32 ("sensenova_loop.mhc.end", static_cast<uint32_t>(loop_end));
        w.kv_u32 ("sensenova_loop.mhc.streams", 2);
        w.kv_u32 ("sensenova_loop.mhc.iterations", 20);
        w.kv_bool("sensenova_loop.mhc.fixed_identity", false);
        w.kv_f32 ("sensenova_loop.mhc.pre_scale", 1.0f);
        w.kv_u32 ("sensenova_loop.embedding_length", static_cast<uint32_t>(H));
        w.kv_u32 ("sensenova_loop.feed_forward_length", static_cast<uint32_t>(n_ff));
        w.kv_u32 ("sensenova_loop.vocab_size", static_cast<uint32_t>(V));
        w.kv_u32 ("sensenova_loop.attention.head_count", static_cast<uint32_t>(n_head));
        w.kv_u32 ("sensenova_loop.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w.kv_u32 ("sensenova_loop.attention.key_length", static_cast<uint32_t>(head_dim));
        w.kv_u32 ("sensenova_loop.rope.dimension_count", static_cast<uint32_t>(rope_dim));
        w.kv_f32 ("sensenova_loop.rope.freq_base", 10000000.0f);
        w.kv_str ("sensenova_loop.rope.scaling.type", "yarn");
        w.kv_f32 ("sensenova_loop.rope.scaling.factor", 2.0f);
        w.kv_u32 ("sensenova_loop.rope.scaling.original_context_length", 4096);
        w.kv_f32 ("sensenova_loop.attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_u32 ("sensenova_loop.ssm.conv_kernel", static_cast<uint32_t>(d_conv));
        w.kv_u32 ("sensenova_loop.ssm.state_size", static_cast<uint32_t>(d_state));
        w.kv_u32 ("sensenova_loop.ssm.group_count", static_cast<uint32_t>(n_group));
        w.kv_u32 ("sensenova_loop.ssm.time_step_rank", static_cast<uint32_t>(dt_rank));
        w.kv_u32 ("sensenova_loop.ssm.inner_size", static_cast<uint32_t>(d_inner));
        w.kv_u32 ("sensenova_loop.full_attention_interval", 2);
        const uint64_t kv_cnt = 31;
        std::memcpy(w.buf.data() + 16, &kv_cnt, sizeof(kv_cnt));

        uint64_t off = 0;
        for (const auto & t : ts) {
            w.w_str(t.name);
            w.w_u32(static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) w.w_u64(d);
            w.w_u32(t.ggml_type);
            w.w_u64(off);
            off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
        }
        w.pad32();
        for (const auto & t : ts) {
            w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
            w.pad32();
        }
        std::ofstream ofs(p_sn, std::ios::binary);
        ROOKERY_CHECK(ofs.good());
        ofs.write(reinterpret_cast<const char *>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
        ROOKERY_CHECK(ofs.good());
    }

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };

    struct SnHook final : LayerHook {
        int calls_v1 = 0, calls_v2 = 0;
        int hc_v1 = 0, hc_v2 = 0;
        bool hooks_layer(int v) const override { return v == 1 || v == 2; }
        void on_post_layer(int v, int, float *, int, int, int hc, cudaStream_t) override {
            if (v == 1) { ++calls_v1; hc_v1 = hc; }
            if (v == 2) { ++calls_v2; hc_v2 = hc; }
        }
    };

    const std::vector<int32_t> prompt = {2, 9, 17, 31, 45, 11, 23, 52};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7};

    auto verify = [&](KvCacheType kv_type, double tol_pp, double tol_d1, bool check_cp_and_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = p_sn;
        cpu_o.arch       = "sensenova_loop";
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = kv_type;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;
        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu && cm->caps().has_state_checkpoints && cm->caps().n_embd == H);

        std::vector<float> c_pp, c_d1;
        if (check_cp_and_hook) {
            std::vector<float> c_tmp, c_restored, c_ref44;
            cm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, c_tmp, false);
            StateCheckpoint ccp;
            cm->save_checkpoint(ccp, 4);
            cm->forward({60, 61}, {4, 5}, c_tmp, false);
            cm->restore_checkpoint(ccp);
            cm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, c_restored, true);

            cm->reset_state();
            cm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, c_tmp, false);
            cm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, c_ref44, true);

            cm->reset_state();
            cm->forward(prompt, pos, c_pp, true);
            ROOKERY_CHECK(rel_l2(c_ref44, c_restored) < 1e-5);
            ROOKERY_CHECK(rel_l2(c_pp, c_restored) < 1e-4);
        } else {
            cm->forward(prompt, pos, c_pp, true);
        }

        const int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        const int32_t ct1 = cm->forward_decode_greedy(ct0, 8);
        cm->forward_decode_logits(ct1, 9, c_d1);
        for (float v : c_pp) ROOKERY_CHECK(std::isfinite(v));
        for (float v : c_d1) ROOKERY_CHECK(std::isfinite(v));

        if (check_cp_and_hook) {
            SnHook chook;
            cm->set_layer_hook(&chook);
            cm->reset_state();
            std::vector<float> c_hk;
            cm->forward(prompt, pos, c_hk, true);
            (void) cm->forward_decode_greedy(ct0, 8);
            ROOKERY_CHECK(chook.calls_v1 == 2 && chook.hc_v1 == 2 && chook.calls_v2 == 2 && chook.hc_v2 == 1);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty() && kv_type != KvCacheType::Q4_0) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            gpu_o.use_mtp   = false;
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu && gm->caps().has_state_checkpoints);
            gm->warmup_decode_graphs();

            std::vector<float> g_pp, g_d1;
            if (check_cp_and_hook) {
                std::vector<float> g_tmp, g_restored, g_ref44;
                gm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, g_tmp, false);
                StateCheckpoint gcp;
                gm->save_checkpoint(gcp, 4);
                gm->forward({60, 61}, {4, 5}, g_tmp, false);
                gm->restore_checkpoint(gcp);
                gm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, g_restored, true);

                gm->reset_state();
                gm->forward({2, 9, 17, 31}, {0, 1, 2, 3}, g_tmp, false);
                gm->forward({45, 11, 23, 52}, {4, 5, 6, 7}, g_ref44, true);

                gm->reset_state();
                gm->forward(prompt, pos, g_pp, true);
                const double cp_exact = rel_l2(g_ref44, g_restored);
                const double cp_chunk = rel_l2(g_pp, g_restored);
                std::printf("  [SenseNovaLoop CUDA GDN cp kv=%-4s] exact_44=%.6f vs_T8=%.6f\n",
                            kv_cache_type_name(kv_type), cp_exact, cp_chunk);
                std::fflush(stdout);
                ROOKERY_CHECK(cp_exact < 1e-5);
                ROOKERY_CHECK(cp_chunk < 0.005);
            } else {
                gm->forward(prompt, pos, g_pp, true);
            }

            const int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            const int32_t gt1 = gm->forward_decode_greedy(gt0, 8);
            gm->forward_decode_logits(gt1, 9, g_d1);

            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            const double ma_pp  = max_abs(c_pp, g_pp);
            const double ma_d1  = max_abs(c_d1, g_d1);
            std::printf("  [SenseNovaLoop CPU-vs-CUDA kv=%-4s] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        kv_cache_type_name(kv_type), ma_pp, ma_d1, rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < tol_pp);
            ROOKERY_CHECK(rl2_d1 < tol_d1);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            if (check_cp_and_hook) {
                SnHook ghook;
                gm->set_layer_hook(&ghook);
                gm->reset_state();
                std::vector<float> g_hk;
                gm->forward(prompt, pos, g_hk, true);
                (void) gm->forward_decode_greedy(gt0, 8);
                ROOKERY_CHECK(ghook.calls_v1 == 2 && ghook.hc_v1 == 2 && ghook.calls_v2 == 2 && ghook.hc_v2 == 1);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify(KvCacheType::F16,  0.005, 0.005, true);
    verify(KvCacheType::Q8_0, 0.015, 0.015, false);
    verify(KvCacheType::Q4_0, 0.150, 0.150, false);

    std::remove(p_sn.c_str());
    std::printf("[PASS] Unified SenseNovaLoop (2x Loop + mHC-2 + GDN + YaRN QGate-GQA d256 CPU%s parity + GDN checkpoints + LayerHook) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_glm5_next_cpu_cuda_parity() {
    using namespace rookery;

    struct MiniGgufWriter {
        std::vector<uint8_t> buf;
        void w_u32(uint32_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const auto * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { w_str(k); w_u32(6); w_f32(v); }
        void kv_bool(const std::string & k, bool v)               { w_str(k); w_u32(7); buf.push_back(v ? 1 : 0); }
        void kv_u32_arr(const std::string & k, const std::vector<uint32_t> & v) {
            w_str(k); w_u32(9); w_u32(4); w_u64(v.size());
            for (uint32_t x : v) w_u32(x);
        }
        void kv_f32_arr(const std::string & k, const std::vector<float> & v) {
            w_str(k); w_u32(9); w_u32(6); w_u64(v.size());
            for (float x : v) w_f32(x);
        }
        void pad32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };

    struct TensorRec {
        std::string           name;
        std::vector<uint64_t> ne;
        uint32_t              ggml_type;
        std::vector<uint8_t>  bytes;
    };

    auto make_f32 = [](size_t n, uint32_t seed, float scale = 0.06f, float bias = 0.0f) {
        std::vector<float> out(n);
        uint64_t s = seed ? seed : 1ULL;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u) - 0.5f;
            out[i] = bias + u * 2.0f * scale;
        }
        return out;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(float));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
        auto * dst = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return out;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK(v.size() % 32 == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> out(nb * sizeof(BlockQ8_0));
        auto * dst = reinterpret_cast<BlockQ8_0 *>(out.data());
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b * 32 + j]));
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            dst[b].d = cpu::f32_to_f16(d);
            for (int j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrintf(v[b * 32 + j] * id));
                dst[b].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        return out;
    };

    const int H          = 256;
    const int V          = 64;
    const int n_layers   = 2;
    const int n_dense    = 1;
    const int n_ff_dense = 512;
    const int n_head     = 4;
    const int kda_hd     = 128;
    const int d_inner    = n_head * kda_hd; // 512
    const int q_rank     = 128;
    const int kv_rank    = 512;
    const int qk_mla     = 256;
    const int v_mla      = 256;
    const int n_expert   = 4;
    const int k_used     = 2;
    const int n_ff_exp   = 256;
    const int n_ff_sh    = 256;
    const int hc_mult    = 4;

    const std::string p_g5 = "/tmp/rookery_unit_glm5_next.gguf";
    {
        std::vector<TensorRec> ts;
        auto add_f32 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc, float bias = 0.0f) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 0u, pack_f32(make_f32(tot, seed, sc, bias))});
        };
        auto add_f16 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 1u, pack_f16(make_f32(tot, seed, sc, 0.0f))});
        };
        auto add_q8 = [&](const std::string & name, std::vector<uint64_t> ne, uint32_t seed, float sc) {
            size_t tot = 1; for (uint64_t d : ne) tot *= d;
            ts.push_back({name, std::move(ne), 8u, pack_q8_0(make_f32(tot, seed, sc, 0.0f))});
        };

        add_f16("token_embd.weight",  {uint64_t(H), uint64_t(V)}, 6101u, 0.08f);
        add_f32("output_norm.weight", {uint64_t(H)}, 6102u, 0.05f, 1.0f);
        add_f16("output.weight",      {uint64_t(H), uint64_t(V)}, 6103u, 0.08f);

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = 6200u + static_cast<uint32_t>(il) * 100u;

            add_f32(p + "attn_norm.weight",     {uint64_t(H)}, s + 1, 0.05f, 1.0f);
            add_f32(p + "ffn_norm.weight",      {uint64_t(H)}, s + 2, 0.05f, 1.0f);
            add_f16(p + "hc_attn_fn.weight",    {uint64_t(hc_mult * H), 24u}, s + 3, 0.04f);
            add_f32(p + "hc_attn_base.weight",  {24u}, s + 4, 0.1f, 0.0f);
            add_f32(p + "hc_attn_scale.weight", {3u},  s + 5, 0.05f, 0.2f);
            add_f16(p + "hc_ffn_fn.weight",     {uint64_t(hc_mult * H), 24u}, s + 6, 0.04f);
            add_f32(p + "hc_ffn_base.weight",   {24u}, s + 7, 0.1f, 0.0f);
            add_f32(p + "hc_ffn_scale.weight",  {3u},  s + 8, 0.05f, 0.2f);

            if (il == 0) {
                // KDA layer
                add_f16(p + "attn_q.weight",       {uint64_t(H), uint64_t(d_inner)}, s + 10, 0.04f);
                add_f16(p + "attn_k.weight",       {uint64_t(H), uint64_t(d_inner)}, s + 11, 0.04f);
                add_f16(p + "attn_v.weight",       {uint64_t(H), uint64_t(d_inner)}, s + 12, 0.04f);
                add_f16(p + "attn_output.weight",  {uint64_t(d_inner), uint64_t(H)}, s + 13, 0.04f);
                add_f32(p + "ssm_conv1d_q.weight", {4u, uint64_t(d_inner)}, s + 14, 0.15f, 0.10f);
                add_f32(p + "ssm_conv1d_k.weight", {4u, uint64_t(d_inner)}, s + 15, 0.15f, 0.10f);
                add_f32(p + "ssm_conv1d_v.weight", {4u, uint64_t(d_inner)}, s + 16, 0.15f, 0.10f);
                add_f16(p + "ssm_f_a.weight",      {uint64_t(H), 64u}, s + 17, 0.05f);
                add_f16(p + "ssm_f_b.weight",      {64u, uint64_t(d_inner)}, s + 18, 0.05f);
                add_f32(p + "ssm_dt.bias",         {uint64_t(d_inner)}, s + 19, 0.15f, -0.2f);
                add_f32(p + "ssm_a",               {uint64_t(n_head)},  s + 20, 0.15f, 0.8f);
                add_f16(p + "ssm_beta.weight",     {uint64_t(H), uint64_t(n_head)}, s + 21, 0.05f);
                add_f16(p + "ssm_g_a.weight",      {uint64_t(H), 64u}, s + 22, 0.05f);
                add_f16(p + "ssm_g_b.weight",      {64u, uint64_t(d_inner)}, s + 23, 0.05f);
                add_f32(p + "ssm_norm.weight",     {uint64_t(kda_hd)}, s + 24, 0.05f, 1.0f);
            } else {
                // MLA-512 layer (wk_b & wv_b in Q8_0 matching launch_batched_head_proj_q8_0)
                add_f16(p + "attn_q_a.weight",      {uint64_t(H), uint64_t(q_rank)}, s + 10, 0.04f);
                add_f32(p + "attn_q_a_norm.weight", {uint64_t(q_rank)}, s + 11, 0.05f, 1.0f);
                add_f16(p + "attn_q_b.weight",      {uint64_t(q_rank), uint64_t(n_head * qk_mla)}, s + 12, 0.04f);
                add_f16(p + "attn_kv_a_mqa.weight", {uint64_t(H), uint64_t(kv_rank)}, s + 13, 0.04f);
                add_f32(p + "attn_kv_a_norm.weight",{uint64_t(kv_rank)}, s + 14, 0.05f, 1.0f);
                add_q8 (p + "attn_k_b.weight",      {uint64_t(qk_mla), uint64_t(kv_rank), uint64_t(n_head)}, s + 15, 0.04f);
                add_q8 (p + "attn_v_b.weight",      {uint64_t(kv_rank), uint64_t(v_mla), uint64_t(n_head)},  s + 16, 0.04f);
                add_f16(p + "attn_output.weight",   {uint64_t(n_head * v_mla), uint64_t(H)}, s + 17, 0.04f);
            }

            if (il < n_dense) {
                add_f16(p + "ffn_gate.weight", {uint64_t(H), uint64_t(n_ff_dense)}, s + 30, 0.04f);
                add_f16(p + "ffn_up.weight",   {uint64_t(H), uint64_t(n_ff_dense)}, s + 31, 0.04f);
                add_f16(p + "ffn_down.weight", {uint64_t(n_ff_dense), uint64_t(H)}, s + 32, 0.04f);
            } else {
                add_f32(p + "ffn_gate_inp.weight",  {uint64_t(H), uint64_t(n_expert)}, s + 30, 0.25f, 0.0f);
                std::vector<float> eb = {1.2f, 0.6f, -0.6f, -1.2f};
                ts.push_back({p + "exp_probs_b.bias", {uint64_t(n_expert)}, 0u, pack_f32(eb)});
                add_q8 (p + "ffn_gate_exps.weight", {uint64_t(H), uint64_t(n_ff_exp), uint64_t(n_expert)}, s + 32, 0.04f);
                add_q8 (p + "ffn_up_exps.weight",   {uint64_t(H), uint64_t(n_ff_exp), uint64_t(n_expert)}, s + 33, 0.04f);
                add_q8 (p + "ffn_down_exps.weight", {uint64_t(n_ff_exp), uint64_t(H), uint64_t(n_expert)}, s + 34, 0.04f);
                add_q8 (p + "ffn_gate_shexp.weight",{uint64_t(H), uint64_t(n_ff_sh)}, s + 35, 0.04f);
                add_q8 (p + "ffn_up_shexp.weight",  {uint64_t(H), uint64_t(n_ff_sh)}, s + 36, 0.04f);
                add_q8 (p + "ffn_down_shexp.weight",{uint64_t(n_ff_sh), uint64_t(H)}, s + 37, 0.04f);
            }
        }

        MiniGgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(0);
        w.kv_str    ("general.architecture", "glm5-next");
        w.kv_str    ("general.name", "unit-glm5-next");
        w.kv_u32    ("glm5-next.block_count", static_cast<uint32_t>(n_layers));
        w.kv_u32    ("glm5-next.nextn_predict_layers", 0);
        w.kv_u32    ("glm5-next.leading_dense_block_count", static_cast<uint32_t>(n_dense));
        w.kv_u32    ("glm5-next.embedding_length", static_cast<uint32_t>(H));
        w.kv_u32    ("glm5-next.feed_forward_length", static_cast<uint32_t>(n_ff_dense));
        w.kv_u32    ("glm5-next.vocab_size", static_cast<uint32_t>(V));
        w.kv_u32    ("glm5-next.attention.head_count", static_cast<uint32_t>(n_head));
        w.kv_u32_arr("glm5-next.attention.head_count_kv", {0u, 1u});
        w.kv_u32    ("glm5-next.kda.head_dim", static_cast<uint32_t>(kda_hd));
        w.kv_f32    ("glm5-next.kda.gate_lower_bound", -5.0f);
        w.kv_u32    ("glm5-next.attention.q_lora_rank", static_cast<uint32_t>(q_rank));
        w.kv_u32    ("glm5-next.attention.kv_lora_rank", static_cast<uint32_t>(kv_rank));
        w.kv_u32    ("glm5-next.attention.key_length_mla", static_cast<uint32_t>(qk_mla));
        w.kv_u32    ("glm5-next.attention.value_length_mla", static_cast<uint32_t>(v_mla));
        w.kv_u32    ("glm5-next.expert_count", static_cast<uint32_t>(n_expert));
        w.kv_u32    ("glm5-next.expert_used_count", static_cast<uint32_t>(k_used));
        w.kv_u32    ("glm5-next.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        w.kv_u32    ("glm5-next.expert_shared_feed_forward_length", static_cast<uint32_t>(n_ff_sh));
        w.kv_bool   ("glm5-next.expert_weights_norm", true);
        w.kv_f32    ("glm5-next.expert_weights_scale", 2.5f);
        w.kv_u32    ("glm5-next.hyper_connection.count", static_cast<uint32_t>(hc_mult));
        w.kv_u32    ("glm5-next.hyper_connection.sinkhorn_iterations", 20);
        w.kv_f32    ("glm5-next.hyper_connection.epsilon", 1e-6f);
        w.kv_f32    ("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_f32_arr("glm5-next.swiglu_clamp_exp",   {0.0f, 7.0f});
        w.kv_f32_arr("glm5-next.swiglu_clamp_shexp", {0.0f, 7.0f});
        const uint64_t kv_cnt = 28;
        std::memcpy(w.buf.data() + 16, &kv_cnt, sizeof(kv_cnt));

        uint64_t off = 0;
        for (const auto & t : ts) {
            w.w_str(t.name);
            w.w_u32(static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) w.w_u64(d);
            w.w_u32(t.ggml_type);
            w.w_u64(off);
            off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
        }
        w.pad32();
        for (const auto & t : ts) {
            w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
            w.pad32();
        }
        std::ofstream ofs(p_g5, std::ios::binary);
        ROOKERY_CHECK(ofs.good());
        ofs.write(reinterpret_cast<const char *>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
        ROOKERY_CHECK(ofs.good());
    }

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        return m;
    };

    struct G5Hook final : LayerHook {
        int calls = 0, last_hc = 0;
        bool hooks_layer(int il) const override { return il == 1; }
        void on_post_layer(int, int, float *, int, int, int hc, cudaStream_t) override {
            ++calls; last_hc = hc;
        }
    };

    const std::vector<int32_t> prompt = {4, 13, 25, 39, 50, 7, 19, 61};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7};

    auto verify = [&](KvCacheType kv_type, double tol_pp, double tol_d1, bool check_cp_and_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.model_path = p_g5;
        cpu_o.arch       = "glm5-next";
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = kv_type;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;
        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu && cm->caps().has_state_checkpoints && cm->caps().hc_mult == 4);

        std::vector<float> c_pp, c_d1;
        if (check_cp_and_hook) {
            std::vector<float> c_tmp, c_restored, c_ref44;
            cm->forward({4, 13, 25, 39}, {0, 1, 2, 3}, c_tmp, false);
            StateCheckpoint ccp;
            cm->save_checkpoint(ccp, 4);
            cm->forward({1, 2}, {4, 5}, c_tmp, false);
            cm->restore_checkpoint(ccp);
            cm->forward({50, 7, 19, 61}, {4, 5, 6, 7}, c_restored, true);

            cm->reset_state();
            cm->forward({4, 13, 25, 39}, {0, 1, 2, 3}, c_tmp, false);
            cm->forward({50, 7, 19, 61}, {4, 5, 6, 7}, c_ref44, true);

            cm->reset_state();
            cm->forward(prompt, pos, c_pp, true);
            ROOKERY_CHECK(rel_l2(c_ref44, c_restored) < 1e-5);
            ROOKERY_CHECK(rel_l2(c_pp, c_restored) < 0.015);
        } else {
            cm->forward(prompt, pos, c_pp, true);
        }

        const int32_t ct0 = static_cast<int32_t>(std::max_element(c_pp.begin(), c_pp.end()) - c_pp.begin());
        const int32_t ct1 = cm->forward_decode_greedy(ct0, 8);
        cm->forward_decode_logits(ct1, 9, c_d1);
        for (float v : c_pp) ROOKERY_CHECK(std::isfinite(v));
        for (float v : c_d1) ROOKERY_CHECK(std::isfinite(v));

        if (check_cp_and_hook) {
            G5Hook chook;
            cm->set_layer_hook(&chook);
            cm->reset_state();
            std::vector<float> c_hk;
            cm->forward(prompt, pos, c_hk, true);
            (void) cm->forward_decode_greedy(ct0, 8);
            ROOKERY_CHECK(chook.calls == 2 && chook.last_hc == 4);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty() && kv_type != KvCacheType::Q4_0) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            gpu_o.use_mtp   = false;
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu && gm->caps().has_state_checkpoints && gm->caps().hc_mult == 4);
            gm->warmup_decode_graphs();

            std::vector<float> g_pp, g_d1;
            if (check_cp_and_hook) {
                std::vector<float> g_tmp, g_restored, g_ref44;
                gm->forward({4, 13, 25, 39}, {0, 1, 2, 3}, g_tmp, false);
                StateCheckpoint gcp;
                gm->save_checkpoint(gcp, 4);
                gm->forward({1, 2}, {4, 5}, g_tmp, false);
                gm->restore_checkpoint(gcp);
                gm->forward({50, 7, 19, 61}, {4, 5, 6, 7}, g_restored, true);

                gm->reset_state();
                gm->forward({4, 13, 25, 39}, {0, 1, 2, 3}, g_tmp, false);
                gm->forward({50, 7, 19, 61}, {4, 5, 6, 7}, g_ref44, true);

                gm->reset_state();
                gm->forward(prompt, pos, g_pp, true);
                const double cp_exact = rel_l2(g_ref44, g_restored);
                const double cp_chunk = rel_l2(g_pp, g_restored);
                std::printf("  [GLM5-Next CUDA KDA cp kv=%-4s] exact_44=%.6f vs_T8=%.6f\n",
                            kv_cache_type_name(kv_type), cp_exact, cp_chunk);
                std::fflush(stdout);
                ROOKERY_CHECK(cp_exact < 1e-5);
                ROOKERY_CHECK(cp_chunk < 0.015);
            } else {
                gm->forward(prompt, pos, g_pp, true);
            }

            const int32_t gt0 = static_cast<int32_t>(std::max_element(g_pp.begin(), g_pp.end()) - g_pp.begin());
            const int32_t gt1 = gm->forward_decode_greedy(gt0, 8);
            gm->forward_decode_logits(gt1, 9, g_d1);

            const double rl2_pp = rel_l2(c_pp, g_pp);
            const double rl2_d1 = rel_l2(c_d1, g_d1);
            const double ma_pp  = max_abs(c_pp, g_pp);
            const double ma_d1  = max_abs(c_d1, g_d1);
            std::printf("  [GLM5-Next CPU-vs-CUDA kv=%-4s] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        kv_cache_type_name(kv_type), ma_pp, ma_d1, rl2_pp, rl2_d1, ct0, gt0, ct1, gt1);
            std::fflush(stdout);
            ROOKERY_CHECK(rl2_pp < tol_pp);
            ROOKERY_CHECK(rl2_d1 < tol_d1);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            if (check_cp_and_hook) {
                G5Hook ghook;
                gm->set_layer_hook(&ghook);
                gm->reset_state();
                std::vector<float> g_hk;
                gm->forward(prompt, pos, g_hk, true);
                (void) gm->forward_decode_greedy(gt0, 8);
                ROOKERY_CHECK(ghook.calls == 2 && ghook.last_hc == 4);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify(KvCacheType::F16,  0.025, 0.025, true);
    verify(KvCacheType::Q8_0, 0.030, 0.030, false);
    verify(KvCacheType::Q4_0, 0.080, 0.080, false);

    std::remove(p_g5.c_str());
    std::printf("[PASS] Unified GLM5-Next (mHC-4 Sinkhorn + KDA + MLA-512 + Dense/MoE+Clamp CPU%s parity + KDA checkpoints + LayerHook) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_inkling2_loop_cpu_cuda_parity() {
    using namespace rookery;

    const std::string p_ink    = "/tmp/rookery_test_inkling2_loop_parity.gguf";
    const std::string p_lora   = "/tmp/rookery_test_inkling2_loop_parity.rklo";
    const std::string p_resmoe = "/tmp/rookery_test_inkling2_loop_resmoe.gguf";

    const int n_phys       = 4;
    const int core_start   = 1;
    const int core_end     = 3;
    const int n_passes     = 2;
    const int blk_sz       = 1;
    const int H            = 128;
    const int n_head       = 4;
    const int n_head_kv    = 2;
    const int head_dim     = 128;
    const int d_q          = n_head * head_dim;
    const int d_kv         = n_head_kv * head_dim;
    const int n_expert     = 4;
    const int n_exp_used   = 2;
    const int n_ff_exp     = 64;
    const int gate_rank    = 16;
    const int n_rel        = 16;
    const int swa_window   = 8;
    const int n_rel_extent = 16;
    const int n_conv       = 4;
    const int V_pad        = 64;
    const int V_unpad      = 60;
    const std::vector<uint8_t> is_swa = {1, 1, 0, 0};

    auto make_vals = [](size_t n, uint32_t seed, float scale, float bias = 0.0f) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = u * scale + bias;
        }
        return v;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> b(v.size() * 2);
        auto * dst = reinterpret_cast<uint16_t *>(b.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = rookery::cpu::f32_to_f16(v[i]);
        return b;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK((v.size() % 32) == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> b(nb * 34);
        for (size_t bi = 0; bi < nb; ++bi) {
            const float * src = v.data() + bi * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint16_t dh = rookery::cpu::f32_to_f16(d);
            uint8_t * dst = b.data() + bi * 34;
            std::memcpy(dst, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lround(src[i] * id));
                q = std::clamp(q, -127, 127);
                dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
        return b;
    };

    struct Ink2GgufWriter {
        std::vector<uint8_t> buf;
        uint64_t kv_count = 0;
        void w_u32(uint32_t v) { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { ++kv_count; w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { ++kv_count; w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { ++kv_count; w_str(k); w_u32(6); w_f32(v); }
        void kv_bool_arr(const std::string & k, const std::vector<uint8_t> & v) {
            ++kv_count; w_str(k); w_u32(9); w_u32(7); w_u64(v.size());
            buf.insert(buf.end(), v.begin(), v.end());
        }
        void patch_kv_count() { std::memcpy(buf.data() + 16, &kv_count, 8); }
        void align32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };

    struct TSpec { std::string name; std::vector<uint64_t> dims; uint32_t ggml_type; std::vector<uint8_t> bytes; };
    auto write_gguf_file = [](const std::string & path, Ink2GgufWriter & w, const std::vector<TSpec> & ts) {
        uint64_t data_off = 0;
        for (const auto & t : ts) {
            w.w_str(t.name);
            w.w_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w.w_u64(d);
            w.w_u32(t.ggml_type);
            w.w_u64(data_off);
            data_off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        w.align32();
        for (const auto & t : ts) {
            w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
            w.align32();
        }
        FILE * fp = std::fopen(path.c_str(), "wb");
        ROOKERY_CHECK(fp != nullptr);
        ROOKERY_CHECK(std::fwrite(w.buf.data(), 1, w.buf.size(), fp) == w.buf.size());
        std::fclose(fp);
    };

    // 1. Write base synthetic inkling2_loop GGUF
    {
        std::vector<TSpec> ts;
        auto add_f32 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc, float bias = 0.0f) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 0u, pack_f32(make_vals(n, seed, sc, bias))});
        };
        auto add_f16 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 1u, pack_f16(make_vals(n, seed, sc, 0.0f))});
        };
        auto add_q8 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 8u, pack_q8_0(make_vals(n, seed, sc, 0.0f))});
        };

        add_f16("token_embd.weight",       {uint64_t(H), uint64_t(V_pad)}, 7101u, 0.25f);
        add_f32("token_embd_norm.weight",  {uint64_t(H)},                  7102u, 0.05f, 1.0f);
        add_f32("output_res_query.weight", {uint64_t(H), 1u},              7103u, 0.15f, 0.0f);
        add_f32("output_norm.weight",      {uint64_t(H)},                  7104u, 0.05f, 1.0f);
        add_q8 ("output.weight",           {uint64_t(H), uint64_t(V_pad)}, 7105u, 0.25f);

        for (int ip = 0; ip < n_phys; ++ip) {
            const std::string p = "blk." + std::to_string(ip) + ".";
            const uint32_t s = 7200u + static_cast<uint32_t>(ip) * 100u;
            const bool swa = (is_swa[static_cast<size_t>(ip)] != 0);
            const int n_ext = swa ? swa_window : n_rel_extent;

            add_q8 (p + "attn_q.weight",         {uint64_t(H), uint64_t(d_q)},           s + 1, 0.04f);
            add_q8 (p + "attn_k.weight",         {uint64_t(H), uint64_t(d_kv)},          s + 2, 0.04f);
            add_q8 (p + "attn_v.weight",         {uint64_t(H), uint64_t(d_kv)},          s + 3, 0.04f);
            add_q8 (p + "attn_output.weight",    {uint64_t(d_q), uint64_t(H)},           s + 4, 0.04f);
            add_q8 (p + "attn_gate.weight",      {uint64_t(H), uint64_t(d_q)},           s + 5, 0.04f);
            add_f32(p + "attn_q_clip.weight",    {uint64_t(head_dim), uint64_t(n_head)}, s + 6, 0.05f, 1.0f);
            add_q8 (p + "attn_sink_proj.weight", {uint64_t(H), uint64_t(n_head)},        s + 7, 0.05f);
            add_q8 (p + "attn_rel.weight",       {uint64_t(H), uint64_t(n_head * n_rel)},s + 8, 0.04f);
            add_f32(p + "attn_rel_bias.weight",  {uint64_t(n_rel), uint64_t(n_ext)},     s + 9, 0.15f, 0.0f);
            add_f32(p + "attn_rel_clip.weight",  {uint64_t(n_rel), uint64_t(n_head)},    s + 10, 0.05f, 1.0f);
            add_f32(p + "attn_k_conv.weight",    {uint64_t(n_conv), uint64_t(d_kv)},     s + 11, 0.10f, 0.05f);
            add_f32(p + "attn_v_conv.weight",    {uint64_t(n_conv), uint64_t(d_kv)},     s + 12, 0.10f, 0.05f);
            add_f32(p + "attn_post_conv.weight", {uint64_t(n_conv), uint64_t(H)},        s + 13, 0.10f, 0.05f);
            add_f32(p + "ffn_post_conv.weight",  {uint64_t(n_conv), uint64_t(H)},        s + 14, 0.10f, 0.05f);

            if (swa) {
                add_f32(p + "attn_norm.weight",       {uint64_t(H)}, s + 15, 0.05f, 1.0f);
            } else {
                add_f32(p + "attn_q_inp_norm.weight", {uint64_t(H)}, s + 15, 0.05f, 1.0f);
                add_f32(p + "attn_k_inp_norm.weight", {uint64_t(H)}, s + 16, 0.05f, 1.0f);
                add_f32(p + "attn_v_inp_norm.weight", {uint64_t(H)}, s + 17, 0.05f, 1.0f);
                add_q8 (p + "attn_k_conv_proj.weight",{uint64_t(H), uint64_t(n_head_kv * n_conv)}, s + 18, 0.04f);
                add_q8 (p + "attn_v_conv_proj.weight",{uint64_t(H), uint64_t(n_head_kv * n_conv)}, s + 19, 0.04f);
            }

            if (ip > 0) {
                add_f32(p + "attn_res_query.weight", {uint64_t(H), uint64_t(swa ? 1 : 3)}, s + 20, 0.15f, 0.0f);
            }
            add_f32(p + "ffn_res_query.weight", {uint64_t(H), 1u}, s + 21, 0.15f, 0.0f);
            add_f32(p + "ffn_norm.weight",      {uint64_t(H)},     s + 22, 0.05f, 1.0f);

            // Non-degenerate MoE router margins so quantization noise cannot flip top-k experts
            add_f32(p + "ffn_gate_inp.weight",  {uint64_t(H), uint64_t(n_expert)}, s + 23, 0.05f, 0.0f);
            std::vector<float> eb = {1.5f, 0.8f, -0.8f, -1.5f};
            ts.push_back({p + "exp_probs_b.bias", {uint64_t(n_expert)}, 0u, pack_f32(eb)});
            add_q8 (p + "ffn_gate_up_exps.weight", {uint64_t(H), uint64_t(2 * n_ff_exp), uint64_t(n_expert)}, s + 25, 0.04f);
            add_q8 (p + "ffn_down_exps.weight",    {uint64_t(n_ff_exp), uint64_t(H), uint64_t(n_expert)},     s + 26, 0.04f);

            if (ip >= core_start && ip < core_end) {
                add_f32(p + "loop_msg_query.weight", {uint64_t(H), 4u}, s + 30, 0.15f, 0.0f);
                static const char * cnames[4] = {"q", "k", "v", "ffn"};
                for (int c = 0; c < 4; ++c) {
                    const std::string cpfx = p + "loop_" + cnames[c] + "_ctrl_";
                    add_f16(cpfx + "down.weight",   {uint64_t(2 * H), uint64_t(gate_rank)}, s + 31 + c * 3, 0.04f);
                    add_f16(cpfx + "gain.weight",   {uint64_t(gate_rank), uint64_t(H)},     s + 32 + c * 3, 0.04f);
                    add_f16(cpfx + "forget.weight", {uint64_t(gate_rank), uint64_t(H)},     s + 33 + c * 3, 0.04f);
                }
            }
        }

        Ink2GgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(0);
        w.kv_str    ("general.architecture", "inkling2_loop");
        w.kv_str    ("general.name", "unit-inkling2-loop");
        w.kv_u32    ("inkling2_loop.block_count", static_cast<uint32_t>(n_phys));
        w.kv_u32    ("inkling2_loop.embedding_length", static_cast<uint32_t>(H));
        w.kv_u32    ("inkling2_loop.attention.head_count", static_cast<uint32_t>(n_head));
        w.kv_u32    ("inkling2_loop.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w.kv_u32    ("inkling2_loop.attention.key_length", static_cast<uint32_t>(head_dim));
        w.kv_u32    ("inkling2_loop.expert_count", static_cast<uint32_t>(n_expert));
        w.kv_u32    ("inkling2_loop.expert_used_count", static_cast<uint32_t>(n_exp_used));
        w.kv_u32    ("inkling2_loop.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        w.kv_u32    ("inkling2_loop.vocab_size", static_cast<uint32_t>(V_pad));
        w.kv_u32    ("inkling2_loop.vocab_size_unpadded", static_cast<uint32_t>(V_unpad));
        w.kv_u32    ("inkling2_loop.attn_res.block_size", static_cast<uint32_t>(blk_sz));
        w.kv_u32    ("inkling2_loop.attention.sliding_window", static_cast<uint32_t>(swa_window));
        w.kv_u32    ("inkling2_loop.shortconv.l_cache", static_cast<uint32_t>(n_conv));
        w.kv_u32    ("inkling2_loop.attention.relative_length", static_cast<uint32_t>(n_rel));
        w.kv_u32    ("inkling2_loop.attention.relative_extent", static_cast<uint32_t>(n_rel_extent));
        w.kv_f32    ("inkling2_loop.attention.qk_clip", 22.627417f);
        w.kv_f32    ("inkling2_loop.attention.relative_clip", 8.0f);
        w.kv_u32    ("inkling2_loop.attention.log_scale_floor", 4);
        w.kv_f32    ("inkling2_loop.attention.log_scale_alpha", 0.1f);
        w.kv_f32    ("inkling2_loop.activation.situ_beta", 4.0f);
        w.kv_f32    ("inkling2_loop.activation.situ_linear_beta", 25.0f);
        w.kv_f32    ("inkling2_loop.expert_weights_scale", 2.0f);
        w.kv_f32    ("inkling2_loop.final_logit_softcapping", 30.0f);
        w.kv_f32    ("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_bool_arr("inkling2_loop.attention.sliding_window_pattern", is_swa);
        w.kv_u32    ("inkling2_loop.loop.start", static_cast<uint32_t>(core_start));
        w.kv_u32    ("inkling2_loop.loop.end", static_cast<uint32_t>(core_end));
        w.kv_u32    ("inkling2_loop.loop.count", static_cast<uint32_t>(n_passes));
        w.kv_u32    ("inkling2_loop.loop.gate_rank", static_cast<uint32_t>(gate_rank));
        w.patch_kv_count();
        write_gguf_file(p_ink, w, ts);
    }

    // 2. Write synthetic RKLO v1 LoRA file (layer 0 Q & O, layer 2 K & V)
    {
        FILE * fp = std::fopen(p_lora.c_str(), "wb");
        ROOKERY_CHECK(fp != nullptr);
        const char magic[4] = {'R', 'K', 'L', 'O'};
        const uint32_t ver = 1;
        const std::string meta = "{\"name\":\"unit\"}";
        const uint32_t jlen = static_cast<uint32_t>(meta.size());
        const uint32_t n_entries = 4;
        std::fwrite(magic, 1, 4, fp);
        std::fwrite(&ver, 4, 1, fp);
        std::fwrite(&jlen, 4, 1, fp);
        std::fwrite(meta.data(), 1, jlen, fp);
        std::fwrite(&n_entries, 4, 1, fp);

        auto write_entry = [&](uint32_t ip, uint32_t tid, uint32_t in_d, uint32_t out_d, uint32_t rank, float sc, uint32_t seed) {
            std::fwrite(&ip, 4, 1, fp);
            std::fwrite(&tid, 4, 1, fp);
            std::fwrite(&in_d, 4, 1, fp);
            std::fwrite(&out_d, 4, 1, fp);
            std::fwrite(&rank, 4, 1, fp);
            std::fwrite(&sc, 4, 1, fp);
            auto a_b = pack_f16(make_vals(static_cast<size_t>(rank) * in_d, seed, 0.15f));
            auto b_b = pack_f16(make_vals(static_cast<size_t>(out_d) * rank, seed + 1, 0.15f));
            std::fwrite(a_b.data(), 1, a_b.size(), fp);
            std::fwrite(b_b.data(), 1, b_b.size(), fp);
        };
        write_entry(0, 0, static_cast<uint32_t>(H),   static_cast<uint32_t>(d_q),  4, 0.25f, 8001u);
        write_entry(0, 3, static_cast<uint32_t>(d_q), static_cast<uint32_t>(H),    4, 0.25f, 8011u);
        write_entry(2, 1, static_cast<uint32_t>(H),   static_cast<uint32_t>(d_kv), 4, 0.25f, 8021u);
        write_entry(2, 2, static_cast<uint32_t>(H),   static_cast<uint32_t>(d_kv), 4, 0.25f, 8031u);
        std::fclose(fp);
    }

    // 3. Write synthetic ResidualMoEBank GGUF sidecar (layers 0 & 2, E=4, k=2, ff=32)
    {
        const int rm_E = 4, rm_k = 2, rm_ff = 32;
        std::vector<TSpec> ts;
        for (int ip : {0, 2}) {
            const std::string p = "blk." + std::to_string(ip) + ".";
            const uint32_t s = 8500u + static_cast<uint32_t>(ip) * 50u;
            // Clear deterministic routing gap in resmoe router (row 0 & 1 strongly positive via fixed bias-free weights)
            std::vector<float> rw = make_vals(static_cast<size_t>(H) * rm_E, s + 1, 0.05f, 0.0f);
            for (int d = 0; d < H; ++d) {
                rw[0 * H + d] += 0.20f;
                rw[1 * H + d] += 0.10f;
                rw[2 * H + d] -= 0.15f;
                rw[3 * H + d] -= 0.25f;
            }
            ts.push_back({p + "res_ffn_gate_inp.weight",     {uint64_t(H), uint64_t(rm_E)}, 0u, pack_f32(rw)});
            ts.push_back({p + "res_ffn_gate_up_exps.weight", {uint64_t(H), uint64_t(2 * rm_ff), uint64_t(rm_E)}, 8u,
                          pack_q8_0(make_vals(static_cast<size_t>(H) * 2 * rm_ff * rm_E, s + 2, 0.08f))});
            ts.push_back({p + "res_ffn_down_exps.weight",    {uint64_t(rm_ff), uint64_t(H), uint64_t(rm_E)}, 8u,
                          pack_q8_0(make_vals(static_cast<size_t>(rm_ff) * H * rm_E, s + 3, 0.08f))});
        }
        Ink2GgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(0);
        w.kv_u32("res_moe.expert_count", static_cast<uint32_t>(rm_E));
        w.kv_u32("res_moe.expert_used_count", static_cast<uint32_t>(rm_k));
        w.patch_kv_count();
        write_gguf_file(p_resmoe, w, ts);
    }

    const std::vector<int32_t> prompt = {1, 5, 12, 3, 27, 41, 8, 19};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7};

    auto argmax_v = [](const std::vector<float> & v) -> int32_t {
        int32_t best = 0;
        for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
        return best;
    };
    auto diff_stats = [](const std::vector<float> & a, const std::vector<float> & b) {
        ROOKERY_CHECK(a.size() == b.size());
        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            ROOKERY_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            max_abs = std::max(max_abs, std::fabs(d));
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::pair<double, double>{max_abs, std::sqrt(num / std::max(den, 1e-12))};
    };

    struct Ink2Hook final : public LayerHook {
        int calls_interior = 0;
        int calls_final    = 0;
        bool hooks_layer(int il) const override { return il == 1 || il == 3; }
        void on_post_layer(int il, int /*dev*/, float * /*buf*/, int /*T*/, int /*H*/, int hc, cudaStream_t /*st*/) override {
            ROOKERY_CHECK(hc == 1);
            if (il == 1) ++calls_interior;
            if (il == 3) ++calls_final;
        }
    };

    std::vector<float> base_cpu_logits;
    auto verify = [&](KvCacheType kv_type, double tol_pp, double tol_d1, bool check_cp_hook, bool with_sidecars) {
        ModelLoadOpts cpu_o;
        cpu_o.arch      = "inkling2_loop";
        cpu_o.model_path = p_ink;
        cpu_o.max_ctx   = 64;
        cpu_o.kv_type   = kv_type;
        cpu_o.force_cpu = true;
        cpu_o.n_threads = 2;
        if (with_sidecars) {
            cpu_o.lora_path    = p_lora;
            cpu_o.resmoe_path  = p_resmoe;
            cpu_o.resmoe_scale = 0.5f;
        }
        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu);
        ROOKERY_CHECK(cm->caps().has_state_checkpoints);
        ROOKERY_CHECK(cm->caps().n_embd == H);
        ROOKERY_CHECK(cm->caps().hc_mult == 1);
        if (with_sidecars) {
            ROOKERY_CHECK(cm->resmoe_info().active && cm->resmoe_info().layers == 2);
            ROOKERY_CHECK(cm->lora_path() == p_lora);
        }

        std::vector<float> c_pp, c_d1;
        cm->forward(prompt, pos, c_pp, true);
        ROOKERY_CHECK(static_cast<int>(c_pp.size()) == V_unpad);
        const int32_t ct0 = argmax_v(c_pp);
        cm->forward_decode_logits(ct0, 8, c_d1);
        const int32_t ct1 = argmax_v(c_d1);
        for (float v : c_pp) ROOKERY_CHECK(std::isfinite(v));
        for (float v : c_d1) ROOKERY_CHECK(std::isfinite(v));

        if (!with_sidecars && kv_type == KvCacheType::F16) {
            base_cpu_logits = c_pp;
        }
        if (with_sidecars) {
            auto [dm, dr] = diff_stats(c_pp, base_cpu_logits);
            std::printf("  [Inkling2-CPU sidecars LoRA+ResMoE vs base] max_abs=%.5f rel_l2=%.5f\n", dm, dr);
            ROOKERY_CHECK(dm > 1e-4);
        }

        if (check_cp_hook) {
            // ConvCheckpoint save/restore + exact rollback determinism
            cm->reset_state();
            std::vector<float> p4_out, a_d, b_d, r_d;
            cm->forward({prompt[0], prompt[1], prompt[2], prompt[3]}, {0, 1, 2, 3}, p4_out, true);
            StateCheckpoint cp;
            cm->save_checkpoint(cp, 4);
            cm->forward({prompt[4], prompt[5], prompt[6], prompt[7]}, {4, 5, 6, 7}, a_d, true);
            cm->restore_checkpoint(cp);
            // Diverge with different tokens, then restore again and replay exact suffix
            std::vector<float> div_out;
            cm->forward({11, 22}, {4, 5}, div_out, true);
            cm->restore_checkpoint(cp);
            cm->forward({prompt[4], prompt[5], prompt[6], prompt[7]}, {4, 5, 6, 7}, b_d, true);
            auto [m_ex, r_ex] = diff_stats(a_d, b_d);
            auto [m_8,  r_8 ] = diff_stats(a_d, c_pp);
            std::printf("  [Inkling2-CPU Conv cp] exact_44=%.6f vs_T8=%.6f\n", m_ex, r_8);
            ROOKERY_CHECK(m_ex < 1e-5);
            ROOKERY_CHECK(r_8  < 1e-4);

            // LayerHook on interior looped layer (ip=1 -> 2 passes per call!) and final layer (ip=3 -> 1 per call)
            Ink2Hook hk;
            cm->set_layer_hook(&hk);
            cm->reset_state();
            std::vector<float> tmp;
            cm->forward(prompt, pos, tmp, true);
            (void) cm->forward_decode_greedy(ct0, 8);
            ROOKERY_CHECK(hk.calls_interior == 4 && hk.calls_final == 2);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu);

            std::vector<float> g_pp, g_d1;
            gm->forward(prompt, pos, g_pp, true);
            const int32_t gt0 = argmax_v(g_pp);
            gm->forward_decode_logits(gt0, 8, g_d1);
            const int32_t gt1 = argmax_v(g_d1);

            auto [m_pp, r_pp] = diff_stats(c_pp, g_pp);
            auto [m_d1, r_d1] = diff_stats(c_d1, g_d1);
            std::printf("  [Inkling2 kv=%s%s CPU vs CUDA] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        kv_cache_type_name(kv_type), with_sidecars ? "+LoRA+ResMoE" : "",
                        m_pp, m_d1, r_pp, r_d1, ct0, gt0, ct1, gt1);
            ROOKERY_CHECK(r_pp < tol_pp);
            ROOKERY_CHECK(r_d1 < tol_d1);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            if (check_cp_hook) {
                Ink2Hook ghk;
                gm->set_layer_hook(&ghk);
                gm->reset_state();
                std::vector<float> tmp;
                gm->forward(prompt, pos, tmp, true);
                (void) gm->forward_decode_greedy(gt0, 8);
                ROOKERY_CHECK(ghk.calls_interior == 4 && ghk.calls_final == 2);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify(KvCacheType::F16,  0.020, 0.020, true,  false);
    verify(KvCacheType::Q8_0, 0.025, 0.025, false, false);
    verify(KvCacheType::Q4_0, 0.060, 0.060, false, false);
    verify(KvCacheType::F16,  0.020, 0.020, false, true);

    std::remove(p_ink.c_str());
    std::remove(p_lora.c_str());
    std::remove(p_resmoe.c_str());
    std::printf("[PASS] Unified Inkling2-Loop (DepthMix + 2x Loop Ctrl + SWA/Global ShortConv+RelBias+Sink + SiTU MoE + RKLO LoRA + ResMoE CPU%s parity + Conv checkpoints + LayerHook) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_maxwell_moe_cpu_cuda_parity() {
    using namespace rookery;

    const std::string p_mx = "/tmp/rookery_test_maxwell_moe_parity.gguf";

    const int n_layers     = 2; // 1 dense + 1 MoE+shared
    const int n_dense      = 1;
    const int H            = 128;
    const int hc_mult      = 4;
    const int n_head       = 8;
    const int n_head_kv    = 1; // GQA=8 -> exercises gqa8 shared-KV MSA fast path on CUDA!
    const int head_dim     = 128;
    const int idx_n_head   = 1;
    const int idx_head_dim = 128;
    const int idx_blk_size = 4;
    const int idx_prefix   = 1;
    const int idx_local    = 1;
    const int idx_top_k    = 1;
    const int idx_dense_p  = 8;
    const int n_ff_dense   = 256;
    const int n_expert     = 4;
    const int n_exp_used   = 2;
    const int n_ff_exp     = 64;
    const int n_ff_shexp   = 64;
    const int V            = 64;

    auto make_vals = [](size_t n, uint32_t seed, float scale, float bias = 0.0f) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = u * scale + bias;
        }
        return v;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> b(v.size() * 2);
        auto * dst = reinterpret_cast<uint16_t *>(b.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return b;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK((v.size() % 32) == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> b(nb * 34);
        for (size_t bi = 0; bi < nb; ++bi) {
            const float * src = v.data() + bi * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint16_t dh = cpu::f32_to_f16(d);
            uint8_t * dst = b.data() + bi * 34;
            std::memcpy(dst, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = std::clamp(static_cast<int>(std::lround(src[i] * id)), -127, 127);
                dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
        return b;
    };

    struct MxGgufWriter {
        std::vector<uint8_t> buf;
        uint64_t kv_count = 0;
        void w_u32(uint32_t v) { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { ++kv_count; w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { ++kv_count; w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { ++kv_count; w_str(k); w_u32(6); w_f32(v); }
        void kv_bool(const std::string & k, bool v)               { ++kv_count; w_str(k); w_u32(7); buf.push_back(v ? 1 : 0); }
        void patch_kv_count() { std::memcpy(buf.data() + 16, &kv_count, 8); }
        void align32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };
    struct TSpec { std::string name; std::vector<uint64_t> dims; uint32_t ggml_type; std::vector<uint8_t> bytes; };

    {
        std::vector<TSpec> ts;
        auto add_f32 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc, float bias = 0.0f) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 0u, pack_f32(make_vals(n, seed, sc, bias))});
        };
        auto add_f16 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 1u, pack_f16(make_vals(n, seed, sc, 0.0f))});
        };
        auto add_q8 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 8u, pack_q8_0(make_vals(n, seed, sc, 0.0f))});
        };

        add_f16("token_embd.weight",      {uint64_t(H), uint64_t(V)}, 9101u, 0.25f);
        add_f16("output_hc_fn.weight",    {uint64_t(hc_mult * H), 4u}, 9102u, 0.04f);
        add_f32("output_hc_base.weight",  {4u}, 9103u, 0.10f, 0.0f);
        add_f32("output_hc_scale.weight", {1u}, 9104u, 0.05f, 0.2f);
        add_f32("output_norm.weight",     {uint64_t(H)}, 9105u, 0.05f, 1.0f);
        add_q8 ("output.weight",          {uint64_t(H), uint64_t(V)}, 9106u, 0.25f);

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = 9200u + static_cast<uint32_t>(il) * 100u;

            add_f32(p + "attn_norm.weight",      {uint64_t(H)}, s + 1, 0.05f, 1.0f);
            add_f32(p + "ffn_norm.weight",       {uint64_t(H)}, s + 2, 0.05f, 1.0f);
            add_f16(p + "hc_attn_fn.weight",     {uint64_t(hc_mult * H), 24u}, s + 3, 0.04f);
            add_f32(p + "hc_attn_base.weight",   {24u}, s + 4, 0.10f, 0.0f);
            add_f32(p + "hc_attn_scale.weight",  {3u},  s + 5, 0.05f, 0.2f);
            add_f16(p + "hc_ffn_fn.weight",      {uint64_t(hc_mult * H), 24u}, s + 6, 0.04f);
            add_f32(p + "hc_ffn_base.weight",    {24u}, s + 7, 0.10f, 0.0f);
            add_f32(p + "hc_ffn_scale.weight",   {3u},  s + 8, 0.05f, 0.2f);

            add_q8 (p + "attn_q.weight",         {uint64_t(H), uint64_t(n_head * head_dim)},    s + 10, 0.04f);
            add_q8 (p + "attn_k.weight",         {uint64_t(H), uint64_t(n_head_kv * head_dim)}, s + 11, 0.04f);
            add_q8 (p + "attn_v.weight",         {uint64_t(H), uint64_t(n_head_kv * head_dim)}, s + 12, 0.04f);
            add_q8 (p + "attn_output.weight",    {uint64_t(n_head * head_dim), uint64_t(H)},    s + 13, 0.04f);
            add_f32(p + "attn_q_norm.weight",    {uint64_t(head_dim)}, s + 14, 0.05f, 1.0f);
            add_f32(p + "attn_k_norm.weight",    {uint64_t(head_dim)}, s + 15, 0.05f, 1.0f);

            // MSA Indexer projections (non-degenerate so block selection matches identically)
            add_f16(p + "indexer.q_proj.weight", {uint64_t(H), uint64_t(idx_n_head * idx_head_dim)}, s + 16, 0.08f);
            add_f16(p + "indexer.k_proj.weight", {uint64_t(H), uint64_t(idx_head_dim)},              s + 17, 0.08f);
            add_f32(p + "indexer.q_norm.weight", {uint64_t(idx_head_dim)}, s + 18, 0.05f, 1.0f);
            add_f32(p + "indexer.k_norm.weight", {uint64_t(idx_head_dim)}, s + 19, 0.05f, 1.0f);

            if (il < n_dense) {
                add_q8 (p + "ffn_gate.weight", {uint64_t(H), uint64_t(n_ff_dense)}, s + 20, 0.04f);
                add_q8 (p + "ffn_up.weight",   {uint64_t(H), uint64_t(n_ff_dense)}, s + 21, 0.04f);
                add_q8 (p + "ffn_down.weight", {uint64_t(n_ff_dense), uint64_t(H)}, s + 22, 0.04f);
            } else {
                add_f32(p + "ffn_gate_inp.weight",  {uint64_t(H), uint64_t(n_expert)}, s + 20, 0.05f, 0.0f);
                std::vector<float> eb = {1.6f, 0.8f, -0.8f, -1.6f};
                ts.push_back({p + "exp_probs_b.bias", {uint64_t(n_expert)}, 0u, pack_f32(eb)});
                add_q8 (p + "ffn_gate_exps.weight", {uint64_t(H), uint64_t(n_ff_exp), uint64_t(n_expert)}, s + 22, 0.04f);
                add_q8 (p + "ffn_up_exps.weight",   {uint64_t(H), uint64_t(n_ff_exp), uint64_t(n_expert)}, s + 23, 0.04f);
                add_q8 (p + "ffn_down_exps.weight", {uint64_t(n_ff_exp), uint64_t(H), uint64_t(n_expert)}, s + 24, 0.04f);
                add_q8 (p + "ffn_gate_shexp.weight",{uint64_t(H), uint64_t(n_ff_shexp)}, s + 25, 0.04f);
                add_q8 (p + "ffn_up_shexp.weight",  {uint64_t(H), uint64_t(n_ff_shexp)}, s + 26, 0.04f);
                add_q8 (p + "ffn_down_shexp.weight",{uint64_t(n_ff_shexp), uint64_t(H)}, s + 27, 0.04f);
            }
        }

        MxGgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(0);
        w.kv_str ("general.architecture", "maxwell-moe");
        w.kv_str ("general.name", "unit-maxwell-moe");
        w.kv_u32 ("maxwell-moe.block_count", static_cast<uint32_t>(n_layers));
        w.kv_u32 ("maxwell-moe.nextn_predict_layers", 0);
        w.kv_u32 ("maxwell-moe.leading_dense_block_count", static_cast<uint32_t>(n_dense));
        w.kv_u32 ("maxwell-moe.embedding_length", static_cast<uint32_t>(H));
        w.kv_u32 ("maxwell-moe.feed_forward_length", static_cast<uint32_t>(n_ff_dense));
        w.kv_u32 ("maxwell-moe.vocab_size", static_cast<uint32_t>(V));
        w.kv_u32 ("maxwell-moe.attention.head_count", static_cast<uint32_t>(n_head));
        w.kv_u32 ("maxwell-moe.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w.kv_u32 ("maxwell-moe.attention.key_length", static_cast<uint32_t>(head_dim));
        w.kv_u32 ("maxwell-moe.expert_count", static_cast<uint32_t>(n_expert));
        w.kv_u32 ("maxwell-moe.expert_used_count", static_cast<uint32_t>(n_exp_used));
        w.kv_u32 ("maxwell-moe.expert_shared_count", 1);
        w.kv_u32 ("maxwell-moe.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        w.kv_u32 ("maxwell-moe.expert_shared_feed_forward_length", static_cast<uint32_t>(n_ff_shexp));
        w.kv_bool("maxwell-moe.expert_weights_norm", true);
        w.kv_f32 ("maxwell-moe.expert_weights_scale", 1.0f);
        w.kv_u32 ("maxwell-moe.hyper_connection.count", static_cast<uint32_t>(hc_mult));
        w.kv_u32 ("maxwell-moe.hyper_connection.sinkhorn_iterations", 10);
        w.kv_f32 ("maxwell-moe.hyper_connection.epsilon", 1e-6f);
        w.kv_f32 ("maxwell-moe.attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_f32 ("maxwell-moe.rope.freq_base", 100000.0f);
        w.kv_u32 ("maxwell-moe.attention.indexer.head_count", static_cast<uint32_t>(idx_n_head));
        w.kv_u32 ("maxwell-moe.attention.indexer.key_length", static_cast<uint32_t>(idx_head_dim));
        w.kv_u32 ("maxwell-moe.attention.indexer.top_k", static_cast<uint32_t>(idx_top_k));
        w.kv_u32 ("maxwell-moe.attention.indexer.block_size", static_cast<uint32_t>(idx_blk_size));
        w.kv_u32 ("maxwell-moe.attention.indexer.local_blocks", static_cast<uint32_t>(idx_local));
        w.kv_u32 ("maxwell-moe.attention.indexer.prefix_blocks", static_cast<uint32_t>(idx_prefix));
        w.kv_u32 ("maxwell-moe.attention.indexer.dense_prefix_tokens", static_cast<uint32_t>(idx_dense_p));
        w.patch_kv_count();

        uint64_t data_off = 0;
        for (const auto & t : ts) {
            w.w_str(t.name);
            w.w_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w.w_u64(d);
            w.w_u32(t.ggml_type);
            w.w_u64(data_off);
            data_off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        w.align32();
        for (const auto & t : ts) {
            w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
            w.align32();
        }
        FILE * fp = std::fopen(p_mx.c_str(), "wb");
        ROOKERY_CHECK(fp != nullptr);
        ROOKERY_CHECK(std::fwrite(w.buf.data(), 1, w.buf.size(), fp) == w.buf.size());
        std::fclose(fp);
    }

    // 16-token prompt (> idx_dense_prefix=8 -> triggers REAL MSA sparse block selection!) + 1 decode step at pos 16
    const std::vector<int32_t> prompt = {1, 5, 12, 3, 27, 41, 8, 19, 2, 14, 33, 7, 50, 11, 22, 9};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

    auto argmax_v = [](const std::vector<float> & v) -> int32_t {
        int32_t best = 0;
        for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
        return best;
    };
    auto diff_stats = [](const std::vector<float> & a, const std::vector<float> & b) {
        ROOKERY_CHECK(a.size() == b.size());
        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            ROOKERY_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            max_abs = std::max(max_abs, std::fabs(d));
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::pair<double, double>{max_abs, std::sqrt(num / std::max(den, 1e-12))};
    };

    struct MxHook final : public LayerHook {
        int calls = 0;
        int last_hc = 0;
        bool hooks_layer(int il) const override { return il == 1; }
        void on_post_layer(int /*il*/, int /*dev*/, float * /*buf*/, int /*T*/, int /*H*/, int hc, cudaStream_t /*st*/) override {
            ++calls;
            last_hc = hc;
        }
    };

    auto verify = [&](KvCacheType kv_type, double tol_pp, double tol_d1, bool check_hook) {
        ModelLoadOpts cpu_o;
        cpu_o.arch       = "maxwell-moe";
        cpu_o.model_path = p_mx;
        cpu_o.max_ctx    = 64; // > idx_dense_prefix=8 -> MSA enabled!
        cpu_o.kv_type    = kv_type;
        cpu_o.use_mtp    = false;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;

        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu);
        ROOKERY_CHECK(cm->caps().n_embd == H);
        ROOKERY_CHECK(cm->caps().hc_mult == 4);

        std::vector<float> c_pp, c_d1;
        cm->forward(prompt, pos, c_pp, true);
        const int32_t ct0 = argmax_v(c_pp);
        cm->forward_decode_logits(ct0, 16, c_d1);
        const int32_t ct1 = argmax_v(c_d1);
        for (float v : c_pp) ROOKERY_CHECK(std::isfinite(v));
        for (float v : c_d1) ROOKERY_CHECK(std::isfinite(v));

        if (check_hook) {
            MxHook hk;
            cm->set_layer_hook(&hk);
            std::vector<float> tmp;
            cm->forward(prompt, pos, tmp, true);
            (void) cm->forward_decode_greedy(ct0, 16);
            ROOKERY_CHECK(hk.calls == 2 && hk.last_hc == 4);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        auto topo = discover_topology();
        if (!topo.gpus.empty()) {
            ModelLoadOpts gpu_o = cpu_o;
            gpu_o.force_cpu = false;
            gpu_o.gpu_ids   = {0};
            auto gm = create_model(gpu_o);
            ROOKERY_CHECK(!gm->caps().is_cpu);

            std::vector<float> g_pp, g_d1;
            gm->forward(prompt, pos, g_pp, true);
            const int32_t gt0 = argmax_v(g_pp);
            gm->forward_decode_logits(gt0, 16, g_d1);
            const int32_t gt1 = argmax_v(g_d1);

            auto [m_pp, r_pp] = diff_stats(c_pp, g_pp);
            auto [m_d1, r_d1] = diff_stats(c_d1, g_d1);
            std::printf("  [MaxwellMoE+MSA kv=%s CPU vs CUDA] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                        kv_cache_type_name(kv_type), m_pp, m_d1, r_pp, r_d1, ct0, gt0, ct1, gt1);
            ROOKERY_CHECK(r_pp < tol_pp);
            ROOKERY_CHECK(r_d1 < tol_d1);
            ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

            if (check_hook) {
                MxHook ghk;
                gm->set_layer_hook(&ghk);
                std::vector<float> tmp;
                gm->forward(prompt, pos, tmp, true);
                ROOKERY_CHECK(ghk.calls == 1 && ghk.last_hc == 4);
                (void) gm->forward_decode_greedy(gt0, 16);
                ROOKERY_CHECK(ghk.calls >= 2 && ghk.last_hc == 4);
                gm->set_layer_hook(nullptr);
            }
        }
#endif
    };

    verify(KvCacheType::F16,  0.025, 0.025, true);
    verify(KvCacheType::Q8_0, 0.030, 0.030, false);
    verify(KvCacheType::Q4_0, 0.080, 0.080, false);

    std::remove(p_mx.c_str());
    std::printf("[PASS] Unified Maxwell-MoE (mHC-4 Sinkhorn + MSA Block-Sparse GQA-8 + Dense/MoE+Shared CPU%s parity + LayerHook) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

static void test_unified_qwen4exp_cpu_cuda_parity() {
    using namespace rookery;

    const std::string p_q4 = "/tmp/rookery_test_qwen4exp_parity.gguf";

    const int n_layers    = 2; // blk.0 = GDN, blk.1 = PLE + QSA Full Attn
    const int H           = 128;
    const int hc_mult     = 4;
    const int hc_lr       = 32;
    const int n_head      = 4;
    const int n_head_kv   = 2;
    const int head_dim    = 256;
    const int rope_dim    = 64;
    const int ssm_d_conv  = 4;
    const int ssm_d_state = 128;
    const int ssm_n_group = 2;
    const int ssm_dt_rank = 4;
    const int ssm_d_inner = ssm_dt_rank * ssm_d_state; // 512
    const int conv_dim    = 2 * ssm_n_group * ssm_d_state + ssm_d_inner; // 1024
    const int idx_n_head  = 2;
    const int idx_hdim    = 128;
    const int idx_kpool   = 4;
    const int idx_top_k   = 8; // n_top = 2 -> at T=16 (n_vis=4 > 2), activates REAL QSA sparse top-k!
    const int n_expert    = 4;
    const int n_exp_used  = 2;
    const int n_ff_exp    = 64;
    const int n_ff_shexp  = 64;
    const int V           = 64;

    // PLE n-gram Engram config (4 heads x 32 dims = 128)
    const int ple_ngram   = 3;
    const int ple_h_per_g = 2;
    const int ple_n_heads = (ple_ngram - 1) * ple_h_per_g; // 4
    const int ple_hdim    = 32;
    const int ple_kern    = 4;
    const int ple_rows_per_head = 17;
    const int ple_total_rows    = ple_n_heads * ple_rows_per_head;

    auto make_vals = [](size_t n, uint32_t seed, float scale, float bias = 0.0f) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = u * scale + bias;
        }
        return v;
    };
    auto pack_f32 = [](const std::vector<float> & v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto pack_f16 = [](const std::vector<float> & v) {
        std::vector<uint8_t> b(v.size() * 2);
        auto * dst = reinterpret_cast<uint16_t *>(b.data());
        for (size_t i = 0; i < v.size(); ++i) dst[i] = cpu::f32_to_f16(v[i]);
        return b;
    };
    auto pack_q8_0 = [](const std::vector<float> & v) {
        ROOKERY_CHECK((v.size() % 32) == 0);
        const size_t nb = v.size() / 32;
        std::vector<uint8_t> b(nb * 34);
        for (size_t bi = 0; bi < nb; ++bi) {
            const float * src = v.data() + bi * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint16_t dh = cpu::f32_to_f16(d);
            uint8_t * dst = b.data() + bi * 34;
            std::memcpy(dst, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = std::clamp(static_cast<int>(std::lround(src[i] * id)), -127, 127);
                dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
        return b;
    };

    struct Q4GgufWriter {
        std::vector<uint8_t> buf;
        uint64_t kv_count = 0;
        void w_u32(uint32_t v) { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_u64(uint64_t v) { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 8); }
        void w_f32(float v)    { const uint8_t * p = reinterpret_cast<const uint8_t *>(&v); buf.insert(buf.end(), p, p + 4); }
        void w_str(const std::string & s) { w_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
        void kv_str(const std::string & k, const std::string & v) { ++kv_count; w_str(k); w_u32(8); w_str(v); }
        void kv_u32(const std::string & k, uint32_t v)            { ++kv_count; w_str(k); w_u32(4); w_u32(v); }
        void kv_f32(const std::string & k, float v)               { ++kv_count; w_str(k); w_u32(6); w_f32(v); }
        void kv_u64_arr(const std::string & k, const std::vector<uint64_t> & v) {
            ++kv_count; w_str(k); w_u32(9); w_u32(10); w_u64(v.size());
            for (uint64_t x : v) w_u64(x);
        }
        void patch_kv_count() { std::memcpy(buf.data() + 16, &kv_count, 8); }
        void align32() { while (buf.size() % 32 != 0) buf.push_back(0); }
    };
    struct TSpec { std::string name; std::vector<uint64_t> dims; uint32_t ggml_type; std::vector<uint8_t> bytes; };

    {
        std::vector<TSpec> ts;
        auto add_f32 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc, float bias = 0.0f) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 0u, pack_f32(make_vals(n, seed, sc, bias))});
        };
        auto add_f16 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 1u, pack_f16(make_vals(n, seed, sc, 0.0f))});
        };
        auto add_q8 = [&](const std::string & nm, std::vector<uint64_t> dims, uint32_t seed, float sc) {
            size_t n = 1; for (auto d : dims) n *= d;
            ts.push_back({nm, dims, 8u, pack_q8_0(make_vals(n, seed, sc, 0.0f))});
        };

        add_f16("token_embd.weight",            {uint64_t(H), uint64_t(V)}, 9601u, 0.25f);
        add_q8 ("per_layer_token_embd.weight",  {uint64_t(ple_hdim), uint64_t(ple_total_rows)}, 9602u, 0.20f);
        ts.push_back({"per_layer_token_embd.scale", {1u}, 0u, pack_f32({1.25f})});
        add_f32("output_hc_norm.weight",        {uint64_t(H), uint64_t(hc_mult)}, 9603u, 0.05f, 1.0f);
        add_f16("output_hc_down.weight",        {uint64_t(hc_mult * H), uint64_t(hc_lr)}, 9604u, 0.05f);
        add_f16("output_hc_up.weight",          {uint64_t(hc_lr), uint64_t(hc_mult * H)}, 9605u, 0.05f);
        add_q8 ("output.weight",                {uint64_t(H), uint64_t(V)}, 9606u, 0.25f);

        for (int il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t s = 9700u + static_cast<uint32_t>(il) * 100u;

            // Low-rank mHC
            add_f32(p + "hc_attn_norm.weight",   {uint64_t(H), uint64_t(hc_mult)},           s + 1, 0.05f, 1.0f);
            add_f16(p + "hc_attn_down.weight",   {uint64_t(hc_mult * H), uint64_t(hc_lr)},   s + 2, 0.05f);
            add_f16(p + "hc_attn_up.weight",     {uint64_t(hc_lr), uint64_t(hc_mult * H)},   s + 3, 0.05f);
            add_f16(p + "hc_attn_inject.weight", {uint64_t(hc_mult * H), uint64_t(hc_mult)}, s + 4, 0.05f);
            add_f32(p + "hc_ffn_norm.weight",    {uint64_t(H), uint64_t(hc_mult)},           s + 5, 0.05f, 1.0f);
            add_f16(p + "hc_ffn_down.weight",    {uint64_t(hc_mult * H), uint64_t(hc_lr)},   s + 6, 0.05f);
            add_f16(p + "hc_ffn_up.weight",      {uint64_t(hc_lr), uint64_t(hc_mult * H)},   s + 7, 0.05f);
            add_f16(p + "hc_ffn_inject.weight",  {uint64_t(hc_mult * H), uint64_t(hc_mult)}, s + 8, 0.05f);

            if (il == 0) {
                // GDN layer
                add_q8 (p + "attn_qkv.weight",   {uint64_t(H), uint64_t(conv_dim)},    s + 10, 0.04f);
                add_q8 (p + "attn_gate.weight",  {uint64_t(H), uint64_t(ssm_d_inner)}, s + 11, 0.04f);
                add_f32(p + "ssm_conv1d.weight", {uint64_t(ssm_d_conv), uint64_t(conv_dim)}, s + 12, 0.15f, 0.05f);
                add_f32(p + "ssm_dt.bias",       {uint64_t(ssm_dt_rank)}, s + 13, 0.15f, -0.2f);
                add_f32(p + "ssm_a",             {uint64_t(ssm_dt_rank)}, s + 14, 0.10f, -0.6f);
                add_f16(p + "ssm_alpha.weight",  {uint64_t(H), uint64_t(ssm_dt_rank)}, s + 15, 0.05f);
                add_f16(p + "ssm_beta.weight",   {uint64_t(H), uint64_t(ssm_dt_rank)}, s + 16, 0.05f);
                add_f32(p + "ssm_norm.weight",   {uint64_t(ssm_d_state)}, s + 17, 0.05f, 1.0f);
                add_q8 (p + "ssm_out.weight",    {uint64_t(ssm_d_inner), uint64_t(H)}, s + 18, 0.04f);
            } else {
                // PLE Engram on blk.1
                add_f16(p + "ple_key.weight",        {uint64_t(ple_n_heads * ple_hdim), uint64_t(hc_mult * H)}, s + 20, 0.05f);
                add_f16(p + "ple_value.weight",      {uint64_t(ple_n_heads * ple_hdim), uint64_t(H)},           s + 21, 0.05f);
                add_f32(p + "ple_norm_key.weight",   {uint64_t(H), uint64_t(hc_mult)}, s + 22, 0.05f, 1.0f);
                add_f32(p + "ple_norm_query.weight", {uint64_t(H), uint64_t(hc_mult)}, s + 23, 0.05f, 1.0f);
                add_f32(p + "ple_norm_conv.weight",  {uint64_t(H), uint64_t(hc_mult)}, s + 24, 0.05f, 1.0f);
                add_f32(p + "ple_conv1d.weight",     {uint64_t(ple_kern), uint64_t(hc_mult * H)}, s + 25, 0.10f, 0.05f);

                // Full QSA Attention
                add_q8 (p + "attn_q.weight",         {uint64_t(H), uint64_t(n_head * head_dim * 2)}, s + 30, 0.04f);
                add_q8 (p + "attn_k.weight",         {uint64_t(H), uint64_t(n_head_kv * head_dim)},  s + 31, 0.04f);
                add_q8 (p + "attn_v.weight",         {uint64_t(H), uint64_t(n_head_kv * head_dim)},  s + 32, 0.04f);
                add_q8 (p + "attn_output.weight",    {uint64_t(n_head * head_dim), uint64_t(H)},     s + 33, 0.04f);
                add_f32(p + "attn_q_norm.weight",    {uint64_t(head_dim)}, s + 34, 0.05f, 1.0f);
                add_f32(p + "attn_k_norm.weight",    {uint64_t(head_dim)}, s + 35, 0.05f, 1.0f);
                add_f16(p + "indexer.q_proj.weight", {uint64_t(H), uint64_t(idx_n_head * idx_hdim)}, s + 36, 0.08f);
                add_f16(p + "indexer.k_proj.weight", {uint64_t(H), uint64_t(idx_hdim)},              s + 37, 0.08f);
                add_f32(p + "indexer.q_norm.weight", {uint64_t(idx_hdim)}, s + 38, 0.05f, 1.0f);
                add_f32(p + "indexer.k_norm.weight", {uint64_t(idx_hdim)}, s + 39, 0.05f, 1.0f);
            }

            // Softmax MoE with non-degenerate margins + Gated Shared Expert
            std::vector<float> rw = make_vals(static_cast<size_t>(H) * n_expert, s + 50, 0.05f, 0.0f);
            for (int d = 0; d < H; ++d) {
                rw[0 * H + d] += 0.20f;
                rw[1 * H + d] += 0.10f;
                rw[2 * H + d] -= 0.15f;
                rw[3 * H + d] -= 0.25f;
            }
            ts.push_back({p + "ffn_gate_inp.weight", {uint64_t(H), uint64_t(n_expert)}, 0u, pack_f32(rw)});
            add_q8 (p + "ffn_gate_exps.weight",      {uint64_t(H), uint64_t(n_ff_exp), uint64_t(n_expert)}, s + 51, 0.04f);
            add_q8 (p + "ffn_up_exps.weight",        {uint64_t(H), uint64_t(n_ff_exp), uint64_t(n_expert)}, s + 52, 0.04f);
            add_q8 (p + "ffn_down_exps.weight",      {uint64_t(n_ff_exp), uint64_t(H), uint64_t(n_expert)}, s + 53, 0.04f);
            add_f32(p + "ffn_gate_inp_shexp.weight", {uint64_t(H), 1u}, s + 54, 0.10f, 0.0f);
            add_q8 (p + "ffn_gate_shexp.weight",     {uint64_t(H), uint64_t(n_ff_shexp)}, s + 55, 0.04f);
            add_q8 (p + "ffn_up_shexp.weight",       {uint64_t(H), uint64_t(n_ff_shexp)}, s + 56, 0.04f);
            add_q8 (p + "ffn_down_shexp.weight",     {uint64_t(n_ff_shexp), uint64_t(H)}, s + 57, 0.04f);
        }

        Q4GgufWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.w_u32(3);
        w.w_u64(ts.size());
        w.w_u64(0);
        w.kv_str    ("general.architecture", "qwen4exp");
        w.kv_str    ("general.name", "unit-qwen4exp");
        w.kv_u32    ("qwen4exp.block_count", static_cast<uint32_t>(n_layers));
        w.kv_u32    ("qwen4exp.embedding_length", static_cast<uint32_t>(H));
        w.kv_u32    ("qwen4exp.attention.head_count", static_cast<uint32_t>(n_head));
        w.kv_u32    ("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w.kv_u32    ("qwen4exp.attention.key_length", static_cast<uint32_t>(head_dim));
        w.kv_u32    ("qwen4exp.rope.dimension_count", static_cast<uint32_t>(rope_dim));
        w.kv_f32    ("qwen4exp.rope.freq_base", 1000000.0f);
        w.kv_f32    ("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_u32    ("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(ssm_d_conv));
        w.kv_u32    ("qwen4exp.ssm.state_size", static_cast<uint32_t>(ssm_d_state));
        w.kv_u32    ("qwen4exp.ssm.group_count", static_cast<uint32_t>(ssm_n_group));
        w.kv_u32    ("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(ssm_dt_rank));
        w.kv_u32    ("qwen4exp.ssm.inner_size", static_cast<uint32_t>(ssm_d_inner));
        w.kv_u32    ("qwen4exp.full_attention_interval", 2);
        w.kv_u32    ("qwen4exp.expert_count", static_cast<uint32_t>(n_expert));
        w.kv_u32    ("qwen4exp.expert_used_count", static_cast<uint32_t>(n_exp_used));
        w.kv_u32    ("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        w.kv_u32    ("qwen4exp.expert_shared_feed_forward_length", static_cast<uint32_t>(n_ff_shexp));
        w.kv_f32    ("qwen4exp.expert_weights_scale", 1.0f);
        w.kv_u32    ("qwen4exp.hyper_connection.count", static_cast<uint32_t>(hc_mult));
        w.kv_u32    ("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(hc_lr));
        w.kv_u32    ("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(idx_n_head));
        w.kv_u32    ("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(idx_hdim));
        w.kv_u32    ("qwen4exp.attention.indexer.top_k", static_cast<uint32_t>(idx_top_k));
        w.kv_u64_arr("qwen4exp.attention.compress_ratios", {0, static_cast<uint64_t>(idx_kpool)});
        w.kv_u32    ("qwen4exp.ple.ngram_size", static_cast<uint32_t>(ple_ngram));
        w.kv_u32    ("qwen4exp.ple.heads_per_ngram", static_cast<uint32_t>(ple_h_per_g));
        w.kv_u32    ("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_hdim));
        w.kv_u32    ("qwen4exp.ple.conv_kernel", static_cast<uint32_t>(ple_kern));
        w.kv_u32    ("qwen4exp.ple.eos_token_id", 0);
        w.kv_u64_arr("qwen4exp.ple.layer_multipliers", {2654435761ULL, 2246822519ULL, 3266489917ULL});
        w.kv_u64_arr("qwen4exp.ple.head_offsets", {0ULL, 17ULL, 34ULL, 51ULL});
        w.kv_u64_arr("qwen4exp.ple.head_vocab_sizes", {17ULL, 17ULL, 17ULL, 17ULL});
        w.kv_u64_arr("qwen4exp.ple.layers", {1ULL});
        w.patch_kv_count();

        uint64_t data_off = 0;
        for (const auto & t : ts) {
            w.w_str(t.name);
            w.w_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w.w_u64(d);
            w.w_u32(t.ggml_type);
            w.w_u64(data_off);
            data_off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        w.align32();
        for (const auto & t : ts) {
            w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
            w.align32();
        }
        FILE * fp = std::fopen(p_q4.c_str(), "wb");
        ROOKERY_CHECK(fp != nullptr);
        ROOKERY_CHECK(std::fwrite(w.buf.data(), 1, w.buf.size(), fp) == w.buf.size());
        std::fclose(fp);
    }

    // 16 tokens -> 4 pools of 4 > n_top=2 -> exercises BOTH dense prefix and sparse QSA top-k + tail!
    const std::vector<int32_t> prompt = {1, 5, 12, 3, 27, 41, 8, 19, 2, 14, 33, 7, 50, 11, 22, 9};
    const std::vector<int32_t> pos    = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

    auto argmax_v = [](const std::vector<float> & v) -> int32_t {
        int32_t best = 0;
        for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
        return best;
    };
    auto diff_stats = [](const std::vector<float> & a, const std::vector<float> & b) {
        ROOKERY_CHECK(a.size() == b.size());
        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            ROOKERY_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            max_abs = std::max(max_abs, std::fabs(d));
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::pair<double, double>{max_abs, std::sqrt(num / std::max(den, 1e-12))};
    };

    struct Q4Hook final : public LayerHook {
        int calls = 0;
        int last_hc = 0;
        bool hooks_layer(int il) const override { return il == 1; }
        void on_post_layer(int /*il*/, int /*dev*/, float * /*buf*/, int /*T*/, int /*H*/, int hc, cudaStream_t /*st*/) override {
            ++calls;
            last_hc = hc;
        }
    };

    auto verify = [&](KvCacheType kv_type, double tol_pp, double tol_d1, bool check_cp_hook, bool run_cuda) {
        ModelLoadOpts cpu_o;
        cpu_o.arch       = "qwen4exp";
        cpu_o.model_path = p_q4;
        cpu_o.max_ctx    = 64;
        cpu_o.kv_type    = kv_type;
        cpu_o.force_cpu  = true;
        cpu_o.n_threads  = 2;

        auto cm = create_model(cpu_o);
        ROOKERY_CHECK(cm->caps().is_cpu);
        ROOKERY_CHECK(cm->caps().has_state_checkpoints);
        ROOKERY_CHECK(cm->caps().n_embd == H);
        ROOKERY_CHECK(cm->caps().hc_mult == 4);

        std::vector<float> c_pp, c_d1;
        cm->forward(prompt, pos, c_pp, true);
        const int32_t ct0 = argmax_v(c_pp);
        cm->forward_decode_logits(ct0, 16, c_d1);
        const int32_t ct1 = argmax_v(c_d1);
        for (float v : c_pp) ROOKERY_CHECK(std::isfinite(v));
        for (float v : c_d1) ROOKERY_CHECK(std::isfinite(v));

        if (check_cp_hook) {
            cm->reset_state();
            std::vector<float> p8_out, a_d, b_d, div_out;
            cm->forward(std::vector<int32_t>(prompt.begin(), prompt.begin() + 8),
                        std::vector<int32_t>(pos.begin(), pos.begin() + 8), p8_out, true);
            StateCheckpoint cp;
            cm->save_checkpoint(cp, 8);
            cm->forward(std::vector<int32_t>(prompt.begin() + 8, prompt.end()),
                        std::vector<int32_t>(pos.begin() + 8, pos.end()), a_d, true);
            cm->restore_checkpoint(cp);
            cm->forward({4, 15, 29}, {8, 9, 10}, div_out, true);
            cm->restore_checkpoint(cp);
            cm->forward(std::vector<int32_t>(prompt.begin() + 8, prompt.end()),
                        std::vector<int32_t>(pos.begin() + 8, pos.end()), b_d, true);
            auto [m_ex, r_ex] = diff_stats(a_d, b_d);
            auto [m_16, r_16] = diff_stats(a_d, c_pp);
            std::printf("  [Qwen4Exp-CPU GDN+PLE cp] exact_88=%.6f vs_T16=%.6f\n", m_ex, r_16);
            ROOKERY_CHECK(m_ex < 1e-5);
            ROOKERY_CHECK(r_16 < 0.02);

            Q4Hook hk;
            cm->set_layer_hook(&hk);
            cm->reset_state();
            std::vector<float> tmp;
            cm->forward(prompt, pos, tmp, true);
            (void) cm->forward_decode_greedy(ct0, 16);
            ROOKERY_CHECK(hk.calls == 2 && hk.last_hc == 4);
            cm->set_layer_hook(nullptr);
        }

#ifdef ROOKERY_ENABLE_CUDA
        if (run_cuda) {
            auto topo = discover_topology();
            if (!topo.gpus.empty()) {
                ModelLoadOpts gpu_o = cpu_o;
                gpu_o.force_cpu = false;
                gpu_o.gpu_ids   = {0};
                auto gm = create_model(gpu_o);
                ROOKERY_CHECK(!gm->caps().is_cpu);

                std::vector<float> g_pp, g_d1;
                gm->forward(prompt, pos, g_pp, true);
                const int32_t gt0 = argmax_v(g_pp);
                gm->forward_decode_logits(gt0, 16, g_d1);
                const int32_t gt1 = argmax_v(g_d1);

                auto [m_pp, r_pp] = diff_stats(c_pp, g_pp);
                auto [m_d1, r_d1] = diff_stats(c_d1, g_d1);
                std::printf("  [Qwen4Exp+QSA+PLE kv=%s CPU vs CUDA] max_abs=(%.5f, %.5f) rel_l2=(%.5f, %.5f) tok=(%d/%d, %d/%d)\n",
                            kv_cache_type_name(kv_type), m_pp, m_d1, r_pp, r_d1, ct0, gt0, ct1, gt1);
                ROOKERY_CHECK(r_pp < tol_pp);
                ROOKERY_CHECK(r_d1 < tol_d1);
                ROOKERY_CHECK(ct0 == gt0 && ct1 == gt1);

                if (check_cp_hook) {
                    Q4Hook ghk;
                    gm->set_layer_hook(&ghk);
                    gm->reset_state();
                    std::vector<float> tmp;
                    gm->forward(prompt, pos, tmp, true);
                    (void) gm->forward_decode_greedy(gt0, 16);
                    ROOKERY_CHECK(ghk.calls == 2 && ghk.last_hc == 4);
                    gm->set_layer_hook(nullptr);
                }
            }
        }
#else
        (void) run_cuda;
        (void) tol_pp;
        (void) tol_d1;
#endif
    };

    verify(KvCacheType::F16,  0.025, 0.025, true,  true);
    verify(KvCacheType::Q8_0, 0.030, 0.030, false, true);
    verify(KvCacheType::Q4_0, 0.080, 0.080, false, false); // CUDA Qwen4Exp supports F16/Q8_0; CPU also supports Q4_0!

    std::remove(p_q4.c_str());
    std::printf("[PASS] Unified Qwen4Exp (Low-Rank mHC-4 + Host-RAM Multi-Dtype PLE + GDN + QSA Sparse GQA d256 + Softmax MoE CPU%s parity + GDN/PLE checkpoints + LayerHook) unit tests\n",
#ifdef ROOKERY_ENABLE_CUDA
                " + CUDA"
#else
                ""
#endif
    );
}

int main(int argc, char ** argv) {
    test_chat_parser();
    test_raon1_chat_template();
    test_gpt4o_inkling2_pretokenizer();
    test_sampler_penalties();
    test_engram_rkad_v3_contract();
    test_cpu_engram_sidecar();
    test_engram_nvme_async();
    test_kv_cache_types();
    test_cpu_quant_kernels();
    test_rknpu_engine();
    test_prefix_cache_memory_invalidation_and_registry();
    test_unified_standard_gqa_qwen2();
    test_unified_raon1_cpu_cuda_parity();
    test_unified_qwen35_cpu_cuda_parity();
    test_unified_bailingmoe3_cpu_cuda_parity();
    test_unified_gemma4_cpu_cuda_parity();
    test_unified_sensenova_loop_cpu_cuda_parity();
    test_unified_glm5_next_cpu_cuda_parity();
    test_unified_inkling2_loop_cpu_cuda_parity();
    test_unified_maxwell_moe_cpu_cuda_parity();
    test_unified_qwen4exp_cpu_cuda_parity();

    // Optional vocab-map export mode:
    //   rookery_unit_test --vocab-map <host.gguf> <donor_table.gguf> <out_map.i32>
    // Uses Rookery's exact BpeTokenizer to map every host token ID to its final causal donor token ID.
    if (argc == 5 && std::string(argv[1]) == "--vocab-map") {
        auto host_gguf  = rookery::GgufFile::open(argv[2]);
        auto donor_gguf = rookery::GgufFile::open(argv[3]);
        rookery::BpeTokenizer host_tok, donor_tok;
        host_tok.load(host_gguf);
        donor_tok.load(donor_gguf);
        const int V = host_tok.vocab_size();
        const int V_donor = donor_tok.vocab_size();
        std::vector<int32_t> mapping(static_cast<size_t>(V), 0);
        int n_special = 0, n_exact1 = 0, n_multi = 0, n_empty = 0;
        for (int t = 0; t < V; ++t) {
            if (host_tok.is_special_token(t)) {
                mapping[t] = 0;
                ++n_special;
                continue;
            }
            const std::string & s = host_tok.decode_token(t);
            if (s.empty()) {
                mapping[t] = 0;
                ++n_empty;
                continue;
            }
            auto ids = donor_tok.encode(s, false, false);
            if (ids.empty()) {
                mapping[t] = 0;
                ++n_empty;
            } else {
                int32_t last_id = ids.back();
                if (last_id < 0 || last_id >= V_donor) last_id = 0;
                mapping[t] = last_id;
                if (ids.size() == 1) ++n_exact1;
                else ++n_multi;
            }
        }
        FILE * fp = std::fopen(argv[4], "wb");
        if (!fp) throw std::runtime_error(std::string("Cannot open output map: ") + argv[4]);
        std::fwrite(mapping.data(), sizeof(int32_t), mapping.size(), fp);
        std::fclose(fp);
        std::printf("[vocab-map] V_host=%d -> V_donor=%d | exact1=%d (%.1f%%) multi=%d (%.1f%%) special=%d empty=%d -> %s\n",
                    V, V_donor, n_exact1, 100.0 * n_exact1 / std::max(1, V),
                    n_multi, 100.0 * n_multi / std::max(1, V), n_special, n_empty, argv[4]);
        return 0;
    }

    // Optional tokenizer check mode: rookery_unit_test <model.gguf> <text1> [text2 ...]
    if (argc >= 3) {
        auto gguf = rookery::GgufFile::open(argv[1]);
        rookery::BpeTokenizer tok;
        tok.load(gguf);
        assert(tok.is_special_token(tok.bos_id()) || tok.token_type(tok.bos_id()) != 1);
        for (int i = 2; i < argc; ++i) {
            auto ids = tok.encode(argv[i], true, true);
            std::printf("TOK[%d]:", i - 2);
            for (int32_t id : ids) std::printf(" %d%s", id, tok.is_special_token(id) ? "*" : "");
            std::printf("\n");
        }
    }
    return 0;
}
