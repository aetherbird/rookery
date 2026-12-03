#include "engram/engram_sidecar.h"
#include "gguf/sharded.h"
#include "tokenizer/bpe.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

bool read_exact(FILE * fp, void * dst, size_t n) {
    return std::fread(dst, 1, n, fp) == n;
}

bool write_exact(FILE * fp, const void * src, size_t n) {
    return std::fwrite(src, 1, n, fp) == n;
}

struct EngramCliSpec {
    std::string table_path;
    std::string rkad_path;
    float       scale = 0.0f;
};

EngramCliSpec parse_spec(const std::string & s) {
    EngramCliSpec out;
    const size_t p1 = s.find(':');
    if (p1 == std::string::npos) {
        out.table_path = s;
        return out;
    }
    out.table_path = s.substr(0, p1);
    const std::string rest = s.substr(p1 + 1);
    const size_t p2 = rest.find(':');
    if (p2 == std::string::npos) {
        out.rkad_path = rest;
        return out;
    }
    out.rkad_path = rest.substr(0, p2);
    const std::string sc = rest.substr(p2 + 1);
    if (!sc.empty()) out.scale = std::stof(sc);
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    // Route all diagnostic prints to stderr so stdout stays strictly binary protocol.
    const int bin_fd = ::dup(STDOUT_FILENO);
    if (bin_fd < 0) {
        std::fprintf(stderr, "rookery-engram-daemon: dup(stdout) failed\n");
        return 1;
    }
    ::dup2(STDERR_FILENO, STDOUT_FILENO);
    FILE * bin_out = ::fdopen(bin_fd, "wb");
    if (!bin_out) {
        std::fprintf(stderr, "rookery-engram-daemon: fdopen failed\n");
        return 1;
    }

    std::string model_path;
    std::vector<EngramCliSpec> specs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((a == "--engram" || a == "--engram1" || a == "--engram2") && i + 1 < argc) {
            specs.push_back(parse_spec(argv[++i]));
        }
    }
    if (specs.empty()) {
        const char * env = std::getenv("ROOKERY_ENGRAM_SPEC");
        if (!env || !*env) env = std::getenv("LLAMA_ENGRAM_SPEC");
        if (env && *env) {
            std::stringstream ss(env);
            std::string item;
            while (std::getline(ss, item, ';')) {
                if (!item.empty()) specs.push_back(parse_spec(item));
            }
        }
    }
    if (model_path.empty() || specs.empty()) {
        std::fprintf(stderr,
                     "Usage: %s -m <host.gguf> --engram <table.gguf[:adapter.rkad[:scale]]> [--engram ...]\n",
                     argv[0]);
        return 1;
    }

    auto sg = rookery::ShardedGguf::open(model_path);
    const std::string arch = sg.get_str("general.architecture", "gemma4");
    const int n_layers = static_cast<int>(sg.get_u64(arch + ".block_count", 30));
    const int d_host   = static_cast<int>(sg.get_u64(arch + ".embedding_length", 2816));
    const std::vector<int> cpu_devs(static_cast<size_t>(std::max(1, n_layers)), -1);

    rookery::BpeTokenizer host_tok;
    host_tok.load(sg.meta());

    std::vector<std::unique_ptr<rookery::EngramSidecar>> sidecars;
    struct HookHandle {
        rookery::EngramSidecar * sc;
        int                      local_idx;
        rookery::EngramSidecar::EngramHookInfo info;
    };
    std::vector<HookHandle> all_hooks;

    for (const auto & sp : specs) {
        auto sc = std::make_unique<rookery::EngramSidecar>();
        const std::vector<int> ov_layers = sp.rkad_path.empty() ? std::vector<int>{0} : std::vector<int>{};
        sc->init(sp.table_path, &host_tok, cpu_devs, d_host, 1, 512, sp.rkad_path, sp.scale, ov_layers, arch);
        const auto infos = sc->hook_infos();
        for (int hi = 0; hi < static_cast<int>(infos.size()); ++hi) {
            all_hooks.push_back(HookHandle{sc.get(), hi, infos[static_cast<size_t>(hi)]});
        }
        sidecars.push_back(std::move(sc));
    }

    const uint32_t n_hooks = static_cast<uint32_t>(all_hooks.size());
    if (!write_exact(bin_out, &n_hooks, sizeof(n_hooks))) return 1;
    for (const auto & hh : all_hooks) {
        const int32_t  tl    = hh.info.target_host_layer;
        const int32_t  sl    = hh.info.src_engram_layer;
        const uint32_t d_eng = static_cast<uint32_t>(hh.info.d_eng);
        const float    sc    = hh.info.scale;
        if (!write_exact(bin_out, &tl,    sizeof(tl)))    return 1;
        if (!write_exact(bin_out, &sl,    sizeof(sl)))    return 1;
        if (!write_exact(bin_out, &d_eng, sizeof(d_eng))) return 1;
        if (!write_exact(bin_out, &sc,    sizeof(sc)))    return 1;
    }
    std::fflush(bin_out);

    std::vector<int32_t> tokens;
    std::vector<float>   out_e;
    std::vector<float>   out_scale;
    while (true) {
        int32_t nt = 0;
        if (!read_exact(stdin, &nt, sizeof(nt))) break;
        if (nt <= 0) break;
        tokens.resize(static_cast<size_t>(nt));
        if (!read_exact(stdin, tokens.data(), static_cast<size_t>(nt) * sizeof(int32_t))) break;
        for (const auto & hh : all_hooks) {
            hh.sc->extract_seq_cpu(tokens, hh.local_idx, out_e, out_scale);
            if (!write_exact(bin_out, out_e.data(), out_e.size() * sizeof(float))) return 1;
            if (!write_exact(bin_out, out_scale.data(), out_scale.size() * sizeof(float))) return 1;
        }
        std::fflush(bin_out);
    }

    std::fclose(bin_out);
    return 0;
}
