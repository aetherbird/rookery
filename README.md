# rookery

A pure C++20 + CUDA LLM inference and serving engine built for modern MoE and hybrid linear/sparse-attention architectures on heterogeneous multi-GPU setups (Maxwell `sm_50`/`sm_52`, Pascal `sm_60`/`sm_61`, Volta `sm_70`, Ampere `sm_86`, Ada `sm_89`, Hopper `sm_90`, and Blackwell `sm_120`), standalone x86_64 AVX2/FMA/F16C and ARM64 NEON (`sdot`/`i8mm`) CPU execution, and zero-dependency RK3588 3-core NPU acceleration.

`rookery` loads standard GGUF models directly (including sharded multi-file GGUFs) and exposes a drop-in OpenAI-compatible HTTP/SSE server (`rookery-server`) compatible with `llama-swap` and standard OpenAI clients.

## Supported Architectures

| GGUF Architecture (`general.architecture`) | Model Family | Backends | Key Features |
|---|---|---|---|
| `maxwell-moe` | Maxwell-V1-Flash | CUDA + CPU | mHC-4 (Sinkhorn), MSA sparse attention, NextN MTP speculative decoding, SoA `Q8_0` / `K-quant` / `IQ`, `Q4_0` KV (`128K+`) |
| `glm5-next` / `glm5next` | GLM-5.3-Flash | CUDA + CPU | Hybrid KDA linear attention + MLA full attention, MoE (`Q8_0`/`K-quant`/`IQ`), MTP speculative decoding |
| `inkling2_loop` / `inkling2` | Inkling-2-Mini | CUDA + CPU | Looped sparse MoE (`24` phys → `48` logical layers), SWA + global FlashAttention (`Q4_0` KV `256K`), exact `o200k` pretokenizer, postlude & pre-loop (`L5`) Engram hooks, `RKLO v1` LoRA, `--resmoe` Residual Expert Bank |
| `qwen35moe` / `qwen35` | Qwen3.5 / Qwen3.6-35B-A3B-MTP & dense Qwen3.5 | CUDA + CPU | Hybrid Gated Delta Net (GDN) + GQA (`d=256`), grouped `__dp4a` MoE, NextN MTP speculative decoding, `Q4_0` KV, host-RAM GDN checkpoints |
| `qwen4exp` | Qwen3.8-Flash-Next | CUDA + CPU | mHC-4 + host-RAM `mmap` multi-dtype PLE (`Q8_0`/`IQ4_NL`/`Q4`/`Q5`/`MXFP4`/K-quants) + QSA sparse indexer (`top_k=2048`) + GDN + `Q5_1` `__dp4a` / `Q6_K` / `Q8_0` MoE |
| `bailingmoe3` | Ling-3.0-tiny / Ling-3.0-Flash / Ling-3.2-Air / REAP-408 | CUDA + CPU | Hybrid KDA linear attention + Gated RoPE-576 MLA (`Q4_0` KV, `P_TILE=8` Split-K + FlashMLA), grouped top-k `Q4_K`/`Q6_K`/`Q8_0` MoE (Maxwell/Pascal/Volta/Ampere), NextN MTP, host-RAM KDA checkpoints |
| `gemma4` | Gemma 4 Dense (`E2B`/`E4B`/`12B`/`31B`) & MoE (`26B-A4B`) | CUDA + CPU | Per-Layer Embeddings (PLE) with shared-KV prefill pruning, Proportional NeoX RoPE, SWA ring-buffer + Shared-KV MQA (`1M` ctx `Q4_0` KV), GeGLU, optional ResMoE bank, logit softcap, SentencePiece-BPE (`▁` + `<0xXX>`), native OpenAI `tools`/`tool_calls` + SSE tool streaming |
| `sensenova_loop` | SenseNova-Loop-9B | CUDA + CPU | Recurrent looped GQA with YaRN RoPE, QGate, dense SwiGLU, MTP-1 speculative decoding, Pascal/Volta/Ampere kernels |
| `raon1_mini` / `raon1nano` | Raon-1-mini / Raon-1-nano | CUDA + CPU | 4-stream Raon-mHC, 18 RDA linear-attention + 6 NoPE Gated MLA layers, `sm_60` pure-FP16x2 grouped MoE prefill (CUDA), `MADV_RANDOM` NVMe PLE offload & RDA checkpoints (ARM64 NEON / x86 AVX2 CPU) |
| `qwen2` | Qwen2 family | CUDA + CPU | Unified `StandardGqaRunner` across CUDA and portable x86 AVX2/FMA + ARM64 NEON CPU |

Additional engine features:
- **Heterogeneous multi-GPU pipeline execution:** Automatically discovers GPU topology across mixed architectures (`sm_50`–`sm_120`), supports `--gpus` / `--tensor-split`, and handles `BF16`/`FP16` transparently on Volta (`sm_70`) and older GPUs while keeping native `BF16` on Ampere (`sm_86`) and newer.
- **Portable CPU execution (`--cpu`):** Hybrid spin-park thread pool with ARM64 big.LITTLE core scheduling, AVX2/FMA/F16C and ARM64 NEON (`sdot`/`i8mm`) quantized GEMV/GEMM kernels across 16 dtypes, `Q4_0`/`Q8_0`/`F16` CPU KV caches, and portable CPU Engram/PLE sidecar execution.
- **Structure-of-Arrays (SoA) quantized weights & Static CUDA Graphs:** Coalesced 128-bit `LDG.128` loads, native `__dp4a` INT8 dot products, `cuBLAS` FP16 Tensor Core batched prefill, and zero-launch-overhead `T=1` / `T=2` (MTP) decode CUDA Graphs with GPU-event peer synchronization.
- **Prefix caching & recurrent checkpoints:** Automatic KV-cache reuse plus periodic host-RAM recurrent/conv state checkpoints for GDN, KDA, RDA, PLE, and looped models (including multi-turn `<think>`-stripped conversations).
- **OpenAI-compatible server (`rookery-server`):** `/health`, `/v1/models`, `/tokenize`, `/v1/completions`, `/v1/chat/completions` with real-time UTF-8-safe SSE streaming, `reasoning_content` separation, XML/JSON/Gemma-4 `tool_calls` parsing, `stop` strings, presence/frequency/repetition penalties, and immediate prefill/decode cancellation on client disconnect.
- **Cross-Model Engram Sidecar (`--engram`, `--engram2`, `--engram-adapter`):** Zero-VRAM host-RAM `mmap` conditional memory (hashed N-gram & vocab-aligned unigram PLE) with async NVMe prefetch (`process_madvise` / `io_uring`), Dual-Table Fusion (`CompositeLayerHook`), FP16 GPU adapter weights, `RKAD v3` gated/SiLU/channel-gate bridges, `O(1)` direct token-ID passthrough, and strict `[BASE / DISABLED / REAL / SHUFFLED]` controls.

## Benchmarks

Measured against `llama.cpp` (`-fa 1 -ctk q8_0 -ctv q8_0`) on heterogeneous multi-GPU hardware (`RTX 3090 24GB`, `RTX 3060 12GB`, `Tesla V100-PCIE-32GB`, `Tesla P100-16GB`, `GTX 1060-6GB`):

| Model | GPU Setup | Metric | `llama.cpp` | `rookery` | Speedup |
|---|---|---|---:|---:|---:|
| **Maxwell-V1-Flash** (`Q8_0`, MTP) | 3090 + V100 | Decode `tg128` (no MTP / + MTP) | `79.1 tok/s` | `98.0` / **`136.3 tok/s`** | **+24% / +72%** |
| **Maxwell-V1-Flash** (`Q8_0`, MTP) | 2× V100 (`sm_70`) | Decode `tg128` (no MTP / + MTP) | `65.6 tok/s` | `89.3` / **`128.5 tok/s`** | **+36% / +96%** |
| **Maxwell-V1-Flash** (`Q8_0`, MTP) | 3090 + V100 | 20K ctx decode (no MTP / + MTP) | `31.3 tok/s` | `53.9` / **`84.6 tok/s`** | **+72% / +170%** |
| **Qwen3.6-35B-A3B-MTP** (`Q8_0`) | 3090 + V100 | Decode (no MTP / + MTP) | `113.2 tok/s` | `134.0` / **`195.6 tok/s`** | **+18% / +73%** |
| **Qwen3.6-35B-A3B-MTP** (`Q8_0`) | 3090 + V100 | Prefill `pp2048` | — | **`1,887.4 tok/s`** | `0.000000` ckpt parity |
| **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`) | 3090 + 2×3060 + 3×V100 | Decode (`ctx=5` / `ctx=4096`) | `41.6 tok/s` | **`50.5` / `50.1 tok/s`** | **+21%** |
| **Ling-3.2-Air** (`Q6_K`, `256K` ctx, MTP) | 3090 + 3×V100 | Decode `tg128` (no MTP / + MTP) | `55.4 tok/s` | `97.7` / **`118.2–124.7 tok/s`** | **+76% / +113%–125%** |
| **Ling-3.2-Air** (`Q6_K`, `256K` ctx, MTP) | 3090 + 3×V100 | Prefill `pp2048` / `pp8192` | `579.2 tok/s` | **`1,556.8` / `1,479.6 tok/s`** (`1,609.9` no MTP) | **2.69×–2.78×** |
| **Ling-3.2-Air** (`Q6_K`, `256K` ctx, MTP) | 3090 + 3×V100 | Long-ctx decode (`16K` / `32K` / `64K`) | `50.1 tok/s` (`32K`) | **`88.6` / `67.5` / `53.5 tok/s`** (100% needle up to `82K`) | **+35% at 32K** |
| **Ling-3.2-Air REAP-408** (`Q8_0`, `256K` ctx) | 3090 + 3×V100 | Prefill `pp2048` / Decode `tg128` (no MTP) | — | **`1,826.4` / `93.9 tok/s`** | **pure `Q8_0` SoA** |
| **Ling-3.0-tiny** (`Q4_K_M`) | RTX 3090 (`sm_86`) | Prefill `pp128` / `pp512` | `3,809.9` / `9,174.8 tok/s` | **`6,555.2` / `9,471.4 tok/s`** | **+72% / +3%** |
| **Ling-3.0-tiny** (`Q4_K_M`) | RTX 3090 (`sm_86`) | Decode `tg128` (`d=0` / `4K` / `16K`) | `241.4` / `239.2` / `220.8 tok/s` | **`383.9` / `355.2` / `294.0 tok/s`** | **+59% / +49% / +33%** |
| **Qwen3.6-35B-A3B** (`UD-Q3_K_XL`) | P100 + GTX 1060 (`sm_60/61`) | Decode `tg128` | `38.0 tok/s` | **`53.4 tok/s`** | **+41%** |
| **Maxwell-V1-Flash** (`Q3_K_M`, MTP, `128K` `Q4_0` KV) | P100 + GTX 1060 (`sm_60/61`) | Prefill `pp512` / `pp4096` / `pp16384` | Unsupported | **`510.3`** (`409.5` @128K) / **`474.3`** / **`327.1 tok/s`** | **7.33×–8.12× vs baseline** |
| **Maxwell-V1-Flash** (`Q3_K_M`, MTP, `128K` `Q4_0` KV) | P100 + GTX 1060 (`sm_60/61`) | Decode `tg128` (`d=0` / `4K` / `32K`, `Q4_0` 128K + MTP) | Unsupported | **`84.5`** / **`72.6`** / **`53.5 tok/s`** (`100%` MTP acc @32K MSA) | **4.0× max ctx (`32K → 128K`)** |
| **Inkling-2-Mini** (`IQ4_NL`, `256K` `Q4_0` KV + SWA) | P100 + GTX 1060 (`sm_60/61`) | Prefill `pp512` / `pp4096` | Unsupported | **`509.3`** / **`487.1 tok/s`** (`543.7` @36K) | **7.1× max ctx (`36K → 256K`)** |
| **Inkling-2-Mini** (`IQ4_NL`, `256K` `Q4_0` KV + SWA) | P100 + GTX 1060 (`sm_60/61`) | Decode `tg128` (`d=0` / `16K` / `32K`) | Unsupported | **`60.9`** / **`52.2`** / **`47.0 tok/s`** | **0.5% delta vs `Q8_0`** |
| **Inkling-2-Mini** (`IQ4_NL`, `256K` `Q4_0` KV + Dual Engram) | 2× RTX 3060 (`sm_86`) | `250,088`-tok Needle-in-a-Haystack | — | **`9/9 (100% PASS)`** (`20.8–21.0 tok/s`) | Zero-VRAM `9.18 GiB` RAM tables |

See [bench/baseline.md](bench/baseline.md), [bench/engram_audit_v1.md](bench/engram_audit_v1.md), [bench/engram_vertical_slice_v2.md](bench/engram_vertical_slice_v2.md), and [docs/MODEL_CARD_NARWHAL.md](docs/MODEL_CARD_NARWHAL.md) for detailed benchmark logs and Engram evaluations.

## Building

Requirements:
- CMake >= 3.24
- C++20 compiler (GCC 12+ / Clang 16+)
- CUDA Toolkit 12.x (`nvcc`, `cuBLAS`, `cuSOLVER`) — optional; automatically falls back to CPU-only mode when absent or when `-DROOKERY_CPU_ONLY=ON` is set
- NVIDIA GPUs with compute capability `>= 5.0` (default build targets `sm_70;sm_86`)

```bash
# GPU + CPU build (default CUDA archs: "70;86"):
cmake -B build -DCMAKE_BUILD_TYPE=Release
# CPU-only build (x86_64 AVX2 or ARM64 NEON, no CUDA toolkit required):
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DROOKERY_CPU_ONLY=ON
cmake --build build -j$(nproc)
```

### Standardized Single-Commit Build & Reproducible Benchmarking

When evaluating across multiple GPUs or hosts, **every host should build from the exact same clean git commit** (`git status --porcelain` empty — never apply ad-hoc per-host patches). Select only the target SM architecture(s) via `-DCMAKE_CUDA_ARCHITECTURES`:

| GPU Family | Compute Capability Flag |
|---|---|
| Maxwell (GTX 900 / Titan X) | `-DCMAKE_CUDA_ARCHITECTURES="50;52"` |
| Pascal (P100 / GTX 1060–1080 Ti) | `-DCMAKE_CUDA_ARCHITECTURES="60;61"` |
| Volta + Ampere (V100 + RTX 3060/3090) | `-DCMAKE_CUDA_ARCHITECTURES="70;86"` *(default)* |
| Ada / Hopper (RTX 4090 / H100) | `-DCMAKE_CUDA_ARCHITECTURES="89;90"` |
| Blackwell (RTX 5090 / RTX PRO 6000) | `-DCMAKE_CUDA_ARCHITECTURES="120"` |

```bash
# Clean reproducible build pinned to a single commit SHA
git clone <repo-url> rookery && cd rookery
git checkout <PINNED_SHA>
test -z "$(git status --porcelain)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="70;86"
cmake --build build -j$(nproc)
./build/rookery_unit_test
```

For apples-to-apples benchmark runs:
- Record `git rev-parse HEAD`, exact GGUF quantization/filename, `-c` context size (`131072` / `262144` for agentic/long-context), KV cache dtype (`-ctk`/`-ctv`), and sampler parameters (`pp=0.0`).
- Run reasoning models with **Thinking ON** and **no artificial `--max-tokens` caps** (except short-answer factual probes like `SimpleQA-500` where `enable_thinking=false` is explicitly noted).
- For Engram evaluations, report matched **`BASE`**, **`DISABLED` (`--engram-scale 0.0`, verifying `+0.000000` parity)**, **`REAL`**, and **`SHUFFLED` (`--engram-shuffle-salt 0xDEADBEEF`)** arms alongside wall time, turns, and output tokens.

Build targets:
- `build/rookery-server` — OpenAI-compatible inference server (GPU and `--cpu` modes, unified `IModel` / `ModelRegistry`)
- `build/rookery-engram-daemon` — Zero-VRAM persistent CPU Engram feature-extraction daemon for training parity
- `build/rookery-fit-adapter` — GPU Ridge adapter fitter for cross-model Engram grafting *(CUDA builds)*
- `build/rookery_unit_test` — Chat template, tokenizer, sampler, `RKAD v3` manifest, CPU Engram/NVMe prefetch, quantized kernels, and synthetic CPU-vs-CUDA model parity tests (registered with `ctest`)
- `build/rookery_{maxwell,glm5,inkling2,qwen35,qwen4exp,bailingmoe3,gemma4,sensenova,raon1,qwen2,raon1_cpu,engram}_test` — Model parity & benchmark binaries (GPU targets built when CUDA is enabled)

## Usage

### Running `rookery-server`

```bash
./build/rookery-server \
  -m /path/to/model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --alias my-model \
  -c 131072 \
  --tensor-split 24,32 \
  -ctk q8_0 -ctv q8_0
```

Common flags:
- `-m, --model <path>` — Path to GGUF file (or first shard `-00001-of-NNNNN.gguf`)
- `--host <addr>` / `--port <port>` — Bind address and port (default `127.0.0.1:8080`)
- `--alias <name>` — Model ID reported by `/v1/models`
- `-c, --ctx-size <n>` — Maximum context length (default `32768`)
- `--gpus <0,1,...>` / `-ts, --tensor-split <w0,w1,...>` — Explicit GPU selection and layer split weights
- `--cpu` / `-t, --threads <n>` — Run on the CPU backend (`bailingmoe3`, `gemma4`, `qwen35`, `qwen2`, `raon1nano`) with explicit worker thread count
- `-ctk, --cache-type-k <q8_0|q4_0|f16>` / `-ctv, --cache-type-v <q8_0|q4_0|f16>` — KV cache quantization (default `q8_0`; `q4_0` cuts KV + MSA indexer cache VRAM ~2×–3.5× for `128K–256K` contexts)
- `--mtp` / `--no-mtp` — Enable/disable NextN Multi-Token Prediction speculative decoding (default on when present)
- `--temp`, `--top-p`, `--top-k`, `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty` — Default sampling parameters
- `--engram <table.gguf>`, `--engram-adapter <adapter.rkad>`, `--engram-scale <f>`, `--engram-gate-bias <f>`, `--engram-delta-clip <f>`, `--engram-shuffle-salt <hex>` — Primary Engram sidecar options
- `--engram2 <table2.gguf>`, `--engram-adapter2 <adapter2.rkad>`, `--engram-scale2 <f>`, `--engram-gate-bias2 <f>`, `--engram-shuffle-salt2 <hex>` — Secondary Engram sidecar options (Dual-Table Fusion)
- `--lora <adapter.rklo>` — Optional `RKLO v1` host LoRA adapter (for `inkling2_loop`)

`rookery-server` also accepts common `llama-server` compatibility flags (`-ngl`, `-fa`, `--jinja`, `--reasoning-format`, etc.) for drop-in `llama-swap` configuration.

### Cross-Model Engram Sidecar (End-to-End)

`rookery` supports zero-VRAM host-RAM `mmap` Engram/PLE grafting across full donor tables (`DeepSeek-V4.1-Flash` `103 GiB`, `Qwen3.8-Flash-Next` `50.66 GiB`), Frequency-WTA compacted N-gram tables (`DeepSeek WTA-8B` `7.65 GiB`, `Qwen3.8 WTA-4B` `3.82 GiB`), and collapsed Unigram PLE tables (`Gemma-4 E4B` `1.00 GiB`, `Gemma-4 E4B+31B-PCA` `2.00 GiB` / `1.53 GiB` host-vocab-aligned, `Raon-1-nano` `1.49 GiB`).

Key properties:
- **Strict self-describing `RKAD v3` manifests:** Validates `provider_fingerprint`, host architecture, layer, and stream contracts; supports FP16 GPU adapter weights (`2×` less VRAM), gated low-rank projections, and optional SiLU MLP + per-channel gate bridges.
- **Causal cross-tokenizer & `O(1)` direct passthrough:** Boundary-anchored incremental BPE alignment (`100.00%` causal parity) for heterogeneous tokenizers, plus automatic zero-tokenizer `O(1)` direct token-ID passthrough when host and table vocabularies match.
- **Portable CUDA + CPU + Async NVMe:** Dedicated non-blocking H2D streams with zero CUDA-Graph recaptures on GPU, AVX2/ARM64 NEON execution on CPU, and zero-dep `process_madvise` / `io_uring` async NVMe prefetching for tables larger than RAM.
- **Special-token masking & exact disabled invariance:** Per-token special-token masking (`token_type` 3/4 → exact `0.0` delta) while keeping Engram active inside `<think>` reasoning traces, and bit-exact `+0.000000` parity at `--engram-scale 0.0`.

```bash
# 1. Inspect a provider table, host GGUF, or .rkad adapter
python3 scripts/engram_pipeline.py inspect \
  --engram /path/to/DeepSeek-V4.1-Flash-00005-of-00005.gguf \
  --model /path/to/host-model.gguf

# 2. Pack compact WTA N-gram or Unigram PLE provider tables (optional)
python3 scripts/pack_compact_ds4.py --help
python3 scripts/pack_engram_table.py gemma4-ple \
  --gemma4-gguf /path/to/gemma-4-e4b.gguf \
  --out /path/to/gemma4_e4b_ple_fp8.gguf
python3 scripts/align_unigram_table.py --help

# 3. End-to-end calibration & mid-layer / looped-core training
python3 scripts/engram_pipeline.py build \
  --model /path/to/host-model.gguf \
  --engram /path/to/engram-table.gguf \
  --mode level2 \
  --corpus /path/to/train_corpus.txt \
  --eval-tech /path/to/eval_tech.txt \
  --eval-prose /path/to/eval_prose.txt \
  --out /path/to/adapter_v3.rkad

# 4. N + M canonical Z composition (`engram-z-v3`, zero extra runtime overhead)
python3 scripts/engram_z_bridge.py compose \
  --exporter /path/to/exporter_provider.rkex \
  --importer /path/to/importer_host.rkim \
  --out /path/to/composed_zeroshot_v3.rkad

# 5. Serve with strict RKAD v3 contract validation & zero-recapture per-request runtime controls
./build/rookery-server -m /path/to/host-model.gguf --gpus 0,1 -ts 20,28 \
  --engram /path/to/engram-table.gguf \
  --engram-adapter /path/to/adapter_v3.rkad \
  --engram-scale 1.0
```

Per-request JSON fields in `/v1/completions` and `/v1/chat/completions` override Engram behavior dynamically without recapturing CUDA Graphs:
- `"engram_scale"` (float, `0.0` = exact bit-identical disable)
- `"engram_gate_bias"` (float, additive logit bias inside sigmoid gate)
- `"engram_delta_clip"` (float, caps `||delta||_rms / ||h||_rms`)

### Testing

```bash
# Fast unit & synthetic parity tests via CTest (no model required)
ctest --test-dir build --output-on-failure

# Full end-to-end HTTP/SSE/tool-call/prefix-cache/long-context acceptance suite
python3 tests/test_server_e2e.py --url http://127.0.0.1:8080 --model my-model --contexts 16 32
```

## Project Layout

- `src/core/` — CUDA/CPU topology discovery, memory helpers, and core types
- `src/cpu/` — Modular CPU backend (hybrid spin-park big.LITTLE thread pool, x86 AVX2/FMA/F16C and ARM64 NEON/sdot/i8mm quantized kernels, and `bailingmoe3`/`gemma4`/`qwen35`/`qwen2`/`raon1nano` CPU engines)
- `src/gguf/` — Zero-dependency GGUF v2/v3 parser, multi-shard reader, and SoA weight loader
- `src/kernels/` — Custom CUDA kernels (`Q8_0`/`Q5_1`/`K-quant`/`IQ`/`MXFP4` GEMV, grouped `__dp4a` MoE, FlashAttention, GDN/KDA, MLA, mHC Sinkhorn, QSA/MSA sparse attention, Gemma 4 PLE/SWA, Raon-1 FP16x2 MoE)
- `src/models/` — CUDA model forward/decode/MTP/checkpoint implementations
- `src/tokenizer/` — Exact BPE & SentencePiece-BPE tokenizer (`Llama3`/`Qwen3`/`GLM`/`Maxwell`/`Gemma4`/`GPT-4o/Inkling2`)
- `src/server/` — Chat templates and XML/JSON/Gemma-4 tool-call & reasoning parsers
- `src/engram/` — Cross-model host-RAM/NVMe Engram sidecar (CUDA + CPU), `CompositeLayerHook`, and injection kernels
- `tools/` & `scripts/` — WTA compaction, vocab alignment, canonical `engram-z-v3` composition, mid-layer/looped-core trainers, and evaluation harnesses
- `tests/` — Unit, forward parity, and end-to-end HTTP acceptance tests
- `docs/` & `bench/` — Model cards, reproducible benchmarks, and Engram audit reports

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option. See `LICENSE-APACHE` and `LICENSE-MIT`.

Third-party libraries under `third_party/` (`cpp-httplib` and `nlohmann/json`) are licensed under their respective MIT licenses.
