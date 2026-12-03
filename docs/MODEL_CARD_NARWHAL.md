---
language:
- en
- code
library_name: rookery
tags:
- engram
- conditional-memory
- moe
- gguf
- llama.cpp
- rookery
- narwhal
license: apache-2.0
---

# Narwhal-43B-A3B

**Narwhal-43B-A3B** (`Narwhal-43B-Joint`) is a `26.1B`-backbone looped sparse MoE model (`Inkling-2-Mini`) augmented with **dual external conditional memory tables** (`9.18 GiB` in host CPU RAM via read-only `mmap`, **`0 MiB` extra GPU table VRAM**) bridged into postlude layers `L20` and `L22` via jointly trained gated residual adapters (`RKAD v3`).

It runs at **`256K` context on a single 24 GB GPU** (`~19.5 GiB` total VRAM including `Q4_0` KV cache) with **`1.7%` total decode overhead** (`99.7 → 98.0 tok/s` on RTX 3090) in [Rookery Engine](../README.md), and can also be run via `LLAMA_ENGRAM_SPEC` on a custom compatible `llama.cpp` fork (not upstream stock `llama.cpp`).

> **Status note:** The numbers below reflect the frozen-backbone **postlude (`L20`/`L22`)** `Narwhal-43B-Joint` checkpoint. Pre-loop (`L5`) looped-core Engram injection and co-adapted attention LoRA (`scripts/train_inkling2_l5_loop.py`) are active, experimental work and are not yet finalized or included in these results.

---

## Architecture & Parameter Composition

| Component | Role | Params | Footprint | Residency |
|---|---|---:|---:|---|
| **`Inkling-2-Mini-IQ4_NL`** | Looped MoE host (`24` phys → `48` logical layers, `~3.0B` active) | `26.07B` | `16.41 GiB` | GPU VRAM |
| **`DeepSeek WTA-8B`** (`IQ4_NL`) | **Hashed N-gram Memory** (`13.5×` Frequency-WTA compacted from `103 GiB` DeepSeek-V4.1-Flash: `2` layers, `24` heads × `256-D`, `57.0M` rows) | `14.59B` | `7.65 GiB` | Host RAM (`mmap`) |
| **`Gemma E4B+31B-PCA` (Aligned FP8)** | **Unigram Token Memory** (vocab-aligned directly to host `o200k` `200,058 × 8,192` FP8; zero runtime donor tokenizer, `O(1)` direct token-ID lookup) | `1.64B` | `1.53 GiB` | Host RAM (`mmap`) |
| **`RKAD v3` Joint Bridges (`L20`, `L22`)** | Gated, centered, clipped residual projectors (`rank=512`, `scale=0.5`, `gate_bias=-1.5`, `clip=0.10`) | `~74M` | `149 MiB` | GPU VRAM |
| **Total** | **`Narwhal-43B-A3B`** | **`~42.4B`** | **`~16.6 GiB` VRAM + `9.18 GiB` RAM** | Single 24 GB GPU @ `256K` |

### Key Design Properties
- **Frequency Winner-Take-All (WTA) Compaction (`13.5×`):** Preserves raw donor `IQ4_NL` blocks across `57M` hash buckets while resolving collisions by corpus frequency, keeping high-value lexical/code/science patterns in `7.65 GiB` instead of `103 GiB`.
- **Vocab-Aligned Unigram Token Memory (`-24.2%` RAM, zero tokenizer overhead):** Donor `262K` unigram rows are compiled offline onto the host `o200k` vocabulary (`200,058` rows, `1.53 GiB` FP8), enabling direct `O(1)` host-token-ID indexing with zero runtime cross-tokenization.
- **Zero-Recapture & Exact Disabled Invariance:** Setting `--engram-scale 0` matches the unmodified host model to `+0.000000` NLL bit-for-bit without recapturing CUDA Graphs.

---

## Verified Systems Performance & Controls

### Single-GPU Speed & Held-Out Perplexity
- **RTX 3090 (24 GB, Rookery):** `99.7 tok/s` (`BASE`) → `98.0 tok/s` (`Narwhal-43B-Joint`, **`1.7%` dual-table overhead**), **`-13.5%` held-out PPL** (`3.502 → 3.030`), `[DISABLED]` delta `+0.000000`.
- **V100 (32 GB, Rookery):** `69.4 tok/s` (`BASE`) → `68.0 tok/s` (`Narwhal-43B-Joint`, **`2.0%` overhead**).
- **Long-Context Stability (`256K` ctx, `Q4_0` KV + dual tables on 2× RTX 3060-12GB):** **`9 / 9 (100% PASS)`** Needle-in-a-Haystack across `10% / 50% / 90%` depths at `98K`, `197K`, and **`250,088` actual tokens** (`20.8–21.0 tok/s` decode at `250K`).

---

## Benchmarks (100% Uncapped, Matched Settings)

All benchmarks below use **zero artificial `max_tokens` caps**, identical sampling parameters (`pp=0.0`), and identical `rookery-server` (`-c 262144`) harnesses across every model.

| Benchmark | `Inkling-2-Mini BASE` | `Narwhal-43B-Joint` (`L20`/`L22`) | Delta vs `BASE` | `Qwen3.8-27B-Q5_K_M` (Ref) |
|---|---:|---:|---:|---:|
| **EvalPlus HumanEval / HE+** (`164`) | `95.73%` / `93.29%` | `95.73%` / `93.29%` | `0.00%` / `0.00%` (tie) | `98.17%` / `95.12%` |
| **EvalPlus MBPP / MBPP+** (`378`) | `93.92%` / `81.48%` | `93.92%` / `81.22%` | `0.00%` / `-0.26%` (tie) | `94.44%` / `79.89%` |
| **GPQA Diamond** (`198`) | `72.73%` (`144/198`) | `74.75%` (`148/198`) | **`+4` (`+2.02%`)** | `80.81%` (`160/198`) |
| **SimpleQA** (`500`, `no-think`) | `3.00%` (`15/500`) | `3.40%` (`17/500`) | `+2` (`+0.40%`) | `4.80%` (`24/500`) |
| **BFCL v3 Native Function Calling** (`1,240`) | `85.56%` (`1,061/1,240`) | `85.00%` (`1,054/1,240`) | `-7` (`-0.56%`) | `84.76%` (`1,051/1,240`) |
| **Aider Polyglot** (`225`, 6 languages, `diff`, `pass@2`) | `51.56%` (`116/225`) | `52.00%` (`117/225`) | `+1` (`+0.44%`, tie) | `69.78%` (`157/225`) |

### Honest Takeaways & Limitations
- **Where postlude `Narwhal-43B-Joint` helps:** Large held-out perplexity reduction (`-13.5%`) and a matched uncapped gain on **GPQA Diamond** (`144 → 148/198`, `+4`).
- **Where it is neutral or regresses:** **EvalPlus** (`HumanEval`/`MBPP`) and **Aider Polyglot** (`116 → 117/225`) are statistical ties; **SimpleQA** (`15 → 17/500`) remains near-floor; and **BFCL v3** shows a small regression (`1,061 → 1,054/1,240`, `-7`).
- **Architectural bottleneck & ongoing work:** Because `L20` and `L22` sit in the postlude *after* `Inkling-2-Mini`'s 3× looped core (`L6..L17`), injected memory cannot feed into multi-pass recurrent reasoning. Pre-loop (`L5`) looped-core injection (`scripts/train_inkling2_l5_loop.py`) is active, experimental research aimed at testing whether feeding external memory before the recurrent core unlocks broader downstream gains.

### Cross-Host Uncapped External Memory Verification (664 Items: `HumanEval + MMLU-Pro + GSM8K`, `pp=0.0`)
Demonstrating that Rookery's external conditional memory framework generalizes across distinct sparse/edge architectures:
- **`Gemma-4-E4B` (`Q8_0`):** `462/664` (`BASE`) → `476/664` (`+14`, 3/3 sweep) with Dual-N-gram Fusion (`WTA-8B + Qwen3.8 WTA-4B`) and `476/664` (`+14`) with `WTA-8B s=1.0`.
- **`Ling-3.0-tiny-thinkfix` (`Q4_K_M`):** `509/664` (`BASE`) → `518/664` (`+9`, 3/3 sweep) with Dual-N-gram Fusion (`WTA-8B s=0.35 + Qwen3.8 WTA-4B s=0.25`) and `515/664` (`+6`, HE `+8`) with `WTA-8B`.
- **`Inkling-2-Mini` (`IQ4_NL`, matched `pp=0.0`, Thinking ON, single-run without `SHUFFLED` arm):** `593/664` (`BASE`) → `600/664` (`+7`) with Split-Layer Dual-N-gram (`DeepSeek WTA-8B @ L20 + Qwen3.8 WTA-4B @ L22`: HE `161/164` (`+3`), MMLU-Pro `245/300` (`+4`)).

---

## Quick Start

### 1. Run with Rookery Engine

```bash
./build/rookery-server \
  -m /path/to/Inkling-2-Mini-IQ4_NL.gguf \
  --gpus 0 -c 262144 -ctk q4_0 -ctv q4_0 \
  --port 8080 --alias narwhal-43b \
  --engram /path/to/deepseek_compact_wta_8b_iq4nl.gguf \
  --engram-adapter /path/to/narwhal43_joint_wta8b_L20L22.rkad \
  --engram-scale 0.5 \
  --engram2 /path/to/gemma4_e4b_31bpca_aligned_inkling2_fp8.gguf \
  --engram-adapter2 /path/to/narwhal43_joint_gem31_aligned_L20L22.rkad \
  --engram-scale2 0.5
```

### 2. Run with a Custom Compatible `llama.cpp` Fork

> **Compatibility note:** Upstream stock `llama.cpp` does **not** implement `LLAMA_ENGRAM_SPEC` or `RKAD v3` sidecar loading. Running `Narwhal-43B-A3B` via `llama-server` requires a custom `llama.cpp` fork patched with the `LLAMA_ENGRAM_SPEC` sidecar hook; for out-of-the-box execution, use `rookery-server` above.

```bash
export LLAMA_ENGRAM_SPEC="/path/to/deepseek_compact_wta_8b_iq4nl.gguf:/path/to/narwhal43_joint_wta8b_L20L22.rkad:1.0;/path/to/gemma4_e4b_31bpca_aligned_inkling2_fp8.gguf:/path/to/narwhal43_joint_gem31_aligned_L20L22.rkad:1.0"
./build/bin/llama-server \
  -m /path/to/Inkling-2-Mini-IQ4_NL.gguf \
  -ngl 99 -c 262144 -ctk q4_0 -ctv q4_0 --port 8080
```

### 3. Rebuilding Tables & Adapters from Upstream Weights
All compaction, alignment, and training scripts are included in `scripts/`:
- `scripts/pack_compact_ds4.py` — `13.5×` Frequency-WTA compaction from DeepSeek-V4.1-Flash
- `scripts/pack_engram_table.py` (`gemma4-ple` / `gemma4-ple-extend`) — Collapsed Unigram Token Memory extraction from Gemma-4 (`E4B + 31B-PCA`)
- `scripts/align_unigram_table.py` — Offline host-vocabulary alignment (`262K → 200K` `o200k`, `-24.2%` RAM, zero runtime tokenizer)
- `scripts/train_narwhal_joint.py` — Joint dual-table `L20`/`L22` postlude adapter trainer (`RKAD v3`)
- `scripts/train_inkling2_l5_loop.py` — Experimental pre-loop (`L5`) 3×-looped-core Engram + optional LoRA trainer

---

## Upstream Attribution & Licensing
- **Host Backbone:** `Inkling-2-Mini`
- **Hashed N-gram Memory Donor:** `DeepSeek-V4.1-Flash`
- **Unigram Token Memory Donor:** `Gemma-4` (`E4B` + `31B`, Apache 2.0)
- **Rookery Engine, Compaction Scripts, & `RKAD v3` Bridge Adapters:** Apache 2.0
