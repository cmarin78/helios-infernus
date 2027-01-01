<div align="center">
  <img src="assets/banner.svg" alt="Helios Infernus — Pure-Helios LLM Engine" width="100%" />

  <p><strong>Part of the <a href="https://github.com/cmarin78/helios-lang">Helios Ecosystem</a> · 100% Pure Helios (<code>.hl</code>) + Vulkan SPIR-V local LLM inference.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/language-Pure%20Helios%20(.hl)-FFB703?style=for-the-badge" alt="Pure Helios" />
    <img src="https://img.shields.io/badge/vs%20CUDA%2012.8-up%20to%202.94×%20faster-10B981?style=for-the-badge" alt="Speed vs CUDA" />
    <img src="https://img.shields.io/badge/KV%20capacity-1M%20Q4__0%20slots-00F5D4?style=for-the-badge" alt="1M KV Capacity" />
    <img src="https://img.shields.io/badge/flash%20prefill-5.42×%20faster%20@%2032k-F59E0B?style=for-the-badge" alt="5.42x Flash Prefill" />
    <img src="https://img.shields.io/badge/dependencies-0%20C%20%7C%200%20CUDA%20%7C%200%20ROCm-3B82F6?style=for-the-badge" alt="Zero Dependencies" />
    <img src="https://img.shields.io/badge/streaming-True%20Chunked%20SSE-A78BFA?style=for-the-badge" alt="Real SSE Streaming" />
    <img src="https://img.shields.io/badge/license-MIT-64748B?style=for-the-badge" alt="MIT License" />
  </p>
</div>

---

> **Thesis:** Autoregressive LLM decoding is **memory-bandwidth bound**. Instead of shipping a 1–8.8 GB C++/Python/CUDA runtime, `helios-infernus` runs **directly in pure Helios (`.hl`)** with zero-copy `mmap`, single-process Vulkan command replay, on-GPU `argmax` (`4 B` readback), **batched speculative decoding**, **lossless Prompt Lookup (`--lookup`)**, **thread-free async dual-GPU overlap (`cmd_submit`/`cmd_poll`)**, **GQA-grouped Split-K attention**, **vectorized `q8_0` / `f16` KV cache (`64k` on 16 GB!)**, **resident KV prefix caching**, and **true token-by-token chunked SSE streaming** — with **zero C, zero CUDA, and zero ROCm dependencies**.

---

## Decode Throughput vs `llama.cpp b12284` (CUDA 12.8)

<p align="center">
  <img src="assets/bench_decode_vs_cuda.svg" alt="Helios Infernus vs llama.cpp CUDA 12.8" width="100%" />
</p>

Measured on **NVIDIA GeForce RTX 4060 Ti (16 GB)** + **AMD Radeon RX 6700 XT (12 GB, `DPM auto`, zero `sudo`)**, `temp = 0.0` greedy, identical prompt token IDs:

| Model | Mode | **`helios-infernus` (Vulkan)** | `llama.cpp` CUDA 12.8 | Ratio |
| :--- | :--- | ---: | ---: | ---: |
| **`Qwen2.5-7B-Q4_K_M`** | Dual-GPU spec `k=6` (`P2`) | **`164.47 tok/s`** *(SOLAR EN `171.11`)* | `58.34 tok/s` | **`2.82× WIN`** |
| **`Qwen2.5-14B-Q4_K_M`** | Dual-GPU spec `k=6` (`P1`) | **`88.67 tok/s`** *(`P2`: `78.38`)* | `30.12 tok/s` | **`2.94× WIN`** |
| **`Qwen3-30B-A3B` MoE** | Dual-GPU split `40/8` (`auto` DPM) | **`80.73 tok/s`** *(`P2`: `80.60`)* | `73.72 tok/s` (`-ncmoe 8`) | **`1.10× WIN`** |
| **`Qwen3.5-9B` hybrid** | Single RTX 4060 Ti (`P1` / `P2`) | **`48.82 / 48.73 tok/s`** | `47.83 / 47.76 tok/s` | **`1.02× WIN`** |
| **`Qwen2.5-7B-Q4_K_M`** | Single RTX 4060 Ti solo (`P2`) | `57.41 tok/s` | `58.34 tok/s` | `0.98× TIE` |
| **`Qwen2.5-14B-Q4_K_M`** | Single RTX 4060 Ti solo (`P1`) | `29.86 tok/s` | `30.12 tok/s` | `0.99× TIE` |
| **`gemma-4-26B-A4B` MoE** | Dual-GPU split `18/12` (`auto` DPM) | **`51.48 tok/s`** *(`DPM high`: `52.65`)* | `54.86 tok/s` (`-ncmoe 4`) | `0.94×` |
| **`gemma-4-12b-it`** | Single RTX 4060 Ti (`P1`) | **`33.66 tok/s`** *(exact 13 IDs)* | — | — |
| **`Qwen2.5-0.5B Q8_0`** | Single GPU (`RTX` / `RX q8_0`) | **`400–443 tok/s`** | `67.58 tok/s` (CPU) | **`5.9–6.6×`** |

### Lossless Prompt Lookup (`--lookup`, `0` Draft Model, Single RTX 4060 Ti)
| Model | Prompt | Solo | **`--lookup --lookup-k 6`** | Speedup | Parity |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **`Qwen2.5-14B`** | `edit/refactor` (64 tok) | `29.54 tok/s` | **`41.97 tok/s`** | **`1.42×`** | Byte-identical |
| **`Qwen2.5-14B`** | `P1` (64 tok) | `29.75 tok/s` | **`37.11 tok/s`** | **`1.25×`** | Byte-identical |
| **`Qwen2.5-7B`** | `edit/refactor` (64 tok) | `56.62 tok/s` | **`71.41 tok/s`** | **`1.26×`** | Byte-identical |

---

## Real-World Latency Breakthroughs (Server & Chat UI)

<p align="center">
  <img src="assets/bench_latency_breakthroughs.svg" alt="Real-World Latency Breakthroughs" width="100%" />
</p>

- **True Token-by-Token Streaming (`hl/server.hl`, Phase 22):** built on `std::http::respond_stream_{begin,chunk,end}` (`Transfer-Encoding: chunked`, no `Content-Length`). Client `TTFT` dropped from **`15,871 ms → 520 ms`** on long replies (**`30.5×` faster**!).
- **Resident KV Prefix Cache (Phase 21):** exact, lossless LCP reuse in `--serve-unix` (and live `llamacpp:prompt_tokens_cached_total` Prometheus counter on `GET /metrics`). Turn-2 prefill on a `623`-token prefix dropped **`2,691 ms → 143.6 ms` (`18.74×` faster)**.
- **Real `enable_thinking: false` (Phase 19):** native `<think>\n\n</think>\n\n` prefill on `Qwen3.5-9B` cut P1 from **`855 → 73 tokens` (`18.93 s → 1.65 s`, `11.5×` faster)**.
- **OpenAI + Synap Drop-In Surface (Phase 20):** `/health`, `/v1/models`, `/stats`, `/props`, `/slots`, `/metrics`, `/v1/chat/completions` & `/v1/completions` (JSON + chunked SSE + `tool_calls`), `max_tokens: -1` / up to `8192`.
- **Built-in Helios Chat UI (`GET /`, zero CDNs):** collapsible left sidebar with `localStorage` chat history, official Helios wavy-flame SVG logo, Markdown rendering, offline syntax highlighting (`html`/`css`/`js`/`ts`/`python`/`rust`/`json`/`bash`), live HTML `Preview` / `Open tab`, collapsible `<think>` accordion, `Fast (no think)` toggle, and live `TTFT`/`tok/s`/`tokens`/`γ` badges.

---

## Flash-Attention Tiled Prefill (Phase 34, Pure Vulkan 1.0)

<p align="center">
  <img src="assets/bench_flash_prefill_p34.svg" alt="Phase 34 Tiled Online-Softmax Flash-Attention Prefill" width="100%" />
</p>

Online-softmax shared-memory K/V tiling (`batch_attn.spv`, `qwen35_attn_gate.comp`, `gemma4_attn.comp`) with zero decode regression (`softmax_attn_static.spv` byte-identical):

| Model | `prompt_len` | Before (`tok/s`) | **After (`tok/s`)** | Speedup | Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`Qwen3.5-9B`** (single 4060 Ti) | `32,768` | `23.55` (`1,391 s`) | **`127.63`** (`256.8 s`) | **`5.42×`** | `"velvet glacier"` |
| **`Qwen3.5-9B`** (single 4060 Ti) | `16,384` | `56.43` | **`181.02`** | **`3.21×`** | `"velvet glacier"` |
| **`Qwen3.5-9B`** (single 4060 Ti) | `8,195` | `103.18` | **`228.51`** | **`2.21×`** | `"velvet glacier"` |
| **`gemma-4-26B-A4B`** (dual-GPU) | `16,384` | `29.61` (`553 s`) | **`93.45`** (`175.2 s`) | **`3.16×`** | `"velvet glacier"` |
| **`gemma-4-26B-A4B`** (dual-GPU) | `8,186` | `44.04` | **`106.99`** | **`2.43×`** | `"velvet glacier"` |
| **`Qwen3-30B-A3B`** (dual-GPU) | `32,768` | `91.74` | **`105.03`** | **`1.14×`** | `"velvet glacier"` |

---

## Up to `1,000,000` KV Buffer Capacity (`Q4_0` & `Q8_0` KV Cache, Phases 23–35)

<p align="center">
  <img src="assets/bench_1m_context_q4.svg" alt="Phase 35 Q4_0 KV Cache Capacity up to 1M" width="100%" />
</p>

> **Methodology note:** The table below measures **pre-allocated KV cache capacity (`--ctx`) without OOM** using a `~3,083`-token `NEEDLE` prompt (`"velvet glacier"` recall). The **trained `context_length`** in the GGUF headers of `Qwen3.5-9B`, `gemma-4-26B-A4B`, and `Qwen3-30B-A3B` is **`262,144` (256K)**; allocating `500k–1M` slots proves engine memory headroom (beyond `262k` requires RoPE scaling / a native 1M model). The longest **fully populated** prompts verified end-to-end are **`32,768` tokens** (`Qwen3.5-9B`, `Qwen3-30B-A3B`) and **`16,384` tokens** (`gemma-4-26B-A4B`) in Phase 34 above.
>
> **Precision warning:** For `Qwen2.5-7B-Instruct-1M`, use `--kv-dtype q8_0` or `--kv-dtype q8k_q4v`. Avoid `q4_0` with this model, because recall fails from about 300 prompt tokens onward (see Phase 36).

4-byte-aligned **`q4_0` KV** (`5 u32 = 20 B / 32 elements`, **`−68.75%` vs `f16`**, **`−44.4%` vs `q8_0`**) and vectorized **`q8_0` KV** (`36 B / 32 elements`, `−43.75%`) across **all architectures** (`qwen2`, `llama`, `qwen3moe`, `qwen35`, `gemma4`) with per-layer buffers:

| Model *(native GGUF `context_length`)* | Allocated `--ctx` | KV Dtype | KV VRAM | Peak GPU0 / GPU1 | Prefill / Decode (`tok/s`) | `3k` `NEEDLE` |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| **`Qwen3.5-9B`** *(`262k`)* | **`1,000,000`** | `q4_0` | **`9,765.6 MiB`** | `14,968 / — MiB` *(16 GB!)* | **`271.96 / 34.80`** | `"velvet glacier"` |
| **`Qwen3.5-9B`** *(`262k`)* | **`500,000`** | `q4_0` | **`4,882.8 MiB`** | `10,055 / — MiB` | **`269.24 / 35.00`** | `"velvet glacier"` |
| **`Qwen3.5-9B`** *(`262k`)* | `500,000` | `q8_0` | `8,789.1 MiB` | `13,962 / — MiB` | `269.35 / 34.20` | `"velvet glacier"` |
| **`gemma-4-26B-A4B`** *(`262k`)* | **`500,000`** | `q4_0` | **`3,114.3 MiB`** | `13,946 / 9,588 MiB` | **`120.47 / 26.93`** | `"velvet glacier"` |
| **`Qwen3-30B-A3B`** *(`262k`)* | **`262,144`** | `q4_0` | **`7,680.0 MiB`** | `15,682 / 12,012 MiB` | `31.04 / 11.32` *(q8 OOM)* | `"velvet glacier"` |
| **`Qwen3-30B-A3B`** *(`262k`)* | **`131,072`** | `q4_0` | **`3,840.0 MiB`** | `15,237 / 11,112 MiB` | **`170.60 / 68.05`** *(`4.9×` vs q8)* | `"velvet glacier"` |
| **`Llama-3.2-1B`** *(`128k`)* | **`65,536`** | `q4_0` | **`640.0 MiB`** | `2,186 / — MiB` | **`1,545.59 / 184.27`** *(32/32 exact)* | `"velvet glacier"` |

<p align="center">
  <img src="assets/bench_long_context_q8.svg" alt="32k and 64k Long-Context Q8_0 KV Cache" width="100%" />
</p>

| Model | Context | KV VRAM (`q8_0`) | Prefill (`tok/s`) | Decode (`tok/s`) | `NEEDLE` Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`Qwen2.5-7B`** | `32k` | **`1,009 MiB`** (`−43.8%`) | **`188.09`** *(vs `145.2` `f16`)* | **`37.88`** *(vs `34.0` `f16`)* | `"velvet glacier"` |
| **`Qwen2.5-7B`** | `64k` | **`2,018 MiB`** | **`103.68`** | **`28.18`** | `"velvet glacier"` |
| **`Qwen2.5-14B`** | `32k` | **`3,461 MiB`** (`−43.8%`) | **`66.01`** *(vs `59.1` `f16`)* | **`14.88`** *(vs `13.6` `f16`)* | `"velvet glacier"` |
| **`Qwen2.5-14B`** | `64k` | **`6,919 MiB`** *(fits 16 GB!)* | **`36.18`** | **`9.84`** | `"velvet glacier"` |

---

## Tiered MoE Expert Cache (VRAM LRU + Host Repack, Phases 30–31A)

Run **`Qwen3-30B-A3B` (~18 GB)** on a **single 16 GB RTX 4060 Ti** (or heterogeneous dual-GPU) with exact bit-identical greedy parity vs full dual-GPU resident:

| Config (`--expert-cache-slots`) | Prompt | Peak GPU VRAM | Saved VRAM | Hit Rate | Decode (`tok/s`) | Greedy Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `slots=16` (single 4060 Ti) | `P1` / `P2` | **`3,097 MiB`** | **`14,679 MiB`** | `55.3%–64.7%` | `0.84–0.99` | Exact 64/64 |
| `slots=48` (single 4060 Ti) | `P1` / `P2` | `7,291 MiB` | `10,485 MiB` | `93.4%–94.0%` | `6.25–6.73` | Exact 64/64 |
| `slots=64` (single 4060 Ti) | `coding-269` | **`9,413 MiB`** | **`8,388 MiB`** | **`95.17%`** | **`10.13–11.00`** | Exact 64/64 |
| `slots=96` (dual-GPU `46/2`) | `P1` | `12,750 / 5,207` | `4,194 MiB` | `90.3% / 88.5%` | `6.70` | Exact 64/64 |

---

## Supported Architectures

| Architecture | Tested Models | Key Features |
| :--- | :--- | :--- |
| **`qwen2`** | `0.5B`, `1.5B`, `3B`, `7B`, `14B` | Fused QKV/FFN, dual-GPU speculative, Prompt Lookup (`--lookup`), `f32`/`f16`/`q8_0`/`q4_0` KV, *StreamingLLM*, `64k` |
| **`llama`** | `Llama-3.2-1B` *(+ Llama 3.x / Mistral / Nemo / Small 24B / Devstral)* | NORM→NEOX upload permutation, optional QKV bias, `rope_freqs.weight`, `llama3`/`mistral` chat templates, `282.8 tok/s` (`32/32` exact vs `llama.cpp b12284`) |
| **`qwen3moe`** | `Qwen3-30B-A3B-Instruct-2507` | `128` experts / `8` active, dual-GPU `40/8` split + keepalive overlap (`82.5 tok/s`), VRAM LRU expert cache, `262k q4_0` KV (`131k` @ `68.05 tok/s`) |
| **`qwen35`** | `Qwen3.5-9B` | Hybrid Gated DeltaNet + `Q5_K`, `enable_thinking: false`, Flash-Prefill `5.42×`, **`1M q4_0` KV on single 16 GB GPU** |
| **`gemma4` (dense & MoE)** | `gemma-4-12b-it`, `gemma-4-26B-A4B-it` | SWA `1024`, tied `V=K` global layers, GeGLU, `Q5_1` MoE, SentencePiece BPE (`15/15` exact), native `<\|turn>`/`<\|channel>` Chat UI (`33.6 / 49.6 tok/s`), **`500k q4_0` KV** |

---

## Build & Run

```bash
# Type-check & build (requires Helios toolchain v4.16.1+ with 16,384 handles & respond_stream_*)
HELIOS_GPU_BACKEND=vulkan helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan helios check hl/server.hl
HELIOS_GPU_BACKEND=vulkan helios build hl/runner.hl -o target/hl-runner
HELIOS_GPU_BACKEND=vulkan helios build hl/server.hl -o target/hl-server

# Resident Chat UI + OpenAI API (Qwen3.5-9B @ 500k q4_0 KV on single 16 GB RTX 4060 Ti)
HELIOS_GPU_BACKEND=vulkan HELIOS_HTTP_ALLOW_LIVE=1 ./target/hl-server \
  --model /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --device 0 --kv-dtype q4_0 --ctx 500000 \
  --max-body-bytes 16777216 --max-prompt-bytes 8388608 \
  --max-tokens 8192 --port 18090

# Resident Chat UI + OpenAI API (Qwen2.5-7B + 0.5B dual-GPU, 150-171 tok/s, real SSE streaming)
HELIOS_GPU_BACKEND=vulkan HELIOS_HTTP_ALLOW_LIVE=1 ./target/hl-server \
  --model /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --draft /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --device 0 --draft-device 1 --draft-k 6 \
  --kv-dtype f16 --ctx 16384 --max-tokens 8192 --port 18090

# Qwen3-30B-A3B MoE dual-GPU split (80-82 tok/s auto DPM, or --expert-cache-slots 64 on single 16 GB GPU)
HELIOS_GPU_BACKEND=vulkan HELIOS_HTTP_ALLOW_LIVE=1 ./target/hl-server \
  --model /path/to/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --device 0 --split-device 1 \
  --kv-dtype q4_0 --ctx 131072 --max-tokens 8192 --port 18090

# gemma-4-26B-A4B MoE dual-GPU split (native <|turn> chat template, 500k q4_0 KV ready)
HELIOS_GPU_BACKEND=vulkan HELIOS_HTTP_ALLOW_LIVE=1 ./target/hl-server \
  --model /path/to/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --device 0 --split-device 1 \
  --kv-dtype q4_0 --ctx 262144 --max-tokens 8192 --port 18090
```

---

## Repository Layout

```text
assets/             # Official banner, logo, and SVG benchmark charts
hl/
├── gguf.hl         # Pure-Helios GGUF v3 parser & detokenizer (F32, Q8_0, Q4_K, Q5_K, Q5_1, Q6_K)
├── push.hl         # Little-endian push-constant packer
├── runner.hl       # Resident Vulkan runner (181 functions, 4 arch families, spec, lookup, prefix cache)
├── server.hl       # Resident OpenAI HTTP server + chunked SSE + built-in Chat UI (49 functions)
├── argmax.{comp,spv}
├── README.md       # Per-phase engineering notes & full benchmark tables (Phases 1–28)
└── README_SERVER.md
shaders/            # Validated GLSL/SPIR-V compute shaders (all pass spirv-val --target-env vulkan1.0)
benches/            # Prompts, real_world_eval.py, and reference measurements
specs/              # Design specs across Phases 1–28
prompts/            # Scoped worker prompts
```

---

## History & Verification

- Pure-Rust predecessor archived permanently at tag [`v0.1-rust`](../../tree/v0.1-rust). `main` is **100% pure Helios (`.hl`) + Vulkan SPIR-V**.
- All `.spv` shaders pass `spirv-val --target-env vulkan1.0`.
- `hl/runner.hl`: `181 functions, 0 diagnostics` · `hl/server.hl`: `49 functions, 0 diagnostics`.

---

## License

MIT — see [`LICENSE`](LICENSE).
