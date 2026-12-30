<div align="center">
  <img src="assets/banner.svg" alt="Helios Infernus — Pure-Helios LLM Engine" width="100%" />

  <p><strong>Part of the <a href="https://github.com/cmarin78/helios-lang">Helios Ecosystem</a> · 100% Pure Helios (<code>.hl</code>) + Vulkan SPIR-V local LLM inference.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/language-Pure%20Helios%20(.hl)-FFB703?style=for-the-badge" alt="Pure Helios" />
    <img src="https://img.shields.io/badge/vs%20CUDA%2012.8-up%20to%202.94×%20faster-10B981?style=for-the-badge" alt="Speed vs CUDA" />
    <img src="https://img.shields.io/badge/context-64k%20Q8__0%20KV-00F5D4?style=for-the-badge" alt="64k Context" />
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

## `32k` / `64k` Long-Context (`Q8_0` KV Cache)

<p align="center">
  <img src="assets/bench_long_context_q8.svg" alt="32k and 64k Long-Context Q8_0 KV Cache" width="100%" />
</p>

Vectorized `uvec4` `q8_0` KV cache (`−43.75%` VRAM vs `f16`) + `batch=64` prefill lets **`Qwen2.5-14B` run a full `65,536`-token (`64k`) context on a single 16 GB RTX 4060 Ti** — and **beats `f16` at `32k`**:

| Model | Context | KV VRAM (`q8_0`) | Prefill (`tok/s`) | Decode (`tok/s`) | `NEEDLE` Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`Qwen2.5-7B`** | `32k` | **`1,009 MiB`** (`−43.8%`) | **`188.09`** *(vs `145.2` `f16`)* | **`37.88`** *(vs `34.0` `f16`)* | `"velvet glacier"` |
| **`Qwen2.5-7B`** | `64k` | **`2,018 MiB`** | **`103.68`** | **`28.18`** | `"velvet glacier"` |
| **`Qwen2.5-14B`** | `32k` | **`3,461 MiB`** (`−43.8%`) | **`66.01`** *(vs `59.1` `f16`)* | **`14.88`** *(vs `13.6` `f16`)* | `"velvet glacier"` |
| **`Qwen2.5-14B`** | `64k` | **`6,919 MiB`** *(fits 16 GB!)* | **`36.18`** | **`9.84`** | `"velvet glacier"` |
| **`Qwen3.5-9B`** | `64k` (`f16`) | **`2,050 MiB`** *(hybrid)* | `24.76` | `10.46` | `"velvet glacier"` |

---

## Supported Architectures

| Architecture | Tested Models | Key Features |
| :--- | :--- | :--- |
| **`qwen2`** | `0.5B`, `1.5B`, `3B`, `7B`, `14B` | Fused QKV/FFN, dual-GPU speculative, Prompt Lookup (`--lookup`), `f32`/`f16`/`q8_0` KV, *StreamingLLM*, `64k` |
| **`qwen3moe`** | `Qwen3-30B-A3B-Instruct-2507` | `128` experts / `8` active, dual-GPU `40/8` split + keepalive overlap (`80.7 tok/s` `DPM auto`) |
| **`qwen35`** | `Qwen3.5-9B` | Hybrid Gated DeltaNet + `Q5_K`, `enable_thinking: false`, `64k f16` (`2,050 MiB`) |
| **`gemma4` (dense & MoE)** | `gemma-4-12b-it`, `gemma-4-26B-A4B-it` | SWA `1024`, tied `V=K` global layers, GeGLU, `Q5_1` MoE experts, dual-GPU split (`52.65 tok/s` `DPM high`) |

---

## Build & Run

```bash
# Type-check & build (requires Helios toolchain v4.16.1+ with 16,384 handles & respond_stream_*)
HELIOS_GPU_BACKEND=vulkan helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan helios check hl/server.hl
HELIOS_GPU_BACKEND=vulkan helios build hl/runner.hl -o target/hl-runner
HELIOS_GPU_BACKEND=vulkan helios build hl/server.hl -o target/hl-server

# Resident Chat UI + OpenAI API (Qwen2.5-7B + 0.5B dual-GPU, 150-171 tok/s, real SSE streaming)
HELIOS_GPU_BACKEND=vulkan HELIOS_HTTP_ALLOW_LIVE=1 ./target/hl-server \
  --model /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --draft /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --device 0 --draft-device 1 --draft-k 6 \
  --kv-dtype f16 --ctx 16384 --max-tokens 8192 --port 18090

# Qwen3-30B-A3B MoE dual-GPU split (80.7 tok/s auto DPM, best quality + speed)
HELIOS_GPU_BACKEND=vulkan HELIOS_HTTP_ALLOW_LIVE=1 ./target/hl-server \
  --model /path/to/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --device 0 --split-device 1 \
  --kv-dtype f16 --ctx 16384 --max-tokens 8192 --port 18090

# Single-GPU Qwen2.5-14B with Prompt Lookup (--lookup, 0 draft model, lossless)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-14B-Instruct-Q4_K_M.gguf \
  --lookup --lookup-k 6 --kv-dtype q8_0 --ctx 65536 --prompt NEEDLE --max-tokens 32

# gemma-4-26B-A4B MoE dual-GPU split (CLI runner)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --device 0 --split-device 1 --prompt P1 --max-tokens 64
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
