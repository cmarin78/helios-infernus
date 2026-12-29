<div align="center">
  <img src="assets/banner.svg" alt="Helios Infernus — 976 KiB Pure-Helios LLM Engine" width="100%" />

  <p><strong>Part of the <a href="https://github.com/cmarin78/helios-lang">Helios Ecosystem</a> · Pure Helios (<code>.hl</code>) + Vulkan SPIR-V local LLM inference.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/language-Pure%20Helios%20(.hl)-FFB703" alt="Pure Helios" />
    <img src="https://img.shields.io/badge/binary-2.37%20MiB-00F5D4" alt="Binary Size" />
    <img src="https://img.shields.io/badge/dependencies-0%20C%20%7C%200%20CUDA%20%7C%200%20ROCm-brightgreen" alt="Zero Dependencies" />
    <img src="https://img.shields.io/badge/GPU-Vulkan%20SPIR--V-FF9F1C" alt="Vulkan" />
    <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License" />
  </p>
</div>

---

> **Thesis:** Autoregressive LLM decoding is **memory-bandwidth bound**. Instead of shipping a 1–8.8 GB C++/Python/CUDA runtime to carry a heavier whale, `helios-infernus` runs **directly in pure Helios (`.hl`)** with zero-copy `std::bytes::from_mmap` (`64 GiB`), strided repack (`repack_strided`), in-place VRAM updates (`buffer_write_bytes`), a single replayable Vulkan command buffer (`cmd_*`), on-GPU `argmax` (`4 B` readback), **batched speculative draft/verify**, **thread-free async dual-GPU overlap (`cmd_submit`/`cmd_wait`)**, **GQA-grouped Split-K attention**, **`f16` KV + *StreamingLLM* (`O(1)` VRAM)**, and **`Qwen3-30B-A3B` MoE + dual-GPU layer split (`28 GB` VRAM)** — all compiled to a **single 2,480,344 B (`2.37 MiB`) native runner** with **zero C, zero CUDA, and zero ROCm dependencies**. Supports **4 architectures** (`qwen2`, `qwen3moe`, `qwen35` hybrid Gated DeltaNet, `gemma4` SWA + MQA) plus a **resident pure-Helios OpenAI-compatible HTTP server** (`hl/server.hl`, `0.98 MiB`, with **built-in Chat UI at `GET /`**, SSE, and `tool_calls`).

> **History note:** The earlier pure-Rust prototype (with HTTP/stdio server, speculative decoding, and NVIDIA+AMD multi-GPU async overlap hitting `73.49 tok/s` on `14B` and `110.95 tok/s` on `7B`) is permanently archived at git tag [`v0.1-rust`](../../tree/v0.1-rust). `main` is **100% pure Helios (`.hl`) + GLSL/SPIR-V shaders**.

---

## Verified Benchmarks (RTX 4060 Ti 16 GB, Single Process, Greedy)

Measured on **NVIDIA GeForce RTX 4060 Ti (16 GB)**, `temp = 0.0`, byte-identical greedy output across solo and speculative runs:

| Engine | `0.5B Q8_0` | `7B Q4_K_M` solo | `7B Q4_K_M` spec (`0.5B` draft) | `Qwen3.5-9B` (`qwen35` hybrid) | `14B Q4_K_M` solo | `14B Q4_K_M` spec (`0.5B` draft) | `Qwen3-30B-A3B` MoE (dual-GPU) | Binary / Runtime Closure |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`helios-infernus` (Pure Helios `.hl`)** | **`395.1–400.0 tok/s`** | `56.14–57.66 tok/s` | **`100.0–161.3 tok/s`** *(dual-GPU P2 `k=6`)* | **`47.4 tok/s`** *(`33.1` @ `8k`, `25.5` @ `16k`)* | **`29.77–32.00 tok/s`** | **`85.33–87.67 tok/s`** *(dual-GPU P1 `k=6`)* | **`50.4–59.3 tok/s`** (`auto`) / **`78.44 tok/s`** (`DPM high`, `17.28 GiB`) | **`2,283,176 B` (`2.18 MiB`)** |
| **`gemma-4-12b-it` (`gemma4`, `.hl`)** | — | — | — | **`33.6–33.8 tok/s`** *(`18.1` @ `8k`, `449.3 MiB` KV, `-71%` vs `14B`)* | — | — | — | *(same binary)* |
| `llama.cpp` CUDA (`b12284`) | `67.58` (CPU) | — | — | — | `30.03 tok/s` | — | — | `1,058.18 MiB` |
| `vLLM 0.36.0` (`torch 2.14+cu130`) | *(timed out > 240s startup)* | — | — | — | *(rejects bare `.gguf`)* | — | — | `8,800 MiB` (`8.8 GB`) |
| Archived `v0.1-rust` (`LLVM`) | `389.27 tok/s` | `60.66 tok/s` | `110.95 tok/s` (multi-GPU) | — | `31.43 tok/s` | `73.49 tok/s` (multi-GPU) | — | `1,627,672 B` (`1.55 MiB`) |

### Speculative Breakdown (64 tok, `temp = 0.0`, RTX 4060 Ti + RX 6700 XT, Audited Live)
- **`7B Q4_K_M` `P2` (`k=6`, dual-GPU):** `130.61` single → **`160.00 tok/s`** dual (**`+22.5%`**, `gamma = 0.7222`, `catchup = 0 ms`, `overlap = 240–280 ms`, exact ID parity).
- **`7B Q4_K_M` `P2` (`k=4`, dual-GPU):** `114.29` single → **`142.22 tok/s`** dual (**`+24.4%`**, exact ID parity).
- **`14B Q4_K_M` `P1` (`k=6`, dual-GPU):** `85.33` single → **`86.49–87.67 tok/s`** dual (`gamma = 0.7879`, `overlap = 440–460 ms`, exact ID parity — **`2.88–2.92×` `llama.cpp` CUDA**).
- **`14B Q4_K_M` `P2` (`k=6`, dual-GPU):** `72.73` single → **`78.05 tok/s`** dual (**`+7.3%`**, exact ID parity).

### Key Numbers
- **Single-process `14B Q4_K_M` solo:** matches/beats `llama.cpp` CUDA (`30.03 tok/s`) in a **`1.20 MiB` pure-Helios binary**; **2.84× faster** with batched speculative decoding.
- **Load time (`0.5B Q8_0`):** **`800 ms`** end-to-end (parallel `Q8_0` repack via `std::parallel::for_range` + shader warmup).
- **1 replayable command buffer (`replayable_forward_cmds: 1`)** per forward pass + **`4 B` GPU argmax readback** (`hl/argmax.spv`).
- **Exact greedy output (16 tok, `P1`):**
  - `0.5B`: `" Paris. It is the largest city in Europe and the second largest in the world"`
  - `7B`: `" Paris. It is located in the northern central part of the country, on the"`
  - `14B`: `" Paris. The capital of Spain is Madrid. The capital of Italy is Rome."`

### Long-Context Sweep (RTX 4060 Ti, `max_tokens = 64`, `temp = 0`, Phase 8 GQA Split-K + Phase 9 `f16` KV & *StreamingLLM*)

Measured with `--prompt P1 --prompt-len <N> --no-print-prompt`. Pair-major `f16` KV (`packHalf2x16`, core `vulkan1.0`, zero extensions) matches `f32` **64/64 exact** on `0.5B P2`, `7B P1/P2`, and `14B P1/P2` (`36/64` coherent continuation on `0.5B P1`).

| Model | `512` tok (`f16`) | `2048` tok (`f16`) | `4096` tok (`f16`) | `8192` tok (`f16`, KV VRAM) | `16384` tok (`f16`) | *StreamingLLM* `4+1024` @ `8k` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5B Q8_0` | `376.5 tok/s` | `336.8 tok/s` | `320.0 tok/s` | **`278.3 tok/s`** (`96.9 MiB`) | — | — |
| `7B Q4_K_M` | `56.6 tok/s` | `54.7 tok/s` | `52.5 tok/s` | **`48.9 tok/s`** (`452.4 MiB`) | — | **`56.1 tok/s`** (`56.2 MiB`) |
| `Qwen3.5-9B` (`qwen35` hybrid) | — | — | `39.0 tok/s` | **`33.1 tok/s`** (`258.5 MiB` KV + `48 MiB` SSM) | **`25.5 tok/s`** (`514.5 MiB` KV) | — |
| `gemma-4-12b-it` (`gemma4` SWA+MQA) | — | — | `22.1 tok/s` | **`18.1 tok/s`** (`449.3 MiB` KV) | — | — |
| `14B Q4_K_M` | `29.4 tok/s` | `27.7 tok/s` | `25.8 tok/s` | **`22.7 tok/s`** (`1,551.0 MiB`) | **`18.4 tok/s`** (`3,087 MiB`) | **`28.7 tok/s`** (`192.8 MiB`) |

> **Total long-context speedup vs Phase 6:** `0.5B @ 8k`: `40.8 →` **`278.3 tok/s` (`6.83×`)** · `7B @ 8k`: `19.6 →` **`48.9 tok/s` (`2.50×`)** · `14B @ 8k`: `9.7 →` **`22.7 tok/s` (`2.34×`)**. With *StreamingLLM* (`--kv-sinks 4 --kv-window 1024`), KV VRAM drops **`16×`** and decode stays within **`~1–2%`** of short-context speed!

### `Qwen3-30B-A3B` MoE (Dual-GPU `RTX 4060 Ti + RX 6700 XT`, Phase 11 Batched Prefill & Recall)

| Run (`--kv-dtype f16`, `L=30` auto) | Prefill (`ms` / `tok/s`) | Prefill Speedup vs Phase 10 | Decode (`tok/s`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `512` tok (`P1`) | `2,876 ms` / `178.1 tok/s` | **`6.39×`** | **`47.1 tok/s`** | `1.95×` decode vs Phase 10 |
| `2048` tok (`P1`) | `11,677 ms` / `175.4 tok/s` | **`7.25×`** | **`41.6 tok/s`** | `1.83×` decode vs Phase 10 |
| `4096` tok (`P1`) | `26,847 ms` / `152.6 tok/s` | **`5.76×`** | **`36.3 tok/s`** | `1.54×` decode vs Phase 10 |
| **`NEEDLE` `3083` tok** | `19,575 ms` / `157.5 tok/s` | — | **`42.0 tok/s`** | **Verbatim recall: `"velvet glacier"`** |

> **Instrumentation finding (Phase 12 — confirmed live with `DPM high`):** With RX 6700 XT locked to `power_dpm_force_performance_level=high`, `dev1` dropped from **`12.083 → 6.475 ms/tok`** (`dev0 = 6.159 ms/tok`, `xfer = 0.166 ms/tok`), lifting solo **`Qwen3-30B-A3B`** straight to **`78.44 tok/s`** (`decode_ms = 815.9 ms`, `load_ms = 26.8 s`) — **`2.61×` faster than `llama.cpp` CUDA runs dense `14B` (`30.03 tok/s`)**! Under default `auto` DPM, the `~6 ms` RTX idle gap drops `sclk` to `500 MHz` (`50.4–59.3 tok/s`).

> **Phase 15A batched prefill (`batch <= 16`):** `Qwen3.5-9B` (`qwen35`) jumped **`4.83×`** at `4k` (`97.1 → 20.1 s`), **`4.00×`** at `8k` (`213.1 → 53.2 s`), and **`5.14×`** on `NEEDLE 3072` (`71.4 → 13.9 s`, `222.1 tok/s`); `gemma-4-12b-it` (`gemma4`) jumped **`2.98×`** at `4k` (`164.3 → 55.1 s`), **`2.61×`** at `8k` (`372.9 → 142.6 s`), and **`3.13×`** on `NEEDLE 3072` (`118.4 → 37.8 s`). Both keep **100% verbatim `"velvet glacier"` recall** and zero decode regression.

> **Phase 16 Real-World Eval ([`benches/real_world_eval.py`](benches/real_world_eval.py), `Qwen2.5-7B-Instruct-Q4_K_M`, `f16` KV, `ctx=8192`, resident zero-cold-start):**
> - **Resident reuse:** **PASS** (`2nd request load_ms = 0`, `wall = 0.092 s`)
> - **Tool calling (`get_weather`):** **PASS** (`finish_reason: "tool_calls"`, exact JSON args, **`55.9 tok/s`**, `0.94 s`)
> - **Complex coding (animated HTML/CSS/JS site):** **PASS** (`582 tok`, `2,353 B`, `<canvas>` + animation, **`55.9 tok/s`**, `10.69 s`)
> - **Non-cyclic `4,794`-token recall:** **PASS** (`"KESTREL-7Q-1934, 7443"`, prefill **`314.8 tok/s`**, decode **`51.1 tok/s`**, `15.59 s`)
> - **Chat UI (`GET /`):** dark-theme single-file HTML (`6.7 KB`, zero external CDN, Copy + Preview HTML). *Note: `std::http::respond_async` currently buffers the SSE body until completion; once Helios adds `respond_stream`, the Unix-socket token events will flush incrementally.*

---

## Requirements

- [Helios](https://github.com/cmarin78/helios-lang) **`v4.15.0+`** (with `BYTES-004`, `GPU-008`, `GPU-009`, `MAX_PERSISTENT_BUFFER_BYTES = 32 GiB`, `MAX_SHADER_BINDINGS = 32`, `MAX_BYTES = 2 GiB`, and `&[Effect::Sys, Effect::Fs]` on Vulkan rules).
- A Vulkan 1.0+ runtime (`libvulkan.so.1`) — zero CUDA/ROCm/SDK link dependencies.

---

## Build & Run

Run from the repository root (shader paths resolve relative to `shaders/` and `hl/argmax.spv`):

```bash
# Type-check & effect-check (strict bidirectional 7-effect law: `with sys, fs`)
HELIOS_GPU_BACKEND=vulkan helios check hl/runner.hl

# Compile native runner (~2.37 MiB) and resident HTTP server (~0.98 MiB)
helios build hl/runner.hl -o target/hl-runner

# Run Qwen2.5-0.5B-Instruct Q8_0 solo (400 tok/s)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/qwen2.5-0.5b-instruct-q8_0.gguf

# Run Qwen2.5-7B-Instruct Q4_K_M with speculative decoding (98-128+ tok/s)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --draft /path/to/qwen2.5-0.5b-instruct-q8_0.gguf --draft-k 4 --prompt P1 --max-tokens 64

# Run Qwen2.5-14B-Instruct Q4_K_M with speculative decoding (85+ tok/s)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-14B-Instruct-Q4_K_M.gguf \
  --draft /path/to/qwen2.5-0.5b-instruct-q8_0.gguf --draft-k 6 --prompt P1 --max-tokens 64
```

---

## Repository Layout

```text
hl/
├── gguf.hl         # Pure-Helios GGUF v3 parser & vocab decoder (std::bytes::from_mmap + to_text)
├── push.hl         # Little-endian push-constant packer (std::bytes::write_u32_le)
├── runner.hl       # Single-process Vulkan inference runner (Q8_0, Q4_K, Q6_K, mixed layers)
├── argmax.comp     # On-GPU IEEE-754 ordered greedy argmax shader
├── argmax.spv      # Validated SPIR-V binary (4-byte readback)
└── README.md       # Detailed per-phase Helios benchmarks & notes
shaders/            # Validated GLSL/SPIR-V compute shaders (Q8_0, Q4_K, Q6_K, fused QKV/FFN, RMSNorm, RoPE, SwiGLU, Attention)
benches/            # Baseline prompts & llama.cpp reference measurements
specs/              # Design specs across all phases
prompts/            # Scoped worker prompts
assets/logo.svg     # Vector logo
```

---

## Verification

All `.spv` shaders pass `spirv-val --target-env vulkan1.0`. The runner passes `helios check` with `163 functions, 0 diagnostics` under `with sys, fs`, and `hl/server.hl` passes with `34 functions, 0 diagnostics`.

---

## License

MIT — see [`LICENSE`](LICENSE).
