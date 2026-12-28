<div align="center">
  <img src="assets/logo.svg" alt="helios-infer logo" width="140" />

  <h1>helios-infer</h1>

  <p><strong>A 1.55 MiB, zero-dependency, pure-Rust + Vulkan (<code>dlopen</code>) local LLM inference engine.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/dependencies-0%20Cargo%20%7C%200%20C%20%7C%200%20CUDA-brightgreen" alt="Zero Dependencies" />
    <img src="https://img.shields.io/badge/binary-1.55%20MiB%20stripped-00D4FF" alt="Binary Size" />
    <img src="https://img.shields.io/badge/GPU-Vulkan%20dlopen%20(NVIDIA%20%2B%20AMD)-FF9F1C" alt="Vulkan Multi-GPU" />
    <img src="https://img.shields.io/badge/tests-100%20passing-brightgreen" alt="Tests" />
    <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License" />
  </p>
</div>

---

> **Thesis:** Autoregressive LLM decoding is **memory-bandwidth bound**. Rather than shipping a 1 GB C++/CUDA runtime to carry a heavier whale, `helios-infer` shrinks the whale's appetite: **low-bit quantization (`Q4_K`/`Q6_K`/`Q8_0`), byte-identical prefix caching, bounded paged KV arenas, fused Vulkan compute shaders, and async cross-vendor speculative decoding** — all inside a **single 1.55 MiB stripped binary** with **zero Cargo crates, zero CUDA, zero ROCm, and zero OpenSSL**.

---

## Verified Benchmarks

Measured on a single workstation (**NVIDIA GeForce RTX 4060 Ti 16 GB** + **AMD Radeon RX 6700 XT 12 GB (RADV NAVI22)** + **AMD Ryzen 9 9950X**), `temp = 0.0`, `ctx = 4096`, `64` generated tokens, byte-identical greedy SHA-256 across solo, single-GPU spec, and multi-GPU spec.

| Configuration | `tok/s` | vs. `llama.cpp` CUDA (`b12284`) | Runtime Closure |
| :--- | ---: | ---: | ---: |
| `llama.cpp` CUDA — `Qwen2.5-14B Q4_K_M` solo | `30.03 / 30.09` | `1.00×` (baseline) | **`1,058.18 MiB`** |
| `helios-infer` Vulkan — `14B Q4_K_M` solo (4060 Ti) | **`29.83 / 29.78`** | `0.99×` (`99.3%` of CUDA) | **`1.55 MiB`** |
| `helios-infer` Vulkan — `14B Q4_K_M` spec `k=4` (single 4060 Ti) | **`65.09 / 67.64`** | **`2.17× / 2.25×`** | **`1.55 MiB`** |
| **`helios-infer` Vulkan — `14B Q4_K_M` async multi-GPU (`4060 Ti` + `RX 6700 XT`)** | **`68.29 / 73.49`** | **`2.27× / 2.44×`** | **`1.55 MiB`** |
| `helios-infer` Vulkan — `7B Q4_K_M` spec `k=4 / k=6` (`P2`) | **`102.79 / 110.95`** | — | **`1.55 MiB`** |
| `helios-infer` Vulkan — `0.5B Q8_0` solo (RX 6700 XT / 4060 Ti) | **`390.06 / 366.80`** | `5.77×` vs CPU (`67.58`) | **`1.55 MiB`** |

### Additional Verified Highlights
- **Prefix Cache (`94%–95.6%` token hit rate):** `19.0×–21.4×` faster steady TTFT vs. cold prefill.
- **Paged KV Arena (`f32` / `f16` / `Q8_0`):** `0` heap allocations inside decode; `Q8_0` cuts KV arena by `3.76×`.
- **Zero-dependency footprint:** `ldd` links only `libc`, `libm`, and `libgcc_s`. `libvulkan.so.1` is loaded dynamically via `dlopen`.
- **Live HTTP multi-GPU smoke test:** `POST /completion` sustained **`73.48 tok/s`** (`gamma = 0.701`, `catchup_ms = 0`).

---

## Features

- **Pure-Rust GGUF v3 Loader:** zero-copy read-only `mmap` (`O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK`), fail-closed validation on truncated/corrupt/overflowing inputs.
- **Quantized Compute (no `f64` in hot paths):**
  - CPU scalar + AVX2 kernels (`Q8_0`, `Q4_K`, `Q6_K`) + experimental `1.58-bit` base-3 ternary prototype (`src/ternary.rs`).
  - Dynamic Vulkan SPIR-V compute shaders (`dlopen("libvulkan.so.1")`), all validated with `spirv-val --target-env vulkan1.0`.
  - Fused single-token `RMSNorm + QKV + RoPE + KV store` and `RMSNorm + gate + up + SwiGLU` (cuts `14B` barriers from `432` to `240` per layer).
  - Vendor-aware `Q8_0` `SPLIT` specialization for AMD RDNA2 (`RADV`).
- **Heterogeneous Multi-GPU Speculative Decoding:** run `main` on NVIDIA and `draft` on AMD simultaneously with async lookahead overlap (`std::thread::scope` + `mpsc`), rollback on rejection, and exact greedy equivalence.
- **Drop-in Local Server (`serve`) & Zero-Network `stdio` Mode:**
  - `GET /health`, `GET /v1/models`, `GET /stats`
  - `POST /completion` (`llama.cpp`-compatible + SSE `stream: true`)
  - `POST /v1/completions` (OpenAI-compatible + SSE)
  - `POST /v1/chat/completions` (Qwen2.5 ChatML special tokens + speculative + SSE)
  - Loopback default (`127.0.0.1`), fail-closed limits (`16 KiB` headers, `4 MiB` body, JSON depth `32`, `max_tokens <= ctx_limit`).
  - `stdio` JSONL mode opens **zero TCP sockets** on CPU for sandboxed sidecar execution.
- **In-process WFQ `ThroughputDispatcher`:** virtual-clock fair scheduling across heterogeneous GPU/CPU slots.

---

## Build

Requires Rust `1.98.0` (pinned in `rust-toolchain.toml`). No external crates, Vulkan SDK, CUDA, or ROCm required to build.

```bash
cargo build --release
```

Output binary: `target/release/helios-infer` (`~1.55 MiB` stripped).

---

## Quick Start

### 1. List Vulkan devices
```bash
./target/release/helios-infer devices
```

### 2. Run greedy generation (single GPU)
```bash
./target/release/helios-infer generate /path/to/Qwen2.5-14B-Instruct-Q4_K_M.gguf \
  --device vulkan \
  --prompt "The capital of France is" \
  --max-tokens 64 --temp 0
```

### 3. Heterogeneous Multi-GPU Server (NVIDIA main + AMD draft, OpenAI/`llama.cpp`-compatible)
```bash
./target/release/helios-infer serve /path/to/Qwen2.5-14B-Instruct-Q4_K_M.gguf \
  --device vulkan --gpu-device 0 \
  --draft-model /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --draft-device vulkan --draft-gpu 1 --draft-k 4 \
  --ctx-limit 4096 --host 127.0.0.1 --port 8081
```

### 4. Zero-Network `stdio` JSONL Mode
```bash
echo '{"id":"1","prompt":"The capital of France is","max_tokens":16,"temperature":0}' | \
  ./target/release/helios-infer stdio /path/to/qwen2.5-0.5b-instruct-q8_0.gguf --device cpu
```

### 5. Ternary `1.58-bit` Microbenchmark (experimental)
```bash
./target/release/helios-infer bench-ternary --runs 3
```

---

## Architecture Overview

```text
src/
├── error.rs           # Fail-closed structured InferError types
├── mmap.rs            # Read-only O_NOFOLLOW mmap wrapper (libc extern only)
├── gguf.rs            # Strict GGUF v3 header/metadata/tensor parser
├── quant.rs           # Q8_0 / Q4_K / Q6_K CPU kernels (scalar + AVX2)
├── ternary.rs         # Experimental 1.58-bit base-3 packed add/sub prototype
├── tokenizer.rs       # Embedded GGUF BPE tokenizer
├── kv_arena.rs        # Pre-allocated paged KV arena (f32 / f16 / Q8_0)
├── prefix_cache.rs    # Immutable pinned prefix slot + LRU eviction
├── model.rs           # Qwen2.5 / Llama decoder (RMSNorm, RoPE, GQA, SwiGLU)
├── sampler.rs         # Greedy + deterministic seeded sampler
├── speculative.rs     # Speculative Draft/Verify + async multi-GPU overlap
├── dispatcher.rs      # In-process WFQ ThroughputDispatcher
├── json.rs            # Strict zero-dep JSON parser & serializer
├── server.rs          # HTTP/1.1 OpenAI/llama.cpp server + stdio JSONL loop
└── vulkan/            # Dynamic libvulkan.so.1 loader + persistent SPIR-V engine
shaders/               # GLSL compute shaders + validated SPIR-V binaries
```

---

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

Current status: **`100 passed, 0 failed`**, `15/15` SPIR-V shaders validated against `--target-env vulkan1.0`.

---

## Non-Goals & Honest Notes

- **Model scope:** targets the Qwen2.5 / Llama decoder family (`Q8_0`, `Q4_K`, `Q6_K`, `F32` tensors).
- **Ternary prototype (`src/ternary.rs`):** achieves `0.2109 B/weight`, but CPU base-3 unpacking is compute-bound (`1.6 GB/s` AVX2 vs. `23.1 GB/s` `Q8_0`). Future fast ternary work should target 2-bit SIMD/LUT or GPU bit-sliced layouts.
- **No training / LoRA:** inference only.

---

## License

MIT — see [`LICENSE`](LICENSE).
