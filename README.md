<div align="center">
  <img src="assets/banner.svg" alt="Helios Infernus — 976 KiB Pure-Helios LLM Engine" width="100%" />

  <p><strong>Part of the <a href="https://github.com/cmarin78/helios-lang">Helios Ecosystem</a> · Pure Helios (<code>.hl</code>) + Vulkan SPIR-V local LLM inference.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/language-Pure%20Helios%20(.hl)-FFB703" alt="Pure Helios" />
    <img src="https://img.shields.io/badge/binary-976%20KiB%20(%3C%201%20MB)-00F5D4" alt="Binary Size" />
    <img src="https://img.shields.io/badge/dependencies-0%20C%20%7C%200%20CUDA%20%7C%200%20ROCm-brightgreen" alt="Zero Dependencies" />
    <img src="https://img.shields.io/badge/GPU-Vulkan%20SPIR--V-FF9F1C" alt="Vulkan" />
    <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License" />
  </p>
</div>

---

> **Thesis:** Autoregressive LLM decoding is **memory-bandwidth bound**. Instead of shipping a 1–8.8 GB C++/Python/CUDA runtime to carry a heavier whale, `helios-infernus` runs **directly in pure Helios (`.hl`)** with zero-copy `std::bytes::from_mmap` (`64 GiB`), strided repack (`repack_strided`), in-place VRAM updates (`buffer_write_bytes`), a single replayable Vulkan command buffer (`cmd_*`), and on-GPU `argmax` (`4 B` readback) — all compiled to a **single 999,760 B (`976 KiB`) native binary** with **zero C, zero CUDA, and zero ROCm dependencies**.

> **History note:** The earlier pure-Rust prototype (with HTTP/stdio server, speculative decoding, and NVIDIA+AMD multi-GPU async overlap hitting `73.49 tok/s` on `14B` and `110.95 tok/s` on `7B`) is permanently archived at git tag [`v0.1-rust`](../../tree/v0.1-rust). `main` is **100% pure Helios (`.hl`) + GLSL/SPIR-V shaders**.

---

## Verified Benchmarks (RTX 4060 Ti 16 GB, Single Process, Greedy)

Measured on **NVIDIA GeForce RTX 4060 Ti (16 GB)**, `temp = 0.0`, `"The capital of France is"` (5 prompt tokens, 16 generated tokens, byte-identical greedy output across all engines):

| Engine | `0.5B Q8_0` | `7B Q4_K_M` | `14B Q4_K_M` solo | Binary / Runtime Closure |
| :--- | ---: | ---: | ---: | ---: |
| **`helios-infernus` (Pure Helios `.hl`)** | **`400.00 tok/s`** | **`59.26 tok/s`** | **`31.37–32.00 tok/s`** | **`999,760 B` (`976 KiB`)** |
| `llama.cpp` CUDA (`b12284`) | `67.58` (CPU) | — | `30.03 tok/s` | `1,058.18 MiB` |
| `vLLM 0.36.0` (`torch 2.14+cu130`) | *(timed out > 240s startup)* | — | *(rejects bare `.gguf`)* | `8,800 MiB` (`8.8 GB`) |
| Archived `v0.1-rust` (`LLVM`) | `389.27 tok/s` | `60.66 tok/s` | `31.43 tok/s` | `1,627,672 B` (`1.55 MiB`) |

### Key Numbers
- **Single-process `14B Q4_K_M`:** beats `llama.cpp` CUDA (`30.03 tok/s`) by **+4.5% to +6.6%** in a **`< 1 MB` pure-Helios binary**.
- **Load time (`0.5B Q8_0`):** **`810–840 ms`** end-to-end (parallel `Q8_0` repack via `std::parallel::for_range` + shader warmup).
- **1 replayable command buffer (`replayable_forward_cmds: 1`)** per forward pass + **`4 B` GPU argmax readback** (`hl/argmax.spv`).
- **Exact greedy output:**
  - `0.5B`: `" Paris. It is the largest city in Europe and the second largest in the world"`
  - `7B`: `" Paris. It is located in the northern central part of the country, on the"`
  - `14B`: `" Paris. The capital of Spain is Madrid. The capital of Italy is Rome."`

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

# Compile native binary (~976 KiB)
helios build hl/runner.hl -o target/hl-runner

# Run Qwen2.5-0.5B-Instruct Q8_0 (400 tok/s)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/qwen2.5-0.5b-instruct-q8_0.gguf

# Run Qwen2.5-7B-Instruct Q4_K_M (59.3 tok/s)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf

# Run Qwen2.5-14B-Instruct Q4_K_M (31.4-32.0 tok/s)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-14B-Instruct-Q4_K_M.gguf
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

All `.spv` shaders pass `spirv-val --target-env vulkan1.0`. The runner passes `helios check` with `51 functions, 0 diagnostics` under `with sys, fs`.

---

## License

MIT — see [`LICENSE`](LICENSE).
