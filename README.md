<div align="center">
  <img src="assets/banner.svg" alt="Helios Infernus — 976 KiB Pure-Helios LLM Engine" width="100%" />

  <p><strong>Part of the <a href="https://github.com/cmarin78/helios-lang">Helios Ecosystem</a> · Pure Helios (<code>.hl</code>) + Vulkan SPIR-V local LLM inference.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/language-Pure%20Helios%20(.hl)-FFB703" alt="Pure Helios" />
    <img src="https://img.shields.io/badge/binary-1.25%20MiB-00F5D4" alt="Binary Size" />
    <img src="https://img.shields.io/badge/dependencies-0%20C%20%7C%200%20CUDA%20%7C%200%20ROCm-brightgreen" alt="Zero Dependencies" />
    <img src="https://img.shields.io/badge/GPU-Vulkan%20SPIR--V-FF9F1C" alt="Vulkan" />
    <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License" />
  </p>
</div>

---

> **Thesis:** Autoregressive LLM decoding is **memory-bandwidth bound**. Instead of shipping a 1–8.8 GB C++/Python/CUDA runtime to carry a heavier whale, `helios-infernus` runs **directly in pure Helios (`.hl`)** with zero-copy `std::bytes::from_mmap` (`64 GiB`), strided repack (`repack_strided`), in-place VRAM updates (`buffer_write_bytes`), a single replayable Vulkan command buffer (`cmd_*`), on-GPU `argmax` (`4 B` readback), **batched speculative draft/verify**, and **thread-free async dual-GPU overlap (`cmd_submit`/`cmd_wait`)** — all compiled to a **single 1,308,160 B (`1.25 MiB`) native binary** with **zero C, zero CUDA, and zero ROCm dependencies**.

> **History note:** The earlier pure-Rust prototype (with HTTP/stdio server, speculative decoding, and NVIDIA+AMD multi-GPU async overlap hitting `73.49 tok/s` on `14B` and `110.95 tok/s` on `7B`) is permanently archived at git tag [`v0.1-rust`](../../tree/v0.1-rust). `main` is **100% pure Helios (`.hl`) + GLSL/SPIR-V shaders**.

---

## Verified Benchmarks (RTX 4060 Ti 16 GB, Single Process, Greedy)

Measured on **NVIDIA GeForce RTX 4060 Ti (16 GB)**, `temp = 0.0`, byte-identical greedy output across solo and speculative runs:

| Engine | `0.5B Q8_0` | `7B Q4_K_M` solo | `7B Q4_K_M` spec (`0.5B` draft) | `14B Q4_K_M` solo | `14B Q4_K_M` spec (`0.5B` draft) | Binary / Runtime Closure |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`helios-infernus` (Pure Helios `.hl`)** | **`400.00 tok/s`** | `56.14–57.66 tok/s` | **`100.0–160.00 tok/s`** *(dual-GPU P2 `k=6`)* | **`29.77–32.00 tok/s`** | **`86.49–87.67 tok/s`** *(dual-GPU P1 `k=6`)* | **`1,308,160 B` (`1.25 MiB`)** |
| `llama.cpp` CUDA (`b12284`) | `67.58` (CPU) | — | — | `30.03 tok/s` | — | `1,058.18 MiB` |
| `vLLM 0.36.0` (`torch 2.14+cu130`) | *(timed out > 240s startup)* | — | — | *(rejects bare `.gguf`)* | — | `8,800 MiB` (`8.8 GB`) |
| Archived `v0.1-rust` (`LLVM`) | `389.27 tok/s` | `60.66 tok/s` | `110.95 tok/s` (multi-GPU) | `31.43 tok/s` | `73.49 tok/s` (multi-GPU) | `1,627,672 B` (`1.55 MiB`) |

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

### Long-Context Sweep (RTX 4060 Ti, `f32` KV, `max_tokens = 64`, `temp = 0`, Honest Bottleneck View)

Measured with `--prompt P1 --prompt-len <N> --no-print-prompt` using chunked batched prefill (`batch <= 16`). Note that `gamma = 1.0` in the `14B` speculative row reflects the cyclic repeated `P1` prompt.

| Model | `512` tok (prefill / decode) | `2048` tok (prefill / decode) | `4096` tok (prefill / decode) | `8192` tok (prefill / decode) | `8192` KV VRAM (`f32`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0.5B Q8_0` | `2048.0 / 246.2 tok/s` | `1365.3 / 125.5 tok/s` | `930.9 / 73.6 tok/s` | `563.0 / 40.8 tok/s` | `193.9 MiB` |
| `7B Q4_K_M` | `336.8 / 51.2 tok/s` | `240.4 / 38.6 tok/s` | `168.4 / 29.2 tok/s` | `105.9 / 19.6 tok/s` | `904.8 MiB` |
| `14B Q4_K_M` | `167.9 / 26.5 tok/s` | `118.5 / 19.8 tok/s` | `83.4 / 14.7 tok/s` | `53.3 / 9.7 tok/s` | `3,102.0 MiB` |
| `14B Q4_K_M` + spec `k=6` | — | — | `76.4 / 28.4 tok/s` *(cyclic P1)* | — | `1,566.0 MiB` (`4k`) |

> **Long-context gains & next lever:** Online-softmax `softmax_attn_static` (Phase 7) lifted `0.5B` by **`+8.3%` (`512`) → `+24.6%` (`8192`: `40.8 → 50.8 tok/s`)** and `7B` by `+0.8%..+2.2%`. Remaining bottleneck: **GQA KV amplification** — dispatching `[n_head, 1, 1]` makes `7×` (`0.5B`/`7B`) or `5×` (`14B`) query heads re-read identical K/V rows (`~16 GiB/tok` redundant reads on `14B @ 8k`). Next target: GQA-grouped attention (`[n_head_kv, 1, 1]`) + `f16`/`Q8_0` KV cache.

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

# Compile native binary (~1.25 MiB)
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

All `.spv` shaders pass `spirv-val --target-env vulkan1.0`. The runner passes `helios check` with `77 functions, 0 diagnostics` under `with sys, fs`.

---

## License

MIT — see [`LICENSE`](LICENSE).
