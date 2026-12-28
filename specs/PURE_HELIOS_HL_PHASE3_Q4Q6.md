# Pure Helios (`.hl`) Phase 3 Spec — `Q4_K` + `Q6_K` (`7B` & `14B Q4_K_M` Native)

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/pure-helios-hl-q4q6`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-q4q6`
**Compiler / Runtime:** `~/.helios/bin/helios` (`v4.15.0`, commit `b338eee2`)
**Target Models (read-only):**
- `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`4.4 GiB`, `F32=141, Q4_K=169, Q6_K=29`)
- `Qwen2.5-14B-Instruct-Q4_K_M.gguf` (`8.4 GiB`, `F32=241, Q4_K=289, Q6_K=49`)
- Regression guard: `qwen2.5-0.5b-instruct-q8_0.gguf` (`645 MiB`, `400–404 tok/s`, `819 KiB`)

**Shaders (read-only reuse):**
- `shaders/{q4_k_matvec,q4_k_qkv,q4_k_ffn,q6_k_matvec,q8_0_matvec,q8_0_qkv,q8_0_ffn,rmsnorm,rope,swiglu,softmax_attn_static}.spv`
- `hl/argmax.spv`

## 1. Objective

Extend the **`819 KiB` pure-Helios (`.hl`)** runner (`400–404 tok/s` on `0.5B Q8_0`) to load and run **`Q4_K` (GGML type 12)** and **`Q6_K` (GGML type 14)** quantized models natively on Vulkan (`RTX 4060 Ti`), supporting **`Qwen2.5-7B-Instruct-Q4_K_M`** and **`Qwen2.5-14B-Instruct-Q4_K_M`** end-to-end with byte-identical greedy output vs. `helios-infer` Rust (`29.83 tok/s` solo `14B`, `57.02 tok/s` solo `7B`) and `llama.cpp` CUDA (`30.03 tok/s` solo `14B`).

## 2. Requirements

1. **`Q4_K` compact planar repack (`144 B/block`) + `uvec4` meta layout** matching `shaders/q4_k_{matvec,qkv,ffn}.spv` (using `std::bytes::repack_strided` + `write_u32_le`).
2. **`Q6_K` word-aligned repack (`210 → 212 B/block`)** matching `shaders/q6_k_matvec.spv` (using `std::bytes::repack_strided`).
3. **Mixed `Q4_K` + `Q6_K` layer dispatch** (Qwen2.5 `Q4_K_M` uses `Q6_K` on `v_proj` / `ffn_down` / `output.weight` depending on layer — mirror `src/vulkan/kernels.rs` exact binding/push-constant rules).
4. **CLI / model path argument** (or clean support for `0.5B Q8_0`, `7B Q4_K_M`, and `14B Q4_K_M` without breaking `0.5B` default!).
5. **Single persistent `params` buffer + `buffer_write_bytes` + single replayable `cmd_*` + GPU `hl/argmax.spv` (`4 B` readback)** preserved for `Q4_K`/`Q6_K` too!
6. **Zero regression on `0.5B Q8_0`** (`400+ tok/s`, byte-identical output).

## 3. Hard Constraints

- Strictly inside `hl/` (`hl/gguf.hl`, `hl/push.hl`, `hl/runner.hl`, `hl/README.md`). Zero changes to `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang`, or `light-reasoning`.
- Effect signature strictly `with sys, fs`.
- Clean up `hl/.helios` before reporting `git status`. Never commit or push.
- Binary size target: **`< 1.2 MB` stripped**.

## 4. Exit Gate

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` PASS (`0 diagnostics`).
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` PASS.
- Live RTX 4060 Ti E2E runs (`"The capital of France is"`, 16–64 tokens, greedy) on:
  - **`qwen2.5-0.5b-instruct-q8_0.gguf`** (no regression vs. `400 tok/s`).
  - **`Qwen2.5-7B-Instruct-Q4_K_M.gguf`** (compare `tok/s`, `load_ms`, binary size vs. Rust `57.02 tok/s`).
  - **`Qwen2.5-14B-Instruct-Q4_K_M.gguf`** (compare `tok/s`, `load_ms`, binary size vs. Rust `29.83 tok/s` & `llama.cpp` CUDA `30.03 tok/s`!).
- Confirm **byte-identical greedy output** vs. `helios-infer` Rust on all 3 models.
