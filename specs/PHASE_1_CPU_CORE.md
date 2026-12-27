# Phase 1 Spec — Zero-Dep GGUF Loader + CPU Quantized Inference (`Q8_0` → `Q4_K`)

**Division:** `[CORE-RND]`
**Branch:** `feat/phase1-cpu-core`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase1`
**Target Model (correctness & speed gate):** `qwen2.5-0.5b-instruct-q8_0.gguf` (`645M`)

## 1. Objective

Build the standalone pure-Rust `helios-infer` binary (`0` external C deps, `libc` only for `mmap`/`O_NOFOLLOW` if needed) that loads a GGUF v3 Qwen2.5/Llama model via zero-copy read-only `mmap`, tokenizes text with a minimal BPE tokenizer, executes the decoder forward pass with `Q8_0` (and `Q4_K` block support) dequantization directly in registers, and produces coherent greedy output matching `llama-server` on the same prompt.

## 2. Architecture & Crate Layout

```
helios-infer/
├── Cargo.toml            # workspace or single crate, 0 C deps
├── rust-toolchain.toml   # pinned 1.98.0
└── src/
    ├── main.rs           # CLI: info, tokenize, generate, bench
    ├── lib.rs            # public library API (Result<T, InferError>)
    ├── error.rs          # structured fail-closed errors
    ├── mmap.rs           # read-only O_NOFOLLOW mmap wrapper
    ├── gguf.rs           # GGUF v3 metadata + tensor table parser
    ├── quant.rs          # Q8_0, Q4_K, f16 block structs & dot products (scalar + AVX2/AVX-512)
    ├── tokenizer.rs      # minimal GGUF-embedded BPE tokenizer
    ├── model.rs          # Qwen2.5 / Llama decoder (RMSNorm, RoPE, GQA, SwiGLU)
    └── sampler.rs        # greedy + deterministic seeded sampling
```

## 3. Hard Constraints

1. **Zero C library dependencies:** no `llama-cpp-sys`, no `openssl`, no `blas`, no `cuda`.
2. **No `f64` in the hot path:** activations in `f32`, weights remain quantized (`Q8_0`/`Q4_K`) in `mmap` and are never fully dequantized into heap RAM.
3. **Fail-closed parsing:** truncated files, bad magic/version, overflowing tensor offsets, or unsupported quant types return `Err(InferError::...)` with zero `panic` / `unwrap` on input data.
4. **Read-only confinement:** open weight files with `O_NOFOLLOW` and `PROT_READ` (`mmap.rs` pattern reused from `sourcelang/runtime/helios-rt/src/mmap.rs`).
5. **Footprint ceiling:** stripped release binary target `< 2 MB`.

## 4. Verification & Exit Gate

- Unit tests:
  - GGUF header/metadata parsing (valid synthetic buffer + truncated/corrupt/overflowing adverse cases).
  - `Q8_0` and `Q4_K` dot product numerical accuracy vs. scalar `f32` reference (`max abs diff < 1e-3`).
  - `RMSNorm`, `RoPE`, `SwiGLU`, and `softmax` unit tests.
  - Tokenizer roundtrip test against `qwen2.5-0.5b-instruct-q8_0.gguf`.
- E2E test:
  - `target/release/helios-infer info <model.gguf>` prints architecture, layers, heads, ctx, tensor count.
  - `target/release/helios-infer generate <model.gguf> --prompt "The capital of France is" --max-tokens 16 --temp 0` produces coherent output (`Paris...`).
- Quality gates: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`.
- Report stripped binary size, cold-start, `Max RSS`, and `tok/s` vs. `benches/baseline_llama_cpp.json`.
