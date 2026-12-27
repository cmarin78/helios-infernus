# Phase 6 Spec — Vulkan Solo Bandwidth Ceiling + `1.58-bit` Ternary Exploration

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/phase6-bandwidth-ternary`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase6`
**Depends on:** Phase 5 merged (`a4e53dd`) + verified A/B `14B` CUDA benchmark (`main` `6d87c54`)

## 1. Verified Baseline to Beat (RTX 4060 Ti, `14B Q4_K_M`, 64 tok, `temp=0`)

| Engine | P1 Solo `tok/s` | P2 Solo `tok/s` | P1 Prefill (5 tok) | P2 Prefill (13 tok) | P1 Spec `tok/s` | P2 Spec `tok/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` CUDA (`b12284`) | `30.03` | `30.09` | `41.84 ms` | `56.98 ms` | — | — |
| `helios-infer` Vulkan (`a4e53dd`) | **`20.82`** | **`20.79`** | **`68.43 ms`** | **`128.13 ms`** | **`43.29`** | **`45.26`** |

## 2. Objective (Two Bounded Tracks)

### Track A — Close the Solo Vulkan Gap vs. `llama.cpp` CUDA (`20.82 → 28–30+ tok/s`)
Attack the real measured bottleneck on `14B Q4_K_M` solo decode & short prefill:
- Profile/measure per-op time breakdown on `14B` (`Q4_K` matvec, `Q6_K` matvec, `RMSNorm`, `RoPE`, `SwiGLU`, `attn`, command-buffer submit/fence sync overhead).
- Apply high-ROI wins inside `shaders/` + `src/vulkan/kernels.rs`:
  - Reduce per-layer / per-token CPU-GPU synchronization or fuse adjacent ops where clean (e.g., `QKV` or `gate+up` dispatch batching, fewer pipeline barriers, eliminating redundant staging copies).
  - Tune `Q4_K`/`Q6_K` workgroup geometry & vectorized loads (`uvec4`/`uint4`) for RTX 4060 Ti memory bandwidth.
  - Check prefill overhead on short prompts (`5` / `13` tokens: `68.43 → < 45 ms`, `128.13 → < 65 ms`).

### Track B — Minimal `1.58-bit` Ternary Kernel Prototype (`{-1, 0, +1}`)
Keep the ternary prototype **tiny, isolated, and honestly measured** (do NOT destabilize the `Q4_K`/`Q6_K`/`Q8_0` path):
- Pure-Rust packed ternary representation (2-bit or base-3 `1.58-bit` packed blocks + per-block `f32`/`f16` scale) in `src/ternary.rs`.
- **Add/sub-only** dot product (zero multiplications inside the inner loop!) on CPU (scalar + AVX2) — and optional minimal shader if warranted.
- Microbenchmark **memory bandwidth & `GB/s` effective throughput** of `Q8_0` vs `Q4_K` vs `1.58-bit` ternary on the exact same synthetic matrix dimensions (`4096×4096`, `11008×4096`, `14B`-scale shapes).

## 3. Hard Constraints

- Zero Cargo dependencies (`Cargo.toml`/`Cargo.lock` untouched); zero link-time C/CUDA/Vulkan SDK deps (`ldd` = `libc`/`libm`/`libgcc_s` only).
- Stripped release binary `< 2 MB` (current: `1.02 MiB`).
- No `f64` in any hot path or shader.
- Fail-closed error handling; zero `panic` on truncated/misaligned ternary blocks.
- Exact greedy SHA-256 parity preserved on `P1` and `P2` for `14B Q4_K_M` solo and speculative.

## 4. Exit Gate

- `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `spirv-val --target-env vulkan1.0` on all modified/added `.spv`.
- Updated Antes vs. Después table on `Qwen2.5-14B-Instruct-Q4_K_M` (solo `tok/s`, prefill `ms`, speculative `tok/s`, stripped binary size, VRAM peak) against both `a4e53dd` and `llama.cpp` CUDA (`30.03 tok/s`).
- Microbenchmark table comparing `Q8_0`, `Q4_K`, and `1.58-bit` ternary (`bytes/weight`, `ms/matvec`, effective `GB/s`, numerical check).
