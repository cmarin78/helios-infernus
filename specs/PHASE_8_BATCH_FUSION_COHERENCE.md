# Phase 8 Spec — Batched Prefill/Verify Fusion + Solo `>30 tok/s` + Coherence Gate

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/phase8-batch-fusion-coherence`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase8`
**Depends on:** Phase 7 merged (`381336d`, state `2c6ee32`)

## 1. Verified Baseline (`2c6ee32`, RTX 4060 Ti, 64 tok, `temp=0`)

| Model / Metric | Phase 7 (`381336d`) | `llama.cpp` CUDA (`b12284`) | Phase 8 Target |
| :--- | ---: | ---: | ---: |
| `14B Q4_K_M` Solo P1 / P2 `tok/s` | `29.65 / 29.59` | `30.03 / 30.09` | **`>= 30.2+`** (beat CUDA solo!) |
| `14B Q4_K_M` Prefill P1 (5 tok) | `46.05 ms` | `41.84 ms` | **`<= 40 ms`** (beat CUDA!) |
| `14B Q4_K_M` Prefill P2 (13 tok) | `80.07 ms` | `56.98 ms` | **`<= 55 ms`** (beat CUDA!) |
| `14B Q4_K_M` Spec `k=4` P1 / P2 | `62.61 / 65.53` | — | **`>= 72–80+ tok/s`** |
| `7B Q4_K_M` Spec `k=4/6` P1 | `92.84 / 88.50` | — | **`>= 100+ tok/s`** (both P1 & P2!) |
| `7B Q4_K_M` Spec `k=4/6` P2 | `101.04 / 109.34` | — | **`>= 115–125+ tok/s`** |
| Batch barriers/token (`14B`) | **`432 / 434`** | — | **`<= 240 / 242`** |

**Measured bottleneck from Phase 7:**
1. **`verify_ms` dominates speculative decode (~83% of wall time)** and **~70 ms of ~80 ms** in `14B` prefill `P2` lives inside batched `matmul` shaders (`Q4_K`/`Q6_K`), where `x` activation loads are `~2.4×` above the memory floor.
2. The batch path still runs **`432 / 434` barriers** (no fused batch QKV / FFN yet).
3. Solo `14B` is literally **`0.38 tok/s` (`1.3%`)** shy of beating `llama.cpp` CUDA solo outright!

## 2. Objective

1. **Batch Matmul Activation Reuse & Op Fusion:**
   - Stage/cache activation `x` tiles in shared memory (or registers) inside `shaders/q4_k_matmul.comp`, `shaders/q6_k_matmul.comp`, and `shaders/q8_0_matmul.comp` to eliminate redundant global `x` reads for small batches (`B = 2..16`, both prefill and speculative verify).
   - Add **batched fused QKV+RoPE** and/or **batched fused RMSNorm+gate+up+SwiGLU** (cutting batch barriers from `432` toward `<= 240`), reusing the exact single-token fusion arithmetic where safe.
2. **Solo `14B` Final Polish (`29.65 → >= 30.2+ tok/s`):**
   - Inspect the last `~0.4 ms/token` in `14B` solo decode (e.g., QKV/FFN occupancy, `o_proj`/`down_proj` split-K tuning, or command-buffer overhead).
3. **Coherence & Longer-Horizon Verification Gate:**
   - Verify **exact greedy SHA-256 parity** on `P1`, `P2`, **AND a 128-token reasoning/prose prompt `P3`** (from `benches/prompts/fixed_prefix.txt` + `tail_2` or equivalent) for both `14B` and `7B`, solo and speculative.
   - Verify **draft-model experiment** (read-only on disk): compare `qwen2.5-0.5b-instruct-q8_0.gguf` vs `qwen2.5-coder-1.5b-instruct-q8_0.gguf` as draft for `14B` on `P2` (code) if VRAM allows cleanly (`<= 14.5 GiB` fail-closed).

## 3. Hard Constraints

- Zero Cargo dependencies (`Cargo.toml`/`Cargo.lock` untouched); zero link-time C/CUDA/Vulkan SDK deps (`ldd` = `libc`/`libm`/`libgcc_s` only).
- Stripped release binary `< 2 MB` (current: `1.19 MiB`).
- No `f64` in any hot path or shader.
- VRAM budget fail-closed (`<= 14.5 GiB` soft ceiling).
- **Exact greedy SHA-256 parity** preserved on `14B` and `7B` (`P1`, `P2`, `P3`, solo == spec).
- All `.spv` validated with `spirv-val --target-env vulkan1.0`.

## 4. Exit Gate

- `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `spirv-val --target-env vulkan1.0` on all `shaders/*.spv`.
- Complete Antes (`2c6ee32`) vs. Después vs. `llama.cpp` CUDA (`b12284`) table covering:
  - `14B` solo (`P1`, `P2`, `P3`), prefill (`P1`, `P2`), spec `k=4` (`P1`, `P2`, `P3`, `gamma`), batch barriers/token, VRAM peak, binary size.
  - `7B` solo (`P1`, `P2`, `P3`), spec `k=4` & `k=6` (`P1`, `P2`, `P3`, `gamma`).
  - Optional `1.5B-coder` draft comparison on `14B P2` (honest result, keep whichever wins).
- Exact SHA-256 greedy parity table across all prompts/modes (128 tok on `P3`).
