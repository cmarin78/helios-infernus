# Phase 7 Spec — Compute Barrier Elimination & Op Fusion (Vulkan)

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/phase7-fusion-barriers`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase7`
**Depends on:** Phase 6 merged (`a35ba3c`, state `b629440`)

## 1. Verified Baseline (`b629440`, RTX 4060 Ti, 64 tok, `temp=0`)

| Model / Metric | Phase 6 (`a35ba3c`) | `llama.cpp` CUDA (`b12284`) | Phase 7 Target |
| :--- | ---: | ---: | ---: |
| `14B Q4_K_M` Solo P1 `tok/s` | `26.56` | `30.03` | **`>= 29.5–31+`** |
| `14B Q4_K_M` Solo P2 `tok/s` | `26.50` | `30.09` | **`>= 29.5–31+`** |
| `14B Q4_K_M` Prefill P1 (5 tok) | `51.30 ms` | `41.84 ms` | **`<= 42 ms`** |
| `14B Q4_K_M` Prefill P2 (13 tok) | `95.06 ms` | `56.98 ms` | **`<= 65 ms`** |
| `14B Q4_K_M` Spec `k=4` P1 / P2 | `54.43 / 56.70` | — | **`>= 60+`** |
| `7B Q4_K_M` Spec (`k=4..6`) P1 | `79.32` (24 tok) | — | **push toward `100+`** |

**Measured bottleneck from Phase 6:**
`~3.05 ms/token` on `14B` is pure serialization from **`432` per-token compute barriers** (`~9` barriers × `48` layers), and Phase 6's allowlist excluded `shaders/softmax_attn.comp`, `shaders/rope.comp`, and new fused shaders.

## 2. Objective

Eliminate redundant barriers and fuse adjacent ops inside a single Vulkan command buffer while keeping bit-tight numerical parity and `< 2 MB` stripped binary:
1. **Launch independent projections concurrently between barriers** (remove unnecessary barrier between `Q`/`K`/`V`, and between `gate`/`up` in FFN).
2. **Eliminate redundant barriers inside `attn` / `rope` / `rmsnorm` / `swiglu`** (e.g., fuse `RoPE + KV write` with single barrier, fuse `residual add + RMSNorm` where clean, fuse `SwiGLU` into the `gate+up` flow or `down` prep).
3. **Full access to `shaders/softmax_attn.{comp,spv}` and `shaders/rope.{comp,spv}`** plus any new fused `.comp`/`.spv` shader validated by `spirv-val --target-env vulkan1.0`.
4. **Measure `7B Q4_K_M` spec (`k=4` and `k=6`)** on `P1` and `P2` to see how close we hit to **`100+ tok/s`** on RTX 4060 Ti.

## 3. Hard Constraints

- Zero Cargo dependencies (`Cargo.toml`/`Cargo.lock` untouched); zero link-time C/CUDA/Vulkan SDK deps (`ldd` = `libc`/`libm`/`libgcc_s` only).
- Stripped release binary `< 2 MB` (current: `1.06 MiB`).
- No `f64` in any hot path or shader.
- VRAM budget fail-closed (`<= 14.5 GiB` soft ceiling).
- **Exact greedy SHA-256 parity** preserved on `14B` and `7B` (`P1` and `P2`, solo and spec) against Phase 6 (`a35ba3c`).
- All `.spv` shaders validated with `spirv-val --target-env vulkan1.0`.

## 4. Exit Gate

- `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `spirv-val --target-env vulkan1.0` on all `.spv`.
- Honest Antes (`a35ba3c`) vs. Después vs. `llama.cpp` CUDA (`30.03 tok/s`) table including barrier count per token (before `432` → after `N`).
- Exact `7B Q4_K_M` solo + speculative (`k=4`, `k=6`) numbers on `P1` and `P2` (64 tok).
