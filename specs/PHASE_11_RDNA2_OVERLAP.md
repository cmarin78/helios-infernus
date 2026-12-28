# Phase 11 Spec — AMD RDNA2 (`RADV`) Draft Tuning + Async Multi-GPU Overlap

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/phase11-rdna2-overlap`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase11`
**Depends on:** Phase 10 merged (`a86c142`, state `7d405c6`)

## 1. Verified Baseline (`7d405c6`, `14B Q4_K_M` + `0.5B Q8_0`, 64 tok, `temp=0`, `k=4`)

| Configuration | Prompt | `tok/s` | `gamma` | `draft_ms` | `verify_ms` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Single-GPU (`4060 Ti` main + draft) | `P1` | **`65.091`** | `0.6571` | `146.663 ms` | `767.462 ms` |
| Multi-GPU (`4060 Ti` main + `RX 6700 XT` draft) | `P1` | `52.879` | `0.6571` | **`212.559 ms`** | `765.313 ms` |
| Single-GPU (`4060 Ti` main + draft) | `P2` | **`67.635`** | `0.7015` | `142.650 ms` | `733.738 ms` |
| Multi-GPU (`4060 Ti` main + `RX 6700 XT` draft) | `P2` | `56.046` | `0.7015` | **`190.344 ms`** | `728.724 ms` |

**Why Multi-GPU lost in Phase 10 (two measured causes):**
1. **RDNA2 (`384 GB/s`) ran slower than RTX 4060 Ti (`288 GB/s`) on `0.5B Q8_0` draft:** `draft_ms` jumped `+47–66 ms` (`+45%`) because `q8_0_*` shaders and barrier/submit cadence were tuned on NVIDIA.
2. **Zero GPU overlap:** main and draft still execute strictly in series (`draft_ms + verify_ms`) instead of overlapping catchup/next-draft preparation on the second GPU.

## 2. Objective

### Track A — Diagnose & Tune `Q8_0` on AMD RX 6700 XT (`RADV NAVI22`)
- Profile `0.5B Q8_0` solo on device 1 (`RX 6700 XT`) vs device 0 (`RTX 4060 Ti`) to separate compute/bandwidth vs submit/fence overhead.
- Tune `shaders/q8_0_{matvec,qkv,ffn}.{comp,spv}` (or vendor-selected workgroup size) and/or reduce per-token host sync overhead so **`draft_ms` on RX 6700 XT drops from `212.6 / 190.3 ms` to `<= 145 ms` (matching or beating 4060 Ti!)**.

### Track B — Async Multi-GPU Speculative Overlap (`main` GPU 0 ↔ `draft` GPU 1)
- When `main` and `draft` live on **different** physical devices, overlap work cleanly via a lightweight worker thread / channel (zero Cargo deps, `std::thread` + `std::sync::mpsc`):
  - Overlap draft catchup/next-burst speculation with main verification whenever token boundary allows, rolling back cleanly on rejection so **exact greedy SHA-256 parity** is 100% preserved!
  - Zero regression when running single-GPU (`main` and `draft` on same device keep synchronous path).

## 3. Hard Constraints

- Zero Cargo dependencies (`Cargo.toml`/`Cargo.lock` untouched); zero link-time C/CUDA/ROCm/Vulkan SDK deps (`ldd` = `libc`/`libm`/`libgcc_s` only).
- Stripped release binary `< 2 MB` (current: `1.415 MiB`).
- No `f64` in any hot path or shader.
- All `.spv` shaders validated with `spirv-val --target-env vulkan1.0`.
- **Exact greedy SHA-256 parity** preserved (`P1`: `a492f916…31bf`, `P2`: `00d59b64…b51d`) across solo, single-GPU spec, and multi-GPU spec.
- **Never disturb existing ports `:8081`/`:8082` or ComfyUI (`pid=341837`).**

## 4. Exit Gate

- `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `spirv-val --target-env vulkan1.0` on all `.spv`, `ldd`, `stat -c %s`.
- Real **Antes (`7d405c6`) vs. Después** table on `14B Q4_K_M` + `0.5B Q8_0` (`k=4`, `64` tok, `temp=0`):
  - `0.5B Q8_0` standalone `tok/s` on `RX 6700 XT` vs `RTX 4060 Ti`.
  - Multi-GPU `draft_ms`, `verify_ms`, `tok/s`, `gamma` — **target: Multi-GPU (`4060 Ti + 6700 XT`) beats Single-GPU (`65.09 / 67.64 tok/s`)!**
  - Byte-identical SHA-256 greedy parity verified.
