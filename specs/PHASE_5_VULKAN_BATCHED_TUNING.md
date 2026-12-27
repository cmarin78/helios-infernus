# Phase 5 Spec — Vulkan Batched Matmul + `Q4_K`/`Q6_K` Bandwidth Tuning

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/phase5-vulkan-batched-tuning`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase5`
**Depends on:** Phase 4 merged into `main` (`b00c3ee`)

## 1. Objective

Close the two real GPU bottlenecks uncovered by Phases 3, 3B, and 4:
1. **Single-token-only Vulkan dispatch:** add batched `Q8_0`/`Q4_K`/`Q6_K` matmul/forward support on Vulkan (`B` tokens in one pass) so **prefill** drops from seconds to tens/hundreds of milliseconds and **speculative verification** (`0.5B -> 7B/14B`) executes batched on the RTX 4060 Ti.
2. **Suboptimal `Q4_K`/`Q6_K` decode bandwidth:** tune SPIR-V matvec kernels (coalesced vectorized `uint4`/word loads, warp/subgroup-friendly lane mapping, reduced shared-memory barriers, optional fused QKV or multi-row-per-workgroup) to push `14B Q4_K_M` solo decode significantly closer to RTX 4060 Ti's memory-bandwidth ceiling (`~38 tok/s` `llama.cpp` CUDA reference).

## 2. Deliverables

- Tuned decode shaders (`shaders/q8_0_matvec.{comp,spv}`, `shaders/q4_k_matvec.{comp,spv}`, `shaders/q6_k_matvec.{comp,spv}`) validated with `spirv-val --target-env vulkan1.0`.
- Batched Vulkan forward / matmul shaders (`shaders/q8_0_matmul.{comp,spv}`, `shaders/q4_k_matmul.{comp,spv}`, `shaders/q6_k_matmul.{comp,spv}` — or generalized batched path inside `shaders/*`).
- `src/vulkan/kernels.rs`: batched `forward_batch_gpu` dispatch + persistent batch scratch buffers (zero per-call buffer alloc/destroy).
- `src/model.rs` & `src/speculative.rs`: route GPU prefill and GPU speculative draft-verify through `forward_batch_gpu` instead of sequential single-token calls.
- Optional targeted CLI flag `--batch-size` if helpful for benchmarking (default automatic).

## 3. Hard Constraints

- Zero Cargo dependencies (`Cargo.toml`/`Cargo.lock` untouched); zero compile-time C/CUDA/Vulkan SDK link (`ldd` must stay `libc`/`libm`/`libgcc_s` only).
- Stripped release binary `< 5 MB` (target `< 1.5 MB`).
- VRAM budget ceiling preserved fail-closed (`<= 14.5 GiB` soft ceiling on 16 GB RTX 4060 Ti).
- Numerical parity: GPU batched vs. CPU reference max abs diff `< 5e-2` on logits; greedy speculative (`temp = 0`) output **byte-identical** to solo main-model greedy decoding on `P1`/`P2`/`P3`.
- No `f64` in any hot path or shader.

## 4. Exit Gate & Measurable Targets (RTX 4060 Ti)

Measure Antes (`b00c3ee`) vs. Después on the exact same prompts and models:
1. **`Qwen2.5-14B-Instruct-Q4_K_M` solo decode:** beat Phase 3B (`8.58 tok/s`) by a clear margin (target `>= 20–30+ tok/s`, closer to `~38 tok/s` `llama.cpp` CUDA).
2. **`Qwen2.5-7B-Instruct-Q4_K_M` solo decode:** beat Phase 3B (`16.44 tok/s`).
3. **Cold prefill (476-token Synap prompt on `3B Q8_0`):** drop dramatically from Phase 3 (`10,033 ms` token-by-token) toward `< 1,000 ms`.
4. **GPU Speculative (`0.5B` draft → `7B`/`14B` main on Vulkan, `k = 4`):** net `tok/s` **win** over solo GPU decode on `P1` (`The capital of France is`) and `P2` (`fn fibonacci`).
5. **Exact greedy parity:** identical SHA-256 stdout between solo GPU and speculative GPU.
