# Phase 3 Spec — Vulkan Compute Backend (`dlopen`, Zero C Link)

**Division:** `[CORE-RND]`
**Branch:** `feat/phase3-vulkan-backend`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase3`
**Depends on:** Phase 2 merged into `main`
**Reference Pattern:** `/home/cmarin78/Documents/Projects/pi/sourcelang/runtime/helios-rt/src/gpu_vulkan.rs`

## 1. Objective

Add an opt-in Vulkan compute backend loaded dynamically at runtime via `dlopen` (`libvulkan.so.1`, zero compile-time C/CUDA/Vulkan SDK link dependency) to execute `Q4_K` / `Q8_0` matvec, `RMSNorm`, `RoPE`, `SwiGLU`, and causal attention directly on NVIDIA RTX 4060 Ti (and optionally AMD Radeon RX 6700 XT).

## 2. Deliverables

- `src/vulkan/loader.rs`: dynamic `libvulkan.so.1` loader (mirrors `gpu_vulkan.rs` fail-closed contract when Vulkan is unavailable).
- `src/vulkan/kernels.rs`: pipeline dispatch, descriptor pools, persistent device buffers, and VRAM budget enforcement (`<= 14.5 GB` soft ceiling on 16 GB RTX 4060 Ti).
- `shaders/` (embedded pre-compiled SPIR-V bytes or minimal runtime shader sources):
  - `q8_0_matvec.comp` / `q4_k_matvec.comp`
  - `rmsnorm.comp`, `rope.comp`, `swiglu.comp`, `softmax_attn.comp`
- CLI flag: `--device cpu|vulkan|auto` and `--gpu-layers <N|auto>`.

## 3. Hard Constraints

- Binary MUST still build and run cleanly on machines without Vulkan SDK or GPU (graceful fallback to CPU or explicit error when `--device vulkan` is forced).
- Zero mandatory C dependencies; `ldd` must not list `libvulkan.so`, `libcudart.so`, or `libcublas.so`.
- Keep stripped binary size `< 5 MB` (including embedded SPIR-V).
- VRAM usage must respect configured ceiling and fail closed with `Err(InferError::VramBudgetExceeded)` rather than triggering driver OOM.

## 4. Exit Gate

- Numerical accuracy check: GPU vs. CPU logits match within tolerance (`max abs diff < 5e-2` for `Q4_K`/`Q8_0` quantized FP accumulation).
- Benchmark on RTX 4060 Ti (`Qwen2.5-14B-Instruct-Q4_K_M.gguf` or `Qwen2.5-7B-Instruct-Q4_K_M.gguf`) compared directly against `benches/baseline_llama_cpp.json`:
  - `tok/s`, steady TTFT (cached prefix), VRAM peak, binary size, cold-start.
