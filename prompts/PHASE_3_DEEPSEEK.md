# DeepSeek Worker Prompt — Phase 3 (Vulkan Compute Backend via `dlopen`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` / `cockpit` role `coder`).
   - Rama objetivo: `feat/phase3-vulkan-backend` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase3`.
   - Spec autoritativa: `specs/PHASE_3_VULKAN_BACKEND.md`.
   - **Prerrequisito:** Fase 2 mergeada en `main` (re-basar el worktree antes de despachar).

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `src/vulkan/mod.rs`
   - `src/vulkan/loader.rs`
   - `src/vulkan/kernels.rs`
   - `shaders/q8_0_matvec.comp`
   - `shaders/q4_k_matvec.comp`
   - `shaders/rmsnorm.comp`
   - `shaders/rope.comp`
   - `shaders/swiglu.comp`
   - `shaders/softmax_attn.comp`
   - `shaders/*.spv` (si se compilan offline y embeben)
   - `src/model.rs`
   - `src/main.rs`
   - `src/lib.rs`
   - `src/error.rs`
   - `Cargo.toml`
   - `Cargo.lock`
   - PROHIBIDO modificar `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Análisis previo:**
   - Reusar patrón `dlopen` de `/home/cmarin78/Documents/Projects/pi/sourcelang/runtime/helios-rt/src/gpu_vulkan.rs` (solo lectura).
   - Cero linkeo en tiempo de compilación contra `libvulkan`, `libcudart`, `libcublas`.

4. **Objetivo técnico y restricciones:**
   - Backend Vulkan opt-in (`--device cpu|vulkan|auto`, `--gpu-layers <N|auto>`).
   - Fallback limpio a CPU si Vulkan no está disponible (o error controlado si se fuerza `--device vulkan`).
   - Límite suave de VRAM (`<= 14.5 GB` en RTX 4060 Ti 16 GB), fail-closed con `Err(InferError::VramBudgetExceeded)`.
   - Objetivo tamaño `stripped` `< 5 MB`.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `ldd target/release/helios-infer` (verificar ausencia de `libvulkan`/`libcudart`/`libcublas`)
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Validación numérica GPU vs. CPU (`max abs diff < 5e-2`).
   - Benchmark real en RTX 4060 Ti (`Qwen2.5-7B-Instruct-Q4_K_M.gguf` o `14B`) comparado contra `benches/baseline_llama_cpp.json`: `tok/s`, TTFT cached, VRAM peak, tamaño `stripped`, cold-start.
   - `git status --porcelain` y `git diff --name-only HEAD` verificados contra el allowlist.
