# DeepSeek Worker Prompt — Phase 5 (Vulkan Batched Matmul + `Q4_K`/`Q6_K` Tuning)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase5-vulkan-batched-tuning` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase5`.
   - Spec autoritativa: `specs/PHASE_5_VULKAN_BATCHED_TUNING.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `shaders/q8_0_matvec.comp`, `shaders/q8_0_matvec.spv`
   - `shaders/q4_k_matvec.comp`, `shaders/q4_k_matvec.spv`
   - `shaders/q6_k_matvec.comp`, `shaders/q6_k_matvec.spv`
   - `shaders/q8_0_matmul.comp`, `shaders/q8_0_matmul.spv`
   - `shaders/q4_k_matmul.comp`, `shaders/q4_k_matmul.spv`
   - `shaders/q6_k_matmul.comp`, `shaders/q6_k_matmul.spv`
   - `src/vulkan/kernels.rs`
   - `src/vulkan/loader.rs` *(solo si hace falta un flag/límite menor para push constants o dispatch)*
   - `src/model.rs`
   - `src/speculative.rs`
   - `src/lib.rs`
   - `src/main.rs`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Análisis previo (medido en `main` `b00c3ee`):**
   - `0.5B Q8_0` Vulkan: `241.7–255.9 tok/s`
   - `3B Q8_0` Vulkan: `49.65 tok/s` solo; prefill frío 476 tokens = **`10,033 ms`** (token a token)
   - `7B Q4_K_M` Vulkan: **`16.44 tok/s`** solo
   - `14B Q4_K_M` Vulkan: **`8.58 tok/s`** solo (vs `~38 tok/s` `llama.cpp` CUDA en Synap)
   - `7B` GPU speculative hoy cae a secuencial porque Vulkan no tiene `forward_batch_gpu`.

4. **Objetivo técnico y restricciones:**
   - **Antes de optimizar, medir baseline de shaders** (`7B`/`14B` decode, `3B` 476-tok prefill, `7B` GPU spec) sobre `b00c3ee` para comparar honestamente.
   - **Frente A — Bandwidth tuning decode (`Q4_K`/`Q6_K`/`Q8_0` matvec):** mejorar coalescencia, lanes/workgroup y carga de bloques (sin `f64`, sin romper paridad `< 1e-3` sintética / `< 5e-2` logits E2E). Si conviene, fusionar Q/K/V o múltiples filas por workgroup.
   - **Frente B — Batched Vulkan (`matmul` + `forward_batch_gpu`):** procesar `B` tokens en un solo pase (buffers batch pre-alocados, cero malloc/free Vulkan por token). Conectar **prefill** y **verificación especulativa** GPU a este camino.
   - Validar todos los `.spv` nuevos/editados con `spirv-val --target-env vulkan1.0`.
   - Mantener binario `stripped` `< 5 MB` (ideal `< 1.5 MB`), `0` deps Cargo, `ldd` solo `libc`/`libm`/`libgcc_s`, VRAM `<= 14.5 GiB` fail-closed.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `ldd target/release/helios-infer`
   - `stat -c %s target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Tabla **Antes (`b00c3ee`) vs. Después** en RTX 4060 Ti:
     - `Qwen2.5-14B-Instruct-Q4_K_M` solo `tok/s`, `VRAM`, `cold-start`.
     - `Qwen2.5-7B-Instruct-Q4_K_M` solo `tok/s`.
     - `Qwen2.5-3B-Instruct-Q8_0` cold prefill `476` tokens (`ms`).
     - **GPU Speculative (`0.5B` draft → `7B` y `14B` main, `k=4`)** en `P1` (`The capital of France is`) y `P2` (`fn fibonacci(n: u64) -> u64 {`): `tok/s`, `gamma`, ganancia neta vs. solo GPU, y SHA-256 greedy idéntico.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
