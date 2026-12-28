# DeepSeek Worker Prompt — Phase 8 (Batched Prefill/Verify Fusion + Solo `>30` + Coherence)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase8-batch-fusion-coherence` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase8`.
   - Spec autoritativa: `specs/PHASE_8_BATCH_FUSION_COHERENCE.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `shaders/*.comp` y `shaders/*.spv` (incluye optimizar `q4_k_matmul`, `q6_k_matmul`, `q8_0_matmul`, matvecs y nuevos shaders batch fusionados)
   - `src/vulkan/kernels.rs`
   - `src/vulkan/loader.rs` *(solo si hace falta para push constants/dispatch)*
   - `src/model.rs` *(solo si hace falta cablear batch fusionado)*
   - `src/speculative.rs` *(solo si hace falta para tune/verify en GPU)*
   - `src/lib.rs`
   - `src/main.rs`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `src/ternary.rs`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Baseline real ya medido (`main` `2c6ee32`, RTX 4060 Ti, 64 tok, `temp=0`):**
   - `14B Q4_K_M` solo: **`29.65 / 29.59 tok/s`** (a solo `0.38 tok/s` de `llama.cpp` CUDA `30.03 / 30.09`).
   - `14B Q4_K_M` prefill: `P1` **`46.05 ms`** (`vs 41.84` CUDA) · `P2` **`80.07 ms`** (`vs 56.98` CUDA).
   - `14B Q4_K_M` spec `k=4`: **`62.61 / 65.53 tok/s`** (`gamma 0.657 / 0.702`).
   - `7B Q4_K_M` spec `k=4/6`: `P1` **`92.84 / 88.50`** · `P2` **`101.04 / 109.34 tok/s`**.
   - **Cuello medido en Fase 7:** el camino batch todavía corre **`432 / 434` barreras** y `~70 ms` de `~80 ms` en prefill `P2` se van en `matmul` batch (lecturas de `x` `~2.4×` arriba del piso de memoria).

4. **Objetivo técnico y restricciones:**
   - **Reuso de activaciones `x` en `matmul` batch (`B=2..16`)** vía shared memory / registro en `q4_k_matmul`, `q6_k_matmul`, `q8_0_matmul` para desplomar `prefill_ms` (`P1 <= 40 ms`, `P2 <= 55 ms`) y **`verify_ms` en especulativa**.
   - **Fusión batch** (QKV+RoPE y/o RMSNorm+gate+up+SwiGLU) para bajar barreras batch de `432` hacia `<= 240`.
   - **Pulido solo `14B`**: cruzar **`>= 30.2 tok/s`** (superar a `llama.cpp` CUDA solo outright).
   - **Gate de coherencia más largo:** verificar **paridad SHA-256 greedy exacta** en `P1` (64 tok), `P2` (64 tok) **y `P3` (128 tok)** para `14B` y `7B` (solo == spec).
   - *(Opcional si entra en VRAM)* Comparar draft `qwen2.5-0.5b-instruct-q8_0.gguf` vs `qwen2.5-coder-1.5b-instruct-q8_0.gguf` en `14B P2` (código).
   - Validar **todos** los `.spv` con `spirv-val --target-env vulkan1.0`.
   - Cero `f64`, cero deps Cargo, `ldd` solo `libc`/`libm`/`libgcc_s`, binario `stripped` `< 2 MB`, VRAM `<= 14.5 GiB` fail-closed.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `for f in shaders/*.spv; do spirv-val --target-env vulkan1.0 "$f" || exit 1; done`
   - `ldd target/release/helios-infer`
   - `stat -c %s target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Tabla **Antes (`2c6ee32`) vs. Después vs. `llama.cpp` CUDA (`b12284`)** en `14B Q4_K_M` y `7B Q4_K_M` (`P1`/`P2` 64 tok + `P3` 128 tok): solo `tok/s`, prefill `ms`, spec `k=4`/`k=6` `tok/s` + `gamma`, barreras batch/token (`432 → N`), VRAM pico, tamaño `stripped`.
   - Comparativa `0.5B` vs `1.5B-coder` draft en `14B P2` (si cupo en VRAM).
   - Tabla SHA-256 greedy idéntica en `P1`, `P2`, `P3` (128 tok).
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
