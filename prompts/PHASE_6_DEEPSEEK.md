# DeepSeek Worker Prompt — Phase 6 (Vulkan Solo Bandwidth + `1.58-bit` Ternary)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase6-bandwidth-ternary` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase6`.
   - Spec autoritativa: `specs/PHASE_6_BANDWIDTH_AND_TERNARY.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `shaders/q4_k_matvec.comp`, `shaders/q4_k_matvec.spv`
   - `shaders/q6_k_matvec.comp`, `shaders/q6_k_matvec.spv`
   - `shaders/q8_0_matvec.comp`, `shaders/q8_0_matvec.spv`
   - `shaders/q4_k_matmul.comp`, `shaders/q4_k_matmul.spv`
   - `shaders/q6_k_matmul.comp`, `shaders/q6_k_matmul.spv`
   - `shaders/q8_0_matmul.comp`, `shaders/q8_0_matmul.spv`
   - `shaders/rmsnorm.comp`, `shaders/rmsnorm.spv`
   - `shaders/swiglu.comp`, `shaders/swiglu.spv`
   - `src/vulkan/kernels.rs`
   - `src/vulkan/loader.rs` *(solo si hace falta para push constants/dispatch)*
   - `src/ternary.rs` *(nuevo — prototipo aislado `1.58-bit`)*
   - `src/lib.rs` *(solo para exportar `ternary`)*
   - `src/main.rs` *(solo si se agrega subcomando `bench-ternary`)*
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Baseline A/B real ya medido (RTX 4060 Ti, `14B Q4_K_M`, 64 tok, `temp=0`):**
   - `llama.cpp` CUDA (`b12284`): solo **`30.03 tok/s`** (P1) / **`30.09 tok/s`** (P2); prefill **`41.84 ms`** (5 tok) / **`56.98 ms`** (13 tok).
   - `helios-infer` Vulkan (`a4e53dd`): solo **`20.82 tok/s`** (P1) / **`20.79 tok/s`** (P2); prefill **`68.43 ms`** (5 tok) / **`128.13 ms`** (13 tok); spec `k=4` **`43.29 tok/s`** (P1) / **`45.26 tok/s`** (P2).

4. **Objetivo técnico y restricciones:**
   - **Track A (Vulkan solo + prefill corto):**
     1. Medir/desglosar dónde se van los ms en `14B` solo (`matvec`, `attn`, barriers, fence syncs).
     2. Aplicar optimizaciones de alto ROI en `shaders/` + `src/vulkan/kernels.rs` (cargas vectorizadas, menos barreras/syncs, fusión o batching de dispatch) para empujar `14B` solo desde **`20.82 tok/s`** hacia **`28–30+ tok/s`** y bajar el prefill corto (`68.4 → < 45 ms`, `128.1 → < 65 ms`).
     3. Preservar **paridad greedy SHA-256 exacta** en `P1` y `P2` (solo y spec).
   - **Track B (`src/ternary.rs` — prototipo `1.58-bit` aislado):**
     1. Empaquetado ternario `{-1, 0, +1}` con escala por bloque (`f32`/`f16`), parser/validación fail-closed ante truncado/desalineamiento.
     2. Dot product **add/sub-only** (sin multiplicaciones en el inner loop), escalar + AVX2 (cero `f64`).
     3. Microbenchmark real comparando **`Q8_0` vs `Q4_K` vs `1.58-bit`** en dimensiones `4096×4096` y `11008×4096` (`bytes/weight`, `ms/matvec`, `GB/s` efectivo, exactitud numérica).
   - Validar todos los `.spv` tocados con `spirv-val --target-env vulkan1.0`.
   - Mantener binario `stripped` `< 2 MB`, `0` deps Cargo, `ldd` solo `libc`/`libm`/`libgcc_s`.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `ldd target/release/helios-infer`
   - `stat -c %s target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Tabla **Antes (`a4e53dd`) vs. Después vs. `llama.cpp` CUDA (`30.03 tok/s`)** en `14B Q4_K_M` (solo `tok/s`, prefill `ms`, spec `k=4` `tok/s`, VRAM, binario `stripped`).
   - Tabla del microbenchmark `Q8_0` vs `Q4_K` vs `1.58-bit` ternario.
   - Verificación SHA-256 greedy idéntica en `P1` y `P2`.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
