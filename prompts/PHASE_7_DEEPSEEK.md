# DeepSeek Worker Prompt — Phase 7 (Barrier Elimination & Op Fusion)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase7-fusion-barriers` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase7`.
   - Spec autoritativa: `specs/PHASE_7_FUSION_BARRIERS.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `shaders/*.comp` y `shaders/*.spv` (incluye editar `softmax_attn`, `rope`, `rmsnorm`, `swiglu`, `q4_k_*`, `q6_k_*`, `q8_0_*` y crear shaders fusionados necesarios en `shaders/`)
   - `src/vulkan/kernels.rs`
   - `src/vulkan/loader.rs` *(solo si hace falta para push constants/dispatch)*
   - `src/model.rs` *(solo si hace falta cablear rutas fusionadas)*
   - `src/speculative.rs` *(solo si hace falta para medir/ajustar verify en GPU)*
   - `src/lib.rs`
   - `src/main.rs`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `src/ternary.rs`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Hallazgo medido en Fase 6 (`a35ba3c`) que motiva esta unidad:**
   - `14B Q4_K_M` solo en RTX 4060 Ti: **`26.56 tok/s`** (P1) / **`26.50 tok/s`** (P2) vs `llama.cpp` CUDA **`30.03 / 30.09 tok/s`**.
   - Prefill corto: `P1` **`51.30 ms`** (vs `41.84 ms` CUDA) · `P2` **`95.06 ms`** (vs `56.98 ms` CUDA).
   - Spec `k=4`: `14B` **`54.43 / 56.70 tok/s`** · `7B` **`79.32 tok/s`** (P1, 24 tok).
   - **`~3.05 ms/token`** se pierden en **`432` barreras de cómputo por token** (`softmax_attn.comp` y `rope.comp` no estaban editables en Fase 6).

4. **Objetivo técnico y restricciones:**
   - Medir conteo real de barreras por token antes (`432`) y después.
   - **Recortar barreras innecesarias:** despachar `Q`/`K`/`V` sin barrera entre sí, y `gate`/`up` sin barrera entre sí (solo barrera al leer salidas).
   - **Fusionar ops adyacentes:** donde rinda más (ej. `residual_add + rmsnorm`, `rope + kv_write`, `swiglu`, o `gate+up+swiglu` si entra limpio en el pipeline).
   - Optimizar `softmax_attn.comp` y `rope.comp` si presentan sincronización/lecturas redundantes.
   - Preservar **paridad greedy SHA-256 exacta** en `14B` y `7B` (`P1`/`P2`, solo y spec) contra Fase 6 (`P1 14B: a492f916…31bf`, `P2 14B: 00d59b64…b51d`).
   - Validar **todos** los `.spv` con `spirv-val --target-env vulkan1.0`.
   - Cero `f64`, cero deps Cargo, `ldd` solo `libc`/`libm`/`libgcc_s`, binario `stripped` `< 2 MB`.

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
   - Tabla **Antes (`a35ba3c`) vs. Después vs. `llama.cpp` CUDA (`30.03 tok/s`)** en `14B Q4_K_M` (64 tok, `temp=0`):
     - Conteo de barreras/token (`432 → N`).
     - Solo `tok/s` (`P1`, `P2`), Prefill `ms` (`P1`, `P2`), Spec `k=4` `tok/s` (`P1`, `P2`, `gamma`), VRAM pico, binario `stripped`.
   - Tabla `7B Q4_K_M` (64 tok, `temp=0`): Solo + Spec `k=4` y `k=6` en `P1` y `P2` (¿rompemos **`100+ tok/s`**?).
   - Verificación SHA-256 greedy idéntica en `P1` y `P2`.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
