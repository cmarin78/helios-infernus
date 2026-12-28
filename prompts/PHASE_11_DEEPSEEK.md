# DeepSeek Worker Prompt — Phase 11 (RDNA2 Draft Tuning + Multi-GPU Async Overlap)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase11-rdna2-overlap` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase11`.
   - Spec autoritativa: `specs/PHASE_11_RDNA2_OVERLAP.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `shaders/q8_0_matvec.comp`, `shaders/q8_0_matvec.spv`
   - `shaders/q8_0_qkv.comp`, `shaders/q8_0_qkv.spv`
   - `shaders/q8_0_ffn.comp`, `shaders/q8_0_ffn.spv`
   - `shaders/q8_0_matmul.comp`, `shaders/q8_0_matmul.spv`
   - `src/vulkan/kernels.rs`
   - `src/vulkan/loader.rs` *(solo si hace falta para vendor/workgroup/limits)*
   - `src/speculative.rs`
   - `src/lib.rs`
   - `src/main.rs`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `shaders/q4_k_*`, `shaders/q6_k_*`, `src/ternary.rs`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Baseline real medido (`main` `7d405c6`, `14B Q4_K_M` + `0.5B Q8_0`, 64 tok, `temp=0`, `k=4`):**
   - Single-GPU (`4060 Ti` main + draft): `P1` **`65.091 tok/s`** (`draft=146.663 ms`, `verify=767.462 ms`) · `P2` **`67.635 tok/s`** (`draft=142.650 ms`, `verify=733.738 ms`).
   - Multi-GPU (`4060 Ti` main + `RX 6700 XT` draft): `P1` **`52.879 tok/s`** (`draft=212.559 ms`, `verify=765.313 ms`) · `P2` **`56.046 tok/s`** (`draft=190.344 ms`, `verify=728.724 ms`).
   - **La RX 6700 XT tiene `384 GB/s` vs `288 GB/s` de la 4060 Ti** — pero dio `+47–66 ms` más en `draft_ms` y además ambas GPUs corren estrictamente en serie.

4. **Objetivo técnico y restricciones:**
   - **Track A (RDNA2 tuning):**
     1. Medir `0.5B Q8_0` solo en GPU 1 (`RX 6700 XT`) vs GPU 0 (`RTX 4060 Ti`) para aislar si el overhead es compute/bandwidth o submit/barrier de `RADV`.
     2. Tunear `shaders/q8_0_*` y/o selección de workgroup / sync en `kernels.rs` para bajar `draft_ms` en la RX 6700 XT hacia **`<= 145 ms`** (sin regresar en NVIDIA).
   - **Track B (Async Multi-GPU overlap):**
     1. Cuando `main` y `draft` están en **GPUs distintas**, solapar trabajo del draft (ej. speculative pre-draft / catchup asíncrono en `std::thread` + `mpsc`) con la verificación del `main`, haciendo rollback limpio en rechazo.
     2. **Meta:** Multi-GPU (`4060 Ti + RX 6700 XT`) **supera a Single-GPU (`65.09 / 67.64 tok/s`)**.
     3. Preservar **paridad greedy SHA-256 exacta** (`P1`: `a492f916…31bf`, `P2`: `00d59b64…b51d`).
   - Validar todos los `.spv` tocados con `spirv-val --target-env vulkan1.0`.
   - Cero deps Cargo, `ldd` solo `libc`/`libm`/`libgcc_s`, binario `stripped` `< 2 MB`, nunca tocar `:8081`/`:8082` ni ComfyUI (`pid=341837`).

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
   - Tabla `0.5B Q8_0` solo en `RX 6700 XT` vs `RTX 4060 Ti` (Antes vs. Después).
   - Tabla **Antes (`7d405c6`) vs. Después** (`14B` + `0.5B`, `k=4`, 64 tok, `temp=0`): Single-GPU vs Multi-GPU (`tok/s`, `draft_ms`, `verify_ms`, `gamma`, overlap real medido).
   - Verificación SHA-256 greedy idéntica en `P1` y `P2`.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
