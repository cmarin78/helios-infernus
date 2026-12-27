# DeepSeek Worker Prompt — Phase 2 (Bounded Arena KV-Cache + Prefix Cache)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` / `cockpit` role `coder`).
   - Rama objetivo: `feat/phase2-arena-prefix-cache` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase2`.
   - Spec autoritativa: `specs/PHASE_2_ARENA_PREFIX_CACHE.md`.
   - **Prerrequisito:** Fase 1 mergeada en `main` (re-basar el worktree antes de despachar).

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `src/kv_arena.rs`
   - `src/prefix_cache.rs`
   - `src/model.rs`
   - `src/main.rs`
   - `src/lib.rs`
   - `src/error.rs`
   - PROHIBIDO modificar `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Objetivo técnico y restricciones:**
   - KV-cache pre-alocado en arena (`--ctx-limit`, default `4096`, hasta `32768`) con soporte `f32`/`f16`/`Q8_0`.
   - Cero malloc por token dentro del loop de decode.
   - `prefix_cache.rs`: match de prefijo más largo con pin inmutable (`slot 0`) y hash de contenido; desborde devuelve `Err(InferError::KvBudgetExceeded)`.
   - CLI: `--prefix-file`, `--ctx-limit`, `--kv-quant`, `--cache-stats`.
   - Salida greedy con prefix cache hit idéntica a prefill en frío (`<= 1e-3` max logit drift para `f32`/`f16`).

4. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

5. **Evidencia Verificable y Reporte de Cierre:**
   - Benchmark real con `benches/prompts/fixed_prefix.txt` + 4 colas de `benches/prompts/variable_tails.json`.
   - Demostrar hit rate `>= 80%` y TTFT estacionario `>= 2×` más rápido que prefill frío.
   - Comparativa RSS de KV `f32` vs `Q8_0` (`~4×` menor) y prueba de equivalencia greedy.
   - `git status --porcelain` y `git diff --name-only HEAD` verificados contra el allowlist.
