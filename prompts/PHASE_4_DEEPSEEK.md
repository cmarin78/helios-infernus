# DeepSeek Worker Prompt — Phase 4 (Speculative Draft/Verify + WFQ Dispatcher)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` / `cockpit` role `coder`).
   - Rama objetivo: `feat/phase4-speculative-wfq` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase4`.
   - Spec autoritativa: `specs/PHASE_4_SPECULATIVE_WFQ.md`.
   - **Prerrequisito:** Fase 3 mergeada en `main` (re-basar el worktree antes de despachar).

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `src/speculative.rs`
   - `src/dispatcher.rs`
   - `src/model.rs`
   - `src/main.rs`
   - `src/lib.rs`
   - `src/error.rs`
   - PROHIBIDO modificar `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Análisis previo:**
   - Concepto de WFQ `ThroughputDispatcher` portado de `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/docs/architecture/16_hybrid_goal_dispatch_and_prefix_cache.md` (sin HTTP IPC, puro in-process).
   - Par real sugerido en disco: draft `qwen2.5-0.5b-instruct-q8_0.gguf` + main `Qwen2.5-7B-Instruct-Q4_K_M.gguf` o `14B`.

4. **Objetivo técnico y restricciones:**
   - Draft burst `k` configurable (`--draft-k`, default `4..6`), verificación en un solo pase batched del modelo principal, telemetría `--spec-stats` (`gamma = accepted / drafted`).
   - Equivalencia greedy **exacta** token a token frente al modelo principal solo (`temp = 0`).
   - Fallback adaptativo a solo decode si la tasa de aceptación cae bajo umbral.
   - `ThroughputDispatcher` virtual-clock sin starvation entre slots GPU y CPU.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Comparativa real solo vs. speculative (`k = 4, 6`) sobre los mismos prompts: `gamma`, `tok/s`, ganancia neta vs. Fase 3 y vs. `benches/baseline_llama_cpp.json`.
   - Verificación literal de secuencia greedy idéntica entre solo y speculative.
   - `git status --porcelain` y `git diff --name-only HEAD` verificados contra el allowlist.
