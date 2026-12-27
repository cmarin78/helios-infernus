# DeepSeek Worker Prompt — Phase 1 (Zero-Dep GGUF Loader + CPU Quantized Core)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` / `cockpit` role `coder`).
   - Rama objetivo: `feat/phase1-cpu-core` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase1`.
   - Spec autoritativa: `specs/PHASE_1_CPU_CORE.md`.

2. **Archivos exactos permitidos (Allowlist cerrada — PROHIBIDO tocar nada fuera de esta lista):**
   - `Cargo.toml`
   - `Cargo.lock`
   - `rust-toolchain.toml`
   - `src/main.rs`
   - `src/lib.rs`
   - `src/error.rs`
   - `src/mmap.rs`
   - `src/gguf.rs`
   - `src/quant.rs`
   - `src/tokenizer.rs`
   - `src/model.rs`
   - `src/sampler.rs`
   - PROHIBIDO modificar `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Análisis previo y presupuesto de exploración:**
   - Reusar patrones (solo lectura):
     - `/home/cmarin78/Documents/Projects/pi/sourcelang/runtime/helios-rt/src/mmap.rs` (contrato `O_NOFOLLOW`, `PROT_READ`).
     - `benches/baseline_llama_cpp.json` (una vez mergeada Fase 0) para comparar `tok/s`, RSS y tamaño `stripped`.
   - Modelo real de prueba (read-only): `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf`.
   - Presupuesto de exploración: lee `specs/PHASE_1_CPU_CORE.md` y los headers de `mmap.rs` de `sourcelang` (máx. 6 lecturas antes de escribir).

4. **Objetivo técnico y restricciones:**
   - Crate Rust puro **sin dependencias C externas** (`libc` permitido solo para `mmap`/`O_NOFOLLOW`).
   - **Cero `f64` en hot paths:** activaciones `f32`, pesos `Q8_0`/`Q4_K` de-cuantizados en registros dentro del dot product (nunca expandidos completos a RAM).
   - **Fail-closed:** archivos truncados, magic inválido, overflow de offsets o quant types no soportados devuelven `Err(InferError::...)` sin `panic`/`unwrap` en datos de entrada.
   - Implementar GGUF v3 parser, tokenizer BPE embebido en GGUF, decoder Qwen2.5/Llama (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`), sampler greedy (`temp=0`) y seeded determinista.
   - CLI: `info`, `tokenize`, `generate`, `bench`.
   - Objetivo tamaño `stripped` release: `< 2 MB`.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `strip target/release/helios-infer` (o copia a `/tmp/helios-infer-stripped` para medir `stat -c %s`)
   - `ldd target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida real de `helios-infer info` y `helios-infer generate --prompt "The capital of France is" --max-tokens 16 --temp 0` sobre `qwen2.5-0.5b-instruct-q8_0.gguf`.
   - Caso adverso (archivo truncado/inválido) sin `panic`.
   - Tabla Antes/Después vs. `benches/baseline_llama_cpp.json`: tamaño `stripped`, cold-start, `Max RSS` (`/usr/bin/time -v`), `tok/s`.
   - `git status --porcelain` y `git diff --name-only HEAD` verificados contra el allowlist.
