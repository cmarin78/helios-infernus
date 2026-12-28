# DeepSeek Worker Prompt — Pure Helios (`.hl`) Phase 3 (`Q4_K` + `Q6_K`: `7B` & `14B`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/pure-helios-hl-q4q6` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-q4q6`.
   - Spec autoritativa: `specs/PURE_HELIOS_HL_PHASE3_Q4Q6.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `hl/gguf.hl`
   - `hl/push.hl`
   - `hl/runner.hl`
   - `hl/README.md`
   - PROHIBIDO tocar `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Contexto base (`main` `3e6c2ef`, ya probado en vivo):**
   - `hl/runner.hl` (`838,952 B` / `819 KiB`) corre **`0.5B Q8_0`** a **`400–404 tok/s`** en RTX 4060 Ti (más rápido que Rust `366.85 tok/s`!) usando `repack_strided`, `write_u32_le`, `to_text`, `buffer_write_bytes`, `cmd_*` replayable y `hl/argmax.spv` (`4 B` readback).
   - Referencia exacta de repack y bindings para `Q4_K` (144 B compacto + meta `uvec4`) y `Q6_K` (210 → 212 B word-aligned): leer solo la sección correspondiente en `src/vulkan/kernels.rs`.
   - Modelos reales (read-only):
     - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf`
     - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf`
     - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf`

4. **Objetivo técnico y restricciones:**
   - Añadir soporte **`Q4_K` (type 12)** + **`Q6_K` (type 14)** + capas mixtas `Q4_K`/`Q6_K` en `hl/gguf.hl` y `hl/runner.hl`, manteniendo el camino rápido (`buffer_write_bytes`, 1 `cmd_*` replayable, `hl/argmax.spv` 4 B readback) y **sin regresión en `0.5B Q8_0`**.
   - Soportar pasar la ruta del modelo por CLI (o default `0.5B` si no se pasa argumento — verificar si Helios expone `std::env::args` / `args()`).
   - Firma estricta `with sys, fs`, cero panics en errores, borrar `hl/.helios` antes de reportar `git status`.
   - Objetivo binario: `< 1.2 MB`.

5. **Comandos de verificación obligatorios:**
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
   - `stat -c %s target/hl-runner`
   - Ejecutar `target/hl-runner` en **`0.5B Q8_0`**, **`7B Q4_K_M`** y **`14B Q4_K_M`** (RTX 4060 Ti, greedy, `"The capital of France is"`).
   - `git status --porcelain -uall && git diff --name-only HEAD`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida literal E2E de los 3 modelos (`0.5B`, `7B`, `14B`) confirmando paridad greedy contra `helios-infer` Rust.
   - Tabla comparativa **`.hl` puro vs. `helios-infer` Rust vs. `llama.cpp` CUDA (`30.03 tok/s` en `14B`)**: `load_ms`, `prefill_ms`, `decode_ms`, `tok/s`, tamaño binario.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
