# DeepSeek Worker Prompt — Pure Helios (`.hl`) Phase 4 (Single-Process `7B`/`14B`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/pure-helios-hl-singleproc` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-singleproc`.
   - Spec autoritativa: `specs/PURE_HELIOS_HL_PHASE4_SINGLEPROC.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `hl/runner.hl`
   - `hl/gguf.hl` *(solo si hace falta limpieza menor)*
   - `hl/README.md`
   - PROHIBIDO tocar `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Nuevos límites ya desplegados en `~/.helios/bin/helios` (`b1c8a9fc`):**
   - `MAX_PERSISTENT_BUFFER_BYTES = 32 GiB` (antes `1 GiB`)
   - `MAX_SHADER_BINDINGS = 32` (antes `16`)
   - `MAX_BYTES = 2 GiB` (antes `256 MiB`)

4. **Objetivo técnico y restricciones:**
   - Eliminar los 3 workarounds de Fase 3 en `hl/runner.hl`:
     1. Sharding multi-proceso `__worker` + FIFOs (ahora **`7B` y `14B` corren en 1 solo proceso** con **1 solo `cmd_*` replayable**).
     2. Troceado `< 240 MB` de `output.weight` `Q6_K` (ahora upload + `q6_k_matvec` + `hl/argmax.spv` directo, `4 B` readback).
     3. Aliasing de bindings `15/16/17 -> 0/1/2` en `q4_k_qkv.spv` (ahora los 18 bindings directos).
   - Preservar **paridad greedy byte-idéntica** en **`0.5B Q8_0`**, **`7B Q4_K_M`** y **`14B Q4_K_M`**.
   - Firma estricta `with sys, fs`, borrar `hl/.helios` antes de reportar `git status`.

5. **Comandos de verificación obligatorios:**
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
   - `stat -c %s target/hl-runner`
   - Ejecutar `target/hl-runner` en **`0.5B Q8_0`**, **`7B Q4_K_M`** y **`14B Q4_K_M`** (RTX 4060 Ti, greedy, 16 tokens).
   - `git status --porcelain -uall && git diff --name-only HEAD`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida literal de los 3 modelos confirmando proceso único (`replayable_forward_cmds: 1`) y paridad byte-idéntica.
   - Tabla **Phase 3 (sharded) vs. Phase 4 (single-proc `.hl`) vs. `helios-infer` Rust (`31.43 tok/s`) vs. `llama.cpp` CUDA (`30.03 tok/s`)**: `load_ms`, `prefill_ms`, `decode_ms`, `tok/s`, tamaño binario.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
