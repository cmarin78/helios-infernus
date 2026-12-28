# DeepSeek Worker Prompt — Pure Helios (`.hl`) Phase 5 (`Speculative Draft/Verify → 100+ tok/s`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/pure-helios-hl-spec` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-spec`.
   - Spec autoritativa: `specs/PURE_HELIOS_HL_PHASE5_SPEC.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `hl/runner.hl`
   - `hl/gguf.hl`
   - `hl/push.hl`
   - `hl/README.md`
   - PROHIBIDO tocar `shaders/*`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Base real verificada (`main` `84d1412`, RTX 4060 Ti, binario `.hl` `999,504 B` / `976 KiB`):**
   - `0.5B Q8_0` solo: **`400.00 tok/s`**
   - `7B Q4_K_M` solo: **`59.26 tok/s`**
   - `14B Q4_K_M` solo: **`31.37–32.00 tok/s`** *(supera a `llama.cpp` CUDA `30.03 tok/s`!)*
   - Shaders batched ya validados en `shaders/`: `q4_k_matmul.spv`, `q6_k_matmul.spv`, `q8_0_matmul.spv`, más `hl/argmax.spv`.

4. **Objetivo técnico y restricciones:**
   - Añadir **speculative draft/verify batched** en `hl/runner.hl` (`--draft <path>`, `--draft-k <4|6|8>`, `--max-tokens <N>`, `--device <idx>`, `--draft-device <idx>`).
   - Usar verificación batched en **1 solo pase** del modelo principal sobre `k+1` tokens (`q4_k_matmul`/`q6_k_matmul`) + `hl/argmax.spv` (`4 B` readback por token).
   - **Metas (64 tokens, greedy `temp=0`, `P1` `"The capital of France is"` y `P2` `"fn fibonacci(n: u64) -> u64 {"`):**
     - **`7B Q4_K_M`:** romper **`100+ tok/s`** en `.hl` puro.
     - **`14B Q4_K_M`:** medir **`k=4, 6, 8`** (`tok/s`, `gamma`, `draft_ms`, `verify_ms`) y reportar qué falta exactamente para llegar a `100+ tok/s` (p. ej. overlap multi-GPU, `Q2_K`, o MoE).
     - **Paridad greedy byte-idéntica** solo == spec en ambos modelos y prompts.
   - Mantener firma `with sys, fs`, cero regresiones en el camino solo (`0.5B` `400 tok/s`, `7B` `59.3`, `14B` `31.4–32.0`).
   - Borrar `hl/.helios` antes de reportar `git status`.

5. **Comandos de verificación obligatorios:**
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
   - `stat -c %s target/hl-runner`
   - Corridas E2E `7B` y `14B` solo + spec `k=4, 6, 8` en `P1` y `P2` (`64` tok) + regresión `0.5B` solo.
   - `git status --porcelain -uall && git diff --name-only HEAD`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Tabla completa **`.hl` solo vs. `.hl` spec (`k=4, 6, 8`) vs. `llama.cpp` CUDA (`30.03 tok/s`)** en `7B` y `14B` (`P1` y `P2`, `64` tok): `tok/s`, `gamma`, `draft_ms`, `verify_ms`, binario `stripped`.
   - Confirmación explícita de salida greedy byte-idéntica solo == spec.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
