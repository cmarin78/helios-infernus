# DeepSeek Worker Prompt — Phase 0 (Baseline Benchmark Harness)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[QA-SHIELD]` (`bench` / `qa-engineer` + `verifier`).
   - Worker: DeepSeek (`omp` / `cockpit` role `qa` or `coder`).
   - Rama objetivo: `feat/phase0-baseline` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase0`.
   - Spec autoritativa: `specs/PHASE_0_BASELINE.md`.

2. **Archivos exactos permitidos (Allowlist cerrada — PROHIBIDO tocar nada fuera de esta lista):**
   - `scripts/bench_baseline.py`
   - `benches/prompts/fixed_prefix.txt`
   - `benches/prompts/variable_tails.json`
   - `benches/baseline_llama_cpp.json`
   - `benches/BASELINE_REPORT.md`
   - PROHIBIDO modificar `/home/cmarin78/Documents/Projects/pi/sourcelang` o `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Análisis previo y presupuesto de exploración:**
   - Referencias ya verificadas (no redescubrir el árbol entero):
     - `llama-server` wrapper: `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/bin/llama-server` (carpeta `llama-b12284/`).
     - Modelos disponibles (read-only):
       - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`645M`)
       - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-3b-instruct-q8_0.gguf` (`3.4G`)
       - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf` (`8.4G`)
   - Presupuesto de exploración: lee únicamente `specs/PHASE_0_BASELINE.md` y el wrapper `bin/llama-server` (máx. 5 lecturas antes de escribir).

4. **Objetivo técnico y restricciones:**
   - Implementar `scripts/bench_baseline.py` en **Python 3 stdlib puro** (cero deps pip).
   - Crear `benches/prompts/fixed_prefix.txt` (~500–800 tokens de texto fijo estable, estilo reglas técnicas) y `benches/prompts/variable_tails.json` (4 colas cortas deterministas).
   - Medir contra el `llama-server` real en **puertos altos efímeros (`18081`, `18082`)** sin matar ni tocar servidores preexistentes en `:8081`/`:8082`:
     - Tamaño real del binario `llama-server` real + librerías `.so` (`ldd` / carpeta `llama-b12284`).
     - Cold-start (spawn -> `/health` HTTP 200).
     - Peak RSS (`VmHWM` desde `/proc/<pid>/status` o `/usr/bin/time -v`).
     - TTFT frío vs. TTFT estacionario con prefijo compartido (3 corridas steady-state, `temp=0.0`, `n_predict=128`, `ctx=4096`).
     - Throughput decode (`tok/s`) y ratio de prefix cache hit si el servidor lo reporta.
   - Si la GPU tiene VRAM ocupada por un proceso existente, registrar `gpu_skipped_reason` limpio sin abortar ni matar procesos.
   - Siempre limpiar el subproceso efímero en `try`/`finally`.
   - Soportar `--self-check` offline (sin levantar servidor).

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `python3 -m py_compile scripts/bench_baseline.py`
   - `python3 scripts/bench_baseline.py --self-check`
   - `python3 scripts/bench_baseline.py --out benches/baseline_llama_cpp.json`
   - `python3 --version && rustc --version && cargo --version`
   - `git status --porcelain && git diff --name-only HEAD`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida literal de `--self-check` y del benchmark real.
   - Contenido resumido de `benches/baseline_llama_cpp.json` (sin inventar números).
   - Confirmación explícita de que ningún proceso preexistente (`:8081`/`:8082`) fue tocado.
   - `git status --porcelain` y `git diff --name-only HEAD` verificados contra el allowlist.
