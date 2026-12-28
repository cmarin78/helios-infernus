# DeepSeek Worker Prompt — Pure Helios (`.hl`) Phase 1 (`Qwen2.5-0.5B` Native Runner)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`factory-worker` → `verifier`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/pure-helios-hl` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl`.
   - Spec autoritativa: `specs/PURE_HELIOS_HL_PHASE1.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `hl/gguf.hl`
   - `hl/push.hl`
   - `hl/runner.hl`
   - `hl/README.md`
   - PROHIBIDO tocar `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Entorno verificado (NO redescubrir desde cero):**
   - Compilador: `~/.helios/bin/helios` (`v4.15.0`, commit `7942ccbc` en `sourcelang`).
   - `std::bytes::from_mmap` soporta hasta **`64 GiB`**.
   - Las 15 reglas Vulkan (`buffer_*`, `shader_*`, `cmd_*`) declaran `with sys, fs` y **funcionan bajo `seccomp-bpf` en `helios run` y nativo en `helios build`**.
   - `poc-hl/gguf_probe.hl` y `poc-hl/cmd_probe.hl` ya validaron en vivo `from_mmap` (`675,710,816 B`), `buffer_upload_bytes`, `shader_load_spirv_ext` (`SPLIT=0` NVIDIA / `SPLIT=1` AMD) y `cmd_begin`.
   - Modelo real (read-only): `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`645 MiB`, `291` tensors).
   - Shaders reales (read-only): `shaders/{q8_0_matvec,q8_0_qkv,q8_0_ffn,rmsnorm,rope,swiglu,softmax_attn_static}.spv`.
   - Referencia exacta de push constants y bindings: leer solo `src/vulkan/kernels.rs` (sección de bindings/push constants) y `docs/std/{bytes,gpu}.md` en `sourcelang` (presupuesto de exploración acotado).

4. **Objetivo técnico y restricciones:**
   - Implementar un **runner de inferencia 100% en Helios puro (`.hl`)** para `qwen2.5-0.5b-instruct-q8_0.gguf`:
     1. Parsear header GGUF v3, metadata mínima y tabla de tensores sobre `std::bytes::from_mmap`.
     2. Subir pesos `Q8_0`/`F32` directo a VRAM con `std::gpu::buffer_upload_bytes`.
     3. Cargar nuestros `.spv` reales con `std::gpu::shader_load_spirv_ext`.
     4. Ejecutar forward pass + decode greedy (16 tokens) usando `cmd_begin / cmd_dispatch / cmd_barrier / cmd_submit_wait` (replayable) sobre los token IDs de `"The capital of France is"`.
     5. Decodificar los token IDs generados a texto usando el vocabulario embebido en el GGUF.
   - **Si aparece cualquier gap real en Helios `v4.15.0`** (por ej. falta `write_u32_le`, falta helper `bytes::set` para empaquetar `u32` LE, límite de handles, o `cmd_*` sin dynamic offset), **reportarlo literal** (con línea y error exacto) en lugar de inventar números o simular. Nota: `write_u32_le` puede escribirse directo con `std::bytes::set` + bitops/div/mod sobre 4 bytes si no existe builtin!
   - Usar `fn main() with sys, fs` (sin efectos sobrantes — la ley bidireccional de Helios los rechaza).

5. **Comandos de verificación obligatorios:**
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
   - `HELIOS_GPU_BACKEND=vulkan ./target/hl-runner`
   - `stat -c %s target/hl-runner`
   - `~/.helios/bin/helios --version`
   - `git status --porcelain -uall && git diff --name-only HEAD`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida literal del runner `.hl` (debe incluir parse GGUF `291` tensors, upload VRAM OK, tokens generados + texto `" Paris..."` si completó E2E, o el bloqueo exacto literal si topó un gap en Helios `v4.15.0`).
   - Tabla comparativa **`.hl` nativo vs. `helios-infer` Rust (`366.8 tok/s` RTX 4060 Ti)**: `tok/s`, `load_ms`, `decode_ms`, tamaño binario.
   - Lista exacta de cualquier fricción/gap real detectado en `helios v4.15.0`.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
