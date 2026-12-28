# DeepSeek Worker Prompt — Pure Helios (`.hl`) Phase 2 (`BYTES-004` + `GPU-009`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`perf-engineer` → `factory-worker` → `verifier`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/pure-helios-hl-v2` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-v2`.
   - Spec autoritativa: `specs/PURE_HELIOS_HL_PHASE2.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `hl/gguf.hl`
   - `hl/push.hl`
   - `hl/runner.hl`
   - `hl/README.md`
   - `hl/argmax.comp` *(nuevo opcional — shader `argmax` f32 en GPU)*
   - `hl/argmax.spv` *(nuevo opcional — validado con `spirv-val --target-env vulkan1.0`)*
   - PROHIBIDO tocar `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Nuevas primitivas ya desplegadas en `~/.helios/bin/helios` (`b338eee2`):**
   - `std::bytes::write_u32_le(handle, offset, value) -> Result<Boolean, Text>`
   - `std::bytes::copy_range(dst, dst_offset, src, src_offset, len) -> Result<Boolean, Text>`
   - `std::bytes::repack_strided(dst, dst_offset, src, src_offset, count, src_stride, dst_stride, copy_len) -> Result<Boolean, Text>` (`1M` bloques `34→36 B` en `13.45 ms`)
   - `std::bytes::to_text(handle, offset, len) -> Result<Text, Text>` (UTF-8 estricto, sin NUL)
   - `std::gpu::buffer_write_bytes(gpu_handle, gpu_offset, bytes_handle, src_offset, len) -> Result<Boolean, Text>` (`with sys, fs`, in-place VRAM)
   - `std::gpu::buffer_download_bytes_into(gpu_handle, gpu_offset, bytes_handle, dst_offset, len) -> Result<Boolean, Text>` (`with sys, fs`, parcial sin allocar)

4. **Objetivo técnico y restricciones:**
   - **Bajar `load_ms` (`6,690 ms → ~500–700 ms`):** usar `repack_strided` para Q8_0 (`34 → 36 B`), `write_u32_le` en `hl/push.hl`, y `to_text` para nombres/claves/vocabulario GGUF.
   - **Subir `tok/s` (`53–64 → 250–350+ tok/s`):**
     - Reemplazar los 20 buffers `params` + matvec identidad de `x` por **1 buffer `params` + `buffer_write_bytes` in-place** (1 solo `cmd` replayable).
     - Agregar `hl/argmax.{comp,spv}` en GPU y bajar **solo 4 bytes** con `buffer_download_bytes_into` en vez de `607 KB` + argmax CPU.
   - Mantener salida **byte-idéntica** (` Paris. It is the largest city in Europe and the second largest in the world`) y firma `with sys, fs`.
   - Borrar `hl/.helios` antes de reportar `git status`.

5. **Comandos de verificación obligatorios:**
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
   - `if [ -f hl/argmax.spv ]; then spirv-val --target-env vulkan1.0 hl/argmax.spv; fi`
   - `HELIOS_GPU_BACKEND=vulkan ./target/hl-runner`
   - `stat -c %s target/hl-runner`
   - `git status --porcelain -uall && git diff --name-only HEAD`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida literal de `./target/hl-runner` (confirmar los 16 tokens exactos y texto `" Paris..."`).
   - Tabla **Phase 1 `.hl` vs. Phase 2 `.hl` vs. `helios-infer` Rust (`366.85 tok/s`, `496 ms` load)**: `load_ms`, `prefill_ms`, `decode_ms`, `tok/s`, tamaño binario.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
