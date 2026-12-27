# DeepSeek Worker Prompt — Phase 3B (`Q6_K` Support for `7B`/`14B Q4_K_M`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual, NO usar `cockpit`).
   - Rama objetivo: `feat/phase3b-q6k` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase3b-q6k`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `src/gguf.rs`
   - `src/quant.rs`
   - `src/model.rs`
   - `src/vulkan/kernels.rs`
   - `shaders/q6_k_matvec.comp`
   - `shaders/q6_k_matvec.spv`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Objetivo técnico y restricciones:**
   - Añadir soporte para **GGML type 14 (`Q6_K`, 256 elements / 210 bytes per block)** en `gguf.rs`, `quant.rs` (escalar + AVX2 si aplica, cero `f64`), `model.rs` y `vulkan/kernels.rs` + shader SPIR-V `shaders/q6_k_matvec.{comp,spv}` validado con `spirv-val`.
   - Validar numéricamente `Q6_K` matvec CPU vs referencia y GPU vs CPU (`max abs diff < 1e-3` sintético, `< 5e-2` logits E2E).
   - Fail-closed ante bloques truncados/alineamiento inválido.
   - Mantener binario `stripped` `< 5 MB`, `0` deps Cargo y `ldd` sin `libvulkan`/`libcudart`/`libcublas`.

4. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `ldd target/release/helios-infer`
   - `stat -c %s target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

5. **Evidencia Verificable y Reporte de Cierre:**
   - Ejecutar y reportar salida real en:
     - `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`--device vulkan --prompt "The capital of France is" --max-tokens 16 --temp 0`)
     - `Qwen2.5-14B-Instruct-Q4_K_M.gguf` (`--device vulkan --prompt "The capital of France is" --max-tokens 16 --temp 0` — o `--gpu-layers` si VRAM ocupada lo requiere)
   - Reportar `tok/s`, `prefill_ms`, `decode_ms`, VRAM pico (`nvidia-smi`), tamaño `stripped` y `cold-start`.
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
