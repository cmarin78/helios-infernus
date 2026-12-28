# DeepSeek Worker Prompt — Phase 10 (Speculative Chat + Heterogeneous Multi-GPU)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase10-multigpu-spec-chat` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase10`.
   - Spec autoritativa: `specs/PHASE_10_MULTIGPU_SPEC_CHAT.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `src/vulkan/loader.rs`
   - `src/vulkan/kernels.rs`
   - `src/vulkan/mod.rs`
   - `src/speculative.rs`
   - `src/server.rs`
   - `src/lib.rs`
   - `src/main.rs`
   - `src/error.rs`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `shaders/*`, `src/ternary.rs`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Hardware verificado en esta máquina:**
   - GPU NVIDIA: `01:00.0` **GeForce RTX 4060 Ti** (`16 GB` VRAM)
   - GPU AMD: `0b:00.0` **Radeon RX 6700 XT** (`Navi 22`, `12 GB` VRAM)
   - Base `main` (`ae9e6b7`): `1.43 MiB` stripped, `0` deps Cargo, `97/97` tests passing, `14B` spec `k=4` en una GPU = **`64.59 / 67.14 tok/s`**.

4. **Objetivo técnico y restricciones:**
   - **Track A — Speculative en `/v1/chat/completions`:**
     - Exponer `Engine::generate_token_ids_speculative` (reusar el core de `generate_speculative` sin duplicar lógica).
     - Conectar `/v1/chat/completions` (JSON y SSE `stream: true`) a speculative cuando `--draft-model` esté activo.
     - Mantener paridad greedy exacta vs. chat solo.
   - **Track B — Multi-GPU Vulkan heterogéneo (NVIDIA + AMD):**
     - Subcomando `helios-infer devices`: listar cada `VkPhysicalDevice` (índice, nombre, tipo, vendor ID, VRAM MiB total).
     - Flags CLI `--gpu-device <idx|substring>` y `--draft-gpu <idx|substring>` (error controlado fail-closed si índice inválido o dispositivo inexistente; sin afectar el default actual).
     - Correr **main (`14B Q4_K_M`) en RTX 4060 Ti** + **draft (`0.5B Q8_0`) en RX 6700 XT** con contextos Vulkan aislados.
     - Cero deps Cargo, `ldd` solo `libc`/`libm`/`libgcc_s`, binario `stripped` `< 2 MB`, nunca tocar `:8081`/`:8082` ni ComfyUI (`pid=341837`).

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `ldd target/release/helios-infer`
   - `stat -c %s target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida literal de `target/release/helios-infer devices` (confirmando **NVIDIA RTX 4060 Ti + AMD Radeon RX 6700 XT**).
   - E2E real `POST /v1/chat/completions` (JSON + SSE, puerto efímero) con `14B` + `0.5B` draft: `tok/s`, `gamma`, `drafted`/`accepted`, paridad greedy vs solo chat.
   - Comparativa real **Single-GPU (4060 Ti solo)** vs **Multi-GPU (4060 Ti main + RX 6700 XT draft)** en `P1` y `P2` (64 tok, `temp=0`): `tok/s`, `gamma`, `draft_ms`, `verify_ms`, y **SHA-256 greedy idéntico**!
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
