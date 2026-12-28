# DeepSeek Worker Prompt — Phase 9 (Zero-Dep Local Server: HTTP + `stdio`)

1. **Equipo, Miembro(s) y Rama objetivo:**
   - División: `[CORE-RND]` (`qa-engineer` → `factory-worker` → `verifier` → `reviewer`).
   - Worker: DeepSeek (`omp` manual — NO usar `cockpit`).
   - Rama objetivo: `feat/phase9-local-server` en worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-phase9`.
   - Spec autoritativa: `specs/PHASE_9_LOCAL_SERVER.md`.

2. **Archivos exactos permitidos (Allowlist cerrada):**
   - `src/json.rs` *(nuevo — parser/serializer JSON mínimo cero deps, fail-closed)*
   - `src/server.rs` *(nuevo — HTTP/1.1 OpenAI/`llama.cpp`-compatible + loop `stdio` JSONL)*
   - `src/main.rs`
   - `src/lib.rs`
   - `src/error.rs`
   - PROHIBIDO tocar `Cargo.toml`/`Cargo.lock`, `shaders/*`, `src/vulkan/*`, `src/ternary.rs`, `sourcelang` o `light-reasoning`.
   - PROHIBIDO hacer `git commit` o `git push`.

3. **Contexto base (`main` `82fd819`):**
   - `helios-infer` ya es **`1.19 MiB` stripped**, `0` deps Cargo, `82/82` tests passing, **`29.83 / 29.78 tok/s`** solo `14B` (`99.3%` CUDA), **`64.59 / 67.14 tok/s`** `14B` spec `k=4`, **`110.95 tok/s`** `7B` spec `k=6`.
   - Queremos envolver ese motor como **reemplazo drop-in local** para Synap (`light-reasoning`) y modo **`!net` (`stdio`)** para Helios `nano-jail`.

4. **Objetivo técnico y restricciones:**
   - Subcomando **`helios-infer serve`** (`--host 127.0.0.1 --port 8081` por defecto, más flags existentes `--device`, `--gpu-layers`, `--ctx-limit`, `--kv-quant`, `--prefix-file`, `--draft-model`, `--draft-k`):
     - `GET /health` → `200` JSON (`status`, `model`, `device`, `speculative`)
     - `GET /v1/models` → lista OpenAI
     - `GET /stats` → prefix cache stats + spec stats + memoria KV/VRAM
     - `POST /completion` (compat `llama.cpp`: `prompt`, `n_predict`, `temperature`, `stream`, `timings` con `prompt_n`/`prompt_ms`/`predicted_n`/`predicted_ms`/`predicted_per_second`/`cache_n`)
     - `POST /v1/completions` (compat OpenAI, non-stream + SSE `stream: true`)
     - `POST /v1/chat/completions` (template ChatML Qwen2.5 `<|im_start|>role\ncontent<|im_end|>`, non-stream + SSE `stream: true`)
   - Subcomando **`helios-infer stdio`**: protocolo JSONL (`stdin` → `stdout`, cero sockets TCP abiertos) para integración `nano-jail` (`!net`).
   - **Seguridad fail-closed:**
     - Loopback por defecto (`127.0.0.1`).
     - Límites estrictos: headers `<= 16 KiB`, body `<= 4 MiB`, profundidad JSON `<= 32`, `max_tokens <= ctx_limit`.
     - Entradas inválidas/truncadas/UTF-8 malo/desconexiones devuelven `400`/`413`/`404` sin `panic` ni caída del servidor.
   - Cero deps Cargo (`Cargo.toml`/`Cargo.lock` sin tocar), `ldd` solo `libc`/`libm`/`libgcc_s`, binario `stripped` `< 2 MB`.
   - En pruebas E2E usar **puertos efímeros (`127.0.0.1:0` o `18085+`)**, **NUNCA** tocar `:8081`/`:8082` si hubiera procesos vivos.

5. **Comandos de verificación obligatorios + Sello de Toolchain:**
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --release`
   - `cargo build --release`
   - `ldd target/release/helios-infer`
   - `stat -c %s target/release/helios-infer`
   - `rustc --version && cargo --version && sha256sum Cargo.lock`

6. **Evidencia Verificable y Reporte de Cierre:**
   - Salida E2E real de `serve` (puerto efímero, teardown limpio) con **`Qwen2.5-14B-Instruct-Q4_K_M`** (+ `0.5B` draft):
     - `GET /health`
     - `POST /completion` (normal + SSE stream) sobre `benches/prompts/fixed_prefix.txt` + `variable_tails.json` (confirmar prefix cache hit + `tok/s` real en `timings`).
     - `POST /v1/chat/completions` respuesta coherente.
     - Casos adversos (`400` JSON malformado, `413` body > 4 MiB, `404` ruta inválida) sin `panic` ni caída.
   - Salida E2E real de `stdio` JSONL (sobre `0.5B` o `14B`).
   - `git status --porcelain -uall` y `git diff --name-only HEAD` verificados contra el allowlist.
