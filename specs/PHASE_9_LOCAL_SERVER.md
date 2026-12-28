# Phase 9 Spec — Zero-Dep Local Server (`HTTP OpenAI-Compatible` + `stdio` JSONL)

**Division:** `[CORE-RND]` (`qa-engineer` + `factory-worker` + `verifier` + `reviewer`)
**Branch:** `feat/phase9-local-server`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase9`
**Depends on:** Phase 8 r2 merged (`6f4c9c7`, state `82fd819`)

## 1. Objective

Turn `helios-infer` (`1.19 MiB`, `0` Cargo deps, `0` C/CUDA deps) into a **drop-in local inference server** for Synap (`light-reasoning`) and Helios (`nano-llm` sidecar under `nano-jail`), supporting both:
1. **`helios-infer serve`** — minimal pure-Rust `std::net::TcpListener` HTTP/1.1 server (default `127.0.0.1:8081`, loopback-only by default!) exposing the exact subset of endpoints Synap / OpenAI clients expect:
   - `GET /health` → `200 OK` JSON (`{"status":"ok","model":"...","device":"...","speculative":bool}`)
   - `GET /v1/models` → OpenAI-format model list
   - `POST /completion` → `llama.cpp`-compatible completion JSON (+ SSE `stream: true`) with `timings` (`prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `cache_n`)
   - `POST /v1/completions` → OpenAI-compatible completions (+ SSE `stream: true`)
   - `POST /v1/chat/completions` → OpenAI-compatible chat completions (Qwen2.5 ChatML template `<|im_start|>role\ncontent<|im_end|>`) (+ SSE `stream: true`)
   - `GET /stats` → prefix cache hit stats + speculative `gamma` + VRAM/KV arena usage
2. **`helios-infer stdio`** — zero-network JSONL protocol on `stdin`/`stdout` (one request JSON line → one or streamed response JSON lines) so Helios `nano-jail` (`!net`) can run inference with **zero open TCP sockets**.

## 2. Architecture & New Modules

- `src/json.rs` — minimal zero-dep JSON parser & serializer (strict, fail-closed, UTF-8 safe, depth/size capped against DoS).
- `src/server.rs` — HTTP/1.1 listener (loopback default, configurable `--host`/`--port`, max body size cap, read/write timeouts, graceful SIGINT/SIGTERM, SSE streaming, prefix cache auto-reuse across requests) + `stdio` JSONL loop.
- `src/main.rs` — add `serve` and `stdio` subcommands supporting existing engine flags (`--device`, `--gpu-layers`, `--ctx-limit`, `--kv-quant`, `--prefix-file`, `--draft-model`, `--draft-k`, `--host`, `--port`).
- `src/lib.rs` & `src/error.rs` — export `server` and structured `Protocol` / `Io` error variants if needed.

## 3. Hard Security & Footprint Constraints

- **Zero Cargo dependencies** (`Cargo.toml`/`Cargo.lock` untouched); **zero C/CUDA/OpenSSL deps** (`ldd` = `libc`/`libm`/`libgcc_s` only).
- **Loopback by default (`127.0.0.1`):** binding non-loopback requires explicit `--host`.
- **Fail-closed request limits:** cap HTTP header size (`16 KiB`), body size (`4 MiB`), JSON nesting depth (`32`), and `max_tokens` (`<= ctx_limit`). Never `panic` on malformed HTTP, invalid UTF-8, truncated JSON, or client disconnect.
- **No silent drops / no HTTP hijack:** serialize single-engine access cleanly (explicit queue/mutex) and preserve prefix cache across sequential requests.
- **Stripped binary target:** `< 2 MB` (current: `1.19 MiB`).
- **Never disturb existing ports `:8081`/`:8082` during tests** — use ephemeral `127.0.0.1:0` or high unused ports in automated/manual verification.

## 4. Exit Gate

- `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `ldd`, `stat -c %s`.
- **Real E2E HTTP test** (ephemeral port, clean teardown) with `Qwen2.5-14B-Instruct-Q4_K_M` (+ optional `0.5B` draft):
  - `GET /health` → `200`
  - `POST /completion` (non-streaming + SSE `stream: true`) with Synap `benches/prompts/fixed_prefix.txt` + `variable_tails.json`, confirming **prefix cache hit**, **real `timings`**, and **`tok/s` parity** with CLI (`~29.8` solo / `~64–67` spec `k=4`).
  - `POST /v1/chat/completions` (Qwen2.5 ChatML) coherent response.
  - Malformed JSON / oversized body / bad path → clean `400`/`413`/`404`, **zero server crash/panic**.
- **Real E2E `stdio` test** (`!net` path): sends JSONL request, receives valid JSONL response with `text` + `timings`.
- **Verify zero regression** vs. Phase 8 r2 CLI (`1.19 MiB` base, `82+` tests).
