# Pure Helios (`.hl`) Phase 15B — OpenAI-Compatible HTTP Server (`std::http` + `std::json`)

## Goal
Build **`hl/server.hl`**, a standalone **pure-Helios OpenAI-compatible HTTP/1.1 server** reusing Helios's built-in **`std::http::{serve_init, serve_step, respond_async, serve_close}`** and **`std::json`** (`with net, sys, fs`) so `helios-infernus` can plug directly into **`Synap`**, **`omp`**, and any OpenAI client with **zero C, zero Python, zero Node, and zero Rust**.

## Scope (Allowlist — disjoint from Phase 15A)
- `hl/server.hl` (new)
- `hl/README_SERVER.md` (new)

*(Do NOT modify `hl/runner.hl`, `hl/gguf.hl`, `hl/push.hl`, `hl/README.md`, `shaders/*`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Required Endpoints & Behavior
- CLI flags: `--host` (default `127.0.0.1` loopback), `--port` (default `18090`), `--model` (GGUF path), `--runner` (path to compiled `target/hl-runner`), `--kv-dtype f32|f16`, `--max-tokens` cap (fail-closed).
- Endpoints:
  - `GET /health` → `200 {"status":"ok","engine":"helios-infernus"}`
  - `GET /v1/models` → `200` OpenAI models list envelope
  - `POST /v1/chat/completions` → parses `messages`, `max_tokens`, `temperature`, `stream` cleanly via `std::json`; invokes engine; returns standard OpenAI `chat.completion` JSON envelope with `usage` and `timings` (`tok_per_s`).
  - `POST /v1/completions` & `POST /completion` → standard JSON envelopes.
  - Invalid JSON / missing field / oversized body / unknown route → controlled `400`/`404` JSON error (**never panic or crash the server loop!**).
- Use `std::http::{serve_init, serve_step, respond_async, serve_close}` (verify exact docs in `/home/cmarin78/Documents/Projects/pi/sourcelang/docs/std/http.md`).

## Acceptance Criteria
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` → `0 diagnostics`.
2. `~/.helios/bin/helios build hl/server.hl -o target/hl-server` → PASS, report exact size.
3. **Live E2E smoke test** (on ephemeral loopback port, clean teardown in `try`/trap so no orphan server remains):
   - `GET /health` → `200`
   - `GET /v1/models` → `200`
   - `POST /v1/chat/completions` (`"The capital of France is"`) → `200` coherent answer with `"Paris"` + `timings`
   - Adversarial malformed JSON (`POST /v1/chat/completions -d '{bad'`) → `400`, server stays alive and responds `200` to next `/health`.
4. `git status --porcelain -uall` shows only `hl/server.hl` and `hl/README_SERVER.md` (delete `hl/.helios` before reporting).
