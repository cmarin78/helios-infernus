# Prompt for `omp` (DeepSeek) — Phase 15B: Pure Helios OpenAI HTTP Server (`hl/server.hl`)

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p15b`
- **Branch:** `feat/pure-helios-hl-server` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST — parallel-safe with Phase 15A)
- `hl/server.hl` (new)
- `hl/README_SERVER.md` (new)

Do NOT touch `hl/runner.hl`, `hl/gguf.hl`, `hl/push.hl`, `hl/README.md`, `shaders/*`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE15B_SERVER_SPEC.md`
2. `/home/cmarin78/Documents/Projects/pi/sourcelang/docs/std/http.md` (`serve_init`, `serve_step`, `respond_async`, `serve_close`)
3. `/home/cmarin78/Documents/Projects/pi/sourcelang/docs/std/json.md`

Build a clean, standalone pure-Helios HTTP/1.1 OpenAI-compatible server (`target/hl-server`) using `std::http` + `std::json` (loopback `127.0.0.1` default, strict fail-closed errors, zero C/Python/Rust).

## Tasks
1. Implement `hl/server.hl` supporting `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /completion`, plus clean `400`/`404` JSON error handling without crashing.
2. Verify `helios check hl/server.hl` (`0 diagnostics`) and `helios build hl/server.hl -o target/hl-server` (report exact size).
3. Run live E2E smoke tests on an ephemeral port (e.g. `18095`) with clean teardown:
   - `GET /health`, `GET /v1/models`
   - `POST /v1/chat/completions` (real inference through `target/hl-runner` using `0.5B Q8_0`)
   - Adversarial malformed JSON → `400`, then `GET /health` still returns `200`.
4. Document CLI flags, endpoints, and example `curl` commands in `hl/README_SERVER.md`.

## Required Closing Report
- `git status --porcelain -uall`
- Exact `helios check`, `helios build`, and `stat -c %s target/hl-server`
- Literal outputs of `/health`, `/v1/models`, `/v1/chat/completions`, adversarial `400` + post-error `/health`
- Clear note for Phase 16 (moving engine state in-process for zero cold-start per request once Phase 15A merges)
