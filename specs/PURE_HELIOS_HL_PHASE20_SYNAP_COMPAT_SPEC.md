# Phase 20 Spec — Synap `:8081` Drop-In Compatibility + `Qwen3.5` `í` UTF-8 Fix

## Context
- Repo: `helios-infernus` (`main` at `3402a47`)
- Target consumer: Synap (`/home/cmarin78/Documents/Projects/Antigravity/light-reasoning`, commit `7d24ec2`), GPU Master on `:8081`.
- Audit proved `/health`, `/v1/models`, `/stats`, non-stream `/v1/chat/completions`, and OpenAI `tool_calls` already pass on all 4 models (`7B`, `14B`, `Qwen3.5-9B`, `Qwen3-30B-A3B`).
- This phase closes the **4 concrete blockers** found during the Synap compatibility audit without modifying Synap (`light-reasoning`).

## Strict Allowlist
- `hl/server.hl`
- `hl/runner.hl` (only for the `Qwen3.5` `í → ÃŃ` detokenizer fix and raising `--max-tokens` cap to `8192` if checked in runner)
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push.

## Requirements

### 1. `POST /v1/completions` Streaming (`stream: true`)
- Synap's `LlamaServerTransport.stream()` sends `POST /v1/completions` with `"stream": true` and parses `choices[0].text` SSE chunks ending in `data: [DONE]\n\n`.
- Implement SSE response formatting on `POST /v1/completions` when `stream: true`, emitting `choices[0].text` delta chunks (OpenAI `text_completion` chunk shape), final `finish_reason` + `usage` + `timings`, and `data: [DONE]\n\n`.
- Also accept `cache_prompt`, `stop`, `grammar`, `response_format`, `tools` cleanly without failing (honoring `stop` strings if trivial to implement safely during post-processing/truncation; explicitly document any unimplemented constraint like GBNF).

### 2. `max_tokens` Contract Alignment (`-1` and up to `8192`)
- Raise `--max-tokens` CLI cap ceiling from `4096` to `8192` (in `hl/server.hl` and check `hl/runner.hl` if bounded there; keep default cap `2048` or `4096` — make `--max-tokens 8192` valid).
- In `POST /v1/chat/completions` and `POST /v1/completions`:
  - Treat `max_tokens: -1` (or omitted) as **capped at `cfg.max_tokens_cap`** instead of returning HTTP `400`.
  - If a client requests `max_tokens` > `cfg.max_tokens_cap` (e.g. Synap's `goal_orchestrator` sends `8192`), clamp cleanly to `cfg.max_tokens_cap` (or accept up to `8192` when cap is `8192`) instead of rejecting with HTTP `400`! Still reject `< -1`, `0`, or non-integer values with `400`.

### 3. Synap / `llama-server` Probe Endpoints (`GET /props`, `GET /slots`, `GET /metrics`)
- `GET /props` → `200 application/json`:
  - Include `model_alias` (basename of served model), `model_path` (full path), `default_generation_settings: {"n_ctx": <ctx>, "n_predict": <cap>}`, `total_slots: 1`, `engine: "helios-infernus"`.
- `GET /slots` → `200 application/json`:
  - Return single-element JSON list: `[{"id": 0, "is_processing": false, "n_ctx": <ctx>, "state": "idle"}]` (update `is_processing` accurately if tracked, otherwise `false` since `serve_step` is sequential).
- `GET /metrics` → `200 text/plain; version=0.0.4`:
  - Expose Prometheus counters `llamacpp:prompt_tokens_total`, `llamacpp:prompt_tokens_cached_total`, `llamacpp:tokens_predicted_total`, and `llamacpp:requests_total` backed by real running totals accumulated by `hl-server` (no hardcoded fake numbers; `prompt_tokens_cached_total` is `0` until prefix caching exists).

### 4. Fix `Qwen3.5-9B` `í → ÃŃ` UTF-8 Detokenization Bug
- Audit showed `La capital de Francia es` → `**ParÃŃs**` (`U+00C3` + `U+0143` instead of `í`) **only on `Qwen3.5-9B`**, while `é, á, ó, ú` rendered cleanly and `7B`/`14B`/`30B` were 100% clean.
- Root-cause the exact byte/codepoint mapping in `detok_*` / `decode_token` in `hl/runner.hl` (check GPT-2 byte-to-unicode table for byte `0xAD` / soft-hyphen → `U+0143` / `Ń` vs `0xC3 0xAD`!).
- Fix cleanly without regressing `7B`, `14B`, or `30B`.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` and `hl/runner.hl` → `0` diagnostics.
2. Build `target/hl-runner` and `target/hl-server` with `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`.
3. Live E2E (ephemeral ports, clean `SIGTERM` teardown, zero orphans):
   - `GET /props`, `GET /slots`, `GET /metrics` return `200` with exact Synap-expected keys/counters.
   - `POST /v1/completions` with `stream: true` returns `200 text/event-stream`, `choices[0].text` chunks, and ends in `data: [DONE]`.
   - `max_tokens: -1` and `max_tokens: 8192` both return `200` (with `--max-tokens 8192` supported at startup); `max_tokens: -2` and `0` still return `400`.
   - Spanish UTF-8 test on **`Qwen3.5-9B`** (`La capital de Francia es`, `enable_thinking: false`): **clean `París`**, zero `ÃŃ`, plus regression check on `Qwen2.5-7B` (`130+ tok/s` tool call / P2, clean `París`).
   - Confirm `GET /` UI inline JS passes `node --check`.
4. Update `hl/README_SERVER.md` documenting `/props`, `/slots`, `/metrics`, `/v1/completions` SSE, `max_tokens` semantics, and the `Qwen3.5` `0xAD` UTF-8 fix.
