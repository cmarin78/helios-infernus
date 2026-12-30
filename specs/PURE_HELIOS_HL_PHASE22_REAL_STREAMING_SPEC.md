# Phase 22 Spec — True Token-by-Token SSE Streaming (`std::http::respond_stream_*`)

## Context
- Repo: `helios-infernus` (`main` at `5f75a6f`)
- Helios toolchain `~/.helios/` (`v4.16.1`, commit `8fb55825`, synced runtime `libhelios_rt.a`) just shipped:
  - `std::http::respond_stream_begin(server: Text, request: Text, status: Integer, headers: List<Text>) -> Result<Text, Text>`
  - `std::http::respond_stream_chunk(stream: Text, data: Text) -> Result<Boolean, Text>`
  - `std::http::respond_stream_end(stream: Text) -> Result<Boolean, Text>`
  - Emits `Transfer-Encoding: chunked` + `Connection: close`; rejects explicit `Content-Length` / `Transfer-Encoding` headers; flushes every chunk immediately; empty chunks are no-ops; fail-closed on double-end or late chunk.
- Previously, `hl/server.hl` buffered the full SSE body inside `std::http::respond_async`, so client `TTFT == wall_s` (e.g. `15.8 s` on a `1,007`-token reply instead of `~0.3–0.6 s`).
- The Unix-socket runner (`hl/runner.hl`) **already emits token-by-token events** — we just need `hl/server.hl` to flush each chunk straight to the HTTP client as it arrives!

## Strict Allowlist
- `hl/server.hl`
- `hl/README_SERVER.md`

Only touch `hl/runner.hl` if strictly required to verify/fix incremental flushing on the Unix socket (it should already stream token-by-token). Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push.

## Requirements
1. **True Chunked SSE Streaming on `POST /v1/chat/completions` (`stream: true`):**
   - Open stream with `std::http::respond_stream_begin(server, req, 200, headers)` using `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no` (do **not** pass `Content-Length` or `Transfer-Encoding`).
   - Emit the initial role chunk immediately once generation begins.
   - As each token line arrives from the Unix-socket runner, immediately call `std::http::respond_stream_chunk(stream, sse_line)`.
   - When generation finishes, flush the final `finish_reason` + `usage` + `timings` (including `cached_tokens` and `spec_gamma` when present) chunk, then `data: [DONE]\n\n`, then `std::http::respond_stream_end(stream)`.
   - On error mid-stream: close safely with `respond_stream_end` (never double-end, never panic, keep `hl-server` alive for the next request!).
   - Keep `tool_calls` streaming/non-streaming intact (buffer tool-call detection cleanly or emit once parsed — do not break `finish_reason: "tool_calls"`).
2. **True Chunked SSE Streaming on `POST /v1/completions` (and `/completion`) (`stream: true`):**
   - Same real-time `respond_stream_*` pipeline emitting `choices[0].text` delta chunks as tokens arrive, respecting `stop` truncation, final `usage` + `timings`, and `data: [DONE]\n\n`.
3. **Preserve Non-Streaming & Existing Contract:**
   - All non-streaming routes, `/health`, `/v1/models`, `/stats`, `/props`, `/slots`, `/metrics`, `max_tokens: -1` / `8192`, `enable_thinking: false`, prefix-cache `cached_tokens`, and built-in Chat UI (`GET /`) remain intact.
   - `GET /` Chat UI should now naturally show **real TTFT** (`first data` arrives right after `prefill_ms`, NOT at end of generation!) and progressive token-by-token rendering.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` → `0` diagnostics.
2. Build `target/hl-server` using the freshly installed `~/.helios/` toolchain (no stale `--runtime-lib` override needed!).
3. Inline JS from `GET /` → `node --check` PASS.
4. **Live real-time streaming proof** (ephemeral port, `Qwen2.5-7B + 0.5B` or `Qwen3.5-9B` with `max_tokens: 256+`, clean `SIGTERM` teardown, zero orphans):
   - Measure **client `first_data_ms`**, **`last_data_ms` (`wall_s`)**, and **per-chunk arrival timestamps** (assert **`first_data_ms << last_data_ms`**, proving true incremental flush, e.g. `first_data_ms` close to `prefill_ms` instead of `wall_s`!).
   - Verify both `/v1/chat/completions` (`stream: true`) and `/v1/completions` (`stream: true`) end in `data: [DONE]\n\n` with `usage` + `timings` (`cached_tokens` on turn 2!).
   - Verify `Transfer-Encoding: chunked` header and **no** `Content-Length` header.
   - Verify `tool_calls` still passes (`finish_reason: "tool_calls"`, valid JSON `arguments`).
   - Verify clean Spanish UTF-8 (`París`) on both `Qwen2.5-7B` and `Qwen3.5-9B`.
5. Update `hl/README_SERVER.md` with the Antes vs Después client TTFT table.
