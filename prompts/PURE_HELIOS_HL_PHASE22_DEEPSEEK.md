# DeepSeek / `omp` Prompt — Phase 22 (True Token-by-Token SSE via `std::http::respond_stream_*`)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p22` on branch `feat/pure-helios-hl-p22-real-streaming`.

Read `specs/PURE_HELIOS_HL_PHASE22_REAL_STREAMING_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/server.hl`
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Installed Helios API (`~/.helios/`, `8fb55825`)
- `std::http::respond_stream_begin(server: Text, request: Text, status: Integer, headers: List<Text>) -> Result<Text, Text>`
- `std::http::respond_stream_chunk(stream: Text, data: Text) -> Result<Boolean, Text>`
- `std::http::respond_stream_end(stream: Text) -> Result<Boolean, Text>`
- Emits `Transfer-Encoding: chunked` + `Connection: close`. Never pass explicit `Content-Length` or `Transfer-Encoding`. Empty chunks are no-ops. Never double-close.

## Tasks
1. Convert `POST /v1/chat/completions` (`stream: true`) and `POST /v1/completions` / `/completion` (`stream: true`) in `hl/server.hl` from buffered `respond_async` to real-time chunked streaming using `respond_stream_{begin,chunk,end}` as each token line arrives from the Unix-socket runner.
2. Preserve `finish_reason`, `usage`, `timings` (`cached_tokens`, `spec_gamma`), `data: [DONE]\n\n`, `stop` handling, `tool_calls`, `/props`, `/slots`, `/metrics`, and fail-closed error handling without double-end or crashing the server.
3. Update `hl/README_SERVER.md` with the Antes vs Después client TTFT table.

## Verification & Closing Report
1. `git status --porcelain -uall` and `git diff --name-only HEAD`
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` → `0` diagnostics
3. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/server.hl -o target/hl-server`
4. `node --check` on `GET /` inline JS
5. Live proof on ephemeral port (`max_tokens: 256`, clean `SIGTERM` teardown):
   - Response headers include `Transfer-Encoding: chunked` and NO `Content-Length`.
   - Print `first_data_ms`, `prefill_ms`, `last_data_ms` (`wall_s`), and chunk count — prove **`first_data_ms << wall_s`** (real streaming!).
   - Both `/v1/chat/completions` and `/v1/completions` SSE end in `data: [DONE]`.
   - `tool_calls`, `cached_tokens` on turn 2, and clean `París` UTF-8 all pass.
