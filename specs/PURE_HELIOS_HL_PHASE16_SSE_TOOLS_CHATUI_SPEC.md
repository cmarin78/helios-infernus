# Pure Helios (`.hl`) Phase 16 — Resident Engine, Streaming SSE, `tool_calls`, Minimal Chat UI & Real-World Eval

## Goal
Turn `helios-infernus` into a **real, human-usable local LLM server** (zero cold-start per request, token-by-token streaming, OpenAI `tool_calls`, minimal built-in chat UI at `GET /`) AND measure **real non-toy workloads** (inspired by `3090-overkill`) so we can see exactly what to refine before plugging it into **Synap** and **`omp`**.

## Scope (Allowlist)
- `hl/server.hl`
- `hl/runner.hl` (only to accept arbitrary raw prompt / `--prompt-file` + optional `--serve-stdio` resident mode if not embedding directly in `hl/server.hl`, plus real tokenization for `qwen2`/`qwen3moe`/`qwen35`/`gemma4`!)
- `hl/README_SERVER.md`
- `benches/real_world_eval.py` (new, pure Python stdlib — no deps!)

*(Do NOT touch `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Required Features
1. **Zero cold-start resident serving:**
   - Load the model **once** at startup (not per request!). Two consecutive requests on `Qwen2.5-7B` or `Qwen3.5-9B` must show `load_ms: 0` (or omitted/reused) on the 2nd request and immediate `TTFT`!
2. **Real prompt tokenization (not only `P1`/`P2`/`NEEDLE`):**
   - Support arbitrary user prompts via `--prompt-file` / HTTP `messages` JSON, formatted with the model's ChatML / Gemma4 template.
3. **OpenAI Streaming SSE (`stream: true`):**
   - Emit valid `Content-Type: text/event-stream` chunks (`data: {"id":...,"object":"chat.completion.chunk","choices":[{"delta":{"content":"..."},"index":0}]} \n\n`) ending with `finish_reason` + `data: [DONE]\n\n`.
   - Also keep non-streaming `stream: false` JSON responses working cleanly.
4. **OpenAI `tool_calls` support:**
   - Accept `tools` array in `POST /v1/chat/completions`.
   - Inject tool definitions into the system/user prompt cleanly, parse `<tool_call>...</tool_call>` (or fenced JSON tool invocation) from model output, and return standard OpenAI `choices[0].message.tool_calls` with `finish_reason: "tool_calls"` when triggered (with fail-closed validation on malformed JSON).
5. **Minimal built-in Chat UI (`GET /`):**
   - Lightweight single-file HTML/CSS/JS served directly from `hl/server.hl` (zero external CDN, dark theme, prompt box, live streaming tokens, live `TTFT`, `tok/s`, and `tokens` badge, plus a copy/preview button for generated HTML/code blocks!).
6. **Real-world eval suite (`benches/real_world_eval.py`, pure stdlib):**
   - **Test 1 — Tool Calling:** request weather/calculator tool call; validate exact JSON schema & arguments.
   - **Test 2 — Complex Coding (human-quality):** request a single-file animated HTML/CSS/JS landing page (or physics canvas animation); record `TTFT`, `decode_tok_s`, total wall time, bytes generated, and verify valid `<html>`/`<style>`/`<script>` structure.
   - **Test 3 — Non-cyclic Long-Context Recall (`~4k`):** inject real multi-paragraph technical text with a unique buried code and ask a synthesis question; verify exact recall + `tok/s`.
   - Note: `std::http` live net uses `HELIOS_HTTP_ALLOW_LIVE=1` or `helios build --allow-live-net`.

## Acceptance Criteria
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` and `hl/runner.hl` → `0 diagnostics`.
2. Build `target/hl-runner` and `target/hl-server` cleanly; report exact sizes.
3. **Live E2E verification (ephemeral port, clean teardown, no orphan processes):**
   - `GET /` → `200 text/html`
   - `GET /health` → `200`
   - `POST /v1/chat/completions` (`stream: true`) → valid SSE chunks ending with `data: [DONE]`
   - Second consecutive request confirms **resident model reuse** (no reload!)
   - `POST /v1/chat/completions` with `tools` → valid `tool_calls` JSON response
   - Adversarial malformed JSON → `400`, server stays alive (`GET /health` → `200`)
4. **Run `benches/real_world_eval.py`** against **`Qwen2.5-7B-Instruct-Q4_K_M`** (or `Qwen3.5-9B`) and report exact `TTFT`, `tok/s`, tool-call PASS/FAIL, HTML animation generation result, and non-cyclic `4k` recall result.
5. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
