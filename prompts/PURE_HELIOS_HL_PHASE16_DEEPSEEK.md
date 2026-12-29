# Prompt for `omp` (DeepSeek) — Phase 16: Resident Server, SSE, `tool_calls`, Chat UI & Real-World Eval

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p16`
- **Branch:** `feat/pure-helios-hl-sse-tools-ui` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/server.hl`
- `hl/runner.hl`
- `hl/README_SERVER.md`
- `benches/real_world_eval.py` (new, stdlib only)

Do NOT touch `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE16_SSE_TOOLS_CHATUI_SPEC.md`
2. `hl/server.hl` and `hl/README_SERVER.md`
3. `/home/cmarin78/Documents/Projects/pi/sourcelang/docs/std/http.md` (check `respond_async` / streaming SSE support — if `std::http` sends one full response per `respond_async`, document/implement clean chunked SSE or check available streaming API!).

## Tasks
1. Make serving **resident (zero cold-start on 2nd+ request)** with arbitrary prompt tokenization (supporting `messages` from HTTP JSON).
2. Add **Streaming SSE (`stream: true`)** in OpenAI `chat.completion.chunk` format ending with `data: [DONE]`.
3. Add **OpenAI `tool_calls` support** (inject `tools` schema into prompt, parse `<tool_call>` JSON strictly into `choices[0].message.tool_calls` with `finish_reason: "tool_calls"`).
4. Serve a **minimal dark-theme HTML Chat UI at `GET /`** (zero external CDN, streaming output, live `TTFT`/`tok/s` badge, HTML preview button for generated sites).
5. Write `benches/real_world_eval.py` (stdlib only) covering:
   - Tool calling check (exact JSON schema & args)
   - Complex coding task (standalone animated HTML/CSS/JS site)
   - Non-cyclic `~4k` real prose recall check
6. Verify `helios check` & `helios build` for both `hl/runner.hl` and `hl/server.hl`.
7. Run live E2E smoke tests + **`benches/real_world_eval.py`** on **`Qwen2.5-7B-Instruct-Q4_K_M`** (and optionally `Qwen3.5-9B` if fast) on an ephemeral port with clean teardown.
8. Update `hl/README_SERVER.md` with exact commands, UI URL, and real-world eval results.

## Required Closing Report
- `git status --porcelain -uall`
- `helios check`, `helios build`, and binary sizes (`target/hl-runner`, `target/hl-server`)
- Live E2E proof: `GET /` (`text/html`), SSE chunks + `[DONE]`, 2nd-request zero cold-start proof, `tool_calls` response, adversarial `400` + post-error `/health` `200`
- Full `benches/real_world_eval.py` results (TTFT, `tok/s`, tool-call pass/fail, HTML animation snippet/validation, `4k` non-cyclic recall)
- Honest note of any limitation in `std::http` (e.g., if `std::http` buffers full SSE response before flushing, state it explicitly so the Helios team can add `respond_stream`!)
