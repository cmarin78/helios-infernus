# Pure Helios (`.hl`) Phase 17 — Speculative Decoding in Resident Server + ChatGPT-Style Sidebar History UI

## Goal
1. **Bring `100–160+ tok/s` straight into the live HTTP server & Chat UI** by wiring `--draft`, `--draft-k`, and `--draft-device` into the resident `--serve-unix` path (`hl/server.hl` ↔ `hl/runner.hl`), preserving **zero cold-start on 2nd+ request** and **exact greedy parity**.
2. **Upgrade the built-in Chat UI (`GET /`)** to a **ChatGPT-style layout** with a **collapsible left sidebar storing persistent chat history (`localStorage`)**, multi-turn `messages` sending, the **official Helios wavy-flame gold sun emblem**, and live **`spec_gamma`** badge alongside `TTFT` / `tok/s` / `tokens`.

## Scope (Allowlist)
- `hl/server.hl`
- `hl/runner.hl`
- `hl/README_SERVER.md`

*(Do NOT touch `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Required Changes
1. **CLI & Resident Speculative Serving (`hl/server.hl` + `hl/runner.hl`):**
   - Accept `--draft <gguf>`, `--draft-k <1..12>` (default `4`), `--draft-device <id>` (default same as `--device`), and `--device <id>` in `hl/server.hl` and pass them to the resident `hl-runner --serve-unix` child.
   - Keep `load_ms: 0` on 2nd+ request when draft is loaded.
   - Reset KV / draft state cleanly between requests so consecutive requests remain deterministic and byte-identical to CLI speculative runs.
   - Add `"spec_gamma": <float>` (when speculative is active) to response `timings` JSON and SSE final chunk.
   - Keep non-speculative serving (when `--draft` is omitted) 100% unchanged and byte-identical.
2. **ChatGPT-Style UI with Persistent History (`hl/server.hl` `chat_ui_html()`):**
   - Keep the **official Helios wavy-flame gold sun SVG** (do NOT revert to straight rays!).
   - Keep the **`fixUtf8` helper**, dark custom scrollbars, `max_tokens` default `1024`, `Truncated` badge, `Copy`, `Preview HTML`, and `Open tab`.
   - Add a **collapsible left sidebar (`260px`)**:
     - **`+ New chat`** button
     - **Persistent chat list** saved in `localStorage` (auto-title from first user message, switch between threads, delete button per chat, survives browser reload and server restart).
     - Mobile/narrow toggle button to collapse/expand sidebar.
   - Send full thread `messages` (within server cap) on follow-up turns so conversations stay coherent across turns.
   - Display `γ <val>` pill in `#badges` whenever `timings.spec_gamma` is present.

## Acceptance Criteria
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` and `hl/server.hl` → `0 diagnostics`.
2. Build `target/hl-runner` and `target/hl-server`; report exact sizes.
3. **Live E2E speculative serving (ephemeral port, clean teardown, no orphans):**
   - `Qwen2.5-7B-Instruct-Q4_K_M` + `--draft qwen2.5-0.5b-instruct-q8_0.gguf --draft-k 6 --device 0 --draft-device 1`:
     - Request 1 (`P2`): **`>= 120 tok/s`**, `spec_gamma` reported, coherent Rust Fibonacci output.
     - Request 2 (`P1`): **`load_ms: 0`**, **`>= 85 tok/s`**, exact Paris output.
     - Request 3 (Spanish prompt): **`¡`, `¿`, accents clean UTF-8 (zero mojibake!)**.
   - Single-GPU speculative (`--draft-device 0`) also smoke-tested (`>= 95 tok/s` on `P2` `7B`).
   - Non-speculative `POST /v1/chat/completions` regression check (`load_ms: 0` on 2nd request, `tool_calls` still works).
4. **UI verification:** `GET /` returns `200 text/html` containing `localStorage`, sidebar, `+ New chat`, official Helios wavy-flame SVG path (`C-11,-66`), `value='1024'`, `fixUtf8`, and zero external CDN URLs.
5. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
