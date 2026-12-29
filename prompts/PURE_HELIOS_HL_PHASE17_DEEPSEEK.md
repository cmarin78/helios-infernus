# Prompt for `omp` (DeepSeek) — Phase 17: Speculative Resident Server + ChatGPT-Style Sidebar History UI

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p17`
- **Branch:** `feat/pure-helios-hl-spec-server-ui` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/server.hl`
- `hl/runner.hl`
- `hl/README_SERVER.md`

Do NOT touch `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE17_SPEC_SERVER_CHAT_HISTORY_SPEC.md`
2. `hl/server.hl` (CLI parsing, `RunnerSession`, `timings_json`, `chat_ui_html`)
3. `hl/runner.hl` (`--serve-unix` handler and the existing speculative loop).

**Important:** Preserve the official Helios wavy-flame gold sun SVG (`C-11,-66...`), `fixUtf8`, dark scrollbars, and `value='1024'` that are already in `hl/server.hl` on `main`!

## Tasks
1. Wire `--device`, `--draft`, `--draft-k`, `--draft-device` through `hl/server.hl` into the resident `hl-runner --serve-unix` child, reusing the existing batched speculative loop (single-GPU and async dual-GPU) and emitting `spec_gamma` in `timings`.
2. Verify clean KV/draft reset between requests (`load_ms: 0` on 2nd+ request, deterministic parity).
3. Upgrade `chat_ui_html()` in `hl/server.hl` to a ChatGPT-style layout with a **collapsible left sidebar** storing persistent chat threads in `localStorage` (`+ New chat`, auto-title, switch thread, delete thread, multi-turn `messages` sending, live `γ` badge when `timings.spec_gamma` is present).
4. Verify `helios check` and `helios build` for both `hl/runner.hl` and `hl/server.hl`.
5. Run live E2E tests (ephemeral port, clean teardown, no orphans):
   - Dual-GPU speculative `7B` + `0.5B` (`k=6`): Req 1 (`P2`), Req 2 (`P1`, `load_ms: 0`), Req 3 (Spanish UTF-8 clean!).
   - Single-GPU speculative `7B` + `0.5B` (`k=4` or `6`).
   - Non-speculative check + `tool_calls` regression.
   - `GET /` UI checks (sidebar, `localStorage`, official Helios SVG, zero external CDN).
6. Update `hl/README_SERVER.md` with speculative flags & UI features.

## Required Closing Report
- `git status --porcelain -uall`
- `helios check`, `helios build`, and binary sizes
- Live E2E table (dual-GPU spec Req 1/2/3, single-GPU spec, non-spec + `tool_calls`)
- UI verification summary (`localStorage` history, Helios logo preserved, zero external CDN)
