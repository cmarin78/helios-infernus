# Phase 18 Spec — `hl-server` Dual-GPU Split, Markdown + Syntax Highlighting & Collapsible `<think>`

## Context
- Repo: `helios-infernus` (`main` at `ab6fedf`)
- Runtime: Pure Helios (`.hl`) + Vulkan SPIR-V, zero C/CUDA/ROCm/Node/Python runtime deps, zero external CDNs.
- Prior live results (RTX 4060 Ti + RX 6700 XT, same solar-system prompt):
  - `Qwen2.5-7B` dual-GPU spec (`k=6`): `154.5 tok/s`, `TTFT 628 ms`, `gamma 0.734`, `668 tok`.
  - `Qwen2.5-14B` dual-GPU spec (`k=6`): `83.4 tok/s`, `TTFT 721 ms`, `gamma 0.691`, `940 tok`.
  - `Qwen3.5-9B` single RTX 4060 Ti solo: `42.6–45.1 tok/s`, `TTFT 583 ms`, `3,350 tok` (best HTML quality, but ~1k tokens went into `<think>...</think>` and the HTML was emitted raw without triple backticks).
- Gaps found during live testing:
  1. `hl-server` rejects `--split-device` (`unknown argument: --split-device`), blocking `Qwen3-30B-A3B` (`qwen3moe`) in the Chat UI.
  2. `<think>...</think>` blocks render inline as raw text, pushing the real answer down.
  3. Code blocks lack language headers and syntax coloring; prose lacks Markdown rendering (bold, lists, headings, inline code); raw `<!DOCTYPE html>` without backticks should also be detected as a highlighted HTML code block with `Copy` / `Preview HTML` / `Open tab`.
  4. `max` composer default (`1024`) truncates reasoning models like `Qwen3.5-9B` mid-`<think>`.

## Allowed Files (Strict Allowlist)
- `hl/server.hl`
- `hl/README_SERVER.md`

Do **not** modify `hl/runner.hl` (unless strictly required to fix a verified `--split-device` bug in `--serve-unix`), `shaders/*`, `sourcelang`, or `light-reasoning`.

## Requirements

### 1. Dual-GPU Layer Split Flags in `hl/server.hl`
- Add `split_device: Integer` (default `-1`) and `split_layer: Integer` (default `-1`) to `ServerConfig`.
- Parse `--split-device <int>` and `--split-layer <int>`.
- Fail-closed validation before listening:
  - `--split-device` must be `>= 0` when provided (and different from `--device`).
  - `--split-layer` must be `>= 1` when provided and requires `--split-device`.
  - Reject `--split-device` combined with `--draft` (explicit error explaining current runner constraint if incompatible).
- Forward `--split-device <N>` (and `--split-layer <M>` when `>= 1`) to the resident `hl-runner` argv in the Unix-socket spawn helper.
- Print `split-device` and `split-layer` in server startup logs and expose `split_device` / `split_layer` in `GET /stats` (or `/health` if already structured there; do not break existing fields).

### 2. Built-in Chat UI Upgrades (`GET /` in `hl/server.hl`, Zero External CDNs)
- **Collapsible `<think>...</think>` accordion:**
  - Parse `<think>...</think>` in assistant messages.
  - Render as a compact `<details>` / custom accordion button (`Thought` / `Show reasoning`, showing word or char count) **collapsed by default** once closed.
  - If `<think>` is unclosed (e.g. truncated), render it expanded or clearly labeled `Thinking (incomplete — increase max tokens)`.
- **Markdown rendering (safe HTML-escaped first, zero XSS):**
  - Headings (`#`, `##`, `###`), bold (`**...**`), italic (`*...*`), inline code (`` `...` ``), unordered/ordered lists, blockquotes, paragraphs.
  - Always escape raw HTML before injecting any inline/prose formatting so `<script>` in prose never executes.
- **Syntax-highlighted code blocks (offline pure JS tokenizer):**
  - Support both fenced blocks (```` ```lang ... ``` ````) and **raw HTML documents** (`<!DOCTYPE html>...</html>` or standalone `<html>...</html>`) emitted without fences.
  - Highlight at least: `html`/`xml` (tags, attributes, strings, comments), `css` (selectors, properties, values, colors), `js`/`javascript`/`ts`/`typescript` (keywords, strings, comments, numbers), `python`, `rust`, `json`, `bash`/`sh`.
  - Helios-themed palette: obsidian background (`#0b0e14`), gold/amber keywords (`#FFB703`), cyan tags/functions (`#00F5D4`), soft green strings (`#7ee787`), muted slate comments (`#6e7b8f`), crisp warm-white identifiers.
  - Header bar above every code block showing the language label (`html`, `rust`, `js`, etc.) + `Copy` button; for HTML blocks also keep `Preview HTML` and `Open tab` (sandboxed `iframe` / blob tab).
- **Composer polish:**
  - Add a compact **`Fast (no think)`** toggle (off by default). When enabled, append `/no_think` to the last user message sent to the API (without polluting the saved thread display text) so thinking models skip verbose chain-of-thought when the user wants rapid replies.
  - Keep existing `localStorage` chat history sidebar, official Helios wavy-flame gold sun SVG, `TTFT` / `tok/s` / `tokens` / `γ` badges, `Truncated` badge, and UTF-8 `fixUtf8` safeguard intact.

### 3. Speed Analysis Note in `hl/README_SERVER.md`
Document the measured `tok/s` vs theoretical memory-bandwidth ceiling:
- RTX 4060 Ti (`288 GB/s`):
  - `Qwen2.5-7B Q4_K_M` (`4.4 GB`): solo `57 tok/s` (`87%` of `65.5` roof); dual-GPU spec `k=6`: **`154.5 tok/s`**.
  - `Qwen3.5-9B Q4_K_M` (`5.3 GB`): solo `42.6–45.1 tok/s` (`78–83%` of `54.3` roof).
- Two main remaining speed levers:
  1. Skipping `<think>` (`Fast` toggle) cuts total generated tokens roughly `1.5–2×` on Qwen3/3.5.
  2. True incremental SSE flush (`std::http::respond_stream` in Helios stdlib) will drop perceived TTFT on long responses from full-generation wait to `< 1 s`.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` (0 diagnostics).
2. Build with matching runtime lib if `~/.helios/lib/libhelios_rt.a` stamp differs:
   `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/server.hl -o target/hl-server --runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`
3. Extract inline JS from `GET /` and run `node --check`.
4. Live E2E checks (ephemeral ports, clean `SIGTERM` teardown):
   - Fail-closed validation: `--split-device 0 --device 0`, `--split-layer 20` without `--split-device`, `--split-device 1 --draft ...` return clean exit != 0.
   - `Qwen3-30B-A3B` with `--device 0 --split-device 1 --kv-dtype f16 --ctx 8192`: `/health` 200, chat completion returns coherent Spanish/English response (`load_ms: 0` on 2nd request).
   - Regression check: `Qwen2.5-7B` + `0.5B` `--draft-device 1 --draft-k 6` still hits `>= 130 tok/s` on P1/Spanish/P2 and `GET /` passes headless Chromium check for: collapsed `<think>` accordion toggle, highlighted fenced + raw HTML code blocks, `Preview HTML`, `Copy`, `Fast (no think)` toggle, `localStorage` history sidebar, zero console errors, zero external CDN requests.
