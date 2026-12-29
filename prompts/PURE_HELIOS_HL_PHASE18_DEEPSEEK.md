# DeepSeek / `omp` Prompt — Phase 18 (`hl-server` Dual-GPU Split, Markdown + Syntax Highlighting, Collapsible `<think>`)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p18` on branch `feat/pure-helios-hl-p18-split-md-think`.

Read `specs/PURE_HELIOS_HL_PHASE18_SPLIT_MD_THINK_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/server.hl`
- `hl/README_SERVER.md`

Do **not** touch `hl/runner.hl`, `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Tasks
1. **CLI `--split-device` + `--split-layer` in `hl/server.hl`:**
   - Add `split_device` (default `-1`) and `split_layer` (default `-1`) to `ServerConfig`.
   - Parse and validate fail-closed (no `--split-device == --device`, no `--split-layer` without `--split-device`, no `--split-device` with `--draft`).
   - Forward `--split-device` (and `--split-layer` when `>= 1`) to the resident `hl-runner` spawn args.
   - Log them at startup and include them in `/stats` (keeping existing fields intact).
2. **UI upgrades in `GET /` (`hl/server.hl`, zero external CDNs):**
   - Collapsible `<think>...</think>` accordion (collapsed by default once closed; labeled clearly if unclosed/truncated).
   - Safe HTML-escaped Markdown rendering (headings, bold, italic, inline code, lists, blockquotes, paragraphs).
   - Offline pure-JS syntax-highlighted code blocks (language bar + `Copy`, plus `Preview HTML` / `Open tab` for HTML) for `html`/`css`/`js`/`ts`/`python`/`rust`/`json`/`bash`.
   - Auto-detect raw `<!DOCTYPE html>...</html>` (without backticks) as a highlighted HTML code block with preview buttons.
   - Compact `Fast (no think)` toggle in composer (default off; appends `/no_think` only to the outbound API message without modifying displayed/saved thread text).
   - Preserve existing `localStorage` chat history sidebar, official Helios wavy-flame SVG logo, `TTFT`/`tok/s`/`tokens`/`γ`/`Truncated` badges, and `fixUtf8`.
3. **Update `hl/README_SERVER.md`:** document `--split-device`/`--split-layer`, Markdown/syntax highlighting/`<think>` accordion/`Fast` toggle, and the RTX 4060 Ti memory-bandwidth analysis (`7B` solo `57` vs `65.5` roof; `Qwen3.5-9B` solo `42.6–45.1` vs `54.3` roof; `<think>` + `respond_stream` levers).

## Verification & Closing Report
1. `git status --porcelain -uall` and `git diff --name-only HEAD` (must match allowlist).
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` → 0 diagnostics.
3. Build `target/hl-server` (pass `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a` if `~/.helios/lib/libhelios_rt.a` stamp differs from `helios v4.16.1`).
4. Extract inline JS from `GET /` → `node --check` PASS.
5. Live E2E (ephemeral ports, clean `SIGTERM` teardown, zero orphans):
   - Fail-closed validation checks for `--split-device` / `--split-layer` / `--draft` combo.
   - `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` with `--device 0 --split-device 1 --kv-dtype f16 --ctx 8192`: verify `/health`, Req 1 + Req 2 (`load_ms: 0`), literal `tok/s` and coherent answer.
   - Regression on `Qwen2.5-7B` + `0.5B` `--draft-device 1 --draft-k 6`: confirm `>= 130 tok/s` and clean Spanish UTF-8.
   - Headless Chromium check on `GET /`: `<think>` accordion collapsed by default and toggles open/close, fenced + raw HTML syntax highlighting (`<span>` tokens), `Copy` / `Preview HTML`, `Fast (no think)` toggle, `localStorage` sidebar intact, zero console errors, zero external CDN requests.
