# Phase 21 Spec — Resident KV Prefix Cache (`hl/runner.hl`) + Bold-Colon Markdown Fix (`hl/server.hl`)

## Context
- Repo: `helios-infernus` (`main` at `7305569`)
- Real multi-turn chat test (`Qwen2.5-14B + 0.5B`, ~2,000-token history with HTML repeated twice, 1,007 output tokens) showed:
  - `TTFT 15,871 ms` (combined effect of buffered SSE + zero prefix caching re-prefilling the entire history on every turn!).
  - Micro-bug in UI Markdown renderer: `**Crear un archivo docker-compose.yml**:` rendered literal `**` when bold ended right before `:`.
- This phase adds **exact, lossless KV prefix caching** in the resident `--serve-unix` runner (huge win for both multi-turn Chat UI and Synap's fixed system prompt!) and fixes the Markdown bold regex. It also updates `prompt_tokens_cached_total` in `/metrics` to reflect **real** cached prompt tokens.

## Strict Allowlist
- `hl/runner.hl`
- `hl/server.hl`
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push.

## Requirements

### 1. Exact Resident KV Prefix Cache (`hl/runner.hl`)
- In the `--serve-unix` resident loop (start with `qwen2` — the primary Synap GPU Master path — and extend to `qwen3moe`/`qwen35` only if clean and low-risk):
  - Track `prev_prompt_ids: List<Integer>` (the token IDs currently materialized in the KV cache pages/slots of the resident engine) and whether the KV cache is valid for reuse.
  - On each new request with `prompt_ids`:
    - Compute `lcp = longest_common_prefix(prev_prompt_ids, prompt_ids)` (bounded by `min(len(prev), len(new) - 1)` so at least 1 token is always freshly evaluated to produce logits for the first output token!).
    - If `lcp > 0` and KV/context config matches, **skip prefilling tokens `0..lcp`** and only prefill `prompt_ids[lcp..]`, starting at logical position `lcp`.
    - Update `prev_prompt_ids` to the full `prompt_ids` (and if generation appends tokens, either track them or conservatively set `prev_prompt_ids` to `prompt_ids` after truncation — safe/exact!).
    - **Must be 100% lossless:** greedy token IDs and output text must be **byte-identical** with vs without prefix cache (include an internal safety check / `--no-prefix-cache` flag or env var for A/B testing).
    - Emit `cached_tokens` (exact `lcp` reused) in the Unix-socket runner response timings JSON.
    - When `prompt_ids` does not share a prefix (or `lcp == 0`), fall back cleanly to full prefill from position `0` with `cached_tokens: 0`.
    - Handle speculative decoding (`--draft`): either also reuse the draft KV prefix (`draft_lcp`) or cleanly reset/catchup the draft model to `lcp` without corrupting draft state.

### 2. Propagate `cached_tokens` to `/metrics` & `timings` (`hl/server.hl`)
- Parse `cached_tokens` from the runner response (default `0` if absent).
- Accumulate into `llamacpp:prompt_tokens_cached_total` exposed on `GET /metrics` (real counter — zero fakes!).
- Include `cached_tokens` in the `timings` object of `/v1/chat/completions` and `/v1/completions` responses (both JSON and final SSE chunk).

### 3. UI Markdown Fix (`hl/server.hl`)
- Fix the bold-before-colon/punctuation edge case where `**Crear un archivo docker-compose.yml**:` rendered literal `**`.
- Keep all HTML-escaping (XSS safety), syntax highlighting, `<think>` accordion, `Fast (no think)` toggle, `localStorage` sidebar, and official Helios SVG logo intact.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` and `hl/server.hl` → `0` diagnostics.
2. Build with `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`.
3. `GET /` inline JS → `node --check` PASS; verify `**Crear un archivo docker-compose.yml**:` renders `<strong>Crear un archivo docker-compose.yml</strong>:` with zero literal `**`.
4. Live E2E Antes vs Después (ephemeral port, clean `SIGTERM` teardown, zero orphans):
   - **`Qwen2.5-7B + 0.5B` dual-GPU spec `k=6`**: multi-turn conversation (turn 1 ~500+ tok prompt, turn 2 appends a short follow-up sharing the prefix):
     - Confirm turn 2 reports `cached_tokens > 0` and `/metrics` `llamacpp:prompt_tokens_cached_total` increments by exact `cached_tokens`.
     - Confirm `prefill_ms` drops dramatically on turn 2 vs cold turn 2.
     - Confirm **byte-identical** greedy output vs prefix-cache disabled (`--no-prefix-cache`).
   - Confirm clean Spanish UTF-8 (`París`) and no `tok/s` regression on P2 (`>= 145 tok/s`).
5. Update `hl/README_SERVER.md` with prefix-cache behavior, `/metrics` counter, and Antes vs Después table.
