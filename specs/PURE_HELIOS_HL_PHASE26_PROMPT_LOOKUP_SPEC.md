# Phase 26 Spec — Prompt Lookup / N-gram Speculative Decoding (0 VRAM Extra, Lossless)

## Context
- Repo: `helios-infernus` (`main` at `af070c5`)
- Prior head-to-head vs `llama.cpp b12284` CUDA 12.8 proved:
  - `helios-infernus` solo decode is already **`0.94×–1.02×` of CUDA 12.8** (`Qwen3.5-9B` **`1.02×`** beating CUDA!).
  - `Qwen2.5-7B + 0.5B` dual-GPU spec hits **`163.22 tok/s` (`2.80×` CUDA!)**.
  - **`Qwen2.5-14B + 0.5B`** hit the runtime's **`1024`-handle persistent buffer limit** (because Phase 23 switched KV to per-layer buffers!).
- **The "Warp Drive" insight:** **Prompt Lookup / N-gram Speculative Decoding** needs:
  - **`0` extra VRAM**, **`0` extra persistent GPU handles**, **`0` draft model!**
  - **Mathematically lossless** greedy verification (byte-identical token IDs vs solo!).
  - Huge speedups on **code, HTML, JSON, `tool_calls`, multi-turn edits, and `NEEDLE` recall** where upcoming tokens match n-grams already seen in the prompt or generated history!

## Strict Allowlist
- `hl/runner.hl`
- `hl/server.hl` (only if forwarding `--lookup` / `--lookup-k` CLI flags cleanly)
- `hl/README.md`
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push.

## Requirements

### 1. CLI & Serve-Mode Support (`--lookup`, `--lookup-k <K>`, `--lookup-n <N>`)
- Add `--lookup` (bool, default off), `--lookup-k <int>` (max drafted tokens per step, default `6`, valid `1..=12`), and `--lookup-n <int>` (max n-gram match length, default `3`, valid `2..=5`) to `hl/runner.hl` (and optionally forward through `hl/server.hl`).
- Fail-closed if `--lookup` is combined with `--draft` (explicit error) or invalid `k`/`n`.
- Works on `qwen2` (`0.5B`, `7B`, **`14B`**!) **reusing the exact existing batched verify path** (no new Vulkan shaders, no extra persistent buffers!). If easy and clean, also expose on `qwen3moe`/`qwen35`; otherwise fail-closed explicitly.

### 2. N-gram Prompt Lookup Algorithm (Pure Helios, Zero Allocation Hot Loop)
- Maintain the full token history `all_tokens` (prompt + accepted generated tokens).
- Before each verify step, search backwards from the end of `all_tokens` (capping scan window at last `8192` tokens for O(1) worst-case CPU time!) for the most recent match of the trailing `n`-gram (try `n`, then `n-1` down to `2`!).
- When a match is found at index `m`, propose up to `k` following tokens: `all_tokens[m+n .. min(m+n+k, match_end)]` (stopping before EOS if appropriate).
- Run the **exact same batched verify** forward pass on `[last_accepted_token, draft_0, ..., draft_{d-1}]`, accepting the longest matching greedy prefix + 1 bonus token!
- When **no n-gram matches**, fall back cleanly to 1-token normal decode (zero wasted batched verify!).
- Emit `lookup_hits`, `lookup_drafted`, `lookup_accepted`, and `spec_gamma` (`accepted / drafted`) in runner/server stats & timings.

### 3. Exact Greedy Parity & Benchmarks (RTX 4060 Ti, Single GPU!)
Must be **100% byte-identical** to solo decode (`diff` empty!) on every test:
1. **`Qwen2.5-14B` single RTX 4060 Ti (zero draft model, bypasses `1024`-handle limit!):**
   - Solo (`29.8 tok/s`) vs `--lookup --lookup-k 6` on:
     - `P1` (64 tok)
     - `P2` (64 tok code)
     - **Edit/refactor prompt** (realistic Synap coding task quoting a short snippet and asking for a modified version!)
     - **`NEEDLE` `32k` `q8_0`** (recall `"velvet glacier"` — verify lookup accelerates the repeated answer!)
     - **Spanish `La capital de Francia es` / HTML solar system** (clean UTF-8!).
2. **`Qwen2.5-7B` single RTX 4060 Ti:**
   - Solo (`57.4 tok/s`) vs `--lookup --lookup-k 6` on `P2`, edit/refactor prompt, and `NEEDLE 32k q8_0`.
3. **Regression:** `Qwen2.5-7B + 0.5B` `--draft` dual-GPU `k=6` still hits **`>= 155–160 tok/s`** P2 with byte-identical IDs; `0.5B` P1 exact 16 IDs.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` (and `hl/server.hl` if touched) → `0` diagnostics.
2. Build `target/hl-runner` (and `target/hl-server` if touched) with `~/.helios/`.
3. Byte-identical greedy ID parity (`--lookup` vs solo) on every tested prompt!
4. Antes (solo) vs Después (`--lookup`) table showing `tok/s`, speedup ratio vs solo & vs `llama.cpp CUDA`, `lookup_accepted / lookup_drafted`, `spec_gamma`, and exact `0` extra VRAM MiB!
5. Clean `SIGTERM` teardown, `hl/.helios` removed, zero orphan processes/sockets.
