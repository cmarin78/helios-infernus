# Pure Helios (`.hl`) Phase 6 — Real-World Long-Context Benchmark & Batched Prefill

## Goal
Measure honest, user-realistic throughput (`tok/s` and `prefill_ms` / `TTFT`) across long context windows (`512`, `2048`, `4096`, `8192` tokens) in pure Helios (`.hl`) on RTX 4060 Ti (`16 GB`), eliminating token-by-token prefill bottlenecks and avoiding `O(N^2)` prompt printing overhead.

## Root Findings (Verified on `main` @ `2cff98e`)
1. **Tiny benchmark window today:** `hl/runner.hl` allocates `need_positions = prompt_len + max_tokens + 8` rounded up to multiples of 16 (`32` tok default, `80` tok for `P1`, `96` tok for `P2`).
2. **Token-by-token prefill:** `hl/runner.hl` runs `run_token(...)` in a loop for `ppos = 0..prompt_len`. At `4096` tokens, that is ~10 s (`0.5B`), ~72 s (`7B`), ~136 s (`14B`).
3. **Host string concat:** `prompt_text` concatenates token strings in a loop (`O(N^2)` at `4k–8k` tokens) and prints the entire prompt.
4. **`f32` KV cache footprint (`2 * n_layers * kv_dim * 4 B/tok`):**
   - `0.5B Q8_0`: `24 KiB/tok` → `4k = 96 MiB`, `8k = 192 MiB`, `16k = 384 MiB`
   - `7B Q4_K_M`: `112 KiB/tok` → `4k = 448 MiB`, `8k = 896 MiB`, `16k = 1.75 GiB`
   - `14B Q4_K_M`: `384 KiB/tok` → `4k = 1.50 GiB`, `8k = 3.00 GiB`, `16k = 6.00 GiB` (fits tight on `16 GB` with `8.4 GB` weights; `32k = 12 GiB` exceeds `16 GB` in `f32`).

## Scope (Allowlist)
- `hl/runner.hl`
- `hl/README.md`

Strictly forbidden: modifying `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.

## Required Changes
1. **CLI flags in `parse_args()` (fail-closed validation):**
   - `--prompt-len <N>`: repeat the chosen prompt (`P1` or `P2`) token IDs cyclically to reach exactly `N` tokens (`N >= 1`). Default `0` (use natural prompt length).
   - `--ctx <N>`: explicit KV cache capacity override (`N >= prompt_len + max_tokens + 8` if set, otherwise error). Default `0` (auto-sized as today).
   - `--no-print-prompt`: skip building/printing `prompt_ids` and `prompt_text` (also auto-enabled when `prompt_len > 64` unless explicitly disabled, or kept simple via flag).
   - Print `ctx_capacity: <N>`, `prompt_tokens: <N>`, `kv_bytes_alloc: <bytes>`, `prefill_tok_per_s: <val>`.
2. **Batched prefill in `hl/runner.hl`:**
   - Reuse the existing batched forward path (`forward_batch` / `BatchGpu`) already implemented in Phase 5 for speculative verification, chunked at `<= 16` or `<= 32` (whatever the existing batch buffers safely support without regressing binary size or VRAM).
   - Only compute `output.weight` logits/argmax on the **final** token of the **final** prefill chunk.
   - Keep `0.5B` default (`16` tok), `P1`/`P2` solo (`64` tok), and speculative decode paths **byte-identical** in `generated_ids`.
3. **Optional (only if clean and verified exact):** KV cache `f16` storage mode (`--kv-dtype f32|f16`) is a **bonus / separate follow-up** — do NOT destabilize Phase 6 if it requires new shaders. First measure real `f32` numbers at `512`, `2048`, `4096`, `8192`.

## Acceptance Criteria
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
2. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → `< 1.35 MB` stripped.
3. **Regression parity (no slowdown, identical `generated_ids`):**
   - `0.5B Q8_0` default: `400 tok/s`, exact 16 IDs.
   - `7B Q4_K_M` `P1` solo vs spec `k=4`: exact 64 IDs.
   - `14B Q4_K_M` `P1` solo vs spec `k=6`: exact 64 IDs.
4. **Long-context sweep (RTX 4060 Ti, `max_tokens=64`, `temp=0`, `--prompt P1 --no-print-prompt`):**
   - `0.5B Q8_0`: `prompt_len` = `512`, `2048`, `4096`, `8192`
   - `7B Q4_K_M`: `prompt_len` = `512`, `2048`, `4096`, `8192`
   - `14B Q4_K_M`: `prompt_len` = `512`, `2048`, `4096`, `8192` (plus speculative `k=6` at `4096`!)
   - Report honest table: `model`, `prompt_len`, `ctx_capacity`, `kv_mib`, `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`.
   - Also verify adversarial: `--ctx 16` with `prompt_len=64` fails closed with controlled `Error` (no panic).
5. `git status --porcelain -uall` shows only `hl/runner.hl` and `hl/README.md` (delete `hl/.helios` before reporting).
