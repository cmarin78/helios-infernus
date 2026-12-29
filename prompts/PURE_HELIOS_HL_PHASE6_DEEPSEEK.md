# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 6: Long-Context Benchmark & Batched Prefill

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-ctx`
- **Branch:** `feat/pure-helios-hl-long-ctx` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/runner.hl`
- `hl/README.md`

Do NOT modify `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE6_LONG_CTX_SPEC.md`
2. `hl/runner.hl` around `parse_args`, `alloc_bufs`, `prewarm_batch`, and the prefill loop (`ppos < prompt_len`).

Key facts already verified on `main`:
- `hl/runner.hl` currently sizes KV as `prompt_len + max_tokens + 8` rounded up to multiples of `16`.
- Prefill is currently token-by-token (`run_token`), which makes `4096`-token prefill painfully slow on `7B`/`14B`.
- `BatchGpu` and batched verify shaders already exist in `hl/runner.hl` from Phase 5 — reuse them for chunked batched prefill.
- `prompt_text` concatenates strings in a loop (`O(N^2)` at `4k–8k`); add `--no-print-prompt` to skip it during long-context runs.
- Shader paths MUST remain relative (`"shaders/"` and `"hl/argmax.spv"`). Never hardcode the worktree path.

## Tasks
1. Add `--prompt-len <N>`, `--ctx <N>`, and `--no-print-prompt` to `parse_args()` with fail-closed validation (`--ctx` smaller than `prompt_len + max_tokens + 8` must return `Error`, never panic).
2. Add telemetry lines: `ctx_capacity: <N>`, `prompt_tokens: <N>`, `kv_bytes_alloc: <bytes>`, `prefill_tok_per_s: <val>`.
3. Implement chunked batched prefill reusing the existing `BatchGpu` path (only compute final `output.weight` + argmax on the last token of the last chunk). If `--draft` is set, prefill draft cleanly as well (batched or fast solo for `0.5B`).
4. Verify `helios check hl/runner.hl` (`0 diagnostics`) and `helios build hl/runner.hl -o target/hl-runner` (`< 1.35 MB`).
5. Run regression parity (`0.5B` default `400 tok/s`, `7B P1` solo vs spec `k=4`, `14B P1` solo vs spec `k=6` — byte-identical `generated_ids`).
6. Run the real long-context sweep on RTX 4060 Ti (`max_tokens=64`, `temp=0`, `--prompt P1 --no-print-prompt`):
   - `0.5B Q8_0`, `7B Q4_K_M`, `14B Q4_K_M` at `prompt_len` = `512`, `2048`, `4096`, `8192`.
   - Plus `14B Q4_K_M` speculative `k=6` at `prompt_len=4096`.
   - Record exact numbers (`kv_mib`, `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, `OOM`/error if any) in `hl/README.md`.
7. Test adversarial case: `--prompt P1 --prompt-len 64 --ctx 16` → controlled `Error`, exit != 0, no panic.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Exact `helios check`, `helios build`, and `stat -c %s target/hl-runner`
- Exact regression parity check (`generated_ids` match)
- Full long-context table (`512`, `2048`, `4096`, `8192`) for `0.5B`, `7B`, `14B` + `14B` spec `k=6` @ `4096`
- Adversarial `--ctx 16` output
- Literal note of any bottleneck hit (e.g. `f32` KV VRAM ceiling or batch chunk size)
