# Prompt for `omp` (DeepSeek) — Phase 15A: Batched Prefill for `qwen35` & `gemma4`

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p15a`
- **Branch:** `feat/pure-helios-hl-hybrid-batch` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST — parallel-safe with Phase 15B)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/batch_geglu.{comp,spv}` (optional new)
- `shaders/deltanet_chunk.{comp,spv}` (optional new)

Do NOT touch `hl/server.hl`, `hl/README_SERVER.md`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Verified Phase 13/14 Baselines (`main` @ `0b1cc08`)
- `Qwen3.5-9B` (`qwen35`): `4096` prefill **`97,078 ms`** · `8192` prefill **`213,054 ms`** (`33.11 tok/s` decode) · `NEEDLE 3072` prefill **`71,381 ms`** (`"velvet glacier"` verbatim).
- `gemma-4-12b-it` (`gemma4`): `4096` prefill **`164,287 ms`** · `8192` prefill **`372,905 ms`** (`18.10 tok/s` decode) · `NEEDLE 3072` prefill **`118,354 ms`** (`"velvet glacier"` verbatim).

## Tasks
1. Implement chunked batched prefill (`batch <= 16`) for `gemma4` (`FFN` + `Q/K/V/O` matmul reuse existing `q4_k_matmul`/`q6_k_matmul`, optional `batch_geglu.spv`).
2. Implement chunked batched prefill (`batch <= 16`) for `qwen35` (batched `FFN` + full-attention layers + `deltanet_chunk` or fast batched projections + sequential recurrent update).
3. Verify `spirv-val --target-env vulkan1.0` on any new `.spv`, `helios check hl/runner.hl`, `helios build hl/runner.hl -o target/hl-runner`, and `stat -c %s target/hl-runner`.
4. Run regression parity (`0.5B` default, `Qwen3.5-9B P1`, `gemma-4-12b-it P1`).
5. Run Antes vs Después (`4096`, `8192`, `NEEDLE 3072`, `--kv-dtype f16`) for both `Qwen3.5-9B` and `gemma-4-12b-it`, and update `hl/README.md`.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `spirv-val`, `helios check`, `helios build`, and binary size
- Regression parity table (3 rows, byte-identical IDs)
- Antes vs Después prefill & decode table (`4096`, `8192`, `NEEDLE 3072`) for both `Qwen3.5-9B` and `gemma-4-12b-it`
