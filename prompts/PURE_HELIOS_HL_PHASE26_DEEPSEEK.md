# DeepSeek / `omp` Prompt — Phase 26 (Prompt Lookup / N-gram Speculative — 0 VRAM Extra, Lossless)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p26` on branch `feat/pure-helios-hl-p26-prompt-lookup`.

Read `specs/PURE_HELIOS_HL_PHASE26_PROMPT_LOOKUP_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/runner.hl`
- `hl/server.hl` (optional: forward `--lookup` / `--lookup-k` / `--lookup-n` cleanly)
- `hl/README.md`
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Goal
Implement **Prompt Lookup / N-gram Speculative Decoding** (`--lookup`, `--lookup-k 6`, `--lookup-n 3`) reusing the existing batched verify path in `hl/runner.hl` with **`0` extra VRAM**, **`0` extra persistent GPU handles** (bypasses the `1024`-handle limit that blocked `14B + 0.5B`!), and **100% byte-identical greedy parity**.

## Verification & Closing Report
1. `git status --porcelain -uall` and `git diff --name-only HEAD`
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` (and `hl/server.hl` if touched) → `0` diagnostics
3. Build `target/hl-runner` (and `target/hl-server` if touched) with `~/.helios/`
4. **Antes (solo) vs Después (`--lookup --lookup-k 6`)** on **single RTX 4060 Ti**:
   - `Qwen2.5-14B`: `P1`, `P2`, realistic code-edit/refactor prompt, `NEEDLE 32k q8_0` (`"velvet glacier"` recall), Spanish UTF-8.
   - `Qwen2.5-7B`: `P2`, code-edit/refactor prompt, `NEEDLE 32k q8_0`.
   - Report `tok/s`, speedup vs solo, `lookup_hits`, `lookup_drafted`, `lookup_accepted`, `spec_gamma`, `VRAM MiB` delta (`0`), and **byte-identical ID parity**!
5. Regression: `7B + 0.5B` `--draft` dual-GPU `k=6` `>= 155–160 tok/s` P2 exact IDs; `0.5B` P1 exact 16 IDs.
6. Clean teardown, zero orphans.
