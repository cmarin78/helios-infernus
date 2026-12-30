# DeepSeek / `omp` Prompt — Phase 27 (Async Dual-GPU MoE Pipeline & Kernel Tuning)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p27` on branch `feat/pure-helios-hl-p27-moe-overlap`.

Read `specs/PURE_HELIOS_HL_PHASE27_MOE_OVERLAP_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/runner.hl`
- `shaders/moe_ffn_q4k.{comp,spv}`, `shaders/moe_ffn_q6k.{comp,spv}`, `shaders/moe_ffn_q5_1.{comp,spv}`, `shaders/gemma4_moe_up_q4k.{comp,spv}` (only if a measured gain `> +2%` with exact parity)
- `hl/README.md`

Revert any null/regressive experiment. Do **not** touch `sourcelang`, `light-reasoning`, or `kronos`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Goal
Close the remaining MoE decode gap vs `llama.cpp b12284` CUDA 12.8 on:
- **`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`** (currently `51.7–53.5 tok/s` `DPM auto`, `78.4` `DPM high`, vs CUDA `73.7`).
- **`gemma-4-26B-A4B-it-UD-Q4_K_M`** (currently `34.2–34.7 tok/s` `DPM auto`, `52.65` `DPM high`, vs CUDA `54.9`).

Focus on:
1. Async `cmd_submit`/`cmd_poll`/`cmd_wait` overlap & minimizing serialized `dev0 → xfer → dev1` stalls (plus safe `split_layer` tuning inside VRAM guard).
2. One-hypothesis-at-a-time MoE shader micro-opts (`uvec4` coalesced loads / occupancy on `moe_ffn_q4k`, `moe_ffn_q5_1`, `gemma4_moe_up_q4k`) — keep **only** reproducible gains with **100% exact greedy ID parity**.

## Verification & Closing Report
1. `git status --porcelain -uall` and `git diff --name-only HEAD`
2. `spirv-val --target-env vulkan1.0` PASS on every modified `.spv`
3. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics
4. Build `target/hl-runner` with `~/.helios/`
5. Antes vs Después table for `Qwen3-30B-A3B` and `gemma-4-26B-A4B` (`P1`/`P2`, `dev0`/`dev1`/`xfer`, `tok/s`, `card1` DPM level, exact parity).
6. Regression: `0.5B` P1 exact IDs, `7B + 0.5B` P2 `>= 160 tok/s`, `14B + 0.5B` P1 `>= 85 tok/s`, `gemma-4-12b-it` P1 exact 13 IDs.
7. Clean teardown, zero orphans.
