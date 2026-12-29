# DeepSeek / `omp` Prompt — Phase 19 (Real `enable_thinking: false` + Single/Dual-GPU `tok/s` Pass)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p19` on branch `feat/pure-helios-hl-p19-fast-speed`.

Read `specs/PURE_HELIOS_HL_PHASE19_FAST_NOTHINK_SPEED_SPEC.md` first.

## Rules
- Stay inside the spec's allowed files (`hl/server.hl`, `hl/README_SERVER.md`, `hl/README.md`, and optionally `hl/runner.hl` + `shaders/q5_k_matvec.{comp,spv}` / `shaders/deltanet_step.{comp,spv}` **only** if a change produces a real measured `tok/s` win with exact greedy parity).
- Revert any null/regressive shader experiment before finishing.
- Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.
- Never kill ComfyUI or pre-existing ports `:8081`/`:8082`. Always tear down your own ephemeral servers cleanly.

## Tasks
1. **Track A — Real `Fast (no think)` (`hl/server.hl`):**
   - Parse optional `enable_thinking` (boolean, default `true`) in `/v1/chat/completions` (also accept `chat_template_kwargs.enable_thinking`).
   - When `false`, append `<think>\n</think>\n` immediately after `<|im_start|>assistant\n` (do NOT append `/no_think` to the user message).
   - Update UI `Fast (no think)` checkbox to send `"enable_thinking": false`.
   - Verify live on `Qwen3.5-9B`: `enable_thinking: false` produces **zero `<think>`** output and cuts tokens/wall-time sharply vs `true`.
2. **Track B — Single-GPU `tok/s` pass (`Qwen3.5-9B`, RTX 4060 Ti):**
   - Profile baseline (`42.8 tok/s` vs `54.3` BW roof).
   - Test targeted optimizations one at a time on `q5_k_matvec` / `deltanet_step` (keep only measurable gains `> +2%` with exact greedy parity).
3. **Track C — Dual-GPU `tok/s` pass:**
   - Sweep feasible `--split-layer` values on `Qwen3-30B-A3B` (`dev0`/`dev1`/`xfer`/`tok/s`); report exact `power_dpm_force_performance_level` of `card1`.
   - Sweep `--draft-k` `4, 6, 8` on `Qwen2.5-7B` + `0.5B` (P1, Spanish UTF-8, P2) and confirm no regression vs `154.5 tok/s` (`P2`, `k=6`).
4. **Docs:** Update `hl/README_SERVER.md` (and `hl/README.md` if Track B/C improved numbers) with the measured Antes vs Después tables.

## Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `helios check` (+ `spirv-val` for any touched `.spv`) and `node --check` on inline JS
- Build with `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`
- Full Antes vs Después tables for Tracks A, B, and C with literal numbers and parity confirmation.
