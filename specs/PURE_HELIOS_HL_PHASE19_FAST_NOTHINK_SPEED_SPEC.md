# Phase 19 Spec — Real `enable_thinking: false` Prefill + Final Single/Dual-GPU `tok/s` Pass

## Context
- Repo: `helios-infernus` (`main` at `a6af1c6`)
- Goal: Final focused fix + measured speed push before integrating `helios-infernus` into Synap.
- Prior live scoreboard (same solar-system HTML prompt, RTX 4060 Ti + RX 6700 XT):
  - `Qwen2.5-7B` dual-GPU spec `k=6`: **`154.5 tok/s`**, `TTFT 628 ms`, `γ 0.734`, `668 tok`.
  - `Qwen2.5-14B` dual-GPU spec `k=6`: **`83.4 tok/s`**, `TTFT 721 ms`, `γ 0.691`, `940 tok`.
  - `Qwen3-30B-A3B` dual-GPU split (`DPM auto`): **`70.2 tok/s`**, `TTFT 637 ms`, `1,873 tok` (`78.4 tok/s` with `DPM high`).
  - `Qwen3.5-9B` single RTX 4060 Ti: **`42.8 tok/s`**, `TTFT 475 ms`, `3,231 tok` (still emitted `<think>` even with `Fast (no think)` checked because this GGUF ignored `/no_think` appended to the user message!).

## Allowed Files
- `hl/server.hl`
- `hl/runner.hl` (only if Track B/C proves a measurable `tok/s` win with exact parity)
- `shaders/q5_k_matvec.{comp,spv}` (only if Track B measures a real `qwen35` speedup)
- `shaders/deltanet_step.{comp,spv}` (only if Track B measures a real `qwen35` speedup)
- `hl/README_SERVER.md`
- `hl/README.md`

Revert any shader/runner experiment that yields null or regressive `tok/s` or breaks greedy parity. Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push.

## Track A — Real `Fast (no think)` via `<think>\n</think>\n` Assistant Prefill (`hl/server.hl`)
- Support optional boolean `enable_thinking` (default `true`) and/or `chat_template_kwargs.enable_thinking` in `POST /v1/chat/completions`.
- When `enable_thinking` is `false`, append `<think>\n</think>\n` immediately after `<|im_start|>assistant\n` in `hl/server.hl` (around line 511) instead of appending ` /no_think` to the user message.
- Update the built-in UI `Fast (no think)` checkbox to send `enable_thinking: false` in the API payload (remove the `/no_think` text append).
- Verify live on `Qwen3.5-9B`:
  - With `enable_thinking: false` (default off vs on): response starts directly with answer/HTML (zero `<think>` preamble), significantly fewer generated tokens, and clean rendering.
  - With `enable_thinking: true` (default): behavior unchanged.

## Track B — Single-GPU `tok/s` Push (`Qwen3.5-9B` on RTX 4060 Ti)
Baseline: `42.8 tok/s` (`5.3 GB` / `288 GB/s` = `54.3` BW roof → `79%`).
1. Measure per-layer bottleneck honestly (DeltaNet `deltanet_step`, `q5_k_matvec`, `qwen35_attn_gate`, head/barriers).
2. Test **one hypothesis at a time** (e.g. `q5_k_matvec` `uvec4` coalesced loads / row-per-warp tuning, or `deltanet_step` warp/shared-memory reduction).
3. Keep **only** changes that deliver a reproducible `tok/s` gain (`> +2%`) with **exact greedy token parity** vs baseline on P1/P2/solar-system prompt. Revert null experiments immediately.

## Track C — Dual-GPU `tok/s` Push (`Qwen3-30B-A3B` Split + `Qwen2.5-7B` Spec)
1. **`Qwen3-30B-A3B` dual-GPU split:** sweep feasible `--split-layer` values (`28, 29, 30, 31, 32` where VRAM allows without spilling) and report exact `dev0_ms`, `dev1_ms`, `xfer_ms`, `tok/s`. Note `DPM auto` vs `high` (do not run `sudo` unless already available; report exact current `power_dpm_force_performance_level`).
2. **`Qwen2.5-7B` + `0.5B` dual-GPU spec:** sweep `--draft-k` (`4, 6, 8`) on P1/Spanish/P2 and report `tok/s` and `γ`. Confirm no regression vs `154.5 tok/s` (`P2`, `k=6`).

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl` (and `hl/runner.hl` if modified) → `0` diagnostics.
2. Any modified `.spv` passes `spirv-val --target-env vulkan1.0`.
3. Rebuild `target/hl-server` (and `target/hl-runner` if modified) with matching `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`.
4. Inline JS from `GET /` passes `node --check`.
5. Live E2E Antes vs Después table for:
   - `Qwen3.5-9B` (`enable_thinking: true` vs `false`, plus any kept Track B win, exact greedy parity check).
   - `Qwen3-30B-A3B` split-layer sweep (`dev0`/`dev1`/`xfer`/`tok/s`).
   - `Qwen2.5-7B` + `0.5B` spec (`k=4,6,8`, `tok/s`, `γ`, clean Spanish UTF-8).
6. Clean `SIGTERM` teardown, zero orphan `hl-runner`/`hl-server` processes, `hl/.helios` removed, exact `git status --porcelain -uall` reported.
