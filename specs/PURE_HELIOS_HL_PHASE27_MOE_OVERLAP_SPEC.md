# Phase 27 Spec — Async Dual-GPU MoE Pipeline & Transfer Overlap (`Qwen3-30B-A3B` + `gemma-4-26B-A4B`)

## Context
- Repo: `helios-infernus` (`main` at `36a0e94`)
- Head-to-head vs `llama.cpp b12284` CUDA 12.8 (`af070c5`) showed the **single biggest remaining decode gap**:
  - `Qwen3-30B-A3B-Q4_K_M`: Helios `51.7–53.5 tok/s` (`DPM auto`, `dev0=6.1 ms`, `dev1=9.6–12.1 ms`, `xfer=0.19 ms`) vs `llama.cpp CUDA -ncmoe 8` `73.2–73.7 tok/s`. *(With `DPM high`, Helios hits `78.4 tok/s`, already `1.06×` CUDA!)*
  - `gemma-4-26B-A4B-Q4_K_M`: Helios `34.2–34.7 tok/s` (`DPM auto`, `dev0=9.83 ms`, `dev1=18.43 ms`, `xfer=0.22 ms`) vs `llama.cpp CUDA -ncmoe 4` `54.3–54.9 tok/s`. *(With `DPM high`, Helios hits `52.65 tok/s`, `dev0=9.83 ms`, `dev1=8.60 ms` — `0.96×` CUDA!)*
- Why we're leaving ~20–40 tok/s on the table:
  1. Today `dev0` and `dev1` execute **strictly serially**: `dev0` finishes all layers → waits → copies hidden state → `dev1` finishes all layers + head → waits!
  2. When `dev1` runs in `DPM auto`, the idle gap while `dev0` works lets `card1` drop `sclk` to `500 MHz`.
  3. Reusing `cmd_submit` / `cmd_poll` / `cmd_wait` (already used in `hl/runner.hl` for dual-GPU speculative overlap!) lets us **eliminate serialized idle gaps**, overlap host/transfer/dispatch preparation, and explore:
     - **Track A:** Fine-grained async submission (`cmd_submit` on `dev0` without stalling host before `dev1` staging, overlap `dev1` head/cleanup or `argmax` with `dev0` next-step prep, and pre-recorded `dev0`/`dev1` split-layer tuning).
     - **Track B:** Rebalance `split_layer` automatically for `gemma-4-26B-A4B` (`L=19` vs `20` vs `18` within VRAM guard) and test `qwen3moe` (`L=28, 29, 30`).
     - **Track C:** Investigate **self-speculative / Prompt Lookup (`--lookup`)** on `qwen3moe` & `gemma4` MoE? *(Optional — only if clean and low-risk; main win is Track A async overlap + keeping `dev1` warm!)*
     - **Track D:** Investigate **expert-level kernel tuning** (`moe_ffn_q4k` / `moe_ffn_q5_1` / `gemma4_moe_up_q4k` coalesced `uvec4` loads) for genuine per-device speedup independent of DPM!

## Strict Allowlist
- `hl/runner.hl`
- `shaders/moe_ffn_q4k.{comp,spv}` (only if Track D proves a measurable gain with exact parity)
- `shaders/moe_ffn_q6k.{comp,spv}` (only if Track D proves a measurable gain)
- `shaders/moe_ffn_q5_1.{comp,spv}` (only if Track D proves a measurable gain)
- `shaders/gemma4_moe_up_q4k.{comp,spv}` (only if Track D proves a measurable gain)
- `hl/README.md`

Revert any null or regressive experiment immediately. Do **not** touch `sourcelang`, `light-reasoning`, or `kronos`. Do **not** commit or push.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics.
2. `spirv-val --target-env vulkan1.0` PASS on every modified `.spv`.
3. Rebuild `target/hl-runner` with `~/.helios/`.
4. **Antes (main `36a0e94`) vs Después (Phase 27) table** on both MoE models (`P1` and `P2`, 64 tok greedy, report exact `card1` DPM level — do NOT silently claim `high` if `auto`!):
   - `Qwen3-30B-A3B-Instruct-2507-Q4_K_M`: `dev0_ms/tok`, `dev1_ms/tok`, `xfer_ms/tok`, `decode_tok_s`, `split_layer`, exact parity vs baseline `generated_ids`!
   - `gemma-4-26B-A4B-it-UD-Q4_K_M`: `dev0_ms/tok`, `dev1_ms/tok`, `xfer_ms/tok`, `decode_tok_s`, `split_layer`, exact parity vs baseline `generated_ids`!
5. **Regression:** `0.5B` P1 exact 16 IDs, `7B + 0.5B` dual-GPU `k=6` `P2` **`>= 160 tok/s`**, `14B + 0.5B` dual-GPU `k=6` `P1` **`>= 85 tok/s`**, `gemma-4-12b-it` P1 exact 13 IDs.
6. Update `hl/README.md`, delete `hl/.helios`, clean teardown, zero orphans.
