# DeepSeek / `omp` Prompt — Phase 28 (`gemma-4-26B` > CUDA Decode + Prefill `batch=32/64` & Tiled `q4_k_matmul`)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p28` on branch `feat/pure-helios-hl-p28-gemma-prefill`.

Read `specs/PURE_HELIOS_HL_PHASE28_GEMMA_AND_PREFILL_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/runner.hl`
- `shaders/gemma4_moe_up_q4k.{comp,spv}`, `shaders/moe_ffn_q5_1.{comp,spv}`, `shaders/q4_k_matmul.{comp,spv}`, `shaders/q6_k_matmul.{comp,spv}`
- `hl/README.md`

Revert any null/regressive experiment. Do **not** touch `sourcelang`, `light-reasoning`, or `kronos`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Tasks
1. **Track A — `gemma-4-26B-A4B` decode `>= 55 tok/s` (`> 1.00×` CUDA, `DPM auto`):**
   - Tune `gemma4_moe_up_q4k` + `moe_ffn_q5_1` (`uvec4` coalesced loads, hoisted scales, occupancy) and warm chunk cadence (`xfer` `0.60 → ~0.25 ms`).
   - Exact `generated_ids` parity vs `660e11d`.
2. **Track B — Prefill `>= 2×` faster (`batch=32/64` + tiled `q4_k_matmul`):**
   - Profile `7B` & `14B` prefill (`4k`, `32k q8_0`).
   - Raise prefill chunk size to `32`/`64` (keeping safe VRAM fallback) and tile `q4_k_matmul` so each dequantized weight block serves the entire token tile in shared memory/registers.
   - Verify verbatim `"velvet glacier"` recall on `32k q8_0`.

## Verification & Closing Report
1. `git status --porcelain -uall` and `git diff --name-only HEAD`
2. `spirv-val --target-env vulkan1.0` PASS on every modified `.spv`
3. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics
4. Build `target/hl-runner` with `~/.helios/`
5. Antes vs Después tables for Track A (`gemma-4-26B-A4B`) and Track B (`7B`/`14B` `4k` & `32k q8_0`).
6. Regression: `0.5B` exact 16 IDs, `7B+0.5B` `P2` `>= 160`, `14B+0.5B` `P1` `>= 85`, `Qwen3-30B-A3B` `>= 77`, `gemma-4-12b-it` exact 13 IDs.
7. Clean teardown, zero orphans.
