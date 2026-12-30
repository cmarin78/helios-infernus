# DeepSeek / `omp` Prompt — Phase 25 (`gemma-4-26B-A4B` MoE Dual-GPU Split)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p25` on branch `feat/pure-helios-hl-p25-gemma4-26b`.

Read `specs/PURE_HELIOS_HL_PHASE25_GEMMA4_26B_MOE_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/gguf.hl`
- `hl/runner.hl`
- New shaders in `shaders/` strictly needed for `gemma4` MoE / `Q5_1` (e.g. `shaders/moe_ffn_q5_1.{comp,spv}`, `shaders/gemma4_moe_router.{comp,spv}`)
- `hl/README.md`

Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Goal
Run `/home/cmarin78/Documents/Projects/pi/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (`15.78 GiB`, `gemma4` MoE: `30` layers, `128` experts / `8` active, `25/30` SWA `1024`, `5/30` global `head_kv=2` `head_dim=512`, fused `Q4_K` `ffn_gate_up_exps` + **`Q5_1` `ffn_down_exps`**, shared dense `Q8_0` GeGLU FFN) on **dual-GPU (`--device 0 --split-device 1`)** with exact coherent output, reusing existing `gemma4` + MoE infrastructure.

## Verification & Closing Report
1. `git status --porcelain -uall` and `git diff --name-only HEAD`
2. `spirv-val --target-env vulkan1.0` PASS on every new/modified `.spv`
3. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics
4. Build `target/hl-runner` with `~/.helios/`
5. Live E2E on `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`:
   - `P1` (must output **Paris** coherently), `P2` (64 tok greedy coherent), `NEEDLE 3072 f16` (`"velvet glacier"` recall).
   - Report exact `split_layer`, `dev0_ms`, `dev1_ms`, `xfer_ms`, `kv_mib`, `load_ms`, `prefill_tok_s`, `decode_tok_s`, and `card1` DPM level.
6. Regression check: `gemma-4-12b-it` `P1` coherent, `0.5B` `P1` exact IDs, `7B + 0.5B` `P2` `>= 155 tok/s`.
7. Clean teardown, zero orphans.
