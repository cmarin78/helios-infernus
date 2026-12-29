# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 11: Batched MoE Prefill & Decode Tuning (`Qwen3-30B-A3B`)

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p11`
- **Branch:** `feat/pure-helios-hl-moe-perf` (base `main`)
- **Model:** `/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`17.28 GiB`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/moe_ffn_q4k.{comp,spv}`
- `shaders/moe_ffn_q6k.{comp,spv}`
- `shaders/moe_router.{comp,spv}`
- `shaders/qk_norm.{comp,spv}`
- `shaders/moe_ffn_batch_q4k.{comp,spv}` (optional new)

Do NOT modify existing `qwen2` shaders, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE11_MOE_PERF_SPEC.md`
2. In `hl/runner.hl`: the `qwen3moe` forward/record loop and dual-GPU split handoff.
3. `shaders/moe_ffn_q4k.comp`, `shaders/moe_ffn_q6k.comp`, `shaders/moe_router.comp`, `shaders/qk_norm.comp`.

Verified Phase 10 baseline (`main` @ `1f35996`, binary `1,446,896 B`):
- `Qwen3-30B-A3B` `P1` (`split_layer: 30`): `46.04 tok/s` (`decode_ms: 1390`, `prefill_ms: 370`, `load_ms: 34220`).
- `Qwen3-30B-A3B` `4096 f16`: `prefill_ms: 154,670` (token-by-token!).
- Hardware bandwidth note: `~1.9 GB` active weights/token vs `288 GB/s` (RTX 4060 Ti) + `384 GB/s` (RX 6700 XT) → huge headroom above `46 tok/s`!

## Tasks
1. Instrument `dev0_ms`, `dev1_ms`, `xfer_ms`, and barrier count per MoE layer to pinpoint where the `21.7 ms/tok` goes.
2. Optimize solo MoE decode (cut redundant barriers, tune `moe_ffn_q4k`/`q6k` occupancy/coalescing, and test `split_layer` balance across the two GPUs within available VRAM).
3. Implement chunked batched MoE prefill (`batch <= 16`) so `4096`-token prefill drops sharply from `154.67 s`.
4. Add a concise non-cyclic **needle recall** verification (`--kv-dtype f16`, synthetic fact buried inside `~2k–4k` context, inspired by `3090-overkill`).
5. Verify:
   - `spirv-val --target-env vulkan1.0` on all modified/new `.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
6. Run `qwen2` regression parity (`0.5B` default `400 tok/s`, `7B P2 dual k=6` `~156–160 tok/s`, `14B P1 dual k=6` `~85–88 tok/s`) and `Qwen3-30B-A3B` Antes vs Después table (`P1`/`P2` + `512`/`2048`/`4096 f16` + needle recall).
7. Update `hl/README.md` with the Phase 11 results.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Breakdown of `dev0_ms`, `dev1_ms`, `xfer_ms`, and barriers/layer (Antes vs Después)
- `spirv-val`, `helios check`, `helios build`, and binary size
- `qwen2` regression parity (3 rows)
- `Qwen3-30B-A3B` Antes vs Después table (`P1`, `P2`, `512`, `2048`, `4096 f16`)
- Literal non-cyclic needle recall result & free VRAM note
