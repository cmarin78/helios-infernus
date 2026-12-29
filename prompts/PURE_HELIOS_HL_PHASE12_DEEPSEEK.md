# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 12: Fix `dev1` (RX 6700 XT) MoE Bottleneck

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p12`
- **Branch:** `feat/pure-helios-hl-dev1-rdna2` (base `main`)
- **Model:** `/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`17.28 GiB`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/moe_ffn_q4k.{comp,spv}`
- `shaders/moe_ffn_q6k.{comp,spv}`
- `shaders/q6_k_matvec.{comp,spv}` (only if needed for RDNA2 `output.weight` tuning)
- `shaders/q4_k_matvec.{comp,spv}` (only if needed for RDNA2 tuning)

Do NOT touch `q8_0_*`, `softmax_attn_static*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. Do NOT use `sudo`.

## Context & Verified Root Cause (`main` @ `e8a343c`)
- `dev0` (`30` layers, RTX 4060 Ti): **`6.28–7.34 ms/tok`** (`0.21–0.24 ms/layer`).
- `dev1` (`18` layers + `output.weight`, RX 6700 XT): **`14.26–16.95 ms/tok`** (`0.79–0.94 ms/layer` — **`~4×` slower per layer**!).
- `xfer`: **`0.11 ms/tok`**.
- Live `sysfs` on RX 6700 XT (`card1`, `vendor=0x1002`): `sclk=500 MHz` (max `2725`), `mclk=96 MHz` (max `1000`), `dpm_level=auto`, `4.54 GB / 12.87 GB` used by desktop.

## Tasks
1. **Diagnose `dev1` honestly:**
   - Measure `output.weight` (`q6_k_matvec`) + `argmax` share on `dev1` vs the 18 MoE layers.
   - Sample read-only `/sys/class/drm/card1/device/pp_dpm_{sclk,mclk}` during decode.
   - Test swapping device order: **`--device 1 --split-device 0`** (putting `output.weight` + heavy tail layers on RTX 4060 Ti `16 GB` and head/fewer layers on RX 6700 XT `8.3 GB` free!).
2. **Tune RDNA2 (`vendor_id == 0x1002`)** where measured evidence shows a win (`moe_ffn_q4k`, `moe_ffn_q6k`, `q6_k_matvec`, `q4_k_matvec`) using specialization constants so **NVIDIA RTX 4060 Ti has zero regression**.
3. Optimize auto `split_layer` / device-role heuristic when VRAM and measured throughput justify it.
4. Verify:
   - `spirv-val --target-env vulkan1.0` on all modified `.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
5. Run:
   - `qwen2` regressions (`0.5B` default, `7B P2 dual k=6`, `14B P1 dual k=6`) — byte-identical IDs.
   - `Qwen3-30B-A3B` Antes (Phase 11) vs Después (Phase 12): `P1`, `P2`, `NEEDLE 3072 f16` (confirm verbatim `"velvet glacier"` recall!).
6. Update `hl/README.md` with findings and exact Antes vs Después numbers.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Exact `dev1` breakdown (`output.weight` vs MoE layers), observed `sclk`/`mclk` on RX 6700 XT, and `0→1` vs `1→0` comparison
- `spirv-val`, `helios check`, `helios build`, and binary size
- `qwen2` regression parity (3 rows)
- `Qwen3-30B-A3B` Antes vs Después table (`P1`, `P2`, `NEEDLE 3072 f16`)
- Honest note if `dpm_level=auto` on Linux/RADV remains the ceiling (and exact one-liner command the user can run if they want to test `high` DPM manually)
