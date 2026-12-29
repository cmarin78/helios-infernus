# Pure Helios (`.hl`) Phase 12 — Fix `dev1` (RX 6700 XT) MoE Bottleneck (`Qwen3-30B-A3B` → `70–100 tok/s`)

## Verified Root Cause (Measured on `main` @ `e8a343c`)
Phase 11 instrumentation proved that `dev1` (**AMD RX 6700 XT**, `18` layers + `output.weight`) is **~70% of total `Qwen3-30B-A3B` decode wall time**:
- **`dev0` (`30` layers, RTX 4060 Ti):** **`6.28–7.34 ms/tok`** (`0.21–0.24 ms/layer`).
- **`dev1` (`18` layers + head, RX 6700 XT):** **`14.26–16.95 ms/tok`** (`0.79–0.94 ms/layer` — **`~4×` slower per layer** than `dev0`!).
- **`xfer` (8 KiB hidden state):** only **`0.11 ms/tok`**.

Live `sysfs` check on `/sys/class/drm/card1/device` (`vendor=0x1002`, `RX 6700 XT`):
- `sclk`: `500 MHz *` (max `2725 MHz`)
- `mclk`: `96 MHz *` (max `1000 MHz`)
- `power_dpm_force_performance_level = auto`
- `vram_used = 4.54 GB` / `12.87 GB` (`8.33 GB` free)

**Physics target:** At full bandwidth (`384 GB/s` on RX 6700 XT), `18` MoE layers + `output.weight` (`~1.0 GB` active) is **`~2.6–4.5 ms/tok`**. Combined with `dev0` (`~6.3 ms/tok`), solo **`Qwen3-30B-A3B`** has headroom straight toward **`75–97 tok/s`**!

## Scope (Allowlist)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/moe_ffn_q4k.{comp,spv}`
- `shaders/moe_ffn_q6k.{comp,spv}`
- `shaders/q6_k_matvec.{comp,spv}` (only if `output.weight` / RDNA2 `SPLIT` tuning helps `dev1`)
- `shaders/q4_k_matvec.{comp,spv}` (only if RDNA2 `SPLIT` tuning helps `dev1`)

*(Do NOT modify `q8_0_*`, `softmax_attn_static*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. Do NOT silently require root/`sudo` in `runner.hl` — document DPM behavior clearly and measure with vs without `high` if available to the user. No `git commit` or `git push`.)*

## Tasks
1. **Isolate exact `dev1` breakdown:** measure per-op time on `dev1` (18 MoE layers vs `output.weight` Q6_K vs attention vs router vs `argMax`) + check **`--device 1 --split-device 0`** (swapping primary/secondary roles so **RTX 4060 Ti holds `output.weight` + tail layers**!).
2. **Test RDNA2 (`vendor_id == 0x1002`) shader tuning:**
   - Check occupancy / `SPLIT` / workgroup size on `moe_ffn_q4k`, `moe_ffn_q6k`, and `q6_k_matvec` (`output.weight` on `dev1`).
   - Add vendor-specialized path (`vendor_id == 0x1002`) if it speeds up RX 6700 XT **without regressing NVIDIA RTX 4060 Ti**.
3. **Test `split_layer` sweep + device-order sweep** (`0→1` vs `1→0`, respecting free VRAM on both cards: `15.8 GiB` on `0`, `8.3 GiB` on `1`).
4. **DPM telemetry note:** sample `pp_dpm_sclk` and `pp_dpm_mclk` from `/sys/class/drm/card1/device/` during decode (read-only!) so the report proves whether RX 6700 XT stayed clamped or boosted to `2725 / 1000 MHz`.
5. **Re-run `Qwen3-30B-A3B` (`P1`, `P2`, `NEEDLE 3072 f16`)** and **`qwen2` regressions** (`0.5B` default, `7B P2 dual k=6`, `14B P1 dual k=6`).

## Acceptance Criteria
1. All modified `.spv` pass `spirv-val --target-env vulkan1.0`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. `qwen2` regressions: exact `generated_ids` byte-identical, no slowdown on NVIDIA.
5. **`Qwen3-30B-A3B` Antes (Phase 11) vs Después (Phase 12):**
   - Exact breakdown: `dev0_ms_per_tok`, `dev1_ms_per_tok`, `xfer_ms_per_tok`, `head_ms_per_tok` (or delta with/without head on `dev1`).
   - Device-order comparison (`0→1` vs `1→0`) and best `split_layer`.
   - `sclk`/`mclk` observed on RX 6700 XT during decode.
   - `NEEDLE 3072 f16` verbatim `"velvet glacier"` recall confirmed.
6. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
