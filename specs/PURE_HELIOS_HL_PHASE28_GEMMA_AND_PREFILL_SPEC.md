# Phase 28 Spec — Beat CUDA on `gemma-4-26B-A4B` Decode + `2×–4×` Prefill Push (`batch=32/64` + Tiled `q4_k_matmul`)

## Context
- Repo: `helios-infernus` (`main` at `660e11d`)
- Current head-to-head vs `llama.cpp b12284` CUDA 12.8:
  - Already **beating CUDA** in decode:
    - `Qwen3.5-9B` solo: **`48.82`** vs `47.83` (`1.02×`)
    - `Qwen3-30B-A3B` dual-GPU (`DPM auto`): **`78.12–78.68`** vs `73.7` (`1.06–1.07×`)
    - `Qwen2.5-7B + 0.5B` dual-GPU `k=6`: **`160.90`** vs `58.34` (`2.76×`)
    - `Qwen2.5-14B + 0.5B` dual-GPU `k=6`: **`87.35`** vs `30.12` (`2.90×`)
  - **Only 2 remaining gaps:**
    1. **`gemma-4-26B-A4B` decode:** `50.29–51.19` vs `54.86 tok/s` (`−6.7%`, literally `~3.7 tok/s` away from 100% decode sweep over CUDA!). Phase 27 touched **zero** shaders.
    2. **`prefill_tok_s` (`12–14×` behind `cuBLAS` at `32k`):** `7B @ 32k` `165.11` vs `2,278.35 tok/s`; `14B @ 32k` `63.55` vs `766.34 tok/s`.

## Strict Allowlist
- `hl/runner.hl`
- `shaders/gemma4_moe_up_q4k.{comp,spv}`
- `shaders/moe_ffn_q5_1.{comp,spv}`
- `shaders/q4_k_matmul.{comp,spv}`
- `shaders/q6_k_matmul.{comp,spv}` (if present/needed for tiled prefill)
- `hl/README.md`

Revert any null or regressive experiment immediately. Do **not** touch `sourcelang`, `light-reasoning`, or `kronos`. Do **not** commit or push.

## Track A — `gemma-4-26B-A4B` Decode > `55 tok/s` (`> 1.00×` CUDA, `DPM auto`)
1. Profile `dev0` (`9.6 ms`) and `dev1` (`8.8–9.4 ms`) breakdown on `gemma-4-26B-A4B` (remember `xfer` rose from `0.24` to `0.57 ms` with keepalive overlap — check if tuning warm chunk cadence reduces `xfer` without letting `card1` drop clock!).
2. Tune **`shaders/gemma4_moe_up_q4k.comp`** and **`shaders/moe_ffn_q5_1.comp`** one hypothesis at a time:
   - Coalesced `uvec4` loads / unrolled block decoding / hoist scales outside inner 32-elem loop.
   - Verify warp/workgroup occupancy on both RTX 4060 Ti (`dev0`) and RX 6700 XT (`dev1`).
3. **Target:** `>= 55 tok/s` on `P1` and `P2` (`DPM auto`, zero sudo, **100% exact `generated_ids` parity** vs `660e11d`).

## Track B — Prefill Push (`batch=32/64` + Tiled `q4_k_matmul` on Vulkan 1.0)
1. Measure current prefill breakdown on **`Qwen2.5-7B` `512` / `4096` / `32k` (`q8_0`)** and **`Qwen2.5-14B` `4096` / `32k` (`q8_0`)** (`chunk_size` vs `q4_k_matmul` vs `batch_attn`!).
2. Raise prefill chunk size from `16` to **`32` / `64`** (where scratch VRAM allows safely, keeping `16` fallback on tight VRAM) so weights are read **`2×–4×` fewer times** during prefill!
3. Tile **`q4_k_matmul`** (and `q6_k_matmul` if hot) in shared memory across the batch dimension (`BK` / `BM` register blocking so each dequantized weight block feeds all tokens in the tile!).
4. Keep `f32`/`f16`/`q8_0` parity **exact** and `NEEDLE 32k` `"velvet glacier"` recall verbatim!
5. **Target:** **`>= 2×` faster prefill** on `7B @ 4k/32k` and `14B @ 4k/32k` (e.g. `7B @ 32k`: `165 → 330–600+ tok/s`!).

## Verification Gates
1. `spirv-val --target-env vulkan1.0` PASS on every modified `.spv`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics.
3. Rebuild `target/hl-runner` with `~/.helios/`.
4. **Antes (`660e11d`) vs Después (Phase 28) tables:**
   - Track A: `gemma-4-26B-A4B` `P1`/`P2` (`dev0`/`dev1`/`xfer`/`tok/s`/`card1` DPM/exact parity).
   - Track B: `7B` (`4k`, `32k q8_0`) and `14B` (`4k`, `32k q8_0`) `prefill_tok_s`, `decode_tok_s`, `"velvet glacier"` recall.
5. **Regression:** `0.5B` P1 exact 16 IDs, `7B + 0.5B` `P2` `>= 160 tok/s`, `14B + 0.5B` `P1` `>= 85 tok/s`, `Qwen3-30B-A3B` `P1`/`P2` `>= 77 tok/s`, `gemma-4-12b-it` P1 exact 13 IDs.
6. Update `hl/README.md`, delete `hl/.helios`, clean teardown, zero orphans.
