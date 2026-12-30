# Phase 24 Spec — Vectorize `q8_0` KV Attention & Prefill (`32k`/`64k` Speedup)

## Context
- Repo: `helios-infernus` (`main` at `5fb313b`)
- Phase 23 achieved `−43.75%` KV VRAM and ran **`Qwen2.5-14B @ 64k` on a single 16 GB RTX 4060 Ti** with verbatim `"velvet glacier"` recall.
- **Bottleneck exposed in Phase 23:** `q8_0` KV decode & prefill were **`1.3×–1.7×` slower** than `f16` (even though `q8_0` transfers *fewer* bytes!):
  - `Qwen2.5-7B @ 32k`: `f16` `34.02 tok/s` vs `q8_0` `25.84 tok/s` (prefill `145.18` vs `84.69 tok/s`).
  - `Qwen2.5-14B @ 32k`: `f16` `13.61 tok/s` vs `q8_0` `9.26 tok/s` (prefill `59.06` vs `41.77 tok/s`).
  - `Qwen2.5-14B @ 64k`: `q8_0` `5.48 tok/s` (prefill `23.25 tok/s`).
- Root cause: scalar/byte-at-a-time `q8_0` unpacking and repeated scale loads inside `softmax_attn_static` (and `batch_attn` / `batch_rope_kv` / `q4_k_qkv` / `q8_0_qkv`).
- Goal: Make `q8_0` **match or beat `f16`** at `32k` and dramatically lift `64k` decode & prefill `tok/s` while keeping **exact `"velvet glacier"` recall** and **byte-identical `f32`/`f16` parity**.

## Strict Allowlist
- `shaders/softmax_attn_static.{comp,spv}`
- `shaders/batch_attn.spv` (and corresponding source if present/regenerated)
- `shaders/batch_rope_kv.spv`
- `shaders/q4_k_qkv.{comp,spv}`
- `shaders/q8_0_qkv.{comp,spv}`
- `hl/runner.hl` (only if dispatch/grid/spec const changes are needed)
- `hl/README.md`

Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push.

## Technical Targets (measure one change at a time, revert nulls!)
1. **Vectorized `q8_0` K/V loads in `softmax_attn_static`:**
   - Each 32-element block is `9` `u32` words (`word 0` = `f16` scale, `words 1..8` = 32 signed `i8` bytes).
   - Load `words 1..8` as `uvec4` (2× 128-bit coalesced loads per 32-element block instead of 8–32 scalar loads!) and extract signed `i8` via shift/bitfieldExtract (`bitfieldExtract(int(w), ...)`), multiplying the **block dot-product once** by `scale` (instead of scaling every element!).
   - In the V accumulator loop, reuse the `f16` scale once per 32-element block and accumulate with `vec4` lanes.
   - Keep `f32` and `f16` branches **100% unchanged and byte-identical**.
2. **Vectorized `q8_0` in `batch_attn` & `batch_rope_kv` (prefill path):**
   - Same `uvec4` coalesced loads + factor `scale` out of inner 32-element dot loop in `batch_attn` (should lift `7B @ 32k` prefill from `84.69` back toward `145+ tok/s`!).
   - Keep `q4_k_qkv`/`q8_0_qkv` `KV_Q8 = 2` quantization clean and coalesced.
3. **Optional `Split-K` tuning at `32k`/`64k`:** verify whether raising split cap or adjusting `local_size_x` improves RTX 4060 Ti SM occupancy at long contexts (keep only if strictly faster and deterministic).

## Verification Gates
1. `spirv-val --target-env vulkan1.0` PASS on every touched `.spv`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics.
3. Rebuild `target/hl-runner` with `~/.helios/`.
4. **Antes (Phase 23) vs Después (Phase 24) table** (single RTX 4060 Ti, greedy, `NEEDLE`, `--max-tokens 32`):
   - `Qwen2.5-7B @ 32k q8_0` (vs `84.69` prefill / `25.84` decode, recall `"velvet glacier"`).
   - `Qwen2.5-7B @ 64k q8_0` (vs `47.38` prefill / `16.67` decode, recall `"velvet glacier"`).
   - `Qwen2.5-14B @ 32k q8_0` (vs `41.77` prefill / `9.26` decode, recall `"velvet glacier"`).
   - `Qwen2.5-14B @ 64k q8_0` (vs `23.25` prefill / `5.48` decode, recall `"velvet glacier"`).
5. **Regression / parity:** `Qwen2.5-7B + 0.5B` dual-GPU `k=6` (`f32`/`f16`) byte-identical IDs, `>= 160 tok/s` direct P2; `0.5B q8_0` P1 coherent.
6. Update `hl/README.md`, delete `hl/.helios`, clean teardown, zero orphans.
