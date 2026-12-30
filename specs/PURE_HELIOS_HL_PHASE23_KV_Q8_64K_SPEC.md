# Phase 23 Spec — `Q8_0` KV Cache (`--kv-dtype q8_0`) + Real `32k`/`64k` `NEEDLE` Sweep

## Context
- Repo: `helios-infernus` (`main` at `fb53668`)
- Goal: Enable fast, coherent **`32k`–`64k` context windows** on `RTX 4060 Ti (16 GB)` + `RX 6700 XT (12 GB)` without OOMing dense models or collapsing `tok/s`.
- Why `Q8_0` KV matters (measured `f16` KV math):
  - `Qwen2.5-14B` dense: `16k f16 = 3,087 MiB` → `64k f16 = 12.3 GiB` (+ `8.4 GiB` weights = **OOM on 16 GB**!). With `Q8_0` (`~34/64 = 0.53×` of `f16`!): **`~6.5 GiB`**, fits comfortably on single RTX 4060 Ti!
  - `Qwen3.5-9B` hybrid DeltaNet: `64k f16 ≈ 2.1 GiB` → `64k Q8_0 ≈ 1.1 GiB` (**fits effortlessly on 16 GB!**).
  - `Qwen2.5-7B`: `64k Q8_0 ≈ 1.9 GiB` (vs `3.6 GiB f16`).

## Strict Allowlist
- `hl/runner.hl`
- `hl/server.hl` (only to accept `--kv-dtype q8_0` in CLI validation)
- `shaders/q4_k_qkv.{comp,spv}`
- `shaders/q8_0_qkv.{comp,spv}`
- `shaders/softmax_attn_static.{comp,spv}`
- `shaders/batch_rope_kv.spv` (if updated, document source cleanly)
- `shaders/batch_attn.spv` (if updated, document source cleanly)
- `hl/README.md`
- `hl/README_SERVER.md`

Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push.

## Requirements

### 1. `--kv-dtype q8_0` Support (`KV_Q8` / Per-Block `f16` Scale + `int8` Values)
- Keep `f32` (default) and `f16` **byte-identical** — zero regression on existing parity and speed!
- Add `q8_0` KV cache format for `qwen2` (and `qwen3moe` / `qwen35` if clean — document exactly which architectures support `q8_0` vs fail-closed error!):
  - Per-32-element block (matching `head_dim` divisors: 64 = 2 blocks, 128 = 4 blocks, 256 = 8 blocks): symmetric `int8` quantization (`s = max(|x|) / 127.0`, stored as `f16` scale + 32 `i8` bytes = `34 B` per 32 floats → aligned `36 B` in GPU buffer for race-free `uint` stores!).
  - Exact same logical KV paging / `StreamingLLM` compatibility as `f16`.
  - Fail-closed CLI validation when `--kv-dtype q8_0` is requested on an unsupported architecture or head_dim.
- Verify all modified/new `.spv` pass `spirv-val --target-env vulkan1.0`.

### 2. Real `32k` / `64k` `NEEDLE` Sweep (Antes `f16` vs Después `q8_0`)
Measure `kv_mib`, `load_ms`, `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, and **verbatim `"velvet glacier"` recall** (`NEEDLE`):
1. **`Qwen3.5-9B-Q4_K_M`** (single RTX 4060 Ti): `32k f16` vs `64k f16` (and `q8_0` if supported on `qwen35`).
2. **`Qwen2.5-7B-Instruct-Q4_K_M`** (single RTX 4060 Ti): `32k f16` vs `32k q8_0` vs `64k q8_0`.
3. **`Qwen2.5-14B-Instruct-Q4_K_M`** (single RTX 4060 Ti): `16k f16` vs `32k f16` vs `32k q8_0` vs `64k q8_0` (record exact VRAM fit or clean OOM boundary).
4. **Coherence / parity check:** short `P1`/`P2` `f32` vs `f16` vs `q8_0` (`64` tok greedy) — verify clean coherent output and zero regression in `f32`/`f16` exact IDs.

## Verification Gates
1. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` and `hl/server.hl` → `0` diagnostics.
2. `spirv-val --target-env vulkan1.0` PASS on every touched `.spv`.
3. Build `target/hl-runner` and `target/hl-server` cleanly with `~/.helios/`.
4. Regression check: `Qwen2.5-7B + 0.5B` dual-GPU `k=6` (`f16` / `f32`) still hits `>= 150 tok/s` on P2/SOLAR EN with exact IDs and clean `París`.
5. Update `hl/README.md` and `hl/README_SERVER.md` with the `32k`/`64k` `NEEDLE` tables.
6. Delete `hl/.helios`, clean `SIGTERM` teardown, zero orphan processes/sockets.
