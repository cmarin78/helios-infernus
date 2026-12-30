# DeepSeek / `omp` Prompt — Phase 24 (Vectorize `q8_0` KV Attention & Prefill)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p24` on branch `feat/pure-helios-hl-p24-q8-kv-vec`.

Read `specs/PURE_HELIOS_HL_PHASE24_Q8_KV_VECTORIZE_SPEC.md` first.

## Strict Allowlist
Only edit:
- `shaders/softmax_attn_static.{comp,spv}`
- `shaders/batch_attn.spv` (and `batch_rope_kv.spv` if changed)
- `shaders/q4_k_qkv.{comp,spv}`, `shaders/q8_0_qkv.{comp,spv}` (if changed)
- `hl/runner.hl` (only if grid/spec-const tuning is needed)
- `hl/README.md`

Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Goal
In Phase 23, `--kv-dtype q8_0` cut VRAM by `−43.75%` (letting `Qwen2.5-14B` run `64k` on 16 GB!) but decoded/prefilled `1.3×–1.7×` **slower** than `f16` due to scalar unpacking and per-element scaling.

Vectorize `q8_0` KV loads (`uvec4` coalesced loads of the 8 packed `i8×4` words per 32-elem block, `bitfieldExtract` signed unpacking, factor the `f16` block scale out of the 32-elem dot product!) in `softmax_attn_static` and `batch_attn` (plus `q4_k_qkv`/`q8_0_qkv` if profiling shows quantization cost).

Keep `f32` and `f16` branches **100% unchanged and byte-identical**. Revert any experiment that doesn't give a reproducible gain.

## Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `spirv-val --target-env vulkan1.0` PASS on every touched `.spv`
- `helios check hl/runner.hl` + build `target/hl-runner` with `~/.helios/`
- Antes (Phase 23) vs Después (Phase 24) table for `7B @ 32k/64k q8_0` and `14B @ 32k/64k q8_0` (`prefill_tok_s`, `decode_tok_s`, verbatim `"velvet glacier"` recall)
- Regression parity: `7B + 0.5B` dual-GPU `k=6` `f32`/`f16` byte-identical IDs, `>= 160 tok/s` P2.
