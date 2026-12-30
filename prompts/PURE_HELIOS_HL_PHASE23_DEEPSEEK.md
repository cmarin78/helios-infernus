# DeepSeek / `omp` Prompt — Phase 23 (`Q8_0` KV Cache + `32k`/`64k` `NEEDLE` Sweep)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p23` on branch `feat/pure-helios-hl-p23-kv-q8-64k`.

Read `specs/PURE_HELIOS_HL_PHASE23_KV_Q8_64K_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/runner.hl`
- `hl/server.hl` (only `--kv-dtype q8_0` CLI acceptance)
- `shaders/q4_k_qkv.{comp,spv}`, `shaders/q8_0_qkv.{comp,spv}`, `shaders/softmax_attn_static.{comp,spv}`
- `shaders/batch_rope_kv.spv`, `shaders/batch_attn.spv` (if updated for `q8_0`)
- `hl/README.md`, `hl/README_SERVER.md`

Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Tasks
1. **Implement `--kv-dtype q8_0`:**
   - Per-32-element block symmetric `int8` + `f16` scale (`36 B` aligned GPU block) for `qwen2` (and `qwen3moe`/`qwen35` if clean; fail-closed error otherwise).
   - Keep `f32` and `f16` **byte-identical** with zero regression.
   - All modified `.spv` must pass `spirv-val --target-env vulkan1.0`.
2. **Real `32k` / `64k` `NEEDLE` sweep (`"velvet glacier"` recall):**
   - `Qwen3.5-9B`: `32k` and `64k` (`f16`, plus `q8_0` if supported).
   - `Qwen2.5-7B`: `32k f16`, `32k q8_0`, `64k q8_0`.
   - `Qwen2.5-14B`: `16k f16`, `32k f16`, `32k q8_0`, `64k q8_0` (report exact VRAM fit).
   - Report `kv_mib`, `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, and verbatim recall PASS/FAIL.
3. **Regression check:** `Qwen2.5-7B + 0.5B` dual-GPU `k=6` (`f16`/`f32`) exact IDs, `>= 150 tok/s` P2/SOLAR EN, clean `París`.
4. **Update `hl/README.md` & `hl/README_SERVER.md`** with full `32k`/`64k` tables.

## Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `helios check` (`hl/runner.hl`, `hl/server.hl`) + `spirv-val` on touched `.spv`
- Build `target/hl-runner` & `target/hl-server` with `~/.helios/`
- Full Antes (`f16`) vs Después (`q8_0`) `32k`/`64k` tables + parity + recall + clean teardown.
