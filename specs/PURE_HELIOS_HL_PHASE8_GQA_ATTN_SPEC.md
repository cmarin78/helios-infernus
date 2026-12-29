# Pure Helios (`.hl`) Phase 8 — GQA-Grouped Attention (`[n_head_kv, 1, 1]`)

## Goal
Eliminate the **5×–7× redundant KV cache reads** discovered in Phase 7 by rewriting both:
1. **Decode attention** (`shaders/softmax_attn_static.{comp,spv}`)
2. **Batched prefill/verify attention** (`embedded_attn_b64` in `hl/runner.hl`)

to dispatch **`[n_head_kv, 1, 1]`** (one workgroup per KV head instead of one per query head), reading each `K[t]` and `V[t]` row **ONCE** from VRAM and reusing it across all `group = n_head / n_head_kv` query heads (`7` on `0.5B`/`7B`, `5` on `14B`) in registers/shared memory!

## Why This First (Before `f16` KV)
- Changing KV storage from `f32` to `f16` touches all writers (`q4_k_qkv`, `q8_0_qkv`, `embedded_rope_b64`) and all readers.
- **GQA grouping alone** touches **ZERO** KV writers, keeps **`f32` precision**, preserves 100% binding/push-constant compatibility, and cuts **`14B @ 8k` KV traffic from `~15.5 GiB/tok` down to `~3.1 GiB/tok` (`5×` reduction)** and **`0.5B`/`7B` by `7×`!**
- With `~3.1 GiB` KV + `~8.4 GiB` weights = `~11.5 GiB/tok` on RTX 4060 Ti (`288 GB/s`), theoretical `14B @ 8k` decode improves from **`~9.8 tok/s` toward `~20+ tok/s`**!

## Scope (Allowlist)
- `shaders/softmax_attn_static.comp`
- `shaders/softmax_attn_static.spv` (compiled with `glslangValidator -V --target-env vulkan1.0` + verified with `spirv-val --target-env vulkan1.0`)
- `hl/runner.hl`
- `hl/README.md`

*(Do NOT modify `q4_k_qkv`, `q8_0_qkv`, `rope`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Required Changes
1. **`shaders/softmax_attn_static.{comp,spv}`:**
   - Dispatch grid changes from `[n_head, 1, 1]` to `[n_head_kv, 1, 1]` (or `[n_head_kv, n_splits, 1]` if Split-K across `t` improves SM occupancy on `0.5B` which has only `2` KV heads!).
     - **Important note on `0.5B` (`n_head_kv = 2`) and `7B` (`n_head_kv = 4`):** RTX 4060 Ti has `34` SMs. Dispatching only `2` workgroups on `0.5B` would starve the GPU!
     - Use a **larger workgroup** or **group-paired tiling** (e.g. `group` warps per KV head, or **Split-K / tile over `t`** with a tiny reduction scratch inside the existing `scores` buffer which is already `n_head * capacity * 4 B` and unused by online-softmax!) so ALL SMs stay saturated even when `n_head_kv = 2` or `4`!
   - Keep **identical bindings (0..6) and push constant layout**.
   - Share each `K[t]` and `V[t]` load across all `group = n_head / n_head_kv` query heads of that KV head.
   - Compile with `glslangValidator -V --target-env vulkan1.0` and verify with `spirv-val --target-env vulkan1.0`.
2. **Batched attention (`embedded_attn_b64` in `hl/runner.hl`):**
   - Update batched prefill/verify attention to group by `n_head_kv` with online-softmax so `14B @ 8k` prefill also stops re-reading `K`/`V` `5×` per token.
3. **`hl/runner.hl`:**
   - Update dispatch grids for `sh_attn` (both single-token and batched).
   - Keep shader paths relative (`"shaders/"` and `"hl/argmax.spv"`).

## Acceptance Criteria
1. `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv` → PASS.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. **Regression parity (exact `generated_ids` byte-identical to Phase 7):**
   - `0.5B Q8_0` default: `400 tok/s`, exact 16 IDs.
   - `7B Q4_K_M` `P1` solo + `P2` dual-GPU `k=6` (`~160 tok/s`).
   - `14B Q4_K_M` `P1` solo + `P1` dual-GPU `k=6` (`~86–88 tok/s`).
5. **Long-context sweep Antes (Phase 7) vs Después (Phase 8)** (`--prompt P1 --max-tokens 64 --no-print-prompt`):
   - `0.5B Q8_0`, `7B Q4_K_M`, `14B Q4_K_M` at `512`, `2048`, `4096`, `8192`.
   - Report both **`prefill_ms` (`prefill_tok_s`)** and **`decode_ms` (`decode_tok_s`)**.
6. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
