# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 8: GQA-Grouped Attention (`[n_head_kv, 1, 1]`)

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p8`
- **Branch:** `feat/pure-helios-hl-gqa-attn` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `shaders/softmax_attn_static.comp`
- `shaders/softmax_attn_static.spv`
- `hl/runner.hl`
- `hl/README.md`

Do NOT modify `q4_k_qkv`, `q8_0_qkv`, `rope`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE8_GQA_ATTN_SPEC.md`
2. `shaders/softmax_attn_static.comp`
3. In `hl/runner.hl`: `sh_attn` dispatches (lines ~1016–1090, ~1964) and `embedded_attn_b64`.

## Verified Phase 7 Baselines (RTX 4060 Ti, `P1`, 64 tok, `f32` KV)
| Model | `512` (prefill / decode) | `2048` (prefill / decode) | `4096` (prefill / decode) | `8192` (prefill / decode) |
| :--- | ---: | ---: | ---: | ---: |
| `0.5B Q8_0` | `250 ms` / `266.67 tok/s` | `1500 ms` / `145.45 tok/s` | `4400 ms` / `88.89 tok/s` | `14550 ms` / `50.79 tok/s` |
| `7B Q4_K_M` | `1520 ms` / `51.61 tok/s` | `8520 ms` / `39.26 tok/s` | `24330 ms` / `29.63 tok/s` | `77380 ms` / `20.00 tok/s` |
| `14B Q4_K_M` | `3050 ms` / `26.45 tok/s` | `17280 ms` / `19.81 tok/s` | `49130 ms` / `14.78 tok/s` | `153670 ms` / `9.85 tok/s` |

## Tasks
1. **Rewrite `shaders/softmax_attn_static.{comp,spv}`** to group by `n_head_kv` (reading each `K[t]` and `V[t]` row **once** across all `group = n_head / n_head_kv` query heads: `7` on `0.5B`/`7B`, `5` on `14B`).
   - Watch SM occupancy! `0.5B` has only `2` KV heads and `7B` has `4` KV heads (RTX 4060 Ti has `34` SMs). If needed, use Split-K over `t` or multiple workgroups per KV head so `0.5B` and `7B` don't lose occupancy!
   - Keep **identical bindings (0..6) and push constant layout** (do NOT change KV storage dtype; stay `f32`).
   - Compile with `glslangValidator -V --target-env vulkan1.0` and verify with `spirv-val --target-env vulkan1.0`.
2. **Update `embedded_attn_b64` in `hl/runner.hl`** to also group by `n_head_kv` with online-softmax so long-context batched prefill (`14B @ 8k`) speeds up sharply too.
3. **Update `sh_attn` dispatch grids in `hl/runner.hl`**. Keep shader paths relative (`"shaders/"` and `"hl/argmax.spv"`).
4. Verify:
   - `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
5. Run regression parity (`0.5B` default `400 tok/s`, `7B P2` dual `k=6`, `14B P1` dual `k=6` — byte-identical `generated_ids`) and the full long-context sweep (`512`, `2048`, `4096`, `8192`) for `0.5B`, `7B`, `14B`.
6. Update `hl/README.md` with the Antes (Phase 7) vs Después (Phase 8) table.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Exact `spirv-val`, `helios check`, `helios build`, and binary size
- Short-context parity (`0.5B`, `7B P2 dual k=6`, `14B P1 dual k=6`)
- Long-context Antes (Phase 7) vs Después (Phase 8) table (`prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`) for `0.5B`, `7B`, `14B` at `512`, `2048`, `4096`, `8192`
- Honest note of remaining bottleneck (e.g., `f32` KV VRAM ceiling for `16k–32k`)
