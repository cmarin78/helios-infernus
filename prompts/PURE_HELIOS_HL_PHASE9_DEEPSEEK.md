# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 9: `f16` KV (`packHalf2x16`) + StreamingLLM

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p9`
- **Branch:** `feat/pure-helios-hl-f16kv-streaming` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `shaders/q4_k_qkv.comp` + `shaders/q4_k_qkv.spv`
- `shaders/q8_0_qkv.comp` + `shaders/q8_0_qkv.spv`
- `shaders/softmax_attn_static.comp` + `shaders/softmax_attn_static.spv`
- `hl/runner.hl`
- `hl/README.md`

Do NOT modify `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE9_F16KV_STREAMING_SPEC.md`
2. KV write sites in `shaders/q4_k_qkv.comp` (~410–435) and `shaders/q8_0_qkv.comp` (~190–210)
3. `shaders/softmax_attn_static.comp` and `hl/runner.hl` (`parse_args`, `alloc_bufs`, `pages`, `embedded_rope_b64`, `embedded_attn_b64`).

## Verified Phase 8 Baselines (RTX 4060 Ti, `f32` KV, `P1`, 64 tok)
- `0.5B`: default `400 tok/s` · `8192`: `9520 ms` prefill / `256.00 tok/s` decode (`193.9 MiB` KV)
- `7B`: `P2 dual k=6` `156–160 tok/s` · `8192`: `32100 ms` prefill / `44.76 tok/s` decode (`904.8 MiB` KV)
- `14B`: `P1 dual k=6` `85–88 tok/s` · `8192`: `74870 ms` prefill / `20.25 tok/s` decode (`3102.0 MiB` KV)

## Key Technical Guardrail
- Use **core GLSL `packHalf2x16` / `unpackHalf2x16`** over `uint[]` buffers (**100% `vulkan1.0` core**, zero extensions!).
- Guard `f16` behind a Vulkan **specialization constant (`KV_F16`, default `0`)** so `--kv-dtype f32` remains 100% byte-identical.
- **Check exact `(row_a, row_b)` pairing** in `q4_k_qkv.comp` and `q8_0_qkv.comp` before packing (do NOT assume `row_b == row_a + 1` — RoPE pairs are often split by `half_dim`! Avoid any race when writing two halves into one `uint`).
- Keep shader paths relative (`"shaders/"` and `"hl/argmax.spv"`).

## Tasks
1. Add `--kv-dtype f32|f16` (default `f32`), `--kv-sinks <S>`, and `--kv-window <W>` (default `0/0`) to `parse_args()` with fail-closed validation.
2. Implement `f16` KV (`packHalf2x16` / `unpackHalf2x16`) in `q4_k_qkv`, `q8_0_qkv`, `softmax_attn_static`, `embedded_rope_b64`, and `embedded_attn_b64` with `KV_F16` spec const. Halve `kv_keys`/`kv_values` allocation bytes when `kv_dtype == f16`.
3. Implement *StreamingLLM* ring-buffer slot mapping reusing `pages[]` when `sinks > 0 && window > 0` (`capacity = sinks + window`).
4. Verify `spirv-val --target-env vulkan1.0` on all modified `.spv`, `helios check hl/runner.hl`, `helios build hl/runner.hl -o target/hl-runner`, and `stat -c %s target/hl-runner`.
5. Run:
   - Default `f32` regression parity (`0.5B` default, `0.5B @ 8192`, `7B P2 dual k=6`, `14B P1 dual k=6`).
   - `f16` KV sweep (`512`, `2048`, `4096`, `8192`) for `0.5B`, `7B`, `14B` + **`14B @ 16384`**.
   - **Coherence check:** `f32` vs `f16` `generated_ids` match count / first divergence / literal `generated_text` on `0.5B`/`7B`/`14B` (`P1` and `P2`, 64 tok).
   - ***StreamingLLM* check:** `--kv-dtype f16 --kv-sinks 4 --kv-window 1024` on `7B @ 8192` and `14B @ 8192`.
   - Adversarial: `--kv-dtype bf16` and `--kv-sinks 4 --kv-window 0` (controlled `Error`, no panic).
6. Update `hl/README.md` with the Phase 9 results.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Exact `spirv-val`, `helios check`, `helios build`, and binary size
- `f32` regression parity confirmation
- `f16` vs `f32` sweep table (including `14B @ 16384`!)
- Exact coherence check (`f32` vs `f16` match rate & literal `generated_text`)
- *StreamingLLM* `7B`/`14B @ 8192` table (`kv_mib`, `tok/s`, coherent text sample)
- Adversarial outputs
