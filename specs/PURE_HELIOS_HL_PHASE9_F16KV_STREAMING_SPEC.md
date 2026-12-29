# Pure Helios (`.hl`) Phase 9 — `f16` KV Cache (`packHalf2x16`) + *StreamingLLM* (`sinks` + sliding window)

## Goal
Two orthogonal, zero-retraining memory-codec levers (analogous to *chroma subsampling `4:2:0`* + *I-frame / sliding window*) that let **large models (`7B`, `14B`) run long or infinite contexts (`16k–32k+`) inside `16 GB` VRAM** with minimal coherence loss and **higher decode `tok/s`**:

1. **`f16` KV Cache (`--kv-dtype f32|f16`, default `f32`):**
   - Uses core GLSL `packHalf2x16` / `unpackHalf2x16` over `uint[]` buffers (**100% `vulkan1.0` compatible**, zero `VK_KHR_16bit_storage` dependency!).
   - Guarded by Vulkan specialization constant (`KV_F16 = 0 | 1`) so `f32` stays 100% untouched and byte-identical.
   - Halves KV VRAM & bandwidth:
     - `14B Q4_K_M @ 8192`: `3,102 MiB → 1,551 MiB` (`16k` = `3.1 GiB`, **`32k` = `6.2 GiB` fits easily in `16 GB`!**).
     - `14B Q4_K_M @ 8192` decode traffic: `11.5 GiB/tok → 9.95 GiB/tok` (projected `20.25 → ~23–25 tok/s`).
2. ***StreamingLLM* (`--kv-sinks <S> --kv-window <W>`, default `0 / 0` = disabled):**
   - Keeps the first `S` tokens (*attention sinks* / system *I-frames*) pinned in physical KV slots `0..S-1`.
   - Keeps the most recent `W` tokens in a ring buffer of physical KV slots `S..(S+W-1)`.
   - Reuses the **existing `pages` indirection buffer** in `hl/runner.hl` (physical KV capacity = `S + W` instead of `prompt_len + max_tokens + 8`!).
   - Turns VRAM and attention compute from **`O(N)` to `O(S + W)` (`O(1)`)** — infinite context with flat `tok/s`.

## Scope (Allowlist)
- `shaders/q4_k_qkv.comp` + `.spv`
- `shaders/q8_0_qkv.comp` + `.spv`
- `shaders/softmax_attn_static.comp` + `.spv`
- `hl/runner.hl`
- `hl/README.md`

*(Do NOT modify `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. All `.spv` compiled with `glslangValidator -V --target-env vulkan1.0` and validated with `spirv-val --target-env vulkan1.0`. No `git commit` or `git push`.)*

## Technical Notes & Guardrails
- Check whether `(row_a, row_b)` in `q4_k_qkv.comp` and `q8_0_qkv.comp` are adjacent (`row_a + 1`) or split (`half_dim` RoPE pair!). **Do NOT assume adjacency** — pack pairs cleanly with verified indexing (e.g., if `row_b = row_a + half_dim`, use `uint` atomic or two-half layout / pack paired `v` and `k` correctly so zero data races occur!).
- **Also update `embedded_rope_b64` and `embedded_attn_b64` in `hl/runner.hl`** for `f16` KV (`KV_F16` spec const or separate embedded variant).
- **CLI validation (fail-closed, no panic):**
  - `--kv-dtype`: only `"f32"` or `"f16"`; anything else → `Error`.
  - `--kv-sinks <S>` and `--kv-window <W>`: both `>= 0`; if either `> 0`, both must be `> 0` and `S + W >= 16` (otherwise `Error`).
  - Telemetry: print `kv_dtype: f32|f16`, `kv_sinks: <S>`, `kv_window: <W>`, `kv_bytes_alloc: <bytes>`.
- **Coherence check (CRITICAL — never trade blind speed for garbage!):**
  - Compare `generated_ids` AND literal decoded `generated_text` of `f32` vs `f16` KV on `0.5B`, `7B`, `14B` (`P1`/`P2`, 64 tok) — report exact match rate and first diverging token (if any) + literal text!
  - For *StreamingLLM* (`--kv-sinks 4 --kv-window 1024`), verify on `7B` and `14B` at `prompt_len = 8192` that output stays coherent and **flat in VRAM & `tok/s`**.

## Acceptance Criteria
1. `spirv-val --target-env vulkan1.0` PASS on all 3 modified `.spv` shaders (plus any updated embedded SPIR-V).
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. **Default `f32` regression parity (exact `generated_ids` byte-identical to Phase 8):**
   - `0.5B` default (`400 tok/s`), `0.5B @ 8192` (`~256 tok/s`), `7B P2 dual k=6` (`~156–160 tok/s`), `14B P1 dual k=6` (`~85–88 tok/s`).
5. **`f16` KV sweep (`--kv-dtype f16 --prompt P1 --max-tokens 64 --no-print-prompt`):**
   - `0.5B`, `7B`, `14B` at `512`, `2048`, `4096`, `8192` — **PLUS `14B @ 16384` (impossible/edge in `f32`, now comfortable in `f16`!)**.
   - Report `kv_mib`, `prefill_ms`, `decode_ms`, `decode_tok_s` vs Phase 8 `f32`.
   - Report exact coherence check (`f32` vs `f16` `generated_text` / token match rate on `P1` and `P2`, 64 tok).
6. ***StreamingLLM* check (`--kv-dtype f16 --kv-sinks 4 --kv-window 1024`):**
   - `7B @ 8192` and `14B @ 8192` — verify `kv_mib` stays fixed at `1028` slots, `tok/s` stays near short-context speed, and `generated_text` is coherent.
7. Adversarial checks: `--kv-dtype bf16` → `Error`; `--kv-sinks 4 --kv-window 0` → `Error` (no panic).
8. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
