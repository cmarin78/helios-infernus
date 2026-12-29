# Pure Helios (`.hl`) Phase 15A — Batched Prefill for `qwen35` & `gemma4`

## Goal
Eliminate the token-by-token prefill bottleneck on both new hybrid architectures (measured on `main` @ `0b1cc08`):
- **`Qwen3.5-9B` (`qwen35`):** `4k` = `97.1 s`, `8k` = **`213.1 s`** (`38.5 tok/s` prefill)
- **`gemma-4-12b-it` (`gemma4`):** `4k` = `164.3 s`, `8k` = **`372.9 s`** (`22.0 tok/s` prefill)

Add **chunked batched prefill (`batch <= 16`)** for both `qwen35` and `gemma4` (reusing `shaders/batch_*.spv`, `q4_k_matmul`, `q6_k_matmul`), targeting **`3×–8×` faster prefill** with **zero decode regression** and **byte-identical greedy parity**.

## Scope (Allowlist — disjoint from Phase 15B)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/batch_geglu.{comp,spv}` (optional new)
- `shaders/deltanet_chunk.{comp,spv}` (optional new)

*(Do NOT touch `hl/server.hl`, `hl/README_SERVER.md`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Acceptance Criteria
1. All new `.spv` pass `spirv-val --target-env vulkan1.0`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. **Regression parity (byte-identical `generated_ids` vs `main`):**
   - `0.5B` default (`~395–400 tok/s`)
   - `Qwen3.5-9B` `P1`/`P2` (`~47.4 tok/s`)
   - `gemma-4-12b-it` `P1` (`~33.6 tok/s`, 13 tokens, EOS `106`)
5. **Prefill Antes vs Después (`--kv-dtype f16`, `max_tokens = 64`):**
   - `Qwen3.5-9B`: `4096`, `8192`, `NEEDLE 3072` (verbatim `"velvet glacier"` recall!)
   - `gemma-4-12b-it`: `4096`, `8192`, `NEEDLE 3072` (verbatim `"velvet glacier"` recall!)
6. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
