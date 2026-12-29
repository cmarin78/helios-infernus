# Pure Helios (`.hl`) Phase 10 — `Qwen3-30B-A3B` MoE + Dual-GPU Layer Split (`28 GB` VRAM)

## Goal
Run **`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`30.5B` total, `3.3B` active, `17.28 GiB`)** in **pure Helios (`.hl`)** across **`RTX 4060 Ti (16 GB)` + `RX 6700 XT (12 GB)` (`28 GB` combined VRAM)** — unlocking **`30B`-class reasoning & coding** on consumer hardware with **zero C, zero CUDA, zero ROCm**, and comparing directly against `llama.cpp`.

## Model Path
- `/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`17.28 GiB`, `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF`)

*(Wait for download completion before running live E2E benchmarks. Do NOT modify `light-reasoning/` or `sourcelang/`.)*

## Key Architecture Differences (`qwen3moe` vs `qwen2`)
1. **GGUF Metadata (`hl/gguf.hl`):**
   - `general.architecture = "qwen3moe"`
   - `qwen3moe.expert_count` (128), `qwen3moe.expert_used_count` (8)
   - `qwen3moe.expert_feed_forward_length` (768)
   - Per-head `Q`/`K` RMSNorm weights: `blk.<i>.attn_q_norm.weight`, `blk.<i>.attn_k_norm.weight` (F32, length `head_dim = 128`).
2. **MoE Layer Tensors (per block `i`):**
   - Router: `blk.<i>.ffn_gate_inp.weight` (`[n_experts, n_embd]`)
   - Stacked 3D experts: `blk.<i>.ffn_gate_exps.weight`, `blk.<i>.ffn_up_exps.weight`, `blk.<i>.ffn_down_exps.weight` (shape `[n_embd, expert_ff, n_experts]` or `[expert_ff, n_embd, n_experts]`; inspect exact GGUF dims and tensor types before coding!).
   - **Per token**, only `top_k = 8` of `128` experts are read (**`~1.9 GB` active weights/token** vs `17.28 GB` total!).
3. **Dual-GPU Layer Split (`--split-device <id>` / `--split-layer <L>`):**
   - `device 0` (RTX 4060 Ti `16 GB`): `token_embd` + layers `0..L-1` (e.g. `L = 26` ≈ `10.0 GiB`).
   - `device 1` (RX 6700 XT `12 GB`): layers `L..n_layers-1` + `output_norm` + `output.weight` (≈ `7.5 GiB`).
   - Only **one `n_embd * 4 B` (`8 KiB`!) hidden-state vector** crosses between GPUs per token via `buffer_download_bytes_into` + `buffer_write_bytes`!
   - Also keep single-GPU path 100% untouched for `0.5B` / `7B` / `14B` `qwen2` models.

## Scope (Allowlist)
- `hl/gguf.hl`
- `hl/runner.hl`
- `hl/README.md`
- `shaders/moe_router.{comp,spv}` (new)
- `shaders/moe_ffn_q4k.{comp,spv}` / `shaders/moe_ffn_q6k.{comp,spv}` (new, only what exact GGUF tensor types require)
- `shaders/qk_norm.{comp,spv}` (new)

*(All new `.spv` compiled with `glslangValidator -V --target-env vulkan1.0` and validated with `spirv-val --target-env vulkan1.0`. No `git commit` or `git push`. Do NOT touch existing `qwen2` shaders or root `README.md`.)*

## Acceptance Criteria
1. **Inspect exact GGUF first:** dump `architecture`, `n_layers`, `n_embd`, `n_head`, `n_head_kv`, `head_dim`, `n_experts`, `top_k`, `expert_ff`, and tensor types for `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`.
2. **All new `.spv` pass `spirv-val --target-env vulkan1.0`**.
3. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
4. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact stripped size.
5. **Regression parity on existing `qwen2` models (byte-identical `generated_ids` vs Phase 9B):**
   - `0.5B Q8_0` default: `400 tok/s`, exact 16 IDs.
   - `7B Q4_K_M` `P2` dual `k=6`: `~156–160 tok/s`, exact 64 IDs.
   - `14B Q4_K_M` `P1` dual `k=6`: `~85 tok/s`, exact 64 IDs.
6. **`Qwen3-30B-A3B` live E2E (dual-GPU RTX 4060 Ti + RX 6700 XT, `P1` & `P2`, `64` tok, `temp=0`):**
   - Exact coherent `generated_text` matching `llama.cpp` (verify greedy output parity or explain any tiny quant/rounding drift).
   - Report `load_ms`, `prefill_ms`, `decode_ms`, `tok_per_s`, VRAM split per GPU, and binary size!
   - Also run `--kv-dtype f16` at `4096` tokens on `Qwen3-30B-A3B`!
7. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
