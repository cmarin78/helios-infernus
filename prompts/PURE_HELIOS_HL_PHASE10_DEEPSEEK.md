# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 10: `Qwen3-30B-A3B` MoE + Dual-GPU Layer Split

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p10`
- **Branch:** `feat/pure-helios-hl-moe` (base `main`)
- **Model:** `/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`17.28 GiB`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/gguf.hl`
- `hl/runner.hl`
- `hl/README.md`
- `shaders/moe_router.{comp,spv}`
- `shaders/moe_ffn_q4k.{comp,spv}` (and `shaders/moe_ffn_q6k.{comp,spv}` if needed by GGUF tensor types)
- `shaders/qk_norm.{comp,spv}`

Do NOT modify existing `qwen2` shaders, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE10_MOE_SPEC.md`
2. `hl/gguf.hl` (metadata & tensor parsing)
3. `hl/runner.hl` (layer loop, device selection, `cmd_submit`/`cmd_wait`).

**First step before writing code:** verify the downloaded GGUF file is complete (`ls -lh`) and inspect its exact metadata & tensor types (shapes, `quant_type`, `n_experts`, `top_k`, `expert_ff`, `q_norm`/`k_norm`, `rope_theta`). Remember: `17.28 GiB` requires **dual-GPU layer split** across `device 0` (RTX 4060 Ti `16 GB`) and `device 1` (RX 6700 XT `12 GB`). Only `n_embd * 4 B` (`8 KiB`) crosses between GPUs per token!

## Tasks
1. Extend `hl/gguf.hl` to parse `qwen3moe` metadata and 3D expert tensor shapes cleanly (fail-closed, zero regression on `qwen2`).
2. Add validated `vulkan1.0` shaders:
   - `shaders/qk_norm.{comp,spv}` (per-head Q/K RMSNorm before RoPE)
   - `shaders/moe_router.{comp,spv}` (router dot + softmax + top-k + renorm)
   - `shaders/moe_ffn_q4k.{comp,spv}` (and `q6k` if present in the GGUF) executing **only the `top_k` active experts** via expert-indexed offsets + weighted sum.
3. Add **dual-GPU layer split** (`--split-device <id>`, `--split-layer <L>` with auto-balance default) in `hl/runner.hl`. Reuse `f16` KV + GQA Split-K attention + `argmax` on `device 1`.
4. Verify:
   - `spirv-val --target-env vulkan1.0` on every new `.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
5. Run regression parity on `qwen2`:
   - `0.5B` default (`400 tok/s`, exact 16 IDs)
   - `7B P2 dual k=6` (`~156–160 tok/s`, exact 64 IDs)
   - `14B P1 dual k=6` (`~85 tok/s`, exact 64 IDs)
6. Run **`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`** live E2E (`P1` and `P2`, `64` tok, `temp=0`, plus `--kv-dtype f16 --prompt-len 4096`), compare greedy output against `llama.cpp` if installed, and record everything in `hl/README.md`.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Exact GGUF metadata & tensor type breakdown of `Qwen3-30B-A3B`
- `spirv-val`, `helios check`, `helios build`, and binary size
- `qwen2` regression parity table (3 rows)
- `Qwen3-30B-A3B` live table (`P1`, `P2`, `4096 f16`, literal `generated_text`, VRAM split per GPU, `load_ms`, `prefill_ms`, `decode_ms`, `tok_per_s`)
- Comparison vs `llama.cpp` (if run) and honest note of next bottleneck
