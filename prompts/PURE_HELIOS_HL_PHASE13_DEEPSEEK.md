# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 13: `Qwen3.5-9B` (`qwen35` Hybrid Gated DeltaNet)

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p13`
- **Branch:** `feat/pure-helios-hl-qwen35` (base `main`)
- **Model:** `/home/cmarin78/Documents/Projects/pi/models/Qwen3.5-9B-Q4_K_M.gguf` (`5.29 GiB`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/gguf.hl`
- `hl/runner.hl`
- `hl/README.md`
- `shaders/q5_k_matvec.{comp,spv}`
- `shaders/deltanet_step.{comp,spv}`
- `shaders/qwen35_attn_gate.{comp,spv}` (optional new)

Do NOT touch existing `qwen2`/`qwen3moe` shaders, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE13_QWEN35_DELTANET_SPEC.md`
2. `hl/gguf.hl` (architecture detection, quant types, metadata)
3. `hl/runner.hl` (model dispatch for `qwen2` / `qwen3moe`, `alloc_bufs`, `NEEDLE` builder).

Key verified facts:
- `qwen35` has **32 layers**: 24 Gated DeltaNet layers (`blk.0,1,2, 4,5,6, ...`) + 8 full-attention layers (`blk.3,7,11,15,19,23,27,31`).
- Introduces **`Q5_K` (`type=13`, `176 B / 256` elems)** used by `attn_qkv` and `ssm_out`.
- Full-attn layers have **partial RoPE (`dim=64` out of `head_dim=256`)** and **`attn_q` `[4096, 8192]` carrying Q + output gate**.
- Only 8 layers allocate KV cache; the 24 DeltaNet layers allocate fixed **`O(1)`** conv1d (`4`) + state (`32 × 128 × 128` f32 = `2 MiB/layer` = `48 MiB` total!).
- Fits easily on a **single `RTX 4060 Ti 16 GB`** with room for `8k–16k+` context!

## Tasks
1. Extend `hl/gguf.hl` to parse `qwen35` metadata, `Q5_K` (`type=13`), and distinguish DeltaNet vs full-attention layers cleanly (zero regression on `qwen2`/`qwen3moe`).
2. Add validated `vulkan1.0` shaders:
   - `shaders/q5_k_matvec.{comp,spv}` (GGML `Q5_K` 176 B/block)
   - `shaders/deltanet_step.{comp,spv}` (depthwise `conv1d(4)` + SiLU + L2-norm + gated delta rule state update + RMSNorm * SiLU(gate))
   - Optional `shaders/qwen35_attn_gate.{comp,spv}` (partial RoPE + attn sigmoid gate)
3. Wire `qwen35` single-GPU forward in `hl/runner.hl` with `f16` KV support on the 8 full-attention layers + exact telemetry (`kv_bytes_alloc`, `ssm_state_bytes`).
4. Verify:
   - `spirv-val --target-env vulkan1.0` on every new `.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
5. Run regression parity (`0.5B` default, `7B P2 dual k=6`, `Qwen3-30B-A3B P1` `DPM auto`) — byte-identical `generated_ids`.
6. Run **`Qwen3.5-9B`** live on RTX 4060 Ti:
   - `P1` & `P2` (`64` tok, `temp=0`, literal `generated_text` coherence)
   - Long-context `--kv-dtype f16` at `4096`, `8192` (and `16384` if VRAM fits)
   - `NEEDLE` recall (`3072` tok, `--kv-dtype f16` — verify verbatim `"velvet glacier"`!)
7. Update `hl/README.md` with exact `Qwen3.5-9B` numbers and findings.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `spirv-val`, `helios check`, `helios build`, and binary size
- Regression parity (3 rows)
- `Qwen3.5-9B` table (`P1`, `P2`, `4096`, `8192`, `16384`, `NEEDLE 3072`) with `kv_mib`, `ssm_state_mib`, `prefill_ms`, `decode_ms`, `tok/s`, and literal `generated_text`
- Honest comparison vs dense `7B`/`14B` at `8k` and note of any follow-up tuning (batched DeltaNet prefill / speculative)
