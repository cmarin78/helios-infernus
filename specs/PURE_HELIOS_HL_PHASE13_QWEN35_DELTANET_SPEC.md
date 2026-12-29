# Pure Helios (`.hl`) Phase 13 — `Qwen3.5-9B` (`qwen35` Hybrid Gated DeltaNet + Full Attention, Single-GPU)

## Goal
Support the **`qwen35`** hybrid architecture (`Qwen3.5-9B-Q4_K_M.gguf`, `5.29 GiB`, **`262K` native context**) in **pure Helios (`.hl`)** on a **single `RTX 4060 Ti 16 GB`** — unlocking the entire modern Qwen3.5 / Qwen3.6 / Qwen4 hybrid linear-attention family (**`O(1)` state on 75% of layers + `4×` smaller KV on 25% of layers**!).

## Verified Model Metadata & Layouts
Path: `/home/cmarin78/Documents/Projects/pi/models/Qwen3.5-9B-Q4_K_M.gguf` (`ver=3`, `tensors=427`, `kv=46`):
- `general.architecture = "qwen35"`
- `block_count = 32` (**24 Gated DeltaNet layers** + **8 full-attention layers**: `blk.3, 7, 11, 15, 19, 23, 27, 31`)
- `embedding_length = 4096`, `feed_forward_length = 12288`
- `attention.head_count = 16`, `attention.head_count_kv = 4`, `head_dim = 256` (from `attn_q_norm = 256`, `attn_k = 1024 = 4*256`, `attn_q = 8192` = Q + gate!)
- `rope.dimension_count = 64` (partial RoPE!), `rope.freq_base = 10,000,000.0`, `rope.dimension_sections`
- `ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16`, `ssm.time_step_rank = 32`, `ssm.inner_size = 4096`
- `vocab = 248,320` (`token_embd.weight`: `Q4_K`, `output.weight`: `Q6_K`)
- **Quant types used:** `F32 (0)`, `Q8_0 (8)`, `Q4_K (12)`, **`Q5_K (13)`** *(new!)*, `Q6_K (14)`

## Exact Tensor Types Observed
- **DeltaNet block (e.g. `blk.0`):** `attn_norm`, `post_attention_norm`, `attn_qkv (Q5_K [4096, 8192])`, `attn_gate (Q4_K [4096, 4096])`, `ssm_a (F32 [32])`, `ssm_alpha (Q8_0 [4096, 32])`, `ssm_beta (Q8_0 [4096, 32])`, `ssm_conv1d (F32 [4, 8192])`, `ssm_dt.bias (F32 [32])`, `ssm_norm (F32 [128])`, `ssm_out (Q5_K [4096, 4096])`, `ffn_gate/up (Q4_K)`, `ffn_down (Q6_K)`.
- **Full-attn block (e.g. `blk.3`):** `attn_norm`, `post_attention_norm`, `attn_q (Q4_K [4096, 8192] — Q+output gate)`, `attn_k (Q4_K [4096, 1024])`, `attn_v (Q6_K [4096, 1024])`, `attn_q_norm/k_norm (F32 [256])`, `attn_output (Q4_K [4096, 4096])`, `ffn_gate/up (Q4_K)`, `ffn_down (Q6_K)`.

## Scope (Allowlist)
- `hl/gguf.hl`
- `hl/runner.hl`
- `hl/README.md`
- `shaders/q5_k_matvec.{comp,spv}` (new)
- `shaders/deltanet_step.{comp,spv}` (new — conv1d(4) + SiLU + L2-norm + gated delta rule state update + RMSNorm*SiLU(gate))
- `shaders/qwen35_attn_gate.{comp,spv}` (optional new, or reuse `qk_norm` + `softmax_attn_static` with partial RoPE `dim=64` + sigmoid gate)

*(All new `.spv` compiled with `glslangValidator -V --target-env vulkan1.0` and validated with `spirv-val --target-env vulkan1.0`. Do NOT modify existing `qwen2`/`qwen3moe` shaders, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Acceptance Criteria
1. All new `.spv` pass `spirv-val --target-env vulkan1.0`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. **Regression parity (byte-identical `generated_ids`):**
   - `0.5B Q8_0` default (`~397–400 tok/s`).
   - `7B Q4_K_M` `P2` dual `k=6` (`~156–161 tok/s`).
   - `Qwen3-30B-A3B` `P1` (`~50+ tok/s` `DPM auto`, exact 64 IDs).
5. **`Qwen3.5-9B` live E2E (single-GPU RTX 4060 Ti `16 GB`):**
   - `P1` and `P2` (`64` tok, `temp=0`): report `load_ms`, `prefill_ms`, `decode_ms`, `tok_per_s`, `kv_bytes_alloc`, `ssm_state_bytes`, and **literal coherent `generated_text`**.
   - **Long-context sweep (`--kv-dtype f16`, `4096`, `8192`, `16384` if VRAM fits!):** show how **`O(1)` DeltaNet state** keeps decode flat and VRAM tiny compared to dense `7B`/`14B`!
   - **`NEEDLE` recall (`3072` tokens, `--kv-dtype f16`):** verify verbatim `"velvet glacier"` recall.
6. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
