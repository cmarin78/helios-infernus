# Pure Helios (`.hl`) Phase 14 — `gemma-4-12b-it` (`gemma4` SWA + MQA Full Attention, Single-GPU)

## Goal
Add **`gemma4`** architecture support and run **`gemma-4-12b-it-Q4_K_M.gguf` (`6.63 GiB`, `262K` context)** in **pure Helios (`.hl`)** on a **single `RTX 4060 Ti 16 GB`** — completing a **4-family local LLM engine** (`qwen2`, `qwen3moe`, `qwen35`, `gemma4`) in a **`~2 MiB` zero-C/CUDA/ROCm binary**!

## Verified Model Metadata & Layouts
Path: `/home/cmarin78/Documents/Projects/pi/models/gemma-4-12b-it-Q4_K_M.gguf` (`ver=3`, `tensors=667`, `kv=58`):
- `general.architecture = "gemma4"`
- **Quant types:** ONLY `F32 (0: 338)`, `Q4_K (12: 285)`, `Q6_K (14: 44)` (**zero new quant kernels needed!**)
- `block_count = 48`:
  - **40 SWA layers** (`sliding_window_pattern[i] == 1`): `sliding_window = 1024`, `head_count = 16`, `head_count_kv = 8`, `key_length_swa = value_length_swa = 256`, `rope_freq_base_swa = 10,000.0`, `rope_dim_swa = 256`.
  - **8 Full-Attention layers** (`blk.5, 11, 17, 23, 29, 35, 41, 47`, `sliding_window_pattern[i] == 0`): `head_count = 16`, **`head_count_kv = 1` (MQA!)**, `key_length = value_length = 512`, `rope_freq_base = 1,000,000.0`, `rope_dim = 512`, **no `attn_v.weight` (K-as-V tied!)**, plus `rope_freqs.weight (F32 [256])`.
- `embedding_length = 3840`, `feed_forward_length = 15360`, `vocab = 262,144`.
- **Tied output head:** no `output.weight` (reuses `token_embd.weight` `Q4_K [3840, 262144]`).
- **Per-block extras:** `attn_q_norm`, `attn_k_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, `layer_output_scale.weight ([1])`.
- **FFN activation:** **GeGLU** (`gelu_tanh(gate) * up`), NOT SwiGLU.
- **Tokenizer:** `tokenizer.ggml.model = "gemma4"`, `bos_token_id = 2`, `eos_token_id = 106`. *(Note: verify exact token IDs for `P1`/`P2`/`NEEDLE` from the GGUF vocab — do NOT reuse Qwen2 token IDs!)*

## Scope (Allowlist)
- `hl/gguf.hl`
- `hl/runner.hl`
- `hl/README.md`
- `shaders/geglu.{comp,spv}` (new, `gelu_tanh(gate) * up` or specialization of `swiglu`)
- `shaders/gemma4_attn.{comp,spv}` (new, handles SWA window=`1024`, MQA `n_head_kv=1` with `head_dim=512`, and `f16` KV)
- `shaders/gemma4_qk_norm.{comp,spv}` (optional new, or reuse `qk_norm.comp` if ABI matches `head_dim=256/512` + optional `V` unit-RMSNorm)

*(All new `.spv` compiled with `glslangValidator -V --target-env vulkan1.0` and validated with `spirv-val --target-env vulkan1.0`. Do NOT modify existing `qwen2`/`qwen3moe`/`qwen35` shaders, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Acceptance Criteria
1. All new `.spv` pass `spirv-val --target-env vulkan1.0`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. **Regression parity (byte-identical `generated_ids`):**
   - `0.5B Q8_0` default (`~378–400 tok/s`).
   - `7B Q4_K_M` `P2` dual `k=6` (`~156–161 tok/s`).
   - `Qwen3-30B-A3B` `P1` (`DPM auto`, `~50 tok/s`, exact 64 IDs).
   - `Qwen3.5-9B` `P1` (`~47.4 tok/s`, exact 64 IDs).
5. **`gemma-4-12b-it` live E2E (single RTX 4060 Ti `16 GB`, greedy, `temp=0`):**
   - `P1` & `P2` (`64` tok, using **Gemma4's own vocab/tokenizer** — include `bos_token_id = 2`!): report `load_ms`, `prefill_ms`, `decode_ms`, `tok_per_s`, `kv_bytes_alloc`, and **literal coherent `generated_text`**.
   - **Long-context (`--kv-dtype f16`, `4096` and `8192`):** show the native SWA+MQA KV savings vs dense `14B` (`~1,551 MiB` at `8k`).
   - **`NEEDLE` recall (`3072` tokens, `--kv-dtype f16`):** verify verbatim `"velvet glacier"` recall.
6. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
