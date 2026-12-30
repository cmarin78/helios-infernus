# Phase 25 Spec — `gemma-4-26B-A4B-it-UD-Q4_K_M` (Gemma 4 MoE, Dual-GPU Split)

## Context
- Repo: `helios-infernus` (`main` at `42180ef`)
- Model on disk: `/home/cmarin78/Documents/Projects/pi/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (`15.78 GiB`, single file, `658` tensors, `60` metadata entries).
- Verified GGUF architecture (inspected directly from header):
  - `general.architecture = gemma4`
  - `block_count = 30`, `embedding_length = 2816`, `context_length = 262144`
  - `attention.head_count = 16`
  - `attention.head_count_kv`: `8` on SWA layers (`head_dim = 256`, `sliding_window = 1024`), `2` on global layers `5, 11, 17, 23, 29` (`head_dim = 512`, tied `V = K` — no `attn_v.weight`).
  - `expert_count = 128`, `expert_used_count = 8`, `expert_feed_forward_length = 704`, shared dense `feed_forward_length = 2112`.
- Verified tensor layout & quant types (from `blk.0` / `blk.5` / `token_embd`):
  - `token_embd.weight`: `(2816, 262144)` `Q8_0` (tied output head).
  - Attention: `attn_q`, `attn_k`, (`attn_v` on SWA only), `attn_output` — all **`Q8_0`**.
  - Shared dense FFN: `ffn_gate`, `ffn_up`, `ffn_down` (`2112`) — all **`Q8_0`** (GeGLU).
  - MoE branch:
    - `ffn_gate_inp.weight` `(2816, 128)` `F32` + `ffn_gate_inp.scale` `(2816,)` `F32`.
    - `ffn_gate_up_exps.weight` `(2816, 1408, 128)` **`Q4_K`** (fused gate `[0..704)` + up `[704..1408)`).
    - `ffn_down_exps.weight` `(704, 2816, 128)` **`Q5_1`** (`type 7`, 24 B/block: `f16 d`, `f16 m`, `u32 qh`, `16 B qs`) + `ffn_down_exps.scale` `(128,)` `F32`.
    - Extra norms/scales: `pre_ffw_norm_2`, `post_ffw_norm_1`, `post_ffw_norm_2`, `post_ffw_norm`, `layer_output_scale`.
- Note: verify exact `llama.cpp` reference forward/weights semantics (norm placement, router scale, expert activation GeGLU, `layer_output_scale`, `down_exps.scale`) carefully!

## Strict Allowlist
- `hl/gguf.hl`
- `hl/runner.hl`
- New shaders (only what's needed for `gemma4` MoE + `Q5_1`):
  - `shaders/moe_ffn_q5_1.{comp,spv}` (or `q5_1` down path inside MoE shader)
  - `shaders/gemma4_moe_router.{comp,spv}` (if existing `moe_router` can't cleanly accept `ffn_gate_inp.scale` / `top_k`)
- `hl/README.md`

Do **not** break existing `gemma-4-12b-it` (dense `gemma4`), `qwen2`, `qwen3moe`, or `qwen35`. Do **not** touch `sourcelang` or `light-reasoning`. Do **not** commit or push.

## Requirements
1. **GGUF parsing (`hl/gguf.hl`):**
   - Support `Q5_1` (`type 7`, `24 B` per 32-element block) tensor sizing.
   - Expose `gemma4` MoE metadata (`expert_count`, `expert_used_count`, `expert_feed_forward_length`, `head_count_kv` per layer array if not already parsed).
2. **Runner support (`hl/runner.hl`):**
   - Detect `gemma4` MoE (`expert_count > 0`) vs existing dense `gemma-4-12b-it` cleanly.
   - Implement **dual-GPU layer split** (`--device 0 --split-device 1 [--split-layer L]`, with VRAM-aware auto-split guard; note desktop uses `~4.4 GiB` on `card1`).
   - Implement `Q5_1` repack/upload (24 B/block, 4-byte aligned!) and `ffn_gate_up_exps` fused `Q4_K` + `ffn_down_exps` `Q5_1` MoE FFN with GeGLU + `ffn_down_exps.scale` + `post_ffw_norm_1`/`pre_ffw_norm_2`/`post_ffw_norm_2`/`post_ffw_norm`/`layer_output_scale`.
   - Reuse existing `gemma4_attn`, `gemma4_qk_norm`, `geglu`, and `q8_0_matvec` shaders wherever possible.
   - Fail-closed error for unsupported combinations (`--draft`, `--kv-dtype q8_0` if not wired).
3. **Verification & Benchmarks (RTX 4060 Ti + RX 6700 XT):**
   - `spirv-val --target-env vulkan1.0` PASS on every new/modified `.spv`.
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0` diagnostics.
   - Build `target/hl-runner` with `~/.helios/`.
   - **Coherence & E2E:** run `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` on:
     - `P1` (`"The capital of France is"` — must answer **Paris** coherently!)
     - `P2` (64 tok greedy — coherent Rust/code output!)
     - `NEEDLE` `3072` `f16` (recall `"velvet glacier"`!)
     - Report exact `split_layer`, `dev0_ms`, `dev1_ms`, `xfer_ms`, `kv_mib`, `load_ms`, `prefill_tok_s`, `decode_tok_s` (note `card1` `power_dpm_force_performance_level`).
   - **Zero regression:** dense `gemma-4-12b-it` `P1` coherent (`~33 tok/s`), `0.5B` `P1` exact IDs, `7B + 0.5B` `P2` `>= 155 tok/s` (`f16`).
   - Update `hl/README.md`, delete `hl/.helios`, clean teardown, zero orphans.
