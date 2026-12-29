# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 14: `gemma-4-12b-it` (`gemma4` SWA + MQA)

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p14`
- **Branch:** `feat/pure-helios-hl-gemma4` (base `main`)
- **Model:** `/home/cmarin78/Documents/Projects/pi/models/gemma-4-12b-it-Q4_K_M.gguf` (`6.63 GiB`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/gguf.hl`
- `hl/runner.hl`
- `hl/README.md`
- `shaders/geglu.{comp,spv}`
- `shaders/gemma4_attn.{comp,spv}`
- `shaders/gemma4_qk_norm.{comp,spv}` (optional new)

Do NOT touch existing `qwen2`/`qwen3moe`/`qwen35` shaders, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Verified Model Facts
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE14_GEMMA4_SPEC.md`
2. `hl/gguf.hl` (architecture detection, metadata array parsing, vocab)
3. `hl/runner.hl` (`qwen35` dispatch pattern, `alloc_bufs`, `NEEDLE` builder).

Key verified facts for `gemma-4-12b-it-Q4_K_M.gguf`:
- **Quant types:** ONLY `F32`, `Q4_K`, `Q6_K` (zero new quant shaders needed!).
- **48 layers:** 40 SWA (`window=1024`, `n_head_kv=8`, `head_dim=256`, `rope=10k`) + 8 Full MQA (`blk.5,11,17,23,29,35,41,47`, `n_head_kv=1`, `head_dim=512`, `rope=1M`, **K-as-V tied**, `rope_freqs.weight [256]`).
- **Tied head:** no `output.weight` (uses `token_embd.weight` `Q4_K [3840, 262144]`).
- **GeGLU** FFN (`gelu_tanh(gate) * up`), `post_attention_norm`, `post_ffw_norm`, `layer_output_scale.weight`, `final_logit_softcapping = 30.0`.
- **Own tokenizer (`bos=2`, `eos=106`)** — encode `P1`/`P2`/`NEEDLE` from `gemma4` vocab, NOT Qwen2 IDs!
- Fits comfortably on a **single `RTX 4060 Ti 16 GB`** (`6.63 GiB` weights + tiny SWA/MQA KV).

## Tasks
1. Extend `hl/gguf.hl` to parse `gemma4` metadata (including per-layer `head_count_kv` and `sliding_window_pattern` arrays) and `gemma4` tokenizer handling cleanly without regressing `qwen2`/`qwen3moe`/`qwen35`.
2. Add validated `vulkan1.0` shaders:
   - `shaders/geglu.{comp,spv}` (`gelu_tanh(gate) * up`)
   - `shaders/gemma4_attn.{comp,spv}` (SWA `window=1024` + MQA `n_head_kv=1`, `head_dim=256/512`, `f16`/`f32` KV)
   - Optional `shaders/gemma4_qk_norm.{comp,spv}` if needed for Q/K norm + unit V norm.
3. Wire `gemma4` single-GPU forward in `hl/runner.hl` (including `layer_output_scale`, `post_attention_norm`, `post_ffw_norm`, tied `token_embd` head, `sqrt(n_embd)` embedding scaling as per Gemma).
4. Verify:
   - `spirv-val --target-env vulkan1.0` on every new `.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
5. Run regression parity (`0.5B` default, `7B P2 dual k=6`, `Qwen3-30B-A3B P1`, `Qwen3.5-9B P1` — byte-identical `generated_ids`).
6. Run **`gemma-4-12b-it`** live on RTX 4060 Ti:
   - `P1` & `P2` (`64` tok, `temp=0`, literal `generated_text`)
   - Long-context `--kv-dtype f16` at `4096` and `8192`
   - `NEEDLE 3072` (`--kv-dtype f16` — verify verbatim `"velvet glacier"`!)
7. Update `hl/README.md` with exact `gemma-4-12b-it` results.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `spirv-val`, `helios check`, `helios build`, and binary size
- Regression parity (4 rows)
- `gemma-4-12b-it` table (`P1`, `P2`, `4096`, `8192`, `NEEDLE 3072`) with `kv_mib`, `prefill_ms`, `decode_ms`, `tok/s`, and literal `generated_text`
- Comparison vs `Qwen3.5-9B` and dense `14B` at `8192` (`f16` KV)
