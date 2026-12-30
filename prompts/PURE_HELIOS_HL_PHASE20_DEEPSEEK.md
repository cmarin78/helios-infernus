# DeepSeek / `omp` Prompt — Phase 20 (Synap `:8081` Drop-In Compatibility + `Qwen3.5` `í` UTF-8 Fix)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p20` on branch `feat/pure-helios-hl-p20-synap-compat`.

Read `specs/PURE_HELIOS_HL_PHASE20_SYNAP_COMPAT_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/server.hl`
- `hl/runner.hl` (only for the `Qwen3.5` `í → ÃŃ` detokenizer fix + `8192` `--max-tokens` ceiling if needed)
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Tasks
1. **`POST /v1/completions` SSE (`stream: true`):** emit `text_completion` chunks with `choices[0].text`, final `finish_reason` + `usage` + `timings`, ending in `data: [DONE]\n\n`.
2. **`max_tokens` contract:** raise `--max-tokens` startup ceiling to `8192`. Accept `max_tokens: -1` (treat as `cfg.max_tokens_cap`) and clamp requests `> cfg.max_tokens_cap` cleanly instead of returning `400`. Keep `-2`, `0`, and non-integers returning `400`.
3. **Probe endpoints:** implement `GET /props` (`model_alias`, `model_path`, `default_generation_settings`, `total_slots`, `engine`), `GET /slots` (single-slot JSON array with `id`, `is_processing`, `n_ctx`), and `GET /metrics` (Prometheus `llamacpp:prompt_tokens_total`, `llamacpp:prompt_tokens_cached_total`, `llamacpp:tokens_predicted_total`, `llamacpp:requests_total` backed by real counters).
4. **Fix `Qwen3.5-9B` `í → ÃŃ` bug:** inspect `detok_*` in `hl/runner.hl` (likely byte `0xAD` / `U+0143` mapping in GPT-2 byte-to-unicode inverse table). Verify clean `París` on `Qwen3.5-9B` and zero regression on `Qwen2.5-7B`.
5. **Update `hl/README_SERVER.md`** with all new endpoints/behaviors and verification results.

## Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `helios check` on `hl/server.hl` and `hl/runner.hl`, `node --check` on `GET /` inline JS
- Build with `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`
- Live E2E proof for `/props`, `/slots`, `/metrics`, `/v1/completions` SSE, `max_tokens: -1`/`8192`/`0`/`-2`, clean `París` on `Qwen3.5-9B`, and `Qwen2.5-7B` regression (`tok/s` + `γ`).
- Clean `SIGTERM` teardown, zero orphan processes or `/tmp/hl-runner-*.sock`.
