# DeepSeek / `omp` Prompt — Phase 21 (Resident KV Prefix Cache + Markdown Bold Fix)

Execute in worktree `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p21` on branch `feat/pure-helios-hl-p21-prefix-cache-md`.

Read `specs/PURE_HELIOS_HL_PHASE21_PREFIX_CACHE_MD_SPEC.md` first.

## Strict Allowlist
Only edit:
- `hl/runner.hl`
- `hl/server.hl`
- `hl/README_SERVER.md`

Do **not** touch `shaders/*`, `sourcelang`, or `light-reasoning`. Do **not** commit or push. Delete `hl/.helios` before final `git status`.

## Tasks
1. **Exact KV Prefix Cache (`hl/runner.hl`):**
   - In the resident `--serve-unix` loop (`qwen2` path first, incl. speculative `--draft` safety), track `prev_prompt_ids` already in KV cache and compute `lcp = min(common_prefix, len(new_prompt) - 1)`.
   - Skip prefilling `0..lcp` when `lcp > 0` (always evaluate at least the last token), handle draft KV safely (reuse or reset/catchup), and emit `cached_tokens` in the runner response timings JSON.
   - Add `--no-prefix-cache` for A/B byte-identical parity verification.
2. **Real Prometheus Counter (`hl/server.hl`):**
   - Forward `cached_tokens` in `timings` (JSON + final SSE chunk) and accumulate into `llamacpp:prompt_tokens_cached_total` on `GET /metrics`.
3. **Markdown bold fix (`hl/server.hl`):**
   - Fix `**Crear un archivo docker-compose.yml**:` rendering literal `**` while keeping HTML escaping/XSS safety intact.
4. **Update `hl/README_SERVER.md`** with prefix-cache docs and Antes vs Después multi-turn benchmark table.

## Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- `helios check` on `hl/runner.hl` and `hl/server.hl`, `node --check` on `GET /` inline JS
- Build with `--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`
- Live E2E proof on `Qwen2.5-7B + 0.5B` dual-GPU spec `k=6`: multi-turn `prefill_ms` Antes vs Después, `cached_tokens`, `/metrics` counter delta, byte-identical parity vs `--no-prefix-cache`, clean `París`, and `**bold**:` rendering check.
- Clean `SIGTERM` teardown, zero orphans / sockets.
