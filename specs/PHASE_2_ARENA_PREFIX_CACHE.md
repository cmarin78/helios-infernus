# Phase 2 Spec — Bounded Arena KV-Cache + Byte-Identical Prefix Cache

**Division:** `[CORE-RND]`
**Branch:** `feat/phase2-arena-prefix-cache`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase2`
**Depends on:** Phase 1 merged into `main`

## 1. Objective

Replace ad-hoc KV allocations with a **pre-allocated bounded arena KV-cache** (optional `Q8_0` KV compression) and a **byte-identical immutable prefix cache** inspired by Synap's verified findings (`TTFT 115 ms -> 49 ms` GPU, `562 ms -> 166 ms` CPU).

## 2. Deliverables

- `src/kv_arena.rs`: pre-allocated KV buffer sized at model load (`ctx_limit`, default `4096` / configurable up to `32768`), supporting `f16`/`f32` and optional `Q8_0` quantized KV pages. Zero per-token heap allocation during decode.
- `src/prefix_cache.rs`: longest-common-token-prefix matcher with explicit immutable prefix pin (`slot 0`), content hash check, and eviction bounded to `arena_budget_bytes`.
- CLI flags: `--prefix-file <path>`, `--ctx-limit <N>`, `--kv-quant q8_0|f16|f32`, `--cache-stats`.

## 3. Hard Constraints

- Total KV memory MUST stay strictly within the configured ceiling; exceeding it returns `Err(InferError::KvBudgetExceeded)` (never OOM/panic).
- Matching prefix tokens MUST produce identical greedy output to cold full-prefill (`<= 1e-3` max logit drift for `f32`/`f16` KV).
- Zero per-token malloc inside the decode loop (verified by unit test / allocation counter or benchmark check).

## 4. Exit Gate

- Repeated prompts with shared prefix (`benches/prompts/fixed_prefix.txt` + 4 tails from `variable_tails.json`) demonstrate:
  - Prefix cache hit rate `>= 80%`.
  - Steady-state TTFT at least `2x` faster than cold prefill on the same model/hardware.
- Quantized `Q8_0` KV cuts KV RSS by `~4x` vs. `f32` KV with documented perplexity/greedy match check.
