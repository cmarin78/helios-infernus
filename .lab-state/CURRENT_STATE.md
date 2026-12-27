# CURRENT_STATE.md — `helios-infer`

**Updated:** 2026-12-27 (-03:00)
**Coordinator / Auditor:** Antigravity (`agy`) · **Execution muscle:** DeepSeek via manual `omp` (do **not** use `cockpit` — marked for review)
**Isolation:** Independent git repo at `/home/cmarin78/Documents/Projects/pi/helios-infer` (zero changes inside `sourcelang` or `light-reasoning`/Synap).

## Tooling Notes

- **`cockpit`:** `REVIEW_PENDING` — do not dispatch via `cockpit` for now; run `omp` manually in the phase worktree.

## Phases & Worktrees

| Phase | Branch | Worktree | Spec | Prompt | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 0** — Baseline (`llama.cpp`) | `feat/phase0-baseline` | `../helios-infer-phase0` | [`specs/PHASE_0_BASELINE.md`](../specs/PHASE_0_BASELINE.md) | [`prompts/PHASE_0_DEEPSEEK.md`](../prompts/PHASE_0_DEEPSEEK.md) | `DONE` (merged `566ed31`) |
| **Phase 1** — GGUF + CPU `Q8_0`/`Q4_K` | `feat/phase1-cpu-core` | `../helios-infer-phase1` | [`specs/PHASE_1_CPU_CORE.md`](../specs/PHASE_1_CPU_CORE.md) | [`prompts/PHASE_1_DEEPSEEK.md`](../prompts/PHASE_1_DEEPSEEK.md) | `READY_TO_DISPATCH` |
| **Phase 2** — Arena KV + Prefix Cache | `feat/phase2-arena-prefix-cache` | `../helios-infer-phase2` | [`specs/PHASE_2_ARENA_PREFIX_CACHE.md`](../specs/PHASE_2_ARENA_PREFIX_CACHE.md) | [`prompts/PHASE_2_DEEPSEEK.md`](../prompts/PHASE_2_DEEPSEEK.md) | `QUEUED` (after Phase 1) |
| **Phase 3** — Vulkan `dlopen` Backend | `feat/phase3-vulkan-backend` | `../helios-infer-phase3` | [`specs/PHASE_3_VULKAN_BACKEND.md`](../specs/PHASE_3_VULKAN_BACKEND.md) | [`prompts/PHASE_3_DEEPSEEK.md`](../prompts/PHASE_3_DEEPSEEK.md) | `QUEUED` (after Phase 2) |
| **Phase 4** — Speculative + WFQ | `feat/phase4-speculative-wfq` | `../helios-infer-phase4` | [`specs/PHASE_4_SPECULATIVE_WFQ.md`](../specs/PHASE_4_SPECULATIVE_WFQ.md) | [`prompts/PHASE_4_DEEPSEEK.md`](../prompts/PHASE_4_DEEPSEEK.md) | `QUEUED` (after Phase 3) |

## Verified Phase 0 Baseline (`566ed31`)

- Runtime footprint: `llama-server` ELF `17,888 B`, `llama-b12284/*.so` `229.52 MiB` + `cudart/*.so` `828.64 MiB` (**`1,058.18 MiB` total closure**).
- `cpu-0.5b-q8_0`: cold-start `616.84 ms`, peak RSS `1,144,724 KB`, cold TTFT `77.10 ms` -> steady `30.23 ms` (`2.55×`, `95.6%` cache hit), decode `67.58 tok/s`.
- `cpu-3b-q8_0`: cold-start `3,436.55 ms`, peak RSS `4,129,912 KB`, cold TTFT `347.84 ms` -> steady `145.07 ms` (`2.40×`, `95.6%` cache hit), decode `11.71 tok/s`.
- `gpu-14b-q4_k_m`: skipped cleanly (ComfyUI held `120 MiB` VRAM). Re-run once GPU is free before Phase 3 comparison.

## Next Single Action

Dispatch `prompts/PHASE_1_DEEPSEEK.md` inside `/home/cmarin78/Documents/Projects/pi/helios-infer-phase1` (rebased onto `main` `566ed31`) and audit the resulting GGUF + CPU `Q8_0`/`Q4_K` crate.
