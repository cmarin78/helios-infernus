# CURRENT_STATE.md — `helios-infer`

**Updated:** 2026-12-27 (-03:00)
**Coordinator / Auditor:** Antigravity (`agy`) · **Execution muscle:** DeepSeek (`omp` / `cockpit`)
**Isolation:** Independent git repo at `/home/cmarin78/Documents/Projects/pi/helios-infer` (zero changes inside `sourcelang`).

## Phases & Worktrees

| Phase | Branch | Worktree | Spec | Prompt | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 0** — Baseline (`llama.cpp`) | `feat/phase0-baseline` | `../helios-infer-phase0` | [`specs/PHASE_0_BASELINE.md`](../specs/PHASE_0_BASELINE.md) | [`prompts/PHASE_0_DEEPSEEK.md`](../prompts/PHASE_0_DEEPSEEK.md) | `READY_TO_DISPATCH` |
| **Phase 1** — GGUF + CPU `Q8_0`/`Q4_K` | `feat/phase1-cpu-core` | `../helios-infer-phase1` | [`specs/PHASE_1_CPU_CORE.md`](../specs/PHASE_1_CPU_CORE.md) | [`prompts/PHASE_1_DEEPSEEK.md`](../prompts/PHASE_1_DEEPSEEK.md) | `QUEUED` (after Phase 0) |
| **Phase 2** — Arena KV + Prefix Cache | `feat/phase2-arena-prefix-cache` | `../helios-infer-phase2` | [`specs/PHASE_2_ARENA_PREFIX_CACHE.md`](../specs/PHASE_2_ARENA_PREFIX_CACHE.md) | [`prompts/PHASE_2_DEEPSEEK.md`](../prompts/PHASE_2_DEEPSEEK.md) | `QUEUED` (after Phase 1) |
| **Phase 3** — Vulkan `dlopen` Backend | `feat/phase3-vulkan-backend` | `../helios-infer-phase3` | [`specs/PHASE_3_VULKAN_BACKEND.md`](../specs/PHASE_3_VULKAN_BACKEND.md) | [`prompts/PHASE_3_DEEPSEEK.md`](../prompts/PHASE_3_DEEPSEEK.md) | `QUEUED` (after Phase 2) |
| **Phase 4** — Speculative + WFQ | `feat/phase4-speculative-wfq` | `../helios-infer-phase4` | [`specs/PHASE_4_SPECULATIVE_WFQ.md`](../specs/PHASE_4_SPECULATIVE_WFQ.md) | [`prompts/PHASE_4_DEEPSEEK.md`](../prompts/PHASE_4_DEEPSEEK.md) | `QUEUED` (after Phase 3) |

## Next Single Action

Dispatch `prompts/PHASE_0_DEEPSEEK.md` inside `/home/cmarin78/Documents/Projects/pi/helios-infer-phase0` and audit the resulting `benches/baseline_llama_cpp.json`.
