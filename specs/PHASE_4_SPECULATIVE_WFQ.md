# Phase 4 Spec — Speculative Draft/Verify + WFQ `ThroughputDispatcher`

**Division:** `[CORE-RND]`
**Branch:** `feat/phase4-speculative-wfq`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase4`
**Depends on:** Phase 3 merged into `main`

## 1. Objective

Multiply emitted tokens per full weight read by pairing a tiny draft model (e.g. `qwen2.5-0.5b-instruct-q8_0.gguf` in CPU/L3 cache or spare VRAM) with the main target model (e.g. `Qwen2.5-7B/14B-Q4_K_M` on Vulkan), verified in a single batched forward pass, orchestrated by an in-process Weighted Fair Queueing `ThroughputDispatcher` (ported conceptually from Synap's `ThroughputDispatcher`).

## 2. Deliverables

- `src/speculative.rs`:
  - Draft burst generation (`k` configurable, default `4..6`).
  - Batched verification forward pass on the main model.
  - Exact rejection sampling / greedy equivalence so output distribution matches the main model alone.
  - Acceptance rate telemetry (`gamma = accepted / drafted`).
- `src/dispatcher.rs`:
  - Virtual-clock Weighted Fair Queueing scheduler across heterogeneous GPU + CPU slots with zero starvation (no HTTP IPC, pure in-process channels).
- CLI flags: `--draft-model <path>`, `--draft-k <N>`, `--spec-stats`.

## 3. Hard Constraints

- Greedy (`temp = 0`) speculative decoding MUST produce the **exact same token sequence** as solo main-model greedy decoding on the reference prompts.
- If draft acceptance drops below adaptive threshold, dynamically reduce `k` (or fall back to solo decode) so speculative overhead never makes decoding slower than solo.
- Zero external C deps; keep arena bounds enforced for both draft and main KV-caches simultaneously.

## 4. Exit Gate

- Measure solo vs. speculative (`k = 4, 6`) on the same prompts and hardware:
  - Record acceptance rate `gamma` (target `>= 0.65` on structured/code prompts).
  - Record net `tok/s` speedup vs. Phase 3 solo decode and vs. `benches/baseline_llama_cpp.json`.
  - Confirm greedy token-exact equivalence against solo decode.
