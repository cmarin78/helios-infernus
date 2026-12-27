# Phase 0 Spec — Baseline Benchmark Harness (`llama.cpp` Reference)

**Division:** `[QA-SHIELD]`
**Branch:** `feat/phase0-baseline`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase0`
**Reference Binary:** `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/bin/llama-server` (`llama-b12284`)
**Reference Models (read-only, never copy or modify):**
- Draft / small CPU reference: `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`645M`)
- CPU worker reference: `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-3b-instruct-q8_0.gguf` (`3.4G`)
- GPU master reference: `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf` (`8.4G`)

## 1. Objective

Establish a repeatable, machine-readable baseline JSON (`benches/baseline_llama_cpp.json`) against the exact `llama-server` build and model weights already on this workstation so every subsequent `helios-infer` phase is measured apples-to-apples.

## 2. Deliverables

- `scripts/bench_baseline.py` (Python 3 stdlib only, zero pip deps)
- `benches/prompts/fixed_prefix.txt` (shared immutable system/rules prefix, byte-identical across runs)
- `benches/prompts/variable_tails.json` (4 deterministic short variable tails)
- `benches/baseline_llama_cpp.json` (generated real measurement output)
- `benches/BASELINE_REPORT.md` (concise human-readable table + toolchain/hardware stamp)

## 3. Required Measurements

For each run (1 cold + 3 steady-state repeats per configuration):
1. **Binary & shared library footprint:** stripped size of `llama-b12284` binary + summed size of runtime `.so` libraries loaded via `ldd` / folder scan.
2. **Cold-start latency:** wall-clock milliseconds from spawning `llama-server` to HTTP `/health` returning `200`.
3. **Peak RAM (`Max RSS` KB):** measured via `/usr/bin/time -v` (or `/proc/<pid>/status` `VmHWM` if server runs backgrounded and stopped cleanly).
4. **TTFT (ms):** cold prompt prefill vs. steady-state cached-prefix prefill (SSE streaming `chat/completions` or `/completion`).
5. **Decode throughput (`tok/s`):** sustained generation rate (`predicted_per_second` + client wall-clock verification) at `temperature = 0.0`, `n_predict = 128`, `ctx = 4096`.
6. **Prefix cache hit ratio:** `prompt_n` cached vs. evaluated when reported by `llama-server` timings.

## 4. Safety & Isolation Rules

- Never kill or disturb pre-existing running `llama-server` instances on ports `:8081` or `:8082`. Spawn ephemeral benchmark servers on high unused ports (e.g., `18081`, `18082`) and always tear them down in `try`/`finally`.
- Never write inside `/home/cmarin78/Documents/Projects/pi/sourcelang` or `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning`.
- If GPU memory is already occupied by a live server, detect it cleanly and record `gpu_skipped_reason` instead of crashing or killing anything.
- Default execution must handle missing model files or busy ports gracefully with non-zero clear error messages (no tracebacks on expected errors).

## 5. Exit Gate

- `python3 -m py_compile scripts/bench_baseline.py` passes.
- `scripts/bench_baseline.py --self-check` passes offline without spawning a server.
- `benches/baseline_llama_cpp.json` contains real measured numbers from at least the `0.5B Q8_0` CPU run (and `3B`/`14B` when RAM/VRAM allow).
- `benches/BASELINE_REPORT.md` summarizes the measured baseline and toolchain stamp.
