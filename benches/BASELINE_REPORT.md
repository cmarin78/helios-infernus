# Phase 0 Baseline Report — `llama.cpp` Reference (`llama-b12284`)

Machine-readable source of truth: `benches/baseline_llama_cpp.json`
(`schema_version: helios-infer.baseline.v1`, generated `2026-12-27T19:28:18+00:00`).

Reproduce with:

```bash
python3 -m py_compile scripts/bench_baseline.py
python3 scripts/bench_baseline.py --self-check
python3 scripts/bench_baseline.py --out benches/baseline_llama_cpp.json
```

## Toolchain & Hardware Stamp

| Item | Value |
|---|---|
| Reference binary | `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/bin/llama-server` (wrapper -> `bin/llama-b12284/llama-server`) |
| llama.cpp version | `version: 0.9.0-dev (build 12284, commit 9e9619d03)` |
| llama-server binary | 17,888 bytes (0.02 MiB); SHA-256 `4090046cbf03a09730e38e6b00126d2671a4c60b207e901f12ff177b807777a7` |
| Python | 3.15.3 (CPython) — harness is stdlib only |
| rustc | `rustc 1.98.0 (88d9e12ae 2026-08-18)` |
| cargo | `cargo 1.98.0 (797e8a9bc 2026-08-05)` |
| Kernel / arch | `7.0.0-48-generic` / `x86_64` |
| CPU | AMD Ryzen 9 9950X 16-Core Processor (32 logical CPUs) |
| RAM | 126,146.5 MiB total / 67,999.2 MiB available at start |
| GPU | NVIDIA GeForce RTX 4060 Ti, 16,380 MiB total / 15,798 MiB free at start (153 MiB used) |

## Binary & Shared Library Footprint

| Component | Files | Size |
|---|---:|---:|
| `llama-b12284/llama-server` (real ELF) | 1 | 0.02 MiB |
| Runtime `.so` loaded via `ldd` (unique realpaths) | 16 | 37.47 MiB |
| Binary + `ldd` loaded `.so` | — | 37.48 MiB |
| `llama-b12284/` folder `.so` scan | 29 | 229.52 MiB |
| `cudart-...-cuda-12.8-x64/` folder `.so` scan | 3 | 828.64 MiB |
| Binary + `llama-b12284` `.so` | — | 229.54 MiB |
| Binary + `llama-b12284` `.so` + `cudart` `.so` | — | 1058.18 MiB |

`ldd` note: `linux-vdso.so.1` is reported under `missing` because it is a kernel-provided virtual DSO with no file on disk.

## Workload & Settings

| Setting | Value |
|---|---|
| Fixed prefix | `benches/prompts/fixed_prefix.txt` — 2,376 bytes, SHA-256 `2945c0151ccae6e2afc67d6ca7a418248db19dd9aec8dd7f5e23369d0388700f`, ~594 estimated tokens (chars/4); actual tokenized with tail = 472–477 tokens |
| Variable tails | `benches/prompts/variable_tails.json` — 4 deterministic tails (`tail_1`..`tail_4`) |
| Protocol | HTTP `POST /completion`, SSE streaming, loopback `127.0.0.1`, ephemeral port(s) from `18081` |
| Decoding | `temperature=0.0`, `seed=42`, `cache_prompt=true`, `n_predict=128`, `ctx=4096`, `-np 1`, `-t 8`, `--no-warmup` |
| Schedule | 1 cold request (`tail_1`, fresh server) + 3 steady-state repeats (`tail_2`, `tail_3`, `tail_4`) sharing the same byte-identical prefix |
| Prefix cache tokens reused | `cache_n = 452` tokens in every steady-state run |

## Measured Baseline (real run)

| Config | Status | Cold-start (ms) | Peak RSS (KB / MiB) | Cold TTFT (ms) | Steady TTFT mean / median (ms) | Cold decode (tok/s) | Steady decode mean (tok/s) | Steady prefix cache hit | TTFT cold/steady speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cpu-0.5b-q8_0` (Qwen2.5-0.5B-Instruct Q8_0) | measured | 616.841 | 1,144,724 KB / 1117.89 MiB | 77.102 | 30.234 / 29.292 | 67.922 | 67.580 | 0.9563 (95.56–95.76%) | 2.55× |
| `cpu-3b-q8_0` (Qwen2.5-3B-Instruct Q8_0) | measured | 3436.551 | 4,129,912 KB / 4033.12 MiB | 347.841 | 145.066 / 151.243 | 11.795 | 11.705 | 0.9563 (95.56–95.76%) | 2.40× |
| `gpu-14b-q4_k_m` (Qwen2.5-14B-Instruct Q4_K_M) | skipped | — | — | — | — | — | — | — | — |

### Per-run detail

| Config | Run | Tail | TTFT (ms) | Wall (ms) | Tokens eval (cache_n + prompt_n) | Cache hit | Server tok/s | Client tok/s |
|---|---|---|---:|---:|---|---:|---:|---:|
| `cpu-0.5b-q8_0` | cold | `tail_1` | 77.102 | 1946.991 | 477 (0 + 477) | 0.0000 | 67.922 | 67.923 |
| `cpu-0.5b-q8_0` | steady 1 | `tail_2` | 29.292 | 1984.128 | 473 (452 + 21) | 0.9556 | 64.973 | 64.972 |
| `cpu-0.5b-q8_0` | steady 2 | `tail_3` | 27.959 | 1879.095 | 472 (452 + 20) | 0.9576 | 68.613 | 68.611 |
| `cpu-0.5b-q8_0` | steady 3 | `tail_4` | 33.450 | 1870.070 | 473 (452 + 21) | 0.9556 | 69.154 | 69.155 |
| `cpu-3b-q8_0` | cold | `tail_1` | 347.841 | 11115.262 | 477 (0 + 477) | 0.0000 | 11.795 | 11.795 |
| `cpu-3b-q8_0` | steady 1 | `tail_2` | 157.359 | 10825.154 | 473 (452 + 21) | 0.9556 | 11.905 | 11.905 |
| `cpu-3b-q8_0` | steady 2 | `tail_3` | 126.597 | 11110.095 | 472 (452 + 20) | 0.9576 | 11.563 | 11.563 |
| `cpu-3b-q8_0` | steady 3 | `tail_4` | 151.243 | 11055.079 | 473 (452 + 21) | 0.9556 | 11.648 | 11.647 |

Client tok/s = `(predicted_n - 1) / (last_token_ts - first_token_ts)`; server tok/s = `timings.predicted_per_second`. Both agree within rounding.

## GPU Skip

`gpu-14b-q4_k_m` was skipped cleanly without disturbing any process:

```text
gpu_skipped_reason: GPU VRAM occupied by existing process(es): pid=341837 process=/home/cmarin78/ComfyUI/.venv/bin/python3 used=120 MiB; skipped GPU run without disturbing them
```

## Safety & Isolation

- Ephemeral benchmark servers ran on free loopback `127.0.0.1:18081` (each CPU config used a freshly spawned server there); the pre-existing listeners on `10.248.0.1:18081` (pid 3797769) and `127.0.0.1:18082` (pid 3797782) were never contacted or signalled and remained unchanged.
- No listeners existed on `:8081`/`:8082` before or after; no `llama-server` process outside this harness was touched.
- Every spawned server was terminated via its own process group in `try`/`finally`; temporary server logs were removed.
- Reference binary, models, `sourcelang`, and `light-reasoning` were only read; no files written outside this repo worktree.

## Notes / Interpretation

- The 0.5B CPU config fits comfortably at ~1.1 GiB peak RSS (model 644 MiB + runtime + 4096-token KV).
- The 3B Q8_0 CPU config peaks at ~4.0 GiB RSS and decodes at ~11.7 tok/s on 8 threads.
- Shared-prefix caching cuts TTFT by ~2.4–2.55× here (`cache_n=452`, hit ratio ~95.6%), because the 452-token prefix is reused and only the 20–21 tail tokens are evaluated.
- GPU measurements (14B Q4_K_M) are intentionally absent until no other GPU compute process occupies VRAM; rerun the harness then to fill in `gpu-14b-q4_k_m`.
