# Pure Helios (`.hl`) Phase 6 — Long-Context Benchmark & Batched Prefill

Pure Helios Qwen2.5 inference runner with **chunked batched prefill** and
explicit long-context controls (`--prompt-len`, `--ctx`, `--no-print-prompt`)
on Helios `v4.15.0` (`b1c8a9fc`, RTX 4060 Ti, `16 GB`).

## Outcome

- **Batched prefill** reuses the Phase 5 `BatchGpu` path in `16`-token chunks
  (the shader specialization limit `TOK = 1..16`) over tokens
  `[0, prompt_len - 2]`, then computes `output.weight` + argmax for the final
  token on the single-token path. Draft prefill uses its own batched prefill
  commands for the `0.5B` draft model.
- **Prompt length and context knobs:** `--prompt-len <N>` cycles the chosen
  prompt IDs to exactly `N` tokens; `--ctx <N>` sets explicit KV capacity and
  fails closed when `ctx < prompt_len + max_tokens + 8`;
  `--no-print-prompt` skips the `O(N^2)` `prompt_text` concatenation/printing
  (also auto-skipped above `64` tokens).
- **Telemetry:** `ctx_capacity`, `prompt_tokens`, `kv_bytes_alloc`, and
  `prefill_tok_per_s` are printed alongside the existing timing lines.
- **All requested sweep points completed without OOM or error at `8192`
  tokens on `14B` (`f32` KV = `3102.0 MiB` main, plus `8.4 GiB` weights).**
- **Regression parity is byte-identical:** `0.5B` default `16` tokens reaches
  `400 tok/s` with the same 16 IDs; `7B` `P1` solo (`57.14`) == spec `k=4`
  (`101.59`); `14B` `P1` solo (`29.77`) == spec `k=6` (`85.33`), 64 IDs each.

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# Long-context row (greedy, max_tokens=64, temp=0 by construction)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P1 --prompt-len 4096 --max-tokens 64 --no-print-prompt

# 14B speculative k=6 at 4096 prompt tokens
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <14B-Q4_K_M.gguf> \
  --prompt P1 --prompt-len 4096 --max-tokens 64 --no-print-prompt \
  --draft <0.5B-Q8_0.gguf> --draft-k 6

# Adversarial fail-closed validation
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <0.5B-Q8_0.gguf> \
  --prompt P1 --prompt-len 64 --ctx 16
# -> hl-runner error: --ctx too small: need at least 88 (exit 1)
```

## Long-context sweep (RTX 4060 Ti, `max_tokens=64`, `temp=0`, `P1`)

`kv_mib` is the main model `f32` KV allocation
(`2 * n_layer * kv_dim * capacity * 4 B`), reported by `kv_bytes_alloc / 2^20`.
`decode_tok_s` is `tok_per_s` for the `64` generated tokens. All rows: `rc=0`,
no OOM, no error. Timings use in-run `std::sysmon::uptime` (`10 ms` granularity).

| Model | `prompt_len` | `ctx_capacity` | `kv_mib` | `prefill_ms` | `prefill_tok_s` | `decode_ms` | `decode_tok_s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.5B Q8_0` | 512 | 592 | 13.88 | 250 | 2048.00 | 260 | 246.15 |
| `0.5B Q8_0` | 2048 | 2128 | 49.88 | 1500 | 1365.33 | 510 | 125.49 |
| `0.5B Q8_0` | 4096 | 4176 | 97.88 | 4400 | 930.91 | 870 | 73.56 |
| `0.5B Q8_0` | 8192 | 8272 | 193.88 | 14550 | 563.02 | 1570 | 40.76 |
| `7B Q4_K_M` | 512 | 592 | 64.75 | 1520 | 336.84 | 1250 | 51.20 |
| `7B Q4_K_M` | 2048 | 2128 | 232.75 | 8520 | 240.38 | 1660 | 38.55 |
| `7B Q4_K_M` | 4096 | 4176 | 456.75 | 24330 | 168.35 | 2190 | 29.22 |
| `7B Q4_K_M` | 8192 | 8272 | 904.75 | 77380 | 105.87 | 3270 | 19.57 |
| `14B Q4_K_M` | 512 | 592 | 222.00 | 3050 | 167.87 | 2420 | 26.45 |
| `14B Q4_K_M` | 2048 | 2128 | 798.00 | 17280 | 118.52 | 3230 | 19.81 |
| `14B Q4_K_M` | 4096 | 4176 | 1566.00 | 49130 | 83.37 | 4350 | 14.71 |
| `14B Q4_K_M` | 8192 | 8272 | 3102.00 | 153670 | 53.31 | 6590 | 9.71 |
| `14B Q4_K_M` + spec `k=6` | 4096 | 4176 | 1566.00 (+97.88 draft) | 53600 | 76.42 | 2250 | 28.44 |

Spec `k=6` at `4096`: `spec_drafted=54`, `spec_accepted=54`, `gamma=1.0`,
`10` bursts, `draft_ms=630`, `catchup_ms=220`, `verify_ms=1400`.

## Bottleneck hit

- **Attention is `O(N^2)` in context**: prefill throughput falls with
  `prompt_len` (`0.5B` `2048 -> 563 tok/s` from `512 -> 8192`; `14B` `167.87 ->
  53.31 tok/s`) because the embedded batched attention kernel scans the full
  KV prefix per token/head. At `8192` tokens on `14B`, prefill is `153.67 s`
  and decode is `6590 ms` (`9.71 tok/s`): attention/cache traffic, not weight
  upload, dominates.
- **Chunk size is capped at `16`** by the existing `q4_k_matmul`/`q6_k_matmul`
  specialization (`TOK = 1..16`); chunks are `16`, with the final partial
  remainder and final token on the solo path. `f32` KV at `14B`/`8192` is
  `3102 MiB`; `16k` would be `~6.0 GiB` and `32k` `~12 GiB` beyond the
  weights, i.e. the `16 GB` card is the ceiling (no OOM at `8192`).
- **Replay check is included** in `prefill_ms`: the final token replay runs
  one extra solo forward (`~30 ms` on `14B`), keeping `cmd_replay_ok: true`
  honest for the batched path.

## Verification evidence (Phase 6)

- `helios check hl/runner.hl`: `ok: hl/runner.hl (75 functions, 0 diagnostics)`.
- `helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1285920 B` (`1.23 MiB`, stripped,
  `< 1.35 MB`).
- Regression parity after final build: `0.5B` default 16 IDs match the Phase 4/5
  sequence (`12095, 13, 1084, ...`, `400 tok/s`); `7B P1` solo vs spec `k=4`
  64 IDs match (`57.14` vs `101.59 tok/s`); `14B P1` solo vs spec `k=6` 64 IDs
  match (`29.77` vs `85.33 tok/s`).
- Adversarial `--prompt P1 --prompt-len 64 --ctx 16`:
  `hl-runner error: --ctx too small: need at least 88`, exit `1`, no panic.
- `hl/.helios` removed before final `git status`; only `hl/runner.hl` and
  `hl/README.md` differ.

---

# Pure Helios (`.hl`) Phase 5 — Batched Speculative Draft/Verify

Pure Helios Qwen2.5 inference runner with **batched speculative draft/verify**
(`0.5B Q8_0` draft + `7B`/`14B Q4_K_M` main) on Helios `v4.15.0`
(`b1c8a9fc`, RTX 4060 Ti).

**Outcome (64 tokens, greedy `temp=0`, RTX 4060 Ti, single `.hl` process):**

- **`7B Q4_K_M`:** `57.14–57.66` tok/s solo → **`100.0–101.6` tok/s** (`P1`, `k=4`),
  **`112.28` tok/s** (`P2`, `k=4`), **`130.61` tok/s** (`P2`, `k=6`).
- **`14B Q4_K_M`:** `29.77` tok/s solo (64 tok; `31.37` at 16 tok) →
  **`68.09 / 71.11` tok/s** (`k=4`), **`86.49 / 72.73` tok/s** (`k=6`),
  **`73.56 / 69.57` tok/s** (`k=8`) on `P1 / P2`.
- **Exact greedy parity:** `generated_ids` are byte-identical solo == spec for
  `k = 4, 6, 8` on `7B` and `14B` (`P1` and `P2`, 64 tokens).
- **Solo path preserved:** `0.5B Q8_0` default `16` tok = `400–533` tok/s
  (`decode_ms 30–40`, 10 ms `uptime` quantization); `7B` 16 tok = `61.54`;
  `14B` 16 tok = `31.37`; solo runs with `--draft` omitted load no batch
  resources and execute the unchanged replayable single-token path.
- **Binary:** `1,262,872 B` (`1.20 MiB`, stripped, target `< 1.3 MB`).

## Files and scope

| File | Role |
|---|---|
| `hl/runner.hl` | Solver/inference runner; adds `--draft`, `--draft-k`, `--max-tokens`, `--prompt`, `--device`, `--draft-device`; batched verify command, GPU embedding dequant, embedded batch kernels, speculative greedy loop |
| `hl/gguf.hl` | GGUF parser (unchanged) |
| `hl/push.hl` | Push-constant packer (unchanged) |
| `hl/README.md` | This report |

Only `hl/runner.hl` and `hl/README.md` changed. `shaders/*`, `sourcelang`,
`light-reasoning`, `Cargo.toml`, and `src/*` are untouched. Effect signature is
strictly `with sys, fs`. No commit or push was made.

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# Solo (default prompt P1, 16 tokens)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf>

# Speculative 64 tokens, greedy, P1/P2
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <main.gguf> \
  --draft <0.5B-Q8_0.gguf> --draft-k 4 --max-tokens 64 --prompt P1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <main.gguf> \
  --draft <0.5B-Q8_0.gguf> --draft-k 6 --max-tokens 64 --prompt P2

# Optional explicit devices (0 = RTX 4060 Ti, 1 = RX 6700 XT)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <main.gguf> \
  --draft <0.5B-Q8_0.gguf> --draft-k 4 --max-tokens 64 --prompt P1 \
  --device 0 --draft-device 0

rm -rf hl/.helios
git status --porcelain -uall && git diff --name-only HEAD
```

Prompt IDs: `P1` = `[785, 6722, 315, 9625, 374]` (`The capital of France is`);
`P2` = `[8822, 75698, 1445, 25, 575, 21, 19, 8, 1464, 575, 21, 19, 314]`
(`fn fibonacci(n: u64) -> u64 {`).

## Architecture

- **Draft model (`0.5B Q8_0`)** runs the existing solo replayable token path
  (`q8_0_qkv`, `q8_0_matvec`, `q8_0_ffn`, `softmax_attn_static`, `argmax`,
  `rmsnorm`) with a GPU-dequantized Q8_0 token embedding; its KV cache is
  separate from the main model.
- **Main model verify** is one batched forward over `k+1` tokens per burst
  (first burst after prefill is `k` tokens). One replayable command buffer is
  pre-recorded per batch size `B = 1..k+1`, so a verify costs a single
  `cmd_submit_wait` and only `4 * B` bytes of argmax readback (`4 B/token`).
- **Projections** reuse the validated batched SPIR-V kernels
  `shaders/{q4_k,q6_k,q8_0}_matmul.spv` with exact per-batch specialization
  (`TOK = B`, `q4_k` `ROWS = 2` for `B <= 8`, `4` above; `FULL = 1`), including
  the `q6_k_matmul` output projection and per-tensor-type dispatch for mixed
  `Q4_K`/`Q6_K` layers.
- **Per-token kernels missing batch support in `shaders/`** (`rmsnorm`, `rope`,
  `attention`, `argmax`, token-embedding dequant) are compiled offline,
  validated with `spirv-val --target-env vulkan1.0`, optimized with
  `spirv-opt -Os` and embedded as base64 in `hl/runner.hl`. Helios
  `std::gpu::cmd_dispatch` binds whole buffers only (no descriptor offsets), so
  embedded batch kernels are needed to keep per-token work on-device without
  host round-trips; no new files are added and `shaders/*` is unmodified.
  `shaders/swiglu.spv` already operates elementwise over the flattened
  `[B, n_ff]` buffer and is reused as-is.
- **Attention** is causal GQA over the existing `[layer][capacity][kv_dim]` KV
  cache; RoPE cos/sin tables are uploaded once and indexed by position; batch
  KV writes and attention use identity page mapping matching the solo path.
- **Greedy speculative loop** mirrors the archived Rust engine: draft burst
  proposals from greedy draft argmax, batched verification of carried token +
  drafts, exact match acceptance, correction token, draft catch-up with
  `next_token`, and no catch-up when one token remains.
- **Device selector:** every GPU allocation/shader/command uses the selected
  device index. Dual-GPU (`--device 0 --draft-device 1`) was verified to run
  and preserve byte-identical greedy output, but is slower synchronously
  (`draft_ms + catchup_ms` rose from `210 ms` to `440 ms` on RX 6700 XT in this
  runner); single-GPU remains the default and fastest path.

## Measured results (RTX 4060 Ti, 64 tokens, greedy, `temp=0`)

Timings use in-run `std::sysmon::uptime` (`10 ms` `/proc/uptime` granularity);
`draft_ms` is draft proposal time, `catchup_ms` is draft catch-up time,
`verify_ms` is main batched verification time. Binary size: `1,262,872 B`
(stripped). Reference: `llama.cpp` CUDA `14B Q4_K_M` solo = `30.03 tok/s`
(no `7B` CUDA reference recorded in this worktree). `P1`/`P2` solo == spec
`generated_ids` byte-identical for every row.

| Model / Prompt | Engine | `k` | `tok/s` | `gamma` | `draft_ms` | `catchup_ms` | `verify_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `7B Q4_K_M` P1 | `.hl` solo | — | 57.14 | — | — | — | — |
| `7B Q4_K_M` P1 | `.hl` spec | 4 | **98.46–101.59** | 0.6027 | 120–160 | 50–70 | 410–460 |
| `7B Q4_K_M` P1 | `.hl` spec | 6 | 90.14 | 0.4500 | 220 | 50 | 440 |
| `7B Q4_K_M` P1 | `.hl` spec | 8 | 76.19 | 0.3770 | 290 | 40 | 510 |
| `7B Q4_K_M` P2 | `.hl` solo | — | 57.14 | — | — | — | — |
| `7B Q4_K_M` P2 | `.hl` spec | 4 | **112.28** | 0.7231 | 150 | 70 | 350 |
| `7B Q4_K_M` P2 | `.hl` spec | 6 | **130.61** | 0.7222 | 140 | 70 | 280 |
| `7B Q4_K_M` P2 | `.hl` spec | 8 | **112.28** | 0.6235 | 210 | 40 | 320 |
| `14B Q4_K_M` P1 | `.hl` solo | — | 29.77 | — | — | — | — |
| `14B Q4_K_M` P1 | `.hl` spec | 4 | **68.09** | 0.6571 | 130 | 80 | 730 |
| `14B Q4_K_M` P1 | `.hl` spec | 6 | **86.49** | 0.7879 | 150 | 50 | 540 |
| `14B Q4_K_M` P1 | `.hl` spec | 8 | **73.56** | 0.6092 | 180 | 30 | 660 |
| `14B Q4_K_M` P2 | `.hl` solo | — | 29.77 | — | — | — | — |
| `14B Q4_K_M` P2 | `.hl` spec | 4 | **71.11** | 0.7015 | 130 | 80 | 690 |
| `14B Q4_K_M` P2 | `.hl` spec | 6 | **72.73** | 0.6250 | 190 | 50 | 640 |
| `14B Q4_K_M` P2 | `.hl` spec | 8 | **69.57** | 0.5909 | 170 | 50 | 700 |
| `14B Q4_K_M` P1/P2 | `llama.cpp` CUDA | — | 30.03 | — | — | — | — |

`7B P1 k=4` repeated 5 times after the final build: `100.0, 100.0, 101.59,
100.0, 100.0 tok/s` (median `100.0`, mean `100.32`). The 10 ms clock makes
individual 64-token runs quantize to 10 ms steps. `14B` solo `16` tok =
`31.37 tok/s` (`decode_ms 510`), matching the Phase 4 baseline range.

### 14B toward `100+ tok/s`

At `k=6` (`14B P1`), the verify pass is `540 ms` for 12 bursts (~`45 ms/burst`,
`8.4 GiB` of weights ≈ `187 GB/s` effective including batched `q4_k`/`q6_k`
compute) and draft+catchup is `200 ms`; even zero draft cost would give
`64 / 0.54 ≈ 118 tok/s`, while `64 / (0.54 + 0.20) = 86.5 tok/s`. The remaining
gap to `100+` is: (a) overlapping the independent draft GPU work (e.g. the
`0.5B` draft on the idle `RX 6700 XT`) with main verification — Helios
`std::gpu` currently exposes only synchronous `cmd_submit_wait` and pure
parallel closures that cannot issue `sys/fs` GPU calls, so this needs runtime
async submit or a worker process; (b) cutting verify weight traffic via a
smaller format (`Q2_K`/mixed precision) or MoE sparse activation; (c) raising
acceptance/tokens per burst or further fusing batch kernels. Within the
current synchronous single-GPU `.hl` runner, `86.5 tok/s` (`k=6`, P1) is the
measured ceiling of this work.

## Verification evidence

- `helios check hl/runner.hl`: `ok: hl/runner.hl (72 functions, 0 diagnostics)`.
- `helios build hl/runner.hl -o target/hl-runner`: PASS; `stat` `1,262,872 B`,
  ELF 64-bit, stripped.
- All 12 solo/spec (`7B`/`14B` × `P1`/`P2` × `k=4,6,8`) `generated_ids` match
  byte-for-byte; `P1` solo outputs match the Phase 4 greedy sequences.
- Edge checks on `0.5B` main/draft: `--max-tokens 1,2,3,5` all match solo
  `generated_ids`; `--draft-k 12 --max-tokens 20` (batch sizes up to 13) runs
  and matches.
- Dual-GPU check: `--device 0 --draft-device 1` produces byte-identical
  `generated_ids` for `7B` P1 `k=4`, but synchronous draft time on the AMD GPU
  is slower.
- `hl/.helios` removed before the final `git status` check.
