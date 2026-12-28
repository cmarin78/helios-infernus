# Pure Helios (`.hl`) Phase 5 Spec — Speculative Draft/Verify (`100+ tok/s` Track)

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/pure-helios-hl-spec`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-spec`
**Compiler / Runtime:** `~/.helios/bin/helios` (`v4.15.0`, `b1c8a9fc`)
**Base (`main` `84d1412`, RTX 4060 Ti, single `.hl` process, `999,504 B` / `976 KiB`):**
- `0.5B Q8_0` solo: **`400.00 tok/s`**
- `7B Q4_K_M` solo: **`59.26 tok/s`**
- `14B Q4_K_M` solo: **`31.37–32.00 tok/s`** *(beats `llama.cpp` CUDA `30.03 tok/s`!)*

## 1. Objective

Port **batched speculative draft/verify** directly into **pure Helios (`.hl`)** using our already-validated SPIR-V batched shaders (`shaders/{q4_k,q6_k,q8_0}_matmul.spv` + `hl/argmax.spv`!) so we push:
1. **`Qwen2.5-7B-Instruct-Q4_K_M`:** `59.26 tok/s` solo → **`>= 100–120+ tok/s`** (`0.5B Q8_0` draft, `k = 4, 6`).
2. **`Qwen2.5-14B-Instruct-Q4_K_M`:** `31.37–32.00 tok/s` solo → **`>= 65–85+ tok/s`** (`0.5B Q8_0` draft, `k = 4, 6, 8`, single GPU first — and test if **dual-GPU `4060 Ti` main + `RX 6700 XT` draft** works via `.hl` device selector!).
3. **Preserve exact greedy parity** (`temp = 0`) vs. solo `.hl` and `v0.1-rust` on `P1` (`"The capital of France is"`), `P2` (`"fn fibonacci(n: u64) -> u64 {"`), and `64` generated tokens!

## 2. Architecture (100% Pure Helios `.hl`, Zero Rust Changes)

- Reuse existing `shaders/{q4_k,q6_k,q8_0}_matmul.spv`, `shaders/{q4_k,q6_k,q8_0}_{matvec,qkv,ffn}.spv`, `shaders/{rmsnorm,rope,swiglu,softmax_attn}.spv`, and `hl/argmax.spv` — zero external deps!
- Add CLI flags to `hl/runner.hl`:
  - `--draft <path.gguf>`
  - `--draft-k <N>` (default `4`, allow `1..=12`)
  - `--max-tokens <N>` (default `16`, test `64`)
  - `--prompt <text>` or default `P1` (with known token IDs for `P1` and `P2`)
  - `--device <idx>` / `--draft-device <idx>` (optional if dual-GPU runs cleanly in one `.hl` process!)
- Keep **solo path** untouched when `--draft` is omitted (`0` regression on `0.5B` `400 tok/s`, `7B` `59.26`, `14B` `31.4–32.0`).

## 3. Hard Constraints

- Strictly inside `hl/` (`hl/runner.hl`, `hl/gguf.hl`, `hl/push.hl`, `hl/README.md`). Zero changes to `shaders/*`, `Cargo.toml`, `sourcelang`, or `light-reasoning`.
- Effect signature strictly `with sys, fs`.
- Clean up `hl/.helios` before reporting `git status`. Never commit or push.
- Binary size target: **`< 1.3 MB`**.
- **Honest physics check:** report `draft_ms`, `verify_ms`, `gamma`, `accepted/drafted`, `tok/s` for **`k = 4, 6, 8`** on both `7B` and `14B` (`P1` and `P2`, `64` tokens). Never fabricate numbers or sacrifice greedy parity!

## 4. Exit Gate

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` PASS (`0 diagnostics`).
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` PASS.
- **Exact greedy output parity** (solo == spec `k=4, 6, 8`) on `7B` and `14B` (`P1` & `P2`, `64` tok).
- **`7B Q4_K_M` crosses `100+ tok/s`** in pure Helios `.hl`!
- **`14B Q4_K_M` clears `65+ tok/s`** (and measures `k=6, 8` headroom toward `100+ tok/s`!).
