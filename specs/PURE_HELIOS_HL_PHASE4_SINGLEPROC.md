# Pure Helios (`.hl`) Phase 4 Spec — Single-Process `7B`/`14B` (`b1c8a9fc`)

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/pure-helios-hl-singleproc`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-singleproc`
**Compiler / Runtime:** `~/.helios/bin/helios` (`v4.15.0`, commit `b1c8a9fc`):
- `MAX_PERSISTENT_BUFFER_BYTES = 32 GiB` (was `1 GiB`)
- `MAX_SHADER_BINDINGS = 32` (was `16`)
- `MAX_BYTES = 2 GiB` (was `256 MiB`)

## 1. Objective

Remove all three Phase 3 workarounds from `hl/runner.hl` so **`Qwen2.5-0.5B Q8_0`**, **`Qwen2.5-7B Q4_K_M`**, and **`Qwen2.5-14B Q4_K_M`** each run in **one single pure-Helios (`.hl`) process** with **one single replayable command buffer**, zero FIFO sharding, zero `output.weight` slicing, and zero `q4_k_qkv` binding aliasing — aiming to **match or beat `llama.cpp` CUDA (`30.03 tok/s`) and `helios-infer` Rust (`31.43 tok/s`) on `14B Q4_K_M` solo!**

## 2. Workarounds to Remove

1. Delete the 5-worker (`7B`) / 9-worker (`14B`) `__worker` FIFO sharding path — load all layers and `output.weight` directly in the single process.
2. Delete the `< 240 MB` row slicing for `output.weight` `Q6_K` (`451 MiB` / `615 MiB`) — upload in one buffer and run a single `q6_k_matvec` + `hl/argmax.spv` (`4 B` readback).
3. Pass all `18` real bindings to `q4_k_qkv.spv` directly (no `15/16/17 -> 0/1/2` aliasing needed).

## 3. Hard Constraints

- Strictly inside `hl/` (`hl/runner.hl`, `hl/gguf.hl`, `hl/README.md`). Zero changes to `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang`, or `light-reasoning`.
- Effect signature strictly `with sys, fs`.
- Clean up `hl/.helios` before reporting `git status`. Never commit or push.
- Binary size: **`< 1.2 MB`**.
- **Byte-identical greedy output** on all 3 models (`0.5B`, `7B`, `14B`) vs. Phase 3 (`4bf2d44`) and `helios-infer` Rust.

## 4. Exit Gate

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` PASS (`0 diagnostics`).
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` PASS.
- Live RTX 4060 Ti E2E runs (`"The capital of France is"`, 16 tokens, greedy) showing `sharded_workers` gone (single process!), `replayable_forward_cmds: 1`, and **Antes (Phase 3 sharded) vs. Después (Phase 4 single-proc) vs. Rust vs. `llama.cpp` CUDA (`30.03 tok/s`)**!
