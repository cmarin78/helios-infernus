# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 7: Async Multi-GPU Overlap & Online-Softmax Attention

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-p7`
- **Branch:** `feat/pure-helios-hl-async-flash` (base `main`)
- **Helios toolchain:** `~/.helios/bin/helios` is already updated to `e66c49b5` (`sha256: 66c5ea3b...`) with `cmd_submit`, `cmd_poll`, `cmd_wait`, and `cmd_dispatch_offsets` (`with sys, fs`).
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/softmax_attn_static.comp`
- `shaders/softmax_attn_static.spv`

Do NOT touch any other `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE7_ASYNC_FLASH_SPEC.md`
2. `shaders/softmax_attn_static.comp`
3. In `hl/runner.hl`: the speculative loop (`if !has_draft ... else ...`) and `run_token` / `cmd_submit_wait` calls.

## Key Facts Already Verified
- New Helios `e66c49b5` signatures (`with sys, fs`):
  - `std::gpu::cmd_submit(cmd_handle: Integer) -> Result<Integer, Text>`
  - `std::gpu::cmd_poll(fence_handle: Integer) -> Result<Boolean, Text>`
  - `std::gpu::cmd_wait(fence_handle: Integer) -> Result<Boolean, Text>`
  - `std::gpu::cmd_dispatch_offsets(cmd_handle, shader_handle, buffers, offsets, ranges, workgroups, push_bytes) -> Result<Boolean, Text>`
- Remember: re-recording (`cmd_dispatch`, `cmd_dispatch_offsets`, `cmd_barrier`) on an in-flight cmdbuf returns an `Error` until `cmd_wait(fence)` completes.
- Baseline Phase 6 long-context decode (`f32` KV, RTX 4060 Ti, `P1`, 64 tok):
  - `0.5B`: `400` (`80`) → `246.2` (`512`) → `125.5` (`2k`) → `73.6` (`4k`) → **`40.8`** (`8k`)
  - `7B`: `56.1` (`80`) → `51.2` (`512`) → `38.6` (`2k`) → `29.2` (`4k`) → **`19.6`** (`8k`)
  - `14B`: `29.9` (`80`) → `26.5` (`512`) → `19.8` (`2k`) → `14.7` (`4k`) → **`9.7`** (`8k`)
- Baseline Phase 5 single-GPU speculative (`P1`, 64 tok):
  - `7B k=4`: `98.46–101.6 tok/s`; `P2 k=6`: `128.0–130.6 tok/s`
  - `14B k=6`: `85.33–86.49 tok/s` (`verify = 570 ms`, `draft = 140 ms`, `catchup = 40 ms`)
- Keep shader paths relative (`"shaders/"` and `"hl/argmax.spv"`).

## Tasks
1. **Track B — Online-softmax attention (`shaders/softmax_attn_static.{comp,spv}`):**
   - Replace the 4-pass global-memory `scores[]` algorithm and serial `for (t = 0..pos)` `V` loop with a single-pass online-softmax (Flash-Decode) shader keeping identical bindings (0..6) and push constant layout.
   - Ensure parallel reduction over `t` for `max`, `sum`, and `V` accumulation (no thread serially walking `0..pos`).
   - Compile with `glslangValidator -V --target-env vulkan1.0` and verify with `spirv-val --target-env vulkan1.0`.
   - Confirm exact greedy `generated_ids` parity across `0.5B`, `7B`, `14B`.
2. **Track A — Async multi-GPU overlap (`hl/runner.hl`):**
   - When `draft_device != device` and `has_draft`, overlap main `verify` (`device 0`, RTX 4060 Ti) with draft proposal burst (`device 1`, RX 6700 XT) using `cmd_submit` / `cmd_wait` (no threads!).
   - Guarantee exact greedy parity (`generated_ids` byte-identical to solo and single-GPU spec) and clean KV rollback on rejection.
   - Emit `spec_overlap_ms: <ms>`.
3. Verify:
   - `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv`
   - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
   - `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` and `stat -c %s target/hl-runner`
4. Benchmark and update `hl/README.md`:
   - `0.5B` default (`400 tok/s`, 16 IDs exact).
   - `7B` & `14B` (`P1`/`P2`, `k=4,6`) single-GPU vs dual-GPU (`--device 0 --draft-device 1`) — exact `tok/s`, `gamma`, `draft_ms`, `catchup_ms`, `verify_ms`, `overlap_ms`, parity check.
   - Long-context decode (`512`, `2048`, `4096`, `8192`) Antes (Phase 6) vs Después (Phase 7) for `0.5B`, `7B`, `14B`.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Exact `spirv-val`, `helios check`, `helios build`, and binary size
- Dual-GPU vs single-GPU speculative table (`7B`, `14B`, `P1`/`P2`, `k=4,6`) with exact `generated_ids` parity check
- Long-context Antes vs Después table (`512`, `2048`, `4096`, `8192`) for `0.5B`, `7B`, `14B`
- Honest note of any bottleneck or trade-off remaining
