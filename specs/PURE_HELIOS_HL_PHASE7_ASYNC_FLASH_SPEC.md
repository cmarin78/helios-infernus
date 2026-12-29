# Pure Helios (`.hl`) Phase 7 — Async Multi-GPU Overlap & Flash-Decode Attention

## Goal
Two high-impact engineering wins enabled by **Helios `e66c49b5`** (`cmd_submit` / `cmd_poll` / `cmd_wait` / `cmd_dispatch_offsets`) and Phase 6's long-context findings:
1. **Push `14B Q4_K_M` past `100+ tok/s` in pure `.hl`** by overlapping **RTX 4060 Ti (`device 0`, `14B` verify)** with **RX 6700 XT (`device 1`, `0.5B` draft)** via non-blocking `std::gpu::cmd_submit` / `std::gpu::cmd_wait` (no threads needed!).
2. **Fix the `10×` long-context decode collapse (`0.5B` `400 → 40.8 tok/s` at `8k`)** by replacing the 4-pass global-memory `scores[]` attention shader with a **single-pass online-softmax (FlashAttention-style)** kernel with parallel `V` reduction across `t` (no serial `for (t = 0..pos)` loop per thread!).

## Verified Helios `e66c49b5` API Signatures (`with sys, fs`)
- `std::gpu::cmd_submit(cmd_handle: Integer) -> Result<Integer, Text>` (non-blocking submit; returns monotonic `fence_handle`).
- `std::gpu::cmd_poll(fence_handle: Integer) -> Result<Boolean, Text>` (`Ok(true)` signaled, `Ok(false)` still running).
- `std::gpu::cmd_wait(fence_handle: Integer) -> Result<Boolean, Text>` (waits, releases fence, leaves cmdbuf executable and replayable).
- `std::gpu::cmd_dispatch_offsets(cmd_handle, shader_handle, buffers, offsets, ranges, workgroups, push_bytes) -> Result<Boolean, Text>` (aligned per-binding `(buffer, offset, range)`).

## Verified Root Cause in `shaders/softmax_attn_static.comp`
Today, each query head runs in 1 workgroup (128 threads):
- Pass 1 writes `scores[score_base + t]` to global memory for `t = 0..pos`.
- Pass 2 reads `scores[]` back to compute `max`.
- Pass 3 reads `scores[]` back to compute `exp()` and writes `scores[]` again.
- Pass 4 has only `lid < head_dim` active (64 threads idle on `0.5B`!), serially looping `t = 0..pos` through global `scores[]`, `pages[]`, and `values[]`.

At `pos = 8192`, `0.5B` only has `193.9 MiB` of total KV (`< 0.7 ms` at `288 GB/s`), yet takes **`22 ms/tok`** because of this serial global-memory attention loop!

## Scope (Allowlist)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/softmax_attn_static.comp`
- `shaders/softmax_attn_static.spv` (compiled with `glslangValidator -V --target-env vulkan1.0` + verified with `spirv-val --target-env vulkan1.0`)

*(Do NOT touch any other `shaders/*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Tasks
### Track A — Async Multi-GPU Speculative Overlap (`cmd_submit` / `cmd_wait`)
- When `draft_device != device` and `has_draft`:
  - Overlap main model's batched `verify` on `device` with draft lookahead proposals on `draft_device` using `std::gpu::cmd_submit` / `std::gpu::cmd_wait` (no threads, no extra IPC).
  - Keep **exact greedy parity** (`generated_ids` byte-identical to solo and single-GPU spec) with clean rollback on rejection.
  - Record `spec_overlap_ms` telemetry when overlap runs.
  - Keep single-GPU path unchanged in behavior.
- *(Bonus if clean within allowlist)*: report whether `cmd_dispatch_offsets` lets us shrink `hl/runner.hl` by dropping redundant embedded base64 shaders in a follow-up (do not break Phase 5/6 parity for the cleanup).

### Track B — Online-Softmax Attention (`shaders/softmax_attn_static.{comp,spv}`)
- Replace the 4-pass global-memory `scores[]` loop with a **single-pass online-softmax (Flash-Decode) algorithm**:
  - Maintain running `(m, l, acc)` per lane across `t = lid, lid + 128, ... <= pos`.
  - Use **parallel reduction over `t`** (tree reduction in `shared` memory for `m`, `l`, and `acc` — zero serial `t = 0..pos` loop per thread!).
  - Keep the **exact same bindings (0..6) and push constant layout** so `hl/runner.hl` stays compatible without ABI churn.
  - Validate with `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv`.
  - Keep `0.5B` default (`400 tok/s`), `7B`, and `14B` greedy `generated_ids` byte-identical (verify no drift!).

## Acceptance Criteria
1. `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv` → PASS.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. **Short-context parity & regression:**
   - `0.5B Q8_0` default: `400 tok/s`, exact 16 IDs.
   - `7B Q4_K_M` `P1` solo vs spec `k=4` (single-GPU) vs dual-GPU (`--device 0 --draft-device 1`): exact 64 IDs.
   - `14B Q4_K_M` `P1` solo vs spec `k=6` (single-GPU) vs dual-GPU (`--device 0 --draft-device 1`): exact 64 IDs.
5. **Measure `14B Q4_K_M` dual-GPU (`--device 0 --draft-device 1`) `P1`/`P2` (`k=4,6`)** — report exact `tok/s`, `gamma`, `draft_ms`, `catchup_ms`, `verify_ms`, `overlap_ms`.
6. **Re-run long-context decode (`512`, `2048`, `4096`, `8192`)** for `0.5B`, `7B`, `14B` (`--prompt P1 --no-print-prompt --max-tokens 64`) and compare **Antes (Phase 6)** vs **Después (Phase 7)**.
7. `git status --porcelain -uall` only contains the allowlist (delete `hl/.helios` before reporting).
