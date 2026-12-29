# Pure Helios (`.hl`) Phase 11 — Batched MoE Prefill, Dispatch Fusion & Real-Recall Verification (`Qwen3-30B-A3B`)

## Goal
Accelerate **`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`30.5B` total / `3.3B` active, `17.28 GiB`)** in pure Helios (`.hl`) on **`RTX 4060 Ti (16 GB)` + `RX 6700 XT (12 GB)`**:
1. **Slash `4096` prefill** from **`154.67 s` (token-by-token)** by adding **chunked batched MoE prefill** (`batch <= 16`).
2. **Lift solo MoE decode above `46.04 tok/s`** (toward **`70–100+ tok/s`**) by cutting per-layer Vulkan barrier/dispatch overhead (remember: active weights per token are only `~1.9 GB`, so `46 tok/s ≈ 87 GB/s` — huge headroom below hardware bandwidth!).
3. **Adopt `3090-overkill` honesty on long-context recall:** stop relying solely on cyclic `P1` repetition — include a **non-cyclic needle-in-a-haystack recall check** at `4096` tokens (`--kv-dtype f16`) + declare `kv_dtype` and free VRAM headroom.

## Verified Phase 10 Baseline (`main` @ `1f35996`, binary `1,446,896 B`)
- `Qwen3-30B-A3B` `P1` (`split_layer: 30`): `load_ms: 34,220`, `prefill_ms: 370`, `decode_ms: 1,390`, **`46.04 tok/s`**.
- `Qwen3-30B-A3B` `4096` (`f16` KV): `prefill_ms: 154,670` (token-by-token!).
- `qwen2` regressions: `0.5B` default `400 tok/s`, `7B P2 dual k=6` `160.0 tok/s`, `14B P1 dual k=6` `85.3–87.7 tok/s`.

## Scope (Allowlist)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/moe_ffn_q4k.{comp,spv}`
- `shaders/moe_ffn_q6k.{comp,spv}`
- `shaders/moe_router.{comp,spv}`
- `shaders/qk_norm.{comp,spv}`
- `shaders/moe_ffn_batch_q4k.{comp,spv}` (optional new, only if cleaner for batched MoE prefill)

*(Do NOT modify existing `qwen2` shaders, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. All `.spv` compiled with `glslangValidator -V --target-env vulkan1.0` and validated with `spirv-val --target-env vulkan1.0`. No `git commit` or `git push`.)*

## Tasks
1. **Profile / identify MoE decode bottleneck first:** measure time spent in `dev0` (30 layers) vs `dev1` (18 layers + head) vs 8 KiB host transfer (`cmd_submit`/`cmd_wait`) and count barriers per layer.
2. **Optimize solo MoE decode:**
   - Remove unnecessary `cmd_barrier` / redundant staging syncs inside MoE layers.
   - Tune `moe_ffn_q4k` / `moe_ffn_q6k` workgroup/warp occupancy (e.g., split-K or coalesced loads across `top_k = 8` active experts in one dispatch rather than serial per-expert dispatches if not already fused!).
   - Re-check auto `split_layer` (`L=30` vs `28` vs `32`) balancing **bandwidth time** (not just VRAM size — RX 6700 XT has `384 GB/s` vs RTX 4060 Ti `288 GB/s`!).
3. **Add chunked batched MoE prefill (`batch <= 16`):**
   - Route `qwen3moe` prompt prefill through batched RMSNorm / QKV / QK-norm / RoPE / GQA-attn / MoE FFN chunks (reusing `shaders/batch_*.spv` where ABI matches).
   - Measure `prefill_ms` and `prefill_tok_per_s` at `512`, `2048`, `4096` (`--kv-dtype f16`).
4. **3090-overkill-inspired recall check:**
   - Test a **non-cyclic prompt** with a hidden fact (e.g. a unique synthetic code/phrase) buried inside a `~2k–4k` filler context and verify `Qwen3-30B-A3B` recalls it verbatim at `--kv-dtype f16`.
   - Report `kv_dtype`, `kv_bytes_alloc`, and `nvidia-smi`/free-VRAM note alongside speed.
5. **Keep `qwen2` regressions byte-identical** (`0.5B` default `400 tok/s`, `7B P2 dual k=6` `~156–160 tok/s`, `14B P1 dual k=6` `~85–88 tok/s`).

## Acceptance Criteria
1. All modified/new `.spv` pass `spirv-val --target-env vulkan1.0`.
2. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
3. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS, report exact size.
4. `qwen2` regression parity (3 rows above, byte-identical `generated_ids`).
5. **`Qwen3-30B-A3B` Antes (Phase 10) vs Después (Phase 11):**
   - `P1` & `P2` solo (`64` tok, exact IDs/text coherence): report `dev0_ms`, `dev1_ms`, `xfer_ms`, `tok_per_s`.
   - `512` / `2048` / `4096` (`--kv-dtype f16`): report `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`.
   - Non-cyclic needle recall result at `~2k–4k` tokens.
6. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
