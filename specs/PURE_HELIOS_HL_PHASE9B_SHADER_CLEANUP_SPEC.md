# Pure Helios (`.hl`) Phase 9B — Eliminate Embedded Base64 Shaders

## Goal
Remove all 6 opaque `embedded_*_b64()` SPIR-V blobs from `hl/runner.hl` (lines ~1783–1806):
- `embedded_rmsnorm_b64`
- `embedded_rope_kv_b64`
- `embedded_attn_b64`
- `embedded_embed_q8_b64`
- `embedded_embed_b64`
- `embedded_argmax_b64`

Where an existing `shaders/*.spv` already covers the kernel using `std::gpu::cmd_dispatch_offsets`, reuse it directly; for genuinely distinct batch kernels, extract them into real, validated `shaders/batch_*.spv` files loaded via `load_shader(spv_dir, ...)` (so **zero base64 SPIR-V blobs remain in `hl/runner.hl`**!).

*(Also delete the base64 decoder helper in `hl/runner.hl` if no longer referenced.)*

## Scope (Allowlist)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/batch_*.spv` (new files only for batch kernels that cannot reuse an existing `shaders/*.spv` via `cmd_dispatch_offsets`)
- `shaders/batch_*.comp` (only if source is already available/reconstructed cleanly; do NOT invent fake source comments)

*(Do NOT modify existing Phase 1–9 shaders `q4_k_*`, `q8_0_*`, `q6_k_*`, `softmax_attn_static*`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`. No `git commit` or `git push`.)*

## Acceptance Criteria
1. `grep -n "embedded_.*_b64" hl/runner.hl` returns **0 matches**.
2. Every new `shaders/batch_*.spv` passes `spirv-val --target-env vulkan1.0`.
3. Shader paths remain relative (`"shaders/"` and `"hl/argmax.spv"`).
4. `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`.
5. `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → PASS; report exact **Antes (`1,408,768 B`) vs Después** binary size!
6. **Zero regression, byte-identical `generated_ids` vs Phase 9:**
   - `0.5B Q8_0` default: `400 tok/s`, exact 16 IDs.
   - `7B Q4_K_M` `P2` dual `k=6`: `~156–160 tok/s`, exact 64 IDs.
   - `14B Q4_K_M` `P1` dual `k=6`: `~85–88 tok/s`, exact 64 IDs.
   - `0.5B @ 8192 --kv-dtype f16`: `~278 tok/s`.
   - `7B @ 8192 --kv-dtype f16 --kv-sinks 4 --kv-window 1024`: `56.22 MiB`, `~56 tok/s`.
7. `git status --porcelain -uall` shows only the allowlist (delete `hl/.helios` before reporting).
