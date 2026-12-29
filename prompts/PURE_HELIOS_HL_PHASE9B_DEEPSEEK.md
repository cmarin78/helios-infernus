# Prompt for `omp` (DeepSeek) — Pure Helios (`.hl`) Phase 9B: Eliminate Embedded Base64 Shaders

## Worktree & Branch
- **Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-cleanup`
- **Branch:** `chore/hl-extract-embedded-shaders` (base `main`)
- **Do NOT commit or push.** Delete `hl/.helios` before reporting `git status`.

## Allowed Files (CLOSED ALLOWLIST)
- `hl/runner.hl`
- `hl/README.md`
- `shaders/batch_*.spv` (new files only where an existing `shaders/*.spv` cannot be reused via `cmd_dispatch_offsets`)

Do NOT modify any existing `shaders/*.{comp,spv}`, `hl/gguf.hl`, `hl/push.hl`, root `README.md`, `sourcelang`, or `light-reasoning`.

## Context & Prior Work (Do NOT re-explore blindly)
Read ONLY:
1. `specs/PURE_HELIOS_HL_PHASE9B_SHADER_CLEANUP_SPEC.md`
2. In `hl/runner.hl`: the 6 `embedded_*_b64()` functions (lines ~1783–1806), their base64 decoder helper, and their callers (`load_batch_shaders` / `load_shader_b64`).

## Tasks
1. Remove all 6 `embedded_*_b64()` functions from `hl/runner.hl`:
   - Reuse existing `shaders/*.spv` via `std::gpu::cmd_dispatch_offsets` wherever it works cleanly with zero overhead/regression.
   - For any batch kernel that is genuinely distinct (e.g., `batch_rmsnorm`, `batch_rope_kv`, `batch_attn`, `batch_embed_q8`, `batch_embed`, `batch_argmax`), decode the exact validated bytes into `shaders/batch_<name>.spv` and load via `load_shader(spv_dir, "batch_<name>.spv", ...)`.
   - Delete the unused base64 decoder helper from `hl/runner.hl` if zero callers remain.
2. Validate every new `shaders/batch_*.spv` with `spirv-val --target-env vulkan1.0`.
3. Verify zero `embedded_.*_b64` remains in `hl/runner.hl`, relative shader paths only (`"shaders/"`, `"hl/argmax.spv"`), `helios check hl/runner.hl`, and `helios build hl/runner.hl -o target/hl-runner`.
4. Confirm binary size drop vs Phase 9 (`1,408,768 B`).
5. Run regression parity checks (byte-identical `generated_ids` vs Phase 9):
   - `0.5B` default (`400 tok/s`)
   - `7B P2 dual k=6` (`~156–160 tok/s`)
   - `14B P1 dual k=6` (`~85–88 tok/s`)
   - `0.5B @ 8192 --kv-dtype f16` (`~278 tok/s`)
   - `7B @ 8192 --kv-dtype f16 --kv-sinks 4 --kv-window 1024` (`56.22 MiB`, `~56 tok/s`)
6. Update `hl/README.md` briefly with the cleanup result and new binary size.

## Required Closing Report
- `git status --porcelain -uall` and `git diff --name-only HEAD`
- Which shaders reused `cmd_dispatch_offsets` vs extracted to `shaders/batch_*.spv`
- `spirv-val` result on every new `.spv`
- `helios check`, `helios build`, and binary size **Antes (`1,408,768 B`) vs Después**
- Regression parity table (5 rows above)
