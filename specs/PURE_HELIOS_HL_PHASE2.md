# Pure Helios (`.hl`) Phase 2 Spec — `BYTES-004` + `GPU-009` (`300+ tok/s` Target)

**Division:** `[CORE-RND]` (`perf-engineer` + `factory-worker` + `verifier`)
**Branch:** `feat/pure-helios-hl-v2`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl-v2`
**Compiler / Runtime:** `~/.helios/bin/helios` (`v4.15.0`, commit `b338eee2`, `2,050` rules / `9,251` tests)
**Target Model:** `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`645 MiB`, `291` tensors)

## 1. Verified Phase 1 Baseline (`d3ba28b`, RTX 4060 Ti, 16 tokens, greedy)

| Engine | `load_ms` | `prefill_ms` | `decode_ms` | `tok/s` | Binary |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `helios-infer` Rust | `496.4 ms` | `6.8 ms` | `43.6 ms` | **`366.85`** | `1,627,672 B` |
| Pure Helios `.hl` Phase 1 | `6,690–7,490 ms` | `310–380 ms` | `260–300 ms` | **`53.33–64.0`** | **`923,136 B`** |

## 2. Objective

Replace every Phase 1 workaround with the new native primitives shipped in Helios `b338eee2` (`BYTES-004` + `GPU-009`):
1. **Load time (`6,690 ms → ~500–700 ms`):**
   - Replace the byte-by-byte Q8_0 repack loop with **`std::bytes::repack_strided(dst, 0, src, offset, count, 34, 36, 34)`**.
   - Replace `hl/push.hl` 4-byte manual packing with **`std::bytes::write_u32_le`**.
   - Replace file round-trips for GGUF tensor names/keys/vocab UTF-8 slices with **`std::bytes::to_text(handle, offset, len)`**.
2. **Decode speed (`61.5 tok/s → ~250–350+ tok/s`):**
   - Replace the 20 pre-allocated `params` buffers + fake Q8_0 identity `matvec` copy of `x` with **single persistent `params` GPU buffer + `std::gpu::buffer_write_bytes` in-place** (one single replayable command buffer per forward!).
   - Replace the `607 KB` logits `buffer_download_bytes` + CPU argmax with a **tiny GPU `argmax` SPIR-V shader** (`hl/argmax.comp`/`.spv`, validated with `spirv-val --target-env vulkan1.0`) writing the winning token index (`u32`) and downloading **only 4 bytes** via **`std::gpu::buffer_download_bytes_into`**.
3. **Preserve 100% byte-identical output** on `"The capital of France is"` (16 tokens, greedy) matching `helios-infer` Rust:
   ` Paris. It is the largest city in Europe and the second largest in the world`

## 3. Hard Constraints

- **Strictly inside `hl/`** (`hl/gguf.hl`, `hl/push.hl`, `hl/runner.hl`, `hl/README.md`, and optional `hl/argmax.comp` + `hl/argmax.spv`).
- Zero changes to `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang`, or `light-reasoning`.
- Effect signature strictly `with sys, fs`.
- Clean up `hl/.helios` cache before reporting `git status`.
- Never commit or push.

## 4. Exit Gate

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` PASS (`0 diagnostics`).
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` PASS.
- `spirv-val --target-env vulkan1.0 hl/argmax.spv` PASS (if added).
- Live RTX 4060 Ti run showing byte-identical 16-token output and **measured Antes vs. Después vs. Rust (`366.85 tok/s`, `496 ms` load)** table!
