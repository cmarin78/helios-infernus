# Pure Helios (`.hl`) Phase 4 — Single-Process Qwen2.5-0.5B/7B/14B native runner

Pure Helios inference runner for Qwen2.5 `Q8_0`, `Q4_K` and `Q6_K` models on
Helios `v4.15.0` (`b1c8a9fc`, RTX 4060 Ti).

| File | Role |
|---|---|
| `hl/gguf.hl` | GGUF v3 header, metadata and tensor-table parser over `std::bytes::from_mmap`; tensor sizes for F32, Q8_0, Q4_K and Q6_K; GPT-2 escape decode for ASCII English |
| `hl/push.hl` | Little-endian push-constant packer (`u32` via `std::bytes::write_u32_le`, `f32` via `std::bits::f32_to_bits` + `write_u32_le`) |
| `hl/runner.hl` | Q8_0/Q4_K/Q6_K repack (parallel `std::parallel::for_range` over disjoint block chunks) + VRAM upload, real SPIR-V shader load, single replayable `cmd_*` forward, in-place `buffer_write_bytes` token inputs, GPU argmax + 4-byte `buffer_download_bytes_into`, greedy decode of 16 tokens, timings; CLI model path argument (defaults to `0.5B Q8_0`); one process for all three models |
| `hl/argmax.comp` | Greedy argmax f32 compute shader (IEEE-754 ordered key, lowest index on ties) reading logits as u32 bits |
| `hl/argmax.spv` | Compiled SPIR-V for `argmax.comp`, validated with `spirv-val --target-env vulkan1.0` |
| `hl/README.md` | This report |

Effect signature: `fn main() with sys, fs` (strictly `sys, fs`; no `time`,
`io` or `net` effect).

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
spirv-val --target-env vulkan1.0 hl/argmax.spv
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner /path/to/Qwen2.5-14B-Instruct-Q4_K_M.gguf
stat -c %s target/hl-runner
rm -rf hl/.helios
git status --porcelain -uall && git diff --name-only HEAD
```

Environment verified:

- Compiler: `helios v4.15.0` (`~/.helios/bin/helios`, commit `b1c8a9fc`).
- GPU: `NVIDIA GeForce RTX 4060 Ti` (`HELIOS_GPU_BACKEND=vulkan`, device 0).
- Models (read-only):
  - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`F32=121, Q8_0=170`, `24` layers, `n_embd=896`, `n_ff=4864`).
  - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`F32=141, Q4_K=169, Q6_K=29`, `28` layers, `n_embd=3584`, `n_ff=18944`, `vocab=152064`).
  - `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf` (`F32=241, Q4_K=289, Q6_K=49`, `48` layers, `n_embd=5120`, `n_ff=13824`, `vocab=152064`).
- Shaders (read-only): `shaders/{q8_0_matvec,q8_0_qkv,q8_0_ffn,q4_k_matvec,q4_k_ffn,q4_k_qkv,q6_k_matvec,rmsnorm,softmax_attn_static}.spv` plus `hl/argmax.spv`.

## Quantitative formats (`Q4_K` / `Q6_K`)

- **Q4_K (type 12)** GGUF blocks (`144 B`: f16 `d`, f16 `dmin`, 12 packed scale
  bytes, 128 `qs` bytes) are de-interleaved into the shader's two-plane device
  layout (`144 B/block`): `qs` plane (`128 B/block`) followed by a meta plane
  (`16 B/block`: `[d/dmin 4][four 24-bit groups s0|s1<<6|m0<<12|m1<<18]`).
  `std::bytes::repack_strided` performs the `qs` and meta copies; the scale
  groups are transformed in place with three `read_u32_le` / `write_u32_le`
  per block (`q4_k_scale_min` semantics mirrored from `src/vulkan/kernels.rs`).
  Work is split into disjoint 1,024-block chunks across
  `std::parallel::for_range` workers.
- **Q6_K (type 14)** GGUF blocks (`210 B`: 128 `ql`, 64 `qh`, 16 scales, f16 `d`)
  are word-aligned to `212 B/block` by `repack_strided` over disjoint block
  chunks (the two pad bytes stay zero from the zeroed device buffer).
- **Q8_0 (type 8)** blocks (`34 B`) are repacked per chunk into `36 B` device
  blocks: the 2-byte f16 scale is copied into the block's first two bytes and
  converted in place to f32, keeping the thread-local buffer cache warm.
- Mixed layers mirror `src/vulkan/kernels.rs`: Qwen2.5 `Q4_K_M` uses `Q6_K` on
  `attn_v.weight` / `ffn_down.weight` per layer and on `output.weight`; Q/K/O,
  gate/up and `token_embd` are `Q4_K`. QKV uses the fused `q4_k_qkv.spv` with
  `V_Q6 = 0` (V Q4_K) or `V_Q6 = 1` (V Q6_K) and all 18 storage bindings
  passed directly (Q/K/V meta views bind the same weight buffers again, as in
  the Rust backend); FFN uses `q4_k_ffn.spv`; down, output and token-embedding
  dequantization dispatch by tensor type.

## Helios v4.15.0 limits and Phase 4 changes

The runtime deployed in `b1c8a9fc` raises three limits:

- `MAX_PERSISTENT_BUFFER_BYTES = 32 GiB` (was `1 GiB`): all layers plus
  `output.weight` stay in one process for `7B` (`4.4 GiB`) and `14B` (`8.4 GiB`).
- `MAX_SHADER_BINDINGS = 32` (was `16`): `q4_k_qkv.spv` binds all 18 storage
  buffers directly; no binding aliasing or SPIR-V patching.
- `MAX_BYTES = 2 GiB` (was `256 MiB`): `output.weight` (`451 MiB` at 7B,
  `615 MiB` at 14B, Q6_K) is repacked and uploaded in one buffer; the output
  projection runs one `q6_k_matvec` + one `hl/argmax.spv` with a 4-byte readback.

All three Phase 3 workarounds are gone: no `__worker`/FIFO sharding, no
`output.weight` row slicing, no binding aliasing. Every model runs in one
process with one replayable decoder command buffer (`replayable_forward_cmds: 1`),
recorded once and re-submitted with in-place `buffer_write_bytes` updates for
token, position and RoPE tables. Host repacking is parallelized across
disjoint block ranges with `std::parallel::for_range`, and the recorded forward
is submitted once at load to compile Vulkan pipelines before prefill timing.

## Verified output

### `qwen2.5-0.5b-instruct-q8_0.gguf` (default, no argument)

```text
shaders_loaded: 6
vram_upload_ok: 290
vram_weights_q8_0: 169
vram_weights_q4_k: 0
vram_weights_q6_k: 0
vram_weights_f32: 121
replayable_forward_cmds: 1
prompt_ids: 785, 6722, 315, 9625, 374
prompt_text:
The capital of France is
cmd_replay_ok: true
generated_tokens: 16
generated_ids: 12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879
generated_text:
 Paris. It is the largest city in Europe and the second largest in the world
load_ms: 840
prefill_ms: 20
decode_ms: 40
tok_per_s: 400
```

### `Qwen2.5-7B-Instruct-Q4_K_M.gguf`

```text
shaders_loaded: 8
vram_upload_ok: 338
vram_weights_q8_0: 0
vram_weights_q4_k: 168
vram_weights_q6_k: 29
vram_weights_f32: 141
replayable_forward_cmds: 1
prompt_ids: 785, 6722, 315, 9625, 374
prompt_text:
The capital of France is
cmd_replay_ok: true
generated_tokens: 16
generated_ids: 12095, 13, 1084, 374, 7407, 304, 279, 18172, 8622, 949, 315, 279, 3146, 11, 389, 279
generated_text:
 Paris. It is located in the northern central part of the country, on the
load_ms: 5500
prefill_ms: 120
decode_ms: 270
tok_per_s: 59.26
```

### `Qwen2.5-14B-Instruct-Q4_K_M.gguf`

```text
shaders_loaded: 8
vram_upload_ok: 578
vram_weights_q8_0: 0
vram_weights_q4_k: 288
vram_weights_q6_k: 49
vram_weights_f32: 241
replayable_forward_cmds: 1
prompt_ids: 785, 6722, 315, 9625, 374
prompt_text:
The capital of France is
cmd_replay_ok: true
generated_tokens: 16
generated_ids: 12095, 13, 576, 6722, 315, 17689, 374, 24081, 13, 576, 6722, 315, 15344, 374, 21718, 13
generated_text:
 Paris. The capital of Spain is Madrid. The capital of Italy is Rome.
load_ms: 11680
prefill_ms: 210
decode_ms: 500
tok_per_s: 32
```

Greedy output matches the `helios-infer` Rust reference and Phase 3
byte-for-byte on all three models:

- 0.5B: `Paris. It is the largest city in Europe and the second largest in the world`
- 7B: `Paris. It is located in the northern central part of the country, on the`
- 14B: `Paris. The capital of Spain is Madrid. The capital of Italy is Rome.`

## Measured results (apples-to-apples, RTX 4060 Ti)

Same prompt (`5` tokens), greedy (`temp=0`), `16` generated tokens, Vulkan.
`.hl` timings use in-run `std::sysmon::uptime` (10 ms `/proc/uptime`
granularity). Rust timings are fresh `helios-infer generate --device vulkan`
stats; Rust `load_ms` is `wall − prefill − decode` from `/usr/bin/time`
(includes process startup). `llama.cpp` CUDA is the `30.03 tok/s` solo 14B
reference recorded in Phase 0/6.

| Engine | Model | `load_ms` | `prefill_ms` | `decode_ms` | `tok/s` | Binary bytes |
|---|---|---:|---:|---:|---:|---:|
| Phase 3 `.hl` (sharded) | `0.5B Q8_0` | 1,820 | 20 | 40 | 400.0 | 1,163,432 |
| Phase 4 `.hl` (single-proc) | `0.5B Q8_0` | 840 | 20 | 40 | **400.0** | **999,760** |
| `helios-infer` Rust | `0.5B Q8_0` | ~432* | 6.38 | 41.10 | 389.27 | 1,627,672 |
| Phase 3 `.hl` (sharded) | `7B Q4_K_M` | 3,350 | 100 | 300 | 53.33 | 1,163,432 |
| Phase 4 `.hl` (single-proc) | `7B Q4_K_M` | 5,500 | 120 | 270 | **59.26** | **999,760** |
| `helios-infer` Rust | `7B Q4_K_M` | ~1,383* | 23.13 | 263.78 | 60.66 | 1,627,672 |
| Phase 3 `.hl` (sharded) | `14B Q4_K_M` | 4,520 | 190 | 610 | 26.23 | 1,163,432 |
| Phase 4 `.hl` (single-proc) | `14B Q4_K_M` | 11,680 | 210 | 500 | **32.00** | **999,760** |
| `helios-infer` Rust | `14B Q4_K_M` | ~2,558* | 43.09 | 509.03 | 31.43 | 1,627,672 |
| `llama.cpp` CUDA | `14B Q4_K_M` | — | 41.84 | — | 30.03 | 1,058.18 MiB closure |

\* Rust wall-derived `load_ms` (`wall_s=0.48 / 1.67 / 3.11` minus printed
`prefill_ms + decode_ms`).

- **Parity / single process:** all three models print `replayable_forward_cmds: 1`
  with no sharded-worker lines, and produce byte-identical greedy tokens/text
  vs Phase 3 and Rust.
- **14B decode:** `32.00 tok/s` single-process pure `.hl`, above
  `llama.cpp` CUDA (`30.03 tok/s`) and `helios-infer` Rust (`31.43 tok/s`),
  up from Phase 3's sharded `26.23 tok/s` (the FIFO/hidden-state IPC hops and
  per-slice output argmax combine are gone).
- **Binary:** `999,760 B` (`< 1.2 MB`, `-163,672 B` vs Phase 3's `1,163,432 B`).
- **Load:** single-process `14B` load is `11,680 ms` vs Phase 3's `4,520 ms`
  because Phase 3 loaded 9 worker processes in parallel; host repacking is
  still parallelized across 32 threads (`std::parallel::for_range`), which
  cuts the serial single-process repack from ~64 s to ~12 s. `0.5B` load
  improved (1,820 → 840 ms) from the same parallel repack.
- GPU decode uses the same `q4_k_qkv` (18 direct bindings), `q4_k_matvec` /
  `q6_k_matvec` / `q4_k_ffn` SPIR-V kernels as the Rust backend; the host only
  performs token-embedding dequantization (f32-rounded per step to match
  `dequantize_row`) and the K/V/activation uploads.

## Scope notes

- Changes are strictly inside `hl/` (`hl/runner.hl`, `hl/README.md`); `hl/gguf.hl`
  needed no changes. `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`,
  `sourcelang`, and `light-reasoning` are untouched. No commit or push.
- No shader file is modified and no SPIR-V is patched in memory.
- All `Result` variants propagate explicit `Error` strings; no panic paths.
- `helios check`/`build` writes `hl/.helios/cache/`; it is removed before the
  final `git status`.
