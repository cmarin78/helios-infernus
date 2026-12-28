# Pure Helios (`.hl`) Phase 3 — Qwen2.5-0.5B Q8_0 + 7B/14B Q4_K_M native runner

Pure Helios inference runner for Qwen2.5 `Q8_0`, `Q4_K` and `Q6_K` models on
Helios `v4.15.0` (`b338eee2`, `BYTES-004` + `GPU-009`, RTX 4060 Ti).

| File | Role |
|---|---|
| `hl/gguf.hl` | GGUF v3 header, metadata and tensor-table parser over `std::bytes::from_mmap`; tensor sizes for F32, Q8_0, Q4_K and Q6_K; GPT-2 escape decode for ASCII English |
| `hl/push.hl` | Little-endian push-constant packer (`u32` via `std::bytes::write_u32_le`, `f32` via `std::bits::f32_to_bits` + `write_u32_le`) |
| `hl/runner.hl` | Q8_0/Q4_K/Q6_K repack + VRAM upload, real SPIR-V shader load, single replayable `cmd_*` forward, in-place `buffer_write_bytes` token inputs, GPU argmax + 4-byte `buffer_download_bytes_into`, greedy decode of 16 tokens, timings; CLI model path argument (defaults to `0.5B Q8_0`); automatic sharded execution for models whose weights exceed the runtime's persistent-buffer cap |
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
git status --porcelain -uall && git diff --name-only HEAD
```

Environment verified:

- Compiler: `helios v4.15.0` (`~/.helios/bin/helios`, commit `b338eee2`).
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
- **Q6_K (type 14)** GGUF blocks (`210 B`: 128 `ql`, 64 `qh`, 16 scales, f16 `d`)
  are word-aligned to `212 B/block` by one `repack_strided` (two zero pad bytes
  already present in the zero-initialized device buffer).
- Mixed layers mirror `src/vulkan/kernels.rs`: Qwen2.5 `Q4_K_M` uses `Q6_K` on
  `attn_v.weight` / `ffn_down.weight` per layer and on `output.weight`; Q/K/O,
  gate/up and `token_embd` are `Q4_K`. QKV uses the fused `q4_k_qkv.spv` with
  `V_Q6 = 0` (V Q4_K) or `V_Q6 = 1` (V Q6_K); FFN uses `q4_k_ffn.spv`; down,
  output and token-embedding dequantization dispatch by tensor type.

## Helios v4.15.0 runtime constraints and workarounds

The runtime has three hard limits that a single-process `Q4_K_M` runner hits
(`runtime/helios-rt/src/gpu_vulkan.rs` in the platform source):

1. **1 GiB persistent-buffer table** (`MAX_PERSISTENT_BUFFER_BYTES = 1 << 30`,
   `gpu_vulkan.rs:2200`): the sum of all live persistent buffer handles per
   process is capped. 7B (`4.4 GiB`) and 14B (`8.4 GiB`) weights cannot fit in
   one process. The runner keeps the single-process fast path when the model's
   estimated upload bytes fit (`< 1e9 B`), so `0.5B Q8_0` is unchanged. For
   larger models it launches sharded worker processes (`__worker` CLI role):
   layer ranges are packed into shards under `1.05 GB` (7B: `5` shards/workers,
   14B: `9` shards/workers), with the last shard carrying `output.weight` and
   the output projection. Each worker owns one persistent `params` buffer, one
   replayable command buffer, and the same `buffer_write_bytes` / GPU-argmax
   path; the coordinator chains workers with blocking FIFOs and per-position
   hidden-state files (`with sys, fs` only) and decodes the same greedy tokens.
2. **16 storage-buffer bindings per dispatch** (`MAX_SHADER_BINDINGS = 16`,
   `gpu_vulkan.rs:194`; `cmd_dispatch` rejects >16 handles). `q4_k_qkv.spv`
   declares 18 bindings (15 live + Q/K/V `uvec4` meta views 15/16/17). Rust
   binds the same weight buffer twice (weights binding + meta binding), so the
   runner aliases the three meta binding decorations (15/16/17 → 0/1/2) in an
   in-memory copy of `q4_k_qkv.spv` at load time (3 `OpDecorate Binding`
   literals patched; shader files are never modified). The descriptor alias is
   semantically identical and keeps the fused QKV kernel and its dynamic
   `params[0]` page replayable.
3. **256 MiB `std::bytes::new` allocation cap** (`268,435,456 B`): the 7B
   `output.weight` (`451 MiB` Q6_K) and 14B `output.weight` (`615 MiB` Q6_K)
   cannot be repacked through one `std::bytes` buffer. The output projection is
   split by vocabulary rows into slices under `240 MB`; each slice is uploaded
   as its own persistent buffer, and the output shard runs one matvec + one GPU
   argmax per slice, downloads each 4-byte winner index and its 4-byte logit,
   and picks the global maximum (lowest index on ties) on the host.

The `0.5B Q8_0` single-process path still uses one replayable forward command
(`replayable_forward_cmds: 1`), `hl/argmax.spv` with a 4-byte readback, 6
shaders, and produces the same 16 token IDs as Phase 2.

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
load_ms: 1820
prefill_ms: 20
decode_ms: 40
tok_per_s: 400
```

### `Qwen2.5-7B-Instruct-Q4_K_M.gguf`

```text
sharded_workers: 5
sharded_layer_chunks: 5
replayable_forward_cmds_per_shard: 1
prompt_ids: 785, 6722, 315, 9625, 374
prompt_text:
The capital of France is
cmd_replay_ok: true
generated_tokens: 16
generated_ids: 12095, 13, 1084, 374, 7407, 304, 279, 18172, 8622, 949, 315, 279, 3146, 11, 389, 279
generated_text:
 Paris. It is located in the northern central part of the country, on the
load_ms: 3350
prefill_ms: 100
decode_ms: 300
tok_per_s: 53.33
```

### `Qwen2.5-14B-Instruct-Q4_K_M.gguf`

```text
sharded_workers: 9
sharded_layer_chunks: 9
replayable_forward_cmds_per_shard: 1
prompt_ids: 785, 6722, 315, 9625, 374
prompt_text:
The capital of France is
cmd_replay_ok: true
generated_tokens: 16
generated_ids: 12095, 13, 576, 6722, 315, 17689, 374, 24081, 13, 576, 6722, 315, 15344, 374, 21718, 13
generated_text:
 Paris. The capital of Spain is Madrid. The capital of Italy is Rome.
load_ms: 4520
prefill_ms: 190
decode_ms: 610
tok_per_s: 26.23
```

Greedy output matches the `helios-infer` Rust reference byte-for-byte on all
three models:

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
| Pure Helios `.hl` | `0.5B Q8_0` | 1,820 | 20 | 40 | **400.0** (printed) | **1,163,432** |
| `helios-infer` Rust | `0.5B Q8_0` | ~432* | 6.38 | 41.10 | 389.27 | 1,627,672 |
| Pure Helios `.hl` | `7B Q4_K_M` | 3,350 | 100 | 300 | **53.33** | **1,163,432** |
| `helios-infer` Rust | `7B Q4_K_M` | ~1,383* | 23.13 | 263.78 | 60.66 | 1,627,672 |
| Pure Helios `.hl` | `14B Q4_K_M` | 4,520 | 190 | 610 | **26.23** | **1,163,432** |
| `helios-infer` Rust | `14B Q4_K_M` | ~2,558* | 43.09 | 509.03 | 31.43 | 1,627,672 |
| `llama.cpp` CUDA | `14B Q4_K_M` | — | 41.84 | — | 30.03 | 1,058.18 MiB closure |

\* Rust wall-derived `load_ms` (`wall_s=0.48 / 1.67 / 3.11` minus printed
`prefill_ms + decode_ms`).

- **0.5B regression guard:** same 16 token IDs/text as Phase 2, `400 tok/s`
  printed (Phase 2: `400–404 tok/s`), `1,163,432 B` binary (`+324,480 B` over
  Phase 2's `838,952 B`, still `< 1.2 MB`).
- **7B/14B:** byte-identical greedy output vs Rust; `.hl` is `53.33` vs `60.66
  tok/s` (7B) and `26.23` vs `31.43 tok/s` (14B, ~84% of Rust and ~87% of
  `llama.cpp` CUDA solo). The gap is the shard-boundary hidden-state file/IPC
  hops and per-slice output argmax combine forced by the 1 GiB persistent
  buffer cap.
- GPU decode uses the same `q4_k_matvec` / `q6_k_matvec` / `q4_k_ffn` /
  patched `q4_k_qkv` SPIR-V kernels as the Rust backend; the host only performs
  token-embedding dequantization (f32-rounded per step to match
  `dequantize_row`) and the tiny multi-slice output tie-break.

## Scope notes

- Changes are strictly inside `hl/` (`hl/gguf.hl`, `hl/runner.hl`,
  `hl/README.md`); `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`,
  `sourcelang`, and `light-reasoning` are untouched. No commit or push.
- `hl/argmax.spv` and all repository shaders are recomputed only in memory for
  the 16-binding alias; no shader file is modified.
- All `Result` variants propagate explicit `Error` strings; no panic paths.
- `helios check`/`build` writes `hl/.helios/cache/`; it is removed before the
  final `git status`.
