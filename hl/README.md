# Pure Helios (`.hl`) Phase 2 — Qwen2.5-0.5B Q8_0 native runner

Zero-Rust-engine inference proof for
`qwen2.5-0.5b-instruct-q8_0.gguf` on Helios `v4.15.0` (`b338eee2`,
`BYTES-004` + `GPU-009`).

| File | Role |
|---|---|
| `hl/gguf.hl` | GGUF v3 header, metadata and tensor-table parser over `std::bytes::from_mmap`; keys, tensor names and token strings materialized with `std::bytes::to_text`; GPT-2 escape decode for ASCII English |
| `hl/push.hl` | Little-endian push-constant packer (`u32` via `std::bytes::write_u32_le`, `f32` via `std::bits::f32_to_bits` + `write_u32_le`) |
| `hl/runner.hl` | Q8_0 repack (`repack_strided` + bitwise f16→f32 scales) + VRAM upload, real SPIR-V shader load, one replayable `cmd_*` forward command, in-place `buffer_write_bytes` token inputs, GPU argmax + 4-byte `buffer_download_bytes_into`, greedy decode of 16 tokens, timings |
| `hl/argmax.comp` | Greedy argmax f32 compute shader (IEEE-754 ordered key, lowest index on ties) reading logits as u32 bits |
| `hl/argmax.spv` | Compiled SPIR-V for `argmax.comp`, validated with `spirv-val --target-env vulkan1.0` |
| `hl/README.md` | This report |

Effect signature: `fn main() with sys, fs` (strictly `sys, fs`; no `time` effect).

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
spirv-val --target-env vulkan1.0 hl/argmax.spv
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner
stat -c %s target/hl-runner
git status --porcelain -uall && git diff --name-only HEAD
```

Environment verified:

- Compiler: `helios v4.15.0` (`~/.helios/bin/helios`, commit `b338eee2`).
- GPU: `NVIDIA GeForce RTX 4060 Ti` (`HELIOS_GPU_BACKEND=vulkan`, device 0).
- Model (read-only): `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`675,710,816` B, `291` tensors, `26` metadata entries).
- Shaders (read-only): `shaders/{q8_0_matvec,q8_0_qkv,q8_0_ffn,rmsnorm,softmax_attn_static}.spv` plus `hl/argmax.spv`.

## Verified output

```text
gguf_magic: 1179993927
gguf_version: 3
gguf_tensors: 291
gguf_metadata_entries: 26
model_layers: 24
model_n_embd: 896
model_n_ff: 4864
model_n_head: 14
model_n_head_kv: 2
model_head_dim: 64
model_kv_dim: 128
model_vocab: 151936
gpu_adapter: helios-vulkan
gpu_device: NVIDIA GeForce RTX 4060 Ti
shaders_loaded: 6
vram_upload_ok: 290
vram_weights_q8_0: 169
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
load_ms: 1880
prefill_ms: 10
decode_ms: 40
tok_per_s: 400
```

The 16 generated token IDs and text are byte-identical to the reference
`helios-infer` greedy output:

```sh
/home/cmarin78/Documents/Projects/pi/helios-infer/target/release/helios-infer \
  generate <model.gguf> --prompt "The capital of France is" \
  --max-tokens 16 --temp 0 --device vulkan --gpu-layers auto --gpu-device 0
# The capital of France is Paris. It is the largest city in Europe and the second largest in the world
# stats: prompt_tokens=5 generated_tokens=16 prefill_ms=6.802 decode_ms=43.615 tok_per_s=366.849
```

## Measured results (apples-to-apples, RTX 4060 Ti)

Same prompt (`5` tokens), greedy (`temp=0`), `16` generated tokens.
Shipped `.hl` timings use in-run `std::sysmon::uptime` (10 ms `/proc/uptime`
granularity); an accurate `time`-effect copy outside the repo (never shipped)
measured `load_ms` / `prefill_ms` / `decode_ms` / `tok/s` as noted.

| Engine | Backend | `load_ms` | `prefill_ms` | `decode_ms` | `tok/s` | Binary bytes |
|---|---|---:|---:|---:|---:|---:|
| `helios-infer` Rust (Phase 1 reference) | Vulkan, 24/24 GPU layers | 496.416 | 6.802 | 43.615 | **366.849** | 1,627,672 |
| Pure Helios `.hl` Phase 1 | Vulkan, NVIDIA SPLIT=0 | 6,690–7,550 | 240–360 | 250–260 | **61.5–64.0** | 923,136 |
| Pure Helios `.hl` Phase 2 (shipped sysmon, 3 runs) | Vulkan, NVIDIA SPLIT=0 | 1,830–1,880 | 10–20 | 40 | **400** (printed) | **838,952** |
| Pure Helios `.hl` Phase 2 (`time`-effect copy, 3 runs) | Vulkan, NVIDIA SPLIT=0 | 1,712–1,967 | 15.8–15.9 | 39.6–39.8 | **401.85–404.11** | 838,952 |

- Decode target (`250–350+ tok/s`) met: `~402 tok/s` accurate measurement,
  `400 tok/s` with the shipped 10 ms sysmon clock (`401.85–404.11 tok/s` over
  the accurate runs).
- Load improved `~4x` (`6,690–7,550 → 1,712–1,967 ms`) but missed the
  `~500–700 ms` stretch goal; see "Why `load_ms` is not 500–700 ms".
- Prefill dropped `~240 → ~16 ms`; external total wall `~2.3 s` (load dominates).
- Binary is `838,952 B` (down from `923,136 B`; the identity matrix and 20
  per-position command/params/cos/sin buffers are gone).

### Phase 2 changes (what removed the Phase 1 workarounds)

1. **`load_ms`**
   - `std::bytes::repack_strided` copies the 32 quant bytes of every 34-byte
     GGUF Q8_0 block into the 36-byte device block in one native loop.
   - A second `repack_strided` gathers the 2-byte f16 scales contiguously, and
     the conversion loop converts **two scales per `read_u32_le`** with an
     inlined IEEE-754 binary16 → binary32 bit conversion (bit-exact with
     `read_f16` + `write_f32`, including subnormals, ±inf and canonical quiet
     NaN), then writes the f32 scale with `write_u32_le`.
   - `hl/push.hl` now uses `std::bytes::write_u32_le`.
   - `hl/gguf.hl` materializes metadata keys, tensor names and token strings
     with `std::bytes::to_text` (no more `std::filesystem::read_bytes_range`
     file round-trips; parser and token decode are pure).
2. **Decode**
   - 20 per-position `params` buffers, 20 RoPE cos/sin buffer pairs and the
     Q8_0 identity-matrix matvec update are replaced by **one persistent
     `params` buffer + persistent `x`/`cos`/`sin` buffers** refreshed in place
     with `std::gpu::buffer_write_bytes`, and **one single replayable forward
     command buffer** (`replayable_forward_cmds: 1`; the replay check re-seeds
     `x_buf` because the forward pass overwrites it with its final hidden
     state, then submits the same command again).
   - The `607 KB` logits download + CPU `read_u32_le` argmax are replaced by
     `hl/argmax.spv` appended to the forward command and a **4-byte**
     `std::gpu::buffer_download_bytes_into` into a reusable host buffer. The
     shader uses the same IEEE-754 ordered key as the CPU argmax
     (`bits + 2^31` for positive, `2^32 - 1 - bits` for negative) and keeps the
     lowest index on ties, so the result matches the Phase 1 CPU argmax exactly
     on every logits vector.

### Why `load_ms` is not 500–700 ms

`repack_strided` is a pure byte copy: it cannot convert the GGUF f16 Q8_0
scale into the f32 scale word that the fixed shaders read. The remaining
`15,436,288` blocks (excluding `token_embd`) each need one scale conversion and
one `write_u32_le`, plus the native quant copy. Micro-measurements on
`output.weight` (`4,254,208` blocks):

| Step | `output.weight` | Extrapolated 169 Q8 tensors |
|---|---:|---:|
| `repack_strided` quant copy (32 B, 34→36) | 140 ms | ~510 ms |
| `repack_strided` scale gather (2 B, 34→2) | 10 ms | ~40 ms |
| Inline f16→f32 pair conversion + `write_u32_le` | 170 ms | ~620 ms |
| GPU `buffer_upload_bytes` + temp alloc/free | ~250 ms | ~600 ms |
| Shader pipeline load (6 SPIR-V modules) + parse | ~310 ms | ~310 ms |

The `write_u32_le` per scale and the quant repack are the hard floor with the
current `std::bytes` primitives (`BYTES-004` exposes no bulk f16→f32 or strided
write). Reaching `~500–700 ms` would require either a device-layout shader that
reads f16 scales (outside the closed `hl/` allowlist: `shaders/*` is read-only)
or a native bulk scale-conversion/repack-with-convert rule.

### Remaining gaps / frictions

- `std::bytes::write_u32_le` is per value; there is no bulk `write`/`copy` with
  a 2→4-byte conversion, so scale conversion is one runtime call per block.
- The shaders require f32 block scales (36-byte blocks) while GGUF stores f16
  scales (34-byte blocks); `repack_strided` handles only the stride change.
- `std::gpu::buffer_write_bytes` is coherent for the persistent host-visible
  buffers used here; the only ordering hazard found was temporal, not memory:
  replaying the forward command requires re-seeding `x_buf` because the forward
  pass writes its final hidden state into `x_buf` (handled in `run_token`).
- Native `helios check`/`build` writes a project module cache under
  `hl/.helios/cache/modules/`; removed before the final `git status`.

## Scope notes

- No changes to `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`,
  `sourcelang`, or `light-reasoning`.
- `hl/argmax.spv` is compiled from `hl/argmax.comp` with
  `glslangValidator -V --target-env vulkan1.0` and passes
  `spirv-val --target-env vulkan1.0`.
- Prompt token IDs are the verified Phase 1 exact IDs (full `.hl` BPE encode
  remains out of scope). All `Result` variants are propagated; failures return
  explicit `Error` strings with no panic.
