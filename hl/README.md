# Pure Helios (`.hl`) Phase 1 — Qwen2.5-0.5B Q8_0 native runner

Zero-Rust-engine inference proof for
`qwen2.5-0.5b-instruct-q8_0.gguf` on Helios `v4.15.0` (`7942ccbc`).

| File | Role |
|---|---|
| `hl/gguf.hl` | GGUF v3 header, metadata and tensor-table parser over `std::bytes::from_mmap`; tokenizer table offsets; GPT-2 escape decode for ASCII English |
| `hl/push.hl` | Little-endian push-constant packer (`u32` via four `std::bytes::set` writes, `f32` via `std::bits::f32_to_bits` + `write_f32`) |
| `hl/runner.hl` | Q8_0 repack + VRAM upload, real SPIR-V shader load, replayable `cmd_*` forward pass, greedy decode of 16 tokens, GGUF vocab decode, timings |
| `hl/README.md` | This report |

Effect signature: `fn main() with sys, fs` (strictly `sys, fs`; no `time` effect).

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner
stat -c %s target/hl-runner
~/.helios/bin/helios --version
git status --porcelain -uall && git diff --name-only HEAD
```

Environment verified:

- Compiler: `helios v4.15.0` (`~/.helios/bin/helios`).
- GPU: `NVIDIA GeForce RTX 4060 Ti` (`HELIOS_GPU_BACKEND=vulkan`, device 0).
- Model (read-only): `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`675,710,816` B, `291` tensors, `26` metadata entries).
- Shaders (read-only): `shaders/{q8_0_matvec,q8_0_qkv,q8_0_ffn,rmsnorm,softmax_attn_static}.spv`.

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
shaders_loaded: 5
vram_upload_ok: 290
vram_weights_q8_0: 169
vram_weights_f32: 121
replayable_forward_cmds: 20
prompt_ids: 785, 6722, 315, 9625, 374
prompt_text:
The capital of France is
cmd_replay_ok: true
generated_tokens: 16
generated_ids: 12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879
generated_text:
 Paris. It is the largest city in Europe and the second largest in the world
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

Prompt token IDs come from `helios-infer tokenize` (Phase 1 reuses exact IDs;
full BPE encode is Phase 2). Generated IDs are decoded through the GGUF
`tokenizer.ggml.tokens` array.

## Measured results (apples-to-apples, RTX 4060 Ti)

Same prompt (`5` tokens), greedy (`temp=0`), `16` generated tokens.
`.hl` numbers are from in-run `std::sysmon::uptime` (10 ms `/proc/uptime`
granularity) plus external wall time; measurements ran under host load
average ~14, so timing varies by run (ranges shown).

| Engine | Backend | `load_ms` | `prefill_ms` | `decode_ms` | `tok/s` | Binary bytes |
|---|---|---:|---:|---:|---:|---:|
| `helios-infer` Rust (measured locally) | Vulkan, 24/24 GPU layers | 496.416 | 6.802 | 43.615 | **366.849** | 1,627,672 |
| Pure Helios `.hl` native (`target/hl-runner`) | Vulkan, NVIDIA SPLIT=0 | 7,450–7,550 (one host-contended run: 10,180) | 230–360 | 250–260 (contended: 420) | **61.5–64.0** (contended: 38.1) | 923,136 |

- Total external wall of a `.hl` run: ~8.0–8.2 s (load dominates).
- `.hl` binary is already stripped (`strip` leaves size unchanged): 923,136 B
  (~0.88 MiB).
- Rust `helios-infer bench` with the same 16-token prompt measured
  `load_ms=496.416`, `tok_per_s=271.268` on a single run; its 366.85 tok/s
  figure is the 64-token flagship configuration reported in the repository
  README (`366.80` RTX 4060 Ti).

### `load_ms` composition

`load_ms` covers GGUF mmap + metadata/tensor parse, Q8_0 repack for 169
matrices, F32 raw upload of 121 vectors, persistent activation/KV/scratch
allocation, 5 SPIR-V pipeline loads, 20 position-specific params + cos/sin
buffer uploads, pre-recording 20 replayable forward command buffers
(`122` dispatches each), and identity-matrix setup.

Persistent VRAM: `169` Q8_0 weights + `121` F32 vectors (~556 MB repacked)
plus activations, KV cache, scratch, 20 params/cos/sin sets and identity
matrices (~1 MB). `token_embd.weight` is not uploaded: its row is dequantized
on CPU per token, matching `helios-infer`'s embedding lookup.

### Decode implementation and per-token cost

`record_forward` records one command buffer per logical position `0..19`.
Each position has its own 8-byte `params` buffer (`[0]=page=pos`, `[1]=pos`)
and its own pre-uploaded RoPE `cos`/`sin` buffers. `cmd_submit_wait` executes
the recorded command and the first prompt position (`pos=0`) is submitted a
second time (`cmd_replay_ok: true`) to demonstrate replayability.

Because Helios `v4.15.0` has no GPU buffer update/copy rule, the per-token
`x` input is copied into the persistent `x_buf` by a 1-dispatch update command
using an exact Q8_0 identity matrix (`q8_0_matvec` with scale `1.0` and one
`+1` quant per row; verified bit-exact on normal f32 values). The update
command is submitted, then the pre-recorded forward command is submitted.

Profiling a decode token (temporary `time`-effect copy outside the repo, not
part of the shipped runner):

| Step | Time |
|---|---:|
| upload/dequant token embedding `x` | 0.23 ms |
| record 1-dispatch update command | 0.34 ms |
| submit update command | 0.06 ms |
| submit pre-recorded forward command (122 dispatches) | 2.73 ms |
| `buffer_download_bytes` of 151,936 logits (607,744 B) | 6–13 ms |
| `argmax_logits` over 151,936 logits (`read_u32_le`) | 2.40 ms |
| free update cmd + `x` buffer | 0.48 ms |

Warm forward GPU execution (~2.7 ms/token) matches the Rust engine; the gap
to `366.8 tok/s` is dominated by logits readback (`buffer_download_bytes`),
CPU argmax, and the per-token input upload/update path.

## Concrete Helios `v4.15.0` gaps / frictions found

1. **No `std::bytes::write_u32_le` (or byte-range copy/memcpy) rule.**
   Only `read_u32_le`, `read_f16`, `read_f32`, `write_f32`, `get`, `set`
   exist. Push constants are packed with four `set` calls (`hl/push.hl`).
   Q8_0 repack (`15,436,288` blocks excluding `token_embd`) converts each
   34-byte GGUF block (f16 scale + 32 i8) into the
   shaders' 36-byte device block (f32 scale + 32 i8) using 34 `get`/`set`
   calls per block; this is ~5–7 s of `load_ms`. A word-write variant via
   `read_u32_le` + `write_f32` (with NaN fallback) measured *slower* on this
   toolchain (0.90 s vs 0.79 s per 2M blocks), so byte-wise copying is kept.
   `std::bytes::new` is also capped at `256 MiB` and `0..=268435456` per
   buffer; per-tensor repacking is required (largest tensor
   `output.weight`: `153,151,488` B).
2. **No GPU buffer update/copy rule and no dynamic offset in `cmd_dispatch`.**
   `buffer_upload_bytes` always allocates a new handle, and command-buffer
   descriptor sets are cached by `(shader, buffer-list)`; a re-recorded
   122-dispatch forward per token measured only ~45 tok/s. The workaround
   uses an exact Q8_0 identity matvec to copy `x` into a persistent buffer.
   However, the Vulkan pipeline flushes subnormal f32 values to zero: an
   identity matvec over raw u32 bit patterns `17`/`19` (subnormal f32) returned
   `0`/`0` in a GPU probe. Token `params` therefore cannot be
   copied by a float shader; the runner pre-creates 20 per-position params
   buffers and 20 position-specific command buffers instead.
3. **Logits readback is slow (`buffer_download_bytes`).**
   There is no GPU argmax rule and no host-cached staging readback control.
   Persistent buffers prefer host-visible **device-local** memory for
   non-`output` allocations (`VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` only);
   `buffer_download_bytes` maps that memory directly. Measured: 10 downloads
   of `607,744` B took `60 ms` (~6 ms each; first measured call in the runner
   12.9 ms). Reading logits with `read_f32` cost ~110 ms per 16 argmaxes;
   `read_u32_le` with an IEEE-754 order key costs ~40 ms. No crash, but
   readback + CPU argmax dominate decode throughput.
4. **No bytes→Text conversion; GPT-2 decode limited to common escapes.**
   GGUF keys/names/token strings are materialized with
   `std::filesystem::read_bytes_range(path, offset, len)` (fs effect).
   `std::text` has no `from_bytes`; token decode handles the GPT-2 whitespace
   escapes (`Ġ`→space, `Ċ`→newline, `ĉ`→tab, `č`→CR), sufficient for the
   English greedy output; non-ASCII byte-level reconstruction would need
   either a bytes→Text primitive or a temporary-file round-trip.
5. **Timing effect vs strict signature.**
   `std::datetime::monotonic_ns` requires the `time` effect, which the Phase 1
   signature (`with sys, fs`) forbids. The shipped runner uses
   `std::sysmon::uptime` (fs effect, 10 ms `/proc/uptime` resolution) for
   phase timings; external `date +%s%N` gives the accurate total wall time.
   Sub-millisecond phase breakdowns above came from a temporary copy with
   `time` added, never from the shipped file.
6. **Native `helios check`/`build` writes a project module cache.**
   Importing local modules creates `hl/.helios/cache/modules/*.hlm`; these
   untracked artifacts were removed before the final `git status` check.

## Scope notes

- No changes to `src/*`, `shaders/*`, `Cargo.toml`, `Cargo.lock`,
  `sourcelang`, or `light-reasoning`.
- Prompt token IDs are the verified Phase 1 exact IDs; full `.hl` BPE encode
  is deferred to Phase 2 per spec.
- All GPU/bytes `Result` variants are matched or propagated; invalid path,
  bad magic, truncated header, out-of-bounds metadata key and out-of-range
  token id were exercised and return explicit `Error` strings with no panic.
