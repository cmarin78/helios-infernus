# Pure Helios (`.hl`) Phase 1 Spec — Zero-Rust-Engine Qwen2.5-0.5B Runner

**Division:** `[CORE-RND]` (`factory-worker` + `verifier`)
**Branch:** `feat/pure-helios-hl`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-hl`
**Compiler / Runtime:** `~/.helios/bin/helios` (`v4.15.0`, commit `7942ccbc`, with `MAX_MMAP_BYTES = 64 GiB`, `GPU-008` `push_constants` + `spec_consts_i32` + replayable `cmd_*`, and `&[Effect::Sys, Effect::Fs]` on Vulkan hardware rules)
**Target Model (read-only):** `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` (`645 MiB`, `291` tensors, `F32=121, Q8_0=170`, `24` layers, `n_embd=896`, `n_ff=4864`, `n_head=14`, `n_kv_head=2`, `head_dim=64`, `vocab=151936`)
**Shaders (read-only reuse):** `shaders/{q8_0_matvec,q8_0_qkv,q8_0_ffn,rmsnorm,rope,swiglu,softmax_attn_static}.spv`

## 1. Objective

Prove that **Helios (`.hl`, zero custom Rust engine code)** can map a real GGUF model directly with `std::bytes::from_mmap`, upload raw quantized `Q8_0`/`F32` weights straight to Vulkan VRAM with `std::gpu::buffer_upload_bytes`, record & replay a full decoder forward pass via `shader_load_spirv_ext` + `cmd_*` under `with sys, fs`, and generate coherent tokens — then benchmark it **apples-to-apples** against the pure-Rust `helios-infer` baseline (`366.8 tok/s` RTX 4060 Ti / `390.1 tok/s` RX 6700 XT).

## 2. Scope & Layout (Strictly Inside `hl/`)

```text
hl/
├── gguf.hl       # GGUF v3 header + metadata + tensor directory parser over std::bytes::from_mmap
├── push.hl       # Little-endian push-constant packer into std::bytes (u32 / f32 via write_f32)
├── runner.hl     # Vulkan model upload, replayable cmd_* forward pass, greedy decode & bench
└── README.md     # Exact run/build commands + measured apples-to-apples results
```

> **Note:** Tokenizer reuse/parity — for Phase 1, keep it laser-focused on the **inference engine**: either implement minimal BPE lookup from the GGUF metadata in `.hl` OR verify first with exact known token IDs for `"The capital of France is"` (obtained from `target/release/helios-infer tokenize`) and decode the generated token IDs back via the GGUF vocab table in `std::bytes::from_mmap`. Full `.hl` BPE encode can follow in Phase 2 once `tok/s` is proven.

## 3. Verified Helios `v4.15.0` (`7942ccbc`) Primitives

- `std::bytes::from_mmap(path: Text) -> Result<Integer, Text>` (`with fs`, 64 GiB limit)
- `std::bytes::{new, len, get, set, read_u32_le, read_f16, read_f32, write_f32, free}`
- `std::gpu::buffer_upload_bytes(bytes_handle, offset, len, device) -> Result<Integer, Text>` (`with sys, fs`)
- `std::gpu::buffer_download_bytes(gpu_handle) -> Result<Integer, Text>` (`with sys, fs`)
- `std::gpu::buffer_free(handle) -> Result<Boolean, Text>` (`with sys, fs`)
- `std::gpu::shader_load_spirv_ext(bytes_handle, device, push_const_bytes, spec_consts_i32) -> Result<Integer, Text>` (`with sys, fs`)
- `std::gpu::cmd_begin(device) -> Result<Integer, Text>` (`with sys, fs`)
- `std::gpu::cmd_dispatch(cmd, shader, buffers, workgroups, push_bytes_handle) -> Result<Boolean, Text>` (`with sys, fs`)
- `std::gpu::cmd_barrier(cmd) -> Result<Boolean, Text>` (`with sys, fs`)
- `std::gpu::cmd_submit_wait(cmd) -> Result<Boolean, Text>` (`with sys, fs`)
- `std::gpu::shader_free(shader) -> Result<Boolean, Text>` (`with sys, fs`)

## 4. Hard Constraints

- **100% pure Helios (`.hl`)** — zero changes to `src/*.rs`, `shaders/*`, `Cargo.toml`, `Cargo.lock`, `sourcelang`, or `light-reasoning`.
- Must run **both** via `~/.helios/bin/helios build` (native binary) **and** pass `helios check` (and `helios run` with `seccomp-bpf` if VRAM/time permits).
- Effect signature strictly `with sys, fs` (no unused effects — Helios bidirectional 7-effect law rejects them).
- Zero crashes/panics on invalid paths or out-of-bounds offsets (handle `Result` variants explicitly).
- If a genuine runtime/compiler gap in `v4.15.0` blocks part of the forward pass (e.g., missing `write_u32_le`, `buffer_upload_bytes` size limit, `cmd_*` dynamic offset, or `16`-binding cap), **report it with exact literal error output** — do NOT fake results.

## 5. Exit Gate

- `hl/runner.hl` compiles cleanly with `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` (or `helios check`).
- Parses real `qwen2.5-0.5b-instruct-q8_0.gguf` (`magic = 1179993927`, `version = 3`, `291` tensors) and uploads weights directly to RTX 4060 Ti (`device = 0`).
- Runs real greedy decode on `"The capital of France is"` (16 tokens) producing coherent `" Paris..."` output matching `helios-infer` Rust!
- Reports measured `tok/s`, `prefill_ms`, `decode_ms`, stripped binary size, and any concrete Helios `v4.15.x` gap discovered.
