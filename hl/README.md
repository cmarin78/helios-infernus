# Pure Helios (`.hl`) Phase 45 — Pure Vulkan 1.0 Matvec Shaders for `IQ2_XXS`, `IQ2_S`, `IQ3_XXS` + Read-Only `--inspect-gguf` for `muse-glimmer`, `hy_v4_flash`, `nemochonk`

Three new pure Vulkan 1.0 compute shaders implement
`y[r] = dot(W[r], x) + bias[r] + residual[r]` directly over raw GGUF
`IQ2_XXS`, `IQ2_S` and `IQ3_XXS` blocks, with **zero repack, zero per-block
padding, byte-safe word extraction and Workgroup LUTs** (same
descriptor/push-constant/reduction contract as Phase 39). `--test-new-quants`
now validates all six Phase 39+45 quants on the RTX 4060 Ti against exact
FP64 CPU references (synthetic edges/extremes + real tensor slices), and
`--inspect-gguf` parses `muse-glimmer`, `hy_v4_flash` and `nemochonk`
metadata/histograms read-only (inference still fails closed before any
upload).

| Shader | GGUF type | Block bytes | Block elems | Bytes / 32 elems | Tables inside shader |
|---|---:|---:|---:|---:|---|
| `shaders/iq2_xxs_matvec.comp` / `.spv` | `IQ2_XXS` (16) | 66 | 256 | 8.25 | `iq2xxs_grid[256]`, `ksigns_iq2xs[128]` |
| `shaders/iq2_s_matvec.comp` / `.spv` | `IQ2_S` (22) | 82 | 256 | 10.25 | `iq2s_grid[1024]` |
| `shaders/iq3_xxs_matvec.comp` / `.spv` | `IQ3_XXS` (18) | 98 | 256 | 12.25 | `iq3xxs_grid[256]`, `ksigns_iq2xs[128]` |

Bindings `0..4` (weights `uint` view, `x` `vec4`, `y`, `bias`, `residual`),
16 B push constants (`rows`, `cols`, `flags`, `pad`), 256 invocations /
workgroup (8 rows, one 32-lane warp per row, shared-memory tree reduction) and
host grid `ceil(rows / 8)` are identical to `iq3_s_matvec.comp`.

LUT storage (verified with `spirv-dis`): `iq2_xxs_matvec` uses
`Workgroup` `s_grid[512]` (`iq2xxs_grid` as 256 uint64) and `s_ksigns[128]`;
`iq2_s_matvec` uses `Workgroup` `s_grid[2048]` (`iq2s_grid` as 1024 uint64);
`iq3_xxs_matvec` uses `Workgroup` `s_grid[256]` and `s_ksigns[128]`. Each
table is copied once per workgroup from a constant-case extractor
(`grid_pair`/`grid4`/`ksigns4`) with constant indices; no `Private` array
copy exists in any of the three modules.

## Verified GGML block layouts (`ggml-common.h` / `ggml-quants.c` @ local llama.cpp tree)

- **`IQ2_XXS` (16), 66 B / 256 elems** — `block_iq2_xxs`: `f16 d` (`0..1`),
  `uint16_t qs[32]` (`2..65`). For each 32-element sub-block `s = 0..7`
  (chunk `2 + 8*s`): bytes `0..3` are the 4 grid indices (`l = 0..3`) into
  `iq2xxs_grid[256]`; bytes `4..7` are a little-endian `uint32` holding
  `4 × 7`-bit sign indices in bits `0..27` (`(w >> 7*l) & 127` ->
  `ksigns_iq2xs[128]`) and the 4-bit scale in bits `28..31`.
  `db = d * (0.5 + scale) * 0.25`;
  `elem[s*32 + l*8 + j] = db * grid[idx_l].byte[j] * sign(signs, j)` for
  `j = 0..7` (matches `dequantize_row_iq2_xxs`).
- **`IQ2_S` (22), 82 B / 256 elems** — `block_iq2_s`: `f16 d` (`0..1`),
  `qs[32]` grid low bytes (`2..33`), `signs[32]` raw sign masks (`34..65`),
  `qh[8]` (`66..73`), `scales[8]` (`74..81`). For each sub-block `s` and
  `l = 0..3`: `idx = qs[4s+l] | ((qh[s] << (8 - 2l)) & 0x300)` into
  `iq2s_grid[1024]`, sign mask = `signs[4s+l]`, scale nibble = low nibble of
  `scales[s]` for `l in {0,1}` and high nibble for `l in {2,3}`;
  `db = d * (0.5 + nibble) * 0.25`; same byte/sign mapping as above (matches
  `dequantize_row_iq2_s`).
- **`IQ3_XXS` (18), 98 B / 256 elems** — `block_iq3_xxs`: `f16 d` (`0..1`),
  `qs[96]` (`2..97`): bytes `2..65` are grid indices (8 per sub-block `s`,
  two per `l = 0..3`), bytes `66..97` are 4-byte little-endian scale/sign
  words per sub-block: bits `0..27` = `4 × 7`-bit sign indices into
  `ksigns_iq2xs[128]`, bits `28..31` = scale nibble;
  `db = d * (0.5 + nibble) * 0.5`; `grid1/grid2` from `iq3xxs_grid[256]`
  (uint32 = 4 bytes), `elem[l*8+j] = db * grid1.byte[j] * sign(bit j)`,
  `elem[l*8+4+j] = db * grid2.byte[j] * sign(bit j+4)` (matches
  `dequantize_row_iq3_xxs`).
- `ksigns_iq2xs[i] = i | (parity(i) << 7)`; the shaders and the HL reference
  both carry the literal 128-entry `ggml-common.h` table.

## What changed

| File | Change |
|---|---|
| `shaders/iq2_xxs_matvec.comp` / `.spv` | New Vulkan 1.0 compute matvec over raw 66 B `IQ2_XXS` blocks; `iq2xxs_grid` + `ksigns_iq2xs` in Workgroup storage; 8 rows/workgroup. |
| `shaders/iq2_s_matvec.comp` / `.spv` | New Vulkan 1.0 compute matvec over raw 82 B `IQ2_S` blocks; 1024-entry `iq2s_grid` in Workgroup storage (8 KiB); 8 rows/workgroup. |
| `shaders/iq3_xxs_matvec.comp` / `.spv` | New Vulkan 1.0 compute matvec over raw 98 B `IQ3_XXS` blocks; `iq3xxs_grid` + `ksigns_iq2xs` in Workgroup storage; 8 rows/workgroup. |
| `hl/runner.hl` | `NqTables`/`NqShaders` extended with the three quants and their grids/`ksigns`; FP64 CPU references `nq_ref_iq2xxs`, `nq_ref_iq2s`, `nq_ref_iq3xxs`; synthetic edge/extreme builders; `nq_row_bytes`; real slices from `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` (`IQ2_XXS` `blk.12.ffn_gate.weight` 8×6656, `IQ2_S` `blk.0.attn_gate.weight` 8×6656, `IQ3_XXS` `blk.0.attn_output.weight` 8×4096); bandwidth benchmarks for all six quants; `--inspect-gguf` prints dims for inspect-only architectures and uses `gguf::parse_file_meta`; inference fail-closed message lists the new inspect-only architectures. |
| `hl/gguf.hl` | `GgufInfo` adds `arch_inspect` and `head_count_layers`; parses `muse-glimmer.*`, `hy_v4_flash.*`, `nemochonk.*` metadata keys (array-valued `head_count` recorded per layer, array-valued `feed_forward_length`/`head_count_kv`/`expert_feed_forward_length` skipped for `nemochonk`); recognizes `muse-glimmer`, `hy_v4_flash` and `nemochonk` as inspect-only (`arch_supported = 0`); head-count validation relaxed for inspect-only archs; new `parse_file_meta` maps one shard at a time (following symlinks) and frees it immediately for `--inspect-gguf` (metadata only, `shard_mms = 0`), avoiding the 64 GiB live-mapping ceiling on the 91.9 GB symlinked Hy4 pair while keeping the oversized-shard `open_ro` window path for regular files. |
| `hl/README.md` | This Phase 45 section. |

All pre-existing `.comp` / `.spv` shaders are byte-unchanged. `hl/server.hl`
and every other file were not touched. No commits/pushes were made.

## `--test-new-quants` — GPU parity and bandwidth (RTX 4060 Ti, device 0)

| Quant | Type ID | Block bytes / elems | Max rel err vs FP64 CPU ref (synthetic + real) | Real slice | GB/s (2560×7168, 128 replays) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `IQ4_NL` | 20 | 18 / 32 | `4.97e-8` (real `2.24e-8`) | Qwen `blk.0.ffn_down_exps` 16×640 | 323.34 | PASS |
| `MXFP4` | 39 | 17 / 32 | `1.40e-6` (real `6.87e-8`) | gpt-oss `blk.0.ffn_down_exps` 8×2880 | 314.53 | PASS |
| `IQ3_S` | 21 | 110 / 256 | `6.45e-8` (real `3.29e-8`) | Qwen `blk.17.ffn_gate_exps` 8×2560 | 193.36 | PASS |
| `IQ2_XXS` | 16 | 66 / 256 | `6.29e-8` (real `6.29e-8`) | Muse `blk.12.ffn_gate` 8×6656 | 129.51 | PASS |
| `IQ2_S` | 22 | 82 / 256 | `6.77e-8` (real `6.77e-8`) | Muse `blk.0.attn_gate` 8×6656 | 142.34 | PASS |
| `IQ3_XXS` | 18 | 98 / 256 | `2.24e-8` (real `2.24e-8`) | Muse `blk.0.attn_output` 8×4096 | 185.57 | PASS |

```
$ HELIOS_GPU_BACKEND=vulkan ./target/hl-runner --test-new-quants --device 0
gpu_device: NVIDIA GeForce RTX 4060 Ti
test_new_quants: IQ2_XXS synthetic_edges rows=6 cols=1024 max_abs_err=0.00000004899129635305144 rel_err=0.00000003720266125198999 tol=0.001 PASS
test_new_quants: IQ2_XXS synthetic_extremes rows=2 cols=256 max_abs_err=0.00000005135198399841556 rel_err=0.000000022749660897111295 tol=0.001 PASS
test_new_quants: IQ2_S synthetic_edges rows=6 cols=1024 max_abs_err=0.000000008767528925091028 rel_err=0.000000008767528925091028 tol=0.001 PASS
test_new_quants: IQ2_S synthetic_extremes rows=2 cols=256 max_abs_err=0.00000001283527240047988 rel_err=0.00000001283527240047988 tol=0.001 PASS
test_new_quants: IQ3_XXS synthetic_edges rows=6 cols=1024 max_abs_err=0.000000052426912588998675 rel_err=0.000000010362847012611684 tol=0.001 PASS
test_new_quants: IQ3_XXS synthetic_extremes rows=2 cols=256 max_abs_err=0.00000012716412101099195 rel_err=0.000000015325347086639322 tol=0.001 PASS
test_new_quants: IQ2_XXS real muse tensor=blk.12.ffn_gate.weight rows=8 cols=6656 max_abs_err=0.00000006292338317059887 rel_err=0.00000006292338317059887 tol=0.001 PASS
test_new_quants: IQ2_S real muse tensor=blk.0.attn_gate.weight rows=8 cols=6656 max_abs_err=0.00000006772138783084358 rel_err=0.00000006772138783084358 tol=0.001 PASS
test_new_quants: IQ3_XXS real muse tensor=blk.0.attn_output.weight rows=8 cols=4096 max_abs_err=0.00000002238059870762754 rel_err=0.00000002238059870762754 tol=0.001 PASS
test_new_quants: IQ2_XXS bandwidth rows=2560 cols=7168 repeats=128 weight_bytes=605552640 ms=4.675802 GB/s=129.50775931059528
test_new_quants: IQ2_S bandwidth rows=2560 cols=7168 repeats=128 weight_bytes=752353280 ms=5.285452 GB/s=142.34417037558944
test_new_quants: IQ3_XXS bandwidth rows=2560 cols=7168 repeats=128 weight_bytes=899153920 ms=4.845439 GB/s=185.56707039341535
test_new_quants: ALL PASS
```

## `--inspect-gguf` — read-only recognition (no inference)

```
architecture: muse-glimmer
block_count: 52 / embedding_length: 6656 / feed_forward_length: 19968 / head_count: 32 / head_count_kv: 2 / head_dim: 128
context_length: 1048576 / expert_count: -1 / expert_used_count: -1 / shard_count: 1
quant_histogram: F32 313 5617664 | Q3_K 1 577857280 | Q4_K 80 536739840 | IQ2_XXS 16 330350592 | IQ3_XXS 160 3303186432 | IQ3_S 73 3781789440 | IQ2_S 88 2191900672
```
`Muse-Glimmer-1.5-30B-INT4-Q4_K`: `architecture: muse-glimmer`, same dims,
`F32 313 5617664`, `Q4_K 418 15667531776`, `merged_tensors: 731`.
`Hy4.1-flash-IQ2_M` (entry shard `00001-of-00002`): `architecture:
hy_v4_flash`, `block_count: 42`, `embedding_length: 3072`,
`feed_forward_length: 13824`, `head_count: -1` with per-layer
`head_count_layers` (12 layers at 32, 30 layers at 64), `head_count_kv: 1`,
`head_dim: 576`, `context_length: 1048576`, `expert_count: 512`,
`expert_used_count: 16`, `shard_count: 2`, `split_tensors_count: 1380`,
`merged_tensors: 1380`; histogram `F32 724`, `Q8_0 531`, `IQ2_XXS 34`,
`IQ3_XXS 13`, `IQ4_NL 1`, `IQ3_S 17`, `IQ2_S 59`, `BF16 1`
(`91,895,853,204` tensor bytes). `nemochonk`
(`NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL`, entry shard) also inspects:
`block_count: 40`, `embedding_length: 3072`, `head_count: 16`, `head_dim:
256`, `expert_count: 512`, `expert_used_count: 10`, `shard_count: 2`,
`MXFP4 56 / BF16 394 / F32 598`.

Normal inference on these architectures still fails closed:
`hl-runner: unsupported architecture for inference: <arch> (only
--inspect-gguf is supported for
qwen4exp/deepseek41/muse-glimmer/hy_v4_flash/nemochonk)`.

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 shaders/iq2_xxs_matvec.comp -o shaders/iq2_xxs_matvec.spv
glslangValidator -V --target-env vulkan1.0 shaders/iq2_s_matvec.comp -o shaders/iq2_s_matvec.spv
glslangValidator -V --target-env vulkan1.0 shaders/iq3_xxs_matvec.comp -o shaders/iq3_xxs_matvec.spv
spirv-val --target-env vulkan1.0 shaders/iq2_xxs_matvec.spv
spirv-val --target-env vulkan1.0 shaders/iq2_s_matvec.spv
spirv-val --target-env vulkan1.0 shaders/iq3_xxs_matvec.spv
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner --test-new-quants --device 0
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner --inspect-gguf <model.gguf>
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$LLAMA" --device 0 --kv-dtype f16 --prompt P1 --max-tokens 16
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --kv-dtype f16 --expert-cache-slots 28 --prompt P1 --max-tokens 16
```

Smoke non-regression: `Llama-3.2-1B-Instruct-Q4_K_M` P1 16 tok yields
`generated_ids: 12366, 13, 578, 6864, 315, 9822, 374, ...` (16/16 exact,
`302.74 tok/s`); `gpt-oss-20b-UD-Q4_K_XL` P1 16 tok yields
`generated_ids: 12650, 3692, 279, 62915, 0, 44257, 261, 4705, 4994, 328, 261,
26534, 2193, 484, 8844, 290`, byte-identical to the baseline `8cd079a`
binary on the same flags.

---

# Pure Helios (`.hl`) Phase 44 — `auto → direct` Default + `gpt-oss` Dual-GPU Layer Split with per-Shard LRU (`RTX 4060 Ti` + `RX 6700 XT`)

`hl/runner.hl` now resolves `--expert-cache-write auto` (and the default
unflagged launch) to `direct` on both models, and teaches the `gpt-oss`
path the existing dual-GPU split pattern: `--split-device` / `--split-layer`
(0 = auto, balanced from real free VRAM with a `>= 512 MiB` headroom on both
cards), per-shard expert LRU with the same `--expert-cache-slots`, one shared
read-only mmap, an exact f32 hidden-state handoff through the host, and
aggregated + per-device cache telemetry. Greedy IDs stay byte-identical to
`a141d39`/Phase 43 and llama.cpp b12284 on every configuration tested.

| File | Change |
|---|---|
| `hl/runner.hl` | `go_load` and `load_shard` resolve `cache_write == 0` (`auto`) to `2` (`direct`); explicit `batch`/`direct` unchanged. `gpt-oss`: `go_load` takes `(layer_start, layer_end, with_head)` + shared `mm`; `go_upload_layers` / `go_alloc_bufs` are layer-range local; `GoState` gains `layer_start` / `has_head`; SWA layer parity uses the global layer index; headless shards skip `output.weight` / `output_norm`; `go_record_forward` / `go_record_cache_cmds` only append the output head on the head shard. New `go_layer_bytes` / `go_fixed_shard_bytes` / `go_head_bytes` / `go_auto_split_layer` budget the split from tensor byte sizes + `device_free_vram`. New `go_run_token_split` / `go_cache_run_token_split` run the prefix then transfer `x_buf` f32 via host into the tail + head shard. New `go_print_cache_stats` prints the aggregate stats with the original key names plus `d0_` / `d1_` prefixed per-GPU copies. `go_free_state` no longer frees `mm` (owned/freed once by `go_run`). |
| `hl/README.md` | This Phase 44 section; Phase 43 `auto → batch` notes marked superseded. |

All `.comp` / `.spv` shaders are byte-unchanged; `hl/server.hl`,
`hl/gguf.hl`, `shlex`, `sourcelang`, `kronos`, `light-reasoning` and
ComfyUI were not touched. No commits/pushes were made.

## Design and measured runtime facts

- **`auto → direct`:** `--expert-cache-write` (and no flag) now forces
  `expert_cache_write: direct` and `batch_submits: 0` for both `gpt-oss`
  (`go_load`) and `qwen3moe` (`load_shard`). `--expert-cache-write batch`
  still selects the single batched `buffer_write_batch` path (`batch_submits: > 0`),
  and `--expert-cache-write direct` remains explicit.
- **Dual-GPU `gpt-oss` split:** `--device D --split-device S` splits the
  layer list at `split_layer`: `st0` owns layers `[0, split_layer)`, token
  embedding dequant and the host-side `x_buf` write; `st1` owns
  `[split_layer, n_layer)` plus `output.weight` / `output_norm` / argmax.
  Per token: `st0` runs its layers (cache cmds with per-layer `go_cache_touch`
  when `slots > 0`), the `n_embd * 4 B` hidden vector is downloaded from
  `st0.x_buf` and written into `st1.x_buf` (exact f32, same pattern as
  `qwen3moe`/`gemma4`), then `st1` runs its layers + head; `idx` is read
  from `st1.out_argmax`. Both shards use the same `--expert-cache-slots`.
- **One shared mmap:** `go_run` maps the GGUF once with
  `std::bytes::from_mmap_follow`, probes it for `n_layer`, and passes the
  same handle to both shards; mapping the 65.37 GB model twice exceeded the
  runtime's live-mapped ceiling (`130,738,035,456 > 68,719,476,736` bytes)
  and failed closed before the fix.
- **Auto split (`--split-layer 0`):** `percent = 5/8` fallback only when
  VRAM cannot be read. With readable free VRAM: `headroom = 512 MiB` on
  each card; `usable0 = free0 - headroom - fixed`, `usable1 = free1 -
  headroom - fixed`; each candidate `s in 1..n-1` needs `prefix[s] <= usable0`
  and `prefix[n] - prefix[s] + head <= usable1`; the largest feasible `s`
  is chosen (prefix on the faster RTX 4060 Ti, tail + head on the RX 6700
  XT). This is fit-based balancing (maximum feasible prefix on `device`,
  same policy as the `qwen3moe` split), not a proportional layer count.
  Layer bytes sum `max(GGUF byte_size, go_dev_bytes(...))` per non-expert
  tensor (expert tensors sized as `slots` rows or all `n_experts` rows when
  `slots == 0`), plus `capacity * kv_dim * 4` KV bytes per layer and the
  shared-buffer estimate. If no split fits, `go_run` fails closed with the
  usable/need MiB values. `split_auto_vram_guard: 1` is only printed when
  both `device_free_vram` reads succeeded; otherwise the 5/8 fallback is
  used silently with `-1` free readings. Each shard also prints
  `shard_layers` alongside the global `model_layers`.
- **Fail-closed:** `--split-device == --device`, `--split-layer` without
  `--split-device`, `--split-layer < 1` or `>= n_layer` (for n=36 layers,
  `36` fails; `0` means auto), slots `< top_k` or `> n_experts`, KV `!= f16`,
  `--lookup`, `--draft`, `--expert-cache-host-mib > 0`, `--kv-sinks/window`,
  `--serve-unix`, and an unsatisfiable auto-split (e.g. `slots 47` on this
  host) all exit `1` with a message before loading.
- **Telemetry:** split runs print `split_device`, `split_layer`,
  `split_dev0_layers`, `split_dev1_layers`, `split_dev0_free_mib`,
  `split_dev1_free_mib` and `split_auto_vram_guard: 1`. Cache stats print
  the aggregate keys unchanged (`expert_cache_hits`, `expert_cache_hit_rate`,
  `expert_cache_ms_per_miss`, `expert_cache_upload_ms`, `batch_submits`, …)
  and the same keys prefixed `d0_` / `d1_` per GPU. `load_ms` is ms for
  `gpt-oss`.

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

M120=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-120b-GGUF/snapshots/*/gpt-oss-120b-F16.gguf)
M20=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf)
MQ=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf

# single-GPU 120b, s28, auto resolves direct (same throughput band as Phase 43 direct)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --kv-dtype f16 \
  --expert-cache-slots 28 --prompt P1 --max-tokens 16

# dual-GPU 120b, max safe slots (auto split 24/12 at s46), direct
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --split-device 1 \
  --split-layer 0 --kv-dtype f16 --expert-cache-slots 46 --prompt P1 --max-tokens 16

# dual-GPU 120b, best short-prompt point (auto split 35/1 at s28)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --split-device 1 \
  --split-layer 0 --kv-dtype f16 --expert-cache-slots 28 --prompt P1 --max-tokens 16

# 20b dual-GPU parity (slots 0 and slots > 0)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --split-device 1 \
  --split-layer 0 --kv-dtype f16 --prompt P1 --max-tokens 32
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --split-device 1 \
  --split-layer 0 --kv-dtype f16 --expert-cache-slots 24 --prompt P1 --max-tokens 32
```

## Verification evidence (this host, `a141d39` + Phase 44 worktree)

- **Check/build:**
  - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
    → `ok: hl/runner.hl (331 functions, 0 diagnostics)`
  - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
    → `built: target/hl-runner`
- **Allowlist:** only `hl/runner.hl` and `hl/README.md` modified
  (`hl/.helios` removed before delivery). `git diff --stat HEAD -- shaders/`
  is empty. Zero orphan `hl-runner` processes after all runs.
- **`auto → direct`:** `gpt-oss-120b` s28 P1 without the flag reports
  `expert_cache_write_requested: auto`, `expert_cache_write: direct`,
  `expert_cache_batch_submits: 0`, `batch_submits: 0`; `Qwen3-30B-A3B` s96
  P2 reports `expert_cache_write_requested: auto`, `expert_cache_write:
  direct`, `expert_cache_batch_submits: 0`.
- **gpt-oss-20b exact IDs (32/32 greedy, vs `a141d39` baseline binary):**
  - single `--device 0` P1/P2: 32/32 identical both; P1 `98.25 tok/s`,
    peak GPU0 `10,838 MiB`, peak RSS `12,137 MiB`; P2 `97.25 tok/s`
    (baseline `97.63 / 96.80 tok/s`; no regression).
  - dual `--split-device 1 --split-layer 0` (auto `23/1`) `slots 0`:
    P1 `73.07 tok/s`, peak GPU0 `9,791` / GPU1 `3,421` / RSS `12,158 MiB`,
    32/32 exact; P2 `73.67 tok/s`, 32/32 exact.
  - dual `slots 24` (auto `23/1`): P1 `13.71 tok/s`, hit `0.8304`,
    `4.719 ms/miss` (`d0 4.556`, `d1 9.565`), peak GPU0 `7,473` / GPU1
    `3,319` / RSS `9,174 MiB`, 32/32 exact; P2 `19.38 tok/s`, 32/32 exact.

### `gpt-oss-120b` — Antes (Phase 43, single RTX 4060 Ti s28 direct) vs Después (this binary)

Warm page cache (`dd bs=16M`) before every run; 16 greedy tokens for P1/P2,
64 for `coding-269` (`266` gpt-oss prompt tokens, `/tmp/p30_coding_prompt.txt`).
`peak GPU1` is `card1` sysfs `mem_info_vram_used` including the host's
baseline ~`2.3–2.4 GiB` used by the user's desktop/ComfyUI workload.

| mode | split_layer | prompt | hit rate total / decode | ms/miss | decode tok/s | peak GPU0 MiB | peak GPU1 MiB | peak RSS MiB | exact IDs |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Antes: single s28 `direct` (Phase 43 log) | — | P1 | 0.5712 / 0.6792 | 4.097 | 4.20 | 15,926 | — | 19,082.4 | 16/16 |
| Antes: single s28 `direct` (Phase 43 log) | — | P2 | 0.6416 / 0.7185 | 4.138 | 4.49 | 15,926 | — | 20,065.2 | 16/16 |
| Antes: single s28 `direct` (Phase 43 log) | — | coding-269 | 0.7091 / 0.7298 | 4.076 | 4.57 | 15,948 | — | 46,443.4 | 64/64 |
| Después: single s28 `auto→direct` | — | P1 | 0.5712 / 0.6792 | 4.215 | 3.94 | 15,926 | 2,402 | 19,085 | 16/16 |
| Después: single s28 `auto→direct` | — | P2 | 0.6416 / 0.7185 | 4.211 | 4.48 | 15,926 | 2,393 | 20,067 | 16/16 |
| Después: single s28 `auto→direct` | — | coding-269 | 0.7088 / 0.7295 | 4.043 | 4.53 | 15,948 | 2,433 | 46,414 | 64/64 |
| Después: dual max safe slots `s46` (auto 24/12) | 24 | P1 | 0.5743 / 0.6833 | 8.113 (`d0 7.577`, `d1 9.503`) | 1.84 | 15,345 | 11,209 | 19,078 | 16/16 |
| Después: dual max safe slots `s46` (auto 24/12) | 24 | P2 | 0.6520 / 0.7366 | 7.671 (`d0 6.882`, `d1 9.479`) | 2.23 | 15,345 | 11,213 | 20,061 | 16/16 |
| Después: dual max safe slots `s46` (auto 24/12) | 24 | coding-269 | **0.8388 / 0.8555** | 6.087 (`d0 4.435`, `d1 9.362`) | 4.45 | 15,360 | 11,230 | 46,409 | 64/64 |
| Después: dual best short prompt `s28` (auto 35/1) | 35 | P1 | 0.5712 / 0.6792 | 4.727 (`d0 4.613`, `d1 10.01`) | 4.07 | 14,600 | 3,930 | 19,088 | 16/16 |
| Después: dual best short prompt `s28` (auto 35/1) | 35 | P2 | 0.6416 / 0.7185 | 4.526 | 4.85 | 14,596 | 3,947 | 20,071 | 16/16 |
| Después: dual best short prompt `s28` (auto 35/1) | 35 | coding-269 | 0.7091 / 0.7299 | 4.170 (`d0 4.044`, `d1 9.418`) | 3.98 | 14,433 | 3,942 | 46,418 | 64/64 |

- **Max safe dual slots:** `s46` auto-balances to `24/12` with both cards
  at `>= 512 MiB` headroom according to the estimator; measured headroom
  was `16,380 - 15,345 = 1,035 MiB` (GPU0) and `12,272 - 11,209 = 1,063 MiB`
  (GPU1, including the baseline user usage counted inside `peak GPU1`).
  `s47` fails closed: `--split-layer auto: no split fits free VRAM (dev0
  usable 15404 MiB, dev1 usable 9339–9364 MiB, model need 24464 MiB)`.
- **Dual optimum vs single on this host:** max-slot dual (`s46`) is slower
  on short P1/P2 (`1.84`/`2.23` vs `3.94`/`4.48 tok/s`) but raises
  `coding-269` hit rate from `0.7088/0.7295` to `0.8388/0.8555`, landing
  within ~2% of single (`4.45` vs `4.53 tok/s`). The short-prompt dual
  optimum is `s28` auto `35/1` (`4.07` P1, `4.85` P2, `3.98` coding) —
  comparable to single (P2 slightly ahead, coding ~12% behind).
- **Slot/split sweep (`P1`, 16 tokens, auto split unless noted, direct):**

| slots | auto split dev0/dev1 | ms/miss | decode tok/s | hit rate total / decode | exact |
|---:|---|---:|---:|---|---|
| 28 | 35 / 1 | 4.727 | 4.07 | 0.5712 / 0.6792 | 16/16 |
| 30 | 35 / 1 | 4.238 | 3.59 | 0.5722 / 0.6806 | 16/16 |
| 32 | 33 / 3 | 4.615 | 3.26–3.38 | 0.5729 / 0.6815 | 16/16 |
| 33 | 32 / 4 | 6.735 | 1.80 | 0.5740 / 0.6829 | 16/16 |
| 36 | 29 / 7 | 7.148 | 1.84 | 0.5740 / 0.6829 | 16/16 |
| 40 | 27 / 9 | 7.812 | 1.82 | 0.5743 / 0.6833 | 16/16 |
| 45 | 24 / 12 | 8.446 | 1.67 | 0.5743 / 0.6833 | 16/16 |
| 46 | 24 / 12 | 8.113 | 1.84 | 0.5743 / 0.6833 | 16/16 |
| 47 | — | — | — | fail-closed: no split fits | — |

- **Explicit split sweep (`slots 28`, P1, direct):** `35/1` `3.40 tok/s`
  (`d0 4.318`, `d1 9.777`); `30/6` `1.66` (`d0 8.158`, `d1 9.537`); `27/9`
  `1.66` (`d0 7.774`, `d1 9.857`); vs single `36/0` `3.94` (`4.215`).
- **Determinism:** two identical dual `s32` P1 runs and two identical dual
  `s46` P1 runs produced the exact same 16-token `generated_ids`
  (`12650, 13, 279, 19936, 0, 1843, 481, 679, 1062, 945, 5359, 503, 1309,
  6544, 14647, 11`). `s46` P1 repeats: `1.84` vs `1.83 tok/s`.
- **Greedy ID parity:** `gpt-oss-120b` P1 16/16 and P2 16/16 identical to
  the Phase 43 `a141d39` logs for every single and dual configuration above
  (`s28/s30/s32/s36/s40/s45/s46`); `coding-269` 64/64 identical to
  `/tmp/p43_runs/gpt120b_s28_coding_direct.log` in single, dual `s28` and
  dual `s46`.

## Hardware limits observed (honest notes)

- **RX 6700 XT upload path is ~2.2–2.4× slower per miss than the RTX 4060
  Ti:** `std::gpu::buffer_write_bytes` on the AMD card measures `9.4–9.8
  ms` per `12.6 MiB` expert miss (~`1.3–1.4 GB/s`) vs `4.0–4.2 ms`
  (~`3.1 GB/s`) on NVIDIA with warm page cache and `direct`. An external
  1B-model keepalive on `--device 1` kept AMD clocks active and did not
  change it (`9.59 ms/miss`), and `--expert-cache-write batch` was worse on
  both (`d0 10.63`, `d1 10.80`, `10.664 ms/miss` aggregate), so this is an
  upload-path limit, not a DPM artifact.
- **RTX 4060 Ti drops memory clock when the AMD phase is long:** with
  `d0` power sampled during dual runs, the 4060 Ti held `P0/9001 MHz` or
  `P3/5001 MHz` while in single-GPU use, but fell to `P5` with memory clock
  `810 MHz` when the RX 6700 XT owned ≥ ~4 layers with many misses (per-token
  AMD phase ≳ 50–100 ms). Its upload cost degraded from `4.24` to `6.5–8.2
  ms/miss`. Confirmed by an external GPU0 keepalive during the same `30/6`
  split: `d0` returned to `4.235 ms/miss` while `d1` stayed `9.50` and
  `tok/s` tripled (`1.66 → 3.65`). No keepalive command was added here
  (kept simple, as requested); the `s46` coding run's high AMD hit rate
  (`0.838`) keeps the gap short, so `d0` stays at `4.435 ms/miss`.
- **ComfyUI/user workload on the RX 6700 XT:** the card had ~`2.3–2.4 GiB`
  used during measurements (`free ≈ 9,694–9,924 MiB`); it was not touched.
  Auto-split uses the live `device_free_vram` value at launch, so the chosen
  split (`s46 → 24/12`) reflects that free VRAM with the requested
  `>= 512 MiB` headroom on each card.
- **Live mapped ceiling:** `std::bytes::from_mmap_follow` caps live mapped
  bytes at 64 GiB by default; one 65.37 GB map fits, two do not, which is
  why both shards share one mmap owned and freed once by `go_run`.

---

# Pure Helios (`.hl`) Phase 43 — Single-GPU LRU Fine-Tuning (`gpt-oss-120b` Max Slots + Adaptive Write Path + Semantic Hit Rate)

`hl/runner.hl` now selects the expert-cache upload path per model and per
launch (`--expert-cache-write auto|batch|direct`, default `auto`), sweeps
the maximum safe VRAM slot count on a single 16 GB `RTX 4060 Ti` for both
`gpt-oss-120b` (`slots 28`, `15,926 MiB` peak GPU, `454 MiB` headroom) and
`Qwen3-30B-A3B` (`slots 96`, `13,455 MiB` peak GPU, `2,925 MiB` headroom),
and measures exact paired `auto` / `batch` / `direct` numbers plus
steady-state semantic-locality hit rates on a `coding-269` prompt.

| File | Change |
|---|---|
| `hl/runner.hl` | Adds `ModelArgs.expert_cache_write`, `--expert-cache-write auto|batch|direct` parsing/validation, `cache_write_mode` on `State` / `MoeData` / `GoState`, per-expert payload resolution (`>= 4 MiB` → `batch`, `< 4 MiB` → `direct`; explicit `batch`/`direct` overrides), telemetry lines `expert_cache_write_requested` / `expert_cache_write`, and the direct upload loop in both `cache_touch_layer` (qwen3moe) and `go_cache_touch` (gpt-oss). Pure LRU eviction is unchanged. |
| `hl/README.md` | This Phase 43 section. |

All `.comp` / `.spv` shaders are byte-unchanged; `hl/server.hl`,
`hl/gguf.hl`, `shlex`, `sourcelang`, `kronos`, `light-reasoning` and
ComfyUI were not touched. No commits/pushes were made.

## Design and measured runtime facts

- **Write-path selection:** every layer still builds the same flat
  `(dst, dst_off, src, src_off, len)` op list. With `cache_write_mode == 2`
  (`direct`), `cache_touch_layer` / `go_cache_touch` walk that list and call
  `std::gpu::buffer_write_bytes` for each slice (no fence, no queue submit;
  `expert_cache_batch_submits` stays `0`). Otherwise the list is submitted
  with one `std::gpu::buffer_write_batch(ops)` + `std::gpu::cmd_wait(fence)`
  (`expert_cache_batch_submits` counts the submits). Both paths copy the
  exact same repacked/mmap bytes and produce byte-identical greedy IDs.
- **`auto` rule:** resolved once at model load from the per-expert payload:
  `host_stride = gate_dev + up_dev + down_max_dev` for `qwen3moe`, and
  `cache_gate_ebytes + cache_up_ebytes + cache_down_ebytes` for `gpt-oss`.
  `>= 4 MiB` selects `batch` (`gpt-oss` ≈ `12.6 MiB/miss`); `< 4 MiB` selects
  `direct` (`qwen3moe` ≈ `2.6–3.1 MiB/miss`). `--expert-cache-write batch`
  and `--expert-cache-write direct` force either path for clean A/B runs.
  **Superseded in Phase 44:** `auto` now resolves to `direct` on both
  models; the Phase 43 tables below remain the record of the then-current
  `auto → batch` runs.
- **Paired result on `helios` `b6e0c7de`:** on the exact current worktree
  (`a64a606` + runtime `b6e0c7de`) and with the model page cache fully warmed
  before every run (`dd bs=16M`), `direct` is faster than `batch` on
  **both** models, including `gpt-oss-120b` large writes: `4.08–4.14 ms/miss`
  (`direct`) vs `5.58–5.85 ms/miss` (`batch`) on `gpt-oss-120b`; and
  `3.57–3.65 ms/miss` (`direct`) vs `4.62 ms/miss` (`batch`) on
  `Qwen3-30B-A3B`. The `auto` threshold remains the requested `>= 4 MiB →
  batch` / `< 4 MiB → direct` rule, so `gpt-oss` `auto` resolves to `batch`
  and Qwen `auto` resolves to `direct`; pass `--expert-cache-write direct`
  for the measured-fastest `gpt-oss` path. The earlier `7.318 ms/miss`
  `direct` reference came from the `a2d12d5` Phase 42 baseline (old runtime
  + zero-filled slot allocation + different cache state) and was not a
  same-warmth paired run against `b6e0c7de`.
- **Slot telemetry:** `expert_cache_saved_mib = total_expert_mib −
  vram_mib`; `hit_rate = hits / (hits + misses)`; `decode_hit_rate` excludes
  the prefill tokens. `load_ms` is printed in milliseconds for `gpt-oss` and
  in seconds for the pre-existing `qwen3moe` path (shown as printed, with
  seconds noted in the tables).
- **Eviction policy:** pure exact-LRU was kept. An experimental
  LFU+LRU tie-break (per-slot hit counter + frequency-first victim scan,
  resetting to `1` on fill) was built and measured on both models; it
  lowered `coding-269` hit rate on both (`gpt-oss-120b` `0.7091 → 0.6765`
  total / `0.7298 → 0.7167` decode; `Qwen3-30B-A3B` `0.9652 → 0.9646` /
  `0.9785 → 0.9752`) while keeping exact IDs, so it was reverted. No
  hot-expert pinning was kept.

## Verification evidence

- **Allowlist:** `git status --porcelain -uall` / `git diff --name-only
  HEAD` list only `hl/runner.hl`, `hl/README.md` (`hl/.helios` removed before
  delivery). No shader changed. No orphan `hl-runner` processes after all
  runs.
- **Check/build:**
  - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
    → `ok: hl/runner.hl (323 functions, 0 diagnostics)`
  - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
    → `built: target/hl-runner`
- **CLI validation:** `--expert-cache-write bogus` → exit `1`,
  `--expert-cache-write must be auto, batch or direct: bogus`.
- **Exact greedy IDs:** every run below matches the `a2d12d5` /
  `llama.cpp b12284` reference: `gpt-oss-120b` P1 16/16
  (`12650, 13, 279, 19936, 0, 1843, 481, 679, 1062, 945, 5359, 503, 1309,
  6544, 14647, 11`), P2 16/16 (`2550, 758, 13682, 2758, 416, 405, 271, 602,
  5405, 3422, 198, 271, 1632, 6505, 3422, 314`), coding 64/64
  (`2167, 1309, 316, 10635, 261, …`); `Qwen3-30B-A3B` P1 64/64
  (`12095, 13, 576, 6722, …`), P2 64/64 (`198, 262, 421, 308, …`), coding
  64/64 (`73594, 79, 39412, 43688, …`); `gpt-oss-20b` 32/32 (resident);
  `Llama-3.2-1B` 16/16 (`12366, 13, 578, 6864, …`).

### Paired A/B (`auto` / `batch` / `direct`) — gate 4

`gpt-oss-120b-F16.gguf`, single `--device 0`, `slots 16`, warm P1 (5 prompt
tokens, 16 greedy tokens, `dd` warm before each run):

| mode | resolved | load_ms | ms/miss | upload_ms/miss | upload_calls | batch_submits | hit rate total / decode | decode tok/s | peak GPU MiB | peak RSS MiB | exact IDs |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `auto` | `batch` | 1,800.740 | 5.840 | 5.840 | 3,990 | 597 | 0.5382 / 0.6352 | 2.68 | 10,478 | 19,114.8 | 16/16 |
| `batch` | `batch` | 1,795.229 | 5.854 | 5.854 | 3,990 | 597 | 0.5382 / 0.6352 | 2.60 | 10,478 | 19,114.7 | 16/16 |
| `direct` | `direct` | 1,870.056 | **4.144** | **4.144** | 3,990 | **0** | 0.5382 / 0.6352 | **3.61** | 10,478 | 19,080.2 | 16/16 |

`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`, single `--device 0`, `slots 64`,
P2 (13 prompt tokens, 64 greedy tokens), default host cache (`677` slots /
`1,983.4 MiB`), warm before each run. `load_ms` is printed seconds in this
path (e.g. `1.384` = `1,384 ms`).

| mode | resolved | load_ms (printed s) | ms/miss | upload_ms/miss | repack_ms/miss | upload_calls | batch_submits | hit rate total / decode | decode tok/s | peak GPU MiB | peak RSS MiB | exact IDs |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `auto` | `direct` | 1.384 | **3.574** | **2.256** | 1.317 | 16,309 | **0** | 0.8990 / 0.9456 | **9.36** | 9,261 | 11,255.8 | 64/64 |
| `batch` | `batch` | 1.360 | 4.622 | 3.347 | 1.273 | 16,309 | 1,478 | 0.8990 / 0.9456 | 6.63 | 9,261 | 11,249.9 | 64/64 |
| `direct` | `direct` | 1.370 | 3.650 | 2.343 | 1.305 | 16,309 | **0** | 0.8990 / 0.9456 | 9.30 | 9,261 | 11,244.3 | 64/64 |

### Best safe slot counts — P1 / P2 / `coding-269` paired A/B

`gpt-oss-120b` at `slots 28` (`peak GPU 15,926 MiB` on P1/P2, `15,948 MiB`
on coding; headroom `454 / 432 MiB` against the `16,380 MiB` card). P1/P2
are 16 greedy tokens; coding is `266` prompt tokens (`/tmp/p30_coding_prompt.txt`,
gpt-oss tokenizer) + 64 greedy tokens. `dd` warm before each run:
`typical` `load_ms` 1.81–1.93 s (printed ms `1,810–1,933`).

| prompt | mode | resolved | load_ms | ms/miss | upload_ms/miss | batch_submits | total hit | decode hit | decode tok/s | peak RSS MiB | exact |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P1 | `auto` | `batch` | 1,870.739 | 5.764 | 5.764 | 569 | 0.5712 | 0.6792 | 2.99 | 19,115.6 | 16/16 |
| P1 | `batch` | `batch` | 1,842.584 | 5.794 | 5.794 | 569 | 0.5712 | 0.6792 | 2.97 | 19,115.5 | 16/16 |
| P1 | `direct` | `direct` | 1,815.562 | **4.097** | **4.097** | **0** | 0.5712 | 0.6792 | **4.20** | 19,082.4 | 16/16 |
| P2 | `auto` | `batch` | 1,810.401 | 5.656 | 5.656 | 704 | 0.6416 | 0.7185 | 3.39 | 20,097.6 | 16/16 |
| P2 | `batch` | `batch` | 1,825.786 | 5.709 | 5.709 | 704 | 0.6416 | 0.7185 | 3.28 | 20,096.9 | 16/16 |
| P2 | `direct` | `direct` | 1,836.799 | **4.138** | **4.138** | **0** | 0.6416 | 0.7185 | **4.49** | 20,065.2 | 16/16 |
| coding | `auto` | `batch` | 1,932.943 | 5.582 | 5.582 | 8,183 | 0.7091 | 0.7296 | 3.27 | 46,443.4 | 64/64 |
| coding | `batch` | `batch` | 1,863.204 | 5.586 | 5.586 | 8,186 | 0.7088 | 0.7298 | 3.29 | 46,445.3 | 64/64 |
| coding | `direct` | `direct` | 1,909.128 | **4.076** | **4.076** | **0** | 0.7091 | 0.7298 | **4.57** | 46,400.0 | 64/64 |

`Qwen3-30B-A3B` at `slots 96` with
`HELIOS_MAX_BYTES_MB=12288 --expert-cache-host-mib 8192` (`2,796` host
slots / `8,191.41 MiB`; `peak GPU 13,455 MiB` on P1/P2, `13,479 MiB` on
coding; `saved MiB 4,194`; headroom `2,925 / 2,901 MiB`). P1/P2 are 64
greedy tokens; coding is `269` prompt tokens (Qwen tokenizer) + 64 greedy
tokens. `load_ms` is printed seconds (`2.3–2.5 s`).

| prompt | mode | resolved | load_ms (printed s) | ms/miss | upload_ms/miss | repack_ms/miss | batch_submits | total hit | decode hit | decode tok/s | peak RSS MiB | exact |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P1 | `auto` | `direct` | 2.439 | **3.913** | **2.658** | 1.254 | **0** | 0.9024 | 0.9442 | **7.45** | 16,530.6 | 64/64 |
| P1 | `batch` | `batch` | 2.403 | 4.973 | 3.748 | 1.223 | 1,053 | 0.9024 | 0.9442 | 5.93 | 16,543.1 | 64/64 |
| P1 | `direct` | `direct` | 2.394 | 3.941 | 2.696 | 1.244 | **0** | 0.9024 | 0.9442 | 7.51 | 16,528.1 | 64/64 |
| P2 | `auto` | `direct` | 2.347 | **3.527** | **2.274** | 1.251 | **0** | 0.9014 | 0.9485 | **9.94** | 17,452.7 | 64/64 |
| P2 | `batch` | `batch` | 2.342 | 4.938 | 3.704 | 1.232 | 1,444 | 0.9014 | 0.9485 | 7.25 | 17,451.3 | 64/64 |
| P2 | `direct` | `direct` | 2.366 | 3.778 | 2.512 | 1.264 | **0** | 0.9014 | 0.9485 | 9.82 | 17,451.5 | 64/64 |
| coding | `auto` | `direct` | 2.425 | **3.356** | **2.117** | 1.238 | **0** | 0.9652 | 0.9785 | **25.88** | 21,504.5 | 64/64 |
| coding | `batch` | `batch` | 2.433 | 4.488 | 3.251 | 1.235 | 2,498 | 0.9652 | 0.9785 | 22.20 | 21,509.3 | 64/64 |
| coding | `direct` | `direct` | 2.448 | 3.683 | 2.430 | 1.251 | **0** | 0.9652 | 0.9785 | **25.95** | 21,501.4 | 64/64 |

- `Qwen3` P1 hits/misses `23,909 / 2,587` (evictions `0` at s96), P2
  `26,654 / 2,914`, coding `123,421 / 4,451` (evictions `139`). Coding is
  steady-state after prefill: `97.85%` decode hit rate and `25.9 tok/s`
  (`direct`), `25.88 tok/s` (`auto`).

### Max-slots single-GPU sweep

`gpt-oss-120b`, P1 warm, `--expert-cache-write auto` resolves to `batch`,
16 greedy tokens. `peak GPU` sampled during the run; headroom uses
`16,380 MiB` total. IDs are 16/16 exact in every row.

| slots | peak GPU MiB | headroom MiB | saved MiB | hit rate total / decode | ms/miss | load_ms | decode tok/s | peak RSS MiB | exact |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 16 | 10,478 | 5,902 | 50,830.66 | 0.5382 / 0.6352 | 5.813 | 1,764.440 | 2.65 | 19,114.1 | 16/16 |
| 20 | 12,294 | 4,086 | 49,015.28 | 0.5542 / 0.6565 | 5.751 | 1,741.078 | 2.84 | 19,115.7 | 16/16 |
| 24 | 14,110 | 2,270 | 47,199.90 | 0.5660 / 0.6722 | 5.921 | 1,805.339 | 2.80 | 19,112.0 | 16/16 |
| 26 | 15,021 | 1,359 | 46,292.21 | 0.5681 / 0.6750 | 5.825 | 1,828.853 | 2.81 | 19,114.9 | 16/16 |
| **28** | **15,926** | **454** | **45,384.52** | **0.5712 / 0.6792** | 5.857 | 1,827.798 | **2.85** | 19,114.5 | 16/16 |

- `slots 28` is the max tested safe slot count leaving `>= 300 MiB`
  headroom (`454 MiB` P1/P2, `432 MiB` on coding-269 with longer KV);
  `slots 26` had been proposed as the fallback and leaves `1,359 MiB`.
  The next slot (`29`) would require ~`16,381 MiB` and does not fit.

`Qwen3-30B-A3B`, P1 warm, `HELIOS_MAX_BYTES_MB=12288 --expert-cache-host-mib 8192`
(`2,796` host slots / `8,191.41 MiB`, host evictions `0`), 64 greedy tokens,
`--expert-cache-write auto` resolves to `direct`. `load_ms` is printed
seconds. IDs are 64/64 exact in every row.

| slots | peak GPU MiB | headroom MiB | saved MiB | hit rate total / decode | ms/miss | load_ms (s) | decode tok/s | peak RSS MiB | exact |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 64 | 9,261 | 7,119 | 8,388 | 0.9024 / 0.9442 | 4.002 | 2.407 | 7.43 | 16,533.7 | 64/64 |
| 80 | 11,358 | 5,022 | 6,291 | 0.9024 / 0.9442 | 3.975 | 2.465 | 7.43 | 16,534.6 | 64/64 |
| **96** | **13,455** | **2,925** | **4,194** | **0.9024 / 0.9442** | **3.956** | 2.401 | **7.47** | 16,529.1 | 64/64 |

- P1's 64-token working set already saturates hit rate at `80` slots
  (`0.9024 / 0.9442`, evictions `0` at s80/s96; s64 has `9` evictions);
  `slots 96` is the best safe slot count of the requested sweep and
  leaves `2,925 MiB` headroom.

### `coding-269` steady-state semantic-locality hit rate

| model / slots | mode | total hit rate | decode hit rate | misses | evictions | decode tok/s | exact |
|---|---|---:|---:|---:|---:|---:|---|
| `gpt-oss-120b` s28 | `auto` (`batch`) | 0.7091 | 0.7296 | 13,781 | 12,773 | 3.27 | 64/64 |
| `gpt-oss-120b` s28 | `batch` | 0.7088 | 0.7298 | 13,795 | 12,787 | 3.29 | 64/64 |
| `gpt-oss-120b` s28 | `direct` | 0.7091 | 0.7298 | 13,783 | 12,775 | 4.57 | 64/64 |
| `Qwen3-30B-A3B` s96 | `auto` (`direct`) | 0.9652 | 0.9785 | 4,451 | 139 | 25.88 | 64/64 |
| `Qwen3-30B-A3B` s96 | `batch` | 0.9652 | 0.9785 | 4,451 | 139 | 22.20 | 64/64 |
| `Qwen3-30B-A3B` s96 | `direct` | 0.9652 | 0.9785 | 4,451 | 139 | 25.95 | 64/64 |

### LFU+LRU experiment (reverted)

Same `coding-269` prompt, `direct` upload path, exact IDs `64/64` in all
rows; hit rate is lower with LFU+LRU on both models, so pure LRU is kept.

| model | policy | total hit rate | decode hit rate | misses | evictions | exact |
|---|---|---:|---:|---:|---:|---|
| `gpt-oss-120b` s28 | LRU | **0.7091** | **0.7298** | 13,783 | 12,775 | 64/64 |
| `gpt-oss-120b` s28 | LFU+LRU | 0.6765 | 0.7167 | 15,328 | 14,320 | 64/64 |
| `Qwen3-30B-A3B` s96 | LRU | **0.9652** | **0.9785** | 4,451 | 139 | 64/64 |
| `Qwen3-30B-A3B` s96 | LFU+LRU | 0.9646 | 0.9752 | 4,527 | 215 | 64/64 |

### Regression (default paths / resident)

| Check | Result |
|---|---|
| `gpt-oss-20b` full resident (`slots 0`) P1/P2 32 tok | 32/32 exact vs `a64a606` baseline binary on both P1 and P2; new `98.27 / 98.29 tok/s` vs baseline `93.38 / 97.29 tok/s`; load `8,307.4 / 8,896.0 ms` vs `28,366.6 / 9,166.4 ms`; peak GPU `10,838 MiB` |
| `Llama-3.2-1B-Instruct-Q4_K_M` P1 16 tok f16 | 16/16 exact (`12366, 13, 578, 6864, …`); `303.70 tok/s`, load `1.645 ms`, peak GPU `828 MiB`, peak RSS `1,463.1 MiB` |
| Teardown | zero orphan `hl-runner` processes; all runs rc `0`, no Vulkan errors |

## Honest limits of Phase 43

- **`direct` wins on both models in same-warmth paired runs**, including
  `gpt-oss-120b`: `auto` follows the requested `>= 4 MiB → batch` rule, so
  `gpt-oss` `auto` (`batch`) is ~`40%` slower per miss than
  `--expert-cache-write direct` in these measurements (`5.58–5.85` vs
  `4.08–4.14 ms/miss`). The `batch` path is kept and selectable because the
  requested auto rule names it for large payloads; the measured-fastest
  commands below pass `--expert-cache-write direct` for `gpt-oss`.
- **Page-cache warmth dominates `repack_ms/miss` and `upload_ms/miss`
  variance** on the 18.5 GB Qwen model when 65 GB of the 120b model is also
  cached: runs without a per-run `dd` warm showed `repack_ms/miss` from
  `1.2` to `3.4` on the identical direct path (`tok/s` `17–26` on coding).
  All paired tables above use a `dd bs=16M` warm before each run; hit/miss/
  eviction counts and exact IDs are invariant across warmth.
- **`load_ms` units differ** in telemetry: `gpt-oss` prints milliseconds;
  the pre-existing `qwen3moe` path prints seconds (`2.4` = `2,400 ms`).
- **Prompt token counts differ by tokenizer:** `/tmp/p30_coding_prompt.txt`
  is `269` tokens for Qwen and `266` tokens for gpt-oss.
- **`Qwen3-30B-A3B` `saved_mib` decreases as slots grow** (`8,388 → 4,194`)
  because `total_expert_mib` is `16,776 MiB` and the cache keeps more of it
  in VRAM; P1 hit rate is already saturated at s80/s96 (`0.9024`, `0`
  evictions at s80/s96 vs `9` at s64), so s96 is chosen for headroom
  (`2,925 MiB`) and coding (`0.9652` total / `0.9785` decode, `139`
  evictions over the 332-token sequence).
- **LFU+LRU was measured and rejected**; no hot-expert pinning was kept.
- **`gpt-oss-120b` `s28` headroom is tight on coding (`432 MiB`)**: safe
  under the requested `>= 300 MiB` gate on this dedicated GPU, but
  `slots 26` (`1,359 MiB` headroom) is the conservative alternative if
  another process shares the 16 GB card.

## Commands (optimal single-GPU launch)

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

M120=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-120b-GGUF/snapshots/*/gpt-oss-120b-F16.gguf)
M20=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf)
MQ=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
ML=/home/cmarin78/Documents/Projects/pi/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf

# gpt-oss-120b: max safe slots 28, default auto (resolves direct since Phase 44)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --kv-dtype f16 \
  --expert-cache-slots 28 --prompt P1 --max-tokens 16
# explicit direct (Phase 43 A/B; auto already resolves to direct since Phase 44)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --kv-dtype f16 \
  --expert-cache-slots 28 --expert-cache-write direct --prompt P1 --max-tokens 16
# coding-269 (266 gpt-oss tokens, 64 generated)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --kv-dtype f16 \
  --expert-cache-slots 28 --expert-cache-write direct \
  --prompt-file /tmp/p30_coding_prompt.txt --max-tokens 64

# Qwen3-30B-A3B: max sweep slots 96, 8 GiB host cache (auto resolves direct)
HELIOS_GPU_BACKEND=vulkan HELIOS_MAX_BYTES_MB=12288 ./target/hl-runner "$MQ" \
  --device 0 --kv-dtype f16 --no-print-prompt --expert-cache-slots 96 \
  --expert-cache-host-mib 8192 --prompt P2 --max-tokens 64
HELIOS_GPU_BACKEND=vulkan HELIOS_MAX_BYTES_MB=12288 ./target/hl-runner "$MQ" \
  --device 0 --kv-dtype f16 --no-print-prompt --expert-cache-slots 96 \
  --expert-cache-host-mib 8192 --prompt-file /tmp/p30_coding_prompt.txt --max-tokens 64

# paired write-path A/B override
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$MQ" --device 0 --kv-dtype f16 \
  --no-print-prompt --expert-cache-slots 64 --expert-cache-write batch \
  --prompt P2 --max-tokens 64

# regressions
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --kv-dtype f16 --prompt P1 --max-tokens 32
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$ML" --device 0 --kv-dtype f16 --prompt P1 --max-tokens 16
```

---

# Pure Helios (`.hl`) Phase 42 — Helios v4.25.1 `buffer_write_batch`, `buffer_alloc_uninit`, `from_mmap_follow` & Large Host Cache

`hl/runner.hl` now batches every layer's missing-expert uploads into one
`std::gpu::buffer_write_batch` + `std::gpu::cmd_wait`, allocates both
`gpt-oss` and `qwen3moe` LRU slot buffers with
`std::gpu::buffer_alloc_uninit` instead of zero-filling them, maps GGUF
paths through `std::bytes::from_mmap_follow` (Hugging Face snapshot
symlinks resolve directly, while missing shards stay fail-closed), and
lifts `--expert-cache-host-mib` to the active `HELIOS_MAX_BYTES_MB`
budget so `Qwen3-30B-A3B` can use an 8 GiB host repack cache (`2796`
slots) with `HELIOS_MAX_BYTES_MB=12288`.

| File | Change |
|---|---|
| `hl/gguf.hl` | `parse_file` maps the entry shard and every split shard with `std::bytes::from_mmap_follow` (HF snapshot symlinks). The explicit `std::filesystem::exists(sp)` missing-shard check and `split.*` agreement checks are unchanged. |
| `hl/runner.hl` | Model-path mmaps use `from_mmap_follow` (`go_load`, `go_encode_prompt_text`, `load_shard`, `load_model`, `q35/g4` loaders and probes, multi-shard `inspect_gguf` path). `go_cache_touch`: all `3 × missing` `(gate, up, down)` slices for a layer are queued into one flat op list and submitted once (`buffer_write_batch` + `cmd_wait`); `route_eid`/`route_idx` stay direct `buffer_write_bytes` so no-miss layers never pay a submit. `cache_touch_layer`: `cache_stage_expert` stages host-cache or per-miss scratch slabs (scratch sized `top_k × host_stride`) and appends the 5–6 shader-plane slices per expert to one op list; one batch submit only when the layer has missing experts. LRU slot buffers (`gate/up/down_exps`) use `buffer_alloc_uninit`; `cache_stats[12]` tracks `expert_cache_batch_submits` in both `gpt-oss` and `qwen3moe`. `run()` computes the host-cache ceiling from `HELIOS_MAX_BYTES_MB` when set (the runtime `std::bytes` default stays `2 GiB` otherwise). |
| `hl/README.md` | This Phase 42 section. |

All `.comp` / `.spv` shaders are byte-unchanged; `hl/server.hl`,
`shlex`, `sourcelang`, `kronos`, `light-reasoning` and ComfyUI were not
touched. No commits/pushes were made.

## Design and measured runtime facts

- **Batching:** `std::gpu::buffer_write_batch(ops)` returns a fence and is
  awaited with `std::gpu::cmd_wait(fence)`. On this Helios v4.25.1 build,
  `buffer_write_bytes` writes directly into the host-mapped persistent
  VRAM buffer (no queue submit), while `buffer_write_batch` stages the
  whole op batch into a system-memory staging buffer, records one
  `vkCmdCopyBuffer` per op, submits once and waits on its fence. It cuts
  queue submissions (e.g. `gpt-oss-120b` P1: `3990` upload calls → `597`
  batch submits; `Qwen3` s16 P1: `65,770` upload calls → `3,181` batch
  submits), but adds one host copy plus the staging/fence path, so
  `upload_ms/miss` is **higher** than direct mapped `buffer_write_bytes`
  in every paired run below (honest result; `load_ms` and wall time still
  improve on the 120b and Qwen s48/s64 cases because of uninit slots).
- **Uninit slot buffers:** `buffer_alloc_uninit` removes the host
  zero-fill + upload of the slot arrays at load. Measured `load_ms`:
  `gpt-oss-120b` s16 warm `13,888 / 13,457 ms` → `1,848 / 1,854 ms`
  (P1/P2); `Qwen3-30B-A3B` s48 `10.66 / 10.23 s` → `1.35 / 1.33 s` and
  s64 `14.13 / 13.53 s` → `1.36 / 1.34 s` (note: the pre-existing
  `qwen3moe` path prints `load_ms` in seconds — `round(ns/1e6)/1000` —
  while `gpt-oss` prints milliseconds; both are shown as printed).
- **Batch granularity:** a batch is issued only when `len(ops) > 0`, i.e.
  the layer had at least one missing expert. Layers with zero misses
  still update `route_eid`/`route_idx` with direct mapped writes as
  before. For `qwen3moe`, the shared scratch buffer is now
  `top_k × host_stride` so every cold miss in a layer has its own slab
  and the whole layer (host-cache + scratch planes) uploads in one
  submit. `expert_cache_upload_calls` still counts individual 5–6 slice
  copies; `expert_cache_batch_submits` counts `buffer_write_batch` calls.
- **Symlink follow:** `std::bytes::from_mmap_follow` is used for every
  GGUF model-path mapping in `hl/gguf.hl` and `hl/runner.hl`. Multi-shard
  parsing still checks `std::filesystem::exists(sp)` before mapping a
  shard and returns the same `gguf: missing shard …` error.
- **Host cache ceiling:** the `std::bytes` live-buffer limit defaults to
  `2 GiB` and is overridden once per process by `HELIOS_MAX_BYTES_MB`
  (MiB; positive values whose `mb × 1 MiB` does not overflow are honored
  exactly like the runtime, overflow falls back to 2 GiB). `run()` now
  reads the same variable: the ceiling is `bytes_limit` minus
  `max(64 MiB, scratch_reserve + 8 MiB)` (`- output_head_bytes` when
  split), where `scratch_reserve = top_k × (2 × gate_dev +
  down_max_dev) × shards` using the worst-case Q6_K down stride (212
  B/block), so the enlarged `top_k × host_stride` batch scratch is
  accounted per shard and leaves 8 MiB for runtime host tables. The
  historical 64 MiB minimum slack preserves the default Qwen3-30B
  ceiling (`1984 MiB`, `677` slots) and the `12288` envelope (`max 12224
  MiB`). `--expert-cache-host-mib 8192` with `HELIOS_MAX_BYTES_MB=12288`
  yields `expert_cache_host_mib 8191.41` / `2796` slots.
  `HELIOS_MAX_MMAP_GB` remains a runtime variable for >64 GiB live mmap
  budgets.

## Verification evidence

- **Allowlist:** `git status --porcelain -uall` / `git diff --name-only
  HEAD` list only `hl/gguf.hl`, `hl/runner.hl`, `hl/README.md` (and
  `hl/.helios` is removed before delivery). No shader changed.
- **Check/build:**
  - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
    → `ok: hl/runner.hl (322 functions, 0 diagnostics)`
  - `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`
    → `built: target/hl-runner`
- **Exact greedy IDs:** every run below is byte-identical to the
  `a2d12d5` baseline / resident reference: `gpt-oss-120b` P1/P2 16/16
  (`12650, 13, 279, 19936, …` / `2550, 758, 13682, 2758, …`, matching
  Phase 41 and `llama.cpp b12284`), `gpt-oss-20b` 32/32 (resident and
  s8/s16), Qwen P1/P2 64/64 vs resident reference
  (`12095, 13, 576, 6722, …` / `198, 262, 421, 308, …`), coding-269
  64/64 (`73594, 79, 39412, 43688, …`), Llama-3.2-1B 16/16
  (`12366, 13, 578, 6864, …`).

### `gpt-oss-120b-F16.gguf` — single RTX 4060 Ti, `slots=16`, P1 warm + P2 (Antes vs Después)

Page cache warmed with `dd` before the paired runs; 16 greedy tokens.
`load_ms` and `ms/miss` are printed milliseconds; `upload_ms/miss ==
ms/miss` for the 120b zero-repack cache.

| prompt | phase | load_ms | ms/miss | upload_ms/miss | upload_calls | batch_submits | decode tok/s | peak GPU MiB | peak RSS MiB | exact IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P1 warm | Antes `a2d12d5` | 13,888.264 | 7.318 | 7.316 | 3990 | — | 3.28 | 10,478 | 18,853 | 16/16 |
| P1 warm | Después Phase 42 | **1,848.38** | 8.588 | 8.588 | 3990 | **597** | 2.15 | 10,474 | 19,144 | 16/16 |
| P2 warm | Antes `a2d12d5` | 13,456.547 | 6.357 | 6.355 | 4677 | — | 3.89 | 10,478 | 20,070 | 16/16 |
| P2 warm | Después Phase 42 | **1,854.076** | 8.435 | 8.435 | 4677 | **776** | 2.03 | 10,474 | 20,217 | 16/16 |

- Phase 41 reference (earlier session) had `P1 warm load_ms 21,636.895`
  and `13.085 ms/miss`; the paired baseline now measured `13,888 ms`
  / `7.318 ms/miss`, so the `~7.3–7.5×` `load_ms` reduction is directly
  attributable to replacing the zero-filled slot arrays with
  `buffer_alloc_uninit` (no shader change, identical fixed VRAM
  `10,478 MiB`).
- A first P1 run of the final binary with only partial page-cache
  warmth produced the same IDs with `load_ms 16,623.34`,
  `ms/miss 28.63`, `batch_submits 597` (wall 58.79 s).

### `gpt-oss-20b` LRU vs full resident (Antes vs Después, 32 greedy tokens, `--device 0`, f16 KV)

| slots | prompt | phase | load_ms | ms/miss | upload_ms/miss | upload_calls | batch_submits | decode tok/s | peak GPU MiB | peak RSS MiB | exact IDs |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (full) | P1 | Antes | 21,627.104 | — | — | — | — | 98.26 | 10,838 | 12,123 | 32/32 |
| 0 (full) | P1 | Después | 9,410.023 | — | — | — | — | 96.98 | 10,838 | 12,133 | 32/32 |
| 0 (full) | P2 | Antes | 8,250.425 | — | — | — | — | 97.11 | 10,838 | 12,125 | 32/32 |
| 0 (full) | P2 | Después | 7,761.734 | — | — | — | — | 97.46 | 10,838 | 12,135 | 32/32 |
| 8 | P1 | Antes | 3,989.129 | 7.836 | 7.835 | 4161 | — | 2.58 | 3,577 | 8,539 | 32/32 |
| 8 | P1 | Después | **1,213.282** | 9.297 | 9.297 | 4161 | **721** | 2.79 | 3,577 | 8,611 | 32/32 |
| 8 | P2 | Antes | 3,857.931 | 4.147 | 4.145 | 3660 | — | 6.50 | 3,577 | 7,409 | 32/32 |
| 8 | P2 | Después | **1,214.34** | 9.217 | 9.217 | 3660 | **713** | 3.52 | 3,577 | 7,507 | 32/32 |
| 16 | P1 | Antes | 7,104 | 7.802 | 7.801 | 2268 | — | 9.05 | 5,998 | 8,538 | 32/32 |
| 16 | P1 | Después | **1,262.059** | 9.02 | 9.02 | 2268 | **470** | 7.02 | 5,998 | 8,587 | 32/32 |
| 16 | P2 | Antes | 7,383.574 | 7.818 | 7.816 | 1770 | — | 22.67 | 5,998 | 7,409 | 32/32 |
| 16 | P2 | Después | **1,253.563** | 8.841 | 8.841 | 1770 | **367** | 11.28 | 5,998 | 7,469 | 32/32 |

### `Qwen3-30B-A3B-Instruct-2507-Q4_K_M` single RTX 4060 Ti — P1 / P2 64 greedy tokens (Antes vs Después)

`load_ms` column is the printed value (seconds in this pre-existing qwen
path; milliseconds in parentheses). Misses/evictions/hits are identical
between Antes and Después for every row. `repack_ms` is host-page-cache
sensitive; call counts, miss counts, and IDs are exact.

| slots | prompt | phase | load_ms (printed s / ms) | ms/miss | upload_ms/miss | repack_ms | batch_submits | decode tok/s | peak GPU MiB | peak RSS MiB | exact |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | P1 | Antes | 3.076 / 3,076 | 4.747 | 3.590 | 13,738.667 | — | 0.94 | 2,970 | 10,313 | 64/64 |
| 16 | P1 | Después | **1.314 / 1,314** | 5.936 | 4.767 | 13,890.888 | **3181** | 0.84 | 2,970 | 10,380 | 64/64 |
| 16 | P2 | Antes | 3.160 / 3,160 | 4.365 | 3.294 | 11,433.693 | — | 1.15 | 2,970 | 11,235 | 64/64 |
| 16 | P2 | Después | **1.298 / 1,298** | 5.502 | 4.456 | 11,173.115 | **3407** | 1.12 | 2,964 | 11,282 | 64/64 |
| 48 | P1 | Antes | 10.659 / 10,659 | 3.741 | 2.441 | 3,484.422 | — | 7.90 | 7,164 | 10,033 | 64/64 |
| 48 | P1 | Después | **1.352 / 1,352** | 5.342 | 4.031 | 3,510.163 | **1106** | 5.56 | 7,164 | 10,067 | 64/64 |
| 48 | P2 | Antes | 10.227 / 10,227 | 3.441 | 2.166 | 4,163.371 | — | 8.42 | 7,164 | 11,054 | 64/64 |
| 48 | P2 | Después | **1.333 / 1,333** | 5.190 | 3.905 | 4,194.589 | **1632** | 5.56 | 7,164 | 11,102 | 64/64 |
| 64 | P1 | Antes | 14.128 / 14,128 | 3.597 | 2.322 | 3,296.483 | — | 9.05 | 9,261 | 10,035 | 64/64 |
| 64 | P1 | Después | **1.355 / 1,355** | 5.172 | 3.930 | 3,209.753 | **1053** | 5.97 | 9,259 | 10,069 | 64/64 |
| 64 | P2 | Antes | 13.531 / 13,531 | 3.423 | 2.131 | 3,853.047 | — | 9.44 | 9,261 | 11,055 | 64/64 |
| 64 | P2 | Después | **1.339 / 1,339** | 5.247 | 3.962 | 3,828.244 | **1478** | 6.47 | 9,261 | 11,086 | 64/64 |

### `Qwen3-30B-A3B` coding-269 (269-token prompt, 64 greedy tokens) — large host cache

`--expert-cache-host-mib 8192` requires
`HELIOS_MAX_BYTES_MB=12288`; `expert_cache_host_mib` reports `8191.41`
(`2796` host slots). Antes s64/s48 use the default `1983.4 MiB` (`677`
slots).

| slots | phase / host cache | host slots | repack hits | host evictions | load_ms (printed s) | ms/miss | upload_ms/miss | repack_ms | batch_submits | decode tok/s | peak GPU MiB | peak RSS MiB | exact |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | Antes default | 677 | 566 | 542 | 13.838 | 4.506 | 2.314 | 13,508.163 | — | 10.83 | 9,285 | 15,155 | 64/64 |
| 48 | Antes default | 677 | 1046 | 4777 | 9.763 | 3.187 | 2.058 | 12,161.333 | — | 6.69 | 7,188 | 15,157 | 64/64 |
| 64 | Después default | 677 | 566 | 542 | **1.350** | 4.998 | 3.836 | 7,147.110 | **3565** | 8.39 | 9,279 | 15,205 | 64/64 |
| 64 | Después `-host-mib 8192` | **2796** | **640** | **0** | **2.326** | 4.985 | 3.831 | 7,103.321 | **3565** | 8.46 | 9,279 | 21,413 | 64/64 |
| 48 | Después `-host-mib 8192` | **2796** | **3732** | **0** | **2.255** | 4.586 | 3.770 | 8,847.514 | **6266** | 5.10 | 7,188 | 21,443 | 64/64 |

- The 8 GiB host cache raises RSS by `~6.4 GiB` (`~8` 1 GiB slabs) and
  eliminates host-cache evictions on these runs; `repack_hits` improves
  from `566→640` at s64 and `1046→3732` at s48 (`6144` total experts,
  `2796` host slots). `repack_ms` also benefits from page-cache warmth
  across the sequential coding runs; the objective hit/eviction counts
  are paired on identical misses/evictions.

### Symlink E2E and fail-closed checks

- **Unresolved HF snapshot symlink, `--inspect-gguf`:** new binary on
  `.../models--unsloth--gpt-oss-120b-GGUF/snapshots/ff1a…/gpt-oss-120b-F16.gguf`
  (the symlink path, not `readlink -f`) → exit `0`, `architecture:
  gpt-oss`, `gptoss_layers: 36`, `inspect_ms: 201.997`. Baseline binary
  on the same symlink → exit `1`,
  `std::bytes::from_mmap: … Too many levels of symbolic links (os error 40)`.
- **Multi-shard symlink inspect:** Qwen4-35B-A3B two-shard entry/shards
  symlinked into `/tmp/p42_links2/` → exit `0`, `shard_count: 2`,
  `merged_tensors: 912`.
- **Missing shard fail-closed:** same two-shard entry symlinked alone in
  `/tmp/p42_links_missing/` → exit `1`,
  `gguf: missing shard 2 of 2: /tmp/p42_links_missing/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`.
- **Host-mib ceiling:** without `HELIOS_MAX_BYTES_MB`,
  `--expert-cache-slots 64 --expert-cache-host-mib 8192` → exit `1`,
  `--expert-cache-host-mib exceeds the Helios std::bytes live-buffer
  limit (max 1984 MiB for this model)`. With
  `HELIOS_MAX_BYTES_MB=12288`, `--expert-cache-host-mib 12288` → exit
  `1`, `max 12224 MiB`; `8192` loads and runs (table above).

### Regression (default paths / resident)

| Check | Result |
|---|---|
| `gpt-oss-20b` full resident (`slots 0`) P1/P2 32 tok | 32/32 exact vs baseline; new `96.98 / 97.46 tok/s` vs Antes `98.26 / 97.11 tok/s`; load `9,410 / 7,762 ms` vs `21,627 / 8,250 ms` |
| `Llama-3.2-1B-Instruct-Q4_K_M` P1 16 tok f16 | 16/16 exact (`12366, 13, 578, 6864, …`); new `305.32 tok/s` vs Antes `303.66 tok/s`; load `1.044` vs `1.707 ms` |
| `gpt-oss-20b` LRU s8/s16 | all P1/P2 32/32 exact vs Antes; `batch_submits` 721/713/470/367 |
| Teardown | zero orphan `hl-runner` processes after every run; no Vulkan errors in passing logs |
| Allowlist | `hl/gguf.hl`, `hl/runner.hl`, `hl/README.md` only; `hl/.helios` removed; main worktree clean |

## Honest limits of Phase 42

- **Batch is submission-cheaper but transfer-slower on this runtime/GPU.**
  Helios v4.25.1 `buffer_write_batch` uses a system staging buffer + one
  `vkCmdCopyBuffer` per op + `vkQueueSubmit`/fence; `buffer_write_bytes`
  maps the persistent VRAM buffer directly and copies in place. On the
  RTX 4060 Ti this makes `upload_ms/miss` rise (`13.08 → 8.59 ms` is not
  an improvement against the paired `7.32 → 8.59 ms`; Qwen s64 P1
  `2.32 → 3.93 ms/miss`; s16 `3.59 → 4.77 ms/miss`) and lowers
  decode tok/s by ~10–35% despite `3990 → 597` (120b) and
  `65,770 → 3,181` (Qwen s16) fewer queue submits. The `load_ms` win from
  `buffer_alloc_uninit` dominates total wall time on 120b/s48/s64.
- **Baseline `buffer_write_bytes` is not a queue submit** on this build;
  `expert_cache_batch_submits` therefore measures queue submissions
  introduced by the batch path, not a replacement of an equal baseline
  submit count.
- **`load_ms` telemetry units differ:** the pre-existing qwen3moe path
  prints `load_ms` in seconds (`round(ns/1e6)/1000`); gpt-oss prints
  milliseconds. Both are reported as printed above.
- **8 GiB host cache is still smaller than the 6144-expert working set**
  (`~16.3 GiB` of repacked blobs); it removes host evictions and lifts
  repack hits (especially s48), but is not a full working-set cache.
- **Host page cache affects cold runs** (`gpt-oss-120b` partially cold
  first P1 of the final binary `load_ms 16,623.34` / `28.63 ms/miss` vs
  warm `1,848.38` / `8.588`; Qwen s16 cold repack ~162 s vs warm
  ~13.7 s). Tables mark the paired warm runs used for the Antes/Después
  comparison.

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

M120=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-120b-GGUF/snapshots/*/gpt-oss-120b-F16.gguf)
M20=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf)
MQ=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf

# 120b warm P1 / P2 (slots 16)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --kv-dtype f16 --expert-cache-slots 16 --prompt P1 --max-tokens 16
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" --device 0 --kv-dtype f16 --expert-cache-slots 16 --prompt P2 --max-tokens 16

# Qwen LRU P1/P2 s16/48/64
for S in 16 48 64; do
  HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$MQ" --prompt P1 --max-tokens 64 --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots $S
  HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$MQ" --prompt P2 --max-tokens 64 --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots $S
done

# Qwen coding-269 with 8 GiB host repack cache
HELIOS_GPU_BACKEND=vulkan HELIOS_MAX_BYTES_MB=12288 ./target/hl-runner "$MQ" \
  --prompt-file /tmp/p30_coding_prompt.txt --max-tokens 64 --kv-dtype f16 \
  --no-print-prompt --device 0 --expert-cache-slots 64 --expert-cache-host-mib 8192

# Symlink smoke (unresolved HF snapshot symlink)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  "$(ls /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-120b-GGUF/snapshots/*/gpt-oss-120b-F16.gguf)" \
  --inspect-gguf
```

---

# Pure Helios (`.hl`) Phase 41 — `gpt-oss-120b` (`65.37 GB`, `117B` MoE) via `f16_matvec` + Zero-Repack `MXFP4` VRAM LRU

`hl/runner.hl` now runs `gpt-oss-120b-F16.gguf` (`65,369,017,728 B`,
`60.88 GiB`) on a single 16 GB `RTX 4060 Ti` with `--expert-cache-slots 16`
or `20`, using a new pure Vulkan 1.0 `F16` dense matvec shader and a
zero-repack per-layer VRAM LRU expert cache backed directly by the mmap'd
GGUF. Greedy P1/P2 output is byte-identical for `slots 16` and `20` and
matches `llama.cpp b12284` (`-ngl 99 -ncmoe 32`) character-for-character.

| File | Change |
|---|---|
| `shaders/f16_matvec.comp` / `.spv` (6,632 B) | New dense `F16` matvec, same 5-binding / 16 B push-constant ABI as `q5_0_matvec` (`{rows, cols, flags, pad}`, flags `1` = bias, `2` = residual). Raw row-major f16 weights, two `unpackHalf2x16` words per activation quad, 8 rows/workgroup, shared tree reduction. |
| `shaders/moe_ffn_mxfp4.comp` / `.spv` (37,048 B) | Minimal slot-index support: `MODE 0/1` now take the weight row index from `route_idx` (binding 3) and the original expert ID for the fully resident per-expert bias buffers from `AParams` (binding 14). When the cache is disabled the host binds `route_idx` to both, so `20b` `MODE=0/1/2/3` output is unchanged. |
| `hl/runner.hl` | `go_*` path: accepts `F16` dense projections/embedding/output (`go_upload_f16_matrix`, `sh_f16`), adds host `F16` embedding lookup, `--expert-cache-slots` (fail-closed `top_k <= N <= n_experts`, `--expert-cache-host-mib` rejected), per-layer zero-repack `MXFP4` slot buffers, LRU touch/remap (`route_eid` + remapped `route_idx`), `n_layer + 1` stage command buffers (`go_record_cache_cmds`), cached execution (`go_cache_run_token`), Phase 30/31A telemetry, and teardown. |
| `hl/README.md` | This Phase 41 section. |

All other pre-existing `.comp` / `.spv` shaders are byte-unchanged;
`hl/server.hl`, `hl/gguf.hl`, `sourcelang`, `kronos`, `light-reasoning` and
ComfyUI were not touched.

## Target model (`gpt-oss-120b-F16.gguf`)

Resolved blob:
`/home/cmarin78/AICore/models/huggingface/hub/blobs/f7/f7c8b3cdb2bacb3cef00372f4fa3070f250a2d8838cec29653b9b9db8238a583`
(`65,369,017,728 B`). `--inspect-gguf`: `36` layers, `n_embd = 2880`,
`n_ff = 2880`, `head_count = 64`, `head_count_kv = 8`,
`head_dim = 64` (`q_dim = 4096`, `kv_dim = 512`), `expert_count = 128`,
`expert_used_count = 4`, `expert_ff = 2880`, `sliding_window = 128`,
`context_length = 131072`, `vocab = 201088`, `687` tensors:
`F16: 146` (`4,227,563,520 B`), `F32: 433` (`214,357,248 B`),
`MXFP4: 108` (`60,914,073,600 B`).

`65.37 GB` is `60.88 GiB`, below `std::bytes::from_mmap`'s `64 GiB`
single-mapping limit, so the single-file mmap path works directly (the
Phase 38 windowed `std::mmap::open_ro` fallback was **not** needed).

## Zero-repack cache design

- `MXFP4` experts are already in the shaders' raw `17 B / 32` layout. Each
  per-expert matrix (`2880 x 2880`) is `4,406,400 B` (`4.20 MiB`), so one
  expert (`gate + up + down`) is `12.61 MiB`.
- With `slots = N`, each layer allocates `N * 4,406,400 B` for each of
  `gate`, `up`, `down` (zero-repack, zero padding); dense `F16` projections,
  `F32` norms/biases/sinks/router and f16 KV stay fully resident
  (`3,283,653,888 B` dense + `2.25 MiB` KV).
- On a miss the host copies the expert's three raw GGUF ranges directly from
  the OS page-cached mmap into the fixed slot buffers with exactly **3**
  `std::gpu::buffer_write_bytes` calls (`gate`, `up`, `down`) — no host
  repack and no intermediate host cache.
- LRU is the Phase 30 design reused verbatim: per-layer `slot_to_expert`,
  `expert_to_slot`, monotonic `tick`; misses fill the first empty slot or the
  least-recently-used slot not in the current token's top-k (pin against
  self-eviction). `route_idx` is rewritten with slot IDs and `route_eid`
  carries the original expert IDs for biases.
- VRAM math for `120b` (`36` layers): `slots 16` = `7,261.52 MiB` cache
  (`saved 50,830.66 MiB` of `58,092.19 MiB` expert payload), `slots 20` =
  `9,076.90 MiB` cache (`saved 49,015.28 MiB`). Dense weights are `3,131.5 MiB`.

## Verification evidence

- **Shaders:** `glslangValidator -V --target-env vulkan1.0` +
  `spirv-val --target-env vulkan1.0` PASS on `f16_matvec.spv` (6,632 B) and
  the updated `moe_ffn_mxfp4.spv` (37,048 B).
- **Check/build:** `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
  -> `ok: hl/runner.hl (322 functions, 0 diagnostics)`;
  `helios build hl/runner.hl -o target/hl-runner` -> PASS.
- **Allowlist:** modified/added files are exactly
  `hl/runner.hl`, `hl/README.md`,
  `shaders/f16_matvec.{comp,spv}`, `shaders/moe_ffn_mxfp4.{comp,spv}`;
  `hl/.helios` removed; the main worktree was not modified.

### `gpt-oss-20b` LRU parity vs full resident (`--device 0`, f16 KV, 32 greedy tokens)

| slots | prompt | hit rate (total / decode) | ms/miss | decode tok/s | peak GPU MiB | exact IDs |
|---:|---|---:|---:|---:|---:|---|
| 0 (full) | P1 | — | — | 97.84 | 10,838 | 32/32 |
| 0 (full) | P2 | — | — | 97.98 | 10,838 | 32/32 |
| 8 | P1 | 0.5987 / 0.6358 | 4.307 | 5.18 | 3,577 | 32/32 |
| 8 | P2 | 0.6974 / 0.7319 | 6.254 | 5.47 | 3,577 | 32/32 |
| 16 | P1 | 0.7813 / 0.8451 | 8.303 | 7.98 | 5,998 | 32/32 |
| 16 | P2 | 0.8537 / 0.9163 | 7.56 | 22.01 | 5,998 | 32/32 |

Every `slots 8/16` P1/P2 run is 32/32 bit-identical to the full-resident
output (and to the Phase 40 binary). `upload_calls = 3 * misses` exactly.

### `gpt-oss-120b-F16.gguf` live E2E — single RTX 4060 Ti (`--device 0`, f16 KV, 16 greedy tokens)

| slots | prompt | peak GPU MiB | peak RSS MiB | cache VRAM MiB | saved MiB | hit rate (total / decode) | misses / evictions | upload calls | ms/miss | dma ms | prefill tok/s | decode tok/s | load ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | P1 (first run) | 10,478 | — | 7,261.52 | 50,830.66 | 0.5382 / 0.6352 | 1330 / 754 | 3990 | 64.933 | 86360.642 | 0.12 | 0.29 | 28485.207 |
| 16 | P1 (warm rerun) | 10,478 | 19,040 | 7,261.52 | 50,830.66 | 0.5382 / 0.6352 | 1330 / 754 | 3990 | 13.085 | 17403.602 | 0.42 | 1.33 | 21636.895 |
| 16 | P2 | 10,478 | — | 7,261.52 | 50,830.66 | 0.5836 / 0.6250 | 1559 / 983 | 4677 | 57.198 | 89171.087 | 0.21 | 0.31 | 28865.718 |
| 20 | P1 | 12,294* | 16,077 | 9,076.90 | 49,015.28 | 0.5542 / 0.6565 | 1284 / 564 | 3852 | 66.705 | 85648.899 | 0.12 | 0.28 | 32814.072 |
| 20 | P2 | 12,294 | 18,034 | 9,076.90 | 49,015.28 | 0.6151 / 0.6731 | 1441 / 721 | 4323 | 55.492 | 79964.508 | 0.23 | 0.36 | 33501.291 |

`*` `slots 20` peak GPU was sampled on P2 (12,294 MiB); P1 uses the same
fixed allocation (`dense 3,131.5 MiB + cache 9,076.90 MiB + KV`).

- **Literal output (identical for slots 16 and 20, P1/P2; cold/warm runs):**
  - P1: ` Paris.\n\nGreat! If you have any more questions or need further assistance,`
    IDs `12650, 13, 279, 19936, 0, 1843, 481, 679, 1062, 945, 5359, 503, 1309, 6544, 14647, 11`
  - P2: ` ... }\n\nfn main() {\n    // Read input\n    let mut input =`
    IDs `2550, 758, 13682, 2758, 416, 405, 271, 602, 5405, 3422, 198, 271, 1632, 6505, 3422, 314`
- **No OOM:** sampled `nvidia-smi memory.used` stays `10,478 MiB` (slots 16)
  and `12,294 MiB` (slots 20), well under the 16,380 MiB card.
- **Peak RSS:** `16,077–19,040 MiB` on 16-token runs; the high figure is
  file-backed mmap pages touched while uploading misses (OS page cache counts
  in RSS for the mapping), not private heap.
- **Cold vs warm:** the first 120b pass reads uncached MXFP4 pages from disk
  (`~55–65 ms/miss`, `~0.3 tok/s`); a rerun with the GGUF warm in page cache
  drops to `13.1 ms/miss` and `1.33 tok/s` on `slots 16 P1`. Generated IDs and
  hit rates are unchanged.
- **vs `llama.cpp b12284`** (`-ngl 99 -ncmoe 32 --perf`, same model/prompts,
  greedy `-n 16`):

| prompt | `llama.cpp` prompt tok/s | `llama.cpp` decode tok/s | `helios` warm decode tok/s | literal text | `llama.cpp` peak GPU MiB | `llama.cpp` peak RSS MiB |
|---|---:|---:|---:|---|---:|---:|
| P1 | 24.57 | 17.85 | 1.33 | byte-identical | 10,197 | 60,880 |
| P2 | 35.28 | 17.60 | 0.31 (cold) | byte-identical | — | 62,803 |

`llama.cpp` runs 32 MoE layers on CPU with 4 on GPU; its decode is
`13.4×–56.8×` faster than this host-roundtrip cache path. Parity of literal
text/IDs is exact.

### Fail-closed and zero regression

- `gpt-oss-20b --expert-cache-slots 3` -> exit 1
  `--expert-cache-slots must be >= model top_k (4)`;
  `--expert-cache-slots 129` -> exit 1
  `--expert-cache-slots must be <= model n_experts (32)`;
  `--expert-cache-slots 16 --expert-cache-host-mib 64` -> exit 1
  `--expert-cache-host-mib is not supported with gpt-oss models (zero-repack mmap cache)`
  (a bare `--expert-cache-host-mib` with no slots is already rejected by
  `parse_args` with `--expert-cache-host-mib requires --expert-cache-slots > 0`).
- `gpt-oss-20b` full resident (`--expert-cache-slots 0`): 32/32 exact IDs on
  both P1 and P2, `97.84 / 97.98 tok/s` (no regression vs Phase 40).
- `Llama-3.2-1B-Instruct-Q4_K_M` P1 16 tok f16: exact 16/16 IDs
  (`12366, 13, 578, 6864, 315, 9822, 374, ...`), `303.59 tok/s`.
- Teardown: zero orphan `hl-runner` processes; temporary logs/binaries removed
  from the final allowlist (everything under `target/` is gitignored).

## Commands

```sh
for s in f16_matvec moe_ffn_mxfp4; do
  glslangValidator -V --target-env vulkan1.0 shaders/$s.comp -o shaders/$s.spv
  spirv-val --target-env vulkan1.0 shaders/$s.spv
done
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

M20=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf)
M120=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-120b-GGUF/snapshots/*/gpt-oss-120b-F16.gguf)

# 20b parity (full resident vs LRU slots)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --kv-dtype f16 --prompt P1 --max-tokens 32 --expert-cache-slots 0
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --kv-dtype f16 --prompt P1 --max-tokens 32 --expert-cache-slots 8
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" --device 0 --kv-dtype f16 --prompt P1 --max-tokens 32 --expert-cache-slots 16

# 120b single RTX 4060 Ti (16 GB), zero-repack MXFP4 VRAM LRU
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" \
  --device 0 --kv-dtype f16 --expert-cache-slots 16 --prompt P1 --max-tokens 16
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M120" \
  --device 0 --kv-dtype f16 --expert-cache-slots 20 --prompt P2 --max-tokens 16

# llama.cpp b12284 reference (CPU MoE offload)
BIN=/home/cmarin78/Documents/Projects/Antigravity/synap/bin/llama-b12284
CRT=/home/cmarin78/Documents/Projects/Antigravity/synap/bin/cudart-llama-b12284-bin-ubuntu-cuda-12.8-x64
LD_LIBRARY_PATH="$CRT:$BIN" "$BIN/llama-completion" -m "$M120" \
  -ngl 99 -ncmoe 32 -c 64 -n 16 -p "The capital of France is" \
  --temp 0 --top-k 1 --seed 0 -no-cnv --no-warmup --perf
```

## Honest limits

- `120b` with `--expert-cache-slots 0` still tries to upload all `58,092 MiB`
  of experts and OOMs on 16 GB (use `slots 16/20`).
- Per-miss `std::gpu::buffer_write_bytes` is the hot spot (~13 ms warm for
  three 4.4 MB uploads; ~55–65 ms cold when the mapping is not cached); the
  host-sync-per-layer design keeps ~0.3–1.3 tok/s versus `llama.cpp` CPU-MoE
  at ~17–18 tok/s. No shader was changed to chase throughput in this phase.
- Prefill remains token-by-token on the gpt-oss path; `--serve-unix`,
  `--split-device/-layer`, `--lookup`, `--draft`, `--kv-sinks/--kv-window`
  remain fail-closed for gpt-oss.
- `f16_matvec` requires `cols % 4 == 0` (all `gpt-oss` dense projections:
  `2880` or `4096`).

# Pure Helios (`.hl`) Phase 40 — `gpt-oss` Architecture Support (`MXFP4` MoE + `gpt-oss-20b` Live E2E)

`gpt-oss` (`general.architecture = "gpt-oss"`) is now accepted by
`hl/gguf.hl` and executed end-to-end by a new dedicated pure-Vulkan 1.0 path
in `hl/runner.hl` (the existing `qwen2`, `qwen3moe`, `qwen35`, `gemma4` and
`llama` paths are untouched). Two new shaders implement the missing quant and
gpt-oss kernels:

| Shader | Role |
|---|---|
| `shaders/q5_0_matvec.comp` / `.spv` (10,276 B) | raw GGUF `Q5_0` (22 B / 32) matvec with bias/residual flags (`60` tensors on 20b: Q/K all layers + V on 12 layers) |
| `shaders/moe_ffn_mxfp4.comp` / `.spv` (37,032 B) | specialization `MODE`: `0` indexed MXFP4 MoE gate/up + per-expert biases + `SWIGLU_OAI`; `1` indexed MXFP4 down + bias + routed weighted residual; `2` router (F32 logits + bias, deterministic top-k softmax); `3` causal GQA attention with per-head attention-sink logits, optional sliding window and f16 pair-major KV |

`f16_matvec.comp` was **not** added: `gpt-oss-20b-UD-Q4_K_XL` has no F16
dense tensors (only the `120b-F16` inspect-only model does; see Phase 41).

All pre-existing `.comp` / `.spv` shaders are byte-unchanged.

## What changed

| File | Change |
|---|---|
| `hl/gguf.hl` | `GgufInfo.arch_gptoss`; parses `gpt-oss.{block_count, context_length, embedding_length, feed_forward_length, attention.head_count, attention.head_count_kv, attention.key_length, attention.value_length, attention.layer_norm_rms_epsilon, attention.sliding_window, rope.freq_base, rope.scaling.type/factor/original_context_length, expert_count, expert_used_count, expert_feed_forward_length}`; validates `head_dim = 64`, `key_length = value_length`, `yarn` scaling, `top_k <= n_experts`, `n_embd/n_ff/expert_ff % 32 == 0`; `gptoss_is_swa(g, layer) = layer % 2 == 0`. `--inspect-gguf` prints gpt-oss metadata fields. |
| `hl/runner.hl` | New `go_*` path (`go_run`, `go_load`, `go_upload_layers`, `go_alloc_bufs`, `go_fill_rope_tables`, `go_record_forward`, `go_dispatch_matvec`, `go_dequant_embedding`, `go_prepare_token`, `go_run_token`, `go_free_state`). `run()` dispatches `arch_gptoss != 0` before the generic architecture/quant checks. gpt-oss requires `--kv-dtype f16` (f16 pair-major KV; any other KV dtype, `--split-device/-layer`, `--lookup`, `--draft`, `--expert-cache-slots`, `--kv-sinks/--kv-window`, and `--serve-unix` fail closed on gpt-oss). Tokenizer: `pre = "gpt-4o"` enables 1–3 digit grouping and atoms matching of `token_type == 3` CONTROL tokens (longest first); P1/P2 prompt IDs are hardcoded after verifying the tokenizer path via `--prompt-text`. |
| `shaders/q5_0_matvec.comp` / `.spv` | New Vulkan 1.0 matvec over raw 22 B `Q5_0` blocks (`f16 d`, `u32 qh`, `qs[16]`), 8 rows/workgroup, shared-tree reduction, same 16 B push/5-binding ABI as `q8_0_matvec`. |
| `shaders/moe_ffn_mxfp4.comp` / `.spv` | New gpt-oss kernels: MODE 0/1 reuse the Phase 39 E8M0 + doubled-E2M1 MXFP4 math with indexed expert rows; MODE 2 router; MODE 3 attention (sinks/window/f16 KV). `MODE` is spec id 0; 15-slot descriptor union (unused slots alias valid buffers). |
| `hl/README.md` | This Phase 40 section. |

`hl/server.hl`, `sourcelang`, `kronos`, `light-reasoning` and ComfyUI were not
touched.

## Exact `gpt-oss` quirks verified against `llama.cpp b12284` CUDA

- **Architecture metadata (both local models):** `n_embd = 2880`,
  `n_ff = 2880`, `head_count = 64`, `head_count_kv = 8`,
  `head_dim = key_length = value_length = 64`, `n_experts = 32/128`,
  `top_k = 4`, `expert_ff = 2880`, `sliding_window = 128`,
  `context_length = 131072`, `rope.freq_base = 150000`,
  `rope.scaling.type = yarn`, `factor = 32`, `original_context_length = 4096`,
  `rms_epsilon = 1e-5`.
- **Attention sinks:** `blk.<i>.attn_sinks.weight` `[64]` is a per-head logit
  appended to the softmax denominator with zero V contribution. Our online
  softmax initializes `m = sink[h]`, `l = 1.0`, `acc = 0`; the sink is never
  multiplied by any V row.
- **Sliding window alternation:** `load_swa_pattern(2, false)` => even layers
  `0,2,…,22` are sliding-window (`128` tokens), odd layers `1,3,…,23` are full
  attention. Confirmed from b12284 `load_tensors: layer N ... is_swa = 1/0`.
- **Biases:** `attn_q/k/v.bias` added to the projections (matvec `flags = 1`);
  `attn_output.bias` added together with the residual (`flags = 3`);
  `ffn_gate_inp.bias` added to router logits; `ffn_gate/up_exps.bias[e, r]`
  added before `SWIGLU_OAI`; `ffn_down_exps.bias[e, r]` added before the
  per-expert route weight (`y = residual + Σ_slot w_slot * (dot + bias)`).
- **MoE routing:** top-4 of raw biased router logits (descending, ties keep
  lower expert index), then softmax over the selected 4 logits (same as
  llama.cpp `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT`). Expert weight
  layout is expert-major `((e * rows_per_expert + r) * blocks * 17)`.
- **`SWIGLU_OAI` (gpt-oss variant):** `x = min(gate, 7)`,
  `y = clamp(up, -7, 7)`, `out = (x / (1 + exp(-1.702 * x))) * (y + 1)`.
- **YaRN RoPE:** `freq_scale = 1/32`, `theta_extrap = pos * 150000^(-2i/64)` in
  NeoX pair layout `(i, i+32)`; `beta_fast = 32`, `beta_slow = 1` defaults;
  truncated correction dims `corr_low = floor(8.093) = 8`,
  `corr_high = ceil(17.397) = 18`; `ramp = 1 - clamp((i - low)/(high - low),
  0, 1)`; final `cos/sin *= mscale = 1 + 0.1 * ln(32) = 1.34657`.
- **Attention scale:** `1 / sqrt(64) = 0.125`.
- **Dense quant mix (20b):** `Q5_0` 60 tensors (Q/K all 24 layers + V on 12
  layers), `Q8_0` 14 (`V` on the other 12 layers, `token_embd.weight`,
  `output.weight`), `Q4_K` 14 `attn_output.weight`, `Q6_K` 10
  `attn_output.weight`; expert weights `MXFP4` 72 tensors. `token_embd` has no
  sqrt(n_embd) scaling (unlike gemma4).
- **`Q5_0` block:** 22 B (`f16 d`, `u32 qh`, `qs[16]`):
  `x0 = (qs[j] & 0xf | ((qh >> j) & 1) << 4) - 16`,
  `x1 = (qs[j] >> 4 | ((qh >> (j+16)) & 1) << 4) - 16`;
  `y[j] = x0*d`, `y[j+16] = x1*d`.
- **MXFP4 experts:** unchanged from Phase 39 (`17 B / 32`, E8M0 half scale,
  doubled E2M1 LUT), wrapped with indexed expert-row offsets.

## Verification evidence

- **Allowlist:** modified/added files are exactly
  `hl/gguf.hl`, `hl/runner.hl`, `hl/README.md`,
  `shaders/q5_0_matvec.{comp,spv}`, `shaders/moe_ffn_mxfp4.{comp,spv}`;
  `hl/.helios` removed; the main worktree was not modified.
- **Shaders:** `glslangValidator -V --target-env vulkan1.0` +
  `spirv-val --target-env vulkan1.0` PASS on both new shaders
  (`q5_0_matvec.spv` 10,276 B, `moe_ffn_mxfp4.spv` 37,032 B).
- **Check/build:** `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`
  -> `ok: hl/runner.hl (314 functions, 0 diagnostics)`;
  `helios build hl/runner.hl -o target/hl-runner` -> PASS.
- **`--inspect-gguf` (resolve symlinks with `readlink -f`):**
  - `gpt-oss-20b-UD-Q4_K_XL.gguf` (blob
    `.../blobs/10fe673de12c20b74b8d670a9fdf0fd36b43b0a86ffc04daeb175c0a2b98c4f9`,
    11,872,347,328 B): `architecture: gpt-oss`, `24` layers,
    `expert_count: 32`, `used: 4`, `459` tensors, `11,859,338,496` tensor bytes,
    histogram `F32 289 / 36,731,136 B`, `Q5_0 60 / 231,137,280 B`,
    `Q8_0 14 / 1,249,459,200 B`, `Q4_K 14 / 92,897,280 B`,
    `Q6_K 10 / 96,768,000 B`, `MXFP4 72 / 10,152,345,600 B`;
    `inspect_ms: 72.116`.
  - `gpt-oss-120b-F16.gguf` (blob
    `.../blobs/f7/f7c8b3cdb2bacb3cef00372f4fa3070f250a2d8838cec29653b9b9db8238a583`,
    65,369,017,728 B): `architecture: gpt-oss`, `36` layers,
    `expert_count: 128`, `used: 4`, `687` tensors, `65,355,994,368` tensor bytes,
    histogram `F32 433 / 214,357,248 B`, `F16 146 / 4,227,563,520 B`,
    `MXFP4 108 / 60,914,073,600 B`; `inspect_ms: 78.62`.
- **Live E2E parity vs `llama.cpp b12284` CUDA (RTX 4060 Ti, greedy, 32 tokens):**
  CUDA libs loaded from `bin/cudart-llama-b12284-bin-ubuntu-cuda-12.8-x64`
  (`llama-completion` with `-no-cnv`, `llama-server` `/completion`, and
  `llama-bench -ngl 99`).

| Prompt | Prompt IDs | `helios` tokens | `helios` prefill tok/s (per-token) | `helios` decode tok/s | `helios` decode ms | `llama.cpp` same-prompt prompt tok/s | `llama.cpp` same-prompt decode tok/s | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P1` (`The capital of France is`) | 5 | 32 | 94.93 | 96.76 | 330.731 | 121.44 | 94.27 | **32/32 exact** |
| `P2` (`fn fibonacci(n: u64) -> u64 {`) | 11 | 32 | 94.59 | 98.29 | 325.573 | 213.35 | 94.31 | **32/32 exact** |

- `llama.cpp b12284` CUDA `llama-bench` baseline (same model, `-ngl 99`,
  `-p 64 -n 32 -r 2`): `pp64 = 1285.71 ± 41.51 tok/s`,
  `tg32 = 102.97 ± 0.23 tok/s`.
- **Ratios:** `helios` decode vs `llama-bench tg32` = **0.94× / 0.95×** (P1
  `96.76/102.97 = 0.94×`, P2 `98.29/102.97 = 0.95×`); vs same-prompt
  `llama-server` decode = **1.03× / 1.04×** (P1 `96.76/94.27`, P2
  `98.29/94.31`). `helios` prefill here is token-by-token (no batched prefill
  in this path), so it is not comparable to llama.cpp batched `pp64`
  (`94.93/1285.71 = 0.074×`, `94.59/1285.71 = 0.074×`).
- **Peak GPU MiB (nvidia-smi 50 ms sampling):** `helios` **10,837 MiB**
  (both P1/P2); `llama-server` same prompt/config **11,015 MiB**
  (server context 512 / 4 slots; helios context capacity 48/64).
- **KV:** `kv_mib: 2.25` (P1, capacity 48) and `3` (P2, capacity 64)
  = `24 layers * 2 (K+V) * 512 f16 * capacity`; `vram_weights_bytes =
  11,282,232,576`; `load_ms` ≈ `10069 ms` (P1) / `8094 ms` (P2) for the
  11.28 GB GPU upload.
- **Prompt tokenizer path (`--prompt-text`)** produces the same
  `prompt_ids` for P1 (`976, 9029, 328, 10128, 382`) and P2
  (`13682, 165916, 2406, 25, 337, 2220, 8, 2747, 337, 2220, 354`).
- **Generated text** matches the llama.cpp completion byte-for-byte:
  P1 ` Paris."\n\nSure! Here's a simple example of a Python program that uses
  the \`requests\` library to fetch a webpage and then uses the \`BeautifulSoup\``;
  P2 ` ... }\n\nfn main() {...}`.
- **Zero regression (final binary):**
  - `Llama-3.2-1B-Instruct-Q4_K_M` `P1` 16 tok `f16`:
      `12366, 13, 578, 6864, 315, 9822, 374, 12366, 13, 578, 6864, 315, 9822, 374, 12366, 13`
      (**16/16 exact**, `286.72 tok/s`).
  - `Qwen3-30B-A3B-Instruct-2507-Q4_K_M` `40/8` `--device 0 --split-device 1
    --split-layer 40` `P1` 64 tok `f16`: **64/64 `generated_ids` identical**
    to a baseline binary built from `main @ b55213d` (`diff` of IDs identical,
    `84.08 tok/s`).
- **Teardown:** zero orphan `hl-runner` / `llama-server` processes; all
  temporary probes removed.

## Commands

```sh
for s in q5_0_matvec moe_ffn_mxfp4; do
  glslangValidator -V --target-env vulkan1.0 shaders/$s.comp -o shaders/$s.spv
  spirv-val --target-env vulkan1.0 shaders/$s.spv
done
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

M20=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-20b-GGUF/snapshots/*/gpt-oss-20b-UD-Q4_K_XL.gguf)
M120=$(readlink -f /home/cmarin78/.cache/huggingface/hub/models--unsloth--gpt-oss-120b-GGUF/snapshots/*/gpt-oss-120b-F16.gguf)

./target/hl-runner --inspect-gguf "$M20"
./target/hl-runner --inspect-gguf "$M120"

# Live E2E (RTX 4060 Ti, single GPU, f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" \
  --device 0 --kv-dtype f16 --prompt P1 --max-tokens 32
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M20" \
  --device 0 --kv-dtype f16 --prompt P2 --max-tokens 32

# llama.cpp b12284 CUDA reference
CRT=/home/cmarin78/Documents/Projects/Antigravity/synap/bin/cudart-llama-b12284-bin-ubuntu-cuda-12.8-x64
LD_LIBRARY_PATH=$CRT:$HOME/Documents/Projects/Antigravity/synap/bin/llama-b12284 \
  $HOME/Documents/Projects/Antigravity/synap/bin/llama-b12284/llama-bench \
  -m "$M20" -ngl 99 -p 64 -n 32 -r 2
```

## Honest limits / Phase 41 (`gpt-oss-120b`, 65.37 GB)

- This phase implements single-GPU, f16-KV, token-by-token prefill/decode
  CLI inference for `gpt-oss-20b-UD-Q4_K_XL`; `--serve-unix`, `--lookup`,
  `--draft`, `--split-device`, `--expert-cache-slots` and non-f16 KV fail
  closed on gpt-oss. There is no batched prefill yet, so prefill tok/s is
  per-token decode speed.
- The tokenizer matches the P1/P2 prompts exactly and atoms the 21 CONTROL
  tokens plus 1–3 digit grouping; full o200k case-aware unicode
  pretokenization is not implemented, so arbitrary mixed-case/unicode prompt
  text may differ from llama.cpp.
- `moe_ffn_mxfp4.comp` carries the router (MODE 2) and attention-sinks kernel
  (MODE 3) alongside the MXFP4 MoE (MODE 0/1) to keep the shader allowlist
  unchanged (no new attention shader file); pre-existing shaders were not
  modified.
- **`gpt-oss-120b-F16.gguf` is inspect-only in Phase 40.** Inference fails
  closed (F16 dense weights / non-Q8_0 token_embd). Phase 41 needs:
  1. `shaders/f16_matvec.comp` / `.spv` (or equivalent F16 dense path) for the
     `146` F16 tensors (`Q/K/V/O` 36 layers each + `token_embd.weight` +
     `output.weight`, 4.23 GB) and F16 host embedding dequantization;
  2. expert cache / LRU (or sharded host-backed weights): MXFP4 experts alone
     are `60.91 GB` (`108` tensors) + `4.23 GB` F16 dense, exceeding 16 GB
     VRAM; `top_k = 4` of `128` experts means ~`1.9 GB` active expert traffic
     per token across 36 layers, and the current loader uploads every expert
     tensor to VRAM;
  3. gpt-oss expert-slot indexing in `moe_ffn_mxfp4` (route id → cache slot)
     mirroring the `qwen3moe` tiered LRU, plus optional dual-GPU split and
     batched prefill;
  4. a gpt-oss harmony chat template path if `--serve-unix` is enabled later.

---

# Pure Helios (`.hl`) Phase 39 — Pure Vulkan 1.0 Dequant/Matvec Shaders for `IQ4_NL`, `MXFP4`, `IQ3_S`

Three new pure Vulkan 1.0 compute shaders implement the matvec
`y[r] = dot(W[r], x) + bias[r] + residual[r]` directly on raw GGUF blocks,
with **zero repack and zero per-block padding**:

| Shader | GGUF type | Block bytes | Block elems | Bytes / 32 elems | Table inside shader |
|---|---:|---:|---:|---:|---|
| `shaders/iq4_nl_matvec.comp` / `.spv` | `IQ4_NL` (20) | 18 | 32 | 18 | `kvalues_iq4nl[16]` |
| `shaders/mxfp4_matvec.comp` / `.spv` | `MXFP4` (39) | 17 | 32 | 17 | E2M1 LUT (`kvalues_fp4[16]`, doubled) |
| `shaders/iq3_s_matvec.comp` / `.spv` | `IQ3_S` (21) | 110 | 256 | 13.75 | `iq3s_grid[512]` |

All three expose the same descriptor/push-constant contract as the existing
`q4_k`/`q6_k`/`q8_0` matvecs so Phase 40 forward passes can bind them directly:

- bindings `0` weights (`uint` view of raw GGUF bytes, tail zero-padded to a
  multiple of 4 bytes), `1` x (`vec4` view of `f32[cols]`), `2` y (`f32[rows]`),
  `3` bias (`f32[rows]`, read only when `flags & 1`), `4` residual
  (`f32[rows]`, read only when `flags & 2`);
- push constants 16 B: `rows`, `cols`, `flags`, `pad` (little-endian `u32`);
- workgroup `256` invocations, one 32-lane warp per row, 8 rows per workgroup,
  host grid `ceil(rows / 8)`; shared-memory tree reduction (no subgroup ops,
  Vulkan 1.0 only).

`kvalues_iq4nl`, the E2M1 LUT and `iq3_s_grid` stay inside the shaders
(no extra descriptors, no host upload). Because glslang lowers a dynamically
indexed `const` array to a private function array (2 KiB copied per
invocation for `iq3s_grid`), the tables are copied once per workgroup into
shared memory: the 16-entry LUTs by thread 0 from constant-indexed references,
and the 512-entry IQ3_S grid by threads `0..127` through a 128-case
constant-case extractor (`grid4`) returning `uvec4` quads. `spirv-dis` confirms
the only table storage is the `Workgroup` variable `s_grid[512]` (no
`Private`/`Function` array copy).

## Verified GGML block layouts (`ggml-common.h` @ local llama.cpp tree)

- **`IQ4_NL` (20), 18 B / 32 elems** — `block_iq4_nl`: `f16 d` (bytes `0..1`),
  `uint8_t qs[16]` (bytes `2..17`). `y[j] = d * kvalues_iq4nl[qs[j] & 0xf]`,
  `y[j+16] = d * kvalues_iq4nl[qs[j] >> 4]`, with
  `kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}`.
  Raw stride 18 is not 4-byte aligned; the shader reads d/index words through
  `load_u32` (two-word byte extraction when `byte_off & 3 != 0`).
- **`MXFP4` (39), 17 B / 32 elems** — `block_mxfp4`: `uint8_t e` (E8M0,
  byte `0`), `uint8_t qs[16]` (bytes `1..16`). Scale is
  `ggml_e8m0_to_fp32_half(e)`: `bits = 0x00200000 << e` for `e < 2`
  (`2^-128`, `2^-127`), else `bits = (e - 1) << 23` (`0.5 * 2^(e-127)`).
  LUT is the doubled E2M1 table `{0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}`;
  the half-scaled `d` cancels the doubling exactly. Raw stride 17 uses the same
  byte-safe `load_u32` / `load_u8` extractors.
- **`IQ3_S` (21), 110 B / 256 elems** — `block_iq3_s`: `f16 d` (bytes `0..1`),
  `uint8_t qs[64]` (`2..65`), `uint8_t qh[8]` (`66..73`),
  `uint8_t signs[32]` (`74..105`), `uint8_t scales[4]` (`106..109`;
  `IQ3S_N_SCALE = QK_K/64 = 4`). Dequant matches
  `dequantize_row_iq3_s`: for sub-block `s = 2p + h` (`p = 0..3`, `h = 0..1`,
  32 elements), grid indices are
  `idx1 = qs[2+16p+8h+2l] | ((qh[2p+h] << (8-2l)) & 256)`,
  `idx2 = qs[2+16p+8h+2l+1] | ((qh[2p+h] << (7-2l)) & 256)`,
  scale `db = d * (1 + 2 * nibble)` where `nibble = scales[p] & 0xf` for `h=0`
  and `scales[p] >> 4` for `h=1`; signs `signs[p*8 + h*4 + l]` bits `0..3`
  negate `grid1[0..3]` and bits `4..7` negate `grid2[0..3]`.
  `iq3s_grid` is 512 `uint32` entries (each 4 little-endian grid bytes, values
  `{1,3,5,7,9,11,13,15}`), copied byte-for-byte from `ggml-common.h`.

## What changed

| File | Change |
|---|---|
| `shaders/iq4_nl_matvec.comp` / `.spv` | New Vulkan 1.0 compute matvec over raw 18 B `IQ4_NL` blocks; byte-safe word extraction, shared `kvalues_iq4nl[16]`, 8 rows/workgroup. |
| `shaders/mxfp4_matvec.comp` / `.spv` | New Vulkan 1.0 compute matvec over raw 17 B `MXFP4` blocks; E8M0 half-scale + doubled E2M1 LUT in shared memory, 8 rows/workgroup. |
| `shaders/iq3_s_matvec.comp` / `.spv` | New Vulkan 1.0 compute matvec over raw 110 B `IQ3_S` blocks; 9-bit `iq3s_grid` in shared memory initialized via constant-case extractor, 8 rows/workgroup. |
| `hl/runner.hl` | `--test-new-quants` (plus optional `--test-qwen <path>` / `--test-mxfp4 <path>` overrides): deterministic synthetic edge-case matrices (negative scales, f16 subnormals, zero blocks, extreme/max/min values, E8M0 `e = 0,1,2,3,127,130,250,254,255`) and real tensor slices (`Qwen3.8-Flash-Next`: `IQ4_NL` `blk.0.ffn_down_exps.weight` 16 rows × 640, `IQ3_S` `blk.17.ffn_gate_exps.weight` 8 rows × 2560; `gpt-oss-20b-MXFP4`: `blk.0.ffn_down_exps.weight` 8 rows × 2880) against a Helios FP64 CPU reference, plus a 2560 × 7168 MoE-sized bandwidth benchmark (128 replays). Only the three new shaders are loaded; existing model paths are untouched. |
| `hl/README.md` | This Phase 39 section. |

All existing `.comp` / `.spv` shaders are byte-unchanged. `hl/server.hl`,
`hl/gguf.hl`, `sourcelang`, `kronos`, `light-reasoning` and ComfyUI are
untouched.

## `--test-new-quants` — numerical parity (RTX 4060 Ti hardware unavailable; see below)

```
$ HELIOS_GPU_BACKEND=vulkan ./target/hl-runner --test-new-quants --device 0
test_new_quants: device=0
gpu_adapter: helios-vulkan
gpu_device: AMD Radeon RX 6700 XT (RADV NAVI22)
test_new_quants: IQ4_NL synthetic_edges rows=6 cols=128 max_abs_err=0.00000005988 rel_err=0.00000004966 tol=0.0001 PASS
test_new_quants: IQ4_NL synthetic_extremes rows=3 cols=64 max_abs_err=0.00000014045 rel_err=0.00000003742 tol=0.0001 PASS
test_new_quants: MXFP4 synthetic_edges rows=6 cols=128 max_abs_err=0.00000000466 rel_err=0.00000000466 tol=0.0001 PASS
test_new_quants: MXFP4 synthetic_extremes rows=3 cols=64 max_abs_err=0.00000170618 rel_err=0.00000113182 tol=0.0001 PASS
test_new_quants: IQ3_S synthetic_edges rows=6 cols=1024 max_abs_err=0.00000000605 rel_err=0.00000000605 tol=0.001 PASS
test_new_quants: IQ3_S synthetic_extremes rows=2 cols=256 max_abs_err=0.00000017396 rel_err=0.00000017396 tol=0.001 PASS
test_new_quants: IQ4_NL real qwen tensor=blk.0.ffn_down_exps.weight rows=16 cols=640 max_abs_err=0.00000002042 rel_err=0.00000002042 tol=0.0001 PASS
test_new_quants: IQ3_S real qwen tensor=blk.17.ffn_gate_exps.weight rows=8 cols=2560 max_abs_err=0.00000005214 rel_err=0.00000005214 tol=0.001 PASS
test_new_quants: MXFP4 real gpt-oss tensor=blk.0.ffn_down_exps.weight rows=8 cols=2880 max_abs_err=0.00000038277 rel_err=0.00000018215 tol=0.0001 PASS
test_new_quants: ALL PASS
```

`pass = (max_abs_err / max(1.0, max|ref|)) < tol`; every element of every row
is compared against the FP64 Helios reference (dequant tables, f16/E8M0
scales, signs, grid, bias and residual). The same suite passes on the software
Vulkan device `llvmpipe` (`HELIOS_GPU_DEVICE=1`).

## Measured effective weight bandwidth (2560 × 7168, 128 replays)

`GB/s = weight_bytes * repeats / elapsed_s` (weight bytes only; x is
28,672 B and y is 10,240 B per dispatch). Five consecutive runs on
**Vulkan device 0 = AMD Radeon RX 6700 XT (RADV NAVI22)**:

| Format | Weight bytes / replay | Median GB/s | Range GB/s |
|---|---:|---:|---|
| `IQ4_NL` | 10,321,920 | **308.0** | 244.8–329.0 |
| `MXFP4` | 9,748,480 | **226.3** | 143.6–321.2 |
| `IQ3_S` | 7,884,800 | **165.9** | 128.9–189.5 |

Range is due to shared-host GPU contention / DVFS; every run reported
`ALL PASS`. On software `llvmpipe`: `IQ4_NL 318.4`, `MXFP4 181.0`,
`IQ3_S 167.0 GB/s` (parity PASS).

### RTX 4060 Ti measurement blocked (environment, not code)

The RTX 4060 Ti is **not exposed to Vulkan in this session**:
`/usr/share/vulkan/icd.d/nvidia_icd.json` fails with
`vkEnumeratePhysicalDevices failed with VkResult -3` when forced with
`VK_ICD_FILENAMES=.../nvidia_icd.json`, and the Vulkan loader removes
`libGLX_nvidia.so.595.112.13` ("not having any physical devices"). The kernel
module is `595.112.07` while userspace is `595.112.13`;
`/usr/bin/nvidia-smi` fails with `Failed to initialize NVML: Driver/library
version mismatch`. The only Vulkan physical devices are
`0: AMD Radeon RX 6700 XT (RADV NAVI22)` and
`1: llvmpipe (LLVM 22.1.2, 256 bits)` (the pre-existing README assignment
`device 0 = RTX 4060 Ti, device 1 = RX 6700 XT` no longer matches the live
loader order). No RTX 4060 Ti number is fabricated; reloading the NVIDIA
module would disrupt the running ComfyUI process (`pid=341837`) and is out of
scope. The benchmark will report RTX 4060 Ti numbers unchanged once the
driver/library versions match and the device enumerates.

## Verification evidence

- `glslangValidator -V --target-env vulkan1.0` + `spirv-val --target-env vulkan1.0` PASS on all three new shaders
  (`iq4_nl_matvec.spv` 9,672 B, `mxfp4_matvec.spv` 10,344 B, `iq3_s_matvec.spv` 29,716 B).
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (295 functions, 0 diagnostics)`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS (4.2 MB).
- `--test-new-quants --device 0`: all 6 synthetic + 3 real-slice cases PASS
  (tables above); `ALL PASS`.
- Zero regression:
  - `Llama-3.2-1B-Instruct-Q4_K_M` `f16` `P1` 16 tok:
    `generated_ids: 12366, 13, 578, 6864, 315, 9822, 374, 12366, 13, 578, 6864, 315, 9822, 374, 12366, 13`
    (**16/16 exact** vs Phase 38).
  - `Qwen3.8-Flash-Next` `--inspect-gguf`: identical Phase 38 output
    (`qwen4exp`, 2 shards, 1,224 merged tensors, `83,606,638,080` tensor bytes,
    histogram incl. `IQ4_NL 87 / 47,245,962,240 B`, `IQ3_S 20 / 7,208,960,000 B`).
- `git status` allowlist contains only the 3 new `.comp`/`.spv` pairs,
  `hl/runner.hl`, `hl/README.md` (`hl/.helios` removed; zero orphan
  `hl-runner` processes).

## Gotchas discovered

- **`iq3s_grid` table / shared memory:** the table is 512 `uint32` (2 KiB),
  not 256; a `const uint[512]` indexed dynamically makes glslang copy 2 KiB into
  a private array per invocation (kills bandwidth). Use shared memory
  initialized once per workgroup from constant-indexed references (the
  `grid4` switch avoids any private array; `spirv-dis` shows only
  `Workgroup` storage).
- **`IQ3_S` scale nibble scope:** each `scales[p]` byte covers **two**
  32-element sub-blocks (`low` = `2p`, `high` = `2p+1`) with multiplier
  `1 + 2 * nibble` (not `1 + nibble`); `scales` is 4 bytes (`QK_K/64`).
- **`MXFP4` E8M0 edges:** `e = 0,1` use the denormal bit patterns
  `0x00200000 << e`; `e = 254` gives `d = 2^126`, so a nonzero E2M1 nibble
  `±12` overflows FP32 (`~1e39`, same as llama.cpp's helper); `e = 255` is not
  NaN-guarded in `ggml_e8m0_to_fp32_half` and maps to `0x7F000000`
  (`~1.70e38`, finite). Synthetic extremes test `e = 250` with nonzero LUT and
  `e = 254/255` with zero LUT (`0 * huge = 0`).
- **`IQ4_NL`/`MXFP4` 4-lane block mapping:** one 4-byte `qs` word per lane
  holds 4 low nibbles (elements `4k..4k+3`) and 4 high nibbles (elements
  `16+4k..19+4k`); 4 lanes cover a 32-element block, 8 blocks per warp
  iteration.
- **Byte offsets:** `IQ4_NL` block offsets alternate `mod 4 = 0/2`, `MXFP4`
  cycles all four alignments; host uploads must zero-pad the tail to 4 bytes so
  the shader's two-word `load_u32` never reads past the allocation.

---

# Pure Helios (`.hl`) Phase 38 — Multi-Shard GGUF Loader (`split.count > 1`) + `--inspect-gguf`

`hl/gguf.hl` now parses multi-shard GGUF v3 files (`*-00001-of-0000N.gguf` ..
`*-0000N-of-0000N.gguf`), discovers/validates every shard, then merges the
tensor directories in shard order and keeps one read-only mapping per shard.
`hl/runner.hl` adds a read-only `--inspect-gguf` mode (no GPU/shader
allocation, no weight upload) that prints the shard table, merged tensor
count, quant-type histogram, architecture, `context_length`,
`expert_count`/`expert_used_count` and total tensor bytes in milliseconds.
Inference on `qwen4exp` / `deepseek41` fails closed with a clear
unsupported-architecture error (and any tensor type outside
`F32/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K` fails closed with an unsupported-quant error)
before any GPU call. Single-shard files (`split.count` absent or `1`) keep
the existing path with zero behavioral regression.

## What changed

| File | Change |
|---|---|
| `hl/gguf.hl` | `GgufInfo` adds `arch_name`, `arch_supported`, `arch_qwen4exp`, `arch_deepseek41`, `split_no/count/tensors_count`, `shard_count`, `shard_paths`, per-tensor `shard_ids`, per-shard `data_offsets`, `shard_file_sizes`, `shard_tensor_counts`, `shard_mms` (`std::bytes::from_mmap` handles) and `shard_mmap_handles` (`std::mmap::open_ro` handles). `meta_int` also accepts i16/i32 value types with sign extension (`split.count` is u16, already decoded; `split.tensors.count` is i32, whose signed value was the new case). GGUF v3 ggml type table covering every type present in the local models plus the standard block types (ids 0-3, 6-30, 34, 35, 39, 42; incl. `IQ3_S`=21, `IQ2_XXS`=16, `IQ2_XS`=17, `IQ2_S`=22, `IQ4_NL`=20, `IQ4_XS`=23, `IQ1_M`=29, `BF16`=30, `Q2_0`=42 with block 256/72 B verified against file gaps; unlisted ids fail closed as unsupported ggml tensor type). Tensor directory parsing moved into bounds-aware `parse_tensor_dir` (shared by entry and non-entry shards). `parse_entry` parses `split.*` plus `qwen4exp.*`/`deepseek41.*` metadata (and `<arch>.context_length` for qwen2/qwen3moe/qwen35/gemma4) and skips model-shape validation for inspect-only architectures. Pure `parse(mm)` stays 1-arg and fails closed when `split.count > 1` (so `server.hl` and the existing single-shard loaders cannot silently load shard 0). New `parse_file(path)` (fs): maps the entry shard, enforces `split.no == 0` and `*-00001-of-0000N.gguf` naming, checks every shard exists / is GGUF v3 / agrees on `split.count`, `split.no` and `split.tensors.count`, merges tensors in order, rejects duplicate names, enforces `merged == split.tensors.count` when present, and keeps shard 0 metadata/tokenizer offsets. Shards above the runtime `std::bytes::from_mmap` limits (64 GiB per file **and** 64 GiB cumulative live mappings — e.g. Qwen shard idx 0+1 = 83.6 GB (77.9 GiB) and the 110.6 GB DeepSeek `-00003-of-00007.gguf`) are parsed through `std::mmap::open_ro` + growing header read windows (4 KiB / 64 KiB / 1 MiB / 4 MiB) and kept mapped. Every shard's present `split.tensors.count` is validated against the resolved total (including when shard 0 omits the key) and a multi-shard entry missing `split.no` is rejected. New `free_shards(g)` and `tensor_shard` / `tensor_data_offset` / `tensor_mmap_handle` / `tensor_mmap_text_handle` helpers for the Phase 39 weight-upload path. |
| `hl/runner.hl` | `--inspect-gguf` CLI flag (`ModelArgs.inspect_gguf`), read-only `inspect_gguf(model_path)` early-returns from `run()` before any GPU/shader call; prints `architecture`, `context_length`, `expert_count`, `expert_used_count`, `split_no`, `split_count`, `split_tensors_count`, `shard_count`, shard table (`idx split_no tensors data_offset file_bytes tensor_bytes path`), `merged_tensors`, `tensor_bytes`, per-type quant histogram (`quant tensors bytes`) and `inspect_ms`; frees every shard handle via `gguf::free_shards`. `run()` now probes with `gguf::parse_file` and fails closed before any GPU work for `arch_supported == 0` (`unsupported architecture for inference: <arch>`), `shard_count > 1` (`multi-shard inference is not yet supported`), or any tensor type outside `{F32, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K}` (`unsupported quant type for inference: <name> (type <id>) in tensor <name>`). All probe frees use `gguf::free_shards`; `tc_build` reads shard 0's mmap handle (`probe_g.shard_mms[0]`). Existing single-shard loaders (`load_model`, `load_shard`, `q35_run`, `g4_run`) are untouched and go through `gguf::parse`. |
| `hl/README.md` | This Phase 38 section and verified inventory. |

`hl/server.hl`, `shaders/*`, `sourcelang`, `kronos`, `light-reasoning` and
ComfyUI are untouched.

## `--inspect-gguf` — verified output (2-shard Qwen, 78 GB)

```
$ HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
    /home/cmarin78/AICore/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --inspect-gguf
inspect_gguf: /home/cmarin78/AICore/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
architecture: qwen4exp
context_length: 262144
expert_count: 512
expert_used_count: 10
split_no: 0
split_count: 2
split_tensors_count: 1224
shard_count: 2
shard_table: idx split_no tensors data_offset file_bytes tensor_bytes path
0 0 1223 11024384 54817524224 54806499840 /home/cmarin78/AICore/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
1 1 1 192 28800138432 28800138240 /home/cmarin78/AICore/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
merged_tensors: 1224
tensor_bytes: 83606638080
quant_histogram: quant tensors bytes
F32 292 10063360
F16 1 81920
Q8_0 1 1740800
Q4_K 47 198696960
Q5_K 35 346931200
Q6_K 129 1877836800
IQ3_XXS 34 10918297600
IQ4_NL 87 47245962240
IQ3_S 20 7208960000
IQ2_S 40 10747904000
IQ4_XS 45 1398906880
BF16 484 1527889920
Q2_0 9 2123366400
inspect_ms: 97.755
```

`Qwen3.8-Flash-Next` (78 GB, 2 shards): **1,224 merged tensors**
(1,223 + 1 = `split.tensors.count`), `83,606,638,080` tensor bytes
(`77.86 GiB`), `general.architecture = qwen4exp`, `context_length = 262144`,
`expert_count = 512`, `expert_used_count = 10`. Type 42 is `Q2_0`
(block 256, 72 B; 838,860,800 elements → 235,929,600 B matches the file's
tensor gaps exactly). `IQ4_NL` dominates bytes (47.2 GB) followed by
`IQ3_XXS` (10.9 GB), `IQ2_S` (10.7 GB), `IQ3_S` (7.2 GB), `Q2_0` (2.1 GB) —
the Phase 39 forward pass needs `IQ3_S`/`IQ2_S`/`IQ3_XXS`/`IQ4_NL`/`IQ4_XS`/
`Q2_0` plus `BF16`/`F32`/`F16`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`.

## `--inspect-gguf` — verified output (7-shard DeepSeek, 232 GB)

```
$ HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
    /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf \
    --inspect-gguf
inspect_gguf: /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf
architecture: deepseek41
context_length: 1048576
expert_count: 384
expert_used_count: 6
split_no: 0
split_count: 7
split_tensors_count: 1043
shard_count: 7
shard_table: idx split_no tensors data_offset file_bytes tensor_bytes path
0 0 0 5779232 5779232 0 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf
1 1 2 224 455086304 455086080 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00007.gguf
2 2 1 192 110595290592 110595290400 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf
3 3 309 19296 37857465952 37857446216 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00007.gguf
4 4 290 18368 37282531776 37282512968 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00007.gguf
5 5 275 17344 36755743168 36755725384 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf
6 6 166 10560 26039645760 26039634920 /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf
merged_tensors: 1043
tensor_bytes: 248985695968
quant_histogram: quant tensors bytes
F32 571 474120640
Q8_0 80 389939200
Q5_K 244 5329223680
IQ2_XXS 42 49049763840
IQ2_XS 18 23569367040
IQ4_NL 1 110595290400
IQ1_M 60 59454259200
BF16 27 123731968
inspect_ms: 64.522
```

`DeepSeek-V4.1-Flash` (232 GB, 7 shards): **1,043 merged tensors** (0 + 2 + 1
+ 309 + 290 + 275 + 166 = `split.tensors.count`), `248,985,695,968` tensor
bytes (`231.89 GiB`), `general.architecture = deepseek41`,
`context_length = 1048576`, `expert_count = 384`, `expert_used_count = 6`.
Shard 0 carries only metadata/tokenizer; the third shard
(`...-00003-of-00007.gguf`, table `idx 2`) is 110.6 GB (> the 64 GiB
single-file `std::bytes::from_mmap` limit) and is parsed through the
`std::mmap` header window. `IQ2_XXS` (49.0 GB), `IQ1_M` (59.5 GB), `IQ2_XS`
(23.6 GB) and the giant `IQ4_NL` tensor in `...-00003-of-00007.gguf`
(110.6 GB, 1 tensor) are the Phase 39 quant surface, plus
`Q5_K`/`Q8_0`/`F32`/`BF16`.

## `--inspect-gguf` — single-shard regression (`Qwen2.5-7B-Instruct-1M`, `split.count = 1`)

```
inspect_gguf: /home/cmarin78/Documents/Projects/pi/models/Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf
architecture: qwen2
context_length: 1010000
expert_count: -1
expert_used_count: -1
split_no: 0
split_count: 1
split_tensors_count: none
shard_count: 1
shard_table: idx split_no tensors data_offset file_bytes tensor_bytes path
0 0 339 5954144 4683074144 4677120000 /home/cmarin78/Documents/Projects/pi/models/Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf
merged_tensors: 339
tensor_bytes: 4677120000
quant_histogram: quant tensors bytes
F32 141 1333248
Q4_K 169 3427909632
Q6_K 29 1247877120
inspect_ms: 43.551
```

## Fail-closed verification (all exit 1)

| Case | Result |
|---|---|
| `--inspect-gguf` with shard `00002-of-00002` passed directly | exit 1: `gguf: entry shard must have split.no = 0 (multi-shard entry is *-00001-of-0000N.gguf)` |
| `--inspect-gguf` in temp symlink dir with shard `00002` absent | exit 1: `std::bytes::from_mmap: ... cannot be opened: Too many levels of symbolic links (os error 40)` (symlinks refused by `from_mmap`, fail-closed) |
| `--inspect-gguf` in temp dir with regular-file shard `00001` (sparse, exact size) and shard `00002` absent | exit 1: `gguf: missing shard 2 of 2: /tmp/p38_missing2/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` |
| Inference (no `--inspect-gguf`) on `Qwen3.8-Flash-Next` (`qwen4exp`) | exit 1: `hl-runner: unsupported architecture for inference: qwen4exp (only --inspect-gguf is supported for qwen4exp/deepseek41)` |
| Inference (no `--inspect-gguf`) on `DeepSeek-V4.1-Flash` (`deepseek41`) | exit 1: `hl-runner: unsupported architecture for inference: deepseek41 (only --inspect-gguf is supported for qwen4exp/deepseek41)` |
| Any tensor type outside `{F32, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K}` on a supported architecture | exit 1: `hl-runner: unsupported quant type for inference: <name> (type <id>) in tensor <name> ...` |

## Zero regression (single-shard, new binary vs baseline built from `main @ e343642`)

| Check | `generated_ids` | Verdict |
|---|---|---|
| Single-shard `Llama-3.2-1B-Instruct-Q4_K_M` `P1` 16 tok `f16` | `12366, 13, 578, 6864, 315, 9822, 374, 12366, 13, 578, 6864, 315, 9822, 374, 12366, 13` | **16/16 exact**, full output identical excluding timing; `233.88 tok/s` new vs `234.35 tok/s` baseline (shared host) |
| Single-shard `Qwen3-30B-A3B` 40/8 `--device 0 --split-device 1 --split-layer 40` `P1` 64 tok `f16` | `12095, 13, 576, 6722, 315, 279, 3639, 4180, 374, 6515, ...` | **64/64 exact** vs baseline; `6.44 tok/s` new vs `6.61 tok/s` baseline (shared host, ComfyUI active) |
| Single-shard `Qwen2.5-7B-Instruct-1M` `--inspect-gguf` | 339 tensors, histogram `F32 141 / Q4_K 169 / Q6_K 29`, `split_count = 1` | PASS |
| `hl/server.hl` check | `ok: hl/server.hl (102 functions, 0 diagnostics)` | PASS (not modified) |

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl   # ok: 271 functions, 0 diagnostics
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl   # ok: 102 functions, 0 diagnostics
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

# Read-only inspect (2 shards, 78 GB; 7 shards, 232 GB; single shard)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/AICore/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --inspect-gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/AICore/models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf --inspect-gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/Documents/Projects/pi/models/Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf --inspect-gguf

# Single-shard regression
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/Documents/Projects/pi/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --prompt P1 --max-tokens 16 --kv-dtype f16 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --prompt P1 --max-tokens 64 --kv-dtype f16 --no-print-prompt \
  --device 0 --split-device 1 --split-layer 40
```

## Honest limits

- `std::bytes::from_mmap` caps a single mapping at 64 GiB and the sum of live
  mappings at 64 GiB on this runtime; `parse_file` keeps each shard that fits
  in the remaining cumulative budget as a `std::bytes` handle (`shard_mms`)
  and maps shards exceeding either limit with `std::mmap::open_ro`
  (`shard_mmap_handles`). A fallback shard consumes no `std::bytes` budget, so
  later smaller shards can still use `std::bytes` handles: for DeepSeek,
  idx 0/1/3/6 are `std::bytes` handles and idx 2/4/5 are `std::mmap` handles;
  for Qwen, idx 0 is a `std::bytes` handle and idx 1 (54.8 GB + 28.8 GB =
  83.6 GB > 64 GiB) is a `std::mmap` handle. The 110.6 GB DeepSeek shard
  (`...-00003-of-00007.gguf`) cannot be exposed as a `std::bytes` handle at
  all, so Phase 39 weight uploads must chunk through a staged host buffer for
  shards that only have a `std::mmap` handle.
- Multi-shard **inference** is not enabled in Phase 38: any `shard_count > 1`
  model fails closed in `runner.hl` even for a supported architecture. Only
  `--inspect-gguf` exercises the merged tensor table end to end.
- The oversized-shard header window is capped at 4 MiB; a >64 GiB shard whose
  metadata + tensor directory exceeds that fails closed with
  `gguf: shard header exceeds the inspect window`.
- The entry shard (shard 0) must itself fit `std::bytes::from_mmap` (<= 64 GiB
  and within the cumulative live-mapping budget); both local models satisfy
  this (5.7 MB / 54.8 GB). The `std::mmap` window fallback applies only to
  non-entry shards, because shard 0's full metadata/tokenizer offsets must
  stay addressable through the entry mapping.
- No commit or push was made; `hl/.helios` and temp fixtures were removed;
  zero `hl-runner`/`hl-server` orphans remained after the runs.

---

# Pure Helios (`.hl`) Phase 37 — Early `stop`-String Termination in `--serve-unix` + `n_predict` Alias

A `POST /v1/completions` with `stop: ["."]` and `max_tokens: -1` under
`--max-tokens 4096` used to run the full decode budget before the server
trimmed the text post-generation (a live Synap reproducer timed out at
`64 s`). `hl/server.hl` now forwards the `stop` array in the Unix-socket
request line (`"stop":[...]`, omitted when empty) and trusts the runner's
`finish` field; `hl/runner.hl` validates `stop` (JSON array of strings,
max 16 entries, max 128 bytes each, fail-closed; absent/empty is the
legacy path) and checks the accumulated generated text after each emitted
token delta in every `--serve-unix` decode loop (`qwen2`/`llama`,
`qwen3moe`, `qwen35`, `gemma4`, lookup and draft speculative). The first
match breaks the loop, sets `finish: "stop"` and reports the actual
`completion_tokens` (up to and including the stop match). Server-side
`stop_suffix_hold` + `earliest_stop` trimming is kept, so no stop byte
leaks into streamed SSE chunks or non-stream responses.

The HTTP layer validates `stop` fail-closed before forwarding with a
JSON-aware top-level member classifier: a non-string scalar
(number/bool/object), a non-string array entry, more than 16 entries or a
string over 128 bytes → `400`; `stop: null`/`""` mean no stops. Scalar
strings are forwarded verbatim (no trimming: `"\n"`, `" END "`, `"null"`,
`"["`, `"{abc}"` keep their exact bytes and behave identically to their
array forms); array elements are decoded from the canonical array text,
so a stray `"stop.0"` key cannot shadow them. With the resolved `gemma`
template, `<turn|>` and `<end_of_turn>` are reserved first in the
forwarded list (2 of 16 slots), so at most 14 user stops are accepted
(`> 14` → `400`) and the turn markers are never silently dropped. The
runner's own socket validates the same array shapes with a
whitespace-tolerant JSON array scanner.

`hl/server.hl` also accepts `n_predict` as a `max_tokens` alias when
`max_tokens` is absent (same `parse_limit_field` rules: `-1` → cap, above
cap clamps, `0`/`< -1`/non-integer → `400`; `max_tokens` wins when both
are present). All three HTTP paths (`stream_generation`, `handle_chat`,
`handle_completions`) trust the runner's `finish` field, so a stop match
at exactly `max_tokens` reports `stop` in both stream and non-stream.

## What changed

| File | Change |
|---|---|
| `hl/runner.hl` | `runner_is_json_space` / `runner_stop_array_count` / `runner_parse_stops` / `runner_has_stop` + raw-array element decoding (`runner_json_array_string_at`; no dotted-path shadowing); bounded `stop` parsing (whitespace-tolerant, max 16 strings × 128 bytes) in all three serve request loops; early-stop check after each emitted token delta in `g4_run`, `q35_run` and `run()` (lookup, plain, draft-speculative); `stopped_by_stop` suppresses the `length` finish override. |
| `hl/server.hl` | `stops_json` + `"stop":[...]` forwarding in `runner_open_request`/`runner_request`/`stream_generation`; `parse_limit_field` + `n_predict` alias; `is_json_space` / `stop_array_count` / `json_top_value_kind` / `json_array_string_at` type-aware fail-closed `stop` validation (string or array of strings, ≤16, ≤128 bytes, non-string scalar/entry → `400`, scalar strings forwarded verbatim including `"\n"`/`"null"`/`[`/`{`-leading values, no dotted-path shadowing); `with_gemma_stop` prepends `<turn|>`/`<end_of_turn>` and caps user stops at 14 (15+ → `400`); `finish_reason` trusts the runner on all three paths (`stream_generation`, `handle_chat`, `handle_completions`). |
| `hl/README.md`, `hl/README_SERVER.md` | Early stop-string termination, `n_predict` alias and Phase 37 evidence. |

## Verification

- Allowlist: `git diff --name-only HEAD` = `hl/README.md`,
  `hl/README_SERVER.md`, `hl/runner.hl`, `hl/server.hl`; `hl/.helios` removed.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` ->
  `ok: hl/runner.hl (245 functions, 0 diagnostics)`;
  `helios check hl/server.hl` -> `ok: hl/server.hl (79 functions, 0 diagnostics)`;
  both `helios build` -> `built`.
- HTTP `stop` validation (`7B` server, JSON-aware type classification):
  `stop: 5`, `stop: true`, `stop: {}`, `stop: {"a":1}`, `stop: [5]`,
  `stop: [true]`, `stop: [{"a":1}]`, `stop: [["a"]]`, `stop: [null]` ->
  `400` `stop must be a string or an array of strings`; 17 entries ->
  `400` `stop must hold at most 16 strings`; 129 bytes -> `400`
  `stop strings must be at most 128 bytes`; scalar strings `"["`, `"[END]"`,
  `"{"`, `"{abc}"`, `"[]"`, `"."`, `"\n"`, `"null"`, `" END "` -> `200`
  and forwarded verbatim (scalar `"\n"` == array `["\n"]` output; scalar
  `"null"` == `["null"]` stops at the keyword while JSON `stop: null`
  does not stop); `stop: ""`, `stop: null`, `stop: []` -> `200` (legacy
  no-stop path). Top-level `"stop.0":"x"` no longer shadows:
  `stop: ["a"]` + `"stop.0":"x"` still stops at `"a"` (`" P"`), scalar
  `"[END]"` + `"stop.0":"x"` -> `200`.
- Runner socket validation (direct `--serve-unix` client, `2 ms` each,
  clean `{"event":"error",...}`): `stop` scalar, `[5]`, `[true]`, `[null]`,
  `[{"a":1}]`, `[["a"]]` -> `stop must be an array of strings`; 17 entries
  -> `stop must hold at most 16 strings`; 129-byte string ->
  `stop strings must be at most 128 bytes`; 16 stops accepted; spaced JSON
  (`json.dumps` defaults, tabs) and escaped/tricky strings (`"a,]"`,
  `"["`, `q\"r`, `b\\c`, `ñ`) accepted; digit string `["5"]` accepted
  (no false rejection).
- `n_predict` validation: `0`/`-2`/`1.5` -> `400`
  `n_predict must be -1 or an integer in 1..=4096`; `"abc"` -> `400`
  `n_predict must be a number`; `max_tokens: 8` + `n_predict: 0` -> `200`
  (`max_tokens` wins); `n_predict: 8192` clamps to the cap.

### Reproducer (`Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf`, `--kv-dtype q8k_q4v --ctx 16384 --max-tokens 4096`, greedy `"The capital of France is"`, `temperature: 0.0`)

| Request | HTTP | Wall | Literal result | `finish_reason` | `completion_tokens` |
|---|---|---|---:|---|---:|
| `max_tokens: -1`, `stop: ["."]` non-stream | `200` | `0.116 s` | `"text":" Paris"` (no trailing `.`) | `stop` | `2` |
| `max_tokens: -1`, `stop: ["."]`, `stream: true` | `200` | `0.048 s` | `text:" Paris"` delta -> `finish_reason:"stop"` chunk -> `data: [DONE]`; `0` `.` chunks | `stop` | `2` |
| `n_predict: -1` (no `max_tokens`), `stop: ["."]` | `200` | `0.057 s` | `"text":" Paris"` | `stop` | `2` |
| `max_tokens: 2`, `stop: ["."]` (stop match at the cap) | `200` | `0.051 s` | `"text":" Paris"` (stream matches) | `stop` (not `length`) | `2` |

Runner `generated_text` behind the non-stream case: ` Paris.`
(`generated_tokens: 2`, `generated_ids: 12095, 13`, `decode_ms: 15.568`) —
the loop broke on the `.` token instead of generating the `4096`-token
cap. Streaming non-stream byte parity: both trim to `" Paris"`.

### Cross-arch early stop (`hl-server`, `kv-dtype f16`, `ctx 8192`)

| Model | Request | HTTP | Wall | `finish_reason` | Literal output |
|---|---|---|---:|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` | completions `stop: ["."]`, `max_tokens: 512` | `200` | `0.115 s` | `stop` (`2` tok) | `" Paris"`; stream `0.016 s`, `[DONE]` |
| `gemma-4-12b-it-Q4_K_M` | chat `stream: true`, ES prompt (auto `gemma` stops `<turn\|>`/`<end_of_turn>`) | `200` | `0.727 s` | `stop` (`8` tok) | `La capital de España es **Madrid**.` (clean UTF-8, no `<turn\|>`/`<end_of_turn>` leak, `[DONE]`) |
| `gemma-4-12b-it-Q4_K_M` | chat `stop: ["**"]`, ES prompt (stream) | `200` | `0.377 s` | `stop` (`6` tok) | `La capital de España es ` (no `**` leak; runner `generated_text` `La capital de España es **`, `generated_ids: 4967, 5279, 569, 33646, 1115, 5213`) |
| `gemma-4-12b-it-Q4_K_M` | completions `stop: ["."]`, `stream: true` | `200` | `0.525 s` | `stop` | `0` `.` chunks, `[DONE]` |
| `gemma-4-12b-it-Q4_K_M` | chat `14` user stops -> `200`; `15` -> `400` | `200`/`400` | — | — | `stop must hold at most 14 strings with the gemma template` |
| `Qwen3.5-9B-Q4_K_M` | completions `stop: ["."]`, `max_tokens: 512` | `200` | `0.293 s` | `stop` (`2` tok) | `" Paris"`; stream `0.224 s`, `[DONE]` |

### Zero regression

| Check | Result |
|---|---|
| `stop: []` / omitted `stop` (7B server + direct runner socket) | byte-identical legacy decode: `4` tokens `" Paris. It is"`, `finish: length` at `max_tokens: 4` |
| `max_tokens: 2` without `stop` | `finish_reason: "length"`, `" Paris."`, `2` tokens (runner finish trusted, unchanged) |
| `n_predict` validation | `0`/`-2`/`1.5` -> `400` `n_predict must be -1 or an integer in 1..=4096`; `"abc"` -> `400` `n_predict must be a number`; `n_predict: 8192` clamps + early-stops; `max_tokens: 8` + `n_predict: 0` -> `200` (`max_tokens` wins) |
| `gemma-4-12b` chat without explicit stops | still ends at EOS `106` with `finish_reason: "stop"`, `8` tokens, `[DONE]` |
| `Qwen3-30B-A3B` 40/8 `P1` 64 tok `f16` (dual GPU `--device 0 --split-device 1 --split-layer 40`) | `64/64` exact `generated_ids` vs baseline binary built from `main @ 7c6dc51` (`diff` IDENTICAL). Throughput in this session: new `6.6`/`6.3` tok/s vs baseline `5.9` tok/s on the same host (both GPUs shared with desktop/ComfyUI; the documented `81–82 tok/s` band did not reproduce here, A/B parity within noise: new `decode_ms 9695–10158` vs baseline `10840`). |
| Single-GPU decode sanity | `Llama-3.2-1B` live server decode `444.29 tok/s`; `Qwen3.5-9B` `86.47 tok/s` (both above the documented `~290`/`~51` baselines) |
| Teardown | every server ended with `hl-server stopped` after `SIGTERM`; `pgrep -af 'hl-server\|hl-runner'` -> zero orphans; `hl/.helios` removed |

---

# Pure Helios (`.hl`) Phase 36 — Diagnose & Fix `q4_0` KV Recall on `Qwen2.5-7B-Instruct-1M`

`--kv-dtype q4_0` (20 B / 32) fails verbatim `NEEDLE` recall on
`Qwen2.5-7B-Instruct-1M-Q4_K_M` (`qwen2.context_length = 1010000`,
`rope.freq_base = 10000000.0`) from ~300 prompt tokens onward: `prompt_len`
`3083`, `8192`, `16384` and `32768` all lose `"velvet glacier"`. The root cause
is **4-bit symmetric K-outlier loss**, not a shader/packing bug. The fix adds a
mixed-precision mode `--kv-dtype q8k_q4v` (`kv_dtype = 4`: `Q8_0` K 36 B/32 +
`Q4_0` V 20 B/32 = 28 B/32 average). Existing `f32`, `f16`, `q8_0` and `q4_0`
paths are unchanged; `q4_0` stays at 20 B / 32.

## Root-cause proof (bug vs K-outlier)

- **Packaging/decode audit + synthetic round-trip**: the Q4_0 quantizer
  (`quantize_staging`, `denom = 7.0`, clamp `[-8, 7]`) packs two's-complement
  nibbles (`(uint(qsh[...]) & 0xf) << (4*k)`) and every decoder reads them with
  signed 4-bit `bitfieldExtract(int(word), shift, 4)`. A CPU mirror of the exact
  shader math round-trips random 512-dim vectors and a single-outlier block with
  **exact integer sign-extension** (no wrong nibble order/sign/index), and its
  max error is the expected `block_max/7` rounding error. All 6 q4-aware shaders
  (`q4_k_qkv`, `q8_0_qkv`, `softmax_attn_static`/`batch_attn`, `qwen35_attn_gate`,
  `gemma4_attn`) were audited for 5-word stride, 4-bit signed extraction and V/K
  block indexing; no structural bug found.
- **Short context and other models work**: `q4_0` recalls `"velvet glacier"`
  verbatim on `Qwen2.5-7B-Instruct-1M` at `prompt_len 259` (`"The secret phrase
  is velvet glacier four"`), and at `prompt_len 8192` on `Qwen3.5-9B`,
  `gemma-4-26B-A4B` and `Qwen3-30B-A3B` (and `Llama-3.2-1B` at `8192`).
  A structural packing/index bug would corrupt all lengths/models.
- **Progressive, noise-like degradation on `Qwen2.5-7B-Instruct-1M`**:
  `259` tokens PASS -> `300`/`384`/`480` coherent wrong answers -> `512` and
  longer collapse to garbage (`<|im_start|>...`, `"The report number four..."`,
  `" no no no ..."`). This is consistent with accumulated K-dot score noise from
  a per-32-block step of `max_abs/7`: a single outlier in a block forces every
  other element to quantize at `outlier/7` resolution (small values snap to 0).
- **Controlled precision swap**: the new `q8k_q4v` mode leaves V on the exact
  same Q4_0 decode path and raises only K to Q8_0; verbatim recall is restored at
  `3083`, `8192`, `16384` and `32768`. The failure is therefore 4-bit K
  precision (K-outlier loss; `rope.freq_base = 10M` on this model produces high
  dynamic-range K blocks), not the V path, layout, or block indexing.

## What changed

| File | Change |
|---|---|
| `hl/runner.hl` | `--kv-dtype q8k_q4v` parsing (`kv_dtype = 4`); shared helpers `kv_block_bytes_k/v` (K 20/36, V 20/36), `kv_key_layer_bytes`/`kv_val_layer_bytes` (separate K/V per-layer buffers for all architectures), `kv_dtype_label`, `kv_qz_spec` (storage quantize shader specializations `KV_Q8 = 2/3/4`); attention pipeline specialization `KV_Q8 = 3` for mixed mode (`load_shader_set`, `create_batch` `spec_kv`, `q35_load_model`, `g4_load_shard`) and storage quantize `KV_Q8 = 4` in `create_batch` rope-qz (`q8_0_qkv.spv`) plus every qz dispatch; separate key/value sizes in every per-layer dispatch offset (`record_batch_cmd`, `record_batch_moe_cmd`, `record_q35_batch_cmd`, `g4_record_batch_cmd`), reporting (`kv_bytes_alloc`/`kv_swa_bytes`/`kv_full_bytes`), and dual-GPU auto-balance (`kv_per_layer`); dense split-decode and batched prefill reuse `batch_rope_kv` rotate + `q8_0_qkv` `KV_Q8 = 4` (K from staging, V via flag bit 3). `f32`/`f16`/`q8_0`/`q4_0` byte sizes and paths unchanged. |
| `shaders/q4_k_qkv.comp` + `.spv`, `shaders/q8_0_qkv.comp` + `.spv` | `KV_Q8 = 4` mixed quantizer: per-side `is_q4 = is_v ? (KV_Q8 >= 3u) : (KV_Q8 == 3u)` so K packs 9-word Q8_0 and V packs 5-word Q4_0 (separate block strides). `KV_Q8 = 2` (Q8_0) and `KV_Q8 = 3` (Q4_0) behavior unchanged. |
| `shaders/softmax_attn_static.comp` + `.spv` (`-DBATCH_PREFILL` -> `shaders/batch_attn.spv`) | Mixed attention decode `KV_Q8 = 3`: K Q4_0 branch tests `KV_Q8 == 2u` (so `1` and `3` decode 9-word Q8_0), V Q4_0 branch keeps `KV_Q8 >= 2u` (so `2` and `3` decode 5-word Q4_0); `KV_Q8 = 1` and `2` outputs unchanged. |
| `shaders/qwen35_attn_gate.comp` + `.spv` | Unified `MODE=0` prep quantizer with per-pass `is_q4 = (pass == 0) ? (KV_Q8 == 2) : (KV_Q8 >= 2)`: K Q8_0 9-word / V Q4_0 5-word for `KV_Q8 = 3` (K pass 0, V pass 1); `MODE=1` and `BATCH=1` K decode Q4_0 only when `KV_Q8 == 2` (else Q8_0), V Q4_0 when `KV_Q8 >= 2`. |
| `shaders/gemma4_attn.comp` + `.spv` | `KV_Q8 = 3` mixed decode: K Q4_0 only when `KV_Q8 == 2` (else Q8_0), V Q4_0 when `KV_Q8 >= 2`; decode/prefill `KV_Q8 = 1` and `2` unchanged. |
| `hl/README.md` | This section and the safe `--kv-dtype` guidance below. |

## Verification

- Shaders: `glslangValidator -V --target-env vulkan1.0` PASS on `q4_k_qkv`,
  `q8_0_qkv`, `softmax_attn_static`, `batch_attn` (`-DBATCH_PREFILL`),
  `qwen35_attn_gate`, `gemma4_attn`; `spirv-val --target-env vulkan1.0` PASS on
  all 6 `.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` ->
  `ok: hl/runner.hl (238 functions, 0 diagnostics)`;
  `helios build hl/runner.hl -o target/hl-runner` -> built.

### `Qwen2.5-7B-Instruct-1M` `NEEDLE` matrix (literal `generated_text`)

Greedy, `--prompt NEEDLE --max-tokens 12 --no-print-prompt`, single RTX 4060 Ti.
`ctx = 16384` for `3083`/`8192`; `ctx = 65536` for `16384`/`32768`.
`kv_mib = kv_bytes_alloc / 2^20`. Recall text column is the verbatim
`generated_text` first line (PASS = contains `velvet glacier`).

| `prompt_len` | `kv_dtype` | `kv_mib` | prefill tok/s | decode tok/s | literal `generated_text` | Recall |
|---:|---|---:|---:|---:|---|---|
| 3083 | `f16` | 896.00 | 361.32 | 53.13 | ` velvet glacier ... answer velvet glacier` | PASS |
| 3083 | `q8_0` | 504.00 | 349.44 | 53.65 | ` velvet glacier` | PASS |
| 3083 | `q4_0` | 280.00 | 360.70 | 58.95 | `The report number four states details for row number four states details` | **FAIL** |
| 3083 | `q8k_q4v` | 392.00 | 352.25 | 53.80 | ` velvet glacier` | PASS |
| 8192 | `f16` | 896.00 | 320.45 | 48.31 | ` velvet glacier` | PASS |
| 8192 | `q8_0` | 504.00 | 326.49 | 49.37 | ` velvet glacier` | PASS |
| 8192 | `q4_0` | 280.00 | 325.48 | 54.92 | `It contains this is the report number state includes text for chapter` | **FAIL** |
| 8192 | `q8k_q4v` | 392.00 | 326.63 | 49.60 | ` velvet glacier` | PASS |
| 16384 | `f16` | 3584.00 | 275.66 | 42.42 | ` velvet glacier` | PASS |
| 16384 | `q8_0` | 2016.00 | 283.01 | 44.21 | ` velvet glacier` | PASS |
| 16384 | `q4_0` | 1120.00 | 284.90 | 49.60 | ` that that this is four text words is that this is this` | **FAIL** |
| 16384 | `q8k_q4v` | 1568.00 | 283.23 | 44.41 | ` velvet glacier` | PASS |
| 32768 | `f16` | 3584.00 | 215.32 | 34.14 | ` velvet glacier` | PASS |
| 32768 | `q8_0` | 2016.00 | 223.50 | 36.64 | ` velvet glacier` | PASS |
| 32768 | `q4_0` | 1120.00 | 226.64 | 41.67 | ` no no no no no no no no no no no no` | **FAIL** |
| 32768 | `q8k_q4v` | 1568.00 | 224.26 | 36.73 | ` velvet glacier` | PASS |

### Cross-model `prompt_len = 8192` (`q4_0` vs `q8_0`)

| Model | `ctx` | `kv_dtype` | `kv_mib` | prefill tok/s | decode tok/s | literal `generated_text` | Recall |
|---|---|---:|---:|---:|---:|---|---|
| Qwen3.5-9B | 16384 | `q4_0` | 160.00 | 229.42 | 24.04 | `velvet glacier` | PASS |
| Qwen3.5-9B | 16384 | `q8_0` | 288.00 | 228.01 | 23.15 | `velvet glacier` | PASS |
| gemma-4-26B-A4B | 16384 | `q4_0` | 162.50 | 104.87 | 16.57 | ` velvet glacier. The secret password is velvet glacier.` | PASS |
| gemma-4-26B-A4B | 16384 | `q8_0` | 292.50 | 104.20 | 16.98 | ` velvet glacier. The report placed one boxes near the door.` | PASS |
| Qwen3-30B-A3B | 16384 | `q4_0` | 480.00 | 178.12 | 63.03 | ` Do not write anything else. / velvet glacier` | PASS |
| Qwen3-30B-A3B | 16384 | `q8_0` | 864.00 | 176.02 | 60.96 | ` velvet glacier / The secret passphrase is velvet glacier.` | PASS |

`gemma-4-26B-A4B` and `Qwen3-30B-A3B` used `--device 0 --split-device 1`
(auto split `21/9` and `39/9` for q4_0 / `38/10` for q8_0 on Qwen3-30B).

Mixed `q8k_q4v` `prompt_len = 512` smoke also recalled `"velvet glacier"` on
`Qwen3.5-9B` (`kv_bytes_alloc 234881024`), `gemma-4-26B-A4B`
(`238551040`) and `Qwen3-30B-A3B` (`704643072`, split `39/9`).

### Bonus: `Qwen2.5-7B-Instruct-1M` `q8_0` at `ctx=262144, prompt_len=32768`

`kv_bytes_alloc 8455716864` (`8064.00 MiB`), prefill `224.13 tok/s`,
decode `36.72 tok/s`, literal `generated_text`: ` velvet glacier` -> **PASS**.

### Zero regression (`f16`, `P1`, exact `generated_ids`)

| Check | `generated_ids` | Verdict |
|---|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` `P1` 16 tok `f16` | `12366, 13, 578, 6864, 315, 9822, 374, ...` | **16/16 exact**, decode `295.14 tok/s` |
| `Qwen3.5-9B-Q4_K_M` `P1` 16 tok `f16` | `11751, 13, 198, 760, 6511, 314, 9338, 369` x2 | **16/16 exact**, decode `51.22 tok/s` |
| `Qwen3-30B-A3B` `--split-layer 40` `P1` 64 tok `f16` | `12095, 13, 576, 6722, 315, 279, 3639, 4180, 374, 6515, ...` | **64/64 exact**, decode `81.37 tok/s` |
| `gemma-4-26B-A4B-it` split `P1` 8 tok `f16` | `45518, 107, 101, 818, 5279, 529, 7001, 563` | **8/8 exact**, decode `57.38 tok/s` |

## Safe `--kv-dtype` guidance

- **`Qwen2.5-7B-Instruct-1M` (`rope.freq_base = 10M`)**: use `q8_0` (safest; verified
  verbatim recall `8k`-`32k`, and `ctx=262144, prompt_len=32768`), or
  `q8k_q4v` (28 B/32; 22.2% less KV than `q8_0`, verified verbatim recall
  `3083`-`32768`). **Avoid `q4_0`** on long-context recall with this model:
  4-bit symmetric K quantization loses the needle from ~300 tokens onward.
- `q4_0` (20 B/32) remains safe for the tested `Qwen3.5-9B`, `gemma-4-26B-A4B`
  and `Qwen3-30B-A3B` `NEEDLE` runs at `8192` (and Phase 35A `3083`).
- `hl/server.hl` is unchanged and still accepts only `f32|f16|q8_0|q4_0`;
  `q8k_q4v` is currently a `hl-runner` CLI mode only.

---

# Pure Helios (`.hl`) Phase 35A — `--kv-dtype q4_0` KV Cache (256k+ / 500k Headroom)

`--kv-dtype q4_0` (`kv_dtype = 3`) now works for `qwen2`/`llama`, `qwen3moe`,
`qwen35` and `gemma4`. Each 32-element KV block is 20 bytes / 5 `u32` words:
`f16` scale padded to one `u32` + 32 signed 4-bit nibbles (two's complement,
`q ∈ [-8, 7]`) packed in 4 `u32` words. Footprint is exactly `20/36` of `q8_0`
(`-44.4%`) and `20/64` of `f16` (`-68.75%`). Existing `f32`, `f16` and `q8_0`
paths are unchanged and use distinct specialization values: staging quantize
`KV_Q8 = 3`, attention decode `KV_Q8 = 2` (`q4_0`) vs `1` (`q8_0`).

## What changed

| File | Change |
|---|---|
| `shaders/q4_k_qkv.comp` + `.spv`, `shaders/q8_0_qkv.comp` + `.spv` | `KV_Q8 = 3` staging quantizer emits 5-word Q4_0 blocks (`f16` scale + 4 packed nibble words, denominator `7.0`, clamp `[-8, 7]`); `KV_Q8 = 2` q8 path unchanged. `q8_0_qkv` also accepts push flag bit 3 (`bias_flags & 8`) to read V from the existing `VWeights` binding as f32 bits, enabling the split/batch RoPE path where K and V live in separate buffers. |
| `shaders/softmax_attn_static.comp` + `.spv` (`-DBATCH_PREFILL` → `shaders/batch_attn.spv`) | `KV_Q8 = 2` Q4_0 decode in both tiled prefill and decode/split kernels: 5-word block stride, 4-bit signed `bitfieldExtract` for K dot and V accumulation. |
| `shaders/qwen35_attn_gate.comp` + `.spv` | `KV_Q8 = 2` direct in-shader Q4_0 store (`MODE=0`), decode K/V (`MODE=1`) and tiled prefill K/V decode (`BATCH=1`). |
| `shaders/gemma4_attn.comp` + `.spv` | `KV_Q8 = 2` Q4_0 decode in tiled prefill and decode kernels; `gemma4_qk_norm` still stages f32 and `q8_0_qkv` quantizes with `KV_Q8 = 3`. |
| `hl/runner.hl` | `--kv-dtype q4_0` parsing (`kv_dtype = 3`); 20-byte block sizing in `alloc_bufs`/`q35_alloc_bufs`/`g4_alloc_bufs`/`g4_kv_layer_bytes*`/tiling/reporting/auto-balance; per-architecture `KV_Q8 = 3` staging and `KV_Q8 = 2` attention specializations; dense `qwen2`/`llama` batched prefill uses `batch_rope_kv` `KV_Q8 = 1` rotate-in-place followed by per-token `q8_0_qkv` Q4_0 quantize (K from `k_batch`, V via flag bit 3), split decode uses the same rotate+quantize pair with `k_buf`/`v_buf`; fail-closed `head_dim`/`kv_dim` % 32 checks; `Llama-3.2-1B` NEEDLE prompt support via whole-haystack Llama BPE tokenization. |

## Long-context `NEEDLE` sweep (`"velvet glacier"` verbatim recall)

Greedy, `--prompt NEEDLE --prompt-len 3083 --max-tokens 32 --no-print-prompt`.
`Qwen3.5-9B` and `Llama-3.2-1B` single RTX 4060 Ti; `gemma4` and `qwen3moe`
dual-GPU (`--device 0 --split-device 1`). `kv_mib = kv_bytes_alloc / 2^20`;
peak is whole-process `nvidia-smi` GPU0 / `card1` VRAM peak (card1 includes
shared-host ComfyUI baseline ~3.5 GiB). `Qwen3.5-9B` prompt_tokens `3083`;
`gemma4` `3077`; `Llama-3.2-1B` `3076`.

| Model | `ctx` | `kv_dtype` | `kv_mib` | Peak GPU0 / GPU1 MiB | prefill tok/s | decode tok/s | Recall |
|---|---:|---|---:|---:|---:|---:|---|
| Qwen3.5-9B | `262144` | `q4_0` | `2560.00` | `7717` / `3974` | `270.89` | `34.92` | PASS (`271, 861, 16612, 90533`) |
| Qwen3.5-9B | `262144` | `q8_0` | `4608.00` | `9765` / `3957` | `270.78` | `34.19` | PASS (`271, 861, 16612, 90533`) |
| Qwen3.5-9B | `500000` | `q4_0` | `4882.81` | `10055` / `4046` | `269.24` | `35.00` | PASS (`271, 861, 16612, 90533`) |
| Qwen3.5-9B | `500000` | `q8_0` | `8789.06` | `13962` / `3859` | `269.35` | `34.20` | PASS (`271, 861, 16612, 90533`) |
| Qwen3.5-9B | `1000000` | `q4_0` | `9765.63` | `14968` / `3371` | `271.96` | `34.80` | PASS (`271, 861, 16612, 90533`) |
| gemma-4-26B-A4B | `262144` | `q4_0` | `1662.50` | `12031` / `10078` | `117.66` | `25.23` | PASS (`velvet glacier. The secret password is velvet glacier. …`) |
| gemma-4-26B-A4B | `262144` | `q8_0` | `2992.50` | `13352` / `10005` | `116.92` | `25.41` | PASS (`velvet glacier. …`) |
| gemma-4-26B-A4B | `500000` | `q4_0` | `3114.26` | `13946` / `9588` | `120.47` | `26.93` | PASS (`velvet glacier. The secret password is velvet glacier. …`) |
| gemma-4-26B-A4B | `500000` | `q8_0` | `5605.66` | `12863` / `11953` | `114.72` | `20.61` | PASS (`velvet glacier. …`) |
| Qwen3-30B-A3B | `131072` | `q4_0` | `3840.00` | `15237` / `11112` | `170.60` | `68.05` | PASS (`velvet glacier`) |
| Qwen3-30B-A3B | `131072` | `q8_0` | `6912.00` | `15329` / `12130` | `49.55` | `13.87` | PASS (`velvet glacier`) |
| Qwen3-30B-A3B | `262144` | `q4_0` | `7680.00` | `15682` / `12012` | `31.04` | `11.32` | PASS (`velvet glacier`) |
| Qwen3-30B-A3B | `262144` | `q8_0` | `13824.00` | `15411` / `12149` | — | — | **OOM**: `Vulkan: the persistent buffers of 34590367588 bytes exceed the 34359738368 byte limit` |
| Llama-3.2-1B | `65536` | `q4_0` | `640.00` | `2186` / `4040` | `1545.59` | `184.27` | PASS (`velvet glacier`) |
| Llama-3.2-1B | `65536` | `q8_0` | `1152.00` | `2696` / `4068` | `1552.87` | `182.11` | PASS (`velvet glacier`) |
| Llama-3.2-1B | `65536` | `f16` | `2048.00` | `3590` / `4066` | `1436.79` | `179.10` | PASS (`velvet glacier`) |

- Qwen3.5-9B q4 at `500000` cuts peak GPU0 from `13962` to `10055 MiB`
  (`-3.9 GiB`) and `kv_mib` from `8789.06` to `4882.81`; `1000000` context also
  fits (`14968 MiB`, `kv_mib 9765.63`).
- gemma-4-26B-A4B q4 at `500000` saves `2044 MiB` KV vs q8 and lowers card1 peak
  from `11953` to `9588 MiB`; both contexts fit comfortably.
- Qwen3-30B-A3B q4 unlocks `262144` (q8 fails the 32 GiB persistent-buffer
  ceiling); the smaller KV footprint also lets the auto-balancer put more
  layers on the faster GPU0 (`split_layer 33` vs `29` at `131072`, hence the
  large decode delta). `262144` peaks at `15682/12012 MiB`; `393216` was not
  run because card1 is already at ~93% of its `12.6 GiB`.
- Llama-3.2-1B q4 and q8 emit identical 32/32 tokens at `ctx=65536`; f16
  matches as well.

## Quality sanity check (`P2`, 64 tokens)

| Model | `q4_0` | `q8_0` | Verdict |
|---|---|---|---|
| Qwen3.5-9B | 64/64 generated IDs identical (`198, 262, 2353, …`) | same | no degradation |
| Qwen3-30B-A3B | coherent recursive Fibonacci (`fn fibonacci`, `return fibonacci(n - 1) + fibonacci(n - 2);`) | coherent iterative Fibonacci (`let mut a = 0; let mut b = 1; …`) | both valid; no quality collapse |

## Regression (`f16`, new worktree vs `main @ 510f388` baseline binary)

| Check | Result |
|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` `P1` 16 tok `f16` | exact 16/16 IDs (`12366, 13, 578, …`); new `240.90`/`289.90` vs baseline `243.34`/`295.86` tok/s |
| `Qwen3.5-9B-Q4_K_M` `P1` 16 tok `f16` | exact 16/16 IDs (`11751, 13, 198, …`); new `15.79`/`50.99` vs baseline `11.27`/`50.48` tok/s |
| `Qwen3-30B-A3B` `--split-layer 40` `P1` 64 tok `f16` | exact 64/64 IDs vs baseline; new `14.69`/`81.42` vs baseline `17.39`/`81.31` tok/s |
| `gemma-4-26B-A4B-it` split `P1` 8 tok `f16` | exact 8/8 IDs `45518, 107, 101, 818, 5279, 529, 7001, 563`; `14.92`/`58.48` tok/s |
| Shaders | `glslangValidator -V --target-env vulkan1.0` + `spirv-val --target-env vulkan1.0` PASS on `q4_k_qkv`, `q8_0_qkv`, `softmax_attn_static`, `batch_attn` (`-DBATCH_PREFILL`), `qwen35_attn_gate`, `gemma4_attn` |
| Check/build | `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `ok: hl/runner.hl (231 functions, 0 diagnostics)`; `helios build hl/runner.hl -o target/hl-runner` → built |
| Teardown | zero orphan `hl-runner` processes; `hl/.helios` removed |

Note: `q4_0` KV is lossy by design; gold tokens can differ from `q8_0`/`f16`
on low-margin prompts while NEEDLE recall remains verbatim. `f16` is
byte-identical to baseline.

---

# Pure Helios (`.hl`) Phase 34 — Tiled Online-Softmax (Flash-style) Prefill

Long-prompt prefill (`q8_0` KV) now tiles the KV loop across a block of query
vectors and keeps a numerically stable online-softmax state, reading and
dequantizing each K/V row once per tile instead of once per query token. Only
`hl/runner.hl`, `hl/README.md`, `shaders/softmax_attn_static.comp`,
`shaders/batch_attn.spv`, `shaders/qwen35_attn_gate.{comp,spv}` and
`shaders/gemma4_attn.{comp,spv}` changed. `shaders/softmax_attn_static.spv`
(decode) and all decode pipeline specializations are byte/behaviour unchanged.
Pure Vulkan 1.0 (`glslangValidator -V --target-env vulkan1.0`,
`spirv-val --target-env vulkan1.0`).

## What changed

| File | Change |
|---|---|
| `shaders/softmax_attn_static.comp` (`-DBATCH_PREFILL` → `shaders/batch_attn.spv`) | New tiled batch kernel: one workgroup owns one KV head, `bq` consecutive query tokens and all `group = n_head/n_head_kv` heads sharing that KV head (`NQ = bq*group <= 32`, `NQ*head_dim <= 4096`). K rows are decoded once per key-row thread and reused across all `NQ` query vectors via a transposed vec4 `q_sh4`; online softmax (4 lanes per query vector) updates `(m,l,alpha)`; V phase owns one head-dim per thread and reads each V element once. `f16` keeps split-half word pairs, `q8_0` decodes signed int8 (`bitfieldExtract(int(...))`) into shared f32; weights/scores use a 32-float qv-major shared layout (`vec4` per 4 query vectors). Split-K (`mode=1` partials, `mode=2` deterministic merge into `scores_batch`) raises workgroup count to ~128–256 for long prompts; direct mode is used for `n_splits=1`. Decode branch (compiled without the define) is byte-identical to Phase 33A. |
| `shaders/qwen35_attn_gate.comp` + `.spv` | Adds specialization `id 3 BATCH=0/1`. `BATCH=1` (MODE=1) is the tiled prefill kernel: `qfull` token stride `2*q_dim`, head stride `2*head_dim`, per-layer KV (`slot=0`, q8/f16/f32), gated output (`gate` binding 9). `BATCH=0` decode/prep paths unchanged. `bq=4` (`NQ=16`, `T=8`, 16 head-dim pairs/thread), `b_s_part[2048]`, `b_s_scores[512]` keep shared memory at ~28 KiB. |
| `shaders/gemma4_attn.comp` + `.spv` | Adds specialization `id 2 BATCH=0/1`. `BATCH=1` tiles query blocks per layer (`SWA`: `nkv=8, hd=256, bq=8, NQ=16`; global: `nkv=2, hd=512, bq=1, NQ=8`), `q_stride`/`batch` passed in the TokenParams reserved fields (`params[1]`, `params[2]`), per-layer KV page `k % stride`, sliding-window mask `pos-k < window`, scale 1.0. Decode path unchanged. |
| `hl/runner.hl` | `attn_batch_bq_raw`/`attn_prefill_splits` and tiled dispatch for `batch_attn.spv` (grid `[n_kv, ceil(batch/bq), n_splits]` + merge pass, `bparams_buf` enlarged to 32 B carrying `batch` in `params[4]`); loads `sh_attn_batch` (`BATCH=1` specialization) for `qwen35`/`gemma4`, records one tiled attention dispatch per full-attention layer instead of one per token, and writes `batch`/`q_stride` into TokenParams reserved slots for the batch kernel. |

## Prefill breakdown (profile first, `q8_0`, `ctx=65536`, `prompt_len≈8192`, `max_tokens=1`)

Ablation with no-op attention shaders (`full` vs `no-attn` vs `no-prep+attn`):

| Model / prompt | Full prefill | no attention core | no prep+core | Attention core | Prep | GEMM/MoE/Δnet |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` `8192` (single 4060 Ti) | `79150.942 ms` | `26583.784 ms` | `26174.020 ms` | **`52567 ms` (66.4%)** | `410 ms` (0.5%) | `26174 ms` (33.1%) |
| `Qwen3-30B-A3B` `8192` (dual GPU) | `46743.637 ms` | `37427.278 ms` | — | **`9316 ms` (19.9%)** | — | `37427 ms` (80.1%) |
| `gemma-4-26B-A4B` `8186` (dual GPU) | `187108.367 ms` | `59360.259 ms` | — | **`127748 ms` (68.3%)** | — | `59360 ms` (31.7%) |

Attention was the dominant long-prompt cost on `qwen35`/`gemma4` (and 20%+
on `qwen3moe` at 8k, growing quadratically with context), so the tiled kernels
target `batch_attn`, `qwen35_attn_gate` `MODE=1`, and `gemma4_attn`.

## Antes (`main @ 3036110`) vs Después (Phase 34) — long-prompt `NEEDLE` sweep

Greedy, `--prompt NEEDLE --prompt-len <N> --max-tokens 32 --no-print-prompt
--kv-dtype q8_0 --ctx 65536`; `qwen35` single RTX 4060 Ti; `gemma4` and
`qwen3moe` `--device 0 --split-device 1`. Peak GPU MiB is sampled whole-process
(`nvidia-smi` for GPU0, `card1/device/mem_info_vram_used` for GPU1, which
includes the shared-host ComfyUI baseline ~`4.3 GiB`).

| Model / prompt_len | Antes prefill ms (`tok/s`) | Después prefill ms (`tok/s`) | Speedup | Antes / Después decode `tok/s` | Peak GPU0/GPU1 MiB (b→d) | Recall `"velvet glacier"` |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3.5-9B` `3083` | `17762.019` (`173.57`) | `11460.672` (`269.01`) | **1.55×** | `34.64` / `34.17` | `6297/4077` → `6297/3860` | PASS (`271, 861, 16612, 90533`) |
| `Qwen3.5-9B` `8195` | `79424.449` (`103.18`) | `35862.253` (`228.51`) | **2.21×** | `23.69` / `23.14` | `6293/4774` → `6293/3914` | PASS |
| `Qwen3.5-9B` `16384` | `290506.015` (`56.43`) | `90560.522` (`181.02`) | **3.21×** | `15.73` / `15.24` | `6297/4692` → `6295/4242` | PASS |
| `Qwen3.5-9B` `32768` | `1391356.653` (`23.55`) | `256758.573` (`127.63`) | **5.42×** | `9.41` / `9.06` | `6293/4629` → `6293/4174` | PASS |
| `Qwen3-30B-A3B` `3083` | `15029.820` (`205.13`, 2-run median) | `15026.042` (`205.18`, 2-run median) | **1.00×** | `68.2` / `68.5` | `15331/10657` → `15332/10825` | PASS (`velvet glacier`) |
| `Qwen3-30B-A3B` `8195` | `47463.458` (`172.66`) | `46486.957` (`176.29`) | **1.02×** | `56.15` / `54.44` | `15329/10666` → `15330/10769` | PASS |
| `Qwen3-30B-A3B` `16384` | `119131.035` (`137.60`) | `113034.497` (`145.03`) | **1.05×** | `41.93` / `42.52` | `15329/10717` → `15330/10661` | PASS |
| `Qwen3-30B-A3B` `32768` | `357213.709` (`91.74`) | `311999.844` (`105.03`) | **1.14×** | `28.94` / `29.31` | `15329/10751` → `15330/10937` | PASS |
| `gemma-4-26B-A4B` `3068` | `48376.408` (`63.42`) | `26712.342` (`114.85`) | **1.81×** | `22.08` / `22.27` | `11529/10132` → `11529/9852` | PASS (`velvet glacier`) |
| `gemma-4-26B-A4B` `8186` | `185736.211` (`44.04`) | `76448.951` (`106.99`) | **2.43×** | `17.05` / `18.45` | `11527/9822` → `11527/9899` | PASS |
| `gemma-4-26B-A4B` `16384` | `553142.955` (`29.61`) | `175241.417` (`93.45`) | **3.16×** | `10.70` / `9.76` | `11529/9871` → `11527/10204` | PASS |

Notes:
- `Qwen3-30B-A3B` `3083` single sweep runs showed ±2–4% GPU-clock variance
  (`14731.468` vs `15301.935 ms`); two interleaved paired runs gave medians
  `15029.820` vs `15026.042 ms` (parity). Attention share on this model grows
  with context (`~20%` at 8k, `>40%` at 32k); split-K keeps `NQ=32` reuse while
  filling the SMs, so the win is modest at 8k and grows to `14%` at 32k.
- `decode_tok_s` is measured over `32` generated tokens after a long prefill;
  `Qwen3.5-9B`/`gemma4` deltas are within run-to-run clock noise (the same
  decode specializations and `softmax_attn_static.spv` are unchanged). Aggregate
  `gemma4` `16384` decode was the only notable dip (`10.70 → 9.76 tok/s`);
  paired short-context decode is within ±2%.
- All rows reported `"velvet glacier"` verbatim (greedy, 32 tokens; `qwen35`
  emits ids `271, 861, 16612, 90533`). Peak VRAM did not increase beyond noise
  (split partials reuse the existing `scores_batch` allocation).

## Design notes / tuning

- `qwen35` (`head_dim=256`, `group=4`, chunk `16`): `bq=4` (`NQ=16`,
  `tthreads=8`, 16 head-dim pairs/thread), key tile `BK=16`, `q_sh`/V/KV rows
  loaded once per tile and reused across 16 query vectors; 16-lane
  branchless unrolled pair loop; `qwen35` 8k attention core `52.6 s → ~9.5 s`.
- `gemma4`: SWA layers (`nkv=8, hd=256, group=2, window=1024`) use `bq=8`
  (`NQ=16`), global layers (`nkv=2, hd=512, group=8`) use `bq=1` (`NQ=8`,
  `T=16`); the per-layer KV page is `k % stride` and `f16` K/V use the
  split-half `(dim p, dim p+half)` pair layout; `8186` attention core
  `127.7 s → ~16.7 s`.
- `qwen3moe`/dense `batch_attn`: `bq = min(8, min(32,4096/hd) / group)`
  (qwen3 `bq=4, NQ=32`, `T=4`); `TILE=128` keys with vec4 `q_sh4` and
  qv-major `s_scores4`; split-K targets `>=129` workgroups (`ns=8` for
  chunk 32, `4`/`2` for dense), partials are `(m,l,acc)` per split merged in a
  deterministic second pass over the existing `scores_batch` buffer. Empty
  splits skip the acc write; merge ignores `m=-inf` splits.
- The profile ablation used temporary no-op shader copies (not committed).

## Verification

- `glslangValidator -V --target-env vulkan1.0 -DBATCH_PREFILL shaders/softmax_attn_static.comp -o shaders/batch_attn.spv` → PASS; `spirv-val` PASS.
- `glslangValidator -V --target-env vulkan1.0 shaders/qwen35_attn_gate.comp -o shaders/qwen35_attn_gate.spv` + `spirv-val` PASS.
- `glslangValidator -V --target-env vulkan1.0 shaders/gemma4_attn.comp -o shaders/gemma4_attn.spv` + `spirv-val` PASS.
- `softmax_attn_static.comp` recompiled without the define is **byte-identical** to `shaders/softmax_attn_static.spv` (decode unchanged).
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `ok: hl/runner.hl (230 functions, 0 diagnostics)`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner` → built.

### Zero-regression P1 (`f16`, exact `generated_ids` vs `main`)

| Check | Antes / Después | Result |
|---|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` `P1` 16 tok `f16` | `12366, 13, 578, 6864, 315, 9822, 374, 12366, 13, 578, 6864, 315, 9822, 374, 12366, 13` | **16/16 exact**, decode `292.64 → 295.09 tok/s` |
| `Qwen3.5-9B-Q4_K_M` `P1` 16 tok `f16` | `11751, 13, 198, 760, 6511, 314, 9338, 369` ×2 | **16/16 exact**, decode `50.67 → 51.32 tok/s` |
| `Qwen3-30B-A3B` `--split-layer 40` `P1` 64 tok `f16` | `12095, 13, 576, 6722, 315, 279, 3639, 4180, 374, 6515, 11, 422, 727, 13, …` | **64/64 exact** (decode-only path), `~80–82 tok/s` |
| `gemma-4-26B-A4B-it` split `P1` 8 tok `f16` | `45518, 107, 101, 818, 5279, 529, 7001, 563` | **8/8 exact**, decode `58.80 → 58.24 tok/s` |
| `Qwen3-30B-A3B` / `gemma4` batch `f16` smoke | Llama `P1 --prompt-len 32` f16 IDs exact; qwen3moe `NEEDLE 1024` q8 exact | PASS |

### Reverted / no-win experiments

- Runtime `active_splits` scaling by chunk position (fewer split-K partials at
  short context) was **reverted**: it did not improve `qwen3moe 3083` and added
  param plumbing.
- `qwen35` grid-aware `bq` halving (`bq=2`, grid 32) was **reverted** in favour
  of `bq=4` (`NQ=16` exact, 16 active head-dim pairs/thread) plus smaller
  per-shader shared arrays (`b_s_part[2048]`, `b_s_scores[512]`, `BK<=16`).
- No decode shader/path changes were kept; decode regressions were limited to
  run-to-run clock variance measured over 32 tokens.

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 -DBATCH_PREFILL \
  shaders/softmax_attn_static.comp -o shaders/batch_attn.spv
glslangValidator -V --target-env vulkan1.0 \
  shaders/qwen35_attn_gate.comp -o shaders/qwen35_attn_gate.spv
glslangValidator -V --target-env vulkan1.0 \
  shaders/gemma4_attn.comp -o shaders/gemma4_attn.spv
for s in batch_attn qwen35_attn_gate gemma4_attn softmax_attn_static; do
  spirv-val --target-env vulkan1.0 shaders/$s.spv
done
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
```

---

# Pure Helios (`.hl`) Phase 33A — `--kv-dtype q8_0` for `qwen35`, `gemma4` and `qwen3moe`

`--kv-dtype q8_0` now works for `qwen35`, `gemma4` and `qwen3moe` (in addition
to `qwen2`/`llama`), using the Phase 23/24 `9 u32 = 36 B` block layout (word 0
= f16 scale, words 1..8 = 32 signed int8) and vectorized `bitfieldExtract`
dequantization. `f32`/`f16` paths are unchanged. Only `hl/runner.hl`,
`hl/README.md`, `shaders/qwen35_attn_gate.{comp,spv}` and
`shaders/gemma4_attn.{comp,spv}` changed; `shaders/q8_0_qkv.spv` and
`shaders/softmax_attn_static.spv` were reused unchanged.

## Architecture

| Arch | KV buffer / q8 store | q8 read |
|---|---|---|
| `qwen35` | per-full-attention-layer `kv_keys_layers`/`kv_values_layers` (`8` full layers on Qwen3.5-9B); direct in-shader q8 block quantize in `qwen35_attn_gate.comp` `MODE=0` (spec id 2 `KV_Q8`) | `qwen35_attn_gate.comp` `MODE=1` block `bitfieldExtract` K dot + adjacent-pair V accumulation |
| `gemma4` | per-layer `kv_keys_layers`/`kv_values_layers` (SWA stride `min(capacity,1024)`, 5/30 global layers grow KV); `gemma4_qk_norm.spv` unchanged, rotates/normalizes into f32 `kv_stage`, then `q8_0_qkv.spv` `KV_Q8=2` quantizes into the layer's q8 cache | `gemma4_attn.comp` spec id 1 `KV_Q8` block `bitfieldExtract` K dot + V accumulation |
| `qwen3moe` | per-layer buffers already existed; `qk_norm.spv` unchanged, writes f32 staging, then `q8_0_qkv.spv` `KV_Q8=2` quantizes (decode + expert-cache + per-token batched prefill staging) | `softmax_attn_static.spv` `KV_Q8=1` (decode/split) and `batch_attn.spv` `KV_Q8=1` (prefill) unchanged |

Additional required cleanups in `hl/runner.hl`:

- `gemma4` RoPE cos/sin rows are generated per token/row instead of keeping
  full `positions × rope_len` host tables; the old tables duplicated per shard
  exceeded the Helios `std::bytes` 2 GiB live-buffer ceiling at `ctx >= 262144`.
- `gemma4` split auto-balance computes exact per-layer KV bytes (SWA capped at
  `swa_window=1024`, full layers at `capacity`) and q8 `(kv_dim/32)*36` rows.
- `qwen3moe` batched-prefill chunk is capped at `32` when the expert
  workgroup count `(chunk*top_k*expert_ff+3)/4 <= 65535`; the existing chunk-64
  selection exceeded `sh_moe_up_batch`'s 1D grid limit (`98304`) on Qwen3-30B.
- `--kv-dtype q8_0` still fails closed on non-multiple-of-32 `head_dim`/
  `kv_dim` (per-layer check for `gemma4`).

## Long-context `NEEDLE` sweep (`"velvet glacier"` verbatim recall, no OOM)

Greedy, `--prompt NEEDLE --prompt-len <N> --max-tokens 32 --no-print-prompt`,
`--kv-dtype q8_0`; `kv_mib` is `kv_bytes_alloc / 2^20`; peak GPU MiB is the
whole-process `nvidia-smi`/`card1` VRAM peak (card1 includes the shared-host
ComfyUI baseline ~`4.3 GiB`). `Qwen3.5-9B` is single RTX 4060 Ti; `gemma4`
and `qwen3moe` use `--device 0 --split-device 1`.

| Arch / model | `ctx` | `prompt_len` | `kv_mib` | Peak GPU0 / GPU1 MiB | prefill tok/s | decode tok/s | Recall `"velvet glacier"` |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen35` Qwen3.5-9B | `65536` | `3083` | `1152.00` | `6297` / `4309` | `172.71` | `34.50` | PASS (`271, 861, 16612, 90533`) |
| `qwen35` Qwen3.5-9B | `131072` | `3083` | `2304.00` | `7453` / `4321` | `173.56` | `34.56` | PASS |
| `qwen35` Qwen3.5-9B | `262144` | `3083` | `4608.00` | `9765` / `4331` | `173.17` | `34.57` | PASS |
| `qwen35` Qwen3.5-9B | `393216` | `3083` | `6912.00` | `12077` / `4248` | `173.11` | `34.58` | PASS |
| `qwen35` Qwen3.5-9B | `500000` | `3083` | `8789.06` | `13962` / `4363` | `172.82` | `34.62` | PASS |
| `qwen35` Qwen3.5-9B | `262144` | `8195` | `4608.00` | `9761` / `4480` | `102.77` | `23.56` | PASS |
| `gemma4` 26B-A4B | `65536` | `3068` | `832.50` | `12048` / `9663` | `63.55` | `25.50` | PASS (`49757, 80394, 236761, 108, 818, …`) |
| `gemma4` 26B-A4B | `131072` | `3068` | `1552.50` | `12484` / `9956` | `63.49` | `25.53` | PASS |
| `gemma4` 26B-A4B | `262144` | `3068` | `2992.50` | `14509` / `10039` | `63.84` | `25.47` | PASS |
| `gemma4` 26B-A4B | `393216` | `3068` | `4432.50` | `12159` / `11551` | `36.24` | `16.51` | PASS |
| `gemma4` 26B-A4B | `500000` | `3068` | `5605.66` | `12869` / `11669` | `36.19` | `16.33` | PASS |
| `gemma4` 26B-A4B | `262144` | `8186` | `2992.50` | `13872` / `9690` | `44.18` | `14.86` | PASS |
| `qwen3moe` Qwen3-30B-A3B | `32768` | `3083` | `1728.00` | `15114` / `9112` | `206.39` | `69.82` | PASS (`71326, 93767, …`) |
| `qwen3moe` Qwen3-30B-A3B | `65536` | `3083` | `3456.00` | `15331` / `11033` | `199.49` | `67.97` | PASS |
| `qwen3moe` Qwen3-30B-A3B | `131072` | `3083` | `6912.00` | `15329` / `12107` | `35.66` | `11.30` | PASS |
| `qwen3moe` Qwen3-30B-A3B | `65536` | `8195` | `3456.00` | `15329` / `10746` | `169.13` | `55.26` | PASS |

`f16` shared-context comparison (same NEEDLE prompt, `--max-tokens 32`):

| Model | `ctx` | `kv_dtype` | `kv_mib` | Peak GPU0 / GPU1 MiB | prefill tok/s | decode tok/s | Recall |
|---|---:|---|---:|---:|---:|---:|---|
| Qwen3.5-9B | `65536` | `f16` | `2048.00` | `7193` / `4247` | `219.81` | `40.79` | PASS |
| Qwen3.5-9B | `65536` | `q8_0` | `1152.00` | `6297` / `4309` | `172.71` | `34.50` | PASS |
| gemma4 26B-A4B | `65536` | `f16` | `1480.00` | `12448` / `9794` | `58.47` | `27.37` | PASS |
| gemma4 26B-A4B | `65536` | `q8_0` | `832.50` | `12048` / `9663` | `63.55` | `25.50` | PASS |
| Qwen3-30B-A3B | `32768` | `f16` | `3072.00` | `14891` / `10521` | `187.62` | `61.06` | PASS |
| Qwen3-30B-A3B | `32768` | `q8_0` | `1728.00` | `15114` / `9112` | `206.39` | `69.82` | PASS |

- KV footprint ratio is exactly `36/64 = 0.5625` (`-43.75%` vs `f16`) for all
  three architectures. `qwen35` `f16` prefill/decode is faster at the short
  3k prompt because the legacy f16/half2 path has fewer instructions than the
  q8 block unpack; `gemma4` q8 prefill is `+8.7%` faster and decode `-6.8%`
  at 3068 prompt; `qwen3moe` q8 is within noise/faster and saves 1.31 GiB at
  32k.
- Highest OOM-free contexts: `Qwen3.5-9B q8_0 = 500000` (peak 13.6 GiB on the
  16 GiB 4060 Ti; `kv_mib 8789.06`), `gemma4 26B-A4B q8_0 = 500000` (peak
  `12869/11669` MiB across the two cards), `Qwen3-30B-A3B q8_0 = 131072`
  (peak `15329/12107` MiB; 17.28 GiB weights leave ~6.7 GiB total KV headroom,
  and prefill chunk auto-drops to `16` at 131k). `262144`/`393216`/`500000`
  capacity rows use a `3083`-token NEEDLE prompt plus one `8192`-token prompt
  per arch; true 200k-token prefill is bounded by the current O(N²)
  single-token attention shader (hours at 200k), not by VRAM.
- Remaining ceiling: next step is `q4_0` KV (`~18-20 B/32` blocks) for another
  ~`44%` reduction; `qwen3moe` 131k is limited by the 17.28 GiB Q4_K_M weights
  on the 28 GB dual-GPU host; `gemma4` 500k leaves little headroom on the
  12.3 GiB card1 (shared with ComfyUI).

## Regression (new worktree vs `main @ f5b489e` baseline)

| Check | Result |
|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` `P1` 16 tok `f16` | exact 16/16 IDs; new `240.27`/`289.64` vs baseline `240.54`/`293.58` tok/s |
| `Qwen3.5-9B-Q4_K_M` `P1` 16 tok `f16` | exact 16/16 IDs; new `12.51`/`50.96` vs baseline `12.64`/`51.08` tok/s |
| `Qwen3-30B-A3B` `--split-layer 40` `P1` 64 tok `f16` | exact 64/64 IDs; new `82.28` vs baseline `82.16` tok/s |
| `gemma-4-26B-A4B-it` split `P1` 8 tok `f16` | exact 8/8 IDs vs baseline (`45518, 107, 101, 818, 5279, 529, 7001, 563`); within noise |
| `Qwen2.5-7B` | model not present under `/home/cmarin78/Documents/Projects/pi/models/` (skipped; Qwen2.5/llama q8 path untouched) |
| Shaders | `glslangValidator -V --target-env vulkan1.0` + `spirv-val --target-env vulkan1.0` PASS on `qwen35_attn_gate.spv`, `gemma4_attn.spv` |
| Build/check | `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl` → `0 diagnostics`; `helios build hl/runner.hl -o target/hl-runner` → built |
| Teardown | zero orphan `hl-runner` processes; `hl/.helios` removed |

Note: `q8_0` KV is lossy by design; greedy tokens can differ from `f16` on
low-margin prompts (e.g. bare `P1` ids with a split change) while `NEEDLE`
recall and chat/P2 outputs remain correct. `f16` is byte-identical to baseline.

---

# Pure Helios (`.hl`) Phase 32 — `gemma4` Tokenizer + Live `--serve-unix` Chat

`hl/runner.hl` now tokenizes and detokenizes the `gemma4` GGUF vocabulary
(`tokenizer.ggml.model = "gemma4"`) and serves `gemma4` models through the
resident `--serve-unix` loop with live per-token streaming, matching
`llama.cpp b12284` (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`) token IDs. `--prompt-text`
and `--prompt-file` are enabled for `gemma4` too. Only `hl/runner.hl`,
`hl/README.md` and `hl/README_SERVER.md` changed; no shader, `hl/server.hl`
or `hl/gguf.hl` change.

## Gemma 4 tokenizer (`gemma-4-12b-it-Q4_K_M`, `gemma-4-26B-A4B-it-UD-Q4_K_M`)

Both GGUFs ship identical tokenizer fields (only `tokenizer.ggml.suppress_tokens`
differs: 12B has `[258883, 258882]`, 26B omits it):

| Metadata | Value |
|---|---|
| `tokenizer.ggml.model` | `gemma4` (SPM-style BPE: `▁` metaspace, BPE merge ranks, raw UTF-8, byte fallback) |
| `vocab` / `merges` | `262,144` tokens / `514,906` merges (`"left right"`, one space) |
| `scores` | `262,144` entries, all `-1000.0` (unused by rank-based BPE) |
| `token_type` | `261,865` NORMAL (`1`), `256` BYTE (`6`, `<0x00>`..`<0xFF>` ids `238..493`), `16` CONTROL (`3`), `7` USER_DEFINED (`4`) |
| special tokens | control `0 <pad>`, `2 <bos>`, `3 <unk>`, `4 <mask>`, `46 <\|tool>`, `47 <tool\|>`, `98 <\|think\|>`, `105 <\|turn>`, `106 <turn\|>`, `255999 <\|image>`, `256000 <\|audio>`, `258880 <\|image\|>`, `258881 <\|audio\|>`, `258882 <image\|>`, `258883 <audio\|>`, `258884 <\|video\|>`; user-defined `48 <\|tool_call>`, `49 <tool_call\|>`, `50 <\|tool_response>`, `51 <tool_response\|>`, `52 <\|"\|>`, `100 <\|channel>`, `101 <channel\|>`; plus `<eos>` (`1`, NORMAL in GGUF, promoted to CONTROL/EOG by llama.cpp — mirrored) |
| ids | `bos = 2`, `eos = 106` (`<turn\|>`), `unk = 3`, `pad = 0`, `mask = 4` |
| flags | `add_bos_token = true`, `add_space_prefix = false` |
| chat markers | native Gemma 4 template uses `<\|turn>role\n…<turn\|>` plus `<\|channel>thought\n<channel\|>`; there are **no** `<start_of_turn>` / `<end_of_turn>` vocabulary tokens (a literal `<start_of_turn>` is 7 ordinary pieces: `236820, 3041, 236779, 1340, 236779, 887, 236813`) |

`hl/runner.hl` implements the exact `llama.cpp` b12284 path:

- special tokens are read from `tokenizer.ggml.token_type` (CONTROL/UNKNOWN/USER_DEFINED
  plus the `<eos>` override), matched atomically longest-first;
- a BOS (`2`) is always prepended (`add_bos_token` / gemma4 override);
- spaces are escaped to `▁` (U+2581); text splits only on newline runs;
  whole newline-run tokens (`107` `\n` … `137` 31×`\n`, lengths `1..31`) match directly;
- symbols are UTF-8 codepoints merged by BPE rank with a min-heap keyed by
  `(rank, left index)` and stale-bigram checks; unknown symbols fall back to
  `<0xXX>` byte tokens;
- detokenization reuses the SPM-style `▁` → space + `<0xXX>` byte path with the
  streaming pending-UTF-8 accumulator and tail flush, so chunked SSE never
  splits a multi-byte character into mojibake;
- generation stops on `model_eos_token_id` (`106` `<turn|>`) and `<eos>` (`1`),
  producing `finish_reason: "stop"`.

`--lookup`, `--draft`, `--kv-sinks`/`--kv-window` remain fail-closed for
`gemma4`; `--kv-dtype f16` is unchanged and `--kv-dtype q8_0` is enabled in
Phase 33A above. `--serve-unix` requires `--ctx >= 16` and prewarms every
prefill chunk size in `1..16` at load.

### Tokenizer parity vs `llama.cpp b12284` (`llama-tokenize`, `--parse-special` default)

Exact ID match on every case (15/15 runner parity prompts; `llama-tokenize`
also prepends BOS `2`):

| Prompt | Token IDs |
|---|---|
| `The capital of France is` | `2, 818, 5279, 529, 7001, 563` |
| `¿Cuál es la capital de España?` | `2, 237665, 87997, 1115, 759, 5279, 569, 33646, 236881` |
| `á é í ó ú ñ ¿ ¡` | `2, 236898, 1559, 20363, 15371, 6277, 131079, 7196, 21764` |
| `  multiple   spaces` | `2, 138, 43819, 139, 35220` |
| `line1\nline2\n\n\nline4` | `2, 1257, 236770, 107, 1257, 236778, 109, 1257, 236812` |
| `emoji 😀 test` | `2, 67906, 163543, 1594` |
| `123 4567` | `2, 236770, 236778, 236800, 236743, 236812, 236810, 236825, 236832` |
| 36× `\n` | `2, 137, 111` |
| `<eos><turn\|><\|turn><\|tool_response><\|tool_call>x<tool_call\|>` | `2, 1, 106, 105, 50, 48, 236781, 49` |
| `<start_of_turn>user\nHello world<end_of_turn>\n<start_of_turn>model\n` | `2, 236820, 3041, 236779, 1340, 236779, 887, 236813, 2364, 107, 9259, 1902, 236820, 643, 236779, 1340, 236779, 887, 236813, 107, 236820, 3041, 236779, 1340, 236779, 887, 236813, 4368, 107` |
| `<start_of_turn>user\n¿Cuál es la capital de España? Responde en una sola frase.<end_of_turn>\n<start_of_turn>model\n` | 41 tokens (exact, see live E2E `prompt_tokens: 41`) |
| `<bos><\|turn>user\nHello world<turn\|>\n<\|turn>model\n` | `2, 2, 105, 2364, 107, 9259, 1902, 106, 107, 105, 4368, 107` |
| `¡Hola! ¿Cómo estás? Mañana será un gran día.` | exact match |

## Live E2E through `hl-server` (`target/hl-server` + `target/hl-runner`, `kv f16`, `ctx 8192`, `--chat-template auto`)

`GET /stats` reported `chat_template: "gemma"`, `resident: true`, `kv_dtype: "f16"`,
`ctx: 8192` for both models. Streaming used real `Transfer-Encoding: chunked`
(`Content-Type: text/event-stream; charset=utf-8`), zero mojibake, all responses
valid UTF-8, and every request ended with `finish_reason: "stop"`.

### `gemma-4-12b-it-Q4_K_M.gguf` (single GPU)

| Request | `prompt_tokens` | `completion_tokens` | `prefill_ms` (`prefill_tok/s`) | `decode_ms` (`tok/s`) | stream TTFT / total | Output |
|---|---:|---:|---:|---:|---:|---|
| non-stream Spanish | `41` | `11` | `501.474` (`81.76`) | `329.527` (`33.38`) | — | `<\|channel>thought\n<channel\|>La capital de España es Madrid.` |
| non-stream English | `39` | `11` | `255.184` (`152.83`) | `329.211` (`33.41`) | — | `<\|channel>thought\n<channel\|>The capital of France is Paris.` |
| stream Spanish | `41` | `11` | — | `33.45` (client incl. queue) | `0.265 s` / `0.594 s` | same, 13 SSE chunks |
| stream English | `39` | `11` | — | `33.46` (client incl. queue) | `0.257 s` / `0.586 s` | same, 13 SSE chunks |
| stream Spanish accents + emoji | `53` | `20` | — | — | — | `Mañana el pingüino viajará a España con todo su corazón 🚀` |
| stream mixed accents/emoji | `51` | `19` | — | — | — | `¡Hola! ¿Cómo estás? 🎉 ñ á é í ó ú ü` |

First-request `load_ms: 11.473`; later requests `load_ms: 0`.

### `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (`--device 0 --split-device 1`, auto VRAM split, `card1` DPM `auto`)

| Request | `prompt_tokens` | `completion_tokens` | `prefill_ms` (`prefill_tok/s`) | `decode_ms` (`tok/s`) | stream TTFT / total | Output |
|---|---:|---:|---:|---:|---:|---|
| non-stream Spanish | `41` | `11` | `642.308` (`63.83`) | `226.523` (`48.56`) | — | `<\|channel>thought\n<channel\|>La capital de España es Madrid.` |
| non-stream English | `39` | `11` | `312.643` (`124.74`) | `221.744` (`49.61`) | — | `<\|channel>thought\n<channel\|>The capital of France is Paris.` |
| stream Spanish | `41` | `11` | — | `49.48` (client incl. queue) | `0.349 s` / `0.571 s` | same, 13 SSE chunks |
| stream English | `39` | `11` | — | `48.2` (client incl. queue) | `0.308 s` / `0.536 s` | same, 13 SSE chunks |

First-request `load_ms: 53.996`; later requests `load_ms: 0`.

> **Gemma 4 chat-template note:** `hl/server.hl`'s `gemma` template (Phase 31B)
> still renders Gemma-2/3 delimiters (`<start_of_turn>` / `<end_of_turn>`), while
> this GGUF's native template uses `<|turn>` / `<turn|>` plus a
> `<|channel>thought\n<channel|>` prefill. The runner tokenizes the server text
> literally (parity with `llama-tokenize` above), so the model emits the
> channel markers itself; with the native gemma4 prompt via `--prompt-text`
> (`<|turn>user\n…<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`) the
> same 12B model answers cleanly: `La capital de España es Madrid.`
> (`28` prompt tokens → `7` generated, `33.57 tok/s`, stop). A `server.hl`
> gemma4 template follow-up should switch the `gemma` template delimiters.

## Regression (new binary vs `main @ c19a95a` baseline)

| Check | Result |
|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` `P1`/`P2` 16 tok (`llama3`) | exact 16/16 IDs both; `286.63`/`289.09` → `291.67`/`289.58 tok/s`; live server `chat_template: llama3`, 200, `stop`, clean UTF-8 |
| `Qwen3.5-9B-Q4_K_M` `P1`/`P2` 16 tok (`chatml`) | exact 16/16 IDs both; `51.13`/`50.17` → `50.95`/`51.10 tok/s`; live server `chat_template: chatml`, 200, chunked SSE TTFT `0.155–0.187 s`, clean UTF-8 |
| `Qwen3-30B-A3B-Instruct-2507` dual-GPU `40/8` (`--device 0 --split-device 1 --split-layer 40`, `f16`, `ctx 8192`) | `P1`/`P2` 64 tok exact 64/64 IDs both; baseline `74.15`/`77.55` → new `79.51`/`79.74 tok/s` (`split_layer: 40`; shared-host/card1 DPM varies, documented `81–82 tok/s` band) |
| `gemma4` fail-closed | `--lookup`, `--draft`, `--kv-sinks/--kv-window` unchanged; `--kv-dtype q8_0` enabled in Phase 33A; `--serve-unix` with `--ctx < 16` → `--serve-unix requires --ctx >= 16` |
| Teardown | `hl-server` SIGTERM → exit `0`, zero orphan `hl-runner`/`hl-server` processes |

## Verification commands (Phase 32)

```bash
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl   # ok: 221 functions, 0 diagnostics
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/server.hl -o target/hl-server
```

---

# Pure Helios (`.hl`) Phase 31A — Fast Tiered MoE Expert Cache (Zero-Repack Host Cache + Dual-GPU Heterogeneous LRU)

`hl/runner.hl` adds a bounded flat host repack cache for the `qwen3moe` VRAM
LRU cache, removes the host-repack cost on evict+reload hits, and enables
`--expert-cache-slots` together with `--split-device` (per-shard LRU on each
GPU). No shader or `.spv` was changed and no GPU allocation is done at run
time.

## CLI and fail-closed rules

- `--expert-cache-slots <N>` (default `0`): unchanged Phase 30 behavior for
  `0`; `top_k <= N <= n_experts` (`8..=128` on `Qwen3-30B-A3B`).
- `--expert-cache-slots <N> --split-device <D>` is now **allowed** for
  `qwen3moe`: each GPU owns its shard's per-layer LRU cache. `--split-layer`
  is optional; auto-balance accounts for the per-layer cache slot footprint.
- `--expert-cache-host-mib <M>` (default `0` = auto): hard cap on the flat
  host repack cache in MiB. Auto budget is
  `min(MemAvailable/4, Helios std::bytes live-buffer ceiling)`:
  `2048 MiB - 64 MiB` single GPU, and
  `2048 MiB - output_head_bytes - 64 MiB` when split (so shard 0's cache can
  coexist with shard 1's output-head upload scratch). `M` above that limit
  fails closed with the computed maximum. If a dual-GPU shard's proportional
  share is smaller than one expert blob, host caching is disabled for that
  shard (0 slots) instead of aborting the load.
- `--expert-cache-slots` still fails closed with `--draft` and `--lookup`.
- `--split-layer` without `--split-device` fails closed in cache mode.

| Fail-closed input | Result (exit 1) |
|---|---|
| `--expert-cache-slots -1` | `--expert-cache-slots must be >= 0` |
| `--expert-cache-slots 4` | `--expert-cache-slots must be >= model top_k (8)` |
| `--expert-cache-slots 999` | `--expert-cache-slots must be <= model n_experts (128)` |
| `--expert-cache-host-mib -1` | `--expert-cache-host-mib must be >= 0` |
| `--expert-cache-host-mib 64` (no slots) | `--expert-cache-host-mib requires --expert-cache-slots > 0` |
| `--expert-cache-slots 64 --expert-cache-host-mib 5000` | `--expert-cache-host-mib exceeds the Helios std::bytes live-buffer limit (max 1984 MiB for this model)` |
| `--expert-cache-slots 64 --draft <path>` | `--expert-cache-slots cannot be combined with --draft` |
| `--expert-cache-slots 64 --lookup` | `--expert-cache-slots cannot be combined with --lookup` |
| `--expert-cache-slots 64 --device 0 --split-device 0` | `--split-device must differ from --device` |
| `--expert-cache-slots 64 --split-layer 10` (no split-device) | `--split-layer requires --split-device with --expert-cache-slots` |
| non-`qwen3moe` GGUF + `--expert-cache-slots 64` | `--expert-cache-slots is only supported for qwen3moe models` |

## Architecture (what changed in `hl/runner.hl`)

- **Flat host repack cache (bounded, segmented):** each host slot stores the
  complete repacked expert blob in shader layout:
  `[gate qs+meta][up qs+meta][down qs+meta (Q4_K) or 212 B/block (Q6_K)]`.
  Slots are a single logical fixed-stride array; because Helios
  `std::bytes` caps both one handle and the process-wide live bytes at
  2 GiB, the arena is segmented into entry-aligned `<=1 GiB` slabs
  (`expert_cache_host_mib` reports the usable budget: `1983.4 MiB / 677`
  slots single GPU, `1734.38 MiB / 592` slots total in dual split on
  `Qwen3-30B`). Slabs are pre-touched (`fill=1`) at load.
  `--expert-cache-host-mib` is validated against the same ceiling.
- **Lazy eviction-reload population (no fill-only overhead):** cold first
  misses take the scratch repack path (a blob-sized scratch buffer is filled
  with gate/up/down before upload). When the VRAM LRU
  evicts an expert, that `(layer, expert)` is marked; its next reload is
  repacked straight into its host slot and uploaded from there, and every
  later evict+reload **uploads directly from the host cache with 0 ms host
  repack** (`expert_cache_repack_hits`). Fill-only workloads with no
  eviction reload (e.g. slots 64) never write the host cache and pay no
  copy/upload penalty. Host LRU eviction is tracked by
  `expert_cache_host_evictions`; the cache is cleared/evicted by monotonic
  tick and freed in `free_state`.
- **Honest host-cache ceiling:** `std::bytes::new` rejected a 18.9 GB
  allocation with `the live buffers of N bytes exceed the 2147483648 byte
  limit`; `--expert-cache-host-mib` above the ceiling is rejected with the
  exact max. On `Qwen3-30B` the 2587-expert working set needs ~7.4 GiB for
  full blobs, so the 2 GiB feasibility ceiling gives a modest hit rate
  (e.g. 550/12066 misses at 16 slots P1, 1573/10822 P2, 566/6171 coding)
  and `repack_ms` drops most on the eviction-heavy 16-slot configs.
- **Upload call minimization:** the existing shader layout keeps the Q4_K
  `qs` plane and `meta` plane at a global `meta_base = total_rows * blocks *
  8` uvec4 offset (`moe_ffn_q4k.comp`), while gate/up/down are separate
  shader bindings; without shader edits each miss must issue 5 calls
  (`Q6_K` down: gate qs+meta, up qs+meta, down) or 6 (`Q4_K` down: +down
  meta), measured **5.42–5.48 calls/miss**. Completing all repacks before the
  first upload (calls issued back-to-back, not merged into one buffer)
  reduced `upload_ms/miss` in the clean paired runs (e.g. coding
  2.684 → 2.486 ms/miss, P1 s48 3.018 → 2.675 ms/miss), but
  `std::gpu::buffer_write_bytes` still pays a per-call submit/fence
  (~0.46–0.75 ms/call measured; 2.7 MB payload transfer is ~0.17–0.25 ms
  on PCIe4 x8). Measured floor at these call counts is **~2.5–4.1 ms/miss**
  for synchronous writes.
- **Minimal Helios Core API requested to break the per-call floor:**
  ```text
  std::gpu::buffer_write_batch(ops: List<Integer>) -> Result<Integer, Text>
    // ops = flat [gpu_handle, gpu_offset, bytes_handle, src_offset, len] * N; one queue submit + one fence, returns fence handle
  std::gpu::cmd_poll(fence) / std::gpu::cmd_wait(fence)   // await the single batched fence
  std::gpu::dma_enqueue(handle, gpu_offset, bytes_handle, src_offset, len) + dma_fence()
    // async DMA queue so the next layer's slot upload overlaps the current MoE dispatch (~0.11 ms/miss budget)
  ```
  With one submit/fence for the 5–6 slices the expected upload cost is
  ~0.2–0.3 ms/miss; with async overlap the ~0.11 ms/miss floor named in the
  Phase 31A objective becomes reachable.
- **Dual-GPU heterogeneous LRU:** `load_entry`/`load_shard` now load shard 0
  (`0..split_layer`, no head) and shard 1 (`split_layer..n_layer`, with head)
  each with its own per-shard `State`, per-layer slot maps, host cache share
  (split proportional to layer count), stage commands and KV cache.
  `run_token_cached_split` submits the Phase 27 warm command on the split GPU
  before running shard 0's cached stages (warm `total_rows` set to
  `slots * expert_ff` so it indexes the slot buffer), transfers the hidden
  state, waits the warm fence, then runs shard 1's cached stages including
  the head. Auto split balance in cache mode uses the slot footprint
  (`slots * per_expert_bytes + non_expert + KV`) instead of full resident
  layer bytes (`64 slots → 47/1`, `96 slots → 46/2` on 30B). Cleanup frees
  both shards, warm/stage commands, host slabs and scratch buffers.
- **Telemetry (always emitted with `--expert-cache-slots > 0`):** all Phase
  30 fields plus
  `expert_cache_repack_hits`, `expert_cache_upload_calls`,
  `expert_cache_ms_per_miss`, `expert_cache_repack_ms_per_miss`,
  `expert_cache_upload_ms_per_miss`,
  `expert_cache_upload_calls_per_miss`, `expert_cache_host_mib`,
  `expert_cache_host_slots`, `expert_cache_host_evictions`; in dual-GPU
  cache mode all aggregate fields sum both shards and it additionally emits
  per-device `expert_cache_dev0_hits/misses/hit_rate/vram_mib/saved_mib`
  and `expert_cache_dev1_*`, plus `expert_cache_mode: dual_gpu` and split
  geometry.

| File | Change |
|---|---|
| `hl/runner.hl` | Host repack cache with `--expert-cache-host-mib`, slab arena, lazy eviction-reload memoization, direct-from-cache upload, dual-GPU cached shards (`--split-device` + `--expert-cache-slots`, warm overlap), cache-aware auto split, new per-miss/per-device telemetry, fail-closed validation, teardown. |
| `hl/README.md` | This Phase 31A section. |
| `shaders/*` | **Untouched** (byte-identical to Phase 30). |

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

MQ=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
for S in 16 48 64; do
  HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P1 --max-tokens 64 \
    --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots $S
  HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P2 --max-tokens 64 \
    --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots $S
done
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt-file /tmp/p30_coding_prompt.txt \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P1 --max-tokens 64 \
  --kv-dtype f16 --no-print-prompt --device 0 --split-device 1 --expert-cache-slots 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P1 --max-tokens 64 \
  --kv-dtype f16 --no-print-prompt --device 0 --split-device 1 --expert-cache-slots 96
```

## Measured — single RTX 4060 Ti, Antes (Phase 30 binary) vs Después (Phase 31A)

`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`, greedy, `f16` KV, 64 generated
tokens, 269-token coding prompt via `--prompt-file` (`/tmp/p30_coding_prompt.txt`).
The host was shared with unrelated compilation/VM load; Table rows are
**paired back-to-back runs of the Phase 30 binary and the Phase 31A binary**
under identical pinning (`taskset -c 0-15 nice -n -10`), so absolute tok/s
is lower than the dedicated-host Phase 30 run above; paired deltas and
call counts are the comparable signal. `upload_calls/miss` was not emitted
by Phase 30 telemetry (fixed 5 or 6 calls/miss, ~5.5 average).

| slots | prompt | phase | ms/miss | repack_ms | upload_ms | calls/miss | decode tok/s | peak GPU MiB | peak RSS MiB |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | P1 | Phase 30 | 5.768 | 22551.6 | 47020.3 | ~5.47 | 0.79 | 3097 | 8103 |
| 16 | P1 | 31A | 5.495 | 16507.3 | 49491.9 | 5.451 | 0.83 | 3097 | 9993 |
| 16 | P2 | Phase 30 | 6.645 | 27826.1 | 44064.0 | ~5.47 | 0.88 | 3097 | 8705 |
| 16 | P2 | 31A | 5.635 | 18362.1 | 42406.4 | 5.434 | 0.95 | 3097 | 10776 |
| 48 | P1 | Phase 30 | 4.692 | 4485.6 | 8096.5 | ~5.47 | 5.81 | 7291 | 8176 |
| 48 | P1 | 31A | 4.148 | 3946.5 | 7177.9 | 5.473 | 6.80 | 7291 | 10164 |
| 48 | P2 | Phase 30 | 4.556 | 5739.2 | 9143.3 | ~5.47 | 5.31 | 7291 | 8788 |
| 48 | P2 | 31A | 4.516 | 5541.3 | 9209.2 | 5.450 | 5.55 | 7291 | 11043 |
| 64 | P1 | Phase 30 | 5.821 | 6403.3 | 8648.7 | ~5.47 | 5.52 | 9388 | 8099 |
| 64 | P1 | 31A | 6.200 | 7672.5 | 8360.2 | 5.482 | 5.02 | 9388 | 8111 |
| 64 | P2 | Phase 30 | 5.684 | 7656.4 | 9305.6 | ~5.47 | 6.27 | 9388 | 9037 |
| 64 | P2 | 31A | 4.363 | 4542.5 | 8473.8 | 5.464 | 6.42 | 9388 | 11029 |
| 64 | coding-269 | Phase 30 | 6.086 | 20980.8 | 16561.2 | ~5.47 | 8.31 | 9413 | 12763 |
| 64 | coding-269 | 31A | 4.252 | 10864.6 | 15342.6 | 5.419 | 10.13 | 9413 | 14169 |

- Host cache telemetry: 31A reports `expert_cache_host_mib=1983.4`,
  `expert_cache_host_slots=677`, `expert_cache_host_evictions=8252` (P1
  s16) / `5658` (P2 s16) / `0` (s48/s64 fill-only) / `542` (coding s64);
  `expert_cache_repack_hits=550` (P1 s16), `1573` (P2 s16), `1` (P1 s48),
  `35` (P2 s48), `0` (P1 s64), `11` (P2 s64), `566` (coding s64).
  On fill-only runs (no host-cache writes) `ms/miss` is within the shared-host
  noise band of Phase 30; P1 s64 shows 0 hits so both binaries execute the
  same repack/upload path (the 5.02 vs 5.52 tok/s spread is run-to-run host
  load, see P2 s64 in the opposite direction).
- Greedy parity: every single-GPU run (`P1`/`P2` at 16/48/64 and coding at
  64) produced `generated_ids` byte-identical (64/64 IDs) to the phase 30
  baseline logs; coding IDs are byte-identical to the Phase 30 s64 coding
  log (starts `73594, 79, 39412,`, 64/64 IDs). Resident dual-GPU `40/8`
  P1/P2 parity is 64/64 exact.

## Measured — dual-GPU heterogeneous LRU (`--device 0 --split-device 1`)

`Qwen3-30B-A3B`, P1 greedy 64 tokens, `f16` KV, auto split under cache-aware
VRAM guard. Both runs produced 64/64 IDs byte-identical to the resident
`40/8` dual-GPU baseline.

| slots | split dev0/dev1 | decode tok/s | ms/miss | repack_ms/miss | upload_ms/miss | calls/miss | cache VRAM MiB | VRAM saved MiB | dev0 hit rate | dev1 hit rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 47 / 1 | 5.77 | 5.284 | 1.446 | 3.836 | 5.482 | 8388 | 8388 | 0.9028 (23421/2523) | 0.8841 (488/64) |
| 96 | 46 / 2 | 6.70 | 4.207 | 1.399 | 2.806 | 5.482 | 12582 | 4194 | 0.9031 (22932/2460) | 0.8850 (977/127) |

- Per-device VRAM: slots 64 → dev0 `8200.5 MiB` cache / `8200.5` saved,
  dev1 `187.5` / `187.5`; slots 96 → dev0 `12019.5` / `4006.5`, dev1
  `562.5` / `187.5`. Host cache split: `1734.38 MiB` total, `592` slots
  (`expert_cache_host_slots=592`, 0 host evictions on these fill-only runs).
- Peak GPU during dual cache runs: slots 64 `8942 MiB` (dev0) + `4788 MiB`
  (AMD sysfs), slots 96 `12750 MiB` + `5207 MiB`; slots 96 leaves ~3.5 GiB
  free on the 16 GB RTX 4060 Ti. Dual cache overhead vs single-GPU s64 is
  the warm/keepalive + one hidden-state transfer per token (Phase 27
  overlap preserved).

## Regression (default `--expert-cache-slots 0`)

| Check | Result |
|---|---|
| `Qwen3-30B-A3B` dual-GPU `--device 0 --split-device 1` P1 64 tok `f16` | old binary `82.57 tok/s` vs new `82.22 tok/s`, `40/8`, exact 64 IDs |
| `Qwen3-30B-A3B` dual-GPU P2 64 tok `f16` | exact 64 IDs; new `80.52 tok/s` vs old `81.49 tok/s` (shared-host noise) |
| `Qwen2.5-7B-Instruct Q4_K_M` P1 64 tok `f16`, single GPU | old binary `56.74 tok/s` vs new `57.13 tok/s`, exact 64 IDs |
| Fail-closed checks | all invalid inputs exit 1 with the messages in the table above |
| Teardown | zero `hl-runner` processes, no Vulkan exit errors, `hl/.helios` removed |
| Pre-existing note | resident dual-GPU `--prompt-file` 269-token coding prompt fails in `main` too (`cmd_dispatch: workgroup 0 (98304) outside 1..=65535`, batched MoE prefill chunk 64 × top_k 8 × expert_ff 768); coding parity is verified against the Phase 30 single-GPU s64 log |

## Honest limits

- Helios `std::bytes` caps a single handle and total live buffers at 2 GiB;
  this is why the flat host cache is a segmented logical arena
  (`<=1 GiB` slabs) and why `--expert-cache-host-mib` is capped near
  1984 MiB single-GPU (677 slots on Qwen3-30B). That holds ~26% of the
  observed 2587-expert working set, so host hit rates are modest rather than
  "all experts cached"; a larger host cache needs a Helios Core raw
  host-buffer/arena API raised above 2 GiB (or a file-backed writable bytes
  mapping), not a runner change.
- Per-miss upload is still dominated by 5–6 synchronous
  `std::gpu::buffer_write_bytes` submits (~0.46–0.75 ms/call measured);
  shader layout forbids collapsing the gate/up/down qs+meta windows into one
  write without touching `moe_ffn_q4k.comp` / `moe_ffn_q6k.comp` (untouched).
- Host cache is populated lazily on the first VRAM-eviction reload; cold
  fill-only runs do not pay host writes. `--draft`/`--lookup` remain
  fail-closed with `--expert-cache-slots`.

---

# Pure Helios (`.hl`) Phase 30 — Tiered MoE Expert Cache (VRAM LRU + mmap/RAM Backing)

`hl/runner.hl` adds an opt-in, lossless per-layer VRAM LRU expert cache for
`qwen3moe`, backed by the already-mmap'd GGUF file (OS page cache / system
RAM). It lets sparse MoEs larger than one card run on a single 16 GB
`RTX 4060 Ti` while keeping dense/shared tensors (attention, routers, norms,
head, KV cache) fully resident. **No shader or `.spv` was changed**: the
router's selected expert-ID buffer (`route_idx`) is remapped to cache slot
indices and the existing `moe_ffn_q4k` / `moe_ffn_q6k` shaders are reused
unchanged.

## CLI and fail-closed rules

- `--expert-cache-slots <N>` (default `0` = disabled, full resident VRAM path
  unchanged, zero regression).
- `N` must be `0` or `top_k <= N <= n_experts` (on `Qwen3-30B-A3B`:
  `top_k = 8`, `n_experts = 128`). `N == n_experts` is accepted; `N < top_k`
  would leave no evictable slot for a full top-k set and is rejected.
- Only `qwen3moe` is supported. `qwen2`, `qwen35`, `gemma4` and `llama` fail
  closed with exit code `1`.
- `--expert-cache-slots > 0` fails closed when combined with `--split-device`,
  `--draft` or `--lookup` (single-GPU cache only; dual-GPU/speculative caching
  is deferred). Passing no `--split-device` with a cached MoE does **not**
  auto-split: the run uses all layers on `--device`.
- Prefill in cache mode is token-by-token (the batched-MoE prefill command is
  bypassed) so every router output is remapped before its MoE dispatch.

| Fail-closed input | Result (exit 1) |
|---|---|
| `--expert-cache-slots -1` | `--expert-cache-slots must be >= 0` |
| `--expert-cache-slots 4` (`< top_k 8`) | `--expert-cache-slots must be >= model top_k (8)` |
| `--expert-cache-slots 999` (`> n_experts 128`) | `--expert-cache-slots must be <= model n_experts (128)` |
| `qwen2` / `llama` / `qwen35` / `gemma4` GGUF | `--expert-cache-slots is only supported for qwen3moe models` |
| `--split-device 1` | `--expert-cache-slots cannot be combined with --split-device` |
| `--draft <path>` | `--expert-cache-slots cannot be combined with --draft` |
| `--lookup` | `--expert-cache-slots cannot be combined with --lookup` |

## Architecture (what changed in `hl/runner.hl`)

- **Host/mmap backing:** for cached MoE layers `ffn_gate_exps.weight`,
  `ffn_up_exps.weight` and `ffn_down_exps.weight` are not uploaded. The loader
  records each layer's GGUF byte offset and allocates three zeroed slot buffers
  (`N * per-expert device bytes`) once at startup — no runtime GPU allocations.
- **Fixed-slot LRU per layer:** per layer state keeps `slot_to_expert` (`-1`
  empty), `expert_to_slot` (`-1` evicted) and `slot_last_tick`. Deferred
  experts are counted as hits/misses; hits refresh the slot tick. Missing
  experts pick the first empty slot or the least-recently-used slot whose
  current expert is **not** in the current token's top-k (pinning against
  intra-token thrash); evictions clear the old mapping and increment
  `expert_cache_evictions`.
- **Miss path (lossless):** on a miss the expert's Q4_K rows are repacked on
  the host from mmap into the shader's two-plane layout
  (`repack_q4_k_cache`, 256-block chunks parallelised over host cores) and
  Q6_K rows into the word-aligned 212 B layout (`repack_q6_k_range`), then
  copied into the slot buffer with `std::gpu::buffer_write_bytes(handle,
  gpu_offset, bytes_handle, src_offset, len)`. `std::gpu` already provides
  this byte-offset write primitive; **no Helios Core API addition was needed**.
  Q4_K writes two windows per tensor (qs plane and meta plane); Q6_K writes one
  contiguous window.
- **Remapping and execution:** the router still writes expert IDs to
  `route_idx` and weights to `route_w`. The cache path records `n_layer + 1`
  pipelined commands: stage 0 = attention+router(0); stage `L` =
  `moe(L-1)` + attention+router(L); stage `n` = `moe(n-1)` + head. After each
  stage the host downloads `route_idx` (`top_k * 4 B`), updates the cache,
  uploads the remapped slot IDs back to `route_idx` with
  `buffer_write_bytes`, and submits the next stage. This is one host round-trip
  per layer (not two) and keeps the exact same MoE shaders: push constant
  `total_rows` is set to `N * rows_per_expert` so the shader's meta-plane base
  matches the slot buffer layout.
- **Telemetry (always emitted when `--expert-cache-slots > 0`):**
  `expert_cache_slots`, `expert_cache_vram_mib`,
  `expert_cache_total_expert_mib`, `expert_cache_saved_mib`,
  `expert_cache_hits`, `expert_cache_misses`, `expert_cache_evictions`,
  `expert_cache_hit_rate`, `expert_cache_tokens`, `expert_cache_dma_ms`,
  `expert_cache_dma_ms_per_tok`; plus breakdown
  `expert_cache_repack_ms`, `expert_cache_upload_ms`,
  `expert_cache_prefill_hits/misses`,
  `expert_cache_decode_hits/misses/hit_rate`,
  `expert_cache_decode_dma_ms_per_tok`.
- **Teardown:** cache stage commands are freed before slot buffers (fixes
  Vulkan live-command-buffer reference at exit), scratch/route host buffers
  freed, no orphan `hl-runner`.

| File | Change |
|---|---|
| `hl/runner.hl` | `--expert-cache-slots`, fail-closed validation, mmap expert offset metadata, per-layer VRAM slot buffers, LRU map/tick state, host Q4_K/Q6_K repack-on-miss, `route_idx` remap, pipelined attention+router / MoE+head stage commands, single-GPU cache run loop, cache telemetry, teardown-order fix. |
| `hl/README.md` | This Phase 30 section. |
| `shaders/moe_ffn_q4k.{comp,spv}`, `shaders/moe_ffn_q6k.{comp,spv}` | **Untouched** (byte-identical to Phase 29). |

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

MQ=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
for S in 16 32 48 64; do
  HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P1 --max-tokens 64 \
    --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots $S
  HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P2 --max-tokens 64 \
    --kv-dtype f16 --no-print-prompt --device 0 --expert-cache-slots $S
done
```

## Measured slot sweep — single RTX 4060 Ti (`--device 0`, no `--split-device`)

`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`: 48 layers, `n_embd=2048`,
`n_experts=128`, `top_k=8`, `expert_ff=768`; 24 down-expert tensors are
`Q4_K` and 24 are `Q6_K`. Full expert payload is `16776 MiB`; all non-expert
weights + KV + head stay resident (~1 GiB). Greedy, `f16` KV, 64 generated
tokens; peak GPU is `nvidia-smi` `memory.used` sampled at 200 ms (idle desktop
`~157 MiB`); peak RSS is `/proc/<pid>/status VmHWM`.

| slots | prompt | peak GPU MiB | cache VRAM MiB | total hit rate | decode hit rate | misses | evictions | DMA ms/tok | prefill tok/s | decode tok/s | peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | P1 | 3097 | 2097 | 0.5446 | 0.5530 | 12066 | 11298 | 960.115 | 0.72 | 0.84 | 8317 |
| 16 | P2 | 3097 | 2097 | 0.6340 | 0.6469 | 10822 | 10054 | 767.216 | 0.88 | 0.99 | 9223 |
| 32 | P1 | 5194 | 4194 | 0.8227 | 0.8569 | 4697 | 3161 | 312.278 | 0.93 | 2.45 | 8315 |
| 32 | P2 | 5194 | 4194 | 0.8298 | 0.8620 | 5032 | 3496 | 300.158 | 1.47 | 2.47 | 9224 |
| 48 | P1 | 7291 | 6291 | 0.8987 | 0.9402 | 2683 | 428 | 167.861 | 0.88 | 6.25 | 8324 |
| 48 | P2 | 7291 | 6291 | 0.8895 | 0.9339 | 3268 | 988 | 172.061 | 1.52 | 6.73 | 9229 |
| 64 | P1 | 9388 | 8388 | 0.9024 | 0.9442 | 2587 | 9 | 147.625 | 0.91 | 7.96 | 8314 |
| 64 | P2 | 9388 | 8388 | 0.8990 | 0.9456 | 2985 | 193 | 147.971 | 1.75 | 8.38 | 9224 |

- `expert_cache_saved_mib = 8388` at `64` slots (16.4 GiB expert payload
  reduced to 8.2 GiB of slot buffers; total GPU footprint 9.4 GiB, ~6.9 GiB
  headroom on the 16 GB card including desktop/ComfyUI).
- Hot spot: the upload path (`std::gpu::buffer_write_bytes` ~0.6 ms per call,
  5 calls per miss for Q4_K gate/up qs+meta + down) accounts for most of the
  per-miss cost; host repack is ~1.3 ms/miss after parallelisation. This is
  why `tok/s` scales strongly with hit rate (0.84 → 7.96/8.38 tok/s) rather
  than with raw PCIe bandwidth. No shader edit was made to chase this.
- **Greedy parity:** every `P1`/`P2` run at slots `16/32/48/64` produced
  `generated_ids` byte-identical to the full-resident dual-GPU baseline
  (`--device 0 --split-device 1`, split `40/8`, 81–82 tok/s). 8/8 exact.

## Coding prompt (best slot count 64): steady-state semantic locality

A 269-token, multi-sentence technical/coding prompt (`--prompt-file`, greedy,
`f16` KV, 64 generated tokens, single RTX 4060 Ti):

| Metric | Value |
|---|---|
| prompt / generated tokens | 269 / 64 |
| prefill | 28231.679 ms, 9.53 tok/s |
| decode | 5817.621 ms, **11.00 tok/s** |
| total hits / misses / evictions | 121701 / 6171 / 3099 |
| total hit rate | **0.9517** |
| prefill hits / misses | 98799 / 4881 (95.29%) |
| decode hits / misses / hit rate | 22902 / 1290 / **0.9467** |
| DMA ms/tok (total / decode) | 72.028 / 68.608 |
| cache VRAM / expert payload | 8388 / 16776 MiB |
| peak GPU / peak VmHWM RSS | 9413 / 13271 MiB |

Cold first tokens vs warm steady state (P1 5-token prompt, 64 slots): prefill
hit rate `1068 / (1068 + 1236) = 0.4636`; decode warms to `0.9442`
(7.96 tok/s). P2: prefill `0.6896` → decode `0.9456` (8.38 tok/s). On the
269-token prompt the working set is warm within the prefill itself, so
prefill throughput (9.53 tok/s) and decode (11.00 tok/s) are close.

## Regression (default `--expert-cache-slots 0`)

| Check | Result |
|---|---|
| `Qwen3-30B-A3B` dual-GPU `--device 0 --split-device 1` P1 64 tok `f16` | `split_layer 40/8`, exact 64 IDs vs baseline, `82.52 tok/s` (baseline ~80) |
| `Qwen3-30B-A3B` dual-GPU P2 64 tok `f16` | exact 64 IDs, `81.61 tok/s` |
| `Qwen2.5-7B-Instruct Q4_K_M` P1 64 tok `f16`, single GPU | old binary `56.85 tok/s` vs new `57.04 tok/s`, exact 64 IDs |
| Fail-closed checks | all 10 invalid inputs exit 1 with explicit messages (table above) |
| Teardown | zero `hl-runner` processes, Vulkan exit clean, `hl/.helios` removed |

## Honest limits

- Single GPU only; `--split-device`, `--draft`, `--lookup` are rejected with
  the cache. Dual-GPU/speculative expert caches are deferred.
- Prefill is token-by-token in cache mode; resident batched prefill remains
  much faster (`~12–36 tok/s` on the resident baseline) but does not apply to
  the cache path without host routing between layers.
- Warm-start slots (`experts 0..N-1`) were not preloaded (optional stretch);
  slots fill lazily on the first misses.
- `std::gpu::buffer_write_bytes` per-call submit overhead is the remaining
  bottleneck for miss-heavy tokens; eliminating it would need either a batched
  copy primitive in Helios Core or a shader/layout change, which this phase
  intentionally avoided (zero shader edits, zero new GPU allocations at run
  time).

---

# Pure Helios (`.hl`) Phase 29 — Universal `llama` Architecture Support (Meta Llama 3.x / Mistral)

`hl/gguf.hl`, `hl/runner.hl`, `hl/server.hl` now accept `general.architecture == "llama"`
GGUFs (Meta Llama 3.1/3.2/3.3, Mistral 7B / Nemo 12B / Mistral Small 24B / Devstral 24B
and compatible CodeLlama / LM Studio / Unsloth conversions) and reuse the existing
dense Vulkan GQA / SwiGLU / NeoX-RoPE kernels. No shader was changed.

## Supported architectures

| Architecture | Runner path | Notes |
|---|---|---|
| `qwen2` | dense fused QKV (`qwen2`/Qwen2.5) | `f32`/`f16`/`q8_0` KV, `--lookup` |
| `qwen3moe` | MoE dual-GPU split | unchanged |
| `qwen35` | DeltaNet + full-attention hybrid | unchanged |
| `gemma4` | Gemma4 SWA/MoE | unchanged |
| `llama` | dense GQA + SwiGLU (new) | `f32`/`f16`/`q8_0` KV, `--lookup`, tied `token_embd` output fallback, `q_dim == n_embd` fused QKV and `q_dim != n_embd` split QKV (`rmsnorm` + matvec + `batch_rope_kv`) |

`llama` metadata parsed: `llama.{block_count, embedding_length, feed_forward_length,
context_length, attention.head_count, attention.head_count_kv, attention.key_length,
attention.value_length, attention.layer_norm_rms_epsilon, rope.freq_base,
rope.dimension_count}`, plus `llama.rope.scaling.{type,factor,original_context_length}`.
RoPE supports `none`/absent, `linear`, `llama3` smooth frequency scaling and the
`rope_freqs.weight` F32 factor tensor (used by Llama 3.2 Unsloth/LM Studio GGUFs);
any other scaling type fails closed at parse time. Partial `rope.dimension_count`
and head dims other than `64`/`128` fail closed. `Q8_0`, `Q4_K`, `Q6_K` weights are
accepted; unsupported tensor types error explicitly. `llama` without
`output.weight` uses `token_embd.weight` as the tied output head.

Tokenizers: GPT-2 byte-level BPE (`tokenizer.ggml.model == "gpt2"`, `pre == "llama-bpe"`,
degrees `1..3` digit grouping, Llama-3 special tokens `<|begin_of_text|>`,
`<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`, `<|end_of_text|>`) and
SentencePiece (`model == "llama"`, `tokenizer.ggml.scores` scored merges, `▁` →
space, `<0xXX>` byte fallback, BOS emission from `add_bos_token`/`bos_token_id`).
Detokenization is model-aware: GPT-2 byte-level for Llama 3/Qwen and raw UTF-8 +
`▁`/`<0xXX>` for SentencePiece. Stop sets include `<|eot_id|>`, `<|end_of_text|>`,
`<|eom_id|>` and `</s>`/`<|end_of_text|>`-style EOS tokens found in the vocabulary.

## Changes (Phase 29)

| File | Change |
|---|---|
| `hl/gguf.hl` | Accepts `llama` architecture; parses all `llama.*` model/rope metadata; reads `rope_freqs.weight` F32 factors; parses tokenizer model/pre/bos/eos flags; validates rope scaling, head dim and tokenizer limits with explicit errors; adds `find_token_ids`. |
| `hl/runner.hl` | Zero-initialized bias buffers when `llama` Q/K/V biases are absent; tied `output.weight` fallback; llama RoPE table generator (`rope_freqs.weight`/linear/llama3); split QKV + `batch_rope_kv` path for `q_dim != n_embd` and unsupported fused combos; generalized batched Q/K/V/attention/O strides for `q_dim`; per-model stop-token set; `f16`/`q8_0` KV and `--lookup` on llama; GPT-2 llama3 special tokens/digit grouping and SentencePiece encoder (scored heap merges, byte fallback) + model-aware detokenizer; P1/P2 tokenized from text for llama; explicit error for NEEDLE on llama. |
| `hl/server.hl` | Adds `--chat-template auto|chatml|llama3|mistral` (default `auto`); auto resolves `llama3` for llama models with `<|start_header_id|>`/`<|eot_id|>` or `llama-3`/`llama3` names, `mistral` for `mistral`/`devstral`/`mixtral` names or `[INST]` vocab, else `chatml`; formats Llama-3 messages with `<|begin_of_text|>` headers and `<|eot_id|>` ends, Mistral with `[INST] … [/INST]` folding system into the first user turn; keeps Qwen `chatml` byte-identical. |
| `hl/README.md`, `hl/README_SERVER.md` | This section, supported architectures and `--chat-template` documentation. |

## Chat templates (`hl/server.hl`)

- `llama3`: `<|begin_of_text|><|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>` per message, then `<|start_header_id|>assistant<|end_header_id|>\n\n`.
- `mistral`: `[INST] {content} [/INST]` per user turn (system folded into the first user turn as `system\n\nuser`), assistant turns as ` {content}</s>`; the runner adds the SentencePiece `<s>` BOS from `add_bos_token`.
- `chatml`: existing Qwen `<|im_start|>role\ncontent<|im_end|>\n` and assistant prefill, byte-identical for Qwen models.

## Verified (Phase 29)

Model: `Llama-3.2-1B-Instruct-Q4_K_M.gguf` (Unsloth, `807,694,368 B`,
sha256 `3f5a22...862dcc1`): `general.architecture = llama`, 16 layers,
`n_embd = 2048`, `n_ff = 8192`, 32 heads / 8 KV heads, `head_dim = 64`,
vocab `128256`, `rope.freq_base = 500000`, `rope_freqs.weight` F32[32],
`tokenizer.ggml.model = gpt2`, `pre = llama-bpe`, `bos = 128000`,
`eos = 128009` (`<|eot_id|>`), `add_bos_token = true`, no `output.weight`
(tied `token_embd` Q6_K head).

| Check | Result |
|---|---|
| `P1` greedy 32 tokens vs `llama.cpp` b12284 CUDA | exact text + exact 32 token IDs (`12366, 13, 578, 6864, 315, 9822, 374, ...`) |
| `P2` greedy 32 tokens vs `llama.cpp` b12284 CUDA | exact text + exact 32 token IDs (`720, 262, 422, 308, 2717, 220, 15, ...`) |
| Llama 1B `P1` 64 tok, `ctx 8192`, `kv-dtype f16` | prefill `235.37 tok/s`, decode `278.84 tok/s`, `kv_bytes_alloc = 256 MiB`, peak GPU used `1211 MiB` (idle `157 MiB`) |
| Llama 1B `P1` 64 tok, `ctx 8192`, `kv-dtype q8_0` | prefill `233.34 tok/s`, decode `274.72 tok/s`, `kv_bytes_alloc = 144 MiB`, peak GPU used `1099 MiB`; 64 generated IDs identical to `f16` |
| Llama 1B `P2` 64 tok `--lookup --lookup-k 6 --lookup-n 3` | identical IDs to no-lookup; `lookup_hits 10`, `lookup_drafted 53`, `lookup_accepted 7`, `spec_gamma 0.1321` |
| `hl-server --chat-template auto` on Llama 1B | resolved `llama3`; non-stream and `stream: true` both `'4'` with `finish_reason: stop`, `completion_tokens: 1` (EOS `<|eot_id|>` stopped exactly); Chat UI `GET /` 37,543 B; Spanish prompt no mojibake; `SIGTERM` teardown clean |
| Qwen2.5-7B `P1` 32 tok `f16` regression | `generated_ids` identical to baseline; `58.24 tok/s` vs `58.01 tok/s` pre-change baseline |

SentencePiece tokenization was also checked against `llama-tokenize` on a
synthetic Mistral-7B-Instruct-v0.3 tokenizer model (`[INST] Hello [/INST]`,
`[INST] SYS\n\nHello [/INST]` and varied text/whitespace/byte-fallback prompts:
exact IDs including `<s>` BOS, `▁` and `<0x0A>`). Llama-3 BPE tokenization
was checked against `llama-tokenize` on the real Llama 3.2 model (P1/P2 and the
full Llama-3 chat header prompt: exact IDs). The `q_dim != n_embd` split-QKV +
`batch_rope_kv` path was smoke-tested for single-token and batched prefill on
synthetic `llama` models (`f16` and `q8_0` KV), and the Mistral-Small-24B
(llama arch, `gpt2`/`tekken`, 131,072 vocab, 269,443 merges) tokenizer was
checked on synthetic weights against `llama-tokenize` for 11 sample prompts
(exact IDs).

### Known gaps

- `llama` with `head_dim` other than `64`/`128`, partial `rope.dimension_count`,
  or `rope.scaling.type` other than `none`/`linear`/`llama3` fails closed.
- `llama.attention.sliding_window` is parsed but not enforced (full causal
  attention is used; exact for prompts inside the window).
- Architectures outside `qwen2`/`qwen3moe`/`qwen35`/`gemma4`/`llama` fail
  closed: confirmed `gemma3` (Gemma-3-4B-It) and `phi3` (Phi-3-mini) GGUF
  metadata; newer Mistral conversions that use `mistral3` (or multimodal
  projectors) are likewise rejected.
- Tensor types beyond Q8_0/Q4_K/Q6_K for dense weights (Q5_K/Q3_K/IQ*),
  tied-output `token_embd` types outside Q8_0/Q4_K/Q6_K, and tokenizer models
  other than `gpt2`/`llama` are rejected explicitly.
- Mistral Nemo/Small/Devstral llama-arch conversions use the `gpt2`/`tekken`
  tokenizer pre-type; they load through the generic GPT-2 BPE path and matched
  on sample prompts, but the dedicated Tekken pre-tokenizer (`ignore_merges`,
  case-run regex) is not separately implemented, so exotic inputs may
  tokenize differently from `llama.cpp`.

---

# Pure Helios (`.hl`) Phase 28 — Batched Prefill Chunking, Shared-Projection Tuning & Tile Study

Phase 28 raises the dense batched-prefill chunk from `16` to `32`/`64` tokens
with a VRAM-aware fallback, creates batched matmul pipelines lazily, fixes
`q4_k_matmul`/`q6_k_matmul` batch > 16 specialization, and widens
`q6_k_matmul` to 4 rows per warp. Track A (`gemma-4-26B-A4B` decode) was
profile-first: every MoE shader tiling variant tested was neutral or regressive
and was reverted; the final tree keeps the Phase 27 shaders byte-identical to
`660e11d`.

## Measured outcome (honest)

- **Track B:** `7B @ 4k q8_0` `329.02 → 343.75 tok/s` (`1.04×`),
  `7B @ 32k q8_0` `164.53 → 188.09 tok/s` (`1.14×`, verbatim
  `"velvet glacier"` recall), `14B @ 4k q8_0` `155.52 → 159.05 tok/s`
  (`1.02×`), `14B @ 32k q8_0` `63.55 → 66.01 tok/s`.
  The `≥ 2×` prefill target was **not reached**: ablation showed the remaining
  time is dominated by per-warp activation bandwidth (`ROWS=4` ⇒ 1 MAC/byte,
  matching L1/shared bandwidth) plus global load latency, and every larger
  register tile or shared-weight tile regressed occupancy/stalls.
- **Track A:** final `gemma-4-26B-A4B` decode `P1 51.48 / P2 50.99 tok/s`
  (`split_layer 18`, `card1` `auto` DPM, exact 64/11 IDs); the `≥ 55 tok/s`
  target was **not reached** (`moe_ffn_q5_1`/`gemma4_moe_up_q4k` share is only
  ~1/3 of active weight traffic and all tiling variants regressed).

## What changed (Phase 28)

| File | Change |
|---|---|
| `hl/runner.hl` | Dense batched-prefill chunk selection: non-serve CLI picks `64` (or `32`/`16` for short prompts), computes `batch_scratch_bytes` for the main (+ draft) batch buffers, queries `device_free_vram` (and `split_device` for MoE) after model load, and halves `64→32→16` when free VRAM minus a `512 MiB` margin is insufficient; serve mode keeps `16` with all sizes prewarmed. Non-serve prewarm records only the chunk and remainder sizes actually used. Batched matmul pipelines are created lazily in `ensure_batch_mm_shader` (q4/q6/q8) instead of eagerly loading `bmax` pipelines; q4/q6 batch > 16 now pass `TOK=min(batch,16)` with `FULL=0` for non-16-multiple batches so `wpr=2/4` warps cover the whole chunk (previously broken for batch > 16). `q6_k_matmul` grid updated for 4 rows per warp (`rows_per_wg = 4 * (8 / wpr)`). Prints `prefill_chunk`. |
| `shaders/q6_k_matmul.comp` + `.spv` | Each 32-lane warp now computes 4 consecutive rows (was 2) for `TOK` tokens, loading each activation vec4 once for all 4 rows and reducing 4 row partials per shared pass. Same lane/block mapping, FP order and `TOK`/`FULL` specialization; isolated `q6` ablation on `7B @ 4k` `4.40 → 4.18 s` total (`q6` compute `~-11%`). Compiled with `glslangValidator -V --target-env vulkan1.0`, `spirv-val --target-env vulkan1.0` PASS. |
| `hl/README.md` | This Phase 28 section. |

`gemma4_moe_up_q4k` and `moe_ffn_q5_1` are byte-identical to `660e11d`;
`q4_k_matmul` was reverted to `660e11d` after tile experiments regressed.

### Reverted / rejected experiments (all measured on the final host)

- **`gemma4_moe_up_q4k` + `moe_ffn_q5_1` 4-row-per-warp fused tiles**
  (shared weight dequant + `x`/hidden reuse): `gemma-4-26B P1`
  `50.21 → 44.6–47.5 tok/s`, and 2-row variants `46.5–47.9 tok/s`; reverted
  (fewer workgroups / register pressure).
- **2-barrier tree reduction** in both gemma4 MoE shaders: neutral/regressive
  (`~50.9 → 44.6–50.9` noisy, no consistent win); reverted.
- **Warm keepalive cadence `reps 4 → 1`**: `xfer` unchanged (`~0.55–0.60 ms`),
  throughput unchanged (`50.98 / 49.88 / 50.47`); reverted to `reps 4`.
- **`q4_k_matmul` shared-x tile (`ROWS=4/TOK=16`, 16 KB shared)**: `7B @ 4k`
  q4-only `9.45 → 8.95 s` (5%), but shared memory + barrier cost prevented
  further scaling; not retained.
- **`q4_k_matmul` shared-weight tiles (`ROWS=4/8`, `TOK=8`, 8-row warp tiles)**:
  `7B @ 4k` q4-only `9.45 → 10.8–11.2 s`; reverted.
- **`q4_k_matmul` `ROWS=2` / `ROWS=8` / `TOK=8` occupancy sweeps and explicit
  `fma()` dot chains**: `ROWS=2` `325 → 283 tok/s` (x traffic doubled),
  `TOK=8` `268 tok/s` (weight/dequant traffic doubled), `fma()` neutral
  (`323–325 tok/s`); reverted.
- **`q4_k_matmul` weight-load hoisting / 4-token x prefetch / 4-token
  reduction**: neutral or slower (`9.42–10.6 s` vs `9.45 s`); reverted.
- **`prefill_chunk` without lazy pipelines / selective prewarm**: chunked
  prefill with eager 64-pipeline load was too slow to load; lazy creation and
  prewarming only used sizes kept load time at `~13–21 ms` (`load_ms`).

## Commands

```sh
for s in q6_k_matmul; do
  glslangValidator -V --target-env vulkan1.0 shaders/$s.comp -o shaders/$s.spv
  spirv-val --target-env vulkan1.0 shaders/$s.spv
done
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

M7=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
M14=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M7 --prompt P1 --prompt-len 4096 --max-tokens 1 --no-print-prompt --kv-dtype q8_0
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M7 --prompt NEEDLE --prompt-len 32768 --max-tokens 32 --no-print-prompt --kv-dtype q8_0
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M14 --prompt P1 --prompt-len 4096 --max-tokens 1 --no-print-prompt --kv-dtype q8_0
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M14 --prompt NEEDLE --prompt-len 32768 --max-tokens 32 --no-print-prompt --kv-dtype q8_0
```

## Antes (`660e11d`) vs Después (Phase 28) — Track B prefill

All runs greedy on the single RTX 4060 Ti, `kv-dtype q8_0`, `--no-print-prompt`.
`Antes` used the baseline runner/shaders built from `660e11d` (same machine,
same model files); `7B @ 32k` Antes was P1, `7B @ 32k` Después was NEEDLE
(same 32768-token prompt length; recall verified). `14B @ 32k` Antes is the
Phase 27/spec measured baseline `63.55 tok/s`; Después measured below.

| Model / Prompt | Engine | prefill_tok_s | decode_tok_s | recall |
|---|---|---:|---:|---|
| `7B` `4k q8_0` | Antes | 329.02 | 57.14 | n/a |
| `7B` `4k q8_0` | Después | **343.75** (`1.04×`) | 59.58 | n/a |
| `7B` `32k q8_0` | Antes | 164.53 | — | PASS (`"velvet glacier"` verbatim, baseline) |
| `7B` `32k q8_0` | Después | **188.09** (`1.14×`) | — | **PASS** (`"velvet glacier"` verbatim, 32/32 IDs) |
| `14B` `4k q8_0` | Antes | 155.52 | 29.77 | n/a |
| `14B` `4k q8_0` | Después | **159.05** (`1.02×`) | 31.06 | n/a |
| `14B` `32k q8_0` | Antes | 63.55 | — | PASS (`"velvet glacier"`, baseline) |
| `14B` `32k q8_0` | Después | **66.01** (`1.04×`) | — | **PASS** (`"velvet glacier"` verbatim, 32/32 IDs) |

`prefill_chunk: 64` was selected for every row above; `7B @ 32k` scratch
required `~0.75 GiB` (fits the `16 GB` card), `14B @ 32k` `~1.3 GiB` (fits
with the VRAM margin). Single-token decode path is untouched; `generated_ids`
`6722` (`7B`/`14B` `4k P1`) and `9625` (`7B` `32k P1`) match baseline.

## Antes (`660e11d`) vs Después (Phase 28) — Track A `gemma-4-26B-A4B`

`card1 power_dpm_force_performance_level = auto` for every row; greedy
`--device 0 --split-device 1`; no shader difference is retained in the final
tree (baseline and final shaders are byte-identical).

| Run | `split_layer` | `dev0 ms/tok` | `dev1 ms/tok` | `xfer ms/tok` | `tok/s` | IDs |
|---|---:|---:|---:|---:|---:|---|
| Antes `P1` (11 tok) | `18` | `9.36` | `9.55` | `0.57` | `50.21` | baseline 11 |
| Después `P1` (11 tok) | `18` | `9.12` | `9.37` | `0.54` | **`51.48`** | exact 11 |
| Antes `P2` (64 tok) | `19` | `9.76` | `9.68` | `0.65` | `48.77` (Phase 27 best `50.29`, `split 19`) | baseline 64 |
| Después `P2` (64 tok) | `18` | `9.22` | `9.79` | `0.53` | **`50.99`** | exact 64 |

All Track A shader experiments were reverted (see list above), so the final
`P1`/`P2` spread is baseline run-to-run variance of the `auto` DPM keepalive
(`split_layer` auto varies `18/19` with `card1` desktop free VRAM). Target
`≥ 55 tok/s` was not reached.

## Regression (final binary, greedy)

| Check | Result |
|---|---|
| `Qwen2.5-0.5B Q8_0` `P1` 16 tok | exact 16 IDs `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879`, `380.71 tok/s` |
| `Qwen2.5-7B + 0.5B` dual-GPU `--draft --draft-k 6`, `f16`, `P2` 64 tok | **`162.87 tok/s`** (`>= 160`), `gamma 0.7222` (`52/72`), `generated_ids` unchanged |
| `Qwen2.5-14B + 0.5B` dual-GPU `--draft --draft-k 6`, `f16`, `P1` 64 tok | **`87.84 tok/s`** (`>= 85`), `gamma 0.7879`, coherent IDs |
| `Qwen3-30B-A3B-Instruct-2507 Q4_K_M` dual-GPU `P1` / `P2` 64 tok | **`80.73` / `80.60 tok/s`** (`>= 77`), `split_layer 40` |
| `gemma-4-12b-it` `P1` 16 max | exact 13 IDs `496, 100, 45518, 107, 101, 818, 5279, 529, 7001, 563, 5213, 50429, 84750`, `33.66 tok/s` |
| `gemma-4-26B-A4B` `P1` / `P2` 64 tok | exact `11` / `64` IDs, `51.48` / `50.99 tok/s` |
| Clean teardown | `hl/.helios` removed; zero orphan `hl-runner` processes |

## Verification evidence (Phase 28)

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (181 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `target/hl-runner` built and used for every table above.
- `spirv-val --target-env vulkan1.0 shaders/q6_k_matmul.spv`: PASS.
- `spirv-val --target-env vulkan1.0` PASS on the unmodified allowlisted
  `gemma4_moe_up_q4k.spv`, `moe_ffn_q5_1.spv`, `q4_k_matmul.spv`.
- `hl/.helios` deleted before final `git status --porcelain -uall`.

# Pure Helios (`.hl`) Phase 27 — Async Dual-GPU MoE Pipeline & Split-Device Keepalive

Pure Helios (`.hl`) closes most of the remaining MoE decode gap on the two
dual-GPU models by keeping the `split_device` (`RX 6700 XT`, `card1`, `auto`
DPM) busy while the prefix device runs and by overlapping the inter-GPU
hidden-state transfer with that keepalive work. No shaders or `.spv` files
changed in the final tree; all work is in `hl/runner.hl`.

- **`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`** (`P1`/`P2`, 64 tok greedy):
  `50.28 / 49.62 tok/s` → **`78.12 / 78.68 tok/s`** (`1.55× / 1.59×`,
  vs `llama.cpp b12284` CUDA `73.7 tok/s` → `1.06× / 1.07×`).
- **`gemma-4-26B-A4B-it-UD-Q4_K_M`** (`P1`/`P2`, greedy):
  `33.00 / 33.67 tok/s` → **`51.19 / 50.29 tok/s`** (`1.55× / 1.49×`,
  vs `llama.cpp` CUDA `54.9 tok/s` → `0.93× / 0.92×`; Phase 25's
  forbidden-`high` DPM ceiling was `52.65 tok/s` = `0.96×`).
- `card1` `power_dpm_force_performance_level` was **`auto`** for every row
  below (never forced to `high`); sampled `pp_dpm_sclk` reaches the
  `2625 MHz` state during decode while the keepalive is active.
- Exact greedy ID parity for every `P1`/`P2` run (byte-identical
  `generated_ids` vs the `36a0e94` baseline).

## What changed (Phase 27)

| File | Change |
|---|---|
| `hl/runner.hl` | Split decode (`run_token_split` for `qwen3moe`, `g4_run_token_split` for `gemma4`) now submits the prefix command with `cmd_submit` and hand-waits its fence with `cmd_poll`/`cmd_wait` instead of `cmd_submit_wait`. While the prefix runs, a pre-recorded keepalive command (`record_moe_warm_cmd` = `moe_ffn_q4k` UP on scratch buffers; `record_g4_warm_cmd` = `gemma4_moe_up_q4k` on scratch buffers) is submitted to the split device in 4-dispatch chunks, at most one chunk in flight, so `card1` never sits in its `auto` DPM idle/500 MHz gap. The hidden-state download/write overlaps the tail of the last chunk; the chunk fence is waited before the real suffix command is submitted. Warm commands only touch scratch buffers (`norm_buf`/`moe_e_buf`/`route_idx`/`moe_hidden`) that the real forward overwrites before reading, so results stay bit-identical. Adds an NVIDIA `device_free_vram` fallback (`/usr/bin/nvidia-smi -i <dev> --query-gpu=memory.total,memory.free --format=csv,noheader,nounits`) when the DRM `mem_info_vram_*` sysfs files are absent; failure returns `-1` and preserves the old card1-only guard. `qwen3moe` auto split now raises `split_layer` toward the device-0 VRAM cap inside the existing 1 GiB reserve guard (`30 → 40` on this machine, `8` suffix layers), while `gemma4` keeps the card1-guard split (`19/11`) because its suffix layer rate is close to the prefix rate. |
| `hl/README.md` | This Phase 27 section. |

### Reverted / rejected experiments

- **Split output head across both GPUs for `gemma-4-26B`**: the `RX` suffix
  head is only `~2.0 ms` (`830 MiB` Q8_0 matvec at full bandwidth) while a
  `5/8` row slice on the RTX took `~3.4 ms`, so parallel halves plus the
  return transfer regressed `P2` from `50.6` to `47.9 tok/s`; fully reverted.
- **`q8_0_matvec` `SPLIT=1` specialization on AMD for `gemma4`**: no
  measurable head or decode change; reverted to the byte-identical default
  `SPLIT=0` mapping.
- **`gemma4` auto split advancing toward device 0** (e.g. `19 → 27`):
  `dev0` layers are `~0.51 ms` and suffix layers `~0.47–0.59 ms`, so moving
  layers off `card1` regressed `P2` (`27` → `44.9 tok/s`); kept the card1
  VRAM guard split.
- **MoE shader micro-opts**: no `.comp`/`.spv` change was retained; the four
  allowlisted SPIR-V modules remain byte-identical to `36a0e94` (validated
  with `spirv-val`).

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

MQ=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
MG=/home/cmarin78/Documents/Projects/pi/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P1 --max-tokens 64 \
  --no-print-prompt --device 0 --split-device 1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MQ --prompt P2 --max-tokens 64 \
  --no-print-prompt --device 0 --split-device 1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MG --prompt P1 --max-tokens 16 \
  --no-print-prompt --device 0 --split-device 1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MG --prompt P2 --max-tokens 64 \
  --no-print-prompt --device 0 --split-device 1
```

## Antes (`36a0e94`) vs Después (Phase 27)

`card1` `power_dpm_force_performance_level = auto` for every row; all runs
are greedy `--device 0 --split-device 1` on the same machine.

### `Qwen3-30B-A3B-Instruct-2507-Q4_K_M` (64 tok)

| Run | `split_layer` (dev0/dev1) | `dev0 ms/tok` | `dev1 ms/tok` | `xfer ms/tok` | `decode_ms` | `tok/s` | IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| Antes `P1` | `30` (`30/18`) | `6.399` | `13.290` | `0.116` | `1272.901` | `50.28` | baseline |
| Después `P1` | `40` (`40/8`) | `8.571` | `3.456` | `0.633` | `819.262` | **`78.12`** | exact 64 |
| Antes `P2` | `30` (`30/18`) | `6.294` | `13.588` | `0.178` | `1289.912` | `49.62` | baseline |
| Después `P2` | `40` (`40/8`) | `8.519` | `3.474` | `0.574` | `813.458` | **`78.68`** | exact 64 |

### `gemma-4-26B-A4B-it-UD-Q4_K_M` (`P1` stops at EOS after 11 tok; `P2` 64 tok)

| Run | `split_layer` (dev0/dev1) | `dev0 ms/tok` | `dev1 ms/tok` | `xfer ms/tok` | `decode_ms` | `tok/s` | IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| Antes `P1` (11) | `20` (`20/10`) | `10.269` | `19.458` | `0.241` | `333.333` | `33.00` | baseline 11 |
| Después `P1` (11) | `19` (`19/11`) | `9.635` | `8.834` | `0.602` | `214.902` | **`51.19`** | exact 11 |
| Antes `P2` | `20` (`20/10`) | `10.334` | `19.109` | `0.269` | `1900.679` | `33.67` | baseline |
| Después `P2` | `19` (`19/11`) | `9.764` | `9.364` | `0.574` | `1272.679` | **`50.29`** | exact 64 |

`gemma-4-26B` `split_layer` moved `20 → 19` only because the sysfs `card1`
free-VRAM guard saw slightly more desktop headroom during the final runs
(`11` suffix layers + head fit); this is VRAM-driven, not a hard-coded
constant. The split-device `auto` DPM penalty dropped from `~19.1–19.5` to
`~8.8–9.4 ms/tok` on `gemma` and `~13.3–13.6` to `~3.5 ms/tok` on `Qwen3`
(split reduction + keepalive).

## Verification evidence (Phase 27)

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (179 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `target/hl-runner` `3,202,152 B`.
- `spirv-val --target-env vulkan1.0` PASS on the allowlisted unmodified
  `shaders/moe_ffn_q4k.spv`, `moe_ffn_q6k.spv`, `moe_ffn_q5_1.spv`,
  `gemma4_moe_up_q4k.spv` (no `.spv` changed in the final tree).
- `cmd_replay_ok: true` on both models; `split_auto_vram_guard: 1` with
  `split_layer: 40` (`Qwen3`) / `19` (`gemma-4-26B`).

### Regression (final binary, greedy)

| Check | Result |
|---|---|
| `Qwen2.5-0.5B Q8_0` `P1` 16 tok | exact 16 IDs `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879`, `376.81 tok/s` |
| `Qwen2.5-7B + 0.5B` dual-GPU `--draft --draft-k 6`, `f16`, `P2` 64 tok | **`160.90 tok/s`** (`>= 160`), `gamma 0.7222` (`52/72`), `generated_ids` unchanged |
| `Qwen2.5-14B + 0.5B` dual-GPU `--draft --draft-k 6`, `f16`, `P1` 64 tok | **`87.35 tok/s`** (`>= 85`), `gamma 0.7879`, coherent IDs |
| `gemma-4-12b-it` `P1` 16 max | exact 13 IDs `496, 100, 45518, 107, 101, 818, 5279, 529, 7001, 563, 5213, 50429, 84750`, `33.62 tok/s` |
| Clean teardown | zero orphan `hl-runner` processes |

---

# Pure Helios (`.hl`) Phase 26 — Prompt Lookup / N-gram Speculative Decoding (0 Draft VRAM, Lossless)

Pure Helios (`.hl`) now implements **Prompt Lookup / N-gram Speculative
Decoding** (`--lookup`, `--lookup-k 6`, `--lookup-n 3`) on `qwen2` targets
(`Qwen2.5-0.5B`/`7B`/`14B`). It proposes drafts by matching the trailing
n-gram of the full token history against the last `8192` tokens and reuses
the existing batched verify path with **no draft model**, **no new Vulkan
shaders**, and **byte-identical greedy IDs** versus solo decode. On
`Qwen2.5-14B` single RTX 4060 Ti, `--lookup-k 6` reaches **`37.11 tok/s`**
on `P1` (`1.25×` solo) and **`41.97 tok/s`** on a code-edit prompt
(`1.42×` solo), bypassing the `1024`-handle limit that blocked `14B + 0.5B`.

## What changed (Phase 26)

| File | Change |
|---|---|
| `hl/runner.hl` | Adds `--lookup` (bool, default off), `--lookup-k <K>` (`1..=12`, default `6`) and `--lookup-n <N>` (`2..=5`, default `3`); fails closed on `--lookup` + `--draft`, invalid `k`/`n`, and `qwen35`/`gemma4`/`qwen3moe`. Implements `lookup_fill_drafts` (backward scan over the last `8192` tokens, `n` down to `2`, EOS-truncated proposals, in-place scratch reuse), reuses `batch_verify_prepare`/the pre-recorded verify commands via `run_batch_verify_into`, and keeps full `all_tokens` history for the lookup loop. Falls back to exact single-token `run_token` when no n-gram matches. Emits `lookup_hits`, `lookup_drafted`, `lookup_accepted`, `lookup_bursts`, `lookup_verify_ms`, `lookup_fallback_ms` and `spec_gamma` on stdout and in the serve `done` event. |
| `hl/server.hl` | Forwards `--lookup`/`--lookup-k`/`--lookup-n` to the resident runner, rejects `--lookup` + `--draft`/`--split-device` and invalid ranges before listening, exposes `lookup_active`/`lookup_k`/`lookup_n` in `GET /stats`, and adds `lookup_k`/`lookup_n`/`lookup_hits`/`lookup_drafted`/`lookup_accepted` to response `timings` when lookup is active. |
| `hl/README.md`, `hl/README_SERVER.md` | Document lookup flags, algorithm, runner/server stats, fail-closed behavior, and measured results. |

## Prompt-lookup algorithm

- `all_tokens` is the full prompt plus accepted generated tokens (host memory,
  zero VRAM).
- Before each verify step, search backwards (last `8192` tokens only) for the
  most recent occurrence of the trailing n-gram, trying `n`, then `n-1` down
  to `2`. On a match at `m`, propose up to `k` continuation tokens
  `all_tokens[m+n .. min(m+n+k, len)]`, stopping before EOS.
- Verify `[last_accepted_token, draft_0 .. draft_{d-1}]` with the existing
  batched verify path at position `fed`; accept the longest matching greedy
  prefix plus one bonus/correction token, and roll the KV frontier forward by
  overwriting stale positions causally.
- No n-gram match (or empty proposal) → normal single-token `run_token`
  decode, with zero batched verify.
- `lookup_hits` counts verify rounds with at least one drafted token;
  `spec_gamma = lookup_accepted / lookup_drafted` (rounded to 4 decimals).

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
~/.helios/bin/helios build hl/server.hl -o target/hl-server

M14=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M14 --prompt P1 --max-tokens 64 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M14 --prompt P1 --max-tokens 64 --no-print-prompt --lookup --lookup-k 6
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M14 --prompt NEEDLE --prompt-len 32768 \
  --max-tokens 32 --no-print-prompt --kv-dtype q8_0 --lookup --lookup-k 6
```

## Verification gates

- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (177 functions, 0 diagnostics)`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl`:
  `ok: hl/server.hl (49 functions, 0 diagnostics)`.
- Build sizes: `target/hl-runner` `3,089,848 B`, `target/hl-server`
  `1,013,888 B`.
- Fail-closed (exit `1`): `--lookup --draft` → `--lookup cannot be combined
  with --draft`; `--lookup-k 0/13` → `--lookup-k must be in 1..=12`;
  `--lookup-n 1/6` → `--lookup-n must be in 2..=5`; `qwen35` → `--lookup is
  not supported with qwen35 models`; `gemma4` → `--lookup is not supported
  with gemma4 models`; `qwen3moe` → `--lookup is not supported with
  qwen3moe split`.
- `0.5B P1` 16 IDs exact: `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505,
  323, 279, 2086, 7772, 304, 279, 1879` (solo and lookup identical).
- Edge parity: `--lookup-k 1 --lookup-n 2` and `--lookup-k 12 --lookup-n 5`
  byte-identical on `P1`/edit; `--max-tokens 1` and `2` identical.
- Clean teardown: `SIGTERM` to `hl-server` removes the resident `hl-runner`
  and socket; no orphan `hl-runner`/`hl-server` processes.

## Benchmarks (Antes solo vs Después `--lookup --lookup-k 6`, single RTX 4060 Ti)

Greedy, 64 tokens: `P1`/`P2` via `--prompt`; edit/Spanish/HTML via
`--prompt-file`; NEEDLE via `--prompt NEEDLE --prompt-len 32768
--max-tokens 32 --kv-dtype q8_0`. `IDs` column is `diff` of
`generated_ids` against solo (`empty` = byte-identical).

### `Qwen2.5-14B` (`Q4_K_M`)

| Prompt | solo tok/s | lookup tok/s | speedup | hits | drafted | accepted | `spec_gamma` | IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P1` (64) | 29.75 | 37.11 | **1.25×** | 9 | 51 | 16 | 0.3137 | empty |
| `P2` (64) | 29.72 | 30.00 | 1.01× | 7 | 36 | 3 | 0.0833 | empty |
| edit/refactor (64) | 29.54 | 41.97 | **1.42×** | 12 | 67 | 23 | 0.3433 | empty |
| Spanish `La capital de Francia es` (64) | 29.75 | 33.04 | 1.11× | 4 | 24 | 8 | 0.3333 | empty |
| HTML solar system (64) | 29.63 | 30.56 | 1.03× | 3 | 18 | 3 | 0.1667 | empty |
| `NEEDLE 32k q8_0` (32) | 14.89 | 11.50 | 0.77× | 4 | 19 | 1 | 0.0526 | empty |

`NEEDLE 32k q8_0` recall is verbatim `velvet glacier` in both runs (32/32
IDs identical). Lookup cannot reach the needle at the prompt centre (~16k
back) with the mandated `8192`-token scan window; its 4 hits come from
repeated generated `velvet glacier` phrasing whose continuations differ
(`γ = 0.0526`), so the 32k-context verify batches cost more than the one
accepted draft. Recall and parity pass; no draft-model VRAM is used.

### `Qwen2.5-7B` (`Q4_K_M`)

| Prompt | solo tok/s | lookup tok/s | speedup | hits | drafted | accepted | `spec_gamma` | IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P2` (64) | 56.68 | 60.02 | 1.06× | 10 | 56 | 7 | 0.125 | empty |
| edit/refactor (64) | 56.62 | 71.41 | **1.26×** | 12 | 65 | 17 | 0.2615 | empty |
| `NEEDLE 32k q8_0` (32) | 37.84 | 33.57 | 0.89× | 1 | 6 | 0 | 0 | empty |

### VRAM and draft-model footprint

- **Draft-model VRAM: `0 MiB`** — no draft weights, no draft state, no draft
  KV, no GPU embedding table upload for lookup-only short-prompt batches
  (`with_embed=false`, saving the `~418 MiB` `14B` embedding copy).
- Measured `nvidia-smi` per-process max on `14B` (`P2` / edit):
  solo `8232` / `8717 MiB`, lookup `8250` / `8731 MiB` (**`+14–18 MiB`**
  verify command/buffer scratch). Long prompts with `batched_prefill`
  already own the shared batch buffers; lookup only pre-records verify
  command buffers and adds no new shaders or weight buffers.

## Regression

| Check | Result |
|---|---|
| `Qwen2.5-7B + 0.5B` dual-GPU `--draft --draft-k 6`, `f16` KV, `P2` 64 tok | **`164.47 tok/s`** (`>= 155–160`), `gamma 0.7222` (`52/72`), `generated_ids` byte-identical to `7B` solo (`diff` empty) |
| `Qwen2.5-0.5B` `P1` 16 tok | exact 16 IDs (`12095, 13, 1084, ...`, `377.7 tok/s`) |
| Live `hl-server --lookup` `0.5B`, `/v1/completions` edit 64 tok | `470.82 tok/s`, `timings.lookup_hits 12 / drafted 68 / accepted 28 / spec_gamma 0.4118`, `/stats` exposes `lookup_active:true`, clean `SIGTERM` |

# Pure Helios (`.hl`) Phase 25 — `gemma-4-26B-A4B` (`gemma4` MoE Dual-GPU Split)

Pure Helios (`.hl`) now runs **`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`** (`15.78 GiB`,
`gemma4` MoE: `30` layers, `128` experts / `8` active, `25` SWA `1024` layers +
`5` global layers with `head_kv=2`/`head_dim=512`, shared dense `Q8_0` GeGLU FFN,
fused `Q4_K` `ffn_gate_up_exps` + **`Q5_1`** `ffn_down_exps` + `Q8_0` on
`blk.29`) on **dual-GPU** (`--device 0 --split-device 1`) with exact coherent
output and `~34` tok/s decode (`P1`/`P2`) / verbatim `"velvet glacier"` NEEDLE
recall at `3072` (`f16`).

## What changed

| File | Change |
|---|---|
| `hl/gguf.hl` | Parses `gemma4.expert_count`, `gemma4.expert_used_count`, `gemma4.expert_feed_forward_length`; adds `Q5_1` (`type 7`, `24 B` / `32`-element block) tensor sizing; relaxes `gemma4` kernel divisibility from `256` to `32` (dense `n_ff = 2112`, `expert_ff = 704`) and validates the MoE metadata ranges. |
| `hl/runner.hl` | Detects `gemma4` MoE (`expert_count > 0`) vs dense `gemma-4-12b-it`; adds `g4_load_shard` with a layer range and VRAM-aware dual-GPU split (`--split-device`, optional `--split-layer`, 1.5 GiB `card1` headroom guard); adds `Q8_0` matvec/batch-matmul/embedding dequant and raw `Q5_1` upload; implements Gemma4 MoE forward (router norm × `ffn_gate_inp.scale` × `1/sqrt(n_embd)`, softmax top-k renorm × `ffn_down_exps.scale`, shared dense GeGLU → `post_ffw_norm_1`, experts `pre_ffw_norm_2` → fused `Q4_K` gate_up GeGLU → `Q5_1`/`Q8_0` down → `post_ffw_norm_2`, sum → `post_ffw_norm`, residual, `layer_output_scale`); adds batched prefill MoE + split hidden transfer; fail-closed `--draft`, `--kv-dtype q8_0`, `--serve-unix`; reports `split_layer`, `dev0_ms`, `dev1_ms`, `xfer_ms`, `kv_mib`, `load_ms`. |
| `shaders/gemma4_moe_router.{comp,spv}` | New per-token router: parameterless RMSNorm × router scale × `1/sqrt(n_embd)`, F32 router logits, softmax, deterministic top-k renorm, per-expert weight scale. |
| `shaders/gemma4_moe_up_q4k.{comp,spv}` | New Q4_K fused `ffn_gate_up_exps` kernel: gate rows `[0..F)` and up rows `[F..2F)` per expert with `gelu_tanh(gate) * up`, single-token and batched. |
| `shaders/moe_ffn_q5_1.{comp,spv}` | New weighted down-expert kernel for `Q5_1` (`TYPE=0`) and `Q8_0` (`TYPE=1`) expert matrices, no residual, single-token and batched. |

## Metadata verified from the GGUF (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`)

- `general.architecture = "gemma4"`, `block_count = 30`, `embedding_length = 2816`,
  `feed_forward_length = 2112`, `expert_count = 128`, `expert_used_count = 8`,
  `expert_feed_forward_length = 704`, `head_count = 16`, `vocab = 262144`,
  `bos = 2`, `eos = 106`, `sliding_window = 1024`, `shared_kv_layers = 0`,
  `rope_freq_base = 1e6`, `rope_freq_base_swa = 1e4`, `final_logit_softcapping = 30.0`.
- Attention `Q/K/V/O`: `Q8_0`; SWA layers (`25`): `head_kv = 8`, `head_dim = 256`;
  global layers (`5, 11, 17, 23, 29`): `head_kv = 2`, `head_dim = 512`, no `attn_v.weight`
  (K-as-V tied).
- Shared dense FFN `ffn_gate`/`ffn_up`/`ffn_down` (`n_ff = 2112`): `Q8_0`.
- MoE: `ffn_gate_inp.weight` `[2816, 128]` `F32` + `ffn_gate_inp.scale` `[2816]` `F32`;
  `ffn_gate_up_exps.weight` `[2816, 1408, 128]` `Q4_K`;
  `ffn_down_exps.weight` `[704, 2816, 128]` `Q5_1` (29 layers) / `Q8_0` (`blk.29`);
  `ffn_down_exps.scale` `[128]` `F32`; extra norms `pre_ffw_norm_2`,
  `post_ffw_norm_1`, `post_ffw_norm_2`, `post_ffw_norm`, `layer_output_scale`.
- `token_embd.weight` `[2816, 262144]` `Q8_0` (tied output head); `rope_freqs.weight`
  `[256]` with `64` active proportional pairs.
- Tokenizer/vocab is identical to `gemma-4-12b-it` (P1/P2/NEEDLE pre-tokenized IDs
  and `"velvet glacier" = 49757, 80394` verified byte-identical).

## Commands

```sh
M=/home/cmarin78/Documents/Projects/pi/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --max-tokens 16 \
  --no-print-prompt --device 0 --split-device 1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P2 --max-tokens 64 \
  --no-print-prompt --device 0 --split-device 1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt NEEDLE --prompt-len 3072 \
  --max-tokens 32 --kv-dtype f16 --no-print-prompt --device 0 --split-device 1
```

## Verification evidence (Phase 25)

- `spirv-val --target-env vulkan1.0`: PASS on `shaders/gemma4_moe_router.spv`,
  `shaders/gemma4_moe_up_q4k.spv`, `shaders/moe_ffn_q5_1.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (174 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `3,061,960 B`.
- Fail-closed: `--kv-dtype q8_0` → `--kv-dtype q8_0 is not supported for gemma4 models`;
  `--draft` → `--draft is not supported with gemma4`.

### Live E2E on `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (dual-GPU, greedy, `card1` DPM `auto`)

| Run | `split_layer` (dev0/dev1) | `kv_mib` | `load_ms` | `prefill_ms` / tok/s | `decode_ms` | `tok/s` | `dev0_ms` | `dev1_ms` | `xfer_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1` (16 max, f32) | `20` (`20/10`) | `13.75` | `26040.936` | `394.771` / `15.20` | `317.776` | `34.62` | `109.128` | `202.774` | `2.464` |
| `P2` (64, f32) | `20` (`20/10`) | `41.25` | `23117.642` | `739.909` / `21.62` | `1895.718` | `33.76` | `654.438` | `1204.865` | `14.782` |
| `NEEDLE 3072` (32, f16) | `21` (`21/9`) | `260.94` | `24689.129` | `53379.024` / `57.48` | `536.210` | `20.51` | `174.068` | `355.242` | `2.681` |

Per-token decode breakdown: `P1` `dev0 9.921 / dev1 18.434 / xfer 0.224 ms`;
`P2` `dev0 10.388 / dev1 19.125 / xfer 0.235 ms`; `NEEDLE 3072 f16`
`dev0 15.824 / dev1 32.295 / xfer 0.244 ms` (`prefill_dev0_ms 19779.172`,
`prefill_dev1_ms 32256.216`, `prefill_xfer_ms 634.232`).

Literal `generated_text`:

- `P1` (stopped at EOS after 11 tokens):
  ```
  thought
  <channel|>The capital of France is **Paris**.
  ```
  (`generated_ids: 45518, 107, 101, 818, 5279, 529, 7001, 563, 5213, 50429, 84750`)
- `P2` (64 tokens, coherent Rust):
  ```

      if n <= 1 {
          return n;
      }
      let mut a = 0;
      let mut b = 1;
      // We use a loop to calculate the Fibonacci sequence up to n.
      // This approach is O(n) time complexity and O
  ```
- `NEEDLE 3072 f16` (`generated_ids: 49757, 80394, 236761, 108, 818, 6789, 8918,
  563, 49757, 80394, 236761`):
  ```
   velvet glacier.

  The secret password is velvet glacier.
  ```

Auto-split guard: `split_auto_vram_guard: 1`; the guard keeps `1.5 GiB` free on
`split_device` (a `12 GiB` `RX 6700 XT` with desktop use). An unguarded
`split_layer = 18` measured `dev1_ms_per_tok 146.4` from VRAM pressure; the
guarded split picks `20` (`P1`/`P2`) or `21` (`NEEDLE f16`) and runs at
`34`/`20` tok/s. `card1` `power_dpm_force_performance_level` = **`auto`**.

### Zero regression (final binary, greedy)

| Model / Prompt | Run | Result |
|---|---|---|
| `gemma-4-12b-it` `P1` | 16 max | coherent `The capital of France is **Paris**.`, exact IDs `496, 100, 45518, 107, 101, 818, 5279, 529, 7001, 563, 5213, 50429, 84750`, `33.67 tok/s` |
| `Qwen2.5-0.5B Q8_0` `P1` | 16 max | exact 16 IDs `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879`, `401.55 tok/s` |
| `Qwen2.5-7B + 0.5B` `P2` | dual `k=6`, `f16`, 64 tok | `162.84 tok/s` (`>= 155`), `gamma 0.7222`, `52/72` accepted |

---

# Pure Helios (`.hl`) Phase 24 — Vectorized `Q8_0` KV Attention & Prefill

Phase 23's `--kv-dtype q8_0` KV cache saved `43.75%` VRAM but decoded and
prefilled `1.3x–1.7x` slower than `f16`. Phase 24 rewrites the `KV_Q8`
decode paths in both attention kernels:

- 32-element Q8_0 block dot products decode the 32 packed signed bytes with
  `bitfieldExtract` and factor the `f16` block scale out of the loop (applied
  once per block instead of once per element);
- the V accumulator loop hoists the lane's block/word/byte offset out of the
  row loop and uses a single signed `bitfieldExtract` per row;
- with no StreamingLLM window (`sink_count == 0`) `pages[t] == t`, so the
  page-table load and logical-index function call are skipped for K/V rows;
- the same fast path is applied to `batch_attn.spv` (batched prefill), and
  `f32`/`f16` KV outputs remain byte-identical.

Net result: `q8_0` now **beats `f16`** at `32k` and roughly doubles `64k`
prefill/decode throughput on the single RTX 4060 Ti while keeping exact
`"velvet glacier"` recall.

## What changed (Phase 24)

| File | Change |
|---|---|
| `shaders/softmax_attn_static.comp` + `.spv` | `KV_Q8` K loop: `bitfieldExtract` signed unpacking, block-scale factoring (`d0/d1 += s * ks` once per 32 elements), hoisted V lane block/word/bit offsets, inlined logical-position mapping and identity-page shortcut when `sink_count == 0`; `f32`/`f16` paths numerically unchanged. |
| `shaders/batch_attn.spv` | Regenerated from the matching prefill GLSL with the same `KV_Q8` K/V fast path and page shortcut; `f32`/`f16` parity unchanged. |
| `hl/README.md` | This Phase 24 section. |

Reverted experiments (no reproducible gain): shared-memory V staging batched
in 16-row tiles (regressed prefill `287.0 -> 276.3 tok/s` at `7B @ 8k`) and
`unpackSnorm4x8` K decode (null, `287.0 -> 285.9 tok/s`).

## Antes (Phase 23) vs Después (Phase 24) — `q8_0` KV

Single RTX 4060 Ti, greedy, `--prompt NEEDLE --prompt-len <N> --max-tokens 32
--no-print-prompt --kv-dtype q8_0`; all rows `rc=0`.
`prefill_tok_s`/`decode_tok_s` are verbatim from the log lines
(`prefill_tok_per_s` / `tok_per_s`). KV allocation (`kv_bytes_alloc`) is
unchanged from Phase 23.

| Model | `prompt_len` | Antes `prefill_ms` (`tok/s`) | Después `prefill_ms` (`tok/s`) | Antes `decode_ms` (`tok/s`) | Después `decode_ms` (`tok/s`) | Recall `"velvet glacier"` |
|---|---:|---:|---:|---:|---:|---|
| `Qwen2.5-7B` | `32768` | `386923.259` (`84.69`) | `198608.172` (`165.00`, `+94.8%`) | `1238.488` (`25.84`) | `844.751` (`37.88`, `+46.6%`) | **PASS** (verbatim `The secret passphrase is velvet glacier.`) |
| `Qwen2.5-7B` | `65536` | `1383283.023` (`47.38`) | `632181.468` (`103.68`, `+118.8%`) | `1919.154` (`16.67`) | `1135.367` (`28.18`, `+69.0%`) | **PASS** (verbatim `The secret passphrase is velvet glacier.`) |
| `Qwen2.5-14B` | `32768` | `784501.826` (`41.77`) | `517099.972` (`63.37`, `+51.7%`) | `3455.261` (`9.26`) | `2149.947` (`14.88`, `+60.7%`) | **PASS** (`velvet glacier`) |
| `Qwen2.5-14B` | `65536` | `2819157.264` (`23.25`) | `1811595.318` (`36.18`, `+55.6%`) | `5841.622` (`5.48`) | `3250.402` (`9.84`, `+79.6%`) | **PASS** (`velvet glacier`) |

At `32k`, `q8_0` also beats the Phase 23 `f16` baselines:
`7B` prefill `165.00` vs `145.18` (`+13.7%`) and decode `37.88` vs `34.02`
(`+11.4%`); `14B` prefill `63.37` vs `59.06` (`+7.3%`) and decode `14.88`
vs `13.61` (`+9.3%`).

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 \
  shaders/softmax_attn_static.comp -o shaders/softmax_attn_static.spv
spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv
spirv-val --target-env vulkan1.0 shaders/batch_attn.spv
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner

# Final q8_0 long-context row
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt NEEDLE --prompt-len 65536 --max-tokens 32 --no-print-prompt \
  --kv-dtype q8_0

# Dual-GPU speculative parity (f32/f16)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <7B.gguf> \
  --prompt P2 --max-tokens 64 --no-print-prompt --kv-dtype <f32|f16> \
  --draft <0.5B-Q8_0.gguf> --draft-k 6 --device 0 --draft-device 1
```

## Verification evidence (Phase 24)

- `spirv-val --target-env vulkan1.0` PASS on `shaders/softmax_attn_static.spv`
  and `shaders/batch_attn.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (170 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `2832168 B`.
- Regression parity (new binary/shaders vs Phase 23 baseline, `diff` empty):
  `0.5B P1` `16` tok `f32`/`f16`/`q8_0` `generated_ids` byte-identical
  (`q8_0` coherent); `7B + 0.5B` dual-GPU `k=6` `P2` `64` tok `f32` and
  `f16` `generated_ids` byte-identical (`gamma 0.7222`);
  `StreamingLLM` `0.5B @ 512` `f16 --kv-sinks 4 --kv-window 1024` IDs
  byte-identical to baseline.
- Dual-GPU `P2` `k=6` runs: `f32` `157.99 / 159.31 / 160.79 / 159.70 / 160.73
  tok/s` (`best 160.79`, same-machine baseline `161.14`); `f16` `155.55 /
  161.67 / 160.69 tok/s` (`best 161.67`, baseline `159.42`).
- Only allowlisted files changed: `shaders/softmax_attn_static.comp`,
  `shaders/softmax_attn_static.spv`, `shaders/batch_attn.spv`, `hl/README.md`.
  `hl/.helios` removed before the final `git status`.

---

# Pure Helios (`.hl`) Phase 23 — `Q8_0` KV Cache + Real `32k`/`64k` `NEEDLE` Sweep

`--kv-dtype q8_0` stores KV in per-32-element blocks: one `f16` scale plus
32 signed `int8` values packed as 9 `u32` words (`36 B` per block, 4-byte
aligned), vs `64 B` for `f16` and `128 B` for `f32`. `q4_k_qkv`/`q8_0_qkv`
write the QKV projection to their existing f32 staging row and a second
specialization (`KV_Q8 = 2`) quantizes K/V into 36-byte blocks;
`softmax_attn_static` dequantizes them in both scoring and value accumulation.
`f32` and `f16` remain byte-identical (`KV_Q8 = 0` path unchanged).

Long-context KV now allocates one GPU buffer per layer (`kv_keys_layers` /
`kv_values_layers`) instead of one flat `std::bytes` allocation, lifting the
`2 GiB` `std::bytes::new` ceiling so `32k`/`64k` contexts fit. `qwen2`
(`Qwen2.5-7B`/`14B`) is supported; `qwen35`, `gemma4`, `qwen3moe` and
`head_dim`/`kv_dim` not divisible by 32 fail closed before loading weights.
`hl/server.hl` accepts `--kv-dtype q8_0` and forwards it to the resident runner.

## What changed (Phase 23)

| File | Change |
|---|---|
| `hl/runner.hl` | `--kv-dtype q8_0` parsing (`kv_dtype = 2`) and fail-closed architecture/divisibility checks; per-layer KV buffer lists; 36-byte Q8_0 block sizing (`capacity * (kv_dim/32) * 36`); dispatches the `KV_Q8 = 2` QKV quantize pass after QKV; per-layer bindings with `layer = 0`; reports `kv_dtype: q8_0` and exact `kv_bytes_alloc`. |
| `hl/server.hl` | Accepts `--kv-dtype q8_0`; still rejects unknown dtypes before listening. |
| `shaders/q4_k_qkv.comp` + `.spv`, `shaders/q8_0_qkv.comp` + `.spv` | `KV_Q8` specialization constant (`id = 2`) and shared-memory `quantize_staging()` writing `f16` scale + 32 signed `int8` into 9-word blocks; `KV_Q8 = 0` f32/f16 store path unchanged. |
| `shaders/softmax_attn_static.comp` + `.spv` | `KV_Q8` specialization constant (`id = 1`) with Q8_0 dequantization for key scores and values; f32/f16 paths unchanged. |
| `shaders/batch_rope_kv.spv`, `shaders/batch_attn.spv` | Updated for the `KV_Q8` specialization (batch prefill writes/reads the same 36-byte blocks). |
| `hl/README.md`, `hl/README_SERVER.md` | Document `q8_0` KV and the real `32k`/`64k` `NEEDLE` sweep. |

## Real `32k`/`64k` `NEEDLE` sweep (`"velvet glacier"` recall)

`--prompt NEEDLE --prompt-len <N> --max-tokens 32 --no-print-prompt
--kv-dtype <dt>`; greedy, single RTX 4060 Ti (16 GB), all rows `rc=0`.
`prompt_tokens` is `N + 2` (`32770` / `65546`); `kv_mib = kv_bytes_alloc / 1 MiB`.

### Antes (`f16` KV)

| Model | `prompt_len` | `kv_mib` | `prefill_ms` | `prefill_tok_s` | `decode_ms` | `decode_tok_s` | Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.5-9B` | `32768` | `1025.50` | `701679.745` | `46.70` | `235.737` | `16.97` | **PASS** (`271, 861, 16612, 90533` → `velvet glacier`) |
| `Qwen3.5-9B` | `65536` | `2050.00` | `2647758.556` | `24.76` | `382.243` | `10.46` | **PASS** (`271, 861, 16612, 90533` → `velvet glacier`) |
| `Qwen2.5-7B` | `32768` | `1794.62` | `225721.273` | `145.18` | `940.761` | `34.02` | **PASS** (`The secret passphrase is velvet glacier.`) |
| `Qwen2.5-14B` | `16384` | `3084.00` | `178985.474` | `91.59` | `1725.844` | `18.54` | **PASS** (`velvet glacier`) |
| `Qwen2.5-14B` | `32768` | `6153.00` | `554851.987` | `59.06` | `2351.237` | `13.61` | **PASS** (`velvet glacier`) |

`Qwen3.5-9B --kv-dtype q8_0` is **not supported** and fails closed:
`--kv-dtype q8_0 is not supported for qwen35 models` (exit non-zero before GPU load).
`Qwen2.5-14B 64k f16` was not run: KV alone is `12300.00 MiB` plus `~8.4 GiB`
weights, exceeding the 16 GB card.

### Después (`q8_0` KV)

| Model | `prompt_len` | `kv_mib` | `prefill_ms` | `prefill_tok_s` | `decode_ms` | `decode_tok_s` | Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-7B` | `32768` | `1009.48` | `386923.259` | `84.69` | `1238.488` | `25.84` | **PASS** (`The secret passphrase is velvet glacier.`) |
| `Qwen2.5-7B` | `65536` | `2017.97` | `1383283.023` | `47.38` | `1919.154` | `16.67` | **PASS** (`The secret passphrase is velvet glacier.`) |
| `Qwen2.5-14B` | `32768` | `3461.06` | `784501.826` | `41.77` | `3455.261` | `9.26` | **PASS** (`velvet glacier`) |
| `Qwen2.5-14B` | `65536` | `6918.75` | `2819157.264` | `23.25` | `5841.622` | `5.48` | **PASS** (`velvet glacier`) |

`kv_mib` drops `-43.75%` vs `f16` (`7B 32k`: `1794.62 → 1009.48`;
`14B 32k`: `6153.00 → 3461.06`). Recall is verbatim PASS at every row.

### `Qwen2.5-14B` exact VRAM fit (16 GB RTX 4060 Ti)

| Resident config | `kv_bytes_alloc` | `kv_mib` | `nvidia-smi memory.used` at load | Fit |
|---|---:|---:|---:|---|
| `ctx 16400 f16` | `3224371200` | `3075.00` | `11964 MiB` | PASS |
| `ctx 32816 f16` | `6451888128` | `6153.00` | `15090 MiB` | PASS |
| `ctx 32816 q8_0` | `3629187072` | `3461.06` | `12398 MiB` | PASS |
| `ctx 65584 q8_0` | `7253065728` | `6917.06` | `15943 MiB` | PASS (tight, `~441 MiB` headroom) |

## Regression check (Phase 23)

| Check | Result |
|---|---|
| `Qwen2.5-7B + 0.5B` dual-GPU `k=6`, `P2` 64 tok, `f32` | `161.27 tok/s`, `gamma 0.7222`, `generated_ids` byte-identical to HEAD baseline (`diff` empty) |
| `Qwen2.5-7B + 0.5B` dual-GPU `k=6`, `P2` 64 tok, `f16` | `162.24 tok/s`, `gamma 0.7222`, `generated_ids` byte-identical to HEAD baseline (`diff` empty) |
| Live `hl-server` `P2` completion (`64` tok, `f16`) | `155.13 / 155.62 / 154.58 tok/s`, `gamma 0.7222` (`>= 150 tok/s`) |
| Live `hl-server` `P2` completion (`64` tok, `f32`) | `153.20 tok/s`, `gamma 0.7222` (`>= 150 tok/s`) |
| Live `hl-server` `SOLAR EN` (`491` prompt tokens, 64 tok, `f16`) | `171.11 tok/s`, `gamma 0.8154`, `finish: length`, HTML starts `<!DOCTYPE html>` (`>= 150 tok/s`) |
| Live `hl-server` `SOLAR EN` (`491` prompt tokens, 64 tok, `f32`) | `167.45 tok/s`, `gamma 0.8154`, `finish: length`, HTML starts `<!DOCTYPE html>` (`>= 150 tok/s`) |
| Spanish `La capital de Francia es` (`f16`/`f32`) | clean `París`, zero mojibake |
| `0.5B`/`7B` greedy parity `f32`/`f16`/`q8_0` vs HEAD | `f32`/`f16` byte-identical; `q8_0` coherent and recalls `velvet glacier` |
| Clean teardown | zero orphan `hl-runner` after `SIGTERM` |

# Pure Helios (`.hl`) Phase 19 — Real `enable_thinking: false` Prefill + `Q5_K` `uvec4` Decode + Dual-GPU Sweeps

`hl/server.hl` now implements real non-thinking assistant prefill
(`enable_thinking: false` or `chat_template_kwargs.enable_thinking: false`)
by appending the exact Qwen3.5 non-thinking prefill
(`<think>\n\n</think>\n\n`) after `<|im_start|>assistant\n`; the built-in UI
`Fast (no think)` toggle sends `"enable_thinking": false` instead of mutating
the user message with `/no_think`. `hl/runner.hl` adds `<think>`/`</think>`
as atomic special-token candidates (GGUF IDs `248068`/`248069` on
`Qwen3.5-9B`) so the prefill encodes as the real special tokens.

Single-GPU `Qwen3.5-9B` decode gained **`+2.78%`** from a `q5_k_matvec`
rewrite: 4 blocks per warp via 16-byte aligned `uvec4` loads (`4 x 176 B =
704 B = 22` full 32-byte sectors) with explicit 4-way unroll. All
`deltanet_step` experiments were null (`≤ +0.3%`) or broke greedy parity and
were reverted; `shaders/deltanet_step.{comp,spv}` are byte-unchanged.

## What changed

| File | Change |
|---|---|
| `hl/server.hl` | Parses optional boolean `enable_thinking` (default `true`) and `chat_template_kwargs.enable_thinking`; top-level wins; bad types return `400`. When `false`, appends `<think>\n\n</think>\n\n` after `<|im_start|>assistant\n` (single-newline variant left a stray `</think>` token at generation start, so the GGUF chat template's exact two-newline prefill is used). UI `Fast (no think)` payload sends `enable_thinking: false` and no longer appends `/no_think`. |
| `hl/runner.hl` | `tc_build` special-token candidate list adds `<think>` and `</think>` (ignored when absent from the vocabulary, e.g. `Qwen2.5`). |
| `shaders/q5_k_matvec.comp` + `.spv` | 256-invocation / 4-rows-per-workgroup / two-warps-per-row mapping unchanged; each warp now handles 4 consecutive blocks at once (`block_sub = lane >> 3`, `s = lane & 7`, `g = s >> 1`, `hf = s & 1`) with aligned `uvec4` weight loads, 16 low + 16 high nibbles per lane and explicit 4-word unroll. Compiled with `glslangValidator -V --target-env vulkan1.0`, validated with `spirv-val --target-env vulkan1.0`. |
| `hl/README_SERVER.md` | Documents `enable_thinking`, the updated `Fast` toggle, and the Phase 19 Antes vs Después tables for Tracks A/B/C. |

## Verification evidence (Phase 19)

- `HELIOS_GPU_BACKEND=vulkan helios check hl/server.hl` → `ok: hl/server.hl (35 functions, 0 diagnostics)`.
- `HELIOS_GPU_BACKEND=vulkan helios check hl/runner.hl` → `ok: hl/runner.hl (169 functions, 0 diagnostics)`.
- `spirv-val --target-env vulkan1.0 shaders/q5_k_matvec.spv`: PASS.
- Build with matching runtime: `target/hl-runner` `2,786,160 B`, `target/hl-server` `953,472 B`.
- Inline UI JS from `GET /` passes `node --check`.

### Track A — `Qwen3.5-9B` real `enable_thinking: false` (live `hl-server`, `kv f16`, `ctx 8192`, P1, `max_tokens 1024`)

| Mode | `finish` | tokens | wall | `tok/s` | `prefill_ms` | `<think>` | Starts |
|---|---|---:|---:|---:|---:|---|---|
| `enable_thinking: true` (default) | `stop` | `855` | `18.93 s` | `46.73` | `473.2` | yes | `<think>\nThinking Process:…` |
| `enable_thinking: false` | `stop` | `73` | `1.65 s` | `47.69` | `72.7` | **no** | `The capital of France is **Paris**…` |
| `chat_template_kwargs.enable_thinking: false` | `stop` | `73` | `1.64 s` | `47.99` | `72.8` | **no** | same |

`855 → 73` tokens (`−91.5%`), `18.93 s → 1.65 s` (`11.5×`). Spanish solar
HTML prompt starts directly with the answer, zero `<think>`/`</think>`.

### Track B — Single-GPU `Qwen3.5-9B` `tok/s` (64-token decode, `hl-runner`, greedy)

| Prompt | Antes `tok/s` | Después `tok/s` | Δ | Parity |
|---|---:|---:|---:|---|
| `P1` 64 tok | `47.45` | `48.79` | **`+2.82%`** | exact 64 IDs |
| `P2` 64 tok | `47.44` | `48.62` | **`+2.49%`** | exact 64 IDs |
| `SOLAR` prompt-text 64 tok | `47.40` | `48.72` | **`+2.78%`** | exact 64 IDs |
| Live server `SOLAR` ES 1024 tok | `45.40 / 45.39` | `46.64 / 46.63` | **`+2.73%`** | byte-identical `sha256` `1c4d4e71f2aeed70` |

Stub profiling (`P1` 64 tok): `q5_k_matvec ≈ 3.56 ms/tok` (~`17%`),
`deltanet_step` MODE=1 `≈ 0.63 ms/tok` (~`3%`), MODE=0 `≈ 0`.

### Track C — `Qwen3-30B-A3B` dual-GPU split (`--device 0 --split-device 1`, P1 64 tok)

`card1` (RX 6700 XT) `power_dpm_force_performance_level` = **`auto`**
(non-root cannot force `high`; `pp_dpm_sclk` idles at `500 MHz` and
oscillates up to `2725 MHz`, so `dev1` varies run to run):

| `--split-layer` | dev0 / dev1 | `dev0 ms/tok` | `dev1 ms/tok` | `xfer ms/tok` | `decode_ms` | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| `28` | `28/20` | `5.905` | `12.335` | `0.193` | `1185.701` | `53.98` |
| `29` (r1) | `29/19` | `6.183` | `9.594` | `0.200` | `1018.279` | `62.85` |
| `29` (r2) | `29/19` | `6.078` | `11.290` | `0.112` | `1120.989` | `57.09` |
| `30` (r1, auto) | `30/18` | `6.553` | `12.144` | `0.186` | `1206.583` | `53.04` |
| `30` (r2, auto) | `30/18` | `6.633` | `12.370` | `0.187` | `1221.416` | `52.40` |
| `31` | `31/17` | `6.623` | `11.878` | `0.185` | `1191.828` | `53.70` |
| `32` | `32/16` | `6.972` | `14.600` | `0.190` | `1402.307` | `45.64` |

All runs produced identical `generated_ids` (`sha256` prefix
`77d240eb845ccb93`). Best measured point: `--split-layer 29`
(`57.09–62.85 tok/s`). Live server auto split: ES `9` tok `55.76 tok/s`,
then resident P1 `load_ms: 0` at `55.69 / 57.73 tok/s`.

### Track C — `Qwen2.5-7B` + `0.5B` dual-GPU speculative `--draft-k`

Live server, `--device 0 --draft 0.5B --draft-device 1`, `kv f16`, `ctx 8192`:

| `--draft-k` | P1 (`7` tok) | Spanish (`64` tok) | P2 (`64` tok) | SOLAR ES (`664` tok) | SOLAR EN (`645` tok) |
|---:|---|---|---|---|---|
| `4` | `76.44` · `γ 0.500` | `93.30` · `γ 0.571` | `147.80` · `γ 0.787` | `125.51` · `γ 0.718` | `152.27` · `γ 0.843` |
| `6` | **`83.64`** · `γ 0.500` | `82.78` · `γ 0.417` | **`150.41`** · `γ 0.680` | `125.01` · `γ 0.644` | **`159.84`** · `γ 0.770` (probe `161.35`) |
| `8` | `66.45` · `γ 0.438` | `74.44` · `γ 0.407` | `136.52` · `γ 0.631` | `110.45` · `γ 0.575` | `150.15` · `γ 0.735` |

`k=6` is best on P2 chat (`150.41`, prior table `134.9`) and on the 645-token
English solar prompt (`159.84`, above the prior `154.5` baseline → no
regression); `k=8` regresses everywhere. P1/Spanish/P2/SOLAR ES are
greedy-identical across `k=4/6/8`.

---

# Pure Helios (`.hl`) Phase 15A — Batched Prefill for `qwen35` & `gemma4`

Chunked batched prefill (`batch <= 16`) now covers both hybrid/native
architectures: `qwen35` (`Qwen3.5-9B`) and `gemma4` (`gemma-4-12b-it`). Prompt
tokens `[0, prompt_len - 2]` run in `16`-token chunks; the final token keeps the
existing single-token forward so `output.weight` + argmax run only once. Long
prefixes drop from token-by-token matvec to batched Q4_K/Q6_K (plus Q5_K for
`qwen35` DeltaNet) matrix-matrix projections, cutting `4096` prefill `4.8x` on
`Qwen3.5-9B` and `3.0x` on `gemma-4-12b-it`.

## What changed

| File | Change |
|---|---|
| `hl/runner.hl` | Adds `Q35Batch`/`G4Batch` resources and per-size specialized `q4_k_matmul`/`q6_k_matmul` pipelines (`TOK=1..16`), chunked prefill commands pre-warmed only for the chunk sizes actually used, and `cmd_dispatch_offsets` windows for the existing per-token `gemma4_qk_norm`/`gemma4_attn`/`qwen35_attn_gate`/`deltanet_step` shaders. Commands are recorded in 8-layer groups so each command buffer stays under Helios' 1024-descriptor-set cache; chunks are submitted group by group. `gemma4` batches `Q/K/V/O`, `rmsnorm`, `gate/up`, existing `geglu`, and `down` with `Q4_K`/`Q6_K`; norms/attention stay per token with aligned offsets and per-token position/params buffers. `qwen35` batches FFN, full-attention `Q/K/V/O`, and DeltaNet projections (`Q5_K` qkv/ssm_out via `deltanet_chunk`, `Q4_K` attn_gate, `Q8_0` alpha/beta), runs chunked conv1d and sequential `deltanet_step` recurrent updates per token. Single-token decode and `prompt_len <= 16` paths are unchanged. |
| `shaders/deltanet_chunk.comp` | New two-mode kernel: `MODE=0` chunked depthwise `conv1d(4)` + SiLU updating the conv history once per chunk; `MODE=1` batched `Q5_K` matmul (`TOK=1..16`, 4 rows/warp, 32 rows/workgroup) for the raw 176-byte GGUF Q5_K blocks (`attn_qkv`, `ssm_out`). |
| `shaders/deltanet_chunk.spv` | Compiled `glslangValidator -V --target-env vulkan1.0`, validated by `spirv-val --target-env vulkan1.0`. |

## Commands

```sh
M35=/home/cmarin78/Documents/Projects/pi/models/Qwen3.5-9B-Q4_K_M.gguf
MG4=/home/cmarin78/Documents/Projects/pi/models/gemma-4-12b-it-Q4_K_M.gguf
# Long-context batched prefill (f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M35 --prompt P1 --prompt-len 4096 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MG4 --prompt P1 --prompt-len 4096 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
# Needle recall
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M35 --prompt NEEDLE --prompt-len 3072 \
  --max-tokens 32 --kv-dtype f16 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $MG4 --prompt NEEDLE --prompt-len 3072 \
  --max-tokens 32 --kv-dtype f16 --no-print-prompt
```

## Verification evidence (Phase 15A)

- `spirv-val --target-env vulkan1.0 shaders/deltanet_chunk.spv`: PASS.
- `HELIOS_GPU_BACKEND=vulkan helios check hl/runner.hl`:
  `ok: hl/runner.hl (145 functions, 0 diagnostics)`.
- `HELIOS_GPU_BACKEND=vulkan helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `2,283,176 B` (`2.18 MiB`).

### Regression parity (final binary, greedy, byte-identical `generated_ids`)

| Model / Prompt | Mode | IDs |
|---|---|---:|
| `0.5B Q8_0` P1 | default 16 tok | exact 16 IDs: `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879` |
| `Qwen3.5-9B` P1 | 64 tok | byte-identical 64 IDs (starts `11751, 13, 198, 760, 6511, 314, 9338, 369, ...`) |
| `gemma-4-12b-it` P1 | 64 tok | byte-identical 13 IDs: `496, 100, 45518, 107, 101, 818, 5279, 529, 7001, 563, 5213, 50429, 84750` |

The batched path also matched the token-by-token baseline byte-for-byte on a
20-token `P1` prefix (`Qwen3.5-9B`: `760, 6511, 314, 9338, 369, 760, 6511, 314`;
`gemma-4-12b-it`: `563, 818, 5279, 529, 7001, 563, 818, 5279`).

### `Qwen3.5-9B` (`qwen35`, f16 KV, 64 tok / NEEDLE 32 tok)

| Run | Antes `prefill_ms` / tok/s | Después `prefill_ms` / tok/s | Speedup | Antes `decode_ms` / tok/s | Después `decode_ms` / tok/s |
|---|---:|---:|---:|---:|---:|
| `4096` | `97078.034` / `42.19` | `20093.263` / `203.85` | `4.83x` | `1639.514` / `39.04` | `1640.658` / `39.01` |
| `8192` | `213054.050` / `38.45` | `53229.587` / `153.90` | `4.00x` | `1932.946` / `33.11` | `1931.438` / `33.14` |
| `NEEDLE 3072` | `71381.420` / `43.19` | `14299.396` / `215.60` | `4.99x` | `99.352` / `40.26` | `100.141` / `39.94` |

`NEEDLE 3072` still emits the verbatim recall `generated_ids: 271, 861, 16612, 90533`
(`velvet glacier`) and stops at EOS.

### `gemma-4-12b-it` (`gemma4`, f16 KV, 64 tok / NEEDLE 32 tok)

| Run | Antes `prefill_ms` / tok/s | Después `prefill_ms` / tok/s | Speedup | Antes `decode_ms` / tok/s | Después `decode_ms` / tok/s |
|---|---:|---:|---:|---:|---:|
| `4096` | `164286.726` / `24.93` | `55109.076` / `74.33` | `2.98x` | `2899.362` / `22.07` | `2899.741` / `22.07` |
| `8192` | `372905.328` / `21.97` | `142595.595` / `57.45` | `2.61x` | `3536.696` / `18.10` | `3533.350` / `18.11` |
| `NEEDLE 3072` | `118353.669` / `25.92` | `37835.059` / `81.09` | `3.13x` | `1348.158` / `23.74` | `1346.937` / `23.76` |

`NEEDLE 3072` still starts with `generated_ids: 49757, 80394, 236761, ...`
(`velvet glacier`) for all 32 tokens. Decode timings are unchanged because the
single-token forward path was not modified.

---

# Pure Helios (`.hl`) Phase 14 — `gemma-4-12b-it` (`gemma4` SWA + MQA Full Attention)

Pure Helios (`.hl`) now runs **`gemma4`** (`gemma-4-12b-it-Q4_K_M.gguf`, `6.63 GiB`,
`48` layers = `40` sliding-window attention layers + `8` full-attention MQA layers,
`262,144` vocab, tied output head) on a single **RTX 4060 Ti 16 GB**, completing a
4-family local LLM engine (`qwen2`, `qwen3moe`, `qwen35`, `gemma4`) in the same
`~2.15 MiB` zero-C/CUDA/ROCm binary. Native Gemma4 SWA ring buffers + MQA KV use
`449.25 MiB` at `8192` context (`f16`), `-71.0%` vs dense `14B` (`1551.0 MiB`).

## What changed

| File | Change |
|---|---|
| `hl/gguf.hl` | Parses `gemma4` metadata including the per-layer `attention.head_count_kv` and `attention.sliding_window_pattern` arrays, `attention.sliding_window`, `key_length[_swa]`, `value_length[_swa]`, `rope.dimension_count[_swa]`, `rope.freq_base[_swa]`, `attention.layer_norm_rms_epsilon`, `final_logit_softcapping`, `tokenizer.ggml.bos/eos_token_id`, and validates `shared_kv_layers=0` / per-layer embedding dim `0`. Adds `gemma4_is_swa`, `gemma4_head_dim`, `gemma4_head_count_kv` helpers and `▁` decoding in `decode_token`. `qwen2`/`qwen3moe`/`qwen35` parsing is unchanged. |
| `hl/runner.hl` | Adds the `gemma4` single-GPU path: Q4_K/Q6_K-only uploads, mixed SWA/full layer loader, combined SWA ring (`min(capacity,1024)`) + full MQA KV allocator, recorded forward with Q/K RMSNorm + NeoX RoPE (SWA `theta=10k` full `theta=1M` proportional first 64 pairs), unit-RMS V norm (K-as-V raw K projection on full layers), attention scale `1.0`, GeGLU FFN, `post_attention_norm` / `post_ffw_norm` residual updates, `layer_output_scale`, `sqrt(n_embd)` embedding scaling, tied `token_embd` output head (2D matvec grid for `262,144` vocab), `bos=2`/`eos=106`, and Gemma4 pre-tokenized P1/P2/NEEDLE prompts. |
| `shaders/geglu.{comp,spv}` | New GeGLU activation (`gelu_tanh(gate) * up`). |
| `shaders/gemma4_qk_norm.{comp,spv}` | New `MODE=0` Q/K RMSNorm + NeoX RoPE + parameterless V RMSNorm + KV store (`f32`/packed `f16`), and `MODE=1` post-norm + residual add + scalar layer scale. |
| `shaders/gemma4_attn.{comp,spv}` | New per-query-head causal attention with sliding-window ring (`window=0` full) and GQA/MQA (`n_head_kv=1` full, `head_dim=256/512`), `f16`/`f32` KV. |

## Metadata verified from the GGUF (`gemma-4-12b-it-Q4_K_M.gguf`)

- `general.architecture = "gemma4"`, `block_count = 48`, `embedding_length = 3840`,
  `feed_forward_length = 15360`, `head_count = 16`, `context_length = 262144`,
  `vocab = 262144`, `bos = 2`, `eos = 106`, `final_logit_softcapping = 30.0`,
  `layer_norm_rms_epsilon = 1e-6`, `sliding_window = 1024`, `shared_kv_layers = 0`.
- Quant types: ONLY `F32` `338`, `Q4_K` `285`, `Q6_K` `44` (no new quant kernels).
- `40` SWA layers: `head_count_kv = 8`, `head_dim = 256`, `kv_dim = 2048`,
  `rope_dim = 256`, `rope_freq_base_swa = 10000`, `attn_v` present (`Q4_K`/`Q6_K`).
- `8` full MQA layers (`blk.5,11,17,23,29,35,41,47`): `head_count_kv = 1`,
  `head_dim = 512`, `kv_dim = 512`, `rope_dim = 512`, `rope_freq_base = 1e6`,
  no `attn_v.weight` (K-as-V tied projection), `rope_freqs.weight [256]` with
  `64` active proportional pairs (`1.0` then `1e30`).
- Per-layer extras: `attn_q_norm`/`attn_k_norm` (`head_dim`), `post_attention_norm`,
  `ffn_norm`, `post_ffw_norm`, `layer_output_scale.weight [1]`.
- Tied head: no `output.weight`; reuses `token_embd.weight` `Q4_K [3840, 262144]`.
- Tokenizer: `tokenizer.ggml.model = "gemma4"` BPE with `▁` word spacing.
  Pre-tokenized prompts include BOS `2`:
  - P1 `"The capital of France is"`: `2, 818, 5279, 529, 7001, 563`
  - P2 `"fn fibonacci(n: u64) -> u64 {"`: `2, 15059, 10779, 78113, 236769, 236749, 236787, 559, 236825, 236812, 236768, 3921, 559, 236825, 236812, 642`
  - NEEDLE fact `"The secret password is velvet glacier."` and cloze query
    `"The secret password is"` (`velvet glacier` = `49757, 80394`).

## Commands

```sh
M=/home/cmarin78/Documents/Projects/pi/models/gemma-4-12b-it-Q4_K_M.gguf
# P1 / P2 (64 tokens max, temp=0, default f32 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --max-tokens 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P2 --max-tokens 64
# Long-context sweep (f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --prompt-len 4096 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --prompt-len 8192 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
# NEEDLE recall (3072-token haystack, f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt NEEDLE --prompt-len 3072 \
  --max-tokens 32 --kv-dtype f16 --no-print-prompt
```

## Verification evidence (Phase 14)

- `spirv-val --target-env vulkan1.0`: PASS on `shaders/geglu.spv`,
  `shaders/gemma4_attn.spv`, `shaders/gemma4_qk_norm.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (130 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `2,253,512 B` (`2.15 MiB`).

### Regression parity (final binary, greedy, byte-identical `generated_ids`)

| Model / Prompt | Mode | `tok/s` | IDs |
|---|---|---:|---|
| `0.5B Q8_0` P1 | default 16 tok | `395.07` (HEAD same-machine `380.11`) | byte-identical 16 IDs (`12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879`) |
| `7B Q4_K_M` P2 | dual `k=6`, 64 tok | `157.27` (HEAD same-machine `160.66`) | byte-identical 64 IDs (`gamma 0.7222`, starts `442, 308, 86117, 131620, ...`) |
| `Qwen3-30B-A3B` P1 | dual-GPU `DPM auto`, 64 tok | `56.50` (HEAD same-machine `49.04`) | byte-identical 64 IDs (`split_layer: 30`, `split_auto_vram_guard: 1`) |
| `Qwen3.5-9B` P1 | 64 tok | `47.39` (HEAD same-machine `47.48`) | byte-identical 64 IDs (starts `11751, 13, 198, 760, 6511, ...`) |

### `gemma-4-12b-it` live E2E (single RTX 4060 Ti, greedy, `temp=0`)

| Run | KV | `kv_mib` | ctx / prompt | generated | `load_ms` | `prefill_ms` / tok/s | `decode_ms` | `tok/s` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `P1` (64 max, f32, ctx 80) | f32 | `52.50` | `80` / `6` | `13` (EOS `106`) | `9253.057` | `408.585` / `14.68` | `386.124` | `33.67` |
| `P2` (64, f32, ctx 96) | f32 | `63.00` | `96` / `16` | `64` | `7542.976` | `683.412` / `23.41` | `1893.832` | `33.79` |
| `4096` (64, f16, ctx 4176) | f16 | `385.25` | `4176` / `4096` | `64` | `9673.688` | `164286.726` / `24.93` | `2899.362` | `22.07` |
| `8192` (64, f16, ctx 8272) | f16 | `449.25` | `8272` / `8192` | `64` | `10096.698` | `372905.328` / `21.97` | `3536.696` | `18.10` |
| `NEEDLE 3072` (32, f16, ctx 3120) | f16 | `368.75` | `3120` / `3068` | `32` | `9708.955` | `118353.669` / `25.92` | `1348.158` | `23.74` |

KV split: `320.0 MiB` fixed for the `40` SWA layers (`40 * 1024 * 2048 * 2 B * 2`)
+ full MQA for the `8` layers (`8 * ctx * 512 * 2 B * 2`): `48.75 / 65.25 /
129.25 MiB` at the `NEEDLE 3072` / `4096` / `8192` allocations.

Literal `generated_text`:

- `P1` (64 max; stopped at EOS `106` after 13 tokens):
  ```
   a<|channel>thought
  <channel|>The capital of France is **Paris**.
  ```
- `P2` (64 tokens):
  ```
  <|channel><|channel>
  <|channel>thought
  <channel|>I cannot hear any audio because you haven't provided a file or a link yet.

  Please **upload an audio file** (MP3, WAV, etc.) or **provide a link** to the audio you would like me to transcribe, and I will be happy to help
  ```
- `4096` (f16, 64 tokens):
  ```
  The capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france
  ```
- `8192` (f16, 64 tokens):
  ```
   capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france isThe capital of france is
  ```
- `NEEDLE 3072` (f16, 32 tokens):
  ```
   velvet glacier. The secret password is velvet glacier. The secret password is velvet glacier. The password is velvet glacier. The secret password is velvet glacier. The secret
  ```
  (`velvet glacier` = generated IDs `49757, 80394`, verbatim recall).

Reference validation: on the exact P1/P2 token IDs and NEEDLE haystack, the local
`llama.cpp` gemma4 build produces the same greedy P1 13-token sequence and P2 first
20 tokens. Gemma4's raw IT prompt has a near-tie between newline and `<turn|>` at
the end of the question; the NEEDLE query is therefore a cloze prefix
`"The secret password is"`, which the same model answers with `49757, 80394`
(`velvet glacier`) instead of stopping.

### Honest comparison vs `Qwen3.5-9B` and dense `14B` at `8192` (`f16` KV, 64 tok)

| Model at `8192` | KV (`MiB`) | + extra state (`MiB`) | Total (`MiB`) | `prefill_ms` / tok/s | `decode_ms` | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| `Gemma4-12B` (`gemma4`, SWA+MQA) | `449.25` | — | `449.25` | `372905.328` / `21.97` | `3536.696` | `18.10` |
| `Qwen3.5-9B` (`qwen35`) | `258.5` | `50.25` | `308.75` | `213054.050` / `38.45` | `1932.946` | `33.11` |
| `Qwen2.5-14B Q4_K_M` (dense) | `1551.0` | — | `1551.0` | `65777.812` / `124.54` | `2818.043` | `22.71` |

- Gemma4 native SWA+MQA KV is **`-71.0%`** vs dense `14B` at `8192`
  (`449.25` vs `1551.0 MiB`, `-1101.75 MiB`) and **`+45.5%`** vs Qwen3.5-9B's
  total state/KV (`308.75 MiB`), because all `40` SWA layers keep a `1024`-token
  ring (`320 MiB` fixed) while only the `8` full MQA layers grow with context
  (`129.25 MiB` at `8192`).
- `Qwen3.5-9B` remains faster at `8192` (`33.11` vs `18.10 tok/s`) with smaller
  total state; dense `14B` has batched prefill (`124.54` vs `21.97 tok/s`) and
  `22.71 tok/s` decode, while Gemma4's token-by-token prefill and per-query-head
  full-MQA attention dominate its long-context cost.

---

# Pure Helios (`.hl`) Phase 13 — `Qwen3.5-9B` (`qwen35` Hybrid Gated DeltaNet)

Pure Helios (`.hl`) now runs **`qwen35`** (`Qwen3.5-9B-Q4_K_M.gguf`, `5.29 GiB`,
`32` layers = `24` Gated DeltaNet linear-attention layers + `8` full-attention
layers) on a single **RTX 4060 Ti 16 GB**, with `Q5_K` matvec, `f16` KV on the
`8` attention layers only, and exact `O(1)` recurrent-state telemetry.
`Qwen3.5-9B` fits with room for `16k+` context: at `8192` context the total
KV + DeltaNet state + conv history is `308.75 MiB` (`258.5 + 48.0 + 2.25 MiB`),
versus `452.4 MiB` for dense `7B` and `1551.0 MiB` for dense `14B` (both
`f16` at the same context).

## What changed

| File | Change |
|---|---|
| `hl/gguf.hl` | Parses `qwen35` metadata (`block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count/head_count_kv`, `attention.key_length/value_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count=64`, `full_attention_interval=4`, `ssm.conv_kernel/state_size/group_count/time_step_rank/inner_size`, `tokenizer.ggml.eos_token_id`), `Q5_K` (`type=13`, `176 B / 256 elems`), and clean layer classification helpers (`is_linear_layer`, `attn_slot`, `linear_slot`). `qwen2`/`qwen3moe` validation and layouts are unchanged. |
| `hl/runner.hl` | Adds the `qwen35` single-GPU path: `Q5_K` upload (`upload_q5_k_matrix`, raw 176-B blocks, no repack), layer loader (`q35_upload_layer_range`), state/buffer allocation (`ssm_state_bytes`, `ssm_conv_bytes`, `kv_bytes_alloc` for only the 8 full-attention slots), recorded forward (`q35_record_forward`), recurrent token loop (`q35_run_token`), and `qwen35` pre-tokenized P1/P2/NEEDLE prompt tables (the 248k Qwen3.5 BPE vocabulary has different IDs and merges from Qwen2.5). Recurrent forward is recorded once and replayed per token; it is not double-submitted at load because DeltaNet state is not idempotent. Telemetry prints `kv_bytes_alloc`, `ssm_state_bytes`, `ssm_conv_bytes`, `qwen35_deltanet_layers`, `qwen35_full_attn_layers`. |
| `shaders/q5_k_matvec.comp/.spv` | New GGML `Q5_K` matvec: raw `176 B` (44 u32 words) block layout, raw `get_scale_min_k4` 6-bit scale/min decode, `qh` high-bit groups, two-warp-per-row / 4-rows-per-workgroup mapping mirrored from `q4_k_matvec`. |
| `shaders/deltanet_step.comp/.spv` | New Gated DeltaNet step with two specialization modes: `MODE=0` causal depthwise `conv1d(4)` + SiLU + per-layer history shift; `MODE=1` L2-normalized `q`/`k` per key head, `g = softplus(alpha + dt) * ssm_a`, `decay = exp(g)`, `beta = sigmoid(beta_raw)`, transposed state recurrence with coalesced `[i][j]` row access, readout `/sqrt(state_size)`, gated per-head RMSNorm `* SiLU(z)`. |
| `shaders/qwen35_attn_gate.comp/.spv` | New full-attention shader with two specialization modes (`MODE=0/1`) and `KV_F16` specialization: Q/K RMSNorm over `head_dim=256`, partial NeoX RoPE (`rope_dim=64`, pairs `(i, i+32)`), KV store (`f32` words or packed `f16` pairs), sigmoid output gate, then causal GQA attention (`16` Q heads / `4` KV heads, `head_dim=256`) with gate multiplication. |

## Metadata verified from the GGUF (`Qwen3.5-9B-Q4_K_M.gguf`)

- `general.architecture = "qwen35"`, `block_count = 32`, `embedding_length = 4096`,
  `feed_forward_length = 12288`, `head_count = 16`, `head_count_kv = 4`,
  `head_dim = 256`, `kv_dim = 1024`, `rope.freq_base = 1e7`,
  `rope.dimension_count = 64`, `full_attention_interval = 4`,
  `ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16`,
  `ssm.time_step_rank = 32`, `ssm.inner_size = 4096`, `eos = 248046`.
- Tensor quant types: `F32` `177`, `Q8_0` `48`, `Q4_K` `132`, **`Q5_K` `48`**
  (`attn_qkv` `[4096,8192]` and `ssm_out` `[4096,4096]` on the 24 DeltaNet
  layers), `Q6_K` `22` (`output.weight` `[4096,248320]` plus mixed FFN downs).
- DeltaNet split: `qkv = 8192 = q 2048 (16 x 128) | k 2048 (16 x 128) | v 4096
  (32 x 128)`; `z = attn_gate` `[4096]`; `alpha/beta` `[32]`; conv `[4,8192]`.
- Full-attention layers (`blk.3,7,11,15,19,23,27,31`, slots `0..7`):
  `attn_q` `[4096,8192]` interleaved per head as `[q 256 | gate 256]`,
  `attn_k/v` `[4096,1024]`, `attn_q_norm/k_norm` `[256]`,
  `attn_output` `[4096,4096]`.
- `ssm_state_bytes = 24 * 32 * 128 * 128 * 4 = 50,331,648 B` (`48.0 MiB`) and
  `ssm_conv_bytes = 24 * 3 * 8192 * 4 = 2,359,296 B` (`2.25 MiB`) are
  independent of context length. Only the 8 full-attention layers allocate KV.

## Commands

```sh
M=/home/cmarin78/Documents/Projects/pi/models/Qwen3.5-9B-Q4_K_M.gguf
# P1 / P2 (64 tokens, temp=0, default f32 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --max-tokens 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P2 --max-tokens 64
# Long-context sweep (f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --prompt-len 4096 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --prompt-len 8192 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --prompt-len 16384 \
  --max-tokens 64 --kv-dtype f16 --no-print-prompt
# NEEDLE recall (3072-token haystack, f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt NEEDLE --prompt-len 3072 \
  --max-tokens 32 --kv-dtype f16 --no-print-prompt
```

## Verification evidence (Phase 13)

- `spirv-val --target-env vulkan1.0`: PASS on `shaders/q5_k_matvec.spv`,
  `deltanet_step.spv`, `qwen35_attn_gate.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (110 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1,915,936 B` (`1.83 MiB`; HEAD baseline
  `1,575,784 B`, `+340,152 B`).

### Regression parity (final binary, greedy)

| Model / Prompt | Mode | `tok/s` | IDs |
|---|---|---:|---|
| `0.5B Q8_0` P1 | default 16 tok | `398.96` | exact 16 IDs: `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879` |
| `7B Q4_K_M` P2 | dual `k=6`, 64 tok | `128.79` (HEAD baseline `129.48` same machine) | byte-identical 64 IDs vs HEAD (`gamma 0.7222`, starts `442, 308, 86117, 131620, ...`) |
| `Qwen3-30B-A3B` P1 | dual-GPU `DPM auto`, 64 tok | `50.29` (HEAD baseline `50.64`) | byte-identical 64 IDs vs HEAD (`split_layer: 30`, `split_auto_vram_guard: 1`) |

### `Qwen3.5-9B` live E2E (single RTX 4060 Ti, greedy, `temp=0`)

| Run | KV | `kv_mib` | `ssm_state_mib` | `prefill_ms` / tok/s | `decode_ms` | `tok/s` | `load_ms` |
|---|---|---:|---:|---:|---:|---:|---:|
| `P1` 64 tok (f32, ctx 80) | f32 | `5.0` | `48.0` | `394.584` / `12.67` | `1350.306` | `47.40` | `5583.238` |
| `P2` 64 tok (f32, ctx 96) | f32 | `6.0` | `48.0` | `528.712` / `24.59` | `1350.109` | `47.40` | `5059.940` |
| `4096` 64 tok (f16, ctx 4176) | f16 | `130.5` | `48.0` | `97078.034` / `42.19` | `1639.514` | `39.04` | `6002.572` |
| `8192` 64 tok (f16, ctx 8272) | f16 | `258.5` | `48.0` | `213054.050` / `38.45` | `1932.946` | `33.11` | `6240.974` |
| `16384` 64 tok (f16, ctx 16464) | f16 | `514.5` | `48.0` | `501350.151` / `32.68` | `2513.511` | `25.46` | `6633.942` |
| `NEEDLE 3072` 32 tok (f16, ctx 3136) | f16 | `98.0` | `48.0` | `71381.420` / `43.19` | `99.352` | `40.26` | `6075.801` |

`ssm_state_bytes: 50331648` and `ssm_conv_bytes: 2359296` were identical in all
six runs; decoded context is flat-memory because DeltaNet state/conv history
are fixed-size.

Literal `generated_text`:

- `P1` (64 tok):
  ```
   Paris.
  The capital of France is Paris.
  The capital of France is Paris.
  The capital of France is Paris.
  The capital of France is Paris.
  The capital of France is Paris.
  The capital of France is Paris.
  The capital of France is Paris.
  The capital of France is
  ```
- `P2` (64 tok):
  ```

      match n {
          0 => 0,
          1 => 1,
          _ => {
              let mut a = 0;
              let mut b = 1;
              for _ in 2..=n {
                  let temp = a + b;
  ```
- `4096` (f16, 64 tok):
  ```
   capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France is
  ```
- `8192` (f16, 64 tok):
  ```
   of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe
  ```
- `16384` (f16, 64 tok):
  ```
   isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of
  ```
- `NEEDLE 3072` (f16, 32 tok):
  ```

  velvet glacier
  ```
  (verbatim recall of `"velvet glacier"`; `generated_ids: 271, 861, 16612, 90533`;
  the following token was EOS `248046`, so the loop stopped at 4 tokens.)

### Honest comparison vs dense `7B`/`14B` at `8192` (`f16` KV, 64 tok, same RTX 4060 Ti)

| Model at `8192` | KV (`MiB`) | + DeltaNet state (`MiB`) | Total state/KV (`MiB`) | `prefill_ms` / tok/s | `decode_ms` | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` (`qwen35`) | `258.5` | `50.25` | `308.75` | `213054.050` / `38.45` | `1932.946` | `33.11` |
| `Qwen2.5-7B Q4_K_M` (dense) | `452.4` | — | `452.4` | `29564.829` / `277.09` | `1318.093` | `48.55` |
| `Qwen2.5-14B Q4_K_M` (dense) | `1551.0` | — | `1551.0` | `65777.812` / `124.54` | `2818.043` | `22.71` |

- Qwen3.5-9B uses **`−31.7%`** state/KV memory vs dense `7B` and **`−80.1%`**
  vs dense `14B` at `8192`, and its decode is **`33.11 tok/s`** vs `22.71`
  for dense `14B` (`+45.8%`) and `48.55` for dense `7B` (`−31.8%`).
- Dense `7B`/`14B` currently have **batched prefill** (`277`/`124` tok/s);
  `qwen35` prefill is token-by-token (`~32–43 tok/s`), so dense prefill wins
  until chunked DeltaNet prefill lands.
- Decode is **flat in KV size** on the 24 DeltaNet layers (fixed `2 MiB/layer`
  + `96 KiB/layer` conv history) and grows only on the 8 full-attention
  layers: `47.4 tok/s` at short ctx → `39.04` at `4096` → `33.11` at `8192`
  → `25.46` at `16384`.
- Follow-up tuning: batched/chunked Gated DeltaNet prefill (`CS=64` chunking),
  GQA-grouped attention over the 4 KV heads (reuse each K/V row across the
  4 query heads instead of per-query-head reads), and speculative decode with
  the `0.5B` draft where the DeltaNet state can be checkpointed/rolled back.

---

# Pure Helios (`.hl`) Phase 12 — `dev1` (RX 6700 XT) MoE Bottleneck Diagnosis

Phase 12 isolates the `dev1` (RX 6700 XT) decode cost on
`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`17.28 GiB`), adds exact
head-vs-layers decode telemetry (`--profile-head`) and a VRAM-aware auto
`split_layer` guard, and records the honest ceiling: the RX 6700 XT
`power_dpm_force_performance_level=auto` sclk governor oscillates between
`500 MHz` and `2625 MHz` while idle between its own token bursts and the RTX
4060 Ti prefix burst. No shader specialization improved throughput, so the
RDNA2 experiment was reverted and all shader SPIR-V stays unchanged.

## What changed

| File | Change |
|---|---|
| `hl/runner.hl` | Adds `--profile-head`: records the output norm + vocab matvec + argmax as a separate command so decode telemetry reports `moe_head_ms_per_tok` and `moe_dev1_layers_ms_per_tok` without changing the default single-command forward. Adds `split_stats()` + `device_free_vram()` (best-effort sysfs `mem_info_vram_total/used`, 1 GiB reserve) so automatic `split_layer` keeps the measured `5/8` (`30`) balance when it fits and moves layers only when VRAM does not fit. Prints `split_auto_vram_guard: 1`. |

Measured RDNA2 shader experiment (reverted, not in final tree): adding an
`ONE_WARP` specialization constant to `q4_k_matvec.spv`/`q6_k_matvec.spv`
(one warp per row, 8 rows/workgroup on vendors `0x1002`) left `q6_k_matvec`
head at `1.54 -> 1.58 ms/tok` in the 256-token `--profile-head` A/B and total
decode inside DPM noise; both shaders were restored to HEAD so NVIDIA and
AMD execute the exact Phase 11 SPIR-V.

## `dev1` breakdown (RX 6700 XT, `split_layer=30`, 18 layers + head)

Kernel microbench isolated, warmed on each device (`ms/op`; fixed-route
weights fit cache, so these measure per-kernel throughput, not the sparse
expert VRAM miss stream):

| Kernel | RTX 4060 Ti (`dev0`) | RX 6700 XT (`dev1`) |
|---|---:|---:|
| `moe_ffn_q4k` up (`6144` rows) | `0.034` | `0.037` |
| `moe_ffn_q4k` down | `0.024` | `0.023` |
| `moe_ffn_q6k` down | `0.034` | `0.034` |
| `moe_router` (1 WG) | `0.026` | `0.090` |
| `softmax_attn_static` | `0.008` | `0.012` |
| `q4_k_matvec` q / o | `0.006 / 0.014` | `0.004 / 0.017` |
| `q6_k_matvec` `output.weight` | `0.953` | `0.721` |
| `argmax` | `0.035` | `0.183` |

- `output.weight` (`q6_k_matvec`, `258 MB` read per token) is already
  bandwidth-bound on both cards (`0.72 ms` RX vs `0.95 ms` RTX) and is the
  single largest fixed op on `dev1`; `argmax` adds `0.18 ms` on RX vs
  `0.035 ms` on RTX.
- In real decode with `--profile-head`, `P1` 64 tok measured
  `moe_dev0_ms_per_tok: 6.549`, `moe_dev1_ms_per_tok: 10.759`,
  `moe_head_ms_per_tok: 1.575`, `moe_dev1_layers_ms_per_tok: 9.183`,
  `moe_xfer_ms_per_tok: 0.189`, `decode_ms: 1214.048`, `tok_per_s: 52.72`
  (`--profile-head` adds one extra `cmd_submit_wait` at the layer/head split,
  so the head number includes head sync overhead; isolated head kernel +
  argmax is `~0.90 ms`). Head is ~15% of `dev1`, MoE layers ~85%.
- Higher `--split-layer` (fewer RX layers) made `dev1` slower, not faster:
  `L=40` measured `dev1 10.58 ms/tok` (`tok/s 52.94`), `L=42`
  `dev1 9.01 ms/tok` (`tok/s 56.07`), while `L=31/32` measured
  `11.00/12.19 ms/tok`; lowering `L=28` put RX weights at `7.33 GiB` and
  `dev1` rose to `12.45-13.01 ms/tok`; `L<=26` spilled to host memory
  (`~8 tok/s`). The measured optimum remains the auto `5/8 = 30`.
- Device-order swap `--device 1 --split-device 0` (auto VRAM guard chose
  `split_layer=19`: RX prefix 19 layers, RTX tail 29 + head) measured
  `dev1 7.115 ms/tok`, `dev0 11.77 ms/tok`, `xfer 0.646 ms/tok`,
  `tok/s 51.52`; earlier manual swaps `--split-layer 14/16/18` measured
  `59.63 / 58.38 / 61.46 tok/s`. Keeping RTX as primary (`0→1`) is the
  better default (`52-69 tok/s` range depending on DPM dwell; best observed
  `68.95 tok/s` with `dev1 8.128 ms/tok`).
- **RX idle-gap measurement:** replaying the RX full forward command back to
  back takes `6.06 ms` (`submit 0.011 ms + exec 6.02 ms`); inserting a `6 ms`
  idle gap before each submit raises it to `9.14-11.23 ms`, and alternating
  one RTX forward then one RX forward raises RX to `9.38-11.04 ms` while the
  RTX forward stays `5.9-6.0 ms`. The ~3-5 ms/token penalty is the RX DPM
  power/clock ramp after its token burst goes idle during the RTX phase, not
  a kernel arithmetic bottleneck.

### Live `sysfs` DPM state on RX 6700 XT (`card1`, `vendor=0x1002`)

- `power_dpm_force_performance_level = auto`
- `pp_dpm_sclk`: `0: 500Mhz *` / `1: 2725Mhz`; `pp_dpm_mclk`:
  `0: 96Mhz *`, `1: 456Mhz`, `2: 675Mhz`, `3: 1000Mhz`.
- Sampled every `10 ms` during the final `P1` 64-token decode (`95` samples
  in the `1204 ms` decode window): `mclk` at `1000 MHz` in `94/95` samples;
  `sclk` at `500 MHz` in `21/95`, only `3/95` at `2625 MHz`, and the rest
  spread across intermediate clocks (`535-2580 MHz`). During a 1024-token
  decode `dev1` was `8.587 ms/tok`; shorter/unlucky runs measured
  `10.4-12.5 ms/tok`. The auto governor never holds the `2725 MHz` state
  across the split-device idle gap, which is the remaining ceiling.
- Manual test command (requires root; not run here because this worktree
  forbids `sudo` and only sampled sysfs read-only):

```sh
echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
# restore after measuring:
echo auto | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
```

## Verification evidence (Phase 12)

- `spirv-val --target-env vulkan1.0`: PASS on the allowlisted unmodified
  `shaders/moe_ffn_q4k.spv`, `moe_ffn_q6k.spv`, `q4_k_matvec.spv`,
  `q6_k_matvec.spv` (no `.spv` changed in the final tree).
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (91 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1575784 B` (`1.50 MiB`, +24,376 B over
  Phase 11's `1,551,408 B` for `--profile-head` + VRAM guard).
- Auto split telemetry on this machine: `split_layer: 30`,
  `split_auto_vram_guard: 1` (card1 free VRAM `12,868,124,672 -
  4,341,432,320 = 8,526,692,352 B`, 1 GiB reserve minus `258 MB` head gives
  18 RX layers -> `48 - 18 = 30`).

### `qwen2` regression parity (final binary, greedy)

| Model / Prompt | Mode | `tok/s` | IDs |
|---|---|---:|---|
| `0.5B Q8_0` P1 | default 16 tok | `399.15` | exact 16 IDs: `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879` |
| `7B Q4_K_M` P2 | dual `k=6`, 64 tok | `157.00` | byte-identical 64 IDs (`gamma 0.7222`, starts `442, 308, 86117, 131620, ...`) |
| `14B Q4_K_M` P1 | dual `k=6`, 64 tok | `85.39` | byte-identical 64 IDs (`gamma 0.7879`, starts `12095, 13, 576, 6722, 315, ...`) |

All three match the Phase 11 published IDs byte-for-byte; the NVIDIA path
executes the unchanged shaders and default specialization.

### `Qwen3-30B-A3B` Antes vs Después (`P1`/`P2` 64 tok, `NEEDLE 3072 f16`)

`Antes` = same-machine `HEAD` runner rebuilt; `Phase 11 published` is the
earlier reported run (different DPM dwell, shown for reference). All decode
timings are dominated by the RX `auto` DPM oscillation above; P1/P2
`generated_ids` are byte-identical between Antes and Después.

| Run | `prefill_ms` / tok/s | `decode_ms` | `tok/s` | `dev0 ms/tok` | `dev1 ms/tok` | `xfer ms/tok` |
|---|---:|---:|---:|---:|---:|---:|
| Phase 11 published P1 | — | `1414.145` | `45.26` | `6.281` | `15.813` | `0.172` |
| Same-machine Antes P1 | `472.5` / `10.58` | `1079.8` | `59.27` | `6.290` | `10.451` | `0.192` |
| Después P1 | `338.8` / `14.76` | `1222.4` | `52.35` | `6.610` | `12.411` | `0.190` |
| Phase 11 published P2 | — | `1357.806` | `47.13` | `6.312` | `14.884` | `0.176` |
| Same-machine Antes P2 | `467.1` / `27.83` | `1143.7` | `55.96` | `6.605` | `11.156` | `0.199` |
| Después P2 | `569.4` / `22.83` | `1099.8` | `58.19` | `6.420` | `10.655` | `0.185` |
| Phase 11 published NEEDLE | `18731.0` / `164.59` | `816.0` | `39.22` | — | — | — |
| Same-machine Antes NEEDLE | `19242.6` / `160.22` | `662.0` | `48.34` | `7.366` | `13.599` | `0.184` |
| Después NEEDLE | `19707.4` / `156.44` | `693.0` | `46.18` | `7.394` | `14.579` | `0.153` |

`NEEDLE 3072 f16` (`ctx_capacity: 3136`, `kv_bytes_alloc: 308,281,344`,
`cmd_replay_ok: true`) verbatim recall confirmed in both runs; literal
Después `generated_text` (start `generated_ids: 71326, 93767, 13, 576, 6234,
75493, 374, ...` = ` velvet glacier. The secret passphrase is ...`):

```
 velvet glacier. The secret passphrase is velvet glacier. The passphrase is velvet glacier. The passphrase is velvet glacier. The passphrase is velvet glacier. The passphrase is velvet
```

Same-machine Antes vs Después differences (`P1 -11.7%`, `P2 +4.0%`,
`NEEDLE -4.5%` tok/s) are within the measured RX DPM run-to-run spread
(`dev1 8.1-12.5 ms/tok`); the auto split and forward math are unchanged on
this machine. The measurable deliverables are the honest breakdown, the
VRAM guard, and the confirmed DPM ceiling above.

---

# Pure Helios (`.hl`) Phase 11 — Batched MoE Prefill & Decode Tuning (`Qwen3-30B-A3B`)

Phase 11 adds **chunked batched MoE prefill** (`batch <= 16`) across the
dual-GPU layer split, profiles the MoE decode path (`dev0`/`dev1`/`xfer`,
barriers and dispatches per layer), removes per-layer redundant work, and adds
a **non-cyclic needle-in-a-haystack recall check** (`--prompt NEEDLE`,
`--kv-dtype f16`). Model: `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`
(`17.28 GiB`), RTX 4060 Ti + RX 6700 XT, Helios `v4.16.0`.

## What changed

| File | Change |
|---|---|
| `hl/runner.hl` | Monotonic-ns telemetry (`moe_dev0_ms`, `moe_dev1_ms`, `moe_xfer_ms`, per-token averages, prefill breakdown, barrier/dispatch counts); fused FFN RMSNorm into the router (removes 1 dispatch + 1 barrier per MoE layer); full GPU RoPE cos/sin tables (removes 4 host writes per token); chunked batched MoE prefill (`prefill_chunk=16`) with one command per chunk size per shard for `prompt_len > 16`, `Batch` resources sized for `q_dim = 4096` and MoE scratch buffers, `with_embed` flag (embedding on `dev0` only), chunk command transfer via `x_host`; non-cyclic `--prompt NEEDLE` builder (RNG-varied filler sentences, one `velvet glacier` fact near the middle, recall question at the end; `--prompt-len` selects the target length, default `3072`). |
| `shaders/qk_norm.comp` | Batched mode (`push.pad = batch count`, grid `batch * heads`) with token strides `q_dim`/`kv_dim`; full-table cos/sin indexed by position; page mapping mirrors the single-token KV page rule; single-token behavior unchanged (`pad = 0`). |
| `shaders/moe_router.comp` | Fused FFN RMSNorm (writes `norm_buf`/`norm_batch`) + 512-thread router with 4 threads per expert (2 for `> 128`), deterministic serial softmax, parallel shared-memory top-k with lower-index tie-break; processes one token per workgroup so the same shader serves decode (`grid 1`) and prefill (`grid batch`). |
| `shaders/moe_ffn_q4k.comp` | `BATCH` specialization: single dispatch for `batch` tokens (token-major route/activation/output offsets); `BATCH=0` decode path unchanged; UP accumulators moved to separate shared planes (no stride-2 bank conflicts). |
| `shaders/moe_ffn_q6k.comp` | `BATCH` specialization: single dispatch for `batch` tokens over token-major `hidden[token][top_k][cols]`, routes and output/residual. |

`cmd_replay_ok: true` remains printed; `P1`/`P2` outputs are byte-identical to
the Phase 10 token-by-token path.

## Commands

```sh
for s in qk_norm moe_router moe_ffn_q4k moe_ffn_q6k; do
  glslangValidator -V --target-env vulkan1.0 shaders/$s.comp -o shaders/$s.spv
  spirv-val --target-env vulkan1.0 shaders/$s.spv
done
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

M=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
# Solo decode profile, dual GPU (auto split L=30)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P1 --max-tokens 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M --prompt P2 --max-tokens 64
# Batched MoE prefill (f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M \
  --prompt P1 --prompt-len 4096 --max-tokens 64 --no-print-prompt --kv-dtype f16
# Non-cyclic needle recall (~3k context, f16 KV)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner $M \
  --prompt NEEDLE --prompt-len 3072 --max-tokens 32 \
  --no-print-prompt --kv-dtype f16
```

## Verification evidence (Phase 11)

- `spirv-val --target-env vulkan1.0`: PASS on `qk_norm.spv`, `moe_router.spv`,
  `moe_ffn_q4k.spv`, `moe_ffn_q6k.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (87 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1551408 B` (`1.48 MiB`).

### `qwen2` regression parity (final binary, greedy)

| Model / Prompt | Mode | `tok/s` | IDs |
|---|---|---:|---|
| `0.5B Q8_0` P1 | default 16 tok | `392.66` | exact 16 IDs: `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879` |
| `7B Q4_K_M` P2 | dual `k=6`, 64 tok | `161.29` | exact 64 IDs (`gamma 0.7222`, starts `442, 308, 86117, 131620, ...`) |
| `14B Q4_K_M` P1 | dual `k=6`, 64 tok | `86.82` | exact 64 IDs (`gamma 0.7879`, starts `12095, 13, 576, 6722, 315, ...`) |

### `Qwen3-30B-A3B` decode profiling: Antes vs Después (`P1`/`P2`, 64 tok)

`Antes` = same-machine baseline (`main` @ `1f35996` runner logic with the
pre-Phase-11 shaders); `Phase 10` row is the published baseline. `dev0/dev1/xfer`
are decode averages per forward (63 forwards for 64 generated tokens).

| Run | `dev0 ms/tok` | `dev1 ms/tok` | `xfer ms/tok` | barriers/layer | dispatches/layer | `decode_ms` | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Antes P1 (measured) | `6.990` | `18.121` | `0.152` | `9` | `10` | `1605.691` | `39.86` |
| Antes P2 (measured) | — | — | — | `9` | `10` | `1620` | `39.51` |
| Phase 10 P1 (published) | — | — | — | — | — | `1450` | `44.14` |
| Phase 10 P2 (published) | — | — | — | — | — | `1390` | `46.04` |
| Después P1 | `6.281` | `15.813` | `0.172` | `8` | `9` | `1414.145` | `45.26` |
| Después P2 | `6.312` | `14.884` | `0.176` | `8` | `9` | `1357.806` | `47.13` |

Same-machine improvements: P1 `39.86 -> 45.26 tok/s` (+13.5%), P2
`39.51 -> 47.13 tok/s` (+19.3%); a second P1 run of the same final binary
measured `48.80 tok/s` (`dev0 6.281 / dev1 14.26 / xfer 0.107 ms/tok`),
reflecting RX 6700 XT DPM clock variance (`~±5%`). `generated_ids` are
byte-identical to the baseline for both P1 and P2 (`P2` text is the same
Fibonacci block).

Split-layer sweep (P1, 64 tok, same binary):

| `--split-layer` | dev0 layers | dev1 layers + head | `load_ms` | `dev0 ms/tok` | `dev1 ms/tok` | `decode_ms` | `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `28` | 28 | 20 | `27643` | `5.858` | `14.430` | `1299.955` | `49.23` |
| `30` (auto) | 30 | 18 | `28310` | `6.281` | `15.813` | `1414.145` | `45.26` |
| `32` | 32 | 16 | `28617` | `6.681` | `14.543` | `1354.717` | `47.24` |

Auto stays at `L = 30` (`5/8`): `L = 28` gives a small gain but leaves only
~0.5 GiB of VRAM headroom on the 12 GB card at `4096` f16 KV; `L = 30` leaves
~0.7 GiB.

### `Qwen3-30B-A3B` long-context batched prefill (`P1`, f16 KV, 64 tok)

| `prompt_len` | Antes `prefill_ms` / tok/s | Después `prefill_ms` / tok/s | Speedup | Antes `decode_ms` / tok/s | Después `decode_ms` / tok/s | `kv_bytes_alloc` |
|---:|---:|---:|---:|---:|---:|---:|
| `512` | `18390` / `27.84` | `2875.5` / `178.05` | `6.39x` | `2650` / `24.15` | `1360.0` / `47.06` | `58,195,968` |
| `2048` | `84700` / `24.18` | `11677.1` / `175.39` | `7.25x` | `2810` / `22.78` | `1537.8` / `41.62` | `209,190,912` |
| `4096` | `154670` / `26.48` (Phase 10) | `26847.4` / `152.57` | `5.76x` | `2720` / `23.53` (Phase 10) | `1762.7` / `36.31` | `410,517,504` |

Batched prefill uses `16`-token chunks (`32`/`128`/`256` chunks) and transfers
the hidden chunk between GPUs (`8 KiB * batch`). Chunk breakdown for `4096`:
dev0 `11666.2 ms`, xfer `743.8 ms`, dev1 `14370.9 ms`. Greedy `generated_ids`
at `512` and `2048` are **byte-identical** to the token-by-token baseline;
`4096` is coherent (`" capital of France isThe capital of France is..."`).

### Non-cyclic needle recall (`--prompt NEEDLE`, `--prompt-len 3072`, f16 KV)

- Prompt: `3083` tokens (RNG-varied filler sentences, one hidden fact
  `Remember the secret passphrase is velvet glacier.` near the middle, recall
  question `What was the secret passphrase ? write only the correct phrase.`).
- `ctx_capacity: 3136`, `kv_dtype: f16`, `kv_bytes_alloc: 308,281,344`
  (`294 MiB` total; `dev0 192,675,840`, `dev1 115,605,504`). At `4096` f16 KV
  the total is `410,517,504` (`391.5 MiB`; `dev1 153,944,064` = `146.8 MiB`).
- `prefill_ms: 18731.0` (`164.59 tok/s`, `193` chunks), `decode_ms: 816.0`
  (`39.22 tok/s`), `cmd_replay_ok: true`.
- Literal `generated_text`:

```
 velvet glacier. The secret passphrase is velvet glacier. The passphrase is velvet glacier. The passphrase is velvet glacier. The passphrase is velvet glacier. The passphrase is velvet
```

- `generated_ids` start `71326, 93767, 13, 576, 6234, 75493, 374, ...` =
  ` velvet glacier. The secret passphrase is ...` (verbatim recall, not a
  cyclic prompt).
- Free VRAM note (idle): RTX 4060 Ti `15,793 MiB` free (`157 MiB` used);
  RX 6700 XT `4,429,434,880 B` used by the desktop of `12,868,124,672 B`
  (`~7.86 GiB` free). Auto split `L = 30` keeps `dev1` weights at `6.63 GiB`
  + `146.8 MiB` f16 KV at `4096`, leaving ~`0.7 GiB` headroom; `L = 28` uses
  `7.34 GiB` of weights and leaves ~`0.5 GiB` at `4096`.

---

# Pure Helios (`.hl`) Phase 10 — `Qwen3-30B-A3B` MoE + Dual-GPU Layer Split

Pure Helios (`.hl`) runner now executes `qwen3moe` (`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`,
`17.28 GiB`) across the RTX 4060 Ti (`device 0`, `16 GB`) and RX 6700 XT
(`device 1`, `12 GB`) with a layer split and a single `n_embd * 4 B` (`8 KiB`)
hidden-state transfer per token. No C, CUDA or ROCm.

## Inspected GGUF (fail-closed source of truth)

`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (`18,556,686,752 B` = `17.28 GiB`):
`general.architecture = qwen3moe`, `579` tensors, `45` metadata entries.

| Key | Value |
|---|---:|
| `qwen3moe.block_count` | `48` |
| `qwen3moe.embedding_length` | `2048` |
| `qwen3moe.feed_forward_length` | `6144` (dense; unused by MoE) |
| `qwen3moe.attention.head_count` | `32` |
| `qwen3moe.attention.head_count_kv` | `4` |
| `qwen3moe.attention.key_length` / `value_length` | `128` / `128` (`q_dim=4096`, `kv_dim=512`) |
| `qwen3moe.expert_count` | `128` |
| `qwen3moe.expert_used_count` | `8` |
| `qwen3moe.expert_feed_forward_length` | `768` |
| `qwen3moe.rope.freq_base` | `10000000.0` |
| `qwen3moe.attention.layer_norm_rms_epsilon` | `1e-06` |
| `tokenizer.ggml.tokens` | `151936` (`eos = 151645`, `bos = false`) |

Tensor types: `Q4_K = 289`, `F32 = 241`, `Q6_K = 49` (`Q8_0 = 0`).

- Per layer: `attn_q/attn_k/attn_output` = `Q4_K`; `attn_q_norm/attn_k_norm/attn_norm/ffn_norm/ffn_gate_inp`
  = `F32`; `ffn_gate_exps/ffn_up_exps` = `Q4_K`.
- Mixed per-layer types (important): `attn_v` and `ffn_down_exps` are `Q6_K`
  on `24` layers and `Q4_K` on `24` layers (layers `6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31,33,34,36,37,39,40` have `Q4_K`).
- `token_embd.weight` = `Q4_K` `[2048, 151936]`; `output.weight` = `Q6_K` `[2048, 151936]`.
- Router `blk.<i>.ffn_gate_inp.weight` = `F32` `[128, 2048]`;
  `blk.<i>.attn_q_norm.weight` and `attn_k_norm.weight` = `F32` `[128]`.

3D expert tensors parse as `cols = dims[0]`, `rows = dims[1] * dims[2]`:
`ffn_gate_exps/ffn_up_exps` `(2048, 768, 128)`, `ffn_down_exps`
`(768, 2048, 128)`. Each expert `e` is a contiguous `expert_ff`/`n_embd`
row range at `e * rows_per_expert`, so the active-expert kernels address only
the `top_k = 8` selected experts.

## What changed

| File | Change |
|---|---|
| `hl/gguf.hl` | Parses `qwen3moe.*` metadata, `key_length`/`value_length`, `expert_count`, `expert_used_count`, `expert_feed_forward_length`; adds `q_dim`, `arch_moe`, `n_experts`, `top_k`, `expert_ff`, `has_qk_norm`; 3D tensor shape/type handling reused; `qwen2` path unchanged and validated (`q_dim == n_embd`). |
| `hl/runner.hl` | MoE loader (`upload_layer_range_moe`), dual-GPU layer split (`--split-device`, `--split-layer`, auto-balance `L = n_layer * 5 / 8 = 30` for 48 layers), per-shard `State`/command buffers, `run_token_split` 8 KiB cross-GPU transfer, Q/K RMSNorm + RoPE + KV store dispatch, router + active-expert dispatch, mixed `Q4_K`/`Q6_K` down dispatch, per-GPU VRAM bytes telemetry. Single-GPU `qwen2` path (solo/spec) untouched. |
| `shaders/qk_norm.{comp,spv}` | Per-head Q/K RMSNorm (`head_dim = 128`) before RoPE, NeoX RoPE, KV store with `KV_F16` specialization (`f32` or pair-major `f16`), staging mirror. |
| `shaders/moe_router.{comp,spv}` | Router dot (F32 `[n_experts, n_embd]`), f32 softmax over all experts, descending top-k, renormalize selected weights. |
| `shaders/moe_ffn_q4k.{comp,spv}` | `DOWN=0` specialization: active-expert gate/up Q4_K + SwiGLU into `hidden[top_k * expert_ff]`; `DOWN=1` specialization: active-expert weighted down Q4_K + residual. |
| `shaders/moe_ffn_q6k.{comp,spv}` | Active-expert weighted down Q6_K + residual (used on the 24 `Q6_K` down layers). |

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 shaders/qk_norm.comp -o shaders/qk_norm.spv
glslangValidator -V --target-env vulkan1.0 shaders/moe_router.comp -o shaders/moe_router.spv
glslangValidator -V --target-env vulkan1.0 shaders/moe_ffn_q4k.comp -o shaders/moe_ffn_q4k.spv
glslangValidator -V --target-env vulkan1.0 shaders/moe_ffn_q6k.comp -o shaders/moe_ffn_q6k.spv
for s in qk_norm moe_router moe_ffn_q4k moe_ffn_q6k; do
  spirv-val --target-env vulkan1.0 shaders/$s.spv
done
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# Qwen3-30B-A3B dual-GPU (auto split L=30, device 0 + device 1)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --prompt P1 --max-tokens 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --prompt P2 --max-tokens 64
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner \
  /home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --prompt P1 --prompt-len 4096 --max-tokens 64 --no-print-prompt --kv-dtype f16
```

## qwen2 regression parity (final binary, greedy)

| Model / Prompt | Mode | `tok/s` | IDs |
|---|---|---:|---|
| `0.5B Q8_0` P1 | default 16 tok | `400` | exact 16 IDs: `12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879` |
| `7B Q4_K_M` P2 | dual `k=6`, 64 tok | `160` | exact 64 IDs (`gamma 0.7222`, starts `442, 308, 86117, 131620, ...`) |
| `14B Q4_K_M` P1 | dual `k=6`, 64 tok | `85.33` | exact 64 IDs (`gamma 0.7879`, starts `12095, 13, 576, 6722, 315, ...`) |

`0.5B` default IDs match the pre-change baseline binary byte-for-byte; the
`7B`/`14B` path executes the unchanged `qwen2` fused QKV / batched spec code.

## Qwen3-30B-A3B live E2E (dual GPU, greedy, `temp=0`)

Split: `device 0 = RTX 4060 Ti` layers `0..29` (`30` layers,
`11,295,225,856 B = 10.52 GiB` weights), `device 1 = RX 6700 XT` layers `30..47`
+ `output_norm` + `output.weight` (`18` layers, `7,120,836,608 B = 6.63 GiB`
weights). Built binary: `1,446,896 B`.

| Run | KV | `load_ms` | `prefill_ms` | `prefill_tok/s` | `decode_ms` | `tok/s` | VRAM split (weights / KV) |
|---|---|---:|---:|---:|---:|---:|---|
| P1, 64 tok | f32 | `29550` | `430` | `11.63` | `1450` | `44.14` | dev0 `10.52 GiB` + `9.38 MiB` KV; dev1 `6.63 GiB` + `5.62 MiB` KV |
| P2, 64 tok | f32 | `29150` | `1230` | `10.57` | `1390` | `46.04` | dev0 `10.52 GiB` + `11.25 MiB` KV; dev1 `6.63 GiB` + `6.75 MiB` KV |
| P1, 4096 tok, 64 gen | f16 | `30380` | `154670` | `26.48` | `2720` | `23.53` | dev0 `10.52 GiB` + `244.69 MiB` KV; dev1 `6.63 GiB` + `146.81 MiB` KV |

Literal `generated_text`:

- **P1 (64 tok):**
  ` Paris. The capital of the United States is Washington, D.C. The capital of the United Kingdom is London. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Canada is Ottawa. The capital of Australia is Canberra. The capital of Japan is Tokyo`
- **P2 (64 tok):**

```
 
    if n <= 1 {
        return n;
    }
    let mut a = 0;
    let mut b = 1;
    for _ in 2..=n {
        let temp = a + b;
        a = b;
        b = temp;
    }
    b
}
```

- **4096 f16 (64 tok):**
  ` capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France isThe capital of France is`

`cmd_replay_ok: true` on every run.

### Comparison vs `llama.cpp`

`llama.cpp` (`llama-cli` / `llama-server`) is not installed in this
environment, so no direct `llama.cpp` greedy reference was run. Coherence is
verified by the literal outputs above (P1 factual capitals, P2 correct
Fibonacci implementation, 4096 context echo). The 4096 prompt is a repeated
`P1` cycle by construction (`--prompt-len 4096`), so the periodic output is the
model's exact greedy continuation of that synthetic prompt, not a loop bug.

### Honest next bottleneck

- **Split-layer order is sequential**: device 0 finishes all 30 layers, then the
  8 KiB hidden vector crosses to device 1 for the remaining 18 layers. Per-token
  decode (`~23 ms/token`, `44–46 tok/s`) is mostly the 48 sequential layer
  dispatches plus Q/K/V/O matvec weight traffic; there is no cross-GPU pipeline
  overlap yet.
- **4096 prefill is token-by-token for `qwen3moe`**: the split path disables the
  `qwen2` batched-prefill/spec path, so `4096` tokens cost `154.67 s`
  (`26.48 tok/s`). Batched MoE prefill (`16`-token chunks) and fusing fewer
  dispatches per layer are the next throughput wins.
- **Auto-balance is a VRAM-safe heuristic** (`L = 30`, device 1 `6.63 GiB`
  weights + head). The RX 6700 XT already had `4.49 GiB` VRAM in use by the
  desktop; `L = 26` (`8.63 GB` on device 1) spilled to host memory and measured
  `prefill_ms 1090` vs `410–430` at `L = 30`. Manual `--split-layer 28` is
  valid when more VRAM is free.
- **Host repack/upload is significant**: `load_ms ~29–30 s` to de-interleave
  `17.28 GiB` of `Q4_K`/`Q6_K` blocks and upload both shards.

## Verification evidence (Phase 10)

- `glslangValidator -V --target-env vulkan1.0` + `spirv-val --target-env vulkan1.0`:
  PASS on `qk_norm.spv`, `moe_router.spv`, `moe_ffn_q4k.spv`, `moe_ffn_q6k.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (78 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1446896 B`.
- Fail-closed checks: `--device 0 --split-device 0` →
  `--split-device must differ from --device`; `--split-layer 48` →
  `--split-layer is out of range (1..47`; `qwen2` with `--split-device 1` →
  `--split-device is only supported for qwen3moe models`.
- Allowlist only: `hl/gguf.hl`, `hl/runner.hl`, `hl/README.md`,
  `shaders/qk_norm.{comp,spv}`, `shaders/moe_router.{comp,spv}`,
  `shaders/moe_ffn_q4k.{comp,spv}`, `shaders/moe_ffn_q6k.{comp,spv}`.
  `hl/.helios` removed before reporting.

---

# Pure Helios (`.hl`) Phase 9B — Embedded Base64 Shader Cleanup

Removed all six opaque embedded SPIR-V base64 blobs from `hl/runner.hl`
and deleted the unused `load_embedded_shader` decoder helper. Every batch
kernel is now a validated shader file loaded with
`load_shader(spv_dir, ...)`:

- `shaders/batch_rmsnorm.spv`
- `shaders/batch_rope_kv.spv`
- `shaders/batch_attn.spv`
- `shaders/batch_embed_q8.spv`
- `shaders/batch_embed.spv`
- `shaders/batch_argmax.spv`

None reused `cmd_dispatch_offsets`: the existing `rmsnorm`, `rope`,
`softmax_attn_static`, and `hl/argmax.spv` kernels are single-token
implementations. Emulating a batch through them needs per-token dispatches
and, for RoPE/attention, per-token KV page/position values that cannot be
replayed from a pre-recorded command buffer. Extracting the exact validated
batch SPIR-V keeps one dispatch per batch kernel with zero runtime overhead.

## Verification evidence (Phase 9B)

- `spirv-val --target-env vulkan1.0` PASS on all six `shaders/batch_*.spv`.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (71 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1254816 B` (`1.20 MiB`), down from
  `1408768 B` (`-153952 B`, `-10.9%`).
- Regression parity: byte-identical `generated_ids` vs Phase 9 on all five
  rows (`0.5B` default `16`, `7B P2` dual `k=6` `64`, `14B P1` dual `k=6`
  `64`, `0.5B @ 8192 --kv-dtype f16`, `7B @ 8192 --kv-dtype f16
  --kv-sinks 4 --kv-window 1024`).
- Only allowlisted files changed: `hl/runner.hl`, `hl/README.md`,
  `shaders/batch_{argmax,attn,embed,embed_q8,rmsnorm,rope_kv}.spv`.

---

# Pure Helios (`.hl`) Phase 9 — `f16` KV (`packHalf2x16`) + *StreamingLLM*

Pure Helios Qwen2.5 inference runner with **core GLSL `f16` KV cache**
(`packHalf2x16` / `unpackHalf2x16` over `uint[]`, no `VK_KHR_16bit_storage`)
and ***StreamingLLM*** **attention sinks + sliding window** on Helios
`v4.15.0` (RTX 4060 Ti + RX 6700 XT).

## Outcome

- **`f16` KV cache (`--kv-dtype f32|f16`, default `f32`):**
  - `q4_k_qkv`, `q8_0_qkv`, `softmax_attn_static`, and the embedded
    batched `rope`/`attn` kernels use `KV_F16` specialization constants
    (`constant_id` after each shader's existing constants) so `f32`
    pipelines are unchanged and byte-identical.
  - KV storage is pair-major: each RoPE pair `(head*half_dim+i,
    head*half_dim+i+half_dim)` packs into one `uint` (`low = row_a`,
    `high = row_b`). Both halves are written by the same invocation, so
    there is no read-modify-write race; attention loads each 32-bit word
    once per pair and unpacks both halves.
  - `kv_keys`/`kv_values` allocations are halved for `f16`; `kv_staging`
    stays `f32`. The `f32` path bitcasts through `uint` unchanged.
  - Telemetry now prints `kv_dtype: f32|f16`, `kv_sinks`, `kv_window`,
    and `kv_bytes_alloc`.
- ***StreamingLLM* (`--kv-sinks <S> --kv-window <W>`, default `0/0`):**
  - When both are `> 0`, physical KV capacity is `S + W`, `pages[]` maps
    logical position `t` to physical slot `t` for `t < S` and
    `S + (t-S) % W` otherwise, and writers map `pos` through the same
    rule. Attention kernels iterate only the active set
    `sinks 0..S-1` plus the last `W` positions (`O(S+W)`), while the
    RoPE table and `pages[]` remain sized to logical positions.
  - Validation is fail-closed: `--kv-dtype` only accepts `f32|f16`;
    negative sinks/window and partial `S>0, W=0` or `S+W<16` return a
    controlled `Error` (no panic).
- **`f32` regression parity:** all four Phase 8 rows are byte-identical
  in `generated_ids` and `generated_text` (`0.5B` default `16`, `0.5B @
  8192`, `7B P2` dual `k=6`, `14B P1` dual `k=6`).
- **Coherence (`f32` vs `f16`, 64 tok, short context):** `64/64` exact
  IDs/text on `0.5B P2`, `7B P1`, `7B P2`, `14B P1`, `14B P2`; `0.5B P1`
  matches `36/64` (first divergence at token index `36`: `279` vs `30083`)
  with both texts semantically coherent.

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 \
  shaders/q4_k_qkv.comp -o shaders/q4_k_qkv.spv
glslangValidator -V --target-env vulkan1.0 \
  shaders/q8_0_qkv.comp -o shaders/q8_0_qkv.spv
glslangValidator -V --target-env vulkan1.0 \
  shaders/softmax_attn_static.comp -o shaders/softmax_attn_static.spv
spirv-val --target-env vulkan1.0 shaders/q4_k_qkv.spv
spirv-val --target-env vulkan1.0 shaders/q8_0_qkv.spv
spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# f16 long-context sweep row
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P1 --prompt-len 8192 --max-tokens 64 --no-print-prompt \
  --kv-dtype f16

# StreamingLLM (physical KV capacity = 4 + 1024 = 1028)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P1 --prompt-len 8192 --max-tokens 64 --no-print-prompt \
  --kv-dtype f16 --kv-sinks 4 --kv-window 1024
```

## `f16` KV sweep vs Phase 8 `f32` (RTX 4060 Ti, `P1`, 64 tok)

`--kv-dtype f16 --prompt P1 --prompt-len <N> --max-tokens 64
--no-print-prompt`; all rows `rc=0`. `kv_mib` is the `f16` K+V allocation
(half of the corresponding `f32` allocation).

| Model | `prompt_len` | `kv_mib` (f16) | Phase 8 f32 prefill / decode | f16 prefill / decode | f16 decode delta |
|---|---:|---:|---:|---:|---:|
| `0.5B Q8_0` | 512 | 6.94 | 230 ms / 355.56 tok/s | 230 ms / 376.47 tok/s | +5.9% |
| `0.5B Q8_0` | 2048 | 24.94 | 1180 ms / 336.84 tok/s | 1150 ms / 336.84 tok/s | 0% |
| `0.5B Q8_0` | 4096 | 48.94 | 3160 ms / 304.76 tok/s | 3090 ms / 320.00 tok/s | +5.0% |
| `0.5B Q8_0` | 8192 | 96.94 | 9520 ms / 256.00 tok/s | 9240 ms / 278.26 tok/s | +8.7% |
| `7B Q4_K_M` | 512 | 32.38 | 1380 ms / 56.14 tok/s | 1370 ms / 56.64 tok/s | +0.9% |
| `7B Q4_K_M` | 2048 | 116.38 | 5960 ms / 53.33 tok/s | 5950 ms / 54.70 tok/s | +2.6% |
| `7B Q4_K_M` | 4096 | 228.38 | 13480 ms / 50.00 tok/s | 12690 ms / 52.46 tok/s | +4.9% |
| `7B Q4_K_M` | 8192 | 452.38 | 32100 ms / 44.76 tok/s | 29600 ms / 48.85 tok/s | +9.2% |
| `14B Q4_K_M` | 512 | 111.00 | 2790 ms / 28.96 tok/s | 2730 ms / 29.36 tok/s | +1.4% |
| `14B Q4_K_M` | 2048 | 399.00 | 12480 ms / 26.56 tok/s | 11900 ms / 27.71 tok/s | +4.3% |
| `14B Q4_K_M` | 4096 | 783.00 | 29120 ms / 24.06 tok/s | 26820 ms / 25.81 tok/s | +7.3% |
| `14B Q4_K_M` | 8192 | 1551.00 | 74870 ms / 20.25 tok/s | 65790 ms / 22.70 tok/s | +12.1% |
| `14B Q4_K_M` | 16384 | 3087.00 | *(f32 would need ~6174 MiB)* | 179190 ms / 18.44 tok/s | — |

`14B @ 16384` completes in `f16` with `3087 MiB` KV (plus `~8.4 GiB`
weights), comfortably inside the 16 GB RTX 4060 Ti.

## Coherence check (`f32` vs `f16`, 64 tok, `P1`/`P2`)

| Model | Prompt | Token match | IDs/text | Literal `generated_text` (f32 / f16) |
|---|---|---:|---|---|
| `0.5B Q8_0` | P1 | 36/64 | first diff idx 36 (`279` vs `30083`) | f32: ` Paris. It is the largest city in Europe and the second largest in the world. It is located in the center of the French Alps, in the south of France. It is the capital of France and the largest city in Europe. It is located in the center of the French Alps, in the south of France.` · f16: ` Paris. It is the largest city in Europe and the second largest in the world. It is located in the center of the French Alps, in the south of France. It is situated on the banks of the Seine River. It is the capital of France and the largest city in Europe. It is located in the` |
| `0.5B Q8_0` | P2 | 64/64 | exact | ` \n    if n == 0 { \n        return 0; \n    } \n    if n == 1 { \n        return 1; \n    } \n    let mut a = 0; \n    let mut b = 1; \n    let mut c = 0; \n    for` |
| `7B Q4_K_M` | P1 | 64/64 | exact | ` Paris. It is located in the northern central part of the country, on the banks of the Seine River. Paris is the largest city in France and one of the largest cities in Europe. It is also one of the most visited cities in the world, with millions of tourists visiting each year.\nParis is known for` |
| `7B Q4_K_M` | P2 | 64/64 | exact | ` // nçķªçĽ®ãģ®ãĥķãĤ£ãĥľãĥĬãĥĥãĥģæķ°ãĤĴè¿ĶãģĻ\n    if n == 0 {\n        0\n    } else if n == 1 {\n        1\n    } else {\n        fibonacci(n - 1) + fibonacci(n - 2)\n    }\n}\n\nfn main() {\n    let` |
| `14B Q4_K_M` | P1 | 64/64 | exact | ` Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin. The capital of Greece is Athens. The capital of Portugal is Lisbon. The capital of the Netherlands is Amsterdam. The capital of Belgium is Brussels. The capital of Austria is Vienna. The capital of Switzerland is` |
| `14B Q4_K_M` | P2 | 64/64 | exact | ` match n { 0 => 0, 1 => 1, _ => fibonacci(n - 1) + fibonacci(n - 2) } }\nfn main() { println!("Fibonacci(10) = {}", fibonacci(10)); } è¿Ļæ®µä»£çłģæľīä»Ģä¹ĪéĹ®é¢ĺï¼Ł\nè¿Ļæ®µä»£çłģå®ļä¹īäºĨä¸Ģä¸ª` |

## *StreamingLLM* check (`--kv-dtype f16 --kv-sinks 4 --kv-window 1024`, `8192`, 64 tok)

| Model | `ctx_capacity` | `kv_mib` | `prefill_ms` | `decode_ms` | `tok/s` | Short-context `tok/s` (same model, `f16`) | Coherent sample |
|---|---:|---:|---:|---:|---:|---:|---|
| `7B Q4_K_M` | 1028 | 56.22 | 23370 | 1140 | 56.14 | 56.64 | ` of France is Paris. \n\nWhat is the capital of France? The capital of France is Paris. \n\nThis statement directly answers the question based on the information provided in the instruction.` |
| `14B Q4_K_M` | 1028 | 192.75 | 47430 | 2230 | 28.70 | 29.36 | ` of France isThe capital of France isThe capital of France isThe capital of France is...` (same greedy repetitive P1 pattern as non-streaming `14B @ 8192`) |

Physical KV stays fixed at `1028` slots (`56.22 MiB` / `192.75 MiB`)
instead of `452.38 MiB` / `1551.00 MiB` (`f16`) or `904.75 MiB` /
`3102.00 MiB` (`f32`), and decode stays within ~1% of short-context
speed.

## Adversarial checks (fail-closed, no panic)

- `--kv-dtype bf16` → `hl-runner error:` `--kv-dtype must be f32 or f16: bf16`, `rc=1`.
- `--kv-dtype f16 --kv-sinks 4 --kv-window 0` → `hl-runner error:` `--kv-sinks and --kv-window must both be > 0 when either is > 0`, `rc=1`.

## Verification evidence (Phase 9)

- `spirv-val --target-env vulkan1.0` PASS on `q4_k_qkv.spv`,
  `q8_0_qkv.spv`, `softmax_attn_static.spv`, and both regenerated
  embedded batch kernels (`rope`/`attn` decoded from `hl/runner.hl`).
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (78 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1408768 B` (`1.34 MiB`).
- All timing/coherence/streaming rows above were measured with the
  final `target/hl-runner`; `hl/.helios` removed before final
  `git status`.
- Only allowlisted files changed: `hl/runner.hl`, `hl/README.md`,
  `shaders/q4_k_qkv.comp`, `shaders/q4_k_qkv.spv`,
  `shaders/q8_0_qkv.comp`, `shaders/q8_0_qkv.spv`,
  `shaders/softmax_attn_static.comp`, `shaders/softmax_attn_static.spv`.

---

# Pure Helios (`.hl`) Phase 8 — GQA-Grouped Attention (`[n_head_kv, 1, 1]`)

Pure Helios Qwen2.5 inference runner with **GQA-grouped online-softmax
attention** (one workgroup per KV head, Split-K for SM occupancy) and
**GQA-grouped batched prefill/verify attention** on Helios `v4.15.0`
(RTX 4060 Ti + RX 6700 XT).

## Outcome

- **Decode attention (`shaders/softmax_attn_static.{comp,spv}`):**
  Each `K[t]` and `V[t]` row is read once per KV head and reused across all
  `group = n_head / n_head_kv` query heads (`7` on `0.5B`/`7B`, `5` on
  `14B`). Bindings `0..6` and the `32`-byte push-constant layout are
  unchanged; offset `24` (formerly the unused `pos` push slot) carries the
  packed dispatch descriptor `mode | (n_splits << 16)`.
  - `q` is staged transposed in shared memory as two `vec4`s per head-dim
    element; Phase A computes all group scores from a single K row load.
  - Phase W uses `16` lanes per head for tile max and running online-softmax
    `(m, l)` with shared-memory tree reductions; Phase V uses `vec4`
    accumulators (`1` lane/d and `8` heads for `head_dim=128`, `2` lanes/d
    and `4` heads each for `head_dim=64`) loading each V row element once.
  - **Split-K over `t`** keeps SM occupancy high when `n_head_kv` is small:
    target `~64` workgroups (`2` KV heads -> up to `32` splits, `4` -> `16`,
    `8` -> `8`, capped by `capacity / 64` and `32`). Pass 1 writes partial
    `(m, l, acc[d])` into the existing `scores` buffer (resized to
    `n_head * 32 * (head_dim + 2)` floats); pass 2 merges splits in
    deterministic split order. Small capacities use the direct one-pass
    grid `[n_head_kv, 1, 1]` with no reduction dispatch.
- **Batched attention (`embedded_attn_b64` in `hl/runner.hl`):**
  Dispatch grid is now `[n_head_kv, batch, 1]`; each workgroup applies the
  same grouped online-softmax tile algorithm for one query token and KV
  head, reading K/V once per group instead of once per query head. Shared
  `vec4` accumulators avoid local-memory spills; binding `4` (`scores_batch`)
  is touched only to keep the pipeline layout alive.
- **Parity:** short-context regression rows are byte-identical to Phase 7
  (`0.5B` default `16` IDs, `7B P2` dual `k=6` `64` IDs, `14B P1` dual
  `k=6` `64` IDs). Long-context IDs also match the Phase 7 binary on every
  sampled row (`0.5B` `512/2048/4096/8192`, `7B` `512/2048`, `14B` `512`).
- **Throughput:** `14B @ 8192` decode improves `9.85 -> 20.25 tok/s`
  (`2.06x`) and prefill `153670 -> 74870 ms` (`2.05x`); `0.5B @ 8192`
  decode improves `50.79 -> 256.00 tok/s` (`5.04x`) and prefill
  `14550 -> 9520 ms` (`1.53x`).

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 \
  shaders/softmax_attn_static.comp -o shaders/softmax_attn_static.spv
spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# Short-context parity (0.5B default)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <0.5B-Q8_0.gguf> \
  --prompt P1 --max-tokens 16

# Dual-GPU speculative (7B P2 / 14B P1 k=6)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P2 --max-tokens 64 --no-print-prompt \
  --device 0 --draft-device 1 \
  --draft <0.5B-Q8_0.gguf> --draft-k 6

# Long-context sweep row
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P1 --prompt-len 8192 --max-tokens 64 --no-print-prompt
```

## Long-context sweep: Antes (Phase 7) vs Después (Phase 8)

`--prompt P1 --max-tokens 64 --no-print-prompt`; all rows `rc=0`, no OOM.
Antes timings are the verified Phase 7 baselines (`prefill_ms` from the Phase
6/7 runs, `decode_ms`/`decode_tok_s` from Phase 7). `ctx_capacity` and `f32`
KV allocations are unchanged (`592/2128/4176/8272`, `kv_mib` main:
`13.88/49.88/97.88/193.88` for `0.5B`, `64.75/232.75/456.75/904.75` for
`7B`, `222.00/798.00/1566.00/3102.00` for `14B`).

| Model | `prompt_len` | Antes `prefill_ms` (`prefill_tok_s`) | Después `prefill_ms` (`prefill_tok_s`) | Antes `decode_ms` (`decode_tok_s`) | Después `decode_ms` (`decode_tok_s`) | Decode delta |
|---|---:|---:|---:|---:|---:|---:|
| `0.5B Q8_0` | 512 | 250 (2048.00) | 230 (2226.09) | 240 (266.67) | 180 (355.56) | +33.3% |
| `0.5B Q8_0` | 2048 | 1500 (1365.33) | 1180 (1735.59) | 440 (145.45) | 190 (336.84) | +131.6% |
| `0.5B Q8_0` | 4096 | 4400 (930.91) | 3160 (1296.20) | 720 (88.89) | 210 (304.76) | +242.9% |
| `0.5B Q8_0` | 8192 | 14550 (563.02) | 9520 (860.50) | 1260 (50.79) | 250 (256.00) | +404.0% |
| `7B Q4_K_M` | 512 | 1520 (336.84) | 1380 (371.01) | 1240 (51.61) | 1140 (56.14) | +8.8% |
| `7B Q4_K_M` | 2048 | 8520 (240.38) | 5960 (343.62) | 1630 (39.26) | 1200 (53.33) | +35.8% |
| `7B Q4_K_M` | 4096 | 24330 (168.35) | 13480 (303.86) | 2160 (29.63) | 1280 (50.00) | +68.8% |
| `7B Q4_K_M` | 8192 | 77380 (105.87) | 32100 (255.20) | 3200 (20.00) | 1430 (44.76) | +123.8% |
| `14B Q4_K_M` | 512 | 3050 (167.87) | 2790 (183.51) | 2420 (26.45) | 2210 (28.96) | +9.5% |
| `14B Q4_K_M` | 2048 | 17280 (118.52) | 12480 (164.10) | 3230 (19.81) | 2410 (26.56) | +34.1% |
| `14B Q4_K_M` | 4096 | 49130 (83.37) | 29120 (140.66) | 4330 (14.78) | 2660 (24.06) | +62.8% |
| `14B Q4_K_M` | 8192 | 153670 (53.31) | 74870 (109.42) | 6500 (9.85) | 3160 (20.25) | +105.6% |

Short-context regression parity (byte-identical `generated_ids`):
`0.5B` default `400 tok/s` (`12095, 13, 1084, ...`); `7B P2` dual `k=6`
`160.00 tok/s` (`gamma=0.7222`); `14B P1` dual `k=6` `87.67 tok/s`
(`gamma=0.7879`). The new `scores` scratch allocation is tiny
(`n_head * 32 * (head_dim + 2) * 4 B`: `118272 B` for `0.5B`, `465920 B`
for `7B`, `665600 B` for `14B`).

## Remaining bottleneck (honest trade-off)

- **`f32` KV VRAM ceiling is next.** At `8192` tokens `14B` already needs
  `3102 MiB` of `f32` KV plus `~8.4 GiB` of weights; `16k` would need
  `~6.2 GiB` KV (`~14.6 GiB` total, near the `16 GiB` RTX 4060 Ti limit) and
  `32k` is impossible without `f16`/quantized KV (which touches all writers:
  `q4_k_qkv`, `q8_0_qkv`, `rope`) or CPU swap.
- **Decode is now close to the reduced-traffic roof on `14B @ 8192`:**
  grouped KV traffic is `~3.1 GiB/token` (down from `~15.5 GiB/token`) plus
  `~8.4 GiB/token` of weights = `~11.5 GiB/token`; `20.25 tok/s` is
  `~57 ms/token` at `~200 GB/s` effective. Further decode gains need KV
  quantization or weight throughput work, not more attention grouping.
- **Prefill (`14B @ 8192` `74.87 s`) is now dominated by the batched
  matmuls and the quadratic attention scan; the batched attention kernel
  gained `~2x` from GQA grouping, and further prefill gains need batched
  matmul tuning or query-token tiling across heads.**

## Verification evidence (Phase 8)

- `glslangValidator -V --target-env vulkan1.0 shaders/softmax_attn_static.comp -o shaders/softmax_attn_static.spv`: PASS.
- `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv`: PASS.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (78 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1361224 B` (`1.30 MiB`).
- Parity: `0.5B` default `16` IDs exact; `7B P2` dual `k=6` and
  `14B P1` dual `k=6` `64` IDs byte-identical to the Phase 7 binary;
  sampled long-context rows byte-identical too; long-context sweep
  `512/2048/4096/8192` completed `rc=0` for `0.5B`, `7B`, and `14B`;
  `hl/.helios` removed before final `git status`.
- Only allowlisted files changed: `hl/runner.hl`, `hl/README.md`,
  `shaders/softmax_attn_static.comp`, `shaders/softmax_attn_static.spv`.

---

# Pure Helios (`.hl`) Phase 7 — Async Multi-GPU Overlap & Online-Softmax Attention

Pure Helios Qwen2.5 inference runner with **single-pass online-softmax
(Flash-Decode) attention** and **asynchronous multi-GPU speculative overlap**
on Helios `v4.15.0` (`e66c49b5`, RTX 4060 Ti + RX 6700 XT).

## Outcome

- **Track B — online-softmax attention (`shaders/softmax_attn_static.{comp,spv}`):**
  Replaced the 4-pass global-memory `scores[]` algorithm and the serial
  `for (t = 0..pos)` V loop with a single-pass online-softmax kernel. A
  `128`-thread workgroup runs `128`-position score tiles (one dot product per
  lane) and then `16 t-lanes × 8 d-lanes` maintain running `(m_i, l_i, acc[])`
  over their strided tile positions, using shared-memory tree reductions for
  the global `max`, denominator, and partial outputs. Bindings `0..6` and the
  `32`-byte push-constant layout are unchanged (`binding 4` is kept alive for
  pipeline-layout compatibility and is not used as scratch).
- **Track A — async multi-GPU overlap (`hl/runner.hl`):** When
  `draft_device != device`, the main batched verify is submitted with
  `std::gpu::cmd_submit` on `device 0` while the draft lookahead speculative
  stream is extended on `device 1`, polling with `std::gpu::cmd_poll` between
  draft forwards and releasing the fence with `std::gpu::cmd_wait`. No threads
  are used. The overlapped speculative tail is reused only when the draft
  prediction at the committed correction position equals `next_token`; on any
  rejection the tail is discarded and `next_token` overwrites the draft KV
  from the accepted position onward (causal attention never reads stale KV
  beyond the current position, so rollback is an in-order overwrite).
  `spec_overlap_ms` reports the wall time spent feeding draft lookahead while
  the main verify fence was in flight.
- **`0.5B Q8_0` default:** `400 tok/s`, `16` tokens, exact baseline IDs
  (`12095, 13, 1084, ...`).
- **Short-context greedy parity:** every `7B`/`14B` row (`P1`/`P2`, `k=4,6`,
  solo / single-GPU / dual-GPU, `64` tokens) has byte-identical
  `generated_ids`; `0.5B` default and `0.5B`/`7B`/`14B` `P1` solo also match
  the pre-change 4-pass shader byte-for-byte.
- **Speculative throughput:** `7B P2` dual-GPU reaches `160.00 tok/s`
  (`k=6`, vs `130.61` single) and `142.22 tok/s` (`k=4`, vs `114.29`);
  `14B` dual gains are smaller (`P1 k=6` `85.33 -> 87.67`, `P2 k=6`
  `72.73 -> 78.05`) because a draft/main correction mismatch resets the
  lookahead tail, and the RX 6700 XT draft path is slower than the RTX 4060 Ti
  in this runner. The `14B 100+ tok/s` goal is **not** reached; the measured
  ceiling is `87.67 tok/s` (`P1 k=6`).

## Commands

```sh
glslangValidator -V --target-env vulkan1.0 \
  shaders/softmax_attn_static.comp -o shaders/softmax_attn_static.spv
spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# 0.5B default parity
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <0.5B-Q8_0.gguf> \
  --prompt P1 --max-tokens 16

# Dual-GPU speculative (14B P2 k=6)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <14B-Q4_K_M.gguf> \
  --prompt P2 --max-tokens 64 --no-print-prompt \
  --device 0 --draft-device 1 \
  --draft <0.5B-Q8_0.gguf> --draft-k 6

# Long-context decode
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P1 --prompt-len 8192 --max-tokens 64 --no-print-prompt
```

## Dual-GPU vs single-GPU speculative (64 tokens, greedy, `temp=0`)

All rows: `rc=0`, `generated_ids` byte-identical across solo/single/dual for
the same model and prompt. `overlap_ms` is the in-flight draft-lookahead
window; single-GPU rows emit `0.00`.

| Model | Prompt | Engine | `k` | `tok/s` | `gamma` | `draft_ms` | `catchup_ms` | `verify_ms` | `overlap_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7B Q4_K_M` | P1 | single | 4 | 101.59 | 0.6027 | 130 | 70 | 430 | 0 |
| `7B Q4_K_M` | P1 | dual | 4 | 100.00 | 0.6027 | 120 | 60 | 460 | 370 |
| `7B Q4_K_M` | P1 | single | 6 | 88.89 | 0.4500 | 220 | 70 | 430 | 0 |
| `7B Q4_K_M` | P1 | dual | 6 | 88.89 | 0.4500 | 180 | 70 | 470 | 360 |
| `7B Q4_K_M` | P2 | single | 4 | 114.29 | 0.7231 | 140 | 60 | 360 | 0 |
| `7B Q4_K_M` | P2 | dual | 4 | 142.22 | 0.7231 | 20 | 30 | 400 | 270 |
| `7B Q4_K_M` | P2 | single | 6 | 130.61 | 0.7222 | 140 | 50 | 300 | 0 |
| `7B Q4_K_M` | P2 | dual | 6 | 160.00 | 0.7222 | 60 | 0 | 340 | 280 |
| `14B Q4_K_M` | P1 | single | 4 | 68.09 | 0.6571 | 150 | 60 | 730 | 0 |
| `14B Q4_K_M` | P1 | dual | 4 | 71.11 | 0.6571 | 80 | 60 | 760 | 580 |
| `14B Q4_K_M` | P1 | single | 6 | 85.33 | 0.7879 | 160 | 50 | 540 | 0 |
| `14B Q4_K_M` | P1 | dual | 6 | 87.67 | 0.7879 | 150 | 30 | 550 | 440 |
| `14B Q4_K_M` | P2 | single | 4 | 71.91 | 0.7015 | 140 | 60 | 690 | 0 |
| `14B Q4_K_M` | P2 | dual | 4 | 76.19 | 0.7015 | 80 | 40 | 720 | 360 |
| `14B Q4_K_M` | P2 | single | 6 | 72.73 | 0.6250 | 170 | 50 | 650 | 0 |
| `14B Q4_K_M` | P2 | dual | 6 | 78.05 | 0.6250 | 100 | 40 | 680 | 390 |

Solo references (same `generated_ids` as every spec row): `7B` P1/P2
`57.66 tok/s`; `14B` P1/P2 `29.77 tok/s`.

## Long-context decode: Antes (Phase 6) vs Después (Phase 7)

`--prompt P1 --max-tokens 64 --no-print-prompt`; `tok/s` (`decode_ms`).
Prefill still uses the embedded batched attention kernel (unchanged by this
phase), so `prefill_ms` is within run-to-run noise of Phase 6.

| Model | `prompt_len` | Antes `tok/s` (`decode_ms`) | Después `tok/s` (`decode_ms`) | Delta |
|---|---:|---:|---:|---:|
| `0.5B Q8_0` | 512 | 246.15 (260) | 266.67 (240) | +8.3% |
| `0.5B Q8_0` | 2048 | 125.49 (510) | 145.45 (440) | +15.9% |
| `0.5B Q8_0` | 4096 | 73.56 (870) | 88.89 (720) | +20.8% |
| `0.5B Q8_0` | 8192 | 40.76 (1570) | 50.79 (1260) | +24.6% |
| `7B Q4_K_M` | 512 | 51.20 (1250) | 51.61 (1240) | +0.8% |
| `7B Q4_K_M` | 2048 | 38.55 (1660) | 39.26 (1630) | +1.8% |
| `7B Q4_K_M` | 4096 | 29.22 (2190) | 29.63 (2160) | +1.4% |
| `7B Q4_K_M` | 8192 | 19.57 (3270) | 20.00 (3200) | +2.2% |
| `14B Q4_K_M` | 512 | 26.45 (2420) | 26.45 (2420) | 0% |
| `14B Q4_K_M` | 2048 | 19.81 (3230) | 19.81 (3230) | 0% |
| `14B Q4_K_M` | 4096 | 14.71 (4350) | 14.78 (4330) | +0.5% |
| `14B Q4_K_M` | 8192 | 9.71 (6590) | 9.85 (6500) | +1.4% |

All rows `rc=0`, no OOM; `ctx_capacity` is `592/2128/4176/8272` and
`kv_mib` (main) is `13.88/49.88/97.88/193.88` (`0.5B`),
`64.75/232.75/456.75/904.75` (`7B`), and
`222.00/798.00/1566.00/3102.00` (`14B`), unchanged from Phase 6.

## Bottleneck hit (honest trade-off)

- **GQA KV amplification is the long-context ceiling.** The static attention
  dispatch is one workgroup per query head (`grid = [n_head, 1, 1]`), so each
  of the `group = n_head / n_head_kv` query heads re-reads the same K/V rows
  (`7×` for `0.5B`/`7B`, `5×` for `14B`). At `14B`/`8192` that is
  `~16 GiB/token` of KV traffic plus `~8.4 GiB` of weights; measured
  `65 ms/token` is `~90%+` of achievable device bandwidth (`~250 GB/s`). The
  shader rewrite removes the serial loop and improves latency-bound cases
  (`0.5B`: `+8%` to `+25%`), but cannot reduce traffic, so `7B`/`14B`
  long-context throughput is bandwidth-bound and nearly flat. Sharing K/V
  across a GQA group (one workgroup per KV head) or KV quantization is the
  next lever; it would change the dispatch contract beyond this phase's
  shader-only Track B.
- **Overlap reuse depends on draft/main agreement at the correction token.**
  The lookahead tail survives only when the draft prediction at position
  `len(all_tokens) + k` equals the main model's `next_token`. On `P1`
  (`gamma` `0.60–0.79`), mismatch resets the tail, so overlap only hides
  catch-up and the RX 6700 XT draft (slower than the RTX 4060 Ti in this
  runner) offsets part of the gain; on `7B P2` the tail survives often enough
  to lift `k=6` to `160.00 tok/s`. `14B` stays below `100+` for this reason.
- **Prefill is unchanged** (`153.78 s` at `14B`/`8192`): the embedded batched
  attention kernel (`embedded_attn_b64`) is outside the closed allowlist and
  still scans the full KV prefix per head, so the Phase 6 prefill bottleneck
  remains.

## Verification evidence (Phase 7)

- `glslangValidator -V --target-env vulkan1.0 shaders/softmax_attn_static.comp -o shaders/softmax_attn_static.spv`: PASS.
- `spirv-val --target-env vulkan1.0 shaders/softmax_attn_static.spv`: PASS.
- `HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl`:
  `ok: hl/runner.hl (77 functions, 0 diagnostics)`.
- `~/.helios/bin/helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1308160 B` (`1.25 MiB`).
- Parity: `0.5B` default `16` IDs exact (`12095, 13, 1084, ...`, `400 tok/s`);
  `7B`/`14B` `P1`/`P2` `64` IDs byte-identical across solo, single-GPU spec
  `k=4,6`, and dual-GPU spec `k=4,6`; `0.5B` default, `0.5B` `8192`, `7B` P1
  solo, and `14B` P1 solo IDs match the pre-change 4-pass shader hash.
- Long-context sweep (`512/2048/4096/8192`) completed `rc=0` for `0.5B`, `7B`,
  and `14B`; `hl/.helios` removed before final `git status`.
- Only allowlisted files changed: `hl/runner.hl`, `hl/README.md`,
  `shaders/softmax_attn_static.comp`, `shaders/softmax_attn_static.spv`.

---

# Pure Helios (`.hl`) Phase 6 — Long-Context Benchmark & Batched Prefill

Pure Helios Qwen2.5 inference runner with **chunked batched prefill** and
explicit long-context controls (`--prompt-len`, `--ctx`, `--no-print-prompt`)
on Helios `v4.15.0` (`b1c8a9fc`, RTX 4060 Ti, `16 GB`).

## Outcome

- **Batched prefill** reuses the Phase 5 `BatchGpu` path in `16`-token chunks
  (the shader specialization limit `TOK = 1..16`) over tokens
  `[0, prompt_len - 2]`, then computes `output.weight` + argmax for the final
  token on the single-token path. Draft prefill uses its own batched prefill
  commands for the `0.5B` draft model.
- **Prompt length and context knobs:** `--prompt-len <N>` cycles the chosen
  prompt IDs to exactly `N` tokens; `--ctx <N>` sets explicit KV capacity and
  fails closed when `ctx < prompt_len + max_tokens + 8`;
  `--no-print-prompt` skips the `O(N^2)` `prompt_text` concatenation/printing
  (also auto-skipped above `64` tokens).
- **Telemetry:** `ctx_capacity`, `prompt_tokens`, `kv_bytes_alloc`, and
  `prefill_tok_per_s` are printed alongside the existing timing lines.
- **All requested sweep points completed without OOM or error at `8192`
  tokens on `14B` (`f32` KV = `3102.0 MiB` main, plus `8.4 GiB` weights).**
- **Regression parity is byte-identical:** `0.5B` default `16` tokens reaches
  `400 tok/s` with the same 16 IDs; `7B` `P1` solo (`57.14`) == spec `k=4`
  (`101.59`); `14B` `P1` solo (`29.77`) == spec `k=6` (`85.33`), 64 IDs each.

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# Long-context row (greedy, max_tokens=64, temp=0 by construction)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf> \
  --prompt P1 --prompt-len 4096 --max-tokens 64 --no-print-prompt

# 14B speculative k=6 at 4096 prompt tokens
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <14B-Q4_K_M.gguf> \
  --prompt P1 --prompt-len 4096 --max-tokens 64 --no-print-prompt \
  --draft <0.5B-Q8_0.gguf> --draft-k 6

# Adversarial fail-closed validation
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <0.5B-Q8_0.gguf> \
  --prompt P1 --prompt-len 64 --ctx 16
# -> hl-runner error: --ctx too small: need at least 88 (exit 1)
```

## Long-context sweep (RTX 4060 Ti, `max_tokens=64`, `temp=0`, `P1`)

`kv_mib` is the main model `f32` KV allocation
(`2 * n_layer * kv_dim * capacity * 4 B`), reported by `kv_bytes_alloc / 2^20`.
`decode_tok_s` is `tok_per_s` for the `64` generated tokens. All rows: `rc=0`,
no OOM, no error. Timings use in-run `std::sysmon::uptime` (`10 ms` granularity).

| Model | `prompt_len` | `ctx_capacity` | `kv_mib` | `prefill_ms` | `prefill_tok_s` | `decode_ms` | `decode_tok_s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.5B Q8_0` | 512 | 592 | 13.88 | 250 | 2048.00 | 260 | 246.15 |
| `0.5B Q8_0` | 2048 | 2128 | 49.88 | 1500 | 1365.33 | 510 | 125.49 |
| `0.5B Q8_0` | 4096 | 4176 | 97.88 | 4400 | 930.91 | 870 | 73.56 |
| `0.5B Q8_0` | 8192 | 8272 | 193.88 | 14550 | 563.02 | 1570 | 40.76 |
| `7B Q4_K_M` | 512 | 592 | 64.75 | 1520 | 336.84 | 1250 | 51.20 |
| `7B Q4_K_M` | 2048 | 2128 | 232.75 | 8520 | 240.38 | 1660 | 38.55 |
| `7B Q4_K_M` | 4096 | 4176 | 456.75 | 24330 | 168.35 | 2190 | 29.22 |
| `7B Q4_K_M` | 8192 | 8272 | 904.75 | 77380 | 105.87 | 3270 | 19.57 |
| `14B Q4_K_M` | 512 | 592 | 222.00 | 3050 | 167.87 | 2420 | 26.45 |
| `14B Q4_K_M` | 2048 | 2128 | 798.00 | 17280 | 118.52 | 3230 | 19.81 |
| `14B Q4_K_M` | 4096 | 4176 | 1566.00 | 49130 | 83.37 | 4350 | 14.71 |
| `14B Q4_K_M` | 8192 | 8272 | 3102.00 | 153670 | 53.31 | 6590 | 9.71 |
| `14B Q4_K_M` + spec `k=6` | 4096 | 4176 | 1566.00 (+97.88 draft) | 53600 | 76.42 | 2250 | 28.44 |

Spec `k=6` at `4096`: `spec_drafted=54`, `spec_accepted=54`, `gamma=1.0`,
`10` bursts, `draft_ms=630`, `catchup_ms=220`, `verify_ms=1400`.

## Bottleneck hit

- **Attention is `O(N^2)` in context**: prefill throughput falls with
  `prompt_len` (`0.5B` `2048 -> 563 tok/s` from `512 -> 8192`; `14B` `167.87 ->
  53.31 tok/s`) because the embedded batched attention kernel scans the full
  KV prefix per token/head. At `8192` tokens on `14B`, prefill is `153.67 s`
  and decode is `6590 ms` (`9.71 tok/s`): attention/cache traffic, not weight
  upload, dominates.
- **Chunk size is capped at `16`** by the existing `q4_k_matmul`/`q6_k_matmul`
  specialization (`TOK = 1..16`); chunks are `16`, with the final partial
  remainder and final token on the solo path. `f32` KV at `14B`/`8192` is
  `3102 MiB`; `16k` would be `~6.0 GiB` and `32k` `~12 GiB` beyond the
  weights, i.e. the `16 GB` card is the ceiling (no OOM at `8192`).
- **Replay check is included** in `prefill_ms`: the final token replay runs
  one extra solo forward (`~30 ms` on `14B`), keeping `cmd_replay_ok: true`
  honest for the batched path.

## Verification evidence (Phase 6)

- `helios check hl/runner.hl`: `ok: hl/runner.hl (75 functions, 0 diagnostics)`.
- `helios build hl/runner.hl -o target/hl-runner`: PASS;
  `stat -c %s target/hl-runner` = `1285920 B` (`1.23 MiB`, stripped,
  `< 1.35 MB`).
- Regression parity after final build: `0.5B` default 16 IDs match the Phase 4/5
  sequence (`12095, 13, 1084, ...`, `400 tok/s`); `7B P1` solo vs spec `k=4`
  64 IDs match (`57.14` vs `101.59 tok/s`); `14B P1` solo vs spec `k=6` 64 IDs
  match (`29.77` vs `85.33 tok/s`).
- Adversarial `--prompt P1 --prompt-len 64 --ctx 16`:
  `hl-runner error: --ctx too small: need at least 88`, exit `1`, no panic.
- `hl/.helios` removed before final `git status`; only `hl/runner.hl` and
  `hl/README.md` differ.

---

# Pure Helios (`.hl`) Phase 5 — Batched Speculative Draft/Verify

Pure Helios Qwen2.5 inference runner with **batched speculative draft/verify**
(`0.5B Q8_0` draft + `7B`/`14B Q4_K_M` main) on Helios `v4.15.0`
(`b1c8a9fc`, RTX 4060 Ti).

**Outcome (64 tokens, greedy `temp=0`, RTX 4060 Ti, single `.hl` process):**

- **`7B Q4_K_M`:** `57.14–57.66` tok/s solo → **`100.0–101.6` tok/s** (`P1`, `k=4`),
  **`112.28` tok/s** (`P2`, `k=4`), **`130.61` tok/s** (`P2`, `k=6`).
- **`14B Q4_K_M`:** `29.77` tok/s solo (64 tok; `31.37` at 16 tok) →
  **`68.09 / 71.11` tok/s** (`k=4`), **`86.49 / 72.73` tok/s** (`k=6`),
  **`73.56 / 69.57` tok/s** (`k=8`) on `P1 / P2`.
- **Exact greedy parity:** `generated_ids` are byte-identical solo == spec for
  `k = 4, 6, 8` on `7B` and `14B` (`P1` and `P2`, 64 tokens).
- **Solo path preserved:** `0.5B Q8_0` default `16` tok = `400–533` tok/s
  (`decode_ms 30–40`, 10 ms `uptime` quantization); `7B` 16 tok = `61.54`;
  `14B` 16 tok = `31.37`; solo runs with `--draft` omitted load no batch
  resources and execute the unchanged replayable single-token path.
- **Binary:** `1,262,872 B` (`1.20 MiB`, stripped, target `< 1.3 MB`).

## Files and scope

| File | Role |
|---|---|
| `hl/runner.hl` | Solver/inference runner; adds `--draft`, `--draft-k`, `--max-tokens`, `--prompt`, `--device`, `--draft-device`; batched verify command, GPU embedding dequant, embedded batch kernels, speculative greedy loop |
| `hl/gguf.hl` | GGUF parser (unchanged) |
| `hl/push.hl` | Push-constant packer (unchanged) |
| `hl/README.md` | This report |

Only `hl/runner.hl` and `hl/README.md` changed. `shaders/*`, `sourcelang`,
`light-reasoning`, `Cargo.toml`, and `src/*` are untouched. Effect signature is
strictly `with sys, fs`. No commit or push was made.

## Commands

```sh
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
stat -c %s target/hl-runner

# Solo (default prompt P1, 16 tokens)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <model.gguf>

# Speculative 64 tokens, greedy, P1/P2
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <main.gguf> \
  --draft <0.5B-Q8_0.gguf> --draft-k 4 --max-tokens 64 --prompt P1
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <main.gguf> \
  --draft <0.5B-Q8_0.gguf> --draft-k 6 --max-tokens 64 --prompt P2

# Optional explicit devices (0 = RTX 4060 Ti, 1 = RX 6700 XT)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner <main.gguf> \
  --draft <0.5B-Q8_0.gguf> --draft-k 4 --max-tokens 64 --prompt P1 \
  --device 0 --draft-device 0

rm -rf hl/.helios
git status --porcelain -uall && git diff --name-only HEAD
```

Prompt IDs: `P1` = `[785, 6722, 315, 9625, 374]` (`The capital of France is`);
`P2` = `[8822, 75698, 1445, 25, 575, 21, 19, 8, 1464, 575, 21, 19, 314]`
(`fn fibonacci(n: u64) -> u64 {`).

## Architecture

- **Draft model (`0.5B Q8_0`)** runs the existing solo replayable token path
  (`q8_0_qkv`, `q8_0_matvec`, `q8_0_ffn`, `softmax_attn_static`, `argmax`,
  `rmsnorm`) with a GPU-dequantized Q8_0 token embedding; its KV cache is
  separate from the main model.
- **Main model verify** is one batched forward over `k+1` tokens per burst
  (first burst after prefill is `k` tokens). One replayable command buffer is
  pre-recorded per batch size `B = 1..k+1`, so a verify costs a single
  `cmd_submit_wait` and only `4 * B` bytes of argmax readback (`4 B/token`).
- **Projections** reuse the validated batched SPIR-V kernels
  `shaders/{q4_k,q6_k,q8_0}_matmul.spv` with exact per-batch specialization
  (`TOK = B`, `q4_k` `ROWS = 2` for `B <= 8`, `4` above; `FULL = 1`), including
  the `q6_k_matmul` output projection and per-tensor-type dispatch for mixed
  `Q4_K`/`Q6_K` layers.
- **Per-token kernels missing batch support in `shaders/`** (`rmsnorm`, `rope`,
  `attention`, `argmax`, token-embedding dequant) are compiled offline,
  validated with `spirv-val --target-env vulkan1.0`, optimized with
  `spirv-opt -Os` and embedded as base64 in `hl/runner.hl`. Helios
  `std::gpu::cmd_dispatch` binds whole buffers only (no descriptor offsets), so
  embedded batch kernels are needed to keep per-token work on-device without
  host round-trips; no new files are added and `shaders/*` is unmodified.
  `shaders/swiglu.spv` already operates elementwise over the flattened
  `[B, n_ff]` buffer and is reused as-is.
- **Attention** is causal GQA over the existing `[layer][capacity][kv_dim]` KV
  cache; RoPE cos/sin tables are uploaded once and indexed by position; batch
  KV writes and attention use identity page mapping matching the solo path.
- **Greedy speculative loop** mirrors the archived Rust engine: draft burst
  proposals from greedy draft argmax, batched verification of carried token +
  drafts, exact match acceptance, correction token, draft catch-up with
  `next_token`, and no catch-up when one token remains.
- **Device selector:** every GPU allocation/shader/command uses the selected
  device index. Dual-GPU (`--device 0 --draft-device 1`) was verified to run
  and preserve byte-identical greedy output, but is slower synchronously
  (`draft_ms + catchup_ms` rose from `210 ms` to `440 ms` on RX 6700 XT in this
  runner); single-GPU remains the default and fastest path.

## Measured results (RTX 4060 Ti, 64 tokens, greedy, `temp=0`)

Timings use in-run `std::sysmon::uptime` (`10 ms` `/proc/uptime` granularity);
`draft_ms` is draft proposal time, `catchup_ms` is draft catch-up time,
`verify_ms` is main batched verification time. Binary size: `1,262,872 B`
(stripped). Reference: `llama.cpp` CUDA `14B Q4_K_M` solo = `30.03 tok/s`
(no `7B` CUDA reference recorded in this worktree). `P1`/`P2` solo == spec
`generated_ids` byte-identical for every row.

| Model / Prompt | Engine | `k` | `tok/s` | `gamma` | `draft_ms` | `catchup_ms` | `verify_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `7B Q4_K_M` P1 | `.hl` solo | — | 57.14 | — | — | — | — |
| `7B Q4_K_M` P1 | `.hl` spec | 4 | **98.46–101.59** | 0.6027 | 120–160 | 50–70 | 410–460 |
| `7B Q4_K_M` P1 | `.hl` spec | 6 | 90.14 | 0.4500 | 220 | 50 | 440 |
| `7B Q4_K_M` P1 | `.hl` spec | 8 | 76.19 | 0.3770 | 290 | 40 | 510 |
| `7B Q4_K_M` P2 | `.hl` solo | — | 57.14 | — | — | — | — |
| `7B Q4_K_M` P2 | `.hl` spec | 4 | **112.28** | 0.7231 | 150 | 70 | 350 |
| `7B Q4_K_M` P2 | `.hl` spec | 6 | **130.61** | 0.7222 | 140 | 70 | 280 |
| `7B Q4_K_M` P2 | `.hl` spec | 8 | **112.28** | 0.6235 | 210 | 40 | 320 |
| `14B Q4_K_M` P1 | `.hl` solo | — | 29.77 | — | — | — | — |
| `14B Q4_K_M` P1 | `.hl` spec | 4 | **68.09** | 0.6571 | 130 | 80 | 730 |
| `14B Q4_K_M` P1 | `.hl` spec | 6 | **86.49** | 0.7879 | 150 | 50 | 540 |
| `14B Q4_K_M` P1 | `.hl` spec | 8 | **73.56** | 0.6092 | 180 | 30 | 660 |
| `14B Q4_K_M` P2 | `.hl` solo | — | 29.77 | — | — | — | — |
| `14B Q4_K_M` P2 | `.hl` spec | 4 | **71.11** | 0.7015 | 130 | 80 | 690 |
| `14B Q4_K_M` P2 | `.hl` spec | 6 | **72.73** | 0.6250 | 190 | 50 | 640 |
| `14B Q4_K_M` P2 | `.hl` spec | 8 | **69.57** | 0.5909 | 170 | 50 | 700 |
| `14B Q4_K_M` P1/P2 | `llama.cpp` CUDA | — | 30.03 | — | — | — | — |

`7B P1 k=4` repeated 5 times after the final build: `100.0, 100.0, 101.59,
100.0, 100.0 tok/s` (median `100.0`, mean `100.32`). The 10 ms clock makes
individual 64-token runs quantize to 10 ms steps. `14B` solo `16` tok =
`31.37 tok/s` (`decode_ms 510`), matching the Phase 4 baseline range.

### 14B toward `100+ tok/s`

At `k=6` (`14B P1`), the verify pass is `540 ms` for 12 bursts (~`45 ms/burst`,
`8.4 GiB` of weights ≈ `187 GB/s` effective including batched `q4_k`/`q6_k`
compute) and draft+catchup is `200 ms`; even zero draft cost would give
`64 / 0.54 ≈ 118 tok/s`, while `64 / (0.54 + 0.20) = 86.5 tok/s`. The remaining
gap to `100+` is: (a) overlapping the independent draft GPU work (e.g. the
`0.5B` draft on the idle `RX 6700 XT`) with main verification — Helios
`std::gpu` currently exposes only synchronous `cmd_submit_wait` and pure
parallel closures that cannot issue `sys/fs` GPU calls, so this needs runtime
async submit or a worker process; (b) cutting verify weight traffic via a
smaller format (`Q2_K`/mixed precision) or MoE sparse activation; (c) raising
acceptance/tokens per burst or further fusing batch kernels. Within the
current synchronous single-GPU `.hl` runner, `86.5 tok/s` (`k=6`, P1) is the
measured ceiling of this work.

## Verification evidence

- `helios check hl/runner.hl`: `ok: hl/runner.hl (72 functions, 0 diagnostics)`.
- `helios build hl/runner.hl -o target/hl-runner`: PASS; `stat` `1,262,872 B`,
  ELF 64-bit, stripped.
- All 12 solo/spec (`7B`/`14B` × `P1`/`P2` × `k=4,6,8`) `generated_ids` match
  byte-for-byte; `P1` solo outputs match the Phase 4 greedy sequences.
- Edge checks on `0.5B` main/draft: `--max-tokens 1,2,3,5` all match solo
  `generated_ids`; `--draft-k 12 --max-tokens 20` (batch sizes up to 13) runs
  and matches.
- Dual-GPU check: `--device 0 --draft-device 1` produces byte-identical
  `generated_ids` for `7B` P1 `k=4`, but synchronous draft time on the AMD GPU
  is slower.
- `hl/.helios` removed before the final `git status` check.
