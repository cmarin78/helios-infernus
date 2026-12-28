# CURRENT_STATE.md — `helios-infer`

**Updated:** 2026-12-27 (-03:00)
**Coordinator / Auditor:** Antigravity (`agy`) · **Execution muscle:** DeepSeek via manual `omp` (do **not** use `cockpit` — marked for review)
**Isolation:** Independent git repo at `/home/cmarin78/Documents/Projects/pi/helios-infer` (zero changes inside `sourcelang` or `light-reasoning`/Synap).

## Tooling Notes

- **`cockpit`:** `REVIEW_PENDING` — do not dispatch via `cockpit` for now; run `omp` manually in the phase worktree.

## Phases & Worktrees

| Phase | Branch | Worktree | Spec | Prompt | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 0** — Baseline (`llama.cpp`) | `feat/phase0-baseline` | `../helios-infer-phase0` | [`specs/PHASE_0_BASELINE.md`](../specs/PHASE_0_BASELINE.md) | [`prompts/PHASE_0_DEEPSEEK.md`](../prompts/PHASE_0_DEEPSEEK.md) | `DONE` (merged `566ed31`) |
| **Phase 1** — GGUF + CPU `Q8_0`/`Q4_K` | `feat/phase1-cpu-core` | `../helios-infer-phase1` | [`specs/PHASE_1_CPU_CORE.md`](../specs/PHASE_1_CPU_CORE.md) | [`prompts/PHASE_1_DEEPSEEK.md`](../prompts/PHASE_1_DEEPSEEK.md) | `DONE` (merged `fd608be`) |
| **Phase 2** — Arena KV + Prefix Cache | `feat/phase2-arena-prefix-cache` | `../helios-infer-phase2` | [`specs/PHASE_2_ARENA_PREFIX_CACHE.md`](../specs/PHASE_2_ARENA_PREFIX_CACHE.md) | [`prompts/PHASE_2_DEEPSEEK.md`](../prompts/PHASE_2_DEEPSEEK.md) | `DONE` (merged `ef97d14`) |
| **Phase 3** — Vulkan `dlopen` Backend | `feat/phase3-vulkan-backend` | `../helios-infer-phase3` | [`specs/PHASE_3_VULKAN_BACKEND.md`](../specs/PHASE_3_VULKAN_BACKEND.md) | [`prompts/PHASE_3_DEEPSEEK.md`](../prompts/PHASE_3_DEEPSEEK.md) | `DONE` (merged `66236b1`) |
| **Phase 3B** — `Q6_K` Support (`7B`/`14B`) | `feat/phase3b-q6k` | `../helios-infer-phase3b-q6k` | *(small follow-up)* | [`prompts/PHASE_3B_Q6K_DEEPSEEK.md`](../prompts/PHASE_3B_Q6K_DEEPSEEK.md) | `DONE` (merged `93fad6b`) |
| **Phase 4** — Speculative + WFQ | `feat/phase4-speculative-wfq` | `../helios-infer-phase4` | [`specs/PHASE_4_SPECULATIVE_WFQ.md`](../specs/PHASE_4_SPECULATIVE_WFQ.md) | [`prompts/PHASE_4_DEEPSEEK.md`](../prompts/PHASE_4_DEEPSEEK.md) | `DONE` (merged `c7cd2ec`) |
| **Phase 5** — Vulkan Batched + Tuning | `feat/phase5-vulkan-batched-tuning` | `../helios-infer-phase5` | [`specs/PHASE_5_VULKAN_BATCHED_TUNING.md`](../specs/PHASE_5_VULKAN_BATCHED_TUNING.md) | [`prompts/PHASE_5_DEEPSEEK.md`](../prompts/PHASE_5_DEEPSEEK.md) | `DONE` (merged `a4e53dd`) |
| **Phase 6** — Solo Bandwidth + `1.58-bit` | `feat/phase6-bandwidth-ternary` | `../helios-infer-phase6` | [`specs/PHASE_6_BANDWIDTH_AND_TERNARY.md`](../specs/PHASE_6_BANDWIDTH_AND_TERNARY.md) | [`prompts/PHASE_6_DEEPSEEK.md`](../prompts/PHASE_6_DEEPSEEK.md) | `DONE` (merged `a35ba3c`) |
| **Phase 7** — Fusion + Barrier Elimination | `feat/phase7-fusion-barriers` | `../helios-infer-phase7` | [`specs/PHASE_7_FUSION_BARRIERS.md`](../specs/PHASE_7_FUSION_BARRIERS.md) | [`prompts/PHASE_7_DEEPSEEK.md`](../prompts/PHASE_7_DEEPSEEK.md) | `DONE` (merged `381336d`) |
| **Phase 8** — Solo `uvec4`/128t/2D + Coherence | `feat/phase8-batch-fusion-coherence` | `../helios-infer-phase8` | [`specs/PHASE_8_BATCH_FUSION_COHERENCE.md`](../specs/PHASE_8_BATCH_FUSION_COHERENCE.md) | [`prompts/PHASE_8_DEEPSEEK.md`](../prompts/PHASE_8_DEEPSEEK.md) | `DONE` (r2 merged `6f4c9c7`) |
| **Phase 9** — Local Server (`HTTP` + `stdio`) | `feat/phase9-local-server` | `../helios-infer-phase9` | [`specs/PHASE_9_LOCAL_SERVER.md`](../specs/PHASE_9_LOCAL_SERVER.md) | [`prompts/PHASE_9_DEEPSEEK.md`](../prompts/PHASE_9_DEEPSEEK.md) | `DONE` (merged `14b2b11`) |
| **Phase 10** — Spec Chat + Multi-GPU (NV+AMD) | `feat/phase10-multigpu-spec-chat` | `../helios-infer-phase10` | [`specs/PHASE_10_MULTIGPU_SPEC_CHAT.md`](../specs/PHASE_10_MULTIGPU_SPEC_CHAT.md) | [`prompts/PHASE_10_DEEPSEEK.md`](../prompts/PHASE_10_DEEPSEEK.md) | `DONE` (merged `a86c142`) |
| **Phase 11** — RDNA2 Tuning + Async Overlap | `feat/phase11-rdna2-overlap` | `../helios-infer-phase11` | [`specs/PHASE_11_RDNA2_OVERLAP.md`](../specs/PHASE_11_RDNA2_OVERLAP.md) | [`prompts/PHASE_11_DEEPSEEK.md`](../prompts/PHASE_11_DEEPSEEK.md) | `DONE` (merged `a65ecf4`) |

## Verified Phase 0 Baseline (`566ed31`)

- Runtime footprint: `llama-server` ELF `17,888 B`, `llama-b12284/*.so` `229.52 MiB` + `cudart/*.so` `828.64 MiB` (**`1,058.18 MiB` total closure**).
- `cpu-0.5b-q8_0`: cold-start `616.84 ms`, peak RSS `1,144,724 KB`, cold TTFT `77.10 ms` -> steady `30.23 ms` (`2.55×`, `95.6%` cache hit), decode `67.58 tok/s`.
- `cpu-3b-q8_0`: cold-start `3,436.55 ms`, peak RSS `4,129,912 KB`, cold TTFT `347.84 ms` -> steady `145.07 ms` (`2.40×`, `95.6%` cache hit), decode `11.71 tok/s`.
- `gpu-14b-q4_k_m`: skipped cleanly (ComfyUI held `120 MiB` VRAM). Re-run once GPU is free before Phase 3 comparison.

## Verified Phase 1 CPU Core (`fd608be`)

- **Zero Cargo dependencies** (`[dependencies]` empty); `ldd` closure = `libc` / `libm` / `libgcc_s` (`~3.41 MiB` vs `1,058.18 MiB` `llama.cpp` + CUDA).
- **Stripped binary:** **`532,936 B`** (~520 KiB, `lto = "fat"`, `strip = "symbols"`).
- **Cold-start:** `66.28 ms` (`9.3×` faster than `llama-server` `616.84 ms`).
- **Peak RSS:** `557,480 KB` (`−51%` vs `llama-server` `1,144,724 KB`).
- **Decode (`qwen2.5-0.5b-instruct-q8_0.gguf`, single-threaded):** `47.5–48.1 tok/s` (parity verified on 477-token Synap prompt).
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`33 passed, 0 failed`).

## Verified Phase 2 KV Arena + Prefix Cache (`ef97d14`)

- **Stripped binary:** **`563,352 B`** (~550 KiB, only `+30 KB` over Phase 1); still `0` Cargo deps and only `libc`/`libm`/`libgcc_s`.
- **Zero-alloc decode:** `decode_forward_makes_zero_heap_allocations` verified `0` heap allocations over 8 decode steps.
- **Prefix cache (4 tails, 452-token pinned prefix):** **`95.41%` token hit rate**, `f32` steady TTFT `590.6 ms` vs `11,595.2 ms` cold (**`19.6×`**), `q8_0` `637.6 ms` vs `12,100.3 ms` (**`19.0×`**).
- **Arena KV compression:** `f32` `100.66 MB` vs `Q8_0` `26.74 MB` (**`3.76×`** smaller).
- **Exact parity:** `0.000000` max logit drift cached vs cold within each format (`f32`, `f16`, `q8_0`).
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`51 passed, 0 failed`).

## Verified Phase 3 Vulkan Backend (`66236b1`)

- **Stripped binary:** **`745,864 B`** (~729 KiB, `< 5 MB`), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s` (`libvulkan`/`libcudart`/`libcublas` absent).
- **`0.5B Q8_0` Vulkan (RTX 4060 Ti):** **`255.93 tok/s`** live E2E (`prefill_ms=21.02`, `decode_ms=62.52`); worker bench `241.73 tok/s` (`3.58×` vs `llama.cpp` CPU), `318.84 ms` cold-start, `816 MiB` GPU.
- **`3B Q8_0` Vulkan (RTX 4060 Ti):** **`49.65 tok/s`** (`4.24×` vs `llama.cpp` CPU `11.71 tok/s`), `1,059.19 ms` cold-start, `3,791 MiB` GPU, prefix cache `21.4×` TTFT (`10,033 → 469 ms`).
- **GPU vs CPU parity:** `max abs diff = 0.000021` (`0.5B`), `0.000023` partial offload, `0.000000` prefix cache drift, byte-identical greedy on `3B`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`58 passed, 0 failed`).
- **Blocker discovered cleanly:** `Qwen2.5-7B/14B-Q4_K_M` contain `Q6_K` (GGML type 14) tensors — queued in `Phase 3B`.

## Verified Phase 3B `Q6_K` (`93fad6b`)

- **Stripped binary:** **`760,928 B`** (~743 KiB), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Numerical parity:** `Q6_K` CPU `0.000028`, Vulkan vs CPU synthetic `0.000015`, 7B E2E 12-step logits `0.000520` (`argmax` identical).
- **`Qwen2.5-7B-Instruct-Q4_K_M` (RTX 4060 Ti):** **`16.44 tok/s`**, `4,823 MiB` VRAM, `989.58 ms` cold-start.
- **`Qwen2.5-14B-Instruct-Q4_K_M` (RTX 4060 Ti):** **`8.58 tok/s`**, `9,904 MiB` VRAM, `1,807.15 ms` cold-start.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`62 passed, 0 failed`).
- **Next perf lever after Phase 4:** Vulkan shader bandwidth tuning (`Q4_K`/`Q6_K`) + batched prefill matmul to close the gap against `llama.cpp` CUDA (`~38 tok/s` on 14B).

## Verified Phase 4 Speculative + WFQ (`c7cd2ec`)

- **Stripped binary:** **`948,400 B`** (~926 KiB — **still `< 1 MB`**), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`75 passed, 0 failed`).
- **Greedy exact equivalence:** identical SHA-256 output across solo, `k=4`, and `k=6` on `P1`/`P2`/`P3`.
- **CPU `7B Q4_K_M` solo → Speculative (`0.5B` Vulkan draft + batched AVX2 verify):**
  - `P1` (`The capital of France is`): `1.945 → 16.366 tok/s` (**`8.4×`**, `gamma=0.80`)
  - `P2` (`fn fibonacci`): `1.963 → 13.498 tok/s` (**`6.9×`**, `gamma=0.60`)
  - `P3` (`tail_2 reasoning`): `1.907 → 9.192 tok/s` (**`4.8×`**, `gamma=0.42`)
- **Known gap (next frontier):** Vulkan shaders currently only run single-token `matvec` (no batched verify / batched prefill yet), so GPU speculative falls back to sequential early-stop instead of beating solo GPU (`16.44 tok/s` on `7B`).

## Verified Phase 5 Vulkan Batched Matmul + Tuning (`a4e53dd`)

- **Stripped binary:** **`1,068,456 B`** (`1.02 MiB`, `< 1.5 MB` target), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`78 passed, 0 failed`), `spirv-val --target-env vulkan1.0` PASS on all 6 `.spv`.
- **RTX 4060 Ti Antes (`b00c3ee`) → Después:**
  - `14B Q4_K_M` solo decode: `8.265 → 21.354 tok/s` (**`2.58×`**), prefill `622.4 → 68.8 ms` (**`9.0×`**).
  - `7B Q4_K_M` solo decode: `15.996 → 45.689 tok/s` (**`2.86×`**), prefill `321.7 → 37.7 ms` (**`8.5×`**).
  - `3B Q8_0` cold prefill (477-token Synap prompt): **`10,041.0 → 798.7 ms`** (**`12.6×`**).
- **GPU Speculative (`0.5B` Vulkan draft → main Vulkan batched verify, `k=4`, byte-identical SHA-256 greedy):**
  - `7B P1`: `46.11 → 79.32 tok/s` (**`1.72×`**, `gamma=0.75`) · `7B P2`: `46.19 → 56.54 tok/s` (**`1.22×`**)
  - `14B P1`: `21.60 → 49.84 tok/s` (**`2.31×`**, `gamma=0.78` — **beats `llama.cpp` CUDA `~38 tok/s` by +31%!**)
  - `14B P2`: `21.53 → 49.11 tok/s` (**`2.28×`**, `gamma=0.82`)
  - `14B P3`: `21.52 → 38.72 tok/s` (**`1.80×`**, `gamma=0.59`)

## Verified Apples-to-Apples A/B (`14B Q4_K_M`, RTX 4060 Ti, 64 tok, `temp=0`)

- `llama.cpp` CUDA (`b12284`, `1,058.18 MiB` closure): solo `30.03 tok/s` (P1) / `30.09 tok/s` (P2); prefill `41.84 ms` (5 tok) / `56.98 ms` (13 tok); VRAM `9,341 MiB`.
- `helios-infer` Vulkan (`1.02 MiB`, `0` C/CUDA deps): solo `20.82 tok/s` (P1) / `20.79 tok/s` (P2); prefill `68.43 ms` / `128.13 ms`; **spec `k=4` `43.29 tok/s` (`+44.2%` vs CUDA) / `45.26 tok/s` (`+50.4%` vs CUDA)**.

## Verified Phase 6 Vulkan Bandwidth + `1.58-bit` Ternary (`a35ba3c`)

- **Stripped binary:** **`1,108,824 B`** (`1.06 MiB`, `< 2 MB`), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`82 passed, 0 failed`), `spirv-val --target-env vulkan1.0` PASS on all 10 `.spv`.
- **`Qwen2.5-14B-Instruct-Q4_K_M` (RTX 4060 Ti, 64 tok, `temp=0`, SHA-256 greedy byte-identical):**
  - Solo: `20.82 → 26.56 tok/s` (P1) / `20.79 → 26.50 tok/s` (P2) — **`88.4%` of `llama.cpp` CUDA `30.03 tok/s`**!
  - Prefill: `P1` `68.43 → 51.30 ms` (`vs 41.84 ms` CUDA) · `P2` `128.13 → 95.06 ms` (`vs 56.98 ms` CUDA).
  - **Spec `k=4` (`0.5B` draft):** **`P1` `54.43 tok/s` (`+81.3%` vs CUDA)** · **`P2` `56.70 tok/s` (`+88.4%` vs CUDA)**!
  - Measured barrier ceiling: ~`3.05 ms/token` sits in `432` per-token compute barriers (without touching `softmax_attn`/`rope`).
- **`src/ternary.rs` (`1.58-bit` base-3 prototype):**
  - Footprint: **`0.2109 B/weight`** (`3.54 MB` vs `9.44 MB` `Q4_K` vs `17.83 MB` `Q8_0` at `4096×4096`).
  - Finding: CPU base-3 unpacking is compute-bound (`1.6 GB/s` AVX2 vs `23.1 GB/s` `Q8_0`); future fast ternary should use **2-bit SIMD/LUT** or **GPU bit-sliced** packing.

## Verified Phase 7 Fusion + Barrier Elimination (`381336d`)

- **Stripped binary:** **`1,250,200 B`** (`1.19 MiB`, `< 2 MB`), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`82 passed, 0 failed`), `spirv-val --target-env vulkan1.0` `ALL SPV PASS`.
- **Barriers/token (solo):** `14B` **`432 → 240`** layer (`434 → 242` total) · `7B` **`252 → 140`** layer (`254 → 142` total).
- **`Qwen2.5-14B-Instruct-Q4_K_M` (RTX 4060 Ti, 64 tok, `temp=0`, SHA-256 identical):**
  - Solo: **`29.65 / 29.59 tok/s`** (**`98.7%` of `llama.cpp` CUDA `30.03 / 30.09`!**)
  - Prefill: `P1` `46.05 ms` (`vs 41.84 ms` CUDA) · `P2` `80.07 ms` (`vs 56.98 ms` CUDA).
  - **Spec `k=4`:** **`62.61 / 65.53 tok/s`** (**`+108.5%` / `+117.8%` vs `llama.cpp` CUDA!**)
  - VRAM allocated: `10,376,808,984 B` (**`−712 MB`** vs Phase 6; peak `9,854 MiB` solo / `10,558 MiB` spec).
- **`Qwen2.5-7B-Instruct-Q4_K_M` (RTX 4060 Ti, 64 tok, `temp=0`, SHA-256 identical):**
  - Solo: **`57.02 / 56.97 tok/s`**
  - Spec `k=4`: `P1` **`92.84`** · **`P2` `101.04 tok/s`**
  - Spec `k=6`: `P1` **`88.50`** · **`P2` `109.34 tok/s` (`100+` BROKEN!)**

## Phase 8 r1 Audit Verdict — `BLOCKED_REGRESSION` (do NOT merge as-is)

- **Kept / proven wins:** solo `14B Q4_K_M` improved **`29.65 → 29.85 tok/s`** (`P1`) / **`29.59 → 29.81 tok/s`** (`P2`) (**`99.4%` of `llama.cpp` CUDA `30.03`!**); 128-token `P3` SHA-256 greedy parity confirmed exact on `14B` & `7B`; `0.5B` draft beat `1.5B-coder` (`58.93` vs `37.76 tok/s`, `gamma 0.70` vs `0.57`).
- **Rejected regression:** `q4_k_ffn_batch` / `q4_k_qkv_batch` recomputed RMSNorm/gamma inside the matmul loop (`~39.4 ms` vs `~29.9 ms` separated), causing:
  - `14B` prefill `P1` `46.05 → 51.53 ms` (`+11.9%`), `P2` `80.07 → 91.31 ms` (`+14.0%`).
  - `14B` spec `k=4` `62.61 → 56.37` / `65.53 → 58.81` (`−10%`).
  - `7B` spec `k=6` `P2` `109.34 → 98.82` (dropped below `100+`).
  - Binary grew `1.19 → 1.35 MiB` for slower batch code.

## Verified Phase 8 r2 Wins (`6f4c9c7`) — Every Metric New Record, Zero Regressions

- **Stripped binary:** **`1,252,120 B`** (`1.19 MiB`, only `+1,920 B` over Phase 7), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`82 passed, 0 failed`), `spirv-val --target-env vulkan1.0` `ALL 15 SPV PASS`.
- **Kept:** `uvec4` Q4_K meta loads, 128-thread `q4_k_qkv`/`q4_k_ffn`, 2D `matvec` grids, and fixed `8`-warp grid for Q8_0 fused draft path. **Dropped:** regressed `q4_k_ffn_batch`/`q4_k_qkv_batch` shaders.
- **All-time records (RTX 4060 Ti, `temp=0`, 64 tok, exact SHA-256 greedy parity incl. 128-tok `P3`):**
  - `14B Q4_K_M` solo: **`29.83 / 29.78 tok/s`** (`mean 29.81` — **`99.3%` of `llama.cpp` CUDA `30.03`!**)
  - `14B Q4_K_M` prefill: **`43.11 ms` (P1)** / **`76.12 ms` (P2)** (vs CUDA `41.84 / 56.98 ms`)
  - `14B Q4_K_M` spec `k=4`: **`64.59 tok/s` (P1)** / **`67.14 tok/s` (P2, mean `67.33` — `+123.1%` vs CUDA!)**
  - `7B Q4_K_M` spec `k=4` P2: **`102.79 tok/s` (mean `103.22`)**
  - `7B Q4_K_M` spec `k=6` P2: **`110.95 tok/s` (mean `111.16` — all-time record!)**
- **Draft study:** `qwen2.5-0.5b-instruct-q8_0.gguf` beat `1.5b-coder` (`58.93` vs `37.76 tok/s`, `gamma 0.70` vs `0.57`).

## Verified Phase 9 Local Server (`14b2b11`)

- **Stripped binary:** **`1,497,992 B`** (`1.43 MiB`, `< 1.5 MB`), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`97 passed, 0 failed`).
- **HTTP/1.1 (`serve`):** `GET /health`, `/v1/models`, `/stats`; `POST /completion`, `/v1/completions`, `/v1/chat/completions` (ChatML Qwen2.5 + SSE `stream: true`). Server ↔ CLI parity: solo `29.82` vs `29.815`, spec `k=4` `64.44` vs `64.506` (exact SHA-256). Prefix cache hit `94%` (`1,356/1,442` reused tokens).
- **Security fail-closed:** `400` bad JSON/UTF-8/depth>32/`max_tokens>ctx_limit`, `404`, `405`, `413` body>4 MiB, `431` headers>16 KiB; loopback default.
- **`stdio` JSONL:** `0` open TCP sockets on `--device cpu`, resilient loop on malformed lines, streaming supported.
- **Minor follow-up:** wire `speculative` into pre-tokenized `generate_token_ids` so `/v1/chat/completions` also gets the `64–67 tok/s` speculative boost.

## Verified Phase 10 Speculative Chat + Heterogeneous Multi-GPU (`a86c142`)

- **Stripped binary:** **`1,483,576 B`** (`1.415 MiB` — *smaller* than Phase 9!), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`100 passed, 0 failed`).
- **`helios-infer devices`:** NVIDIA **RTX 4060 Ti** (`16,380 MiB`) + AMD **Radeon RX 6700 XT** (`12,272 MiB`, RADV NAVI22) + `llvmpipe`.
- **Track A (`/v1/chat/completions`, `14B` + `0.5B` draft, `temp=0`, SHA-256 identical):**
  - Solo JSON: `29.47 tok/s` · **Spec JSON: `57.07 tok/s`** (`gamma=0.875`) · **Spec SSE: `58.42 tok/s`** (`gamma=0.875`).
- **Track B (`14B Q4_K_M`, 64 tok, `k=4`, byte-identical SHA-256):**
  - Solo `4060 Ti`: `29.87 / 29.81 tok/s`
  - **Single-GPU spec (`4060 Ti` main + draft):** **`65.09 / 67.64 tok/s`** *(new all-time `14B` record!)*
  - **Multi-GPU (`4060 Ti` main + `RX 6700 XT` draft):** **`52.88 / 56.05 tok/s`** (`1.77× / 1.88×` vs solo; same `gamma=0.6571/0.7015`; `+44–66 ms` `draft_ms` on RADV NAVI22 vs RTX 4060 Ti).

## Verified Phase 11 RDNA2 Tuning + Async Multi-GPU Overlap (`a65ecf4`)

- **Stripped binary:** **`1,627,672 B`** (`1.55 MiB`, `< 2 MB`), `0` Cargo deps, `ldd` only `libc`/`libm`/`libgcc_s`.
- **Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (`100 passed, 0 failed`), `spirv-val --target-env vulkan1.0` `ALL 15 SPV PASS`.
- **Root cause found:** RX 6700 XT was already faster than RTX 4060 Ti on `0.5B Q8_0` solo (`375.7 → 390.1 tok/s` vs `366.8`!). Phase 10's slowdown was `pp_dpm_sclk` dropping to `500 MHz` during idle `42 ms` verify gaps.
- **Multi-GPU (`4060 Ti` main + `RX 6700 XT` draft, async `std::thread::scope` + `mpsc` lookahead, `k=4`, `64` tok, `temp=0`, SHA-256 byte-identical):**
  - **`P1`:** `52.88 →` **`68.29 tok/s`** (**beats Single-GPU `65.09`**, **`2.27×` `llama.cpp` CUDA `30.03`!**, `overlap_ms = 512.5 ms`).
  - **`P2`:** `56.05 →` **`73.49 tok/s`** (**beats Single-GPU `67.64`**, **`2.44×` `llama.cpp` CUDA `30.09`!**, `overlap_ms = 406.5 ms`).

## Next Single Action

`helios-infer` (`1.55 MiB`, `0` C/CUDA/ROCm deps, **`73.49 tok/s` `14B` NVIDIA+AMD**, **`111 tok/s` `7B`**, **`390 tok/s` `0.5B`**) is a verified drop-in replacement. Next: **(a)** smoke-test `helios-infer serve` live behind **Synap** (`SYNAP_GPU_MASTER_URL`) or **(b)** clean up merged phase worktrees.
