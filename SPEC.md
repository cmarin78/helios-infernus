# `helios-infer` — Technical Specification

> **Status:** Draft Spec (isolated workspace outside `sourcelang` to keep the Helios core repository clean).
> **Workspace:** `/home/cmarin78/Documents/Projects/pi/helios-infer`
> **Goal:** A minimal, ultra-lightweight, zero-C-dependency local LLM inference engine in pure Rust/Helios + Vulkan (`dlopen`) designed to minimize **bytes moved per emitted token** rather than scale hardware requirements.

---

## 1. Thesis: Shrink the Whale, Do Not Build a Bigger Ship

Autoregressive LLM decoding (`batch = 1`) is **memory-bandwidth bound**, not language-runtime bound. Rewriting C++ loops in Rust or Helios alone does not bypass VRAM/DDR bandwidth limits.

`helios-infer` targets real end-to-end efficiency through two complementary fronts:

1. **System Leanness (vs. generic engines):** zero C/Python/CUDA runtime bloat, single small binary, millisecond cold-start, zero HTTP/IPC overhead in-process, arena-backed memory with `0 ms` GC pauses, and kernel-enforced `!net` sandboxing (`O_NOFOLLOW` read-only weights).
2. **Bandwidth Reduction (bytes read per token):**
   - **Aggressive low-bit weights (`Q4_K` / `Q8_0`, later optional `1.58-bit` / ternary):** `4x–8x` less traffic than FP16/BF16, and `16x` less than `f64`.
   - **Byte-identical Prefix Cache:** skip redundant prefill computation across turns/tasks.
   - **Fixed working window + external relational memory:** avoid quadratic prefill and massive KV-cache allocations (128k–2M raw history).
   - **Speculative Draft/Verify (`gamma >= 0.65` target):** a tiny draft model (living in CPU cache or spare VRAM) proposes `k` tokens; the main model verifies them in one parallel pass, multiplying tokens/sec per full weight read.
   - **Heterogeneous WFQ scheduling:** keep GPU and CPU workers saturated proportionally to measured throughput without starvation.

---

## 2. Prior-Work Synthesis (Reuse, Do Not Rediscover)

### From `sourcelang` (Helios `v4.14.1` — read-only reference)
| Component | Path | Status & Reuse Strategy |
| :--- | :--- | :--- |
| Zero-copy read-only mmap | `runtime/helios-rt/src/mmap.rs` | Reuse design (`open_ro`, `read_bytes`, `O_NOFOLLOW`). |
| SafeTensors + `fp16` parser | `runtime/helios-rt/src/safetensors.rs` | Reuse `parse_file` / `half_to_f64` design for baseline loading. |
| Real Vulkan backend (`dlopen`) | `runtime/helios-rt/src/gpu_vulkan.rs` | Reuse `dlopen` Vulkan loader, persistent device pool, and multi-device pattern (verified on RTX 4060 Ti + RX 6700 XT). |
| CPU SIMD dispatch | `runtime/helios-rt/src/simd.rs` | **Gap:** currently `f64`-centric. `helios-infer` adds dedicated `Q4_K` / `Q8_0` / `f16` dot-product kernels (AVX-512 / AVX2 / NEON). |
| `nano-llm` invariants | `docs/specs/NANO_LLM_RADAR.md` | Adopt all 5 invariants: zero core bloat, zero mandatory C deps, `!net` / `O_NOFOLLOW` confinement, model-agnostic contract, and honesty on FP/quantized non-bit-exact parity. |

### From `light-reasoning` (Synap — proven on this exact workstation)
| Verified Finding | Evidence | How `helios-infer` Incorporates It |
| :--- | :--- | :--- |
| **Prefix Cache ordering** | GPU `:8081` (14B `Q4_K_M`, ~38 tok/s): hit `28.8% -> 86.4%`, TTFT `115 ms -> 49 ms`. CPU `:8082` (3B `Q8_0`, ~10 tok/s): hit `28.7% -> 86.1%`, TTFT `562 ms -> 166 ms`. | First-class immutable prefix slot in the KV arena; variable context strictly appended after the prefix boundary. |
| **Fixed working context (32k) + graph memory** | Avoids 128k–2M brute-force stuffing and quadratic TTFT (`PROJECT_CHARTER.md`). | Bounded KV-cache arena; evicted history compressed into typed relational triples + negative dead-end weights (`FAILED_DEAD_END`). |
| **Weighted Fair Queueing (`ThroughputDispatcher`)** | GPU (`38`) vs CPU slot (`10`) kept `1 GPU + 3 CPU` concurrently busy with zero starvation. | Single work queue with virtual-clock slot scheduling inside the same process (no HTTP IPC). |
| **Two-phase Sync/Async split** | Phase 1 read-only (`< 50 ms`) decoupled from Phase 2 background extraction/writes. | Dedicated read/decode hot path isolated from any graph/index updates. |

> **What Synap left unsolved:** it still relied on Python + HTTP IPC + external C++ `llama-server`. `helios-infer` eliminates that stack and brings the inference kernel itself under pure Rust/Helios + Vulkan (`dlopen`).

---

## 3. Target Hardware Baseline

From Synap's verified workstation baseline:
- **GPU:** NVIDIA RTX 4060 Ti (16 GB VRAM, PCIe 4.0 x8) — secondary verified target: AMD Radeon RX 6700 XT (via `gpu_vulkan.rs`).
- **CPU:** AMD Ryzen 9 9950X (16 Cores / 32 Threads, Zen 5, AVX-512).
- **RAM:** 128 GB DDR5-5600.
- **Storage:** PCIe 4.0 NVMe SSD.

---

## 4. Architecture

```mermaid
flowchart TB
    subgraph Caller["Host / Helios App or CLI"]
        Req["Prompt (Immutable Prefix + Variable Tail)"]
        Sched["WFQ ThroughputDispatcher (GPU + CPU Slots)"]
    end

    subgraph Engine["helios-infer (In-Process, Zero C Deps, !net)"]
        Loader["Zero-Copy Weight Loader (mmap O_NOFOLLOW)\nGGUF (Q4_K / Q8_0) + SafeTensors"]
        Tok["Minimal Tokenizer (BPE / SentencePiece)"]
        Draft["Speculative Draft Path\n(Tiny model / CPU cache)"]
        Verify["Main Forward Path\n(RMSNorm + RoPE + GQA + SwiGLU)"]
        KV["Bounded Arena KV-Cache\n[Immutable Prefix | Dynamic Tail | Scratchpad]"]
        QuantCPU["CPU Kernels (AVX-512 / AVX2 / NEON)\nQ4_K / Q8_0 / f16 dot products"]
        QuantVK["Vulkan Compute Kernels (dlopen SPIR-V)\nQ4_K / Q8_0 matvec & batched verify"]
    end

    Req --> Tok
    Tok --> Sched
    Sched --> Draft
    Draft -->|"k candidate tokens"| Verify
    Loader --> QuantCPU
    Loader --> QuantVK
    Verify --> KV
    Verify --> QuantCPU
    Verify --> QuantVK
```

### Core Data Layout Rules
1. **No `f64` in the hot path:** activations in `f32`/`f16`, weights stored and streamed directly in `Q4_K`/`Q8_0` blocks (dequantized in registers inside the dot-product kernel, never expanded into RAM).
2. **Pre-allocated KV Arena:** fixed ceiling sized at load time (default 32k tokens, optional `Q8_0` KV quantization). Zero per-token heap allocations during decode.
3. **Immutable Prefix Boundary:** prefix token hashes pinned at slot 0; requests with matching prefixes reuse KV pages directly with zero recomputation.
4. **Fail-Closed Execution:** invalid tensor shapes, truncated weight files, unsupported quant formats, or VRAM/arena exhaustion return structured `Result<T, InferError>` — never `panic`, never silent wrap.

---

## 5. Phased Implementation Plan (Vertical Slices)

Each phase must pass its exit gate before starting the next:

### Phase 0 — Baseline Benchmark Harness (First Deliverable)
- Measure the existing `light-reasoning/bin/llama-server` on the exact same model weights, prompt, and hardware:
  - Cold-start time (process launch to first ready health check).
  - Stripped binary size (`stat -c %s`) + shared library closure.
  - Peak RSS (`Max RSS` via `/usr/bin/time -v`) and VRAM usage.
  - TTFT (cold vs. cached prefix).
  - Sustained decode throughput (`tok/s`) at `batch = 1`, `ctx = 4096` and `32768`.
- Persist baseline JSON in `benches/baseline_llama_cpp.json`.

### Phase 1 — Minimal Loader + CPU Quantized Inference (`Q8_0` → `Q4_K`)
- Standalone Rust crate inside `helios-infer/` (zero C deps).
- GGUF v3 header/tensor reader over `mmap` (`O_NOFOLLOW`, read-only).
- Single target model family first: **Llama/Qwen2.5 decoder** (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`).
- AVX-512 / AVX2 `Q8_0` and `Q4_K` matvec kernels + minimal BPE tokenizer.
- Exit gate: coherent output matching `llama-server` logits/greedy tokens on a small reference model (e.g. Qwen2.5-0.5B/1.5B/3B) with measured binary size, RSS, and `tok/s`.

### Phase 2 — Arena KV-Cache + Byte-Identical Prefix Cache
- Pre-allocated arena KV-cache (optional `Q8_0` KV storage).
- Prefix hash tracking mirroring Synap's layout (`SHARED_SYSTEM_PROMPT` + variable tail).
- Exit gate: cached TTFT `>= 2x` faster than cold prefill on repeated prefix workloads.

### Phase 3 — Vulkan Compute Backend (`dlopen`, Zero C Link)
- Reuse `gpu_vulkan.rs` dynamic loading pattern.
- SPIR-V compute shaders for `Q4_K`/`Q8_0` matvec, `RMSNorm`, `RoPE`, `SwiGLU`, and fused attention.
- Optional multi-device layer split (RTX 4060 Ti + RX 6700 XT).
- Exit gate: competitive `tok/s` vs. `llama-server` on Qwen2.5-14B `Q4_K_M` while keeping stripped binary far smaller.

### Phase 4 — Speculative Draft/Verify + WFQ `ThroughputDispatcher`
- Pair small draft model (Qwen2.5-0.5B/3B) with main model (14B).
- Single batched verification forward pass per draft burst; tune draft length `k` for acceptance rate `gamma >= 0.65`.
- Add in-process WFQ dispatcher for concurrent CPU/GPU tasks.
- Exit gate: net `tok/s` gain over Phase 3 solo decode on representative reasoning prompts.

### Phase 5 (Optional Exploration) — `1.58-bit` Ternary Variant
- Evaluate ternary weights (`{-1, 0, +1}`, integer add/sub matvec without multiplications) as an alternative low-bandwidth backend for edge CPUs.

---

## 6. Benchmark Scorecard (Apples-to-Apples vs. Synap `llama-server`)

| Metric | Synap `llama-server` Reference | `helios-infer` Target |
| :--- | :--- | :--- |
| Stripped binary size | Measure in Phase 0 | `< 2–5 MB` (no C/CUDA libs) |
| Cold-start to ready | Measure in Phase 0 | `< 150 ms` (excluding OS page faults) |
| Idle RSS (no model) | Measure in Phase 0 | `< 10 MB` |
| Prefix cache hit rate | `86.4%` GPU / `86.1%` CPU | `>= 86%` |
| Steady TTFT (14B GPU, cached) | `49 ms` | `<= 49 ms` |
| Steady TTFT (3B CPU, cached) | `166 ms` | `<= 166 ms` |
| Decode rate (14B `Q4_K_M` solo) | `~38 tok/s` | Parity or better (`>= 38 tok/s`) |
| Decode rate (14B + speculative) | N/A | `>= 1.5x–2.5x` solo baseline |
| External C dependencies | C++ + vendor libs | `0` (`libc` / `dlopen` Vulkan only) |

---

## 7. Explicit Non-Goals

- Modifying or bloating `sourcelang` (`helios` compiler, `libhelios_rt.a`, or `slim_leaf`).
- Training, LoRA fine-tuning, or gradient backpropagation (the prior `helios_llm` experiment remains out of scope).
- Supporting every model architecture or weight format on day one.
- Claiming bit-identical parity between CPU and GPU quantized floating-point inference.
- Replacing frontier cloud models.
