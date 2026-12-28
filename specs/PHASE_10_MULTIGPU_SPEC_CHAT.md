# Phase 10 Spec — Speculative Chat Completions + Heterogeneous Multi-GPU (NVIDIA + AMD)

**Division:** `[CORE-RND]` (`qa-engineer` + `factory-worker` + `verifier` + `reviewer`)
**Branch:** `feat/phase10-multigpu-spec-chat`
**Worktree:** `/home/cmarin78/Documents/Projects/pi/helios-infer-phase10`
**Depends on:** Phase 9 merged (`14b2b11`, state `ae9e6b7`)

## 1. Verified Hardware on This Workstation

From `lspci` + `nvidia-smi`:
- **PCI `01:00.0`:** NVIDIA GeForce **RTX 4060 Ti** (`16 GB` VRAM)
- **PCI `0b:00.0`:** AMD **Radeon RX 6700 XT** (`Navi 22`, `12 GB` VRAM)
- Combined Vulkan-accessible VRAM: **`~28 GB`** — zero CUDA, zero ROCm, pure `dlopen("libvulkan.so.1")`.

## 2. Objective (Two Clean, Bounded Tracks)

### Track A — Speculative Decoding for `/v1/chat/completions`
Phase 9 added `Engine::generate_token_ids` for exact Qwen2.5 ChatML special tokens (`151644`/`151645`), but routed chat through solo decode only.
- Add `Engine::generate_token_ids_speculative` (reusing existing `generate_speculative` core with zero duplicated logic).
- Wire `/v1/chat/completions` (both JSON and SSE `stream: true`) to use speculative decoding when `--draft-model` is configured.
- Preserve exact greedy SHA-256 parity between solo and speculative chat responses.

### Track B — Heterogeneous Multi-GPU Vulkan (`devices` + `--gpu-device` / `--draft-gpu`)
- Add `helios-infer devices` subcommand listing every Vulkan physical device (index, name, type, vendor, total device-local heap MiB).
- Add CLI flags `--gpu-device <index|name>` and `--draft-gpu <index|name>` (default: auto / same behavior as Phase 9 when omitted; fail-closed error on invalid index or out-of-range device).
- Keep independent Vulkan contexts cleanly isolated per engine (`main` on **RTX 4060 Ti**, `draft` on **RX 6700 XT**) so there is zero VRAM contention and draft can run on AMD while main runs on NVIDIA!
- Also note/verify numerical parity across **NVIDIA main + AMD draft** (`temp=0` greedy output MUST stay **byte-identical** to single-GPU solo because the main model verifies every draft token!).

## 3. Hard Constraints

- Zero Cargo dependencies (`Cargo.toml`/`Cargo.lock` untouched); zero link-time C/CUDA/ROCm/Vulkan SDK deps (`ldd` = `libc`/`libm`/`libgcc_s` only).
- Stripped release binary `< 2 MB` (current: `1.43 MiB`).
- No `f64` in any hot path or shader.
- Fail-closed error handling on invalid device selector or missing Vulkan driver (never `panic`).
- **Never disturb existing ports `:8081`/`:8082` or ComfyUI (`pid=341837`)** — use ephemeral ports in server E2E checks.

## 4. Exit Gate

- `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `ldd`, `stat -c %s`.
- Real output of `helios-infer devices` showing **both** RTX 4060 Ti and AMD Radeon RX 6700 XT.
- **Track A E2E:** `POST /v1/chat/completions` (JSON + SSE) with `14B Q4_K_M` + `0.5B` draft confirming speculative stats (`drafted > 0`, `accepted > 0`, `gamma`), speed boost vs solo chat, and exact greedy parity.
- **Track B E2E:** `14B Q4_K_M` on **NVIDIA RTX 4060 Ti** + `0.5B` draft on **AMD Radeon RX 6700 XT** (`--gpu-device` + `--draft-gpu`) on `P1` and `P2` (64 tok, `temp=0`):
  - Report `tok/s`, `gamma`, `draft_ms`, `verify_ms`, VRAM used on **each** GPU, and compare against single-GPU (`64.59 / 67.14 tok/s`).
  - Confirm **byte-identical SHA-256 greedy parity** vs. single-GPU solo!
