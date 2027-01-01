# `hl/server.hl` — Pure Helios Resident OpenAI-Compatible Server

Standalone HTTP/1.1 server written in pure Helios on top of `std::http`
(`serve_init`, `serve_step`, `respond_async`, `respond_stream_begin`,
`respond_stream_chunk`, `respond_stream_end`, `serve_close`), `std::json`,
`std::socket`, and `std::eventloop`. It starts **one resident**
`target/hl-runner` daemon over a Unix socket, so the model is loaded once
at startup and every later request reports `load_ms: 0`. No C, Python,
Node or Rust glue is involved.

## Build

```bash
export HELIOS_GPU_BACKEND=vulkan
~/.helios/bin/helios check hl/runner.hl
~/.helios/bin/helios check hl/server.hl
~/.helios/bin/helios build hl/runner.hl -o target/hl-runner
~/.helios/bin/helios build hl/server.hl -o target/hl-server
stat -c '%n %s' target/hl-runner target/hl-server
```

Measured sizes on this tree (Phase 20):

```text
target/hl-runner 2787376 B (~2.66 MiB)
target/hl-server 972440 B (~0.93 MiB)
```

The network gate for `std::http` and `std::socket` is opened either at run
time or at build time:

```bash
# runtime authorization
export HELIOS_HTTP_ALLOW_LIVE=1

# or a sealed binary that carries the authorization itself
~/.helios/bin/helios build --allow-live-net hl/server.hl -o target/hl-server
```

The child `hl-runner` inherits `HELIOS_GPU_BACKEND`; when unset the server
passes `HELIOS_GPU_BACKEND=vulkan` to the runner invocation.

## CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Listener address. Default is loopback. Must not contain whitespace or control characters. |
| `--port` | `18090` | Listener port, fail-closed in `1..=65535`. |
| `--model` | `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` | GGUF model path passed to the runner. File must exist at startup. |
| `--runner` | `target/hl-runner` | Path to the compiled runner binary. File must exist at startup. |
| `--kv-dtype` | `f32` | KV cache dtype forwarded verbatim to the resident runner: `f32`, `f16`, `q8_0` or `q4_0`. Any other value fails closed before listening. `q8_0` is supported on `qwen2`, `llama`, `qwen35`, `gemma4` and `qwen3moe` (non-32-divisible head/kv dims fail closed in the runner). `q4_0` is accepted by the server and enforced by the runner (Phase 35A; see `hl/README.md`). |
| `--max-tokens` | `2048` | Server cap on request `max_tokens` (`1..=8192`). Requests with `max_tokens: -1` (or `n_predict: -1`, or omitted) use the cap; requests above the cap are clamped to the cap instead of returning `400`. `n_predict` is accepted as an alias when `max_tokens` is absent; when both are present `max_tokens` wins. |
| `--max-body-bytes` | `8388608` (8 MiB) | HTTP request body ceiling in bytes (`1..=33554432`, max 32 MiB). Oversized bodies return `400` JSON. |
| `--max-prompt-bytes` | `4194304` (4 MiB) | Rendered prompt ceiling in bytes (`1..=16777216`, max 16 MiB). Must be `<= --max-body-bytes`. Oversized prompts return `400` JSON. |
| `--ctx` | `8192` | Resident context capacity (`16..=524288`, max 512K). Passed to the resident runner. |
| `--device` | `0` | Vulkan device id for the main model (`>= 0`). Passed to the resident runner. |
| `--split-device` | `-1` *(off)* | Second Vulkan device id for `qwen3moe` layer split (`>= 0`, must differ from `--device`). Forwarded as `--split-device` to the resident runner. Rejected when combined with `--draft`. |
| `--split-layer` | `-1` *(runner auto)* | Number of model layers placed on `--device` (`>= 1` when provided; requires `--split-device`). Forwarded as `--split-layer` only when `>= 1`; when omitted the runner auto-balances from free VRAM. |
| `--draft` | *(off)* | Draft GGUF path for speculative decoding. When omitted, serving is non-speculative and responses are byte-identical to before. The file must exist at startup. |
| `--draft-k` | `4` | Speculative draft horizon (`1..=12`). Passed as `--draft-k` to the runner; the existing batched verify loop runs `k + 1` tokens per pass. |
| `--draft-device` | same as `--device` | Vulkan device id for the draft model (`>= 0`). A different id from `--device` enables the async dual-GPU overlap path; the same id runs single-GPU speculation. |
| `--lookup` | *(off)* | Enable prompt-lookup / n-gram speculative decoding on dense `qwen2` and `llama` targets (Qwen2.5 `0.5B`/`7B`/`14B`, Llama 3.x, Mistral llama-arch). Reuses the existing batched verify path with no draft model (`0` draft VRAM). Cannot be combined with `--draft` or `--split-device`. |
| `--lookup-k` | `6` | Maximum drafted n-gram continuation tokens per verify step (`1..=12`). Passed as `--lookup-k` to the resident runner. |
| `--lookup-n` | `3` | Maximum n-gram match length tried (`n`, then down to `2`; `2..=5`). Passed as `--lookup-n` to the resident runner. |
| `--no-prefix-cache` | *(off)* | Disable KV prefix reuse for A/B parity runs. Forwarded to the resident runner; every request then prefills from position `0` with `cached_tokens: 0`. |
| `--chat-template` | `auto` | Chat template for `/v1/chat/completions`: `auto`, `chatml`, `llama3`, `mistral` or `gemma`. `auto` inspects the model GGUF: `gemma` when the GGUF arch is `gemma4` (or the model name contains `gemma-4`/`gemma4`), `llama3` when arch is `llama` and the vocab contains `<\|start_header_id\|>`/`<\|eot_id\|>` (or the model name contains `llama-3`/`llama3`), `mistral` when arch is `llama` and the name contains `mistral`/`devstral`/`mixtral` (or the vocab contains `[INST]`), otherwise `chatml`. When it resolves to `gemma`, `<end_of_turn>` is also appended as a stop on `/v1/completions` and `/completion`. |

Unknown flags, missing values, a missing model/runner/draft file, an
invalid port, an invalid `--ctx`, `--kv-dtype`, `--device`, `--draft-k`,
`--draft-device`, `--lookup-k`, `--lookup-n`, `--max-body-bytes` or
`--max-prompt-bytes` exit non-zero before the listener opens. Both byte
ceilings are strictly fail-closed: negative values, values above their
hard ceilings (`33554432` body / `16777216` prompt), and
`--max-prompt-bytes > --max-body-bytes` are rejected at startup. Split
flags fail closed before listening: `--split-device`
must be `>= 0` and differ from `--device`; `--split-layer` must be `>= 1`
and requires `--split-device`; `--split-device` combined with `--draft` or
`--lookup` is rejected because the current runner does not support
`qwen3moe` split with speculation. `--lookup` combined with `--draft` is
rejected explicitly. If the resident runner cannot load the model, the
server exits before listening and prints the runner error tail.

## Supported architectures and chat templates

The resident runner supports `qwen2` (Qwen2.5 dense), `qwen3moe` (dual-GPU MoE
split), `qwen35` (DeltaNet + full attention hybrid), `gemma4` (SWA/MoE) and
`llama` (dense GQA + SwiGLU, Meta Llama 3.1/3.2/3.3, Mistral 7B/CodeLlama and
llama-arch Mistral Nemo/Small/Devstral conversions, with `f32`/`f16`/`q8_0`/`q4_0` KV,
`--lookup`, tied-embedding output fallback, `q_dim != n_embd` split-QKV path,
and both GPT-2 `llama-bpe`/`tekken` and SentencePiece tokenizers). Mistral
Nemo/Small/Devstral use the `gpt2`/`tekken` pre-type through the generic GPT-2
BPE path (sample-prompt parity verified; dedicated Tekken pre-tokenizer is not
implemented). Unsupported architectures (`mistral3`, `phi3`, `deepseek2`,
`gemma3`, etc.) and unsupported `llama` metadata (partial RoPE,
`rope.scaling.type` other than `none`/`linear`/`llama3`, head dims other than
`64`/`128`) fail closed with explicit errors.

`--chat-template` formats `/v1/chat/completions` messages:

- `llama3`: `<|begin_of_text|><|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>` per message followed by `<|start_header_id|>assistant<|end_header_id|>\n\n`.
- `mistral`: `[INST] {content} [/INST]` per user turn with the system message folded into the first user turn (`system\n\nuser`), assistant turns as ` {content}</s>`; the runner emits the SentencePiece `<s>` BOS from `add_bos_token`.
- `gemma`: `<start_of_turn>user\n{content}<end_of_turn>\n` per user turn with system messages (and tool instructions) folded into the first user turn (`system\n\nuser`), assistant turns as `<start_of_turn>model\n{content}<end_of_turn>\n`, followed by `<start_of_turn>model\n`. The server implicitly appends `<end_of_turn>` to the stop list for `gemma` on `/v1/chat/completions` and `/v1/completions`, so the turn marker is stripped cleanly in both streaming and non-streaming responses; model EOS is already a silent runner stop. Note: the gemma-4 GGUF native chat format uses `<|turn>` / `<turn|>` (and a `<|channel>thought\n<channel|>` prefill) instead of `<start_of_turn>` / `<end_of_turn>`, so the runner tokenizes this template's text literally; see the Phase 32 live note above and `hl/README.md` Phase 32.
- `chatml`: existing Qwen `<|im_start|>role\ncontent<|im_end|>\n` + assistant prefill, byte-identical for Qwen models.
- `auto` (default): selects `gemma` for `gemma4` arch or `gemma-4`/`gemma4` model names, `llama3` for Llama-3 vocabs/names, `mistral` for Mistral/Devstral/Mixtral names or `[INST]` vocabs, else `chatml`.

Llama 3.2 1B Instruct Q4_K_M (auto template, f16 KV):

```bash
L=/home/cmarin78/Documents/Projects/pi/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$L" \
  --runner target/hl-runner \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 8192 \
  --chat-template auto
```

The server prints the resolved template at startup
(`hl-server chat-template: llama3`), and `POST /v1/chat/completions` supports
both `stream: false` and `stream: true`.

Gemma 4 chat template (`gemma-4-12b-it-Q4_K_M`, single GPU):

```bash
G12=/home/cmarin78/Documents/Projects/pi/models/gemma-4-12b-it-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$G12" \
  --runner target/hl-runner \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 8192 \
  --chat-template auto   # resolves to gemma; --chat-template gemma forces it
```

Gemma 4 26B-A4B MoE (`--device 0 --split-device 1`; the runner auto-splits
MoE `gemma4` across devices, while dense `gemma4` fails closed on
`--split-device`):

```bash
G26=/home/cmarin78/Documents/Projects/pi/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$G26" \
  --runner target/hl-runner \
  --device 0 \
  --split-device 1 \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 8192 \
  --chat-template gemma
```

**Live-verified (Phase 32, `hl/runner.hl` gemma4 tokenizer + resident
`--serve-unix`).** `GET /stats` reports `chat_template: "gemma"`,
`resident: true`, `kv_dtype: "f16"`, `ctx: 8192`; streaming responses use
real `Transfer-Encoding: chunked` (`text/event-stream; charset=utf-8`),
every response is valid UTF-8 with zero mojibake, and every request ends
with `finish_reason: "stop"` (EOS `106` `<turn|>` or `<eos>` `1`):

| Model | Request | `prompt_tokens` | `completion_tokens` | `prefill_ms` (`tok/s`) | `decode_ms` (`tok/s`) | stream TTFT / total | Output |
|---|---|---:|---:|---:|---:|---:|---|
| `gemma-4-12b-it-Q4_K_M` (GPU 0) | non-stream Spanish | `41` | `11` | `501.474` (`81.76`) | `329.527` (`33.38`) | — | `<\|channel>thought\n<channel\|>La capital de España es Madrid.` |
| `gemma-4-12b-it-Q4_K_M` | non-stream English | `39` | `11` | `255.184` (`152.83`) | `329.211` (`33.41`) | — | `<\|channel>thought\n<channel\|>The capital of France is Paris.` |
| `gemma-4-12b-it-Q4_K_M` | stream Spanish | `41` | `11` | — | `33.45`¹ | `0.265 s` / `0.594 s` | same, 13 SSE chunks |
| `gemma-4-12b-it-Q4_K_M` | stream English | `39` | `11` | — | `33.46`¹ | `0.257 s` / `0.586 s` | same, 13 SSE chunks |
| `gemma-4-26B-A4B-it-UD-Q4_K_M` (`--device 0 --split-device 1`, auto split, DPM `auto`) | non-stream Spanish | `41` | `11` | `642.308` (`63.83`) | `226.523` (`48.56`) | — | `<\|channel>thought\n<channel\|>La capital de España es Madrid.` |
| `gemma-4-26B-A4B-it-UD-Q4_K_M` | non-stream English | `39` | `11` | `312.643` (`124.74`) | `221.744` (`49.61`) | — | `<\|channel>thought\n<channel\|>The capital of France is Paris.` |
| `gemma-4-26B-A4B-it-UD-Q4_K_M` | stream Spanish | `41` | `11` | — | `49.48`¹ | `0.349 s` / `0.571 s` | same, 13 SSE chunks |
| `gemma-4-26B-A4B-it-UD-Q4_K_M` | stream English | `39` | `11` | — | `48.2`¹ | `0.308 s` / `0.536 s` | same, 13 SSE chunks |

¹ client-side `completion_tokens / (total − TTFT)`, including stream queueing.
First-request `load_ms` `11.473` (12B) / `53.996` (26B-A4B); later requests
`load_ms: 0`. Accent + emoji streaming verified clean:
`Mañana el pingüino viajará a España con todo su corazón 🚀` (20 tok) and
`¡Hola! ¿Cómo estás? 🎉 ñ á é í ó ú ü` (19 tok), both `stop` and valid UTF-8.

> **Chat-template note (gemma4):** the `gemma` template above keeps the
> Gemma-2/3 delimiters (`<start_of_turn>` / `<end_of_turn>`), but the
> gemma-4 GGUF has no such tokens; its native template uses
> `<|turn>role\n…<turn|>` plus a `<|channel>thought\n<channel|>` prefill.
> The runner tokenizes the server text literally (exact parity with
> `llama-tokenize b12284`), so live responses include the model-emitted
> `<|channel>thought\n<channel|>` prefix. With the native gemma4 prompt via
> `--prompt-text`
> (`<|turn>user\n¿Cuál es la capital de España? Responde en una sola frase.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`)
> the same 12B model answers cleanly: `La capital de España es Madrid.`
> (`28` prompt → `7` generated tokens, `33.57 tok/s`, `stop`). A
> `hl/server.hl` gemma4 template follow-up should switch the `gemma`
> template delimiters.

## Run

```bash
export HELIOS_HTTP_ALLOW_LIVE=1   # omit if built with --allow-live-net
export HELIOS_GPU_BACKEND=vulkan

M=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$M" \
  --runner target/hl-runner \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 8192
```

### Long-context prompt/body ceilings (Synap, 256k–500k tokens)

The default ceilings (`8 MiB` body / `4 MiB` prompt) already admit long
Synap prompts; raise them explicitly when sending multi-hundred-thousand
token payloads (for example a ~500k-token UTF-8 prompt is roughly 2–4 MiB
of prompt bytes plus JSON framing). The resident KV context is validated
fail-closed in `--ctx` (`16..=524288`, max 512K), matching the Phase 33A
runner-verified `262144`/`393216`/`500000` contexts (`hl/README.md`).
Choose `--ctx` for the model/KV budget you can afford and allow prefill
time accordingly:

```bash
# Long-context Synap-compatible launch (32 MiB body / 16 MiB prompt)
./target/hl-server \
  --host 127.0.0.1 \
  --port 8081 \
  --model "$M" \
  --runner target/hl-runner \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 16384 \
  --max-body-bytes 33554432 \
  --max-prompt-bytes 16777216

# 256K context, Synap-ready (Qwen3.5-9B, q4_0 KV, single GPU)
Q35=/home/cmarin78/Documents/Projects/pi/models/Qwen3.5-9B-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 8081 \
  --model "$Q35" \
  --runner target/hl-runner \
  --kv-dtype q4_0 \
  --max-tokens 1024 \
  --ctx 262144 \
  --max-body-bytes 33554432 \
  --max-prompt-bytes 16777216

# 500K context, Synap-ready (Qwen3.5-9B, q4_0 KV, single GPU)
./target/hl-server \
  --host 127.0.0.1 \
  --port 8081 \
  --model "$Q35" \
  --runner target/hl-runner \
  --kv-dtype q4_0 \
  --max-tokens 1024 \
  --ctx 500000 \
  --max-body-bytes 33554432 \
  --max-prompt-bytes 16777216
```

The defaults (`8388608` / `4194304`) are used when the flags are omitted.
Both values are validated fail-closed before the listener opens and are
reported verbatim by `GET /stats` (`max_body_bytes`,
`max_prompt_bytes`). Existing <= 64 KiB prompts behave identically; the
old `1 MiB` / `65536` byte hard rejections are removed.

Speculative decoding (dual-GPU: `7B` on device 0, `0.5B` draft on
device 1, `k = 6`):

```bash
D=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$M" \
  --runner target/hl-runner \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 8192 \
  --device 0 \
  --draft "$D" \
  --draft-k 6 \
  --draft-device 1
```

Single-GPU speculation uses `--draft-device 0` (same as `--device`).
When `--draft` is omitted, speculative flags are ignored and the response
shape/timings are unchanged.

Prompt-lookup / n-gram speculative decoding (`Qwen2.5-14B` single GPU,
`0` draft model VRAM, `--lookup-k 6`):

```bash
M14=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$M14" \
  --runner target/hl-runner \
  --kv-dtype f16 \
  --max-tokens 1024 \
  --ctx 8192 \
  --device 0 \
  --lookup \
  --lookup-k 6 \
  --lookup-n 3
```

`--lookup` is `qwen2`-only (`qwen35`, `gemma4` and `qwen3moe` fail closed in
the runner). When no trailing n-gram matches, the runner falls back to the
normal single-token decode path; when one matches, it runs the existing
batched verify path on `[last_token, draft_0 .. draft_{d-1}]` and accepts
the longest greedy-matching prefix plus one bonus/correction token, so
greedy output is byte-identical to solo decode.

Dual-GPU layer split for `qwen3moe` models (`Qwen3-30B-A3B`, `--device 0`
+ `--split-device 1`, `kv-dtype f16`, `ctx 8192`):

```bash
Q30=/home/cmarin78/Documents/Projects/pi/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf

./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model "$Q30" \
  --runner target/hl-runner \
  --device 0 \
  --split-device 1 \
  --kv-dtype f16 \
  --ctx 8192
```

`--split-layer` is optional here: without it the runner auto-balances the
layer split from free VRAM (62.5% of layers on `--device`, rest plus the
output head on `--split-device`). Pass an explicit `--split-layer 30` (or
any value in `1..n_layer-1`) when tuning the split by hand. The server
prints both `split-device` and `split-layer` at startup and exposes them
in `GET /stats`.

Open the built-in chat UI at **<http://127.0.0.1:18090/>**.

At startup the server spawns one resident runner on
`/tmp/hl-runner-<server-pid>.sock` (stdout/stderr under
`/tmp/hl-runner-<server-pid>.log` and `.err`). `SIGINT` and `SIGTERM`
stop the server loop, close the listener, terminate the resident runner,
and remove the socket/log files.

## Endpoints

| Method | Path | Success |
|---|---|---|
| `GET` | `/` (and `/index.html`) | `200 text/html` — single-file dark chat UI, zero external CDN |
| `GET` | `/health` | `200 {"status":"ok","engine":"helios-infernus","resident":true,"model":"..."}` |
| `GET` | `/stats` | `200` structured server stats: `model`, `device`, `split_device`, `split_layer`, `kv_dtype`, `ctx`, `max_tokens_cap`, `max_body_bytes`, `max_prompt_bytes`, `draft_active`, `draft_k`, `draft_device`, `lookup_active`, `lookup_k`, `lookup_n`, `chat_template` |
| `GET` | `/props` | `200` llama-server probe: `model_alias` (GGUF basename), `model_path`, `default_generation_settings` (`n_ctx`, `n_predict`), `total_slots: 1`, `engine: "helios-infernus"` |
| `GET` | `/slots` | `200` single-slot array: `[{"id":0,"is_processing":false,"n_ctx":<ctx>,"state":"idle"}]` |
| `GET` | `/metrics` | `200 text/plain; version=0.0.4` Prometheus counters: `llamacpp:prompt_tokens_total`, `llamacpp:prompt_tokens_cached_total`, `llamacpp:tokens_predicted_total`, `llamacpp:requests_total` |
| `GET` | `/v1/models` | `200` OpenAI `list` envelope with one model (GGUF basename) |
| `POST` | `/v1/chat/completions` | `200` OpenAI `chat.completion` (or `text/event-stream` when `stream:true`), `choices[].message.content` or `tool_calls`, `usage`, `timings` |
| `POST` | `/v1/completions` | `200` OpenAI `text_completion` envelope (`choices[].text`, `usage`, `timings`), or `text/event-stream` `text_completion` chunks when `stream:true` |
| `POST` | `/completion` | Same as `/v1/completions` (JSON or SSE) |

Probe endpoints:

- `GET /props` reports `default_generation_settings.n_predict` equal to
  `cfg.max_tokens_cap` and `n_ctx` equal to `cfg.ctx`, so Synap/llama-server
  clients can discover the cap before sending requests.
- `GET /slots` is always a one-element list (`total_slots: 1`); the server
  processes requests sequentially in `serve_step`, so slots are idle when
  polled (`is_processing: false`, `state: "idle"`).
- `GET /metrics` exposes four real running counters accumulated from
  completed generation requests (chat and completions, streaming or not):
  `prompt_tokens_total`, `prompt_tokens_cached_total` (exact KV prefix
  tokens reused, summed from each runner response's `cached_tokens`),
  `tokens_predicted_total`, and `requests_total`. Failed or rejected
  requests (`400`/`404`/`500`) do not increment them.
  `Content-Type` is `text/plain; version=0.0.4`.

Every error is a controlled JSON response; the server loop stays alive:

| Condition | Status |
|---|---|
| Invalid JSON, missing fields, bad types, bad `max_tokens`/`n_predict` (`0`, `< -1`, non-integer), bad `temperature`/`enable_thinking`, invalid `stop` (non-string scalar such as number/bool/object, non-string array entry, >16 entries, >128 bytes per string; >14 user stops with the `gemma` template), oversized body/prompt, too many messages, `tools` not an array | `400` JSON error |
| `prompt + max_tokens` exceeds resident context | `400` JSON error (`context_exceeded`) |
| Malformed `<tool_call>` body/schema when `tools` was provided | `502` JSON error (`tool_call_error`, fail-closed) |
| Unknown method/path | `404` JSON error |
| Runner failure (runner died, read timeout, invalid response) | `500` JSON error (`engine_error`) |

### Request handling

- Body limit: `--max-body-bytes` (default `8388608` bytes = 8 MiB;
  configurable up to `33554432` bytes = 32 MiB). Oversized bodies are
  answered with `400` JSON and the server stays healthy.
- Prompt limit: `--max-prompt-bytes` (default `4194304` bytes = 4 MiB;
  configurable up to `16777216` bytes = 16 MiB, enough for 500k+ tokens
  of UTF-8 text); at most `256` chat messages. Oversized prompts are
  answered with `400` JSON (`invalid_request_error` / code `invalid_request`).
- `GET /stats` exposes the active `max_body_bytes` and `max_prompt_bytes`
  alongside all existing fields.
- Chat `messages`: array of `{ "role": ..., "content": ... }`.
  `content` may be a string or an array of text parts
  (`[{"type":"text","text":"..."}]`). Messages are rendered with the
  resolved chat template (`chatml` by default; `llama3`, `mistral` or
  `gemma` when selected/auto-detected).
- `enable_thinking`: optional boolean (default `true`); also accepted as
  `chat_template_kwargs.enable_thinking` (top-level wins when both are
  present). When `false`, the server appends the exact Qwen3.5
  non-thinking assistant prefill (`<think>\n\n</think>\n\n`) immediately
  after `<|im_start|>assistant\n`. `hl/runner.hl` registers `<think>` and
  `</think>` as atomic special tokens so they encode to their GGUF IDs
  (`248068`/`248069` on `Qwen3.5-9B`), producing zero `<think>` output
  directly from the answer. Invalid non-boolean values return `400`.
- Completions `prompt`: string or an array whose first element is the
  prompt string.
- `max_tokens`: accepts `-1` (meaning the server cap, same as omitted),
  an integer in `1..=<cap>`, or any integer `> <cap>` (clamped to the
  server cap). `0`, `< -1` (e.g. `-2`), and non-integers (e.g. `1.5`)
  return `400`. The server cap defaults to `2048` and `--max-tokens`
  accepts `1..=8192`. Note: the clamped `max_tokens` still has to fit
  the resident context (`prompt_tokens + max_tokens + 8 <= ctx`), so run
  with `--ctx 16384` (or larger) if you want a full `max_tokens: 8192`
  generation to return `200` under `--max-tokens 8192`.
- `n_predict` (llama-server alias): accepted when `max_tokens` is absent,
  with the exact same rules (`-1` → server cap, integers above the cap
  clamp, `0`/`< -1`/non-integer/non-number → `400`). When both keys are
  present, `max_tokens` wins.
- `temperature`: number in `0..=2`; validated and accepted. The current
  runner is deterministic greedy decoding, so temperature does not
  change sampling.
- `stream`: supported on `/v1/chat/completions` and `/v1/completions`
  (and `/completion`). `stream:false` (or omitted) returns one JSON
  response; `stream:true` returns `text/event-stream`.
- `stop`: string or array of strings (up to 16 entries, at most 128 bytes
  each). Forwarded to the resident runner over the Unix socket in the
  request line, so the decode loops (`qwen2`/`llama`, `qwen3moe`,
  `qwen35`, `gemma4`, speculative) stop the instant any stop string
  appears in the accumulated text — the remaining `max_tokens` are never
  generated. The response then reports `finish_reason: "stop"`,
  `completion_tokens` equals the tokens actually generated up to and
  including the stop match, and the stop string itself is trimmed from
  `choices[].text` / `message.content` (streaming keeps the suffix-hold
  so no stop byte ever leaks into a chunk; the SSE stream ends with the
  final `finish_reason: "stop"` chunk and `data: [DONE]`). Omitted/empty
  `stop` (`[]`, `null`, `""`) keeps the legacy decode path byte-identical.
  Invalid values fail closed on both layers: a non-string scalar (number,
  bool, object), a non-string array entry, more than 16 entries or a
  string over 128 bytes → `400`; the runner's own socket rejects the same
  shapes (its array scanner tolerates JSON whitespace). Type detection is
  JSON-aware, so scalar strings are forwarded verbatim (no trimming:
  `"\n"`, `" END "`, `"null"`, `"["`, `"{abc}"` all keep their exact
  bytes) and scalar vs array forms of the same stop behave identically;
  JSON `stop: null` and `stop: ""` mean no stops. Array elements are
  decoded from the canonical array text, so a stray top-level `"stop.0"`
  key cannot shadow them. With the resolved `gemma` template, `<turn|>`
  and `<end_of_turn>` are reserved first in the forwarded list (2 of the
  16 slots), so at most 14 user stops are accepted there and both turn
  markers are always present.
- `cache_prompt`, `grammar`, `response_format`, `tools` (on completions)
  are accepted cleanly and ignored; prefix caching is always active for
  the resident `qwen2`/`qwen3moe` loops (disable it for A/B runs with
  `--no-prefix-cache`) and GBNF grammar constraints are not enforced.
  `tools` on chat completions is implemented (see `tool_calls` below).
- `model` in requests is accepted but not used to switch models; the
  model is fixed at startup by `--model`.

### Streaming SSE (`stream: true`)

The server now streams with real HTTP/1.1 chunked transfer: the response
is opened with `std::http::respond_stream_begin`, every token line from
the resident runner is flushed immediately with
`std::http::respond_stream_chunk`, and the final `0\r\n\r\n` is written
with `std::http::respond_stream_end`. Response headers:

```text
Transfer-Encoding: chunked
Connection: close
Content-Type: text/event-stream; charset=utf-8
Cache-Control: no-cache
X-Accel-Buffering: no
```

No explicit `Content-Length` or `Transfer-Encoding` header is passed to the
stream API (it rejects both). `hl/runner.hl` emits each `{"event":"token"}`
line over the Unix socket during decode, so the HTTP client sees the first
chunk immediately after prefill (chat also receives the initial role chunk
as soon as the stream opens).

`POST /v1/chat/completions` frames are OpenAI `chat.completion.chunk`:

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"content":"Paris"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":13,"completion_tokens":1,"total_tokens":14},"timings":{"load_ms":0,"prefill_ms":10.8,"prefill_tok_per_s":1200.8,"decode_ms":2.8,"tok_per_s":355.9}}

data: [DONE]

```

`POST /v1/completions` (and `/completion`) with `stream:true` emits
OpenAI `text_completion` chunks with `choices[0].text` — the shape Synap's
`LlamaServerTransport.stream()` parses — followed by a final chunk with
`finish_reason`, `usage`, and `timings`, then `data: [DONE]`:

```text
data: {"id":"cmpl-...","object":"text_completion","created":...,"model":"...","choices":[{"text":" Paris","index":0,"logprobs":null,"finish_reason":null}]}

data: {"id":"cmpl-...","object":"text_completion","created":...,"model":"...","choices":[{"text":".","index":0,"logprobs":null,"finish_reason":null}]}

data: {"id":"cmpl-...","object":"text_completion","created":...,"model":"...","choices":[{"text":"","index":0,"logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":24,"total_tokens":29},"timings":{"load_ms":0,"prefill_ms":104.6,"prefill_tok_per_s":47.8,"decode_ms":478.3,"tok_per_s":50.2}}

data: [DONE]

```

The final chunk carries `usage` and `timings` so clients (including the
built-in UI) can show `TTFT` (`timings.prefill_ms`), `tok/s`
(`timings.tok_per_s`) and `tokens` (`usage.completion_tokens`). When
speculative decoding is active the `timings` object also carries
`spec_gamma` (draft acceptance ratio) in both the non-streaming response
and the SSE final chunk; the UI shows it as a `γ <val>` pill. With
`--lookup` the `timings` object additionally carries `lookup_k`,
`lookup_n`, `lookup_hits`, `lookup_drafted` and `lookup_accepted`
alongside `spec_gamma` (`accepted / drafted`).

### Speculative serving (`--draft`)

The server passes `--device`, `--draft`, `--draft-k` and `--draft-device`
straight to the resident `hl-runner --serve-unix` child, reusing the same
batched speculative loop as the CLI (verify batch `k + 1`, greedy
acceptance, draft catch-up, and async dual-GPU overlap when
`--draft-device != --device`):

- `load_ms: 0` on the 2nd and later requests — model and draft stay resident.
- KV and draft state are rewritten causally from position 0 on every
  request (prefill overwrites the prompt span; stale KV beyond the
  current position is never read), so consecutive requests are
  deterministic and greedy-byte-identical to the CLI runner.
- Non-speculative responses (without `--draft` or `--lookup`) have no
  `spec_gamma` key and are byte-identical to the previous server.

### Prompt-lookup serving (`--lookup`)

The server forwards `--lookup`, `--lookup-k` and `--lookup-n` to the
resident runner. The runner keeps the full prompt+generated token history
in host memory and searches backwards up to `8192` tokens for the trailing
n-gram (`n`, then `n-1` down to `2`) before each verify step; matched
continuations become drafts for the existing batched verify path and miss
steps use normal single-token decode. Greedy IDs are byte-identical to
solo decode; `lookup_hits`, `lookup_drafted`, `lookup_accepted` and
`spec_gamma` are reported in runner logs, the `done` event, and the
`timings` object of both `/v1/chat/completions` and `/v1/completions`.
`GET /stats` reports `lookup_active`, `lookup_k` and `lookup_n`.

### Dual-GPU MoE split (`--split-device`)

For `qwen3moe` models the server forwards `--split-device` (and an
explicit `--split-layer` when `>= 1`) to the resident
`hl-runner --serve-unix` child. The runner loads the layer prefix on
`--device` and the tail layers plus output head on `--split-device`,
keeping each shard resident across requests (`load_ms: 0` on the 2nd and
later requests):

| Mode | Request | `tok/s` | `load_ms` | Output |
|---|---|---:|---:|---|
| `Qwen3-30B-A3B` split (`--device 0 --split-device 1`, `kv f16`, `ctx 8192`) | Req 1 Spanish chat (`58` tok) | `56.13` | `28.7` (first) | coherent Spanish answer |
| `Qwen3-30B-A3B` split (same resident runner) | Req 2 (`7` tok) | `54.91` | `0` | `The capital of France is Paris.` |

The runner rejects split flags for non-`qwen3moe` models and rejects
`--draft` with split; the server mirrors the incompatible-flag checks
before opening the listener. `GET /stats` reports `split_device` and
`split_layer` (both `-1` when unused) alongside the existing health
fields, without changing `/health`.

Measured on this host (`Qwen2.5-7B-Instruct-Q4_K_M` + `0.5B` draft,
`kv-dtype f16`, `ctx 8192`, greedy):

| Mode | Request | `tok/s` | `load_ms` | `spec_gamma` | Output |
|---|---|---:|---:|---:|---|
| Dual-GPU (`--device 0 --draft-device 1`, `k=6`) | P2 chat (`64` tok) | `134.9` | `7.6` | `0.68` | coherent Rust `fn fibonacci` |
| Dual-GPU (`k=6`) | P1 chat (`7` tok) | `85.3` | `0` | `0.50` | `The capital of France is Paris.` |
| Dual-GPU (`k=6`) | Spanish chat (`9` tok) | `139.2` | `0` | `0.75` | `La capital de Francia es París.` (clean UTF-8) |
| Single-GPU (`--device 0 --draft-device 0`, `k=6`) | P2 completion (`64` tok) | `122.5`–`129.3` | `7.5` / `0` | `0.72` | coherent Rust `fn fibonacci` |
| Non-speculative (`7B` only) | P2 completion (`64` tok) | `57.1` | `6.6` | — | byte-identical to speculative P2 |
| Non-speculative (`7B` only) | `tool_calls` (`get_weather`, Madrid) | `56.1` | `0` | — | `finish_reason: tool_calls`, `{"city":"Madrid"}` |

> **Historical note (pre-Phase 22):** before
> `std::http::respond_stream_{begin,chunk,end}` existed, `respond_async`
> buffered the whole event-stream body, so wire TTFT equalled wall time.
> Phase 22 replaces that path with true chunked flushing; see the
> Phase 22 Antes vs Después table below.

### Speed analysis: RTX 4060 Ti memory bandwidth

The RTX 4060 Ti has `288 GB/s` theoretical memory bandwidth. Solo greedy
decode on Q4_K_M weights is already close to its memory-bandwidth roof:

| Model (`Q4_K_M`) | Weights | Measured solo | Bandwidth roof | % of roof |
|---|---:|---:|---:|---:|
| `Qwen2.5-7B-Instruct` | `4.4 GB` | `57 tok/s` | `65.5 tok/s` | `87%` |
| `Qwen3.5-9B` | `5.3 GB` | `45.4–48.8 tok/s` | `54.3 tok/s` | `84–90%` |

Dual-GPU speculative decoding (`--device 0 --draft-device 1 --draft-k 6`,
`Qwen2.5-7B` + `0.5B` draft) reaches **`154.5 tok/s`** on the same prompt
(`TTFT 628 ms`, `γ 0.734`, `668 tok`), above the single-card roof because
the draft model runs on the second GPU while the target verifies a
`k + 1` batch.

Two main remaining speed levers:

1. **Skip `<think>` (`Fast` toggle).** Reasoning models such as
   `Qwen3`/`Qwen3.5` can spend roughly `1.5–2×` of total generated tokens
   inside `<think>...</think>`. `Qwen3.5-9B`'s GGUF ignores `/no_think`
   appended to the user message; the `Fast (no think)` toggle now sends
   `"enable_thinking": false`, which prefills the empty think block with the
   real `<think>`/`</think>` special tokens (measured `855 → 73` tokens
   and `18.93 s → 1.65 s` on P1).
2. **True incremental SSE flush.** `std::http::respond_stream` in the
   Helios standard library will let the server flush tokens as the runner
   emits them, dropping perceived TTFT on long responses from
   full-generation wait to `< 1 s`.

### Phase 19 — Antes vs Después (measured)

#### Track A — `enable_thinking: false` real assistant prefill

`Qwen3.5-9B` on the RTX 4060 Ti, live `hl-server`, `kv f16`, `ctx 8192`,
greedy, P1 `"The capital of France is"`, `max_tokens 1024`:

| Mode | `finish_reason` | tokens | wall | `tok/s` | `prefill_ms` | `<think>` in output | Starts |
|---|---|---:|---:|---:|---:|---|---|
| `enable_thinking: true` (default) | `stop` | `855` | `18.93 s` | `46.73` | `473.2` | yes | `<think>\nThinking Process:…` |
| `enable_thinking: false` | `stop` | `73` | `1.65 s` | `47.69` | `72.7` | **no** | `The capital of France is **Paris**.\n\nLocated…` |
| `chat_template_kwargs.enable_thinking: false` | `stop` | `73` | `1.64 s` | `47.99` | `72.8` | **no** | same as above |

Token count `855 → 73` (**`−91.5%`**), wall `18.93 s → 1.65 s` (**`11.5×`**).
On the Spanish solar-system HTML prompt (`max_tokens 1024`,
`enable_thinking: false`) the response starts directly with the answer
(prose then an ` ```html ` block, no `<think>`/`</think>` preamble),
with zero `<think>` or `</think>` tokens; invalid types return `400`
(`enable_thinking must be a boolean`,
`chat_template_kwargs.enable_thinking must be a boolean`).

#### Track B — Single-GPU `Qwen3.5-9B` `tok/s` (`Q5_K` matvec)

Profiled first with temporary no-op shader stubs (reverted after measurement),
`P1` 64 tok, `kv f16`, `ctx 8192` (`decode_ms` / 64-tok total):

| Component | `decode_ms` | Per-token cost | Share of decode |
|---|---:|---:|---:|
| Baseline forward (original shaders) | `1348–1357` | `21.1 ms/tok` | `100%` |
| Stub `q5_k_matvec` | `1120.2` | `−3.56 ms/tok` | `~17%` |
| Stub `deltanet_step` MODE=1 | `1313.0` | `−0.63 ms/tok` | `~3%` |
| Stub `deltanet_step` MODE=0 | `1363.8` | `≈ 0` (noise) | `~0%` |

Kept change: `shaders/q5_k_matvec.{comp,spv}` now processes **4 consecutive
blocks per warp** through 16-byte aligned `uvec4` loads (`4 x 176 B = 704 B =
22` full 32-byte sectors, zero wasted sectors), decodes 16 low + 16 high
nibbles per lane with explicit 4-way unrolling, and keeps the same 4-rows
per workgroup / two-warps-per-row shared-tree reduction. `deltanet_step`
experiments (merged q/k tree, 4-way loop unroll, 256-thread two-half
variant) measured `≤ +0.3%` (or broke greedy parity) and were reverted; all
`shaders/deltanet_step.*` bytes are unchanged.

Runner CLI (`hl-runner`, `P1`/`P2` built-in + `--prompt-text` solar, 64 tok,
greedy, exact `generated_ids` parity):

| Prompt / harness | Antes `tok/s` | Después `tok/s` | Δ | Greedy parity |
|---|---:|---:|---:|---|
| `P1`, 64 tok | `47.45` (`47.48 / 47.41 / 47.47`) | `48.79` (`48.81 / 48.80 / 48.75 / 48.80`) | **`+2.82%`** | exact 64 IDs |
| `P2`, 64 tok | `47.44` | `48.62` (`48.77 / 48.48`) | **`+2.49%`** | exact 64 IDs |
| `SOLAR` prompt-text, 64 tok | `47.40` (`47.41 / 47.39`) | `48.72` (`48.72 / 48.73`) | **`+2.78%`** | exact 64 IDs |
| Live `hl-server` `SOLAR` ES, 1024 tok | `45.40 / 45.39` (`23.11 / 22.82 s`) | `46.64 / 46.63` (`22.62 / 22.23 s`) | **`+2.73%`** | byte-identical `sha256` `1c4d4e71f2aeed70` |

#### Track C — Dual-GPU `Qwen3-30B-A3B` split (`--split-layer` sweep)

`hl-runner`, `--device 0 --split-device 1`, `P1` 64 tok, `kv f16`, `ctx 8192`.
Exact `card1` (RX 6700 XT) `power_dpm_force_performance_level` = **`auto`**
(not writable without `sudo`; `pp_dpm_sclk` idles at `500 MHz`, governing
up to `2725 MHz`, so `dev1` timings oscillate between runs):

| `--split-layer` | dev0 / dev1 layers | `dev0_ms/tok` | `dev1_ms/tok` | `xfer_ms/tok` | `decode_ms` | `tok/s` | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `28` | `28 / 20` | `5.905` | `12.335` | `0.193` | `1185.701` | `53.98` | exact IDs |
| `29` (run 1) | `29 / 19` | `6.183` | `9.594` | `0.200` | `1018.279` | `62.85` | exact IDs |
| `29` (run 2) | `29 / 19` | `6.078` | `11.290` | `0.112` | `1120.989` | `57.09` | exact IDs |
| `30` (run 1, auto) | `30 / 18` | `6.553` | `12.144` | `0.186` | `1206.583` | `53.04` | exact IDs |
| `30` (run 2, auto) | `30 / 18` | `6.633` | `12.370` | `0.187` | `1221.416` | `52.40` | exact IDs |
| `31` | `31 / 17` | `6.623` | `11.878` | `0.185` | `1191.828` | `53.70` | exact IDs |
| `32` | `32 / 16` | `6.972` | `14.600` | `0.190` | `1402.307` | `45.64` | exact IDs |

All seven runs produced identical `generated_ids` (`sha256` prefix
`77d240eb845ccb93`). `--split-layer 29` is the best measured point in both
runs (`57.09–62.85 tok/s`); `30` remains the auto default (`52.40–53.04`).
Live `hl-server` with `--device 0 --split-device 1` (auto split) reported
`split_device: 1`, `split_layer: -1`: ES `9` tok `55.76 tok/s` (`load_ms
32.621`), then resident P1 `7` tok `load_ms: 0` at `55.69 / 57.73 tok/s`
(`The capital of France is Paris.`).

#### Track C — `Qwen2.5-7B` + `0.5B` dual-GPU speculative `--draft-k` sweep

Live `hl-server`, `--device 0 --draft 0.5B --draft-device 1`, `kv f16`,
`ctx 8192`, greedy. `SOLAR ES` is the Spanish solar-system HTML prompt
(`664` tok); `SOLAR EN` is the English equivalent that matches the prior
`668`-token scoreboard style (`645` tok):

| `--draft-k` | P1 (`7` tok) | Spanish (`64` tok) | P2 (`64` tok) | SOLAR ES (`664` tok) | SOLAR EN (`645` tok) |
|---:|---|---|---|---|---|
| `4` | `76.44 tok/s` · `γ 0.500` | `93.30` · `γ 0.571` | `147.80` · `γ 0.787` | `125.51` · `γ 0.718` | `152.27` · `γ 0.843` |
| `6` | **`83.64`** · `γ 0.500` | `82.78` · `γ 0.417` | **`150.41`** · `γ 0.680` | `125.01` · `γ 0.644` | **`159.84`** · `γ 0.770` (probe `161.35`) |
| `8` | `66.45` · `γ 0.438` | `74.44` · `γ 0.407` | `136.52` · `γ 0.631` | `110.45` · `γ 0.575` | `150.15` · `γ 0.735` |

`k=6` is best on P2 chat (`150.41`, prior table `134.9`) and on the
645-token English solar prompt (`159.84`, above the prior `154.5`
baseline, no regression); `k=4` edges out `k=6` on the short Spanish
chat, and `k=8` regresses everywhere. P1/Spanish/P2/SOLAR ES responses are
greedy-identical across `k=4/6/8` (same content `sha256` prefixes
`a1b7eb2ee7a6` / `3d29a1e78bc0` / `e0ca4891a973` / `ebbce902327f`).

### OpenAI `tool_calls`

Send a `tools` array in `POST /v1/chat/completions`. The server prepends
a system instruction with the compact JSON tool schemas and asks the
model to answer with one `<tool_call>{"name":"...","arguments":{...}}</tool_call>`
block. On response:

- If the generated text contains `<tool_call>...</tool_call>` (or
  `<tool_call>` followed by a JSON object, with an optional missing
  closing tag accepted), the server parses the body strictly with
  `std::json` and returns:

```json
{
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "",
      "tool_calls": [{
        "id": "call_..._req-...",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\":\"Madrid\",\"unit\":\"celsius\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

- Missing closing tag is tolerated **only** when the remaining body is a
  valid JSON object with a non-empty `name` and an object-valued
  `arguments`. Invalid JSON, missing `name`, or non-object `arguments`
  returns a controlled `502` `tool_call_error` (fail-closed; the server
  stays alive).
- In `stream:true` mode a tool call is emitted as a final
  `delta.tool_calls` chunk with `finish_reason: "tool_calls"`, followed by
  `data: [DONE]`.

## Built-in Chat UI (`GET /`)

Served directly by `hl/server.hl` as one self-contained `text/html` page
with zero external CDN, zero modules and zero npm:

- ChatGPT-style layout with a **collapsible left sidebar (`260px`)** and
  a header toggle button (auto-collapsed on narrow viewports);
- **`+ New chat`** button and a persistent thread list stored in
  `localStorage` (`helios.chat.threads.v1`): threads survive browser
  reloads and server restarts, auto-title from the first user message,
  switch on click, and delete with the per-thread `✕` button;
- multi-turn conversations send the full thread as `messages` (last `60`
  turns, within the server's `256`-message cap);
- dark theme, prompt box (`Enter` sends, `Shift+Enter` newline),
  `max_tokens` input defaulting to `1024` (`1..=8192`), and dark custom
  scrollbars;
- official Helios wavy-flame gold sun SVG emblem, `fixUtf8` helper for
  legacy Latin-1 mojibake, and the runner emits proper byte-level UTF-8
  for Qwen BPE (`í`, `ñ`, `¡`, `¿`, emoji) on both `qwen2`/`qwen3moe` and
  `qwen35` paths, so Spanish output is clean end-to-end (see the
  `Qwen3.5` `í → ÃŃ` fix note below);
- streams the SSE response token-by-token into the transcript, with a
  throttled rich renderer so long answers stay responsive;
- **collapsible `<think>…</think>` accordion**: reasoning blocks render as
  a compact collapsed `<details>` (`Thought · N words`), expand/collapse on
  click, and an unclosed/truncated reasoner block is shown expanded and
  labeled `Thinking (incomplete — increase max tokens)`;
- **safe Markdown rendering**: HTML is escaped before inline formatting,
  then headings (`#`/`##`/`###`), bold (`**...**`), italic (`*...*`),
  inline code, unordered/ordered lists, blockquotes and paragraphs are
  rendered — `<script>` or raw HTML in prose never executes;
- **offline pure-JS syntax highlighting** (zero external CDN) for fenced
  ````` ```lang ````` blocks and raw `<!DOCTYPE html>…</html>` /
  `<html>…</html>` documents emitted without fences. Supported languages:
  `html`/`xml`, `css`, `js`/`ts`, `python`, `rust`, `json`, `bash`/`sh`;
  the Helios palette uses obsidian `#0b0e14`, amber keywords `#FFB703`,
  cyan tags/functions `#00F5D4`, green strings `#7ee787` and slate
  comments `#6e7b8f`. Every code block has a language header with `Copy`;
  HTML blocks also keep `Preview HTML` (sandboxed `<iframe srcdoc>`) and
  `Open tab` (blob document);
- **`Fast (no think)`** compact composer toggle (off by default): when
  enabled, the request payload carries `"enable_thinking": false` (no
  longer mutates the user message with `/no_think`), so the server
  prefills the empty `<think>` block with the real special tokens;
- **`hl-runner` tokenizer:** `<think>` and `</think>` are now atomic
  special-token candidates (present in the `Qwen3.5-9B` vocabulary as IDs
  `248068`/`248069`; silently skipped on vocabularies that lack them, e.g.
  `Qwen2.5`), needed for the assistant prefill above;
- live `TTFT`, `tok/s` and `tokens` badges from the final chunk's
  `timings`/`usage`, plus a `γ <val>` badge whenever `timings.spec_gamma`
  is present;
- message-level `Copy` and `HTML Preview`, an `Open tab` button, and a
  `Truncated` badge when `finish_reason` is `length`;
- zero external CDN, zero modules, zero npm (only the SVG XML namespace
  URL appears in the markup).

### `Qwen3.5` `í → ÃŃ` UTF-8 fix

`Qwen3.5-9B` rendered `París` as `**ParÃŃs**` while `é/á/ó/ú` were clean
because the `qwen35` serve path still used `gguf::token_text_decoded` (a
hardcoded Latin-1 replacement table) instead of the byte-level
detokenizer. In GPT-2 byte-to-unicode, byte `0xAD` (the second byte of the
UTF-8 `í` = `0xC3 0xAD`) is a missing printable byte mapped to
`U+0143` (`Ń`), so the token text is `ÃŃ` (`U+00C3` + `U+0143`). The old
table only replaced `Ã­` (`U+00C3` + `U+00AD`), which never matched, so
`ÃŃ` leaked through. `hl/runner.hl` now runs `qwen35` generation through
the same `detok_token_bytes` / `detok_accumulate` byte-level inverse
mapping (with pending multi-byte buffering and tail flush) used by
`qwen2`/`qwen3moe`. Verified on `Qwen3.5-9B` (live server,
`enable_thinking: false`): `La capital de Francia es → La capital de
Francia es **París** …`, zero `ÃŃ`; `Qwen2.5-7B` regression: clean
`París`, P2 completion `154.42 tok/s`, `spec_gamma: 0.7222` (dual-GPU
`k=6`).

## Prompt tokenization (runner CLI)

`hl/runner.hl` also works directly for scripted prompts:

```bash
M=/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf

# Arbitrary text (tokenized with the GGUF GPT-2/Qwen byte-level BPE or gemma4 SPM-style BPE)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M" \
  --prompt-text 'The capital of France is' --max-tokens 16

# From a file
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M" \
  --prompt-file /tmp/prompt.txt --max-tokens 64

# Resident Unix-socket mode used by hl-server
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M" \
  --serve-unix /tmp/hl-runner-test.sock --ctx 8192 \
  --kv-dtype f16 --max-tokens 1024

# Resident Unix-socket mode with speculative draft (dual-GPU)
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M" \
  --serve-unix /tmp/hl-runner-test.sock --ctx 8192 \
  --kv-dtype f16 --max-tokens 1024 \
  --device 0 --draft qwen2.5-0.5b-instruct-q8_0.gguf \
  --draft-k 6 --draft-device 1

# A/B parity run: disable the resident KV prefix cache
HELIOS_GPU_BACKEND=vulkan ./target/hl-runner "$M" \
  --serve-unix /tmp/hl-runner-test.sock --ctx 8192 \
  --kv-dtype f16 --max-tokens 1024 --no-prefix-cache
```

For `gpt2` vocabularies the tokenizer reads `tokenizer.ggml.merges` and the
vocabulary from the GGUF, applies the GPT-2 byte-to-unicode mapping, the
cl100k-style pretokenizer, ranked BPE merges, and atomic special tokens
(`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<tool_call>`,
`</tool_call>`, etc.). For `gemma4` vocabularies it applies the
SentencePiece-style BPE path (space → `▁`, newline-run split, ranked merges,
`<0xXX>` byte fallback, atomic `token_type` special tokens + BOS `2`); see
`hl/README.md` Phase 32. Built-in `P1`/`P2`/`NEEDLE` prompts still work.

- **Supported for arbitrary prompts / resident serve:** `qwen2`
  (`Qwen2.5-*`), `qwen3moe`, `qwen35` (`Qwen3.5-9B`) — all use
  `tokenizer.ggml.model = "gpt2"` merges — and `gemma4`
  (`tokenizer.ggml.model = "gemma4"`): SPM-style BPE (`▁` metaspace +
  `<0xXX>` byte fallback), atomic special tokens from
  `tokenizer.ggml.token_type` (`<|turn>`, `<turn|>`, `<|channel>`,
  `<channel|>`, `<|think|>`, `<tool_call|>`, …), BOS `2`, EOS `106`
  (`<turn|>`). `gemma4` `--prompt-text`, `--prompt-file` and `--serve-unix`
  are live-verified (Phase 32, see the tables above). `--lookup`, `--draft`
  and `--kv-sinks`/`--kv-window` remain fail-closed for `gemma4`;
  `--kv-dtype f16`/`q8_0` are supported (Phase 33A) and
  `q4_0` support is enforced by the runner (Phase 35A).
- **Gemma 4 template note:** `gemma4` has no `<start_of_turn>` /
  `<end_of_turn>` vocabulary tokens; its native chat format is
  `<|turn>role\n…<turn|>` with a `<|channel>thought\n<channel|>` prefill.
  The server's `gemma` template keeps the Gemma-2/3 delimiters for now, so
  the runner encodes them literally and the model emits the channel markers;
  the native prompt via `--prompt-text` produces clean output
  (`La capital de España es Madrid.`). See `hl/README.md` Phase 32.

## Examples

```bash
H=http://127.0.0.1:18090

# UI and health
curl -sS -D - "$H/" -o /tmp/ui.html | head -5
curl -sS "$H/health"

# Models
curl -sS "$H/v1/models"

# Chat completion (non-streaming)
curl -sS "$H/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "max_tokens": 16,
    "stream": false
  }'

# Chat completion (SSE)
curl -sS "$H/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "max_tokens": 16,
    "stream": true
  }'

# tool_calls
curl -sS "$H/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "What is the weather in Madrid? Use the get_weather tool."}],
    "tools": [{"type": "function", "function": {
      "name": "get_weather",
      "description": "Get the current weather for a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }}],
    "max_tokens": 160
  }'

# Text completions (both route spellings)
curl -sS "$H/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8}'

# Adversarial malformed JSON -> 400; the server remains healthy
curl -sS -w '\nHTTP_STATUS:%{http_code}\n' \
  "$H/v1/chat/completions" \
  -H 'Content-Type: application/json' -d '{bad'
curl -sS "$H/health"
```

### Phase 23 — `q8_0` KV cache + `32k`/`64k` `NEEDLE` sweep

`hl/server.hl` now accepts `--kv-dtype q8_0` and forwards it to the resident
`hl-runner`; `f32` and `f16` server behavior is unchanged. `q8_0` uses
`36 B` per 32-element block (`f16` scale + 32 `int8`), `-43.75%` KV bytes vs
`f16`; `qwen2` only (fail-closed otherwise).

| Check | Result |
|---|---|
| `Qwen2.5-7B + 0.5B` dual-GPU `k=6`, `P2` 64 tok, `f16` | `162.24 tok/s`, `gamma 0.7222`, `generated_ids` byte-identical to baseline |
| `Qwen2.5-7B + 0.5B` dual-GPU `k=6`, `P2` 64 tok, `f32` | `161.27 tok/s`, `gamma 0.7222`, `generated_ids` byte-identical to baseline |
| Live `P2` completion (`64` tok, `f16`/`f32`) | `155.13 / 155.62 / 154.58` (`f16`), `153.20` (`f32`) tok/s, `gamma 0.7222` |
| `SOLAR EN` (`491` prompt tokens, 64 tok, `f16`) | `171.11 tok/s`, `gamma 0.8154`, `finish: length`, HTML starts `<!DOCTYPE html>` |
| `SOLAR EN` (`491` prompt tokens, 64 tok, `f32`) | `167.45 tok/s`, `gamma 0.8154`, `finish: length`, HTML starts `<!DOCTYPE html>` |
| Spanish `La capital de Francia es` | clean `París` (no mojibake) |
| `SIGTERM` teardown | zero orphan `hl-runner` processes |

Real `32k`/`64k` `NEEDLE` sweep (`"velvet glacier"` recall) tables live in
`hl/README.md` (Phase 23): `Qwen3.5-9B 32k/64k f16` (`q8_0` fail-closed),
`Qwen2.5-7B 32k f16 / 32k q8_0 / 64k q8_0`, and `Qwen2.5-14B 16k f16 /
32k f16 / 32k q8_0 / 64k q8_0` (exact VRAM fit `15,943 MiB` at `64k q8_0`).

### Phase 22 — True token-by-token SSE streaming (`respond_stream_*`)

Live proof on ephemeral loopback ports (`Qwen2.5-7B-Instruct-Q4_K_M` on
Vulkan device 1, `kv-dtype f16`, `ctx 8192`, `max-tokens 512`, greedy,
`max_tokens: 256`, clean `SIGTERM` teardown, zero orphan runner). Raw
socket client measured chunk arrival timestamps on the wire:

| Metric | Antes (Phase 21 buffered `respond_async`) | Después (Phase 22 chunked `respond_stream_*`) |
|---|---|---|
| Chat client first data (role chunk) | after full generation (`≈ wall_s`) | **`0.2 ms`** |
| Chat client first content token | `≈ wall_s` (`4.355 s` for 256 tok) | **`159.8 ms`** (`prefill_ms 124.972 ms`) |
| `/v1/completions` first content token | `≈ wall_s` (`4.263 s` for 256 tok) | **`68.3 ms`** (`prefill_ms 66.273 ms`) |
| Client last data / `wall_s` | `4.355 s` | `4.355 s` (same generation) |
| `Transfer-Encoding` / `Content-Length` | complete body (`Content-Length`) | **`chunked` / absent** |
| Wire chunks | single buffered body | **`259`** chat / **`258`** completions |
| `finish_reason` / `usage` / `timings` | final SSE chunk | final SSE chunk (`cached_tokens`, `spec_gamma` when active) |
| `data: [DONE]` | yes | yes (both chat and completions) |
| Turn-2 prefix cache | `cached_tokens: 0` or prefix | **`cached_tokens: 27`** |
| `tool_calls` (stream) | `finish_reason: tool_calls` | `finish_reason: tool_calls`, `arguments: {"city":"Madrid"}`, ends `[DONE]` |
| Spanish UTF-8 | clean `París` | clean `París` on `Qwen2.5-7B` and `Qwen3.5-9B` (zero mojibake) |
| `stop` streaming vs non-streaming | truncates post-generation | byte-identical truncated text (`equal=True`) |
| Invalid request | `400` JSON | `400` JSON, not chunked; server stays alive |
| `GET /` inline JS `node --check` | PASS | PASS |

`Qwen3.5-9B` (`kv f16`, `ctx 8192`, `max_tokens: 256`) on the same live
setup: chat first data `0.2 ms`, first content token `313.6 ms`
(`prefill_ms 175.261 ms`), wall `6.376 s`, `259` chunks, `chunked` with no
`Content-Length`; completions first content token `373.7 ms`, wall
`6.411 s`, `258` chunks; clean `París`; `tool_calls` valid; `stop`
stream equals non-stream.

### Phase 21 — Resident KV prefix cache + bold-colon Markdown fix

`hl/runner.hl` now keeps `prev_prompt_ids` for the resident `--serve-unix`
qwen2/qwen3moe loop and reuses the exact KV prefix on each request:

- `lcp = min(common_prefix(prev_prompt_ids, prompt_ids), len(prompt_ids) - 1)`
  so the final prompt token is always freshly evaluated for the first
  output logits.
- Tokens `[0, lcp)` are skipped; prefill starts at logical position `lcp`
  (`--no-prefix-cache` or sliding-window `--kv-sinks/--kv-window` force
  `lcp = 0` full prefill).
- Speculative decoding (`--draft`) reuses the draft KV prefix with the same
  `lcp`; both main and draft prefill `[lcp, prompt_len)`.
- `cached_tokens` is emitted in the runner `done` event and in
  `timings` of `/v1/chat/completions` and `/v1/completions` (JSON and final
  SSE chunk). `hl/server.hl` sums it into the real
  `llamacpp:prompt_tokens_cached_total` counter on `GET /metrics`.
- Markdown `inlineFmt` now scans bold/italic/code spans left-to-right, so
  `**Crear un archivo docker-compose.yml**:` renders
  `<strong>Crear un archivo docker-compose.yml</strong>:` with the same
  HTML escaping/XSS safety.

Antes vs Después — live `hl-server` + `hl-runner` (built with
`--runtime-lib .../libhelios_rt.a`), `Qwen2.5-7B-Instruct-Q4_K_M` +
`qwen2.5-0.5b-instruct-q8_0` dual-GPU spec `k=6`, `kv f16`, `ctx 8192`,
greedy, ephemeral port, clean `SIGTERM` teardown:

| Check | Antes (prior/cold) | Después (prefix cache) |
|---|---|---|
| Turn 1 prompt (623 tok) `prefill_ms` | `2515.310` | `2558.554` |
| Turn 1 `cached_tokens` | `0` | `0` |
| Turn 2 prompt (647 tok: turn 1 + 1-token reply + follow-up) `prefill_ms` | `2691.061` | **`143.584`** (**`18.74×`** lower) |
| Turn 2 `cached_tokens` | `0` | **`623`** (exact turn-1 prompt) |
| `/metrics` `llamacpp:prompt_tokens_cached_total` delta | `0` | **`623`** (exact `cached_tokens`) |
| Turn 2 greedy output | `Madrid` | `Madrid` (byte-identical) |
| Spanish UTF-8 (`La capital de Francia es`) | `La capital de Francia es París.` (clean) | `La capital de Francia es París.` (clean) |
| `GET /` inline JS `node --check` | PASS | PASS |
| `**Crear un archivo docker-compose.yml**:` | prior build: literal `**` | `<strong>Crear un archivo docker-compose.yml</strong>:` |
| P2 `tok/s` (decode unchanged) | `119.75` on RX 6700 XT main* | `119.75` on RX 6700 XT main* |

\* During this run the RTX 4060 Ti (Vulkan device 0) was occupied by the
user's already-running `Qwen2.5-14B` `hl-server` on `:8081` (11.8 GiB), so
the 7B main model was placed on the RX 6700 XT (device 1) with the 0.5B
draft on device 0. Decode is unchanged; the same build on device 0
measured `154.42 tok/s` in Phase 20. Prefix cache is what matters here:
turn 2 prefill drops `2691.061 ms → 143.584 ms` with byte-identical greedy
output.

## Phase 20 — Synap `:8081` drop-in compatibility verification

Live E2E on `target/hl-server` + `target/hl-runner` built with
`--runtime-lib /home/cmarin78/Documents/Projects/pi/sourcelang/target/release/libhelios_rt.a`
(`HELIOS_GPU_BACKEND=vulkan`, ephemeral loopback ports, clean `SIGTERM`):

| Check | Result |
|---|---|
| `GET /props` | `200 application/json` with `model_alias`, `model_path`, `default_generation_settings.{n_ctx,n_predict}`, `total_slots: 1`, `engine: "helios-infernus"` |
| `GET /slots` | `200 application/json` `[{"id":0,"is_processing":false,"n_ctx":16384,"state":"idle"}]` |
| `GET /metrics` | `200 text/plain; version=0.0.4`, counters grow from real requests (`prompt_tokens_total 75`, `tokens_predicted_total 70`, `requests_total 5` after 5 successful generations); Phase 21 also accumulates real `prompt_tokens_cached_total` from `timings.cached_tokens` |
| `POST /v1/completions` `stream:true` | `200 text/event-stream; charset=utf-8` with `choices[0].text` chunks, final `finish_reason` + `usage` + `timings`, trailing `data: [DONE]` |
| `max_tokens: -1` / `8192` | `200` with `--max-tokens 8192` and `--ctx 16384`; `max_tokens: 0` / `-2` / `1.5` → `400` |
| Clamp above cap | `--max-tokens 128` + request `max_tokens: 8192` → `200`, `completion_tokens: 128`, `finish_reason: length`; omitted `max_tokens` also uses the cap |
| `Qwen3.5-9B` `París` | `La capital de Francia es **París**.`, zero `ÃŃ` (`enable_thinking: false`) |
| `Qwen2.5-7B` regression | clean `París`; P2 completion `154.42 tok/s`, `spec_gamma: 0.7222` (dual-GPU `k=6`); chat SSE ends in `data: [DONE]` |
| `GET /` inline JS | `node --check` OK |

## Phase 33B — Configurable long-context prompt/body caps

`hl/server.hl` replaces the old fixed ceilings (`1048576` body /
`65536` prompt bytes) with startup-validated flags:

- `--max-body-bytes` default `8388608` (8 MiB), ceiling `33554432` (32 MiB).
- `--max-prompt-bytes` default `4194304` (4 MiB), ceiling `16777216`
  (16 MiB); must satisfy `max_prompt_bytes <= max_body_bytes`.
- Fail-closed validation rejects non-integers, negative/zero values,
  over-ceiling values and prompt > body before listening.
- `GET /stats` adds `max_body_bytes` and `max_prompt_bytes`; all existing
  keys are preserved.

## Phase 35B — `--kv-dtype q4_0` wired into `hl-server`

`hl/server.hl` accepts `--kv-dtype q4_0` alongside `f32`, `f16` and
`q8_0`. The value is validated fail-closed before the listener opens (any
value outside `f32|f16|q8_0|q4_0` exits `1`) and forwarded verbatim as
`--kv-dtype <value>` in the resident `hl-runner` spawn argv; `GET /stats`
reports the active value as `"kv_dtype": "q4_0"`. All existing routes,
UI, SSE streaming, chat templates and `--max-body-bytes` /
`--max-prompt-bytes` ceilings are unchanged.

`--ctx` is now validated in `16..=524288` (512K) instead of
`16..=65536`, so server launches for the Phase 33A / Phase 35A
`262144`–`500000` long-context range pass startup validation. Live
`q4_0` long-context E2E is tracked with Phase 35A; the Phase 35B
regression covers `--kv-dtype f16` and `--kv-dtype q8_0` on
`Llama-3.2-1B-Instruct-Q4_K_M.gguf` (HTTP 200 SSE streaming, accurate
`/stats.kv_dtype`, clean `SIGTERM` teardown with zero orphan
`hl-server`/`hl-runner` processes).

## Phase 37 — Early `stop`-string termination in `--serve-unix` + `n_predict` alias

`hl/server.hl` now forwards the request `stop` array to the resident
runner (`"stop":[...]` in the Unix-socket request line; omitted when
empty) and trusts the runner's `finish` field on all three paths
(`stream_generation`, `handle_chat`, `handle_completions`) instead of
recomputing `length` from `completion_tokens >= max_tokens` — so a stop
match at exactly `max_tokens` still reports `stop`. `hl/runner.hl`
validates `stop` (JSON array of strings, max 16 entries, max 128 bytes
each, whitespace-tolerant scanner; absent/empty/null is the legacy path)
and checks the accumulated generated text after each emitted token delta
in every `--serve-unix` decode loop (`qwen2`/`llama`, `qwen3moe`,
`qwen35`, `gemma4`, lookup and draft speculative). The first stop match
sets `finish: "stop"` and breaks the loop; `completion_tokens` counts the
tokens actually generated up to and including the stop match. The HTTP
layer validates `stop` fail-closed too via a JSON-aware top-level member
classifier (`json_top_value_kind`): non-string scalar/entry, >16 entries
or >128 bytes → `400`, while scalar strings starting with `[`/`{` stay
valid strings; `null`/`""` = no stops. With the `gemma` template it
reserves `<turn|>` + `<end_of_turn>` first (≤14 user stops, >14 → `400`)
instead of silently dropping the turn markers.

`hl/server.hl` also accepts `n_predict` as an alias for `max_tokens` when
`max_tokens` is absent (both share `parse_limit_field`: `-1` → cap, above
cap clamps, `0`/`< -1`/non-integer → `400`; `max_tokens` wins when both
are present).

Live reproducer (`hl-server` + `hl-runner`, `Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf`,
`--kv-dtype q8k_q4v --ctx 16384 --max-tokens 4096`, greedy
`"The capital of France is"`, `temperature: 0.0`):

| Request | HTTP | Wall | `choices[0].text` / stream | `finish_reason` | `completion_tokens` |
|---|---|---|---:|---|---:|
| `max_tokens: -1`, `stop: ["."]` (non-stream) | `200` | `0.116 s` | `" Paris"` (no trailing `.`) | `stop` | `2` |
| `max_tokens: -1`, `stop: ["."]`, `stream: true` | `200` | `0.048 s` | `" Paris"` delta + final chunk + `data: [DONE]`; zero `.` chunks | `stop` | `2` |
| `n_predict: -1` (no `max_tokens`), `stop: ["."]` | `200` | `0.057 s` | `" Paris"` | `stop` | `2` |
| `max_tokens: 2`, `stop: ["."]` (stop match at the cap) | `200` | `0.051 s` | `" Paris"` | `stop` (not `length`) | `2` |

Runner `generated_text` behind the non-stream case: ` Paris.` (`2`
generated tokens: `12095, 13`) — the loop broke on the `.` token instead
of generating the `4096`-token cap (previously a `64 s` timeout). `n_predict`
validation: `0`/`-2`/`1.5` → `400` `n_predict must be -1 or an integer in 1..=4096`;
`"abc"` → `400` `n_predict must be a number`; `max_tokens: 8` + invalid
`n_predict: 0` → `200` (`max_tokens` wins).

Cross-arch early stop (live `hl-server`, `kv-dtype f16`, `ctx 8192`):

| Model | Request | HTTP | Wall | `finish_reason` | Output |
|---|---|---|---:|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M` | completions `stop: ["."]`, `max_tokens: 512` | `200` | `0.115 s` | `stop` (`2` tok) | `" Paris"` (stream `0.016 s`, `[DONE]`) |
| `gemma-4-12b-it-Q4_K_M` | chat `stream: true`, ES prompt (auto `gemma` stops `<turn\|>`/`<end_of_turn>`) | `200` | `0.727 s` | `stop` (`8` tok) | `La capital de España es **Madrid**.` (no `<turn\|>`/`<end_of_turn>` leak, `[DONE]`) |
| `gemma-4-12b-it-Q4_K_M` | chat `stop: ["**"]`, ES prompt (stream) | `200` | `0.377 s` | `stop` (`6` tok) | `La capital de España es ` (no `**` leak; runner stopped at token `5213`) |
| `gemma-4-12b-it-Q4_K_M` | completions `stop: ["."]`, `stream: true` | `200` | `0.525 s` | `stop` | zero `.` chunks, `[DONE]` |
| `gemma-4-12b-it` gemma stop cap | chat with `14` user stops → `200`; `15` user stops → `400` | `200` / `400` | — | — | `stop must hold at most 14 strings with the gemma template` |
| `Qwen3.5-9B-Q4_K_M` | completions `stop: ["."]`, `max_tokens: 512` | `200` | `0.293 s` | `stop` (`2` tok) | `" Paris"` (stream `0.224 s`, `[DONE]`) |

HTTP `stop` validation (7B server, JSON-aware type classification):
`stop: 5`, `stop: true`, `stop: {}`, `stop: {"a":1}`, `stop: [5]`,
`stop: [true]`, `stop: [{"a":1}]`, `stop: [["a"]]`, `stop: [null]` → `400`
`stop must be a string or an array of strings`; 17 entries → `400`
`stop must hold at most 16 strings`; 129 bytes → `400` `stop strings must
be at most 128 bytes`; scalar strings including `"["`, `"[END]"`, `"{"`,
`"{abc}"`, `"[]"`, `"."`, `"\n"`, `"null"`, `" END "` → `200` and are
forwarded verbatim (scalar `"\n"` and array `["\n"]` produce identical
trimmed output; scalar `"null"` and `["null"]` stop at the literal
keyword while JSON `stop: null` does not stop); `stop: ""`, `stop: null`,
`stop: []` → `200` (legacy no-stop path). A top-level `"stop.0":"x"`
companion key no longer shadows array elements (`stop: ["a"]` +
`"stop.0":"x"` still stops at `"a"`; scalar `"[END]"` + `"stop.0":"x"`
→ `200`). Runner socket: spaced JSON (`json.dumps` defaults, tabs),
escaped/tricky strings (`"a,]"`, `"["`, `q\"r`, `b\\c`, `ñ`, `"\n"`),
16 stops and `"stop.0"` shadowing accepted; 17 entries, scalar `stop`,
number/bool/null entries and 129-byte strings rejected; `stop: ["."]`
stops at token 2.

Regression: `stop: []` and omitted `stop` produce byte-identical legacy
decode (`4` tokens, `finish_reason: length` at `max_tokens: 4` on the
7B model and direct runner socket). `gemma-4-12b` chat without explicit
stops still ends at EOS with `finish_reason: "stop"`. Clean `SIGTERM`
teardown on every server; zero orphan `hl-server`/`hl-runner` processes.

## Real-world eval (`benches/real_world_eval.py`)

Pure Python stdlib (no pip dependencies). It spawns the server on an
ephemeral loopback port, runs a warmup + resident-reuse check, and tears
the whole process tree down in `finally`.

```bash
python3 benches/real_world_eval.py \
  --model /home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --server target/hl-server --runner target/hl-runner \
  --kv-dtype f16 --ctx 8192 --max-tokens 1024
```

Measured on `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (RTX 4060 Ti 16 GB,
`kv-dtype f16`, `ctx 8192`, `max-tokens cap 1024`, greedy):

| Check | Result | Key metrics |
|---|---|---|
| Server startup + resident load | PASS | startup `7.831 s`; warmup `load_ms: 7.50`; 2nd request `load_ms: 0`, wall `0.092 s` |
| Tool calling (`get_weather`, Madrid) | PASS | `finish_reason: tool_calls`, `{"city":"Madrid","unit":"celsius"}`, `prompt_tokens: 222`, `completion_tokens: 19`, `prefill_ms: 598.7`, `decode tok/s: 56.03` |
| Complex coding (animated HTML/CSS/JS) | PASS | `582` completion tokens, `2353` bytes, `<html>/<style>/<script>/canvas` checks true, `584` SSE chunks + `[DONE]`, engine `prefill_ms: 255.5`, `decode_ms: 10407.4`, `decode tok/s: 55.92`, wall `10.681 s` |
| Non-cyclic ~4k recall | PASS | `prompt_tokens: 4794`, `completion_tokens: 17`, prefill `15279.5 ms` / `313.75 tok/s`, decode `51.07 tok/s`, wall `15.642 s`, answer `KESTREL-7Q-1934, 7443` |

Notes:

- The server handles one HTTP request at a time (single-threaded
  `serve_step` loop) — fine for local UI and sequential clients; it is
  not a concurrent multi-tenant server.
- `std::http::respond_stream_*` flushes each SSE chunk immediately, so
  `wire_ttft_s` now tracks the first streamed token (`~prefill_ms`) rather
  than wall time.
- The built-in UI renders `<think>` blocks collapsed, Markdown prose and
  highlighted fenced/raw HTML code blocks offline; `GET /stats` exposes
  the active split configuration for dual-GPU runs.
