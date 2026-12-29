# `hl/server.hl` — Pure Helios OpenAI-Compatible HTTP Server

Standalone HTTP/1.1 server written in pure Helios on top of
`std::http` (`serve_init`, `serve_step`, `respond_async`, `serve_close`)
and `std::json`. It exposes OpenAI-compatible endpoints and invokes the
compiled `target/hl-runner` for inference. No C, Python, Node or Rust
glue is involved.

## Build

```bash
HELIOS_GPU_BACKEND=vulkan ~/.helios/bin/helios check hl/server.hl
~/.helios/bin/helios build hl/server.hl -o target/hl-server
stat -c %s target/hl-server
```

The standard build requires the runtime network authorization when the
server binds its listener:

```bash
export HELIOS_HTTP_ALLOW_LIVE=1
```

For a sealed production binary that carries the authorization itself,
build with `--allow-live-net` instead:

```bash
~/.helios/bin/helios build --allow-live-net hl/server.hl -o target/hl-server
```

The child `hl-runner` inherits `HELIOS_GPU_BACKEND`; when unset the
server passes `HELIOS_GPU_BACKEND=vulkan` to the runner invocation.

## CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Listener address. Default is loopback. Must not contain whitespace or control characters. |
| `--port` | `18090` | Listener port, fail-closed in `1..=65535`. |
| `--model` | `/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf` | GGUF model path passed to the runner. File must exist at startup. |
| `--runner` | `target/hl-runner` | Path to the compiled runner binary. File must exist at startup. |
| `--kv-dtype` | `f32` | KV cache dtype for the runner: `f32` or `f16`. |
| `--max-tokens` | `256` | Fail-closed cap on request `max_tokens` (`1..=4096`). Requests above the cap are rejected with `400`. |

Unknown flags, missing values, a missing model/runner file, an invalid
port, or an invalid `--kv-dtype` exit non-zero before the listener opens.

## Run

```bash
export HELIOS_HTTP_ALLOW_LIVE=1   # omit if built with --allow-live-net
HELIOS_GPU_BACKEND=vulkan ./target/hl-server \
  --host 127.0.0.1 \
  --port 18090 \
  --model /path/to/model.gguf \
  --runner target/hl-runner \
  --kv-dtype f32 \
  --max-tokens 256
```

`SIGINT` and `SIGTERM` stop the loop cleanly and call `serve_close`.

## Endpoints

| Method | Path | Success |
|---|---|---|
| `GET` | `/health` | `200 {"status":"ok","engine":"helios-infernus"}` |
| `GET` | `/v1/models` | `200` OpenAI `list` envelope with one model (GGUF basename) |
| `POST` | `/v1/chat/completions` | `200` OpenAI `chat.completion` envelope (`choices[].message.content`, `usage`, `timings`) |
| `POST` | `/v1/completions` | `200` OpenAI `text_completion` envelope (`choices[].text`, `usage`, `timings`) |
| `POST` | `/completion` | Same `text_completion` envelope as `/v1/completions` |

Every error is a controlled JSON response; the server loop stays alive:

| Condition | Status |
|---|---|
| Invalid JSON, missing fields, bad types, bad `max_tokens`/`temperature`, `stream:true`, oversized body/prompt, too many messages | `400` JSON error |
| Unknown method/path | `404` JSON error |
| Runner failure (non-zero exit, missing markers) | `500` JSON error (`engine_error`) |

Response `usage` reports `prompt_tokens` and `completion_tokens` read
from the runner output; `timings` reports `load_ms`, `prefill_ms`,
`prefill_tok_per_s`, `decode_ms` and `tok_per_s`.

### Request handling

- Body limit: `1 MiB` (oversized bodies are answered with `400`).
- Prompt limit: `65536` bytes; at most `256` chat messages.
- Chat `messages`: array of `{ "role": ..., "content": ... }`.
  `content` may be a string or an array of text parts
  (`[{"type":"text","text":"..."}]`). The last `user` message is used
  as the engine prompt (or the last message when no `user` role exists).
- Completions `prompt`: string or an array whose first element is the
  prompt string.
- `max_tokens`: integer in `1..=<cap>`; default `16` (capped by the
  server cap). Requests above the server cap are rejected, not clamped.
- `temperature`: number in `0..=2`; validated and accepted. The current
  runner is deterministic greedy decoding, so temperature does not
  change sampling.
- `stream`: `false` (or omitted) only. `stream:true` is refused with
  `400` rather than faked.
- `model` in requests is accepted but not used to switch models; the
  model is fixed at startup by `--model`.

## Examples

```bash
# Health
curl -sS http://127.0.0.1:18090/health

# Models
curl -sS http://127.0.0.1:18090/v1/models

# Chat completion
curl -sS http://127.0.0.1:18090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-0.5b-instruct-q8_0",
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "max_tokens": 16,
    "temperature": 0.7,
    "stream": false
  }'

# Text completions (both route spellings)
curl -sS http://127.0.0.1:18090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8}'

curl -sS http://127.0.0.1:18090/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8}'

# Adversarial malformed JSON -> 400; the server remains healthy
curl -sS -w '\nHTTP_STATUS:%{http_code}\n' \
  http://127.0.0.1:18090/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{bad'
curl -sS http://127.0.0.1:18090/health
```

## Engine note (current runner boundary)

The server shells out to the compiled `target/hl-runner` per request.
The current runner CLI resolves prompts through its built-in prompt
table: `P1` (case-insensitive alias `The capital of France is`), `P2`
(alias `fn fibonacci(n: u64) -> u64 {`) and `NEEDLE` for supported
models. Those prompts produce real inference and a `200` envelope;
other prompt texts make the runner exit non-zero and the server returns
a controlled `500` `engine_error` while staying alive. This is the
runner's existing boundary, not a server crash.

Each inference also pays the runner cold-start cost (model load, about
`0.8 s` for `0.5B Q8_0` in the smoke runs). Once Phase 15A merges and
engine state can move in-process, the server can call the engine
directly and remove the per-request cold start and subprocess boundary
without changing the HTTP surface or envelopes documented here.
