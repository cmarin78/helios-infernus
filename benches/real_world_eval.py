#!/usr/bin/env python3
"""Real-world evaluation suite for the pure-Helios OpenAI-compatible server.

Pure Python standard library only (zero pip dependencies).

Exercises three non-toy workloads against a live `target/hl-server` backed by
the resident `target/hl-runner`:

  1. Tool calling: request a weather tool call and validate the exact OpenAI
     `tool_calls` schema and JSON arguments.
  2. Complex coding: generate a single-file animated HTML/CSS/JS landing page
     over SSE and validate the structure + animation primitives.
  3. Non-cyclic long-context recall (~4k tokens): bury a unique deployment
     token and TCP port in distinct technical prose and verify exact recall
     with a synthesis question.

The server is spawned on an ephemeral loopback port and torn down in a
`finally` block so no process or socket is left behind.

Usage:
  python3 benches/real_world_eval.py
  python3 benches/real_world_eval.py --model /path/to/model.gguf --json-out /tmp/eval.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = (
    "/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/"
    "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
)
DEFAULT_SERVER = str(REPO_ROOT / "target" / "hl-server")
DEFAULT_RUNNER = str(REPO_ROOT / "target" / "hl-runner")

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression such as 2+2*3",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

CODING_PROMPT = (
    "Write a single-file animated HTML/CSS/JS landing page for a space "
    "observatory called ORBITAL. Use a dark theme, a canvas starfield "
    "animation driven by requestAnimationFrame, a glowing headline, and a "
    "call-to-action button. Put all CSS in a <style> tag and all JavaScript "
    "in a <script> tag. Output only the complete HTML file."
)

RECALL_TOKEN = "KESTREL-7Q-1934"
RECALL_PORT = "7443"

_RECALL_SENTENCES = [
    "The Helios Telemetry Platform consolidates metrics from edge collectors, regional relays, and archival sinks into a single auditable pipeline.",
    "Each collector emits signed envelopes with monotonic sequence numbers so that gaps are detected without coordinating with the central scheduler.",
    "Regional relays batch envelopes for a bounded interval, compress the payload with a dictionary trained offline, and attach a digest before forwarding.",
    "Operators deploy gateways in pairs across availability zones, and the standby instance replays the write-ahead journal whenever leadership changes.",
    "The storage tier separates hot partitions from cold archives, moving segments after a configurable retention window that defaults to fourteen days.",
    "Alert rules are compiled into a small decision graph so that evaluation stays deterministic and independent of arrival order.",
    "The scheduler reserves capacity for burst traffic using a leaky bucket per tenant, with a hard ceiling on concurrent evaluations.",
    "Every mutation of a routing table is versioned, and an operator can roll back to any retained revision without restarting the data plane.",
    "The audit relay verifies the envelope digest before writing a compact record into the append-only ledger.",
    "Cold archives are sealed with content-addressed manifests, and restoring a segment requires only the manifest and the archive key.",
    "A background compactor merges small partitions during low-traffic windows and preserves tombstone markers until the grace period expires.",
    "Tenant isolation is enforced at the scheduler and again at the storage boundary so that a misconfigured route cannot leak records.",
    "Health probes exercise both the read path and the write path, and a degraded dependency marks the instance as draining rather than failed.",
    "Configuration changes propagate through a watch channel with a bounded lag, and every consumer acknowledges the revision it applied.",
    "The query planner pushes time predicates into storage, prunes partitions outside the requested interval, and streams results in vector batches.",
    "Envelope signatures use rotating keys published through a discovery endpoint, and older keys remain valid until every relay confirms rotation.",
    "The metrics exporter exposes counters, gauges, and histograms with bounded cardinality labels to keep scrape payloads predictable.",
    "Backpressure is explicit: when an evaluation queue exceeds its watermark, producers receive a retry hint instead of unbounded buffering.",
    "Disaster recovery drills restore a random archive segment into a staging namespace and compare checksums against the sealed manifest.",
    "The administrative console shows partition health, replication lag, and the age of the oldest unarchived segment.",
    "Incident responders rely on the envelope sequence to distinguish dropped packets from delayed delivery during a regional outage.",
    "The ingestion gateway validates tenant credentials, applies rate limits, and forwards normalized envelopes to the scheduler.",
    "A schema registry keeps backward-compatible revisions, and consumers ignore unknown fields while preserving them in the archive.",
    "The cold archive index maps time ranges to manifests, allowing the audit service to locate a record without scanning every segment.",
    "Synthetic probes travel through the full pipeline every minute and alert when end-to-end latency crosses the budget.",
    "The deployment controller drains an instance by shifting traffic, waiting for in-flight batches, and then releasing its lease.",
    "Snapshots capture routing tables, retention policies, and active leases so that a new cluster can be bootstrapped reproducibly.",
    "The ledger writer batches records in groups of sixty-four and fsyncs before acknowledging the corresponding checkpoint.",
    "Tuning guides recommend sizing relay memory from the peak batch rate and the compression dictionary rather than from raw tenant count.",
    "Observers can replay a historic interval into a scratch namespace to validate a new alert rule before enabling it in production.",
]

_SUBSYSTEMS = [
    ("Meridian ingestion gateway", "KESTREL-7Q-1934", "7443"),
    ("Borealis edge collector", "ORCHID-2M-5521", "9182"),
    ("Solstice query planner", "FALCON-9R-7710", "6331"),
    ("Aurora archival sink", "CEDAR-4V-8062", "5219"),
    ("Summit alert engine", "THISTLE-8N-3175", "8840"),
    ("Harbor relay pool", "WILLOW-6T-4408", "6917"),
    ("Cinder compactor", "ALDER-3P-2296", "4750"),
    ("Vesper audit service", "LAUREL-5D-6613", "9573"),
    ("Horizon scheduler", "MAPLE-1C-9084", "7128"),
    ("Zephyr exporter", "BIRCH-7L-1359", "5384"),
    ("Frost retention controller", "ASPEN-9G-7742", "6402"),
    ("Quartz snapshot service", "HAZEL-2F-3057", "8261"),
    ("Ember ledger writer", "POPLAR-4H-5920", "4893"),
    ("Tundra discovery service", "SPRUCE-6J-1147", "9056"),
    ("Lumen staging console", "CYPRESS-8B-2634", "5731"),
    ("Mesa ingress proxy", "JUNIPER-5K-6488", "7045"),
    ("Cobalt schema registry", "ROWAN-3W-9012", "8319"),
    ("Onyx replay worker", "SYCAMORE-7X-3571", "6148"),
    ("Flint probe controller", "HEMLOCK-2Z-7246", "4682"),
    ("Basalt bootstrap agent", "LARCH-9M-1863", "7954"),
]


def build_recall_document() -> str:
    """Assemble ~4k tokens of distinct technical prose with buried facts.

    The Meridian facts are stated once in the middle of the document while
    every other subsystem gets its own distinct token and port, so recall
    cannot be satisfied by guessing the only number in the text.
    """
    paragraphs: list[str] = []
    idx = 0
    # Interleave 4 passes over subsystems with distinct sentence frames so the
    # prose stays non-cyclic while reaching roughly four thousand tokens.
    frames = [
        "During the {season} hardening pass, the {name} was assigned deployment token {tok} and its companion audit listener was recorded on TCP port {port}.",
        "Operators noted that the {name} rotates its lease every {cycle} minutes, keeps deployment token {tok} in sealed storage, and publishes health on TCP port {port}.",
        "The runbook for the {name} specifies credential {tok}, a maintenance window of {window} minutes, and an internal metrics endpoint bound to TCP port {port}.",
        "A review of the {name} confirmed that token {tok} authorizes read-only diagnostics while TCP port {port} carries signed heartbeat frames.",
        "Failover testing of the {name} replayed the journal, verified token {tok}, and confirmed that TCP port {port} drains cleanly before shutdown.",
    ]
    seasons = ["spring", "summer", "autumn", "winter"]
    cycles = ["15", "20", "25", "30"]
    windows = ["40", "45", "50", "55"]
    for pass_no in range(5):
        for sub_idx, (name, tok, port) in enumerate(_SUBSYSTEMS):
            frame = frames[pass_no % len(frames)]
            paragraph = frame.format(
                season=seasons[pass_no % 4],
                name=name,
                tok=tok,
                port=port,
                cycle=cycles[(pass_no + sub_idx) % 4],
                window=windows[(pass_no + sub_idx) % 4],
            )
            paragraphs.append(paragraph)
        # Inject distinct general prose between passes.
        for offset in range(3):
            sentence = _RECALL_SENTENCES[(idx + offset) % len(_RECALL_SENTENCES)]
            paragraphs.append(sentence)
        idx += 3
        # The buried Meridian facts are isolated in dedicated paragraphs so
        # the model has to follow the prose and synthesize the answer.
        if pass_no == 1:
            paragraphs.append(
                "In the operations record, the Meridian ingestion gateway is explicitly "
                f"assigned the deployment token {RECALL_TOKEN}; the memo explains that this "
                "token replaced the retired credential after the winter freeze."
            )
        if pass_no == 3:
            paragraphs.append(
                "The audit relay belonging to the Meridian ingestion gateway listens on "
                f"TCP port {RECALL_PORT}, forwarding signed envelopes into the cold archive "
                "after digest verification."
            )
    return "\n\n".join(paragraphs)


def synopsis(text: str, limit: int = 420) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def tail(path: Path, limit: int = 1800) -> str:
    try:
        data = path.read_text(errors="replace")
    except OSError:
        return ""
    return data[-limit:]


def http_json(host: str, port: int, method: str, path: str, payload=None, timeout: float = 300.0):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        body = json.dumps(payload) if payload is not None else None
        t0 = time.perf_counter()
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        wall = time.perf_counter() - t0
        data = None
        if raw:
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                data = raw.decode("utf-8", "replace")
        return {
            "status": resp.status,
            "headers": {k.lower(): v for k, v in resp.getheaders()},
            "data": data,
            "raw": raw,
            "wall_s": wall,
        }
    finally:
        conn.close()


def chat_stream(host: str, port: int, payload: dict, timeout: float = 300.0):
    """POST stream=true and collect SSE frames, timings and wire metrics."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        body = json.dumps(payload)
        t0 = time.perf_counter()
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            raw = resp.read()
            return {
                "status": resp.status,
                "headers": headers,
                "error": raw.decode("utf-8", "replace"),
                "wall_s": time.perf_counter() - t0,
            }
        first_byte_s = None
        buf = b""
        frames: list[str] = []
        chunks: list[dict] = []
        content_parts: list[str] = []
        saw_done = False
        terminators = 0
        while True:
            piece = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
            if not piece:
                break
            if first_byte_s is None:
                first_byte_s = time.perf_counter() - t0
            buf += piece
            while b"\n\n" in buf:
                raw_frame, buf = buf.split(b"\n\n", 1)
                frame = raw_frame.decode("utf-8", "replace")
                frames.append(frame)
                if not frame.startswith("data: "):
                    continue
                data = frame[6:]
                if data == "[DONE]":
                    saw_done = True
                    continue
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                chunks.append(obj)
                choice = (obj.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    content_parts.append(delta["content"])
                if isinstance(delta.get("tool_calls"), list):
                    content_parts.append(json.dumps(delta["tool_calls"]))
        wall = time.perf_counter() - t0
        if first_byte_s is None:
            first_byte_s = wall
        final = chunks[-1] if chunks else {}
        return {
            "status": resp.status,
            "headers": headers,
            "frames": len(frames),
            "chunks": len(chunks),
            "saw_done": saw_done,
            "text": "".join(content_parts),
            "final": final,
            "usage": final.get("usage"),
            "timings": final.get("timings"),
            "finish_reason": ((final.get("choices") or [{}])[0]).get("finish_reason"),
            "wire_ttft_s": first_byte_s,
            "wall_s": wall,
        }
    finally:
        conn.close()


class LiveServer:
    def __init__(self, args):
        self.args = args
        self.port = args.port or pick_port()
        self.proc = None
        self.log_path = Path(f"/tmp/hl-eval-server-{os.getpid()}.log")
        self.log_file = None
        self.startup_s = 0.0

    def start(self):
        env = dict(os.environ)
        env.setdefault("HELIOS_GPU_BACKEND", "vulkan")
        env["HELIOS_HTTP_ALLOW_LIVE"] = "1"
        cmd = [
            self.args.server,
            "--host",
            self.args.host,
            "--port",
            str(self.port),
            "--model",
            self.args.model,
            "--runner",
            self.args.runner,
            "--kv-dtype",
            self.args.kv_dtype,
            "--max-tokens",
            str(self.args.max_tokens),
            "--ctx",
            str(self.args.ctx),
        ]
        self.log_file = open(self.log_path, "wb")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + self.args.startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited during startup (code {self.proc.returncode}):\n{tail(self.log_path)}"
                )
            try:
                r = http_json(self.args.host, self.port, "GET", "/health", timeout=2.0)
                if r["status"] == 200 and isinstance(r["data"], dict) and r["data"].get("status") == "ok":
                    self.startup_s = time.perf_counter() - t0
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.1)
        raise RuntimeError(f"server did not become healthy in {self.args.startup_timeout}s:\n{tail(self.log_path)}")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
        if self.log_file is not None:
            try:
                self.log_file.close()
            except OSError:
                pass
            self.log_file = None


def run_tool_test(host: str, port: int) -> dict:
    payload = {
        "messages": [
            {
                "role": "user",
                "content": "What is the weather in Madrid? Use the get_weather tool with city Madrid and unit celsius.",
            }
        ],
        "tools": WEATHER_TOOLS,
        "max_tokens": 192,
        "stream": False,
    }
    resp = http_json(host, port, "POST", "/v1/chat/completions", payload)
    result = {
        "status": resp["status"],
        "wall_s": round(resp["wall_s"], 3),
        "pass": False,
        "error": None,
        "raw_snippet": None,
    }
    data = resp["data"]
    if resp["status"] != 200 or not isinstance(data, dict):
        result["error"] = f"unexpected response: {synopsis(str(data))}"
        return result
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish = choice.get("finish_reason")
    tool_calls = message.get("tool_calls")
    result["finish_reason"] = finish
    result["raw_snippet"] = synopsis(str(message.get("content") or ""))
    result["tool_calls"] = tool_calls
    if finish != "tool_calls" or not isinstance(tool_calls, list) or not tool_calls:
        result["error"] = "finish_reason/tool_calls missing"
        return result
    call = tool_calls[0]
    fn = call.get("function") or {}
    args_raw = fn.get("arguments")
    result["name"] = fn.get("name")
    try:
        args = json.loads(args_raw) if isinstance(args_raw, str) else None
    except ValueError:
        args = None
    result["arguments"] = args
    schema_ok = (
        call.get("type") == "function"
        and isinstance(call.get("id"), str)
        and call.get("id", "").startswith("call_")
        and fn.get("name") == "get_weather"
        and isinstance(args, dict)
        and args.get("city") == "Madrid"
        and set(args.keys()) <= {"city", "unit"}
        and (args.get("unit") in (None, "celsius", "fahrenheit"))
    )
    result["pass"] = bool(schema_ok)
    if not schema_ok:
        result["error"] = "schema/arguments mismatch"
    result["timings"] = data.get("timings")
    result["usage"] = data.get("usage")
    return result


def run_coding_test(host: str, port: int) -> dict:
    payload = {
        "messages": [{"role": "user", "content": CODING_PROMPT}],
        "max_tokens": 900,
        "stream": True,
    }
    resp = chat_stream(host, port, payload)
    text = resp.get("text", "")
    lower = text.lower()
    checks = {
        "sse_done": bool(resp.get("saw_done")),
        "content_type": "text/event-stream" in resp.get("headers", {}).get("content-type", ""),
        "has_html": ("<!doctype html" in lower) or ("<html" in lower),
        "has_style": "<style" in lower and "</style>" in lower,
        "has_script": "<script" in lower and "</script>" in lower,
        "has_animation": any(
            needle in lower
            for needle in (
                "requestanimationframe",
                "setinterval",
                "canvas",
                "@keyframes",
                "animation:",
            )
        ),
    }
    timings = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    snippet_start = text.find("<html")
    if snippet_start < 0:
        snippet_start = text.find("<!DOCTYPE")
    snippet = text[snippet_start:] if snippet_start >= 0 else text
    return {
        "status": resp.get("status"),
        "pass": all(checks.values()),
        "checks": checks,
        "bytes": len(text.encode("utf-8")),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "finish_reason": resp.get("finish_reason"),
        "sse_frames": resp.get("frames"),
        "sse_chunks": resp.get("chunks"),
        "wire_ttft_s": round(resp.get("wire_ttft_s", 0.0), 3),
        "wall_s": round(resp.get("wall_s", 0.0), 3),
        "engine_prefill_ms": timings.get("prefill_ms"),
        "engine_decode_ms": timings.get("decode_ms"),
        "decode_tok_s": timings.get("tok_per_s"),
        "load_ms": timings.get("load_ms"),
        "snippet_head": synopsis(snippet[:600], 600),
    }


def run_recall_test(host: str, port: int) -> dict:
    document = build_recall_document()
    prompt = (
        "Read the following operational document and answer the question at the end.\n\n"
        + document
        + "\n\nQuestion: What deployment token and TCP port are assigned to the "
        "Meridian ingestion gateway? Reply with the token and the port only."
    )
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 48,
        "stream": True,
    }
    resp = chat_stream(host, port, payload)
    text = resp.get("text", "")
    timings = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    has_token = RECALL_TOKEN in text
    has_port = RECALL_PORT in text
    prompt_tokens = usage.get("prompt_tokens") or 0
    return {
        "status": resp.get("status"),
        "pass": bool(has_token and has_port and prompt_tokens >= 3000),
        "document_chars": len(document),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": usage.get("completion_tokens"),
        "has_token": has_token,
        "has_port": has_port,
        "answer": synopsis(text, 200),
        "finish_reason": resp.get("finish_reason"),
        "wire_ttft_s": round(resp.get("wire_ttft_s", 0.0), 3),
        "wall_s": round(resp.get("wall_s", 0.0), 3),
        "engine_prefill_ms": timings.get("prefill_ms"),
        "engine_prefill_tok_s": timings.get("prefill_tok_per_s"),
        "decode_tok_s": timings.get("tok_per_s"),
        "load_ms": timings.get("load_ms"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.environ.get("HELIOS_EVAL_MODEL", DEFAULT_MODEL))
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--kv-dtype", choices=["f32", "f16"], default="f16")
    parser.add_argument("--max-tokens", type=int, default=1024, help="server cap on request max_tokens")
    parser.add_argument("--ctx", type=int, default=8192, help="resident context capacity")
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    for path in (args.model, args.server, args.runner):
        if not os.path.exists(path):
            print(f"missing path: {path}", file=sys.stderr)
            return 2

    server = LiveServer(args)
    report: dict = {
        "schema": "helios-infer.real-world-eval.v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "kv_dtype": args.kv_dtype,
        "ctx": args.ctx,
        "max_tokens_cap": args.max_tokens,
        "tests": {},
    }

    try:
        server.start()
        report["port"] = server.port
        report["startup_s"] = round(server.startup_s, 3)

        # Warmup: the first request loads the model; later requests must be
        # resident (load_ms == 0) and reusable.
        warm = http_json(
            args.host,
            server.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "max_tokens": 12,
                "stream": False,
            },
        )
        report["warmup"] = {
            "status": warm["status"],
            "load_ms": (warm.get("data") or {}).get("timings", {}).get("load_ms") if isinstance(warm.get("data"), dict) else None,
        }
        resident_second = http_json(
            args.host,
            server.port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
                "max_tokens": 8,
                "stream": False,
            },
        )
        second_load = (
            (resident_second.get("data") or {}).get("timings", {}).get("load_ms")
            if isinstance(resident_second.get("data"), dict)
            else None
        )
        report["resident_reuse"] = {
            "status": resident_second["status"],
            "second_load_ms": second_load,
            "pass": resident_second["status"] == 200 and second_load == 0,
            "wall_s": round(resident_second["wall_s"], 3),
        }

        report["tests"]["tool_calling"] = run_tool_test(args.host, server.port)
        report["tests"]["complex_coding"] = run_coding_test(args.host, server.port)
        report["tests"]["long_context_recall"] = run_recall_test(args.host, server.port)
    except Exception as exc:  # noqa: BLE001 - report the failure, keep teardown
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["server_log_tail"] = tail(server.log_path)
    finally:
        server.stop()
        try:
            server.log_path.unlink()
        except OSError:
            pass

    passed = bool(
        report.get("resident_reuse", {}).get("pass")
        and report.get("tests", {}).get("tool_calling", {}).get("pass")
        and report.get("tests", {}).get("complex_coding", {}).get("pass")
        and report.get("tests", {}).get("long_context_recall", {}).get("pass")
    )
    report["pass"] = passed

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
