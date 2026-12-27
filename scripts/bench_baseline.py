#!/usr/bin/env python3
"""Phase 0 baseline benchmark harness for the llama.cpp reference server.

Python 3 standard library only (zero pip dependencies).

Measures, for each configured model/device combination:
  - binary + shared library footprint (ldd and llama-b12284 folder scan)
  - cold-start latency (spawn -> /health HTTP 200)
  - peak RSS (VmHWM from /proc/<pid>/status)
  - TTFT: cold prefill vs. steady-state cached-prefix prefill (3 repeats)
  - decode throughput (tok/s) at temperature=0.0, n_predict=128, ctx=4096
  - prefix cache hit ratio from llama-server timings (cache_n / (cache_n + prompt_n))

Safety:
  - ephemeral servers are spawned on high unused loopback ports (starting at
    18081) and always torn down in try/finally (own process group only)
  - pre-existing servers (e.g. on :8081 / :8082) are never signalled or probed
    for shutdown; occupied GPU VRAM is reported via gpu_skipped_reason instead
  - reference binary/models/repos are read-only

Usage:
  python3 scripts/bench_baseline.py --self-check
  python3 scripts/bench_baseline.py --out benches/baseline_llama_cpp.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_DIR = Path("/home/cmarin78/Documents/Projects/Antigravity/light-reasoning")
DEFAULT_OUT = REPO_ROOT / "benches" / "baseline_llama_cpp.json"
PROMPTS_DIR = REPO_ROOT / "benches" / "prompts"
FIXED_PREFIX_PATH = PROMPTS_DIR / "fixed_prefix.txt"
VARIABLE_TAILS_PATH = PROMPTS_DIR / "variable_tails.json"
SCHEMA_VERSION = "helios-infer.baseline.v1"

LLAMA_BUILD_DIR = "llama-b12284"
CUDART_BUILD_DIR = "cudart-llama-b12284-bin-ubuntu-cuda-12.8-x64"
LLAMA_BIN_REL = f"bin/{LLAMA_BUILD_DIR}/llama-server"
LLAMA_SERVER_WRAPPER_REL = "bin/llama-server"

CONFIGURATIONS = (
    {
        "id": "cpu-0.5b-q8_0",
        "label": "Qwen2.5-0.5B-Instruct Q8_0 (CPU)",
        "model_file": "qwen2.5-0.5b-instruct-q8_0.gguf",
        "device": "cpu",
        "n_gpu_layers": 0,
    },
    {
        "id": "cpu-3b-q8_0",
        "label": "Qwen2.5-3B-Instruct Q8_0 (CPU)",
        "model_file": "qwen2.5-3b-instruct-q8_0.gguf",
        "device": "cpu",
        "n_gpu_layers": 0,
    },
    {
        "id": "gpu-14b-q4_k_m",
        "label": "Qwen2.5-14B-Instruct Q4_K_M (GPU)",
        "model_file": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "device": "gpu",
        "n_gpu_layers": 99,
    },
)

# Estimated VRAM needed to load the 14B Q4_K_M config with KV cache headroom.
GPU_REQUIRED_MIB = 12000
TAIL_COUNT = 4
PREFIX_EST_TOKEN_RANGE = (400, 1000)  # chars/4 heuristic used offline
GET_TIMEOUT_S = 2.0


class BenchError(Exception):
    """Expected, user-actionable failure (reported without a traceback)."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mean(values):
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def median(values):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def round_or_none(value, digits=3):
    return round(float(value), digits) if value is not None else None


def read_meminfo_kb() -> dict:
    info = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.split()
                if parts and parts[0].isdigit():
                    info[key.strip()] = int(parts[0])
    except OSError:
        pass
    return info


def read_cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def read_vm_kb(pid: int, field: str = "VmHWM") -> int | None:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def command_output(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (proc.stdout or "") + (proc.stderr or "")
    for line in output.splitlines():
        line = line.strip()
        if line:
            return line
    return None


# ---------------------------------------------------------------------------
# Prompt assets
# ---------------------------------------------------------------------------


def load_prompt_assets(prefix_path: Path = FIXED_PREFIX_PATH,
                       tails_path: Path = VARIABLE_TAILS_PATH):
    """Load and validate the immutable fixed prefix and 4 deterministic tails."""
    if not prefix_path.is_file():
        raise BenchError(f"fixed prefix prompt not found: {prefix_path}")
    try:
        prefix = prefix_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BenchError(f"cannot read fixed prefix prompt {prefix_path}: {exc}") from None
    if not prefix.strip():
        raise BenchError(f"fixed prefix prompt is empty: {prefix_path}")

    if not tails_path.is_file():
        raise BenchError(f"variable tails file not found: {tails_path}")
    try:
        raw = json.loads(tails_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchError(f"cannot parse variable tails {tails_path}: {exc}") from None
    if not isinstance(raw, list) or len(raw) != TAIL_COUNT:
        raise BenchError(
            f"variable tails {tails_path} must be a JSON list of exactly {TAIL_COUNT} items"
        )
    tails = []
    seen_ids, seen_texts = set(), set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise BenchError(f"{tails_path}[{idx}] must be an object with 'id' and 'text'")
        tail_id, text = item.get("id"), item.get("text")
        if not isinstance(tail_id, str) or not tail_id.strip():
            raise BenchError(f"{tails_path}[{idx}].id must be a non-empty string")
        if not isinstance(text, str) or not text.strip():
            raise BenchError(f"{tails_path}[{idx}].text must be a non-empty string")
        if tail_id in seen_ids:
            raise BenchError(f"duplicate tail id: {tail_id}")
        if text in seen_texts:
            raise BenchError(f"duplicate tail text for id: {tail_id}")
        seen_ids.add(tail_id)
        seen_texts.add(text)
        tails.append({"id": tail_id, "text": text})
    return prefix, tails


def assemble_prompt(prefix: str, tail_text: str) -> str:
    """Byte-identical shared prefix followed by a deterministic variable tail."""
    return prefix + "\n\n" + tail_text


def prompt_metadata(prefix: str, tails: list[dict]) -> dict:
    return {
        "fixed_prefix": {
            "path": "benches/prompts/fixed_prefix.txt",
            "bytes": len(prefix.encode("utf-8")),
            "sha256": sha256_text(prefix),
            "estimated_tokens": max(1, round(len(prefix) / 4)),
            "note": "estimated_tokens = chars/4 offline heuristic; byte-identical across runs",
        },
        "variable_tails": {
            "path": "benches/prompts/variable_tails.json",
            "count": len(tails),
            "items": [
                {"id": t["id"], "bytes": len(t["text"].encode("utf-8")),
                 "sha256": sha256_text(t["text"])}
                for t in tails
            ],
            "combined_sha256": sha256_text(json.dumps(tails, sort_keys=True)),
        },
    }


# ---------------------------------------------------------------------------
# Binary / library footprint
# ---------------------------------------------------------------------------


def ldd_env(ref_dir: Path) -> dict:
    env = os.environ.copy()
    dirs = [
        str(ref_dir / "bin" / LLAMA_BUILD_DIR),
        str(ref_dir / "bin" / CUDART_BUILD_DIR),
    ]
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(dirs) + (":" + existing if existing else "")
    return env


def resolve_real_binary(binary_path: Path, ref_dir: Path) -> Path:
    """Resolve the shell wrapper to the real llama-server ELF binary."""
    candidate = ref_dir / LLAMA_BIN_REL
    if binary_path.is_file():
        try:
            with binary_path.open("rb") as fh:
                magic = fh.read(2)
        except OSError:
            magic = b""
        if magic != b"#!":
            return binary_path.resolve()
    if candidate.is_file():
        return candidate.resolve()
    return binary_path.resolve()


def parse_ldd_output(text: str, base_dir: Path) -> tuple[list[dict], list[str]]:
    libs = []
    missing = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "not a dynamic executable" in line or "not a regular file" in line:
            continue
        name = None
        path = None
        if "=>" in line:
            left, right = line.split("=>", 1)
            name = left.strip()
            right = right.strip()
            if right.startswith("not found"):
                missing.append(name)
                continue
            path = right.split(" (", 1)[0].strip()
        elif "(" in line:
            path = line.split("(", 1)[0].strip()
            name = os.path.basename(path)
        if not path:
            continue
        p = Path(path)
        if not p.is_absolute():
            p = base_dir / p
        try:
            real = p.resolve(strict=True)
            size = real.stat().st_size
        except OSError:
            missing.append(name or path)
            continue
        libs.append({"name": name or real.name, "path": str(real), "bytes": size})
    return libs, missing


def scan_so_folder(directory: Path) -> dict:
    entries = {}
    if directory.is_dir():
        for item in sorted(directory.iterdir()):
            if not item.is_file() or ".so" not in item.name:
                continue
            try:
                real = item.resolve(strict=True)
                size = real.stat().st_size
            except OSError:
                continue
            key = str(real)
            if key in entries:
                entries[key]["aliases"].append(item.name)
                continue
            entries[key] = {
                "name": item.name,
                "real_path": key,
                "bytes": size,
                "aliases": [],
            }
    files = list(entries.values())
    total = sum(f["bytes"] for f in files)
    return {
        "directory": str(directory),
        "so_file_count": len(files),
        "total_bytes": total,
        "total_mib": round(total / (1024 * 1024), 2),
        "files": files,
    }


def measure_footprint(binary_path: Path, ref_dir: Path) -> dict:
    real_binary = resolve_real_binary(binary_path, ref_dir)
    if not real_binary.is_file():
        raise BenchError(f"reference llama-server binary not found: {real_binary}")
    binary_bytes = real_binary.stat().st_size

    ldd_proc = subprocess.run(
        ["ldd", str(real_binary)],
        capture_output=True,
        text=True,
        env=ldd_env(ref_dir),
        timeout=30,
        stdin=subprocess.DEVNULL,
    )
    ldd_text = (ldd_proc.stdout or "") + (ldd_proc.stderr or "")
    ldd_libs, missing = parse_ldd_output(ldd_text, ref_dir)
    # Deduplicate by resolved path (ldd should already be unique, be defensive).
    unique_libs = {}
    for lib in ldd_libs:
        unique_libs.setdefault(lib["path"], lib)
    libs = sorted(unique_libs.values(), key=lambda x: x["name"])
    ldd_bytes = sum(lib["bytes"] for lib in libs)

    llama_so = scan_so_folder(ref_dir / "bin" / LLAMA_BUILD_DIR)
    cudart_so = scan_so_folder(ref_dir / "bin" / CUDART_BUILD_DIR)

    return {
        "binary": {
            "wrapper_path": str(binary_path),
            "real_path": str(real_binary),
            "build_dir": LLAMA_BUILD_DIR,
            "bytes": binary_bytes,
            "mib": round(binary_bytes / (1024 * 1024), 2),
        },
        "ldd_loaded_shared_libraries": {
            "library_count": len(libs),
            "missing": missing,
            "total_bytes": ldd_bytes,
            "total_mib": round(ldd_bytes / (1024 * 1024), 2),
            "libraries": libs,
        },
        "llama_b12284_folder_so": llama_so,
        "cudart_folder_so": cudart_so,
        "totals": {
            "binary_plus_ldd_so_bytes": binary_bytes + ldd_bytes,
            "binary_plus_ldd_so_mib": round((binary_bytes + ldd_bytes) / (1024 * 1024), 2),
            "binary_plus_llama_folder_so_bytes": binary_bytes + llama_so["total_bytes"],
            "binary_plus_llama_folder_so_mib": round(
                (binary_bytes + llama_so["total_bytes"]) / (1024 * 1024), 2
            ),
            "binary_plus_llama_and_cudart_so_bytes": (
                binary_bytes + llama_so["total_bytes"] + cudart_so["total_bytes"]
            ),
            "binary_plus_llama_and_cudart_so_mib": round(
                (binary_bytes + llama_so["total_bytes"] + cudart_so["total_bytes"])
                / (1024 * 1024),
                2,
            ),
        },
    }


# ---------------------------------------------------------------------------
# Host / GPU detection
# ---------------------------------------------------------------------------


def detect_gpu() -> dict:
    info = {
        "available": False,
        "name": None,
        "memory_total_mib": None,
        "memory_used_mib": None,
        "memory_free_mib": None,
        "occupied_by": [],
        "error": None,
    }
    exe = shutil.which("nvidia-smi")
    if not exe:
        info["error"] = "nvidia-smi not found in PATH"
        return info
    try:
        gpu = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["error"] = f"nvidia-smi failed: {exc}"
        return info
    lines = [ln.strip() for ln in (gpu.stdout or "").splitlines() if ln.strip()]
    if gpu.returncode != 0 or not lines:
        info["error"] = f"nvidia-smi returned code {gpu.returncode}: {(gpu.stderr or '').strip()[:200]}"
        return info
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 4:
        info["error"] = f"unexpected nvidia-smi output: {lines[0]}"
        return info
    try:
        total_mib, used_mib, free_mib = (int(float(p)) for p in parts[1:4])
    except ValueError:
        info["error"] = f"cannot parse nvidia-smi output: {lines[0]}"
        return info
    info.update(
        available=True,
        name=parts[0],
        memory_total_mib=total_mib,
        memory_used_mib=used_mib,
        memory_free_mib=free_mib,
    )
    try:
        apps = subprocess.run(
            [exe, "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        apps = None
    if apps is not None and apps.returncode == 0:
        for line in (apps.stdout or "").splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 3:
                continue
            try:
                pid = int(cols[0])
                used = int(float(cols[2]))
            except ValueError:
                continue
            if used > 0:
                info["occupied_by"].append(
                    {"pid": pid, "process_name": cols[1], "used_memory_mib": used}
                )
    return info


def gpu_skip_reason(gpu_info: dict) -> str | None:
    if not gpu_info.get("available"):
        return f"GPU unavailable: {gpu_info.get('error') or 'unknown error'}"
    occupied = gpu_info.get("occupied_by") or []
    if occupied:
        desc = "; ".join(
            f"pid={a['pid']} process={a['process_name']} used={a['used_memory_mib']} MiB"
            for a in occupied
        )
        return (
            f"GPU VRAM occupied by existing process(es): {desc}; "
            "skipped GPU run without disturbing them"
        )
    free = gpu_info.get("memory_free_mib")
    if free is not None and free < GPU_REQUIRED_MIB:
        return (
            f"GPU free VRAM {free} MiB below required ~{GPU_REQUIRED_MIB} MiB "
            "for Qwen2.5-14B-Instruct Q4_K_M"
        )
    return None


def cpu_memory_skip_reason(model_path: Path, meminfo: dict) -> str | None:
    avail_kb = meminfo.get("MemAvailable") or meminfo.get("MemFree")
    if avail_kb is None:
        return None
    avail_mib = avail_kb / 1024.0
    model_mib = model_path.stat().st_size / (1024.0 * 1024.0)
    required_mib = model_mib * 1.25 + 512.0
    if avail_mib < required_mib:
        return (
            f"insufficient available RAM: {avail_mib:.0f} MiB "
            f"< required ~{required_mib:.0f} MiB for {model_path.name}"
        )
    return None


def collect_environment(ref_dir: Path, binary_path: Path, gpu_info: dict) -> tuple[dict, dict]:
    real_binary = resolve_real_binary(binary_path, ref_dir)
    toolchain = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "rustc": command_output(["rustc", "--version"]),
        "cargo": command_output(["cargo", "--version"]),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "llama_build_dir": LLAMA_BUILD_DIR,
        "llama_server_version_output": (
            command_output([str(real_binary), "--version"], timeout=10)
            if real_binary.is_file() else None
        ),
        "llama_server_sha256": (
            sha256_file(real_binary) if real_binary.is_file() else None
        ),
    }
    meminfo = read_meminfo_kb()
    hardware = {
        "cpu_model": read_cpu_model(),
        "cpu_count": os.cpu_count(),
        "mem_total_mib": round(meminfo["MemTotal"] / 1024.0, 1) if "MemTotal" in meminfo else None,
        "mem_available_mib_start": (
            round(meminfo["MemAvailable"] / 1024.0, 1) if "MemAvailable" in meminfo else None
        ),
        "gpu": gpu_info,
    }
    return toolchain, hardware


# ---------------------------------------------------------------------------
# Port selection & ephemeral server lifecycle
# ---------------------------------------------------------------------------


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    if not (0 < port < 65536):
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def pick_free_port(host: str = "127.0.0.1", start: int = 18081, span: int = 100) -> int:
    for port in range(start, start + span):
        if port_is_free(port, host):
            return port
    raise BenchError(
        f"no free port found on {host} in range {start}-{start + span - 1}"
    )


class LlamaServer:
    """Ephemeral llama-server instance bound to loopback on an unused port."""

    def __init__(self, wrapper: Path, model_path: Path, port: int, ctx_size: int,
                 n_gpu_layers: int, threads: int, timeout: float):
        self.wrapper = wrapper
        self.model_path = model_path
        self.port = port
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.threads = threads
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        self.log_path: str | None = None
        self.cmd: list[str] = []
        self.cold_start_ms: float | None = None

    def start(self) -> float:
        fd, self.log_path = tempfile.mkstemp(prefix="helios-bench-llama-", suffix=".log")
        cmd = [
            str(self.wrapper),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "-np", "1",
            "-t", str(self.threads),
            "--no-warmup",
            "--alias", "bench",
        ]
        self.cmd = cmd
        t0 = time.monotonic()
        try:
            with os.fdopen(fd, "wb") as log_fh:
                self.proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            raise BenchError(f"failed to spawn llama-server: {exc}") from None

        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = t0 + self.timeout
        last_err = None
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                raise BenchError(
                    f"llama-server exited with code {rc} before /health returned 200; "
                    f"log tail: {self.log_tail()}"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=GET_TIMEOUT_S) as resp:
                    if resp.status == 200:
                        self.cold_start_ms = (time.monotonic() - t0) * 1000.0
                        return self.cold_start_ms
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}"
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_err = str(exc)
            time.sleep(0.05)
        raise BenchError(
            f"timed out after {self.timeout:.0f}s waiting for {health_url} "
            f"(last: {last_err}); log tail: {self.log_tail()}"
        )

    def log_tail(self, max_bytes: int = 2000) -> str:
        if not self.log_path:
            return ""
        try:
            with open(self.log_path, "rb") as fh:
                data = fh.read()
            text = data[-max_bytes:].decode("utf-8", "replace")
            return " | ".join(line.strip() for line in text.splitlines()[-12:] if line.strip())
        except OSError:
            return ""

    def stop(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            # start_new_session=True makes the child its own process-group
            # leader (pgid == pid); only that group is ever signalled.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if self.log_path:
            try:
                os.unlink(self.log_path)
            except OSError:
                pass
            self.log_path = None


# ---------------------------------------------------------------------------
# Inference measurement
# ---------------------------------------------------------------------------


def stream_completion(port: int, tail_id: str, prompt: str, n_predict: int,
                      timeout: float) -> dict:
    """Send one streaming /completion request and capture timings/TTFT/decode."""
    url = f"http://127.0.0.1:{port}/completion"
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": True,
        "stream": True,
        "seed": 42,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = None
    first_token_at = None
    last_token_at = None
    stream_chunks = 0
    content_parts = []
    final_obj = None

    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    raise BenchError(f"llama-server returned error: {obj['error']}")
                now = time.monotonic()
                content = obj.get("content") or ""
                tokens = obj.get("tokens") or []
                if content or tokens:
                    if first_token_at is None:
                        first_token_at = now
                        ttft_ms = (now - t0) * 1000.0
                    last_token_at = now
                    stream_chunks += 1
                    if content:
                        content_parts.append(content)
                if obj.get("stop") is True or "timings" in obj:
                    final_obj = obj
            t_end = time.monotonic()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        raise BenchError(f"POST /completion failed: HTTP {exc.code} {body}") from None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise BenchError(f"POST /completion failed: {exc}") from None

    timings = final_obj.get("timings") if isinstance(final_obj, dict) else None
    if not isinstance(timings, dict):
        timings = None
    predicted_n = None
    if timings and timings.get("predicted_n") is not None:
        predicted_n = timings.get("predicted_n")
    elif isinstance(final_obj, dict):
        predicted_n = final_obj.get("tokens_predicted")

    tokens_evaluated = final_obj.get("tokens_evaluated") if isinstance(final_obj, dict) else None
    cache_n = timings.get("cache_n") if timings else None
    prompt_n = timings.get("prompt_n") if timings else None
    prompt_total = None
    hit_ratio = None
    if cache_n is not None and prompt_n is not None:
        prompt_total = cache_n + prompt_n
        if prompt_total > 0:
            hit_ratio = cache_n / prompt_total

    server_tps = timings.get("predicted_per_second") if timings else None
    client_tps = None
    if (predicted_n and first_token_at is not None and last_token_at is not None
            and last_token_at > first_token_at and predicted_n > 1):
        # Span from first token to last token covers (predicted_n - 1) intervals.
        client_tps = (predicted_n - 1) / (last_token_at - first_token_at)

    content = "".join(content_parts)
    return {
        "tail_id": tail_id,
        "ttft_ms": round_or_none(ttft_ms),
        "wall_ms": round_or_none((t_end - t0) * 1000.0),
        "stream_token_chunks": stream_chunks,
        "tokens_predicted": predicted_n,
        "tokens_evaluated": tokens_evaluated,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_total_tokens": prompt_total,
        "prefix_cache_hit_ratio": round_or_none(hit_ratio, 4),
        "decode_server_tok_per_s": round_or_none(server_tps),
        "decode_client_tok_per_s": round_or_none(client_tps),
        "timings": timings,
        "content_sha256": sha256_text(content),
        "content_preview": content[:120],
    }


def summarize_runs(cold: dict, steady: list[dict]) -> dict:
    steady_ttft = [r.get("ttft_ms") for r in steady]
    steady_server_tps = [r.get("decode_server_tok_per_s") for r in steady]
    steady_client_tps = [r.get("decode_client_tok_per_s") for r in steady]
    steady_hit = [r.get("prefix_cache_hit_ratio") for r in steady]
    steady_ttft_mean = mean(steady_ttft)
    cold_ttft = cold.get("ttft_ms")
    speedup = None
    if cold_ttft is not None and steady_ttft_mean:
        speedup = cold_ttft / steady_ttft_mean
    return {
        "cold_ttft_ms": cold.get("ttft_ms"),
        "cold_decode_server_tok_per_s": cold.get("decode_server_tok_per_s"),
        "cold_decode_client_tok_per_s": cold.get("decode_client_tok_per_s"),
        "cold_prefix_cache_hit_ratio": cold.get("prefix_cache_hit_ratio"),
        "steady_ttft_ms_mean": round_or_none(steady_ttft_mean),
        "steady_ttft_ms_median": round_or_none(median(steady_ttft)),
        "steady_ttft_ms_min": round_or_none(min(steady_ttft)) if any(steady_ttft) else None,
        "steady_ttft_ms_max": round_or_none(max(steady_ttft)) if any(steady_ttft) else None,
        "steady_decode_server_tok_per_s_mean": round_or_none(mean(steady_server_tps)),
        "steady_decode_server_tok_per_s_median": round_or_none(median(steady_server_tps)),
        "steady_decode_client_tok_per_s_mean": round_or_none(mean(steady_client_tps)),
        "steady_prefix_cache_hit_ratio_mean": round_or_none(mean(steady_hit), 4),
        "steady_prefix_cache_hit_ratio_values": steady_hit,
        "ttft_cold_over_steady_speedup": round_or_none(speedup, 2),
        "steady_ttft_to_cold_ratio": round_or_none(
            steady_ttft_mean / cold_ttft, 4
        ) if (steady_ttft_mean and cold_ttft) else None,
    }


def measure_configuration(cfg: dict, args, prefix: str, tails: list[dict],
                          ref_dir: Path, binary: Path, gpu_info: dict,
                          meminfo: dict) -> dict:
    model_path = Path(args.models_dir) / cfg["model_file"]
    result = {
        "id": cfg["id"],
        "label": cfg["label"],
        "model_path": str(model_path),
        "model_file": cfg["model_file"],
        "device": cfg["device"],
        "n_gpu_layers": cfg["n_gpu_layers"],
        "threads": args.threads,
        "status": "pending",
        "skip_reason": None,
        "port": None,
        "cold_start_ms": None,
        "peak_rss_kb": None,
        "peak_rss_mib": None,
        "runs": {"cold": None, "steady": []},
        "aggregates": None,
        "error": None,
    }

    if not model_path.is_file():
        result["status"] = "skipped"
        result["skip_reason"] = f"model file not found: {model_path}"
        return result

    if cfg["device"] == "gpu":
        reason = gpu_skip_reason(gpu_info)
        if reason:
            result["status"] = "skipped"
            result["skip_reason"] = reason
            return result
    elif cfg["device"] == "cpu":
        reason = cpu_memory_skip_reason(model_path, meminfo)
        if reason:
            result["status"] = "skipped"
            result["skip_reason"] = reason
            return result

    port = pick_free_port("127.0.0.1", args.port_base)
    server = LlamaServer(
        wrapper=binary,
        model_path=model_path,
        port=port,
        ctx_size=args.ctx_size,
        n_gpu_layers=cfg["n_gpu_layers"],
        threads=args.threads,
        timeout=args.timeout,
    )
    peak_rss = 0

    def sample_rss() -> None:
        nonlocal peak_rss
        if server.proc is None:
            return
        vm = read_vm_kb(server.proc.pid, "VmHWM")
        if vm is not None and vm > peak_rss:
            peak_rss = vm

    try:
        cold_start_ms = server.start()
        result["port"] = port
        sample_rss()
        print(
            f"[bench] {cfg['id']}: port={port} cold_start_ms={cold_start_ms:.1f} "
            f"peak_rss_so_far_kb={peak_rss}",
            flush=True,
        )

        cold_prompt = assemble_prompt(prefix, tails[0]["text"])
        cold_run = stream_completion(port, tails[0]["id"], cold_prompt,
                                     args.n_predict, args.timeout)
        sample_rss()
        print(
            f"[bench]   cold  ttft_ms={cold_run['ttft_ms']} "
            f"decode_tok_s={cold_run['decode_server_tok_per_s']} "
            f"cache_hit={cold_run['prefix_cache_hit_ratio']}",
            flush=True,
        )

        steady_runs = []
        for tail in tails[1:]:
            prompt = assemble_prompt(prefix, tail["text"])
            run = stream_completion(port, tail["id"], prompt, args.n_predict, args.timeout)
            steady_runs.append(run)
            sample_rss()
            print(
                f"[bench]   steady[{tail['id']}] ttft_ms={run['ttft_ms']} "
                f"decode_tok_s={run['decode_server_tok_per_s']} "
                f"cache_hit={run['prefix_cache_hit_ratio']}"
                f" (cache_n={run['cache_n']}, prompt_n={run['prompt_n']})",
                flush=True,
            )

        result["cold_start_ms"] = round_or_none(cold_start_ms)
        result["runs"] = {"cold": cold_run, "steady": steady_runs}
        result["aggregates"] = summarize_runs(cold_run, steady_runs)
        result["status"] = "measured"
    except BenchError as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        print(f"[bench] {cfg['id']}: ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        sample_rss()
        result["peak_rss_kb"] = peak_rss or None
        result["peak_rss_mib"] = round(peak_rss / 1024.0, 2) if peak_rss else None
        server.stop()
    return result


# ---------------------------------------------------------------------------
# Self-check (offline, never spawns a server)
# ---------------------------------------------------------------------------


def run_self_check(args) -> int:
    ref_dir = Path(args.ref_dir)
    binary = Path(args.binary) if args.binary else ref_dir / LLAMA_SERVER_WRAPPER_REL
    models_dir = Path(args.models_dir) if args.models_dir else ref_dir / "models"
    statuses = []  # (status, name, detail)

    def rec(ok: bool, name: str, detail: str, warn_only: bool = False) -> None:
        status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
        statuses.append((status, name, detail))

    # 1. Prompt assets + invariants
    try:
        prefix, tails = load_prompt_assets()
        rec(True, "fixed_prefix", f"loaded {len(prefix.encode('utf-8'))} bytes, "
            f"sha256={sha256_text(prefix)[:16]}...")
        est_tokens = max(1, round(len(prefix) / 4))
        lo, hi = PREFIX_EST_TOKEN_RANGE
        rec(lo <= est_tokens <= hi, "fixed_prefix length",
            f"estimated_tokens={est_tokens} (chars/4), expected {lo}-{hi}")
        rec(True, "variable_tails", f"{len(tails)} deterministic unique tails: "
            + ", ".join(t["id"] for t in tails))

        # Determinism: reload and compare hashes / assembled prompts.
        prefix2, tails2 = load_prompt_assets()
        stable_prefix = prefix == prefix2
        stable_tails = tails == tails2
        assembled_a = [assemble_prompt(prefix, t["text"]) for t in tails]
        assembled_b = [assemble_prompt(prefix2, t["text"]) for t in tails2]
        stable_assembled = all(a.startswith(prefix) for a in assembled_a) and assembled_a == assembled_b
        rec(stable_prefix and stable_tails and stable_assembled,
            "prompt determinism",
            "prefix/tails/assembled prompts byte-identical across reload")
        shared_prefix_bytes = len(prefix.encode("utf-8"))
        rec(shared_prefix_bytes > 0 and all(a.startswith(prefix) for a in assembled_a),
            "shared prefix",
            f"{shared_prefix_bytes} byte prefix is a common prefix of all 4 prompts")
    except BenchError as exc:
        rec(False, "prompt assets", str(exc))
        prefix = tails = None

    # 2. Configuration table validity
    ids = [c["id"] for c in CONFIGURATIONS]
    devices_ok = all(c["device"] in ("cpu", "gpu") for c in CONFIGURATIONS)
    rec(len(ids) == len(set(ids)) and len(ids) == 3 and devices_ok,
        "configurations", f"{len(ids)} configs: " + ", ".join(ids))

    # 3. Reference binary presence + offline footprint summary
    if binary.is_file():
        real_binary = resolve_real_binary(binary, ref_dir)
        rec(real_binary.is_file() and os.access(real_binary, os.X_OK),
            "reference binary",
            f"wrapper={binary} real={real_binary} "
            f"bytes={real_binary.stat().st_size if real_binary.is_file() else 'n/a'}")
        if real_binary.is_file():
            try:
                fp = measure_footprint(binary, ref_dir)
                rec(True, "footprint scan (offline)",
                    f"binary={fp['binary']['mib']} MiB, "
                    f"ldd_so={fp['ldd_loaded_shared_libraries']['library_count']} files/"
                    f"{fp['ldd_loaded_shared_libraries']['total_mib']} MiB, "
                    f"llama_b12284_so={fp['llama_b12284_folder_so']['so_file_count']} files/"
                    f"{fp['llama_b12284_folder_so']['total_mib']} MiB, "
                    f"cudart_so={fp['cudart_folder_so']['so_file_count']} files/"
                    f"{fp['cudart_folder_so']['total_mib']} MiB")
            except (BenchError, OSError, subprocess.SubprocessError) as exc:
                rec(False, "footprint scan (offline)", f"ldd failed: {exc}", warn_only=True)
    else:
        rec(False, "reference binary", f"not found: {binary}", warn_only=True)

    # 4. Model files (informational; missing models are skipped at runtime)
    if tails is not None:
        for cfg in CONFIGURATIONS:
            model_path = models_dir / cfg["model_file"]
            if model_path.is_file():
                size_mib = model_path.stat().st_size / (1024 * 1024)
                rec(True, f"model {cfg['id']}", f"{model_path} ({size_mib:.1f} MiB)")
            else:
                rec(False, f"model {cfg['id']}", f"missing: {model_path}", warn_only=True)

    # 5. Port planning (probe only, does not bind or keep sockets)
    try:
        port = pick_free_port("127.0.0.1", args.port_base)
        rec(True, "port planning", f"first free loopback port from {args.port_base}: {port}")
    except BenchError as exc:
        rec(False, "port planning", str(exc), warn_only=True)

    # 6. GPU occupancy detection (read-only)
    gpu_info = detect_gpu()
    if gpu_info.get("available"):
        occ = gpu_info.get("occupied_by") or []
        detail = (
            f"{gpu_info['name']} total={gpu_info['memory_total_mib']} MiB "
            f"used={gpu_info['memory_used_mib']} MiB free={gpu_info['memory_free_mib']} MiB "
            f"occupied_by={len(occ)} process(es)"
        )
        if occ:
            detail += "; gpu_skipped_reason=" + gpu_skip_reason(gpu_info)
        rec(True, "gpu probe", detail)
    else:
        rec(False, "gpu probe", f"unavailable: {gpu_info.get('error')}", warn_only=True)

    # 7. JSON serializability of the result envelope
    try:
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "self_check": True,
            "settings": {"ctx_size": args.ctx_size, "n_predict": args.n_predict,
                         "temperature": 0.0, "threads": args.threads},
        }
        json.loads(json.dumps(envelope))
        rec(True, "json envelope", f"schema_version={SCHEMA_VERSION}")
    except (TypeError, ValueError) as exc:
        rec(False, "json envelope", str(exc))

    for status, name, detail in statuses:
        print(f"[{status}] {name}: {detail}")
    failures = sum(1 for s, _, _ in statuses if s == "FAIL")
    warnings = sum(1 for s, _, _ in statuses if s == "WARN")
    outcome = "PASS" if failures == 0 else "FAIL"
    print(f"self-check: {outcome} ({len(statuses)} checks, {warnings} warnings, {failures} failures)")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Main benchmark flow
# ---------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0 baseline benchmark harness for llama-server (stdlib only)."
    )
    parser.add_argument("--self-check", action="store_true",
                        help="run offline harness checks without spawning a server")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output JSON path (default: {DEFAULT_OUT})")
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR,
                        help="reference light-reasoning directory (read-only)")
    parser.add_argument("--binary", type=Path, default=None,
                        help="llama-server wrapper (default: <ref-dir>/bin/llama-server)")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="model directory (default: <ref-dir>/models)")
    parser.add_argument("--only", default="",
                        help="comma-separated configuration ids to run")
    parser.add_argument("--port-base", type=int, default=18081,
                        help="first high loopback port to scan for a free port")
    parser.add_argument("--threads", type=int, default=8,
                        help="CPU thread count passed to llama-server (-t)")
    parser.add_argument("--ctx-size", type=int, default=4096,
                        help="context size passed to llama-server (-c)")
    parser.add_argument("--n-predict", type=int, default=128,
                        help="tokens to generate per request")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="seconds allowed for cold start and each request")
    args = parser.parse_args(argv)
    for name in ("threads", "ctx_size", "n_predict"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_check:
        try:
            return run_self_check(args)
        except BenchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    ref_dir = Path(args.ref_dir)
    binary = Path(args.binary) if args.binary else ref_dir / LLAMA_SERVER_WRAPPER_REL
    args.models_dir = Path(args.models_dir) if args.models_dir else ref_dir / "models"

    try:
        prefix, tails = load_prompt_assets()
        if not binary.is_file():
            raise BenchError(f"reference llama-server wrapper not found: {binary}")
        selected = CONFIGURATIONS
        if args.only.strip():
            wanted = [x.strip() for x in args.only.split(",") if x.strip()]
            known = {c["id"] for c in CONFIGURATIONS}
            unknown = [x for x in wanted if x not in known]
            if unknown:
                raise BenchError(
                    f"unknown configuration id(s): {', '.join(unknown)} "
                    f"(known: {', '.join(sorted(known))})"
                )
            selected = tuple(c for c in CONFIGURATIONS if c["id"] in wanted)

        footprint = measure_footprint(binary, ref_dir)
        gpu_info = detect_gpu()
        meminfo = read_meminfo_kb()
        toolchain, hardware = collect_environment(ref_dir, binary, gpu_info)
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"error: cannot inspect reference environment: {exc}", file=sys.stderr)
        return 2

    gpu_reason = gpu_skip_reason(gpu_info)
    if any(c["device"] == "gpu" for c in selected):
        if gpu_reason:
            print(f"[bench] gpu_skipped_reason: {gpu_reason}", flush=True)
        else:
            print(f"[bench] gpu available: {gpu_info.get('name')} "
                  f"({gpu_info.get('memory_free_mib')} MiB free)", flush=True)

    results = []
    for cfg in selected:
        res = measure_configuration(cfg, args, prefix, tails, ref_dir, binary,
                                    gpu_info, meminfo)
        if res["status"] == "skipped":
            print(f"[bench] {cfg['id']}: skipped: {res['skip_reason']}", flush=True)
        elif res["status"] == "measured":
            print(f"[bench] {cfg['id']}: measured peak_rss_kb={res['peak_rss_kb']} "
                  f"cold_start_ms={res['cold_start_ms']}", flush=True)
        results.append(res)

    measured = [r for r in results if r["status"] == "measured"]
    errors = [r for r in results if r["status"] == "error"]
    document = {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase0-llama.cpp-reference",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "reference": {
            "ref_dir": str(ref_dir),
            "binary_wrapper": str(binary),
            "build": LLAMA_BUILD_DIR,
            "footprint": footprint,
        },
        "toolchain": toolchain,
        "hardware": hardware,
        "prompts": prompt_metadata(prefix, tails),
        "settings": {
            "ctx_size": args.ctx_size,
            "n_predict": args.n_predict,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": True,
            "stream": True,
            "threads": args.threads,
            "parallel_slots": 1,
            "warmup": False,
            "port_base": args.port_base,
            "cold_tail": tails[0]["id"],
            "steady_tails": [t["id"] for t in tails[1:]],
        },
        "gpu_skipped_reason": gpu_reason,
        "configurations": results,
        "summary": {
            "configurations_total": len(results),
            "configurations_measured": [r["id"] for r in measured],
            "configurations_skipped": [
                {"id": r["id"], "reason": r["skip_reason"]}
                for r in results if r["status"] == "skipped"
            ],
            "configurations_error": [
                {"id": r["id"], "error": r["error"]} for r in errors
            ],
        },
    }

    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write benchmark output {args.out}: {exc}", file=sys.stderr)
        return 2
    print(f"[bench] wrote {args.out}", flush=True)

    if not measured:
        print("error: no configuration could be measured", file=sys.stderr)
        return 1
    if errors:
        print(
            f"error: {len(errors)} configuration(s) failed: "
            + ", ".join(r["id"] for r in errors),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        sys.exit(130)
