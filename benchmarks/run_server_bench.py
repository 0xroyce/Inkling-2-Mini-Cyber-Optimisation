#!/usr/bin/env python3
"""Start llama-server with specific flags, run bench_api.py, and stop llama-server cleanly."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(
    Path.home()
    / ".lmstudio/models/sergiogmn/Inkling-2-Mini-Cyber-GGUF/Inkling-2-Mini-Cyber-AP-Q3_K_XL.gguf"
)


def wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    url = base_url.rstrip("/") + "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a llama-server configuration.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--suite", default="quick")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--notes", default="")
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    extra = [a for a in args.server_args if a != "--"]
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.name}.server.log"

    cmd = [
        "llama-server",
        "-m",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        *extra,
    ]
    print(f"Starting: {' '.join(cmd)}", flush=True)
    base_url = f"http://127.0.0.1:{args.port}"

    with log_path.open("w") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            wait_for_health(base_url, proc)
            print("Server healthy! Running bench_api.py...", flush=True)
            bench_cmd = [
                sys.executable,
                str(ROOT / "benchmarks/bench_api.py"),
                "--name",
                args.name,
                "--base-url",
                base_url,
                "--endpoint",
                "/v1/chat/completions",
                "--suite",
                args.suite,
                "--repeats",
                str(args.repeats),
                "--notes",
                args.notes or " ".join(extra),
            ]
            rc = subprocess.call(bench_cmd)
            return rc
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            print(f"Stopped llama-server (logs: {log_path})", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
