#!/usr/bin/env python3
"""Start mtplx serve with given flags, run bench_api.py, and stop cleanly."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MTPLX = str(ROOT / ".venv/bin/mtplx")
DEFAULT_MODEL = str(ROOT / "models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed")


def wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    url = base_url.rstrip("/") + "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"mtplx serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"mtplx serve did not become healthy within {timeout_s}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark mtplx serve configuration.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--suite", default="quick")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--notes", default="")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE env overrides")
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    extra = [a for a in args.server_args if a != "--"]
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.name}.server.log"

    env = dict(os.environ)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = [
        MTPLX,
        "serve",
        "--model",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--no-auth",
        "--no-stats-footer",
        "--yes",
        *extra,
    ]
    print(f"Starting: {' '.join(cmd)}", flush=True)
    base_url = f"http://127.0.0.1:{args.port}"

    with log_path.open("w") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        try:
            wait_for_health(base_url, proc)
            print("mtplx healthy! Running bench_api.py...", flush=True)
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
            return subprocess.call(bench_cmd)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            print(f"Stopped mtplx (logs: {log_path})", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
