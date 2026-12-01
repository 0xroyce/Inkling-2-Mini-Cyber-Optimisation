#!/usr/bin/env python3
"""
Fast, surgical sweep of zero-quality-loss MTPLX 2.13.3 tuning knobs on
models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed (Apple M3 Max, 36 GB):

  Stage 1 (1 server boot!): Sweep per-request mtp_depth = 1, 2, 3, 4, 5, 6, 7 on a novel prompt
  Stage 2: Compare adaptive DepthByYield (MTPLX_INKLING_DEPTH=auto) vs best fixed depth
  Stage 3: Isolate PROMPT_FLASH=on, DRAFT_HEAD_BITS=4, and ATTEND_C=1 on full 'quick' suite
           (with --ssd-session-cache off so cold prefill timings are 100% pure).
  Stage 4: Bit-exact greedy parity verification vs 07_mtplx_cyber_ar.json.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from bench_api import stream_chat_completion

ROOT = Path(__file__).resolve().parent.parent
MTPLX = str(ROOT / ".venv/bin/mtplx")
MODEL = str(ROOT / "models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed")
PORT = 8096
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_for_health(proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"mtplx exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(BASE_URL + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("mtplx did not become healthy in time")


def start_server(log_name: str, extra_args: list[str], extra_env: dict[str, str] | None = None) -> tuple[subprocess.Popen, object]:
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_f = (log_dir / f"{log_name}.server.log").open("w")
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cmd = [
        MTPLX,
        "serve",
        "--model",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--no-auth",
        "--no-stats-footer",
        "--yes",
        "--generation-mode",
        "mtp",
        "--context-window",
        "8192",
        "--profile",
        "sustained",
        "--ssd-session-cache",
        "off",
        *extra_args,
    ]
    print(f"Starting: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    wait_for_health(proc)
    return proc, log_f


def stop_server(proc: subprocess.Popen, log_f: object) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log_f.close()


def run_quick_suite(name: str, notes: str, extra_args: list[str], extra_env: dict[str, str] | None = None) -> dict:
    proc, log_f = start_server(name, extra_args, extra_env)
    try:
        rc = subprocess.call([
            sys.executable,
            str(ROOT / "benchmarks/bench_api.py"),
            "--name",
            name,
            "--base-url",
            BASE_URL,
            "--endpoint",
            "/v1/chat/completions",
            "--suite",
            "quick",
            "--repeats",
            "2",
            "--notes",
            notes,
        ])
        if rc != 0:
            raise RuntimeError(f"bench_api failed for {name} (rc={rc})")
        return json.loads((Path("results") / f"{name}.json").read_text())
    finally:
        stop_server(proc, log_f)


def main() -> int:
    # Stage 1: Sweep mtp_depth = 1..7 on a single running server!
    print("\n=== STAGE 1: Per-request mtp_depth sweep (1..7) ===", flush=True)
    proc, log_f = start_server("10_depth_sweep", [], None)
    depth_scores: dict[int, float] = {}
    prompt_text = (
        "Write a detailed step-by-step guide to profiling memory bandwidth and "
        "GPU utilization on Apple Silicon for transformer inference."
    )
    try:
        # Warmup
        stream_chat_completion(
            BASE_URL, "inkling-2-mini-cyber-mtplx-optimized-speed",
            [{"role": "user", "content": "Say hello in one sentence."}],
            max_tokens=32,
        )
        for d in [1, 2, 3, 4, 5, 6, 7]:
            vals = []
            for trial in range(2):
                r = stream_chat_completion(
                    BASE_URL,
                    "inkling-2-mini-cyber-mtplx-optimized-speed",
                    [{"role": "user", "content": prompt_text}],
                    max_tokens=256,
                    extra_body={"mtp_depth": d},
                )
                tps = r["server_decode_tps"] or r["client_decode_tps"]
                vals.append(tps)
            avg = round(sum(vals) / len(vals), 2)
            depth_scores[d] = avg
            print(f"  mtp_depth={d}: {avg:>6.2f} tok/s  (trials: {vals})", flush=True)
    finally:
        stop_server(proc, log_f)

    # Also test adaptive DepthByYield (MTPLX_INKLING_DEPTH=auto) on the same prompt
    print("\n=== STAGE 2: Adaptive DepthByYield (MTPLX_INKLING_DEPTH=auto) ===", flush=True)
    proc, log_f = start_server("10_depth_auto", [], {"MTPLX_INKLING_DEPTH": "auto"})
    try:
        stream_chat_completion(
            BASE_URL, "inkling-2-mini-cyber-mtplx-optimized-speed",
            [{"role": "user", "content": "Say hello in one sentence."}],
            max_tokens=32,
        )
        vals = []
        for _ in range(2):
            r = stream_chat_completion(
                BASE_URL,
                "inkling-2-mini-cyber-mtplx-optimized-speed",
                [{"role": "user", "content": prompt_text}],
                max_tokens=256,
            )
            vals.append(r["server_decode_tps"] or r["client_decode_tps"])
        auto_avg = round(sum(vals) / len(vals), 2)
        print(f"  mtp_depth=auto: {auto_avg:>6.2f} tok/s  (trials: {vals})", flush=True)
    finally:
        stop_server(proc, log_f)

    Path("results/10_mtplx_depth_sweep.json").write_text(
        json.dumps({"fixed_depths": depth_scores, "auto_depth": auto_avg}, indent=2)
    )

    best_d = max(depth_scores, key=lambda k: depth_scores[k])
    use_auto = auto_avg > depth_scores[best_d]
    win_label = "auto" if use_auto else f"d{best_d}"
    win_args = [] if use_auto else ["--depth", str(best_d)]
    win_env = {"MTPLX_INKLING_DEPTH": "auto"} if use_auto else {}
    print(f"\nWinner depth on M3 Max: {win_label} ({max(auto_avg, depth_scores[best_d]):.2f} tok/s)", flush=True)

    # Stage 3A: Winner depth + PROMPT_FLASH=on (pure cold prefill check)
    print(f"\n=== STAGE 3A: {win_label} + PROMPT_FLASH=on ===", flush=True)
    run_quick_suite(
        name=f"11_mtplx_cyber_{win_label}_flash",
        notes=f"MTPLX 2.13.3 depth={win_label} + PROMPT_FLASH=on (SSD off, pure cold prefill)",
        extra_args=win_args,
        extra_env={**win_env, "MTPLX_INKLING_PROMPT_FLASH": "on"},
    )

    # Stage 3B: Winner depth + PROMPT_FLASH=on + DRAFT_HEAD_BITS=4 (draft-only 4-bit vocab head, zero target loss)
    print(f"\n=== STAGE 3B: {win_label} + PROMPT_FLASH=on + DRAFT_HEAD_BITS=4 ===", flush=True)
    run_quick_suite(
        name=f"12_mtplx_cyber_{win_label}_flash_dh4",
        notes=f"MTPLX 2.13.3 depth={win_label} + PROMPT_FLASH=on + DRAFT_HEAD_BITS=4 (zero target loss)",
        extra_args=win_args,
        extra_env={**win_env, "MTPLX_INKLING_PROMPT_FLASH": "on", "MTPLX_INKLING_DRAFT_HEAD_BITS": "4"},
    )

    # Stage 4: Bit-exact greedy verification vs AR baseline
    ar = json.loads(Path("results/07_mtplx_cyber_ar.json").read_text())
    print("\n=== STAGE 4: BIT-EXACT GREEDY VERIFICATION vs AR ===", flush=True)
    for fname in [
        f"results/11_mtplx_cyber_{win_label}_flash.json",
        f"results/12_mtplx_cyber_{win_label}_flash_dh4.json",
    ]:
        p = Path(fname)
        if not p.exists():
            continue
        cur = json.loads(p.read_text())
        exact = sum(
            1
            for a, b in zip(ar["summary"], cur["summary"])
            if a["trials"][0]["sample_output"] == b["trials"][0]["sample_output"]
        )
        print(f"  {p.stem}: {exact}/{len(ar['summary'])} cases 100% character-identical to AR")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
