#!/usr/bin/env python3
"""Sweep DSpark speculative decoding draft lengths on Inkling-2-Mini-Cyber and run full suite on winner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRAFT_MODEL = str(ROOT / "models/dspark-Inkling-2-Mini-Q8_0.gguf")


def run_cfg(name: str, suite: str, repeats: int, notes: str, extra_args: list[str]) -> dict | None:
    cmd = [
        sys.executable,
        str(ROOT / "benchmarks/run_server_bench.py"),
        "--name",
        name,
        "--suite",
        suite,
        "--repeats",
        str(repeats),
        "--notes",
        notes,
        "--",
        "-fa",
        "on",
        "-ngl",
        "99",
        "-c",
        "8192",
        "-np",
        "1",
        "--jinja",
        "--cache-reuse",
        "256",
        *extra_args,
    ]
    print(f"\n>>> Running {name} <<<", flush=True)
    rc = subprocess.call(cmd)
    out_file = Path("results") / f"{name}.json"
    if rc != 0 or not out_file.exists():
        print(f"  FAILED (rc={rc})", flush=True)
        return None
    return json.loads(out_file.read_text())


def main() -> int:
    # 1. Quick sweep of draft lengths on decode_only
    candidates = [2, 3, 4, 6]
    best_n = None
    best_tps = -1.0
    sweep_summary = []

    for n_max in candidates:
        res = run_cfg(
            name=f"04a_dspark_n{n_max}_decode",
            suite="decode_only",
            repeats=2,
            notes=f"DSpark Q8_0 speculative decoding (draft-dspark, n_max={n_max})",
            extra_args=[
                "-md",
                DRAFT_MODEL,
                "-ngld",
                "99",
                "--spec-type",
                "draft-dspark",
                "--spec-draft-n-max",
                str(n_max),
            ],
        )
        if not res:
            continue
        row = res["summary"][0]
        tps = row["mean_decode_tps"]
        acc = row.get("draft_accept_pct")
        sweep_summary.append((n_max, tps, acc))
        print(f"  => n_max={n_max}: decode={tps:.2f} tok/s, accept={acc}%", flush=True)
        if tps > best_tps:
            best_tps = tps
            best_n = n_max

    print("\n=== DSpark n_max Sweep ===")
    for n_max, tps, acc in sweep_summary:
        print(f"  n_max={n_max}: {tps:.2f} tok/s (accept={acc}%)")

    if best_n is None:
        print("No DSpark config succeeded!")
        return 1

    print(f"\nWinner: n_max={best_n} ({best_tps:.2f} tok/s). Running full 'quick' suite...", flush=True)
    run_cfg(
        name=f"04_llama_server_dspark_n{best_n}",
        suite="quick",
        repeats=2,
        notes=f"llama-server 1.1.0 + DSpark Q8_0 (draft-dspark, n_max={best_n}, -fa on -np 1 -c 8192)",
        extra_args=[
            "-md",
            DRAFT_MODEL,
            "-ngld",
            "99",
            "--spec-type",
            "draft-dspark",
            "--spec-draft-n-max",
            str(best_n),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
