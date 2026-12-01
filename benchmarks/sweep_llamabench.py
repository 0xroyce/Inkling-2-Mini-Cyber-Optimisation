#!/usr/bin/env python3
"""
Systematic llama-bench (llama.cpp 1.1.0+) parameter sweep for Inkling-2-Mini-Cyber GGUF on Apple Silicon.
Measures Prefill (pp512, pp2048), Decode (tg128), and Depth-4096 Decode across:
  - Flash Attention (off vs on)
  - KV Cache quantization (f16, q8_0, q4_0)
  - Batch / ubatch sizes (512, 1024, 2048)
  - Load mode (mmap vs none vs mlock)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MODEL = str(
    Path.home()
    / ".lmstudio/models/sergiogmn/Inkling-2-Mini-Cyber-GGUF/Inkling-2-Mini-Cyber-AP-Q3_K_XL.gguf"
)


def run_bench_cmd(model: str, extra_args: list[str], reps: int = 2) -> tuple[list[dict[str, Any]], str]:
    cmd = [
        "llama-bench",
        "-m",
        model,
        "-r",
        str(reps),
        "-o",
        "json",
        *extra_args,
    ]
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"  ERROR (exit {proc.returncode}):\n{proc.stderr[-1500:]}", file=sys.stderr)
        return [], proc.stderr
    try:
        return json.loads(proc.stdout), proc.stderr
    except json.JSONDecodeError:
        print(f"  JSON parse failed.\nstdout: {proc.stdout[:500]}\nstderr: {proc.stderr[-800:]}", file=sys.stderr)
        return [], proc.stderr


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        n_prompt = r.get("n_prompt", 0)
        n_gen = r.get("n_gen", 0)
        n_depth = r.get("n_depth", 0)
        label = (
            f"pp{n_prompt}" if n_prompt and not n_gen else
            f"tg{n_gen}" if n_gen and not n_prompt else
            f"pp{n_prompt}+tg{n_gen}"
        )
        if n_depth:
            label += f"@d{n_depth}"
        out[label] = {
            "avg_ts": round(float(r.get("avg_ts", 0.0)), 2),
            "stddev_ts": round(float(r.get("stddev_ts", 0.0)), 2),
            "n_batch": r.get("n_batch"),
            "n_ubatch": r.get("n_ubatch"),
            "flash_attn": r.get("flash_attn"),
            "type_k": r.get("type_k"),
            "type_v": r.get("type_v"),
            "load_mode": r.get("load_mode"),
            "n_threads": r.get("n_threads"),
            "build_commit": r.get("build_commit"),
            "build_number": r.get("build_number"),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run llama-bench parameter sweep.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--out", default="results/02_llamabench_sweep.json")
    args = parser.parse_args()

    configs: list[tuple[str, list[str]]] = [
        # 1. Baseline without Flash Attention (f16 KV)
        ("fa_off_kv_f16", ["-p", "512,2048", "-n", "128", "-fa", "off"]),
        # 2. Flash Attention ON (f16 KV)
        ("fa_on_kv_f16", ["-p", "512,2048", "-n", "128", "-fa", "on"]),
        # 3. Flash Attention ON + KV cache q8_0
        ("fa_on_kv_q8_0", ["-p", "512,2048", "-n", "128", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]),
        # 4. Flash Attention ON + KV cache q4_0
        ("fa_on_kv_q4_0", ["-p", "512,2048", "-n", "128", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"]),
        # 5. Micro-batch sweep for Metal prefill throughput
        ("fa_on_kv_q8_ub1024", ["-p", "512,2048", "-n", "128", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "2048", "-ub", "1024"]),
        ("fa_on_kv_q8_ub2048", ["-p", "512,2048", "-n", "128", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "2048", "-ub", "2048"]),
        # 6. Load mode comparison (none = read directly without mmap)
        ("fa_on_kv_q8_lm_none", ["-p", "512,2048", "-n", "128", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none"]),
        # 7. Depth-4096 decode comparison (where KV-cache bandwidth & FA really matter!)
        ("d4096_fa_off_f16", ["-p", "0", "-n", "128", "-d", "4096", "-fa", "off"]),
        ("d4096_fa_on_f16", ["-p", "0", "-n", "128", "-d", "4096", "-fa", "on"]),
        ("d4096_fa_on_q8_0", ["-p", "0", "-n", "128", "-d", "4096", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]),
        ("d4096_fa_on_q4_0", ["-p", "0", "-n", "128", "-d", "4096", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"]),
    ]

    all_results: list[dict[str, Any]] = []
    for name, flags in configs:
        print(f"\n=== Config: {name} ===", flush=True)
        rows, stderr = run_bench_cmd(args.model, flags, reps=args.reps)
        summary = summarize_rows(rows)
        for k, v in summary.items():
            print(f"  {k:<16}: {v['avg_ts']:>7.2f} ± {v['stddev_ts']:<5.2f} tok/s", flush=True)
        all_results.append({
            "name": name,
            "flags": flags,
            "summary": summary,
            "raw": rows,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": args.model,
                "reps": args.reps,
                "configs": all_results,
            },
            indent=2,
        )
    )
    print(f"\nSaved sweep results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
