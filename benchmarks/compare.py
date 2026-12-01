#!/usr/bin/env python3
"""Compare saved benchmark JSON runs in results/ side by side."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load_runs(paths: list[Path]) -> list[dict]:
    return [json.loads(p.read_text()) for p in paths]


def cold_ttft(row: dict) -> float:
    if row.get("cold_ttft_s") is not None:
        return float(row["cold_ttft_s"])
    return float(row["trials"][0]["ttft_s"])


def cold_pp(row: dict) -> float | None:
    if row.get("cold_prompt_tps") is not None:
        return float(row["cold_prompt_tps"])
    p_tok = row.get("prompt_tokens")
    ct = cold_ttft(row)
    return round(p_tok / ct, 1) if (p_tok and ct > 0) else None


def main() -> int:
    results_dir = Path("results")
    if len(sys.argv) > 1:
        paths = [Path(a) for a in sys.argv[1:]]
    else:
        paths = sorted(results_dir.glob("*.json"))

    if not paths:
        print("No benchmark results found in results/")
        return 1

    runs = load_runs(paths)
    base = runs[0]
    base_by_case = {r["case"]: r for r in base["summary"]}

    cases = [r["case"] for r in base["summary"]]
    print(f"Baseline: {base['name']} — {base.get('notes', '')}\n")

    for case in cases:
        print(f"### Case: `{case}`")
        print(
            f"| {'Run':<32} | {'Cold TTFT':>9} | {'TTFT vs Base':>12} | "
            f"{'Cold PP t/s':>11} | {'Decode t/s':>10} | {'Dec vs Base':>11} |"
        )
        print(f"|{'-' * 34}|{'-' * 11}|{'-' * 14}|{'-' * 13}|{'-' * 12}|{'-' * 13}|")
        b_row = base_by_case[case]
        b_dec = b_row["mean_decode_tps"]
        b_ttft = cold_ttft(b_row)
        for run in runs:
            row = next((r for r in run["summary"] if r["case"] == case), None)
            if not row:
                continue
            ct = cold_ttft(row)
            pp = cold_pp(row)
            pp_s = f"{pp:.1f}" if pp else "-"
            dec = row["mean_decode_tps"]
            dec_delta = ((dec - b_dec) / b_dec * 100.0) if b_dec else 0.0
            ttft_speedup = (b_ttft / ct) if ct > 0 else 0.0
            dec_s = "baseline" if run is base else f"{dec_delta:+.1f}%"
            ttft_s = "baseline" if run is base else f"{ttft_speedup:.2f}x"
            print(
                f"| {run['name']:<32} | {ct:>8.2f}s | {ttft_s:>12} | "
                f"{pp_s:>11} | {dec:>10.2f} | {dec_s:>11} |"
            )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
