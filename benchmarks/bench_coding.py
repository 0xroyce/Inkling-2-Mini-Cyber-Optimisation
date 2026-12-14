#!/usr/bin/env python3
"""Measure new text, a one-line file edit, or follow-up questions about a file."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from bench_api import SUITES, detect_model, stream_chat_completion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clients.client_example import direct_answer_options, file_prompt


LOOKUPS = [
    ("Which command-line flag removes vision weights? Return only the flag.", "--strip-vision"),
    ("What is the default worker count of _quant4_mse? Return only the number.", "10"),
    ("Which file holds the sidecar MTP tensors? Return only the filename.", "mtp.safetensors"),
    ("What is the default group size in _mse_quant4_chunk? Return only the number.", "64"),
]


def run(url, model, case, prompt, limit, *, expected=None):
    trial = stream_chat_completion(
        url, model, [{"role": "user", "content": prompt}], limit,
        extra_body=direct_answer_options(model) if expected is not None else None,
        include_content=True,
    )
    row = {"case": case, **{key: trial[key] for key in (
        "prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason",
        "ttft_s", "first_content_s", "total_s", "server_decode_tps",
        "content_chars", "reasoning_chars", "content_sha256", "reasoning_sha256",
    )}}
    if expected is not None:
        text = trial["content"]
        if case == "rewrite":
            # Accept a missing final LF, but no other change to the Python source.
            match = text in (expected, expected.removesuffix("\n"))
            row["final_newline"] = text.endswith("\n")
        else:
            match = text.strip() == expected
            row["answer"] = text
        row["correct"] = trial["finish_reason"] == "stop" and match
    print(case, f"{row['total_s']}s", f"cached={row['cached_tokens']}",
          f"decode={row['server_decode_tps']}", f"correct={row.get('correct', 'ungraded')}", flush=True)
    return row


def lookups(url, model):
    path = ROOT / "scripts/fix_oq4e_mtp_pack.py"
    source = f"Source file ({path.name})\n\n{path.read_text(encoding='utf-8')}"
    rows = []
    for order in ["question_first", "file_first"]:
        for i, (question, answer) in enumerate(LOOKUPS):
            prompt = (file_prompt(path, question) if order == "file_first"
                      else f"Question: {question}\n\n{source}")
            row = run(url, model, order, prompt, 64, expected=answer)
            rows.append({**row, "question": i + 1})
    return rows


def decode(url, model, repeats):
    src = (ROOT / "benchmarks/run_mtplx_bench.py").read_text(encoding="utf-8")
    if src.count("8096") != 1:
        raise ValueError("Edit fixture needs one occurrence of the default port")
    prompt = ("Change the default port from 8096 to 8765 in this script. Return the entire "
              "updated file verbatim including the shebang. No markdown or commentary.\n\n" + src)
    rows = []
    for _ in range(repeats):
        for case in SUITES["quick"][:2]:
            rows.append(run(url, model, case["name"], case["messages"][0]["content"], case["max_tokens"]))
    for _ in range(repeats):
        rows.append(run(url, model, "rewrite", prompt, 1400, expected=src.replace("8096", "8765")))
    return rows


def summarize(rows):
    summary = {}
    for case in dict.fromkeys(r["case"] for r in rows):
        trials = [r for r in rows if r["case"] == case]
        stats = {"total_s": round(sum(r["total_s"] for r in trials), 4)}
        if "correct" in trials[0]:
            stats.update(correct=sum(t["correct"] for t in trials), attempts=len(trials))
        if "question" in trials[0]:
            stats["followup_s"] = round(sum(t["total_s"] for t in trials[1:]), 4)
        elif all(t["server_decode_tps"] is not None for t in trials):
            stats["mean_decode_tps"] = round(statistics.mean(t["server_decode_tps"] for t in trials), 2)
        summary[case] = stats
    if "file_first" in summary:
        if any(r["cached_tokens"] != 0 for r in rows if r["question"] == 1):
            summary["warning"] = "Could not verify two cold starts. Restart with SSD caching off."
            return summary
        for metric in ("total_s", "followup_s"):
            compared = [r for r in rows if metric == "total_s" or r["question"] > 1]
            if summary["file_first"][metric] > 0 and all(r["correct"] for r in compared):
                summary[metric.removesuffix("_s") + "_speedup"] = round(
                    summary["question_first"][metric] / summary["file_first"][metric], 2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--suite", choices=["lookup", "decode"], required=True)
    parser.add_argument("--repeats", type=int, default=2, help="Trials per decode prompt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    url = args.base_url
    model = detect_model(url)
    stream_chat_completion(url, model, [{"role": "user", "content": "Write a haiku about rain."}], 64)
    rows = lookups(url, model) if args.suite == "lookup" else decode(url, model, args.repeats)
    result = {"model": model, "suite": args.suite, "temperature": 0, "seed": 42,
              "graded_request_options": direct_answer_options(model),
              "summary": summarize(rows), "trials": rows}
    print(json.dumps(result["summary"], indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
