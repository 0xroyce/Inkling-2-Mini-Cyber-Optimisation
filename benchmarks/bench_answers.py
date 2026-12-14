#!/usr/bin/env python3
"""Compare the API enable_thinking flag alone on short, graded answers."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from bench_api import detect_model, stream_chat_completion


# Short tasks with unambiguous outputs. Never execute generated code.
CASES = {
    "python_slice": (
        "What does this Python 3 code print? Reply with only the printed text.\n"
        "names = ['map', 'filter', 'zip', 'sorted', 'range']\n"
        "print(','.join(names[1::2]))",
        "filter,sorted",
    ),
    "log_filter": (
        "Return the request IDs of failed requests (HTTP status >= 400) in log order, "
        "one per line. No other text.\n"
        "id=req-07 status=204 ms=410\nid=req-08 status=503 ms=12\n"
        "id=req-09 status=301 ms=502\nid=req-10 status=404 ms=32",
        "req-08\nreq-10",
    ),
    "capacity": (
        "A queue starts empty. For 12 seconds it receives 75 jobs per second and "
        "processes 60 jobs per second. How many jobs are waiting at the end? "
        "Respond with the integer alone.",
        "180",
    ),
}


def run_case(url, model, name, thinking, max_tokens):
    prompt, expected = CASES[name]
    trial = stream_chat_completion(
        url, model, [{"role": "user", "content": prompt}], max_tokens,
        extra_body={"enable_thinking": thinking}, include_content=True,
    )
    correct = trial["finish_reason"] == "stop" and trial["content"].strip() == expected
    return {
        "case": name,
        "thinking": thinking,
        "correct": correct,
        "answer": trial["content"] or None,
        **{key: trial[key] for key in (
            "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_chars",
            "finish_reason", "ttft_s", "first_content_s", "total_s", "server_decode_tps",
        )},
    }


def summarize(trials):
    summary = {}
    for thinking, mode in [(True, "on"), (False, "off")]:
        rows = [t for t in trials if t["thinking"] == thinking]
        summary[mode] = {
            "correct": sum(t["correct"] for t in rows),
            "attempts": len(rows),
            "total_s": round(sum(t["total_s"] for t in rows), 4),
            "median_s": statistics.median(t["total_s"] for t in rows),
        }
    # Keep errors and truncations in the report. Never award a faster wrong answer.
    if all(t["correct"] for t in trials) and summary["off"]["total_s"] > 0:
        summary["speedup"] = round(summary["on"]["total_s"] / summary["off"]["total_s"], 2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_tokens < 1:
        parser.error("repeats and max-tokens must be positive")
    model = detect_model(args.base_url)
    for thinking in [True, False]:
        stream_chat_completion(
            args.base_url, model, [{"role": "user", "content": "Say hello."}], 16,
            extra_body={"enable_thinking": thinking},
        )
    trials = []
    for repeat in range(args.repeats):
        for i, name in enumerate(CASES):
            first = (repeat + i) % 2 == 0
            for thinking in (first, not first):
                row = run_case(args.base_url, model, name, thinking, args.max_tokens)
                print(name, f"thinking={thinking}", f"{row['total_s']}s",
                      f"{row['completion_tokens']} tokens", f"correct={row['correct']}", flush=True)
                trials.append(row)
    summary = summarize(trials)
    print(json.dumps(summary, indent=2))
    result = {
        "model": model, "max_tokens": args.max_tokens, "temperature": 0, "seed": 42,
        "repeats": args.repeats, "summary": summary, "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
