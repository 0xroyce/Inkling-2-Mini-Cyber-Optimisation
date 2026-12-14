#!/usr/bin/env python3
"""
Apples-to-apples LLM inference benchmark harness for OpenAI-compatible servers
(LM Studio, llama-server, Ollama, mlx_lm.server, oMLX).

Measures:
  - TTFT (including reasoning) and time to first nonblank answer content
  - Prefill throughput (prompt tok/s) when server timings/stats are available
  - Decode throughput (generation tok/s) — both client-measured and server-reported
  - Inter-token latency (ms/tok)
  - Prompt/prefix cache hit speedup (cold vs warm prefix)
  - Output snippets for coherence verification
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_synthetic_context(target_words: int) -> str:
    """Deterministic technical context block for reproducible prefill/KV-cache tests."""
    paragraph = (
        "In a distributed telemetry ingestion pipeline, edge collectors batch metric frames "
        "every 250 milliseconds, compress payloads with zstd level 3, and transmit them over "
        "mutual TLS to regional aggregators. Each aggregator validates schema versions, checks "
        "monotonic sequence numbers per shard, computes rolling p50/p95/p99 latency sketches "
        "using DDSketch buckets, and flushes columnar parquet segments to object storage once "
        "segments cross 64 megabytes or 60 seconds of wall-clock time. Backpressure signals "
        "propagate upstream via explicit flow-control credits rather than dropping connections, "
        "ensuring bounded memory usage even during sudden burst traffic from regional failovers. "
    )
    words = paragraph.split()
    chunks = []
    idx = 0
    count = 0
    while count < target_words:
        idx += 1
        block = f"[Section {idx:03d}] {paragraph}\n"
        chunks.append(block)
        count += len(words) + 2
    return "".join(chunks)


SHARED_PREFIX = (
    "You are an expert systems performance engineer. Analyze the following architecture "
    "specification carefully and answer concisely using bullet points.\n\n"
    + build_synthetic_context(1100)
)

SUITES: dict[str, list[dict[str, Any]]] = {
    "quick": [
        {
            "name": "short_decode",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain why single-user LLM token generation is memory-bandwidth bound "
                        "while prompt processing is compute bound. Include concrete formulas and "
                        "three practical optimization techniques."
                    ),
                }
            ],
            "max_tokens": 256,
        },
        {
            "name": "medium_ctx_1.5k",
            "messages": [
                {
                    "role": "user",
                    "content": SHARED_PREFIX
                    + "\nQuestion: Identify the top 4 potential latency bottlenecks in this "
                    "pipeline and propose one concrete mitigation for each.",
                }
            ],
            "max_tokens": 256,
        },
        {
            "name": "prefix_cache_warm",
            "messages": [
                {
                    "role": "user",
                    "content": SHARED_PREFIX
                    + "\nQuestion: Design a concrete failure-mode test plan covering 4 edge "
                    "cases in the aggregator and backpressure layer.",
                }
            ],
            "max_tokens": 256,
        },
        {
            "name": "long_ctx_6k",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Summarize the key engineering invariants from the specification below "
                        "and list 5 specific observability metrics to monitor.\n\n"
                        + build_synthetic_context(4400)
                    ),
                }
            ],
            "max_tokens": 256,
        },
    ],
    "decode_only": [
        {
            "name": "short_decode",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a detailed step-by-step guide to profiling memory bandwidth and "
                        "GPU utilization on Apple Silicon for transformer inference."
                    ),
                }
            ],
            "max_tokens": 256,
        }
    ],
}


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    endpoint: str = "/v1/chat/completions",
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 300.0,
    extra_body: dict[str, Any] | None = None,
    include_content: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + endpoint
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_token: float | None = None
    t_first_content: float | None = None
    token_timestamps: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    stats: dict[str, Any] | None = None
    finish_reason: str | None = None
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                event = json.loads(body)
            except json.JSONDecodeError:
                continue

            if event.get("error"):
                raise RuntimeError(f"Streaming error: {event['error']}")
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            if event.get("stats"):
                stats = event["stats"]

            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    now = time.perf_counter()
                    if t_first_token is None:
                        t_first_token = now
                    token_timestamps.append(now)
                    chunk_count += 1
                    if c:
                        if t_first_content is None and c.strip():
                            t_first_content = now
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.perf_counter()
    total_s = t_end - t_start
    ttft_s = (t_first_token - t_start) if t_first_token is not None else total_s
    gen_s = (t_end - t_first_token) if t_first_token is not None else 0.0

    prompt_tokens = None
    completion_tokens = None
    cached_tokens = None
    if usage:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        ptd = usage.get("prompt_tokens_details") or {}
        if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
            cached_tokens = ptd.get("cached_tokens")
    if timings:
        prompt_tokens = prompt_tokens or timings.get("prompt_n")
        completion_tokens = completion_tokens or timings.get("predicted_n")

    eff_tokens = completion_tokens if completion_tokens else chunk_count
    # Client decode speed: tokens after the first divided by time from first to last token
    client_decode_tps = (
        (eff_tokens - 1) / gen_s if (eff_tokens and eff_tokens > 1 and gen_s > 0) else 0.0
    )
    client_e2e_tps = eff_tokens / total_s if (eff_tokens and total_s > 0) else 0.0

    # Server-reported metrics (llama-server timings or LM Studio stats)
    server_prompt_tps = None
    server_decode_tps = None
    draft_accepted = None
    draft_total = None
    if timings:
        server_prompt_tps = timings.get("prompt_per_second")
        server_decode_tps = timings.get("predicted_per_second")
        draft_accepted = timings.get("draft_n_accepted")
        draft_total = timings.get("draft_n")
    if stats:
        server_decode_tps = server_decode_tps or stats.get("tokens_per_second")
        if stats.get("time_to_first_token") and prompt_tokens:
            server_prompt_tps = server_prompt_tps or (
                prompt_tokens / stats["time_to_first_token"]
            )

    itls_ms = [
        (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0
        for i in range(1, len(token_timestamps))
    ]
    itl_p50_ms = statistics.median(itls_ms) if itls_ms else None
    itl_p95_ms = (
        sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))] if len(itls_ms) >= 2 else itl_p50_ms
    )

    content_text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "stream_chunks": chunk_count,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 4),
        "first_content_s": (
            round(t_first_content - t_start, 4) if t_first_content is not None else None
        ),
        "gen_s": round(gen_s, 4),
        "total_s": round(total_s, 4),
        "client_decode_tps": round(client_decode_tps, 2),
        "client_e2e_tps": round(client_e2e_tps, 2),
        "server_prompt_tps": round(server_prompt_tps, 2) if server_prompt_tps else None,
        "server_decode_tps": round(server_decode_tps, 2) if server_decode_tps else None,
        "itl_p50_ms": round(itl_p50_ms, 2) if itl_p50_ms is not None else None,
        "itl_p95_ms": round(itl_p95_ms, 2) if itl_p95_ms is not None else None,
        "draft_accepted": draft_accepted,
        "draft_total": draft_total,
        "reasoning_chars": len(reasoning_text),
        "content_chars": len(content_text),
        "content_sha256": hashlib.sha256(content_text.encode()).hexdigest(),
        "reasoning_sha256": hashlib.sha256(reasoning_text.encode()).hexdigest(),
        "sample_output": (content_text or reasoning_text)[:280],
        **({"content": content_text} if include_content else {}),
        "raw_timings": timings,
        "raw_stats": stats,
    }


def detect_model(base_url: str) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by {url}")
    return models[0]["id"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible LLM server.")
    parser.add_argument("--name", required=True, help="Run label (saved to results/<name>.json)")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234", help="Server base URL")
    parser.add_argument("--endpoint", default="/v1/chat/completions", help="Chat endpoint path")
    parser.add_argument("--model", default=None, help="Model ID (auto-detected if omitted)")
    parser.add_argument("--suite", choices=list(SUITES.keys()), default="quick")
    parser.add_argument("--repeats", type=int, default=2, help="Measured repeats per prompt")
    parser.add_argument("--no-warmup", action="store_true", help="Skip warmup call")
    parser.add_argument("--notes", default="", help="Free-text metadata notes (flags, runtime, etc.)")
    parser.add_argument("--out-dir", default="results", help="Directory to write JSON results")
    args = parser.parse_args()

    model = args.model or detect_model(args.base_url)
    print(f"Benchmark: {args.name}")
    print(f"Server:    {args.base_url}{args.endpoint}")
    print(f"Model:     {model}")
    if args.notes:
        print(f"Notes:     {args.notes}")

    if not args.no_warmup:
        print("Running warmup (32 tokens)...", flush=True)
        w = stream_chat_completion(
            args.base_url,
            model,
            [{"role": "user", "content": "Say hello in one sentence."}],
            max_tokens=32,
            endpoint=args.endpoint,
        )
        print(
            f"  Warmup done: TTFT={w['ttft_s']:.2f}s, decode={w['client_decode_tps']:.1f} tok/s",
            flush=True,
        )

    cases = SUITES[args.suite]
    results: list[dict[str, Any]] = []

    for case in cases:
        trials = []
        # For prefix_cache_warm, run once right after medium_ctx_1.5k (or repeats times)
        n_runs = args.repeats
        for r in range(n_runs):
            print(f"Running {case['name']} (trial {r + 1}/{n_runs})...", flush=True)
            trial = stream_chat_completion(
                args.base_url,
                model,
                case["messages"],
                max_tokens=case["max_tokens"],
                endpoint=args.endpoint,
            )
            trials.append(trial)
            dec = trial["server_decode_tps"] or trial["client_decode_tps"]
            pp = (
                f", pp={trial['server_prompt_tps']:.1f} tok/s"
                if trial["server_prompt_tps"]
                else ""
            )
            print(
                f"  prompt={trial['prompt_tokens']}t, gen={trial['completion_tokens']}t, "
                f"TTFT={trial['ttft_s']:.2f}s, decode={dec:.2f} tok/s{pp}, "
                f"content={trial['content_chars']} chars, finish={trial['finish_reason']}",
                flush=True,
            )

        decode_vals = [t["server_decode_tps"] or t["client_decode_tps"] for t in trials]
        ttft_vals = [t["ttft_s"] for t in trials]
        pp_vals = [t["server_prompt_tps"] for t in trials if t["server_prompt_tps"]]
        e2e_vals = [t["client_e2e_tps"] for t in trials]
        cold_ttft_s = trials[0]["ttft_s"]
        warm_ttft_s = trials[-1]["ttft_s"] if len(trials) > 1 else None
        p_tok = trials[0]["prompt_tokens"]
        cold_prompt_tps = (
            round(p_tok / cold_ttft_s, 1) if (p_tok and cold_ttft_s > 0) else None
        )
        draft_acc = sum(t["draft_accepted"] or 0 for t in trials)
        draft_tot = sum(t["draft_total"] or 0 for t in trials)
        draft_accept_pct = round(100.0 * draft_acc / draft_tot, 1) if draft_tot > 0 else None

        results.append(
            {
                "case": case["name"],
                "prompt_tokens": p_tok,
                "completion_tokens": trials[0]["completion_tokens"],
                "cold_ttft_s": round(cold_ttft_s, 3),
                "warm_ttft_s": round(warm_ttft_s, 3) if warm_ttft_s is not None else None,
                "mean_ttft_s": round(statistics.mean(ttft_vals), 3),
                "mean_decode_tps": round(statistics.mean(decode_vals), 2),
                "min_decode_tps": round(min(decode_vals), 2),
                "max_decode_tps": round(max(decode_vals), 2),
                "cold_prompt_tps": cold_prompt_tps,
                "mean_prompt_tps": round(statistics.mean(pp_vals), 2) if pp_vals else None,
                "mean_e2e_tps": round(statistics.mean(e2e_vals), 2),
                "draft_accept_pct": draft_accept_pct,
                "trials": trials,
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}.json"

    record = {
        "name": args.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "endpoint": args.endpoint,
        "model": model,
        "suite": args.suite,
        "repeats": args.repeats,
        "notes": args.notes,
        "summary": results,
    }
    out_path.write_text(json.dumps(record, indent=2))

    print("\n=== SUMMARY ===")
    print(f"{'Case':<20} {'Prompt':>7} {'Gen':>5} {'ColdTTFT':>9} {'WarmTTFT':>9} {'ColdPP t/s':>11} {'Decode t/s':>11}")
    for row in results:
        pp_s = f"{row['cold_prompt_tps']:.1f}" if row.get("cold_prompt_tps") else "-"
        warm_s = f"{row['warm_ttft_s']:.3f}s" if row.get("warm_ttft_s") is not None else "-"
        print(
            f"{row['case']:<20} {str(row['prompt_tokens'] or '-'):>7} "
            f"{str(row['completion_tokens'] or '-'):>5} {row['cold_ttft_s']:>8.3f}s "
            f"{warm_s:>9} {pp_s:>11} {row['mean_decode_tps']:>11.2f}"
        )
    print(f"\nSaved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
