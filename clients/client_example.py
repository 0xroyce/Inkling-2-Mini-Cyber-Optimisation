#!/usr/bin/env python3
"""
Zero-dependency streaming Python client for your local Inkling-2-Mini-Cyber MTPLX server.

Usage:
    python3 clients/client_example.py "Explain how to audit a binary for buffer overflows."
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request


def stream_chat(
    prompt: str,
    *,
    base_url: str = "http://127.0.0.1:8000",
    model: str = "inkling-2-mini-cyber-mtplx-optimized-speed",
    temperature: float = 1.0,
    max_tokens: int = 1024,
) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer mtplx-local",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    t_first = None
    in_thinking = False
    usage = None

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            event = json.loads(body)
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c = delta.get("content") or ""
            if r or c:
                if t_first is None:
                    t_first = time.perf_counter()
                if r:
                    if not in_thinking:
                        sys.stdout.write("\033[2m<thinking>\n")
                        in_thinking = True
                    sys.stdout.write(r)
                if c:
                    if in_thinking:
                        sys.stdout.write("\n</thinking>\033[0m\n\n")
                        in_thinking = False
                    sys.stdout.write(c)
                sys.stdout.flush()

    if in_thinking:
        sys.stdout.write("\n</thinking>\033[0m\n")

    t_end = time.perf_counter()
    if usage and t_first is not None:
        gen_tok = usage.get("completion_tokens", 0)
        prompt_tok = usage.get("prompt_tokens", 0)
        cached_tok = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        gen_s = max(t_end - t_first, 1e-6)
        print(
            f"\n\n[stats] prompt={prompt_tok}t (cached={cached_tok}t), "
            f"gen={gen_tok}t, TTFT={t_first - t0:.2f}s, decode={gen_tok / gen_s:.1f} tok/s"
        )


def main() -> int:
    prompt = " ".join(sys.argv[1:]).strip() or (
        "Summarize the top 3 memory-bandwidth bottlenecks in looped MoE LLM decoding on Apple Silicon."
    )
    stream_chat(
        prompt,
        base_url=os.environ.get("MTPLX_BASE_URL", "http://127.0.0.1:8000"),
        model=os.environ.get("MODEL_ID", "inkling-2-mini-cyber-mtplx-optimized-speed"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
