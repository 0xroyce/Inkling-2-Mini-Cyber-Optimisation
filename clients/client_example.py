#!/usr/bin/env python3
"""
Zero-dependency streaming Python client for a local MTPLX server.

Usage:
    python3 clients/client_example.py --context-file serve.sh "What is the default port?"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def file_prompt(path: Path, question: str) -> str:
    """Keep the reusable text first so different questions can share prefill."""
    return f"Source file ({path.name})\n\n{path.read_text(encoding='utf-8')}\n\nQuestion: {question}"


def direct_answer_options(model: str) -> dict:
    """Request a direct reply. Inkling treats effort zero as a suggestion."""
    options: dict = {"enable_thinking": False}
    if model.lower().startswith("inkling-2-mini-cyber-mtplx-"):
        # Read the special token from the matching local pack. Never apply
        # Inkling's token ID to a different tokenizer.
        models = Path(__file__).resolve().parents[1] / "models"
        for path in models.glob("Inkling-2-Mini-Cyber-MTPLX-*/tokenizer_config.json"):
            if path.parent.name.lower() != model.lower():
                continue
            tokens = json.loads(path.read_text(encoding="utf-8")).get("added_tokens_decoder", {})
            for token_id, token in tokens.items():
                if token.get("special") and token.get("content") == "<|content_thinking|>":
                    options["logit_bias"] = {token_id: -100}
                    break
            break
    return options


def stream_chat(
    prompt: str,
    *,
    base_url: str = "http://127.0.0.1:8000",
    model: str = "inkling-2-mini-cyber-mtplx-optimized-speed",
    temperature: float = 1.0,
    max_tokens: int = 1024,
    enable_thinking: bool | None = None,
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
    if enable_thinking is False:
        payload.update(direct_answer_options(model))
    elif enable_thinking is True:
        payload["enable_thinking"] = True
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
    t_content = None
    in_thinking = False
    usage = None
    finish_reason = None

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            event = json.loads(body)
            if event.get("error"):
                raise RuntimeError(f"Streaming error: {event['error']}")
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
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
                    if t_content is None and c.strip():
                        t_content = time.perf_counter()
                    if in_thinking:
                        sys.stdout.write("\n</thinking>\033[0m\n\n")
                        in_thinking = False
                    sys.stdout.write(c)
                sys.stdout.flush()

    if in_thinking:
        sys.stdout.write("\n</thinking>\033[0m\n")

    t_end = time.perf_counter()
    if t_content is None:
        print(f"\nNo answer content received (finish={finish_reason}).", file=sys.stderr)
    if usage:
        gen_tok = usage.get("completion_tokens", 0)
        prompt_tok = usage.get("prompt_tokens", 0)
        cached_tok = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        gen_s = t_end - t_first if t_first is not None else 0
        decode = f"{(gen_tok - 1) / gen_s:.1f} tok/s" if gen_tok > 1 and gen_s > 0 else "n/a"
        visible = f"{t_content - t0:.2f}s" if t_content is not None else "none"
        first = f"{t_first - t0:.2f}s" if t_first is not None else "none"
        print(
            f"\n\n[stats] prompt={prompt_tok}t (cached={cached_tok}t), "
            f"gen={gen_tok}t, TTFT={first}, first content={visible}, "
            f"total={t_end - t0:.2f}s, decode={decode}, finish={finish_reason}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-file", type=Path,
                        help="Send this file before the question for prefix reuse")
    parser.add_argument("--no-thinking", action="store_true",
                        help="Request a direct answer for simple tasks. May reduce accuracy.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("prompt", nargs="*")
    args = parser.parse_args()
    prompt = " ".join(args.prompt).strip() or (
        "Summarize the top 3 memory-bandwidth bottlenecks in looped MoE LLM decoding on Apple Silicon."
    )
    if args.context_file:
        prompt = file_prompt(args.context_file, prompt)
    base_url = os.environ.get("MTPLX_BASE_URL", "http://127.0.0.1:8000")
    model = os.environ.get("MODEL_ID")
    if not model:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=15) as response:
            models = json.load(response).get("data")
            if not models:
                parser.error(f"No model found at {base_url}. Start the server or set MODEL_ID.")
            model = models[0]["id"]
    stream_chat(prompt, base_url=base_url, model=model, temperature=args.temperature,
                enable_thinking=False if args.no_thinking else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
