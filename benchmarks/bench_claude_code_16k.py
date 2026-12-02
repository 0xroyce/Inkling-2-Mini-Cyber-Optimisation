#!/usr/bin/env python3
"""
Realistic 16K-token Claude Code multi-turn workload benchmark on local Apple Silicon servers.

Simulates an actual coding-agent session (Claude Code / OpenCode):
  - Large system prompt + tool schemas (Bash, Read, Edit, Grep, Glob)
  - ~15,000+ tokens of real repository source code & engineering context
  - Turn 1 (Cold ~15.5K prompt): initial architecture analysis + edit plan (256 tokens)
  - Turn 2 (Warm shared prefix + ~450 new tool-output tokens): follow-up code patch (256 tokens)
  - Turn 3 (Warm shared prefix + ~450 more tokens, ~16.6K total): verification & test plan (256 tokens)

Measures exact TTFT, prefill tok/s, cached_tokens, decode tok/s, inter-token latency (p50/p95),
and macOS swap delta (`sysctl vm.swapusage`) to verify strict zero-swap stability on 36 GB Macs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


SYSTEM_PROMPT = """You are an autonomous systems engineering and code-analysis agent operating inside a local developer CLI.
You have access to the following tools (JSON schema summaries):
- Read(file_path: str, offset?: int, limit?: int): Read file contents with line numbers.
- Edit(file_path: str, old_string: str, new_string: str): Exact substring replacement in a file.
- Write(file_path: str, content: str): Create or overwrite a file.
- Bash(command: str, timeout?: int): Execute a shell command in the repository root.
- Grep(pattern: str, path?: str, glob?: str): Search file contents with ripgrep regex.
- Glob(pattern: str, path?: str): Find files matching a glob pattern.

Rules:
1. Always inspect existing code before editing.
2. Keep responses concise, technical, and directly actionable.
3. Verify numerical parity, memory footprint, and edge cases before finalizing changes.
"""


def _read_swap_mb() -> float | None:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        for part in out.split():
            if part.startswith("used"):
                continue
        # Format: "total = 1024.00M  used = 0.00M  free = 1024.00M ..."
        tokens = out.replace("=", " = ").split()
        for i, tok in enumerate(tokens):
            if tok == "used" and i + 2 < len(tokens):
                val = tokens[i + 2]
                if val.endswith("M"):
                    return float(val[:-1])
                if val.endswith("G"):
                    return float(val[:-1]) * 1024.0
    except Exception:
        pass
    return None


def _build_repo_context(repo_root: Path, target_chars: int = 58_000) -> str:
    """Assemble ~15K tokens of real repository source files (zero personal paths)."""
    candidates = [
        "README.md",
        "scripts/oq4e_metal_moe.py",
        "scripts/fix_oq4e_mtp_pack.py",
        "scripts/serve_tiel_metal.py",
        "benchmarks/bench_api.py",
        "benchmarks/proto_metal_moe.py",
        "benchmarks/bench_a3b_metal_kernels.py",
        "serve.sh",
        "clients/claude-code.sh",
    ]
    parts: list[str] = []
    total = 0
    for rel in candidates:
        p = repo_root / rel
        if not p.exists():
            continue
        text = p.read_text(errors="replace")
        # Strip any absolute home paths for clean portable prompts
        text = text.replace(str(repo_root), "<REPO>")
        block = f"\n### File: {rel}\n```\n{text}\n```\n"
        parts.append(block)
        total += len(block)
        if total >= target_chars:
            break

    # If still short of ~15K tokens (~58K chars), append structured synthetic module logs
    idx = 0
    while total < target_chars:
        idx += 1
        snippet = (
            f"\n### Trace Module {idx:02d}: kernel_dispatch_audit_{idx:02d}.py\n"
            "```python\n"
            f"def audit_layer_{idx:02d}(hidden_dim: int = 2048, top_k: int = 8, group_size: int = 64) -> dict:\n"
            f"    \"\"\"Audit memory bandwidth and launch count for sparse MoE layer {idx}.\"\"\"\n"
            "    routed_bytes = top_k * (2 * 512 * hidden_dim // 2 + hidden_dim * 512 // 2)\n"
            "    shared_bytes = (2 * 512 * hidden_dim + hidden_dim * 512)\n"
            "    metadata_bytes = top_k * (2 * 512 * (hidden_dim // group_size) * 4)\n"
            "    total_mb = (routed_bytes + shared_bytes + metadata_bytes) / (1024.0 * 1024.0)\n"
            f"    return {{'layer': {idx}, 'total_mb': round(total_mb, 3), 'zero_copy': True, 'group_size': group_size}}\n"
            "```\n"
        )
        parts.append(snippet)
        total += len(snippet)

    return "".join(parts)


def _stream_chat(base_url: str, model: str, messages: list[dict], max_tokens: int) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict = {}
    timings: dict = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("error"):
                raise RuntimeError(f"Server streaming error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if c or r:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    chunk_times.append(now)
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    gen_s = (t_end - first_tok_t) if first_tok_t is not None else 0.0
    total_s = t_end - t0

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or len(chunk_times))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    decode_tps = (completion_tokens - 1) / gen_s if (gen_s > 0 and completion_tokens > 1) else 0.0
    server_decode_tps = float(timings.get("predicted_per_second") or 0.0)
    server_prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    uncached = max(1, prompt_tokens - cached_tokens)
    client_prefill_tps = uncached / ttft_s if ttft_s > 0 else 0.0

    itls = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    itls.sort()
    itl_p50 = itls[len(itls) // 2] if itls else 0.0
    itl_p95 = itls[int(len(itls) * 0.95)] if itls else 0.0

    full_text = "".join(content_parts) or "".join(reasoning_parts)
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "uncached_tokens": prompt_tokens - cached_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 3),
        "gen_s": round(gen_s, 3),
        "total_s": round(total_s, 3),
        "client_prefill_tps": round(client_prefill_tps, 1),
        "server_prompt_tps": round(server_prompt_tps, 1),
        "client_decode_tps": round(decode_tps, 2),
        "server_decode_tps": round(server_decode_tps, 2),
        "itl_p50_ms": round(itl_p50, 2),
        "itl_p95_ms": round(itl_p95, 2),
        "draft_accepted": timings.get("draft_accepted"),
        "draft_total": timings.get("draft_total"),
        "reply_text": full_text,
        "sample_output": full_text[:280],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8097")
    ap.add_argument("--model", required=True)
    ap.add_argument("--target-chars", type=int, default=56000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    repo_ctx = _build_repo_context(repo_root, target_chars=args.target_chars)

    swap_before = _read_swap_mb()

    # Turn 1: Cold ~15K-16K prompt
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Here is the current repository context loaded via Read/Glob:\n"
                + repo_ctx
                + "\n\nTask (Turn 1): Summarize the exact memory layout of `oq4e_metal_moe.py` "
                "and list 3 concrete verification checks before deploying this server with Claude Code."
            ),
        },
    ]
    print("Running Turn 1 (Cold ~15.5K Claude Code prompt)...", flush=True)
    t1 = _stream_chat(args.base_url, args.model, messages, args.max_tokens)
    t1_reply = t1.pop("reply_text")
    print(
        f"  Turn 1: prompt={t1['prompt_tokens']}t (cached={t1['cached_tokens']}t) | "
        f"Cold TTFT={t1['ttft_s']}s ({t1['client_prefill_tps']:.0f} tok/s) | "
        f"Decode={t1['server_decode_tps'] or t1['client_decode_tps']:.2f} tok/s | "
        f"out={t1['completion_tokens']}t",
        flush=True,
    )

    # Turn 2: Warm shared prefix + ~450 new tool output tokens
    messages.append({"role": "assistant", "content": t1_reply})
    tool_output_1 = (
        "Tool output from `Bash(pytest -q)` and `Read(scripts/serve_tiel_metal.py)`:\n"
        + ("- PASS layer_parity_check: max_rel_err=0.0081 active_ram_gb=20.73 swap_mb=0.0\n" * 18)
        + "\nTask (Turn 2): Write a concise Python helper `verify_server_health(base_url: str)` "
        "that checks `/v1/models`, runs a streaming latency probe, and raises on HTTP 507 or timeout."
    )
    messages.append({"role": "user", "content": tool_output_1})
    print("Running Turn 2 (Warm shared prefix + new tool output)...", flush=True)
    t2 = _stream_chat(args.base_url, args.model, messages, args.max_tokens)
    t2_reply = t2.pop("reply_text")
    print(
        f"  Turn 2: prompt={t2['prompt_tokens']}t (cached={t2['cached_tokens']}t) | "
        f"Warm TTFT={t2['ttft_s']}s | "
        f"Decode={t2['server_decode_tps'] or t2['client_decode_tps']:.2f} tok/s | "
        f"out={t2['completion_tokens']}t",
        flush=True,
    )

    # Turn 3: Warm shared prefix + another tool turn (~16.5K+ tokens)
    messages.append({"role": "assistant", "content": t2_reply})
    tool_output_2 = (
        "Tool output from `Bash(sysctl vm.swapusage && pmset -g | grep powermode)`:\n"
        "total = 0.00M  used = 0.00M  free = 0.00M\n"
        "powermode            2\n"
        + ("- metric_window: ttft_ms=142 decode_tps=94.1 active_kv_mb=355\n" * 16)
        + "\nTask (Turn 3): Give a short unified diff adding a `--health-check` CLI flag to `serve_tiel_metal.py`."
    )
    messages.append({"role": "user", "content": tool_output_2})
    print("Running Turn 3 (Multi-turn ~16.5K follow-up)...", flush=True)
    t3 = _stream_chat(args.base_url, args.model, messages, args.max_tokens)
    t3.pop("reply_text")
    print(
        f"  Turn 3: prompt={t3['prompt_tokens']}t (cached={t3['cached_tokens']}t) | "
        f"Warm TTFT={t3['ttft_s']}s | "
        f"Decode={t3['server_decode_tps'] or t3['client_decode_tps']:.2f} tok/s | "
        f"out={t3['completion_tokens']}t",
        flush=True,
    )

    swap_after = _read_swap_mb()
    result = {
        "name": Path(args.out).stem,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "notes": args.notes,
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_after,
        "swap_delta_mb": round((swap_after - swap_before), 2) if (swap_before is not None and swap_after is not None) else None,
        "turns": [
            {"turn": 1, "kind": "cold_16k_initial", **t1},
            {"turn": 2, "kind": "warm_shared_prefix_tool_followup", **t2},
            {"turn": 3, "kind": "warm_multiturn_code_patch", **t3},
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved -> {args.out} | swap_before={swap_before} MB -> swap_after={swap_after} MB")


if __name__ == "__main__":
    main()
