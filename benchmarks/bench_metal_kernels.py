#!/usr/bin/env python3
"""
Microbenchmark MLX Metal MoE kernels (mx.gather_qmm) directly on Apple M3 Max
using Inkling-2-Mini's exact dimensions:
  - 128 experts, top-8 active per token
  - hidden_size = 2304, moe_intermediate_size = 768 (let's read exact shapes from config.json!)
  - 48 looped layer visits per token (6 prelude + 12*3 core + 6 coda)

Measures:
  1. nvfp4 (gs=16) vs mxfp4 (gs=32) vs affine 4-bit (gs=32/64/128) vs affine 8-bit
  2. Batch size B=1 (normal decode) vs B=2,3,4,5,8 (MTP speculative verification scaling!)
  3. Effective memory bandwidth achieved (GB/s out of 300 GB/s M3 Max peak)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx


def main() -> int:
    cfg_candidates = [
        Path("models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed/config.json"),
        Path("models/Inkling-2-Mini-MLX-4bit/config.json"),
    ]
    cfg = {}
    for p in cfg_candidates:
        if p.exists():
            cfg = json.loads(p.read_text())
            break
    text_cfg = cfg.get("text_config", cfg)
    hidden = text_cfg.get("hidden_size", 2304)
    n_experts = text_cfg.get("n_routed_experts", text_cfg.get("num_local_experts", 128))
    top_k = text_cfg.get("num_experts_per_tok", 8)
    moe_inter = text_cfg.get("moe_intermediate_size", text_cfg.get("intermediate_size", 1152))
    print(f"Device: {mx.default_device()} | metal info: {mx.metal.device_info().get('architecture', 'unknown')}")
    print(f"Inkling-2-Mini MoE shape: hidden={hidden}, moe_inter={moe_inter}, experts={n_experts}, top_k={top_k}")

    # Create one realistic MoE gate/up/down expert bank in bfloat16
    mx.random.seed(42)
    w_gate = mx.random.normal((n_experts, moe_inter, hidden), dtype=mx.bfloat16) * 0.02
    w_up = mx.random.normal((n_experts, moe_inter, hidden), dtype=mx.bfloat16) * 0.02
    w_down = mx.random.normal((n_experts, hidden, moe_inter), dtype=mx.bfloat16) * 0.02
    mx.eval(w_gate, w_up, w_down)

    modes = [
        ("nvfp4_gs16", "nvfp4", 4, 16),
        ("mxfp4_gs32", "mxfp4", 4, 32),
        ("affine_4b_gs32", "affine", 4, 32),
        ("affine_4b_gs64", "affine", 4, 64),
        ("affine_4b_gs128", "affine", 4, 128),
        ("affine_8b_gs64", "affine", 8, 64),
    ]

    print("\n=== Single-token (B=1) MoE layer kernel latency & implied 48-pass ceiling ===")
    print(f"{'Format':<18} {'ms / layer':>11} {'48-pass ms':>11} {'MoE ceiling':>12} {'Bytes/tok':>10} {'Eff BW':>10}")
    print("-" * 78)

    quantized_banks = {}
    for label, mode, bits, gs in modes:
        try:
            qg = mx.quantize(w_gate, group_size=gs, bits=bits, mode=mode)
            qu = mx.quantize(w_up, group_size=gs, bits=bits, mode=mode)
            qd = mx.quantize(w_down, group_size=gs, bits=bits, mode=mode)
            mx.eval(qg, qu, qd)
        except Exception as exc:
            print(f"{label:<18} SKIPPED ({exc})")
            continue
        quantized_banks[label] = (mode, bits, gs, qg, qu, qd)

        # Bytes per active expert across gate+up+down
        total_bank_bytes = sum(a.nbytes for tup in (qg, qu, qd) for a in tup)
        bytes_per_layer_tok = total_bank_bytes * (top_k / n_experts)

        x = mx.random.normal((1, 1, 1, hidden), dtype=mx.bfloat16)
        idx = mx.array([[0, 17, 33, 49, 65, 81, 97, 113]], dtype=mx.uint32)  # 8 distinct experts

        def run_one(x_in, idx_in):
            g_w, g_s = qg[0], qg[1]
            g_b = qg[2] if len(qg) > 2 else None
            u_w, u_s = qu[0], qu[1]
            u_b = qu[2] if len(qu) > 2 else None
            d_w, d_s = qd[0], qd[1]
            d_b = qd[2] if len(qd) > 2 else None
            g = mx.gather_qmm(x_in, g_w, g_s, g_b, rhs_indices=idx_in, transpose=True, group_size=gs, bits=bits, mode=mode)
            u = mx.gather_qmm(x_in, u_w, u_s, u_b, rhs_indices=idx_in, transpose=True, group_size=gs, bits=bits, mode=mode)
            h = g * u
            out = mx.gather_qmm(h, d_w, d_s, d_b, rhs_indices=idx_in, transpose=True, group_size=gs, bits=bits, mode=mode)
            return out

        # Warmup
        for _ in range(10):
            mx.eval(run_one(x, idx))

        iters = 80
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(run_one(x, idx))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        ms_48 = dt_ms * 48.0
        ceil_tps = 1000.0 / ms_48
        eff_bw = (bytes_per_layer_tok / (dt_ms / 1000.0)) / 1e9
        print(
            f"{label:<18} {dt_ms:>10.3f}ms {ms_48:>10.2f}ms {ceil_tps:>9.1f} t/s "
            f"{bytes_per_layer_tok/1e6:>8.2f}MB {eff_bw:>7.1f}GB/s"
        )

    print("\n=== MTP Batch Verification Scaling (B=1..8 tokens) ===")
    print(f"{'Format':<18} {'B=1 ms':>9} {'B=2 ms':>9} {'B=3 ms':>9} {'B=4 ms':>9} {'B=5 ms':>9} {'B=8 ms':>9} {'B=4/B=1':>8}")
    print("-" * 86)
    for label in ["nvfp4_gs16", "mxfp4_gs32", "affine_4b_gs64", "affine_4b_gs128"]:
        if label not in quantized_banks:
            continue
        mode, bits, gs, qg, qu, qd = quantized_banks[label]
        g_w, g_s, g_b = qg[0], qg[1], (qg[2] if len(qg) > 2 else None)
        u_w, u_s, u_b = qu[0], qu[1], (qu[2] if len(qu) > 2 else None)
        d_w, d_s, d_b = qd[0], qd[1], (qd[2] if len(qd) > 2 else None)

        times = {}
        for B in [1, 2, 3, 4, 5, 8]:
            x = mx.random.normal((B, 1, 1, hidden), dtype=mx.bfloat16)
            # Realistic random routing across 128 experts (some collisions as B grows)
            idx = mx.random.randint(0, n_experts, shape=(B, top_k)).astype(mx.uint32)
            mx.eval(x, idx)

            def run_b():
                g = mx.gather_qmm(x, g_w, g_s, g_b, rhs_indices=idx, transpose=True, group_size=gs, bits=bits, mode=mode)
                u = mx.gather_qmm(x, u_w, u_s, u_b, rhs_indices=idx, transpose=True, group_size=gs, bits=bits, mode=mode)
                return mx.gather_qmm(g * u, d_w, d_s, d_b, rhs_indices=idx, transpose=True, group_size=gs, bits=bits, mode=mode)

            for _ in range(8):
                mx.eval(run_b())
            iters = 40
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(run_b())
            times[B] = (time.perf_counter() - t0) * 1000.0 / iters

        ratio = times[4] / times[1]
        print(
            f"{label:<18} {times[1]:>8.3f}ms {times[2]:>8.3f}ms {times[3]:>8.3f}ms "
            f"{times[4]:>8.3f}ms {times[5]:>8.3f}ms {times[8]:>8.3f}ms {ratio:>7.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
