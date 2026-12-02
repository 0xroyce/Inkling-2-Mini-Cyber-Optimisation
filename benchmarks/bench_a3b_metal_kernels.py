#!/usr/bin/env python3
"""
M3 Max Metal kernel roofline profiler for Qwen3.5-MoE 35B-A3B geometry:
  hidden=2048, moe_inter=512, shared_inter=512, experts=256, top_k=8, layers=40, vocab=248320

Measures:
  1. Stock MLX mx.gather_qmm (4-bit affine gs=64) across B=1, 2, 3, 4 (MTP verify) & B=512 (prefill)
  2. Effective memory bandwidth (GB/s vs 300 GB/s M3 Max bus) and prefill TFLOPS (vs 10.7 TFLOPS)
  3. lm_head [248320, 2048] at 8-bit gs=64 vs 4-bit gs=64 (since K=2048 % 512 == 0 hits qmv_fast!)
"""

from __future__ import annotations

import time
import mlx.core as mx

M3_MAX_BW_GBS = 300.0
M3_MAX_TFLOPS = 10.7
LAYERS = 40
HIDDEN = 2048
INTER = 512
EXPERTS = 256
TOP_K = 8
VOCAB = 248320


def bench(fn, warmup: int = 5, iters: int = 40) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    print(f"Device: {mx.default_device()} | {mx.device_info().get('architecture', 'Apple Silicon')}")
    mx.random.seed(42)

    # 1. Routed MoE weights: gate+up fused [256, 1024, 2048] vs separate [256, 512, 2048] + down [256, 2048, 512]
    w_gu_fp = mx.random.normal((EXPERTS, 2 * INTER, HIDDEN)).astype(mx.bfloat16)
    w_dn_fp = mx.random.normal((EXPERTS, HIDDEN, INTER)).astype(mx.bfloat16)
    gu_w, gu_s, gu_b = mx.quantize(w_gu_fp, group_size=64, bits=4, mode="affine")
    dn_w, dn_s, dn_b = mx.quantize(w_dn_fp, group_size=64, bits=4, mode="affine")

    w_g_fp = w_gu_fp[:, :INTER, :]
    w_u_fp = w_gu_fp[:, INTER:, :]
    g_w, g_s, g_b = mx.quantize(w_g_fp, group_size=64, bits=4, mode="affine")
    u_w, u_s, u_b = mx.quantize(w_u_fp, group_size=64, bits=4, mode="affine")
    del w_gu_fp, w_dn_fp, w_g_fp, w_u_fp
    mx.eval(gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, g_w, g_s, g_b, u_w, u_s, u_b)

    print("\n=== 1. Qwen3.5-MoE Routed Experts (4-bit affine gs=64, 40 layers) ===")
    print(f"{'Mode':24s} {'B':>4s} {'Layer ms':>9s} {'40L ms':>8s} {'Eff GB/s':>9s} {'Bus %':>7s} {'TFLOPS':>7s}")
    for B in (1, 2, 3, 4, 512):
        x = mx.random.normal((B, 1, HIDDEN)).astype(mx.bfloat16)
        x_mid = mx.random.normal((B, TOP_K, 1, INTER)).astype(mx.bfloat16)
        # Realistic distinct expert draws across B rows
        idx = mx.random.randint(0, EXPERTS, shape=(B, TOP_K), dtype=mx.uint32)
        mx.eval(x, x_mid, idx)
        unique_experts = len(set(idx.reshape(-1).tolist()))

        # Separate gate + up + down (stock mlx-lm SwitchGLU)
        def run_sep():
            g = mx.gather_qmm(x[:, None, :, :], g_w, g_s, g_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)
            u = mx.gather_qmm(x[:, None, :, :], u_w, u_s, u_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)
            mid = (g * mx.sigmoid(g)) * u
            return mx.gather_qmm(mid, dn_w, dn_s, dn_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)

        # Packed gate+up + down
        def run_packed():
            gu = mx.gather_qmm(x[:, None, :, :], gu_w, gu_s, gu_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)
            g, u = gu[..., :INTER], gu[..., INTER:]
            mid = (g * mx.sigmoid(g)) * u
            return mx.gather_qmm(mid, dn_w, dn_s, dn_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)

        # Distinct-expert bytes read per layer (if ideal dedup)
        bytes_per_expert = 3 * HIDDEN * INTER * (0.5 + 4.0 / 64.0)  # 4-bit + bf16 scale & bias per 64
        unique_bytes = unique_experts * bytes_per_expert
        flops = B * TOP_K * 3 * 2 * HIDDEN * INTER

        iters = 8 if B >= 512 else 40
        for label, fn in [("sep_gate_up_down", run_sep), ("packed_gu_down", run_packed)]:
            ms = bench(fn, warmup=4, iters=iters)
            gbs = (unique_bytes / 1e9) / (ms / 1000.0)
            tflops = (flops / 1e12) / (ms / 1000.0)
            print(
                f"{label:24s} {B:4d} {ms:9.3f} {ms*LAYERS:8.2f} {gbs:9.1f} {100*gbs/M3_MAX_BW_GBS:6.1f}% {tflops:7.2f}"
            )

    # 2. lm_head [248320, 2048] at 8-bit vs 4-bit
    print("\n=== 2. lm_head [248320, 2048] (K=2048 % 512 == 0 -> hits qmv_fast!) ===")
    raw = mx.random.normal((VOCAB, HIDDEN)).astype(mx.bfloat16)
    w8, s8, b8 = mx.quantize(raw, group_size=64, bits=8, mode="affine")
    w4, s4, b4 = mx.quantize(raw, group_size=64, bits=4, mode="affine")
    del raw
    mx.eval(w8, s8, b8, w4, s4, b4)

    for bits, w, s, b in [(8, w8, s8, b8), (4, w4, s4, b4)]:
        wt_gb = VOCAB * HIDDEN * (bits / 8.0 + 4.0 / 64.0) / 1e9
        for B in (1, 2, 4):
            xh = mx.random.normal((1, B, HIDDEN)).astype(mx.bfloat16)
            mx.eval(xh)
            ms = bench(lambda: mx.quantized_matmul(xh, w, s, b, group_size=64, bits=bits, mode="affine"), warmup=5, iters=20)
            gbs = wt_gb / (ms / 1000.0)
            print(f"  lm_head {bits}b B={B}: {ms:6.3f} ms  ({wt_gb*1000:.0f} MB -> {gbs:5.1f} GB/s, {100*gbs/M3_MAX_BW_GBS:4.1f}% bus)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
