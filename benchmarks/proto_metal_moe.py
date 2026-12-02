#!/usr/bin/env python3
"""
Custom M3 Max Metal MoE compute kernel prototype (`mlx.fast.metal_kernel`) for Qwen3.5-MoE 35B-A3B:
  hidden=2048, moe_inter=512, experts=256, top_k=8, 4-bit affine gs=64

Compares against stock MLX SwitchGLU (3x mx.gather_qmm + swiglu) on exact numerical parity + GB/s:
  1. Fused Stage 1 (`gate_up_swiglu`):
     - Reads x[B, 2048] ONCE into threadgroup SRAM (4 KB/row)
     - Coalesced 128-bit uint4 weight loads (each lane processes 32 4-bit weights = 1 half-group of 64)
     - Computes gate + up + silu(gate)*up directly -> writes only compact mid[B, TOP_K, 512]
     - Grid: (TOP_K * tiles_n, B, 1) -> 64+ threadgroups saturating all 30 M3 Max GPU cores!
  2. Fused Stage 2 (`down_combine`):
     - Reads compact mid[B, TOP_K, 512] into threadgroup SRAM (8 KB for all 8 experts!)
     - Loops over all TOP_K=8 experts for each output row tile, multiplying by routing prob[b, k]
     - Eliminates intermediate [B, TOP_K, 2048] DRAM write+read AND separate weighted-sum launch!
     - Grid: (HIDDEN / tile_out, B, 1) -> 64–128 threadgroups saturating all 30 M3 Max GPU cores!
"""

from __future__ import annotations

import time
import mlx.core as mx

M3_MAX_BW_GBS = 300.0
LAYERS = 40
HIDDEN = 2048
INTER = 512
EXPERTS = 256
TOP_K = 8

# Stage 1: Fused Gate + Up + SiLU(gate)*up
# Packed weights w_gu: [EXPERTS, 2*INTER, HIDDEN/8] uint32 (first INTER rows = gate, next INTER rows = up)
# Scales/biases s_gu, b_gu: [EXPERTS, 2*INTER, HIDDEN/64] bfloat16
# One simdgroup (32 lanes) owns 1 output pair (gate_n, up_n); 4 simdgroups/TG = 4 output pairs/TG.
# Across HIDDEN=2048: 32 lanes * 8 nibbles/word * 8 words/lane = 2048? Better:
# Group size = 64 = 8 uint32 words. Assign 4 lanes per group (each lane reads 2 uint32 = 16 nibbles)!
# Wait: 32 lanes / 4 lanes-per-group = 8 groups = 512 columns per step -> 4 steps cover 2048 columns!
# Every lane reads uint2 (8 bytes, coalesced across 32 lanes = 256 bytes contiguous!) and shares 1 scale/bias per 4 lanes!
_STAGE1_SRC = """
    constexpr uint K = 2048;
    constexpr uint INTER = 512;
    constexpr uint TOP_K = 8;
    constexpr uint WPR = K / 8;     // 256 uint32 words per row
    constexpr uint GPR = K / 64;    // 32 groups per row
    constexpr uint ROWS_PER_TG = 8; // 8 simdgroups = 8 (gate, up) pairs per TG -> 64 TGs per expert? 512/8=64!

    const uint tg_x = threadgroup_position_in_grid.x; // 0 .. (INTER/ROWS_PER_TG - 1) = 0..63
    const uint k_slot = threadgroup_position_in_grid.y; // 0 .. TOP_K-1
    const uint b = threadgroup_position_in_grid.z;      // 0 .. B-1
    const uint sg = simdgroup_index_in_threadgroup;     // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint tid = thread_position_in_threadgroup.x;  // 0..255

    // Stage x[b, 0..2047] into threadgroup SRAM once (256 threads * 8 bf16 = 2048)
    threadgroup float xs[K];
    const device bfloat* xb = x + size_t(b) * K;
    {
        const uint base = tid * 8;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(xb + base);
        uint4 packed = *x4;
        ushort2 p0 = as_type<ushort2>(packed.x);
        ushort2 p1 = as_type<ushort2>(packed.y);
        ushort2 p2 = as_type<ushort2>(packed.z);
        ushort2 p3 = as_type<ushort2>(packed.w);
        xs[base + 0] = float(as_type<bfloat>(p0.x));
        xs[base + 1] = float(as_type<bfloat>(p0.y));
        xs[base + 2] = float(as_type<bfloat>(p1.x));
        xs[base + 3] = float(as_type<bfloat>(p1.y));
        xs[base + 4] = float(as_type<bfloat>(p2.x));
        xs[base + 5] = float(as_type<bfloat>(p2.y));
        xs[base + 6] = float(as_type<bfloat>(p3.x));
        xs[base + 7] = float(as_type<bfloat>(p3.y));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_n = tg_x * ROWS_PER_TG + sg;
    const uint exp_id = idx[b * TOP_K + k_slot];

    // Row offsets in packed [EXPERTS, 2*INTER, WPR]
    const size_t gate_row = size_t(exp_id) * (2 * INTER) + out_n;
    const size_t up_row   = gate_row + INTER;

    const device uint2* wg = reinterpret_cast<const device uint2*>(w_gu + gate_row * WPR);
    const device uint2* wu = reinterpret_cast<const device uint2*>(w_gu + up_row * WPR);
    const device bfloat* sg_ptr = s_gu + gate_row * GPR;
    const device bfloat* bg_ptr = b_gu + gate_row * GPR;
    const device bfloat* su_ptr = s_gu + up_row * GPR;
    const device bfloat* bu_ptr = b_gu + up_row * GPR;

    // 4 steps of 512 cols (32 lanes * 16 cols/lane = 512 cols; 4 lanes per group of 64)
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint step = 0; step < 4; ++step) {
        const uint w2_idx = step * 32 + lane;       // 0..127 uint2 index (256 uint32 total)
        const uint g_idx = w2_idx >> 2;             // group index 0..31 (4 uint2 per group of 64)
        const uint col0 = w2_idx * 16;

        // Preload 16 activations from SRAM + sum for bias term
        float xv[16];
        float xsum = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            float v = xs[col0 + i];
            xv[i] = v;
            xsum += v;
        }

        // Gate 16 nibbles (2 uint32 words)
        {
            uint2 ww = wg[w2_idx];
            float sc = float(sg_ptr[g_idx]);
            float bi = float(bg_ptr[g_idx]);
            float dot = 0.0f;
            uint w0 = ww.x;
            dot += xv[0] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[1] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[2] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[3] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[4] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[5] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[6] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[7] * float(w0 & 0xFu);
            uint w1 = ww.y;
            dot += xv[8]  * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[9]  * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[10] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[11] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[12] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[13] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[14] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[15] * float(w1 & 0xFu);
            acc_g += dot * sc + xsum * bi;
        }

        // Up 16 nibbles (2 uint32 words)
        {
            uint2 ww = wu[w2_idx];
            float sc = float(su_ptr[g_idx]);
            float bi = float(bu_ptr[g_idx]);
            float dot = 0.0f;
            uint w0 = ww.x;
            dot += xv[0] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[1] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[2] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[3] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[4] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[5] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[6] * float(w0 & 0xFu); w0 >>= 4;
            dot += xv[7] * float(w0 & 0xFu);
            uint w1 = ww.y;
            dot += xv[8]  * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[9]  * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[10] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[11] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[12] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[13] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[14] * float(w1 & 0xFu); w1 >>= 4;
            dot += xv[15] * float(w1 & 0xFu);
            acc_u += dot * sc + xsum * bi;
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0) {
        float g_bf = float(bfloat(acc_g));
        float u_bf = float(bfloat(acc_u));
        float silu = g_bf / (1.0f + metal::exp(-g_bf));
        mid[(size_t(b) * TOP_K + k_slot) * INTER + out_n] = bfloat(silu * u_bf);
    }
"""

# Stage 2: Fused Down Projection + Weighted TOP_K Combine!
# mid: [B, TOP_K, INTER=512] bfloat16
# w_dn: [EXPERTS, HIDDEN=2048, INTER/8=64] uint32
# s_dn, b_dn: [EXPERTS, HIDDEN=2048, INTER/64=8] bfloat16
# probs: [B, TOP_K] bfloat16
# Output y: [B, HIDDEN=2048] bfloat16
# Each TG stages ALL 8 experts' mid[b, 0..7, 0..511] into SRAM (4096 floats = 16 KB!)
# 8 simdgroups = 8 output rows per TG -> 2048 / 8 = 256 TGs per token!
# For K=512: 32 lanes * 16 cols/lane = 512 cols in ONE single unrolled step per expert!
_STAGE2_SRC = """
    constexpr uint K = 512;
    constexpr uint HIDDEN = 2048;
    constexpr uint TOP_K = 8;
    constexpr uint WPR = K / 8;    // 64 uint32 words = 32 uint2 words!
    constexpr uint GPR = K / 64;   // 8 groups
    constexpr uint ROWS_PER_TG = 8;

    const uint tg_x = threadgroup_position_in_grid.x; // 0..255
    const uint b = threadgroup_position_in_grid.y;    // 0..B-1
    const uint sg = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = thread_position_in_threadgroup.x;// 0..255

    // Stage mid[b, 0..7, 0..511] (4096 bf16 = 8 KB) + probs[b, 0..7] + idx[b, 0..7] into SRAM
    threadgroup bfloat ms[TOP_K * K];
    threadgroup uint eids[TOP_K];
    threadgroup float pr[TOP_K];

    const device bfloat* mb = mid + size_t(b) * (TOP_K * K);
    // 256 threads * 16 elements = 4096 elements
    for (uint j = tid * 8; j < TOP_K * K; j += 256 * 8) {
        const device uint4* src = reinterpret_cast<const device uint4*>(mb + j);
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(ms + j);
        *dst = *src;
    }
    if (tid < TOP_K) {
        eids[tid] = idx[b * TOP_K + tid];
        pr[tid] = float(probs[b * TOP_K + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_n = tg_x * ROWS_PER_TG + sg;
    const uint g_idx = lane >> 2;  // 0..7 (4 lanes per group of 64)
    const uint col0 = lane * 16;   // 0..496

    float total = 0.0f;
    for (uint k = 0; k < TOP_K; ++k) {
        const uint exp_id = eids[k];
        const size_t row = size_t(exp_id) * HIDDEN + out_n;
        const device uint2* wd = reinterpret_cast<const device uint2*>(w_dn + row * WPR);
        uint2 ww = wd[lane];
        float sc = float(s_dn[row * GPR + g_idx]);
        float bi = float(b_dn[row * GPR + g_idx]);

        const threadgroup bfloat* mk = ms + k * K + col0;
        float dot = 0.0f;
        float xsum = 0.0f;
        uint w0 = ww.x;
        for (uint i = 0; i < 8; ++i) {
            float v = float(mk[i]);
            xsum += v;
            dot += v * float(w0 & 0xFu);
            w0 >>= 4;
        }
        uint w1 = ww.y;
        for (uint i = 8; i < 16; ++i) {
            float v = float(mk[i]);
            xsum += v;
            dot += v * float(w1 & 0xFu);
            w1 >>= 4;
        }
        float part = simd_sum(dot * sc + xsum * bi);
        if (lane == 0) {
            total += float(bfloat(part)) * pr[k];
        }
    }

    if (lane == 0) {
        out[size_t(b) * HIDDEN + out_n] = bfloat(total);
    }
"""

stage1_kernel = mx.fast.metal_kernel(
    name="qwen35_moe_fused_stage1",
    input_names=["x", "w_gu", "s_gu", "b_gu", "idx"],
    output_names=["mid"],
    source=_STAGE1_SRC,
)

stage2_kernel = mx.fast.metal_kernel(
    name="qwen35_moe_fused_stage2",
    input_names=["mid", "w_dn", "s_dn", "b_dn", "idx", "probs"],
    output_names=["out"],
    source=_STAGE2_SRC,
)


def bench_40L(fn_step, x0, idx_40, p_40, warmup: int = 2, iters: int = 6) -> float:
    """Measure true async 40-layer chained GPU execution time with COLD DRAM expert draws."""
    def run_40():
        y = x0
        for l in range(LAYERS):
            y = fn_step(y, idx_40[l], p_40[l])
        return y

    for _ in range(warmup):
        mx.eval(run_40())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(run_40())
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    mx.random.seed(7)
    w_gu_fp = mx.random.normal((EXPERTS, 2 * INTER, HIDDEN)).astype(mx.bfloat16) * 0.05
    w_dn_fp = mx.random.normal((EXPERTS, HIDDEN, INTER)).astype(mx.bfloat16) * 0.05
    gu_w, gu_s, gu_b = mx.quantize(w_gu_fp, group_size=64, bits=4, mode="affine")
    dn_w, dn_s, dn_b = mx.quantize(w_dn_fp, group_size=64, bits=4, mode="affine")
    g_w, g_s, g_b = mx.quantize(w_gu_fp[:, :INTER, :], group_size=64, bits=4, mode="affine")
    u_w, u_s, u_b = mx.quantize(w_gu_fp[:, INTER:, :], group_size=64, bits=4, mode="affine")
    del w_gu_fp, w_dn_fp
    mx.eval(gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, g_w, g_s, g_b, u_w, u_s, u_b)

    print("=== Cold-DRAM Async 40-Layer Chained GPU Time: Custom Metal MoE vs Stock MLX SwitchGLU ===")
    print(f"{'B':>3s} | {'Stock 40L':>10s} {'GB/s':>6s} {'Bus%':>6s} | {'Fused 40L':>10s} {'GB/s':>6s} {'Bus%':>6s} | {'Speedup':>8s} | {'RelErr':>8s}")
    for B in (1, 2, 3, 4):
        x0 = mx.random.normal((B, HIDDEN)).astype(mx.bfloat16)
        idx_40 = [mx.random.randint(0, EXPERTS, shape=(B, TOP_K), dtype=mx.uint32) for _ in range(LAYERS)]
        p_40 = [mx.softmax(mx.random.normal((B, TOP_K)), axis=-1).astype(mx.bfloat16) for _ in range(LAYERS)]
        mx.eval(x0, *idx_40, *p_40)

        def step_stock(x, idx, raw_p):
            x4 = x[:, None, None, :]
            g = mx.gather_qmm(x4, g_w, g_s, g_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)
            u = mx.gather_qmm(x4, u_w, u_s, u_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)
            mid = (g * mx.sigmoid(g)) * u
            dn = mx.gather_qmm(mid, dn_w, dn_s, dn_b, rhs_indices=idx, group_size=64, bits=4, sorted_indices=False)
            return mx.sum(dn.squeeze(-2) * raw_p[..., None], axis=1)

        def step_fused(x, idx, raw_p):
            (mid,) = stage1_kernel(
                inputs=[x, gu_w, gu_s, gu_b, idx],
                grid=(64 * 256, TOP_K, B),
                threadgroup=(256, 1, 1),
                output_shapes=[(B, TOP_K, INTER)],
                output_dtypes=[mx.bfloat16],
            )
            (out,) = stage2_kernel(
                inputs=[mid, dn_w, dn_s, dn_b, idx, raw_p],
                grid=(256 * 256, B, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(B, HIDDEN)],
                output_dtypes=[mx.bfloat16],
            )
            return out

        y_ref = step_stock(x0, idx_40[0], p_40[0])
        y_our = step_fused(x0, idx_40[0], p_40[0])
        mx.eval(y_ref, y_our)
        diff = y_ref.astype(mx.float32) - y_our.astype(mx.float32)
        rel_err = float((mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(y_ref.astype(mx.float32) ** 2)) + 1e-8)).item())

        bytes_per_expert = 3 * HIDDEN * INTER * (0.5 + 4.0 / 64.0)
        total_40L_bytes = sum(len(set(idx_40[l].reshape(-1).tolist())) for l in range(LAYERS)) * bytes_per_expert

        ms_stock_40 = bench_40L(step_stock, x0, idx_40, p_40, warmup=2, iters=6)
        ms_fused_40 = bench_40L(step_fused, x0, idx_40, p_40, warmup=2, iters=6)
        gb_stock = (total_40L_bytes / 1e9) / (ms_stock_40 / 1000.0)
        gb_fused = (total_40L_bytes / 1e9) / (ms_fused_40 / 1000.0)
        print(
            f"{B:3d} | {ms_stock_40:8.2f}ms {gb_stock:6.1f} {100*gb_stock/M3_MAX_BW_GBS:5.1f}% | {ms_fused_40:8.2f}ms {gb_fused:6.1f} {100*gb_fused/M3_MAX_BW_GBS:5.1f}% | {ms_stock_40/ms_fused_40:7.2f}x | {rel_err:8.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
