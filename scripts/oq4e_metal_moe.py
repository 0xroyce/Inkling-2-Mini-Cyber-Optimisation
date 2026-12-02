#!/usr/bin/env python3
"""
Custom Apple Silicon Metal Whole-MoE Fusion Kernel (`mlx.fast.metal_kernel`) for
oQ4e Qwen3.5-MoE / Qwen3.6-35B-A3B packs (e.g. Cyber-Tiel-Coder-35B-A3B-MTPLX).

v7 Hardware-SLC-Parallel + 2-Row/Simdgroup Zero-Copy Architecture (0.00 MB extra RAM):
  - Zero-copy separate buffers for `gate_proj` & `up_proj` (0 bytes extra RAM!).
  - Single-row-per-threadgroup (`b = grid.z / grid.y`): lets Apple M3 Max's 24 MB SLC
    automatically deduplicate repeated experts + shared_expert across concurrent verify
    rows in hardware at >1 TB/s with zero software dedup or register-spilling overhead!
  - 2 output rows / simdgroup (8 simdgroups = 16 rows/TG):
      * Cuts SRAM activation reads, xsum, and pre-scaling ALU in HALF!
      * Stage 1: 32 * 9 * M TGs (864 TGs at M=3)
      * Stage 2: 128 * M TGs (384 TGs at M=3 -> 12.8 TGs/core across all 30 M3 Max cores!)
  - Stage 1 stages x[b, 0..2047] ONCE into 8 KB SRAM; pre-scaled zero-shift qdot4
    for routed experts (4b gs=64) + uchar4 qdot8 for shared_expert (8b gs=128).
  - Stage 2 stages compact mid[b, 0..8, 0..511] into 9 KB SRAM and fuses all 8 routed
    down_proj + 9th shared_expert down_proj + weighted combine in ONE Metal launch!
"""

from __future__ import annotations

import mlx.core as mx

HIDDEN = 2048
INTER = 512
EXPERTS = 256
TOP_K = 8
SLOTS = TOP_K + 1  # 8 routed + 1 shared expert

# Stage 1: Grid = (32 * 256, 9, M), Threadgroup = (256, 1, 1)
#   8 simdgroups * 2 rows/sg = 16 output rows/TG -> 32 TGs cover INTER=512
_STAGE1_SRC = """
    constexpr uint K = 2048;
    constexpr uint INTER = 512;
    constexpr uint TOP_K = 8;
    constexpr uint SLOTS = 9;
    constexpr uint WPR4 = K / 8;     // 256 u32 words per row (4-bit)
    constexpr uint GPR4 = K / 64;    // 32 groups per row (gs=64)
    constexpr uint WPR8 = K / 4;     // 512 u32 words per row (8-bit)
    constexpr uint GPR8 = K / 128;   // 16 groups per row (gs=128)
    constexpr uint ROWS_PER_TG = 16; // 8 simdgroups * 2 rows/sg

    const uint tg_x = threadgroup_position_in_grid.x;   // 0..31
    const uint k_slot = threadgroup_position_in_grid.y; // 0..7 routed, 8 shared
    const uint b = threadgroup_position_in_grid.z;      // 0..M-1
    const uint sg = simdgroup_index_in_threadgroup;     // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint tid = thread_position_in_threadgroup.x;  // 0..255

    // Stage x[b, 0..2047] ONCE into 8 KB threadgroup SRAM (coalesced uint4)
    threadgroup float xs[K];
    const device bfloat* xb = x + size_t(b) * K;
    {
        const uint base = tid * 8;
        uint4 packed = *(const device uint4*)(xb + base);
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

    const uint out_n0 = tg_x * ROWS_PER_TG + sg * 2;
    const uint out_n1 = out_n0 + 1;
    float acc_g0 = 0.0f, acc_g1 = 0.0f;
    float acc_u0 = 0.0f, acc_u1 = 0.0f;

    if (k_slot < TOP_K) {
        constexpr float INV16   = 1.0f / 16.0f;
        constexpr float INV256  = 1.0f / 256.0f;
        constexpr float INV4096 = 1.0f / 4096.0f;

        const uint exp_id = idx[b * TOP_K + k_slot];
        const size_t r0 = size_t(exp_id) * INTER + out_n0;
        const size_t r1 = r0 + 1;
        const device uint2* wg0 = reinterpret_cast<const device uint2*>(w_g + r0 * WPR4);
        const device uint2* wg1 = reinterpret_cast<const device uint2*>(w_g + r1 * WPR4);
        const device uint2* wu0 = reinterpret_cast<const device uint2*>(w_u + r0 * WPR4);
        const device uint2* wu1 = reinterpret_cast<const device uint2*>(w_u + r1 * WPR4);

        const device bfloat* sg0 = s_g + r0 * GPR4;
        const device bfloat* bg0 = b_g + r0 * GPR4;
        const device bfloat* sg1 = s_g + r1 * GPR4;
        const device bfloat* bg1 = b_g + r1 * GPR4;
        const device bfloat* su0 = s_u + r0 * GPR4;
        const device bfloat* bu0 = b_u + r0 * GPR4;
        const device bfloat* su1 = s_u + r1 * GPR4;
        const device bfloat* bu1 = b_u + r1 * GPR4;

        for (uint step = 0; step < 4; ++step) {
            const uint w2_idx = step * 32 + lane;
            const uint g_idx = w2_idx >> 2;
            const uint col0 = w2_idx * 16;

            float xv[16];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; i += 4) {
                float v0 = xs[col0 + i + 0];
                float v1 = xs[col0 + i + 1];
                float v2 = xs[col0 + i + 2];
                float v3 = xs[col0 + i + 3];
                xsum += (v0 + v1) + (v2 + v3);
                xv[i + 0] = v0;
                xv[i + 1] = v1 * INV16;
                xv[i + 2] = v2 * INV256;
                xv[i + 3] = v3 * INV4096;
            }

            #define QDOT4_ACC(WP, SP, BP, ACC) { \
                uint2 ww = (WP)[w2_idx]; \
                ushort q0 = ushort(ww.x), q1 = ushort(ww.x >> 16); \
                ushort q2 = ushort(ww.y), q3 = ushort(ww.y >> 16); \
                float dot = \
                    xv[0]*float(q0 & 0x000Fu) + xv[1]*float(q0 & 0x00F0u) + xv[2]*float(q0 & 0x0F00u) + xv[3]*float(q0 & 0xF000u) + \
                    xv[4]*float(q1 & 0x000Fu) + xv[5]*float(q1 & 0x00F0u) + xv[6]*float(q1 & 0x0F00u) + xv[7]*float(q1 & 0xF000u) + \
                    xv[8]*float(q2 & 0x000Fu) + xv[9]*float(q2 & 0x00F0u) + xv[10]*float(q2 & 0x0F00u) + xv[11]*float(q2 & 0xF000u) + \
                    xv[12]*float(q3 & 0x000Fu) + xv[13]*float(q3 & 0x00F0u) + xv[14]*float(q3 & 0x0F00u) + xv[15]*float(q3 & 0xF000u); \
                (ACC) += dot * float((SP)[g_idx]) + xsum * float((BP)[g_idx]); \
            }
            QDOT4_ACC(wg0, sg0, bg0, acc_g0);
            QDOT4_ACC(wg1, sg1, bg1, acc_g1);
            QDOT4_ACC(wu0, su0, bu0, acc_u0);
            QDOT4_ACC(wu1, su1, bu1, acc_u1);
            #undef QDOT4_ACC
        }
    } else {
        // Shared expert (slot 8): 8-bit affine gs=128
        const device uint4* wg0 = reinterpret_cast<const device uint4*>(sh_g + size_t(out_n0) * WPR8);
        const device uint4* wg1 = reinterpret_cast<const device uint4*>(sh_g + size_t(out_n1) * WPR8);
        const device uint4* wu0 = reinterpret_cast<const device uint4*>(sh_u + size_t(out_n0) * WPR8);
        const device uint4* wu1 = reinterpret_cast<const device uint4*>(sh_u + size_t(out_n1) * WPR8);

        const device bfloat* sg0 = sh_s_g + size_t(out_n0) * GPR8;
        const device bfloat* bg0 = sh_b_g + size_t(out_n0) * GPR8;
        const device bfloat* sg1 = sh_s_g + size_t(out_n1) * GPR8;
        const device bfloat* bg1 = sh_b_g + size_t(out_n1) * GPR8;
        const device bfloat* su0 = sh_s_u + size_t(out_n0) * GPR8;
        const device bfloat* bu0 = sh_b_u + size_t(out_n0) * GPR8;
        const device bfloat* su1 = sh_s_u + size_t(out_n1) * GPR8;
        const device bfloat* bu1 = sh_b_u + size_t(out_n1) * GPR8;

        for (uint step = 0; step < 4; ++step) {
            const uint w4_idx = step * 32 + lane;
            const uint g_idx = w4_idx >> 3;
            const uint col0 = w4_idx * 16;

            float xv[16];
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                float v = xs[col0 + i];
                xv[i] = v;
                xsum += v;
            }

            #define QDOT8_ACC(WP, SP, BP, ACC) { \
                uint4 ww = (WP)[w4_idx]; \
                uchar4 c0 = as_type<uchar4>(ww.x), c1 = as_type<uchar4>(ww.y); \
                uchar4 c2 = as_type<uchar4>(ww.z), c3 = as_type<uchar4>(ww.w); \
                float dot = \
                    xv[0]*float(c0.x) + xv[1]*float(c0.y) + xv[2]*float(c0.z) + xv[3]*float(c0.w) + \
                    xv[4]*float(c1.x) + xv[5]*float(c1.y) + xv[6]*float(c1.z) + xv[7]*float(c1.w) + \
                    xv[8]*float(c2.x) + xv[9]*float(c2.y) + xv[10]*float(c2.z) + xv[11]*float(c2.w) + \
                    xv[12]*float(c3.x) + xv[13]*float(c3.y) + xv[14]*float(c3.z) + xv[15]*float(c3.w); \
                (ACC) += dot * float((SP)[g_idx]) + xsum * float((BP)[g_idx]); \
            }
            QDOT8_ACC(wg0, sg0, bg0, acc_g0);
            QDOT8_ACC(wg1, sg1, bg1, acc_g1);
            QDOT8_ACC(wu0, su0, bu0, acc_u0);
            QDOT8_ACC(wu1, su1, bu1, acc_u1);
            #undef QDOT8_ACC
        }
    }

    acc_g0 = simd_sum(acc_g0);
    acc_g1 = simd_sum(acc_g1);
    acc_u0 = simd_sum(acc_u0);
    acc_u1 = simd_sum(acc_u1);
    if (lane == 0) {
        size_t base = (size_t(b) * SLOTS + k_slot) * INTER;
        float g0 = float(bfloat(acc_g0)), u0 = float(bfloat(acc_u0));
        float g1 = float(bfloat(acc_g1)), u1 = float(bfloat(acc_u1));
        mid[base + out_n0] = bfloat((g0 / (1.0f + metal::exp(-g0))) * u0);
        mid[base + out_n1] = bfloat((g1 / (1.0f + metal::exp(-g1))) * u1);
    }
"""

# Stage 2: Grid = (128 * 256, M, 1), Threadgroup = (256, 1, 1)
#   8 simdgroups * 2 rows/sg = 16 output rows/TG -> 128*M TGs (384 TGs at M=3)
_STAGE2_SRC = """
    constexpr uint K = 512;
    constexpr uint HIDDEN = 2048;
    constexpr uint TOP_K = 8;
    constexpr uint SLOTS = 9;
    constexpr uint WPR4 = K / 8;     // 64 u32 = 32 uint2 (4-bit)
    constexpr uint GPR4 = K / 64;    // 8 groups
    constexpr uint WPR8 = K / 4;     // 128 u32 = 32 uint4 (8-bit)
    constexpr uint GPR8 = K / 128;   // 4 groups
    constexpr uint ROWS_PER_TG = 16; // 8 simdgroups * 2 rows/sg

    const uint tg_x = threadgroup_position_in_grid.x; // 0..127
    const uint b = threadgroup_position_in_grid.y;    // 0..M-1
    const uint sg = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = thread_position_in_threadgroup.x;// 0..255

    threadgroup bfloat ms[SLOTS * K];
    threadgroup uint eids[TOP_K];
    threadgroup float pr[SLOTS];

    const device bfloat* mb = mid + size_t(b) * (SLOTS * K);
    for (uint j = tid * 8; j < SLOTS * K; j += 256 * 8) {
        *(threadgroup uint4*)(ms + j) = *(const device uint4*)(mb + j);
    }
    if (tid < TOP_K) {
        eids[tid] = idx[b * TOP_K + tid];
        pr[tid] = float(probs[b * TOP_K + tid]);
    }
    if (tid == TOP_K) {
        pr[TOP_K] = float(sh_gate[b]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_n0 = tg_x * ROWS_PER_TG + sg * 2;
    const uint out_n1 = out_n0 + 1;
    const uint col0 = lane * 16;
    const uint g4_idx = lane >> 2;
    const uint g8_idx = lane >> 3;

    constexpr float INV16   = 1.0f / 16.0f;
    constexpr float INV256  = 1.0f / 256.0f;
    constexpr float INV4096 = 1.0f / 4096.0f;

    float total0 = 0.0f;
    float total1 = 0.0f;

    // 8 routed experts (4-bit affine gs=64)
    for (uint k = 0; k < TOP_K; ++k) {
        const uint exp_id = eids[k];
        const size_t r0 = size_t(exp_id) * HIDDEN + out_n0;
        const size_t r1 = r0 + 1;

        const device uint2* wd0 = reinterpret_cast<const device uint2*>(w_dn + r0 * WPR4);
        const device uint2* wd1 = reinterpret_cast<const device uint2*>(w_dn + r1 * WPR4);
        uint2 ww0 = wd0[lane];
        uint2 ww1 = wd1[lane];
        float sc0 = float(s_dn[r0 * GPR4 + g4_idx]);
        float bi0 = float(b_dn[r0 * GPR4 + g4_idx]);
        float sc1 = float(s_dn[r1 * GPR4 + g4_idx]);
        float bi1 = float(b_dn[r1 * GPR4 + g4_idx]);

        const threadgroup bfloat* mk = ms + k * K + col0;
        float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;

        #define ACC4_2R(OFF, Q0S, Q1S) { \
            float v0 = float(mk[(OFF) + 0]); \
            float v1 = float(mk[(OFF) + 1]); \
            float v2 = float(mk[(OFF) + 2]); \
            float v3 = float(mk[(OFF) + 3]); \
            xsum += (v0 + v1) + (v2 + v3); \
            v1 *= INV16; v2 *= INV256; v3 *= INV4096; \
            ushort q0 = (Q0S), q1 = (Q1S); \
            d0 += v0*float(q0 & 0x000Fu) + v1*float(q0 & 0x00F0u) + v2*float(q0 & 0x0F00u) + v3*float(q0 & 0xF000u); \
            d1 += v0*float(q1 & 0x000Fu) + v1*float(q1 & 0x00F0u) + v2*float(q1 & 0x0F00u) + v3*float(q1 & 0xF000u); \
        }
        ACC4_2R(0,  ushort(ww0.x),       ushort(ww1.x));
        ACC4_2R(4,  ushort(ww0.x >> 16), ushort(ww1.x >> 16));
        ACC4_2R(8,  ushort(ww0.y),       ushort(ww1.y));
        ACC4_2R(12, ushort(ww0.y >> 16), ushort(ww1.y >> 16));
        #undef ACC4_2R

        float p0 = simd_sum(d0 * sc0 + xsum * bi0);
        float p1 = simd_sum(d1 * sc1 + xsum * bi1);
        if (lane == 0) {
            float w = pr[k];
            total0 += float(bfloat(p0)) * w;
            total1 += float(bfloat(p1)) * w;
        }
    }

    // 9th slot: shared_expert down_proj (8-bit affine gs=128)
    {
        const device uint4* wd0 = reinterpret_cast<const device uint4*>(sh_dn + size_t(out_n0) * WPR8);
        const device uint4* wd1 = reinterpret_cast<const device uint4*>(sh_dn + size_t(out_n1) * WPR8);
        uint4 ww0 = wd0[lane];
        uint4 ww1 = wd1[lane];
        float sc0 = float(sh_s_dn[size_t(out_n0) * GPR8 + g8_idx]);
        float bi0 = float(sh_b_dn[size_t(out_n0) * GPR8 + g8_idx]);
        float sc1 = float(sh_s_dn[size_t(out_n1) * GPR8 + g8_idx]);
        float bi1 = float(sh_b_dn[size_t(out_n1) * GPR8 + g8_idx]);

        const threadgroup bfloat* mk = ms + TOP_K * K + col0;
        float d0 = 0.0f, d1 = 0.0f, xsum = 0.0f;
        #define ACC8_2R(OFF, W0W, W1W) { \
            float v0 = float(mk[(OFF) + 0]); \
            float v1 = float(mk[(OFF) + 1]); \
            float v2 = float(mk[(OFF) + 2]); \
            float v3 = float(mk[(OFF) + 3]); \
            xsum += (v0 + v1) + (v2 + v3); \
            uchar4 c0 = as_type<uchar4>(W0W), c1 = as_type<uchar4>(W1W); \
            d0 += v0*float(c0.x) + v1*float(c0.y) + v2*float(c0.z) + v3*float(c0.w); \
            d1 += v0*float(c1.x) + v1*float(c1.y) + v2*float(c1.z) + v3*float(c1.w); \
        }
        ACC8_2R(0,  ww0.x, ww1.x);
        ACC8_2R(4,  ww0.y, ww1.y);
        ACC8_2R(8,  ww0.z, ww1.z);
        ACC8_2R(12, ww0.w, ww1.w);
        #undef ACC8_2R

        float p0 = simd_sum(d0 * sc0 + xsum * bi0);
        float p1 = simd_sum(d1 * sc1 + xsum * bi1);
        if (lane == 0) {
            float w = pr[TOP_K];
            total0 += float(bfloat(p0)) * w;
            total1 += float(bfloat(p1)) * w;
        }
    }

    if (lane == 0) {
        out[size_t(b) * HIDDEN + out_n0] = bfloat(total0);
        out[size_t(b) * HIDDEN + out_n1] = bfloat(total1);
    }
"""

_STAGE1_KERNEL = None
_STAGE2_KERNEL = None


def _get_kernels():
    global _STAGE1_KERNEL, _STAGE2_KERNEL
    if _STAGE1_KERNEL is None:
        _STAGE1_KERNEL = mx.fast.metal_kernel(
            name="oq4e_whole_moe_stage1_v7",
            input_names=[
                "x",
                "w_g", "s_g", "b_g",
                "w_u", "s_u", "b_u",
                "sh_g", "sh_s_g", "sh_b_g",
                "sh_u", "sh_s_u", "sh_b_u",
                "idx",
            ],
            output_names=["mid"],
            source=_STAGE1_SRC,
        )
        _STAGE2_KERNEL = mx.fast.metal_kernel(
            name="oq4e_whole_moe_stage2_v7",
            input_names=[
                "mid",
                "w_dn", "s_dn", "b_dn",
                "sh_dn", "sh_s_dn", "sh_b_dn",
                "idx", "probs", "sh_gate",
            ],
            output_names=["out"],
            source=_STAGE2_SRC,
        )
    return _STAGE1_KERNEL, _STAGE2_KERNEL


def _matches_oq4e_block(block) -> bool:
    sw = getattr(block, "switch_mlp", None)
    sh = getattr(block, "shared_expert", None)
    if sw is None or sh is None:
        return False
    gp, up, dp = getattr(sw, "gate_proj", None), getattr(sw, "up_proj", None), getattr(sw, "down_proj", None)
    sg, su, sd = getattr(sh, "gate_proj", None), getattr(sh, "up_proj", None), getattr(sh, "down_proj", None)
    if any(m is None for m in (gp, up, dp, sg, su, sd)):
        return False
    if not (
        getattr(gp, "bits", None) == 4 and getattr(gp, "group_size", None) == 64
        and getattr(up, "bits", None) == 4 and getattr(up, "group_size", None) == 64
        and getattr(dp, "bits", None) == 4 and getattr(dp, "group_size", None) == 64
        and getattr(sg, "bits", None) == 8 and getattr(sg, "group_size", None) == 128
        and getattr(su, "bits", None) == 8 and getattr(su, "group_size", None) == 128
        and getattr(sd, "bits", None) == 8 and getattr(sd, "group_size", None) == 128
    ):
        return False
    return (
        tuple(gp.weight.shape) == (EXPERTS, INTER, HIDDEN // 8)
        and tuple(dp.weight.shape) == (EXPERTS, HIDDEN, INTER // 8)
        and tuple(sg.weight.shape) == (INTER, HIDDEN // 4)
        and tuple(sd.weight.shape) == (HIDDEN, INTER // 4)
        and int(getattr(block, "top_k", 0)) == TOP_K
    )


def install_oq4e_metal_moe(model, *, max_fused_rows: int = 4) -> int:
    """
    Patch every matching Qwen3.5-MoE SparseMoeBlock (trunk + MTP!) to run our v7
    hardware-SLC-parallel 2-row/sg zero-copy Metal Whole-MoE kernel on M = 1..max_fused_rows.
    Uses 0.00 MB extra RAM!
    """
    s1_k, s2_k = _get_kernels()
    tm = getattr(model, "language_model", model)
    blocks = []
    if hasattr(tm, "model") and hasattr(tm.model, "layers"):
        for layer in tm.model.layers:
            if hasattr(layer, "mlp") and _matches_oq4e_block(layer.mlp):
                blocks.append(layer.mlp)
    if hasattr(tm, "mtp") and hasattr(tm.mtp, "layers"):
        for layer in tm.mtp.layers:
            if hasattr(layer, "mlp") and _matches_oq4e_block(layer.mlp):
                blocks.append(layer.mlp)

    patched = 0
    cls_cache: dict[tuple[type, bool], type] = {}

    for block in blocks:
        if getattr(block, "_oq4e_metal_moe_installed", False):
            continue
        sw = block.switch_mlp
        sh = block.shared_expert

        refs = (
            sw.gate_proj.weight, sw.gate_proj.scales, sw.gate_proj.biases,
            sw.up_proj.weight, sw.up_proj.scales, sw.up_proj.biases,
            sh.gate_proj.weight, sh.gate_proj.scales, sh.gate_proj.biases,
            sh.up_proj.weight, sh.up_proj.scales, sh.up_proj.biases,
            sw.down_proj.weight, sw.down_proj.scales, sw.down_proj.biases,
            sh.down_proj.weight, sh.down_proj.scales, sh.down_proj.biases,
        )

        orig_cls = block.__class__
        norm_topk = bool(block.norm_topk_prob)
        cache_key = (orig_cls, norm_topk)
        fused_cls = cls_cache.get(cache_key)
        if fused_cls is None:
            class _FusedOQ4eMoeBlock(orig_cls):
                def __call__(self, x: mx.array) -> mx.array:
                    if self.sharding_group is not None or x.dtype != mx.bfloat16:
                        return orig_cls.__call__(self, x)
                    orig_shape = x.shape
                    M = x.size // HIDDEN
                    if M < 1 or M > max_fused_rows:
                        return orig_cls.__call__(self, x)

                    x2 = x.reshape(M, HIDDEN)
                    gates = mx.softmax(self.gate(x2), axis=-1, precise=True)
                    inds = mx.argpartition(gates, kth=-TOP_K, axis=-1)[..., -TOP_K:]
                    scores = mx.take_along_axis(gates, inds, axis=-1)
                    if norm_topk:
                        scores = scores / scores.sum(axis=-1, keepdims=True)
                    inds_u32 = inds.astype(mx.uint32)
                    scores_bf = scores.astype(mx.bfloat16)
                    sh_g = mx.sigmoid(self.shared_expert_gate(x2)).reshape(M).astype(mx.bfloat16)

                    p = self._oq4e_refs
                    (mid,) = s1_k(
                        inputs=[
                            x2,
                            p[0], p[1], p[2],
                            p[3], p[4], p[5],
                            p[6], p[7], p[8],
                            p[9], p[10], p[11],
                            inds_u32,
                        ],
                        grid=(32 * 256, SLOTS, M),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(M, SLOTS, INTER)],
                        output_dtypes=[mx.bfloat16],
                    )
                    (out,) = s2_k(
                        inputs=[
                            mid,
                            p[12], p[13], p[14],
                            p[15], p[16], p[17],
                            inds_u32, scores_bf, sh_g,
                        ],
                        grid=(128 * 256, M, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(M, HIDDEN)],
                        output_dtypes=[mx.bfloat16],
                    )
                    return out.reshape(orig_shape)

            cls_cache[cache_key] = _FusedOQ4eMoeBlock
            fused_cls = _FusedOQ4eMoeBlock

        object.__setattr__(block, "_oq4e_refs", refs)
        object.__setattr__(block, "_oq4e_metal_moe_installed", True)
        block.__class__ = fused_cls
        patched += 1

    return patched


if __name__ == "__main__":
    print("Run profile_tiel_35b.py to benchmark cold-DRAM 40L latency on Cyber-Tiel-Coder-35B-A3B.")
