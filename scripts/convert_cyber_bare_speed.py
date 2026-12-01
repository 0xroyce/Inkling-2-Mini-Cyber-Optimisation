#!/usr/bin/env python3
"""
Convert a spliced Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed pack locally into a
Cyber-Preserving Bare-Speed pack (~14.8 GiB, ~1.2 GiB less RAM, ~1.4 GB less read per MTP round)
without re-downloading 15+ GB from Hugging Face.

Modes:
  - cyber-bare-speed (default):
      * model.llm.embed.weight   : BF16  -> 4-bit affine (gs=64, MSE-optimal)   [-666 MB RAM]
      * model.llm.unembed.weight : 8-bit -> 4-bit affine (gs=64, MSE-optimal)   [-232 MB RAM, -926 MB/D3 round]
      * 124 non-Cyber attn mats  : 8-bit -> 4-bit affine (gs=64, MSE-optimal)   [-320 MB RAM, -488 MB/pass]
      * 20 Cyber LoRA wo_ud mats : KEPT BIT-IDENTICAL AT 8-bit (layers 4..23)   [preserves cos 0.80-0.92 vs 0.16-0.23 at 4-bit]
      * 128 NVFP4 MoE experts    : KEPT BIT-IDENTICAL
      * 422 vision BF16 tensors  : KEPT BIT-IDENTICAL
      * 54 mtp.safetensors       : KEPT BIT-IDENTICAL (hardlinked)
  - head4-only:
      * Only embed + unembed converted to 4-bit (gs=64, MSE-optimal); all 144 attention matrices stay 8-bit.
  - full-bare-speed:
      * All 146 matrices (embed, unembed, all 144 attention projections including Cyber wo_ud) to 4-bit (gs=64).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np

_DTYPE_SIZES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "U32": 4,
    "I32": 4,
    "I64": 8,
}

_CYBER_WO_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.attn\.wo_ud\.weight$")
_ATTN_PROJ_RE = re.compile(
    r"^model\.llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wr_du|gate_attn|wo_ud)\.weight$"
)
EMBED_KEY = "model.llm.embed.weight"
UNEMBED_KEY = "model.llm.unembed.weight"


def _nbytes(dtype: str, shape: list[int]) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    return count * _DTYPE_SIZES[dtype]


def _read_header(path: Path) -> tuple[int, dict, dict]:
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    meta = header.pop("__metadata__", {})
    return 8 + size, header, meta


def _read_tensor_bytes(path: Path, data_start: int, entry: dict) -> bytes:
    begin, end = entry["data_offsets"]
    with path.open("rb") as f:
        f.seek(data_start + begin)
        raw = f.read(end - begin)
    if len(raw) != end - begin:
        raise ValueError(f"Truncated tensor read from {path}")
    return raw


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16(values: np.ndarray) -> np.ndarray:
    words = np.ascontiguousarray(values, np.float32).view(np.uint32)
    return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def _round_bf16(values: np.ndarray) -> np.ndarray:
    return _bf16_to_f32(_f32_to_bf16(values))


def _pack_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    per = 32 // bits
    words = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per, per).astype(np.uint32)
    shifts = np.arange(per, dtype=np.uint32) * np.uint32(bits)
    return np.bitwise_or.reduce(words << shifts, axis=-1)


def _dequantize_affine(
    codes_u32: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray, bits: int, group_size: int
) -> np.ndarray:
    per = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    shifts = np.arange(per, dtype=np.uint32) * np.uint32(bits)
    q = ((codes_u32[..., None] >> shifts) & mask).reshape(codes_u32.shape[0], -1).astype(np.float32)
    sc = _bf16_to_f32(scales_u16).repeat(group_size, axis=-1)
    bi = _bf16_to_f32(biases_u16).repeat(group_size, axis=-1)
    return q * sc + bi


def _mse_quantize_chunk(block: np.ndarray, bits: int, group_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    rows, cols = block.shape
    x = block.reshape(-1, group_size)
    levels = float((1 << bits) - 1)
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    centre = (hi + lo) * 0.5
    half = (hi - lo) * 0.5

    best_err = best_scale = best_bias = best_codes = None
    for shrink in (1.0, 0.95, 0.9, 0.85, 0.8):
        scale = np.maximum(2.0 * shrink * half / levels, 1e-12).astype(np.float32)
        bias = (centre - shrink * half).astype(np.float32)
        for _ in range(3):
            codes = np.clip(np.rint((x - bias) / scale), 0, levels)
            mean_codes = codes.mean(axis=1, keepdims=True)
            mean_x = x.mean(axis=1, keepdims=True)
            spread = codes - mean_codes
            var = np.square(spread).sum(axis=1, keepdims=True)
            cov = (spread * (x - mean_x)).sum(axis=1, keepdims=True)
            fit = cov / np.where(var > 0, var, 1.0)
            ok = (var > 0) & (fit > 1e-12)
            scale = np.where(ok, fit, scale).astype(np.float32)
            bias = np.where(ok, mean_x - fit * mean_codes, bias).astype(np.float32)
        scale16 = _round_bf16(scale)
        bias16 = _round_bf16(bias)
        scale16 = np.where(scale16 > 0, scale16, np.float32(1e-12))
        codes = np.clip(np.rint((x - bias16) / scale16), 0, levels)
        err = np.square(scale16 * codes + bias16 - x).sum(axis=1, keepdims=True)
        if best_err is None:
            best_err, best_scale, best_bias, best_codes = err, scale16, bias16, codes
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_scale = np.where(better, scale16, best_scale)
            best_bias = np.where(better, bias16, best_bias)
            best_codes = np.where(better, codes, best_codes)

    packed = _pack_codes(best_codes.astype(np.uint8).reshape(rows, cols), bits)
    scales_u16 = _f32_to_bf16(best_scale).reshape(rows, cols // group_size)
    biases_u16 = _f32_to_bf16(best_bias).reshape(rows, cols // group_size)
    sq_err = float(best_err.sum(dtype=np.float64))
    sq_norm = float(np.square(x, dtype=np.float64).sum())
    return packed, scales_u16, biases_u16, sq_err, sq_norm


def affine_quantize_mse(
    w: np.ndarray, bits: int = 4, group_size: int = 64, workers: int = 8, rows_per_chunk: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rows, cols = w.shape
    chunks = [
        np.ascontiguousarray(w[start : start + rows_per_chunk], np.float32)
        for start in range(0, rows, rows_per_chunk)
    ]
    if len(chunks) == 1 or workers <= 1:
        results = [_mse_quantize_chunk(c, bits, group_size) for c in chunks]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
            results = list(pool.map(lambda c: _mse_quantize_chunk(c, bits, group_size), chunks))

    codes = np.concatenate([r[0] for r in results], axis=0)
    scales = np.concatenate([r[1] for r in results], axis=0)
    biases = np.concatenate([r[2] for r in results], axis=0)
    sq_err = sum(r[3] for r in results)
    sq_norm = sum(r[4] for r in results)
    rel_rms = (sq_err / sq_norm) ** 0.5 if sq_norm > 0 else 0.0
    return codes, scales, biases, rel_rms


def _should_quantize_to_4bit(key: str, mode: str) -> bool:
    if key in (EMBED_KEY, UNEMBED_KEY):
        return True
    if mode == "head4-only":
        return False
    m = _ATTN_PROJ_RE.fullmatch(key)
    if not m:
        return False
    if mode == "full-bare-speed":
        return True
    if mode == "cyber-bare-speed":
        m_wo = _CYBER_WO_RE.fullmatch(key)
        if m_wo and 4 <= int(m_wo.group(1)) <= 23:
            return False  # Preserve the 20 Cyber LoRA target matrices at 8-bit!
        return True
    raise ValueError(f"Unknown mode: {mode}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _stream_copy_producer(path: Path, data_start: int, entry: dict):
    def produce():
        begin, end = entry["data_offsets"]
        with path.open("rb") as f:
            f.seek(data_start + begin)
            remaining = end - begin
            while remaining:
                data = f.read(min(remaining, 16 * 1024 * 1024))
                if not data:
                    raise ValueError(f"Truncated stream read from {path}")
                remaining -= len(data)
                yield data

    return produce


def _write_shard(path: Path, entries: list[tuple[str, str, list[int], object]], metadata: dict) -> int:
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    for name, dtype, shape, _ in entries:
        size = _nbytes(dtype, shape)
        header[name] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [offset, offset + size]}
        offset += size
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw_hdr += b" " * (-len(raw_hdr) % 8)
    with path.open("wb") as out:
        out.write(len(raw_hdr).to_bytes(8, "little"))
        out.write(raw_hdr)
        for name, dtype, shape, producer in entries:
            expected = _nbytes(dtype, shape)
            written = 0
            for chunk in producer():
                out.write(chunk)
                written += len(chunk)
            if written != expected:
                raise ValueError(f"{name}: wrote {written} bytes, expected {expected}")
    return offset


def convert_pack(
    src_dir: Path,
    out_dir: Path,
    mode: str = "cyber-bare-speed",
    workers: int = 8,
    update_sha256: bool = True,
) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text())
    prec: dict[str, dict] = dict(cfg.get("mtplx_inkling_precision", {}))
    index = json.loads((src_dir / "model.safetensors.index.json").read_text())
    src_weight_map: dict[str, str] = index["weight_map"]
    all_shards = sorted(set(src_weight_map.values()))

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy metadata & tokenizer files, hardlink mtp.safetensors
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name in all_shards or item.name in {
            "SHA256SUMS",
            "config.json",
            "model.safetensors.index.json",
            "mtplx-pack.json",
        }:
            continue
        dst = out_dir / item.name
        if item.name.endswith(".safetensors"):
            if dst.exists():
                dst.unlink()
            try:
                os.link(item, dst)
            except OSError:
                shutil.copy2(item, dst)
        else:
            shutil.copy2(item, dst)

    new_weight_map: dict[str, str] = {}
    total_tensor_bytes = 0
    quant_stats: dict[str, dict] = {}
    kept_cyber_8bit: list[str] = []

    for shard_name in all_shards:
        src_shard = src_dir / shard_name
        dst_shard = out_dir / shard_name
        data_start, hdr, meta = _read_header(src_shard)

        shard_targets = [k for k in hdr if _should_quantize_to_4bit(k, mode)]
        if not shard_targets:
            print(f"[{shard_name}] No 4-bit targets -> hardlinking unchanged shard", flush=True)
            if dst_shard.exists():
                dst_shard.unlink()
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                shutil.copy2(src_shard, dst_shard)
            for k, entry in hdr.items():
                new_weight_map[k] = shard_name
                total_tensor_bytes += _nbytes(entry["dtype"], entry["shape"])
                m_wo = _CYBER_WO_RE.fullmatch(k)
                if m_wo and 4 <= int(m_wo.group(1)) <= 23 and k in prec:
                    kept_cyber_8bit.append(k)
            continue

        print(f"[{shard_name}] Converting {len(shard_targets)} matrices to 4-bit MSE (gs=64)...", flush=True)
        skip_aux = {f"{k}.mtplx_scales" for k in shard_targets} | {f"{k}.mtplx_biases" for k in shard_targets}
        entries: list[tuple[str, str, list[int], object]] = []

        for key, entry in hdr.items():
            if key in skip_aux:
                continue
            if _CYBER_WO_RE.fullmatch(key) and key in prec and not _should_quantize_to_4bit(key, mode):
                kept_cyber_8bit.append(key)

            if key in shard_targets:
                if key in prec:
                    src_bits = int(prec[key]["bits"])
                    src_gs = int(prec[key]["group_size"])
                    c_u32 = np.frombuffer(_read_tensor_bytes(src_shard, data_start, entry), "<u4").reshape(entry["shape"])
                    s_entry = hdr[f"{key}.mtplx_scales"]
                    b_entry = hdr[f"{key}.mtplx_biases"]
                    s_u16 = np.frombuffer(_read_tensor_bytes(src_shard, data_start, s_entry), "<u2").reshape(s_entry["shape"])
                    b_u16 = np.frombuffer(_read_tensor_bytes(src_shard, data_start, b_entry), "<u2").reshape(b_entry["shape"])
                    w_f32 = _dequantize_affine(c_u32, s_u16, b_u16, src_bits, src_gs)
                    src_desc = f"{src_bits}b_gs{src_gs}"
                elif entry["dtype"] == "BF16":
                    u16 = np.frombuffer(_read_tensor_bytes(src_shard, data_start, entry), "<u2").reshape(entry["shape"])
                    w_f32 = _bf16_to_f32(u16)
                    src_desc = "BF16"
                else:
                    raise ValueError(f"Unsupported source dtype for {key}: {entry['dtype']}")

                t_mat = time.perf_counter()
                codes, scales, biases, rel_rms = affine_quantize_mse(w_f32, bits=4, group_size=64, workers=workers)
                dt_mat = time.perf_counter() - t_mat
                del w_f32

                prec[key] = {"bits": 4, "group_size": 64}
                quant_stats[key] = {
                    "from": src_desc,
                    "to": "4b_gs64_mse",
                    "logical_shape": [int(codes.shape[0]), int(codes.shape[1] * 8)],
                    "relative_rms_error": round(rel_rms, 5),
                }
                if key in (EMBED_KEY, UNEMBED_KEY):
                    print(f"  {key}: {src_desc} -> 4-bit MSE (rms={rel_rms:.4f}, {dt_mat:.1f}s)", flush=True)

                c_bytes = codes.tobytes()
                s_bytes = scales.tobytes()
                b_bytes = biases.tobytes()
                entries.append((key, "U32", list(codes.shape), lambda b=c_bytes: (b,)))
                entries.append((f"{key}.mtplx_scales", "BF16", list(scales.shape), lambda b=s_bytes: (b,)))
                entries.append((f"{key}.mtplx_biases", "BF16", list(biases.shape), lambda b=b_bytes: (b,)))
            else:
                entries.append(
                    (key, entry["dtype"], entry["shape"], _stream_copy_producer(src_shard, data_start, entry))
                )

        shard_bytes = _write_shard(dst_shard, entries, meta or {"format": "mlx"})
        total_tensor_bytes += shard_bytes
        for name, _, _, _ in entries:
            new_weight_map[name] = shard_name
        print(f"  wrote {shard_name} ({dst_shard.stat().st_size / 1e9:.3f} GB)", flush=True)

    # Write updated config.json
    cfg["mtplx_inkling_precision"] = dict(sorted(prec.items()))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # Write updated model.safetensors.index.json
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_tensor_bytes}, "weight_map": new_weight_map},
            indent=2,
        )
        + "\n"
    )

    # Write updated mtplx-pack.json
    pack_meta = json.loads((src_dir / "mtplx-pack.json").read_text())
    bit_counts = Counter(str(v["bits"]) for v in prec.values())
    weight_bytes = sum((out_dir / s).stat().st_size for s in all_shards) + (out_dir / "mtp.safetensors").stat().st_size
    pack_meta["display_name"] = {
        "cyber-bare-speed": "Inkling 2 Mini Cyber Bare Speed (8-bit Cyber LoRA preserved)",
        "head4-only": "Inkling 2 Mini Cyber Speed + 4-bit Head",
        "full-bare-speed": "Inkling 2 Mini Cyber Full Bare Speed",
    }[mode]
    pack_meta["recipe"] = "bare-speed" if mode != "head4-only" else "speed"
    pack_meta["target_tensors"] = len(new_weight_map)
    pack_meta["weight_bytes"] = weight_bytes
    pack_meta["matrix_bit_counts"] = dict(sorted(bit_counts.items()))
    (out_dir / "mtplx-pack.json").write_text(json.dumps(pack_meta, indent=2) + "\n")

    # Write conversion manifest
    (out_dir / "CYBER_BARE_SPEED_MANIFEST.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "source_pack": src_dir.name,
                "converted_matrices": len(quant_stats),
                "preserved_8bit_cyber_wo_ud": sorted(kept_cyber_8bit),
                "matrix_bit_counts": pack_meta["matrix_bit_counts"],
                "total_weight_gb": round(weight_bytes / 1e9, 3),
                "matrices": quant_stats,
            },
            indent=2,
        )
        + "\n"
    )

    if update_sha256:
        print("Writing updated SHA256SUMS...", flush=True)
        lines = []
        for item in sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
            rel = item.relative_to(out_dir).as_posix()
            lines.append(f"{_sha256_file(item)}  {rel}\n")
        (out_dir / "SHA256SUMS").write_text("".join(lines))

    elapsed = time.perf_counter() - t0
    print(
        f"\nReady: {out_dir} ({weight_bytes / 1e9:.2f} GB, bits={pack_meta['matrix_bit_counts']}, "
        f"kept_cyber_8bit={len(kept_cyber_8bit)}) in {elapsed:.1f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed into Cyber-Preserving Bare-Speed."
    )
    parser.add_argument("--src-dir", default="models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed")
    parser.add_argument("--out-dir", default="models/Inkling-2-Mini-Cyber-MTPLX-Bare-Speed")
    parser.add_argument(
        "--mode",
        choices=("cyber-bare-speed", "head4-only", "full-bare-speed"),
        default="cyber-bare-speed",
        help="Precision layout: cyber-bare-speed keeps the 20 Cyber LoRA wo_ud matrices at 8-bit.",
    )
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()

    convert_pack(
        src_dir=Path(args.src_dir),
        out_dir=Path(args.out_dir),
        mode=args.mode,
        workers=args.workers,
        update_sha256=not args.skip_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
