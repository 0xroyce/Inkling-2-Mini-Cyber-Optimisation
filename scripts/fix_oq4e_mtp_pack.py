#!/usr/bin/env python3
"""
Fix embedded-MTP oQ4e / MLX Qwen3.5-MoE packs (e.g. Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP)
so mlx-lm / mtplx never double-shifts trunk RMSNorm weights by +1.0!

Why this is needed:
  mlx-lm's qwen3_5_moe.Model.sanitize() checks whether any `mtp.*` key is present in the
  trunk safetensors shards; if so, it assumes raw zero-centered HF norms and adds +1.0 to
  EVERY trunk norm weight. oQ4e-MTP exports already store absolute (+1.0) trunk norms while
  leaving `language_model.mtp.*` embedded inside the shards -> double-shift (+2.0/+3.6) ->
  gibberish trunk output and ~0-6% MTP acceptance!

Moving the 42 `language_model.mtp.*` tensors byte-for-byte into `mtp.safetensors` (sidecar)
leaves the trunk shards 100% free of `mtp.*` keys -> exact trunk norms + full native MTP!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

_DTYPE_SIZES = {
    "BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1,
    "F8_E4M3": 1, "U32": 4, "I32": 4, "I64": 8,
}


def _nbytes(dtype: str, shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * _DTYPE_SIZES[dtype]


def _read_header(path: Path) -> tuple[int, dict, dict]:
    with path.open("rb") as f:
        sz = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(sz))
    meta = hdr.pop("__metadata__", {})
    return 8 + sz, hdr, meta


def _copier(path: Path, data_start: int, entry: dict):
    def produce():
        b0, b1 = entry["data_offsets"]
        with path.open("rb") as f:
            f.seek(data_start + b0)
            rem = b1 - b0
            while rem:
                chunk = f.read(min(rem, 16 * 1024 * 1024))
                if not chunk:
                    raise ValueError(f"Truncated read from {path}")
                rem -= len(chunk)
                yield chunk
    return produce


def _write_safetensors(path: Path, entries: list[tuple[str, str, list[int], object]], metadata: dict) -> int:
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
        for name, dtype, shape, prod in entries:
            expected = _nbytes(dtype, shape)
            written = 0
            for chunk in prod():
                out.write(chunk)
                written += len(chunk)
            if written != expected:
                raise ValueError(f"{name}: wrote {written} vs expected {expected}")
    return offset


_HEAD4_TARGETS = ("language_model.lm_head", "language_model.model.embed_tokens")
_FAST_GDN_SUFFIXES = (
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".self_attn.q_proj",
    ".self_attn.o_proj",
)


def _is_fast_gdn_target(prefix: str) -> bool:
    return (
        "mtp." not in prefix
        and prefix.startswith("language_model.model.layers.")
        and any(prefix.endswith(s) for s in _FAST_GDN_SUFFIXES)
    )


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16(v: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(v, np.float32).view(np.uint32)
    return ((w + 0x7FFF + ((w >> 16) & 1)) >> 16).astype(np.uint16)


def _round_bf16(v: np.ndarray) -> np.ndarray:
    return _bf16_to_f32(_f32_to_bf16(v))


def _dequant_affine_np(codes: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray, bits: int, gs: int) -> np.ndarray:
    per = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    shifts = np.arange(per, dtype=np.uint32) * np.uint32(bits)
    q = ((codes[..., None] >> shifts) & mask).reshape(codes.shape[0], -1).astype(np.float32)
    return q * _bf16_to_f32(scales_u16).repeat(gs, axis=-1) + _bf16_to_f32(biases_u16).repeat(gs, axis=-1)


def _mse_quant4_chunk(block: np.ndarray, gs: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = block.shape
    x = block.reshape(-1, gs)
    levels = 15.0
    lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    centre, half = (hi + lo) * 0.5, (hi - lo) * 0.5
    best_err = best_scale = best_bias = best_codes = None
    for shrink in (1.0, 0.95, 0.9, 0.85, 0.8):
        scale = np.maximum(2.0 * shrink * half / levels, 1e-12).astype(np.float32)
        bias = (centre - shrink * half).astype(np.float32)
        for _ in range(3):
            codes = np.clip(np.rint((x - bias) / scale), 0, levels)
            mc, mx_ = codes.mean(axis=1, keepdims=True), x.mean(axis=1, keepdims=True)
            sp = codes - mc
            var = np.square(sp).sum(axis=1, keepdims=True)
            cov = (sp * (x - mx_)).sum(axis=1, keepdims=True)
            fit = cov / np.where(var > 0, var, 1.0)
            ok = (var > 0) & (fit > 1e-12)
            scale = np.where(ok, fit, scale).astype(np.float32)
            bias = np.where(ok, mx_ - fit * mc, bias).astype(np.float32)
        s16, b16 = _round_bf16(scale), _round_bf16(bias)
        s16 = np.where(s16 > 0, s16, np.float32(1e-12))
        codes = np.clip(np.rint((x - b16) / s16), 0, levels)
        err = np.square(s16 * codes + b16 - x).sum(axis=1, keepdims=True)
        if best_err is None:
            best_err, best_scale, best_bias, best_codes = err, s16, b16, codes
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_scale = np.where(better, s16, best_scale)
            best_bias = np.where(better, b16, best_bias)
            best_codes = np.where(better, codes, best_codes)
    words = best_codes.astype(np.uint8).reshape(rows, cols // 8, 8).astype(np.uint32)
    packed = np.bitwise_or.reduce(words << (np.arange(8, dtype=np.uint32) * 4), axis=-1)
    return packed, _f32_to_bf16(best_scale).reshape(rows, cols // gs), _f32_to_bf16(best_bias).reshape(rows, cols // gs)


def _quant4_mse(w: np.ndarray, gs: int = 64, workers: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chunks = [np.ascontiguousarray(w[i : i + 4096], np.float32) for i in range(0, w.shape[0], 4096)]
    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        res = list(pool.map(lambda c: _mse_quant4_chunk(c, gs), chunks))
    return (
        np.concatenate([r[0] for r in res], axis=0),
        np.concatenate([r[1] for r in res], axis=0),
        np.concatenate([r[2] for r in res], axis=0),
    )


def _read_bytes(path: Path, data_start: int, entry: dict) -> bytes:
    b0, b1 = entry["data_offsets"]
    with path.open("rb") as f:
        f.seek(data_start + b0)
        return f.read(b1 - b0)


def fix_pack(
    src_dir: Path,
    out_dir: Path,
    head4: bool = False,
    fast_gdn: bool = False,
    strip_vision: bool = False,
) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text())
    index = json.loads((src_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = index["weight_map"]
    all_shards = sorted(set(wm.values()))

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if item.name.startswith(".cache") or item.name in all_shards or item.name in {"model.safetensors.index.json", "config.json"}:
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        elif item.is_file():
            shutil.copy2(item, dst)

    new_wm: dict[str, str] = {}
    mtp_entries: list[tuple[str, str, list[int], object]] = []
    total_trunk_bytes = 0
    qcfg = cfg.get("quantization", {})
    total_saved_bytes = 0

    for shard_name in all_shards:
        src_shard = src_dir / shard_name
        dst_shard = out_dir / shard_name
        data_start, hdr, meta = _read_header(src_shard)
        mtp_here = [k for k in hdr if "mtp." in k]
        vision_here = [k for k in hdr if strip_vision and (k.startswith("vision_tower.") or k.startswith("model.visual."))]
        quant_here: list[str] = []
        if head4:
            quant_here.extend(p for p in _HEAD4_TARGETS if f"{p}.weight" in hdr and f"{p}.scales" in hdr)
        if fast_gdn:
            for k in sorted(hdr):
                if k.endswith(".weight"):
                    pref = k[:-7]
                    if _is_fast_gdn_target(pref) and f"{pref}.scales" in hdr and f"{pref}.biases" in hdr:
                        spec = qcfg.get(pref, {"bits": qcfg.get("bits", 4)})
                        if int(spec.get("bits", 4)) > 4:
                            quant_here.append(pref)

        if not mtp_here and not quant_here and not vision_here:
            print(f"[{shard_name}] Unchanged -> hardlinking", flush=True)
            if dst_shard.exists():
                dst_shard.unlink()
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                shutil.copy2(src_shard, dst_shard)
            for k, entry in hdr.items():
                new_wm[k] = shard_name
                total_trunk_bytes += _nbytes(entry["dtype"], entry["shape"])
            continue

        print(
            f"[{shard_name}] Extracting {len(mtp_here)} MTP, stripping {len(vision_here)} vision, "
            f"quantizing {len(quant_here)} tensors to 4-bit MSE gs=64",
            flush=True,
        )
        skip_keys = {f"{p}.{s}" for p in quant_here for s in ("weight", "scales", "biases")} | set(vision_here)
        for vk in vision_here:
            total_saved_bytes += _nbytes(hdr[vk]["dtype"], hdr[vk]["shape"])
        trunk_entries = []
        for k, entry in hdr.items():
            if k in skip_keys:
                continue
            prod = _copier(src_shard, data_start, entry)
            if "mtp." in k:
                mtp_entries.append((k, entry["dtype"], entry["shape"], prod))
            else:
                trunk_entries.append((k, entry["dtype"], entry["shape"], prod))
                new_wm[k] = shard_name

        for prefix in quant_here:
            spec = qcfg.get(prefix, {"bits": qcfg.get("bits", 8), "group_size": qcfg.get("group_size", 64)})
            src_bits, src_gs = int(spec["bits"]), int(spec["group_size"])
            c_e, s_e, b_e = hdr[f"{prefix}.weight"], hdr[f"{prefix}.scales"], hdr[f"{prefix}.biases"]
            old_bytes = sum(_nbytes(e["dtype"], e["shape"]) for e in (c_e, s_e, b_e))
            c_u32 = np.frombuffer(_read_bytes(src_shard, data_start, c_e), "<u4").reshape(c_e["shape"])
            s_u16 = np.frombuffer(_read_bytes(src_shard, data_start, s_e), "<u2").reshape(s_e["shape"])
            b_u16 = np.frombuffer(_read_bytes(src_shard, data_start, b_e), "<u2").reshape(b_e["shape"])
            w_f32 = _dequant_affine_np(c_u32, s_u16, b_u16, src_bits, src_gs)
            t_q = time.perf_counter()
            q4, s4, b4 = _quant4_mse(w_f32, gs=64)
            del w_f32
            new_bytes = q4.nbytes + s4.nbytes + b4.nbytes
            total_saved_bytes += old_bytes - new_bytes
            if prefix in _HEAD4_TARGETS or prefix.endswith("layers.0.linear_attn.in_proj_qkv") or prefix.endswith("layers.3.self_attn.q_proj"):
                print(
                    f"  {prefix}: {src_bits}b gs={src_gs} -> 4b MSE gs=64 "
                    f"({old_bytes/1e6:.1f} -> {new_bytes/1e6:.1f} MB, {time.perf_counter()-t_q:.2f}s)",
                    flush=True,
                )
            qcfg[prefix] = {"bits": 4, "group_size": 64, "mode": "affine"}
            if "quantization_config" in cfg and isinstance(cfg["quantization_config"], dict):
                cfg["quantization_config"][prefix] = {"bits": 4, "group_size": 64, "mode": "affine"}
            cb, sb, bb = q4.tobytes(), s4.tobytes(), b4.tobytes()
            trunk_entries.append((f"{prefix}.weight", "U32", list(q4.shape), lambda b=cb: (b,)))
            trunk_entries.append((f"{prefix}.scales", "BF16", list(s4.shape), lambda b=sb: (b,)))
            trunk_entries.append((f"{prefix}.biases", "BF16", list(b4.shape), lambda b=bb: (b,)))
            for suf in ("weight", "scales", "biases"):
                new_wm[f"{prefix}.{suf}"] = shard_name

        total_trunk_bytes += _write_safetensors(dst_shard, trunk_entries, meta or {"format": "mlx"})

    if mtp_entries:
        mtp_path = out_dir / "mtp.safetensors"
        mtp_bytes = _write_safetensors(mtp_path, mtp_entries, {"format": "mlx"})
        print(f"[mtp.safetensors] Wrote {len(mtp_entries)} tensors ({mtp_bytes / 1e6:.1f} MB)", flush=True)
    elif (src_dir / "mtp.safetensors").exists():
        dst_mtp = out_dir / "mtp.safetensors"
        if dst_mtp.exists():
            dst_mtp.unlink()
        try:
            os.link(src_dir / "mtp.safetensors", dst_mtp)
        except OSError:
            shutil.copy2(src_dir / "mtp.safetensors", dst_mtp)
        print("[mtp.safetensors] Hardlinked unchanged sidecar", flush=True)

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_trunk_bytes}, "weight_map": new_wm}, indent=2) + "\n"
    )

    print(
        f"Done in {time.perf_counter() - t0:.1f}s -> {out_dir} "
        f"(trunk={total_trunk_bytes/1024**3:.2f} GiB, saved={total_saved_bytes/1024**2:.1f} MiB)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract embedded MTP tensors to mtp.safetensors sidecar (+ optional 4-bit head / fast-GDN).")
    parser.add_argument("--src-dir", default="models/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP")
    parser.add_argument("--out-dir", default="models/Cyber-Tiel-Coder-35B-A3B-MTPLX")
    parser.add_argument("--head4", action="store_true", help="Quantize lm_head and embed_tokens to 4-bit MSE gs=64 (1.73x faster head, -510 MB RAM)")
    parser.add_argument("--fast-gdn", action="store_true", help="Option 1A: Quantize big 8-bit GDN (in_proj_qkv/z/out_proj) and Attention (q/o_proj) to 4-bit MSE gs=64 while preserving in_proj_a/b, k/v_proj, shared_expert, and routed experts")
    parser.add_argument("--strip-vision", action="store_true", help="Strip unused BF16 vision_tower.* weights (~852 MiB disk savings)")
    args = parser.parse_args()
    fix_pack(
        Path(args.src_dir),
        Path(args.out_dir),
        head4=args.head4,
        fast_gdn=args.fast_gdn,
        strip_vision=args.strip_vision,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
