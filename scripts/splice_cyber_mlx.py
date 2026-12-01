#!/usr/bin/env python3
"""
Splice sergiogmn's 6.6 MiB Cyber PEFT LoRA adapter (layers 4..23 self_attn.o_proj, scale=1.55)
directly onto lmstudio-community/Inkling-2-Mini-MLX-4bit for native Apple Silicon MLX inference.

Leaves all 128 MoE nvfp4 experts, MTP/DSpark heads, embeddings, and vision weights bit-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx


def find_lora_pairs(adapter_tensors: dict[str, mx.array]) -> dict[int, tuple[mx.array, mx.array]]:
    """Map layer index -> (lora_A, lora_B) from PEFT safetensors."""
    by_layer: dict[int, dict[str, mx.array]] = {}
    pat = re.compile(r"layers\.(\d+)\.self_attn\.o_proj(?:\.linear)?\.(lora_[AB])\.weight$")
    for key, arr in adapter_tensors.items():
        m = pat.search(key)
        if not m:
            raise ValueError(f"Unexpected adapter tensor key: {key}")
        layer_idx = int(m.group(1))
        part = m.group(2)
        by_layer.setdefault(layer_idx, {})[part] = arr

    pairs: dict[int, tuple[mx.array, mx.array]] = {}
    for layer_idx, d in sorted(by_layer.items()):
        if "lora_A" not in d or "lora_B" not in d:
            raise ValueError(f"Incomplete LoRA pair for layer {layer_idx}: {list(d.keys())}")
        pairs[layer_idx] = (d["lora_A"], d["lora_B"])
    return pairs


def splice_model(
    base_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    scale: float = 1.55,
    out_bits: int = 8,
    group_size: int = 64,
) -> None:
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    eff_scale = scale * (alpha / r)
    print(f"Adapter config: r={r}, alpha={alpha}, splice_scale={scale} => effective_scale={eff_scale:.4f}")

    adapter_tensors = mx.load(str(adapter_dir / "adapter_model.safetensors"))
    lora_pairs = find_lora_pairs(adapter_tensors)
    print(f"Loaded {len(lora_pairs)} LoRA layer pairs: {min(lora_pairs)}..{max(lora_pairs)}")

    base_cfg = json.loads((base_dir / "config.json").read_text())
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    quant_cfg: dict = base_cfg.get("quantization", {})

    # Determine which shards contain our 20 target layers
    shard_to_layers: dict[str, list[int]] = {}
    for layer_idx in sorted(lora_pairs):
        prefix = f"language_model.model.layers.{layer_idx}.self_attn.o_proj"
        w_key = f"{prefix}.weight"
        if w_key not in weight_map:
            raise KeyError(f"Target weight not found in MLX index: {w_key}")
        shard = weight_map[w_key]
        shard_to_layers.setdefault(shard, []).append(layer_idx)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata/tokenizer files
    for p in sorted(base_dir.iterdir()):
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "config.json":
            shutil.copy2(p, out_dir / p.name)

    # Hardlink unmodified safetensors shards (instant, zero extra disk space on APFS)
    all_shards = sorted(set(weight_map.values()))
    manifest_layers = []

    for shard_name in all_shards:
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name
        if shard_name not in shard_to_layers:
            print(f"Linking unmodified shard: {shard_name}")
            if dst_shard.exists():
                dst_shard.unlink()
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                shutil.copy2(src_shard, dst_shard)
            continue

        layers_here = shard_to_layers[shard_name]
        print(f"Splicing shard {shard_name} (layers {layers_here})...", flush=True)
        tensors = mx.load(str(src_shard))

        for layer_idx in layers_here:
            prefix = f"language_model.model.layers.{layer_idx}.self_attn.o_proj"
            layer_q = quant_cfg.get(prefix, {"bits": 4, "group_size": 64, "mode": "affine"})
            in_bits = int(layer_q["bits"])
            in_gs = int(layer_q["group_size"])
            in_mode = str(layer_q.get("mode", "affine"))

            w_q = tensors[f"{prefix}.weight"]
            s_q = tensors[f"{prefix}.scales"]
            b_q = tensors.get(f"{prefix}.biases")

            w_fp = mx.dequantize(w_q, s_q, b_q, group_size=in_gs, bits=in_bits, mode=in_mode)
            lora_a, lora_b = lora_pairs[layer_idx]
            delta = eff_scale * (lora_b.astype(mx.float32) @ lora_a.astype(mx.float32))
            if delta.shape != w_fp.shape:
                raise ValueError(
                    f"Shape mismatch at layer {layer_idx}: delta={delta.shape}, weight={w_fp.shape}"
                )

            w_new_f32 = w_fp.astype(mx.float32) + delta
            w_new_cast = w_new_f32.astype(s_q.dtype)

            new_w, new_s, new_b = mx.quantize(
                w_new_cast, group_size=group_size, bits=out_bits, mode="affine"
            )
            # Measure quantization round-trip fidelity relative to delta
            w_rt = mx.dequantize(new_w, new_s, new_b, group_size=group_size, bits=out_bits, mode="affine")
            w_norm = float(mx.sqrt(mx.sum(w_fp.astype(mx.float32) ** 2)).item())
            d_norm = float(mx.sqrt(mx.sum(delta**2)).item())
            err_norm = float(mx.sqrt(mx.sum((w_rt.astype(mx.float32) - w_new_f32) ** 2)).item())

            tensors[f"{prefix}.weight"] = new_w
            tensors[f"{prefix}.scales"] = new_s
            tensors[f"{prefix}.biases"] = new_b

            # Update per-layer quantization entry in config.json
            quant_cfg[prefix] = {
                "group_size": group_size,
                "bits": out_bits,
                "mode": "affine",
            }
            manifest_layers.append(
                {
                    "layer": layer_idx,
                    "tensor": prefix,
                    "in_bits": in_bits,
                    "out_bits": out_bits,
                    "w_norm": round(w_norm, 4),
                    "delta_norm": round(d_norm, 4),
                    "delta_rel_pct": round(100.0 * d_norm / w_norm, 3),
                    "quant_err_vs_delta_pct": round(100.0 * err_norm / d_norm, 3),
                }
            )
            print(
                f"  layer {layer_idx:02d}: ||W||={w_norm:.3f}, ||dW||={d_norm:.3f} "
                f"({100.0 * d_norm / w_norm:.2f}%), q{out_bits}_err/||dW||={100.0 * err_norm / d_norm:.2f}%",
                flush=True,
            )

        mx.save_safetensors(str(dst_shard), tensors)
        del tensors
        mx.clear_cache()

    # Update index metadata total_size to stay strictly consistent
    total_bytes = sum((out_dir / s).stat().st_size for s in all_shards)
    if isinstance(index.get("metadata"), dict):
        index["metadata"]["total_size"] = total_bytes
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    base_cfg["quantization"] = quant_cfg
    if "quantization_config" in base_cfg and isinstance(base_cfg["quantization_config"], dict):
        for layer_idx in sorted(lora_pairs):
            prefix = f"language_model.model.layers.{layer_idx}.self_attn.o_proj"
            base_cfg["quantization_config"][prefix] = {
                "group_size": group_size,
                "bits": out_bits,
                "mode": "affine",
            }
    (out_dir / "config.json").write_text(json.dumps(base_cfg, indent=4))
    (out_dir / "CYBER_SPLICE_MANIFEST.json").write_text(
        json.dumps(
            {
                "base_dir": str(base_dir),
                "adapter_dir": str(adapter_dir),
                "splice_scale": scale,
                "effective_scale": eff_scale,
                "out_bits": out_bits,
                "group_size": group_size,
                "layers": manifest_layers,
            },
            indent=2,
        )
    )
    print(f"\nSuccessfully wrote spliced MLX model to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Splice Cyber LoRA onto Inkling-2-Mini MLX-4bit.")
    parser.add_argument("--base-dir", default="models/Inkling-2-Mini-MLX-4bit")
    parser.add_argument("--adapter-dir", default="models/cyber-adapter")
    parser.add_argument("--out-dir", default="models/Inkling-2-Mini-Cyber-MLX-4bit")
    parser.add_argument("--scale", type=float, default=1.55)
    parser.add_argument("--out-bits", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    splice_model(
        base_dir=Path(args.base_dir),
        adapter_dir=Path(args.adapter_dir),
        out_dir=Path(args.out_dir),
        scale=args.scale,
        out_bits=args.out_bits,
        group_size=args.group_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
