#!/usr/bin/env python3
"""
Splice sergiogmn's 6.6 MiB Cyber PEFT LoRA adapter (layers 4..23 wo_ud / self_attn.o_proj, scale=1.55)
onto Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed (8-bit attention + native NVFP4 MoE + 3-layer MTP).

Preserves:
  - 100% of the 128 native Thinking Machines NVFP4 MoE experts (bit-identical)
  - 100% of the 54 mtp.safetensors block-8 Markov MTP / DSpark drafter tensors (bit-identical)
  - 8-bit attention precision on all layers (higher quality than 4-bit MLX and 3-bit GGUF)
  - Exact mtplx-pack.json / mtplx_runtime.json / SHA256SUMS contract for mtplx 2.13.3 + mlx-serve 26.11.4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import mlx.core as mx


def find_lora_pairs(adapter_tensors: dict[str, mx.array]) -> dict[int, tuple[mx.array, mx.array]]:
    by_layer: dict[int, dict[str, mx.array]] = {}
    pat = re.compile(r"layers\.(\d+)\.self_attn\.o_proj(?:\.linear)?\.(lora_[AB])\.weight$")
    for key, arr in adapter_tensors.items():
        m = pat.search(key)
        if not m:
            raise ValueError(f"Unexpected adapter key: {key}")
        by_layer.setdefault(int(m.group(1)), {})[m.group(2)] = arr
    return {k: (v["lora_A"], v["lora_B"]) for k, v in sorted(by_layer.items())}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def splice_mtplx_pack(
    base_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    scale: float = 1.55,
    update_sha256: bool = True,
) -> None:
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    eff_scale = scale * (alpha / r)
    print(f"Adapter: r={r}, alpha={alpha}, scale={scale} => effective_scale={eff_scale:.4f}")

    lora_pairs = find_lora_pairs(mx.load(str(adapter_dir / "adapter_model.safetensors")))
    print(f"Loaded {len(lora_pairs)} Cyber LoRA pairs for layers {min(lora_pairs)}..{max(lora_pairs)}")

    base_cfg = json.loads((base_dir / "config.json").read_text())
    recipe: dict[str, dict] = base_cfg.get("mtplx_inkling_precision", {})
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]

    shard_to_layers: dict[str, list[int]] = {}
    for layer_idx in sorted(lora_pairs):
        w_key = f"model.llm.layers.{layer_idx}.attn.wo_ud.weight"
        if w_key not in weight_map:
            raise KeyError(f"Missing target key in MTPLX pack: {w_key}")
        shard_to_layers.setdefault(weight_map[w_key], []).append(layer_idx)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy metadata & tokenizer files, hardlink mtp.safetensors & unmodified shards
    all_shards = sorted(set(weight_map.values()))
    for p in sorted(base_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in all_shards or p.name == "SHA256SUMS":
            continue
        dst = out_dir / p.name
        if p.name.endswith(".safetensors"):
            if dst.exists():
                dst.unlink()
            try:
                os.link(p, dst)
            except OSError:
                shutil.copy2(p, dst)
        else:
            shutil.copy2(p, dst)

    manifest_layers = []
    for shard_name in all_shards:
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name
        if shard_name not in shard_to_layers:
            print(f"Linking unmodified shard: {shard_name}", flush=True)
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
            w_key = f"model.llm.layers.{layer_idx}.attn.wo_ud.weight"
            s_key = f"{w_key}.mtplx_scales"
            b_key = f"{w_key}.mtplx_biases"
            lora_a, lora_b = lora_pairs[layer_idx]
            delta = eff_scale * (lora_b.astype(mx.float32) @ lora_a.astype(mx.float32))

            if w_key in recipe:
                bits = int(recipe[w_key]["bits"])
                gs = int(recipe[w_key]["group_size"])
                w_q = tensors[w_key]
                s_q = tensors[s_key]
                b_q = tensors[b_key]
                w_fp = mx.dequantize(w_q, s_q, b_q, group_size=gs, bits=bits, mode="affine")
                if delta.shape != w_fp.shape:
                    raise ValueError(
                        f"Shape mismatch layer {layer_idx}: delta={delta.shape}, w_fp={w_fp.shape}"
                    )
                w_new_f32 = w_fp.astype(mx.float32) + delta
                new_w, new_s, new_b = mx.quantize(
                    w_new_f32.astype(s_q.dtype), group_size=gs, bits=bits, mode="affine"
                )
                w_rt = mx.dequantize(new_w, new_s, new_b, group_size=gs, bits=bits, mode="affine")
                tensors[w_key] = new_w
                tensors[s_key] = new_s
                tensors[b_key] = new_b
            else:
                # Unquantized BF16/FP16 path (e.g. Optimized Quality pack)
                w_fp = tensors[w_key]
                if delta.shape != w_fp.shape:
                    raise ValueError(
                        f"Shape mismatch layer {layer_idx}: delta={delta.shape}, w_fp={w_fp.shape}"
                    )
                w_new_f32 = w_fp.astype(mx.float32) + delta
                w_rt = w_new_f32.astype(w_fp.dtype)
                tensors[w_key] = w_rt
                bits, gs = 16, 0

            d_act = w_rt.astype(mx.float32) - w_fp.astype(mx.float32)
            d_norm = float(mx.sqrt(mx.sum(delta**2)).item())
            a_norm = float(mx.sqrt(mx.sum(d_act**2)).item())
            dot = float(mx.sum(delta * d_act).item())
            cos = dot / (d_norm * a_norm) if (d_norm > 0 and a_norm > 0) else 0.0
            amp = dot / (d_norm * d_norm) if d_norm > 0 else 0.0

            manifest_layers.append(
                {
                    "layer": layer_idx,
                    "tensor": w_key,
                    "bits": bits,
                    "group_size": gs,
                    "delta_norm": round(d_norm, 4),
                    "cos": round(cos, 4),
                    "amp_ratio": round(amp, 4),
                }
            )
            print(
                f"  layer {layer_idx:02d} (q{bits}): ||dW||={d_norm:.3f}, cos={cos:.4f}, amp_ratio={amp:.4f}",
                flush=True,
            )

        mx.save_safetensors(str(dst_shard), tensors)
        del tensors
        mx.clear_cache()

    (out_dir / "CYBER_SPLICE_MANIFEST.json").write_text(
        json.dumps(
            {
                "base_dir": str(base_dir),
                "adapter_dir": str(adapter_dir),
                "splice_scale": scale,
                "effective_scale": eff_scale,
                "layers": manifest_layers,
            },
            indent=2,
        )
    )

    if update_sha256:
        print("Writing updated SHA256SUMS...", flush=True)
        lines = []
        for item in sorted(
            p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
        ):
            rel = item.relative_to(out_dir).as_posix()
            lines.append(f"{sha256_file(item)}  {rel}\n")
        (out_dir / "SHA256SUMS").write_text("".join(lines))

    print(f"\nSpliced MTPLX Cyber pack ready at {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Splice Cyber LoRA onto MTPLX Inkling-2-Mini pack.")
    parser.add_argument("--base-dir", default="models/Inkling-2-Mini-MTPLX-Optimized-Speed")
    parser.add_argument("--adapter-dir", default="models/cyber-adapter")
    parser.add_argument("--out-dir", default="models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed")
    parser.add_argument("--scale", type=float, default=1.55)
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()

    splice_mtplx_pack(
        base_dir=Path(args.base_dir),
        adapter_dir=Path(args.adapter_dir),
        out_dir=Path(args.out_dir),
        scale=args.scale,
        update_sha256=not args.skip_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
