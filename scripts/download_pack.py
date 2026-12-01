#!/usr/bin/env python3
"""
Download sergiogmn's 6.6 MiB Cyber LoRA adapter and a compatible Inkling-2-Mini
Apple Silicon base pack from Hugging Face.

Supported recipes:
  - optimized-speed    (default): Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed (8-bit attn + NVFP4 MoE + 54-tensor MTP)
  - bare-speed                  : Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed (4-bit attn/unembed + NVFP4 MoE + 54-tensor MTP)
  - optimized-quality           : Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality (BF16 attn + NVFP4 MoE + 54-tensor MTP)
  - lmstudio-mlx                : lmstudio-community/Inkling-2-Mini-MLX-4bit (for LM Studio GUI)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

RECIPES: dict[str, tuple[str, str]] = {
    "optimized-speed": (
        "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
        "models/Inkling-2-Mini-MTPLX-Optimized-Speed",
    ),
    "bare-speed": (
        "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        "models/Inkling-2-Mini-MTPLX-Bare-Speed",
    ),
    "optimized-quality": (
        "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
        "models/Inkling-2-Mini-MTPLX-Optimized-Quality",
    ),
    "lmstudio-mlx": (
        "lmstudio-community/Inkling-2-Mini-MLX-4bit",
        "models/Inkling-2-Mini-MLX-4bit",
    ),
}


def download_adapter(out_dir: Path) -> None:
    if (out_dir / "adapter_model.safetensors").exists() and (out_dir / "adapter_config.json").exists():
        print(f"Cyber adapter already present at {out_dir}")
        return
    tmp = out_dir.parent / "_cyber_repo_tmp"
    print("Downloading sergiogmn/Inkling-2-Mini-Cyber-GGUF adapter/ (6.6 MiB)...", flush=True)
    snapshot_download(
        repo_id="sergiogmn/Inkling-2-Mini-Cyber-GGUF",
        allow_patterns=["adapter/*"],
        local_dir=str(tmp),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in (tmp / "adapter").iterdir():
        if f.is_file():
            shutil.copy2(f, out_dir / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Adapter ready at {out_dir}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Cyber LoRA adapter + Apple Silicon base pack.")
    parser.add_argument("--recipe", choices=list(RECIPES.keys()), default="optimized-speed")
    parser.add_argument("--adapter-only", action="store_true")
    args = parser.parse_args()

    download_adapter(Path("models/cyber-adapter"))
    if args.adapter_only:
        return 0

    repo_id, local_dir = RECIPES[args.recipe]
    print(f"Downloading {repo_id} to {local_dir}...", flush=True)
    snapshot_download(repo_id=repo_id, local_dir=local_dir)
    print(f"Base pack ready at {local_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
