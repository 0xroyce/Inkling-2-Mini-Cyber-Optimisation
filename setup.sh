#!/usr/bin/env zsh
set -euo pipefail

# One-command setup: installs dependencies via uv, downloads the Cyber LoRA adapter +
# selected Apple Silicon MLX/MTPLX base pack, and splices the 20 Cyber wo_ud layers.
#
# Usage:
#   ./setup.sh                             # Default: optimized-speed (8-bit attn + NVFP4 MoE + MTP, 56-68 tok/s, 16.0 GiB)
#   ./setup.sh --recipe speed-head4        # 8-bit attn + 4-bit MSE head/embed (56-62 tok/s, -0.9 GB RAM, 15.2 GiB)
#   ./setup.sh --recipe cyber-bare-speed   # 24 GB Mac tier: 4-bit non-Cyber attn/head/embed + 8-bit Cyber wo_ud (15.0 GiB)
#   ./setup.sh --recipe optimized-quality  # Max precision: BF16 attn + NVFP4 MoE + MTP
#   ./setup.sh --recipe lmstudio-mlx       # LM Studio GUI-compatible MLX-4bit (32 tok/s)

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

RECIPE="optimized-speed"
SCALE="1.55"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --recipe)
      RECIPE="$2"
      shift 2
      ;;
    --scale)
      SCALE="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

echo "==> [1/3] Syncing Python/MLX/MTPLX environment via uv..."
uv sync

echo "==> [2/3] Downloading Cyber LoRA adapter + base pack (recipe: $RECIPE)..."
DL_RECIPE="$RECIPE"
if [[ "$RECIPE" == "speed-head4" || "$RECIPE" == "cyber-bare-speed" || "$RECIPE" == "bare-speed" ]]; then
  # Always splice Cyber LoRA at 8-bit first (naive 4-bit drops LoRA cosine from 0.80-0.92 to 0.16-0.23)
  DL_RECIPE="optimized-speed"
fi
.venv/bin/python scripts/download_pack.py --recipe "$DL_RECIPE"

echo "==> [3/3] Splicing Cyber LoRA (layers 4..23 wo_ud, scale=$SCALE)..."
case "$RECIPE" in
  optimized-speed)
    .venv/bin/python scripts/splice_cyber_mtplx.py \
      --base-dir models/Inkling-2-Mini-MTPLX-Optimized-Speed \
      --adapter-dir models/cyber-adapter \
      --out-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
      --scale "$SCALE"
    ;;
  speed-head4)
    .venv/bin/python scripts/splice_cyber_mtplx.py \
      --base-dir models/Inkling-2-Mini-MTPLX-Optimized-Speed \
      --adapter-dir models/cyber-adapter \
      --out-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
      --scale "$SCALE" \
      --skip-sha256
    .venv/bin/python scripts/convert_cyber_bare_speed.py \
      --src-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
      --out-dir models/Inkling-2-Mini-Cyber-MTPLX-Speed-Head4 \
      --mode head4-only
    ;;
  cyber-bare-speed|bare-speed)
    .venv/bin/python scripts/splice_cyber_mtplx.py \
      --base-dir models/Inkling-2-Mini-MTPLX-Optimized-Speed \
      --adapter-dir models/cyber-adapter \
      --out-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
      --scale "$SCALE" \
      --skip-sha256
    .venv/bin/python scripts/convert_cyber_bare_speed.py \
      --src-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
      --out-dir models/Inkling-2-Mini-Cyber-MTPLX-Bare-Speed \
      --mode cyber-bare-speed
    ;;
  optimized-quality)
    .venv/bin/python scripts/splice_cyber_mtplx.py \
      --base-dir models/Inkling-2-Mini-MTPLX-Optimized-Quality \
      --adapter-dir models/cyber-adapter \
      --out-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Quality \
      --scale "$SCALE"
    ;;
  lmstudio-mlx)
    .venv/bin/python scripts/splice_cyber_mlx.py \
      --base-dir models/Inkling-2-Mini-MLX-4bit \
      --adapter-dir models/cyber-adapter \
      --out-dir models/Inkling-2-Mini-Cyber-MLX-4bit \
      --scale "$SCALE"
    echo "Tip: Link into LM Studio with:"
    echo "  mkdir -p ~/.lmstudio/models/local && ln -sfn \"$DIR/models/Inkling-2-Mini-Cyber-MLX-4bit\" ~/.lmstudio/models/local/Inkling-2-Mini-Cyber-MLX-4bit"
    ;;
  *)
    echo "Unsupported recipe: $RECIPE" >&2
    exit 1
    ;;
esac

echo ""
echo "Setup complete! Start the optimized server with:"
echo "  ./serve.sh"
