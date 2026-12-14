#!/usr/bin/env zsh
set -euo pipefail

# Launch Inkling-2-Mini-Cyber on Apple Silicon via MTPLX 2.13.3:
#   - 38 custom hand-written Metal kernels for Inkling's 48-pass looped MoE
#   - Native 54-tensor block-8 Markov MTP speculative decoding (depth=3 optimal on M3 Max)
#   - One-launch flash prompt attention (MTPLX_INKLING_PROMPT_FLASH=on)
#   - Persistent RAM + SSD prefix KV caching (~70 ms warm TTFT)
#
# Endpoints:
#   - Built-in Web Chat UI:  http://127.0.0.1:8000/
#   - OpenAI API:            http://127.0.0.1:8000/v1
#   - Anthropic API:         http://127.0.0.1:8000/v1/messages
#
# Environment overrides:
#   PORT=8000 CTX_SIZE=16384 DEPTH=3 RECIPE=optimized-speed ./serve.sh
#   (Use CTX_SIZE=8192 for strict zero-swap on 36 GB Macs, or 65536 on 64 GB+ Macs)

DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-16384}"
DEPTH="${DEPTH:-3}"
RECIPE="${RECIPE:-optimized-speed}"

case "$RECIPE" in
  optimized-speed)   DEFAULT_MODEL="$DIR/models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed" ;;
  bare-speed)        DEFAULT_MODEL="$DIR/models/Inkling-2-Mini-Cyber-MTPLX-Bare-Speed" ;;
  optimized-quality) DEFAULT_MODEL="$DIR/models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Quality" ;;
  *)                 DEFAULT_MODEL="$RECIPE" ;;
esac

MODEL="${MODEL:-$DEFAULT_MODEL}"

if pmset -g 2>/dev/null | grep -Eq '^[[:space:]]*powermode[[:space:]]+1[[:space:]]*$'; then
  echo "Low Power Mode is active. For peak throughput, select Automatic or High Power in System Settings." >&2
fi

if [[ ! -d "$MODEL" ]]; then
  echo "Model directory not found: $MODEL" >&2
  echo "Run ./setup.sh --recipe $RECIPE first." >&2
  exit 1
fi

export MTPLX_INKLING_PROMPT_FLASH=on

exec "$DIR/.venv/bin/mtplx" serve \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --generation-mode mtp \
  --depth "$DEPTH" \
  --profile sustained \
  --context-window "$CTX_SIZE" \
  --ssd-session-cache on \
  --no-auth \
  --no-stats-footer \
  --yes \
  "$@"
