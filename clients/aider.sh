#!/usr/bin/env zsh
set -euo pipefail

# Launch Aider against your local Inkling-2-Mini-Cyber MTPLX server via OpenAI API.
#
# Usage:
#   Terminal 1: ./serve.sh
#   Terminal 2: ./clients/aider.sh

PORT="${PORT:-8000}"
MODEL_ID="${MODEL_ID:-inkling-2-mini-cyber-mtplx-optimized-speed}"

export OPENAI_API_BASE="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="mtplx-local"

exec aider --model "openai/${MODEL_ID}" "$@"
