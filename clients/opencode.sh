#!/usr/bin/env zsh
set -euo pipefail

# Launch OpenCode against your local Inkling-2-Mini-Cyber MTPLX server via OpenAI-compatible API.
#
# Usage:
#   Terminal 1: ./serve.sh
#   Terminal 2: ./clients/opencode.sh

PORT="${PORT:-8000}"
MODEL_ID="${MODEL_ID:-inkling-2-mini-cyber-mtplx-optimized-speed}"

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="mtplx-local"

exec opencode --model "openai/${MODEL_ID}" "$@"
