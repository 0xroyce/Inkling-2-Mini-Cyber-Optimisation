#!/usr/bin/env zsh
set -euo pipefail

# Launch Codex CLI against your local Inkling-2-Mini-Cyber MTPLX server
# using OpenAI /v1/responses wire protocol (per-run overrides; no config files modified).
#
# Usage:
#   Terminal 1: ./serve.sh
#   Terminal 2: ./clients/codex.sh

PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-65536}"
MODEL_ID="${MODEL_ID:-inkling-2-mini-cyber-mtplx-optimized-speed}"
API_BASE="http://127.0.0.1:${PORT}/v1"

export MTPLX_API_KEY="mtplx-local"

exec codex \
  -m "$MODEL_ID" \
  -c 'model_provider="mtplx"' \
  -c 'model_providers.mtplx.name="MTPLX"' \
  -c "model_providers.mtplx.base_url=\"${API_BASE}\"" \
  -c 'model_providers.mtplx.wire_api="responses"' \
  -c 'model_providers.mtplx.env_key="MTPLX_API_KEY"' \
  -c 'model_providers.mtplx.requires_openai_auth=false' \
  -c "model_context_window=${CTX_SIZE}" \
  "$@"
