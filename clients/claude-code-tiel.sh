#!/usr/bin/env zsh
set -euo pipefail

# Launch Claude Code against your local Cyber-Tiel-Coder-35B-A3B MTPLX server
# without touching your regular Anthropic / Claude Code configuration.
# Automatically detects the active model ID from http://127.0.0.1:$PORT/v1/models.
#
# Usage:
#   Terminal 1: ./serve-cyber-tiel.sh  (or RECIPE=fast-gdn ./serve-cyber-tiel.sh)
#   Terminal 2: ./clients/claude-code-tiel.sh

PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-24576}"
BASE_URL="http://127.0.0.1:${PORT}"

if [[ -z "${MODEL_ID:-}" ]]; then
  MODEL_ID="$(curl -fsS --max-time 3 "${BASE_URL}/v1/models" 2>/dev/null \
    | python3 -c "import json,sys; d=json.load(sys.stdin).get('data',[]); print(d[0]['id'] if d else '')" 2>/dev/null || true)"
fi
MODEL_ID="${MODEL_ID:-cyber-tiel-coder-35b-a3b-mtplx-head4}"

unset ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX

export ANTHROPIC_BASE_URL="$BASE_URL"
export ANTHROPIC_AUTH_TOKEN="mtplx-local"
export ANTHROPIC_MODEL="$MODEL_ID"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL_ID"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL_ID"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL_ID"
export CLAUDE_CODE_SUBAGENT_MODEL="$MODEL_ID"
export API_TIMEOUT_MS="3000000"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"
export ENABLE_TOOL_SEARCH="true"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$CTX_SIZE"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="$((CTX_SIZE / 4))"

exec claude "$@"
