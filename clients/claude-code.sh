#!/usr/bin/env zsh
set -euo pipefail

# Launch Claude Code against your local Inkling-2-Mini-Cyber MTPLX server
# without touching your regular Anthropic / Claude Code configuration.
#
# Usage:
#   Terminal 1: ./serve.sh
#   Terminal 2: ./clients/claude-code.sh

PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-65536}"
MODEL_ID="${MODEL_ID:-inkling-2-mini-cyber-mtplx-optimized-speed}"
BASE_URL="http://127.0.0.1:${PORT}"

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
