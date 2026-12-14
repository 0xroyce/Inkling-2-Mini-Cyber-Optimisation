#!/usr/bin/env zsh
set -euo pipefail

# Launch Cyber-Tiel-Coder-35B-A3B on Apple Silicon (36 GB+ Mac) with:
#   - Zero-day mlx-lm/mtplx trunk-norm double-shift fix + native 42-tensor MTP sidecar
#   - 4-bit MSE lm_head + embed_tokens (-510 MB RAM, 1.73x faster head)
#   - Optional Option 1A (`RECIPE=fast-gdn`): 4-bit MSE GDN (qkv/z/out) & Attn (q/o)
#     while preserving 8-bit in_proj_a/b, k/v_proj, shared_expert, and untouched 4-bit routed experts
#   - Custom zero-copy Metal Whole-MoE Fusion v7 kernel (41/41 MoE blocks, +0.00 GB RAM)
#   - Lossless FR-Spec 64K draft lm_head pruning (full 248K target verification)
#   - Blocked-sequential GDN prefill Metal kernel (8x lower DRAM traffic on 30 GDN layers)
#   - 36 GB Mac memory tuning (chunk=512 dense+prefill, 1.5 GiB session bank cap,
#     SSD session cache, and --allow-swap)
#
# Usage:
#   Terminal 1: ./serve-cyber-tiel.sh                # default: fast-gdn (18.7 GiB, 103-118 tok/s)
#   Terminal 1: RECIPE=head4 ./serve-cyber-tiel.sh   # 8-bit GDN/Attn fallback (20.1 GiB)
#   Terminal 1: REWRITE=1 ./serve-cyber-tiel.sh      # opt in for mostly unchanged files
#   Terminal 2: ./clients/claude-code-tiel.sh        # auto-detects active model ID

DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-24576}"
DEPTH="${DEPTH:-2}"
ALLOW_SWAP="${ALLOW_SWAP:-1}"
RECIPE="${RECIPE:-fast-gdn}"

case "$RECIPE" in
  fast-gdn|head4-fastgdn|1a) DEFAULT_MODEL="$DIR/models/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN" ;;
  head4)                     DEFAULT_MODEL="$DIR/models/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4" ;;
  base|oQ4e)                 DEFAULT_MODEL="$DIR/models/Cyber-Tiel-Coder-35B-A3B-MTPLX" ;;
  *)                         DEFAULT_MODEL="$RECIPE" ;;
esac

MODEL="${MODEL:-$DEFAULT_MODEL}"

if pmset -g 2>/dev/null | grep -Eq '^[[:space:]]*powermode[[:space:]]+1[[:space:]]*$'; then
  echo "Low Power Mode is active. For peak throughput, select Automatic or High Power in System Settings." >&2
fi

if [[ ! -d "$MODEL" ]]; then
  echo "Model directory not found: $MODEL" >&2
  echo "Run scripts/fix_oq4e_mtp_pack.py to build it." >&2
  exit 1
fi

export OQ4E_METAL_MOE="${OQ4E_METAL_MOE:-1}"
export MTPLX_FRSPEC_DRAFT="${MTPLX_FRSPEC_DRAFT:-1}"
export MTPLX_FRSPEC_VOCAB="${MTPLX_FRSPEC_VOCAB:-builtin:qwen38-code-64k}"
export MTPLX_FRSPEC_LEGACY="${MTPLX_FRSPEC_LEGACY:-1}"
export MTPLX_GDN_BLOCKED_PREFILL="${MTPLX_GDN_BLOCKED_PREFILL:-1}"
export MTPLX_PREFILL_CHUNK_SIZE="${MTPLX_PREFILL_CHUNK_SIZE:-512}"
export MTPLX_PREFILL_CHUNK_SIZE_DENSE="${MTPLX_PREFILL_CHUNK_SIZE_DENSE:-512}"
export MTPLX_SESSION_BANK_MAX_BYTES="${MTPLX_SESSION_BANK_MAX_BYTES:-1536M}"

# Enable wide, target-verified proposals only for long verbatim prompt matches.
# A bad match can waste a full verification pass on open-ended generation.
if [[ "${REWRITE:-0}" == "1" ]]; then
  export MTPLX_RAMP_ENABLED="${MTPLX_RAMP_ENABLED:-1}"
  export MTPLX_RAMP_BLOCK="${MTPLX_RAMP_BLOCK:-255}"
  export MTPLX_RAMP_FUZZY="${MTPLX_RAMP_FUZZY:-0}"
  export MTPLX_CONTEXT_COPY_NGMIN="${MTPLX_CONTEXT_COPY_NGMIN:-16}"
  export MTPLX_STREAM_PACER="${MTPLX_STREAM_PACER:-0}"
fi

EXTRA_ARGS=()
if [[ "$ALLOW_SWAP" != "0" ]]; then
  EXTRA_ARGS+=(--allow-swap)
fi

exec "$DIR/.venv/bin/python" "$DIR/scripts/serve_tiel_metal.py" serve \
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
  "${EXTRA_ARGS[@]}" \
  "$@"
