#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LOG_LEVEL=${LOG_LEVEL:-WARNING} VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-WARNING}
export WANDB_PROJECT=${WANDB_PROJECT:-RL-MTC} WANDB_SILENT=${WANDB_SILENT:-true}
if [[ -z "${WANDB_MODE:-}" ]]; then
  if [[ -n "${WANDB_API_KEY:-}" ]] || grep -qsE 'machine[[:space:]]+api\.wandb\.ai([[:space:]]|$)' "${NETRC:-$HOME/.netrc}"; then
    export WANDB_MODE=online
  else
    export WANDB_MODE=offline
  fi
fi
case "$WANDB_MODE" in
  online|offline|disabled) ;;
  *) echo "WANDB_MODE must be online, offline or disabled" >&2; exit 2;;
esac
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
exec python -m train.launch "$@"
