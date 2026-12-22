#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:$PYTHONPATH}"
export LOG_LEVEL="${LOG_LEVEL:-WARNING}"
export SWANLAB_PROJECT_NAME="${SWANLAB_PROJECT_NAME:-RL-MTC}"
if [[ -z "${SWANLAB_MODE:-}" ]]; then
  if [[ -n "${SWANLAB_API_KEY:-}" || -s .swanlab/.netrc || -s "${HOME}/.swanlab/.netrc" ]]; then
    export SWANLAB_MODE=online
  else
    export SWANLAB_MODE=offline
  fi
fi
case "${SWANLAB_MODE}" in
  online|offline|disabled) ;;
  *) echo "SWANLAB_MODE must be online, offline or disabled" >&2; exit 2 ;;
esac
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
exec python -m rlmtc.train.runner "$@"
