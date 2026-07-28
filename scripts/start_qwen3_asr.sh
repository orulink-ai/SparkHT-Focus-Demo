#!/usr/bin/env bash
set -euo pipefail

focus_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
focus_repo_dir="$(cd "$focus_script_dir/.." && pwd)"
focus_python="$focus_repo_dir/.asr-venv/bin/python"

if [[ ! -x "$focus_python" ]]; then
  echo "ASR environment is missing: $focus_python" >&2
  exit 1
fi

export QWEN_ASR_MODEL_PATH="${QWEN_ASR_MODEL_PATH:-$focus_repo_dir/.models/Qwen3-ASR-1.7B}"
export QWEN_ASR_MODEL="${QWEN_ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}"
export QWEN_ASR_HOST="${QWEN_ASR_HOST:-127.0.0.1}"
export QWEN_ASR_PORT="${QWEN_ASR_PORT:-8010}"
export QWEN_ASR_GPU_MEMORY_UTILIZATION="${QWEN_ASR_GPU_MEMORY_UTILIZATION:-0.08}"
export QWEN_ASR_MAX_MODEL_LEN="${QWEN_ASR_MAX_MODEL_LEN:-2048}"
export QWEN_ASR_MAX_NEW_TOKENS="${QWEN_ASR_MAX_NEW_TOKENS:-48}"
export QWEN_ASR_PRELOAD="${QWEN_ASR_PRELOAD:-true}"
export PYTHONPATH="$focus_repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"

"$focus_script_dir/verify_qwen3_asr_model.sh"

exec "$focus_python" -m focus.asr_service
