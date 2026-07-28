#!/usr/bin/env bash
set -euo pipefail

focus_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
focus_repo_dir="$(cd "$focus_script_dir/.." && pwd)"
focus_vllm_omni="$focus_repo_dir/.tts-venv/bin/vllm-omni"
focus_model="${QWEN_TTS_MODEL_PATH:-$focus_repo_dir/.models/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
focus_model_name="${QWEN_TTS_MODEL:-Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
focus_config="$focus_repo_dir/deploy/qwen3_tts_spark.yaml"

if [[ ! -x "$focus_vllm_omni" ]]; then
  echo "TTS environment is missing: $focus_vllm_omni" >&2
  exit 1
fi
if [[ ! -s "$focus_config" ]]; then
  echo "TTS deployment config is missing: $focus_config" >&2
  exit 1
fi

"$focus_script_dir/verify_qwen3_tts_model.sh"

exec "$focus_vllm_omni" serve "$focus_model" \
  --omni \
  --deploy-config "$focus_config" \
  --host "${QWEN_TTS_HOST:-127.0.0.1}" \
  --port "${QWEN_TTS_PORT:-8030}" \
  --served-model-name "$focus_model_name" \
  --disable-log-stats
