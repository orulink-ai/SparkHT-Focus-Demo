#!/usr/bin/env bash
set -euo pipefail

focus_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
focus_repo_dir="$(cd "$focus_script_dir/.." && pwd)"

exec "$focus_script_dir/verify_model_manifest.sh" \
  "${QWEN_TTS_MODEL_PATH:-$focus_repo_dir/.models/Qwen3-TTS-12Hz-0.6B-CustomVoice}" \
  "$focus_repo_dir/deploy/models/qwen3-tts-0.6b.sha256"
