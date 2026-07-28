#!/usr/bin/env bash
set -euo pipefail

focus_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
focus_repo_dir="$(cd "$focus_script_dir/.." && pwd)"

exec "$focus_script_dir/verify_model_manifest.sh" \
  "${QWEN_ASR_MODEL_PATH:-$focus_repo_dir/.models/Qwen3-ASR-1.7B}" \
  "$focus_repo_dir/deploy/models/qwen3-asr-1.7b.sha256"
