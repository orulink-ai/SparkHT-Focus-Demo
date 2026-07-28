#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 MODEL_DIR SHA256_MANIFEST" >&2
  exit 2
fi

focus_model_dir="$(realpath "$1")"
focus_manifest="$(realpath "$2")"

if [[ ! -d "$focus_model_dir" ]]; then
  echo "Model directory is missing: $focus_model_dir" >&2
  exit 1
fi
if [[ ! -s "$focus_manifest" ]]; then
  echo "Checksum manifest is missing: $focus_manifest" >&2
  exit 1
fi

(
  cd "$focus_model_dir"
  sha256sum --check "$focus_manifest"
)
