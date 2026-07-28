#!/usr/bin/env bash
set -euo pipefail

focus_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
focus_repo_dir="$(cd "$focus_script_dir/.." && pwd)"
focus_template_dir="$focus_repo_dir/deploy/systemd"
focus_unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
focus_backup_dir="$focus_repo_dir/runtime/migration-backups/$(date +%Y%m%d-%H%M%S)"
focus_dry_run=false
focus_ollama_bin="$(command -v ollama 2>/dev/null || true)"
if [[ -z "$focus_ollama_bin" && -x "$HOME/.local/bin/ollama" ]]; then
  focus_ollama_bin="$HOME/.local/bin/ollama"
fi
focus_ollama_bin="${focus_ollama_bin:-/usr/local/bin/ollama}"

if [[ ${1:-} == "--dry-run" ]]; then
  focus_dry_run=true
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi

focus_units=(
  sparkht-ollama.service
  sparkht-qwen-asr.service
  sparkht-qwen-tts.service
  sparkht-step3-vllm.service
  sparkht-focus.service
)

for focus_unit in "${focus_units[@]}"; do
  focus_template="$focus_template_dir/$focus_unit.in"
  if [[ ! -s "$focus_template" ]]; then
    echo "Missing systemd template: $focus_template" >&2
    exit 1
  fi
done

if "$focus_dry_run"; then
  printf 'Would install user services into %s:\n' "$focus_unit_dir"
  printf '  %s\n' "${focus_units[@]}"
  exit 0
fi

mkdir -p "$focus_unit_dir"
for focus_unit in "${focus_units[@]}"; do
  focus_target="$focus_unit_dir/$focus_unit"
  if [[ -f "$focus_target" ]]; then
    mkdir -p "$focus_backup_dir"
    cp -a "$focus_target" "$focus_backup_dir/"
  fi
  focus_temp="$(mktemp)"
  sed "s|@REPO_DIR@|$focus_repo_dir|g" \
    "$focus_template_dir/$focus_unit.in" |
    sed "s|@OLLAMA_BIN@|$focus_ollama_bin|g" >"$focus_temp"
  install -m 0644 "$focus_temp" "$focus_target"
  rm -f "$focus_temp"
done

systemctl --user daemon-reload
printf 'Installed %d SparkHT user services in %s\n' \
  "${#focus_units[@]}" "$focus_unit_dir"
if [[ -d "$focus_backup_dir" ]]; then
  printf 'Previous units were backed up to %s\n' "$focus_backup_dir"
fi
