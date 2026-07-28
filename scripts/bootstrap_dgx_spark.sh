#!/usr/bin/env bash
set -euo pipefail

focus_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
focus_repo_dir="$(cd "$focus_script_dir/.." && pwd)"
focus_dry_run=false
focus_assume_yes=false
focus_skip_models=false
focus_skip_start=false
focus_skip_ollama_install=false

focus_usage() {
  cat <<'EOF'
Usage: scripts/bootstrap_dgx_spark.sh [OPTIONS]

Rebuild all SparkHT Focus environments, models, and user services on a new
NVIDIA DGX Spark.

Options:
  --yes                  Confirm package/model downloads and service install.
  --dry-run              Print the migration plan without changing the host.
  --skip-models          Do not download or verify model weights.
  --skip-start           Install environments and units but do not start them.
  --skip-ollama-install  Require an existing Ollama installation.
  -h, --help             Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes)
      focus_assume_yes=true
      ;;
    --dry-run)
      focus_dry_run=true
      ;;
    --skip-models)
      focus_skip_models=true
      ;;
    --skip-start)
      focus_skip_start=true
      ;;
    --skip-ollama-install)
      focus_skip_ollama_install=true
      ;;
    -h | --help)
      focus_usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      focus_usage >&2
      exit 2
      ;;
  esac
  shift
done

focus_print_command() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
}

focus_run() {
  focus_print_command "$@"
  if ! "$focus_dry_run"; then
    "$@"
  fi
}

focus_require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'Required command is missing: %s\n' "$1" >&2
    exit 1
  fi
}

focus_wait_url() {
  local focus_label="$1"
  local focus_url="$2"
  local focus_timeout="$3"
  local focus_elapsed=0
  while ((focus_elapsed < focus_timeout)); do
    if curl --fail --silent --max-time 5 --output /dev/null "$focus_url"; then
      printf '[ OK ] %s: %s\n' "$focus_label" "$focus_url"
      return 0
    fi
    sleep 5
    focus_elapsed=$((focus_elapsed + 5))
  done
  printf '[FAIL] %s did not become ready in %d seconds: %s\n' \
    "$focus_label" "$focus_timeout" "$focus_url" >&2
  return 1
}

focus_create_environment() {
  local focus_environment="$1"
  local focus_requirements="$2"
  focus_run python3.12 -m venv "$focus_environment"
  focus_run "$focus_environment/bin/python" -m pip install \
    --upgrade pip setuptools wheel
  focus_run "$focus_environment/bin/python" -m pip install \
    --requirement "$focus_requirements"
}

cd "$focus_repo_dir"

focus_require_command uname
focus_require_command sha256sum
focus_require_command curl
focus_require_command systemctl
focus_require_command python3.12

if [[ "$(uname -m)" != "aarch64" ]]; then
  printf 'This migration baseline targets DGX Spark aarch64; found %s.\n' \
    "$(uname -m)" >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required; install the DGX Spark NVIDIA stack first." >&2
  exit 1
fi
if ! "$focus_skip_models"; then
  focus_available_bytes="$(df --output=avail -B1 "$focus_repo_dir" | tail -n 1)"
  focus_required_bytes=$((80 * 1024 * 1024 * 1024))
  if ((focus_available_bytes < focus_required_bytes)); then
    printf 'At least 80 GiB free disk is required; found %d GiB.\n' \
      "$((focus_available_bytes / 1024 / 1024 / 1024))" >&2
    exit 1
  fi
fi
if ! "$focus_dry_run" && ! "$focus_assume_yes"; then
  echo "This installs four Python environments, downloads model weights,"
  echo "installs user services, and may install Ollama."
  read -r -p "Continue? [y/N] " focus_answer
  if [[ ! "$focus_answer" =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 1
  fi
fi

python3 scripts/validate_migration_bundle.py

focus_run python3.12 -m venv .venv
focus_run .venv/bin/python -m pip install --upgrade pip setuptools wheel
focus_run .venv/bin/python -m pip install 'websockets>=12,<16'
focus_run .venv/bin/python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --no-deps watcherobot==0.1.0a4
focus_run .venv/bin/python -m pip install -e '.[test,model]'

focus_create_environment .asr-venv deploy/requirements/asr.txt
focus_create_environment .tts-venv deploy/requirements/tts.txt
focus_create_environment .vllm-venv deploy/requirements/step3.txt

if [[ ! -f .env ]]; then
  focus_run cp .env.example .env
fi

if ! "$focus_skip_models"; then
  focus_run env HF_XET_HIGH_PERFORMANCE=1 .venv/bin/hf download \
    Qwen/Qwen3-ASR-1.7B \
    --local-dir .models/Qwen3-ASR-1.7B \
    --max-workers 4
  focus_run env HF_XET_HIGH_PERFORMANCE=1 .venv/bin/hf download \
    Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
    --revision 85e237c12c027371202489a0ec509ded67b5e4b5 \
    --local-dir .models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
    --max-workers 4
  focus_run env HF_XET_HIGH_PERFORMANCE=1 .venv/bin/hf download \
    stepfun-ai/Step3-VL-10B-FP8 \
    --local-dir .models/Step3-VL-10B-FP8 \
    --max-workers 4
  focus_run scripts/verify_qwen3_asr_model.sh
  focus_run scripts/verify_qwen3_tts_model.sh
  focus_run scripts/verify_step3_model.sh
fi

if ! command -v ollama >/dev/null 2>&1; then
  if "$focus_skip_ollama_install"; then
    echo "Ollama is missing and --skip-ollama-install was selected." >&2
    exit 1
  fi
  focus_installer="$(mktemp)"
  trap 'rm -f "${focus_installer:-}"' EXIT
  focus_run curl --fail --silent --show-error --location \
    https://ollama.com/install.sh --output "$focus_installer"
  focus_run env OLLAMA_VERSION=0.31.2 sh "$focus_installer"
fi
focus_ollama_command="$(command -v ollama 2>/dev/null || printf 'ollama')"
if ! "$focus_dry_run"; then
  focus_ollama_version="$("$focus_ollama_command" --version | awk '{print $NF}')"
  if [[ "$focus_ollama_version" != "0.31.2" ]]; then
    printf 'Ollama 0.31.2 is required; found %s.\n' "$focus_ollama_version" >&2
    exit 1
  fi
  python3 scripts/check_runtime_versions.py --require-all
fi

if "$focus_dry_run"; then
  focus_run scripts/install_user_services.sh --dry-run
else
  focus_run scripts/install_user_services.sh
fi

focus_services=(
  sparkht-ollama.service
  sparkht-qwen-asr.service
  sparkht-qwen-tts.service
  sparkht-step3-vllm.service
  sparkht-focus.service
)
focus_run systemctl --user enable "${focus_services[@]}"

if "$focus_skip_start"; then
  echo "Migration preparation complete; services were installed but not started."
  exit 0
fi
if "$focus_skip_models"; then
  echo "--skip-models requires --skip-start on a new machine." >&2
  exit 1
fi

focus_run systemctl --user start sparkht-ollama.service
if ! "$focus_dry_run"; then
  focus_wait_url "Ollama" "http://127.0.0.1:11434/api/tags" 120
fi
focus_run "$focus_ollama_command" pull qwen3:0.6b

focus_run systemctl --user start sparkht-qwen-asr.service
if ! "$focus_dry_run"; then
  focus_wait_url "Qwen3-ASR" "http://127.0.0.1:8010/health" 900
fi

focus_run systemctl --user start sparkht-qwen-tts.service
if ! "$focus_dry_run"; then
  focus_wait_url "Qwen3-TTS" "http://127.0.0.1:8030/health" 900
fi

focus_run systemctl --user start sparkht-step3-vllm.service
if ! "$focus_dry_run"; then
  focus_wait_url "Step3-VL" "http://127.0.0.1:8040/v1/models" 900
fi

focus_run systemctl --user start sparkht-focus.service
if ! "$focus_dry_run"; then
  focus_wait_url "Focus gateway" "http://127.0.0.1:8780/health" 180
  scripts/check_focus_services.sh --full
fi

echo "DGX Spark migration completed."
echo "Open http://<spark-ip>:8780/ and enter the current robot pairing code."
