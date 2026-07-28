from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "deploy/runtime-manifest.json"
ENVIRONMENTS = {
    "focus_gateway": ROOT / ".venv/bin/python",
    "qwen_asr": ROOT / ".asr-venv/bin/python",
    "qwen_tts": ROOT / ".tts-venv/bin/python",
    "step3_vl": ROOT / ".vllm-venv/bin/python",
}


def installed_packages(python: Path) -> dict[str, str]:
    code = (
        "import importlib.metadata, json;"
        "print(json.dumps({d.metadata['Name'].lower(): d.version "
        "for d in importlib.metadata.distributions()}))"
    )
    result = subprocess.run(
        [str(python), "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def check(*, require_all: bool) -> list[str]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []
    services = manifest["services"]

    for service_name, python in ENVIRONMENTS.items():
        if not python.is_file():
            if require_all:
                errors.append(f"{service_name} environment is missing: {python}")
            continue
        expected = services[service_name].get("packages", {})
        if service_name == "focus_gateway":
            expected = {"watcherobot": services[service_name]["watcherobot"]}
        actual = installed_packages(python)
        for package, version in expected.items():
            observed = actual.get(package.lower())
            if observed != version:
                errors.append(
                    f"{service_name}: {package} expected {version}, found {observed}"
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="fail when any expected virtual environment is absent",
    )
    args = parser.parse_args()
    errors = check(require_all=args.require_all)
    if errors:
        for error in errors:
            print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    print("Runtime version check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
