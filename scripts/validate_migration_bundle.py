from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "deploy/runtime-manifest.json"
PIN_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(?:\[[^]]+\])?\s*(?:==|@\s+https://)")
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}  \S")


def validate() -> list[str]:
    errors: list[str] = []
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"cannot parse {MANIFEST_PATH.relative_to(ROOT)}: {exc}"]

    if manifest.get("schema_version") != 1:
        errors.append("runtime manifest schema_version must be 1")
    if manifest.get("platform", {}).get("architecture") != "aarch64":
        errors.append("runtime manifest must record the DGX Spark aarch64 architecture")

    required_services = {
        "focus_gateway",
        "qwen_asr",
        "qwen_tts",
        "step3_vl",
        "ollama",
    }
    missing_services = required_services - set(manifest.get("services", {}))
    if missing_services:
        errors.append(
            f"runtime manifest is missing services: {sorted(missing_services)}"
        )

    referenced = [
        "deploy/qwen3_tts_spark.yaml",
        "deploy/requirements/asr.txt",
        "deploy/requirements/tts.txt",
        "deploy/requirements/step3.txt",
        "deploy/models/qwen3-asr-1.7b.sha256",
        "deploy/models/qwen3-tts-0.6b.sha256",
        "scripts/step3-vl-10b-fp8.sha256",
        "scripts/bootstrap_dgx_spark.sh",
        "scripts/install_user_services.sh",
        "scripts/start_qwen3_asr.sh",
        "scripts/start_qwen3_tts.sh",
        "scripts/check_runtime_versions.py",
        "deploy/systemd/sparkht-ollama.service.in",
    ]
    for relative in referenced:
        if not (ROOT / relative).is_file():
            errors.append(f"missing migration file: {relative}")

    for relative in (
        "deploy/requirements/asr.txt",
        "deploy/requirements/tts.txt",
        "deploy/requirements/step3.txt",
    ):
        path = ROOT / relative
        if not path.exists():
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            stripped = line.strip()
            if (
                stripped
                and not stripped.startswith("#")
                and not PIN_PATTERN.match(stripped)
            ):
                errors.append(f"{relative}:{number} is not exactly pinned")

    for relative in (
        "deploy/models/qwen3-asr-1.7b.sha256",
        "deploy/models/qwen3-tts-0.6b.sha256",
        "scripts/step3-vl-10b-fp8.sha256",
    ):
        path = ROOT / relative
        if not path.exists():
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if line and not SHA_PATTERN.match(line):
                errors.append(f"{relative}:{number} is not a sha256sum record")

    tts_config = ROOT / "deploy/qwen3_tts_spark.yaml"
    if tts_config.exists():
        actual = hashlib.sha256(tts_config.read_bytes()).hexdigest()
        expected = (
            manifest.get("services", {}).get("qwen_tts", {}).get("deploy_config_sha256")
        )
        if actual != expected:
            errors.append(
                "Qwen3-TTS config hash differs from deploy_config_sha256 "
                f"({actual} != {expected})"
            )

    for template in (ROOT / "deploy/systemd").glob("*.service.in"):
        text = template.read_text(encoding="utf-8")
        if "@REPO_DIR@" not in text and "@OLLAMA_BIN@" not in text:
            errors.append(
                f"{template.relative_to(ROOT)} lacks a relocatable path placeholder"
            )
        if "/home/" in text:
            errors.append(
                f"{template.relative_to(ROOT)} contains an absolute home path"
            )

    return errors


def main() -> int:
    errors = validate()
    if errors:
        for error in errors:
            print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    print("Migration bundle validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
