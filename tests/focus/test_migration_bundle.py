import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_migration_bundle_validator() -> None:
    result = subprocess.run(
        ["python3", "scripts/validate_migration_bundle.py"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_manifest_has_no_legacy_runtime_dependency() -> None:
    manifest = json.loads(
        (ROOT / "deploy/runtime-manifest.json").read_text(encoding="utf-8")
    )
    purpose = manifest["purpose"]
    assert "without WatcheRobot_server or VILab-server" in purpose
    assert (
        manifest["services"]["qwen_asr"]["entrypoint"] == "python -m focus.asr_service"
    )
