from pathlib import Path

import httpx
import pytest

from focus.asr_service import Qwen3AsrTranscriber, create_asr_app


class FakeTranscriber:
    model_name = "Qwen/Qwen3-ASR-1.7B"
    loaded = True

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, audio_path: Path, language: str | None) -> str:
        assert audio_path.read_bytes() == b"RIFF-demo"
        assert language == "zh"
        return "开始专注"


@pytest.mark.asyncio
async def test_asr_service_matches_gateway_contract() -> None:
    app = create_asr_app(transcriber=FakeTranscriber(), preload=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://asr",
    ) as client:
        health = await client.get("/health")
        response = await client.post(
            "/v1/audio/transcriptions",
            data={"language": "zh"},
            files={"file": ("audio.wav", b"RIFF-demo", "audio/wav")},
        )

    assert health.json() == {
        "status": "healthy",
        "model": "Qwen/Qwen3-ASR-1.7B",
        "loaded": True,
        "backend": "qwen-asr-vllm",
    }
    assert response.status_code == 200
    assert response.json() == {"text": "开始专注"}


@pytest.mark.asyncio
async def test_asr_service_rejects_oversized_upload() -> None:
    app = create_asr_app(
        transcriber=FakeTranscriber(),
        preload=False,
        max_upload_bytes=4,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://asr",
    ) as client:
        response = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"12345", "audio/wav")},
        )
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("zh", "Chinese"),
        ("zh-CN", "Chinese"),
        ("en", "English"),
        ("auto", None),
        ("Japanese", "Japanese"),
    ],
)
def test_asr_language_aliases(raw: str, expected: str | None) -> None:
    assert Qwen3AsrTranscriber._normalize_language(raw) == expected
