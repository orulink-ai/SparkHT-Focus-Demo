from __future__ import annotations

import asyncio
import importlib
import os
import sys
import tempfile
import threading
import types
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile


class Transcriber(Protocol):
    model_name: str

    @property
    def loaded(self) -> bool: ...

    def load(self) -> None: ...

    def transcribe(self, audio_path: Path, language: str | None) -> str: ...


class Qwen3AsrTranscriber:
    """Repository-owned Qwen3-ASR runtime without a VILab server dependency."""

    def __init__(
        self,
        *,
        model_path: Path,
        model_name: str = "Qwen/Qwen3-ASR-1.7B",
        gpu_memory_utilization: float = 0.08,
        max_model_len: int = 2048,
        max_new_tokens: int = 48,
    ) -> None:
        self.model_path = model_path
        self.model_name = model_name
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self._model: object | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if not self.model_path.is_dir():
                raise RuntimeError(f"Qwen3-ASR model is missing: {self.model_path}")

            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")
            os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")
            for candidate in (
                "/usr/local/cuda-13.0/bin/ptxas",
                "/usr/local/cuda/bin/ptxas",
            ):
                if (
                    not os.environ.get("TRITON_PTXAS_PATH")
                    and Path(candidate).is_file()
                ):
                    os.environ["TRITON_PTXAS_PATH"] = candidate

            self._apply_vllm_compatibility()
            from qwen_asr import Qwen3ASRModel
            from qwen_asr.core.vllm_backend import (
                Qwen3ASRForConditionalGeneration,
            )
            from vllm import ModelRegistry

            try:
                ModelRegistry.register_model(
                    "Qwen3ASRForConditionalGeneration",
                    Qwen3ASRForConditionalGeneration,
                )
            except Exception:
                # A second app import in the same interpreter may register it already.
                pass

            self._model = Qwen3ASRModel.LLM(
                model=str(self.model_path),
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                enforce_eager=True,
                max_num_seqs=1,
                max_new_tokens=self.max_new_tokens,
                trust_remote_code=True,
            )

    def transcribe(self, audio_path: Path, language: str | None) -> str:
        self.load()
        normalized_language = self._normalize_language(language)
        with self._lock:
            assert self._model is not None
            results = self._model.transcribe(
                audio=str(audio_path),
                language=normalized_language,
                return_time_stamps=False,
            )
        if not isinstance(results, list) or len(results) != 1:
            raise RuntimeError("Qwen3-ASR returned an unexpected result count")
        text = getattr(results[0], "text", "")
        if not isinstance(text, str):
            raise RuntimeError("Qwen3-ASR returned a non-text result")
        return text.strip()

    @staticmethod
    def _normalize_language(language: str | None) -> str | None:
        value = (language or "").strip()
        aliases = {
            "": None,
            "auto": None,
            "zh": "Chinese",
            "zh-cn": "Chinese",
            "zh-hans": "Chinese",
            "cmn": "Chinese",
            "chinese": "Chinese",
            "en": "English",
            "en-us": "English",
            "en-gb": "English",
            "english": "English",
        }
        return aliases.get(value.lower(), value)

    @classmethod
    def _apply_vllm_compatibility(cls) -> None:
        """Keep qwen-asr 0.0.6 compatible with the pinned vLLM 0.13 namespace."""

        cls._alias_module(
            "vllm.model_executor.layers.attention.mm_encoder_attention",
            "vllm.attention.layers.mm_encoder_attention",
        )
        cls._alias_module(
            "vllm.v1.attention.backends.registry",
            "vllm.attention.backends.registry",
        )

    @staticmethod
    def _alias_module(old: str, new: str) -> None:
        try:
            importlib.import_module(old)
            return
        except Exception:
            pass
        actual = importlib.import_module(new)
        parent = old.rsplit(".", 1)[0]
        parts = parent.split(".")
        for index in range(1, len(parts) + 1):
            name = ".".join(parts[:index])
            if name in sys.modules:
                continue
            try:
                importlib.import_module(name)
            except Exception:
                package = types.ModuleType(name)
                package.__path__ = []  # type: ignore[attr-defined]
                sys.modules[name] = package
        sys.modules[old] = actual


def create_asr_app(
    *,
    transcriber: Transcriber | None = None,
    preload: bool | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    model_path = Path(
        os.getenv("QWEN_ASR_MODEL_PATH", ".models/Qwen3-ASR-1.7B")
    ).resolve()
    runtime = transcriber or Qwen3AsrTranscriber(
        model_path=model_path,
        model_name=os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B"),
        gpu_memory_utilization=float(
            os.getenv("QWEN_ASR_GPU_MEMORY_UTILIZATION", "0.08")
        ),
        max_model_len=int(os.getenv("QWEN_ASR_MAX_MODEL_LEN", "2048")),
        max_new_tokens=int(os.getenv("QWEN_ASR_MAX_NEW_TOKENS", "48")),
    )
    should_preload = (
        _env_flag("QWEN_ASR_PRELOAD", default=True) if preload is None else preload
    )
    upload_limit = max_upload_bytes or int(
        os.getenv("QWEN_ASR_MAX_UPLOAD_BYTES", str(32 * 1024 * 1024))
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if should_preload:
            await asyncio.to_thread(runtime.load)
        yield

    app = FastAPI(
        title="SparkHT Qwen3-ASR",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "healthy",
            "model": runtime.model_name,
            "loaded": runtime.loaded,
            "backend": "qwen-asr-vllm",
        }

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),
        language: str = Form(default="zh"),
        model: str | None = Form(default=None),
    ) -> dict[str, str]:
        del model  # Accepted for OpenAI-compatible clients; deployment owns the model.
        payload = await file.read(upload_limit + 1)
        if not payload:
            raise HTTPException(status_code=400, detail="audio file is empty")
        if len(payload) > upload_limit:
            raise HTTPException(status_code=413, detail="audio file is too large")

        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        audio_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="sparkht-asr-",
                suffix=suffix,
                delete=False,
            ) as handle:
                handle.write(payload)
                audio_path = Path(handle.name)
            text = await asyncio.to_thread(
                runtime.transcribe,
                audio_path,
                language,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            if audio_path is not None:
                audio_path.unlink(missing_ok=True)
        return {"text": text}

    return app


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


app = create_asr_app()


def main() -> None:
    uvicorn.run(
        app,
        host=os.getenv("QWEN_ASR_HOST", "127.0.0.1"),
        port=int(os.getenv("QWEN_ASR_PORT", "8010")),
        log_level=os.getenv("QWEN_ASR_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
