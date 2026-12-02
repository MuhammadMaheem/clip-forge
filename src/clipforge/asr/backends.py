"""ASR backends. Each turns one audio chunk into word-timed text (times relative to the chunk).

local     faster-whisper on CPU (D-02: files up to asr.local_max_minutes)
groq      Groq whisper-large-v3-turbo, chunked uploads
deepgram  Deepgram Nova-3, whole file in one request so speaker ids stay consistent
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from clipforge.asr.types import Word
from clipforge.config import AsrBackend, Config, Secrets


# Style primer: nudges Whisper to emit capitalised, punctuated sentences (sentence snapping needs them).
_PUNCT_PROMPT = "Welcome back. So, here's the thing: we talked about it, and honestly, it was wild. Right?"


class AsrError(RuntimeError):
    pass


@dataclass
class ChunkResult:
    words: list[Word]
    language: str | None


class Backend(Protocol):
    name: str
    model: str
    chunked: bool  # False: send the whole file in one call
    diarizes: bool  # words come back with speaker labels

    def transcribe(self, audio: Path, language: str | None) -> ChunkResult: ...


def resolve_backend(cfg: Config, duration_s: float, secrets: Secrets | None = None) -> AsrBackend:
    """D-02/D-21: `auto` = a cloud key if one is set (Groq first, then Deepgram), at any length;
    otherwise local faster-whisper (slow, ~RTF 0.6-0.9, but needs no key)."""
    secrets = secrets or Secrets()
    want = cfg.asr.backend
    if want != AsrBackend.AUTO:
        return want
    if secrets.groq_api_key:
        return AsrBackend.GROQ
    if secrets.deepgram_api_key:
        return AsrBackend.DEEPGRAM
    return AsrBackend.LOCAL  # no key: slow (RTF ~0.9) but works; the stage logs a warning


def make_backend(kind: AsrBackend, cfg: Config, secrets: Secrets | None = None) -> Backend:
    secrets = secrets or Secrets()
    if kind == AsrBackend.LOCAL:
        from clipforge import hardware
        dev, ctype = hardware.whisper_setup(cfg.hardware.device, cfg.asr.local_compute_type)
        return LocalBackend(cfg.asr.local_model, ctype, device=dev)
    if kind == AsrBackend.GROQ:
        if not secrets.groq_api_key:
            raise AsrError("asr.backend=groq needs GROQ_API_KEY in .env")
        return GroqBackend(secrets.groq_api_key.get_secret_value())
    if kind == AsrBackend.DEEPGRAM:
        if not secrets.deepgram_api_key:
            raise AsrError("asr.backend=deepgram needs DEEPGRAM_API_KEY in .env")
        return DeepgramBackend(secrets.deepgram_api_key.get_secret_value())
    raise AsrError(f"unsupported backend {kind}")


class LocalBackend:
    name = "local"
    chunked = True
    diarizes = False

    def __init__(self, model: str, compute_type: str, threads: int | None = None, device: str = "cpu"):
        self.model = model
        self._compute_type = compute_type
        self._device = device
        self._threads = threads
        self._wm = None

    def _load(self):
        if self._wm is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise AsrError("local ASR needs the extra: uv sync --extra asr-local") from exc
            import os

            try:
                self._wm = WhisperModel(self.model, device=self._device, compute_type=self._compute_type,
                                        cpu_threads=self._threads or os.cpu_count() or 4)
            except Exception:
                if self._device == "cpu":
                    raise
                self._fall_back_to_cpu()  # the GPU libraries are missing or broken: run on the CPU instead
                return self._load()
        return self._wm

    def _fall_back_to_cpu(self) -> None:
        self._device, self._compute_type, self._wm = "cpu", "int8", None

    def transcribe(self, audio: Path, language: str | None) -> ChunkResult:
        def run():
            segments, info = self._load().transcribe(
                str(audio), word_timestamps=True, vad_filter=True, beam_size=5, language=language,
                condition_on_previous_text=False,  # avoids runaway repetition on long audio
                initial_prompt=_PUNCT_PROMPT)  # without it Whisper drops punctuation/case on cold chunks
            words = [Word(w=w.word.strip(), s=round(w.start, 3), e=round(w.end, 3), p=round(w.probability, 3))
                     for seg in segments for w in (seg.words or []) if w.word.strip()]
            return ChunkResult(words, info.language)

        try:
            return run()
        except RuntimeError:  # CUDA errors surface at the first decode (missing cuBLAS/cuDNN, out of memory)
            if self._device == "cpu":
                raise
            self._fall_back_to_cpu()
            return run()


class GroqBackend:
    name = "groq"
    model = "whisper-large-v3-turbo"
    chunked = True
    diarizes = False

    def __init__(self, api_key: str):
        self._key = api_key

    def transcribe(self, audio: Path, language: str | None) -> ChunkResult:
        mp3 = audio.with_suffix(".mp3")  # Groq caps uploads at 25 MB: 10 min of 48 kbps mono is ~3.6 MB
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(audio),
                        "-ac", "1", "-c:a", "libmp3lame", "-b:a", "48k", str(mp3)], check=True)
        data = {"model": self.model, "response_format": "verbose_json",
                "timestamp_granularities[]": "word", "temperature": "0"}
        if language:
            data["language"] = language
        with mp3.open("rb") as fh:
            body = _post_with_retry(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self._key}"}, data=data,
                files={"file": (mp3.name, fh, "audio/mpeg")})
        mp3.unlink(missing_ok=True)
        words = [Word(w=w["word"].strip(), s=float(w["start"]), e=float(w["end"]))
                 for w in body.get("words", []) if w["word"].strip()]
        return ChunkResult(words, body.get("language"))


class DeepgramBackend:
    name = "deepgram"
    model = "nova-3"
    chunked = False
    diarizes = True

    def __init__(self, api_key: str):
        self._key = api_key

    def transcribe(self, audio: Path, language: str | None) -> ChunkResult:
        params = {"model": self.model, "smart_format": "true", "punctuate": "true", "diarize": "true"}
        if language:
            params["language"] = language
        else:
            params["detect_language"] = "true"
        with audio.open("rb") as fh:
            body = _post_with_retry(
                "https://api.deepgram.com/v1/listen", params=params, content=fh.read(),
                headers={"Authorization": f"Token {self._key}", "Content-Type": "audio/wav"})
        chan = body["results"]["channels"][0]
        alt = chan["alternatives"][0]
        words = [Word(w=w.get("punctuated_word", w["word"]).strip(), s=w["start"], e=w["end"],
                      p=w.get("confidence"), speaker=f"S{w['speaker']}" if "speaker" in w else None)
                 for w in alt.get("words", [])]
        return ChunkResult(words, chan.get("detected_language"))


def _post_with_retry(url: str, *, attempts: int = 4, **kwargs) -> dict:
    last: Exception | None = None
    for i in range(attempts):
        try:
            resp = httpx.post(url, timeout=httpx.Timeout(900, connect=30), **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise AsrError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            return resp.json()
        except (httpx.TransportError, AsrError) as exc:
            last = exc
            time.sleep(2 ** i * 2)
        except httpx.HTTPStatusError as exc:
            raise AsrError(f"{url}: HTTP {exc.response.status_code}: {exc.response.text[:300]}") from exc
    raise AsrError(f"{url} failed after {attempts} attempts: {last}")
