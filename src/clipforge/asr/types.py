"""Transcript data model shared by every ASR backend and downstream stage."""

from __future__ import annotations

from pydantic import BaseModel


class Word(BaseModel):
    w: str  # text without surrounding whitespace
    s: float  # start, seconds from the start of the source
    e: float  # end
    p: float | None = None  # confidence 0-1 when the backend reports it
    speaker: str | None = None


class Sentence(BaseModel):
    text: str
    s: float
    e: float
    speaker: str | None = None
    first_word: int  # index into Transcript.words
    last_word: int  # inclusive


class Transcript(BaseModel):
    language: str | None
    duration_s: float
    backend: str
    model: str
    alignment: str  # "whisperx" | "native"
    diarization: str  # "pyannote" | "deepgram" | "none: <reason>"
    words: list[Word]
    sentences: list[Sentence]
