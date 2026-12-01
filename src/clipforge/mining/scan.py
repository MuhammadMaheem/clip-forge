"""LLM window scanner: 8-10 min transcript windows (overlapping) -> candidate moments."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from clipforge.asr.types import Sentence, Transcript
from clipforge.llm.client import LlmRequest

Category = Literal["funny", "hot_take", "story", "argument", "rage_fail", "wholesome", "insight",
                   "reveal", "clutch", "other"]  # R3.3


class Candidate(BaseModel):
    start: float = Field(description="clip start, seconds on the SOURCE timeline")
    end: float = Field(description="clip end, seconds on the SOURCE timeline")
    title: str
    hook_line: str = Field(description="the strongest spoken line (verbatim) in the first seconds")
    payoff: str = Field(description="what the viewer gets at the end (verbatim line or description)")
    category: Category
    # 0-10 per RULES_PLAYBOOK §3 factors (audience signal is measured, not asked)
    hook: int = Field(ge=0, le=10)
    standalone: int = Field(ge=0, le=10)
    emotion: int = Field(ge=0, le=10)
    payoff_score: int = Field(ge=0, le=10)
    novelty: int = Field(ge=0, le=10)
    trend: int = Field(ge=0, le=10)
    story_clip: bool = Field(False, description="needs >60 s to land (R4.6)")
    reasons: list[str] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def _ordered(self):
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class WindowResult(BaseModel):
    candidates: list[Candidate] = Field(max_length=8)


def make_windows(duration: float, *, length: float = 540.0, overlap: float = 60.0) -> list[tuple[float, float]]:
    out, pos = [], 0.0
    while pos < duration:
        out.append((pos, min(pos + length, duration)))
        if pos + length >= duration:
            break
        pos += length - overlap
    return out


def _mmss(t: float) -> str:
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02}:{int(t % 60):02}"


def window_text(sentences: list[Sentence], start: float, end: float) -> str:
    return "\n".join(f"[{s.s:.1f}] {s.speaker + ': ' if s.speaker else ''}{s.text}"
                     for s in sentences if s.e > start and s.s < end)


def build_prompt(tr: Transcript, start: float, end: float, heat: str, cfg_clips, extra: str = "") -> str:
    return (
        f"Find the best short-form clip candidates in this {(end - start) / 60:.0f}-minute window "
        f"({_mmss(start)}-{_mmss(end)}) of a longer video. Language: {tr.language}.\n"
        f"Lines are `[seconds-from-video-start] speaker: text`. Use those exact second values for start/end.\n"
        f"Clip length {cfg_clips.min_seconds:.0f}-{cfg_clips.max_seconds:.0f}s (up to {cfg_clips.story_max_seconds:.0f}s "
        f"only for story clips). Start on a sentence start, end on the payoff (R4.2, R4.3). "
        f"Return 0-8 candidates; return none rather than filler. Candidates must lie inside the window. "
        f"Score honestly per RULES_PLAYBOOK §3 (0-10); most moments are 4-6.\n"
        f"Measured audience signals in this window: {heat}\n"
        f"{extra}\n"
        f"TRANSCRIPT\n{window_text(tr.sentences, start, end)}")


def window_request(key: str, model: str, system: str, tr: Transcript, start: float, end: float,
                   heat: str, cfg_clips, extra: str = "") -> LlmRequest:
    return LlmRequest(key=key, model=model, system=system, schema=WindowResult,
                      user=build_prompt(tr, start, end, heat, cfg_clips, extra),
                      check=lambda res: check_in_window(res, start, end))


def check_in_window(res: WindowResult, start: float, end: float) -> None:
    """Reject answers whose candidates lie entirely outside the window: the usual cause is
    window-relative seconds instead of the absolute ones printed in the transcript lines."""
    bad = [(c.start, c.end) for c in res.candidates if c.end <= start - 1 or c.start >= end + 1]
    if bad:
        raise ValueError(f"candidate(s) {bad} lie outside this window ({start:.0f}-{end:.0f}s); "
                         f"use the absolute seconds shown in the transcript lines")


def keep_in_window(res: WindowResult, start: float, end: float) -> list[Candidate]:
    # Window edges only: a candidate straddling the edge will be (re)found by the next window.
    return [c for c in res.candidates if c.start >= start - 1 and c.end <= end + 1]
