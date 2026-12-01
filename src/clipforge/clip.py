"""Shared clip models passed between the context, hook, reframe, render, QA and package stages.

Times: `Segment` and `ClipPlan.start/end` are SOURCE seconds; `Shot.t0/t1` are OUTPUT seconds
(seconds from the first frame of the rendered clip, after cold open + jump cuts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

Layout = Literal["single_track", "active_speaker", "split_stack", "gameplay_facecam", "screen_focus"]


class Segment(BaseModel):
    s: float  # source start
    e: float  # source end
    kind: Literal["cold_open", "body"] = "body"


class ClipPlan(BaseModel):
    n: int
    title: str
    score: float
    category: str
    start: float  # source span of the whole moment (before cuts)
    end: float
    segments: list[Segment]  # edit decision list, in OUTPUT order
    hook_text: str = ""
    hook_type: Literal["cold_open", "natural", "text_led"] = "natural"
    hook_variants: list[dict] = Field(default_factory=list)
    context_overlay: str = ""
    comedic_pauses: list[float] = Field(default_factory=list)  # R4.5, source seconds
    flags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return round(sum(g.e - g.s for g in self.segments), 6)


class Panel(BaseModel):
    """A crop of the source frame (x, y, w, h in source pixels) placed on the 1080x1920 canvas."""

    x: int
    y: int
    w: int
    h: int
    out_y: int = 0
    out_h: int = 1920
    enhance: bool = False  # low-res source region (streamer facecam): denoise + stronger sharpening


class Shot(BaseModel):
    t0: float  # output seconds
    t1: float
    layout: Layout
    panels: list[Panel]


class ClipFraming(BaseModel):
    n: int
    src_w: int
    src_h: int
    shots: list[Shot]
    notes: list[str] = Field(default_factory=list)
    # followed streamer (IRL crowds, D-26): [t_out, x, y, w, h] body boxes in source px; None = not followed
    subject: list[list[float]] | None = None


def out_to_src(clip: ClipPlan, t_out: float) -> float:
    pos = 0.0
    for g in clip.segments:
        length = g.e - g.s
        if t_out < pos + length or g is clip.segments[-1]:
            return g.s + min(max(t_out - pos, 0.0), length)
        pos += length
    raise ValueError("clip has no segments")


def src_to_out(clip: ClipPlan, t_src: float, prefer: Literal["any", "body"] = "any") -> float | None:
    """Output time of a source instant, or None when it was cut out (or only in the cold open with prefer=body)."""
    pos = 0.0
    for g in clip.segments:
        if g.s <= t_src < g.e and (prefer == "any" or g.kind == "body"):
            return pos + (t_src - g.s)
        pos += g.e - g.s
    return None


_clips = TypeAdapter(list[ClipPlan])
_framings = TypeAdapter(list[ClipFraming])


def save_clips(path: Path, clips: list[ClipPlan]) -> None:
    path.write_text(json.dumps([c.model_dump() for c in clips], indent=1, ensure_ascii=False))


def load_clips(path: Path) -> list[ClipPlan]:
    return _clips.validate_json(path.read_text())


def save_framings(path: Path, framings: list[ClipFraming]) -> None:
    path.write_text(json.dumps([f.model_dump() for f in framings], indent=1))


def load_framings(path: Path) -> list[ClipFraming]:
    return _framings.validate_json(path.read_text())


def _fps(fps: str) -> float:
    num, _, den = str(fps).partition("/")
    return float(num) / float(den or 1)


def snap_to_frames(clip: ClipPlan, fps: str) -> ClipPlan:
    """Move every EDL edge onto the source frame grid. Video can only be cut between frames while audio is
    cut to the sample; unsnapped edges add up to a frame of lip-sync drift at every jump cut."""
    fr = _fps(fps)
    segs = []
    for g in clip.segments:
        s, e = round(g.s * fr) / fr, round(g.e * fr) / fr
        if e - s >= 1 / fr:
            segs.append(g.model_copy(update={"s": round(s, 6), "e": round(e, 6)}))
    return clip.model_copy(update={"segments": segs or clip.segments})
