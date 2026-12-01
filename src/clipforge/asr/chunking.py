"""Split long audio into ASR work units, cutting inside silences (never mid-word)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_SIL_START = re.compile(r"silence_start: (-?[\d.]+)")
_SIL_END = re.compile(r"silence_end: ([\d.]+)")


def detect_silences(wav: Path, *, noise_db: int = -35, min_s: float = 0.3) -> list[tuple[float, float]]:
    """(start, end) of every silence, via ffmpeg silencedetect (fast, no numpy)."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(wav),
         "-af", f"silencedetect=noise={noise_db}dB:d={min_s}", "-f", "null", "-"],
        capture_output=True, text=True, check=True)
    starts = [float(m) for m in _SIL_START.findall(proc.stderr)]
    ends = [float(m) for m in _SIL_END.findall(proc.stderr)]
    return list(zip(starts, ends, strict=False))  # a trailing open silence has no end: dropped


def plan_chunks(
    duration: float,
    silences: list[tuple[float, float]],
    *,
    target: float,
    slack: float = 45.0,
) -> list[tuple[float, float]]:
    """Chunk boundaries near multiples of `target`, snapped to the middle of the nearest silence
    within +-`slack`. Falls back to a hard cut only when no silence is available."""
    if duration <= target * 1.25:
        return [(0.0, duration)]
    mids = [(a + b) / 2 for a, b in silences]
    cuts: list[float] = []
    pos = 0.0
    while duration - pos > target * 1.25:
        want = pos + target
        near = [m for m in mids if abs(m - want) <= slack and m > pos + target / 2]
        cut = min(near, key=lambda m: abs(m - want)) if near else want
        cuts.append(cut)
        pos = cut
    edges = [0.0, *cuts, duration]
    return list(zip(edges[:-1], edges[1:], strict=True))
