"""Speaker labels. pyannote (local, needs HF_TOKEN + the `diarize` extra) or provider-supplied."""

from __future__ import annotations

import contextlib
import inspect
from pathlib import Path

from clipforge.asr.types import Word


class DiarizationUnavailable(RuntimeError):
    pass


def _safe_types():
    """torch >= 2.6 loads weights only. pyannote's official checkpoints also store these plain data types;
    allow exactly them while loading (never turn the weights-only check off)."""
    try:
        import torch
        from pyannote.audio.core.task import Problem, Resolution, Specifications
    except ImportError:
        return contextlib.nullcontext()
    return torch.serialization.safe_globals([torch.torch_version.TorchVersion, Problem, Resolution, Specifications])


def load_pipeline(pipeline_cls, hf_token: str):
    """pyannote 4 takes `token=`, 3.x takes `use_auth_token=`."""
    key = "token" if "token" in inspect.signature(pipeline_cls.from_pretrained).parameters else "use_auth_token"
    with _safe_types():
        return pipeline_cls.from_pretrained("pyannote/speaker-diarization-3.1", **{key: hf_token})


def run_pyannote(wav: Path, hf_token: str | None, *, min_speakers: int | None = None,
                 max_speakers: int | None = None) -> list[tuple[float, float, str]]:
    """(start, end, speaker) turns for the whole file."""
    if not hf_token:
        raise DiarizationUnavailable("HF_TOKEN not set (pyannote models are gated on Hugging Face)")
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise DiarizationUnavailable("pyannote not installed: uv sync --extra diarize") from exc
    pipe = load_pipeline(Pipeline, hf_token)
    ann = pipe(str(wav), min_speakers=min_speakers, max_speakers=max_speakers)
    return [(t.start, t.end, spk) for t, _, spk in ann.itertracks(yield_label=True)]


def assign_speakers(words: list[Word], turns: list[tuple[float, float, str]]) -> None:
    """Label each word with the turn it overlaps most (nearest turn if it falls in a gap)."""
    if not turns:
        return
    turns = sorted(turns)
    j = 0
    for w in words:
        while j < len(turns) - 1 and turns[j][1] < w.s - 30:
            j += 1  # turns are sorted; skip ones far behind (words are sorted too)
        best, best_ov = None, 0.0
        for a, b, spk in turns[j:]:
            if a > w.e:
                break
            ov = min(b, w.e) - max(a, w.s)
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None:
            mid = (w.s + w.e) / 2
            best = min(turns, key=lambda t: 0 if t[0] <= mid <= t[1] else min(abs(t[0] - mid), abs(t[1] - mid)))[2]
        w.speaker = best
