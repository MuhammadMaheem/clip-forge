"""Synthetic transcripts and stage fixtures shared by the phase 4-10 tests."""

from __future__ import annotations

import json
from pathlib import Path

from clipforge.asr.types import Sentence, Transcript, Word
from clipforge.job import Job


def make_transcript(sentences: list[tuple[float, list[str]]], word_len: float = 0.3, gap: float = 0.05,
                    duration: float = 600.0) -> Transcript:
    """Each sentence starts at the given time; words are word_len long with `gap` between them."""
    words: list[Word] = []
    sents: list[Sentence] = []
    for start, toks in sentences:
        first = len(words)
        t = start
        for tok in toks:
            words.append(Word(w=tok, s=round(t, 3), e=round(t + word_len, 3)))
            t += word_len + gap
        sents.append(Sentence(text=" ".join(toks), s=words[first].s, e=words[-1].e,
                              first_word=first, last_word=len(words) - 1))
    return Transcript(language="en", duration_s=duration, backend="fake", model="fake", alignment="native",
                      diarization="none: test", words=words, sentences=sents)


def talky_transcript(duration: float = 600.0) -> Transcript:
    """A sentence of 8 words every 4 s for the whole duration."""
    return make_transcript([(float(t), [f"w{t}_{i}" for i in range(8)]) for t in range(0, int(duration) - 4, 4)],
                           duration=duration)


def write_job_inputs(job: Job, tr: Transcript, candidates: list[dict], duration: float = 600.0,
                     source_path: str = "/nonexistent.mp4") -> None:
    for stage in ("ingest", "transcribe", "mine"):
        job.stage_dir(stage).mkdir(parents=True, exist_ok=True)
    (job.stage_dir("ingest") / "source.json").write_text(json.dumps({
        "path": source_path, "duration_s": duration, "stream_name": "Test Stream", "width": 1920,
        "height": 1080, "fps": "30/1", "origin": None}))
    (job.stage_dir("transcribe") / "transcript.json").write_text(tr.model_dump_json())
    (job.stage_dir("mine") / "candidates.json").write_text(json.dumps({"candidates": candidates, "rejected": []}))


def candidate(start: float, end: float, score: float = 80, **kw) -> dict:
    base = {"rank": 1, "score": score, "start": start, "end": end, "title": "A moment", "hook_line": "hi",
            "payoff": "bye", "category": "funny", "hook": 7, "standalone": 7, "emotion": 7, "payoff_score": 7,
            "novelty": 7, "trend": 3, "story_clip": False, "reasons": []}
    return base | kw


def make_job(cfg, tmp_path: Path) -> Job:
    src = tmp_path / "src.mp4"
    src.write_bytes(b"x")
    return Job.from_source(str(src), cfg)
