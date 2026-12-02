"""Stage 2 — Transcribe, align, diarize.

audio.wav (from ingest) -> transcript.json (words + speakers + sentences) and transcript.srt.

The audio is cut inside silences into ~asr.chunk_minutes pieces. Each finished chunk is cached
under work/<job>/_cache/asr/ (outside the stage dir, which the runner wipes on re-run), so a
crash or Ctrl+C in hour 4 of a long file resumes at the next chunk, not at zero.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from clipforge import media
from clipforge.asr import align, backends, chunking, diarize, glossary, sentences
from clipforge.asr.types import Transcript, Word
from clipforge.config import AsrBackend, Secrets
from clipforge.job import Job
from clipforge.log import get_logger
from clipforge.runner import REGISTRY


ASR_CACHE_VERSION = 2  # bump when backend prompts/params change so cached chunks are not reused


@REGISTRY.register("transcribe", config_sections=("asr", "diarize", "glossary", "gameplay", "hardware"), version=2)
def run(job: Job, out: Path) -> dict:
    cfg, log = job.config, get_logger(job)
    if cfg.gameplay.enabled and not cfg.gameplay.commentary:  # gameplay montage mode (--montage)
        from clipforge.stages import gameplay
        return gameplay.transcribe(job, out)
    ingest = job.stage_dir("ingest")
    wav = ingest / "audio.wav"
    duration = json.loads((ingest / "source.json").read_text())["duration_s"]
    secrets = Secrets()

    kind = backends.resolve_backend(cfg, duration, secrets)
    be = backends.make_backend(kind, cfg, secrets)
    if kind == AsrBackend.LOCAL and duration > cfg.asr.local_max_minutes * 60 and cfg.asr.backend == AsrBackend.AUTO:
        log.info("asr.slow_warning", hint="long file on local CPU (RTF ~0.9); set GROQ_API_KEY for the cloud path",
                 hours=round(duration / 3600, 1))
    log.info("asr.backend", backend=be.name, model=be.model, duration_s=round(duration))

    words, language = _transcribe_all(job, be, wav, duration, log)
    if not words:
        raise backends.AsrError("ASR returned no words (silent or non-speech audio?)")

    # Forced alignment (R6.3): only worth it for the local backend; cloud timings are already aligned.
    alignment = "native"
    if cfg.asr.align and be.name == "local" and language and align.whisperx_available():
        log.info("asr.align", language=language)
        words, alignment = align.align_words(wav, words, language), "whisperx"
    elif cfg.asr.align and be.name == "local":
        log.info("asr.align_skipped", reason="whisperx not installed; keeping native word timings")

    diar = _diarize(job, be, wav, words, secrets, log)

    terms = glossary.load_terms(cfg.glossary.terms, cfg.glossary.file)
    words, fixed = glossary.apply_glossary(words, terms, cutoff=cfg.glossary.cutoff)
    if terms:
        log.info("asr.glossary", terms=len(terms), words_changed=fixed)

    sents = sentences.build_sentences(words)
    tr = Transcript(language=language, duration_s=duration, backend=be.name, model=be.model,
                    alignment=alignment, diarization=diar, words=words, sentences=sents)
    (out / "transcript.json").write_text(tr.model_dump_json(indent=1))
    (out / "transcript.srt").write_text(sentences.to_srt(sents))

    speakers = sorted({w.speaker for w in words if w.speaker})
    return {"transcript": "transcript.json", "srt": "transcript.srt", "words": len(words),
            "sentences": len(sents), "language": language, "backend": be.name, "alignment": alignment,
            "diarization": diar, "speakers": speakers, "glossary_fixes": fixed}


def _transcribe_all(job: Job, be: backends.Backend, wav: Path, duration: float, log) -> tuple[list[Word], str | None]:
    cfg = job.config
    if be.chunked:
        silences = chunking.detect_silences(wav) if duration > cfg.asr.chunk_minutes * 60 * 1.25 else []
        spans = chunking.plan_chunks(duration, silences, target=cfg.asr.chunk_minutes * 60)
    else:
        spans = [(0.0, duration)]

    ident = f"{be.name}-{be.model}-{cfg.asr.language or 'auto'}-v{ASR_CACHE_VERSION}"
    cache = job.work_dir / "_cache" / "asr" / hashlib.sha1(
        f"{ident}|{json.dumps(spans)}".encode()).hexdigest()[:10]
    cache.mkdir(parents=True, exist_ok=True)

    words: list[Word] = []
    langs: Counter[str] = Counter()
    t_start = time.monotonic()
    for n, (a, b) in enumerate(spans):
        f = cache / f"chunk_{n:04d}.json"
        if f.exists():
            data = json.loads(f.read_text())
        else:
            if len(spans) == 1:
                chunk_wav = wav
            else:
                chunk_wav = media.extract_audio(wav, cache / f"chunk_{n:04d}.wav", start=a, duration=b - a)
            res = be.transcribe(chunk_wav, cfg.asr.language)
            if chunk_wav != wav:
                chunk_wav.unlink(missing_ok=True)
            data = {"language": res.language, "words": [w.model_dump() for w in res.words]}
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(f)
            log.info("asr.chunk", n=n + 1, of=len(spans), span=f"{a:.0f}-{b:.0f}s",
                     words=len(data["words"]), elapsed_s=round(time.monotonic() - t_start))
        for w in data["words"]:
            words.append(Word(**{**w, "s": round(w["s"] + a, 3), "e": round(w["e"] + a, 3)}))
        if data["language"]:
            langs[data["language"]] += len(data["words"])
    words.sort(key=lambda w: (w.s, w.e))
    return words, (langs.most_common(1)[0][0] if langs else cfg.asr.language)


def _diarize(job: Job, be: backends.Backend, wav: Path, words: list[Word], secrets: Secrets, log) -> str:
    cfg = job.config.diarize
    if not cfg.enabled:
        return "none: disabled"
    if be.diarizes and any(w.speaker for w in words):
        return be.name
    try:
        turns = diarize.run_pyannote(
            wav, secrets.hf_token.get_secret_value() if secrets.hf_token else None,
            min_speakers=cfg.min_speakers, max_speakers=cfg.max_speakers)
    except diarize.DiarizationUnavailable as exc:
        log.info("asr.diarize_skipped", reason=str(exc))
        return f"none: {exc}"
    diarize.assign_speakers(words, turns)
    return "pyannote"
