"""Forced alignment (R6.3). WhisperX wav2vec2 alignment when installed; otherwise the
cross-attention word timings faster-whisper already produced are kept."""

from __future__ import annotations

from pathlib import Path

from clipforge.asr.types import Word


def whisperx_available() -> bool:
    try:
        import whisperx  # noqa: F401
    except ImportError:
        return False
    return True


def align_words(wav: Path, words: list[Word], language: str, *, window_s: float = 600.0) -> list[Word]:
    """Re-time `words` against the audio. Works in windows of ~window_s so memory stays flat.
    Words WhisperX cannot place (digits, symbols) keep their original timing."""
    import whisperx

    audio = whisperx.load_audio(str(wav))
    model, meta = whisperx.load_align_model(language_code=language, device="cpu")
    out = [w.model_copy() for w in words]
    i = 0
    while i < len(out):
        t0 = out[i].s
        j = i
        while j < len(out) and out[j].e - t0 < window_s:
            j += 1
        group = out[i:j]
        # Sentence-sized segments keep the aligner's DP small.
        segs = [{"text": " ".join(w.w for w in group), "start": group[0].s, "end": group[-1].e}]
        res = whisperx.align(segs, model, meta, audio, "cpu", return_char_alignments=False)
        placed = [x for x in res["word_segments"] if "start" in x]
        if len(placed) == len(group):  # only trust a full 1:1 mapping
            for w, p in zip(group, placed, strict=True):
                w.s, w.e = round(p["start"], 3), round(p["end"], 3)
        i = j
    return out
