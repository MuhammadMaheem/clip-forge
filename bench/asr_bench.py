"""Phase 0 ASR benchmark (DECISIONS D-02): local faster-whisper vs Groq on the same window.

    uv run --extra asr-local python bench/asr_bench.py fixtures/podcast_2p.mp4 --start 600 --minutes 20
    uv run python bench/asr_bench.py fixtures/podcast_2p.mp4 --backend groq   # needs GROQ_API_KEY

Writes bench/results/<backend>-<model>.json with timing, real-time factor and a
6-hour extrapolation, plus the first words with timestamps for a sanity check.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def cut_audio(src: Path, start: float, minutes: float, dst: Path, codec: str) -> Path:
    args = ["-c:a", "pcm_s16le"] if codec == "wav" else ["-c:a", "libmp3lame", "-b:a", "48k"]
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", str(start), "-i", str(src),
        "-t", str(minutes * 60), "-vn", "-ac", "1", "-ar", "16000", *args, str(dst),
    ], check=True)
    return dst


def bench_local(audio: Path, model: str, compute_type: str, threads: int) -> dict:
    from faster_whisper import WhisperModel

    t0 = time.monotonic()
    wm = WhisperModel(model, device="cpu", compute_type=compute_type, cpu_threads=threads)
    load_s = time.monotonic() - t0

    t0 = time.monotonic()
    segments, info = wm.transcribe(str(audio), word_timestamps=True, vad_filter=True, beam_size=5)
    words = [{"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2), "p": round(w.probability, 3)}
             for seg in segments for w in (seg.words or [])]  # generator: work happens here
    asr_s = time.monotonic() - t0
    return {"load_s": load_s, "asr_s": asr_s, "language": info.language, "words": words}


def bench_groq(audio: Path, model: str) -> dict:
    import httpx

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not set (add it to .env and `set -a; . ./.env`)")
    t0 = time.monotonic()
    with audio.open("rb") as fh:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {key}"},
            data={"model": model, "response_format": "verbose_json",
                  "timestamp_granularities[]": "word"},
            files={"file": (audio.name, fh, "audio/mpeg")},
            timeout=600,
        )
    resp.raise_for_status()
    asr_s = time.monotonic() - t0
    body = resp.json()
    words = [{"w": w["word"], "s": w["start"], "e": w["end"]} for w in body.get("words", [])]
    return {"load_s": 0.0, "asr_s": asr_s, "language": body.get("language"), "words": words}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--start", type=float, default=600, help="window start (s); skips intros")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--backend", choices=["local", "groq"], default="local")
    ap.add_argument("--model", default=None)
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    model = a.model or ("large-v3-turbo" if a.backend == "local" else "whisper-large-v3-turbo")
    ext = "wav" if a.backend == "local" else "mp3"  # Groq caps uploads at 25 MB
    audio = cut_audio(a.source, a.start, a.minutes, RESULTS / f"window.{ext}", ext)

    r = bench_local(audio, model, a.compute_type, a.threads) if a.backend == "local" else bench_groq(audio, model)

    audio_s = a.minutes * 60
    rtf = r["asr_s"] / audio_s
    out = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "backend": a.backend, "model": model,
        "compute_type": a.compute_type if a.backend == "local" else None,
        "threads": a.threads if a.backend == "local" else None,
        "source": str(a.source), "window": [a.start, a.start + audio_s],
        "audio_minutes": a.minutes,
        "model_load_s": round(r["load_s"], 1),
        "transcribe_s": round(r["asr_s"], 1),
        "rtf": round(rtf, 3),  # <1 = faster than real time
        "est_6h_hours": round(rtf * 6, 2),
        "language": r["language"],
        "word_count": len(r["words"]),
    }
    dst = RESULTS / f"{a.backend}-{model.replace('/', '_')}.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (RESULTS / f"{a.backend}-{model.replace('/', '_')}.words.json").write_text(json.dumps(r["words"]))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
