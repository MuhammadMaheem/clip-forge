"""Thin wrappers around ffprobe / ffmpeg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise MediaError(f"{cmd[0]} failed (exit {proc.returncode}):\n{tail}")
    return proc


def probe(path: Path) -> dict:
    proc = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    return json.loads(proc.stdout)


def duration_seconds(info: dict) -> float:
    return float(info["format"]["duration"])


def video_stream(info: dict) -> dict | None:
    return next((s for s in info["streams"] if s.get("codec_type") == "video"), None)


def has_audio(info: dict) -> bool:
    return any(s.get("codec_type") == "audio" for s in info["streams"])


def extract_audio(
    src: Path,
    dst: Path,
    *,
    sample_rate: int = 16000,
    start: float | None = None,
    duration: float | None = None,
) -> Path:
    """Mono PCM WAV at `sample_rate` — the input format every ASR backend accepts."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst)]
    _run(cmd)
    return dst


def _rate(s: str | None) -> float:
    try:
        n, d = (s or "0/0").split("/") if "/" in (s or "") else (s, "1")
        return float(n) / float(d) if float(d) else 0.0
    except (TypeError, ValueError):
        return 0.0


def output_fps(stream: dict | None, cap: float = 60.0) -> str:
    """Render frame rate. VFR phone clips report the timebase (e.g. 90000/1) as r_frame_rate: when it
    disagrees with the average rate by > 5 %, the average is the real rate. Capped at 60 (platform max)."""
    stream = stream or {}
    r_s, avg_s = stream.get("r_frame_rate"), stream.get("avg_frame_rate")
    r, avg = _rate(r_s), _rate(avg_s)
    pick, val = (r_s, r) if r > 0 else (avg_s, avg)
    if r > 0 and avg > 0 and abs(r - avg) / avg > 0.05:
        pick, val = avg_s, avg
    if val <= 0:
        return "30/1"
    return f"{int(cap)}/1" if val > cap + 0.5 else pick


def color_matrix(stream: dict | None) -> str:
    """Input YUV matrix for scaling. Tagged streams keep their tag; untagged HD (>= 720 lines) is BT.709,
    since swscale would otherwise assume BT.601 and shift colours; untagged SD is BT.601."""
    stream = stream or {}
    cs = (stream.get("color_space") or "").lower()
    if cs in ("bt709",):
        return "bt709"
    if cs in ("smpte170m", "bt470bg", "bt601"):
        return "bt601"
    return "bt709" if (stream.get("height") or 0) >= 720 else "bt601"
