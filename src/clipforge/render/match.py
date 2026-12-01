"""Look matching for montages: even out brightness, saturation and loudness between moments, so clips from
different players, maps and capture settings read as one video.

Per EDL segment: mean luma + saturation (ffmpeg signalstats on a 4 fps low-res decode) and integrated
loudness (ebur128). Each segment is nudged toward the montage median, within limits small enough that a
real difference (a night map vs a day map) stays visible. Measurements are cached per source/segment.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

from clipforge.clip import ClipPlan

MAX_BRIGHTNESS = 0.10  # ffmpeg eq brightness units (+-0.10 = +-25 luma levels)
SAT_RANGE = (0.80, 1.25)
MAX_GAIN_DB = 9.0
MIN_GAIN_DB = 0.5


def measure_segment(src: Path, start: float, end: float, cache: Path | None = None) -> dict:
    """{"y": mean luma 0-255, "sat": mean saturation, "lufs": integrated loudness or None}."""
    st = src.stat()
    key = hashlib.sha1(f"{src}|{st.st_size}|{int(st.st_mtime)}|{start:.3f}|{end:.3f}".encode()).hexdigest()[:14]
    f = cache / f"match_{key}.json" if cache else None
    if f is not None and f.exists():
        return json.loads(f.read_text())
    d = max(end - start, 0.1)
    v = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{d:.3f}", "-i", str(src), "-an",
         "-vf", "fps=4,scale=320:-2,signalstats,metadata=mode=print:file=-", "-f", "null", "-"],
        capture_output=True, text=True)
    ys = [float(x) for x in re.findall(r"lavfi\.signalstats\.YAVG=([\d.]+)", v.stdout)]
    ss = [float(x) for x in re.findall(r"lavfi\.signalstats\.SATAVG=([\d.]+)", v.stdout)]
    a = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{d:.3f}", "-i", str(src), "-vn",
         "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    li = re.findall(r"I:\s+(-?[\d.]+) LUFS", a.stderr)
    out = {"y": statistics.fmean(ys) if ys else None, "sat": statistics.fmean(ss) if ss else None,
           "lufs": float(li[-1]) if li else None}
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out))
    return out


def plan_match(stats: list[dict]) -> dict[int, dict]:
    """Per segment index: {"grade": ffmpeg eq arguments or "", "gain_db": float}. Target = the median."""
    def med(key: str) -> float | None:
        vals = [s[key] for s in stats if s.get(key) is not None]
        return statistics.median(vals) if vals else None

    ty, ts, tl = med("y"), med("sat"), med("lufs")
    plan: dict[int, dict] = {}
    for i, s in enumerate(stats):
        parts = []
        if ty is not None and s.get("y") is not None:
            b = max(-MAX_BRIGHTNESS, min(MAX_BRIGHTNESS, (ty - s["y"]) / 255.0))
            if abs(b) >= 0.004:
                parts.append(f"brightness={b:.4f}")
        if ts and s.get("sat"):
            k = max(SAT_RANGE[0], min(SAT_RANGE[1], ts / s["sat"]))
            if abs(k - 1) >= 0.03:
                parts.append(f"saturation={k:.3f}")
        gain = 0.0
        if tl is not None and s.get("lufs") is not None and s["lufs"] > -70:
            gain = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, tl - s["lufs"]))
            gain = 0.0 if abs(gain) < MIN_GAIN_DB else round(gain, 2)
        plan[i] = {"grade": ("eq=" + ":".join(parts)) if parts else "", "gain_db": gain}
    return plan


def plan_for_clip(src: Path, clip: ClipPlan, cache: Path | None = None) -> dict[int, dict]:
    stats = [measure_segment(src, g.s, g.e, cache) for g in clip.segments]
    return plan_match(stats)
