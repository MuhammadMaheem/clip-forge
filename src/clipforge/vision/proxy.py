"""Low-res proxy cuts of a source span for vision analysis (never the whole stream, PLAN §5).

Input seeking (`-ss` before `-i`) jumps straight to the span, so a moment 10 h into an AV1
stream costs the same as one at the start.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def make_proxy(src: Path, s: float, e: float, out: Path, width: int = 640, fps: float | None = 8) -> Path:
    """fps=None keeps the source frame rate (frame-accurate cut detection)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{max(0.0, s):.6f}", "-i", str(src),  # same seek as the render (6 dp)
           "-t", f"{max(0.05, e - s):.6f}", "-an", "-sn",
           "-vf", (f"fps={fps}," if fps else "") + f"scale={width}:-2:flags=area", "-c:v", "libx264", "-preset", "ultrafast",
           "-crf", "23", "-g", "1", str(out)]
    subprocess.run(cmd, check=True)
    return out


def frames(proxy: Path) -> Iterator[tuple[float, np.ndarray]]:
    """(seconds from proxy start, BGR frame); timestamps come from the frame index and the proxy fps."""
    cap = cv2.VideoCapture(str(proxy))
    fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield round(i / fps, 4), frame
            i += 1
    finally:
        cap.release()


def proxy_fps(proxy: Path) -> float:
    cap = cv2.VideoCapture(str(proxy))
    try:
        return cap.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        cap.release()
