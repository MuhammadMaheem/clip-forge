"""AI upscale of a low-res facecam panel with Real-ESRGAN ncnn-vulkan (D-25).

A streamer's webcam overlay is often ~390x220 px in a 1080p stream; filling a 1080 px wide panel
is a ~2.8x upscale. This renders the panel's crop for one EDL segment at 30 fps, upscales it 3x on
the Vulkan GPUs (Intel UHD 620 + Radeon here, ~0.64 s/frame together), and returns a cached clip that
the render graph blends with its lanczos version. Anything wrong (tool missing, crash, black frames
from a GPU that silently fails) returns None and the render falls back to lanczos + sharpening.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np

from clipforge.clip import Panel, Segment


# One GPU upscale at a time: two concurrent multi-minute jobs on these old GPUs (Intel UHD 620 + Radeon
# R5 M465) failed in the parallel render, and sharing the GPUs gives no speed-up anyway.
_GPU = threading.Lock()


def needs_ai(panel: Panel, cfg, out_w: int = 1080) -> bool:
    """D-25 cap: AI only when the panel is a big upscale (>= facecam_ai_min_scale) of its source crop."""
    return out_w / max(panel.w, 1) >= getattr(cfg, "facecam_ai_min_scale", 2.0)


def tool_path(cfg) -> Path:
    return Path(cfg.facecam_ai_tool).expanduser()


def _key(src: Path, seg: Segment, p: Panel, cfg) -> str:
    st = src.stat()
    blob = json.dumps([str(src), st.st_size, int(st.st_mtime), seg.s, seg.e, p.x, p.y, p.w, p.h,
                       cfg.facecam_ai_model, cfg.facecam_ai_fps], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _scale(model: str) -> int:
    for s in (4, 3, 2):
        if model.endswith(f"x{s}") or f"x{s}" in model:
            return s
    return 4


def _looks_valid(frames_dir: Path) -> bool:
    files = sorted(frames_dir.glob("*.png"))
    if not files:
        return False
    for f in files[:: max(1, len(files) // 5)]:
        img = cv2.imread(str(f))
        if img is None or float(img.mean()) < 2.0:  # all-black output: a GPU that silently failed
            return False
    return True


BAD_FRAME = 10.0  # mean |diff| of 64x36 colour thumbnails, upscaled vs its input: good frames 1.7-2.0, corrupt 20-50 (2026-11-24)
MAX_BAD = 0.2  # more than this share of corrupt frames: drop AI for the segment


def _thumb(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path))
    return None if img is None else cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def repair_frames(raw: Path, up: Path, scale: int) -> tuple[int, int]:
    """Check every upscaled frame against its own input; a corrupt one (an old GPU's green tint, shift or
    black frame) is replaced by a lanczos upscale of the input. Returns (bad, total)."""
    files = sorted(raw.glob("*.png"))
    bad = 0
    for f in files:
        a, b = _thumb(f), _thumb(up / f.name)
        if a is not None and b is not None and float(np.abs(a - b).mean()) <= BAD_FRAME:
            continue
        bad += 1
        img = cv2.imread(str(f))
        cv2.imwrite(str(up / f.name), cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale),
                                                 interpolation=cv2.INTER_LANCZOS4))
    return bad, len(files)


def ai_panel_video(src: Path, seg: Segment, panel: Panel, cache: Path, cfg, errors: list[str] | None = None
                   ) -> Path | None:
    """The AI clip, or None with the reason appended to `errors` (never a silent fallback)."""
    errors = errors if errors is not None else []
    tool = tool_path(cfg)
    if not cfg.facecam_ai:
        return None
    if not tool.exists():
        errors.append(f"tool not found: {tool}")
        return None
    src, cache = Path(src).resolve(), Path(cache).resolve()  # the upscaler runs from its own folder
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{_key(src, seg, panel, cfg)}.mp4"
    if out.exists():
        return out
    work = cache / f"_{out.stem}"
    shutil.rmtree(work, ignore_errors=True)
    raw, up = work / "raw", work / "up"
    raw.mkdir(parents=True)
    up.mkdir()
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{seg.s:.6f}", "-i", str(src),
                        "-t", f"{seg.e - seg.s:.6f}", "-an",
                        "-vf", f"fps={cfg.facecam_ai_fps:g},crop={panel.w}:{panel.h}:{panel.x}:{panel.y}",
                        str(raw / "%06d.png")], check=True)
        with _GPU:
            res = subprocess.run([str(tool), "-i", str(raw), "-o", str(up), "-n", cfg.facecam_ai_model,
                                  "-s", str(_scale(cfg.facecam_ai_model)), "-g", cfg.facecam_ai_gpus, "-f", "png"],
                                 cwd=tool.parent, capture_output=True, text=True)
        n_raw, n_up = len(list(raw.glob("*.png"))), len(list(up.glob("*.png")))
        if res.returncode != 0:
            errors.append(f"upscaler exit {res.returncode}: {(res.stderr or '')[-300:]}")
            return None
        if n_up < n_raw:
            errors.append(f"upscaler wrote {n_up} of {n_raw} frames: {(res.stderr or '')[-300:]}")
            return None
        if not _looks_valid(up):
            errors.append("upscaler output is black (GPU failed silently)")
            return None
        bad, total = repair_frames(raw, up, _scale(cfg.facecam_ai_model))
        if bad > MAX_BAD * total:
            errors.append(f"{bad} of {total} upscaled frames corrupt: AI dropped for this segment")
            return None
        if bad:
            errors.append(f"{bad} of {total} corrupt upscaled frames replaced with lanczos")
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", f"{cfg.facecam_ai_fps:g}",
                        "-i", str(up / "%06d.png"), "-c:v", "libx264", "-preset", "fast", "-crf", "12",
                        "-pix_fmt", "yuv420p", str(tmp)], check=True)
        tmp.replace(out)
        return out
    except (subprocess.CalledProcessError, OSError) as exc:
        errors.append(f"{type(exc).__name__}: {exc}"[:300])
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)
