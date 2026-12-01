"""Stage 8 — Covers (RULES_PLAYBOOK §8): best expressive, sharp face frame of each rendered clip.

Frames are sampled from the RENDERED clip (already 1080x1920, framed), skipping the hook-text
seconds. Score = sharpness (Laplacian variance) boosted by the largest face's size x confidence.
The title overlay is added by the captions stage, which knows the agent's cover title (R8.3).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from clipforge.clip import ClipFraming, ClipPlan, load_clips, load_framings, out_to_src
from clipforge.render.graph import _panel_chain
from clipforge.job import Job
from clipforge.log import get_logger
from clipforge.runner import REGISTRY
from clipforge.vision.faces import FaceDetector

SAMPLES = 24


def frame_score(gray: np.ndarray, faces: list[tuple[float, float, float, float, float]]) -> float:
    sharp = math.log1p(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    h, w = gray.shape[:2]
    face = max((fw * fh / (w * h) * conf for _, _, fw, fh, conf in faces), default=0.0)
    return sharp * (1.0 + 25.0 * face) + (0.5 if faces else 0.0)


def best_frame(video: Path, skip_s: float, detector) -> tuple[float, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    try:
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        lo, hi = min(skip_s + 0.3, dur * 0.5), max(dur - 0.5, 0.1)
        best: tuple[float, float, np.ndarray | None] = (-1.0, 0.0, None)
        for i in range(SAMPLES):
            t = lo + (hi - lo) * (i + 0.5) / SAMPLES
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            small = cv2.resize(frame, (540, 960), interpolation=cv2.INTER_AREA)
            faces = [(f.x, f.y, f.w, f.h, f.conf) for f in detector.detect(small)]
            sc = frame_score(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), faces)
            if sc > best[0]:
                best = (sc, t, frame)
        if best[2] is None:
            raise RuntimeError(f"no readable frames in {video}")
        return best[1], best[2]
    finally:
        cap.release()


def clean_frame_cmd(src: Path, clip: ClipPlan, framing: ClipFraming, t_out: float, out: Path) -> list[str]:
    """One frame at output time t_out, cut from the SOURCE with the clip's framing but without the burned
    subtitles or hook text (R8.1: a clean, sharp cover)."""
    shot = next((s for s in framing.shots if s.t0 <= t_out < s.t1), framing.shots[-1])
    parts = ["[0:v]split=%d%s" % (len(shot.panels), "".join(f"[i{k}]" for k in range(len(shot.panels))))]
    for k, p in enumerate(shot.panels):
        parts.append(_panel_chain(f"i{k}", p, 0.35, f"o{k}"))
    parts.append("".join(f"[o{k}]" for k in range(len(shot.panels)))
                 + (f"vstack=inputs={len(shot.panels)}[v]" if len(shot.panels) > 1 else "null[v]"))
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{out_to_src(clip, t_out):.4f}", "-i",
            str(src), "-filter_complex", ";".join(parts), "-map", "[v]", "-frames:v", "1", "-q:v", "2", str(out)]


def clean_frame(src: Path, clip: ClipPlan, framing: ClipFraming, t_out: float, out: Path) -> Path:
    subprocess.run(clean_frame_cmd(src, clip, framing, t_out, out), check=True)
    return out


@REGISTRY.register("covers", config_sections=("hook",), version=2)
def run(job: Job, out: Path, *, detector=None) -> dict:
    cfg, log = job.config, get_logger(job)
    detector = detector or FaceDetector(cfg.reframe.face_conf)
    picks = {}
    src = Path(json.loads((job.stage_dir("ingest") / "source.json").read_text())["path"])
    framings = {f.n: f for f in load_framings(job.stage_dir("reframe") / "framing.json")}
    for clip in load_clips(job.stage_dir("hook") / "clips.json"):
        video = job.stage_dir("render") / f"clip_{clip.n:02d}.mp4"
        skip = cfg.hook.hook_text_seconds if clip.hook_text else 0.0
        t, frame = best_frame(video, skip, detector)
        raw = out / f"cover_{clip.n:02d}_raw.jpg"
        try:
            clean_frame(src, clip, framings[clip.n], t, raw)  # no burned subtitles on the cover
        except (subprocess.CalledProcessError, KeyError):
            cv2.imwrite(str(raw), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        picks[clip.n] = round(t, 2)
        log.info("covers.clip", clip=clip.n, t=round(t, 2))
    (out / "covers.json").write_text(json.dumps(picks))
    return {"covers": len(picks)}
