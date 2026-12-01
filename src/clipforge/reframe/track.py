"""Face tracks across proxy frames + per-track mouth-motion energy (active-speaker signal).

No diarization is available without HF_TOKEN, so who is talking comes from pixel motion in the
lower face (mouth/jaw), minus whole-frame motion so camera shake does not count as talking.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clipforge.vision.faces import Face


@dataclass
class Track:
    id: int
    boxes: dict[float, Face] = field(default_factory=dict)  # output time -> face (source pixels)
    mouth: dict[float, float] = field(default_factory=dict)  # output time -> mouth energy
    bodies: dict[float, tuple[float, float, float, float]] = field(default_factory=dict)  # followed streamer's body box

    def last(self) -> tuple[float, Face]:
        t = max(self.boxes)
        return t, self.boxes[t]


def iou(a: Face, b: Face) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def build_tracks(dets: list[tuple[float, list[Face]]], min_iou: float = 0.3, max_gap: float = 1.0,
                 min_frames: int = 3) -> list[Track]:
    """Greedy IoU linking frame to frame; a track survives a detection gap of up to `max_gap` s."""
    tracks: list[Track] = []
    for t, faces in sorted(dets, key=lambda d: d[0]):
        free = [tr for tr in tracks if t - tr.last()[0] <= max_gap]
        for f in sorted(faces, key=lambda f: -f.w * f.h):
            best = max(free, key=lambda tr: iou(tr.last()[1], f), default=None)
            if best is not None and iou(best.last()[1], f) >= min_iou:
                best.boxes[t] = f
                free.remove(best)
            else:
                tracks.append(Track(id=len(tracks) + 1, boxes={t: f}))
    return [tr for tr in tracks if len(tr.boxes) >= min_frames]


def _median_box(tr: Track) -> Face:
    fs = list(tr.boxes.values())
    mid = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    return Face(mid([f.x for f in fs]), mid([f.y for f in fs]), mid([f.w for f in fs]), mid([f.h for f in fs]))


def merge_tracks(tracks: list[Track], min_iou: float = 0.3) -> list[Track]:
    """Re-join one person's track fragments: a multi-camera podcast cuts away and back, which splits
    the same face into tracks that never overlap in time but sit in the same place."""
    out: list[Track] = []
    for tr in sorted(tracks, key=lambda t: min(t.boxes)):
        for m in out:
            if not set(m.boxes) & set(tr.boxes) and iou(_median_box(m), _median_box(tr)) >= min_iou:
                m.boxes.update(tr.boxes)
                m.mouth.update(tr.mouth)
                break
        else:
            out.append(tr)
    return out


def mouth_energy(prev_gray: np.ndarray, gray: np.ndarray, f: Face) -> float:
    """Mean absolute change in the lower face between two frames, minus the frame-wide median change."""
    h, w = gray.shape[:2]
    x0, x1 = int(max(0, f.x + 0.2 * f.w)), int(min(w, f.x + 0.8 * f.w))
    y0, y1 = int(max(0, f.y + 0.6 * f.h)), int(min(h, f.y + 1.05 * f.h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0
    diff = np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16))
    region = float(diff[y0:y1, x0:x1].mean())
    base = float(np.median(diff))
    return max(0.0, region - base) / 255.0
