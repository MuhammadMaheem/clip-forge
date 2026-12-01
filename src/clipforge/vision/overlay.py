"""Find a streamer's facecam overlay box from edges averaged over many frames.

The overlay border stays put while the gameplay underneath moves, so after averaging Sobel edges
over a clip the border lines stand out against a flat, weak background. Cropping the whole overlay
(instead of a tight box around the face) shows the full webcam image with the least upscaling:
on the 2026-11-23 StreamerY stream the overlay is ~390x220 px, 2.7x to fill 1080 px wide.
"""

from __future__ import annotations

import numpy as np

from clipforge.vision.faces import Face

INSET = 3  # px pulled in from the border line so the frame itself is not in the crop


def _strongest(profile: np.ndarray, lo: int, hi: int) -> int | None:
    lo, hi = max(0, lo), min(len(profile), hi)
    if hi - lo < 3:
        return None
    seg = profile[lo:hi]
    base = float(np.median(seg))
    i = int(np.argmax(seg))
    return lo + i if seg[i] > max(4 * base, base + 20) else None


def find_overlay_box(edges: np.ndarray, face: Face, reach: float = 15.0) -> tuple[int, int, int, int] | None:
    """edges: (2, H, W) mean |d/dx| and |d/dy| over the clip. Returns (x0, y0, x1, y1) or None."""
    _, h, w = edges.shape
    r0, r1 = int(max(0, face.y - 1.5 * face.h)), int(min(h, face.y + 2.5 * face.h))
    cols = edges[0, r0:r1].mean(axis=0)
    right = _strongest(cols, int(face.x + face.w + 5), int(face.x + reach * face.w))
    left = _strongest(cols, int(face.x - reach * face.w), int(face.x - 5))
    if right is None and face.cx > 0.75 * w:
        right = w
    if left is None and face.cx < 0.25 * w:
        left = 0
    if left is None or right is None:
        return None
    rows = edges[1, :, max(0, left):min(w, right)].mean(axis=1)
    top = _strongest(rows, int(face.y - 8 * face.h), int(face.y - 5))
    bottom = _strongest(rows, int(face.y + face.h + 5), int(face.y + face.h + 8 * face.h))
    if top is None and face.cy < 0.25 * h:
        top = 0
    if bottom is None and face.cy > 0.75 * h:
        bottom = h
    if top is None or bottom is None:
        return None
    x0 = left + INSET if left > 0 else 0
    x1 = right - INSET if right < w else w
    y0 = top + INSET if top > 0 else 0
    y1 = bottom - INSET if bottom < h else h
    bw, bh = x1 - x0, y1 - y0
    if not (x0 <= face.x and face.x + face.w <= x1 and y0 <= face.y and face.y + face.h <= y1):
        return None
    if bw < 2.5 * face.w or not 0.8 <= bw / max(bh, 1) <= 3.0:
        return None
    return int(x0), int(y0), int(x1), int(y1)
