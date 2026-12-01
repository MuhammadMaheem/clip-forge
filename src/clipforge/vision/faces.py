"""Face detection with OpenCV YuNet (CPU, ~230 KB ONNX model in assets/).

YuNet replaces Haar cascades: Haar missed turned and small faces, which put the 9:16 camera on
walls. Run it only on low-res proxy frames of candidate clips, never on a whole stream (PLAN §5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[3] / "assets" / "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class Face:
    x: float
    y: float
    w: float
    h: float
    conf: float = 1.0
    landmarks: list[tuple[float, float]] = field(default_factory=list, hash=False, compare=False)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def scaled(self, k: float) -> Face:
        return Face(self.x * k, self.y * k, self.w * k, self.h * k, self.conf,
                    [(a * k, b * k) for a, b in self.landmarks])


class FaceDetector:
    def __init__(self, conf: float = 0.6, model: Path = MODEL):
        if not model.exists():
            raise FileNotFoundError(f"YuNet model missing: {model} (see assets/README in DECISIONS D-22)")
        self._det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), conf, 0.3, 50)
        self._size: tuple[int, int] | None = None

    def detect(self, frame_bgr: np.ndarray) -> list[Face]:
        h, w = frame_bgr.shape[:2]
        if self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, rows = self._det.detect(frame_bgr)
        if rows is None:
            return []
        out = []
        for r in rows:
            x, y, fw, fh = (float(v) for v in r[:4])
            lm = [(float(r[4 + 2 * i]), float(r[5 + 2 * i])) for i in range(5)]
            out.append(Face(max(0.0, x), max(0.0, y), fw, fh, float(r[14]), lm))
        return out
