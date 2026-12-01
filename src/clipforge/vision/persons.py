"""Person detection with OpenCV's YOLOX (opencv_zoo object_detection_yolox_2022nov, CPU, COCO).

Faces alone lose an IRL streamer who is turned sideways or away from the camera (2026-11-25, StreamerX at
an store counter: the cashiers face the camera, he does not). Person boxes see him from any angle.
Decoding follows the opencv_zoo YOLOX demo: letterbox to 640x640 (pad 114, raw 0-255 BGR), grid/stride
decode of the (8400, 85) output, class 0 = person, NMS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[3] / "assets" / "object_detection_yolox_2022nov.onnx"
SIZE = 640
STRIDES = (8, 16, 32)


@dataclass(frozen=True)
class Person:
    x: float
    y: float
    w: float
    h: float
    conf: float
    hist: tuple[float, ...] | None = None  # torso colour (H-S histogram), set by torso_hist

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    def scaled(self, k: float) -> Person:
        return Person(self.x * k, self.y * k, self.w * k, self.h * k, self.conf, self.hist)


def torso_hist(frame_bgr: np.ndarray, p: Person, bins: tuple[int, int] = (16, 8)) -> tuple[float, ...]:
    """Normalised H-S histogram of the torso band (20-60 % of the box height, middle 60 % of its width):
    clothing tells the streamer apart from people in uniform when position and size do not."""
    x0, x1 = int(p.x + 0.2 * p.w), int(p.x + 0.8 * p.w)
    y0, y1 = int(p.y + 0.2 * p.h), int(p.y + 0.6 * p.h)
    crop = frame_bgr[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    if crop.size == 0:
        return tuple([0.0] * (bins[0] * bins[1]))
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256]).flatten()
    h /= max(1e-9, float(h.sum()))
    return tuple(round(float(v), 5) for v in h)


def hist_sim(a, b) -> float:
    """Bhattacharyya coefficient: 1 = same colours, 0 = disjoint."""
    return float(np.sum(np.sqrt(np.asarray(a) * np.asarray(b))))


def _grids() -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in STRIDES:
        n = SIZE // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


class PersonDetector:
    def __init__(self, conf: float = 0.45, nms: float = 0.5, model: Path = MODEL):
        if not model.exists():
            raise FileNotFoundError(f"YOLOX model missing: {model}")
        self._net = cv2.dnn.readNet(str(model))
        self._conf, self._nms = conf, nms
        self._grid, self._stride = _grids()

    def detect(self, frame_bgr: np.ndarray) -> list[Person]:
        h, w = frame_bgr.shape[:2]
        r = min(SIZE / h, SIZE / w)
        img = np.full((SIZE, SIZE, 3), 114, np.uint8)
        img[: int(h * r), : int(w * r)] = cv2.resize(frame_bgr, (int(w * r), int(h * r)),
                                                    interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(img.astype(np.float32))  # raw pixels, BGR, no scaling (YOLOX)
        self._net.setInput(blob)
        out = self._net.forward()[0]
        xy = (out[:, :2] + self._grid) * self._stride
        wh = np.exp(out[:, 2:4]) * self._stride
        score = out[:, 4] * out[:, 5]  # objectness x person class
        keep = score >= self._conf
        if not keep.any():
            return []
        xy, wh, score = xy[keep], wh[keep], score[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), self._conf, self._nms)
        res = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = boxes[i]
            x0, y0 = max(0.0, float(x)), max(0.0, float(y))
            x1, y1 = min(float(w), float(x + bw)), min(float(h), float(y + bh))
            p = Person(x0, y0, x1 - x0, y1 - y0, float(score[i]))
            res.append(Person(p.x, p.y, p.w, p.h, p.conf, torso_hist(frame_bgr, p)))
        return res
