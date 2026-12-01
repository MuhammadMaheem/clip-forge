"""Gameplay moment mining: signals from the picture and the game audio, no transcript needed.

Whole-video pass (one low-res decode): motion energy per second with hard cuts masked out, a HUD "pop"
curve (medal / kill-text bursts in the lower-centre band), and the frame-cut times. Audio gives an impact
curve (gunfire / explosion bursts over the local level). They combine into `action`; its peaks are the
hotspots handed to the agent as contact sheets. Cut frames are masked out of motion on purpose: stringouts
(already-cut compilations) have a hard cut every few seconds, the biggest frame difference there is, and
would otherwise outrank every real firefight.
"""

from __future__ import annotations

import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from clipforge.mining.signals import rank_norm, smooth

W, H = 320, 180  # analysis size
ANALYSIS_FPS = 4


@dataclass
class VideoSignals:
    motion: np.ndarray  # per second, cut frames excluded (not normalised)
    hud: np.ndarray  # per second, lower-centre edge pops over the local median (not normalised)
    cuts: list[float]  # hard cuts, seconds, accurate to 1/ANALYSIS_FPS


def is_cut(diff: float, hist_corr: float) -> bool:
    """A hard cut: a big grey-level change that also moves the colour histogram, or an enormous change.
    Fast turns and flashbangs change a lot of grey levels but keep the palette."""
    return (diff > 30 and hist_corr < 0.6) or diff > 70


def _hist(gray_small: np.ndarray) -> np.ndarray:
    h = cv2.calcHist([gray_small], [0], None, [32], [0, 256])
    cv2.normalize(h, h)
    return h


def read_gray_frames(video: Path, start: float, end: float | None, fps: float, w: int = W, h: int = H):
    """Yield (t, gray frame) for [start, end] at `fps`, decoded through one ffmpeg pipe."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-t", f"{end - start:.3f}"]
    cmd += ["-i", str(video), "-an", "-vf", f"fps={fps:g},scale={w}:{h}:flags=area,format=gray",
            "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h
    n = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start + n / fps, np.frombuffer(buf, np.uint8).reshape(h, w)
            n += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def keyframe_times(video: Path) -> list[float]:
    """Presentation times of the keyframes, from the packet list (no decoding: seconds for hours of video)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout
    times = []
    for line in out.splitlines():
        t, _, flags = line.partition(",")
        if "K" in flags and t not in ("", "N/A"):
            times.append(float(t))
    return sorted(times)


def read_keyframes(video: Path, w: int = W, h: int = H):
    """Yield (t, gray frame) for every keyframe only: decoding stays ~13x faster than real time even for 4K60,
    where a dense 4 fps pass runs at about 0.5x. Frame times come from the packet list; if the decoder
    delivers a different number of frames the pass is abandoned (caller falls back to the dense pass)."""
    times = keyframe_times(video)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-skip_frame", "nokey", "-i", str(video), "-an",
           "-vf", f"scale={w}:{h}:flags=area,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, n = w * h, 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            if n >= len(times):
                raise RuntimeError("more keyframes decoded than listed")
            yield times[n], np.frombuffer(buf, np.uint8).reshape(h, w)
            n += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if abs(n - len(times)) > max(2, 0.02 * len(times)):
        raise RuntimeError(f"decoded {n} keyframes, packet list has {len(times)}")


def band(frame: np.ndarray) -> np.ndarray:
    """Lower-centre band where medals and kill text pop (x 30-70 %, y 50-82 %)."""
    h, w = frame.shape
    return frame[int(h * 0.50):int(h * 0.82), int(w * 0.30):int(w * 0.70)]


def hud_energy(frame: np.ndarray) -> float:
    b = band(frame).astype(np.float32)
    return float(np.abs(np.diff(b, axis=1)).mean())


def _frames(video: Path, mode: str):
    """keyframes (fast, ~1 sample per GOP), dense (4 fps, exact but slow on 4K) or auto: keyframes when the
    file has at least one per 2.5 s on average, else dense."""
    if mode in ("keyframes", "auto"):
        try:
            times = keyframe_times(video)
            if mode == "keyframes" or (len(times) >= 2 and (times[-1] - times[0]) / (len(times) - 1) <= 2.5):
                yield from read_keyframes(video)
                return
        except RuntimeError:
            pass
    yield from read_gray_frames(video, 0.0, None, ANALYSIS_FPS)


def video_signals(video: Path, duration: float, mode: str = "auto") -> VideoSignals:
    n = int(np.ceil(duration))
    motion_sum, motion_n = np.zeros(n), np.zeros(n)
    hud = np.zeros(n)
    cuts: list[float] = []
    prev = prev_hist = prev_t = None
    for t, frame in _frames(video, mode):
        i = int(t)
        if i >= n:
            break
        hist = _hist(frame)
        e = hud_energy(frame)
        hud[i] = max(hud[i], e)
        if prev is not None:
            dt = max(t - prev_t, 1e-3)
            d = float(np.abs(frame.astype(np.int16) - prev.astype(np.int16)).mean())
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            # frames far apart always differ more: judge the change per 0.25 s sample interval, softly
            far = dt > 0.6
            if is_cut(d / (1.3 if far else 1.0), corr - (0.1 if far else 0.0)):
                cuts.append(round(t, 3))
            else:  # cut frames never count as motion
                motion_sum[i] += d * min(1.0, 1.0 / dt)
                motion_n[i] += 1
        prev, prev_hist, prev_t = frame, hist, t
    motion = np.divide(motion_sum, np.maximum(motion_n, 1))
    return VideoSignals(motion=motion, hud=_excess(hud), cuts=cuts)


def _excess(x: np.ndarray, width: int = 30) -> np.ndarray:
    """Value over the local median (a steady HUD does not count, a pop does)."""
    if x.size == 0:
        return x
    med = np.array([np.median(x[max(0, i - width): i + width + 1]) for i in range(x.size)])
    return np.maximum(x - med, 0)


def impact_curve(wav_path: Path, duration: float) -> np.ndarray:
    """Per second: the loudest 0.25 s burst over the local (60 s) level, in dB. Gunfire and explosions."""
    n = int(np.ceil(duration))
    out = np.full(n, -90.0)
    with wave.open(str(wav_path)) as w:
        sr = w.getframerate()
        blk = max(1, sr // 4)
        sec = 0
        while True:
            frames = w.readframes(sr * 60)
            if not frames:
                break
            a = np.frombuffer(frames, np.int16).astype(np.float32) / 32768
            m = a.size // blk
            if m:
                rms = np.sqrt((a[: m * blk].reshape(m, blk) ** 2).mean(axis=1))
                db = 20 * np.log10(np.maximum(rms, 1e-5))
                per_sec = db[: (m // 4) * 4].reshape(-1, 4).max(axis=1)
                k = min(per_sec.size, max(0, n - sec))
                out[sec: sec + k] = per_sec[:k]
                sec += per_sec.size
    med = np.array([np.median(out[max(0, i - 30): i + 31]) for i in range(out.size)])
    return np.maximum(out - med, 0)


def action_curve(impact: np.ndarray, motion: np.ndarray, hud: np.ndarray) -> np.ndarray:
    """0..1 per second: how much is happening. Rank-normalised parts so a quiet game still has peaks."""
    n = max(impact.size, motion.size, hud.size)

    def fit(x: np.ndarray) -> np.ndarray:
        return np.pad(x, (0, n - x.size))[:n]

    return smooth(0.45 * rank_norm(fit(impact)) + 0.35 * rank_norm(smooth(fit(motion), 3))
                  + 0.20 * rank_norm(fit(hud)), 3)


@dataclass
class Hotspot:
    t: float  # peak second
    action: float
    impact: float
    motion: float
    hud: float
    start: float  # suggested moment bounds (seconds)
    end: float


def moment_bounds(t: float, cuts: list[float], duration: float, lo: float, hi: float) -> tuple[float, float]:
    """Bounds of the moment around a peak. Between two hard cuts that are close enough, the moment IS that
    shot (stringouts: one clip per player); in raw footage there are no nearby cuts, so 6 s before the peak
    and 4 s after. Always within [lo, hi] seconds long."""
    before = [c for c in cuts if c <= t - 0.5]
    after = [c for c in cuts if c >= t + 0.5]
    s = before[-1] if before and t - before[-1] <= 0.75 * hi else t - 6.0
    e = after[0] - 0.05 if after and after[0] - t <= 0.6 * hi else t + 4.0
    s, e = max(0.0, s), min(duration, e)
    if e - s < lo:
        e = min(duration, s + lo)
        s = max(0.0, e - lo)
    if e - s > hi:
        s = max(s, t - 0.6 * hi)
        e = min(e, s + hi)
    return round(s, 2), round(e, 2)


def pick_hotspots(action: np.ndarray, impact: np.ndarray, motion: np.ndarray, hud: np.ndarray, cuts: list[float],
                  duration: float, *, gap: float, lo: float, hi: float, floor: float = 0.55) -> list[Hotspot]:
    """Highest local peaks of `action` at least `gap` s apart, best first."""
    ri, rm, rh = rank_norm(impact), rank_norm(motion), rank_norm(hud)
    peaks = [i for i in range(action.size) if action[i] >= floor
             and action[i] >= action[max(0, i - 1)] and action[i] >= action[min(action.size - 1, i + 1)]]
    out: list[Hotspot] = []
    for i in sorted(peaks, key=lambda i: -action[i]):
        if all(abs(i - h.t) >= gap for h in out):
            s, e = moment_bounds(float(i), cuts, duration, lo, hi)
            out.append(Hotspot(float(i), float(action[i]), float(ri[min(i, ri.size - 1)]),
                               float(rm[min(i, rm.size - 1)]), float(rh[min(i, rh.size - 1)]), s, e))
    return out


def exact_cuts(video: Path, a: float, b: float, fps: float = 30.0) -> list[float]:
    """Hard cuts inside [a, b] on a finer grid (candidate edges snap to these, so a moment never straddles
    two clips of a stringout)."""
    cuts, prev, prev_hist = [], None, None
    for t, frame in read_gray_frames(video, max(0.0, a), b, fps, w=160, h=90):
        hist = _hist(frame)
        if prev is not None:
            d = float(np.abs(frame.astype(np.int16) - prev.astype(np.int16)).mean())
            if is_cut(d, float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))):
                cuts.append(round(t, 3))
        prev, prev_hist = frame, hist
    return cuts


def snap_edges(video: Path, start: float, end: float, coarse: list[float], duration: float,
               reach: float = 1.5, pad: float = 0.05) -> tuple[float, float]:
    """Move start/end onto the frame-exact cut nearest to them (if one is within `reach`): the start to the
    first frame of a shot, the end to the last frame before the next cut."""
    near = [c for c in coarse if start - reach <= c <= start + reach or end - reach <= c <= end + reach]
    if not near:
        return start, end
    fine = exact_cuts(video, min(near) - 0.6, max(near) + 0.6)
    s_opts = [c for c in fine if abs(c - start) <= reach]
    e_opts = [c for c in fine if abs(c - end) <= reach]
    if s_opts:
        start = min(s_opts, key=lambda c: abs(c - start)) + pad
    if e_opts:
        end = min(e_opts, key=lambda c: abs(c - end)) - pad
    return round(max(0.0, start), 3), round(min(duration, end), 3)


def contact_sheet(video: Path, a: float, b: float, out: Path, frames: int = 8, tile_w: int = 480) -> Path:
    """One JPG: `frames` frames across [a, b] in reading order, each labelled with its source second."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    span = max(b - a, 1.0)
    tile_h = tile_w * 9 // 16
    def tile(k: int) -> np.ndarray:
        t = a + span * (k + 0.5) / frames
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
             "-vf", f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
        buf = proc.stdout
        if len(buf) == tile_w * tile_h * 3:
            im = np.frombuffer(buf, np.uint8).reshape(tile_h, tile_w, 3).copy()
        else:
            im = np.zeros((tile_h, tile_w, 3), np.uint8)
        cv2.putText(im, f"{t:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(im, f"{t:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return im

    with ThreadPoolExecutor(max_workers=min(frames, 6)) as pool:  # the seeks are independent decodes
        tiles = list(pool.map(tile, range(frames)))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return out
