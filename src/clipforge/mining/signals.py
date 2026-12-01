"""Whole-timeline signals at 1 Hz. Everything returns a float array indexed by second,
rank-normalised to 0..1 so "1.0" means "among the hottest moments of THIS stream"."""

from __future__ import annotations

import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from clipforge.asr.types import Word

EMOTES = re.compile(r"\b(lul|kekw|omegalul|lmao|lol|pog|poggers|w|l|monka\w*|clap|rip|wtf)\b|[💀😂🤣😭🔥]|\?{2,}", re.I)
_LAUGH = re.compile(r"\b(ha(ha)+|lol|laugh(s|ing|ter)?|chuckl\w+|giggl\w+|cackl\w+)\b|\[laugh", re.I)


def rank_norm(x: np.ndarray) -> np.ndarray:
    """Percentile rank 0..1 (ties share rank); flat/empty signals map to 0."""
    if x.size == 0 or np.ptp(x) == 0:
        return np.zeros_like(x, dtype=float)
    order = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return order / (x.size - 1)


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or x.size == 0:
        return x
    k = np.ones(width) / width
    return np.convolve(x, k, mode="same")


def loudness_curve(wav_path: Path, duration: float) -> np.ndarray:
    """RMS dBFS per second, then "excess over the local (60 s) median" so loud-but-steady talk
    does not count and shouting / spikes do."""
    n = int(np.ceil(duration))
    out = np.full(n, -90.0)
    with wave.open(str(wav_path)) as w:
        sr = w.getframerate()
        sec = 0
        while True:
            frames = w.readframes(sr * 60)
            if not frames:
                break
            a = np.frombuffer(frames, np.int16).astype(np.float32) / 32768
            m = a.size // sr
            if m:
                rms = np.sqrt((a[: m * sr].reshape(m, sr) ** 2).mean(axis=1))
                db = 20 * np.log10(np.maximum(rms, 1e-5))
                out[sec: sec + m] = db[: max(0, min(m, n - sec))]
            sec += m
    med = _rolling_median(out, 60)
    return rank_norm(smooth(np.maximum(out - med, 0), 3))


def _rolling_median(x: np.ndarray, width: int) -> np.ndarray:
    # Block medians (cheap) interpolated back to 1 Hz; fine for a baseline.
    if x.size <= width:
        return np.full_like(x, np.median(x))
    nb = x.size // width
    centers = (np.arange(nb) + 0.5) * width
    meds = np.median(x[: nb * width].reshape(nb, width), axis=1)
    return np.interp(np.arange(x.size), centers, meds)


def chat_curve(chat_file: Path | None, duration: float) -> np.ndarray | None:
    """Messages/sec weighted up for emote spam, smoothed over 5 s."""
    if chat_file is None or not chat_file.exists():
        return None
    n = int(np.ceil(duration))
    msgs = np.zeros(n)
    emote = np.zeros(n)
    with chat_file.open() as fh:
        for line in fh:
            r = json.loads(line)
            i = int(r["t"])
            if 0 <= i < n:
                msgs[i] += 1
                emote[i] += bool(EMOTES.search(r.get("text", "")))
    if not msgs.any():
        return None
    return rank_norm(smooth(msgs + 1.5 * emote, 5))


def chat_rate(chat_file: Path | None, duration: float) -> np.ndarray | None:
    """Raw chat messages per second, smoothed over 3 s (not rank-normalised: spikes keep their size)."""
    if chat_file is None or not chat_file.exists():
        return None
    n = int(np.ceil(duration))
    msgs = np.zeros(n)
    with chat_file.open() as fh:
        for line in fh:
            i = int(json.loads(line)["t"])
            if 0 <= i < n:
                msgs[i] += 1
    return smooth(msgs, 3) if msgs.any() else None


def chat_spikes(rate: np.ndarray | None, a: float, b: float, top: int = 5, min_gap: float = 20.0,
                min_ratio: float = 1.5) -> list[tuple[float, float]]:
    """The window's biggest chat bursts as (second from video start, x the stream's usual rate), biggest first.
    A per-window peak hid where chat exploded (2026-11-28: every window of a chatty VOD read 1.00)."""
    if rate is None:
        return []
    usual = float(np.median(rate[rate > 0])) if (rate > 0).any() else 0.0
    if usual <= 0:
        return []
    lo, hi = max(0, int(a)), min(rate.size, int(np.ceil(b)))
    seg = rate[lo:hi]
    peaks = [i for i in range(1, seg.size - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]
             and seg[i] / usual >= min_ratio]
    out: list[tuple[float, float]] = []
    for i in sorted(peaks, key=lambda i: -seg[i]):
        t = float(lo + i)
        if all(abs(t - u) >= min_gap for u, _ in out):
            out.append((t, round(float(seg[i] / usual), 2)))
        if len(out) == top:
            break
    return out


def spikes_text(spikes: list[tuple[float, float]]) -> str:
    """Prompt line for the agent; empty when there is no chat (prompt unchanged for chat-less videos)."""
    if not spikes:
        return ""
    marks = ", ".join(f"[{t:.0f}] {r:.1f}x" for t, r in spikes)
    return (f"Chat spikes (second: x usual chat rate), biggest first: {marks}. Chat reacts a few seconds "
            f"after the moment, so look at the lines just before each spike.")


def speech_rate_curve(words: list[Word], duration: float) -> np.ndarray:
    """Words per second over 6 s windows: heated banter / fast delivery."""
    n = int(np.ceil(duration))
    c = np.zeros(n)
    for w in words:
        i = int(w.s)
        if 0 <= i < n:
            c[i] += 1
    return rank_norm(smooth(c, 6))


def laughter_curve(words: list[Word], duration: float) -> np.ndarray:
    """TEXT PROXY for laughter: laugh tokens in the transcript. Whisper only sometimes writes
    them, so this under-detects; an audio tagger (YAMNet/PANNs) can replace it later."""
    n = int(np.ceil(duration))
    c = np.zeros(n)
    for w in words:
        if _LAUGH.search(w.w):
            i = int(w.s)
            if 0 <= i < n:
                c[i] += 1
    return smooth((c > 0).astype(float), 5).clip(0, 1) if c.any() else c


def scene_cuts(video: Path, *, threshold: float = 0.3) -> list[float]:
    """Coarse shot changes: only keyframes are decoded (~20x faster than every frame; 5 min of
    1080p60 in ~2 s), so cuts are accurate to the GOP length. Enough for mining; Phase 6 runs a
    precise per-shot pass on candidate windows only."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-skip_frame", "nokey", "-i", str(video), "-an",
         "-vf", f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-300:])
    return [float(m) for m in re.findall(r"pts_time:([\d.]+)", proc.stderr)]


def window_peak(curves: dict[str, np.ndarray | None], start: float, end: float) -> dict[str, float]:
    """Peak (0..1) of each signal inside [start, end]."""
    out = {}
    for name, c in curves.items():
        if c is None or c.size == 0:
            continue
        seg = c[int(start): int(np.ceil(end)) + 1]
        out[name] = float(seg.max()) if seg.size else 0.0
    return out
