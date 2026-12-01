"""Stage 6 — Reframe to 9:16 (RULES_PLAYBOOK §5).

Per clip: low-res proxy of every EDL segment (input seek), YuNet faces at `reframe.analysis_fps`,
IoU face tracks with mouth-motion energy, then the layout engine. Writes reframe/framing.json
plus one contact sheet per clip (a proxy frame per shot with its crop boxes) for review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from clipforge.asr.types import Transcript
from clipforge.clip import ClipFraming, ClipPlan, load_clips, save_framings, src_to_out
from clipforge.job import Job
from clipforge.log import get_logger
from clipforge.reframe.layout import cutout_shots, plan_shots, punch_in, streamer_cutout
from clipforge.reframe.track import Track, build_tracks, merge_tracks, mouth_energy
from clipforge.render.ass import place_words
from clipforge.runner import REGISTRY
from clipforge.vision.faces import Face, FaceDetector
from clipforge.vision.overlay import find_overlay_box
from clipforge.vision.proxy import frames, make_proxy, proxy_fps


def speech_runs(clip: ClipPlan, tr: Transcript, join_gap: float = 0.6) -> list[tuple[float, float]]:
    runs: list[list[float]] = []
    for s, e, _, _ in place_words(clip, tr.words):
        if runs and s - runs[-1][1] <= join_gap:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    return [(a, b) for a, b in runs]


def _cut_features(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    return hist, thumb.astype(np.float32)


def _is_cut(prev, cur, threshold: float = 0.6, thumb_diff: float = 35.0,
            both_hist: float = 0.85, both_thumb: float = 20.0) -> bool:
    """Camera switch: a colour-histogram drop OR a big structural change of a 64x36 grey thumbnail
    (multi-cam podcasts switch angles inside one colour palette; in-shot motion measured 13-21, angle
    switches 45-67 on the 2026-11-23 podcast), OR moderate drops on both at once: two similar angles of one
    set (Podcast Two, 2026-11-27) switch at hist 0.66-0.75 / thumb 28-33, while gameplay, handheld
    IRL and the podcast never paired them in 90 s of scans."""
    h = cv2.compareHist(prev[0], cur[0], cv2.HISTCMP_CORREL)
    d = float(np.abs(cur[1] - prev[1]).mean())
    return h < threshold or d > thumb_diff or (h < both_hist and d > both_thumb)


def visual_cuts(samples: list[tuple[float, np.ndarray]]) -> list[float]:
    """Camera switches in a list of (time, frame); the coarse keyframe pass in `mine` misses many."""
    cuts, prev = [], None
    for t, frame in samples:
        cur = _cut_features(frame)
        if prev is not None and _is_cut(prev, cur):
            cuts.append(round(t, 3))
        prev = cur
    return cuts


def subject_track(series, src_w: int, min_central: float = 0.35, min_rel_h: float = 0.6,
                  min_sim: float = 0.86, faces=(), face_tol: float = 0.3) -> Track:
    """IRL streamer from person boxes. Pass 1: per sample the tallest person near the frame centre (the camera
    operator keeps the streamer close and centred). When the boxes carry torso colour, pass 2 re-picks by
    clothing: the reference is the median colour of the pass-1 picks (mostly him), and per sample the best match
    at or above `min_sim` wins wherever he stands, so a centred cashier never takes over when he leans to the
    edge or is missed (2026-11-26, store counter: the streamer 0.88-0.98, cashiers <= 0.84). Samples without him are
    left out, so the layout holds the last framing. Picks smaller than `min_rel_h` of his usual size are
    dropped (a small fan or an edge-of-frame cashier). Returns a face-like track: the largest detected face
    (from `faces` tracks, within `face_tol` s) inside the top 60 % of his box, else an estimate from the top
    of the body box (leaning over a counter his head is off-centre in the box and a body-centred crop cut his
    face, R5.2)."""
    from clipforge.vision.persons import hist_sim

    def centrality(p) -> float:
        return max(0.0, 1 - abs(p.cx - src_w / 2) / (src_w / 2))

    picks = []
    for t, people in series:
        central = [p for p in people if centrality(p) >= min_central]
        best = max(central, key=lambda p: p.h * centrality(p) ** 0.5, default=None)
        if best is not None:
            picks.append((t, best))
    tr = Track(id=0)
    if not picks:
        return tr
    usual = float(np.median([p.h for _, p in picks]))
    if all(p.hist for _, p in picks):
        ref = np.median([p.hist for _, p in picks], axis=0)
        ref = ref / max(1e-9, float(ref.sum()))
        picks = []
        for t, people in series:
            sims = [(hist_sim(ref, p.hist), p) for p in people if p.hist and p.h >= min_rel_h * usual]
            sim, best = max(sims, key=lambda sp: sp[0], default=(0.0, None))
            if best is not None and sim >= min_sim:
                picks.append((t, best))
    dets = [(u, f) for ft in faces for u, f in ft.boxes.items()]

    def head(t, p):
        inside = [f for u, f in dets if abs(u - t) <= face_tol
                  and p.x <= f.x + f.w / 2 <= p.x + p.w and p.y <= f.y + f.h / 2 <= p.y + 0.6 * p.h]
        return max(inside, key=lambda f: f.w * f.h, default=None)

    for t, p in picks:
        if p.h >= min_rel_h * usual:
            tr.boxes[t] = head(t, p) or Face(p.x + 0.25 * p.w, p.y + 0.02 * p.h, 0.5 * p.w, 0.18 * p.h, p.conf)
            tr.mouth[t] = 0.0
            tr.bodies[t] = (p.x, p.y, p.w, p.h)
    return tr


def person_series(clip: ClipPlan, work: Path, k: float, every: float = 0.5, detector=None):
    """Person boxes (source px, with torso colour) every `every` s of output time, read from the proxies
    `analyse` already made. Cached in `work/persons.json` (keyed by the clip's segments), so re-planning a
    clip does not re-run YOLOX."""
    from clipforge.vision.persons import Person, PersonDetector
    cache = work / "persons.json"
    key = {"segments": [[g.s, g.e] for g in clip.segments], "every": every, "k": k, "v": 2}
    if detector is None and cache.exists():
        data = json.loads(cache.read_text())
        if data.get("key") == key:
            return [(t, [Person(*p[:5], tuple(p[5]) if p[5] else None) for p in ps]) for t, ps in data["series"]]
    detector = detector or PersonDetector()
    out, pos = [], 0.0
    for i, g in enumerate(clip.segments):
        proxy = work / f"seg_{i:02d}.mp4"
        nxt = 0.0
        for t, frame in frames(proxy):
            if t > g.e - g.s:
                break
            if t + 1e-6 >= nxt:
                out.append((round(pos + t, 4), [p.scaled(k) for p in detector.detect(frame)]))
                nxt = t + every
        pos += g.e - g.s
    cache.write_text(json.dumps({"key": key, "series": [
        [t, [[p.x, p.y, p.w, p.h, p.conf, list(p.hist) if p.hist else None] for p in ps]] for t, ps in out]}))
    return out


def jump_cuts(clip: ClipPlan) -> list[float]:
    """Output times where one body segment ends and the next begins (dead-air cuts, R4.5)."""
    out, pos = [], 0.0
    for a, b in zip(clip.segments, clip.segments[1:]):
        pos += a.e - a.s
        if a.kind == "body" and b.kind == "body":
            out.append(round(pos, 4))
    return out


def _cuts(clip: ClipPlan, scene_cuts: np.ndarray) -> list[float]:
    cuts, pos = [], 0.0
    for g in clip.segments[:-1]:
        pos += g.e - g.s
        if g.kind == "cold_open":
            cuts.append(pos)  # flash-forward -> setup is always a new shot
    for c in scene_cuts.tolist():
        t = src_to_out(clip, float(c))
        if t is not None:
            cuts.append(t)
    return sorted(cuts)


@dataclass
class Analysis:
    tracks: list
    times: list[float]  # face-analysis instants (output seconds)
    motion: list[tuple[float, float]]
    samples: dict[float, np.ndarray]  # ~2 frames per second, for the contact sheet only
    k: float  # source px per proxy px
    cuts: list[float]  # camera switches, frame-accurate (output seconds)
    edges: np.ndarray | None = None  # (2, h, w) mean |d/dx|, |d/dy| at proxy size: still overlay borders


def overlay_box(an: Analysis) -> tuple[int, int, int, int] | None:
    """The streamer facecam overlay (source px) around the smallest face on screen most of the clip."""
    if an.edges is None or not an.tracks:
        return None
    steady = [t for t in an.tracks if len(t.boxes) >= 0.6 * max(1, len(an.times))]
    if not steady:
        return None
    tr = min(steady, key=lambda t: sorted(f.w for f in t.boxes.values())[len(t.boxes) // 2])
    fs = sorted(tr.boxes.values(), key=lambda f: f.cx)
    face = fs[len(fs) // 2].scaled(1 / an.k)
    box = find_overlay_box(an.edges, face)
    return None if box is None else tuple(int(round(v * an.k)) for v in box)


def analyse(clip: ClipPlan, src: Path, src_w: int, work: Path, detector, cfg) -> Analysis:
    """One native-fps low-res proxy per EDL segment: camera cuts on every frame (frame-accurate shot
    edges), faces + mouth energy every ~1/analysis_fps s. Only a few frames are kept in memory."""
    dets: list[tuple[float, list[Face]]] = []
    energy: dict[tuple[float, float, float], float] = {}
    motion: list[tuple[float, float]] = []
    samples: dict[float, np.ndarray] = {}
    cuts: list[float] = []
    edge_sum: np.ndarray | None = None
    edge_n = 0
    width = min(cfg.proxy_width, src_w)
    k = src_w / width
    pos = 0.0
    prev_feat = None  # kept across segment joins: a camera switch inside a dropped pause is still a cut
    for i, g in enumerate(clip.segments):
        proxy = make_proxy(src, g.s, g.e, work / f"seg_{i:02d}.mp4", width=width, fps=None)
        fps = proxy_fps(proxy)
        step = max(1, round(fps / cfg.analysis_fps))
        prev_gray, last_sample = None, -1.0
        for n, (t, frame) in enumerate(frames(proxy)):
            if t > g.e - g.s:
                break
            t_out = round(pos + t, 4)
            feat = _cut_features(frame)
            if prev_feat is not None and _is_cut(prev_feat, feat):
                cuts.append(t_out)
            prev_feat = feat
            if n % step:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gf = gray.astype(np.float32)
            e = np.stack([np.abs(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)),
                          np.abs(cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))])
            edge_sum = e if edge_sum is None or edge_sum.shape != e.shape else edge_sum + e
            edge_n += 1
            faces = [f.scaled(k) for f in detector.detect(frame)]
            dets.append((t_out, faces))
            if prev_gray is not None:
                for f in faces:
                    energy[(t_out, f.x, f.y)] = mouth_energy(prev_gray, gray, f.scaled(1 / k))
                diff = np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).sum(axis=0)
                if diff.sum() > 0:
                    motion.append((t_out, float((diff * np.arange(diff.size)).sum() / diff.sum()) * k))
            if t_out - last_sample >= 0.5:
                samples[t_out] = frame
                last_sample = t_out
            prev_gray = gray
        pos += g.e - g.s
    tracks = build_tracks(dets)
    for trk in tracks:
        trk.mouth = {t: energy.get((t, f.x, f.y), 0.0) for t, f in trk.boxes.items()}
    edges = edge_sum / edge_n if edge_sum is not None and edge_n else None
    return Analysis(merge_tracks(tracks), [t for t, _ in dets], motion, samples, k, cuts, edges)


def contact_sheet(framing: ClipFraming, samples: dict[float, np.ndarray], k: float, out: Path) -> None:
    tiles = []
    times = sorted(samples)
    for shot in framing.shots[:12]:
        mid = (shot.t0 + shot.t1) / 2
        t = min(times, key=lambda x: abs(x - mid))
        im = samples[t].copy()
        for p in shot.panels:
            cv2.rectangle(im, (int(p.x / k), int(p.y / k)), (int((p.x + p.w) / k), int((p.y + p.h) / k)),
                          (0, 255, 0), 2)
        cv2.putText(im, f"{shot.t0:.1f}-{shot.t1:.1f} {shot.layout}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)
        tiles.append(im)
    if not tiles:
        return
    h, w = tiles[0].shape[:2]
    tiles = [cv2.resize(t, (w, h)) for t in tiles]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(out), np.vstack(rows))


@REGISTRY.register("reframe", config_sections=("reframe", "gameplay"), version=12)
def run(job: Job, out: Path, *, detector=None, person_detector=None) -> dict:
    cfg, log = job.config, get_logger(job)
    if cfg.gameplay.enabled:  # gameplay montage mode (--montage)
        from clipforge.stages import gameplay
        return gameplay.reframe(job, out)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    src, src_w, src_h = Path(source["path"]), int(source["width"]), int(source["height"])
    tr = Transcript.model_validate_json((job.stage_dir("transcribe") / "transcript.json").read_text())
    sig = job.stage_dir("mine") / "signals.npz"
    scene_cuts = np.load(sig)["scene_cuts"] if sig.exists() else np.array([])
    clips = load_clips(job.stage_dir("hook") / "clips.json")
    detector = detector or FaceDetector(cfg.reframe.face_conf)
    framings: list[ClipFraming] = []
    for clip in clips:
        work = job.work_dir / "_cache" / "reframe" / f"clip_{clip.n:02d}"
        an = analyse(clip, src, src_w, work, detector, cfg.reframe)
        tracks, times = an.tracks, an.times
        cuts = sorted(set(_cuts(clip, scene_cuts)) | set(an.cuts))
        star = None
        mode = cfg.reframe.main_subject
        cutout = streamer_cutout(tracks, times, src_w, src_h)
        if cutout is not None:
            # streamer keyed over gameplay (D-28): game on top, him below; in-game faces must not trigger D-26
            shots = cutout_shots(cutout, clip.duration, src_w, src_h, times=times)
        elif mode == "on" or (mode == "auto" and len(tracks) >= cfg.reframe.crowd_tracks):
            # crowded IRL footage: follow the streamer by person detection (faces miss him when he turns away)
            series = person_series(clip, work, an.k, detector=person_detector)
            cand = subject_track(series, src_w, faces=tracks)
            if len(cand.boxes) >= 0.3 * max(1, len(series)):
                star, times = cand, [t for t, _ in series]
        if cutout is None:
            shots = plan_shots([star] if star else tracks, times, cuts, speech_runs(clip, tr), clip.duration,
                               src_w, src_h, cfg.reframe, motion=an.motion, cam_box=overlay_box(an))
            shots = punch_in(shots, jump_cuts(clip), src_w, src_h, faces=tracks, times=times)
        subject = [[t, *(round(v, 1) for v in b)] for t, b in sorted(star.bodies.items())] if star else None
        framing = ClipFraming(n=clip.n, src_w=src_w, src_h=src_h, shots=shots, subject=subject,
                              notes=[f"tracks={len(tracks)}", f"upscale={1080 / min(p.w for s in shots for p in s.panels):.2f}x"])
        framings.append(framing)
        contact_sheet(framing, an.samples, an.k, out / f"clip_{clip.n:02d}_sheet.jpg")
        log.info("reframe.clip", clip=clip.n, tracks=len(tracks), shots=len(shots),
                 layouts=sorted({s.layout for s in shots}))
    save_framings(out / "framing.json", framings)
    return {"framing": "framing.json", "clips": len(framings)}
