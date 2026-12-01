"""Layout engine: face tracks -> shots with full-bleed crops on a 1080x1920 canvas (RULES_PLAYBOOK §5).

All times are OUTPUT seconds. Pure functions: no video I/O here.

Decisions, per shot (scene cut to scene cut):
0. streamer keyed (green-screened) over full-screen gameplay -> gameplay_facecam for the whole clip (D-28)
1. tiny, stationary face = streamer facecam -> gameplay_facecam (R5.6)
2. one face -> single_track, static crop, re-centred only when the face leaves a dead zone (R5.4)
3. two+ faces -> active_speaker (crop follows the talking face, min hold, hard cuts, R5.5),
   or split_stack while BOTH are talking/reacting and each fits its own panel (R5.2)
4. no face -> screen_focus on the motion centroid
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from clipforge.clip import Panel, Shot
from clipforge.reframe.track import Track
from clipforge.vision.faces import Face

OUT_W, OUT_H = 1080, 1920
SINGLE = OUT_W / OUT_H
SPLIT = OUT_W / 960
CAM_H = 768
GAME = OUT_W / (OUT_H - CAM_H)
CAM = OUT_W / CAM_H
TINY_FACE = 0.0035  # face area / frame area below which a stationary face is a facecam overlay
VISIBLE = 0.3  # a track counts in a shot when seen in >= 30 % of its analysed frames
BOTH_RATIO = 0.6  # second face's mouth energy vs the first for "both are talking/reacting"
DEAD_ZONE = 0.15  # R5.4
WINDOW = 3.0  # s: long faceless shots (handheld IRL) are re-judged this often
CHUNK = 1.0  # seconds of speech per active-speaker decision
SPLIT_FACE_MULT = 4.5  # split panel height <= 4.5 face heights: faces read big on a phone


def _even(v: float) -> int:
    return int(round(v / 2)) * 2


def _median_face(faces: Sequence[Face]) -> Face:
    return Face(statistics.median(f.x for f in faces), statistics.median(f.y for f in faces),
                statistics.median(f.w for f in faces), statistics.median(f.h for f in faces))


def _x_range(f: Face, w: float, src_w: int, avoid: Sequence[Face]) -> tuple[float, float] | None:
    """Feasible left edges for a crop of width w that contains f (+10 % margin) and cuts no other face (R5.2)."""
    m = 0.1 * f.w
    lo, hi = max(0.0, f.x + f.w + m - w), min(src_w - w, f.x - m)
    lo, hi = max(lo, f.cx - 0.8 * w), min(hi, f.cx - 0.2 * w)  # composition: face in the middle 60 %
    for a in avoid:
        if a.x >= f.x + f.w:  # a is to the right: the crop ends before it
            hi = min(hi, a.x - w)
        elif a.x + a.w <= f.x:  # a is to the left: the crop starts after it
            lo = max(lo, a.x + a.w)
        else:
            return None  # faces overlap horizontally: no clean crop
    return (lo, hi) if lo <= hi else None


def crop_for_face(f: Face, src_w: int, src_h: int, aspect: float, avoid: Sequence[Face] = (),
                  max_face_mult: float | None = None, min_h_frac: float = 0.4, eye_max: float = 0.44,
                  floor_h_frac: float | None = None) -> Panel | None:
    """Largest crop of `aspect` (w/h) containing face f with the eye line at 30-44 % of its height (R5.3),
    excluding every `avoid` face entirely (R5.2). None when no such crop is at least min_h_frac*src_h tall."""
    eye_y = f.y + 0.4 * f.h
    best_h = 0.0
    for r in (0.30, 0.34, 0.38, 0.40, eye_max):
        best_h = max(best_h, min(eye_y / r, (src_h - eye_y) / (1 - r)))
    h = min(best_h, src_h, src_w / aspect)
    if floor_h_frac is not None:
        h = max(h, min(src_h, src_w / aspect, floor_h_frac * src_h))
    if max_face_mult is not None:
        h = min(h, max_face_mult * f.h)
    while h >= min_h_frac * src_h:
        w = h * aspect
        rng = _x_range(f, w, src_w, avoid)
        if rng is not None:
            x = min(max(f.cx - w / 2, rng[0]), rng[1])
            top = min(max(eye_y - 0.38 * h, 0.0), src_h - h)
            top = min(top, f.y - 0.05 * f.h) if f.y - 0.05 * f.h >= 0 else top
            pw, ph = _even(w), _even(h)
            px = min(max(_even(x), 0), src_w - pw)
            py = min(max(_even(top), 0), src_h - ph)
            if px <= f.x and f.x + f.w <= px + pw:
                return Panel(x=px, y=py, w=pw, h=ph)
        h *= 0.92
    return None


def fallback_crop(f: Face, src_w: int, src_h: int, aspect: float) -> Panel:
    """Best effort when no crop satisfies the margins (face cut by the frame edge, extreme close-up):
    the tallest crop of `aspect`, centred on the face and clamped to the frame."""
    h = min(src_h, src_w / aspect)
    w = h * aspect
    x = min(max(f.cx - w / 2, 0), src_w - w)
    y = min(max(f.y + 0.4 * f.h - 0.38 * h, 0), src_h - h)
    pw, ph = _even(w), _even(h)
    return Panel(x=min(_even(x), src_w - pw), y=min(_even(y), src_h - ph), w=pw, h=ph)


def _visible(tracks: Sequence[Track], times: Sequence[float], a: float, b: float) -> list[tuple[Track, Face]]:
    ts = [t for t in times if a <= t < b]
    out = []
    for tr in tracks:
        seen = [tr.boxes[t] for t in ts if t in tr.boxes]
        if ts and len(seen) / len(ts) >= VISIBLE:
            out.append((tr, _median_face(seen)))
    return out


def _is_facecam(tr: Track, f: Face, src_w: int, src_h: int) -> bool:
    if f.w * f.h / (src_w * src_h) >= TINY_FACE:
        return False
    xs = [b.cx for b in tr.boxes.values()]
    return len(xs) < 2 or statistics.pstdev(xs) < 0.02 * src_w


LIVE_MOUTH = 0.02  # mean mouth energy of a talking face: streamer cam 0.038, painting faces <= 0.0074 (2026-11-23)
CAM_COVERAGE = 0.6  # a facecam overlay is on screen for most of the clip; paintings only on one camera angle


def _talks(tr: Track) -> bool:
    v = list(tr.mouth.values())
    return bool(v) and sum(v) / len(v) >= LIVE_MOUTH


CUTOUT_CY = 0.62  # keyed streamer's face centre sits below this share of the height (FC 26: 0.70-0.72;
#                   real cameras leave headroom: podcast, IRL and webcam overlays measured <= 0.51)
CUTOUT_SD = 0.05  # ... and stays put: x spread <= 5 % of the width (in-game faces move with every camera cut)
CUTOUT_COVERAGE = 0.4  # ... for at least 40 % of the clip (he stands up and leaves the key sometimes)


def streamer_cutout(tracks: Sequence[Track], times: Sequence[float], src_w: int, src_h: int) -> Track | None:
    """D-28: a streamer keyed over full-screen gameplay (StreamerX's FC 26 streams) is too big for the tiny
    facecam rule, so the layout engine treated him as a person in a room and cropped the game away. He is the
    talking face that stays low in the frame and steady across the game's camera cuts. Longest such track."""
    best = None
    for tr in tracks:
        b = list(tr.boxes.values())
        if len(b) < CUTOUT_COVERAGE * max(1, len(times)) or not _talks(tr):
            continue
        if statistics.median(f.cy for f in b) < CUTOUT_CY * src_h or statistics.pstdev(f.cx for f in b) > CUTOUT_SD * src_w:
            continue
        if best is None or len(b) > len(best.boxes):
            best = tr
    return best


AWAY_S = 1.5  # R5.5 min hold: his keyed face is missing at least this long before the layout changes


def cutout_shots(tr: Track, duration: float, src_w: int, src_h: int, times: Sequence[float] = ()) -> list[Shot]:
    """Gameplay on top (full height, centred: a penalty goal sits mid-frame), the keyed streamer below (R5.6,
    D-28). Other faces (in-game players, an opponent's webcam) are ignored. While his keyed face is missing
    for >= AWAY_S s (sample `times`) he has usually stood up and the cam panel would cut his head (R5.2): a
    full-height 9:16 crop of his side of the key instead. Shorter gaps and returns are merged (R5.5)."""
    f = _median_face(list(tr.boxes.values()))
    cam = _facecam_panels(f, src_w, src_h)[1]
    gh = src_h
    gw = min(gh * OUT_W / (OUT_H - CAM_H), src_w)
    game = Panel(x=_even((src_w - gw) / 2), y=0, w=_even(gw), h=_even(gh), out_y=0, out_h=OUT_H - CAM_H)
    sw = _even(min(src_h * SINGLE, src_w))
    key = Panel(x=min(max(_even(f.cx - sw / 2), 0), src_w - sw), y=0, w=sw, h=_even(src_h))
    seen = sorted(tr.boxes)
    away = [t for t in times if not any(abs(u - t) <= 0.4 for u in seen)]
    spans: list[list[float]] = []
    for t in away:
        if spans and t - spans[-1][1] < AWAY_S:  # short returns into the key do not flip the layout back
            spans[-1][1] = t
        else:
            spans.append([t, t])
    pieces: list[list] = []
    for a, b in spans:
        if b - a < AWAY_S:
            continue
        a = 0.0 if a <= AWAY_S else a
        b = float(duration) if duration - b <= AWAY_S else b
        pieces.append([a, b])
    shots: list[Shot] = []
    pos = 0.0
    for a, b in pieces:
        if a > pos:
            shots.append(Shot(t0=pos, t1=a, layout="gameplay_facecam", panels=[game, cam]))
        shots.append(Shot(t0=a, t1=b, layout="single_track", panels=[key]))
        pos = b
    if pos < duration:
        shots.append(Shot(t0=pos, t1=float(duration), layout="gameplay_facecam", panels=[game, cam]))
    for s in shots:
        s.t0, s.t1 = round(s.t0, 3), round(s.t1, 3)
    return shots


def _game_panel(cam: Panel, f: Face, src_w: int, src_h: int, out_h: int) -> Panel:
    gh = src_h
    gw = min(gh * OUT_W / out_h, src_w)
    gx = (src_w - gw) / 2
    if gx < cam.x + cam.w and gx + gw > cam.x:  # keep the facecam out of the gameplay panel
        gx = cam.x + cam.w if f.cx < src_w / 2 else cam.x - gw
    gx = min(max(gx, 0), src_w - gw)
    return Panel(x=_even(gx), y=0, w=_even(gw), h=_even(gh), out_y=0, out_h=out_h)


def _facecam_panels(f: Face, src_w: int, src_h: int, box: tuple[int, int, int, int] | None = None) -> list[Panel]:
    """Gameplay on top, facecam below (R5.6). With the detected overlay `box` the cam panel shows the whole
    webcam image and takes the overlay's own shape (least upscaling, no squash); otherwise a 5x-face crop."""
    if box is not None:
        x0, y0, x1, y1 = box
        cam_h = int(min(900, max(540, round(OUT_W * (y1 - y0) / (x1 - x0)))) // 2 * 2)
        aspect = OUT_W / cam_h
        cw, ch = x1 - x0, (x1 - x0) / aspect
        if ch > y1 - y0:  # clamped panel height: trim width instead, centred on the face
            ch = y1 - y0
            cw = ch * aspect
        cx = min(max(f.cx - cw / 2, x0), x1 - cw)
        cy = min(max((y0 + y1) / 2 - ch / 2, y0), y1 - ch)
        cam = Panel(x=_even(cx), y=_even(cy), w=_even(cw), h=_even(ch), out_y=OUT_H - cam_h, out_h=cam_h,
                    enhance=True)
        return [_game_panel(Panel(x=x0, y=y0, w=x1 - x0, h=y1 - y0), f, src_w, src_h, OUT_H - cam_h), cam]
    cw = min(5 * f.w, src_w)
    ch = cw / CAM
    cx = min(max(f.cx - cw / 2, 0), src_w - cw)
    cy = min(max(f.cy - ch * 0.45, 0), src_h - ch)
    cam = Panel(x=_even(cx), y=_even(cy), w=_even(cw), h=_even(ch), out_y=OUT_H - CAM_H, out_h=CAM_H, enhance=True)
    return [_game_panel(cam, f, src_w, src_h, OUT_H - CAM_H), cam]


def _median(d: dict[float, float], a: float, b: float) -> float:
    v = [x for t, x in d.items() if a <= t < b]
    return statistics.median(v) if v else 0.0


def _merge(pieces: list[list]) -> list[list]:
    out: list[list] = []
    for p in pieces:
        if out and out[-1][2] == p[2]:
            out[-1][1] = p[1]
        else:
            out.append(list(p))
    return out


def _hold(pieces: list[list], min_s: float) -> list[list]:
    """R5.5: a piece shorter than min_s joins its predecessor (or successor when first)."""
    pieces = _merge(pieces)
    changed = True
    while changed and len(pieces) > 1:
        changed = False
        for i, p in enumerate(pieces):
            if p[1] - p[0] < min_s:
                if i > 0:
                    pieces[i - 1][1] = p[1]
                else:
                    pieces[1][0] = p[0]
                del pieces[i]
                pieces = _merge(pieces)
                changed = True
                break
    return pieces


def _single(tr: Track, times: Sequence[float], a: float, b: float, src_w: int, src_h: int,
            avoid: Sequence[Face], cfg, layout: str) -> list[Shot]:
    """Static crop on one face; re-centre (hard cut) when it leaves the dead zone for >= 1 s (R5.4)."""
    ts = [t for t in times if a <= t < b and t in tr.boxes]
    shots: list[Shot] = []
    start, i = a, 0
    while True:
        window = ([tr.boxes[t] for t in ts if start <= t < start + 1.0] or [tr.boxes[t] for t in ts]
                  or list(tr.boxes.values()))  # never return nothing: a hole would drop video (see plan_shots)
        if not window:
            return shots
        f = _median_face(window)
        p = (crop_for_face(f, src_w, src_h, SINGLE, avoid, floor_h_frac=0.75)
             or crop_for_face(f, src_w, src_h, SINGLE, (), floor_h_frac=0.75)
             or fallback_crop(f, src_w, src_h, SINGLE))
        cut, run_start = None, None
        for t in (t for t in ts if t >= start + cfg.min_hold_s):
            off = abs(tr.boxes[t].cx - (p.x + p.w / 2)) > DEAD_ZONE * p.w or not (
                p.x <= tr.boxes[t].x and tr.boxes[t].x + tr.boxes[t].w <= p.x + p.w)
            run_start = (run_start if run_start is not None else t) if off else None
            if run_start is not None and t - run_start >= 1.0 and b - run_start >= cfg.min_hold_s:
                cut = run_start
                break
        end = cut if cut is not None else b
        seg = [tr.boxes[t] for t in ts if start <= t < end]
        if any(not (p.x <= f.x and f.x + f.w <= p.x + p.w) for f in seg):
            # a face excursion shorter than the re-centre delay left the first second's crop (R5.2, IRL
            # streamer swinging round at a counter): place the crop over the shot's whole face span if it fits
            lo, hi = min(f.x for f in seg), max(f.x + f.w for f in seg)
            m = _median_face(seg)
            span = Face(lo, m.y, hi - lo, m.h)
            q = (crop_for_face(span, src_w, src_h, SINGLE, avoid, floor_h_frac=0.75)
                 or crop_for_face(span, src_w, src_h, SINGLE, (), floor_h_frac=0.75))
            if q is None and hi - lo <= p.w:  # span fits the crop but not with a span-sized margin: slide it
                x = min(max(_even((lo + hi) / 2 - p.w / 2), 0), src_w - p.w)
                q = Panel(x=x, y=p.y, w=p.w, h=p.h)
                if any(not (a.x >= q.x + q.w or a.x + a.w <= q.x or (q.x <= a.x and a.x + a.w <= q.x + q.w))
                       for a in avoid):
                    q = None  # the slid crop would cut another face (R5.2)
            if q is not None and all(q.x <= f.x and f.x + f.w <= q.x + q.w for f in seg):
                p = q
        shots.append(Shot(t0=start, t1=end, layout=layout, panels=[p]))
        if cut is None:
            return shots
        start, i = cut, i + 1


def _speakers(vis: list[tuple[Track, Face]], times, speech, a, b, src_w, src_h, cfg) -> list[Shot]:
    runs = sorted((max(a, s), min(b, e)) for s, e in speech if e > a and s < b) or [(a, b)]
    starts: list[float] = []
    for s, e in runs:  # judge the speaker per ~1 s of speech: long runs hide quick interjections
        n = max(1, int((e - s) // CHUNK))
        starts += [s + i * (e - s) / n for i in range(n)]
    bounds = [a] + starts[1:] + [b]
    pieces = []
    for lo, hi in zip(bounds, bounds[1:]):
        # (on screen in this piece, mouth energy, face size): a face that is not on screen never wins,
        # and on a tie the bigger face does
        en = sorted(((any(lo <= t < hi for t in tr.boxes), _median(tr.mouth, lo, hi), f.w * f.h, tr.id)
                     for tr, f in vis), reverse=True)
        top, second = en[0], en[1]
        label = "split" if top[1] > 0 and second[0] and second[1] >= BOTH_RATIO * top[1] else top[3]
        pieces.append([lo, hi, label])
    pieces = _merge(pieces)
    for p in pieces:  # split only when both react long enough
        if p[2] == "split" and p[1] - p[0] < cfg.split_min_s:
            en = max(vis, key=lambda v: (_median(v[0].mouth, p[0], p[1]), v[1].w * v[1].h))
            p[2] = en[0].id
    pieces = _hold(pieces, cfg.min_hold_s)

    faces = {tr.id: f for tr, f in vis}
    shots: list[Shot] = []
    for lo, hi, label in pieces:
        if label == "split":
            two = sorted(sorted(vis, key=lambda v: -_median(v[0].mouth, lo, hi))[:2], key=lambda v: v[1].cx)
            panels = [crop_for_face(f, src_w, src_h, SPLIT, [o for _, o in two if o is not f], max_face_mult=SPLIT_FACE_MULT)
                      for _, f in two]
            if all(panels):
                panels[0].out_y, panels[0].out_h, panels[1].out_y, panels[1].out_h = 0, 960, 960, 960
                shots.append(Shot(t0=lo, t1=hi, layout="split_stack", panels=panels))
                continue
            label = two[0][0].id if _median(two[0][0].mouth, lo, hi) >= _median(two[1][0].mouth, lo, hi) else two[1][0].id
        tr = next(t for t, _ in vis if t.id == label)
        others = [f for tid, f in faces.items() if tid != label]
        shots += _single(tr, times, lo, hi, src_w, src_h, others, cfg, "active_speaker")
    return shots


def _screen(times, motion, a, b, src_w, src_h) -> Shot:
    xs = [x for t, x in (motion or []) if a <= t < b]
    cx = statistics.median(xs) if xs else src_w / 2
    w = src_h * SINGLE
    x = min(max(cx - w / 2, 0), src_w - w)
    return Shot(t0=a, t1=b, layout="screen_focus", panels=[Panel(x=_even(x), y=0, w=_even(w), h=src_h)])


def shot_edges(cuts: Sequence[float], duration: float, min_shot: float = 0.3, dedupe: float = 0.2) -> list[float]:
    """Shot boundaries: cuts within `dedupe` s of each other are one cut (keep the earliest, the
    frame-accurate one); shots shorter than `min_shot` at either end are dropped."""
    edges = [0.0]
    last = None
    for c in sorted(float(x) for x in cuts):
        if last is not None and c - last < dedupe:
            continue
        last = c
        if min_shot <= c <= duration - min_shot and c - edges[-1] >= min_shot - 1e-9:
            edges.append(c)
    return edges + [float(duration)]


def plan_shots(tracks: Sequence[Track], times: Sequence[float], cuts: Sequence[float],
               speech: Sequence[tuple[float, float]], duration: float, src_w: int, src_h: int, cfg,
               motion: Sequence[tuple[float, float]] | None = None,
               cam_box: tuple[int, int, int, int] | None = None,
               ) -> list[Shot]:
    edges = shot_edges(cuts, duration)

    def interval(a: float, b: float, fallback: bool) -> list[Shot] | None:
        vis = _visible(tracks, times, a, b)
        cam = [(tr, f) for tr, f in vis if _is_facecam(tr, f, src_w, src_h)
               and len(tr.boxes) >= CAM_COVERAGE * max(1, len(times))]
        people = [(tr, f) for tr, f in vis if (tr, f) not in cam and not _is_facecam(tr, f, src_w, src_h)]
        live_cam = [(tr, f) for tr, f in cam if _talks(tr)]
        if live_cam or (cam and not people):  # a talking facecam wins; a silent tiny face loses to a real person
            cam = live_cam or cam
            return [Shot(t0=a, t1=b, layout="gameplay_facecam",
                         panels=_facecam_panels(min(cam, key=lambda v: v[1].w)[1], src_w, src_h, cam_box))]
        if len(people) >= 2:
            return _speakers(people, times, speech, a, b, src_w, src_h, cfg)
        if people:
            return _single(people[0][0], times, a, b, src_w, src_h, [], cfg, "single_track")
        return [_screen(times, motion, a, b, src_w, src_h)] if fallback else None

    shots: list[Shot] = []
    for a, b in zip(edges, edges[1:]):
        got = interval(a, b, fallback=b - a < 2 * WINDOW)
        if got is None:  # long handheld shot, no face on screen throughout: judge it every few seconds
            n = max(2, round((b - a) / WINDOW))
            bounds = [a + (b - a) * i / n for i in range(n + 1)]
            got = [s for lo, hi in zip(bounds, bounds[1:]) for s in interval(lo, hi, fallback=True)]
        shots += got
    merged: list[Shot] = []
    for s in shots:  # fast gameplay yields many "cuts"; neighbours with identical framing are one shot
        if merged and merged[-1].layout == s.layout and merged[-1].panels == s.panels:
            merged[-1].t1 = s.t1
        else:
            merged.append(s)
    merged.sort(key=lambda s: s.t0)
    if merged:  # shots must tile [0, duration]: a hole renders as missing video while the audio carries on
        merged[0].t0 = 0.0
        for a, b in zip(merged, merged[1:]):
            a.t1 = b.t0
        merged[-1].t1 = float(duration)
    for s in merged:
        s.t0, s.t1 = round(s.t0, 3), round(s.t1, 3)
    return merged


PUNCH = 0.9  # punch-in crop scale at jump cuts (hides the jump; ~11 % tighter)


def _tighter(p: Panel, src_w: int, src_h: int, k: float = PUNCH) -> Panel:
    w, h = _even(p.w * k), _even(p.h * k)
    cx, top = p.x + p.w / 2, p.y + (p.h - h) * 0.3  # keep the eye line (upper third) steady
    x = min(max(_even(cx - w / 2), 0), src_w - w)
    return Panel(x=x, y=min(max(_even(top), 0), src_h - h), w=w, h=h, out_y=p.out_y, out_h=p.out_h)


def _face_safe(p: Panel, faces: Sequence[Track], times: Sequence[float], a: float, b: float) -> bool:
    """R5.2 for a punch-in: every face on screen in [a, b) is fully inside the crop or fully outside it."""
    for tr in faces:
        seen = [tr.boxes[t] for t in times if a <= t < b and t in tr.boxes]
        if not seen:
            continue
        f = _median_face(seen)
        inside = p.x <= f.x and f.x + f.w <= p.x + p.w and p.y <= f.y and f.y + f.h <= p.y + p.h
        outside = f.x + f.w <= p.x or f.x >= p.x + p.w or f.y + f.h <= p.y or f.y >= p.y + p.h
        if not (inside or outside):
            return False
    return True


def punch_in(shots: list[Shot], jump_cuts: Sequence[float], src_w: int, src_h: int, min_gap: float = 1.0,
             faces: Sequence[Track] = (), times: Sequence[float] = ()) -> list[Shot]:
    """Alternate wide/tight framing at each dead-air jump cut inside single-panel shots, so a jump cut
    reads as an intentional edit instead of a glitch. Cuts closer than `min_gap` to a shot edge or the
    previous split are skipped."""
    out: list[Shot] = []
    for s in shots:
        if len(s.panels) != 1 or s.layout == "screen_focus":
            out.append(s)
            continue
        edges = [s.t0]
        for c in sorted(jump_cuts):
            if s.t0 + min_gap <= c <= s.t1 - min_gap and c - edges[-1] >= min_gap:
                edges.append(c)
        edges.append(s.t1)
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            p = s.panels[0]
            if i % 2 == 1:
                tight = _tighter(p, src_w, src_h)
                p = tight if _face_safe(tight, faces, times, a, b) else p
            out.append(Shot(t0=a, t1=b, layout=s.layout, panels=[p]))
    return out
