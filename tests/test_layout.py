"""Layout engine on synthetic face tracks (geometry taken from the real podcast and GTA stream)."""

from clipforge.config import Reframe
from clipforge.reframe.layout import crop_for_face, plan_shots
from clipforge.reframe.track import Track
from clipforge.vision.faces import Face

W, H = 1920, 1080
CFG = Reframe()
TIMES = [i / 8 for i in range(8 * 20)]  # 20 s analysed at 8 fps


def face(x, y, w=95, h=118):
    return Face(x=x, y=y, w=w, h=h, conf=0.9, landmarks=[])


def track(tid, f, mouth=lambda t: 0.0, times=TIMES):
    return Track(id=tid, boxes={t: f for t in times}, mouth={t: mouth(t) for t in times})


LEFT, RIGHT = face(547, 466), face(1401, 480)


def inside(p, f):
    return p.x <= f.x and f.x + f.w <= p.x + p.w and p.y <= f.y and f.y + f.h <= p.y + p.h


def disjoint(p, f):
    return f.x + f.w <= p.x or f.x >= p.x + p.w or f.y + f.h <= p.y or f.y >= p.y + p.h


def test_crop_contains_face_box():
    p = crop_for_face(LEFT, W, H, 1080 / 1920, avoid=[RIGHT])
    assert inside(p, LEFT) and disjoint(p, RIGHT)
    assert abs(p.w / p.h - 1080 / 1920) < 0.01
    assert p.x >= 0 and p.y >= 0 and p.x + p.w <= W and p.y + p.h <= H
    assert p.x % 2 == 0 and p.w % 2 == 0


def test_layout_single_face_static_crop():
    shots = plan_shots([track(1, LEFT)], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in shots] == ["single_track"]
    p = shots[0].panels[0]
    assert inside(p, LEFT)
    eye = (LEFT.y + 0.4 * LEFT.h - p.y) / p.h
    assert 0.28 <= eye <= 0.45  # R5.3 (relaxed to 45 % to cap the upscale, R5.7)
    assert p.h >= 0.75 * H  # never zoom past ~2.4x upscale


def test_layout_switches_on_speaker_with_min_hold():
    # left talks 0-8 s, right 8-20 s, with a 0.8 s right-side blip at 3-3.8 s that must not switch
    def lm(t):
        return 1.0 if t < 8 and not 3 <= t < 3.8 else 0.1

    def rm(t):
        return 1.0 if t >= 8 or 3 <= t < 3.8 else 0.1

    speech = [(0, 3), (3, 3.8), (3.8, 8), (8, 20)]
    shots = plan_shots([track(1, LEFT, lm), track(2, RIGHT, rm)], TIMES, cuts=[], speech=speech, duration=20,
                       src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in shots] == ["active_speaker", "active_speaker"]
    assert abs(shots[0].t1 - 8) < 0.3
    assert inside(shots[0].panels[0], LEFT) and inside(shots[1].panels[0], RIGHT)
    assert all(disjoint(s.panels[0], RIGHT if i == 0 else LEFT) for i, s in enumerate(shots))  # R5.2


def test_layout_never_splits_on_one_face():
    shots = plan_shots([track(1, LEFT, lambda t: 1.0)], TIMES, cuts=[], speech=[(0, 20)], duration=20,
                       src_w=W, src_h=H, cfg=CFG)
    assert all(s.layout != "split_stack" for s in shots)
    assert all(len(s.panels) == 1 for s in shots)


def test_layout_split_requires_both_faces_in_panels():
    both = plan_shots([track(1, LEFT, lambda t: 1.0), track(2, RIGHT, lambda t: 0.9)], TIMES, cuts=[],
                      speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in both] == ["split_stack"]
    top, bottom = both[0].panels
    assert inside(top, LEFT) and inside(bottom, RIGHT)  # every half shows a face: no "wall" panel
    assert (top.out_y, top.out_h, bottom.out_y, bottom.out_h) == (0, 960, 960, 960)
    # faces too close to give each its own panel without cutting the other -> no split
    close = plan_shots([track(1, face(800, 466), lambda t: 1.0), track(2, face(930, 470), lambda t: 0.9)],
                       TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert all(s.layout != "split_stack" for s in close)


def test_layout_facecam_corner_detected():
    cam = face(167, 520, 53, 69)
    shots = plan_shots([track(1, cam)], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in shots] == ["gameplay_facecam"]
    game, cam_p = shots[0].panels
    assert (game.out_y, game.out_h, cam_p.out_y, cam_p.out_h) == (0, 1152, 1152, 768)
    assert inside(cam_p, cam) and disjoint(game, cam)  # gameplay panel never shows the facecam twice


def test_layout_no_faces_uses_motion_crop():
    shots = plan_shots([], TIMES, cuts=[], speech=[], duration=20, src_w=W, src_h=H, cfg=CFG,
                       motion=[(t, 1500.0) for t in TIMES])
    assert [s.layout for s in shots] == ["screen_focus"]
    p = shots[0].panels[0]
    assert p.h == H and p.x < 1500 < p.x + p.w


def test_shots_follow_scene_cuts_and_cover_duration():
    shots = plan_shots([track(1, LEFT)], TIMES, cuts=[6.0, 12.0], speech=[(0, 20)], duration=20, src_w=W,
                       src_h=H, cfg=CFG)
    assert shots[0].t0 == 0 and shots[-1].t1 == 20
    assert all(a.t1 == b.t0 for a, b in zip(shots, shots[1:]))


def test_speaker_switch_inside_one_long_speech_run():
    # one 20 s run with no pauses: left talks 0-6 s, right 6-20 s -> the camera must still switch
    shots = plan_shots([track(1, LEFT, lambda t: 1.0 if t < 6 else 0.1),
                        track(2, RIGHT, lambda t: 0.1 if t < 6 else 1.0)], TIMES, cuts=[], speech=[(0, 20)],
                       duration=20, src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in shots] == ["active_speaker", "active_speaker"]
    assert abs(shots[0].t1 - 6) <= 1.0


def test_punch_in_alternates_at_jump_cuts():
    from clipforge.reframe.layout import punch_in
    shots = plan_shots([track(1, LEFT)], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    out = punch_in(shots, [5.0, 9.0, 9.3], src_w=W, src_h=H)
    assert [(s.t0, s.t1) for s in out] == [(0, 5.0), (5.0, 9.0), (9.0, 20)]  # 9.3 too close: skipped
    wide, tight, back = (s.panels[0] for s in out)
    assert tight.w < wide.w and abs(tight.w / wide.w - 0.9) < 0.02 and back == wide
    assert inside(tight, LEFT) and tight.x >= 0 and tight.x + tight.w <= W


def test_painting_face_never_beats_a_real_person():
    # a tiny, still face in a wall painting + the real guest -> frame the guest, not a "facecam"
    painting = face(830, 110, 40, 50)
    shots = plan_shots([track(1, painting), track(2, face(660, 250, 150, 190))], TIMES, cuts=[], speech=[(0, 20)],
                       duration=20, src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in shots] == ["single_track"]
    assert inside(shots[0].panels[0], face(660, 250, 150, 190))


def test_merge_tracks_rejoins_person_across_camera_cuts():
    from clipforge.reframe.track import merge_tracks
    a = Track(id=1, boxes={t: LEFT for t in TIMES[:40]})
    b = Track(id=2, boxes={t: RIGHT for t in TIMES[40:80]})  # other camera angle
    c = Track(id=3, boxes={t: face(550, 470) for t in TIMES[80:]})  # same person as a, back after the cut
    merged = merge_tracks([a, b, c])
    assert len(merged) == 2
    assert len(next(m for m in merged if m.id == 1).boxes) == 40 + 80


def test_identical_neighbour_shots_are_merged():
    cuts = [i * 0.6 for i in range(1, 33)]  # fast gameplay: a "cut" every 0.6 s
    shots = plan_shots([track(1, face(167, 520, 53, 69))], TIMES, cuts=cuts, speech=[(0, 20)], duration=20,
                       src_w=W, src_h=H, cfg=CFG)
    assert len(shots) == 1 and shots[0].layout == "gameplay_facecam" and (shots[0].t0, shots[0].t1) == (0, 20)


def test_face_at_frame_edge_still_gets_a_crop():
    edge = face(1850, 400, 90, 140)  # partly out of frame on the right
    shots = plan_shots([track(1, edge)], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    p = shots[0].panels[0]
    assert p.x + p.w == W and p.x <= edge.x and abs(p.w / p.h - 1080 / 1920) < 0.01
    huge = face(700, 100, 520, 640)  # extreme close-up
    p2 = plan_shots([track(1, huge)], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H,
                    cfg=CFG)[0].panels[0]
    assert p2.h == H and p2.x <= huge.cx <= p2.x + p2.w


def test_near_duplicate_cuts_collapse_to_one_edge():
    from clipforge.reframe.layout import shot_edges
    assert shot_edges([2.34, 2.78, 2.84, 4.0], duration=6.0) == [0.0, 2.34, 2.78, 4.0, 6.0]
    assert shot_edges([0.1, 5.9], duration=6.0) == [0.0, 6.0]  # slivers at the ends are dropped


def test_talking_facecam_beats_big_game_character_face():
    cam = face(167, 520, 53, 69)
    game_char = face(800, 300, 260, 320)  # cutscene close-up of an in-game character
    shots = plan_shots([track(1, cam, lambda t: 0.02), track(2, game_char)], TIMES, cuts=[], speech=[(0, 20)],
                       duration=20, src_w=W, src_h=H, cfg=CFG)
    assert [s.layout for s in shots] == ["gameplay_facecam"]


def _tiles(shots, duration):
    return shots[0].t0 == 0 and abs(shots[-1].t1 - duration) < 1e-6 and all(
        abs(a.t1 - b.t0) < 1e-6 for a, b in zip(shots, shots[1:]))


def test_shots_always_tile_even_when_a_face_appears_late():
    # reviewer repro: A visible 0-20 s and silent until 12 s, B visible only 12-20 s
    a = track(1, LEFT, lambda t: 0.0 if t < 12 else 1.0)
    b = Track(id=2, boxes={t: RIGHT for t in TIMES if t >= 12}, mouth={t: 0.0 for t in TIMES if t >= 12})
    shots = plan_shots([a, b], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert _tiles(shots, 20)
    first = next(s for s in shots if s.t0 == 0)
    assert inside(first.panels[0], LEFT)  # while only A is on screen, the camera is on A, not B's empty chair


def test_tie_break_prefers_the_bigger_visible_face():
    small = face(1401, 480, 80, 98)
    shots = plan_shots([track(1, LEFT), track(2, small)], TIMES, cuts=[], speech=[(0, 20)], duration=20,
                       src_w=W, src_h=H, cfg=CFG)
    assert all(inside(s.panels[0], LEFT) for s in shots)


def test_two_faces_one_silent_never_splits():
    for listener in (0.0, 0.3, 0.5):  # silent, and a fidgety listener
        shots = plan_shots([track(1, LEFT, lambda t: 1.0), track(2, RIGHT, lambda t, v=listener: v)], TIMES,
                           cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
        assert all(s.layout != "split_stack" for s in shots) and all(inside(s.panels[0], LEFT) for s in shots)


def test_punch_in_never_cuts_the_face():
    from clipforge.clip import Panel, Shot
    from clipforge.reframe.layout import punch_in
    f = face(560, 300, 220, 280)
    wide = Panel(x=500, y=0, w=608, h=1080)  # face hugs the left side of the crop
    out = punch_in([Shot(t0=0, t1=10, layout="single_track", panels=[wide])], [5.0], W, H,
                   faces=[track(1, f)], times=TIMES)
    assert all(inside(s.panels[0], f) for s in out)


def test_part_time_noisy_painting_face_is_not_a_facecam():
    # measured on the podcast: painting faces cover <= 50 % of the clip with mouth energy <= 0.0074
    half = TIMES[: len(TIMES) // 2]
    painting = Track(id=1, boxes={t: face(1470, 120, 60, 70) for t in half}, mouth={t: 0.0074 for t in half})
    shots = plan_shots([painting, track(2, face(660, 250, 150, 190), lambda t: 0.05)], TIMES, cuts=[],
                       speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert all(s.layout != "gameplay_facecam" for s in shots)


def test_facecam_panel_uses_the_whole_overlay_box():
    cam = face(167, 520, 53, 69)
    box = (0, 435, 389, 650)  # measured overlay on the GTA stream
    shots = plan_shots([track(1, cam, lambda t: 0.04)], TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W,
                       src_h=H, cfg=CFG, cam_box=box)
    game, cam_p = shots[0].panels
    assert cam_p.x <= 6 and cam_p.x + cam_p.w >= 380  # ~the whole webcam image, not a tight face crop
    assert 1080 / cam_p.w <= 2.85  # was ~4x with the 5x-face crop
    assert abs(cam_p.w / cam_p.h - 1080 / cam_p.out_h) < 0.02  # panel shaped like the overlay: no squash
    assert game.out_h + cam_p.out_h == 1920 and cam_p.out_y == game.out_h
    assert abs(game.w / game.h - 1080 / game.out_h) < 0.02
    assert game.x >= 389 or game.x + game.w <= 0  # gameplay panel never repeats the facecam
    assert cam_p.enhance and not game.enhance


def test_long_shot_with_no_steady_face_is_judged_in_short_windows():
    # handheld IRL: faces come and go (each on screen ~3 s); one static crop for 20 s would cut people off
    tracks = []
    for i, x in enumerate((300, 1300, 700, 1500, 500, 1100)):
        ts = [t for t in TIMES if i * 10 / 3 <= t < (i + 1) * 10 / 3]
        tracks.append(Track(id=i + 1, boxes={t: face(x, 400, 150, 190) for t in ts}, mouth={t: 0.05 for t in ts}))
    shots = plan_shots(tracks, TIMES, cuts=[], speech=[(0, 20)], duration=20, src_w=W, src_h=H, cfg=CFG)
    assert all(s.layout != "screen_focus" for s in shots)
    for tr in tracks:  # while a face is on screen, the crop holds it
        mid = sorted(tr.boxes)[len(tr.boxes) // 2]
        shot = next(s for s in shots if s.t0 <= mid < s.t1)
        assert inside(shot.panels[0], tr.boxes[mid])


def test_static_crop_covers_a_short_excursion_inside_the_shot():
    # 2026-11-26 StreamerX clip 1, 38.8-42.2 s: the crop came from the first second only (face at ~1000-1090),
    # he swung left to 771 for < 1 s (too short to re-centre) and his face was cut at the edge (R5.2).
    # The face span (771-1327) fits a 600 px crop, so the shot must be placed over the whole span.
    times = [round(0.5 * i, 2) for i in range(8)]
    xs = [1002, 1010, 771, 828, 1000, 1086, 1020, 1000]
    tr = Track(id=0, boxes={t: Face(x, 300, 150, 190, 0.9) for t, x in zip(times, xs)})
    shots = plan_shots([tr], times, [], [], 4.0, 1920, 1080, CFG)
    assert len(shots) == 1
    p = shots[0].panels[0]
    assert all(p.x <= x and x + 150 <= p.x + p.w for x in xs), p


def test_static_crop_slides_over_a_wide_excursion_that_just_fits():
    # same shot, real samples: span 771-1327 (556 px) fits the 600 px crop but not with a span-sized margin
    # 36.6-42.2 s of clip 1 (no camera cut), shot-relative; the first second sits right, then he swings left
    times = [0.0, 0.5, 2.2, 2.7, 3.2, 3.7, 4.2, 4.6, 5.1]
    boxes = [(1047, 205), (1021, 185), (1002, 87), (771, 137), (828, 155), (1000, 181), (1086, 241),
             (1086, 241), (1022, 233)]
    tr = Track(id=0, boxes={t: Face(x, 260, w, 200, 0.9) for t, (x, w) in zip(times, boxes)})
    shots = plan_shots([tr], times, [], [], 5.6, 1920, 1080, CFG)
    for s in shots:
        p = s.panels[0]
        assert all(p.x <= x and x + w <= p.x + p.w for t, (x, w) in zip(times, boxes) if s.t0 <= t < s.t1), p


def _load_tracks(name):
    import json
    from pathlib import Path
    c = json.loads((Path(__file__).parent / "data" / "cutout_tracks.json").read_text())[name]
    trs = [Track(id=t["id"], boxes={float(k): Face(*v, 0.9) for k, v in t["boxes"].items()},
                 mouth={float(k): v for k, v in t["mouth"].items()}) for t in c["tracks"]]
    return trs, c["times"], c["W"], c["H"]


def test_keyed_streamer_over_gameplay_is_detected_only_there():
    # D-28: StreamerX's FC 26 stream keys him into the bottom-left over full-screen gameplay (face centre at
    # 0.70-0.72 of the height, steady, talking); real cameras leave headroom (podcast/IRL/GTA facecam <= 0.51).
    from clipforge.reframe.layout import streamer_cutout
    for name, want in [("fifa_cutout", True), ("fifa_cutout_stands_up", True), ("irl_crowd", False),
                       ("podcast", False), ("gta_facecam", False)]:
        trs, times, W, H = _load_tracks(name)
        assert (streamer_cutout(trs, times, W, H) is not None) == want, name


def test_keyed_streamer_layout_shows_the_game_on_top_and_him_below():
    from clipforge.reframe.layout import cutout_shots, streamer_cutout
    trs, times, W, H = _load_tracks("fifa_cutout")
    tr = streamer_cutout(trs, times, W, H)
    shots = cutout_shots(tr, 65.3, W, H)
    assert [(s.t0, s.t1, s.layout) for s in shots] == [(0.0, 65.3, "gameplay_facecam")]
    game, cam = shots[0].panels
    assert abs(game.x + game.w / 2 - W / 2) <= 2 and game.h == H        # whole pitch height, centred (penalty goal)
    f = tr.boxes[min(tr.boxes)]
    assert cam.x <= f.x and f.x + f.w <= cam.x + cam.w and cam.y <= f.y  # his face inside his panel
    assert game.out_h + cam.out_h == 1920


def test_keyed_streamer_standing_up_gets_a_full_height_crop():
    # clip 2 of the FC 26 stream: for the first seconds he stands in front of his chair shouting at chat; the
    # fixed cam panel then showed his torso with the head cut off. While his keyed face is missing for >= 1.5 s,
    # a full-height 9:16 crop of his side of the key shows him standing (YOLOX boxes were too noisy: rendered
    # players also reach the bottom edge). Gaps shorter than the min hold are merged (R5.5).
    from clipforge.reframe.layout import cutout_shots
    W, H = 1920, 1080
    sit = Face(330, 760, 200, 230, 0.9)
    times = [t / 2 for t in range(0, 130)]
    seated = [t for t in times if t >= 20 and not 40.0 <= t < 40.6]        # a 0.5 s miss at 40 s stays put
    tr = Track(id=1, boxes={t: sit for t in seated})
    shots = cutout_shots(tr, 65.0, W, H, times=times)
    assert [s.layout for s in shots] == ["single_track", "gameplay_facecam"]
    assert shots[0].t0 == 0.0 and 19.5 <= shots[0].t1 <= 20.5 and shots[1].t1 == 65.0
    p = shots[0].panels[0]
    assert p.y == 0 and p.h == H and p.x <= 60 + 0.25 * 520 and 60 + 0.75 * 520 <= p.x + p.w  # standing head in
    assert all(a.t1 == b.t0 for a, b in zip(shots, shots[1:]))
