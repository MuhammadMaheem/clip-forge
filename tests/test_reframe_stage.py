import json

import numpy as np
from pathlib import Path

from clipforge.clip import ClipPlan, Segment, load_framings, save_clips
from clipforge.stages import reframe
from clipforge.vision.faces import Face
from tests.helpers_clips import make_job, make_transcript, write_job_inputs


class FakeDetector:
    """One face in the left half of every proxy frame (proxy pixels)."""

    def detect(self, frame):
        h, w = frame.shape[:2]
        return [Face(x=0.2 * w, y=0.3 * h, w=0.06 * w, h=0.12 * h, conf=0.9)]


def test_reframe_stage_writes_framing(tmp_path, cfg, tiny_video):
    job = make_job(cfg, tmp_path)
    tr = make_transcript([(0.6, ["a", "b", "c", "d"])], duration=3.0)
    write_job_inputs(job, tr, [], duration=3.0, source_path=str(tiny_video))
    src = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    src |= {"width": 320, "height": 180}
    (job.stage_dir("ingest") / "source.json").write_text(json.dumps(src))
    np.savez_compressed(job.stage_dir("mine") / "signals.npz", scene_cuts=np.array([]))
    job.stage_dir("hook").mkdir(parents=True)
    save_clips(job.stage_dir("hook") / "clips.json", [ClipPlan(
        n=1, title="t", score=90, category="funny", start=0.5, end=2.9,
        segments=[Segment(s=2.0, e=2.5, kind="cold_open"), Segment(s=0.5, e=2.9)])])
    out = job.stage_dir("reframe")
    out.mkdir(parents=True)
    art = reframe.run(job, out, detector=FakeDetector())
    fr = load_framings(out / "framing.json")[0]
    assert fr.src_w == 320 and fr.src_h == 180
    assert fr.shots[0].t0 == 0 and abs(fr.shots[-1].t1 - 2.9) < 1e-6
    clip = ClipPlan(n=1, title="t", score=90, category="funny", start=0.5, end=2.9,
                    segments=[Segment(s=2.0, e=2.5, kind="cold_open"), Segment(s=0.5, e=2.9)])
    assert 0.5 in reframe._cuts(clip, np.array([]))  # cold open -> body is always offered as a cut
    assert {s.layout for s in fr.shots} <= {"single_track", "gameplay_facecam"}
    assert (out / "clip_01_sheet.jpg").exists() and art["clips"] == 1


def test_jump_cuts_are_body_to_body_boundaries():
    c = ClipPlan(n=1, title="t", score=90, category="funny", start=0, end=10, segments=[
        Segment(s=20, e=22, kind="cold_open"), Segment(s=0, e=4), Segment(s=5, e=10)])
    assert reframe.jump_cuts(c) == [6.0]


def test_visual_cuts_find_camera_switches():
    red = np.zeros((90, 160, 3), np.uint8)
    red[:] = (0, 0, 220)
    blue = np.zeros((90, 160, 3), np.uint8)
    blue[:] = (220, 60, 0)
    samples = [(i / 8, red) for i in range(16)] + [(2 + i / 8, blue) for i in range(16)]
    assert reframe.visual_cuts(samples) == [2.0]


def test_visual_cuts_catch_same_colour_camera_switch():
    a = np.zeros((90, 160, 3), np.uint8)
    a[:, :80] = 200  # same histogram, different layout (wide shot vs close-up of the same room)
    b = np.zeros((90, 160, 3), np.uint8)
    b[:, 80:] = 200
    samples = [(i / 8, a) for i in range(8)] + [(1 + i / 8, b) for i in range(8)]
    assert reframe.visual_cuts(samples) == [1.0]


def test_analyse_finds_camera_cut_within_one_frame(tmp_path):
    import subprocess
    from clipforge.config import Reframe
    src = tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=red:size=320x180:rate=30:duration=1.3667", "-f", "lavfi", "-i",
                    "color=c=blue:size=320x180:rate=30:duration=1.6333", "-filter_complex", "[0][1]concat=n=2:v=1",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)], check=True)
    clip = ClipPlan(n=1, title="t", score=90, category="funny", start=0, end=3, segments=[Segment(s=0, e=3)])
    res = reframe.analyse(clip, src, 320, tmp_path / "w", FakeDetector(), Reframe(proxy_width=320))
    assert any(abs(c - 1.3667) <= 1 / 30 + 1e-3 for c in res.cuts), res.cuts
    assert len(res.samples) <= 2 * 3 + 2  # only a few frames kept in memory for the contact sheet


def test_overlay_box_found_from_analysis_and_scaled_to_source():
    from clipforge.reframe.track import Track
    from tests.test_overlay import _edges_with_box
    edges = _edges_with_box(1, 216, 196, 326, h=540, w=960)  # proxy at half the source size
    cam = Face(x=167, y=520, w=53, h=69, conf=0.9)
    times = [i / 8 for i in range(80)]
    an = reframe.Analysis(tracks=[Track(id=1, boxes={t: cam for t in times}, mouth={t: 0.04 for t in times})],
                          times=times, motion=[], samples={}, k=2.0, cuts=[], edges=edges)
    box = reframe.overlay_box(an)
    assert box is not None and box[0] <= 8 and 376 <= box[2] <= 392 and 432 <= box[1] <= 442


def test_streamer_is_the_tallest_central_person():
    from clipforge.vision.persons import Person
    W = 1920
    star = Person(900, 100, 300, 950, 0.9)       # close to camera, centred
    cashier = Person(20, 200, 300, 880, 0.9)     # tall but at the edge
    fan = Person(1300, 400, 120, 300, 0.8)
    series = [(t / 2, [cashier, fan, star] if t != 3 else [cashier, fan]) for t in range(10)]  # star hidden at t=1.5
    track = reframe.subject_track(series, W)
    assert sorted(track.boxes) == [t / 2 for t in range(10) if t != 3]
    f = track.boxes[0.0]
    assert star.x <= f.x and f.x + f.w <= star.x + star.w and f.y < star.y + 0.25 * star.h  # head of the streamer


def test_streamer_followed_by_clothing_at_a_crowded_counter():
    # real YOLOX samples (clip 2 of the 2026-10-23 StreamerX retail store VOD, first 34 s). Hand-labelled centres
    # of the streamer; at 5.4 s he is not detected and the only people are cashiers, so nobody may be picked.
    import json
    from clipforge.vision.persons import Person
    raw = json.loads((Path(__file__).parent / "data" / "irl_crowd_persons.json").read_text())
    series = [(t, [Person(*p[:5], tuple(p[5])) for p in ps]) for t, ps in raw]
    track = reframe.subject_track(series, 1920)
    speed = {5.9: 1525, 6.4: 1532, 8.4: 1492, 11.4: 1377, 29.8: 1285, 31.2: 1106, 32.8: 1365}
    for t, cx in speed.items():
        t = min(track.boxes, key=lambda u: abs(u - t)) if t not in track.boxes else t
        f = track.boxes[t]
        assert abs(f.x + f.w / 2 - cx) < 60, (t, f)
    assert 5.4 not in {round(t, 1) for t in track.boxes}


def test_streamer_framed_on_his_detected_face_when_he_leans():
    # 2026-11-26 QA: leaning over the counter his head sits at the left of his body box, so a body-centred
    # crop cut his face at the panel edge (R5.2). A face found inside his box at about the same time wins.
    from clipforge.reframe.track import Track
    from clipforge.vision.persons import Person
    star = Person(900, 100, 600, 950, 0.9)                 # body box, head at the far left of it
    series = [(t / 2, [star]) for t in range(6)]
    head = Track(id=3, boxes={0.4: Face(905, 300, 150, 170, 0.9), 1.6: Face(910, 310, 150, 170, 0.9)})
    other = Track(id=4, boxes={0.4: Face(100, 300, 150, 170, 0.9)})  # someone outside his box
    track = reframe.subject_track(series, 1920, faces=[head, other])
    assert track.boxes[0.5].x == 905 and track.boxes[1.5].x == 910   # snapped to his real head
    assert track.boxes[2.5].x == 900 + 0.25 * 600                    # no face nearby: body estimate
    assert track.bodies[2.5] == (900, 100, 600, 950)                  # body kept for QA (R5.2 scoped)


def test_same_palette_two_camera_switch_is_a_cut():
    # 2026-11-27, Podcast Two ep 54: switching between two similar angles (dark curtain, orange chairs)
    # scored hist 0.69 / thumb 28 - under both old thresholds - so a 1 s insert of the other camera was framed
    # by one crop for both angles and the speaker left the frame. Moderate drops on both measures = a cut.
    import cv2
    d = np.load(Path(__file__).parent / "data" / "twocam_cut.npz")
    assert reframe._is_cut((d["cut_a_h"], d["cut_a_t"]), (d["cut_b_h"], d["cut_b_t"]))
    assert not reframe._is_cut((d["still_a_h"], d["still_a_t"]), (d["still_b_h"], d["still_b_t"]))


def test_camera_switch_hidden_in_a_dead_air_gap_is_a_cut(tmp_path):
    # 2026-11-27, Bein' Ian ep 049: the editor cut from a close-up to the wide shot inside a pause that the
    # dead-air removal dropped, so the switch sat exactly on a segment join and each segment's proxy started a
    # fresh comparison. The close-up crop was held into the wide shot and cut the host's face (R5.2).
    import subprocess
    from clipforge.config import Reframe
    src = tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=red:size=320x180:rate=30:duration=1.5", "-f", "lavfi", "-i",
                    "color=c=blue:size=320x180:rate=30:duration=1.5", "-filter_complex", "[0][1]concat=n=2:v=1",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)], check=True)
    clip = ClipPlan(n=1, title="t", score=90, category="funny", start=0, end=3,
                    segments=[Segment(s=0.2, e=1.2), Segment(s=1.8, e=2.8)])  # the switch at 1.5 s is dropped
    res = reframe.analyse(clip, src, 320, tmp_path / "w", FakeDetector(), Reframe(proxy_width=320))
    assert any(abs(c - 1.0) <= 1 / 30 + 1e-3 for c in res.cuts), res.cuts


def test_proxy_starts_on_the_same_frame_as_the_render(tmp_path):
    # 2026-11-27 owner test: crops switched one frame before the camera did. Segment starts are snapped to frame
    # times (11/30 = 0.366667 s); the proxy rounded -ss to 3 decimals (0.367), skipped that frame and ran one frame
    # ahead of the render (which seeks with 6 decimals), so every detected cut was labelled a frame early.
    import subprocess
    import cv2
    from clipforge.vision.proxy import frames, make_proxy
    src = tmp_path / "ramp.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=black:size=64x64:rate=30:duration=2", "-vf", "geq=lum='N*8':cb=128:cr=128",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(src)], check=True)
    cap = cv2.VideoCapture(str(src))
    levels = [float(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY).mean()) for _ in range(13)]
    p = make_proxy(src, 11 / 30, 1.5, tmp_path / "p.mp4", width=64, fps=None)
    _, first = next(frames(p))
    got = float(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY).mean())
    assert abs(got - levels[11]) < abs(got - levels[12]), (got, levels[11], levels[12])  # frame 11, not 12
