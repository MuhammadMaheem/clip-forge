"""Reviewer's deferred minors: VFR fps guard, colour matrix of untagged HD, vertical sources."""
import json

import pytest

from clipforge import media
from clipforge.render import graph


@pytest.mark.parametrize("r, avg, want", [
    ("60/1", "60/1", "60/1"),                      # normal CFR stream
    ("30000/1001", "30000/1001", "30000/1001"),
    ("90000/1", "30000/1001", "30000/1001"),       # phone VFR: r_frame_rate is the timebase, avg is real
    ("120/1", "2997/100", "2997/100"),             # VFR with a high peak rate
    ("240/1", "240/1", "60/1"),                    # high-speed capture: capped (TikTok/Shorts max 60)
    ("25/1", "0/0", "25/1"),                       # no average reported
    (None, None, "30/1"),
])
def test_output_fps_guards_vfr(r, avg, want):
    assert media.output_fps({"r_frame_rate": r, "avg_frame_rate": avg}) == want


@pytest.mark.parametrize("stream, want", [
    ({"color_space": "bt709", "height": 1080}, "bt709"),
    ({"color_space": "smpte170m", "height": 1080}, "bt601"),
    ({"color_space": "bt470bg", "height": 576}, "bt601"),
    ({"height": 1080}, "bt709"),                   # untagged HD: assume BT.709, not swscale's BT.601 default
    ({"color_space": "unknown", "height": 720}, "bt709"),
    ({"height": 480}, "bt601"),                    # untagged SD
])
def test_input_colour_matrix(stream, want):
    assert media.color_matrix(stream) == want


def test_panel_chain_sets_the_input_matrix():
    from clipforge.clip import Panel
    chain = graph._panel_chain("a", Panel(x=0, y=0, w=608, h=1080), 0.35, "b", in_matrix="bt601")
    assert "in_color_matrix=bt601" in chain and "out_color_matrix=bt709" in chain


@pytest.mark.parametrize("w, h", [(360, 640), (432, 540)])  # 9:16 phone clip, 4:5 portrait
def test_vertical_source_reframes_inside_the_frame(tmp_path, cfg, w, h):
    import subprocess
    import numpy as np
    from clipforge.clip import ClipPlan, Segment, load_framings, save_clips
    from clipforge.stages import reframe
    from tests.helpers_clips import make_job, make_transcript, write_job_inputs
    from tests.test_reframe_stage import FakeDetector
    src = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size={w}x{h}:rate=30:duration=3", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    job = make_job(cfg, tmp_path)
    write_job_inputs(job, make_transcript([(0.6, ["a", "b", "c", "d"])], duration=3.0), [], duration=3.0,
                     source_path=str(src))
    srcj = job.stage_dir("ingest") / "source.json"
    srcj.write_text(json.dumps(json.loads(srcj.read_text()) | {"width": w, "height": h}))
    np.savez_compressed(job.stage_dir("mine") / "signals.npz", scene_cuts=np.array([]))
    job.stage_dir("hook").mkdir(parents=True)
    save_clips(job.stage_dir("hook") / "clips.json", [ClipPlan(
        n=1, title="t", score=90, category="funny", start=0.2, end=2.8, segments=[Segment(s=0.2, e=2.8)])])
    out = job.stage_dir("reframe")
    out.mkdir(parents=True)
    reframe.run(job, out, detector=FakeDetector())
    fr = load_framings(out / "framing.json")[0]
    for shot in fr.shots:
        assert sum(p.out_h for p in shot.panels) == 1920
        for p in shot.panels:
            assert p.x >= 0 and p.y >= 0 and p.x + p.w <= w and p.y + p.h <= h, (shot.layout, p)
            assert abs(p.w / p.h - 1080 / p.out_h) < 0.02  # no stretching
