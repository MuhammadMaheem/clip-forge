import json
import subprocess
from pathlib import Path

import pytest

from clipforge.clip import ClipFraming, ClipPlan, Panel, Segment, Shot
from clipforge.config import Render, Subtitles
from clipforge.render import graph
from clipforge.render.ass import build as build_ass

CLIP = ClipPlan(n=1, title="t", score=90, category="funny", start=0, end=6, hook_text="Watch what happens next",
                segments=[Segment(s=4.0, e=5.0, kind="cold_open"), Segment(s=0.0, e=3.0), Segment(s=3.5, e=6.0)])
SINGLE = Panel(x=656, y=0, w=608, h=1080)
SPLIT = [Panel(x=100, y=100, w=800, h=710, out_y=0, out_h=960), Panel(x=1000, y=100, w=800, h=710, out_y=960,
                                                                       out_h=960)]
FRAMING = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[
    Shot(t0=0, t1=1.0, layout="single_track", panels=[SINGLE]),
    Shot(t0=1.0, t1=3.0, layout="split_stack", panels=SPLIT),
    Shot(t0=3.0, t1=6.5, layout="single_track", panels=[SINGLE])])
LN = {"input_i": "-20.1", "input_tp": "-3.0", "input_lra": "4.0", "input_thresh": "-30.5", "target_offset": "0.2"}


def _cmd(**kw):
    return graph.build_cmd(Path("/src/a b.webm"), CLIP, FRAMING, "clip_01.ass", "30/1", Path("out.mp4"), Render(),
                           loudnorm=kw.get("loudnorm", LN))


def test_render_cmd_uses_input_seek():
    cmd = _cmd()
    idx = [i for i, a in enumerate(cmd) if a == "-i"]
    assert len(idx) == 3
    for i in idx:
        assert cmd[i - 4] == "-ss" and cmd[i - 2] == "-t"  # -ss/-t BEFORE -i: fast seek into long streams
    assert "-ss" not in cmd[idx[-1]:]


def test_render_cmd_encoder_settings():
    cmd = " ".join(_cmd())
    for flag in ("-c:v libx264", "-profile:v high", "-preset slow", "-crf 17", "-maxrate 12M", "-bufsize 24M",
                 "-pix_fmt yuv420p", "-colorspace bt709", "-c:a aac", "-b:a 192k", "-ar 48000",
                 "-movflags +faststart"):
        assert flag in cmd


def test_render_cmd_split_stack_vstack():
    fc = _cmd()[_cmd().index("-filter_complex") + 1]
    assert "vstack=inputs=2" in fc
    assert "scale=1080:960:flags=lanczos" in fc and "scale=1080:1920:flags=lanczos" in fc
    assert "cas=0.35" in fc and "ass=clip_01.ass:fontsdir=fonts" in fc


def test_render_cmd_audio_fades_and_loudnorm():
    fc = _cmd()[_cmd().index("-filter_complex") + 1]
    assert fc.count("afade=t=in") == 3 and fc.count("afade=t=out") == 3
    assert "loudnorm=I=-14:TP=-1:LRA=11:measured_I=-20.1" in fc
    assert "aresample=48000" in fc


def test_pieces_cover_output_timeline():
    pieces = graph.pieces(CLIP, FRAMING)
    assert sum(p.end - p.start for p in pieces) == pytest.approx(CLIP.duration)
    assert [p.seg for p in pieces] == [0, 1, 1, 2]


@pytest.fixture(scope="module")
def src_1080(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("media") / "src 1080.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=1920x1080:rate=30:duration=6", "-f", "lavfi", "-i", "sine=frequency=330:duration=6",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "60", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(path)], check=True)
    return path


def test_render_small_clip(tmp_path, src_1080):
    from clipforge.stages.render import render_clip
    out = tmp_path / "clip_01.mp4"
    info = render_clip(src_1080, CLIP, FRAMING, build_ass(CLIP, [], FRAMING, Subtitles(), subtitles=False), "30/1",
                       out, Render(preset="ultrafast"), tmp_path)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                       "stream=width,height,codec_name,r_frame_rate:format=duration", "-of", "json",
                                       str(out)], capture_output=True, text=True, check=True).stdout)
    v = next(s for s in probe["streams"] if s["codec_name"] == "h264")
    assert (v["width"], v["height"], v["r_frame_rate"]) == (1080, 1920, "30/1")
    assert abs(float(probe["format"]["duration"]) - CLIP.duration) <= 0.1
    assert info["loudnorm"]["input_i"]


def test_render_accepts_relative_source_path(tmp_path, src_1080, monkeypatch):
    from clipforge.stages.render import render_clip
    monkeypatch.chdir(src_1080.parent)
    clip = CLIP.model_copy(update={"segments": [Segment(s=0.0, e=1.0)], "hook_text": ""})
    framing = FRAMING.model_copy(update={"shots": [Shot(t0=0, t1=1.0, layout="single_track", panels=[SINGLE])]})
    info = render_clip(Path(src_1080.name), clip, framing, None, "30/1", tmp_path / "o.mp4",
                       Render(preset="ultrafast"), tmp_path / "w")
    assert info["duration_s"] == pytest.approx(1.0, abs=0.1)


def test_snap_segments_to_frame_grid():
    from clipforge.clip import snap_to_frames
    c = CLIP.model_copy(update={"segments": [Segment(s=10.013, e=11.383), Segment(s=12.0, e=14.111)]})
    snapped = snap_to_frames(c, "24000/1001")
    fr = 24000 / 1001
    for g in snapped.segments:
        assert abs(g.s * fr - round(g.s * fr)) < 1e-3 and abs(g.e * fr - round(g.e * fr)) < 1e-3


@pytest.fixture(scope="module")
def src_ntsc(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("media") / "ntsc.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=24000/1001:duration=8", "-f", "lavfi", "-i",
                    "sine=frequency=330:duration=8", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def test_av_stay_in_sync_across_many_jump_cuts(tmp_path, src_ntsc):
    from clipforge.stages.render import render_clip
    segs = [Segment(s=0.1, e=1.47), Segment(s=1.9, e=4.01), Segment(s=4.4, e=5.33), Segment(s=5.6, e=6.77),
            Segment(s=7.0, e=7.81)]
    clip = CLIP.model_copy(update={"segments": segs, "hook_text": ""})
    framing = ClipFraming(n=1, src_w=640, src_h=360, shots=[Shot(t0=0, t1=clip.duration, layout="single_track",
                                                                 panels=[Panel(x=220, y=0, w=202, h=360)])])
    out = tmp_path / "sync.mp4"
    render_clip(src_ntsc, clip, framing, None, "24000/1001", out, Render(preset="ultrafast"), tmp_path / "w")
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of",
                                   "json", str(out)], capture_output=True, text=True, check=True).stdout)
    d = {s["codec_type"]: float(s["duration"]) for s in p["streams"]}
    assert abs(d["video"] - d["audio"]) <= 1001 / 24000 + 0.025  # within one frame (+ AAC priming slack)


def test_every_segment_is_cut_on_the_frame_grid_for_video_and_audio():
    import re
    segs = [Segment(s=0.1, e=1.47), Segment(s=1.9, e=4.01), Segment(s=4.4, e=5.33)]
    clip = CLIP.model_copy(update={"segments": segs, "hook_text": ""})
    framing = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[Shot(t0=0, t1=clip.duration, layout="single_track",
                                                                   panels=[SINGLE])])
    cmd = graph.build_cmd(Path("/s.mp4"), clip, framing, None, "24000/1001", Path("o.mp4"), Render(), LN)
    fc = cmd[cmd.index("-filter_complex") + 1]
    fr = 24000 / 1001
    seeks = [float(cmd[i + 1]) for i, a in enumerate(cmd) if a == "-ss"]
    lens = [float(x) for x in re.findall(r"atrim=0:([\d.]+)", fc)]
    vends = [float(x) for x in re.findall(r"trim=start=0\.0+:end=([\d.]+)", fc)]
    assert vends
    for v in seeks + lens + vends:
        assert abs(v * fr - round(v * fr)) < 1e-3, v  # frame-exact: no video/audio drift at jump cuts
    assert lens == vends


def test_render_is_cached_per_clip(tmp_path, src_1080, monkeypatch):
    from clipforge.stages import render as render_stage
    clip = CLIP.model_copy(update={"segments": [Segment(s=0.0, e=1.0)], "hook_text": ""})
    framing = FRAMING.model_copy(update={"shots": [Shot(t0=0, t1=1.0, layout="single_track", panels=[SINGLE])]})
    cache = tmp_path / "cache"
    render_stage.render_clip(src_1080, clip, framing, None, "30/1", tmp_path / "a.mp4", Render(preset="ultrafast"),
                             tmp_path / "w", cache=cache)
    calls = []
    real = render_stage.subprocess.run
    monkeypatch.setattr(render_stage.subprocess, "run",
                        lambda cmd, **kw: (calls.append(cmd[0] if cmd[0] != "ffprobe" else None), real(cmd, **kw))[1])
    render_stage.render_clip(src_1080, clip, framing, None, "30/1", tmp_path / "b.mp4", Render(preset="ultrafast"),
                             tmp_path / "w", cache=cache)
    assert "ffmpeg" not in calls and (tmp_path / "b.mp4").exists()  # crash-resume: no re-encode


def test_filter_numbers_never_use_exponent_notation():
    framing = FRAMING.model_copy(update={"shots": [
        Shot(t0=0, t1=1.000016, layout="single_track", panels=[SINGLE]),
        Shot(t0=1.000016, t1=6.5, layout="single_track", panels=[SINGLE])]})
    cmd = graph.build_cmd(Path("/s.mp4"), CLIP, framing, None, "30/1", Path("o.mp4"), Render(), LN)
    import re
    assert not re.search(r"\d[eE]-\d", cmd[cmd.index("-filter_complex") + 1])


def test_no_audio_drift_from_resampling_across_many_cuts(tmp_path, src_ntsc):
    # src_ntsc audio is 44.1 kHz: resampling after each per-segment trim used to add a few ms per cut
    from clipforge.stages.render import render_clip
    segs = [Segment(s=0.05 + i * 0.5, e=0.05 + i * 0.5 + 0.37) for i in range(15)]
    clip = CLIP.model_copy(update={"segments": segs, "hook_text": ""})
    framing = ClipFraming(n=1, src_w=640, src_h=360, shots=[Shot(t0=0, t1=99, layout="single_track",
                                                                 panels=[Panel(x=220, y=0, w=202, h=360)])])
    out = tmp_path / "drift.mp4"
    render_clip(src_ntsc, clip, framing, None, "24000/1001", out, Render(preset="ultrafast"), tmp_path / "w")
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                                   "stream=codec_type,duration,nb_read_packets", "-of", "json", str(out)],
                                  capture_output=True, text=True, check=True).stdout)
    by = {s["codec_type"]: s for s in p["streams"]}
    # count frames: ffmpeg 7.1 leaves the last frame's duration out of the header, no picture is missing
    video, audio = int(by["video"]["nb_read_packets"]) * 1001 / 24000, float(by["audio"]["duration"])
    assert int(by["video"]["nb_read_packets"]) == 135
    assert abs(audio - video) <= 0.0215 + 1e-3, (audio, video)  # within one AAC frame


def test_a_silent_clip_still_renders(tmp_path):
    # loudness of silence is -inf, which ffmpeg's loudnorm refuses as a measured value
    from clipforge.stages.render import render_clip
    src = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=30:duration=3", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(src)], check=True)
    clip = CLIP.model_copy(update={"segments": [Segment(s=0.5, e=2.5)], "hook_text": ""})
    framing = ClipFraming(n=1, src_w=640, src_h=360, shots=[Shot(t0=0, t1=99, layout="single_track",
                                                                 panels=[Panel(x=220, y=0, w=202, h=360)])])
    info = render_clip(src, clip, framing, None, "30/1", tmp_path / "o.mp4", Render(preset="ultrafast"), tmp_path / "w")
    assert info["duration_s"] == pytest.approx(2.0, abs=0.05)


def test_facecam_panel_gets_denoise_and_stronger_sharpening():
    game = Panel(x=400, y=0, w=884, h=1080, out_y=0, out_h=1320)
    cam = Panel(x=0, y=436, w=388, h=214, out_y=1320, out_h=600, enhance=True)
    framing = FRAMING.model_copy(update={"shots": [Shot(t0=0, t1=6.5, layout="gameplay_facecam", panels=[game, cam])]})
    fc = graph.build_cmd(Path("/s.mp4"), CLIP, framing, None, "30/1", Path("o.mp4"), Render(), LN)
    fc = fc[fc.index("-filter_complex") + 1]
    cam_chain = next(part for part in fc.split(";") if "crop=388:214" in part)
    game_chain = next(part for part in fc.split(";") if "crop=884:1080" in part)
    assert "hqdn3d" in cam_chain and "cas=0.6" in cam_chain
    assert "hqdn3d" not in game_chain and "cas=0.35" in game_chain
