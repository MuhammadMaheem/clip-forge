import json
import stat
import subprocess
from pathlib import Path

import pytest

from clipforge.clip import Panel, Segment
from clipforge.config import Render
from clipforge.render import facecam_ai

STUB = """#!/bin/sh
# stand-in for realesrgan-ncnn-vulkan: -i IN -o OUT ... ; upscales each png 3x (or paints it black)
while [ $# -gt 0 ]; do case "$1" in -i) IN="$2"; shift;; -o) OUT="$2"; shift;; esac; shift; done
echo call >> "$(dirname "$0")/calls.log"
for f in "$IN"/*.png; do
  ffmpeg -nostdin -loglevel error -y -i "$f" -vf "scale=iw*3:ih*3{extra}" "$OUT/$(basename "$f")"
done
"""


def _stub(tmp_path: Path, black: bool = False) -> Path:
    tool = tmp_path / "tool" / "realesrgan-ncnn-vulkan"
    tool.parent.mkdir()
    tool.write_text(STUB.replace("{extra}", ",drawbox=c=black:t=fill" if black else ""))
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    return tool


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_ai_panel_video_is_3x_and_cached(tmp_path, tiny_video):
    tool = _stub(tmp_path)
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(tool))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    out = facecam_ai.ai_panel_video(tiny_video, Segment(s=0.5, e=1.5), panel, tmp_path / "cache", cfg)
    assert out is not None
    p = _probe(out)
    assert (p["streams"][0]["width"], p["streams"][0]["height"]) == (300, 180)
    assert abs(float(p["format"]["duration"]) - 1.0) <= 0.1
    again = facecam_ai.ai_panel_video(tiny_video, Segment(s=0.5, e=1.5), panel, tmp_path / "cache", cfg)
    assert again == out and (tool.parent / "calls.log").read_text().count("call") == 1  # cached: no re-run


def test_black_gpu_output_falls_back(tmp_path, tiny_video):
    # the Radeon R5 M465 (RADV ICELAND) returns all-black frames for some models: never ship that
    tool = _stub(tmp_path, black=True)
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(tool))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    assert facecam_ai.ai_panel_video(tiny_video, Segment(s=0.5, e=1.5), panel, tmp_path / "c", cfg) is None


def test_missing_tool_is_skipped(tmp_path, tiny_video):
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(tmp_path / "nope"))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    assert facecam_ai.ai_panel_video(tiny_video, Segment(s=0.5, e=1.5), panel, tmp_path / "c", cfg) is None


def test_enhanced_panel_blends_ai_upscale():
    from clipforge.clip import ClipFraming, ClipPlan, Shot
    from clipforge.render import graph
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=4, segments=[Segment(s=10, e=14)])
    game = Panel(x=400, y=0, w=884, h=1080, out_y=0, out_h=1320)
    cam = Panel(x=0, y=436, w=388, h=214, out_y=1320, out_h=600, enhance=True)
    framing = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[Shot(t0=0, t1=4, layout="gameplay_facecam",
                                                                   panels=[game, cam])])
    ai = {(0, (0, 436, 388, 214)): Path("/cache/ai0.mp4")}
    cmd = graph.build_cmd(Path("/s.mp4"), clip, framing, None, "60/1", Path("o.mp4"), Render(), None, ai_inputs=ai)
    assert cmd.count("-i") == 2 and cmd[cmd.index("/cache/ai0.mp4") - 1] == "-i"
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "[1:v]" in fc and "blend=all_expr=" in fc
    game_chain = next(part for part in fc.split(";") if "crop=884:1080" in part)
    assert "blend" not in game_chain


@pytest.mark.parametrize("weight", [0.6])
def test_blend_weight_from_config(weight):
    assert Render().facecam_ai_blend == weight


def test_render_clip_uses_ai_facecam(tmp_path):
    from clipforge.clip import ClipFraming, ClipPlan, Shot
    from clipforge.stages.render import render_clip
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=1920x1080:rate=30:duration=3", "-f", "lavfi", "-i", "sine=duration=3",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    tool = _stub(tmp_path)
    cfg = Render(preset="ultrafast", facecam_ai=True, facecam_ai_tool=str(tool))
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=2, segments=[Segment(s=0.5, e=2.5)])
    framing = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[Shot(t0=0, t1=2, layout="gameplay_facecam", panels=[
        Panel(x=400, y=0, w=884, h=1080, out_y=0, out_h=1320),
        Panel(x=0, y=436, w=388, h=214, out_y=1320, out_h=600, enhance=True)])])
    info = render_clip(src, clip, framing, None, "30/1", tmp_path / "o.mp4", cfg, tmp_path / "w", cache=tmp_path / "rc")
    p = _probe(tmp_path / "o.mp4")
    assert (p["streams"][0]["width"], p["streams"][0]["height"]) == (1080, 1920)
    assert (tool.parent / "calls.log").exists() and info.get("facecam_ai") == 1


def test_fallback_reason_is_reported(tmp_path, tiny_video):
    tool = _stub(tmp_path, black=True)
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(tool))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    reasons: list[str] = []
    assert facecam_ai.ai_panel_video(tiny_video, Segment(s=0.5, e=1.5), panel, tmp_path / "c", cfg,
                                     errors=reasons) is None
    assert reasons and "black" in reasons[0]


def test_gpu_upscales_never_overlap(tmp_path, tiny_video):
    import threading
    tool = tmp_path / "tool" / "realesrgan-ncnn-vulkan"
    tool.parent.mkdir()
    log = tool.parent / "spans.log"
    tool.write_text(STUB.replace("{extra}", "").replace("echo call >>", f'echo "start $(date +%s.%N)" >> {log}; echo call >>')
                    .rstrip() + f'\necho "end $(date +%s.%N)" >> {log}\n')
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(tool))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    ts = [threading.Thread(target=facecam_ai.ai_panel_video,
                           args=(tiny_video, Segment(s=0.2 + i, e=1.2 + i), panel, tmp_path / "c", cfg)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ev = [line.split() for line in log.read_text().splitlines()]
    assert [e[0] for e in ev] == ["start", "end", "start", "end"]  # one GPU job at a time


def test_relative_cache_path_works(tmp_path, tiny_video, monkeypatch):
    # the pipeline passes work/_cache/... (relative) while the upscaler runs from its own folder
    tool = _stub(tmp_path)
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(tool))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    monkeypatch.chdir(tmp_path)
    errs: list[str] = []
    out = facecam_ai.ai_panel_video(tiny_video, Segment(s=0.5, e=1.5), panel, Path("rel/cache"), cfg, errors=errs)
    assert out is not None and out.is_absolute() and out.exists(), errs


CORRUPT_STUB = """#!/bin/sh
while [ $# -gt 0 ]; do case "$1" in -i) IN="$2"; shift;; -o) OUT="$2"; shift;; esac; shift; done
n=0
for f in "$IN"/*.png; do
  n=$((n+1))
  if [ $((n % {every})) -eq 0 ]; then
    ffmpeg -nostdin -loglevel error -y -i "$f" -vf "scale=iw*3:ih*3,negate" "$OUT/$(basename "$f")"
  else
    ffmpeg -nostdin -loglevel error -y -i "$f" -vf "scale=iw*3:ih*3" "$OUT/$(basename "$f")"
  fi
done
"""


def _corrupt_stub(tmp_path: Path, every: int) -> Path:
    tool = tmp_path / f"t{every}" / "realesrgan-ncnn-vulkan"
    tool.parent.mkdir()
    tool.write_text(CORRUPT_STUB.replace("{every}", str(every)))
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    return tool


def test_corrupt_gpu_frames_are_replaced(tmp_path, tiny_video):
    # 2026-11-24: the old GPUs garble some frames in long runs (green tint, shifted, black)
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(_corrupt_stub(tmp_path, every=10)))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    errs: list[str] = []
    out = facecam_ai.ai_panel_video(tiny_video, Segment(s=0.0, e=2.0), panel, tmp_path / "c", cfg, errors=errs)
    assert out is not None and errs and "replaced" in errs[0]
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(out))
    means = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        means.append(float(fr.mean()))
    assert max(means) - min(means) < 60  # no negated (corrupt) frame survived


def test_mostly_corrupt_output_falls_back(tmp_path, tiny_video):
    cfg = Render(facecam_ai=True, facecam_ai_tool=str(_corrupt_stub(tmp_path, every=2)))
    panel = Panel(x=0, y=0, w=100, h=60, out_y=1320, out_h=600, enhance=True)
    errs: list[str] = []
    assert facecam_ai.ai_panel_video(tiny_video, Segment(s=0.0, e=2.0), panel, tmp_path / "c", cfg, errors=errs) is None
    assert "corrupt" in errs[0]


@pytest.mark.parametrize("w, want", [(380, True), (388, True), (540, True), (718, False), (962, False)])
def test_ai_only_for_panels_that_need_a_big_upscale(w, want):
    # 2026-11-27: the FC 26 keyed-streamer cam crops (718-962 px wide, 1.1-1.5x) took 5.6 h of Real-ESRGAN
    # for 4 min of clips; time grows with the crop's pixels and lanczos is already sharp at < 2x (D-25).
    panel = Panel(x=0, y=0, w=w, h=int(w * 0.56), out_y=1152, out_h=768, enhance=True)
    assert facecam_ai.needs_ai(panel, Render()) is want


def test_render_skips_ai_for_a_large_cam_crop(tmp_path):
    from clipforge.clip import ClipFraming, ClipPlan, Shot
    from clipforge.stages.render import render_clip
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=1920x1080:rate=30:duration=3", "-f", "lavfi", "-i", "sine=duration=3",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    tool = _stub(tmp_path)
    cfg = Render(preset="ultrafast", facecam_ai=True, facecam_ai_tool=str(tool))
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=2, segments=[Segment(s=0.5, e=2.5)])
    framing = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[Shot(t0=0, t1=2, layout="gameplay_facecam", panels=[
        Panel(x=420, y=0, w=1012, h=1080, out_y=0, out_h=1152),
        Panel(x=600, y=500, w=810, h=576, out_y=1152, out_h=768, enhance=True)])])
    info = render_clip(src, clip, framing, None, "30/1", tmp_path / "o.mp4", cfg, tmp_path / "w", cache=tmp_path / "rc")
    assert not (tool.parent / "calls.log").exists() and not info.get("facecam_ai")
