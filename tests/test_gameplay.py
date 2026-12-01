"""Gameplay montage mode: signals, moment bounds, compile, crosshair crop, look matching, merge.

Everything here is synthetic (lavfi colour clips and hand-made curves): no footage is stored in the repo.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipforge import stages  # noqa: F401  (registers stages)
from clipforge.clip import ClipFraming, ClipPlan, Panel, Segment, Shot
from clipforge.config import Config, Gameplay
from clipforge.mining import gameplay as gp
from clipforge.render import graph, match
from clipforge.runner import REGISTRY
from clipforge.stages import gameplay as stage

# Fingerprint inputs recorded from the code before montage mode existed: a podcast job finished back then
# must still be "done" now (a changed hash would re-run mining through QA and re-ask every agent answer).
LEGACY_SECTION_HASHES = {
    "campaign": "a899178e977af64e", "captions": "a899178e977af64e", "context": "d5db5caa5419fcd2",
    "covers": "c8dd63355f60a7a1", "hook": "2e463071b96d45cc", "ingest": "5e00c6227d0e2de0",
    "mine": "776a4f6ae7bd0698", "package": "943313aa5dd33431", "render": "9b15912a37ab0eba",
    "qa": "09e8426a3a5f886e", "reframe": "24d0cb2bf95eb2a6", "transcribe": "e8aeb60b6ccc7820",
}


def test_existing_jobs_keep_their_fingerprints():
    cfg = Config()
    got = {n: cfg.section_hash(*s.config_sections) for n, s in REGISTRY.stages.items() if s.config_sections}
    assert got == LEGACY_SECTION_HASHES


def test_montage_mode_changes_the_gameplay_stage_hashes_only_when_on():
    off, on = Config(), Config(gameplay=Gameplay(enabled=True))
    for name in ("transcribe", "mine", "context", "hook", "reframe", "render"):
        sections = REGISTRY.stages[name].config_sections
        assert "gameplay" in sections
        assert off.section_hash(*sections) != on.section_hash(*sections)
    for name in ("ingest", "qa", "package"):  # not gameplay-aware: untouched
        sections = REGISTRY.stages[name].config_sections
        assert off.section_hash(*sections) == on.section_hash(*sections)


def test_graph_without_match_has_no_grade_or_gain():
    clip = ClipPlan(n=1, title="t", score=70, category="x", start=0, end=20,
                    segments=[Segment(s=0, e=10), Segment(s=30, e=40)])
    fr = ClipFraming(n=1, src_w=1920, src_h=1080,
                     shots=[Shot(t0=0, t1=20, layout="screen_focus", panels=[Panel(x=656, y=0, w=608, h=1080)])])
    cmd = " ".join(graph.build_cmd(Path("/x/a.mp4"), clip, fr, None, "60/1", Path("/x/o.mp4"), Config().render, None))
    assert "eq=" not in cmd and "volume=" not in cmd
    m = {0: {"grade": "eq=brightness=0.05", "gain_db": 3.0}, 1: {"grade": "", "gain_db": 0.0}}
    cmd = " ".join(graph.build_cmd(Path("/x/a.mp4"), clip, fr, None, "60/1", Path("/x/o.mp4"), Config().render, None,
                                   match=m))
    assert cmd.count("eq=brightness=0.05") == 1 and "volume=3dB" in cmd and cmd.count("volume=") == 1


# -- signals ------------------------------------------------------------------------------------
def test_is_cut_needs_a_palette_change_unless_enormous():
    assert gp.is_cut(40, 0.2)
    assert not gp.is_cut(40, 0.9)  # fast turn: lots of grey change, same palette
    assert gp.is_cut(80, 0.95)


def _clip(path: Path, spec: str, d: float) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", spec, "-t", str(d),
                    "-pix_fmt", "yuv420p", str(path)], check=True)


def test_video_signals_find_the_hard_cut_and_mask_it_from_motion(tmp_path):
    a, b, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "ab.mp4"
    _clip(a, "color=c=red:s=320x180:r=30", 2)
    _clip(b, "color=c=blue:s=320x180:r=30", 2)
    lst = tmp_path / "l.txt"
    lst.write_text(f"file '{a}'\nfile '{b}'\n")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(out)], check=True)
    sig = gp.video_signals(out, 4.0)
    assert len(sig.cuts) == 1 and abs(sig.cuts[0] - 2.0) <= 0.3
    assert float(sig.motion.max()) < 1.0  # the cut frame is not "motion"


def test_moment_bounds_follow_cuts_in_stringouts_and_the_peak_in_raw_footage():
    assert gp.moment_bounds(50, [44.0, 58.0], 300, 5, 22) == (44.0, 57.95)  # the shot around the peak
    s, e = gp.moment_bounds(100, [], 300, 5, 22)  # raw footage
    assert (s, e) == (94.0, 104.0)
    s, e = gp.moment_bounds(100, [99.0, 101.0], 300, 5, 22)  # tiny shot: grown to the minimum
    assert e - s >= 5
    s, e = gp.moment_bounds(2, [], 300, 5, 22)
    assert s == 0.0 and e - s >= 5


def test_pick_hotspots_keeps_a_gap_and_orders_by_action():
    n = 120
    action = np.zeros(n)
    for t, v in ((20, 0.9), (24, 0.95), (70, 0.8)):
        action[t] = v
    flat = np.ones(n) * 0.5
    hs = gp.pick_hotspots(action, flat, flat, flat, [], n, gap=8, lo=5, hi=22)
    assert [h.t for h in hs] == [24.0, 70.0]  # 20 s is inside the gap of the stronger 24 s peak


def test_action_curve_is_normalised_and_robust_to_short_inputs():
    x = gp.action_curve(np.array([0, 5, 0, 0.0]), np.array([0, 1, 0.0]), np.zeros(6))
    assert x.size == 6 and 0 <= x.min() and x.max() <= 1


# -- compile ------------------------------------------------------------------------------------
def _pool(n: int = 14, length: float = 8.0) -> list[dict]:
    return [{"start": 20.0 * i, "end": 20.0 * i + length, "title": f"m{i}", "score": 50 + i, "category": "clutch",
             "payoff": "kill"} for i in range(n)]


def test_pick_montages_fills_to_the_limit_best_first():
    g = Gameplay(enabled=True, montage_min=60, montage_max=90, max_montages=3)
    ms = pick_all = stage.pick_montages(_pool(), g)
    assert len(ms) >= 1
    first = sum(m["end"] - m["start"] for m in ms[0])
    assert first <= 90 - stage.COLD_OPEN_S and first >= 60
    assert max(m["score"] for m in ms[0]) == 63  # the best moment is in the first montage
    assert not {m["title"] for m in ms[0]} & {m["title"] for m in ms[1]} if len(ms) > 1 else True
    assert pick_all


def test_build_up_order_puts_the_best_moment_last_and_a_cold_open_first():
    g = Gameplay(enabled=True)
    plans = stage.compile_montages(_pool(10), g, "60/1")
    segs = plans[0].segments
    assert segs[0].kind == "cold_open" and plans[0].hook_type == "cold_open"
    assert all(s.kind == "body" for s in segs[1:])
    body = [s for s in segs if s.kind == "body"]
    starts = [s.s for s in body]
    assert starts[-1] == max(starts)  # best (highest index) moment last
    best = body[-1]
    cold = segs[0]
    assert best.s <= cold.s and cold.e <= best.e  # the flash comes from the best moment
    assert 1.5 <= cold.e - cold.s <= 2.0


def test_chronological_order_and_no_cold_open():
    g = Gameplay(enabled=True, order="chronological", cold_open=False)
    plans = stage.compile_montages(_pool(10), g, "60/1")
    starts = [s.s for s in plans[0].segments]
    assert starts == sorted(starts) and plans[0].hook_type == "text_led"


def test_a_short_pool_is_flagged_not_hidden():
    g = Gameplay(enabled=True)
    plans = stage.compile_montages(_pool(3), g, "60/1")
    assert any(f.startswith("short:") for f in plans[0].flags)


# -- framing ------------------------------------------------------------------------------------
@pytest.mark.parametrize("w,h,expect_w", [(1920, 1080, 606), (1280, 720, 404), (3840, 2160, 1214), (1080, 1920, 1080)])
def test_crosshair_panel_is_a_full_height_9_16_column(w, h, expect_w):
    p = stage.crosshair_panel(w, h)
    assert p.h == h and p.w == expect_w and p.w % 2 == 0 and p.x % 2 == 0
    assert abs((p.x + p.w / 2) - w / 2) <= 2  # centred on the crosshair column


def test_focus_x_moves_the_crop_but_never_off_frame():
    p = stage.crosshair_panel(1920, 1080, 0.8)
    assert 0 <= p.x and p.x + p.w <= 1920 and p.x > 656


# -- look matching ------------------------------------------------------------------------------
def test_plan_match_nudges_toward_the_median_within_limits():
    stats = [{"y": 100, "sat": 80, "lufs": -20}, {"y": 100, "sat": 80, "lufs": -20},
             {"y": 140, "sat": 40, "lufs": -35}]
    plan = match.plan_match(stats)
    assert plan[0] == {"grade": "", "gain_db": 0.0}
    assert "brightness=-0.100" in plan[2]["grade"]  # darker by 40/255 = 0.157, capped at 0.10
    assert "saturation=1.250" in plan[2]["grade"]  # 80/40 capped at 1.25
    assert plan[2]["gain_db"] == 9.0  # 15 dB louder wanted, capped at 9


def test_plan_match_survives_missing_measurements():
    plan = match.plan_match([{"y": None, "sat": None, "lufs": None}, {"y": 90, "sat": 50, "lufs": -18}])
    assert plan[0] == {"grade": "", "gain_db": 0.0}


def test_measure_segment_reads_luma_and_loudness(tmp_path):
    src = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "3", "-pix_fmt", "yuv420p",
                    str(src)], check=True)
    m = match.measure_segment(src, 0.5, 2.5, tmp_path)
    assert 100 < m["y"] < 140 and m["lufs"] is not None and m["lufs"] < 0
    assert match.measure_segment(src, 0.5, 2.5, tmp_path) == m  # cached


# -- merge --------------------------------------------------------------------------------------
def test_master_canvas_follows_the_tallest_input_up_to_the_cap():
    from clipforge import merge
    assert merge.master_dims([720, 1080], 1080) == (1920, 1080)
    assert merge.master_dims([2160, 720], 1080) == (1920, 1080)
    assert merge.master_dims([720], 1440) == (1280, 720)


def test_merge_pads_silent_clips_and_normalises_every_input():
    from clipforge import merge
    cmd = merge.build_cmd([Path("a.mp4"), Path("b.mp4")], [True, False], [5.0, 4.0], 1920, 1080, 60, Path("o.mp4"))
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "anullsrc" in " ".join(cmd) and fc.count("fps=60") == 2 and "concat=n=2:v=1:a=1" in fc
    assert "[2:a]aresample" in fc  # the silent clip takes its audio from the generated input, not input 1


def test_empty_transcript_means_no_speech_downstream():
    from clipforge.stages.qa import check_first_word
    tr = stage.empty_transcript(120.0)
    assert tr.words == [] and tr.sentences == []
    clip = ClipPlan(n=1, title="t", score=1, category="x", start=0, end=10, segments=[Segment(s=0, e=10)],
                    hook_type="text_led")
    assert check_first_word(clip, tr.words)["ok"]


def test_montage_audio_ends_in_a_peak_limiter_only_when_asked():
    clip = ClipPlan(n=1, title="t", score=70, category="x", start=0, end=10, segments=[Segment(s=0, e=10)])
    fr = ClipFraming(n=1, src_w=1920, src_h=1080,
                     shots=[Shot(t0=0, t1=10, layout="screen_focus", panels=[Panel(x=656, y=0, w=608, h=1080)])])
    args = (Path("/x/a.mp4"), clip, fr, None, "60/1", Path("/x/o.mp4"), Config().render, None)
    assert "alimiter" not in " ".join(graph.build_cmd(*args))
    assert "alimiter=limit=0.68" in " ".join(graph.build_cmd(*args, limiter=True))


def test_keyframe_scan_finds_the_cut_without_decoding_every_frame(tmp_path):
    a, b, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "ab.mp4"
    for p, col in ((a, "red"), (b, "blue")):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={col}:s=320x180:r=30",
                        "-t", "4", "-pix_fmt", "yuv420p", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
                        str(p)], check=True)
    lst = tmp_path / "l.txt"
    lst.write_text(f"file '{a}'\nfile '{b}'\n")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(out)], check=True)
    kts = gp.keyframe_times(out)
    assert 6 <= len(kts) <= 9 and kts == sorted(kts)
    sig = gp.video_signals(out, 8.0, "keyframes")
    assert len(sig.cuts) == 1 and abs(sig.cuts[0] - 4.0) <= 1.1
    assert gp.video_signals(out, 8.0, "auto").cuts == sig.cuts  # dense-enough GOP: auto picks keyframes
