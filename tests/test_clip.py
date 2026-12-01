from pathlib import Path

from clipforge.clip import ClipFraming, ClipPlan, Panel, Segment, Shot, load_clips, out_to_src, save_clips
from clipforge.config import load_config


def _clip() -> ClipPlan:
    return ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=9, segments=[
        Segment(s=10, e=12, kind="cold_open"), Segment(s=0, e=5), Segment(s=6, e=9)])


def test_out_to_src_maps_through_gaps():
    from clipforge.clip import src_to_out
    c = _clip()
    assert c.duration == 10
    assert out_to_src(c, 1) == 11
    assert out_to_src(c, 3) == 1
    assert out_to_src(c, 7.5) == 6.5
    assert src_to_out(c, 5.5) is None
    assert src_to_out(c, 1) == 3  # body copy wins over nothing; cold open only covers 10-12
    assert src_to_out(c, 11, prefer="body") is None  # 11 s is only inside the cold open


def test_roundtrip_json(tmp_path: Path):
    c = _clip()
    save_clips(tmp_path / "clips.json", [c])
    assert load_clips(tmp_path / "clips.json") == [c]


def test_framing_model():
    f = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[
        Shot(t0=0, t1=2, layout="split_stack",
             panels=[Panel(x=0, y=0, w=960, h=852, out_y=0, out_h=960),
                     Panel(x=960, y=0, w=960, h=852, out_y=960, out_h=960)])])
    assert f.shots[0].panels[1].out_y == 960


def test_owner_clip_defaults_in_repo_config():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    assert cfg.clips.min_seconds == 60 and cfg.clips.story_max_seconds == 120
    assert cfg.render.crf == 17 and cfg.render.preset == "slow"
    assert cfg.subtitles.size == 92 and cfg.subtitles.font == "Montserrat ExtraBold"
    assert cfg.ingest.max_height == 2160
