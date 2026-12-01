import pytest

from clipforge.clip import ClipPlan, Segment, load_clips, save_clips
from clipforge.stages import hook
from tests.helpers_clips import make_job, make_transcript, talky_transcript, write_job_inputs
from tests.test_context import FakeLlm


def test_trim_preamble_drops_fillers():
    tr = make_transcript([(10.0, ["so", "uh", "anyway", "the", "bees", "are", "wild"])])
    s = hook.trim_preamble(tr.words, 9.5)
    first_kept = next(w for w in tr.words if w.w == "the")
    filler = next(w for w in tr.words if w.w == "anyway")
    assert 0 <= first_kept.s - s <= 0.1  # first word within 0.1 s (R2.2)
    assert s >= filler.e  # no filler audio leaks in


def test_dead_air_split_and_keep_comedic_pause():
    # words 0-1 | gap 0.6 | words | gap 0.8 (comedic) | words
    tr = make_transcript([(0.0, ["a", "b"]), (1.25, ["c", "d"]), (3.05, ["e", "f"])], gap=0.05)
    segs = hook.remove_dead_air(tr.words, 0.0, 3.7, keep=[2.5])
    assert len(segs) == 2
    assert segs[0].e == pytest.approx(0.65 + 0.08) and segs[1].s == pytest.approx(1.25 - 0.08)
    assert segs[-1].e == pytest.approx(3.7)


def _ans(**kw):
    base = {"variants": [
        {"type": "cold_open", "text": "He did not see it coming", "cold_open_start": 110.0, "cold_open_end": 112.5},
        {"type": "natural", "text": "Bees run a ruthless society"},
        {"type": "text_led", "text": "Male bees do literally nothing"}],
        "winner": 0, "comedic_pauses": []}
    return base | kw


def test_hook_check_rejects_spoiler_cold_open():
    chk = hook.answer_check(100.0, 170.0)
    bad = hook.HookAnswer.model_validate(_ans(variants=[
        {"type": "cold_open", "text": "x", "cold_open_start": 160.0, "cold_open_end": 162.0},
        {"type": "natural", "text": "y"}, {"type": "text_led", "text": "z"}]))
    with pytest.raises(ValueError, match="R2.5"):
        chk(bad)
    chk(hook.HookAnswer.model_validate(_ans()))


def test_hook_text_max_7_words():
    with pytest.raises(ValueError):
        hook.HookAnswer.model_validate(_ans(variants=[
            {"type": "cold_open", "text": "one two three four five six seven eight", "cold_open_start": 110,
             "cold_open_end": 112},
            {"type": "natural", "text": "y"}, {"type": "text_led", "text": "z"}]))


def test_edl_cold_open_first(tmp_path, cfg):
    job = make_job(cfg, tmp_path)
    write_job_inputs(job, talky_transcript(), [])
    job.stage_dir("context").mkdir(parents=True)
    save_clips(job.stage_dir("context") / "clips.json", [ClipPlan(
        n=1, title="t", score=90, category="funny", start=99.88, end=169.2, segments=[Segment(s=99.88, e=169.2)])])
    out = job.stage_dir("hook")
    out.mkdir(parents=True)
    hook.run(job, out, client=FakeLlm({"clip_01": _ans()}))
    c = load_clips(out / "clips.json")[0]
    assert c.segments[0].kind == "cold_open" and c.hook_type == "cold_open"
    assert c.segments[0].s <= 110.0 + 0.4 and c.segments[0].e >= 112.0
    assert all(g.kind == "body" for g in c.segments[1:])
    assert c.hook_text == "He did not see it coming" and len(c.hook_variants) == 3
    # first word of the body is within 0.5 s of the body start (R2.2)
    tr = talky_transcript()
    first = min(w.s for w in tr.words if w.s >= c.segments[1].s)
    assert first - c.segments[1].s <= 0.5


def test_hook_writes_a_frame_snapped_edl(tmp_path, cfg):
    job = make_job(cfg, tmp_path)
    write_job_inputs(job, talky_transcript(), [])  # source fps 30/1
    job.stage_dir("context").mkdir(parents=True)
    save_clips(job.stage_dir("context") / "clips.json", [ClipPlan(
        n=1, title="t", score=90, category="funny", start=99.88, end=169.2, segments=[Segment(s=99.88, e=169.2)])])
    out = job.stage_dir("hook")
    out.mkdir(parents=True)
    hook.run(job, out, client=FakeLlm({"clip_01": _ans()}))
    for g in load_clips(out / "clips.json")[0].segments:
        assert abs(g.s * 30 - round(g.s * 30)) < 1e-3 and abs(g.e * 30 - round(g.e * 30)) < 1e-3
