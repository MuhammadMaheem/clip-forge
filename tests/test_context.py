import json

import pytest

from clipforge.clip import load_clips
from clipforge.stages import context
from tests.helpers_clips import candidate, make_job, make_transcript, talky_transcript, write_job_inputs


class FakeLlm:
    """Answers every context request with the queued answers, in key order."""

    def __init__(self, answers: dict[str, dict]):
        self.answers, self.users = answers, []

    def complete_many(self, reqs):
        out = {}
        for r in reqs:
            self.users.append(r.user)
            model = r.schema.model_validate(self.answers[r.key])
            if r.check:
                r.check(model)
            out[r.key] = model
        return out


def test_snap_never_mid_word():
    tr = make_transcript([(10.0, ["one", "two", "three"]), (12.0, ["four", "five", "six"])])
    s, e = context.snap_bounds(tr, 12.4, 11.0 + 0.2)  # start mid "four"/"five", end mid "three"
    assert s == pytest.approx(12.0 - 0.12)
    assert e >= tr.sentences[0].e  # end snapped to a sentence end, never inside a word
    for w in tr.words:
        assert not (w.s < s < w.e) and not (w.s < e < w.e)


def test_context_extend_bounded():
    chk = context.answer_check(cand_start=100.0, cand_end=170.0, duration=600.0)
    with pytest.raises(ValueError, match="R4.1"):
        chk(context.ContextAnswer(verdict="extend", new_start=70.0, payoff_end=168.0, reason="x"))
    with pytest.raises(ValueError, match="R4.1"):
        context.answer_check(10.0, 80.0, 600.0)(
            context.ContextAnswer(verdict="extend", new_start=-1.0, payoff_end=79.0, reason="x"))
    chk(context.ContextAnswer(verdict="extend", new_start=85.0, payoff_end=168.0, reason="ok"))


def test_overlay_max_8_words():
    with pytest.raises(ValueError):
        context.ContextAnswer(verdict="overlay", overlay="one two three four five six seven eight nine",
                              payoff_end=10, reason="x")


def test_context_stage_with_fake_agent(tmp_path, cfg):
    job = make_job(cfg, tmp_path)
    tr = talky_transcript()
    write_job_inputs(job, tr, [candidate(100, 170, score=90, title="Keep me"),
                               candidate(300, 370, score=80, title="Drop me")])
    fake = FakeLlm({
        "clip_100.0": {"verdict": "keep", "payoff_end": 167.5, "reason": "clear"},
        "clip_300.0": {"verdict": "reject", "payoff_end": 360, "reason": "inside joke"},
    })
    out = job.stage_dir("context")
    out.mkdir(parents=True)
    art = context.run(job, out, client=fake)
    clips = load_clips(out / "clips.json")
    assert [c.title for c in clips] == ["Keep me"] and art["kept"] == 1
    assert clips[0].end <= 167.5 + 1.5  # R4.3 end on the payoff
    assert clips[0].segments[0].s == clips[0].start
    rej = json.loads((out / "rejected.json").read_text())
    assert rej[0]["title"] == "Drop me" and rej[0]["reason"].startswith("R4.1")
    assert "Lead-in" in fake.users[0]


def test_min_length_enforced(tmp_path, cfg):
    cfg = cfg.model_copy(update={"clips": cfg.clips.model_copy(update={"min_seconds": 60})})
    job = make_job(cfg, tmp_path)
    write_job_inputs(job, talky_transcript(), [candidate(100, 170)])
    fake = FakeLlm({"clip_100.0": {"verdict": "keep", "payoff_end": 130.0, "reason": "short payoff"}})
    out = job.stage_dir("context")
    out.mkdir(parents=True)
    context.run(job, out, client=fake)
    assert load_clips(out / "clips.json") == []
    assert json.loads((out / "rejected.json").read_text())[0]["reason"].startswith("R4.6")
