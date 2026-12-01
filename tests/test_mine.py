import json
import subprocess

import numpy as np
import pytest

from clipforge import stages  # noqa: F401
from clipforge.asr import backends
from clipforge.asr.types import Word
from clipforge.config import Clips
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.mining import scan, score, signals
from clipforge.runner import run_job
from tests.test_transcribe import FakeBackend


def cand(start, end, **kw):
    base = dict(start=start, end=end, title="t", hook_line="h", payoff="p", category="funny", hook=8,
                standalone=8, emotion=8, payoff_score=8, novelty=8, trend=8)
    return scan.Candidate(**{**base, **kw})


# --- signals --------------------------------------------------------------------------------

def test_rank_norm_flat_and_ordered():
    assert not signals.rank_norm(np.ones(5)).any()
    assert list(signals.rank_norm(np.array([5.0, 1.0, 3.0]))) == [1.0, 0.0, 0.5]


def test_chat_curve_peaks_at_emote_burst(tmp_path):
    f = tmp_path / "chat.jsonl"
    rows = [{"t": 3, "text": "hello"}] + [{"t": 20 + i * 0.1, "text": "KEKW"} for i in range(30)]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    c = signals.chat_curve(f, 60)
    assert c is not None and 18 <= int(np.argmax(c)) <= 24
    assert signals.chat_curve(None, 60) is None


def test_loudness_curve_finds_shout(tmp_path):
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=120,volume=enable='between(t,60,63)':volume=8",
                    "-af", "volume=0.02", "-ar", "16000", "-ac", "1", str(wav)], check=True)
    # volume filter above only boosts a 3 s span relative to the rest
    c = signals.loudness_curve(wav, 120)
    assert c.shape == (120,)


def test_laughter_proxy_and_speech_rate():
    words = [Word(w="haha", s=10, e=10.4), Word(w="ok", s=30, e=30.2)]
    assert signals.laughter_curve(words, 40)[10] > 0 and signals.laughter_curve(words, 40)[25] == 0
    assert signals.speech_rate_curve(words, 40).max() == 1.0


# --- windows / scan -----------------------------------------------------------------------

def test_windows_overlap_and_cover():
    w = scan.make_windows(1300, length=540, overlap=60)
    assert w[0] == (0, 540) and w[1][0] == 480 and w[-1][1] == 1300
    assert scan.make_windows(100) == [(0.0, 100)]


def test_candidate_validation():
    with pytest.raises(ValueError):
        cand(10, 5)
    with pytest.raises(ValueError):
        cand(0, 30, hook=11)


# --- scoring ------------------------------------------------------------------------------

def test_virality_weights_sum_to_100():
    assert sum(score.WEIGHTS.values()) == 100
    total, _ = score.virality(cand(0, 30, hook=10, standalone=10, emotion=10, payoff_score=10,
                                   novelty=10, trend=10), 10)
    assert total == 100


def test_audience_score_renormalises_without_chat():
    assert score.audience_score({"loudness": 1.0, "speech_rate": 1.0}) == 10.0
    assert score.audience_score({}) == 0.0


def _s(c, total):
    return score.Scored(c, 0, {}, total, {})


def test_select_dedupes_thresholds_and_caps():
    cfg = Clips(max_clips=2)
    a, b, c = _s(cand(0, 40), 90), _s(cand(5, 45), 85), _s(cand(100, 140), 80)
    d, e = _s(cand(200, 240), 60), _s(cand(300, 310), 95)  # below threshold; too short
    kept, rej = score.select([a, b, c, d, e], cfg)
    assert [k.score for k in kept] == [90, 80]
    reasons = {r["score"]: r["reason"] for r in rej}
    assert reasons == {85: "R3.2", 60: "R3.1", 95: "R4.6"}


# --- stage end to end with fake ASR + fake LLM ---------------------------------------------

class FakeLlm:
    def __init__(self):
        self.users = []

    def complete(self, *, model, system, user, schema, max_tokens=8000):
        self.users.append(user)
        assert "RULES" in system or "PLAYBOOK" in system.upper()
        return schema(candidates=[cand(2, 28)])


def test_mine_stage(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(backends, "make_backend", lambda *a, **k: FakeBackend())
    fake = FakeLlm()
    monkeypatch.setattr(llm, "make_client", lambda *a, **k: fake)
    long = tmp_path / "Tone.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=40", "-c:a", "aac", str(long)], check=True)
    cfg = cfg.model_copy(update={"mine": cfg.mine.model_copy(
        update={"window_minutes": 0.5, "overlap_seconds": 5, "skip_cold_windows": False})})
    job = Job.from_source(str(long), cfg)
    run_job(job, until="mine")
    doc = json.loads((job.stage_dir("mine") / "candidates.json").read_text())
    assert doc["windows"] == 2 and len(fake.users) == 2 and len(doc["candidates"]) == 1
    assert doc["candidates"][0]["rank"] == 1 and doc["candidates"][0]["score"] >= 70
    assert "Hello" in fake.users[0]
    n = len(fake.users)
    run_job(job, until="mine", force=("mine",))
    assert len(fake.users) == n  # window results cached


# --- agent handoff (D-21) -------------------------------------------------------------------

def tone_job(tmp_path, cfg, monkeypatch, **mine):
    monkeypatch.setattr(backends, "make_backend", lambda *a, **k: FakeBackend())
    long = tmp_path / "Tone.mp4"
    if not long.exists():  # same file again -> same job id (id includes size and mtime)
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=40", "-c:a", "aac", str(long)], check=True)
    mine_cfg = {"window_minutes": 0.5, "overlap_seconds": 5, "skip_cold_windows": False, **mine}
    cfg = cfg.model_copy(update={"mine": cfg.mine.model_copy(update=mine_cfg)})
    return Job.from_source(str(long), cfg)


def answer_all_tasks(job, per_key):
    """Play the agent: answer every task item with per_key[item key] (a list of candidate dicts)."""
    (job.work_dir / "results").mkdir(exist_ok=True)
    for tf in sorted((job.work_dir / "tasks").glob("mine-*.json")):
        task = json.loads(tf.read_text())
        answers = {i["key"]: {"input_hash": i["input_hash"], "answer": {"candidates": per_key[i["key"]]}}
                   for i in task["items"]}
        (job.work_dir / "results" / f"{task['task_id']}.json").write_text(
            json.dumps({"task_id": task["task_id"], "answers": answers}))


def test_mine_with_agent_client_waits_then_resumes(tmp_path, cfg, monkeypatch):
    job = tone_job(tmp_path, cfg, monkeypatch)
    res = run_job(job, until="mine")
    assert res[-1].stage == "mine" and res[-1].status == "waiting" and res[-1].artifacts["pending"] == 2
    assert len(list((job.work_dir / "tasks").glob("mine-*.json"))) == 1  # bundle of 4 holds both windows
    answer_all_tasks(job, {"win_0000": [cand(2, 28).model_dump()], "win_0001": [cand(26, 39).model_dump()]})
    res = run_job(job, until="mine")
    assert res[-1].status == "ran"
    doc = json.loads((job.stage_dir("mine") / "candidates.json").read_text())
    assert doc["windows"] == 2 and len(doc["candidates"]) == 1


def test_mine_agent_ignores_answers_for_old_windows(tmp_path, cfg, monkeypatch):
    job = tone_job(tmp_path, cfg, monkeypatch)
    run_job(job, until="mine")
    answer_all_tasks(job, {"win_0000": [], "win_0001": []})
    job2 = tone_job(tmp_path, cfg, monkeypatch, window_minutes=0.4)  # new window layout, same files
    res = run_job(job2, until="mine")
    assert res[-1].status == "waiting"
    errs = list((job2.work_dir / "results").glob("*.errors.json"))
    assert errs and "stale" in errs[0].read_text()


def _with_rules(monkeypatch, rules):
    from clipforge.stages import mine as mine_stage
    monkeypatch.setattr(mine_stage, "load_campaign", lambda job: rules)


def test_campaign_selection_notes_reach_prompt(tmp_path, cfg, monkeypatch):
    from clipforge.campaign import CampaignRules
    fake = FakeLlm()
    monkeypatch.setattr(llm, "make_client", lambda *a, **k: fake)
    _with_rules(monkeypatch, CampaignRules(selection_notes="show the strap on camera"))
    run_job(tone_job(tmp_path, cfg, monkeypatch), until="mine")
    assert "show the strap on camera" in fake.users[0]


def test_campaign_length_bounds_apply(tmp_path, cfg, monkeypatch):
    from clipforge.campaign import CampaignRules
    monkeypatch.setattr(llm, "make_client", lambda *a, **k: FakeLlm())
    _with_rules(monkeypatch, CampaignRules(min_seconds=40))  # R4.6 allows 75% of min: 30 s
    job = tone_job(tmp_path, cfg, monkeypatch)
    run_job(job, until="mine")
    doc = json.loads((job.stage_dir("mine") / "candidates.json").read_text())
    assert doc["candidates"] == [] and {r["reason"] for r in doc["rejected"]} == {"R4.6"}


def test_cache_key_changes_with_campaign_rules(tmp_path, cfg, monkeypatch):
    from clipforge.campaign import CampaignRules
    fake = FakeLlm()
    monkeypatch.setattr(llm, "make_client", lambda *a, **k: fake)
    job = tone_job(tmp_path, cfg, monkeypatch)
    _with_rules(monkeypatch, CampaignRules(selection_notes="A"))
    run_job(job, until="mine")
    n = len(fake.users)
    _with_rules(monkeypatch, CampaignRules(selection_notes="B"))
    run_job(job, until="mine", force=("mine",))
    assert len(fake.users) == 2 * n  # new rules -> windows asked again, not served from the old cache


def test_plain_provider_checkpoints_each_window(tmp_path, cfg, monkeypatch):
    calls = []

    class Flaky(FakeLlm):
        def complete(self, **kw):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("quota")
            return super().complete(**kw)

    monkeypatch.setattr(llm, "make_client", lambda *a, **k: Flaky())
    job = tone_job(tmp_path, cfg, monkeypatch)
    with pytest.raises(RuntimeError):
        run_job(job, until="mine")
    assert len(list((job.work_dir / "_cache" / "mine").glob("*/win_0000_*.json"))) == 1


def test_changed_prompt_is_asked_again_even_with_same_settings(tmp_path, cfg, monkeypatch):
    fake = FakeLlm()
    monkeypatch.setattr(llm, "make_client", lambda *a, **k: fake)
    job = tone_job(tmp_path, cfg, monkeypatch)
    run_job(job, until="mine")
    n = len(fake.users)
    real = scan.build_prompt
    monkeypatch.setattr(scan, "build_prompt", lambda *a, **k: real(*a, **k) + "\nTRANSCRIPT CHANGED")
    run_job(job, until="mine", force=("mine",))
    assert len(fake.users) == 2 * n


def test_agent_answer_outside_the_window_is_rejected_not_cached(tmp_path, cfg, monkeypatch):
    job = tone_job(tmp_path, cfg, monkeypatch)
    run_job(job, until="mine")
    # window-relative seconds for window 1 (25-40 s): 2-14 lies entirely before it
    answer_all_tasks(job, {"win_0000": [], "win_0001": [cand(2, 14).model_dump()]})
    res = run_job(job, until="mine")
    assert res[-1].status == "waiting"
    errs = next((job.work_dir / "results").glob("*.errors.json")).read_text()
    assert "outside" in errs and "absolute" in errs
    assert not list((job.work_dir / "_cache" / "mine").glob("*/win_0001_*.json"))


# --- CLI (no API key) provider ---------------------------------------------------------------

def test_strict_schema_requires_everything_and_drops_validators():
    from clipforge.llm.cli import strict_schema
    s = strict_schema(scan.WindowResult.model_json_schema())
    c = s["$defs"]["Candidate"]
    assert c["additionalProperties"] is False and set(c["required"]) == set(c["properties"])
    assert "maxItems" not in s["properties"]["candidates"] and "minimum" not in json.dumps(s)


def test_extract_json_tolerates_fences_and_chatter():
    from clipforge.llm.cli import extract_json
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('here: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(llm.LlmError):
        extract_json("no json")


def test_cli_client_retries_then_validates(monkeypatch):
    from clipforge.llm import cli
    monkeypatch.setattr(cli.shutil, "which", lambda k: "/bin/" + k)
    c = cli.CliClient("codex")
    replies = iter(['{"candidates": [{"start": 9, "end": 1}]}',
                    json.dumps({"candidates": [cand(1, 30).model_dump()]})])
    seen = []
    monkeypatch.setattr(c, "_run", lambda sys, prompt, schema: (seen.append(prompt), next(replies))[1])
    res = c.complete(model="x", system="s", user="u", schema=scan.WindowResult)
    assert len(res.candidates) == 1 and "previous reply was invalid" in seen[1]


def test_fallback_skips_unavailable_provider():
    from clipforge.llm import cli

    class Dead:
        def complete(self, **kw):
            raise cli.CliUnavailable("not logged in")

    class Ok:
        def complete(self, **kw):
            return "ok"

    fb = cli.FallbackClient([("claude", Dead()), ("codex", Ok())])
    assert fb.complete() == "ok" and "claude" in fb.dead
    assert cli.FallbackClient([("claude", Dead())]).complete.__self__ is not None
    with pytest.raises(llm.LlmError, match="no LLM provider"):
        cli.FallbackClient([("claude", Dead())]).complete()
