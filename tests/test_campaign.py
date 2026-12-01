import json
import shutil

import pytest

from clipforge import stages  # noqa: F401
from clipforge.brief import Brief
from clipforge.campaign import CampaignRules, apply_to_clips, campaign_request, load_campaign
from clipforge.config import Clips
from clipforge.job import Job
from clipforge.llm.agent import NeedsAgent, input_hash
from clipforge.runner import STAGE_ORDER
from clipforge.stages import campaign as stage


def campaign_brief(tmp_path, text="tag @acme and add #Ad"):
    doc = tmp_path / "acme.md"
    doc.write_text(text)
    from clipforge.brief import resolve_brief
    import yaml
    f = tmp_path / "b.yaml"
    f.write_text(yaml.safe_dump({"mode": "campaign", "platforms": ["tiktok"], "campaign_doc": str(doc)}))
    return resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)


def job_for(video, cfg, brief):
    return Job.from_source(str(video), cfg.model_copy(update={"brief": brief}))


def run_stage(job):
    out = job.stage_dir("campaign")
    out.mkdir(parents=True, exist_ok=True)
    return stage.run(job, out)


def answer(job, brief, rules):
    req = campaign_request(brief, brief.campaign_doc.read_text())
    d = job.config.paths.work_root / "_campaign" / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / "campaign.json").write_text(json.dumps({"task_id": "campaign-00000000", "answers": {
        "campaign": {"input_hash": input_hash(req), "answer": rules}}}))


def test_apply_to_clips_overrides_bounds_and_story_max():
    out = apply_to_clips(Clips(), CampaignRules(min_seconds=30, max_seconds=120))
    assert (out.min_seconds, out.max_seconds, out.story_max_seconds, out.hard_max_seconds) == (30, 120, 120, 175)


def test_apply_to_none_is_identity():
    assert apply_to_clips(Clips(), None) == Clips()
    assert apply_to_clips(Clips(), CampaignRules()) == Clips()


def test_stage_order_has_campaign_before_mine():
    assert STAGE_ORDER.index("transcribe") < STAGE_ORDER.index("campaign") < STAGE_ORDER.index("mine")


def test_personal_brief_writes_null_rules(tiny_video, cfg):
    job = job_for(tiny_video, cfg, Brief(mode="personal", platforms=["tiktok"]))
    run_stage(job)
    assert load_campaign(job) is None
    assert json.loads((job.stage_dir("campaign") / "campaign.json").read_text())["mode"] == "personal"


def test_no_brief_behaves_like_personal(tiny_video, cfg):
    job = job_for(tiny_video, cfg, None)
    run_stage(job)
    assert load_campaign(job) is None


def test_campaign_without_answer_raises_needs_agent_with_doc_text(tiny_video, cfg, tmp_path):
    b = campaign_brief(tmp_path)
    job = job_for(tiny_video, cfg, b)
    with pytest.raises(NeedsAgent) as exc:
        run_stage(job)
    task = json.loads(exc.value.task_files[0].read_text())
    assert exc.value.step == "campaign" and "tag @acme and add #Ad" in task["items"][0]["prompt"]
    assert task["brief"]["mode"] == "campaign"


def test_campaign_answer_becomes_rules_and_is_cached_across_jobs(tiny_video, cfg, tmp_path):
    b = campaign_brief(tmp_path)
    one = job_for(tiny_video, cfg, b)
    answer(one, b, {"campaign": "Acme", "required_mentions": ["@acme"], "required_lines": ["#Ad"],
                    "min_seconds": 25, "selection_notes": "show the strap"})
    run_stage(one)
    rules = load_campaign(one)
    assert rules.required_lines == ["#Ad"] and rules.min_seconds == 25

    second_video = tmp_path / "Second Video.mp4"
    shutil.copy(tiny_video, second_video)
    two = job_for(second_video, cfg, b)  # no answer file for this job: served from the shared cache
    run_stage(two)
    assert load_campaign(two) == rules


def test_edited_doc_asks_again_and_keeps_old_cache(tiny_video, cfg, tmp_path):
    b = campaign_brief(tmp_path)
    job = job_for(tiny_video, cfg, b)
    answer(job, b, {"campaign": "Acme"})
    run_stage(job)
    cached = list((cfg.paths.work_root / "_campaign").glob("*.json"))
    assert len(cached) == 1

    b2 = campaign_brief(tmp_path, text="tag @acme, #Ad, and max 3 tags")
    assert b2.campaign_doc_sha != b.campaign_doc_sha
    job2 = job_for(tiny_video, cfg, b2)
    with pytest.raises(NeedsAgent):
        run_stage(job2)
    assert cached[0].exists()


def test_campaign_min_above_max_widens_max():
    out = apply_to_clips(Clips(), CampaignRules(min_seconds=75))
    assert (out.min_seconds, out.max_seconds, out.story_max_seconds) == (75, 105, 105)


def test_campaign_bounds_are_clamped_to_hard_max():
    out = apply_to_clips(Clips(), CampaignRules(min_seconds=170, max_seconds=400))
    assert out.max_seconds == 175 and out.min_seconds == 170


def test_two_jobs_share_one_campaign_task(tiny_video, cfg, tmp_path):
    b = campaign_brief(tmp_path)
    second = tmp_path / "Second Video.mp4"
    shutil.copy(tiny_video, second)
    files = []
    for v in (tiny_video, second):
        with pytest.raises(NeedsAgent) as exc:
            run_stage(job_for(v, cfg, b))
        files.append(exc.value.task_files)
    assert files[0] == files[1] and len(list((cfg.paths.work_root / "_campaign" / "tasks").glob("*.json"))) == 1


def test_platform_change_asks_again(tiny_video, cfg, tmp_path):
    b = campaign_brief(tmp_path)
    job = job_for(tiny_video, cfg, b)
    answer(job, b, {"campaign": "Acme"})
    run_stage(job)
    b2 = b.model_copy(update={"platforms": ["tiktok", "reels"]})
    with pytest.raises(NeedsAgent):
        run_stage(job_for(tiny_video, cfg, b2))
