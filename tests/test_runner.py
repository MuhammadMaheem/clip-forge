import json

import pytest

from clipforge.job import Job
from clipforge.runner import MARKER, Registry, StageNotImplemented, run_job


@pytest.fixture
def job(tiny_video, cfg):
    return Job.from_source(str(tiny_video), cfg)


def make_registry(calls: list[str], fail_on: str | None = None) -> Registry:
    reg = Registry()

    def make(name):
        def fn(job, out):
            calls.append(name)
            if name == fail_on:
                raise RuntimeError("boom")
            (out / "x.txt").write_text(name)
            return {"x": "x.txt"}
        return fn

    reg.register("ingest")(make("ingest"))
    reg.register("transcribe", config_sections=("asr",))(make("transcribe"))
    reg.register("campaign", config_sections=("brief",))(make("campaign"))
    reg.register("mine", config_sections=("clips",))(make("mine"))
    return reg


def test_second_run_skips_everything(job):
    calls = []
    reg = make_registry(calls)
    run_job(job, registry=reg)
    assert calls == ["ingest", "transcribe", "campaign", "mine"]
    results = run_job(job, registry=reg)
    assert calls == ["ingest", "transcribe", "campaign", "mine"]
    assert [r.status for r in results] == ["skipped"] * 4


def test_resume_after_crash(job):
    calls = []
    with pytest.raises(RuntimeError):
        run_job(job, registry=make_registry(calls, fail_on="mine"))
    assert not (job.stage_dir("mine") / MARKER).exists()

    calls.clear()
    run_job(job, registry=make_registry(calls))
    assert calls == ["mine"]  # ingest + transcribe resumed from checkpoints


def test_force_reruns_stage_and_downstream(job):
    calls = []
    reg = make_registry(calls)
    run_job(job, registry=reg)
    calls.clear()
    run_job(job, registry=reg, force=("transcribe",))
    assert calls == ["transcribe", "campaign", "mine"]


def test_config_change_invalidates_only_dependent_stages(job):
    calls = []
    run_job(job, registry=make_registry(calls))
    calls.clear()
    changed = job.config.model_copy(update={"clips": job.config.clips.model_copy(update={"min_score": 50})})
    run_job(Job(job.id, job.source, changed), registry=make_registry(calls))
    assert calls == ["mine"]


def test_until_stops_early(job):
    calls = []
    run_job(job, registry=make_registry(calls), until="ingest")
    assert calls == ["ingest"]


def test_until_unimplemented_stage_errors(job):
    with pytest.raises(StageNotImplemented):
        run_job(job, registry=make_registry([]), until="hook")


def test_stale_output_is_cleared(job):
    calls = []
    reg = make_registry(calls)
    stale = job.stage_dir("ingest")
    stale.mkdir(parents=True)
    (stale / "leftover.bin").write_text("partial")
    run_job(job, registry=reg, until="ingest")
    assert not (stale / "leftover.bin").exists()
    assert json.loads((stale / MARKER).read_text())["stage"] == "ingest"


# --- waiting for the agent (D-21) ---------------------------------------------------------------

def waiting_registry(state: dict) -> Registry:
    from clipforge.llm import client as llm
    from clipforge.llm.agent import AgentClient, AgentContext
    from pydantic import BaseModel

    class Ans(BaseModel):
        n: int

    reg = make_registry(state.setdefault("calls", []))

    def mine(job, out):
        state["calls"].append("mine")
        res = llm.complete_many(AgentClient(AgentContext(job.work_dir, "mine")),
                                [llm.LlmRequest(key="k", system="S", user="u", schema=Ans)])
        (out / "x.txt").write_text(str(res["k"].n))
        return {"n": res["k"].n}

    reg.register("mine", config_sections=("clips",))(mine)
    return reg


def test_needs_agent_stops_run_without_marker_and_reruns(job):
    import json as _json
    from clipforge.llm.agent import input_hash
    from clipforge.llm import client as llm
    from pydantic import BaseModel

    state: dict = {}
    reg = waiting_registry(state)
    res = run_job(job, registry=reg)
    assert [(r.stage, r.status) for r in res] == [("ingest", "ran"), ("transcribe", "ran"), ("campaign", "ran"), ("mine", "waiting")]
    assert res[-1].artifacts["pending"] == 1 and len(res[-1].artifacts["tasks"]) == 1
    assert not (job.stage_dir("mine") / MARKER).exists()

    class Ans(BaseModel):
        n: int

    h = input_hash(llm.LlmRequest(key="k", system="S", user="u", schema=Ans))
    (job.work_dir / "results").mkdir()
    (job.work_dir / "results" / "r.json").write_text(_json.dumps(
        {"task_id": "mine-00000000", "answers": {"k": {"input_hash": h, "answer": {"n": 5}}}}))
    res = run_job(job, registry=reg)
    assert [(r.stage, r.status) for r in res] == [("ingest", "skipped"), ("transcribe", "skipped"), ("campaign", "skipped"), ("mine", "ran")]
    assert res[-1].artifacts == {"n": 5}


def test_rerun_while_waiting_keeps_same_tasks(job):
    state: dict = {}
    reg = waiting_registry(state)
    first = run_job(job, registry=reg)[-1].artifacts["tasks"]
    second = run_job(job, registry=reg)[-1]
    assert second.status == "waiting" and second.artifacts["tasks"] == first
    assert len(list((job.work_dir / "tasks").glob("*.json"))) == 1


def test_job_status_reports_waiting_for_agent(job):
    from clipforge.runner import job_status

    state: dict = {}
    reg = waiting_registry(state)
    run_job(job, registry=reg)
    assert dict(job_status(job, reg))["mine"] == "waiting for agent"
