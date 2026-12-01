import json

import pytest
from pydantic import BaseModel

from clipforge.brief import Brief
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentClient, AgentContext, NeedsAgent


class Ans(BaseModel):
    n: int


def reqs(count=3, user="u"):
    return [llm.LlmRequest(key=f"win_{i:04d}", system="S", user=f"{user}{i}", schema=Ans) for i in range(count)]


def client(tmp_path, bundle=2, brief=None):
    return AgentClient(AgentContext(tmp_path, "mine", brief, bundle))


def tasks(tmp_path):
    return sorted((tmp_path / "tasks").glob("*.json"))


def answer_file(tmp_path, name, answers, task_id="mine-aaaaaaaa"):
    d = tmp_path / "results"
    d.mkdir(exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"task_id": task_id, "answers": answers}))


def hash_of(r):
    from clipforge.llm.agent import input_hash
    return input_hash(r)


def good(r, n):
    return {"input_hash": hash_of(r), "answer": {"n": n}}


def test_missing_answers_write_bundled_tasks(tmp_path):
    rs = reqs(5)
    with pytest.raises(NeedsAgent) as exc:
        client(tmp_path, bundle=2).complete_many(rs)
    assert exc.value.pending == 5 and exc.value.step == "mine"
    files = tasks(tmp_path)
    assert len(files) == 3 == len(exc.value.task_files)
    docs = [json.loads(f.read_text()) for f in files]
    first = next(d for d in docs if d["items"][0]["key"] == "win_0000")
    assert first["step"] == "mine" and first["task_id"] == first["result_file"].split("/")[-1][:-5]
    assert sorted(len(d["items"]) for d in docs) == [1, 2, 2]
    assert first["items"][0]["prompt"] == "u0" and first["items"][0]["key"] == "win_0000"
    assert first["items"][0]["input_hash"] == hash_of(rs[0])
    assert first["answer_schema"]["properties"]["n"]["type"] == "integer"
    assert first["result_file"].endswith(f"results/{first['task_id']}.json")
    assert first["rules_file"].endswith("RULES_PLAYBOOK.md") and first["brief"] is None


def test_brief_is_embedded_in_tasks(tmp_path):
    b = Brief(mode="personal", platforms=["tiktok"], niche="gta 6")
    with pytest.raises(NeedsAgent):
        client(tmp_path, brief=b).complete_many(reqs(1))
    assert json.loads(tasks(tmp_path)[0].read_text())["brief"]["niche"] == "gta 6"


def test_valid_results_return_models(tmp_path):
    rs = reqs(2)
    answer_file(tmp_path, "r1", {r.key: good(r, i) for i, r in enumerate(rs)})
    out = client(tmp_path).complete_many(rs)
    assert out["win_0001"] == Ans(n=1) and set(out) == {"win_0000", "win_0001"}


def test_partial_result_keeps_valid_items(tmp_path):
    rs = reqs(3)
    answer_file(tmp_path, "r1", {rs[0].key: good(rs[0], 0), rs[1].key: good(rs[1], 1)})
    with pytest.raises(NeedsAgent) as exc:
        client(tmp_path).complete_many(rs)
    assert exc.value.pending == 1
    assert [i["key"] for i in json.loads(exc.value.task_files[0].read_text())["items"]] == ["win_0002"]


def test_malformed_json_goes_to_errors_file(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "bad.json").write_text("{not json")
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete_many(reqs(1))
    errs = json.loads((tmp_path / "results" / "bad.errors.json").read_text())
    assert "invalid JSON" in errs["_file"]


def test_wrong_shape_goes_to_errors_file(tmp_path):
    rs = reqs(1)
    answer_file(tmp_path, "r1", {rs[0].key: {"input_hash": hash_of(rs[0]), "answer": {"n": "not a number"}}})
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete_many(rs)
    errs = json.loads((tmp_path / "results" / "r1.errors.json").read_text())
    assert "n" in errs["win_0000"]


def test_stale_input_hash_is_ignored_and_retasked(tmp_path):
    old = reqs(1, user="old")
    answer_file(tmp_path, "r1", {old[0].key: good(old[0], 7)})
    with pytest.raises(NeedsAgent) as exc:
        client(tmp_path).complete_many(reqs(1, user="new"))
    assert exc.value.pending == 1
    errs = json.loads((tmp_path / "results" / "r1.errors.json").read_text())
    assert "stale" in errs["win_0000"]


def test_answers_for_other_steps_are_not_applied(tmp_path):
    rs = reqs(1)
    answer_file(tmp_path, "r1", {rs[0].key: good(rs[0], 1)}, task_id="campaign-bbbbbbbb")
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete_many(rs)


def test_rerun_does_not_duplicate_task_files(tmp_path):
    for _ in range(2):
        with pytest.raises(NeedsAgent):
            client(tmp_path).complete_many(reqs(3))
    assert len(tasks(tmp_path)) == 2


def test_answered_tasks_are_removed(tmp_path):
    rs = reqs(2)
    with pytest.raises(NeedsAgent):
        client(tmp_path, bundle=1).complete_many(rs)
    assert len(tasks(tmp_path)) == 2
    answer_file(tmp_path, "r1", {rs[0].key: good(rs[0], 0)})
    with pytest.raises(NeedsAgent):
        client(tmp_path, bundle=1).complete_many(rs)
    assert len(tasks(tmp_path)) == 1


def test_complete_single_uses_the_same_mechanism(tmp_path):
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete(model="m", system="S", user="hello", schema=Ans)
    assert len(tasks(tmp_path)) == 1


def test_complete_many_helper_falls_back_to_complete():
    class Plain:
        def complete(self, *, model, system, user, schema, max_tokens=8000):
            return schema(n=len(user))

    out = llm.complete_many(Plain(), reqs(2, user="abc"))
    assert out == {"win_0000": Ans(n=4), "win_0001": Ans(n=4)}


def test_make_client_agent_requires_context(tmp_path):
    with pytest.raises(llm.LlmError, match="agent"):
        llm.make_client(provider="agent")
    assert isinstance(llm.make_client(provider="agent", agent=AgentContext(tmp_path, "mine")), AgentClient)


def test_default_provider_is_agent(cfg):
    assert cfg.llm.provider == "agent" and cfg.llm.agent_bundle == 4


# --- final-review fixes ---------------------------------------------------------------------

def test_non_dict_entry_and_bad_task_id_are_reported(tmp_path):
    rs = reqs(1)
    answer_file(tmp_path, "r1", {rs[0].key: "notadict"})
    answer_file(tmp_path, "r2", {rs[0].key: good(rs[0], 1)}, task_id="8d065736")
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete_many(rs)
    assert "object" in json.loads((tmp_path / "results" / "r1.errors.json").read_text())["win_0000"]
    assert "task_id" in json.loads((tmp_path / "results" / "r2.errors.json").read_text())["_file"]


def test_check_failure_is_an_error_and_retasks(tmp_path):
    def check(model):
        raise ValueError("outside the window; use absolute seconds")

    r = llm.LlmRequest(key="win_0000", system="S", user="u", schema=Ans, check=check)
    answer_file(tmp_path, "r1", {r.key: {"input_hash": hash_of(r), "answer": {"n": 1}}})
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete_many([r])
    assert "absolute seconds" in json.loads((tmp_path / "results" / "r1.errors.json").read_text())["win_0000"]


def test_tasks_are_removed_when_everything_is_answered(tmp_path):
    rs = reqs(2)
    with pytest.raises(NeedsAgent):
        client(tmp_path).complete_many(rs)
    assert tasks(tmp_path)
    answer_file(tmp_path, "r1", {r.key: good(r, i) for i, r in enumerate(rs)})
    client(tmp_path).complete_many(rs)
    assert tasks(tmp_path) == []


def test_complete_many_helper_calls_on_answer_per_request_for_plain_clients():
    seen = []

    class Plain:
        def complete(self, *, model, system, user, schema, max_tokens=8000):
            if user.endswith("2"):
                raise RuntimeError("quota")
            return schema(n=1)

    with pytest.raises(RuntimeError):
        llm.complete_many(Plain(), reqs(3), on_answer=lambda k, v: seen.append(k))
    assert seen == ["win_0000", "win_0001"]  # earlier answers were handed over before the crash
