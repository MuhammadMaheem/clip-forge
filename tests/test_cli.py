import json

import pytest
import yaml
from typer.testing import CliRunner

from clipforge import cli
from clipforge.runner import StageResult

runner = CliRunner()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "videos"
    d.mkdir()
    (d / "one.mp4").write_bytes(b"1")
    (d / "two.mp4").write_bytes(b"22")
    return d


def fake_run(statuses, seen=None):
    """run_job stand-in: statuses maps video stem -> 'done' | 'waiting' | 'boom'."""
    def run(job, until=None, force=()):
        if seen is not None:
            seen.append(job.config.brief)
        state = statuses[job.id.split("-")[0]]
        if state == "boom":
            raise RuntimeError("boom")
        if state == "waiting":
            return [StageResult("ingest", "ran", 0.1, {}),
                    StageResult("mine", "waiting", 0.1, {"tasks": ["t1.json", "t2.json"], "pending": 5})]
        return [StageResult("ingest", "ran", 0.1, {})]
    return run


def brief_file(tmp_path, **kw):
    f = tmp_path / "brief.yaml"
    f.write_text(yaml.safe_dump({"mode": "personal", "platforms": ["tiktok"], **kw}))
    return f


def test_exit_code_3_when_waiting_and_queue_written(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "waiting", "two": "done"}))
    res = runner.invoke(cli.app, ["run", str(folder)])
    assert res.exit_code == cli.EXIT_NEEDS_AGENT == 3
    assert "NEEDS_AGENT" in res.output
    rows = json.loads((tmp_path / "work" / "_queue.json").read_text())["rows"]
    assert {r["state"] for r in rows} == {"waiting", "done"}
    waiting = next(r for r in rows if r["state"] == "waiting")
    assert waiting["stage"] == "mine" and waiting["pending"] == 5 and waiting["tasks"] == ["t1.json", "t2.json"]


def test_all_done_exits_0(folder, monkeypatch):
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done", "two": "done"}))
    assert runner.invoke(cli.app, ["run", str(folder)]).exit_code == 0


def test_exit_code_1_on_failure_beats_waiting(folder, monkeypatch):
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "waiting", "two": "boom"}))
    assert runner.invoke(cli.app, ["run", str(folder)]).exit_code == 1


def test_no_videos_found_exit_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    res = runner.invoke(cli.app, ["run", str(empty)])
    assert res.exit_code == 1 and "no videos found" in res.output


def test_brief_error_stops_before_running(folder, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(cli, "run_job", lambda *a, **k: called.append(1) or [])
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"mode": "personal"}))
    res = runner.invoke(cli.app, ["run", str(folder), "--brief", str(bad)])
    assert res.exit_code == 1 and "platforms" in res.output and not called


def test_brief_reaches_config(folder, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done", "two": "done"}, seen))
    runner.invoke(cli.app, ["run", str(folder), "--brief", str(brief_file(tmp_path, platforms=["reels", "shorts"]))])
    assert seen and all(b.platforms == ["reels", "shorts"] for b in seen)


def test_folder_brief_yaml_is_used_automatically(folder, monkeypatch):
    (folder / "brief.yaml").write_text(yaml.safe_dump({"mode": "personal", "platforms": ["shorts"]}))
    seen = []
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done", "two": "done"}, seen))
    runner.invoke(cli.app, ["run", str(folder)])
    assert seen[0].platforms == ["shorts"]


def test_save_profile_writes_file_and_profile_loads(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done", "two": "done"}))
    runner.invoke(cli.app, ["run", str(folder), "--brief", str(brief_file(tmp_path)), "--save-profile", "main"])
    assert (tmp_path / "profiles" / "main.yaml").exists()
    seen = []
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done", "two": "done"}, seen))
    runner.invoke(cli.app, ["run", str(folder), "--profile", "main"])
    assert seen[0].mode == "personal"


def test_queue_command_prints_rows(folder, monkeypatch):
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "waiting", "two": "done"}))
    runner.invoke(cli.app, ["run", str(folder)])
    out = runner.invoke(cli.app, ["queue"]).output
    assert "waiting" in out and "done" in out and "one" in out


def test_single_file_picks_up_brief_yaml_next_to_it(folder, monkeypatch):
    (folder / "brief.yaml").write_text(yaml.safe_dump({"mode": "personal", "platforms": ["reels"]}))
    seen = []
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done"}, seen))
    runner.invoke(cli.app, ["run", str(folder / "one.mp4")])
    assert seen[0].platforms == ["reels"]


def test_no_brief_prints_a_warning(folder, monkeypatch):
    monkeypatch.setattr(cli, "run_job", fake_run({"one": "done", "two": "done"}))
    res = runner.invoke(cli.app, ["run", str(folder)])
    assert "no brief" in res.output.lower()


def test_queue_file_says_running_during_the_run_and_finished_after(folder, tmp_path, monkeypatch):
    states = []

    def run(job, until=None, force=()):
        states.append(json.loads((tmp_path / "work" / "_queue.json").read_text())["run"]["state"])
        return [StageResult("ingest", "ran", 0.1, {})]

    monkeypatch.setattr(cli, "run_job", run)
    runner.invoke(cli.app, ["run", str(folder)])
    assert states == ["running", "running"]
    assert json.loads((tmp_path / "work" / "_queue.json").read_text())["run"]["state"] == "finished"
