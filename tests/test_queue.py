from clipforge.queue import QueueRow, read_queue, write_queue


def test_write_and_read_queue_roundtrip(tmp_path):
    rows = [QueueRow(job="a-1", source="/v/a.mp4", state="waiting", stage="mine", tasks=["t.json"], pending=3),
            QueueRow(job="b-2", source="/v/b.mp4", state="done"),
            QueueRow(job="c-3", source="/v/c.mp4", state="failed", error="boom")]
    path = write_queue(tmp_path, rows)
    assert path == tmp_path / "_queue.json"
    data = read_queue(tmp_path)
    assert [r["state"] for r in data["rows"]] == ["waiting", "done", "failed"]
    assert data["rows"][0]["pending"] == 3 and data["rows"][2]["error"] == "boom" and data["updated"]


def test_read_queue_missing_is_none(tmp_path):
    assert read_queue(tmp_path) is None


def test_queue_write_is_atomic(tmp_path):
    write_queue(tmp_path, [])
    assert [p.name for p in tmp_path.iterdir()] == ["_queue.json"]


def test_run_state_and_pid_are_recorded(tmp_path):
    write_queue(tmp_path, [], run_state="running", pid=4242)
    data = read_queue(tmp_path)
    assert data["run"] == {"state": "running", "pid": 4242}
    write_queue(tmp_path, [])
    assert read_queue(tmp_path)["run"]["state"] == "finished"
