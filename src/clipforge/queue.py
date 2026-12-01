"""work/_queue.json: one row per job so the agent (and the owner) can see what is waiting (D-21)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

QUEUE_FILE = "_queue.json"


@dataclass
class QueueRow:
    job: str
    source: str
    state: Literal["running", "done", "waiting", "failed"]
    stage: str | None = None
    tasks: list[str] = field(default_factory=list)
    pending: int = 0
    error: str | None = None


def write_queue(work_root: Path, rows: list[QueueRow], run_state: Literal["running", "finished"] = "finished",
                pid: int | None = None) -> Path:
    work_root.mkdir(parents=True, exist_ok=True)
    path = work_root / QUEUE_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "run": {"state": run_state, "pid": pid},
                               "rows": [asdict(r) for r in rows]}, indent=2, ensure_ascii=False))
    tmp.replace(path)
    return path


def read_queue(work_root: Path) -> dict | None:
    path = work_root / QUEUE_FILE
    return json.loads(path.read_text()) if path.exists() else None
