"""Structured logging: JSON lines in work/<job>/job.log, short lines on the console."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from clipforge.job import Job


@dataclass
class JobLogger:
    job_id: str
    path: Path
    console: bool = True

    def _emit(self, level: str, event: str, **fields: Any) -> None:
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "level": level,
                  "job": self.job_id, "event": event, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        if self.console:
            extra = " ".join(f"{k}={v}" for k, v in fields.items())
            print(f"[{level}] {event} {extra}".rstrip(), file=sys.stderr)

    def info(self, event: str, **fields: Any) -> None:
        self._emit("info", event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._emit("warning", event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self._emit("error", event, **fields)


def get_logger(job: Job) -> JobLogger:
    return JobLogger(job.id, job.work_dir / "job.log")
