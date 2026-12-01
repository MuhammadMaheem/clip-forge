"""Stage runner: ordered, idempotent, resumable.

Each stage writes into work/<job>/<stage>/ and finishes by writing `_done.json`.
A stage is skipped when its marker exists and its fingerprint still matches. The
fingerprint covers the config sections the stage reads plus the run ids of every
upstream stage, so re-running a stage invalidates everything after it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clipforge.job import Job
from clipforge.llm.agent import NeedsAgent
from clipforge.log import get_logger

# Full pipeline order (PLAN.md §2). Stages not registered yet are "not implemented".
STAGE_ORDER: tuple[str, ...] = (
    "ingest", "transcribe", "campaign", "mine", "context", "hook", "reframe",
    "render", "covers", "captions", "qa", "package",
)

MARKER = "_done.json"

StageFn = Callable[[Job, Path], dict[str, Any]]


@dataclass(frozen=True)
class Stage:
    name: str
    fn: StageFn
    config_sections: tuple[str, ...] = ()
    version: int = 1  # bump to force re-runs after a behaviour change


@dataclass
class Registry:
    stages: dict[str, Stage] = field(default_factory=dict)

    def register(self, name: str, *, config_sections: tuple[str, ...] = (), version: int = 1):
        if name not in STAGE_ORDER:
            raise ValueError(f"unknown stage {name!r}; add it to STAGE_ORDER")

        def deco(fn: StageFn) -> StageFn:
            self.stages[name] = Stage(name, fn, config_sections, version)
            return fn

        return deco

    def implemented(self) -> list[str]:
        return [s for s in STAGE_ORDER if s in self.stages]


REGISTRY = Registry()


class StageNotImplemented(RuntimeError):
    pass


@dataclass
class StageResult:
    stage: str
    status: str  # "ran" | "skipped" | "waiting" (stage needs the agent to answer task files)
    seconds: float
    artifacts: dict[str, Any]


def read_marker(job: Job, stage: str) -> dict | None:
    path = job.stage_dir(stage) / MARKER
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None  # torn write: treat as not done


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def _fingerprint(job: Job, stage: Stage, upstream_run_ids: list[str]) -> str:
    parts = [
        stage.name,
        str(stage.version),
        job.source,
        job.config.section_hash(*stage.config_sections) if stage.config_sections else "",
        *upstream_run_ids,
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def run_job(
    job: Job,
    *,
    until: str | None = None,
    force: tuple[str, ...] = (),
    registry: Registry = REGISTRY,
) -> list[StageResult]:
    """Run stages in order up to `until` (default: last implemented stage)."""
    log = get_logger(job)
    implemented = registry.implemented()
    if not implemented:
        raise StageNotImplemented("no stages registered")

    target = until or implemented[-1]
    if target not in STAGE_ORDER:
        raise ValueError(f"unknown stage {target!r}; choose from {', '.join(STAGE_ORDER)}")
    for name in force:
        if name not in STAGE_ORDER:
            raise ValueError(f"unknown stage {name!r} in --force")

    job.work_dir.mkdir(parents=True, exist_ok=True)
    results: list[StageResult] = []
    upstream_run_ids: list[str] = []

    for name in STAGE_ORDER[: STAGE_ORDER.index(target) + 1]:
        stage = registry.stages.get(name)
        if stage is None:
            raise StageNotImplemented(f"stage {name!r} is not implemented yet")

        fp = _fingerprint(job, stage, upstream_run_ids)
        marker = read_marker(job, name)
        if marker and marker.get("fingerprint") == fp and name not in force:
            log.info("stage.skip", stage=name, run_id=marker["run_id"])
            results.append(StageResult(name, "skipped", 0.0, marker["artifacts"]))
            upstream_run_ids.append(marker["run_id"])
            continue

        out_dir = job.stage_dir(name)
        if out_dir.exists():
            shutil.rmtree(out_dir)  # stale or partial output from an earlier run
        out_dir.mkdir(parents=True)

        log.info("stage.start", stage=name)
        t0 = time.monotonic()
        try:
            artifacts = stage.fn(job, out_dir) or {}
        except NeedsAgent as exc:
            log.info("stage.waiting", stage=name, pending=exc.pending, tasks=len(exc.task_files))
            results.append(StageResult(name, "waiting", round(time.monotonic() - t0, 3),
                                       {"tasks": [str(p) for p in exc.task_files], "pending": exc.pending}))
            return results  # no marker: the next run retries this stage once results exist
        except Exception as exc:
            log.error("stage.fail", stage=name, error=f"{type(exc).__name__}: {exc}")
            raise
        seconds = round(time.monotonic() - t0, 3)

        run_id = uuid.uuid4().hex[:12]
        _write_json_atomic(out_dir / MARKER, {
            "stage": name,
            "run_id": run_id,
            "fingerprint": fp,
            "seconds": seconds,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "artifacts": artifacts,
        })
        log.info("stage.done", stage=name, seconds=seconds)
        results.append(StageResult(name, "ran", seconds, artifacts))
        upstream_run_ids.append(run_id)

    return results


def job_status(job: Job, registry: Registry = REGISTRY) -> list[tuple[str, str]]:
    """(stage, state) for every stage: done | waiting for agent | pending | not implemented."""
    rows = []
    for name in STAGE_ORDER:
        if name not in registry.stages:
            rows.append((name, "not implemented"))
        elif read_marker(job, name):
            rows.append((name, "done"))
        elif any((job.work_dir / "tasks").glob(f"{name}-*.json")):
            rows.append((name, "waiting for agent"))
        else:
            rows.append((name, "pending"))
    return rows
