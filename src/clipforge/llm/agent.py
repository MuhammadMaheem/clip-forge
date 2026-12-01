"""The coding agent as the LLM (D-21): pause/resume through task and result files.

A stage that needs judgment builds `LlmRequest`s. `AgentClient.complete_many` looks for answers in
`work/<job>/results/*.json`; everything unanswered is written as bundled task files under
`work/<job>/tasks/` and `NeedsAgent` is raised. The agent (Claude Code, Codex, Antigravity) reads the
tasks, writes result files in the `result_format` shown inside each task, and `clipforge run` is run
again. Answers are accepted only when they validate against the schema and echo the task's
`input_hash`, so a stale answer (prompt changed since it was written) is never applied.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from clipforge.brief import Brief
from clipforge.llm.client import PLAYBOOK, LlmRequest


class NeedsAgent(Exception):
    """Not a failure: the stage is waiting for the agent to answer the listed task files."""

    def __init__(self, step: str, task_files: list[Path], pending: int):
        super().__init__(f"{pending} item(s) waiting for the agent in {len(task_files)} task file(s) ({step})")
        self.step, self.task_files, self.pending = step, task_files, pending


@dataclass(frozen=True)
class AgentContext:
    work_dir: Path
    step: str
    brief: Brief | None = None
    bundle: int = 4  # items per task file


def input_hash(req: LlmRequest) -> str:
    schema = json.dumps(req.schema.model_json_schema(), sort_keys=True)
    return hashlib.sha1(f"{req.system}\0{req.user}\0{schema}".encode()).hexdigest()


_TASK_ID = re.compile(r"^[a-z][a-z0-9_]*-[0-9a-f]{8}$")


def _task_id(step: str, keys: list[str]) -> str:
    return f"{step}-{hashlib.sha1('|'.join(keys).encode()).hexdigest()[:8]}"


class AgentClient:
    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.tasks_dir = ctx.work_dir / "tasks"
        self.results_dir = ctx.work_dir / "results"

    # -- reading answers ----------------------------------------------------------------------
    def _load_answers(self, errors: dict[str, dict[str, str]]) -> dict[tuple[str, str], tuple[str, dict]]:
        """(step, key) -> (result file stem, entry); newest file wins. Unreadable files go to `errors`."""
        found: dict[tuple[str, str], tuple[str, dict]] = {}
        if not self.results_dir.is_dir():
            return found
        files = sorted((p for p in self.results_dir.glob("*.json") if not p.name.endswith(".errors.json")),
                       key=lambda p: p.stat().st_mtime)
        for path in files:
            try:
                data = json.loads(path.read_text())
                task_id, answers = data["task_id"], data["answers"]
                if not isinstance(task_id, str) or not isinstance(answers, dict):
                    raise TypeError("task_id must be a string and answers an object")
            except json.JSONDecodeError as exc:
                errors.setdefault(path.stem, {})["_file"] = f"invalid JSON: {exc}"
                continue
            except (KeyError, TypeError) as exc:
                errors.setdefault(path.stem, {})["_file"] = f"wrong shape, expected result_format: {exc!r}"
                continue
            if not _TASK_ID.match(task_id):
                errors.setdefault(path.stem, {})["_file"] = (
                    f"task_id {task_id!r} is not a task id: copy it from the task file (like 'mine-1a2b3c4d')")
                continue
            step = task_id.split("-", 1)[0]
            for key, entry in answers.items():
                if isinstance(entry, dict):
                    found[(step, key)] = (path.stem, entry)
                else:
                    errors.setdefault(path.stem, {})[key] = (
                        "answer entry must be an object like {\"input_hash\": ..., \"answer\": {...}}")
        return found

    def _write_errors(self, errors: dict[str, dict[str, str]]) -> None:
        if self.results_dir.is_dir():
            for old in self.results_dir.glob("*.errors.json"):
                if old.name[: -len(".errors.json")] not in errors:
                    old.unlink()
        for stem, problems in errors.items():
            (self.results_dir / f"{stem}.errors.json").write_text(json.dumps(problems, indent=2))

    # -- the LlmClient surface ------------------------------------------------------------------
    def complete_many(self, reqs: Sequence[LlmRequest]) -> dict[str, BaseModel]:
        step = self.ctx.step
        errors: dict[str, dict[str, str]] = {}
        found = self._load_answers(errors)
        done: dict[str, BaseModel] = {}
        missing: list[LlmRequest] = []
        for r in reqs:
            hit = found.get((step, r.key))
            if hit is None:
                missing.append(r)
                continue
            stem, entry = hit
            if entry.get("input_hash") != input_hash(r):
                errors.setdefault(stem, {})[r.key] = "stale: input_hash does not match the current task; answer the new task"
                missing.append(r)
                continue
            try:
                model = r.schema.model_validate(entry.get("answer"))
                if r.check is not None:
                    r.check(model)
                done[r.key] = model
            except ValidationError as exc:
                errors.setdefault(stem, {})[r.key] = str(exc)[:1500]
                missing.append(r)
            except ValueError as exc:  # r.check rejected an answer that is well-formed but wrong
                errors.setdefault(stem, {})[r.key] = str(exc)[:1500]
                missing.append(r)
        if self.results_dir.is_dir():
            self._write_errors(errors)
        if not missing:
            if self.tasks_dir.is_dir():
                for old in self.tasks_dir.glob(f"{step}-*.json"):
                    old.unlink()  # everything answered: nothing left for the agent to open
            return done
        raise NeedsAgent(step, self._write_tasks(missing), len(missing))

    def complete(self, *, model: str, system: str, user: str, schema: type[BaseModel],
                 max_tokens: int = 8000) -> BaseModel:
        key = hashlib.sha1(user.encode()).hexdigest()[:10]
        return self.complete_many([LlmRequest(key=key, system=system, user=user, schema=schema, model=model)])[key]

    # -- writing tasks --------------------------------------------------------------------------
    def _write_tasks(self, missing: list[LlmRequest]) -> list[Path]:
        step, size = self.ctx.step, max(1, self.ctx.bundle)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        ordered = sorted(missing, key=lambda r: r.key)
        brief = self.ctx.brief.model_dump(mode="json", exclude_none=True) if self.ctx.brief else None
        written: list[Path] = []
        for i in range(0, len(ordered), size):
            chunk = ordered[i:i + size]
            task_id = _task_id(step, [r.key for r in chunk])
            result_file = (self.results_dir / f"{task_id}.json").resolve()
            doc = {
                "task_id": task_id,
                "step": step,
                "rules_file": str(PLAYBOOK),
                "brief": brief,
                "answer_schema": chunk[0].schema.model_json_schema(),
                "items": [{"key": r.key, "input_hash": input_hash(r), "prompt": r.user} for r in chunk],
                "result_file": str(result_file),
                "result_format": {"task_id": task_id, "answers": {
                    "<item key>": {"input_hash": "<copy the item's input_hash unchanged>",
                                   "answer": "<object matching answer_schema>"}}},
            }
            path = self.tasks_dir / f"{task_id}.json"
            path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
            written.append(path)
        keep = {p.name for p in written}
        for old in self.tasks_dir.glob(f"{step}-*.json"):
            if old.name not in keep:
                old.unlink()  # answered or reshaped since the last run
        return written
