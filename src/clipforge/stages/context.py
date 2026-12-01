"""Stage 4 — Context gate (RULES_PLAYBOOK §4).

Every kept candidate from `mine` is asked one question through the agent handoff: would a
stranger understand this with zero prior context (R4.1), and where does the payoff land (R4.3)?
Answers keep, extend the start (max +20 s), add a <= 8-word context overlay, or reject.
Boundaries are snapped to sentence starts/ends and never land inside a word (R4.2).

Output: context/clips.json (ClipPlan list, one body segment each) + context/rejected.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from clipforge.asr.types import Transcript
from clipforge.campaign import apply_to_clips, load_campaign
from clipforge.clip import ClipPlan, Segment, save_clips
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentContext
from clipforge.log import get_logger
from clipforge.runner import REGISTRY

LEAD_IN = 0.12  # seconds of air before the first word
MAX_EXTEND = 20.0  # R4.1
SNAP_RADIUS = 3.0


class ContextAnswer(BaseModel):
    verdict: Literal["keep", "extend", "overlay", "reject"]
    new_start: float | None = Field(None, description="extend: absolute second of the setup sentence start")
    new_end: float | None = Field(None, description="optional later end (absolute second), max +15 s")
    overlay: str = Field("", description="overlay: <= 8-word context line shown on screen (R4.1)")
    payoff_end: float = Field(description="absolute second where the payoff (punchline/reaction) finishes (R4.3)")
    reason: str

    @field_validator("overlay")
    @classmethod
    def _short(cls, v: str) -> str:
        if len(v.split()) > 8:
            raise ValueError("overlay must be at most 8 words (R4.1)")
        return v.strip()


def _word_bounds(tr: Transcript) -> list[tuple[float, float]]:
    return [(w.s, w.e) for w in tr.words]


def _safe(t: float, tr: Transcript, direction: int) -> float:
    """Move t out of any word it falls inside (direction -1 = to the word start, +1 = to its end)."""
    for s, e in _word_bounds(tr):
        if s < t < e:
            return s if direction < 0 else e
    return t


def _snap_start(tr: Transcript, s: float) -> float:
    near = [x.s for x in tr.sentences if abs(x.s - s) <= SNAP_RADIUS]
    if near:
        t = min(near, key=lambda v: abs(v - s))
    else:
        t = next((w.s for w in tr.words if w.s >= s), s)
    prev_end = max((w.e for w in tr.words if w.e <= t), default=0.0)
    return max(0.0, prev_end, round(t - LEAD_IN, 3)) if prev_end < t - LEAD_IN else max(0.0, _safe(t - LEAD_IN, tr, -1))


def _tail(tr: Transcript, e: float, limit: float) -> float:
    nxt = min((w.s for w in tr.words if w.s >= e), default=e + 0.4)
    return round(min(e + 0.4, nxt - 0.05, limit), 3) if nxt - 0.05 > e else e


def _snap_end(tr: Transcript, e: float) -> float:
    near = [x.e for x in tr.sentences if abs(x.e - e) <= SNAP_RADIUS]
    t = min(near, key=lambda v: abs(v - e)) if near else max((w.e for w in tr.words if w.e <= e), default=e)
    return _tail(tr, t, t + 0.4)


def snap_bounds(tr: Transcript, s: float, e: float) -> tuple[float, float]:
    """R4.2: start on a sentence start (minus a short lead-in), end on a sentence end; never mid-word."""
    return _snap_start(tr, s), _snap_end(tr, e)


def end_on_payoff(tr: Transcript, payoff_end: float) -> float:
    """R4.3: end <= 1.5 s after the payoff. Prefer a sentence end in [payoff-0.2, payoff+1.5]
    (R4.2); otherwise the last word that ends inside that span."""
    limit = payoff_end + 1.5
    ends = [x.e for x in tr.sentences if payoff_end - 0.2 <= x.e <= limit]
    if ends:
        return _tail(tr, min(ends), limit)
    t = max((w.e for w in tr.words if w.e <= limit), default=payoff_end)
    return _tail(tr, max(t, min(payoff_end, limit)), limit)


def answer_check(cand_start: float, cand_end: float, duration: float):
    def check(a: ContextAnswer) -> None:
        if a.verdict == "extend":
            if a.new_start is None:
                raise ValueError("R4.1: verdict 'extend' needs new_start")
            if a.new_start < 0 or a.new_start < cand_start - MAX_EXTEND:
                raise ValueError(f"R4.1: new_start {a.new_start} must be >= 0 and at most {MAX_EXTEND:.0f} s "
                                 f"before the candidate start {cand_start}")
        if a.new_end is not None and (a.new_end > min(duration, cand_end + 15) or a.new_end <= cand_start):
            raise ValueError(f"R4.3: new_end {a.new_end} must lie within the candidate and at most 15 s after it")
        lo = a.new_start if a.verdict == "extend" and a.new_start is not None else cand_start
        if a.verdict != "reject" and not (lo < a.payoff_end <= min(duration, cand_end + 15)):
            raise ValueError(f"R4.3: payoff_end {a.payoff_end} must lie inside the clip ({lo}-{cand_end + 15})")
    return check


def _lines(tr: Transcript, a: float, b: float) -> str:
    return "\n".join(f"[{s.s:.1f}] {s.speaker + ': ' if s.speaker else ''}{s.text}"
                     for s in tr.sentences if s.e > a and s.s < b) or "(no speech)"


def build_prompt(tr: Transcript, c: dict, clips_cfg) -> str:
    s, e = c["start"], c["end"]
    return (
        f"Context gate for one short-form clip candidate (RULES_PLAYBOOK §4).\n"
        f"Title: {c['title']}\nCategory: {c['category']}\nHook line: {c['hook_line']}\nPayoff: {c['payoff']}\n"
        f"Candidate span: {s:.1f}-{e:.1f} s. Final clip length must be {clips_cfg.min_seconds:.0f}-"
        f"{clips_cfg.story_max_seconds:.0f} s (owner minimum is firm).\n"
        f"Decide: keep | extend (new_start = an earlier sentence start, at most {MAX_EXTEND:.0f} s earlier, "
        f"when the setup is missing or the clip is too short) | overlay (<= 8 words of on-screen context) | "
        f"reject (needs outside context, R3.4). Give payoff_end = the absolute second the punchline/reaction "
        f"finishes; the clip will end <= 1.5 s after it (R4.3). new_end only to include a later payoff.\n"
        f"Use the absolute second values shown in brackets.\n\n"
        f"Lead-in (before the candidate):\n{_lines(tr, s - 25, s)}\n\n"
        f"CANDIDATE:\n{_lines(tr, s, e)}\n\n"
        f"After (possible later payoff):\n{_lines(tr, e, e + 15)}")


@REGISTRY.register("context", config_sections=("llm", "clips", "brief", "gameplay"))
def run(job: Job, out: Path, *, client: llm.LlmClient | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    if cfg.gameplay.enabled:  # gameplay montage mode (--montage)
        from clipforge.stages import gameplay
        return gameplay.context(job, out)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    duration = float(source["duration_s"])
    tr = Transcript.model_validate_json((job.stage_dir("transcribe") / "transcript.json").read_text())
    cands = json.loads((job.stage_dir("mine") / "candidates.json").read_text())["candidates"]
    clips_cfg = apply_to_clips(cfg.clips, load_campaign(job))
    client = client or llm.make_client(provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
                                       agent=AgentContext(job.work_dir, "context", cfg.brief, cfg.llm.agent_bundle))
    system = llm.load_playbook()
    reqs = {}
    for c in cands:
        key = f"clip_{c['start']:.1f}"
        reqs[key] = llm.LlmRequest(key=key, model=cfg.llm.rank_model, system=system, schema=ContextAnswer,
                                   user=build_prompt(tr, c, clips_cfg),
                                   check=answer_check(c["start"], c["end"], duration))
    answers = llm.complete_many(client, list(reqs.values())) if reqs else {}

    kept: list[ClipPlan] = []
    rejected: list[dict] = []
    for c in cands:
        key = f"clip_{c['start']:.1f}"
        a: ContextAnswer = answers[key]
        base = {"start": c["start"], "end": c["end"], "title": c["title"]}
        if a.verdict == "reject":
            rejected.append(base | {"reason": f"R4.1: {a.reason}"})
            continue
        try:
            answer_check(c["start"], c["end"], duration)(a)  # plain providers skip the agent-side check
        except ValueError as exc:
            rejected.append(base | {"reason": str(exc)})
            continue
        start = _snap_start(tr, a.new_start if a.verdict == "extend" and a.new_start is not None else c["start"])
        end = end_on_payoff(tr, a.payoff_end)
        length = end - start
        if length < clips_cfg.min_seconds or length > clips_cfg.story_max_seconds:
            rejected.append(base | {"reason": f"R4.6: {length:.1f} s is outside {clips_cfg.min_seconds:.0f}-"
                                              f"{clips_cfg.story_max_seconds:.0f} s after the context gate"})
            continue
        kept.append(ClipPlan(n=len(kept) + 1, title=c["title"], score=c["score"], category=c["category"],
                             start=start, end=end, segments=[Segment(s=start, e=end)],
                             context_overlay=a.overlay if a.verdict == "overlay" else "",
                             reasons=list(c.get("reasons", [])) + [f"context: {a.verdict}: {a.reason}"]))
    save_clips(out / "clips.json", kept)
    (out / "rejected.json").write_text(json.dumps(rejected, indent=1, ensure_ascii=False))
    log.info("context.done", kept=len(kept), rejected=len(rejected))
    return {"clips": "clips.json", "kept": len(kept), "rejected": len(rejected)}
