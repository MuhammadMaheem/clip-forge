"""Stage 5 — Hook engineering (RULES_PLAYBOOK §2, R4.5).

Deterministic: trim the preamble so the first word lands <= 0.5 s in (R2.2), then remove dead air
> 0.35 s as jump cuts, except pauses the agent marks as comedic timing (R4.5).
Agent: three hook variants per clip (cold_open, natural, text_led), ranked, with a <= 7-word
on-screen hook text each (R2.6, R2.7). A cold-open winner prepends a 1-3 s flash-forward of the
peak that never spoils the ending (R2.5).

Output: hook/clips.json, where each ClipPlan's `segments` is the edit decision list in output order.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from clipforge.asr.types import Transcript, Word
from clipforge.campaign import apply_to_clips, load_campaign
from clipforge.clip import ClipPlan, Segment, load_clips, save_clips, snap_to_frames
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentContext
from clipforge.log import get_logger
from clipforge.runner import REGISTRY

FILLERS = {"so", "uh", "um", "umm", "erm", "uhh", "like", "anyway", "anyways", "okay", "ok", "well",
           "alright", "and", "but", "mm", "hmm"}
PAD = 0.08


class HookVariant(BaseModel):
    type: Literal["cold_open", "natural", "text_led"]
    text: str = Field(description="on-screen hook text, <= 7 words, plain, faithful (R2.6, R2.9)")
    cold_open_start: float | None = Field(None, description="cold_open only: absolute second, 1-3 s span")
    cold_open_end: float | None = None

    @field_validator("text")
    @classmethod
    def _short(cls, v: str) -> str:
        if not v.strip() or len(v.split()) > 7:
            raise ValueError("hook text must be 1-7 words (R2.6)")
        return v.strip()


class HookAnswer(BaseModel):
    variants: list[HookVariant] = Field(min_length=3, max_length=3)
    winner: int = Field(ge=0, le=2, description="index of the best variant (R2.7)")
    comedic_pauses: list[float] = Field(default_factory=list,
                                        description="absolute seconds inside pauses to keep (R4.5)")

    @model_validator(mode="after")
    def _types(self):
        if sorted(v.type for v in self.variants) != ["cold_open", "natural", "text_led"]:
            raise ValueError("give exactly one cold_open, one natural and one text_led variant (R2.7)")
        return self


def _norm(w: str) -> str:
    return re.sub(r"[^a-z']", "", w.lower())


def trim_preamble(words: list[Word], s: float, max_skip: int = 6) -> float:
    """R2.2: skip leading fillers and silence; the first kept word starts 0.1 s after the new start."""
    ahead = [w for w in words if w.s >= s - 0.01]
    skipped = 0
    for w in ahead:
        if _norm(w.w) in FILLERS and skipped < max_skip:
            skipped += 1
            continue
        prev_end = max((p.e for p in words if p.e <= w.s), default=0.0)
        return round(max(w.s - 0.1, prev_end, s if skipped == 0 and w.s - s <= 0.5 else 0.0), 3)
    return s


def remove_dead_air(words: list[Word], s: float, e: float, keep: list[float], gap: float = 0.35,
                    pad: float = PAD) -> list[Segment]:
    """R4.5: cut word gaps longer than `gap` (keeping `pad` either side) unless a kept pause lies inside."""
    inside = [w for w in words if w.s >= s - 0.01 and w.e <= e + 0.01]
    segs: list[Segment] = []
    cur = s
    for a, b in zip(inside, inside[1:]):
        if b.s - a.e > gap and not any(a.e <= k <= b.s for k in keep):
            segs.append(Segment(s=round(cur, 3), e=round(a.e + pad, 3)))
            cur = b.s - pad
    segs.append(Segment(s=round(cur, 3), e=round(e, 3)))
    return [g for g in segs if g.e - g.s > 0.05]


def answer_check(start: float, end: float):
    def check(a: HookAnswer) -> None:
        for v in a.variants:
            if v.type != "cold_open":
                continue
            if v.cold_open_start is None or v.cold_open_end is None:
                raise ValueError("R2.5: the cold_open variant needs cold_open_start and cold_open_end")
            span = v.cold_open_end - v.cold_open_start
            if not (0.9 <= span <= 3.2):
                raise ValueError(f"R2.5: cold open must be 1-3 s long, got {span:.2f} s")
            if v.cold_open_start < start or v.cold_open_end > end:
                raise ValueError(f"R2.5: cold open must lie inside the clip ({start:.1f}-{end:.1f})")
            if v.cold_open_end > start + 0.8 * (end - start):
                raise ValueError("R2.5: cold open comes from the last 20 % of the clip and would spoil the "
                                 "punchline; tease an earlier peak")
    return check


def _snap_span(words: list[Word], a: float, b: float) -> tuple[float, float]:
    s = next((w.s for w in words if w.e > a), a)
    e = max((w.e for w in words if w.s < b), default=b)
    return round(max(s - 0.05, 0.0), 3), round(e + 0.05, 3)


def build_prompt(tr: Transcript, c: ClipPlan) -> str:
    lines = "\n".join(f"[{s.s:.1f}] {s.speaker + ': ' if s.speaker else ''}{s.text}"
                      for s in tr.sentences if s.e > c.start and s.s < c.end)
    return (
        f"Hook engineering for clip {c.n:02d}: \"{c.title}\" ({c.category}), {c.start:.1f}-{c.end:.1f} s "
        f"(RULES_PLAYBOOK §2).\n"
        f"Write exactly 3 variants: cold_open (pick the single strongest 1-3 s line/reaction from the first 80 % "
        f"of the clip as a flash-forward; give its absolute cold_open_start/cold_open_end; tease, never the full "
        f"punchline, R2.5), natural (the clip's own first line is strong enough), text_led (on-screen text does "
        f"the work). Each has an on-screen text of at most 7 words: curiosity or stakes, faithful to what "
        f"happens (R2.6, R2.9). Pick the winner on instant clarity, curiosity, emotion and faithfulness (R2.7). "
        f"List comedic_pauses (absolute seconds inside silences that must NOT be cut, R4.5); usually none.\n"
        f"{('Context overlay already planned: ' + c.context_overlay) if c.context_overlay else ''}\n"
        f"TRANSCRIPT\n{lines}")


def pick_winner(default: int, n_variants: int, override: int | None) -> int:
    """The owner's review choice wins when it names an existing variant."""
    return override if override is not None and 0 <= override < n_variants else default


@REGISTRY.register("hook", config_sections=("llm", "clips", "hook", "brief", "gameplay"), version=2)
def run(job: Job, out: Path, *, client: llm.LlmClient | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    if cfg.gameplay.enabled:  # gameplay montage mode (--montage)
        from clipforge.stages import gameplay
        return gameplay.hook(job, out, client=client)
    tr = Transcript.model_validate_json((job.stage_dir("transcribe") / "transcript.json").read_text())
    clips = load_clips(job.stage_dir("context") / "clips.json")
    fps = json.loads((job.stage_dir("ingest") / "source.json").read_text()).get("fps") or "30/1"
    clips_cfg = apply_to_clips(cfg.clips, load_campaign(job))
    client = client or llm.make_client(provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
                                       agent=AgentContext(job.work_dir, "hook", cfg.brief, cfg.llm.agent_bundle))
    system = llm.load_playbook()
    reqs = [llm.LlmRequest(key=f"clip_{c.n:02d}", model=cfg.llm.rank_model, system=system, schema=HookAnswer,
                           user=build_prompt(tr, c), check=answer_check(c.start, c.end)) for c in clips]
    answers = llm.complete_many(client, reqs) if reqs else {}

    ov_path = job.work_dir / "review_overrides.json"  # owner's hook pick from `clipforge review`
    overrides = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    done: list[ClipPlan] = []
    for c in clips:
        a: HookAnswer = answers[f"clip_{c.n:02d}"]
        a = a.model_copy(update={"winner": pick_winner(a.winner, len(a.variants), overrides.get(f"clip_{c.n:02d}"))})
        try:  # a cold open that breaks R2.5 falls back to the first non-cold-open variant
            answer_check(c.start, c.end)(a)
        except ValueError:
            a = a.model_copy(update={"winner": next(i for i, v in enumerate(a.variants) if v.type != "cold_open")})
        win = a.variants[a.winner]
        start = trim_preamble(tr.words, c.start)
        body: list[Segment] = []
        for gap in (cfg.hook.dead_air_gap, 0.8, float("inf")):  # never cut below the owner's minimum length
            body = remove_dead_air(tr.words, start, c.end, a.comedic_pauses, gap=gap)
            cold = 0.0
            if win.type == "cold_open":
                cs, ce = _snap_span(tr.words, win.cold_open_start, win.cold_open_end)
                cold = ce - cs
            if sum(g.e - g.s for g in body) + cold >= clips_cfg.min_seconds:
                break
        segs = list(body)
        if win.type == "cold_open":
            segs.insert(0, Segment(s=cs, e=ce, kind="cold_open"))
        segs = snap_to_frames(c.model_copy(update={"segments": segs}), fps).segments  # one frame-exact EDL
        plan = c.model_copy(update={
            "segments": segs, "hook_type": win.type,
            "hook_text": win.text if cfg.hook.burn_hook_text else "",
            "hook_variants": [v.model_dump() | {"winner": i == a.winner} for i, v in enumerate(a.variants)],
            "comedic_pauses": a.comedic_pauses})
        if plan.duration < clips_cfg.min_seconds:
            plan.flags.append(f"short: {plan.duration:.1f} s after cuts (R4.6)")
        done.append(plan)
        log.info("hook.clip", clip=c.n, hook=win.type, segments=len(segs), duration=plan.duration)
    save_clips(out / "clips.json", done)
    (out / "variants.json").write_text(json.dumps({f"clip_{c.n:02d}": c.hook_variants for c in done}, indent=1,
                                                  ensure_ascii=False))
    return {"clips": "clips.json", "count": len(done)}
