"""Stage 10b — Package (OUTPUT_SPEC): `_processing - <name>/` then an atomic rename to `Completed - <name>/`.

Only clips that passed QA are packaged, renumbered by Virality Score (clip_01 = strongest), so
clip N, caption N and cover N always match. manifest.json is machine-readable (D-07); report.md is
the human review (D-08) with scores, source timestamps, layouts, QA results and rejects.
For the Clip Poster Android app (D-18) every clip also gets captions/caption_NN.txt (exactly what is
posted: TikTok line 1, line 2, hashtags) and the folder gets schedule.csv (clip,date,time, Pakistan time).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

from clipforge.clip import load_clips
from clipforge.job import Job
from clipforge.log import get_logger
from clipforge.runner import REGISTRY


def _hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}"


def _free_name(root: Path, name: str) -> Path:
    path, k = root / f"Completed - {name}", 2
    while path.exists():
        path, k = root / f"Completed - {name} ({k})", k + 1
    return path


def post_at(day: dt.date, hhmm: str, timezone: str = "") -> dt.datetime:
    """A posting slot as an aware datetime: `timezone` (IANA name) or, when empty, this computer's local time."""
    at = dt.datetime.combine(day, dt.time.fromisoformat(hhmm))
    return at.replace(tzinfo=ZoneInfo(timezone)) if timezone else at.astimezone()


def _today(timezone: str) -> dt.date:
    return dt.datetime.now(ZoneInfo(timezone) if timezone else None).date()


def schedule(n: int, times: list[str], today: dt.date, start_in_days: int = 1) -> list[tuple[int, dt.date, str]]:
    """Clips 1..n fill the daily slots in time order, day after day, starting `start_in_days` from today."""
    slots = sorted(times, key=lambda t: dt.time.fromisoformat(t))
    day0 = today + dt.timedelta(days=start_in_days)
    return [(k + 1, day0 + dt.timedelta(days=k // len(slots)), slots[k % len(slots)]) for k in range(n)]


def poster_caption(a: dict) -> str:
    """The text Clip Poster posts. One block with no blank line (blank-line paragraphs that share hashtags
    are read as alternatives by Clip Poster's CaptionParser)."""
    lines = [a["tiktok_line1"].strip(), a["tiktok_line2"].strip(), " ".join(a["hashtags"])]
    return "\n".join(x for x in lines if x) + "\n"


def _report(name: str, rows: list[dict], rejected: list[dict], source: dict) -> str:
    lines = [f"# {name}", "", f"Source: {source.get('path')} · {_hms(source.get('duration_s', 0))}",
             f"Packaged: {time.strftime('%Y-%m-%d %H:%M')} · {len(rows)} clip(s)", "",
             "| # | Title | Score | Length | Source | Layout | Subs | Hook |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['n']:02d} | {r['title']} | {round(r['score'])} | {r['duration_s']:.0f}s | "
                     f"{_hms(r['source_start'])}–{_hms(r['source_end'])} | {', '.join(r['layout'])} | "
                     f"{r['subtitles']} | {r['hook']['type']}: {r['hook']['text']} |")
    if rejected:
        lines += ["", "## Not packaged", ""]
        lines += [f"- {_hms(x.get('start', 0))}–{_hms(x.get('end', 0))} {x.get('title', '')}: {x['reason']}"
                  for x in rejected]
    flagged = [r for r in rows if r["flags"]]
    if flagged:
        lines += ["", "## Flags", ""] + [f"- clip {r['n']:02d}: {'; '.join(r['flags'])}" for r in flagged]
    return "\n".join(lines) + "\n"


@REGISTRY.register("package", config_sections=("paths", "brief", "poster"), version=2)
def run(job: Job, out: Path, *, today: dt.date | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    name = source["stream_name"]
    clips = load_clips(job.stage_dir("hook") / "clips.json")
    qa = json.loads((job.stage_dir("qa") / "qa.json").read_text())
    render = {r["n"]: r for r in json.loads((job.stage_dir("render") / "render.json").read_text())}
    ans_path = job.stage_dir("captions") / "answers.json"
    answers = json.loads(ans_path.read_text()) if ans_path.exists() else {}
    ctx_rej = job.stage_dir("context") / "rejected.json"
    rejected = json.loads(ctx_rej.read_text()) if ctx_rej.exists() else []

    passing = []
    for c in clips:
        q = qa.get(str(c.n), {"passed": False, "checks": {}})
        if q["passed"]:
            passing.append((c, q))
        else:
            fails = "; ".join(f"{k}: {v['detail']}" for k, v in q["checks"].items() if not v["ok"]) or "failed QA"
            rejected.append({"start": c.start, "end": c.end, "title": c.title, "reason": f"QA: {fails}"})
    passing.sort(key=lambda cq: -cq[0].score)
    if not passing:
        (out / "report.md").write_text(_report(name, [], rejected, source))
        raise RuntimeError(f"no clip passed QA; see {out / 'report.md'}")

    root = Path(cfg.brief.output_dir) if cfg.brief and cfg.brief.output_dir else cfg.paths.output_root
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"_processing - {name}"
    if tmp.exists():
        shutil.rmtree(tmp)  # leftover of a crashed run: never looks done
    for sub in ("clips", "captions", "covers"):
        (tmp / sub).mkdir(parents=True)
    rows = []
    for new, (c, q) in enumerate(passing, 1):
        video = job.work_dir / q["file"] if q.get("file") else job.stage_dir("render") / f"clip_{c.n:02d}.mp4"
        shutil.copy2(video, tmp / "clips" / f"clip_{new:02d}.mp4")
        shutil.copy2(job.stage_dir("captions") / f"cover_{c.n:02d}.jpg", tmp / "covers" / f"cover_{new:02d}.jpg")
        md = (job.stage_dir("captions") / f"caption_{c.n:02d}.md").read_text()
        (tmp / "captions" / f"caption_{new:02d}.md").write_text(re.sub(r"^# Clip \d+", f"# Clip {new:02d}", md))
        if f"clip_{c.n:02d}" in answers:
            (tmp / "captions" / f"caption_{new:02d}.txt").write_text(poster_caption(answers[f"clip_{c.n:02d}"]))
        r = render.get(c.n, {})
        rows.append({"n": new, "file": f"clips/clip_{new:02d}.mp4", "title": c.title,
                     "source_start": c.start, "source_end": c.end, "duration_s": r.get("duration_s", c.duration),
                     "score": c.score, "category": c.category, "layout": r.get("layouts", []),
                     "subtitles": r.get("subtitles", "off"),
                     "hook": {"type": c.hook_type, "text": c.hook_text, "variants": c.hook_variants},
                     "segments": [g.model_dump() for g in c.segments],
                     "qa": {"passed": True, "checks": q["checks"]}, "flags": c.flags})
    if cfg.poster.schedule:
        times = (cfg.brief.schedule_times if cfg.brief and cfg.brief.schedule_times else None) or cfg.poster.times
        plan = schedule(len(rows), times, today or _today(cfg.poster.timezone), cfg.poster.start_in_days)
        csv = ["clip,date,time"]
        for (n, day, hhmm), row in zip(plan, rows):
            at = post_at(day, hhmm, cfg.poster.timezone)
            csv.append(f"{n},{day.isoformat()},{at.strftime('%H:%M:%S')}")
            row["post_at"] = at.isoformat()
        (tmp / "schedule.csv").write_text("\n".join(csv) + "\n")
    manifest = {
        "source": {"title": name, "url": (source.get("origin") or {}).get("url", ""), "path": source["path"],
                   "creator": (cfg.brief.creator if cfg.brief else None) or "", "duration_s": source["duration_s"]},
        "run": {"job_id": job.id, "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "config_hash": cfg.section_hash("clips", "reframe", "render", "subtitles", "hook"),
                "models": {"llm": cfg.llm.provider, "faces": "yunet-2023mar"}},
        "clips": rows, "rejected": rejected}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    (tmp / "report.md").write_text(_report(name, rows, rejected, source))
    final = _free_name(root, name)
    os.rename(tmp, final)  # atomic on one filesystem
    log.info("package.done", folder=str(final), clips=len(rows))
    return {"folder": str(final), "clips": len(rows)}
