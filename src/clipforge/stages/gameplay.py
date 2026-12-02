"""Gameplay montage mode (`--montage`): the gameplay branch of the transcribe, mine, context, hook and
reframe stages. Those stages call into here when `config.gameplay.enabled` is on; with it off nothing in
this module runs.

Flow: no ASR (game audio is not speech) -> hotspots from picture + audio signals, judged by the agent from
contact sheets -> the best moments are compiled into montages (one ClipPlan each, one segment per moment)
-> hook text -> one static crosshair crop for the whole video, so every moment shares one framing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pydantic import BaseModel, Field, field_validator

from clipforge.asr import sentences
from clipforge.asr.types import Transcript
from clipforge.clip import ClipFraming, ClipPlan, Panel, Segment, Shot, save_clips, save_framings, snap_to_frames
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentContext, input_hash
from clipforge.log import get_logger
from clipforge.mining import gameplay as gp
from clipforge.mining import scan, score, signals

CACHE_VERSION = 1
COLD_OPEN_S = 1.8
OUT_W, OUT_H = 1080, 1920


# -- transcribe ---------------------------------------------------------------------------------
def empty_transcript(duration: float) -> Transcript:
    """Game audio is not speech: Whisper would invent words from gunfire. Downstream stages read an empty
    transcript as "no speech" (subtitles off, no first-word check)."""
    return Transcript(language=None, duration_s=duration, backend="none", model="gameplay", alignment="native",
                      diarization="none: gameplay montage", words=[], sentences=[])


def transcribe(job: Job, out: Path) -> dict:
    duration = json.loads((job.stage_dir("ingest") / "source.json").read_text())["duration_s"]
    tr = empty_transcript(duration)
    (out / "transcript.json").write_text(tr.model_dump_json(indent=1))
    (out / "transcript.srt").write_text(sentences.to_srt([]))
    get_logger(job).info("asr.skipped", reason="gameplay montage: game audio only (set gameplay.commentary to transcribe)")
    return {"transcript": "transcript.json", "srt": "transcript.srt", "words": 0, "sentences": 0, "language": None,
            "backend": "none", "alignment": "native", "diarization": tr.diarization, "speakers": [],
            "glossary_fixes": 0}


# -- mine ---------------------------------------------------------------------------------------
def _signals(job: Job, video: Path, wav: Path, duration: float, log, scan: str = "auto") -> dict[str, np.ndarray]:
    st = video.stat()
    key = hashlib.sha1(f"{CACHE_VERSION}|{scan}|{video}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:10]
    f = job.work_dir / "_cache" / "gameplay" / f"signals-{key}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    log.info("gameplay.signals", video=video.name, duration_s=round(duration))
    vs = gp.video_signals(video, duration, scan)
    data = {"motion": vs.motion, "hud": vs.hud, "cuts": np.array(vs.cuts), "impact": gp.impact_curve(wav, duration)}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **data)
    return data


def window_prompt(a: float, b: float, hots: list[gp.Hotspot], sheets: dict[float, Path], cfg_gp) -> str:
    rows = "\n".join(
        f"[{h.t:.0f}] peak at {h.t:.0f}s, suggested {h.start:.1f}-{h.end:.1f}s; impact {h.impact:.2f}, motion "
        f"{h.motion:.2f}, hud {h.hud:.2f}\n    contact sheet: {sheets[h.t]}" for h in hots)
    return (
        f"Judge gameplay highlights in the {(b - a) / 60:.0f}-minute window {a:.0f}-{b:.0f}s of a game video "
        f"(shooter footage; the audio is game sound, there is no commentary to read).\n"
        f"Each hotspot below was found from the audio and picture signals. Open its contact sheet image (8 frames "
        f"left to right, top to bottom, each labelled with its second on the source timeline) and decide whether "
        f"a real highlight happens: a kill or multi-kill, a clutch, a long-range or sniper shot, a near death, an "
        f"explosion, a funny fail. Walking, menus, loading, plain traversal and empty firefights are NOT highlights; "
        f"return no candidate for them.\n"
        f"For each highlight give start/end in absolute source seconds ({cfg_gp.moment_min:.0f}-{cfg_gp.moment_max:.0f} s "
        f"long; start a second or two before the action builds, end right after the payoff; never cross a hard cut "
        f"into another clip; stay near the suggested bounds unless the frames show better ones). hook_line = what "
        f"is on screen in the first seconds; payoff = what the viewer gets (the kill, the reaction). Score 0-10 per "
        f"factor, honestly (most are 3-6): hook = how instantly exciting the first 2 s are, standalone = readable "
        f"with no context, emotion = intensity, payoff_score = how satisfying the outcome, novelty = how rare, "
        f"trend = how typical of what the genre rewards. category: clutch (kills, streaks, snipes), rage_fail "
        f"(fails, deaths), funny, or other.\n"
        f"At most {len(hots)} candidates; candidates must lie inside the window.\n\nHOTSPOTS\n{rows}")


def mine(job: Job, out: Path, *, client: llm.LlmClient | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    g = cfg.gameplay
    ingest = job.stage_dir("ingest")
    source = json.loads((ingest / "source.json").read_text())
    duration, video = float(source["duration_s"]), Path(source["path"])
    sig = _signals(job, video, ingest / "audio.wav", duration, log, g.scan)
    cuts = sig["cuts"].tolist()
    impact, motion, hud = sig["impact"], sig["motion"], sig["hud"]
    action = gp.action_curve(impact, motion, hud)
    hots = gp.pick_hotspots(action, impact, motion, hud, cuts, duration, gap=g.peak_gap, lo=g.moment_min,
                            hi=g.moment_max)
    hots = hots[:g.max_hotspots]  # pick_hotspots returns them strongest first
    log.info("gameplay.hotspots", found=len(hots), cuts=len(cuts))

    client = client or llm.make_client(
        provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
        agent=AgentContext(job.work_dir, "mine", cfg.brief, cfg.llm.agent_bundle))
    system = llm.load_playbook()
    cache = job.work_dir / "_cache" / "mine" / hashlib.sha1(json.dumps(
        [CACHE_VERSION, cfg.llm.scan_model, g.model_dump(mode="json")], sort_keys=True).encode()).hexdigest()[:10]
    cache.mkdir(parents=True, exist_ok=True)
    sheet_dir = (job.work_dir / "_cache" / "gameplay" / "sheets").resolve()  # the agent opens these by path

    windows = scan.make_windows(duration, length=g.window_minutes * 60, overlap=10.0)
    found: dict[int, list[scan.Candidate]] = {}
    requests: list[llm.LlmRequest] = []
    spans: dict[str, tuple[int, float, float, Path]] = {}
    for n, (a, b) in enumerate(windows):
        inside = sorted((h for h in hots if a <= h.t < b), key=lambda h: -h.action)[:g.hotspots_per_window]
        if not inside:
            continue
        inside.sort(key=lambda h: h.t)
        sheets = {h.t: sheet_dir / f"hot_{int(h.t):06d}_{int(h.start)}_{int(h.end)}.jpg" for h in inside}
        req = llm.LlmRequest(key=f"win_{n:04d}", model=cfg.llm.scan_model, system=system, schema=scan.WindowResult,
                             user=window_prompt(a, b, inside, sheets, g),
                             check=(lambda res, a=a, b=b: scan.check_in_window(res, a, b)))
        f = cache / f"win_{n:04d}_{input_hash(req)[:12]}.json"
        if f.exists():
            found[n] = [scan.Candidate.model_validate(c) for c in json.loads(f.read_text())]
            continue
        for h in inside:  # the agent opens these files: make them only for windows it still has to answer
            gp.contact_sheet(video, max(0.0, h.start - 1.0), min(duration, h.end + 1.0), sheets[h.t])
        requests.append(req)
        spans[req.key] = (n, a, b, f)

    def store(key: str, res) -> None:
        n, a, b, f = spans[key]
        found[n] = scan.keep_in_window(res, a, b)
        f.write_text(json.dumps([c.model_dump() for c in found[n]]))
        log.info("mine.window", n=n + 1, of=len(windows), found=len(found[n]))

    if requests:
        llm.complete_many(client, requests, on_answer=store)  # raises NeedsAgent until every window is answered

    curves = {"action": action, "impact": signals.rank_norm(impact), "motion": signals.rank_norm(motion),
              "hud": signals.rank_norm(hud)}
    scored: list[score.Scored] = []
    for n in sorted(found):
        for c in found[n]:
            s, e = gp.snap_edges(video, c.start, c.end, cuts, duration)
            if e - s < g.moment_min * 0.75:
                s, e = c.start, c.end
            c = c.model_copy(update={"start": s, "end": e})
            pk = signals.window_peak(curves, c.start, c.end)
            aud = round(10 * pk.get("action", 0.0), 2)
            total, parts = score.virality(c, aud)
            scored.append(score.Scored(c, aud, pk, total, parts))
    pool_cfg = SimpleNamespace(min_seconds=g.moment_min, hard_max_seconds=g.moment_max * 1.5,
                               min_score=g.min_score, max_clips=80)
    kept, rejected = score.select(scored, pool_cfg)
    np.savez_compressed(out / "signals.npz", scene_cuts=np.array(cuts), **curves)
    doc = {"windows": len(windows), "hotspots": len(hots), "scene_cuts": len(cuts), "mode": "gameplay-montage",
           "signals": {"action": True, "impact": True, "motion": True, "hud": True},
           "candidates": [{"rank": i, "score": s.score, "breakdown": s.breakdown, "audience": s.audience,
                           "signals": s.signals, **s.cand.model_dump()} for i, s in enumerate(kept, 1)],
           "rejected": rejected}
    (out / "candidates.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    return {"candidates": "candidates.json", "kept": len(kept), "rejected": len(rejected), "windows": len(windows),
            "top_score": kept[0].score if kept else None}


# -- context: compile moments into montages -----------------------------------------------------
def pick_montages(pool: list[dict], g) -> list[list[dict]]:
    """Greedy fill, best moments first: each montage takes moments (non-overlapping by construction) until
    `montage_max` (minus the cold open) is reached. Later montages must still reach `montage_min`."""
    budget = g.montage_max - (COLD_OPEN_S if g.cold_open else 0.0)
    remaining = sorted(pool, key=lambda m: -m["score"])
    out: list[list[dict]] = []
    while remaining and len(out) < g.max_montages:
        chosen, total = [], 0.0
        for m in remaining:
            d = m["end"] - m["start"]
            if total + d <= budget:
                chosen.append(m)
                total += d
        if not chosen or (out and total + (COLD_OPEN_S if g.cold_open else 0) < g.montage_min):
            break
        out.append(chosen)
        remaining = [m for m in remaining if m not in chosen]
    return out


def order_moments(moments: list[dict], order: str) -> list[dict]:
    if order == "chronological":
        return sorted(moments, key=lambda m: m["start"])
    return sorted(moments, key=lambda m: m["score"])  # build up: the best moment lands last


def cold_open_segment(best: dict, action: np.ndarray | None) -> Segment:
    """1.8 s around the strongest second of the best moment (the flash-forward hook)."""
    s, e = best["start"], best["end"]
    if action is not None and action.size:
        lo, hi = int(s), min(action.size, int(np.ceil(e)) + 1)
        peak = float(lo + int(np.argmax(action[lo:hi]))) if hi > lo else (s + e) / 2
    else:
        peak = (s + e) / 2
    a = min(max(s, peak - COLD_OPEN_S / 2), max(s, e - COLD_OPEN_S))
    return Segment(s=round(a, 3), e=round(min(e, a + COLD_OPEN_S), 3), kind="cold_open")


def compile_montages(pool: list[dict], g, fps: str, action: np.ndarray | None = None) -> list[ClipPlan]:
    plans: list[ClipPlan] = []
    for chosen in pick_montages(pool, g):
        ordered = order_moments(chosen, g.order)
        best = max(chosen, key=lambda m: m["score"])
        segs = [Segment(s=m["start"], e=m["end"]) for m in ordered]
        cold = g.cold_open
        if cold:
            segs.insert(0, cold_open_segment(best, action))
        plan = ClipPlan(
            n=len(plans) + 1, title=best["title"], score=best["score"], category=best.get("category", "clutch"),
            start=min(m["start"] for m in chosen), end=max(m["end"] for m in chosen), segments=segs,
            hook_type="cold_open" if cold else "text_led", flags=["montage"],
            reasons=[f"moment {m['start']:.1f}-{m['end']:.1f}s ({m['score']}): {m['title']} - {m.get('payoff', '')}"
                     for m in ordered])
        plan = plan.model_copy(update={"segments": snap_to_frames(plan, fps).segments})
        if plan.duration < g.montage_min - 1.0:
            plan.flags.append(f"short: {plan.duration:.1f} s, only {len(chosen)} moment(s) above the score floor")
        plans.append(plan)
    return plans


def context(job: Job, out: Path) -> dict:
    cfg, log = job.config, get_logger(job)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    cands = json.loads((job.stage_dir("mine") / "candidates.json").read_text())["candidates"]
    sig = job.stage_dir("mine") / "signals.npz"
    action = np.load(sig)["action"] if sig.exists() else None
    plans = compile_montages(cands, cfg.gameplay, source.get("fps") or "60/1", action)
    save_clips(out / "clips.json", plans)
    (out / "rejected.json").write_text("[]")
    log.info("context.montages", montages=len(plans), moments=sum(len(p.segments) for p in plans))
    return {"clips": "clips.json", "kept": len(plans), "rejected": 0}


# -- hook ---------------------------------------------------------------------------------------
class MontageHook(BaseModel):
    text: str = Field(description="on-screen hook text, <= 7 words, plain and faithful to what the video shows")

    @field_validator("text")
    @classmethod
    def _short(cls, v: str) -> str:
        if not v.strip() or len(v.split()) > 7:
            raise ValueError("hook text must be 1-7 words (R2.6)")
        return v.strip()


def hook_prompt(c: ClipPlan) -> str:
    return (f"Hook text for gameplay montage {c.n:02d}: \"{c.title}\" ({c.duration:.0f} s, "
            f"{len(c.segments) - (c.hook_type == 'cold_open')} moments"
            f"{', opening with a flash of the best kill' if c.hook_type == 'cold_open' else ''}).\n"
            f"Write ONE on-screen hook of at most 7 words that makes a stranger keep watching: stakes or curiosity "
            f"(\"Wait for the last kill\", \"He had no idea\"), faithful to what the moments show (R2.6, R2.9), no "
            f"clickbait the video cannot pay off.\nMOMENTS\n" + "\n".join(c.reasons))


def hook(job: Job, out: Path, *, client: llm.LlmClient | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    clips = _load(job.stage_dir("context") / "clips.json")
    client = client or llm.make_client(provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
                                       agent=AgentContext(job.work_dir, "hook", cfg.brief, cfg.llm.agent_bundle))
    system = llm.load_playbook()
    reqs = [llm.LlmRequest(key=f"clip_{c.n:02d}", model=cfg.llm.rank_model, system=system, schema=MontageHook,
                           user=hook_prompt(c)) for c in clips]
    answers = llm.complete_many(client, reqs) if reqs else {}
    done: list[ClipPlan] = []
    for c in clips:
        a: MontageHook = answers[f"clip_{c.n:02d}"]
        plan = c.model_copy(update={
            "hook_text": a.text if cfg.hook.burn_hook_text else "",
            "hook_variants": [{"type": c.hook_type, "text": a.text, "winner": True}]})
        done.append(plan)
        log.info("hook.montage", clip=c.n, segments=len(plan.segments), duration=plan.duration)
    save_clips(out / "clips.json", done)
    (out / "variants.json").write_text(json.dumps({f"clip_{c.n:02d}": c.hook_variants for c in done}, indent=1,
                                                  ensure_ascii=False))
    return {"clips": "clips.json", "count": len(done)}


def _load(path: Path) -> list[ClipPlan]:
    from clipforge.clip import load_clips
    return load_clips(path)


# -- reframe: the crosshair crop ----------------------------------------------------------------
def crosshair_panel(src_w: int, src_h: int, focus_x: float = 0.5) -> Panel:
    """Full-height 9:16 column centred on the crosshair column. Sources narrower than 9:16 stay whole."""
    w = min(src_w, int(src_h * OUT_W / OUT_H) // 2 * 2)
    x = int(min(max(src_w * focus_x - w / 2, 0), src_w - w)) // 2 * 2
    return Panel(x=x, y=0, w=w, h=src_h)


def reframe(job: Job, out: Path) -> dict:
    """One static crop for every shot of every montage: identical framing is what makes moments from
    different matches (or different players) read as one video."""
    cfg = job.config
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    src_w, src_h = int(source["width"]), int(source["height"])
    panel = crosshair_panel(src_w, src_h, cfg.gameplay.focus_x)
    clips = _load(job.stage_dir("hook") / "clips.json")
    framings = [ClipFraming(n=c.n, src_w=src_w, src_h=src_h,
                            shots=[Shot(t0=0.0, t1=c.duration, layout="screen_focus", panels=[panel])],
                            notes=[f"crosshair crop {panel.w}x{panel.h} at x={panel.x}",
                                   f"upscale={OUT_W / panel.w:.2f}x"]) for c in clips]
    save_framings(out / "framing.json", framings)
    return {"framing": "framing.json", "clips": len(framings)}
