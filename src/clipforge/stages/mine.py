"""Stage 3 — Moment mining.

Cheap signals over the whole stream (loudness, chat, speech pace, laughter proxy, shot
changes), then an LLM scan of overlapping transcript windows, then Virality Score, overlap
de-dup and thresholding. Output: candidates.json (kept + rejected with rule ids) and
signals.npz for later stages.

Per-window LLM results are cached under work/<job>/_cache/mine/ (keyed by the prompt hash) so a
crash/quota error resumes at the next window.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from clipforge.asr.types import Transcript
from clipforge.campaign import apply_to_clips, load_campaign
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentContext, input_hash
from clipforge.log import get_logger
from clipforge.mining import scan, score, signals
from clipforge.runner import REGISTRY

MINE_CACHE_VERSION = 1


def _channel_notes(brief, rules) -> str:
    """Extra prompt lines from the brief and the campaign rules (they change what a good clip is)."""
    lines = []
    if rules is not None and rules.selection_notes:
        lines.append(f"Campaign requirement for every clip ({rules.campaign or 'campaign'}): {rules.selection_notes}")
    if rules is not None and rules.banned:
        lines.append("Never pick moments containing: " + "; ".join(rules.banned))
    if brief is not None:
        if brief.niche:
            lines.append(f"Channel niche: {brief.niche}.")
        if brief.notes:
            lines.append(f"Owner's notes: {brief.notes}")
    return "\n".join(lines)


@REGISTRY.register("mine", config_sections=("llm", "mine", "clips", "brief", "gameplay"), version=2)
def run(job: Job, out: Path, *, client: llm.LlmClient | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    if cfg.gameplay.enabled:  # gameplay montage mode (--montage)
        from clipforge.stages import gameplay
        return gameplay.mine(job, out, client=client)
    ingest, tdir = job.stage_dir("ingest"), job.stage_dir("transcribe")
    source = json.loads((ingest / "source.json").read_text())
    duration = source["duration_s"]
    tr = Transcript.model_validate_json((tdir / "transcript.json").read_text())

    chat_file = ingest / "chat.jsonl" if (ingest / "chat.jsonl").exists() else None
    curves: dict[str, np.ndarray | None] = {
        "loudness": signals.loudness_curve(ingest / "audio.wav", duration),
        "chat": signals.chat_curve(chat_file, duration),
        "speech_rate": signals.speech_rate_curve(tr.words, duration),
        "laughter": signals.laughter_curve(tr.words, duration),
    }
    chat_raw = signals.chat_rate(chat_file, duration)
    cuts: list[float] = []
    if cfg.mine.scenes and source.get("height"):
        try:
            cuts = signals.scene_cuts(Path(source["path"]), threshold=cfg.mine.scene_threshold)
        except RuntimeError as exc:
            log.info("mine.scenes_failed", error=str(exc)[:200])
    log.info("mine.signals", chat=curves["chat"] is not None, scene_cuts=len(cuts))

    rules = load_campaign(job)
    clips = apply_to_clips(cfg.clips, rules)  # precedence: campaign document > brief > config (D-21)
    extra = _channel_notes(cfg.brief, rules)
    client = client or llm.make_client(
        provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
        agent=AgentContext(job.work_dir, "mine", cfg.brief, cfg.llm.agent_bundle))
    system = llm.load_playbook()
    skip_cold = cfg.mine.skip_cold_windows if cfg.mine.skip_cold_windows is not None else cfg.llm.provider == "agent"
    windows = scan.make_windows(duration, length=cfg.mine.window_minutes * 60, overlap=cfg.mine.overlap_seconds)
    cache = job.work_dir / "_cache" / "mine" / hashlib.sha1(json.dumps(
        [MINE_CACHE_VERSION, cfg.llm.scan_model, cfg.mine.window_minutes, cfg.mine.overlap_seconds,
         clips.model_dump(mode="json"), extra, tr.model_dump(include={"backend", "model", "duration_s"})],
        sort_keys=True).encode()).hexdigest()[:10]
    cache.mkdir(parents=True, exist_ok=True)

    # Pass 1: window answers are cached per request (keyed by the prompt's hash, so a changed
    # transcript, glossary, playbook or brief is asked again). Uncached windows become one batch, which the
    # agent answers in a single pause; plain providers are checkpointed window by window.
    found: dict[int, list[scan.Candidate]] = {}
    requests: list[llm.LlmRequest] = []
    spans: dict[str, tuple[int, float, float, Path]] = {}
    skipped = 0
    for n, (a, b) in enumerate(windows):
        peaks = signals.window_peak(curves, a, b)
        if skip_cold and peaks and max(peaks.values()) < cfg.mine.cold_below:
            skipped += 1
            continue
        heat = ", ".join(f"{k} peak {v:.2f}" for k, v in peaks.items()) or "none"
        if spikes := signals.spikes_text(signals.chat_spikes(chat_raw, a, b)):
            heat += "\n" + spikes
        req = scan.window_request(f"win_{n:04d}", cfg.llm.scan_model, system, tr, a, b, heat, clips, extra)
        f = cache / f"win_{n:04d}_{input_hash(req)[:12]}.json"
        if f.exists():
            found[n] = [scan.Candidate.model_validate(c) for c in json.loads(f.read_text())]
            continue
        requests.append(req)
        spans[req.key] = (n, a, b, f)

    def store(key: str, res) -> None:
        n, a, b, f = spans[key]
        found[n] = scan.keep_in_window(res, a, b)
        f.write_text(json.dumps([c.model_dump() for c in found[n]]))
        log.info("mine.window", n=n + 1, of=len(windows), found=len(found[n]))

    if requests:
        llm.complete_many(client, requests, on_answer=store)  # raises NeedsAgent until every window is answered

    scored: list[score.Scored] = []
    for n in sorted(found):
        for c in found[n]:
            pk = signals.window_peak(curves, c.start, c.end)
            aud = score.audience_score(pk)
            total, parts = score.virality(c, aud)
            scored.append(score.Scored(c, aud, pk, total, parts))

    kept, rejected = score.select(scored, clips)
    np.savez_compressed(out / "signals.npz", scene_cuts=np.array(cuts),
                        **{k: v for k, v in curves.items() if v is not None})
    doc = {
        "windows": len(windows), "windows_skipped_cold": skipped, "scene_cuts": len(cuts),
        "signals": {k: (v is not None) for k, v in curves.items()} | {"laughter_method": "text-proxy"},
        "candidates": [
            {"rank": i, "score": s.score, "breakdown": s.breakdown, "audience": s.audience,
             "signals": s.signals, **s.cand.model_dump()} for i, s in enumerate(kept, 1)],
        "rejected": rejected,
    }
    (out / "candidates.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    return {"candidates": "candidates.json", "kept": len(kept), "rejected": len(rejected),
            "windows": len(windows), "top_score": kept[0].score if kept else None}
