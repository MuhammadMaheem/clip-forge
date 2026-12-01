"""Virality Score (RULES_PLAYBOOK §3), overlap de-dup (R3.2), thresholding (R3.1)."""

from __future__ import annotations

from dataclasses import dataclass

from clipforge.mining.scan import Candidate

WEIGHTS = {"hook": 25, "standalone": 20, "emotion": 15, "payoff_score": 15, "novelty": 10,
           "audience": 10, "trend": 5}


@dataclass
class Scored:
    cand: Candidate
    audience: float  # 0-10, measured from signals
    signals: dict[str, float]
    score: float
    breakdown: dict[str, float]


def virality(c: Candidate, audience_0_10: float) -> tuple[float, dict[str, float]]:
    factors = {"hook": c.hook, "standalone": c.standalone, "emotion": c.emotion,
               "payoff_score": c.payoff_score, "novelty": c.novelty, "audience": audience_0_10,
               "trend": c.trend}
    parts = {k: round(WEIGHTS[k] * v / 10, 2) for k, v in factors.items()}
    return round(sum(parts.values()), 1), parts


def audience_score(peaks: dict[str, float]) -> float:
    """0-10. Chat is the strongest vote when present; loudness, laughter and pace back it up."""
    w = {"chat": 0.4, "loudness": 0.3, "laughter": 0.15, "speech_rate": 0.15}
    present = {k: v for k, v in peaks.items() if k in w}
    if not present:
        return 0.0
    tot = sum(w[k] for k in present)  # re-normalise when chat/laughter signals are missing
    return round(10 * sum(w[k] * v for k, v in present.items()) / tot, 2)


def overlap_fraction(a: Candidate, b: Candidate) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    return max(0.0, inter) / min(a.end - a.start, b.end - b.start)


def select(scored: list[Scored], clips_cfg) -> tuple[list[Scored], list[dict]]:
    """Returns (kept sorted best-first, rejected with rule ids)."""
    rejected: list[dict] = []

    def rej(s: Scored, rule: str, why: str):
        rejected.append({"source_start": s.cand.start, "source_end": s.cand.end, "title": s.cand.title,
                         "score": s.score, "reason": rule, "detail": why})

    ok: list[Scored] = []
    for s in scored:
        d = s.cand.end - s.cand.start
        if d < clips_cfg.min_seconds * 0.75:
            rej(s, "R4.6", f"{d:.0f}s is below the minimum")
        elif d > clips_cfg.hard_max_seconds:
            rej(s, "R4.6", f"{d:.0f}s exceeds the hard cap")
        else:
            ok.append(s)

    kept: list[Scored] = []
    for s in sorted(ok, key=lambda x: -x.score):
        dup = next((k for k in kept if overlap_fraction(s.cand, k.cand) > 0.4), None)
        if dup:
            rej(s, "R3.2", f"overlaps a higher-scored clip ({dup.score})")
        elif s.score < clips_cfg.min_score:
            rej(s, "R3.1", f"score {s.score} < {clips_cfg.min_score}")
        elif len(kept) >= clips_cfg.max_clips:
            rej(s, "R3.1", "over max_clips")
        else:
            kept.append(s)
    return kept, rejected
