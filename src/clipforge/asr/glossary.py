"""Glossary pass: fix names / terms in the transcript text without touching timings (R6.3)."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from clipforge.asr.types import Word

_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)


def load_terms(terms: list[str], file: Path | None) -> list[str]:
    out = list(terms)
    if file is not None:
        out += [ln.strip() for ln in file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    seen: set[str] = set()
    return [t for t in out if not (t.lower() in seen or seen.add(t.lower()))]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def apply_glossary(words: list[Word], terms: list[str], *, cutoff: float = 0.84, max_window: int = 4) -> tuple[list[Word], int]:
    """Return (corrected words, number of fixes). Timings are preserved.

    ASR often splits or joins names ("streamer x" for "StreamerX"), so every window of up to
    `max_window` consecutive words is compared with each term. When the word counts agree each
    word is rewritten in place; otherwise the window collapses into one word spanning the same
    start..end. Surrounding punctuation is kept."""
    if not terms:
        return words, 0
    targets = [(t, t.split(), _norm(t)) for t in terms if len(_norm(t)) >= 4]

    def best_at(i: int):
        best = None  # (ratio, n, term, parts)
        for n in range(min(max_window, len(words) - i), 0, -1):
            joined = _norm("".join(w.w for w in words[i:i + n]))
            if len(joined) < 4:
                continue
            for term, parts, norm in targets:
                if abs(len(joined) - len(norm)) > max(2, len(norm) // 4):
                    continue
                r = difflib.SequenceMatcher(None, joined, norm).ratio()
                if r >= cutoff and (best is None or r > best[0] + 1e-9):
                    best = (r, n, term, parts)
        return best

    cands = [best_at(i) for i in range(len(words))]
    out: list[Word] = []
    fixes = 0
    i = 0
    while i < len(words):
        best = cands[i]
        # A window that starts one word later and matches better owns those words ("so streamer x").
        if best is not None and any(
                (c := cands[j]) is not None and c[0] > best[0] + 1e-9 for j in range(i + 1, min(i + best[1], len(words)))):
            best = None
        if best is None:
            out.append(words[i])
            i += 1
            continue
        _, n, term, parts = best
        win = words[i:i + n]
        if len(parts) == n:
            new_texts = parts
        else:
            new_texts = [term]
        if len(new_texts) == n:
            for w, part in zip(win, new_texts, strict=True):
                lead, _core, trail = _EDGE.match(w.w).groups()  # type: ignore[union-attr]
                new = f"{lead}{part}{trail}"
                fixes += new != w.w
                out.append(w.model_copy(update={"w": new}))
        else:
            lead = _EDGE.match(win[0].w).group(1)  # type: ignore[union-attr]
            trail = _EDGE.match(win[-1].w).group(3)  # type: ignore[union-attr]
            new = f"{lead}{term}{trail}"
            fixes += new != " ".join(w.w for w in win)
            out.append(win[0].model_copy(update={"w": new, "e": win[-1].e}))
        i += n
    return out, fixes
