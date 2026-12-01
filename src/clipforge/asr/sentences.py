"""Group words into sentences and render SRT."""

from __future__ import annotations

from clipforge.asr.types import Sentence, Word

_END = (".", "?", "!", "…")
_MAX_GAP = 0.9  # a pause this long ends a sentence even without punctuation
_MAX_WORDS = 40
_MAX_SECONDS = 12.0  # unpunctuated speech: split long runs at their biggest pause


def _split_long(words: list[Word], lo: int, hi: int) -> list[tuple[int, int]]:
    """Index ranges [lo, hi] (inclusive) none longer than _MAX_SECONDS, cut at the largest gap."""
    if hi <= lo or words[hi].e - words[lo].s <= _MAX_SECONDS:
        return [(lo, hi)]
    k = max(range(lo, hi), key=lambda i: words[i + 1].s - words[i].e)
    return _split_long(words, lo, k) + _split_long(words, k + 1, hi)


def build_sentences(words: list[Word]) -> list[Sentence]:
    out: list[Sentence] = []
    for lo, hi in _sentence_ranges(words):
        seg = words[lo:hi + 1]
        out.append(Sentence(text=" ".join(x.w for x in seg), s=seg[0].s, e=seg[-1].e,
                            speaker=seg[0].speaker, first_word=lo, last_word=hi))
    return out


def _sentence_ranges(words: list[Word]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        stop = (
            nxt is None
            or w.w.endswith(_END)
            or nxt.s - w.e > _MAX_GAP
            or (w.speaker and nxt.speaker and w.speaker != nxt.speaker)
            or i - start + 1 >= _MAX_WORDS
        )
        if stop:
            ranges.extend(_split_long(words, start, i))
            start = i + 1
    return ranges


def _ts(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(sentences: list[Sentence]) -> str:
    blocks = []
    for n, s in enumerate(sentences, 1):
        who = f"[{s.speaker}] " if s.speaker else ""
        blocks.append(f"{n}\n{_ts(s.s)} --> {_ts(s.e)}\n{who}{s.text}\n")
    return "\n".join(blocks)
