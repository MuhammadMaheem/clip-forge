"""Word-by-word karaoke subtitles + on-screen hook text as ASS, burned with libass (D-06, RULES_PLAYBOOK §6).

One Dialogue event per spoken word: the whole line is shown, the current word is highlighted and
popped slightly. Words are placed on the OUTPUT timeline through the clip's EDL; words that fall
in removed gaps are dropped.
"""

from __future__ import annotations

import re
from typing import Literal

from clipforge.asr.types import Word
from clipforge.clip import ClipFraming, ClipPlan

MAX_CHARS = 15  # ~1000 px of 92 px Montserrat ExtraBold uppercase; keeps one line inside 1080 px
LINE_GAP = 0.4


def _t(sec: float) -> str:
    cs = int(round(max(0.0, sec) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def _bgr(hex_rgb: str) -> str:
    h = hex_rgb.lstrip("#")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _clean(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\\", "/")


def place_words(clip: ClipPlan, words: list[Word]) -> list[tuple[float, float, str, int]]:
    """(out_start, out_end, text, segment index) for every word inside a kept segment."""
    out, pos = [], 0.0
    for i, g in enumerate(clip.segments):
        for w in words:
            mid = (w.s + w.e) / 2
            if g.s <= mid < g.e:
                out.append((pos + max(w.s, g.s) - g.s, pos + min(w.e, g.e) - g.s, w.w, i))
        pos += g.e - g.s
    return out


def _lines(placed, per_line: int) -> list[list[tuple[float, float, str, int]]]:
    lines: list[list] = []
    for wd in placed:
        cur = lines[-1] if lines else None
        if (cur is None or len(cur) >= per_line or wd[3] != cur[-1][3] or wd[0] - cur[-1][1] > LINE_GAP
                or re.search(r"[.?!,;:]$", cur[-1][2])
                or len(" ".join(x[2] for x in cur + [wd])) > MAX_CHARS and cur):
            lines.append([wd])
        else:
            cur.append(wd)
    return lines


def _sub_y(framing: ClipFraming, t: float) -> int:
    shot = next((s for s in framing.shots if s.t0 <= t < s.t1), framing.shots[-1] if framing.shots else None)
    if shot is None:
        return 1250
    if shot.layout == "split_stack":
        return 960  # on the seam, never across the bottom speaker's face (R6.5)
    if shot.layout == "gameplay_facecam":
        return shot.panels[1].out_y - 70 if len(shot.panels) > 1 else 1100
    return 1250  # inside the 1050-1400 subtitle safe band (RULES_PLAYBOOK §1)


def subtitle_decision(mode: str, words: list[Word], clip: ClipPlan) -> Literal["on", "off"]:
    """R6.2: auto = on when speech covers more than 30 % of the clip."""
    if mode in ("on", "off"):
        return mode  # type: ignore[return-value]
    placed = place_words(clip, words)
    speech = sum(e - s for s, e, _, _ in placed)
    return "on" if clip.duration and speech / clip.duration > 0.30 else "off"


def _header(cfg_sub, hook_size: int = 104) -> str:
    white, black, shadow = "&H00FFFFFF", "&H00000000", "&H96000000"
    return (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Sub,{cfg_sub.font},{cfg_sub.size},{white},{white},{black},{shadow},0,0,0,0,100,100,1,0,1,8,4,5,"
        f"40,40,0,1\n"
        f"Style: Hook,{cfg_sub.font},{hook_size},{white},{white},&H00000000,&H00000000,0,0,0,0,100,100,0,0,3,22,0,5,"
        f"60,60,0,1\n"
        f"Style: Context,{cfg_sub.font},64,{white},{white},{black},{shadow},0,0,0,0,100,100,0,0,1,6,3,5,60,60,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")


def _wrap_hook(text: str, max_chars: int = 16) -> str:
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > max_chars:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return "\\N".join(out + [cur])


def build(clip: ClipPlan, words: list[Word], framing: ClipFraming, cfg_sub, hook_seconds: float = 2.5,
          subtitles: bool = True) -> str:
    up = (lambda s: s.upper()) if cfg_sub.uppercase else (lambda s: s)
    hi = _bgr(cfg_sub.highlight)
    ev: list[str] = []
    if clip.hook_text:  # D-16, R2.6: frame 1, inside the 220-600 hook band
        ev.append(f"Dialogue: 2,{_t(0)},{_t(hook_seconds)},Hook,,0,0,0,,"
                  f"{{\\pos(540,420)\\fad(0,150)}}{_wrap_hook(_clean(up(clip.hook_text)))}")
    if clip.context_overlay:  # R4.1 context line, after the hook
        ev.append(f"Dialogue: 2,{_t(hook_seconds)},{_t(hook_seconds + 3.0)},Context,,0,0,0,,"
                  f"{{\\pos(540,420)}}{_clean(up(clip.context_overlay))}")
    if subtitles:
        lines = _lines(place_words(clip, words), cfg_sub.words_per_line)
        for li, line in enumerate(lines):
            nxt = lines[li + 1][0][0] if li + 1 < len(lines) else clip.duration
            line_end = min(line[-1][1] + 0.25, nxt)
            for k, (s, e, _, _) in enumerate(line):
                end = line[k + 1][0] if k + 1 < len(line) else line_end
                parts = [(f"{{\\c{hi}\\fscx108\\fscy108}}{_clean(up(w[2]))}{{\\c&HFFFFFF&\\fscx100\\fscy100}}"
                          if j == k else _clean(up(w[2]))) for j, w in enumerate(line)]
                y = _sub_y(framing, s)
                ev.append(f"Dialogue: 1,{_t(s)},{_t(max(end, s + 0.05))},Sub,,0,0,0,,"
                          f"{{\\pos(540,{y})}}{' '.join(parts)}")
    return _header(cfg_sub) + "\n".join(ev) + "\n"
