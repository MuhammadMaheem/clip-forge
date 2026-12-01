import re

from clipforge.asr.types import Word
from clipforge.clip import ClipFraming, ClipPlan, Panel, Segment, Shot
from clipforge.config import Subtitles
from clipforge.render import ass

CLIP = ClipPlan(n=1, title="t", score=80, category="funny", start=100, end=110, hook_text="He never saw it coming",
                segments=[Segment(s=50, e=52, kind="cold_open"), Segment(s=100, e=105), Segment(s=106, e=110)])
FRAMING = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[
    Shot(t0=0, t1=11, layout="single_track", panels=[Panel(x=600, y=0, w=608, h=1080)])])


def words():
    return [Word(w="Hello", s=101.0, e=101.4), Word(w="there,", s=101.45, e=101.9), Word(w="gone", s=105.3, e=105.7),
            Word(w="final", s=107.0, e=107.4), Word(w="words", s=107.45, e=107.8), Word(w="here", s=107.85, e=108.2),
            Word(w="now.", s=108.25, e=108.6)]


def events(doc: str, style="Sub"):
    return [line for line in doc.splitlines() if line.startswith("Dialogue:") and f",{style}," in line]


def test_subtitle_times_follow_edl():
    doc = ass.build(CLIP, words(), FRAMING, Subtitles())
    first = events(doc)[0]
    assert first.split(",")[1] == "0:00:03.00"  # 2 s cold open + 1 s into the body segment


def test_ass_drops_words_in_gaps():
    doc = ass.build(CLIP, words(), FRAMING, Subtitles())
    assert "GONE" not in doc.upper().replace("HOOK", "")  # 105.3 lies in the removed 105-106 gap


def test_ass_max_words_per_line():
    doc = ass.build(CLIP, words(), FRAMING, Subtitles(words_per_line=3))
    for ev in events(doc):
        text = re.sub(r"\{[^}]*\}", "", ev.split(",", 9)[9])
        assert len(text.split()) <= 3


def test_ass_font_and_size():
    doc = ass.build(CLIP, words(), FRAMING, Subtitles())
    style = next(line for line in doc.splitlines() if line.startswith("Style: Sub,"))
    assert "Montserrat ExtraBold,92" in style
    assert "PlayResX: 1080" in doc and "PlayResY: 1920" in doc
    hook = events(doc, "Hook")
    assert hook and hook[0].split(",")[1] == "0:00:00.00" and "HE NEVER SAW IT COMING" in hook[0].replace("\\N", " ")


def test_active_word_highlighted():
    doc = ass.build(CLIP, words(), FRAMING, Subtitles())
    assert "\\c&H00E6FF&" in doc  # #FFE600 in ASS BGR order


def test_auto_subtitles_threshold():
    sparse = [Word(w="hi", s=101.0, e=101.3)]
    assert ass.subtitle_decision("auto", sparse, CLIP) == "off"  # R6.2: < 30 % speech
    dense = [Word(w=f"w{i}", s=100 + i * 0.3, e=100 + i * 0.3 + 0.28) for i in range(33)]
    assert ass.subtitle_decision("auto", dense, CLIP) == "on"
    assert ass.subtitle_decision("on", sparse, CLIP) == "on"


def test_split_stack_subs_sit_on_the_seam():
    f = ClipFraming(n=1, src_w=1920, src_h=1080, shots=[Shot(t0=0, t1=11, layout="split_stack", panels=[
        Panel(x=0, y=0, w=800, h=710, out_y=0, out_h=960), Panel(x=1000, y=0, w=800, h=710, out_y=960, out_h=960)])])
    doc = ass.build(CLIP, words(), f, Subtitles())
    assert "\\pos(540,960)" in events(doc)[0]  # never across the bottom speaker's face (R6.5)
