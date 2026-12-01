"""Stage 9 — Captions / SEO pack (RULES_PLAYBOOK §7) + cover title overlay (§8).

One agent answer per clip: TikTok caption, Shorts title/description, hashtags, keywords, pinned
comment and a 3-5 word cover title. Checks enforce hashtag counts (personal mode: 3-4, entity
first then creator, D-21), campaign required lines/mentions/tag caps (D-17), and lengths.
Writes captions/caption_NN.md (OUTPUT_SPEC template) and captions/cover_NN.jpg (titled cover).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, field_validator

from clipforge.asr.types import Transcript
from clipforge.brief import Brief
from clipforge.campaign import CampaignRules, load_campaign
from clipforge.clip import ClipPlan, load_clips
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentContext
from clipforge.log import get_logger
from clipforge.runner import REGISTRY

FONT = Path(__file__).resolve().parents[3] / "assets" / "Montserrat-ExtraBold.ttf"
_YT_ID = re.compile(r"\[([A-Za-z0-9_-]{11})\]")


class CaptionAnswer(BaseModel):
    tiktok_line1: str = Field(description="hook/curiosity line with the main keyword, <= 100 chars (R7.1)")
    tiktok_line2: str = Field(description="one short context line (R7.1)")
    hashtags: list[str] = Field(description="R7.2 mix; personal mode 3-4, entity first then creator")
    yt_title: str = Field(description="<= 60 chars ideal, 100 max, keyword first (R7.3)")
    yt_description: str = Field(description="1-2 sentences, may end with 3 hashtags (R7.3)")
    keywords: list[str] = Field(min_length=10, max_length=15, description="search keywords (R7.5)")
    pinned_comment: str = Field(description="reply-bait question (R7.5)")
    cover_title: str = Field(description="3-5 words, complements (not repeats) the hook text (R8.3)")

    @field_validator("tiktok_line1")
    @classmethod
    def _l1(cls, v: str) -> str:
        if len(v) > 100:
            raise ValueError("tiktok_line1 must be <= 100 characters (R7.1)")
        return v.strip()

    @field_validator("yt_title")
    @classmethod
    def _t(cls, v: str) -> str:
        if len(v) > 100:
            raise ValueError("yt_title must be <= 100 characters (R7.3)")
        return v.strip()

    @field_validator("cover_title")
    @classmethod
    def _c(cls, v: str) -> str:
        if not 3 <= len(v.split()) <= 5:
            raise ValueError("cover_title must be 3-5 words (R7.5, R8.2)")
        return v.strip()

    @field_validator("hashtags")
    @classmethod
    def _h(cls, v: list[str]) -> list[str]:
        out = [t.strip() for t in v]
        if any(not re.fullmatch(r"#\w+", t) for t in out):
            raise ValueError("every hashtag is '#' plus letters/digits/underscore, no spaces")
        return out


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


_STOP = set("""the and for with that this was what when then they them their there have from just about into your
you are his her him she he its but not out all who how why will would could should been being were does did dont cant
wont over after before more most very really still even only also than like""".split())


def _stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 4 else w


def keywords(text: str) -> set[str]:
    """Content words for R7 matching: lowercase, apostrophes dropped, >= 4 letters, crude plural stem."""
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("\u2019", ""))
            if len(w) >= 4 and w not in _STOP}


def keyword_check(clip: ClipPlan):
    """R7: the main keyword is the same in hook text and caption (TikTok line 1 or YouTube title)."""
    hook = keywords(clip.hook_text or "")

    def check(a: CaptionAnswer) -> None:
        if hook and not hook & keywords(f"{a.tiktok_line1} {a.yt_title}"):
            raise ValueError(f"R7: tiktok_line1 or yt_title must repeat a main keyword of the on-screen hook text "
                             f"\"{clip.hook_text}\" (same keyword in spoken words, hook text and caption)")
    return check


def _both(*checks):
    def check(a):
        for c in checks:
            c(a)
    return check


def answer_check(brief: Brief | None, rules: CampaignRules | None):
    def check(a: CaptionAnswer) -> None:
        n = len(a.hashtags)
        if rules is not None:
            hi = rules.max_tags or 5
            if not 1 <= n <= hi:
                raise ValueError(f"R7.2/campaign: use 1-{hi} hashtags, got {n}")
            # the TikTok text is what Clip Poster posts (D-18), so required lines must be there (D-17)
            text = " ".join([a.tiktok_line1, a.tiktok_line2, *a.hashtags])
            for need in [*rules.required_lines, *rules.required_mentions]:
                if need not in text:
                    raise ValueError(f"campaign: required '{need}' is missing from the TikTok caption "
                                     f"(line 1, line 2 or hashtags)")
            low = text.lower()
            for b in rules.banned:
                if b.strip() and b.lower() in low:
                    raise ValueError(f"campaign: banned '{b}' appears in the caption")
            return
        if brief is not None and brief.mode == "personal":
            if not 3 <= n <= 4:
                raise ValueError(f"R7.2 personal mode: 3-4 hashtags, got {n}")
            if brief.entity and _norm(a.hashtags[0]) != _norm(brief.entity):
                raise ValueError(f"personal mode: first hashtag must be the entity #{_norm(brief.entity)}")
            if brief.creator and _norm(brief.creator) != _norm(brief.entity or "") and \
                    _norm(a.hashtags[1]) != _norm(brief.creator):
                raise ValueError(f"personal mode: second hashtag must be the creator #{_norm(brief.creator)}")
            return
        if not 3 <= n <= 5:
            raise ValueError(f"R7.1: 3-5 hashtags, got {n}")
    return check


def _hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}"


def _ms(t: float) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02}"


def render_caption_md(clip: ClipPlan, a: CaptionAnswer, credit: str, layouts: list[str], subtitles: str,
                      opening: str = "") -> str:
    return "\n".join([
        f"# Clip {clip.n:02d} — {clip.title}",
        f"Score: {round(clip.score)}/100 · Length: {_ms(clip.duration)} · Source: {_hms(clip.start)} – "
        f"{_hms(clip.end)} · Layout: {', '.join(layouts)} · Subtitles: {subtitles}",
        "", "## Hook",
        f'- On-screen text: "{clip.hook_text}"',
        f'- Opening line: "{opening}"',
        "", "## TikTok", a.tiktok_line1, a.tiktok_line2, " ".join(a.hashtags),
        "", "## YouTube Shorts", f"Title: {a.yt_title}", f"Description: {a.yt_description}", f"Credit: {credit}",
        "", "## Keywords", ", ".join(a.keywords),
        "", "## Pinned comment", a.pinned_comment,
        "", "## Cover title", a.cover_title, ""])


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(FONT), size)
    except OSError:
        return ImageFont.truetype("LiberationSans-Bold.ttf", size)


def draw_cover_title(raw: Path, title: str, out: Path) -> tuple[int, int, int, int]:
    """R8.2: huge bold title, white on a black stroke, centred inside y 220-600. Returns its bbox."""
    img = Image.open(raw).convert("RGB").resize((1080, 1920))
    draw = ImageDraw.Draw(img)
    words = title.upper().split()
    for size in range(132, 50, -6):
        font = _font(size)
        lines = [" ".join(words)]
        if draw.textlength(lines[0], font=font) > 940 and len(words) > 1:
            cut = min(range(1, len(words)), key=lambda i: abs(draw.textlength(" ".join(words[:i]), font=font)
                                                              - draw.textlength(" ".join(words[i:]), font=font)))
            lines = [" ".join(words[:cut]), " ".join(words[cut:])]
        if all(draw.textlength(ln, font=font) <= 940 for ln in lines) and len(lines) * size * 1.15 <= 360:
            break
    text = "\n".join(lines)
    stroke = max(6, size // 12)
    box = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=size // 8, stroke_width=stroke)
    w, h = box[2] - box[0], box[3] - box[1]
    x, y = (1080 - w) // 2 - box[0], 410 - h // 2 - box[1]
    draw.multiline_text((x, y), text, font=font, fill="white", align="center", spacing=size // 8,
                        stroke_width=stroke, stroke_fill="black")
    img.save(out, quality=92)
    return (x + box[0], y + box[1], x + box[2], y + box[3])


def credit_line(source: dict, brief: Brief | None) -> str:
    origin = source.get("origin") or {}
    uploader = origin.get("uploader") or origin.get("channel")
    url = origin.get("url") or origin.get("webpage_url")
    if not url and (m := _YT_ID.search(Path(source.get("path", "")).name)):
        url = f"https://www.youtube.com/watch?v={m.group(1)}"
    # R7.4: credit whoever published the video. Without the channel (a local file), name the video itself:
    # the profile's creator may only be a guest on someone else's show.
    if uploader:
        return f"Original stream by {uploader} — {url or source.get('stream_name', '')}"
    name = source.get("stream_name") or (brief.creator if brief and brief.creator else "the original creator")
    return f"Original: {name} — {url}" if url else f"Original: {name}"


def build_prompt(clip: ClipPlan, tr: Transcript, brief: Brief | None, rules: CampaignRules | None, credit: str) -> str:
    lines = " ".join(s.text for s in tr.sentences if s.e > clip.start and s.s < clip.end)
    if "montage" in clip.flags:  # gameplay montage: no speech, the agent works from the moment list
        lines = "(no speech: gameplay footage) Moments, in the order shown:\n" + "\n".join(clip.reasons)
    parts = [
        f"Caption pack for clip {clip.n:02d} \"{clip.title}\" ({clip.category}) per RULES_PLAYBOOK §7.",
        f"On-screen hook text: \"{clip.hook_text}\". Keep the main keyword the same in spoken words, hook text and "
        f"caption (search). cover_title: 3-5 words that complement, not repeat, the hook (R8.3).",
        f"Credit line (added automatically): {credit}",
    ]
    if rules is not None:
        parts.append(f"CAMPAIGN rules win: required lines {rules.required_lines}, required mentions "
                     f"{rules.required_mentions}, max tags {rules.max_tags}, style: {rules.caption_style}. "
                     f"Provided captions (copy verbatim when one fits): {rules.provided_captions}")
    elif brief is not None and brief.mode == "personal":
        tags = (f"first = #{_norm(brief.entity)} (entity), then the creator #{_norm(brief.creator or '')}; then niche tags"
                if brief.entity else "game or niche tags first, no creator tag unless the video names one")
        parts.append(f"Personal mode: 3-4 hashtags; {tags}. Niche: {brief.niche}. No #fyp/#viral.")
    else:
        parts.append("Hashtags: 3-5 (1 broad, 2 niche, 1-2 entity). No #fyp/#viral (R7.2).")
    parts.append(f"TRANSCRIPT OF THE CLIP\n{lines}")
    return "\n".join(parts)


@REGISTRY.register("captions", config_sections=("llm", "brief"))
def run(job: Job, out: Path, *, client: llm.LlmClient | None = None) -> dict:
    cfg, log = job.config, get_logger(job)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    tr = Transcript.model_validate_json((job.stage_dir("transcribe") / "transcript.json").read_text())
    clips = load_clips(job.stage_dir("hook") / "clips.json")
    render = {r["n"]: r for r in json.loads((job.stage_dir("render") / "render.json").read_text())}
    rules, brief = load_campaign(job), cfg.brief
    credit = credit_line(source, brief)
    client = client or llm.make_client(provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
                                       agent=AgentContext(job.work_dir, "captions", brief, cfg.llm.agent_bundle))
    system = llm.load_playbook()
    reqs = [llm.LlmRequest(key=f"clip_{c.n:02d}", model=cfg.llm.rank_model, system=system, schema=CaptionAnswer,
                           user=build_prompt(c, tr, brief, rules, credit),
                           check=_both(answer_check(brief, rules), keyword_check(c)))
            for c in clips]
    answers = llm.complete_many(client, reqs) if reqs else {}
    for c in clips:
        a: CaptionAnswer = answers[f"clip_{c.n:02d}"]
        opening = next((s.text for s in tr.sentences if s.s >= c.segments[0].s - 0.2), "")
        r = render.get(c.n, {})
        spoken = keywords(" ".join(s.text for s in tr.sentences if s.e > c.start and s.s < c.end))
        if c.hook_text and not keywords(c.hook_text) & keywords(f"{a.tiktok_line1} {a.yt_title}") & spoken:
            log.warning("captions.keyword_not_spoken", clip=c.n, hook=c.hook_text)  # R7 soft: names ASR misses
        (out / f"caption_{c.n:02d}.md").write_text(
            render_caption_md(c, a, credit, r.get("layouts", []), r.get("subtitles", "off"), opening))
        draw_cover_title(job.stage_dir("covers") / f"cover_{c.n:02d}_raw.jpg", a.cover_title,
                         out / f"cover_{c.n:02d}.jpg")
        log.info("captions.clip", clip=c.n)
    (out / "answers.json").write_text(json.dumps({k: v.model_dump() for k, v in answers.items()}, indent=1,
                                                 ensure_ascii=False))
    return {"captions": len(clips)}
