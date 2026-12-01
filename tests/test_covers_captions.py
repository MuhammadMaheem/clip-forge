import numpy as np
import pytest
from PIL import Image

from clipforge.brief import Brief
from clipforge.campaign import CampaignRules
from clipforge.clip import ClipPlan, Segment
from clipforge.stages import captions, covers

CLIP = ClipPlan(n=2, title="Bees", score=86.4, category="funny", start=5025.3, end=5070.1, hook_text="Male bees have one job",
                segments=[Segment(s=5025.3, e=5070.1)])


def answer(**kw):
    base = {"tiktok_line1": "Male bees have one job and it's wild", "tiktok_line2": "Podcast hosts explain the hive",
            "hashtags": ["#podcast", "#bees", "#beefacts", "#samrivera"], "yt_title": "Male bees have ONE job",
            "yt_description": "The hive is ruthless.", "keywords": [f"k{i}" for i in range(12)],
            "pinned_comment": "Would you survive as a drone?", "cover_title": "THE HIVE IS RUTHLESS"}
    return captions.CaptionAnswer.model_validate(base | kw)


def test_caption_md_matches_spec_headings():
    md = captions.render_caption_md(CLIP, answer(), credit="Original stream by X — https://y", layouts=["split_stack"],
                                    subtitles="on")
    heads = [line for line in md.splitlines() if line.startswith(("# ", "## "))]
    assert heads[0] == "# Clip 02 — Bees"
    assert heads[1:] == ["## Hook", "## TikTok", "## YouTube Shorts", "## Keywords", "## Pinned comment",
                         "## Cover title"]
    assert "Score: 86/100 · Length: 0:45 · Source: 1:23:45 – 1:24:30 · Layout: split_stack · Subtitles: on" in md
    assert '- On-screen text: "Male bees have one job"' in md
    assert "Credit: Original stream by X — https://y" in md
    assert "#podcast #bees #beefacts #samrivera" in md


def test_caption_check_hashtag_count_personal():
    personal = Brief(mode="personal", platforms=["tiktok"], entity="Sam Rivera", creator="Sam Rivera")
    chk = captions.answer_check(personal, None)
    with pytest.raises(ValueError, match="R7"):
        chk(answer(hashtags=["#a", "#b", "#c", "#d", "#e"]))  # personal mode: 3-4 tags
    with pytest.raises(ValueError, match="entity"):
        chk(answer(hashtags=["#podcast", "#bees", "#samrivera"]))  # first tag must be the entity
    chk(answer(hashtags=["#samrivera", "#bees", "#podcast"]))


def test_caption_check_campaign_required_lines():
    rules = CampaignRules(required_lines=["#Ad"], required_mentions=["@acme"], max_tags=3)
    chk = captions.answer_check(None, rules)
    with pytest.raises(ValueError, match="#Ad"):
        chk(answer(hashtags=["#a", "#b"]))
    chk(answer(tiktok_line2="Thanks @acme #Ad", hashtags=["#a", "#b"]))


def test_cover_picks_sharpest_face_frame():
    rng = np.random.default_rng(0)
    sharp = (rng.random((640, 360)) * 255).astype(np.uint8)
    blurry = np.full((640, 360), 128, np.uint8)
    scores = [covers.frame_score(f, faces=[(100, 100, 80, 80, 0.9)]) for f in (blurry, sharp)]
    assert scores[1] > scores[0]
    assert covers.frame_score(sharp, faces=[]) < scores[1]  # a face beats no face


def test_cover_title_inside_safe_zone(tmp_path):
    img = Image.new("RGB", (1080, 1920), (40, 40, 40))
    raw = tmp_path / "raw.jpg"
    img.save(raw)
    out = tmp_path / "cover.jpg"
    box = captions.draw_cover_title(raw, "THE HIVE IS RUTHLESS", out)
    assert 220 <= box[1] and box[3] <= 600 and box[0] >= 60 and box[2] <= 1020  # R8.2 safe zone
    assert Image.open(out).size == (1080, 1920)


def test_clean_cover_frame_has_no_subtitles(tmp_path, tiny_video):
    from clipforge.clip import ClipFraming, Panel, Shot
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=3, segments=[Segment(s=0.5, e=2.5)])
    framing = ClipFraming(n=1, src_w=320, src_h=180, shots=[
        Shot(t0=0, t1=2, layout="single_track", panels=[Panel(x=110, y=0, w=100, h=178)])])
    cmd = covers.clean_frame_cmd(tiny_video, clip, framing, 1.0, tmp_path / "c.jpg")
    assert "ass=" not in " ".join(cmd) and cmd[cmd.index("-ss") + 1] == "1.5000"  # out 1.0 s = source 1.5 s
    covers.clean_frame(tiny_video, clip, framing, 1.0, tmp_path / "c.jpg")
    assert Image.open(tmp_path / "c.jpg").size == (1080, 1920)


def test_keyword_shared_by_hook_text_and_caption():
    # R7: the main keyword is the same in spoken words, hook text and caption. Real 2026-11 packs: 8 of 9
    # share one; the podcast "hick kid" pack shared none and is now re-asked.
    from clipforge.clip import ClipPlan, Segment
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=60, segments=[Segment(s=0, e=60)],
                    hook_text="Sam was about to quit")
    chk = captions.keyword_check(clip)
    chk(answer(tiktok_line1="StreamerName was about to quit against Rival FC"))
    chk(answer(tiktok_line1="Down 10-0 at half time", yt_title="Sam Almost Quit vs Rival FC"))  # title counts
    with pytest.raises(ValueError, match="R7"):
        chk(answer(tiktok_line1="He grew up next to a wood stove", yt_title="The Wood Stove Kid"))
    captions.keyword_check(clip.model_copy(update={"hook_text": ""}))(answer())  # no hook text: nothing to match


def test_keyword_check_handles_plurals_and_apostrophes():
    from clipforge.clip import ClipPlan, Segment
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=0, end=60, segments=[Segment(s=0, e=60)],
                    hook_text="Penalties decide it")
    captions.keyword_check(clip)(answer(tiktok_line1="Sam's penalty shootout win"))


def test_credit_names_the_real_source():
    # R7.4: a guest spot on someone else's show must not be credited to the profile's creator
    brief = Brief(mode="personal", platforms=["tiktok"], entity="Sam Rivera", creator="Sam Rivera")
    local = {"path": "/v/The Example Show Podcast - Sam Rivera - Episode 54 [abc123XYZ00].mp4",
             "stream_name": "The Example Show Podcast - Sam Rivera - Episode 54", "origin": None}
    assert captions.credit_line(local, brief) == ("Original: The Example Show Podcast - Sam Rivera - "
                                                  "Episode 54 — https://www.youtube.com/watch?v=abc123XYZ00")
    yt = {"path": "/v/x.mp4", "stream_name": "LET'S HAVE FUN",
          "origin": {"uploader": "StreamerName", "url": "https://www.youtube.com/watch?v=abc123XYZ00"}}
    assert captions.credit_line(yt, brief) == "Original stream by StreamerName — https://www.youtube.com/watch?v=abc123XYZ00"


def test_job_logger_has_warning(tmp_path, cfg):
    # 2026-11-27: the R7 "keyword never spoken" note called log.warning and crashed the captions stage
    from clipforge.log import get_logger
    from tests.helpers_clips import make_job
    get_logger(make_job(cfg, tmp_path)).warning("captions.keyword_not_spoken", clip=1)
