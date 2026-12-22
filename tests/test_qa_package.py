import json
import subprocess

import pytest

from clipforge.clip import ClipPlan, Segment, save_clips
from clipforge.stages import package, qa
from tests.helpers_clips import make_job, talky_transcript, write_job_inputs


def _sine(path, extra_af="", seconds=8):
    af = ["-af", extra_af] if extra_af else []
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", *af, "-ar", "48000", "-c:a", "aac", str(path)], check=True)
    return path


def test_qa_spec_detects_wrong_size(tiny_video):
    res = qa.check_spec(tiny_video, "30/1")
    assert not res["ok"] and "320x180" in res["detail"]


def test_qa_loudness_pass_on_normalised(tmp_path):
    good = _sine(tmp_path / "good.m4a", "loudnorm=I=-14:TP=-1:LRA=11")
    quiet = _sine(tmp_path / "quiet.m4a", "volume=-30dB")
    from clipforge.config import Qa
    assert qa.check_loudness(good, Qa())["ok"]
    assert not qa.check_loudness(quiet, Qa())["ok"]


def test_qa_first_word_rule():
    from clipforge.asr.types import Word
    clip = ClipPlan(n=1, title="t", score=80, category="funny", start=10, end=20, segments=[Segment(s=10, e=20)])
    assert qa.check_first_word(clip, [Word(w="hi", s=10.3, e=10.6)])["ok"]
    assert not qa.check_first_word(clip, [Word(w="hi", s=11.2, e=11.6)])["ok"]  # R2.2


def _packaged_job(tmp_path, cfg):
    job = make_job(cfg, tmp_path)
    write_job_inputs(job, talky_transcript(), [])
    clips = [ClipPlan(n=1, title="Weaker", score=71, category="funny", start=10, end=80, segments=[Segment(s=10, e=80)]),
             ClipPlan(n=2, title="Stronger", score=92, category="story", start=100, end=170,
                      segments=[Segment(s=100, e=170)], hook_text="Wait for it")]
    for st in ("hook", "render", "covers", "captions", "qa", "context"):
        job.stage_dir(st).mkdir(parents=True, exist_ok=True)
    save_clips(job.stage_dir("hook") / "clips.json", clips)
    (job.stage_dir("context") / "rejected.json").write_text(json.dumps([{"start": 1, "end": 2, "title": "x",
                                                                         "reason": "R4.1: needs context"}]))
    (job.stage_dir("render") / "render.json").write_text(json.dumps(
        [{"n": c.n, "file": f"clip_{c.n:02d}.mp4", "duration_s": 70.0, "subtitles": "on", "layouts": ["single_track"]}
         for c in clips]))
    for c in clips:
        (job.stage_dir("render") / f"clip_{c.n:02d}.mp4").write_bytes(f"video{c.n}".encode())
        (job.stage_dir("captions") / f"caption_{c.n:02d}.md").write_text(f"# Clip {c.n:02d} — {c.title}\nbody\n")
        (job.stage_dir("captions") / f"cover_{c.n:02d}.jpg").write_bytes(f"cover{c.n}".encode())
    (job.stage_dir("qa") / "qa.json").write_text(json.dumps({"1": {"passed": True, "checks": {}},
                                                             "2": {"passed": True, "checks": {}}}))
    return job


def test_package_numbering_matches_across_folders(tmp_path, cfg):
    job = _packaged_job(tmp_path, cfg)
    out = job.stage_dir("package")
    out.mkdir()
    art = package.run(job, out)
    root = cfg.paths.output_root / "Completed - Test Stream"
    assert art["folder"] == str(root)
    assert (root / "clips" / "clip_01.mp4").read_bytes() == b"video2"  # ordered by score
    assert (root / "covers" / "cover_01.jpg").read_bytes() == b"cover2"
    assert (root / "captions" / "caption_01.md").read_text().startswith("# Clip 01 — Stronger")
    assert (root / "captions" / "caption_02.md").read_text().startswith("# Clip 02 — Weaker")
    assert not (cfg.paths.output_root / "_processing - Test Stream").exists()


def test_package_atomic_rename_and_collision(tmp_path, cfg):
    job = _packaged_job(tmp_path, cfg)
    for _ in range(2):
        out = job.stage_dir("package")
        out.mkdir(exist_ok=True)
        package.run(job, out)
    assert (cfg.paths.output_root / "Completed - Test Stream (2)" / "clips" / "clip_02.mp4").exists()


def test_manifest_has_required_fields(tmp_path, cfg):
    job = _packaged_job(tmp_path, cfg)
    out = job.stage_dir("package")
    out.mkdir()
    package.run(job, out)
    root = cfg.paths.output_root / "Completed - Test Stream"
    m = json.loads((root / "manifest.json").read_text())
    assert set(m) >= {"source", "run", "clips", "rejected"}
    c = m["clips"][0]
    assert {"n", "file", "source_start", "source_end", "duration_s", "score", "category", "layout", "subtitles",
            "hook", "qa", "flags"} <= set(c)
    assert c["n"] == 1 and c["file"] == "clips/clip_01.mp4" and c["score"] == 92
    assert m["rejected"][0]["reason"].startswith("R4.1")
    report = (root / "report.md").read_text()
    assert "Stronger" in report and "R4.1" in report


def test_package_drops_qa_failures(tmp_path, cfg):
    job = _packaged_job(tmp_path, cfg)
    (job.stage_dir("qa") / "qa.json").write_text(json.dumps({"1": {"passed": True, "checks": {}},
                                                             "2": {"passed": False, "checks": {"black": {
                                                                 "ok": False, "detail": "black at 3 s"}}}}))
    out = job.stage_dir("package")
    out.mkdir()
    package.run(job, out)
    root = cfg.paths.output_root / "Completed - Test Stream"
    assert sorted(p.name for p in (root / "clips").iterdir()) == ["clip_01.mp4"]
    assert "black at 3 s" in (root / "report.md").read_text()


def test_package_with_no_passing_clip_fails(tmp_path, cfg):
    job = _packaged_job(tmp_path, cfg)
    (job.stage_dir("qa") / "qa.json").write_text(json.dumps({"1": {"passed": False, "checks": {}},
                                                             "2": {"passed": False, "checks": {}}}))
    out = job.stage_dir("package")
    out.mkdir()
    with pytest.raises(RuntimeError, match="no clip passed QA"):
        package.run(job, out)


def test_cli_reports_completed_folder():
    from clipforge.cli import completed_folder
    from clipforge.runner import StageResult
    res = [StageResult("qa", "ran", 1.0, {}), StageResult("package", "ran", 1.0, {"folder": "/x/Completed - A"})]
    assert completed_folder(res) == "/x/Completed - A"
    assert completed_folder(res[:1]) is None


def test_qa_edge_check_ignores_decor_faces():
    from clipforge.vision.faces import Face
    person = Face(398, 491, 249, 386, 0.94)
    painting = Face(966, 389, 119, 166, 0.9)  # face in the wall art, touching the right edge
    assert not qa.cut_faces([person, painting], panel_h=1920)
    neighbour = Face(990, 480, 200, 300, 0.9)  # a real second person half out of the panel
    assert qa.cut_faces([person, neighbour], panel_h=1920)


def test_cut_faces_scoped_to_the_followed_streamer():
    # R5.2 in main-subject clips (IRL crowds): only the streamer must be fully in or out; bystanders cut by
    # the crop edge in a packed store are expected. His box is mapped from source px into the panel.
    from clipforge.clip import Panel
    from clipforge.stages.qa import subject_cuts
    from clipforge.vision.faces import Face
    p = Panel(x=600, y=0, w=608, h=1080, out_y=0, out_h=1920)        # 1080/608 = 1.776x
    subject = [[10.0, 560, 100, 400, 900]]                            # his body, left part outside the crop
    his = Face(0, 250, 200, 220, 0.9)                                 # cut at the left edge, inside his box
    bystander = Face(900, 100, 180, 200, 0.9)                         # cut at the right edge, not him
    assert subject_cuts([his, bystander], p, subject, 10.2) == [his]
    assert subject_cuts([his, bystander], p, subject, 12.0) == []     # he is not on screen near 12 s
    assert subject_cuts([his, bystander], p, None, 10.2) == [his, bystander]  # no subject: unchanged


def _answer(n, **kw):
    a = {"tiktok_line1": f"Hook line {n}", "tiktok_line2": f"Context {n}", "hashtags": ["#speed", "#fc26", "#clips"],
         "yt_title": "t", "yt_description": "d", "keywords": [f"k{i}" for i in range(10)], "pinned_comment": "?",
         "cover_title": "three word title"}
    return a | kw


def test_package_writes_clip_poster_captions_and_schedule(tmp_path, cfg):
    # D-18: the Completed folder loads straight into Clip Poster (captions/*.txt + schedule.csv)
    import datetime as dt
    cfg = cfg.model_copy(update={"poster": cfg.poster.model_copy(update={"timezone": "Asia/Karachi"})})
    job = _packaged_job(tmp_path, cfg)
    (job.stage_dir("captions") / "answers.json").write_text(json.dumps({"clip_01": _answer(1), "clip_02": _answer(2)}))
    out = job.stage_dir("package")
    out.mkdir()
    package.run(job, out, today=dt.date(2026, 11, 27))
    root = cfg.paths.output_root / "Completed - Test Stream"
    txt = (root / "captions" / "caption_01.txt").read_text()
    assert txt == "Hook line 2\nContext 2\n#speed #fc26 #clips\n"  # clip 2 is the strongest -> 01
    assert "\n\n" not in txt  # one block: Clip Poster would read blank-line paragraphs as alternatives
    assert (root / "captions" / "caption_02.txt").read_text().startswith("Hook line 1")
    assert (root / "schedule.csv").read_text() == "clip,date,time\n1,2026-11-28,19:00:00\n2,2026-11-29,19:00:00\n"
    m = json.loads((root / "manifest.json").read_text())
    assert m["clips"][0]["post_at"] == "2026-11-28T19:00:00+05:00"


def test_schedule_slots_fill_each_day_in_order():
    import datetime as dt
    rows = package.schedule(5, ["20:00", "13:00"], dt.date(2026, 11, 27), start_in_days=1)
    assert [(n, d.isoformat(), t) for n, d, t in rows] == [
        (1, "2026-11-28", "13:00"), (2, "2026-11-28", "20:00"), (3, "2026-11-29", "13:00"),
        (4, "2026-11-29", "20:00"), (5, "2026-11-30", "13:00")]


def test_profile_can_override_schedule_times(tmp_path, cfg):
    import datetime as dt
    from clipforge.brief import Brief
    cfg = cfg.model_copy(update={"brief": Brief(mode="personal", platforms=["tiktok"], schedule_times=["12:30"])})
    job = _packaged_job(tmp_path, cfg)
    out = job.stage_dir("package")
    out.mkdir()
    package.run(job, out, today=dt.date(2026, 11, 27))
    root = cfg.paths.output_root / "Completed - Test Stream"
    assert (root / "schedule.csv").read_text().splitlines()[1] == "1,2026-11-28,12:30:00"


def test_qa_campaign_check_reads_the_posted_caption():
    from clipforge.campaign import CampaignRules
    rules = CampaignRules(required_lines=["#Ad"], required_mentions=["@acme"], max_tags=3, banned=["giveaway"])
    ok = qa.check_campaign(_answer(1, tiktok_line2="Thanks @acme", hashtags=["#Ad", "#fit"]), rules)
    assert ok["ok"], ok
    miss = qa.check_campaign(_answer(1, yt_description="@acme #Ad", hashtags=["#fit"]), rules)  # not in TikTok text
    assert not miss["ok"] and "#Ad" in miss["detail"]
    banned = qa.check_campaign(_answer(1, tiktok_line1="Giveaway time @acme", hashtags=["#Ad"]), rules)
    assert not banned["ok"] and "giveaway" in banned["detail"]
    many = qa.check_campaign(_answer(1, tiktok_line2="@acme", hashtags=["#Ad", "#a", "#b", "#c"]), rules)
    assert not many["ok"] and "hashtags" in many["detail"]


def test_schedule_times_only_invalidate_packaging(cfg):
    from clipforge.brief import Brief
    a = cfg.model_copy(update={"brief": Brief(mode="personal", platforms=["tiktok"])})
    b = cfg.model_copy(update={"brief": Brief(mode="personal", platforms=["tiktok"], schedule_times=["12:00"])})
    assert a.section_hash("llm", "brief") == b.section_hash("llm", "brief")          # mining..QA keep their results
    assert a.section_hash("brief", "poster") != b.section_hash("brief", "poster")    # package re-runs


def test_faces_cut_by_the_source_frame_are_not_crop_cuts():
    # 2026-11-28 crowded handheld stream: a handheld camera framed the host with his head cut at the top of the source;
    # the full-height crop cannot show what was never filmed. R5.2 is about cuts our crop makes.
    from clipforge.clip import Panel
    from clipforge.stages.qa import cut_faces, source_edges
    from clipforge.vision.faces import Face
    top_cut = Face(400, 0, 200, 220, 0.9)
    full_h = Panel(x=600, y=0, w=608, h=1080)
    assert source_edges(full_h, 1920, 1080) == {"top", "bottom"}
    assert cut_faces([top_cut], 1920, ignore=source_edges(full_h, 1920, 1080)) == []
    zoomed = Panel(x=600, y=200, w=400, h=710)          # our crop cut him at the top
    assert cut_faces([top_cut], 1920, ignore=source_edges(zoomed, 1920, 1080)) == [top_cut]
    side = Face(0, 600, 200, 220, 0.9)                  # left edge of a crop at x=0 is the source edge
    assert cut_faces([side], 1920, ignore=source_edges(Panel(x=0, y=0, w=608, h=1080), 1920, 1080)) == []


def test_posting_times_use_local_time_unless_a_timezone_is_set():
    import datetime as dt

    from clipforge.config import Poster
    day = dt.date(2026, 7, 1)
    naive = dt.datetime.combine(day, dt.time(19, 0))
    assert package.post_at(day, "19:00", Poster().timezone) == naive.astimezone()  # this computer's own zone
    ny = package.post_at(day, "19:00", "America/New_York")
    assert ny.isoformat() == "2026-07-01T19:00:00-04:00"
    with pytest.raises(ValueError, match="timezone"):
        Poster(timezone="Mars/Olympus")


def test_the_package_imports_without_a_timezone_database():
    # minimal Linux containers and Windows ship no tz database: importing must not need one
    import subprocess
    import sys
    code = "import zoneinfo; zoneinfo.ZoneInfo = None; import clipforge.stages.package"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
