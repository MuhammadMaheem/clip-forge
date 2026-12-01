import json

from clipforge import review
from clipforge.stages import package
from tests.test_qa_package import _answer, _packaged_job


def _completed(tmp_path, cfg):
    import datetime as dt
    job = _packaged_job(tmp_path, cfg)
    (job.stage_dir("captions") / "answers.json").write_text(json.dumps({"clip_01": _answer(1), "clip_02": _answer(2)}))
    out = job.stage_dir("package")
    out.mkdir()
    package.run(job, out, today=dt.date(2026, 11, 27))
    return job, cfg.paths.output_root / "Completed - Test Stream"


def test_review_items_list_every_clip(tmp_path, cfg):
    _, root = _completed(tmp_path, cfg)
    items = review.items(root)
    assert [i["n"] for i in items] == [1, 2] and items[0]["title"] == "Stronger"
    assert items[0]["caption"].startswith("Hook line 2") and items[0]["video"] == "clips/clip_01.mp4"


def test_reject_moves_clip_aside_and_renumbers(tmp_path, cfg):
    job, root = _completed(tmp_path, cfg)
    res = review.apply(root, {"1": {"status": "rejected"}, "2": {"status": "approved"}}, work_root=cfg.paths.work_root)
    assert sorted(p.name for p in (root / "clips").iterdir()) == ["clip_01.mp4"]
    assert (root / "clips" / "clip_01.mp4").read_bytes() == b"video1"           # old clip 02 is now 01
    assert (root / "captions" / "caption_01.txt").read_text().startswith("Hook line 1")
    assert (root / "captions" / "caption_01.md").read_text().startswith("# Clip 01 — Weaker")
    assert (root / "covers" / "cover_01.jpg").read_bytes() == b"cover1"
    assert [f.read_bytes() for f in (root / "_rejected").glob("clip_*.mp4")] == [b"video2"]  # moved, never deleted
    assert (root / "schedule.csv").read_text().splitlines()[1:] == ["1,2026-11-28,19:00:00"]  # keeps the first slot
    m = json.loads((root / "manifest.json").read_text())
    assert [c["n"] for c in m["clips"]] == [1] and m["clips"][0]["title"] == "Weaker"
    assert m["rejected"][-1]["reason"] == "review: rejected by owner"
    assert res["kept"] == 1 and res["rejected"] == 1
    assert json.loads((root / "review.json").read_text()) == {"1": {"status": "approved"}}  # new numbering


def test_hook_swap_is_saved_for_a_rerender(tmp_path, cfg):
    job, root = _completed(tmp_path, cfg)
    res = review.apply(root, {"1": {"status": "approved", "variant": 2}}, work_root=cfg.paths.work_root)
    ov = json.loads((job.work_dir / "review_overrides.json").read_text())
    assert ov == {"clip_02": 2}  # packaged 01 is work clip 2 (matched by source start)
    assert "--force hook" in res["rerender"]


def test_hook_stage_uses_the_owner_override():
    from clipforge.stages.hook import pick_winner
    assert pick_winner(default=0, n_variants=3, override=2) == 2
    assert pick_winner(default=0, n_variants=3, override=7) == 0  # stale override ignored
    assert pick_winner(default=1, n_variants=3, override=None) == 1


def test_review_page_renders(tmp_path, cfg):
    _, root = _completed(tmp_path, cfg)
    html = review.page(root)
    assert "Stronger" in html and "clips/clip_01.mp4" in html and "Apply" in html


def test_only_the_review_page_can_apply():
    ok = {"Host": "127.0.0.1:8770", "Origin": "http://127.0.0.1:8770", "Content-Type": "application/json",
          "X-Review-Token": "t0k"}
    assert review.allowed(ok, 8770, "t0k", post=True)
    assert not review.allowed(ok | {"Origin": "https://evil.example"}, 8770, "t0k", post=True)   # CSRF
    assert not review.allowed(ok | {"X-Review-Token": "guess"}, 8770, "t0k", post=True)
    assert not review.allowed(ok | {"Content-Type": "text/plain"}, 8770, "t0k", post=True)        # simple form post
    assert not review.allowed(ok | {"Host": "evil.example:8770"}, 8770, "t0k", post=False)        # DNS rebinding
    assert review.allowed({"Host": "localhost:8770"}, 8770, "t0k", post=False)


def test_second_apply_after_a_reject_keeps_the_renumbered_clips(tmp_path, cfg):
    # after a reject the page reloads; its default choices must not reject the clip that took the old number
    import re as _re
    _, root = _completed(tmp_path, cfg)
    review.apply(root, {"1": {"status": "rejected"}, "2": {"status": "approved"}}, work_root=cfg.paths.work_root)
    html = review.page(root)
    rejected_checked = _re.findall(r'name="s(\d+)" value="rejected" checked', html)
    assert rejected_checked == []
    assert json.loads((root / "review.json").read_text()) == {"1": {"status": "approved"}}
    res = review.apply(root, {"1": {"status": "approved"}}, work_root=cfg.paths.work_root)
    assert res["kept"] == 1 and (root / "clips" / "clip_01.mp4").read_bytes() == b"video1"


def test_rejected_files_never_overwrite_each_other(tmp_path, cfg):
    _, root = _completed(tmp_path, cfg)
    review.apply(root, {"1": {"status": "rejected"}}, work_root=cfg.paths.work_root)
    review.apply(root, {"1": {"status": "rejected"}}, work_root=cfg.paths.work_root)  # the other clip, now 01
    videos = sorted(p.read_bytes() for p in (root / "_rejected").glob("*.mp4"))
    assert videos == [b"video1", b"video2"] and not list((root / "clips").glob("*.mp4"))
