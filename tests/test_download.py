import json

import pytest

from clipforge import download
from clipforge.download import cache_dir_for, canonical_url, read_sidecar_info, summarize_info
from clipforge.job import job_id_for

CANON = "https://www.youtube.com/watch?v=L6S9Vb3RLy4"


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=L6S9Vb3RLy4",
    "https://youtube.com/watch?v=L6S9Vb3RLy4&t=120s&list=PL123",
    "https://m.youtube.com/watch?v=L6S9Vb3RLy4",
    "https://youtu.be/L6S9Vb3RLy4?si=abc",
    "https://www.youtube.com/live/L6S9Vb3RLy4?feature=share",
    "https://www.youtube.com/shorts/L6S9Vb3RLy4",
])
def test_youtube_urls_canonicalize(url):
    assert canonical_url(url) == CANON


def test_same_video_same_job_id():
    assert job_id_for("https://youtu.be/L6S9Vb3RLy4") == job_id_for(CANON)
    assert job_id_for(CANON).startswith("l6s9vb3rly4-")


def test_non_youtube_url_untouched():
    url = "https://www.twitch.tv/videos/2222222222"
    assert canonical_url(url) == url


def test_summarize_info_and_cache_dir(tmp_path):
    meta = summarize_info({"extractor_key": "Youtube", "id": "L6S9Vb3RLy4", "title": "T",
                           "uploader": "StreamerX", "webpage_url": CANON, "was_live": True})
    assert meta["uploader"] == "StreamerX" and meta["was_live"] is True
    assert cache_dir_for(tmp_path, meta) == tmp_path / "Youtube-L6S9Vb3RLy4"
    assert summarize_info(None) == {}


def test_read_sidecar_info(tmp_path):
    media = tmp_path / "Stream [L6S9Vb3RLy4].mp4"
    media.write_bytes(b"")
    assert read_sidecar_info(media) is None
    media.with_suffix(".info.json").write_text(json.dumps({"id": "L6S9Vb3RLy4"}))
    assert read_sidecar_info(media) == {"id": "L6S9Vb3RLy4"}


def test_fetch_reuses_complete_cache(tmp_path, monkeypatch):
    """A finished download is never fetched again (only the metadata lookup runs)."""
    info = {"extractor_key": "Youtube", "id": "L6S9Vb3RLy4", "webpage_url": CANON, "title": "T"}

    class FakeYDL:
        def __init__(self, opts):
            assert "outtmpl" not in opts, "download should not start when cache is complete"
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=False):
            assert download is False
            return info

    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    cache = tmp_path / "Youtube-L6S9Vb3RLy4"
    cache.mkdir()
    (cache / "media.mp4").write_bytes(b"x")
    (cache / "media.info.json").write_text(json.dumps(info))
    (cache / download.COMPLETE).write_text("media.mp4")

    dl = download.fetch(CANON, tmp_path)
    assert dl.media_path == cache / "media.mp4"


def test_fetch_rejects_live(tmp_path, monkeypatch):
    class FakeYDL:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=False):
            return {"id": "x", "is_live": True}

    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    with pytest.raises(download.DownloadError, match="live"):
        download.fetch(CANON, tmp_path)
