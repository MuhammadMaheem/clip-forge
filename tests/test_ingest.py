import json
import shutil
import wave

from clipforge import stages  # noqa: F401
from clipforge.job import Job
from clipforge.runner import run_job
from tests.test_chat import yt_line


def test_ingest_local_file(tiny_video, cfg):
    job = Job.from_source(str(tiny_video), cfg)
    [result] = run_job(job, until="ingest")
    out = job.stage_dir("ingest")

    source = json.loads((out / "source.json").read_text())
    assert source["stream_name"] == "Tiny Test Clip"
    assert source["width"] == 320 and source["height"] == 180
    assert abs(source["duration_s"] - 3.0) < 0.2
    assert source["origin"] is None
    assert source["chat"]["status"] == "none"

    with wave.open(str(out / "audio.wav")) as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 16000
        assert abs(w.getnframes() / 16000 - 3.0) < 0.2

    assert result.artifacts["stream_name"] == "Tiny Test Clip"


def test_ingest_uses_ytdlp_sidecars(tiny_video, cfg, tmp_path):
    """A local yt-dlp download with .info.json + .live_chat.json gets origin + chat, no network."""
    media = tmp_path / "dl" / "Stream [L6S9Vb3RLy4].mp4"
    media.parent.mkdir()
    shutil.copy(tiny_video, media)
    media.with_suffix(".info.json").write_text(json.dumps({
        "extractor_key": "Youtube", "id": "L6S9Vb3RLy4", "title": "LET'S HAVE FUN 🤩",
        "uploader": "StreamerX", "webpage_url": "https://www.youtube.com/watch?v=L6S9Vb3RLy4",
        "was_live": True,
    }))
    media.with_suffix(".live_chat.json").write_text("\n".join([
        yt_line(1000, "liveChatTextMessageRenderer", [{"text": "W"}]),
        yt_line(2000, "liveChatTextMessageRenderer", [{"text": "LMAO"}]),
    ]) + "\n")

    job = Job.from_source(str(media), cfg)
    [result] = run_job(job, until="ingest")
    out = job.stage_dir("ingest")
    source = json.loads((out / "source.json").read_text())

    assert source["stream_name"] == "LET'S HAVE FUN 🤩"
    assert source["origin"]["uploader"] == "StreamerX"
    assert source["chat"]["status"] == "ok" and source["chat"]["source"] == "sidecar"
    assert source["chat"]["messages"] == 2
    assert result.artifacts["chat_file"] == "chat.jsonl"
    assert (out / "chat.jsonl").read_text().count("\n") == 2


def test_chat_can_be_disabled(tiny_video, cfg):
    cfg = cfg.model_copy(update={"ingest": cfg.ingest.model_copy(update={"chat": False})})
    job = Job.from_source(str(tiny_video), cfg)
    run_job(job, until="ingest")
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    assert source["chat"] == {"status": "disabled"}
