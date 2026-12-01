"""Stage 1 — Ingest.

Local file or URL -> probe metadata, 16 kHz mono WAV for ASR, stream name, origin
info (for credit lines, R7.4) and normalized live-chat replay when available.
Local media is referenced in place; URL media is cached in paths.downloads.

Chat sources, first hit wins:
  1. `<name>.live_chat.json` next to a local file (earlier yt-dlp download)
  2. YouTube replay fetched by URL (from the source URL or a local `.info.json` sidecar)
  3. Twitch replay via the optional chat-downloader extra
Chat is best effort: failure is recorded in source.json, never fails the stage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clipforge import chat, download, media
from clipforge.job import Job, clean_stream_name, is_url
from clipforge.log import get_logger
from clipforge.runner import REGISTRY


@REGISTRY.register("ingest", config_sections=("ingest",), version=2)
def run(job: Job, out: Path) -> dict:
    cfg = job.config
    if is_url(job.source):
        dl = download.fetch(job.source, cfg.paths.downloads, max_height=cfg.ingest.max_height)
        src, origin, cache = dl.media_path.resolve(), download.summarize_info(dl.info), dl.cache_dir
    else:
        src = Path(job.source)
        origin = download.summarize_info(download.read_sidecar_info(src))
        cache = download.cache_dir_for(cfg.paths.downloads, origin) if origin else None

    info = media.probe(src)
    if not media.has_audio(info):
        raise media.MediaError(f"{src.name} has no audio stream; nothing to transcribe")

    title = origin.get("title") or info["format"].get("tags", {}).get("title") or src.stem
    vs = media.video_stream(info)
    chat_status = _ingest_chat(job, src, origin, cache, out) if cfg.ingest.chat else {"status": "disabled"}

    source = {
        "path": str(src),
        "size_bytes": src.stat().st_size,
        "duration_s": media.duration_seconds(info),
        "stream_name": clean_stream_name(title),
        "width": vs.get("width") if vs else None,
        "height": vs.get("height") if vs else None,
        "fps": media.output_fps(vs) if vs else None,  # VFR-safe, capped at 60
        "color_matrix": media.color_matrix(vs) if vs else None,  # untagged HD = BT.709
        "origin": origin or None,
        "chat": chat_status,
    }
    (out / "probe.json").write_text(json.dumps(info, indent=2))
    (out / "source.json").write_text(json.dumps(source, indent=2, ensure_ascii=False))
    media.extract_audio(src, out / "audio.wav")

    artifacts = {"source": "source.json", "probe": "probe.json", "audio": "audio.wav",
                 "stream_name": source["stream_name"], "duration_s": source["duration_s"],
                 "chat": chat_status["status"]}
    if chat_status["status"] == "ok":
        artifacts["chat_file"] = "chat.jsonl"
    return artifacts


def _ingest_chat(job: Job, src: Path, origin: dict, cache: Path | None, out: Path) -> dict[str, Any]:
    log = get_logger(job)
    dst = out / "chat.jsonl"
    try:
        sidecar = src.with_suffix(".live_chat.json")
        platform = (origin.get("platform") or "").lower()
        if sidecar.exists():
            with sidecar.open() as fh:
                chat.write_jsonl(chat.normalize_youtube(fh), dst)
            source = "sidecar"
        elif platform == "youtube" and origin.get("url") and cache is not None:
            if not origin.get("was_live"):
                return {"status": "none", "reason": "not a past live stream"}
            log.info("chat.fetch", platform="youtube")
            raw = chat.fetch_youtube(origin["url"], cache)
            with raw.open() as fh:
                chat.write_jsonl(chat.normalize_youtube(fh), dst)
            source = "youtube"
        elif platform.startswith("twitch") and origin.get("url"):
            log.info("chat.fetch", platform="twitch")
            chat.write_jsonl(chat.fetch_twitch(origin["url"]), dst)
            source = "twitch"
        else:
            return {"status": "none", "reason": "no chat source for this input"}
    except chat.ChatUnavailable as exc:
        dst.unlink(missing_ok=True)
        log.info("chat.unavailable", reason=str(exc)[:200])
        return {"status": "unavailable", "reason": str(exc)[:300]}

    summary = chat.summarize(dst)
    if summary["messages"] == 0:
        dst.unlink()
        return {"status": "none", "reason": "chat replay was empty", "source": source}
    return {"status": "ok", "source": source, "file": dst.name, **summary}
