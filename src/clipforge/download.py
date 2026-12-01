"""URL download via yt-dlp, cached outside the stage dirs.

Downloads live in <paths.downloads>/<platform>-<video id>/ so a re-run of the
ingest stage (which wipes work/<job>/ingest/) never re-downloads a 6-hour stream.
A `_complete` marker is written only after yt-dlp finishes; partial downloads
resume from yt-dlp's .part files.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

COMPLETE = "_complete"
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".flv", ".ts"}

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


class DownloadError(RuntimeError):
    pass


def ytdlp_base_opts() -> dict[str, Any]:
    """Quiet yt-dlp options plus whichever JS runtime is installed: YouTube needs one to
    solve its challenges, otherwise some formats are hidden (yt-dlp-ejs ships the solver)."""
    opts: dict[str, Any] = {"quiet": True, "no_warnings": True, "noprogress": True}
    runtimes = {rt: {} for rt in ("deno", "node", "bun") if shutil.which(rt)}
    if runtimes:
        opts["js_runtimes"] = runtimes
    return opts


def canonical_url(url: str) -> str:
    """Collapse the many YouTube URL shapes to watch?v=<id> so they share one job id."""
    u = urlparse(url.strip())
    host = (u.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    vid = None
    if host == "youtu.be":
        vid = u.path.lstrip("/").split("/")[0]
    elif host in {"youtube.com", "music.youtube.com"}:
        if u.path == "/watch":
            vid = parse_qs(u.query).get("v", [None])[0]
        else:
            parts = u.path.strip("/").split("/")
            if len(parts) >= 2 and parts[0] in {"live", "shorts", "embed", "v"}:
                vid = parts[1]
    if vid and _YT_ID_RE.match(vid):
        return f"https://www.youtube.com/watch?v={vid}"
    return url.strip()


def summarize_info(info: dict[str, Any] | None) -> dict[str, Any]:
    """The few yt-dlp info fields the pipeline uses (credit line R7.4, chat lookup)."""
    if not info:
        return {}
    return {
        "platform": info.get("extractor_key"),
        "video_id": info.get("id"),
        "url": info.get("webpage_url") or info.get("original_url"),
        "title": info.get("title"),
        "uploader": info.get("uploader") or info.get("channel"),
        "channel_url": info.get("channel_url") or info.get("uploader_url"),
        "upload_date": info.get("upload_date"),
        "was_live": bool(info.get("was_live")),
        "duration_s": info.get("duration"),
    }


def cache_dir_for(downloads_root: Path, meta: dict[str, Any]) -> Path:
    key = f"{meta.get('platform') or 'web'}-{meta.get('video_id') or 'unknown'}"
    return downloads_root / _SAFE_RE.sub("_", key)


def read_sidecar_info(media_path: Path) -> dict[str, Any] | None:
    """yt-dlp's `<name>.info.json` next to a previously downloaded file, if any."""
    side = media_path.with_suffix(".info.json")
    if not side.exists():
        return None
    try:
        return json.loads(side.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _find_media(d: Path) -> Path | None:
    hits = sorted(p for p in d.glob("media.*") if p.suffix.lower() in VIDEO_EXTS)
    return hits[0] if hits else None


@dataclass(frozen=True)
class Download:
    media_path: Path
    info: dict[str, Any]
    cache_dir: Path


def fetch(url: str, downloads_root: Path, *, max_height: int = 1080) -> Download:
    import yt_dlp

    base_opts = ytdlp_base_opts()
    try:
        with yt_dlp.YoutubeDL(base_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise DownloadError(str(exc)) from exc

    if info.get("_type") == "playlist":
        raise DownloadError("playlists/channels are not supported; pass individual video URLs")
    if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming"}:
        raise DownloadError("stream is live or upcoming; run again once the VOD is available")

    meta = summarize_info(info)
    cache = cache_dir_for(downloads_root, meta)
    cached = _find_media(cache)
    if cached and (cache / COMPLETE).exists():
        return Download(cached, json.loads((cache / "media.info.json").read_text()), cache)

    cache.mkdir(parents=True, exist_ok=True)
    opts = {
        **base_opts,
        "outtmpl": str(cache / "media.%(ext)s"),
        # Best video up to max_height + best audio; prefer H.264/AAC (cheap CPU decode later).
        "format": f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b",
        "format_sort": [f"res:{max_height}", "vcodec:h264", "acodec:m4a"],
        "merge_output_format": "mp4",
        "writeinfojson": True,
        "continuedl": True,
        "retries": 10,
        "fragment_retries": 10,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            full = ydl.extract_info(url, download=True)
            sanitized = ydl.sanitize_info(full)
    except yt_dlp.utils.DownloadError as exc:
        raise DownloadError(str(exc)) from exc

    media = _find_media(cache)
    if media is None:
        raise DownloadError(f"yt-dlp finished but no media file found in {cache}")
    (cache / "media.info.json").write_text(json.dumps(sanitized))
    (cache / COMPLETE).write_text(media.name)
    return Download(media, sanitized, cache)
