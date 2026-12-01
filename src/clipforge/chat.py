"""Live-chat replay: fetch (best effort) and normalize to chat.jsonl.

Normalized record: {"t": seconds from video start, "text": str, "kind": "text"|"paid"|"member"}.
Author names are dropped on purpose: moment mining only needs timing and text.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

YT_CHAT_FILE = "chat.live_chat.json"  # yt-dlp appends ".live_chat.json" to the outtmpl stem

_YT_RENDERERS = {
    "liveChatTextMessageRenderer": "text",
    "liveChatPaidMessageRenderer": "paid",
    "liveChatPaidStickerRenderer": "paid",
    "liveChatMembershipItemRenderer": "member",
}


class ChatUnavailable(RuntimeError):
    pass


# ---------- YouTube ----------

def fetch_youtube(url: str, dest_dir: Path) -> Path:
    """Download YouTube live-chat replay JSONL via yt-dlp's `live_chat` subtitle track."""
    import yt_dlp

    from clipforge.download import ytdlp_base_opts

    out = dest_dir / YT_CHAT_FILE
    if out.exists() and (dest_dir / "_chat_complete").exists():
        return out
    dest_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        **ytdlp_base_opts(),
        "skip_download": True,
        "writesubtitles": True,
        "subtitleslangs": ["live_chat"],
        "outtmpl": str(dest_dir / "chat.%(ext)s"),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError as exc:
        raise ChatUnavailable(str(exc)) from exc
    if not out.exists():
        raise ChatUnavailable("no live-chat replay for this video")
    (dest_dir / "_chat_complete").touch()
    return out


def _yt_runs_text(runs: list[dict[str, Any]]) -> str:
    parts = []
    for run in runs:
        if "text" in run:
            parts.append(run["text"])
        elif "emoji" in run:
            emoji = run["emoji"]
            shortcuts = emoji.get("shortcuts") or []
            if emoji.get("isCustomEmoji") and shortcuts:
                parts.append(shortcuts[0])  # channel emote, e.g. ":_speedLaugh:"
            else:
                parts.append(emoji.get("emojiId") or (shortcuts[0] if shortcuts else ""))
    return "".join(parts).strip()


def normalize_youtube(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        replay = obj.get("replayChatItemAction")
        if not replay:
            continue
        try:
            t = int(replay.get("videoOffsetTimeMsec", -1)) / 1000
        except (TypeError, ValueError):
            continue
        if t < 0:
            continue  # messages sent before the stream started
        for action in replay.get("actions", []):
            item = action.get("addChatItemAction", {}).get("item", {})
            for renderer, kind in _YT_RENDERERS.items():
                body = item.get(renderer)
                if body is None:
                    continue
                msg = body.get("message") or body.get("headerSubtext") or {}
                text = _yt_runs_text(msg.get("runs", []))
                if text or kind != "text":
                    yield {"t": round(t, 3), "text": text, "kind": kind}


# ---------- Twitch (optional extra: `clipforge[chat]`) ----------

def fetch_twitch(url: str) -> Iterator[dict[str, Any]]:
    try:
        from chat_downloader import ChatDownloader
    except ImportError as exc:
        raise ChatUnavailable("Twitch chat needs the optional extra: uv sync --extra chat") from exc
    try:
        chat = ChatDownloader().get_chat(url)
        for m in chat:
            t = m.get("time_in_seconds")
            if t is None or t < 0:
                continue
            yield {"t": round(float(t), 3), "text": (m.get("message") or "").strip(), "kind": "text"}
    except Exception as exc:  # chat-downloader raises many unrelated types
        raise ChatUnavailable(f"{type(exc).__name__}: {exc}") from exc


# ---------- common ----------

def write_jsonl(records: Iterable[dict[str, Any]], dst: Path) -> int:
    n = 0
    with dst.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def summarize(path: Path) -> dict[str, Any]:
    """Message count and the busiest minutes (a first look at chat spikes)."""
    per_min: Counter[int] = Counter()
    n = 0
    with path.open() as fh:
        for line in fh:
            per_min[int(json.loads(line)["t"] // 60)] += 1
            n += 1
    top = [{"minute": m, "messages": c} for m, c in per_min.most_common(5)]
    return {"messages": n, "busiest_minutes": top}
