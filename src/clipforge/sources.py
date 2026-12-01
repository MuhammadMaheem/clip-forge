"""Where sources come from: CLI args, link-list files, and the inbox folder."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from clipforge.download import VIDEO_EXTS
from clipforge.job import is_url

LINK_LIST_EXTS = {".txt", ".url"}
LEDGER = ".clipforge-ledger.json"


def read_link_list(path: Path) -> list[str]:
    """One URL or file path per line; blank lines and `#` comments ignored.
    Also accepts Windows `.url` shortcut files (`URL=...`)."""
    out = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.upper().startswith("URL="):
            line = line[4:].strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        out.append(line)
    return out


def expand_sources(args: list[str]) -> list[str]:
    """CLI args -> sources. A `.txt`/`.url` file arg is replaced by the links inside it; a folder is
    replaced by the video files directly inside it (sorted, hidden files skipped, not recursive)."""
    out: list[str] = []
    for arg in args:
        p = Path(arg).expanduser()
        if not is_url(arg) and p.is_dir():
            out.extend(str(f) for f in sorted(p.iterdir())
                       if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in VIDEO_EXTS)
        elif not is_url(arg) and p.suffix.lower() in LINK_LIST_EXTS and p.is_file():
            out.extend(read_link_list(p))
        else:
            out.append(arg)
    return list(dict.fromkeys(out))  # de-dupe, keep order


# ---------- inbox ----------

@dataclass(frozen=True)
class InboxItem:
    key: str      # ledger key
    source: str   # path or URL handed to the pipeline
    origin: str   # inbox file it came from


class Ledger:
    """Remembers what the watcher already processed, so nothing runs twice."""

    def __init__(self, inbox: Path):
        self.path = inbox / LEDGER
        self.data: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def status(self, key: str) -> str | None:
        return self.data.get(key, {}).get("status")

    def mark(self, key: str, status: str, **fields) -> None:
        self.data[key] = {"status": status, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        tmp.replace(self.path)


def _file_key(p: Path) -> str:
    st = p.stat()
    return f"file:{p.name}|{st.st_size}|{int(st.st_mtime)}"


def scan_inbox(inbox: Path, ledger: Ledger, *, settle_seconds: float,
               retry_failed: bool = False, now: float | None = None) -> list[InboxItem]:
    """New, settled inbox items. Files still being copied (modified < settle_seconds ago) wait."""
    now = time.time() if now is None else now
    skip = {"done"} if retry_failed else {"done", "failed"}
    items: list[InboxItem] = []
    if not inbox.is_dir():
        return items
    for p in sorted(inbox.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext not in VIDEO_EXTS and ext not in LINK_LIST_EXTS:
            continue
        if now - p.stat().st_mtime < settle_seconds:
            continue
        if ext in VIDEO_EXTS:
            key = _file_key(p)
            if ledger.status(key) not in skip:
                items.append(InboxItem(key, str(p.resolve()), p.name))
        else:
            for link in read_link_list(p):
                key = f"link:{link}"
                if ledger.status(key) not in skip:
                    items.append(InboxItem(key, link, p.name))
    return items
