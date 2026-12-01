"""A job = one source video moving through the stages, checkpointed under work/<id>/."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from clipforge.config import Config
from clipforge.download import canonical_url

_URL_RE = re.compile(r"^https?://", re.I)
# yt-dlp appends " [<11-char video id>]" to downloaded file names.
_YTDLP_ID_RE = re.compile(r"\s*\[[A-Za-z0-9_-]{11}\]$")
_FS_FORBIDDEN_RE = re.compile(r'[/\\:*?"<>|\x00-\x1f]')
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def is_url(source: str) -> bool:
    return bool(_URL_RE.match(source))


def clean_stream_name(raw: str, max_len: int = 80) -> str:
    """Folder-safe stream name per OUTPUT_SPEC: strip forbidden chars, collapse spaces, cap length."""
    name = _YTDLP_ID_RE.sub("", raw.strip())
    name = _FS_FORBIDDEN_RE.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if len(name) > max_len:
        name = name[:max_len].rsplit(" ", 1)[0].rstrip(" .") or name[:max_len]
    return name or "untitled"


def _slug(text: str, max_len: int = 40) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")[:max_len].strip("-") or "job"


def job_id_for(source: str) -> str:
    """Stable id so re-running the same source resumes the same work dir."""
    if is_url(source):
        key = canonical_url(source)
        label = key.rsplit("=", 1)[-1] if "watch?v=" in key else key.rstrip("/").rsplit("/", 1)[-1]
    else:
        p = Path(source).expanduser().resolve()
        st = p.stat()
        key, label = f"{p}|{st.st_size}|{int(st.st_mtime)}", _YTDLP_ID_RE.sub("", p.stem)
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    return f"{_slug(label)}-{digest}"


@dataclass(frozen=True)
class Job:
    id: str
    source: str
    config: Config

    @classmethod
    def from_source(cls, source: str, config: Config) -> Job:
        if is_url(source):
            source = canonical_url(source)
        else:
            p = Path(source).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"source not found: {source}")
            source = str(p.resolve())
        return cls(id=job_id_for(source), source=source, config=config)

    @property
    def work_dir(self) -> Path:
        return self.config.paths.work_root / self.id

    def stage_dir(self, stage: str) -> Path:
        return self.work_dir / stage
