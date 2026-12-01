"""The run brief: what kind of channel this is and where the clips are going (D-21).

Built by the coding agent from the owner's one-line explanation, or loaded from a saved profile
(`profiles/<name>.yaml`) so the owner never has to explain the same channel twice. This module must
not import `clipforge.config` (config embeds `Brief`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

Mode = Literal["campaign", "personal"]
Platform = Literal["tiktok", "reels", "shorts"]


class Brief(BaseModel):
    mode: Mode
    platforms: list[Platform]
    campaign_doc: Path | None = None  # campaign mode: the owner's rules + content document
    campaign_doc_sha: str | None = None  # filled by resolve_brief so an edited doc invalidates stages
    niche: str | None = None  # personal mode: e.g. "GTA 6"
    entity: str | None = None  # personal mode: main tag subject (game, podcast creator)
    creator: str | None = None  # personal mode: streamer / creator
    notes: str = ""
    subtitles: Literal["auto", "on", "off"] | None = None
    output_dir: Path | None = None
    schedule_times: list[str] | None = None  # D-18: overrides poster.times for this profile
    montage: bool = False  # gameplay montage mode (same as `clipforge run --montage`)

    @model_validator(mode="after")
    def _check(self):
        if not self.platforms:
            raise ValueError("platforms: give at least one of tiktok, reels, shorts")
        if self.mode == "campaign" and self.campaign_doc is None:
            raise ValueError("campaign_doc: campaign mode needs the campaign rules document")
        return self


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of brief fields")
    return data


def resolve_brief(*, brief_path: Path | None, profile: str | None, folder: Path | None,
                  profiles_dir: Path) -> Brief | None:
    """Profile is the base; `brief_path` (or `<folder>/brief.yaml`) overrides it field by field.
    Returns None when nothing was supplied."""
    data: dict = {}
    found = False
    if profile:
        pf = profiles_dir / f"{profile}.yaml"
        if not pf.exists():
            raise FileNotFoundError(f"profile not found: {pf}")
        data.update(_load_yaml(pf))
        found = True
    if brief_path is not None:
        if not brief_path.exists():
            raise FileNotFoundError(f"brief file not found: {brief_path}")
        data.update(_load_yaml(brief_path))
        found = True
    elif folder is not None and folder.is_dir() and (folder / "brief.yaml").exists():
        data.update(_load_yaml(folder / "brief.yaml"))
        found = True
    if not found:
        return None

    data.pop("campaign_doc_sha", None)
    doc = data.get("campaign_doc")
    if doc:
        doc_path = Path(doc).expanduser()
        if not doc_path.is_file():
            raise FileNotFoundError(f"campaign document not found: {doc_path}")
        data["campaign_doc"] = doc_path
        data["campaign_doc_sha"] = hashlib.sha256(doc_path.read_bytes()).hexdigest()[:16]
    return Brief(**data)


def save_profile(name: str, brief: Brief, profiles_dir: Path) -> Path:
    profiles_dir.mkdir(parents=True, exist_ok=True)
    path = profiles_dir / f"{name}.yaml"
    data = brief.model_dump(mode="json", exclude_none=True, exclude={"campaign_doc_sha"})
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path
