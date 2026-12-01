from pathlib import Path

import pytest
from pydantic import ValidationError

from clipforge.config import SubtitleMode, load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_repo_config_loads():
    cfg = load_config(REPO_CONFIG)
    assert cfg.subtitles.mode is SubtitleMode.AUTO
    assert cfg.clips.min_score == 70


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("CLIPFORGE_SUBTITLES__MODE", "off")
    monkeypatch.setenv("CLIPFORGE_CLIPS__MAX_CLIPS", "5")
    cfg = load_config(REPO_CONFIG)
    assert cfg.subtitles.mode is SubtitleMode.OFF
    assert cfg.clips.max_clips == 5


def test_unknown_keys_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("subtitles:\n  mode: auto\ntypo_section: 1\n")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_missing_config_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_section_hash_only_tracks_named_sections(cfg):
    other = cfg.model_copy(update={"hook": cfg.hook.model_copy(update={"burn_hook_text": False})})
    assert cfg.section_hash("subtitles") == other.section_hash("subtitles")
    assert cfg.section_hash("hook") != other.section_hash("hook")
