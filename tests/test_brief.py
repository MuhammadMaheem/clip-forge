import pytest
import yaml

from clipforge import brief as brief_mod
from clipforge.brief import Brief, resolve_brief, save_profile
from clipforge.config import load_config


def write(path, data):
    path.write_text(yaml.safe_dump(data))
    return path


def test_personal_brief_needs_platform(tmp_path):
    f = write(tmp_path / "b.yaml", {"mode": "personal"})
    with pytest.raises(ValueError, match="platforms"):
        resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)


def test_missing_mode_names_the_field(tmp_path):
    f = write(tmp_path / "b.yaml", {"platforms": ["tiktok"]})
    with pytest.raises(ValueError, match="mode"):
        resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)


def test_campaign_requires_doc():
    with pytest.raises(ValueError, match="campaign_doc"):
        Brief(mode="campaign", platforms=["tiktok"])


def test_nothing_supplied_returns_none(tmp_path):
    assert resolve_brief(brief_path=None, profile=None, folder=tmp_path, profiles_dir=tmp_path) is None


def test_folder_brief_yaml_is_picked_up(tmp_path):
    write(tmp_path / "brief.yaml", {"mode": "personal", "platforms": ["shorts"], "niche": "gta 6"})
    b = resolve_brief(brief_path=None, profile=None, folder=tmp_path, profiles_dir=tmp_path / "profiles")
    assert b.platforms == ["shorts"] and b.niche == "gta 6"


def test_profile_is_base_and_brief_overrides(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    write(profiles / "main.yaml", {"mode": "personal", "platforms": ["tiktok"], "notes": "keep it funny"})
    f = write(tmp_path / "b.yaml", {"platforms": ["reels", "shorts"]})
    b = resolve_brief(brief_path=f, profile="main", folder=None, profiles_dir=profiles)
    assert b.platforms == ["reels", "shorts"] and b.notes == "keep it funny" and b.mode == "personal"


def test_missing_profile_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_brief(brief_path=None, profile="nope", folder=None, profiles_dir=tmp_path)


def test_missing_campaign_doc_raises_filenotfound(tmp_path):
    f = write(tmp_path / "b.yaml", {"mode": "campaign", "platforms": ["tiktok"],
                                    "campaign_doc": str(tmp_path / "gone.md")})
    with pytest.raises(FileNotFoundError):
        resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)


def test_doc_edit_changes_sha(tmp_path):
    doc = tmp_path / "rules.md"
    doc.write_text("tag @acme")
    f = write(tmp_path / "b.yaml", {"mode": "campaign", "platforms": ["tiktok"], "campaign_doc": str(doc)})
    one = resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)
    doc.write_text("tag @acme and #ad")
    two = resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)
    assert one.campaign_doc_sha and one.campaign_doc_sha != two.campaign_doc_sha


def test_save_profile_roundtrip_drops_sha(tmp_path):
    doc = tmp_path / "rules.md"
    doc.write_text("x")
    f = write(tmp_path / "b.yaml", {"mode": "campaign", "platforms": ["tiktok"], "campaign_doc": str(doc)})
    b = resolve_brief(brief_path=f, profile=None, folder=None, profiles_dir=tmp_path)
    path = save_profile("acme", b, tmp_path / "profiles")
    assert "campaign_doc_sha" not in path.read_text()
    again = resolve_brief(brief_path=None, profile="acme", folder=None, profiles_dir=tmp_path / "profiles")
    assert again.mode == "campaign" and again.campaign_doc_sha == b.campaign_doc_sha


def test_config_accepts_brief_and_hash_tracks_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = load_config(None, brief={"mode": "personal", "platforms": ["tiktok"]})
    b = load_config(None, brief={"mode": "personal", "platforms": ["tiktok", "reels"]})
    assert a.section_hash("brief") != b.section_hash("brief")
    assert load_config(None).brief is None
    assert not hasattr(brief_mod, "config")  # brief.py must not import clipforge.config
