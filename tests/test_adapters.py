"""The `clip` command for other AI agents (Claude Code, Codex, Antigravity, Gemini CLI, any custom agent)."""
import os
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from clipforge.cli import app

REPO = Path(__file__).resolve().parents[1]


def test_agent_prompt_points_any_agent_at_the_factory():
    out = CliRunner().invoke(app, ["agent-prompt"])
    assert out.exit_code == 0, out.output
    text = out.output
    assert str(REPO / "CLIP_FACTORY.md") in text and "uv run clipforge" in text
    assert "__" not in text  # every placeholder filled
    full = CliRunner().invoke(app, ["agent-prompt", "--full"]).output
    assert "Run the loop" in full and len(full) > len(text) + 1000  # the playbook itself is included


def test_installer_writes_every_agent_format(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path))
    res = subprocess.run(["bash", str(REPO / "adapters" / "install.sh"), "claude", "codex", "antigravity", "gemini"],
                         env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    claude = (tmp_path / ".claude/skills/clip/SKILL.md").read_text()
    codex = (tmp_path / ".codex/skills/clip/SKILL.md").read_text()
    agy = (tmp_path / ".gemini/antigravity/skills/clip/SKILL.md").read_text()
    gem = (tmp_path / ".gemini/commands/clip.toml").read_text()
    for text in (claude, codex, agy, gem):
        assert str(REPO) in text and "__CLIPFORGE_REPO__" not in text and "CLIP_FACTORY.md" in text
    assert claude.startswith("---\nname: clip\n") and "Usage: `/clip " in claude
    assert "Usage: `$clip " in codex  # Codex invokes skills with $name
    assert "{{args}}" in gem and gem.startswith("description = ")


def test_installer_auto_detects_installed_agents(tmp_path):
    (tmp_path / ".codex").mkdir()
    env = dict(os.environ, HOME=str(tmp_path), PATH="/usr/bin:/bin")
    res = subprocess.run(["bash", str(REPO / "adapters" / "install.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / ".codex/skills/clip/SKILL.md").exists() and not (tmp_path / ".claude").exists()


def test_install_script_renders_skill_into_home(tmp_path):
    # the old entry point keeps working (README of 2026-11-21 pointed here)
    env = {**os.environ, "HOME": str(tmp_path)}
    subprocess.run(["bash", str(REPO / "adapters" / "install-claude-skill.sh")], check=True, env=env,
                   capture_output=True, text=True)
    skill = (tmp_path / ".claude" / "skills" / "clip" / "SKILL.md").read_text()
    assert str(REPO) in skill and "__CLIPFORGE_REPO__" not in skill
    assert skill.startswith("---\nname: clip\n") and "description:" in skill.split("---")[1]
    assert f'"{REPO}/CLIP_FACTORY.md"' in skill


def test_playbook_documents_formats_and_exit_code():
    text = (REPO / "CLIP_FACTORY.md").read_text()
    for needle in ("NEEDS_AGENT", "exit code 3", "result_format", "input_hash", "results/", "tasks/",
                   "brief.yaml", "--profile", "_queue.json", "RULES_PLAYBOOK.md", "campaign", "personal"):
        assert needle in text, needle
