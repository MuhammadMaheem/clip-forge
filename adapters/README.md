# Using Clip Forge from any AI agent

One template ([clip/SKILL.md.tmpl](clip/SKILL.md.tmpl)) becomes the `clip` command in each agent. Install it with:

```bash
bash adapters/install.sh                 # every agent found on this machine
bash adapters/install.sh codex gemini    # or name them
```

| Agent | Installed to | Call it with |
|---|---|---|
| Claude Code | `~/.claude/skills/clip/SKILL.md` | `/clip <video> "<brief>"` |
| Codex (CLI, app) | `~/.codex/skills/clip/SKILL.md` | `$clip <video> "<brief>"` |
| Antigravity | `~/.gemini/antigravity/skills/clip/` (+ `~/.gemini/config/skills/clip/`) | `/clip ...` or "use the clip skill on ..." |
| Gemini CLI | `~/.gemini/commands/clip.toml` | `/clip <video> "<brief>"` |
| Cursor, Aider, other repo-aware agents | nothing to install: they read `AGENTS.md` in the repo | "clip this video: ..." |
| Your own / custom agent | its system prompt or instructions | output of `uv run clipforge agent-prompt` (`--full` adds the whole playbook) |

Requirements for the agent: it can run shell commands and read/write files in this repo. The command embeds the
repo's absolute path, so re-run the installer after cloning or moving the repo.
