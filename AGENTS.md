# AGENTS.md — for any AI agent working in this repo (Codex, Antigravity, Cursor, Gemini CLI, custom agents)

Clip Forge turns long videos (streams, podcasts, YouTube links) into ready-to-post 9:16 clips. The Python
pipeline does the heavy work and pauses for judgment; **you, the agent, are the LLM** (no API key needed).

## The user wants clips ("clip this", "make shorts from ...", `clip <video> "<brief>"`)
Read [CLIP_FACTORY.md](CLIP_FACTORY.md) and run the loop in it exactly:
`uv run clipforge run <file | folder | link> --profile <name> | --brief brief.yaml`, answer the task files it
leaves in `work/<job>/tasks/` (rules: [RULES_PLAYBOOK.md](RULES_PLAYBOOK.md)), re-run until `Completed:` is printed.
Saved profiles: `profiles/`. Output: `output/Completed - <video name>/` (optional Clip Poster-format captions + schedule).

## The user wants to change Clip Forge itself
Follow [CLAUDE.md](CLAUDE.md) (it applies to every agent): read README → PLAN → RULES_PLAYBOOK → OUTPUT_SPEC →
DECISIONS → TASKS → PROGRESS first; Python 3.12 + `uv`; tests with `uv run pytest -q`; CPU-only by default, no cloud-vendor lock-in; never commit keys (`.env`); the output contract in OUTPUT_SPEC.md is fixed.

## Install the `clip` command into your agent
`bash adapters/install.sh` (Claude Code `/clip`, Codex `$clip`, Antigravity `/clip`, Gemini CLI `/clip`).
Any other agent: put the output of `uv run clipforge agent-prompt` in its instructions. See adapters/README.md.
