# CLAUDE.md — instructions for the agent building Clip Forge

## Before writing any code
1. Read README.md → PLAN.md → RULES_PLAYBOOK.md → OUTPUT_SPEC.md → DECISIONS.md → TASKS.md → PROGRESS.md.
2. Work on the **first unchecked phase** in TASKS.md. Don't skip ahead.
3. If a needed decision in DECISIONS.md is `OPEN`, ask the maintainer before building around it.

## While building
- Python 3.12 + `uv`. Each stage is a module in `clipforge/stages/` with `run(job) -> artifacts`, idempotent and resumable.
- LLM judgment (D-21): the coding agent answers task files (`llm.provider: agent`, no API key); `RULES_PLAYBOOK.md` is the rules file each task points to, answers are pydantic-validated. Follow `CLIP_FACTORY.md` when running the factory.
- The pipeline must work **CPU-only** (reference machine: 8 cores, 31 GB RAM, no CUDA/ROCm). GPU use is an optional speed-up with a CPU fallback. Run vision models only on candidate windows, never on the full stream.
- No cloud-vendor lock-in: the pipeline runs locally or in Docker; cloud services (e.g. Groq/Deepgram ASR) stay optional behind config.
- Never commit API keys; use `.env` (git-ignored) + `.env.example`.
- Cite rule IDs (e.g. `R5.2`) in code comments and reject reasons where a rule drives behaviour.
- The output contract in OUTPUT_SPEC.md is fixed — don't change folder names or numbering without maintainer approval.

## After each work session
- Tick tasks in TASKS.md, update the status board + log in PROGRESS.md.
- Record any new decision in DECISIONS.md (status DECIDED, with date).
