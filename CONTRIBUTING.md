# Contributing to Clip Forge

Thanks for helping. Short version:

1. **Setup**: Python 3.12, [uv](https://docs.astral.sh/uv/), `ffmpeg` + `ffprobe` on PATH.
   `uv sync --extra asr-local --extra chat`, then `uv run pytest -q` (about 3 minutes; all tests should pass).
2. **Stages**: each pipeline stage is a module in `src/clipforge/stages/` with `run(job, out) -> artifacts`,
   idempotent and resumable (see `runner.py`). The config sections a stage reads are part of its fingerprint.
3. **Rules**: clip-quality rules are numbered in [`RULES_PLAYBOOK.md`](RULES_PLAYBOOK.md). Cite the rule id
   (e.g. `R5.2`) in code comments and reject reasons when a rule drives behaviour.
4. **Output contract** ([`OUTPUT_SPEC.md`](OUTPUT_SPEC.md)) is fixed: don't rename folders or files without discussion.
5. **Tests first** for behaviour changes. A fix found on real footage should get a regression test; if the test
   needs data from real video, store only small derived numbers (tracks, boxes), never frames or audio of
   someone else's content.
6. **Decisions**: record notable choices in [`DECISIONS.md`](DECISIONS.md) and log work in `PROGRESS.md`.
7. **Never commit** `.env`, API keys, downloaded videos, `work/` or `output/` (all git-ignored).
8. **GPU first, CPU always**: a working GPU is used when there is one, and every feature must also work without it.

Bug reports: say what you ran (`clipforge run ...`), which stage failed, and attach `work/<job>/job.log`
(remove anything private). Keep pull requests focused and be kind.

By contributing you agree your work is released under the MIT license (see [`LICENSE`](LICENSE)).
