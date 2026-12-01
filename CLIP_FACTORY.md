# CLIP_FACTORY — how a coding agent runs the clipping factory

For Claude Code, Codex, Antigravity or any agent that can run shell commands and read/write files.
You are the LLM for this pipeline: **no API key is needed**. The Python pipeline does the heavy,
deterministic work and pauses whenever it needs judgment; you answer through files. Rules for clip
quality live in `RULES_PLAYBOOK.md` (same folder as this file): read it once before answering tasks.

## 1. Understand the request

The user gives a folder of videos plus a short explanation. Turn it into a brief (`brief.yaml`):

```yaml
mode: campaign            # campaign | personal            (required)
platforms: [tiktok, reels] # tiktok | reels | shorts        (required, one or more)
campaign_doc: /abs/path/rules.md   # required for mode: campaign (rules + content + captions)
niche: GTA 6              # personal: what the channel is about
entity: GTA 6             # personal: main tag subject (the game, or the podcast creator)
creator: <creator name>   # personal: streamer / podcast creator
notes: free text from the user
subtitles: auto           # optional: auto | on | off
output_dir: /abs/path     # optional
```

- Ask the user **only** if `mode` or `platforms` is missing, or a campaign has no rules document.
- Write the brief to `<folder>/brief.yaml` (a single video file also finds the `brief.yaml` in its folder),
  or pass it with `--brief <file>`. Without a brief the run warns `no brief found` and ignores campaign rules.
- Give `campaign_doc` as an absolute path.
- Saved profiles avoid re-explaining: `--save-profile acme` stores the brief in `profiles/acme.yaml`;
  next time `--profile acme` is enough (a `--brief` file overrides profile fields).
- Precedence when they disagree: campaign document > brief > `config.yaml`.

## 2. Run the loop

Long jobs (hours of transcription) must not be killed by a shell timeout, so run detached and poll:

```bash
cd "<repo>" && nohup uv run clipforge run "<folder>" [--brief F | --profile NAME] > work/_run.log 2>&1 &
cd "<repo>" && uv run clipforge queue        # run state + per video: running | done | waiting | failed
```

`work/_queue.json` is rewritten after every video. Its `run.state` is `running` until the whole run ends, then
`finished` (a `running` state whose process is gone is shown as `crashed`). **Only act on the rows once
`run.state` is `finished`.** The run prints `NEEDS_AGENT: <n> task files waiting` and ends with **exit code 3**
when every video is either finished or waiting for you (exit 0 = all done, 1 = something failed: read
`work/_run.log` and `work/<job>/job.log`). In the queue file: a `waiting` row means exit code 3 territory;
its `tasks` list holds the task files to answer. Use those paths, because the one shared `campaign` task lives in
`work/_campaign/tasks/`, not in a job folder.

When videos are waiting:

1. Open each task file listed in the queue (`work/<job>/tasks/<step>-<hash>.json`, or `work/_campaign/tasks/...`). Task files of finished steps are deleted, so what is there still needs an answer. A task is a bundle of `items`; each has a `key`, a
   `prompt` and an `input_hash`. `answer_schema` is the JSON Schema of **one** answer.
2. Answer every item following the prompt, `RULES_PLAYBOOK.md` and the task's `brief`. If you have
   sub-agents, fan tasks out to them in parallel; if not, work through the files one by one.
3. Write one file per task to the task's `result_file` (a `results/` folder next to `tasks/`), exactly in
   `result_format`:

   ```json
   {"task_id": "<the task's task_id>",
    "answers": {"<item key>": {"input_hash": "<copied unchanged from the item>", "answer": { ... }}}}
   ```
4. Run `clipforge run` again (same command; finished stages are skipped). Repeat until every row in the
   queue is `done`. Typical pauses per batch: `campaign` (campaign mode), `mine` (moments), later the
   context gate, hooks and captions.

Validation is strict. A wrong shape, invalid JSON or a stale `input_hash` is rejected into
`results/<file>.errors.json` (readable reasons) and the task is listed again: fix and rewrite the result.
An answer for a prompt that changed since you wrote it is stale on purpose; answer the new task.

## 3. Hard rules

- Never invent anything. Leave a field empty when the source does not say (campaign rules, captions).
- Copy `input_hash` unchanged; never edit task files.
- `R9.2`: never alter what someone meant; no misleading hooks or captions (`R2.9`).
- Moment answers: use the exact **absolute** second values printed in the transcript lines (answers with
  seconds outside the window are rejected), return none rather than filler
  (a `candidates: []` answer is valid and expected for dull windows).
- Campaign mode: the campaign document's rules win over everything; provided captions are copied verbatim.
- Personal mode captions (Phase 9): 3 to 4 hashtags, first = the main entity (the game, or the podcast
  creator), second = the creator; research the niche with web search first and never invent tags.
- Do not commit or print API keys. `.env` is git-ignored; transcription uses Groq when `GROQ_API_KEY` is
  set there, otherwise it runs locally (slow but free).

## 3b. Gameplay montage mode (`--montage`, or `montage: true` in the brief / `--profile gameplay`)

For shooter footage with no commentary worth transcribing (Call of Duty and similar). One run produces **one
montage video** (60-90 s) built from the best moments, all with the same crop, colour and loudness.

```bash
uv run clipforge run <video | folder | links.txt> --montage [--name "My montage"]
```

Several inputs are merged first into one master video (one canvas, one frame rate), so moments from different
files and players share one timeline. Pipeline: no ASR, then mining, then compile, hook, one static
crosshair crop (full-height 9:16 column centred on the crosshair; the HUD falls outside it), render with
brightness / saturation / loudness matching between moments, QA, package.

Answering the tasks:

- **mine**: each item lists hotspots (a peak second, suggested bounds and signal values) and a **contact sheet
  JPG path** per hotspot. Open every sheet with your image reader: 8 frames, left to right and top to bottom,
  each labelled with its absolute source second. Return a candidate only for a real highlight (a kill or
  multi-kill, a clutch, a long or sniper shot, a near death, an explosion, a funny fail). Walking, menus and
  empty firefights are `candidates: []`. Keep start/end inside one shot (never across a hard cut into another
  clip) and near the suggested bounds. Score honestly; most moments are 4-6.
- **hook**: one on-screen hook text of at most 7 words for the whole montage, faithful to the moments listed.
- **captions**: the moment list replaces the transcript; no spoken keywords exist, so keep the hook keyword in
  the TikTok line and the YouTube title.

Tuning lives in `config.yaml` under `gameplay:` (moment and montage length, `focus_x` for a crosshair that is
not centred, `order: build_up | chronological`, `cold_open`, `match_look`, `commentary: true` to transcribe a
streamer talking over the game).

## 4. Report back

When the queue is all `done`, tell the user which videos finished, how many candidate clips each produced
(`work/<job>/mine/candidates.json`; later stages add the `Completed - <name>/` folder), what you flagged
and anything they need to decide. Keep it short.
