# Testing Clip Forge yourself

A step-by-step check of the whole pipeline, from a long video to finished clips.
Everything runs on a CPU-only laptop (8 cores, 31 GB RAM reference machine). Budget: about 30-60 min of machine time per hour of source
for a stream with 3 clips (most of it is rendering), plus the agent's answers.

## 0. One-time setup

```bash
cd path/to/clipforge
uv sync --extra asr-local --extra chat
cp .env.example .env            # then put GROQ_API_KEY in it (fast transcription; without it the local CPU model is used); everything else is optional
uv run pytest -q                # expect all tests to pass (~5 min)
bash adapters/install.sh                # once: /clip in Claude Code, $clip in Codex, /clip in Antigravity + Gemini CLI
```

`ffmpeg` and `ffprobe` must be on PATH. Optional: the facecam AI upscale tool (Real-ESRGAN ncnn-vulkan, needs a
Vulkan GPU) is looked up in `~/.local/share/clipforge-tools/realesrgan/`; without it facecams fall back to lanczos + sharpening.

## 1. Easiest path: let a coding agent drive it

In Claude Code (or Codex / Gemini CLI / Antigravity after `adapters/install.sh`), in this folder:

```
/clip "~/Videos/my-stream.mp4" "personal channel, TikTok + Reels + Shorts"
```

or reuse a shipped profile: `/clip <file or folder or YouTube link> "use the stream profile"`
(the second argument is a plain-English brief; the agent passes `--profile stream` to the pipeline).
Shipped profiles: `podcast`, `stream`, `gaming` (see `profiles/`).
Claude writes the brief, runs the pipeline, answers the judgment tasks (mining, context, hooks, captions),
and re-runs until a `Completed -` folder appears in `output/`.

## 2. By hand (to see every step)

```bash
uv run clipforge run "<file | folder | YouTube URL | links.txt>" --profile stream
```

- Exit code **3** = waiting for the agent: task files are in `work/<job>/tasks/`, listed in
  `work/_queue.json`. Ask Claude Code to "answer the Clip Forge tasks" (it follows CLIP_FACTORY.md),
  then run the same command again. Repeat until it prints `Completed: output/Completed - ...`.
- `uv run clipforge queue` shows every job (done / waiting / failed).
- `uv run clipforge watch` picks up videos or `links.txt` dropped into `inbox/`.
- Re-run a stage after changing settings: `--force render` (and everything after it).

## 3. Review the clips (approve / reject / change hook)

```bash
uv run clipforge review "output/Completed - <name>"
```

Open http://127.0.0.1:8770/ . For each clip: watch it, read the caption that will be posted and the
posting time, choose Approve or Reject, and optionally pick another hook variant. Press **Apply**:
- rejected clips move to `_rejected/` inside the folder (nothing is deleted); the rest are renumbered and
  `schedule.csv` / `manifest.json` follow;
- a changed hook needs a re-render: the page prints the command
  (`uv run clipforge run "<source>" --force hook`), which builds a new `Completed - <name> (2)` folder.

## 4. Optional: load into the Clip Poster Android app (or any scheduler)

The `captions/*.txt` and `schedule.csv` files follow the Clip Poster app's format; other tools can read the CSV too. Skip this section if you post another way.

1. Copy the whole `Completed - <name>` folder to the phone (USB, or `adb push "<folder>" /sdcard/Movies/`).
2. In Clip Poster: Campaign tab, pick the folder. It reads `clips/`, `captions/caption_NN.txt`,
   `covers/` and `schedule.csv` (your computer's local time, or `poster.timezone`; default one clip a day at 19:00 from tomorrow).
3. Do a **dry run** first, then a real post of clip 01.

Testing after the first scheduled date? Clip Poster marks rows more than 10 min in the past as missed (it does
not post them in a burst). Either re-time them in Clip Poster's Schedule Builder, or rebuild the file from
today: `uv run clipforge run "<source>" --profile stream --force package` (seconds; makes a new
`Completed - <name> (2)` folder).

Change the schedule: `poster.times` in `config.yaml` (e.g. `["13:00", "20:00"]` = two a day; also
`poster.start_in_days`). A profile can override it with `schedule_times:` (in `profiles/<name>.yaml`);
either one only re-runs packaging.

## 5. What to check

| Check | Where | Pass |
|---|---|---|
| Length | report.md | every clip within `clips.min_seconds` .. `clips.hard_max_seconds` (60 s .. 3 min by default) |
| Hook | first 3 s of each clip | strongest moment or a cold open; hook text readable for ~2.5 s |
| Framing | watch on the phone | the speaker / streamer is never cut; gameplay streams show the game on top and the streamer below |
| Sharpness | phone, full screen | 1080x1920, faces not smeared |
| Subtitles | phone | in sync, inside the safe zone, not over faces |
| Sound | phone | no clipping; loudness similar across clips (−14 LUFS) |
| Captions | captions/caption_NN.txt | hook keyword in line 1, 3-4 hashtags (personal profiles with `entity`/`creator`) |
| QA | report.md | no Flags you disagree with; rejected moments make sense |

Write down anything off (clip number + time + what) and open an issue, or give it to your coding agent to fix the cause in
the pipeline, not just the clip.

## 6. Docker (optional, same pipeline in a container)

```bash
docker build -t clipforge .
docker run --rm --env-file .env -v "$PWD/work:/app/work" -v "$PWD/output:/app/output" \
  -v "$PWD/inbox:/app/inbox" -v "$PWD/profiles:/app/profiles" clipforge run /app/inbox --profile stream
```

The container has no GPU, so the facecam AI upscale is skipped (lanczos + sharpening instead). The agent
answers the task files in the mounted `work/` folder as usual.

## Speaker labels (off by default)

Labels show who said what in the transcript the agent reads (useful on podcasts with several people). They do
not change framing or subtitles, and take about 3x the video's length on a reference 8-core CPU. For one new video:

```bash
CLIPFORGE_DIARIZE__ENABLED=true uv run clipforge run "<podcast>" --profile podcast
```

Use the same variable on every re-run of that video. Needs `HF_TOKEN` in `.env` and the CPU-only torch install noted in PROGRESS.md (2026-11-28).

## 7. Sponsored campaigns

Put the campaign's rules document next to the videos and name it in the brief (`mode: campaign`,
`campaign_doc: rules.md`), or tell `/clip` where it is. Its rules override RULES_PLAYBOOK (D-17): required
`@brand` / `#Ad` lines must be in the posted TikTok caption, hashtags stay within its cap, banned words are
refused, and QA fails any clip that breaks them (`campaign` check in report.md).

## Known limits

- Render time: ~5 min per minute of 60 fps clip on a reference 8-core CPU (FC 26: 4 min of clips in 21 min); webcam overlays smaller than half the panel
  width also get the AI upscale (~16 min per clip minute the first time, cached after).
- A streamer who walks out of a keyed (green-screen) shot leaves an empty chair on screen for that span.
- Speaker labels are off by default (see above); live-chat signals only when the VOD has chat replay.
