<p align="center">
  <img src="docs/media/banner.png" alt="Clip Forge: long videos in, ready-to-post clips out" width="100%">
</p>

# Clip Forge

[![CI](https://github.com/MuhammadMaheem/clip-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadMaheem/clip-forge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-FFE600)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-0E5A57)

**Give it a long video. Get back ready-to-post vertical clips.**

**Free and open source** under the [MIT license](#license): anyone can install it, use it, change it and share it,
also for paid work.

Clip Forge turns podcasts, live-stream recordings and gameplay into short **1080×1920 (9:16)** videos for
TikTok, Instagram Reels and YouTube Shorts. For every video it:

1. **finds the strong moments** (funny, dramatic, a big kill, a wild story),
2. **checks each moment makes sense on its own** to someone who never saw the rest,
3. **builds a hook** for the first seconds,
4. **frames the speaker or the action** so nobody is cut in half,
5. **burns in word-by-word subtitles**, a cover image and a ready caption with hashtags,
6. **checks every clip** (size, length, loudness, black frames, cut-off faces) before it hands it over.

It **uses your graphics card when it has a working one and your CPU when it doesn't**
([details](#cpu-and-gpu)), and it **needs no paid AI API key**: the coding assistant you already use makes the
judgment calls ([how](#how-it-works-in-plain-words)).

<p align="center">
  <img src="docs/media/demo.gif" alt="Animation: the vertical crop follows whoever is talking, then the clip gets hook text and word-by-word subtitles" width="720">
  <br><sub>An illustration of what the pipeline does, not a screen recording.</sub>
</p>

```text
you:    clipforge run "https://youtube.com/watch?v=..." --profile podcast
result: output/Completed - <video name>/
          clips/      clip_01.mp4, clip_02.mp4 ...   (1080x1920, H.264, -14 LUFS loudness)
          captions/   caption_01.md / .txt           (TikTok + YouTube Shorts text, hashtags)
          covers/     cover_01.jpg ...
          manifest.json   report.md   schedule.csv
```

## Quick start

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/), `git`, `ffmpeg` and a coding assistant
(Claude Code, Codex, Gemini CLI, Cursor...). On Linux, macOS or WSL2:

```bash
git clone https://github.com/MuhammadMaheem/clip-forge.git
cd clip-forge
uv sync --extra asr-local --extra chat    # installs everything into this folder
uv run clipforge hardware                 # shows whether your GPU or CPU will be used
bash adapters/install.sh                  # adds the /clip command to your assistant
```

Then tell your assistant:

```text
/clip ~/Videos/my-podcast.mp4 "my channel, post to TikTok and Shorts, use the podcast profile"
```

In Codex type `$clip` instead of `/clip`. In Cursor or Aider skip the last command and just say "clip this video: ...".

New to this? The [install guide](#install-guide) explains every step, including how to get `uv` and `ffmpeg`.

---

## Contents

1. [What it can do](#what-it-can-do)
2. [How it works, in plain words](#how-it-works-in-plain-words)
3. [Install guide](#install-guide) (Linux, macOS, Windows)
4. [Your first run](#your-first-run)
5. [Gameplay montages](#gameplay-montages)
6. [What you get back](#what-you-get-back)
7. [Everyday commands](#everyday-commands)
8. [Profiles and briefs](#profiles-and-briefs-telling-it-about-your-channel)
9. [Settings you may want to change](#settings-you-may-want-to-change)
10. [Optional extras](#optional-extras)
11. [CPU and GPU](#cpu-and-gpu)
12. [Speed and cost](#speed-and-cost)
13. [Troubleshooting](#troubleshooting)
14. [Limits, in honesty](#limits-in-honesty)
15. [Project map and development](#project-map-and-development)
16. [License](#license)

---

## What it can do

| Kind of video | Works? | Profile | What you get |
|---|---|---|---|
| **Podcasts and interviews** | ✅ | `podcast` | The funniest or strongest moments, one clip each. Follows whoever is talking across camera angles; split screen only when two people react together. |
| **Live streams** (just chatting, IRL, gameplay with a facecam) | ✅ | `stream` | One clip per moment. With a facecam: game on top, streamer below. IRL: follows the streamer. Uses chat spikes as a hint when the recording has chat replay. |
| **Gameplay where the player talks** | ✅ | `gaming` | Like `stream`, tuned for clutches, fails and reactions. |
| **Silent / game-audio-only gameplay** (Call of Duty, shooters) | ✅ | `gameplay` | **One montage video** (60-90 s) of the best moments, with one crop, one colour balance and one loudness so it feels like a single player in a single match. See [Gameplay montages](#gameplay-montages). |

Inputs it accepts: a video file, a **folder** of videos, a **URL** (YouTube, Twitch, Kick and anything else
[yt-dlp](https://github.com/yt-dlp/yt-dlp) supports), or a **`.txt` file listing links**, one per line.

---

## How it works, in plain words

Clip Forge is a pipeline of small steps. The heavy lifting (downloading, transcribing, tracking faces, cutting,
encoding) is normal software. The **judgment** steps ("is this moment actually good?", "write a hook", "write a
caption") need an intelligence, and that is **your coding assistant** (Claude Code, Codex, Gemini CLI,
Antigravity, Cursor, Aider or any assistant that can run shell commands and read/write files).

This is how the hand-off works:

1. You run `clipforge run ...`. It does all the automatic steps.
2. When it needs a judgment, it **writes question files** into `work/<video>/tasks/` and **stops** with exit
   code `3`. This is **not an error**. It means "waiting for the assistant".
3. Your assistant reads the question files and writes answer files into `work/<video>/results/`.
4. You run the **same command again**. Finished steps are skipped; it checks the answers and carries on.
5. Repeat until it prints `Completed: output/...`.

Answers are validated strictly, so a wrong or outdated answer is rejected with a readable reason instead of
silently producing a bad clip.

You do **not** have to do the loop by hand. Install the `/clip` command once
([step 6 of the install guide](#6-optional-but-recommended-install-the-clip-command-for-your-assistant)) and the
assistant runs the whole loop for you.

The steps, in order (each one is saved, so a crash resumes where it stopped):

```text
ingest ─▶ transcribe ─▶ campaign ─▶ mine ─▶ context ─▶ hook ─▶ reframe ─▶ render ─▶ covers ─▶ captions ─▶ qa ─▶ package
```

| Step | What it does |
|---|---|
| **ingest** | Reads your file or downloads the URL (up to 4K), extracts audio, fetches chat replay if the video has it. |
| **transcribe** | Turns speech into text with a timestamp for every word (Groq cloud, Deepgram, or local `faster-whisper`). Skipped for silent gameplay. |
| **campaign** | Optional: applies a sponsor's rules document (required hashtags, banned words, length limits). |
| **mine** | Finds candidate moments from loudness, chat activity, speech pace and scene cuts, then the assistant judges them. Each gets a score. |
| **context** | Every clip must make sense to a stranger: extend it backwards, add a short context line, or reject it. |
| **hook** | Trims dead air and a slow start, writes the on-screen hook text, optionally opens with a flash of the best second. |
| **reframe** | Face / person detection and camera-cut tracking choose a layout per shot with no half-cut people. |
| **render** | Burns word-by-word subtitles, makes the cut, normalises loudness to −14 LUFS, encodes H.264. |
| **covers** | Picks a sharp frame and adds a title. |
| **captions** | TikTok caption, YouTube Shorts title and description, hashtags, keywords. |
| **qa** | Checks every finished clip. A clip that fails is **not** packaged. |
| **package** | Writes the `Completed - <name>/` folder with a report. |

The rules each step follows are numbered in [`RULES_PLAYBOOK.md`](RULES_PLAYBOOK.md); the exact file layout is in
[`OUTPUT_SPEC.md`](OUTPUT_SPEC.md).

---

## Install guide

### What you need

| Thing | Why | Notes |
|---|---|---|
| A computer with **8 GB RAM or more** | Video processing | 16 GB+ is comfortable. A graphics card is used when there is one, but not needed. |
| **Free disk space** | Downloads and working files | At least **10 GB free** per hour of high-quality source video. The `work/` folder holds downloads and caches. |
| **Python 3.12** | Runs the code | You do **not** need to install it yourself: `uv` (below) downloads the right version. |
| **uv** | Installs Python and the project | One command, see step 1. |
| **ffmpeg** (with `ffprobe`) | Cuts and encodes video | See step 2. |
| **git** | To download the project | See step 2. |
| A **coding assistant** | Makes the judgment calls | Claude Code, Codex, Gemini CLI, Antigravity, Cursor, Aider... |
| *Optional:* a free **Groq API key** | Transcribes a 6-hour stream in minutes instead of hours | Without it, transcription runs on your CPU, about real time. |
| *Optional:* **Node.js** | Lets yt-dlp read some YouTube pages | Only if a YouTube download complains. |

**Tested on Linux** (Kali / Debian and Ubuntu; on the CPU and on Intel graphics). macOS should work the same way (not tested by the author).
**Windows:** use **WSL2** (Ubuntu inside Windows) and follow the Linux steps there. Native Windows is not tested.

### 1. Install `uv`

Linux / macOS / WSL2:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen the terminal, then check it works:

```bash
uv --version
```

### 2. Install `ffmpeg` and `git`

```bash
# Ubuntu / Debian / Kali / WSL2
sudo apt update && sudo apt install -y ffmpeg git

# macOS (Homebrew: https://brew.sh)
brew install ffmpeg git
```

Check that both video tools exist:

```bash
ffmpeg -version
ffprobe -version
```

### 3. Download Clip Forge

```bash
git clone https://github.com/MuhammadMaheem/clip-forge.git
cd clip-forge
```

### 4. Install the project

```bash
uv sync --extra asr-local --extra chat
```

What this does: creates a private Python environment inside the folder (`.venv`), downloads Python 3.12 if you
do not have it, and installs everything. `asr-local` adds offline transcription, `chat` adds Twitch chat replay.
It can take a few minutes. Nothing is installed system-wide.

### 5. Check the install

```bash
uv run clipforge --help
```

You should see a list of commands (`run`, `queue`, `status`, `watch`, `review`, ...). To run the project's own
test-suite as well (about 3 minutes):

```bash
uv run pytest -q
```

### 6. Optional but recommended: install the `/clip` command for your assistant

```bash
bash adapters/install.sh
```

This finds the assistants on your machine and adds a `clip` command to each:

| Assistant | You then type |
|---|---|
| Claude Code | `/clip <video> "<what the channel is about>"` |
| Codex | `$clip <video> "<brief>"` |
| Antigravity, Gemini CLI | `/clip <video> "<brief>"` |
| Cursor, Aider, others | Nothing to install: they read `AGENTS.md`. Tell them: "clip this video: ..." |
| A custom agent | Put the output of `uv run clipforge agent-prompt` in its instructions |

The installed command contains the **absolute path** of the folder, so run the installer again if you move the
project.

### 7. Optional: add API keys

```bash
cp .env.example .env
```

Open `.env` in a text editor and fill what you want. **Never share or commit this file** (git already ignores it).

| Key | What for | Needed? |
|---|---|---|
| `GROQ_API_KEY` | Very fast cloud transcription (free tier at console.groq.com) | No. Without it, transcription runs on your CPU. |
| `DEEPGRAM_API_KEY` | Another cloud transcription option | No |
| `HF_TOKEN` | Speaker labels (`pyannote`), see [extras](#optional-extras) | No |
| `ANTHROPIC_API_KEY` | Only if you switch `llm.provider` to `anthropic` | No. Normally **not used**. |

### Updating later

```bash
git pull
uv sync --extra asr-local --extra chat
```

---

## Your first run

### The easy way: let your assistant do it

Open your assistant (after installing `/clip`) and say:

```text
/clip ~/Videos/my-podcast.mp4 "my channel, post to TikTok and Shorts, use the podcast profile"
```

The assistant writes a short **brief** (what kind of channel, which platforms), runs the pipeline, answers the
question files, and re-runs until the clips are ready. Then open `output/Completed - <video name>/`.

### By hand: see every step

1. Run the pipeline on a video (a URL works too):

   ```bash
   uv run clipforge run ~/Videos/my-podcast.mp4 --profile podcast
   ```

2. It stops and prints something like `NEEDS_AGENT: 1 task files waiting`. That is exit code `3`, not an error.
   See what is waiting:

   ```bash
   uv run clipforge queue
   ```

3. Open the listed file in `work/<video>/tasks/`. Each file has `items` with a `prompt` to answer and says
   exactly where to write the answer file and in which format (`result_file`, `result_format`). Your assistant
   can do this for you: *"Read the task files listed by `clipforge queue` and answer them following
   `CLIP_FACTORY.md`."*

4. Run the **same** command again. Repeat steps 2-4 until it prints:

   ```text
   Completed: output/Completed - <video name>
   ```

The full instructions the assistant follows are in [`CLIP_FACTORY.md`](CLIP_FACTORY.md). A step-by-step testing
walkthrough is in [`docs/TESTING.md`](docs/TESTING.md).

> **Tip:** try a **5-10 minute video first**. Everything from download to a packaged clip finishes quickly, and you
> learn the loop before pointing it at a 6-hour stream.

---

## Gameplay montages

For shooter footage where there is no commentary worth transcribing (Call of Duty and similar), use montage
mode. It produces **one video** built from the best moments of your footage, all with the same look.

```bash
# one gameplay video (file or URL)
uv run clipforge run ~/Videos/match.mp4 --montage

# a folder of separate clips: they are merged into one master first
uv run clipforge run ~/Videos/cod-clips/ --montage --name "My CoD montage"

# the same thing through the profile
uv run clipforge run ~/Videos/match.mp4 --profile gameplay
```

What happens:

- **No transcription** (game sound is not speech). Hotspots are found from gunfire/explosion loudness, motion
  and on-screen kill/medal pop-ups.
- **The assistant looks at images.** Each hotspot comes with a *contact sheet* (8 frames, each labelled with its
  second). It decides whether a real highlight happens and where it starts and ends.
- **The best moments are compiled** into one 60-90 s video, weakest first and the best last, with a short
  1.8 s flash of the best moment at the start as the hook.
- **One look for every moment:** the same full-height 9:16 **crosshair crop** (the HUD falls outside it), and
  brightness, colour saturation and loudness are matched between moments.
- If there are not enough good moments to reach 60 s, the result is flagged `short:` and **fails the QA length
  check on purpose** instead of being padded. Give it more footage, or lower `gameplay.montage_min`.

Montage settings live under `gameplay:` in `config.yaml`:

| Setting | Default | Meaning |
|---|---|---|
| `montage_min` / `montage_max` | 60 / 90 | Length of the finished video, seconds |
| `moment_min` / `moment_max` | 5 / 22 | Length of one highlight, seconds |
| `max_montages` | 3 | How many montage videos one run may produce |
| `focus_x` | 0.5 | Where the crosshair is, as a share of the width (0.5 = centre). Move it if the crosshair is not centred. |
| `order` | `build_up` | `build_up` = weakest first, best last. `chronological` = in footage order. |
| `cold_open` | true | Start with a flash of the best moment |
| `match_look` | true | Even out brightness, colour and loudness between moments |
| `commentary` | false | Set true to also transcribe a streamer talking over the game |
| `merge_height` | 1080 | Resolution of the merged master when you give several files |

Details for the assistant (what to answer at each step) are in section 3b of [`CLIP_FACTORY.md`](CLIP_FACTORY.md).

---

## What you get back

```text
output/Completed - <video name>/
  clips/
    clip_01.mp4          1080x1920 H.264 High, -14 LUFS, ready to upload
  captions/
    caption_01.md        full breakdown: hook, TikTok text, YouTube title/description, keywords, pinned comment
    caption_01.txt       the ready-to-post TikTok text (caption + hashtags)
  covers/
    cover_01.jpg         1080x1920 cover with a short title
  manifest.json          machine-readable details (scores, timings, hook options)
  report.md              human-readable summary: what was picked, what failed QA and why
  schedule.csv           optional posting schedule (date, time per clip)
```

- While a run is in progress the folder is called `_processing - <name>`; it is renamed to `Completed - <name>`
  only when everything is done.
- Clips that **fail the automatic QA are left out** and listed in `report.md` with the reason.
- To look at the clips and approve, reject or swap a hook in your browser:

  ```bash
  uv run clipforge review "output/Completed - <video name>"
  ```

---

## Everyday commands

```bash
uv run clipforge run <file | folder | URL | links.txt> [options]
uv run clipforge queue                       # what is done / waiting for the assistant / failed
uv run clipforge status <source>             # state of every step for one video
uv run clipforge watch [--once]              # process videos dropped into the inbox/ folder
uv run clipforge review "output/Completed - <name>"   # browser page to approve / reject / change hook
uv run clipforge hardware                    # which CPU / GPU will be used on this machine
uv run clipforge stages                      # list the steps
uv run clipforge agent-prompt [--full]       # instructions to paste into any assistant
```

Useful options for `run`:

| Option | Meaning |
|---|---|
| `--profile NAME` | Use a saved brief from `profiles/NAME.yaml` (`podcast`, `stream`, `gaming`, `gameplay`) |
| `--brief file.yaml` | Use a brief file; its fields override the profile |
| `--until STAGE` | Stop after a step (for example `--until mine` to look at the candidate moments first) |
| `--force STAGE` | Re-run a step and everything after it (for example `--force render` after changing render settings) |
| `--device auto\|cpu\|gpu` | Use a working GPU when there is one (`auto`, default), never (`cpu`), or say so when none works (`gpu`) |
| `--montage` | Gameplay montage mode |
| `--name "Title"` | Name of the merged montage video |
| `--save-profile NAME` | Save the brief you used as `profiles/NAME.yaml` |
| `--config file.yaml` | Use another settings file |

Exit codes of `run`: `0` all done, `1` something failed (read the message), `3` waiting for the assistant.

**Docker (CPU only), if you prefer a container:**

```bash
docker build -t clipforge .
docker run --rm --env-file .env -v "$PWD/work:/app/work" -v "$PWD/output:/app/output" \
  -v "$PWD/inbox:/app/inbox" -v "$PWD/profiles:/app/profiles" clipforge run /app/inbox --profile stream
```

---

## Profiles and briefs: telling it about your channel

A **brief** is a short YAML file that says what the channel is about and where the clips go. A **profile** is a
brief saved in `profiles/` so you never explain it twice. Four are included; copy one and edit it:

```yaml
# profiles/my-channel.yaml
mode: personal                      # personal = your own channel; campaign = follow a sponsor's rules document
platforms: [tiktok, reels, shorts]  # one or more
niche: podcast                      # what the channel is about
entity: My Show                     # becomes the FIRST hashtag (the show / game)
creator: Host Name                  # becomes the SECOND hashtag
notes: >-                           # free text: what a good clip is for you
  Pick funny stories and strong opinions. Skip sponsor reads.
subtitles: auto                     # auto | on | off
```

| Field | Notes |
|---|---|
| `mode` | `personal`, or `campaign` (needs `campaign_doc:` pointing at the sponsor's rules file: required hashtags, banned words, lengths) |
| `platforms` | `tiktok`, `reels`, `shorts` |
| `entity` / `creator` | Used for the first hashtags in personal mode |
| `subtitles` | `auto` burns subtitles when there is enough speech, `on` / `off` force it |
| `montage` | `true` = gameplay montage mode (same as `--montage`) |
| `schedule_times` | Posting times for `schedule.csv`, for example `["12:00", "19:00"]` |

Use it with `--profile my-channel`. A file called `brief.yaml` next to your videos is picked up automatically.

---

## Settings you may want to change

All defaults are in [`config.yaml`](config.yaml). You can edit it, or override one value for one run with an
environment variable (nested names are joined with two underscores):

```bash
CLIPFORGE_SUBTITLES__MODE=off uv run clipforge run video.mp4 --profile podcast
CLIPFORGE_RENDER__PRESET=veryfast uv run clipforge run video.mp4 --profile podcast
```

| Setting | Default | What it changes |
|---|---|---|
| `clips.min_seconds` / `max_seconds` | 60 / 90 | Length of normal clips (story clips may go to `story_max_seconds`: 120) |
| `clips.min_score` | 70 | How good a moment must be to become a clip (0-100). Lower it for more clips. |
| `clips.max_clips` | 30 | Upper limit per video |
| `subtitles.mode` | `auto` | `auto` / `on` / `off`; also `size`, `highlight` colour, `uppercase` |
| `hook.burn_hook_text` | true | Show the hook text on the first frames |
| `asr.backend` | `auto` | `auto` uses Groq if a key exists, else local; or force `groq`, `deepgram`, `local` |
| `asr.language` | auto-detect | Set `en` etc. to force a language |
| `glossary.terms` | empty | Names the speech recogniser keeps getting wrong, e.g. `["MyShow", "Host Name"]` |
| `ingest.max_height` | 2160 | Highest download quality (more pixels = sharper crops) |
| `render.preset` | `slow` | x264 speed vs size. `veryfast` renders much faster with slightly bigger files. |
| `render.crf` | 17 | Quality (lower = better and bigger) |
| `render.workers` | 2 | How many clips render at the same time |
| `hardware.device` | `auto` | `auto` = a working GPU else CPU, `cpu` = never use a GPU, `gpu` |
| `qa.lufs_target` | −14 | Loudness target |
| `paths.work_root` / `output_root` | `work` / `output` | Where working files and results go |
| `poster.times` | `["19:00"]` | Daily posting slots written to `schedule.csv` |
| `poster.timezone` | empty | Empty = your computer's local time, or a name such as `America/New_York` |

Changing a setting re-runs only the steps that depend on it.

---

## Optional extras

Install an extra by adding `--extra NAME` to `uv sync`.

| Extra | Adds | Cost |
|---|---|---|
| `asr-local` | Offline transcription with `faster-whisper` (first use downloads a model of roughly 1.6 GB) | none, recommended |
| `chat` | Twitch chat replay as a "this was exciting" signal (YouTube chat needs no extra) | none |
| `align` | WhisperX word alignment for the local transcriber | pulls PyTorch (large) |
| `diarize` | Speaker labels with `pyannote.audio`. Needs `HF_TOKEN` and accepting the model terms on Hugging Face. Off by default: about 3× the video length on a CPU. Turn on with `CLIPFORGE_DIARIZE__ENABLED=true`. | pulls PyTorch (large) |

**GPU facecam upscaling (optional):** small streamer facecam overlays are sharpened with Real-ESRGAN
(`ncnn-vulkan`, works on any Vulkan GPU). It is used automatically only when the tool is installed at the path in
`render.facecam_ai_tool`; otherwise facecams use normal sharpening.

---

## CPU and GPU

**GPU first, CPU otherwise.** There is nothing to configure. Before the first render, Clip Forge encodes a short test
picture on each GPU encoder it finds and compares the result with the original, because some old or broken cards
report success and return garbage. The first one that passes is used. If a GPU render still crashes or writes a broken
file, that clip is done again on the CPU and the reason goes into the log.

| Work | GPU used when available | Otherwise |
|---|---|---|
| **Video encoding** (the slowest step) | NVIDIA **NVENC**, Intel **QSV**, **VAAPI** (Linux Intel/AMD), Apple **VideoToolbox**, AMD **AMF** | `libx264` on the CPU (best quality per file size) |
| **Local transcription** (`faster-whisper`) | NVIDIA **CUDA** (float16) | CPU (int8) |
| **Facecam sharpening** | Real-ESRGAN on any Vulkan GPU, if you installed the tool (see extras) | Normal sharpening |
| Face / person detection, cutting, subtitles | CPU only | |

See what your machine will use:

```bash
uv run clipforge hardware
```

It lists every GPU encoder ffmpeg offers, whether it passed a real test encode, and what rendering and
transcription will use. Choose the behaviour per run with `--device auto|cpu|gpu`, or in `config.yaml`
(`hardware.device`), or with `CLIPFORGE_HARDWARE__DEVICE=cpu`.

Notes:

- `auto` (default) uses a working GPU encoder when it finds one. A CPU `libx264` encode at the default `slow` preset
  gives slightly better quality per megabyte. For the best possible file, use `--device cpu`.
- NVIDIA transcription needs the CUDA 12 libraries (cuBLAS and cuDNN) installed, as for any `faster-whisper` GPU
  use. If they are missing, Clip Forge falls back to the CPU on its own.
- **What has really been run:** VAAPI on Intel UHD 620 graphics, and the CPU. NVENC, QSV, VideoToolbox, AMF and CUDA
  are written to the ffmpeg and faster-whisper documentation but have not been run by the author yet (QSV does not
  start on that laptop, and there is no NVIDIA, Apple or recent AMD card here). If one misbehaves for you, please
  [open an issue](https://github.com/MuhammadMaheem/clip-forge/issues) with the output of `clipforge hardware`.
- The Docker image is CPU only.

Measured on one laptop (8 threads, Intel UHD 620), rendering 8 seconds of finished 1080×1920 video:

| Footage | CPU (`libx264 slow`) | GPU (VAAPI) | Speed-up | File bitrate, CPU → GPU |
|---|---|---|---|---|
| Talking head | 18.3 s | 11.7 s | 1.6× | 3.2 → 3.3 Mbps |
| Fast gameplay | 55.2 s | 14.4 s | 3.8× | 13.4 → 20.5 Mbps |

The two versions look nearly the same (SSIM 0.99).

---

## Speed and cost

Measured on a laptop with 8 CPU threads and 31 GB RAM, on the CPU. Your machine will differ.

| Job | Roughly |
|---|---|
| Transcription, Groq | A 6-hour stream in a couple of minutes |
| Transcription, local CPU | About real time (a 1-hour video takes close to an hour) |
| Finding moments in gameplay | About 15-35 s for a 3-4 minute file (1080p or 4K) |
| Rendering | About 2 minutes of work per minute of finished talking-head clip, up to about 9 minutes per minute for a gameplay montage, at the default `slow` preset. `veryfast` is much quicker. |
| Money | **$0** with local transcription. Groq has a free tier. No LLM API bill: the assistant you already use does the judging. |

---

## Troubleshooting

| Problem | What to do |
|---|---|
| `command not found: uv` | Reopen the terminal after installing, or run `source ~/.bashrc`. Reinstall with the command in step 1. |
| `ffmpeg: command not found` / `ffprobe not found` | Install ffmpeg (step 2) and make sure `ffmpeg -version` works in the same terminal. |
| The run stops and says `NEEDS_AGENT` (exit code 3) | Normal. Answer the task files (or let `/clip` do it) and run the same command again. See [How it works](#how-it-works-in-plain-words). |
| `no brief found` warning | You did not give a profile. Add `--profile podcast` (or `stream`, `gaming`, `gameplay`), or put a `brief.yaml` next to the video. |
| My answer file was rejected | Open `work/<video>/results/<file>.errors.json`; it says what is wrong (wrong shape, outdated `input_hash`, seconds outside the window). Fix it and write the file again. |
| A YouTube link fails to download | Update the downloader: `uv sync --extra asr-local --extra chat --upgrade-package yt-dlp`. Installing Node.js helps with some YouTube pages. Private or members-only videos need cookies (see the yt-dlp docs). |
| Transcription takes forever | You are on the local CPU path. Add a `GROQ_API_KEY` to `.env`, or test with a shorter video. |
| `no clip passed QA` | Open `work/<video>/package/report.md`: each failed check is listed with the reason. Common causes: loudness slightly out of range, or too short (a montage with too few moments). |
| Montage says `short:` | Fewer good moments than needed for 60 s. Use more footage, lower `gameplay.montage_min`, or lower `gameplay.min_score`. |
| Render is very slow | Run `uv run clipforge hardware` to see whether a GPU encoder works here. Otherwise use `CLIPFORGE_RENDER__PRESET=veryfast`, close other programs, or lower `render.workers` if memory is tight. |
| A GPU is listed but "fails a test encode" | Its driver or device is not usable. Clip Forge uses the CPU instead. Update the GPU driver, or install the VAAPI / NVENC runtime for your card. |
| Disk fills up | Delete old folders in `work/` (downloads are in `work/_downloads`). Finished videos in `output/` are separate and safe. |
| I changed a setting and nothing changed | The step is cached. Force it: `uv run clipforge run <video> --force render` (re-runs that step and everything after). |
| Start a video over completely | Delete its folder in `work/` (`clipforge status <video>` shows the folder name). |

Every video keeps a log at `work/<video>/job.log` (what each step did and any error).

---

## Limits, in honesty

- **Quality depends on the assistant that judges moments.** A stronger model picks better moments and hooks.
- **Speech over another speaker (crosstalk) is often missing** from the transcript, so it is missing from subtitles.
- **English only** for subtitles and captions today.
- A fixed 9:16 crop cannot follow a subject that moves more than a crop-width in a second or two.
- **Gameplay:** the HUD is cropped away; kill-feed text is not read yet, so mining is based on sound and motion plus
  what the assistant sees. Montage renders are slow on a CPU.
- **Not tested** on native Windows or on macOS by the author.
- It does **not post for you**. `captions/*.txt` and `schedule.csv` are formatted for the Clip Poster Android
  app and are easy to adapt to other schedulers.
- **You are responsible for the rights to the videos you clip.** For third-party videos the pipeline writes a
  credit line in the caption.

---

## Project map and development

```text
src/clipforge/
  asr/        transcription backends, chunking, glossary, optional alignment and speaker labels
  llm/        the assistant hand-off (task / result files) and optional API clients
  mining/     moment signals, window scanning, scoring; mining/gameplay.py for game footage
  reframe/    camera-cut tracking and the 9:16 layout engine
  render/     subtitles, FFmpeg graph, facecam upscaling, montage look matching
  hardware.py CPU / GPU detection and fallback
  vision/     face (YuNet) and person (YOLOX) detection
  stages/     the resumable pipeline steps (one file each)
  merge.py    joins several clips into one master for montages
adapters/     the /clip command for Claude Code, Codex, Antigravity, Gemini CLI
assets/       models and subtitle font (shipped in the repo)
profiles/     ready-made briefs
tests/        pytest suite
docs/TESTING.md   step-by-step test walkthrough
```

Run the tests: `uv run pytest -q`. Contributions are welcome, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

More reading: [`PLAN.md`](PLAN.md) (architecture), [`RULES_PLAYBOOK.md`](RULES_PLAYBOOK.md) (the clip-quality rules),
[`OUTPUT_SPEC.md`](OUTPUT_SPEC.md) (exact output), [`CLIP_FACTORY.md`](CLIP_FACTORY.md) (how an assistant runs the loop),
[`DECISIONS.md`](DECISIONS.md), [`TASKS.md`](TASKS.md), [`PROGRESS.md`](PROGRESS.md), [`ROADMAP.md`](ROADMAP.md),
[`CHANGELOG.md`](CHANGELOG.md), [`SECURITY.md`](SECURITY.md).

---

## License

Clip Forge is free software under the [MIT License](LICENSE), © 2026 Muhammad Maheem. In plain words:

- **You may** use it, copy it, change it, share it and sell work made with it, privately or commercially, for free.
- **You must** keep the copyright and license text when you pass on the code or a large part of it.
- **There is no warranty:** it comes as it is.

The [LICENSE](LICENSE) file is the text that counts. The bundled models and font keep their own open licenses, see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The license covers this software, not the videos you put into it:
you still need the rights to those.
