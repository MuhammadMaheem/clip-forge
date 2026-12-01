# PLAN — Architecture & Strategy

## 1. Goal

One command (or one drop into an inbox folder) turns N long videos into the maximum number of
**strong, self-contained, hook-first** vertical clips, packaged for posting. The human only reviews
and posts.

**Honest framing:** no pipeline can guarantee 1M organic views. What it *can* do is make every clip
score high on the things platforms reward — 3-second hold, average watch %, rewatches, shares —
and make captions searchable. That is what this plan optimizes.

## 2. Pipeline overview

```
 ┌─────────┐  ┌────────────┐  ┌───────────────┐  ┌──────────────┐  ┌────────────┐
 │ 1 INGEST│→ │2 TRANSCRIBE│→ │3 MOMENT MINING│→ │4 CONTEXT GATE│→ │5 HOOK ENG. │
 └─────────┘  └────────────┘  └───────────────┘  └──────────────┘  └────────────┘
                                                                         │
 ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  ┌──────────┐   ▼
 │11 PACKAGE│← │10 QA GATE│← │9 CAPTIONS│← │8 COVERS   │← │7 RENDER  │← │6 REFRAME 9:16│
 └──────────┘  └──────────┘  └──────────┘  └───────────┘  └──────────┘   (+ subtitles)
```

Every stage writes its output to `work/<job_id>/<stage>/` and is **idempotent + resumable**.
A 6-hour stream that crashes at stage 7 restarts at stage 7, not at download.

### Stage 1 — Ingest
- Accept local paths, URLs (YouTube, Twitch VOD, Kick, etc.), or files dropped in `inbox/`.
- `yt-dlp` download (best ≤1080p video + best audio). Also grab **live-chat replay** when it exists
  (YouTube `live_chat` subtitle track; Twitch via `chat-downloader`). Chat is a free virality signal.
- `ffprobe` metadata; extract mono 16 kHz WAV for ASR; derive a clean `stream_name` for the output folder.

### Stage 2 — Transcribe, align, diarize
- ASR with **word-level timestamps**. Options (see DECISIONS D-02):
  - Local CPU: `faster-whisper` (large-v3-turbo / distil-large-v3, int8) + **WhisperX** forced alignment.
  - Cloud (fast for 6 h files): Groq Whisper, Deepgram Nova-3 or AssemblyAI (all give word timings + diarization).
- Speaker diarization: `pyannote` (local) or provider diarization.
- Glossary pass: user-supplied names/terms (streamer name, game names, slang) corrected in the transcript
  **without changing timings**.
- Output: `transcript.json` (words, speakers, sentences), `transcript.srt`.

### Stage 3 — Moment mining (multi-signal)
Score the whole timeline using several cheap signals, then let the LLM judge only the hot zones.

| Signal | Tool | Why |
|---|---|---|
| Transcript semantics | LLM over 8–10 min windows, 1 min overlap | Stories, hot takes, punchlines, reveals, arguments |
| Audio energy / loudness spikes | `librosa` / ffmpeg `ebur128` | Shouting, hype, reactions |
| Laughter / applause / scream detection | PANNs / YAMNet audio tagger (CPU OK) | Emotion peaks |
| Chat velocity & emote spam | chat replay (msgs/sec, `LUL`, `KEKW`, `W`, `???`, `💀`) | The live audience already voted |
| Speech rate / overlap | transcript timings | Heated moments, banter |
| Shot changes | PySceneDetect | Natural cut points |

LLM returns candidate moments as structured JSON (pydantic): `start, end, title, hook_line,
payoff, category, standalone_score, emotion_score, reasons`. Candidates are de-duplicated
(overlap > 40 % → keep higher score) and ranked by the **Virality Score** (RULES_PLAYBOOK §3).

### Stage 4 — Context gate
For each candidate the LLM answers: *"Would a stranger understand this with zero prior context?"*
- Fail → extend start backwards to the setup sentence (bounded), or add a ≤8-word context
  overlay ("He bet his whole channel on this"), or reject.
- Boundaries snapped to sentence ends + silence gaps (never cut mid-word or mid-laugh).

### Stage 5 — Hook engineering (most important stage)
Builds the first 10 s per the hook rules (RULES_PLAYBOOK §2):
- Pick the strongest 1–3 s line/moment inside the clip → **cold open** (flash-forward) when the
  natural start is weak, then cut back to the setup.
- Trim preamble ("so, uh, anyway…"); first spoken word ≤ 0.5 s.
- Generate on-screen **hook text** (≤ 7 words) for frame 1.
- Remove dead air > 0.35 s inside the clip (jump cuts), keep comedic pauses the LLM flags.
- Produce 2–3 hook variants per clip; the LLM ranks them; best one is rendered (variants kept in manifest).

### Stage 6 — Reframe to 9:16 (no blur, no half-people)
Per shot (from scene detection), a **layout engine** picks one layout:

| Layout | When | How |
|---|---|---|
| `single_track` | One main person / subject | Person+face tracking crop 1080×1920, smoothed camera path |
| `active_speaker` | 2+ people, wide shot, conversation | Crop follows whoever is speaking (diarization + mouth movement), min hold 1.5 s |
| `split_stack` | 2 people both important (podcast reactions) | Two full-bleed 1080×960 panels stacked |
| `gameplay_facecam` | Stream with facecam overlay | Gameplay panel (top ~60 %) + facecam panel (bottom ~40 %), both cropped full-bleed |
| `screen_focus` | Slides / screen content | Crop to region of interest; fall back to `split_stack` with speaker |

Detection on CPU: MediaPipe face detection/face-mesh + YOLO (n-size) person detection + ByteTrack.
Only candidate segments are analysed (not the whole 6 h) — this keeps CPU cost low.
**Hard rule:** a person's bounding box is either fully inside the crop or fully outside. If a subject
cannot fit, switch layout. Verified again in the QA gate.

### Stage 7 — Subtitles + render + audio master
- Subtitle mode `auto | on | off` (default `auto`, see RULES_PLAYBOOK §6).
- Word-by-word karaoke captions written as **ASS** and burned with FFmpeg/libass (fast on CPU).
  Optional v2: Remotion animated captions (reuse OpenMontage `remotion-composer`).
- Subtle punch-in zooms on emphasis words (1.00 → 1.06), keyed from transcript.
- Audio: loudness normalize to −14 LUFS, true-peak −1 dBTP, light compressor; optional ducked music.
- Encode: H.264 High, 1080×1920, source fps (30/60), CRF ~18, AAC 192 kbps 48 kHz, `+faststart`.

### Stage 8 — Covers
- Candidate frames from the clip → score by face size, eyes open, expression intensity, sharpness
  (Laplacian variance) → best frame.
- Overlay 3–5 word title in the safe zone (Pillow; v2 Satori/HTML templates). Output 1080×1920 JPG.

### Stage 9 — Captions / SEO pack
Per clip, LLM writes (rules in RULES_PLAYBOOK §7): TikTok caption, YouTube Shorts title + description,
hashtags, keyword list, pinned-comment idea. Keywords are kept consistent across spoken words,
hook text and caption (TikTok/YouTube search reads all three).

### Stage 10 — QA gate (automatic)
Reject or re-render a clip if any check fails: resolution/fps/codec, duration bounds, no black/frozen
frames, loudness in range, subtitles in sync (spot-check word timings), **no cut-off person**
(re-run person detector on sampled output frames, flag bboxes touching crop edges), hook starts
≤ 0.5 s, captions within safe zones.

### Stage 11 — Package
Write into `_processing - <name>/`, then atomically rename to `Completed - <name>/` only when every
clip passed. See OUTPUT_SPEC.md.

## 3. Agent design

- **Deterministic core, agentic judgment.** Download, transcription, tracking, rendering are plain
  Python stages. The LLM is used only where judgment is needed: moment mining, context gate,
  hook writing/ranking, captions, cover title.
- The LLM always receives `RULES_PLAYBOOK.md` (cached system prompt) + the task + transcript excerpt,
  and must reply in a pydantic schema. Invalid output → retry with the validation error.
- Front doors: CLI (`clipforge run …`), `inbox/` folder watcher, and a Claude Code skill (`/clip <url>`)
  that runs the CLI and summarizes `report.md`.
- Models: Claude Sonnet 5.5 for bulk transcript scanning; Claude Opus 5.5 for final ranking, hooks,
  captions. A 6 h transcript is ~75k tokens, so cost per stream is small.

## 4. Tech stack

| Concern | Choice | Alternatives |
|---|---|---|
| Language / env | Python 3.12 + `uv` | — |
| Download | `yt-dlp`, `chat-downloader` | — |
| Media ops | FFmpeg / ffprobe (already installed) | PyAV for frame access |
| ASR | faster-whisper + WhisperX alignment | Groq / Deepgram / AssemblyAI API |
| Diarization | pyannote 3.x | provider diarization |
| Audio events | PANNs or YAMNet | — |
| Scene detection | PySceneDetect | TransNetV2 |
| Face / person | MediaPipe, Ultralytics YOLO (n), ByteTrack | — |
| Camera smoothing | One-Euro filter / Kalman + velocity clamp | — |
| Subtitles | ASS + libass (FFmpeg) | Remotion (OpenMontage) |
| Covers | Pillow + OpenCV | Satori |
| LLM | Anthropic SDK, structured output | — |
| Config | `config.yaml` + pydantic-settings | — |
| Storage (optional cloud) | Cloudflare R2 for finished packages | — |
| Packaging | Docker image for repeatable runs | Railway worker later |

Prior art worth studying (not copying): ClipsAI (open-source clip finding + resize), auto-editor
(silence cutting), Google AutoFlip (saliency reframing), OpusClip / Vizard (commercial UX reference).

## 5. Hardware strategy (reference machine: 8 cores, 31 GB RAM, CPU-only, no usable CUDA/ROCm GPU)

- Never run vision models over the full stream. Only candidate windows (+ a few seconds padding).
- ASR is the only full-length heavy job → benchmark local vs. API in Phase 0 (DECISIONS D-02).
- Render clips in parallel (2–3 FFmpeg processes), `-preset medium`.
- Cache everything per stage; re-runs are cheap.

## 6. Campaign mode & posting hand-off

- `--campaign path/to/RULES.md` loads a campaign overlay (required tags like `@callofduty` + `#Ad` line,
  tag caps, banned elements such as AI voiceover, min duration). It is merged on top of RULES_PLAYBOOK,
  and the captions stage and QA gate both enforce it.
- The `Completed -` folder should load straight into the **Clip Poster** Android app, an optional export (DECISIONS D-18).

## 7. Future (post-v1)

- Auto-posting through a social-publishing MCP/API of your choice.
- Analytics feedback loop: pull views/retention per clip → tune Virality Score weights.
- A/B hooks: post variant hooks on different accounts/times.
- Multi-language subtitles.
