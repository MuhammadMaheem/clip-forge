# TASKS — phased build plan

Each phase ends with a demo-able result. Tick boxes as you go and mirror status in PROGRESS.md.
Test media: keep 3 fixtures in `fixtures/` — a 2-person podcast (~20 min), a gaming stream with
facecam (~30 min), and one real long file (2 h+) for end-to-end runs.

---

## Phase 0 — Foundations & benchmarks
- [x] Resolve OPEN items in DECISIONS.md (D-02, D-03, D-08, D-13 decided; D-14, D-18 non-blocking)
- [x] `uv init`, project layout (`src/clipforge/stages/*`, `config.yaml`; `llm/` added in Phase 3)
- [x] Stage runner: per-stage dirs, idempotent skip-if-done, resume, structured logs
- [x] Config system (pydantic-settings) incl. subtitle mode, thresholds, output root
- [x] Benchmark ASR on a 20-min fixture: faster-whisper turbo (CPU int8) vs. one API → pick default
  - [x] Local run recorded (RTF 0.89)
  - [x] Groq run: 20 min in 5 s (RTF 0.004), 95 % word agreement with local → Groq default when keyed
- **Done when:** `clipforge run fixture.mp4 --until ingest` works and benchmark numbers are recorded in PROGRESS.md.

## Phase 1 — Ingest
- [x] Local path + URL input (yt-dlp, cached in `work/_downloads`), multiple inputs + `.txt` link lists, `clipforge watch` inbox watcher with ledger
- [x] Chat replay (YouTube via yt-dlp `live_chat`, local `.live_chat.json` sidecars, Twitch via `chat` extra) → normalized `chat.jsonl`; best effort
  - [x] Verify YouTube chat fetch on a real VOD that has chat replay (2026-11-28: StreamerX x CreatorZ VOD, 36,589 messages, chat peaks reach the mining prompts)
  - [ ] Verify Twitch chat on a real Twitch VOD
- [x] ffprobe metadata, 16 kHz mono WAV, clean `stream_name` (done early in Phase 0, local files)
- **Done when:** a YouTube URL and a local file both produce `work/<job>/ingest/` with media + metadata (+ chat if any).

## Phase 2 — Transcribe, align, diarize
- [x] ASR with word timestamps (local faster-whisper / Groq / Deepgram per D-02), chunked in silences, per-chunk resume cache
- [x] Forced alignment (WhisperX) for local backend — optional `align` extra; falls back to native word timings (recorded in `transcript.json`)
  - [x] Install `--extra align` and verify WhisperX alignment on a fixture (2026-11-27: CPU torch 2.8, `alignment: whisperx`, 442 words with scores; local backend only — Groq timings are already aligned)
- [x] Diarization (pyannote via optional `diarize` extra + HF_TOKEN, or Deepgram built-in); skipped gracefully with the reason recorded
  - [x] Verify pyannote end to end once HF_TOKEN is set (2026-11-28: 3 of 3 speakers on a 3 min slice; ~3x clip length on CPU)
- [x] Glossary correction pass (timings preserved; split/joined names merged)
- **Done when:** `transcript.json` has words + speakers; spot-check 20 random words, timing error < 100 ms.
  - Words + sentences + SRT verified on a 90 s podcast cut (20/20 sampled words land on speech). Speakers pending HF_TOKEN; < 100 ms check needs WhisperX or a hand-labelled sample.

## Phase 3 — Moment mining
- [x] Audio signals: loudness curve; laughter is a transcript-token **proxy** (audio tagger YAMNet/PANNs not added)
- [x] Chat velocity + emote-spam curve
- [x] Scene detection (coarse keyframe pass, 5 min of 1080p60 in ~2 s)
- [x] LLM window scanner (9 min windows, 60 s overlap) → candidate JSON (pydantic, retry on invalid, per-window cache)
- [x] Merge signals → Virality Score; dedupe overlaps; threshold + `max_clips`
- [x] Run on the podcast fixture (2026-11-23, agent provider: 6 candidates, 2 pass R3.1 at 75 and 71)
- **Done when:** on the podcast fixture, top-10 candidates are judged "postable" by you for ≥ 7/10.
  - LLM now runs without an API key via `claude` or `codex` CLI (D-20). Live-verified through Codex on a 90 s sample (0 candidates, plausible); the real podcast run is still to do.

## Phase 3.5 — Agent handoff (D-21)
Plan: `docs/superpowers/plans/2026-11-21-agent-clipping-factory.md`.
- [x] Groq-first transcription (cloud key if set, else local)
- [x] Brief (mode campaign|personal, platforms tiktok|reels|shorts) + saved profiles
- [x] `AgentClient`: bundled task files, validated result files, stale/invalid answers rejected
- [x] Runner "waiting" state, `work/_queue.json`, CLI folder input, exit code 3, `clipforge queue`
- [x] Campaign stage (rules doc → `CampaignRules`, bounds moment selection)
- [x] Moment mining through the handoff
- [x] `CLIP_FACTORY.md` playbook + Claude Code `/clip` skill + install script
- [x] Run the agent loop on the 20 min podcast slice with no API key (done 2026-11-23 as the agent in-session; `/clip` skill install still optional)
- **Done when:** `/clip` reaches `candidates.json` without an API key and you judge the top 10 (this is also the Phase 3 gate).
- Later, with their consumers: `research` task + personal tag rule (3–4 tags, entity first, then creator) + Reels caption rules in Phase 9; campaign QA checks in Phase 10.

## Phase 4 — Context gate & boundaries
- [x] Sentence/silence boundary snapping (R4.2)
- [x] Standalone check + start extension / context overlay / reject (R4.1)
- [x] Payoff-ending check (R4.3)
- **Done when:** no candidate starts/ends mid-word; reviewer understands 10/10 clips without context.

## Phase 5 — Hook engineering
- [x] Preamble trimming, first word ≤ 0.5 s (R2.2)
- [x] Dead-air removal with comedic-pause exceptions (R4.5)
- [x] Cold-open builder (R2.5)
- [x] Hook text generator + 3 variants + ranking (R2.6, R2.7)
- **Done when:** edit decision list (EDL JSON) per clip exists; blind test — you prefer pipeline hook over raw start in ≥ 8/10.

## Phase 6 — Reframe 9:16
- [x] Per-shot face detection (YuNet) + tracking on candidate windows only; camera-cut detection; track re-joining
- [x] Layout engine: `single_track`, `split_stack`, `active_speaker`, `gameplay_facecam`, `screen_focus`
- [x] Camera stability: static crops with dead-zone re-centring + hard cuts (no pans), punch-ins at jump cuts
- [x] Active-speaker mapping (mouth-motion energy per 1 s of speech, 1.5 s hold; no diarization needed)
- [x] "No half-person" rule enforced in layout choice (R5.2) and re-checked in QA
- [x] IRL crowds: follow the streamer by person detection + clothing colour (D-26), verified on the StreamerX retail store VOD
- [x] Streamer keyed over full-screen gameplay: game on top + streamer below (D-28), FC 26 VOD
- **Done when:** fixture clips render full-bleed 1080×1920, zero cut-off people in a 50-frame sample per clip, no visible jitter.

## Phase 7 — Subtitles, render, audio
- [x] `auto|on|off` decision logic (R6.2) — burned-in-caption OCR check not built
- [x] ASS karaoke generator (Montserrat ExtraBold 92 px, active word yellow, seam placement in split/facecam)
- [x] Punch-in at jump cuts (alternating 0.9 crop); emphasis-word zooms not built
- [x] FFmpeg render graph from EDL + crops + ASS; input seeking; parallel renders
- [x] Loudness normalize −14 LUFS / −1 dBTP (two-pass, measured −14.0)
- **Done when:** clips play correctly on a phone (TikTok + YouTube draft upload), subtitles in sync.

## Phase 8 — Covers
- [x] Frame scoring (face size × confidence × sharpness), clean frame cut from source
- [x] Title overlay template in safe zone
- **Done when:** every clip has a cover you'd actually use for ≥ 8/10.

## Phase 9 — Captions / SEO
- [x] Agent caption pack per RULES_PLAYBOOK §7 → `caption_NN.md`
- [x] Keyword consistency check (spoken ↔ hook text ↔ caption): hook ↔ caption enforced (R7), unspoken keyword logged
- [x] Credit line for third-party sources
- **Done when:** caption files match OUTPUT_SPEC template exactly.

## Phase 10 — QA gate & packaging
- [x] Automated checks (spec, duration, black/frozen frames, loudness, cut-person, first word)
- [x] Auto re-render (widened panels) on cut-person failure
- [x] `_processing -` → `Completed -` atomic rename; `manifest.json`, `report.md`
- [x] Campaign overlay (`--campaign RULES.md`) enforced in captions + QA (D-17)
- [x] Clip Poster-compatible schedule/CSV export (D-18): captions/*.txt + schedule.csv
- **Done when:** end-to-end run on the 2 h+ file finishes unattended and produces a valid Completed folder.

## Phase 11 — Agent front doors
- [x] Claude Code skill `/clip <folder>` (done in Phase 3.5)
- [x] `clipforge review <folder>` local HTML preview (approve / reject / swap hook variant)
- [x] Dockerfile (built and run 2026-11-27: ingest → Groq transcribe → mine handoff)
- **Done when:** you paste a link into Claude Code and get a Completed folder with no other input.

## Phase 12 — Later
- [ ] Auto-post via Social Publisher MCP
- [ ] Analytics feedback → retune score weights
- [ ] A/B hook testing
- [ ] Remotion animated caption styles (OpenMontage)
- [ ] Multi-language subtitles

## Phase 13 — Gameplay montage (`--montage`)
- [x] Config `gameplay:` section + brief `montage`; hashed into stages only while enabled (D-33)
- [x] No ASR on game audio (empty transcript; `gameplay.commentary` turns ASR on)
- [x] Signals: audio impact bursts, motion with hard cuts masked out, HUD pop, hard-cut list; hotspots with a minimum gap
- [x] Contact sheets per hotspot; agent judges from images; edges snap to frame-exact cuts
- [x] Compile: best moments into montages (build-up order, cold open), short pools flagged (D-32)
- [x] Crosshair crop framing (D-30), look matching (brightness / saturation / loudness) and a peak limiter
- [x] Multi-input merge into one master (D-31)
- [x] Run on a real 4 min shooter "top plays" stringout: 78 s montage, 1080x1920, 12 moments
  - [x] QA green on that render (7/7; loudness -14.9 LUFS, true peak -0.5 dBTP with the limiter)
  - [x] Raw (uncut) 4K60 campaign file: 3 min, 4 melee moments, 40 s montage at 1080x1920 (flagged short, as designed)
  - [x] Merge of six separate 720p clips: moments from three files in one 23 s montage (flagged short)
  - [x] Whole-video scan switched to keyframes (6x faster on 1080p, ~13x real time on 4K); 12 of 15 hotspots match the dense scan within 3 s
- [ ] Faster render of montages (13 inputs: ~11 min per 78 s at preset slow)
- [ ] Kill-feed / medal OCR signal; action-following crop; music bed; direct multi-source render (ROADMAP)
- [x] CPU / GPU auto-selection (D-34): encoder + CUDA Whisper with tested fallback, `clipforge hardware`, `--device`
  - [x] A real GPU run: VAAPI on Intel UHD 620 (2026-12-22)
  - [ ] NVENC / QSV / VideoToolbox / AMF / CUDA: not run yet (QSV does not start on the dev laptop, no other GPUs here), needs testers
