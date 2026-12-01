# OUTPUT SPEC — folders, naming, formats

## Folder layout (per source video)

```
<output_root>/
  _processing - <Stream Name>/        ← while running (never looks "done" if it crashes)
  Completed - <Stream Name>/          ← renamed atomically when every clip passes QA
    clips/
      clip_01.mp4
      clip_02.mp4
    captions/
      caption_01.md
      caption_01.txt                  ← what gets posted (Clip Poster-compatible, D-18)
      caption_02.md
      caption_02.txt
    covers/
      cover_01.jpg
      cover_02.jpg
    manifest.json                     ← machine-readable (proposed addition, see D-07)
    report.md                         ← human summary: scores, source timestamps, why chosen
    schedule.csv                      ← posting times for schedulers (optional Clip Poster format, D-18)
    review.json, _rejected/           ← only after `clipforge review` (maintainer decisions; rejected clips moved here)
```

- `<Stream Name>`: source title, cleaned for the filesystem (strip `/\:*?"<>|`, collapse spaces, max 80 chars).
  Collision → append ` (2)`.
- Numbering: two digits, **ordered by Virality Score** (clip_01 = strongest). Clip N, caption N and cover N always match.
- Working files live in `work/<job_id>/` and are deleted after packaging unless `--keep-work`.

## clips/clip_NN.mp4
1080×1920, H.264 High, source fps, CRF ~18, AAC 192 kbps 48 kHz, −14 LUFS, `+faststart`.

## captions/caption_NN.md

```markdown
# Clip 01 — <working title>
Score: 86/100 · Length: 0:41 · Source: 01:23:45 – 01:24:30 · Layout: split_stack · Subtitles: on

## Hook
- On-screen text: "He didn't know the mic was on"
- Opening line: "..."

## TikTok
<caption line 1 with keyword>
<context line>
#broad #niche1 #niche2 #entity

## YouTube Shorts
Title: <≤60 chars>
Description: <1–2 sentences> #tag1 #tag2 #tag3
Credit: Original stream by <creator> — <url>

## Keywords
kw1, kw2, ...

## Pinned comment
<reply-bait question>

## Cover title
<3–5 words>
```

## captions/caption_NN.txt (D-18)
One block, no blank line (Clip Poster reads blank-line paragraphs with the same hashtags as alternatives):

```
<TikTok line 1>
<TikTok line 2>
#tag1 #tag2 #tag3
```

## schedule.csv (D-18)
Clip Poster's ScheduleReader format, Pakistan time (Asia/Karachi; currently hard-coded in `stages/package.py`). Clips fill the daily slots in order (default one a day
at 19:00 from tomorrow; `poster.times`, `poster.start_in_days`, or `schedule_times` in a profile):

```
clip,date,time
1,2026-11-28,19:00:00
2,2026-11-29,19:00:00
```

## covers/cover_NN.jpg
1080×1920 JPG, quality 92, title inside safe zone.

## manifest.json (sketch)

```json
{
  "source": {"title": "", "url": "", "path": "", "creator": "", "duration_s": 0},
  "run": {"job_id": "", "date": "", "config_hash": "", "models": {}},
  "clips": [{
    "n": 1, "file": "clips/clip_01.mp4",
    "source_start": 5025.3, "source_end": 5070.1, "duration_s": 41.2,
    "score": 86, "score_breakdown": {}, "category": "funny",
    "layout": ["split_stack"], "subtitles": "on",
    "hook": {"type": "cold_open", "text": "", "variants": []},
    "qa": {"passed": true, "checks": {}},
    "flags": ["possible_copyright_music"],
    "post_at": "2026-11-28T19:00:00+05:00"
  }],
  "rejected": [{"source_start": 0, "source_end": 0, "reason": "R4.1"}]
}
```
