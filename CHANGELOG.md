# Changelog

## 0.1.0 (unreleased)

First public version.

- Podcasts, streams, IRL and gameplay to 1080x1920 clips with hooks, word-by-word subtitles, covers and captions
- Gameplay montage mode
- `/clip` command for Claude Code, Codex, Antigravity and Gemini CLI
- GPU first, CPU otherwise: a GPU encoder has to produce the right picture in a real test before it is used, and a
  failed or broken GPU render is done again on the CPU and reported (tested on Intel graphics with VAAPI)
- Audio is cut to the length of the video, and clips with no sound at all render too
- The Docker image builds again, and CI builds it on every change
- Posting times use your computer's local time, or `poster.timezone`
