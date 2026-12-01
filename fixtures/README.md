# Fixtures

Local test media lives here. Everything except this file is git-ignored (video is large and not ours to redistribute).

Useful test inputs, which you provide yourself (symlink or copy):

| Name | What | Use |
|---|---|---|
| `podcast_2p.mp4` | A 2-person podcast, 20 min or longer | ASR benchmark (`bench/asr_bench.py`), `split_stack` / `single_track` layouts |
| `stream_long.mp4` | A long stream with a facecam overlay (1 h+) | `gameplay_facecam` layout, end-to-end runs |
| `gameplay.mp4` | Silent or music-only shooter gameplay (in development) | gameplay montage mining + compile |

```bash
ln -sf "/path/to/your/podcast.mp4" fixtures/podcast_2p.mp4
```
