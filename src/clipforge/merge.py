"""Merge several gameplay clips into one master video (montage mode).

A montage built from many files (separate clips, different players, different resolutions and frame
rates) needs one timeline for the rest of the pipeline. The master puts every input on the same canvas
(one resolution, one frame rate, one audio format, black bars only for the rare non-16:9 input), so the
moments mined from it share one look from the start. Masters are cached by their inputs.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from clipforge import download, media
from clipforge.job import clean_stream_name, is_url


class MergeError(RuntimeError):
    pass


def resolve_inputs(sources: list[str], downloads: Path, max_height: int) -> list[Path]:
    out: list[Path] = []
    for s in sources:
        if is_url(s):
            out.append(download.fetch(s, downloads, max_height=max_height).media_path.resolve())
        else:
            p = Path(s).expanduser()
            if not p.is_file():
                raise MergeError(f"input not found: {s}")
            out.append(p.resolve())
    return out


def master_dims(heights: list[int], cap: int) -> tuple[int, int]:
    h = max(2, min(max(heights), cap) // 2 * 2)
    return round(h * 16 / 9) // 2 * 2, h


def build_cmd(inputs: list[Path], has_audio: list[bool], durations: list[float], w: int, h: int, fps: int,
              out: Path) -> list[str]:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for p, a, d in zip(inputs, has_audio, durations):
        cmd += ["-i", str(p)]
        if not a:  # silent clip: pad the timeline with silence of the same length
            cmd += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    fc, labels, idx = [], [], 0
    for i, a in enumerate(has_audio):
        v_in, a_in = idx, (idx if a else idx + 1)
        fc.append(f"[{v_in}:v]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
                  f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{i}]")
        fc.append(f"[{a_in}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}]")
        labels.append(f"[v{i}][a{i}]")
        idx += 1 if a else 2
    fc.append(f"{''.join(labels)}concat=n={len(inputs)}:v=1:a=1[v][a]")
    return cmd + ["-filter_complex", ";".join(fc), "-map", "[v]", "-map", "[a]",
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p",
                  "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", str(out)]


def build_master(sources: list[str], cfg, name: str) -> Path:
    """The merged master (cached). Returns its path; `<master>.map.json` lists each input's time span."""
    g = cfg.gameplay
    inputs = resolve_inputs(sources, cfg.paths.downloads, cfg.ingest.max_height)
    probes = [media.probe(p) for p in inputs]
    vstreams = [media.video_stream(i) for i in probes]
    if any(v is None for v in vstreams):
        bad = [p.name for p, v in zip(inputs, vstreams) if v is None]
        raise MergeError(f"no video stream in: {', '.join(bad)}")
    w, h = master_dims([int(v["height"]) for v in vstreams], g.merge_height)
    key = hashlib.sha1(json.dumps([[str(p), p.stat().st_size, int(p.stat().st_mtime)] for p in inputs]
                                  + [w, h, g.merge_fps], sort_keys=True).encode()).hexdigest()[:10]
    folder = cfg.paths.work_root / "_merged" / key
    master = folder / f"{clean_stream_name(name)}.mp4"
    if (folder / "_complete").exists() and master.exists():
        return master
    folder.mkdir(parents=True, exist_ok=True)
    durs = [media.duration_seconds(i) for i in probes]
    tmp = master.with_suffix(".part.mp4")
    res = subprocess.run(build_cmd(inputs, [media.has_audio(i) for i in probes], durs, w, h, g.merge_fps, tmp),
                         capture_output=True, text=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise MergeError(f"merge failed: {res.stderr[-800:]}")
    tmp.replace(master)
    spans, t = [], 0.0
    for p, d in zip(inputs, durs):
        spans.append({"file": p.name, "start": round(t, 3), "end": round(t + d, 3)})
        t += d
    (folder / "master.map.json").write_text(json.dumps({"width": w, "height": h, "fps": g.merge_fps, "inputs": spans},
                                                     indent=1))
    (folder / "_complete").write_text("ok")
    return master
