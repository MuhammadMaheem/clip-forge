"""Stage 7 — Subtitles + render + audio master (PLAN §2 stage 7, RULES_PLAYBOOK §1, §6).

Per clip: ASS (karaoke subtitles if R6.2 says so, hook text, context overlay), loudness measure
pass, then one FFmpeg render. Clips render in parallel (`render.workers`). Every output is probed:
1080x1920 and duration within 0.1 s of the EDL, or the stage fails loudly.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clipforge.asr.types import Transcript
from clipforge.clip import ClipFraming, ClipPlan, load_clips, load_framings, snap_to_frames
from clipforge.job import Job
from clipforge.log import get_logger
from clipforge import hardware, media
from clipforge.render import ass, facecam_ai, graph
from clipforge.runner import REGISTRY

FONT = Path(__file__).resolve().parents[3] / "assets" / "Montserrat-ExtraBold.ttf"


def measure_loudness(src: Path, clip: ClipPlan, fps: str | None = None, match: dict | None = None) -> dict:
    res = subprocess.run(graph.measure_cmd(src, clip, fps, match), capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.S)
    if res.returncode != 0 or not m:
        raise RuntimeError(f"loudness measure failed: {res.stderr[-800:]}")
    return json.loads(m.group(0))


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,r_frame_rate,profile,pix_fmt,sample_rate,duration"
                          ":format=duration", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def render_clip(src: Path, clip: ClipPlan, framing: ClipFraming, ass_text: str | None, fps: str, out: Path,
                cfg, workdir: Path, cache: Path | None = None, in_matrix: str = "bt709",
                match: dict | None = None, limiter: bool = False, encoder=None) -> dict:
    """Render one clip into `out`; `workdir` holds the ASS file and a fonts/ dir (ffmpeg runs there).
    With `cache`, a finished render is kept under a key of everything that shapes it, so a crashed or
    re-run stage re-encodes only the clips that are not done yet (resumable per clip)."""
    src, out = Path(src).resolve(), Path(out).resolve()
    clip = snap_to_frames(clip, fps)
    workdir.mkdir(parents=True, exist_ok=True)
    fonts = workdir / "fonts"
    fonts.mkdir(exist_ok=True)
    if FONT.exists() and not (fonts / FONT.name).exists():
        shutil.copy(FONT, fonts / FONT.name)
    ass_name = None
    if ass_text:
        ass_name = f"clip_{clip.n:02d}.ass"
        (workdir / ass_name).write_text(ass_text)
    ai_inputs: dict = {}
    ai_errors: list[str] = []
    if getattr(cfg, "facecam_ai", False):  # D-25: AI-upscale low-res facecam panels (cached per segment+crop)
        ai_cache = (cache.parent if cache else workdir) / "facecam_ai"
        for pc in graph.pieces(clip, framing):
            for panel in pc.panels:
                key = (pc.seg, (panel.x, panel.y, panel.w, panel.h))
                if panel.enhance and key not in ai_inputs and facecam_ai.needs_ai(panel, cfg):
                    path = facecam_ai.ai_panel_video(src, clip.segments[pc.seg], panel, ai_cache, cfg, errors=ai_errors)
                    if path is not None:
                        ai_inputs[key] = path
    st = src.stat()
    key = hashlib.sha1(json.dumps([str(src), st.st_size, int(st.st_mtime), clip.model_dump(), framing.model_dump(),
                                   ass_text, fps, cfg.model_dump(), sorted(str(v) for v in ai_inputs.values()), in_matrix,
                                   *([match] if match else []), *(["limiter-0.68"] if limiter else []),
                                   *([encoder.name] if encoder is not None and encoder.is_gpu else [])],  # only montages: other clips keep their cache keys
                                  sort_keys=True, default=str).encode()).hexdigest()[:16]
    hit = cache / f"{key}.mp4" if cache else None
    meta = cache / f"{key}.json" if cache else None
    if hit is not None and hit.exists() and meta.exists():
        shutil.copy2(hit, out)
        return json.loads(meta.read_text()) | {"file": out.name, "cached": True}
    ln = measure_loudness(src, clip, fps, match)

    def attempt(enc) -> float:
        cmd = graph.build_cmd(src, clip, framing, ass_name, fps, out, cfg, ln, ai_inputs=ai_inputs,
                              in_matrix=in_matrix, match=match, limiter=limiter, encoder=enc)
        res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"render clip {clip.n} failed: {res.stderr[-1500:]}")
        p = probe(out)
        v = next(s for s in p["streams"] if s["codec_type"] == "video")
        dur = float(p["format"]["duration"])
        vdur = float(v.get("duration") or dur)
        if ((v["width"], v["height"]) != (1080, 1920) or abs(dur - clip.duration) > 0.15
                or abs(vdur - clip.duration) > 0.15):
            raise RuntimeError(f"clip {clip.n}: got {v['width']}x{v['height']} {dur:.2f}s (video {vdur:.2f}s), "
                               f"expected 1080x1920 {clip.duration:.2f}s")
        return dur

    used, fallback = encoder.name if encoder is not None else "libx264", ""
    try:
        dur = attempt(encoder)
    except (RuntimeError, subprocess.SubprocessError, StopIteration) as exc:
        if encoder is None or not encoder.is_gpu:
            raise
        # D-34: a GPU job that crashes or writes a broken file is rendered again on the CPU, and says so
        used, fallback = "libx264", f"{encoder.name}: {exc}"[-400:]
        dur = attempt(None)
    info = {"file": out.name, "duration_s": round(dur, 3), "loudnorm": ln, "facecam_ai": len(ai_inputs), "encoder": used,
            "encoder_fallback": fallback,
            "facecam_ai_errors": ai_errors[:5]}
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, hit)
        meta.write_text(json.dumps(info))
    return info


def source_matrix(source: dict) -> str:
    """Input YUV matrix recorded by ingest; older jobs: decided from the height (untagged HD = BT.709)."""
    return source.get("color_matrix") or media.color_matrix({"height": source.get("height")})


@REGISTRY.register("render", config_sections=("render", "subtitles", "hook", "brief", "gameplay", "hardware"))
def run(job: Job, out: Path) -> dict:
    cfg, log = job.config, get_logger(job)
    encoder = hardware.choose_encoder(cfg.hardware.device)
    log.info("render.encoder", encoder=encoder.name, device=cfg.hardware.device)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    src, fps = Path(source["path"]), source.get("fps") or "30/1"
    matrix = source_matrix(source)
    tr = Transcript.model_validate_json((job.stage_dir("transcribe") / "transcript.json").read_text())
    clips = load_clips(job.stage_dir("hook") / "clips.json")
    framings = {f.n: f for f in load_framings(job.stage_dir("reframe") / "framing.json")}
    mode = (cfg.brief.subtitles if cfg.brief and cfg.brief.subtitles else cfg.subtitles.mode)
    mode = getattr(mode, "value", mode)

    def one(clip: ClipPlan) -> dict:
        clip = snap_to_frames(clip, fps)  # subtitles on the same frame-exact timeline as the render
        framing = framings[clip.n]
        subs = ass.subtitle_decision(mode, tr.words, clip)
        text = ass.build(clip, tr.words, framing, cfg.subtitles, cfg.hook.hook_text_seconds, subtitles=subs == "on")
        match = None
        if cfg.gameplay.enabled and cfg.gameplay.match_look:  # montage: one look across moments
            from clipforge.render import match as looks
            match = looks.plan_for_clip(src, clip, job.work_dir / "_cache" / "match")
            log.info("render.match", clip=clip.n, plan={i: m for i, m in match.items() if m["grade"] or m["gain_db"]})
        info = render_clip(src, clip, framing, text, fps, out / f"clip_{clip.n:02d}.mp4", cfg.render, out,
                           cache=job.work_dir / "_cache" / "render", in_matrix=matrix, match=match,
                           limiter=cfg.gameplay.enabled, encoder=encoder)
        if info.get("encoder_fallback"):
            log.warning("render.gpu_fallback", clip=clip.n, reason=info["encoder_fallback"][-300:])
        info |= {"n": clip.n, "subtitles": subs, "layouts": sorted({s.layout for s in framing.shots})}
        log.info("render.clip", clip=clip.n, duration_s=info["duration_s"], subtitles=subs, layouts=info["layouts"])
        return info

    def safe(clip: ClipPlan) -> dict:
        try:
            return one(clip)
        except Exception as exc:  # finish (and cache) the other clips; fail the stage afterwards
            log.error("render.clip_failed", clip=clip.n, error=str(exc)[:500])
            return {"n": clip.n, "error": str(exc)[:500]}

    with ThreadPoolExecutor(max_workers=cfg.render.workers) as pool:
        results = list(pool.map(safe, clips))
    failed = [r for r in results if "error" in r]
    if failed:
        raise RuntimeError(f"{len(failed)} clip(s) failed to render: {failed}; finished clips are cached, re-run resumes")
    (out / "render.json").write_text(json.dumps(results, indent=1))
    return {"render": "render.json", "clips": len(results)}
