"""Stage 10a — QA gate (PLAN §2 stage 10, RULES_PLAYBOOK §1, §2, §4, §5).

Automatic checks per rendered clip: output spec, duration bounds (R4.6), black frames, long
freezes, loudness (-14 LUFS, true peak), no face cut by a panel edge (R5.2, re-detected on the
output) and first word <= 0.5 s (R2.2). A clip failing only the cut-face check is re-rendered once
with every panel widened 15 % (more margin) into qa/clip_NN.mp4 and checked again; anything still
failing is dropped by packaging with its reasons.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2

from clipforge.asr.types import Transcript, Word
from clipforge.campaign import apply_to_clips, load_campaign
from clipforge.clip import ClipFraming, ClipPlan, Panel, load_clips, load_framings
from clipforge.job import Job
from clipforge.log import get_logger
from clipforge.render import ass
from clipforge.render.ass import place_words
from clipforge.runner import REGISTRY
from clipforge.stages.render import probe, render_clip, source_matrix
from clipforge.vision.faces import FaceDetector

FACE_LAYOUTS = {"single_track", "active_speaker", "split_stack"}


def _ok(ok: bool, detail: str = "") -> dict:
    return {"ok": bool(ok), "detail": detail}


def check_spec(path: Path, fps: str) -> dict:
    p = probe(path)
    v = next((s for s in p["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in p["streams"] if s["codec_type"] == "audio"), None)
    if v is None or a is None:
        return _ok(False, "missing video or audio stream")
    problems = []
    if (v["width"], v["height"]) != (1080, 1920):
        problems.append(f"{v['width']}x{v['height']} (want 1080x1920)")
    if v["codec_name"] != "h264" or v.get("profile") != "High" or v.get("pix_fmt") != "yuv420p":
        problems.append(f"{v['codec_name']}/{v.get('profile')}/{v.get('pix_fmt')} (want h264/High/yuv420p)")
    if v.get("r_frame_rate") != fps:
        problems.append(f"fps {v.get('r_frame_rate')} (want source {fps})")
    if a["codec_name"] != "aac" or a.get("sample_rate") != "48000":
        problems.append(f"audio {a['codec_name']} {a.get('sample_rate')} Hz (want aac 48000)")
    return _ok(not problems, "; ".join(problems) or "1080x1920 h264 High yuv420p, aac 48 kHz")


def _ffmpeg_log(path: Path, vf: str | None = None, af: str | None = None) -> str:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path)]
    cmd += ["-vf", vf] if vf else ["-vn"]
    cmd += ["-af", af] if af else ["-an"]
    return subprocess.run(cmd + ["-f", "null", "-"], capture_output=True, text=True).stderr


def check_black(path: Path) -> dict:
    hits = re.findall(r"black_start:([\d.]+)", _ffmpeg_log(path, vf="blackdetect=d=0.3:pix_th=0.10"))
    return _ok(not hits, f"black at {', '.join(hits)} s" if hits else "no black frames")


def check_frozen(path: Path, max_s: float = 3.0) -> dict:
    log = _ffmpeg_log(path, vf="freezedetect=n=0.003:d=1.5")
    long = [d for d in re.findall(r"freeze_duration: ([\d.]+)", log) if float(d) > max_s]
    return _ok(not long, f"frozen {', '.join(long)} s" if long else "no long freezes")


def check_loudness(path: Path, cfg) -> dict:
    log = _ffmpeg_log(path, af="ebur128=peak=true")
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
    tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", log)
    if not i:
        return _ok(False, "could not measure loudness")
    li, peak = float(i[-1]), float(tp[-1]) if tp else 0.0
    ok = abs(li - cfg.lufs_target) <= cfg.lufs_tolerance and peak <= cfg.max_true_peak
    return _ok(ok, f"{li:.1f} LUFS, true peak {peak:.1f} dBTP")


def check_duration(dur: float, clips_cfg) -> dict:
    ok = clips_cfg.min_seconds - 1.0 <= dur <= clips_cfg.hard_max_seconds
    return _ok(ok, f"{dur:.1f} s (R4.6 {clips_cfg.min_seconds:.0f}-{clips_cfg.hard_max_seconds:.0f} s)")


def check_first_word(clip: ClipPlan, words: list[Word]) -> dict:
    if clip.hook_type == "cold_open":
        return _ok(True, "cold open")
    if not words:
        return _ok(True, "no speech in this video (gameplay montage)")
    placed = place_words(clip, words)
    first = placed[0][0] if placed else None
    return _ok(first is not None and first <= 0.5, f"first word at {first if first is None else round(first, 2)} s")


def source_edges(p: Panel, src_w: int, src_h: int, tol: int = 2) -> set[str]:
    """Panel edges that are also the source frame's edges: a face cut there was cut by the camera, not the crop."""
    out = set()
    if p.x <= tol: out.add("left")
    if p.x + p.w >= src_w - tol: out.add("right")
    if p.y <= tol: out.add("top")
    if p.y + p.h >= src_h - tol: out.add("bottom")
    return out


def cut_faces(faces, panel_h: int, edge: int = 3, min_conf: float = 0.8, rel_size: float = 0.6,
              ignore: set[str] = frozenset()) -> list:
    """R5.2: real-person faces touching a panel edge our crop made. Faces much smaller than the largest one in
    the panel are decor (posters, paintings, background screens) and are ignored, and so are edges in
    `ignore` (the source frame's own edges: the camera cut that face, 2026-11-28)."""
    big = max((f.w for f in faces), default=0.0)
    def cut(f) -> bool:
        return ((f.x <= edge and "left" not in ignore) or (f.x + f.w >= 1080 - edge and "right" not in ignore)
                or (f.y <= edge and "top" not in ignore) or (f.y + f.h >= panel_h - edge and "bottom" not in ignore))
    return [f for f in faces if f.conf >= min_conf and f.w >= rel_size * big and cut(f)]


def subject_cuts(cut: list, panel: Panel, subject: list[list[float]] | None, t: float,
                 tol: float = 0.5, head: float = 0.6) -> list:
    """R5.2 scoped to the followed streamer (D-26): in a crowd only his face must not be cut. A cut face
    counts when its centre, mapped back to source px, lies in the top `head` of his body box at the
    nearest sample within `tol` s; with him off screen nothing counts. No subject = every cut face counts."""
    if subject is None:
        return cut
    near = min(subject, key=lambda b: abs(b[0] - t), default=None)
    if near is None or abs(near[0] - t) > tol:
        return []
    _, bx, by, bw, bh = near
    k = panel.w / 1080
    out = []
    for f in cut:
        sx, sy = panel.x + (f.x + f.w / 2) * k, panel.y + (f.y + f.h / 2) * k
        if bx <= sx <= bx + bw and by <= sy <= by + head * bh:
            out.append(f)
    return out


def check_faces(path: Path, framing: ClipFraming, detector, edge: int = 3) -> dict:
    """R5.2 on the output: a face box touching a face-driven panel's edge means a cut person (only the
    followed streamer's face in main-subject clips, see subject_cuts)."""
    cap = cv2.VideoCapture(str(path))
    bad: list[float] = []
    try:
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        t = 0.5
        while t < dur:
            shot = next((s for s in framing.shots if s.t0 <= t < s.t1), None)
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if ok and shot is not None:
                panels = (shot.panels if shot.layout in FACE_LAYOUTS
                          else shot.panels[1:] if shot.layout == "gameplay_facecam" else [])
                for p in panels:
                    band = frame[p.out_y:p.out_y + p.out_h]
                    ign = source_edges(p, framing.src_w, framing.src_h)
                    if subject_cuts(cut_faces(detector.detect(band), p.out_h, edge, ignore=ign), p, framing.subject, t):
                        bad.append(round(t, 1))
            t += 1.0
    finally:
        cap.release()
    return _ok(len(bad) < 2, f"face cut by a panel edge at {bad} s" if bad else "no cut faces")


def widen(framing: ClipFraming, k: float = 1.15) -> ClipFraming:
    def grow(p: Panel) -> Panel:
        w = min(int(p.w * k) // 2 * 2, framing.src_w)
        h = min(int(p.h * k) // 2 * 2, framing.src_h)
        if w / h > p.w / p.h:  # keep the aspect ratio when one side hits the frame
            w = int(h * p.w / p.h) // 2 * 2
        else:
            h = int(w * p.h / p.w) // 2 * 2
        x = min(max((p.x + p.w // 2 - w // 2) // 2 * 2, 0), framing.src_w - w)
        y = min(max((p.y + p.h // 2 - h // 2) // 2 * 2, 0), framing.src_h - h)
        return Panel(x=x, y=y, w=w, h=h, out_y=p.out_y, out_h=p.out_h)
    return framing.model_copy(update={"shots": [s.model_copy(update={"panels": [grow(p) for p in s.panels]})
                                                for s in framing.shots]})


def check_campaign(answer: dict, rules) -> dict:
    """D-17: campaign rules win over the playbook. Checked on the TikTok text, which is what Clip Poster
    posts (D-18): required lines/mentions present, hashtag cap, no banned word."""
    text = " ".join([answer.get("tiktok_line1", ""), answer.get("tiktok_line2", ""), *answer.get("hashtags", [])])
    problems = [f"missing '{need}'" for need in [*rules.required_lines, *rules.required_mentions] if need not in text]
    tags = len(answer.get("hashtags", []))
    if rules.max_tags is not None and tags > rules.max_tags:
        problems.append(f"{tags} hashtags, max {rules.max_tags}")
    low = text.lower()
    problems += [f"banned '{b}' in caption" for b in rules.banned if b.strip() and b.lower() in low]
    return {"ok": not problems, "detail": "; ".join(problems) or "campaign rules met"}


def check_clip(path: Path, clip: ClipPlan, framing: ClipFraming, words: list[Word], fps: str, clips_cfg, qa_cfg,
               detector) -> dict[str, dict]:
    dur = float(probe(path)["format"]["duration"])
    return {"spec": check_spec(path, fps), "duration": check_duration(dur, clips_cfg), "black": check_black(path),
            "frozen": check_frozen(path), "loudness": check_loudness(path, qa_cfg),
            "faces_in_frame": check_faces(path, framing, detector), "first_word": check_first_word(clip, words)}


@REGISTRY.register("qa", config_sections=("qa", "clips"))
def run(job: Job, out: Path, *, detector=None) -> dict:
    cfg, log = job.config, get_logger(job)
    source = json.loads((job.stage_dir("ingest") / "source.json").read_text())
    fps = source.get("fps") or "30/1"
    tr = Transcript.model_validate_json((job.stage_dir("transcribe") / "transcript.json").read_text())
    clips = load_clips(job.stage_dir("hook") / "clips.json")
    framings = {f.n: f for f in load_framings(job.stage_dir("reframe") / "framing.json")}
    render = {r["n"]: r for r in json.loads((job.stage_dir("render") / "render.json").read_text())}
    rules = load_campaign(job)
    clips_cfg = apply_to_clips(cfg.clips, rules)
    ans_path = job.stage_dir("captions") / "answers.json"
    answers = json.loads(ans_path.read_text()) if rules is not None and ans_path.exists() else {}
    detector = detector or FaceDetector(0.6)
    report: dict[str, dict] = {}
    for clip in clips:
        path = job.stage_dir("render") / f"clip_{clip.n:02d}.mp4"
        framing = framings[clip.n]
        checks = check_clip(path, clip, framing, tr.words, fps, clips_cfg, cfg.qa, detector)
        retried = 0
        while (not checks["faces_in_frame"]["ok"] and retried < cfg.qa.max_retries
               and all(v["ok"] for k, v in checks.items() if k != "faces_in_frame")):
            retried += 1
            framing = widen(framing)
            path = out / f"clip_{clip.n:02d}.mp4"
            subs = render[clip.n].get("subtitles", "on") == "on"
            render_clip(Path(source["path"]), clip, framing,
                        ass.build(clip, tr.words, framing, cfg.subtitles, cfg.hook.hook_text_seconds, subtitles=subs),
                        fps, path, cfg.render, out, in_matrix=source_matrix(source))
            checks = check_clip(path, clip, framing, tr.words, fps, clips_cfg, cfg.qa, detector)
        if rules is not None:  # D-17
            checks["campaign"] = check_campaign(answers.get(f"clip_{clip.n:02d}", {}), rules)
        passed = all(v["ok"] for v in checks.values())
        report[str(clip.n)] = {"passed": passed, "checks": checks, "retried": retried,
                               "file": str(path.relative_to(job.work_dir))}
        log.info("qa.clip", clip=clip.n, passed=passed, failed=[k for k, v in checks.items() if not v["ok"]])
    (out / "qa.json").write_text(json.dumps(report, indent=1))
    return {"qa": "qa.json", "passed": sum(r["passed"] for r in report.values()), "clips": len(report)}
