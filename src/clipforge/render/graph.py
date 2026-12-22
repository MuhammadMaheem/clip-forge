"""FFmpeg command for one clip: EDL segments x reframe shots -> 1080x1920 H.264 + normalised AAC.

- One input per EDL segment with `-ss`/`-t` BEFORE `-i` (input seek): a moment 10 h into an AV1
  stream decodes only its own few seconds. Transcoding input seek is frame-accurate.
- Each (segment x shot) piece: trim -> crop -> lanczos scale -> CAS sharpen; multi-panel layouts vstack.
- Audio: per-segment 15 ms fades (no clicks at jump cuts), concat, two-pass loudnorm to -14 LUFS / -1 dBTP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from clipforge.clip import ClipFraming, ClipPlan, Panel, snap_to_frames
from clipforge.hardware import CPU

FADE = 0.015
OUT_W, OUT_H = 1080, 1920


@dataclass(frozen=True)
class Piece:
    seg: int  # input index
    start: float  # seconds inside the segment
    end: float
    panels: tuple[Panel, ...]


def pieces(clip: ClipPlan, framing: ClipFraming, min_len: float = 0.02) -> list[Piece]:
    out: list[Piece] = []
    pos = 0.0
    shots = list(framing.shots)
    if shots:  # shots tile the clip; let the first/last reach the edges after frame snapping
        shots[0] = shots[0].model_copy(update={"t0": 0.0})
        shots[-1] = shots[-1].model_copy(update={"t1": max(shots[-1].t1, clip.duration + 1.0)})
    for i, g in enumerate(clip.segments):
        length = g.e - g.s
        for s in shots:
            a, b = max(s.t0, pos), min(s.t1, pos + length)
            if b - a >= min_len:
                out.append(Piece(i, round(a - pos, 6), round(b - pos, 6), tuple(s.panels)))
        if not any(max(s.t0, pos) < min(s.t1, pos + length) for s in shots):  # no framing: centre crop
            w = int(framing.src_h * OUT_W / OUT_H) // 2 * 2
            out.append(Piece(i, 0.0, round(length, 4),
                             (Panel(x=(framing.src_w - w) // 2 // 2 * 2, y=0, w=w, h=framing.src_h),)))
        pos += length
    return out


def _panel_chain(label_in: str, p: Panel, sharpen: float, label_out: str, in_matrix: str = "bt709",
                 grade: str = "") -> str:
    """crop -> (facecam: light denoise so compression blocks are not sharpened) -> lanczos -> CAS."""
    pre = "hqdn3d=1.5:1.5:4:4," if p.enhance else ""
    pre += f"{grade}," if grade else ""  # montage look matching (render/match.py)
    amount = max(sharpen, 0.6) if p.enhance else sharpen
    sh = f",cas={amount:g}" if amount > 0 else ""
    return (f"[{label_in}]crop={p.w}:{p.h}:{p.x}:{p.y},{pre}"
            f"scale={OUT_W}:{p.out_h}:flags=lanczos:in_color_matrix={in_matrix}:out_color_matrix=bt709,setsar=1{sh},"
            f"format=yuv420p[{label_out}]")


def audio_chain(clip: ClipPlan, gains: dict[int, float] | None = None) -> tuple[list[str], str]:
    parts, labels = [], []
    for i, g in enumerate(clip.segments):
        d = round(g.e - g.s, 6)
        vol = f"volume={gains[i]:g}dB," if gains and gains.get(i) else ""  # montage loudness matching
        parts.append(f"[{i}:a]atrim=0:{d:.6f},asetpts=PTS-STARTPTS,aresample=48000,{vol}"
                     f"afade=t=in:st=0:d={FADE},afade=t=out:st={max(0.0, d - FADE):.4f}:d={FADE}[a{i}]")
        labels.append(f"[a{i}]")
    parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1[acat]")
    return parts, "acat"


def loudnorm_filter(measured: dict | None, target_i: float = -14.0) -> str:
    base = f"loudnorm=I={target_i:g}:TP=-1:LRA=11"
    if not measured:
        return base + ":print_format=json"
    if not math.isfinite(float(measured["input_i"])):
        return "anull"  # silence measures -inf: nothing to level, and ffmpeg refuses the value
    return (f"{base}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}:linear=true")


def inputs(src: Path, clip: ClipPlan) -> list[str]:
    args: list[str] = []
    for g in clip.segments:
        args += ["-ss", f"{g.s:.6f}", "-t", f"{g.e - g.s + 0.25:.6f}", "-i", str(src)]
    return args


def build_cmd(src: Path, clip: ClipPlan, framing: ClipFraming, ass_name: str | None, fps: str, out: Path,
              cfg, loudnorm: dict | None, fonts_dir: str = "fonts",
              ai_inputs: dict[tuple[int, tuple[int, int, int, int]], Path] | None = None,
              in_matrix: str = "bt709", match: dict[int, dict] | None = None, limiter: bool = False,
              encoder=None) -> list[str]:
    """match: segment index -> {"grade": eq args, "gain_db": dB} (montage look matching).
    ai_inputs: (segment index, panel crop) -> AI-upscaled clip of that crop (facecam_ai.py); such
    panels are blended `facecam_ai_blend` AI with their lanczos version (natural skin, sharper edges)."""
    clip = snap_to_frames(clip, fps)
    ps = pieces(clip, framing)
    ai_inputs = ai_inputs or {}
    grade_of = (lambda seg: match.get(seg, {}).get("grade", "")) if match else (lambda seg: "")
    gains = {i: m.get("gain_db", 0.0) for i, m in match.items()} if match else None
    ai_index = {key: len(clip.segments) + i for i, key in enumerate(ai_inputs)}
    ai_uses: dict[tuple, int] = {}
    for p in ps:
        for panel in p.panels:
            key = (p.seg, (panel.x, panel.y, panel.w, panel.h))
            if panel.enhance and key in ai_index:
                ai_uses[key] = ai_uses.get(key, 0) + 1
    uses = {}
    for p in ps:
        uses[p.seg] = uses.get(p.seg, 0) + len(p.panels)
    fc: list[str] = []
    feeds: dict[int, list[str]] = {}
    for seg, n in uses.items():
        names = [f"s{seg}_{k}" for k in range(n)]
        fc.append(f"[{seg}:v]fps={fps},setpts=PTS-STARTPTS,split={n}{''.join(f'[{x}]' for x in names)}"
                  if n > 1 else f"[{seg}:v]fps={fps},setpts=PTS-STARTPTS[{names[0]}]")
        feeds[seg] = names
    ai_feeds: dict[tuple, list[str]] = {}
    for key, n in ai_uses.items():
        idx = ai_index[key]
        names = [f"ai{idx}_{k}" for k in range(n)]
        fc.append(f"[{idx}:v]fps={fps},setpts=PTS-STARTPTS" + (f",split={n}" if n > 1 else "")
                  + "".join(f"[{x}]" for x in names))
        ai_feeds[key] = names
    w = getattr(cfg, "facecam_ai_blend", 0.6)
    vlabels = []
    for j, p in enumerate(ps):
        outs = []
        for k, panel in enumerate(p.panels):
            src_label = feeds[p.seg].pop(0)
            fc.append(f"[{src_label}]trim=start={p.start:.6f}:end={p.end:.6f},setpts=PTS-STARTPTS[t{j}_{k}]")
            key = (p.seg, (panel.x, panel.y, panel.w, panel.h))
            if key in ai_feeds:
                fc.append(_panel_chain(f"t{j}_{k}", panel, cfg.sharpen, f"l{j}_{k}", in_matrix))
                fc.append(f"[{ai_feeds[key].pop(0)}]trim=start={p.start:.6f}:end={p.end:.6f},setpts=PTS-STARTPTS,"
                          f"scale={OUT_W}:{panel.out_h}:flags=lanczos,setsar=1,format=yuv420p[u{j}_{k}]")
                fc.append(f"[u{j}_{k}][l{j}_{k}]blend=all_expr={w:g}*A+{1 - w:g}*B[p{j}_{k}]")
            else:
                fc.append(_panel_chain(f"t{j}_{k}", panel, cfg.sharpen, f"p{j}_{k}", in_matrix, grade_of(p.seg)))
            outs.append(f"[p{j}_{k}]")
        if len(outs) > 1:
            fc.append(f"{''.join(outs)}vstack=inputs={len(outs)}[v{j}]")
        else:
            fc.append(f"{outs[0]}null[v{j}]")
        vlabels.append(f"[v{j}]")
    tail = f",ass={ass_name}:fontsdir={fonts_dir}" if ass_name else ""
    fc.append(f"{''.join(vlabels)}concat=n={len(vlabels)}:v=1:a=0,format=yuv420p{tail}[vout]")
    vmap = "[vout]"
    if encoder is not None and encoder.upload:  # GPU encoder that wants frames uploaded (VAAPI)
        fc.append(f"[vout]{encoder.upload}[vhw]")
        vmap = "[vhw]"
    aparts, alabel = audio_chain(clip, gains)
    fc += aparts
    # game audio is all transients: loudnorm falls back to dynamic mode and AAC adds inter-sample peaks, so
    # montages end in a limiter 3.4 dB under full scale: AAC re-encoding of this audio adds up to +3 dB of inter-sample peaks (measured), QA wants <= -0.5 dBTP
    cap = ",alimiter=limit=0.68:level=false" if limiter else ""
    # some ffmpeg versions (seen on 8.0) let loudnorm's output outlast the picture: cut it to the clip length
    fc.append(f"[{alabel}]{loudnorm_filter(loudnorm)}{cap},aresample=48000,atrim=end={clip.duration:.6f}[aout]")
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *(encoder.pre_input if encoder else []),
        *inputs(src, clip),
        *[a for path in ai_inputs.values() for a in ("-i", str(path))],
        "-filter_complex", ";".join(fc), "-map", vmap, "-map", "[aout]",
        *((encoder or CPU).codec_args(cfg.crf, cfg.maxrate, cfg.bufsize, cfg.preset)),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", f"{cfg.audio_kbps}k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", str(out)]


def measure_cmd(src: Path, clip: ClipPlan, fps: str | None = None, match: dict[int, dict] | None = None) -> list[str]:
    if fps:
        clip = snap_to_frames(clip, fps)
    aparts, alabel = audio_chain(clip, {i: m.get("gain_db", 0.0) for i, m in match.items()} if match else None)
    fc = ";".join(aparts + [f"[{alabel}]{loudnorm_filter(None)}[aout]"])
    return ["ffmpeg", "-nostdin", "-hide_banner", "-y", *[a for g in clip.segments for a in
            ("-ss", f"{g.s:.4f}", "-t", f"{g.e - g.s + 0.25:.4f}", "-vn", "-i", str(src))],
            "-filter_complex", fc, "-map", "[aout]", "-f", "null", "-"]
