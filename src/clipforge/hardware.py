"""CPU / GPU selection: use whatever is available, fall back to the CPU when it is not.

Two places can use a GPU: the H.264 encoder (NVIDIA NVENC, Intel QSV, VAAPI on Linux, Apple VideoToolbox,
AMD AMF) and local Whisper transcription (CUDA). A GPU is used only after a real test: an encoder that
ffmpeg lists but the machine cannot run (old drivers, no render node) is skipped, and a GPU job that fails
at run time is retried on the CPU, so a missing or broken GPU never fails a run.

`hardware.device`: `auto` (use a working GPU, else CPU), `cpu` (never use a GPU), `gpu` (same as auto, but
says so when none works). The facecam upscaler (Real-ESRGAN, Vulkan) has its own optional tool and CPU fallback.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Encoder:
    name: str  # ffmpeg encoder name
    kind: str  # cpu | nvenc | qsv | vaapi | videotoolbox | amf
    device: str = ""  # vaapi render node

    @property
    def is_gpu(self) -> bool:
        return self.kind != "cpu"

    @property
    def pre_input(self) -> list[str]:
        """ffmpeg options that must come before the inputs."""
        return ["-vaapi_device", self.device] if self.kind == "vaapi" else []

    @property
    def upload(self) -> str:
        """Filter appended to the video graph so frames reach the encoder (VAAPI needs a GPU upload)."""
        return "format=nv12,hwupload" if self.kind == "vaapi" else ""

    def codec_args(self, crf: int, maxrate: str, bufsize: str, preset: str) -> list[str]:
        """Encoder options. The CPU line is the pipeline's original, unchanged. GPU lines aim at the same
        look (constant quality near CRF 17-19) under the same bitrate ceiling."""
        q = str(crf + 2)
        if self.kind == "nvenc":
            return ["-c:v", self.name, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", q, "-b:v", "0",
                    "-profile:v", "high", "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "yuv420p"]
        if self.kind == "qsv":
            return ["-c:v", self.name, "-preset", "slow", "-global_quality", q, "-profile:v", "high",
                    "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "nv12"]
        if self.kind == "vaapi":
            return ["-c:v", self.name, "-qp", q, "-profile:v", "high", "-maxrate", maxrate, "-bufsize", bufsize]
        if self.kind == "videotoolbox":
            return ["-c:v", self.name, "-q:v", "65", "-profile:v", "high", "-maxrate", maxrate,
                    "-bufsize", bufsize, "-pix_fmt", "yuv420p"]
        if self.kind == "amf":
            return ["-c:v", self.name, "-quality", "quality", "-rc", "cqp", "-qp_i", q, "-qp_p", q,
                    "-profile:v", "high", "-pix_fmt", "yuv420p"]
        return ["-c:v", "libx264", "-profile:v", "high", "-preset", preset, "-crf", str(crf),
                "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "yuv420p"]


CPU = Encoder("libx264", "cpu")
GPU_ORDER = (("h264_nvenc", "nvenc"), ("h264_videotoolbox", "videotoolbox"), ("h264_qsv", "qsv"),
             ("h264_vaapi", "vaapi"), ("h264_amf", "amf"))


def _ffmpeg_encoders() -> str:
    try:
        return subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True,
                              timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _render_nodes() -> list[str]:
    d = Path("/dev/dri")
    return sorted(str(p) for p in d.glob("renderD*")) if d.is_dir() else []


TEST_SOURCE = "testsrc2=s=1280x720:r=30:d=0.5"
MIN_PSNR = 28.0  # dB against the source; working encoders measure > 40, garbled or black output < 15


def same_picture(path: Path) -> bool:
    """Does an encode of TEST_SOURCE still look like it? Old or broken GPUs can exit 0 and return black or
    garbled frames, so "it ran" is not proof that an encoder works."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-f", "lavfi", "-i", TEST_SOURCE, "-lavfi",
           "[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]psnr=shortest=1", "-f", "null", "-"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    m = re.search(r"average:(inf|[\d.]+)", res.stderr)
    return res.returncode == 0 and m is not None and float(m.group(1)) >= MIN_PSNR


def works(enc: Encoder) -> bool:
    """A real test encode through the exact path a render uses, checked against its source picture."""
    with tempfile.TemporaryDirectory(prefix="clipforge-hw-") as tmp:
        out = Path(tmp) / "test.mkv"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", *enc.pre_input, "-f", "lavfi", "-i", TEST_SOURCE]
        if enc.upload:
            cmd += ["-vf", enc.upload]
        cmd += [*enc.codec_args(17, "12M", "24M", "slow"), "-frames:v", "10", str(out)]
        try:
            ok = subprocess.run(cmd, capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
        return ok and same_picture(out)


@lru_cache(maxsize=1)
def gpu_encoders() -> tuple[Encoder, ...]:
    """Every GPU H.264 encoder that ffmpeg has AND that passes a test encode here (best first)."""
    listed = _ffmpeg_encoders()
    found: list[Encoder] = []
    for name, kind in GPU_ORDER:
        if name not in listed:
            continue
        for enc in ([Encoder(name, kind, n) for n in _render_nodes()] if kind == "vaapi" else [Encoder(name, kind)]):
            if works(enc):
                found.append(enc)
                break
    return tuple(found)


def choose_encoder(device: str = "auto") -> Encoder:
    """`cpu` -> libx264. `auto` / `gpu` -> the best working GPU encoder, else libx264."""
    if device == "cpu":
        return CPU
    found = gpu_encoders()
    return found[0] if found else CPU


@lru_cache(maxsize=1)
def cuda_devices() -> int:
    """NVIDIA GPUs usable by faster-whisper (CTranslate2); 0 when it is not installed or there is none."""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # not installed, or the CUDA libraries are missing
        return 0


def whisper_setup(device: str, cpu_compute_type: str) -> tuple[str, str]:
    """(device, compute_type) for faster-whisper: CUDA with float16 when a GPU is usable, else CPU."""
    if device != "cpu" and cuda_devices() > 0:
        return "cuda", "float16"
    return "cpu", cpu_compute_type


@dataclass
class Report:
    cpu_threads: int
    system: str
    encoders: list[tuple[str, bool]] = field(default_factory=list)  # (name, works)
    selected: Encoder = CPU
    whisper: tuple[str, str] = ("cpu", "int8")
    upscaler: bool = False


def report(device: str = "auto", cpu_compute_type: str = "int8", upscaler_tool: str = "") -> Report:
    listed = _ffmpeg_encoders()
    working = {e.name for e in gpu_encoders()}
    encs = [(n, n in working) for n, _ in GPU_ORDER if n in listed]
    tool = Path(upscaler_tool).expanduser() if upscaler_tool else None
    return Report(os.cpu_count() or 1, platform.system(), encs, choose_encoder(device),
                  whisper_setup(device, cpu_compute_type), bool(tool and tool.exists()))
