"""CPU / GPU selection: a GPU is used only when it passes a real test, and any GPU failure falls back to the CPU."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from clipforge import hardware as hw
from clipforge.clip import ClipFraming, ClipPlan, Panel, Segment, Shot
from clipforge.config import Config, Hardware
from clipforge.render import graph
from clipforge.stages.render import probe, render_clip

NV = hw.Encoder("h264_nvenc", "nvenc")
VA = hw.Encoder("h264_vaapi", "vaapi", "/dev/dri/renderD128")


def _plan():
    clip = ClipPlan(n=1, title="t", score=70, category="x", start=0, end=2, segments=[Segment(s=0, e=2)])
    fr = ClipFraming(n=1, src_w=640, src_h=360,
                     shots=[Shot(t0=0, t1=2, layout="screen_focus", panels=[Panel(x=216, y=0, w=202, h=360)])])
    return clip, fr


def test_cpu_choice_never_looks_for_a_gpu(monkeypatch):
    monkeypatch.setattr(hw, "gpu_encoders", lambda: (_ for _ in ()).throw(AssertionError("probed a GPU")))
    assert hw.choose_encoder("cpu") == hw.CPU


def test_auto_takes_the_best_working_gpu_else_cpu(monkeypatch):
    monkeypatch.setattr(hw, "gpu_encoders", lambda: (NV, VA))
    assert hw.choose_encoder("auto") == NV and hw.choose_encoder("gpu") == NV
    monkeypatch.setattr(hw, "gpu_encoders", lambda: ())
    assert hw.choose_encoder("auto") == hw.CPU and hw.choose_encoder("gpu") == hw.CPU


def test_an_encoder_that_fails_its_test_is_not_offered(monkeypatch):
    hw.gpu_encoders.cache_clear()
    monkeypatch.setattr(hw, "_ffmpeg_encoders", lambda: " V....D h264_nvenc  NVIDIA\n V....D h264_vaapi  VAAPI\n")
    monkeypatch.setattr(hw, "_render_nodes", lambda: ["/dev/dri/renderD128"])
    monkeypatch.setattr(hw, "works", lambda enc: enc.kind == "vaapi")
    try:
        assert [e.kind for e in hw.gpu_encoders()] == ["vaapi"]
    finally:
        hw.gpu_encoders.cache_clear()


def test_whisper_uses_cuda_only_when_present_and_allowed(monkeypatch):
    monkeypatch.setattr(hw, "cuda_devices", lambda: 1)
    assert hw.whisper_setup("auto", "int8") == ("cuda", "float16")
    assert hw.whisper_setup("cpu", "int8") == ("cpu", "int8")
    monkeypatch.setattr(hw, "cuda_devices", lambda: 0)
    assert hw.whisper_setup("auto", "int8") == ("cpu", "int8")


def test_cpu_encoder_arguments_are_the_original_ones():
    r = Config().render
    assert hw.CPU.codec_args(r.crf, r.maxrate, r.bufsize, r.preset) == [
        "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-crf", "17", "-maxrate", "12M", "-bufsize", "24M",
        "-pix_fmt", "yuv420p"]


def test_gpu_encoders_build_valid_commands():
    clip, fr = _plan()
    args = (Path("/x/a.mp4"), clip, fr, None, "30/1", Path("/x/o.mp4"), Config().render, None)
    nv = graph.build_cmd(*args, encoder=NV)
    assert "h264_nvenc" in nv and "libx264" not in nv and "-vaapi_device" not in nv
    va = graph.build_cmd(*args, encoder=VA)
    assert va[va.index("-vaapi_device") + 1] == "/dev/dri/renderD128"
    fc = va[va.index("-filter_complex") + 1]
    assert "[vout]format=nv12,hwupload[vhw]" in fc and va[va.index("-map") + 1] == "[vhw]"
    assert "h264_vaapi" in va and "libx264" not in va
    cpu = graph.build_cmd(*args)
    assert "libx264" in cpu and "hwupload" not in " ".join(cpu)


def test_hardware_setting_is_hashed_only_when_not_auto():
    from clipforge import stages  # noqa: F401
    from clipforge.runner import REGISTRY
    sections = REGISTRY.stages["render"].config_sections
    base = Config().section_hash(*sections)
    assert Config(hardware=Hardware(device="auto")).section_hash(*sections) == base
    assert Config(hardware=Hardware(device="cpu")).section_hash(*sections) != base


def test_a_failing_gpu_encoder_falls_back_to_the_cpu(tmp_path):
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "3", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(src)], check=True)
    clip, fr = _plan()
    cfg = Config().render.model_copy(update={"preset": "ultrafast", "facecam_ai": False})
    bogus = hw.Encoder("h264_nvenc", "nvenc")  # fails on a machine without NVIDIA; works if there is one
    out = tmp_path / "o.mp4"
    info = render_clip(src, clip, fr, None, "30/1", out, cfg, tmp_path, encoder=bogus)
    assert info["encoder"] in ("libx264", "h264_nvenc")
    v = next(s for s in probe(out)["streams"] if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1080, 1920) and v["codec_name"] == "h264"


def test_whisper_falls_back_to_cpu_when_cuda_breaks(monkeypatch):
    from clipforge.asr import backends
    be = backends.LocalBackend("tiny", "float16", device="cuda")
    calls = []

    class FakeWM:
        def __init__(self, device):
            self.device = device

        def transcribe(self, *a, **k):
            calls.append(self.device)
            if self.device == "cuda":
                raise RuntimeError("Library libcublas.so.12 is not found")

            class W:  # one word
                word, start, end, probability = " hi", 0.0, 0.5, 0.9

            class Seg:
                words = [W()]

            class Info:
                language = "en"
            return [Seg()], Info()

    monkeypatch.setattr(be, "_load", lambda: FakeWM(be._device))
    res = be.transcribe(Path("x.wav"), None)
    assert calls == ["cuda", "cpu"] and [w.w for w in res.words] == ["hi"]


class _BrokenGpu(hw.Encoder):
    """Looks like a GPU encoder that exits 0 but writes a truncated file (seen on old GPUs)."""

    def codec_args(self, crf, maxrate, bufsize, preset):
        return ["-t", "0.5", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]


@pytest.fixture(scope="module")
def small_src(tmp_path_factory):
    src = tmp_path_factory.mktemp("hw") / "s.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "3", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    return src


@pytest.mark.parametrize("enc, why", [(_BrokenGpu("h264_broken", "nvenc"), "expected 1080x1920"),
                                      (hw.Encoder("h264_nope", "nvenc"), "h264_nope")])
def test_gpu_failures_are_redone_on_the_cpu_and_say_why(tmp_path, small_src, enc, why):
    clip, fr = _plan()
    cfg = Config().render.model_copy(update={"preset": "ultrafast", "facecam_ai": False})
    info = render_clip(small_src, clip, fr, None, "30/1", tmp_path / "o.mp4", cfg, tmp_path, encoder=enc)
    assert info["encoder"] == "libx264" and why in info["encoder_fallback"]
    assert abs(info["duration_s"] - 2.0) <= 0.1


def test_cpu_renders_report_no_fallback(tmp_path, small_src):
    clip, fr = _plan()
    cfg = Config().render.model_copy(update={"preset": "ultrafast", "facecam_ai": False})
    info = render_clip(small_src, clip, fr, None, "30/1", tmp_path / "o.mp4", cfg, tmp_path, encoder=hw.CPU)
    assert info["encoder"] == "libx264" and info["encoder_fallback"] == ""


def test_an_encoder_that_returns_garbage_fails_its_test(tmp_path):
    good, black = tmp_path / "good.mkv", tmp_path / "black.mkv"
    for path, vf in ((good, "null"), (black, "drawbox=c=black:t=fill")):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", hw.TEST_SOURCE, "-vf", vf,
                        "-frames:v", "10", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                        str(path)], check=True)
    assert hw.same_picture(good) and not hw.same_picture(black)
    assert not hw.same_picture(tmp_path / "missing.mkv")


def test_the_cpu_encoder_passes_the_real_encoder_test():
    assert hw.works(hw.CPU)
