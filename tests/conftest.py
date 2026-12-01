import subprocess
from pathlib import Path

import pytest

from clipforge.config import load_config


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no ./config.yaml -> pure defaults
    return load_config(None, paths={"work_root": tmp_path / "work", "output_root": tmp_path / "out",
                                    "inbox": tmp_path / "inbox"})


@pytest.fixture(scope="session")
def tiny_video(tmp_path_factory) -> Path:
    """3 s 320x180 test pattern with a sine tone."""
    path = tmp_path_factory.mktemp("media") / "Tiny Test Clip [abcdefghijk].mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ], check=True)
    return path
