from pathlib import Path

import pytest

from clipforge.vision.faces import FaceDetector
from clipforge.vision.proxy import frames, make_proxy

PODCAST = Path(__file__).resolve().parents[1] / "work" / "_slices" / "Podcast Slice 20min.mp4"


@pytest.mark.skipif(not PODCAST.exists(), reason="podcast fixture not on this machine")
def test_yunet_finds_both_podcast_faces(tmp_path):
    proxy = make_proxy(PODCAST, 800.0, 801.0, tmp_path / "p.mp4", width=640, fps=4)
    got = list(frames(proxy))
    assert 3 <= len(got) <= 5 and got[0][0] == 0.0
    faces = FaceDetector(0.6).detect(got[0][1])
    assert len(faces) == 2  # both hosts on the couch (Haar used to miss them)


def test_proxy_timestamps_and_size(tiny_video, tmp_path):
    proxy = make_proxy(tiny_video, 1.0, 2.5, tmp_path / "p.mp4", width=160, fps=8)
    got = list(frames(proxy))
    assert abs(len(got) - 12) <= 1
    assert got[1][0] == pytest.approx(0.125)
    assert got[0][1].shape[1] == 160


def test_person_detector_runs_on_an_empty_frame():
    # no real-person fixture is shipped (privacy): a blank frame must simply yield no people
    import numpy as np
    from clipforge.vision.persons import PersonDetector
    assert PersonDetector().detect(np.zeros((360, 640, 3), np.uint8)) == []
