import pytest

from clipforge.job import Job, clean_stream_name, job_id_for


@pytest.mark.parametrize("raw,expected", [
    ("Sunday Stream ⭐️ + Streamer Vs. Rivalson [MBod0tK46Js]", "Sunday Stream ⭐️ + Streamer Vs. Rivalson"),
    ('a/b\\c:d*e?f"g<h>i|j', "a b c d e f g h i j"),
    ("  lots    of   space  ", "lots of space"),
    ("...", "untitled"),
])
def test_clean_stream_name(raw, expected):
    assert clean_stream_name(raw) == expected


def test_clean_stream_name_caps_length_on_word_boundary():
    name = clean_stream_name("word " * 40)
    assert len(name) <= 80
    assert not name.endswith(" ")


def test_job_id_is_stable_and_resumable(tiny_video, cfg):
    a = Job.from_source(str(tiny_video), cfg)
    b = Job.from_source(str(tiny_video), cfg)
    assert a.id == b.id
    assert a.id.startswith("tiny-test-clip-")


def test_url_job_id():
    assert job_id_for("https://youtube.com/watch?v=abc") == job_id_for("https://youtube.com/watch?v=abc")


def test_missing_source(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        Job.from_source(str(tmp_path / "missing.mp4"), cfg)
