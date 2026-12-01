"""pyannote loading across versions (2026-11-28: 3.x rejects `token=`, it wants `use_auth_token=`)."""
from clipforge.asr import diarize


def test_load_pipeline_with_pyannote_3_argument():
    class V3:
        @staticmethod
        def from_pretrained(name, use_auth_token=None):
            return (name, use_auth_token)

    assert diarize.load_pipeline(V3, "hf_x") == ("pyannote/speaker-diarization-3.1", "hf_x")


def test_load_pipeline_with_pyannote_4_argument():
    class V4:
        @staticmethod
        def from_pretrained(name, token=None):
            return (name, token)

    assert diarize.load_pipeline(V4, "hf_x") == ("pyannote/speaker-diarization-3.1", "hf_x")
