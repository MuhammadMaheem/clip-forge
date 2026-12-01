import json

import pytest

from clipforge import stages  # noqa: F401
from clipforge.asr import backends, chunking, diarize, glossary, sentences
from clipforge.asr.types import Word
from clipforge.config import AsrBackend
from clipforge.job import Job
from clipforge.runner import run_job


def W(text, s, e, speaker=None):
    return Word(w=text, s=s, e=e, speaker=speaker)


# --- chunking -------------------------------------------------------------------------------

def test_short_audio_is_one_chunk():
    assert chunking.plan_chunks(500, [], target=600) == [(0.0, 500)]


def test_chunks_snap_to_silence_and_cover_everything():
    sil = [(595, 597), (1190, 1192), (1800, 1801)]
    spans = chunking.plan_chunks(2000, sil, target=600, slack=45)
    assert spans[0] == (0.0, 596.0) and spans[1][0] == 596.0
    assert spans[0][1] == 596.0
    assert spans[-1][1] == 2000
    assert all(a < b for a, b in spans)
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


def test_chunks_hard_cut_without_silence():
    spans = chunking.plan_chunks(2000, [], target=600)
    assert spans[0] == (0.0, 600.0) and spans[-1][1] == 2000


def test_detect_silences_on_tone_with_gap(tmp_path):
    import subprocess
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=1,apad=pad_dur=1,atrim=0:2",
                    "-ar", "16000", "-ac", "1", str(wav)], check=True)
    sil = chunking.detect_silences(wav, min_s=0.3)
    assert sil and 0.9 < sil[0][0] < 1.1


# --- glossary -------------------------------------------------------------------------------

def test_glossary_fixes_split_name_and_keeps_timing():
    words = [W("so", 0, .2), W("streamer", 0.2, .5), W("x,", .5, .9), W("played", 1, 1.2),
             W("coal", 1.2, 1.4), W("parker.", 1.4, 1.9)]
    out, n = glossary.apply_glossary(words, ["StreamerX", "Cole Parker"])
    assert [w.w for w in out] == ["so", "StreamerX,", "played", "Cole", "Parker."]
    assert (out[1].s, out[1].e) == (0.2, 0.9)  # merged word spans both originals
    assert [(w.s, w.e) for w in out[3:]] == [(1.2, 1.4), (1.4, 1.9)]
    assert n == 3


def test_glossary_leaves_unrelated_and_correct_words():
    words = [W("hello", 0, 1), W("Parker", 1, 2)]
    out, n = glossary.apply_glossary(words, ["Cole Parker", "Parker"])
    assert n == 0 and [w.w for w in out] == ["hello", "Parker"]


def test_glossary_term_file(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("# names\nRowan\n\nCole Parker\nrowan\n")
    assert glossary.load_terms(["Extra"], f) == ["Extra", "Rowan", "Cole Parker"]


# --- sentences / srt -------------------------------------------------------------------------

def test_sentences_split_on_punctuation_gap_and_speaker():
    words = [W("Hi", 0, .3), W("there.", .3, .7), W("How", .8, 1), W("are", 1, 1.2), W("you", 1.2, 1.4),
             W("fine", 3, 3.3, "B"), W("thanks", 3.3, 3.6, "A")]
    s = sentences.build_sentences(words)
    assert [x.text for x in s] == ["Hi there.", "How are you", "fine", "thanks"]
    assert s[1].first_word == 2 and s[1].last_word == 4


def test_srt_format():
    s = sentences.build_sentences([W("Hi.", 3661.5, 3662.25, "S0")])
    assert sentences.to_srt(s).startswith("1\n01:01:01,500 --> 01:01:02,250\n[S0] Hi.")


# --- diarization ---------------------------------------------------------------------------

def test_assign_speakers_by_overlap_and_gap():
    words = [W("a", 0.1, 0.4), W("b", 1.1, 1.4), W("c", 2.6, 2.8), W("d", 9, 9.2)]
    diarize.assign_speakers(words, [(0, 1.0, "A"), (1.0, 2.0, "B"), (2.0, 2.5, "A")])
    assert [w.speaker for w in words] == ["A", "B", "A", "A"]


def test_pyannote_missing_token_is_graceful():
    with pytest.raises(diarize.DiarizationUnavailable):
        diarize.run_pyannote(None, None)


# --- backend choice (D-02) --------------------------------------------------------------------

def test_auto_backend_prefers_cloud_key_at_any_length(cfg):
    from clipforge.config import Secrets
    none = Secrets(groq_api_key=None, deepgram_api_key=None)
    groq = Secrets(groq_api_key="x", deepgram_api_key=None)
    deepgram = Secrets(groq_api_key=None, deepgram_api_key="y")
    for seconds in (600, 3 * 3600):
        assert backends.resolve_backend(cfg, seconds, groq) == AsrBackend.GROQ
        assert backends.resolve_backend(cfg, seconds, deepgram) == AsrBackend.DEEPGRAM
        assert backends.resolve_backend(cfg, seconds, none) == AsrBackend.LOCAL


def test_explicit_local_backend_beats_a_cloud_key(cfg):
    from clipforge.config import Secrets
    local = cfg.model_copy(update={"asr": cfg.asr.model_copy(update={"backend": AsrBackend.LOCAL})})
    assert backends.resolve_backend(local, 600, Secrets(groq_api_key="x")) == AsrBackend.LOCAL


def test_cloud_backend_without_key_errors():
    from clipforge.config import Config, Secrets
    with pytest.raises(backends.AsrError, match="GROQ_API_KEY"):
        backends.make_backend(AsrBackend.GROQ, Config(), Secrets(groq_api_key=None))


# --- stage, end to end with a fake backend ----------------------------------------------------

class FakeBackend:
    name, model, chunked, diarizes = "fake", "fake-1", True, False

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, language):
        self.calls += 1
        return backends.ChunkResult([W("Hello", 0.5, 0.9), W("streamer", 1.0, 1.3), W("x.", 1.3, 1.8)], "en")


def test_transcribe_stage_offsets_chunks_caches_and_resumes(tiny_video, cfg, monkeypatch):
    fake = FakeBackend()
    monkeypatch.setattr(backends, "make_backend", lambda *a, **k: fake)
    cfg = cfg.model_copy(update={
        "asr": cfg.asr.model_copy(update={"chunk_minutes": 0.05}),  # 3 s chunks
        "glossary": cfg.glossary.model_copy(update={"terms": ["StreamerX"]}),
    })
    # 3 s clip is below 1.25x chunk target -> single chunk; build a longer one for chunking
    import subprocess
    long = tiny_video.parent / "Long Tone.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=10", "-c:a", "aac", str(long)], check=True)

    job = Job.from_source(str(long), cfg)
    run_job(job, until="transcribe")
    tr = json.loads((job.stage_dir("transcribe") / "transcript.json").read_text())
    assert tr["backend"] == "fake" and tr["language"] == "en"
    assert tr["diarization"].startswith("none")  # no HF token in tests
    starts = [w["s"] for w in tr["words"]]
    assert starts == sorted(starts) and starts[-1] > 6  # later chunks are offset
    assert len(tr["words"]) == 2 * fake.calls  # "streamer x." merged by the glossary
    assert "StreamerX." in [w["w"] for w in tr["words"]]
    assert (job.stage_dir("transcribe") / "transcript.srt").read_text().startswith("1\n")

    # Forced re-run reuses cached chunks: no new backend calls.
    calls = fake.calls
    run_job(job, until="transcribe", force=("transcribe",))
    assert fake.calls == calls


def test_unpunctuated_run_splits_at_biggest_pause():
    words = [W(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(40)]  # 20 s, gaps of 0.1 s
    words[19] = W("w19", 9.5, 9.6)  # opens a 0.4 s gap after word 19... biggest in the run
    s = sentences.build_sentences(words)
    assert len(s) >= 2 and all(x.e - x.s <= 12.0 for x in s)
    assert s[0].last_word + 1 == s[1].first_word
