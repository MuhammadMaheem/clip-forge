"""Run configuration: config.yaml, overridden by CLIPFORGE_* env vars.

API keys live in a separate `Secrets` model read from .env, so they never end up
in config hashes, logs or manifests.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from clipforge.brief import Brief

DEFAULT_CONFIG_PATH = Path("config.yaml")


class AsrBackend(StrEnum):
    AUTO = "auto"
    LOCAL = "local"
    GROQ = "groq"
    DEEPGRAM = "deepgram"


class SubtitleMode(StrEnum):
    AUTO = "auto"
    ON = "on"
    OFF = "off"


class Paths(BaseModel):
    work_root: Path = Path("work")
    output_root: Path = Path("output")
    inbox: Path = Path("inbox")
    downloads: Path = Path("work/_downloads")  # URL download cache, survives ingest re-runs
    profiles: Path = Path("profiles")  # saved briefs (D-21)


class Ingest(BaseModel):
    max_height: int = 2160  # more source pixels = sharper 9:16 crops (R5.7)
    chat: bool = True  # fetch live-chat replay when the source has one (best effort)
    inbox_settle_seconds: int = 10  # a dropped file must be unchanged this long before pickup


class Asr(BaseModel):
    backend: AsrBackend = AsrBackend.AUTO
    local_model: str = "large-v3-turbo"
    local_compute_type: str = "int8"
    local_max_minutes: int = 30
    language: str | None = None  # None = auto-detect (R7.6: match the spoken language)
    chunk_minutes: float = 10  # work unit for checkpointing + cloud upload limits
    align: bool = True  # WhisperX forced alignment when installed (R6.3); else native word timings


class Diarize(BaseModel):
    # off by default (owner, 2026-11-28): ~3x the video length on this CPU; labels only reach the agent's text
    enabled: bool = False
    min_speakers: int | None = None
    max_speakers: int | None = None


class Glossary(BaseModel):
    # Names / terms (streamer, game, slang) fixed in the transcript; timings untouched.
    terms: list[str] = []
    file: Path | None = None  # one term per line
    cutoff: float = Field(0.84, ge=0.5, le=1.0)  # fuzzy match threshold


class Llm(BaseModel):
    scan_model: str = "claude-sonnet-5-5"  # bulk transcript scanning (D-11)
    rank_model: str = "claude-opus-5-5"  # ranking, hooks, captions
    # agent (default, D-21: the coding agent answers task files, no key) | auto | anthropic | claude | codex
    provider: str = "agent"
    agent_bundle: int = Field(4, ge=1)  # items per agent task file
    cli_model: str | None = None  # model alias passed to the claude/codex CLI; None = its default


class Mine(BaseModel):
    window_minutes: float = 9
    overlap_seconds: float = 60
    scenes: bool = True  # ffmpeg shot-change detection (decodes the whole video at low res)
    scene_threshold: float = 0.3
    # skip windows whose peak audience signal is low (saves agent turns); None = on when llm.provider is agent
    skip_cold_windows: bool | None = None
    cold_below: float = 0.5


class Clips(BaseModel):
    # R4.6 length bounds, R3.1 score threshold and cap.
    min_seconds: float = 20
    max_seconds: float = 60
    story_max_seconds: float = 90
    hard_max_seconds: float = 175
    min_score: int = Field(70, ge=0, le=100)
    max_clips: int = Field(30, ge=1)


class Subtitles(BaseModel):
    mode: SubtitleMode = SubtitleMode.AUTO  # R6.1
    font: str = "Montserrat ExtraBold"  # R6.4; assets/Montserrat-ExtraBold.ttf
    size: int = Field(92, ge=40, le=160)  # owner: "subtitle should be a bit big"
    words_per_line: int = Field(3, ge=1, le=4)  # R6.4: 2-4 words
    highlight: str = "#FFE600"  # current word colour (R6.4)
    uppercase: bool = True


class Reframe(BaseModel):
    analysis_fps: float = 8  # proxy frames per second for face analysis (candidate windows only)
    proxy_width: int = 640
    min_hold_s: float = Field(1.5, ge=0.5)  # R5.5
    split_min_s: float = 2.0  # both people must react this long before a split_stack
    face_conf: float = Field(0.6, ge=0.1, le=0.99)
    # follow the main subject (IRL streamer, by person detection) through crowds; auto = on for crowded clips
    main_subject: str = "auto"  # auto | on | off
    crowd_tracks: int = 40  # auto turns on at this many face tracks in a clip


class Render(BaseModel):
    crf: int = Field(17, ge=10, le=30)
    preset: str = "slow"
    maxrate: str = "12M"
    bufsize: str = "24M"
    sharpen: float = Field(0.35, ge=0, le=1)  # cas strength after lanczos upscale
    audio_kbps: int = 192
    workers: int = Field(2, ge=1, le=8)
    # AI upscale of low-res facecam panels (Real-ESRGAN ncnn-vulkan, D-25); skipped when the tool is missing
    facecam_ai: bool = True
    facecam_ai_tool: str = "~/.local/share/clipforge-tools/realesrgan/realesrgan-ncnn-vulkan"
    facecam_ai_model: str = "realesr-animevideov3-x3"
    facecam_ai_gpus: str = "0,1"
    facecam_ai_fps: float = 30  # webcams capture at 30 fps; halves the work on 60 fps streams
    facecam_ai_blend: float = Field(0.6, ge=0, le=1)  # AI share; the rest is lanczos (keeps natural skin)
    # only panels upscaled at least this much get AI: below 2x lanczos + CAS is already sharp, and the GPU time
    # grows with the crop's pixels (FC 26 keyed cams at 1.1-1.5x cost 5.6 h for 4 min of clips, D-25)
    facecam_ai_min_scale: float = Field(2.0, ge=1)


class Qa(BaseModel):
    lufs_target: float = -14.0
    lufs_tolerance: float = 1.0
    max_true_peak: float = -0.5
    max_retries: int = Field(1, ge=0, le=3)


class Hook(BaseModel):
    burn_hook_text: bool = True  # D-16
    hook_text_seconds: float = 2.5
    dead_air_gap: float = 0.35  # R4.5


class Poster(BaseModel):
    """D-18: the Completed folder loads straight into the Clip Poster Android app."""
    schedule: bool = True  # write schedule.csv (clip,date,time)
    times: list[str] = ["19:00"]  # daily posting slots, HH:MM; clips fill them in order, day by day
    start_in_days: int = Field(1, ge=0)  # 1 = first post tomorrow
    timezone: str = ""  # IANA name such as "America/New_York"; empty = this computer's local time

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, v: str) -> str:
        if v:
            from zoneinfo import ZoneInfo
            try:
                ZoneInfo(v)
            except (OSError, KeyError, ValueError) as exc:  # ZoneInfoNotFoundError is a KeyError
                raise ValueError(f"unknown timezone {v!r}: use an IANA name such as 'Asia/Karachi'") from exc
        return v


class Gameplay(BaseModel):
    """Gameplay montage mode: strong moments from game footage, merged into one video with one look.
    Off by default. While `enabled` is False this section is left out of every stage hash, so jobs
    finished before the mode existed keep their fingerprints."""
    enabled: bool = False
    commentary: bool = False  # run ASR on the footage (streamer talking over the game); off = game audio only
    focus_x: float = Field(0.5, ge=0.2, le=0.8)  # crosshair column as a share of the frame width (centre in CoD)
    scan: Literal["auto", "keyframes", "dense"] = "auto"  # whole-video pass: keyframes are ~13x real time on 4K60
    window_minutes: float = 3  # footage per agent question (up to hotspots_per_window hotspots each)
    moment_min: float = 5  # seconds, one highlight
    moment_max: float = 22
    montage_min: float = 60  # seconds, one finished video (owner minimum, D-23)
    montage_max: float = 90
    max_montages: int = Field(3, ge=1)
    peak_gap: float = 8  # min seconds between two hotspots handed to the agent
    hotspots_per_window: int = Field(8, ge=1, le=8)
    max_hotspots: int = Field(48, ge=1)  # strongest hotspots kept for the whole video (long VODs: bounds the review work)
    min_score: int = Field(45, ge=0, le=100)  # a moment needs this to enter the pool (montage length decides the rest)
    order: Literal["build_up", "chronological"] = "build_up"  # build_up: weakest first, best moment last
    cold_open: bool = True  # 1.8 s flash of the best moment at the start (the hook)
    match_look: bool = True  # even out brightness, saturation and loudness between moments
    merge_height: int = Field(1080, ge=480, le=2160)  # master height when several inputs are merged
    merge_fps: int = Field(60, ge=24, le=60)


class Hardware(BaseModel):
    """Which hardware to use. auto = a working GPU when there is one, else the CPU; cpu = never use a GPU.
    Left out of every stage hash while it is `auto` (older jobs keep their fingerprints)."""
    device: Literal["auto", "cpu", "gpu"] = "auto"


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLIPFORGE_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    paths: Paths = Paths()
    ingest: Ingest = Ingest()
    asr: Asr = Asr()
    diarize: Diarize = Diarize()
    glossary: Glossary = Glossary()
    llm: Llm = Llm()
    mine: Mine = Mine()
    clips: Clips = Clips()
    subtitles: Subtitles = Subtitles()
    hook: Hook = Hook()
    reframe: Reframe = Reframe()
    render: Render = Render()
    qa: Qa = Qa()
    poster: Poster = Poster()
    gameplay: Gameplay = Gameplay()
    hardware: Hardware = Hardware()
    campaign: Path | None = None  # D-17
    brief: Brief | None = None  # D-21: set by the CLI from --brief / --profile / <folder>/brief.yaml

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Priority: explicit kwargs > env vars > config.yaml > defaults.
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))

    def section_hash(self, *sections: str) -> str:
        """Stable hash of the given top-level sections, used to invalidate stages."""
        dump = self.model_dump(mode="json")
        # gameplay montage mode only joins the hash when it is on (older jobs keep their fingerprints)
        sections = tuple(s for s in sections if (s != "gameplay" or self.gameplay.enabled)
                         and (s != "hardware" or self.hardware.device != "auto"))
        brief = dump.get("brief") or {}
        if isinstance(brief, dict) and not brief.get("montage"):
            brief.pop("montage", None)
        # posting times only shape the package stage (D-18): keep them out of every other stage's hash,
        # so changing a profile's schedule does not re-run mining through QA
        sched = brief.pop("schedule_times", None) if isinstance(brief, dict) else None
        if "poster" in dump:
            dump["poster"] = dump["poster"] | ({"schedule_times": sched} if sched else {})
            if not dump["poster"].get("timezone"):
                dump["poster"].pop("timezone", None)  # default: jobs packaged before the setting keep their hash
        data = {s: dump[s] for s in sorted(sections)}
        blob = json.dumps(data, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def load_config(path: Path | None = None, **overrides: Any) -> Config:
    """Load config from `path` (default ./config.yaml if it exists)."""
    if path is None and DEFAULT_CONFIG_PATH.exists():
        path = DEFAULT_CONFIG_PATH
    if path is not None and not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    class _Bound(Config):
        model_config = SettingsConfigDict(**{**Config.model_config, "yaml_file": path})

    return _Bound(**overrides)


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    deepgram_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None
