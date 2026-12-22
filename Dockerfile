# Clip Forge in a container (Phase 11). CPU-only: Groq or local faster-whisper for ASR, OpenCV for faces/persons.
# The Real-ESRGAN facecam upscale (D-25) needs host Vulkan GPUs, so it is skipped here: facecams fall back to
# lanczos + CAS. The agent handoff (D-21) works through the mounted work/ folder: the run exits with code 3,
# the agent answers work/<job>/tasks/*.json on the host, and the same command resumes.
#
#   docker build -t clipforge .
#   docker run --rm --env-file .env -v "$PWD/work:/app/work" -v "$PWD/output:/app/output" \
#     -v "$PWD/inbox:/app/inbox" -v "$PWD/profiles:/app/profiles" clipforge run /app/inbox --profile stream

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH"
WORKDIR /app

# dependencies first (cached layer), then the project
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra asr-local --extra chat
COPY src ./src
COPY assets ./assets
COPY LICENSE THIRD_PARTY_NOTICES.md config.yaml RULES_PLAYBOOK.md CLIP_FACTORY.md OUTPUT_SPEC.md ./
COPY profiles ./profiles
RUN uv sync --frozen --no-dev --extra asr-local --extra chat

VOLUME ["/app/work", "/app/output", "/app/inbox"]
ENTRYPOINT ["clipforge"]
CMD ["--help"]
