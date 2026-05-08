"""Application configuration loaded from environment variables.

All tunables live here so the rest of the codebase imports a single object
instead of reading os.environ in scattered places. Defaults are chosen for
local development; production overrides come from environment variables.
"""
import os
from dataclasses import dataclass, field
from typing import Set


def _parse_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_set(name: str, default: Set[str]) -> Set[str]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


@dataclass(frozen=True)
class Settings:
    # OpenAI Whisper API
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    whisper_model: str = field(default_factory=lambda: os.environ.get("WHISPER_MODEL", "whisper-1"))
    transcription_language: str = field(default_factory=lambda: os.environ.get("TRANSCRIPTION_LANGUAGE", "en"))

    # Upload limits
    # Whisper API hard limit is 25 MB per request. We keep our chunks slightly
    # below that to leave headroom for multipart overhead.
    max_upload_size_mb: int = field(default_factory=lambda: _parse_int("MAX_UPLOAD_SIZE_MB", 500))
    chunk_size_mb: int = field(default_factory=lambda: _parse_int("CHUNK_SIZE_MB", 24))

    # Allowed audio formats. Anything ffmpeg recognizes will work, but we
    # restrict at the API layer to give clients a clear contract.
    allowed_formats: Set[str] = field(
        default_factory=lambda: _parse_set(
            "ALLOWED_FORMATS",
            {"wav", "mp3", "m4a", "flac", "ogg", "opus", "webm"},
        )
    )

    # Job processing
    # max_concurrent_jobs bounds how many transcription jobs run at once across
    # the whole process. Bigger = more throughput, more memory + API cost.
    max_concurrent_jobs: int = field(default_factory=lambda: _parse_int("MAX_CONCURRENT_JOBS", 4))
    # max_concurrent_chunks bounds how many chunks of a single job hit the
    # Whisper API in parallel. This is per-job, not global.
    max_concurrent_chunks: int = field(default_factory=lambda: _parse_int("MAX_CONCURRENT_CHUNKS", 5))

    # Retry policy for transient API errors (rate limit, 5xx, network blips).
    max_retries: int = field(default_factory=lambda: _parse_int("MAX_RETRIES", 3))
    retry_base_delay_seconds: float = 1.0  # doubled each attempt

    # Storage backend selection. Only "local" is implemented in this repo;
    # "s3" and "azure" are illustrated in the StorageBackend interface for
    # design discussion in the README.
    storage_backend: str = field(default_factory=lambda: os.environ.get("STORAGE_BACKEND", "local"))
    local_storage_dir: str = field(default_factory=lambda: os.environ.get("LOCAL_STORAGE_DIR", "./storage"))

    # Job retention. After this many seconds a completed/failed job's record
    # and stored audio/transcript can be garbage collected. Not implemented as
    # a sweeper in this repo; documented in README as a production task.
    job_retention_seconds: int = field(default_factory=lambda: _parse_int("JOB_RETENTION_SECONDS", 86400))


settings = Settings()
