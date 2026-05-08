"""Transcription provider abstraction.

The Whisper API call lives behind an interface so the rest of the service
doesn't depend on a specific vendor. Swapping OpenAI for Azure OpenAI,
Groq, or a self-hosted faster-whisper instance is an implementation detail
that doesn't reach the pipeline or API layer.

Why this abstraction matters in production
------------------------------------------
- Cost optimization: route short clips to a cheap provider, long ones to a
  premium provider, without touching the pipeline.
- Failover: if OpenAI is having an outage, the pipeline can fall back to a
  secondary provider.
- Privacy: some clients require their audio never leaves a specific cloud,
  which means provider choice is per-tenant config.
"""
from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Protocol

from openai import OpenAI
from openai import APIError, APIStatusError, RateLimitError, APIConnectionError

from .exceptions import (
    CorruptAudioError,
    EmptyAudioError,
    FileTooLargeError,
    TranscriptionAPIError,
    UnsupportedFormatError,
)

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    """One transcribed slice of audio.

    Attributes
    ----------
    text : str
        The transcribed text for this segment, with leading/trailing
        whitespace as returned by the provider (preserved so reassembly
        produces natural prose).
    start : float
        Segment start time in seconds, relative to the original audio.
    end : float
        Segment end time in seconds, relative to the original audio.
    """
    text: str
    start: float
    end: float

    def to_dict(self) -> dict:
        return {"text": self.text, "start": self.start, "end": self.end}


@dataclass
class TranscriptionResult:
    segments: List[Segment]
    language: str
    full_text: str = field(default="")

    def __post_init__(self) -> None:
        if not self.full_text:
            self.full_text = "".join(s.text for s in self.segments).strip()

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "text": self.full_text,
            "segments": [s.to_dict() for s in self.segments],
        }


class TranscriptionProvider(ABC):
    """Contract for any transcription backend.

    Implementations must be thread-safe: the chunk pool calls transcribe()
    concurrently from multiple workers.
    """

    @abstractmethod
    def transcribe(self, audio_path: str, language: str) -> TranscriptionResult:
        """Transcribe a single audio file. Caller has already chunked it."""


class OpenAIWhisperProvider(TranscriptionProvider):
    """OpenAI's hosted Whisper API.

    Retry policy: transient errors (rate limit, 5xx, network) get retried
    with exponential backoff. Permanent errors (bad format, file too big,
    empty audio) are surfaced immediately so the caller can decide whether
    to fail the job or continue with other chunks.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        max_retries: int,
        base_retry_delay: float,
    ):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._max_retries = max_retries
        self._base_retry_delay = base_retry_delay

    def transcribe(self, audio_path: str, language: str) -> TranscriptionResult:
        for attempt in range(self._max_retries + 1):
            try:
                return self._call_api(audio_path, language)
            except (RateLimitError, APIConnectionError) as exc:
                # Always transient: retry.
                if attempt >= self._max_retries:
                    logger.exception("Transcription failed after %d retries", self._max_retries)
                    raise TranscriptionAPIError(str(exc)) from exc
                delay = self._base_retry_delay * (2 ** attempt)
                logger.warning(
                    "Transient API error on attempt %d/%d: %s. Retrying in %.1fs",
                    attempt + 1, self._max_retries + 1, exc, delay,
                )
                time.sleep(delay)
            except APIStatusError as exc:
                # Inspect status: 5xx is transient, 4xx is permanent.
                self._handle_status_error(exc)
                if exc.status_code >= 500 and attempt < self._max_retries:
                    delay = self._base_retry_delay * (2 ** attempt)
                    logger.warning(
                        "Server error %d on attempt %d/%d. Retrying in %.1fs",
                        exc.status_code, attempt + 1, self._max_retries + 1, delay,
                    )
                    time.sleep(delay)
                    continue
                raise TranscriptionAPIError(str(exc)) from exc
            except APIError as exc:
                if attempt >= self._max_retries:
                    raise TranscriptionAPIError(str(exc)) from exc
                delay = self._base_retry_delay * (2 ** attempt)
                logger.warning("API error on attempt %d: %s. Retrying in %.1fs",
                               attempt + 1, exc, delay)
                time.sleep(delay)

        # Defensive: the loop above always either returns or raises.
        raise TranscriptionAPIError("Exhausted retries without a definitive result")

    def _call_api(self, audio_path: str, language: str) -> TranscriptionResult:
        with open(audio_path, "rb") as f:
            response = self._client.audio.transcriptions.create(
                file=f,
                model=self._model,
                language=language,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )

        # The verbose_json format returns a Pydantic-like object. Defensive
        # access in case the schema shifts in a future API version.
        raw_segments = getattr(response, "segments", None) or []
        segments: List[Segment] = []
        for seg in raw_segments:
            # Each segment is a dict-like with text/start/end among other fields.
            text = seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")
            start = seg.get("start", 0.0) if isinstance(seg, dict) else getattr(seg, "start", 0.0)
            end = seg.get("end", 0.0) if isinstance(seg, dict) else getattr(seg, "end", 0.0)
            segments.append(Segment(text=text, start=float(start), end=float(end)))

        detected_language = (
            getattr(response, "language", None)
            or (response.get("language") if isinstance(response, dict) else None)
            or language
        )
        full_text = (
            getattr(response, "text", None)
            or (response.get("text") if isinstance(response, dict) else None)
            or ""
        )

        return TranscriptionResult(
            segments=segments,
            language=detected_language,
            full_text=full_text,
        )

    @staticmethod
    def _handle_status_error(exc: APIStatusError) -> None:
        """Translate provider-specific 4xx errors into our domain exceptions.

        Raises a domain exception for permanent errors. Returns silently for
        errors the caller should retry (5xx).
        """
        # OpenAI's error body is JSON but we defend against malformed bodies
        # (gateway errors, partial responses) since those cause hard-to-debug
        # crashes if you assume valid JSON.
        body = {}
        try:
            response = getattr(exc, "response", None)
            if response is not None:
                body = json.loads(response.text or response.content or "{}")
        except (json.JSONDecodeError, AttributeError, ValueError):
            body = {}

        error = body.get("error", {}) if isinstance(body, dict) else {}
        message = error.get("message", "") or str(exc)
        error_type = error.get("type", "")
        status_code = exc.status_code

        if status_code == 413 or "too large" in message.lower():
            raise FileTooLargeError(message)
        if status_code == 415 or error_type == "invalid_request_error" and "format" in message.lower():
            raise UnsupportedFormatError(message)
        if "empty" in message.lower():
            raise EmptyAudioError(message)
        if 400 <= status_code < 500:
            # Generic 4xx: permanent error, surface as API error.
            raise TranscriptionAPIError(f"{status_code}: {message}")
        # 5xx falls through: caller will retry.
