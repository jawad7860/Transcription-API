"""Transcription pipeline orchestration.

This module owns the end-to-end flow for a single audio file:

  1. Load + decode (via pydub/ffmpeg).
  2. Decide whether chunking is needed.
  3. If needed, split into chunks small enough for the provider.
  4. Transcribe chunks in parallel (bounded by max_concurrent_chunks).
  5. Rebase per-chunk timestamps onto the global timeline and stitch.
  6. Clean up temporary chunk files.

It deliberately knows nothing about HTTP, jobs, or storage. That separation
keeps the pipeline easy to test and lets the same code run from a CLI,
a worker, or an API handler.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List

from .audio_utils import (
    detect_extension,
    get_duration_seconds,
    load_audio,
    split_into_chunks,
    validate_format,
)
from .config import Settings
from .exceptions import EmptyAudioError, TranscriptionAPIError
from .transcription import Segment, TranscriptionProvider, TranscriptionResult

logger = logging.getLogger(__name__)


@dataclass
class PipelineInput:
    """Input contract for the pipeline. The caller is responsible for
    saving the upload to disk and passing the path; we don't take
    UploadFile here so the pipeline stays HTTP-agnostic.
    """
    audio_path: str
    original_filename: str | None
    content_type: str | None


class TranscriptionPipeline:
    def __init__(
        self,
        provider: TranscriptionProvider,
        settings: Settings,
    ):
        self._provider = provider
        self._settings = settings

    def run(self, request: PipelineInput) -> TranscriptionResult:
        """Execute the full pipeline and return the assembled result."""
        # Step 1: format detection + validation. We do this before decoding
        # so we fail fast on obvious junk without paying the ffmpeg cost.
        extension = detect_extension(request.original_filename, request.content_type)
        validate_format(extension, self._settings.allowed_formats)

        # Step 2: decode. CorruptAudioError propagates if ffmpeg can't
        # handle the bytes (e.g., truncated upload).
        audio = load_audio(request.audio_path, extension)
        duration = get_duration_seconds(audio)
        if duration <= 0:
            raise EmptyAudioError("Audio decoded to zero duration")

        logger.info("Loaded audio: %.2fs duration, format=%s", duration, extension)

        # Step 3: chunking decision. Tiny files skip the chunking overhead.
        # The threshold is "comfortably under the API's per-request limit
        # after WAV-encoding a 16 kHz mono stream." We pessimistically
        # estimate that to keep the fast path safe.
        bytes_per_second_normalized = 16000 * 2
        approx_normalized_size_mb = (duration * bytes_per_second_normalized) / (1024 * 1024)

        with tempfile.TemporaryDirectory(prefix="chunks_") as chunk_dir:
            if approx_normalized_size_mb <= self._settings.chunk_size_mb:
                logger.info("Audio is small enough to transcribe in one call (%.2f MB est.)",
                            approx_normalized_size_mb)
                # Fast path: re-export to a normalized WAV and send directly.
                normalized_path = os.path.join(chunk_dir, "audio.wav")
                audio.set_frame_rate(16000).set_channels(1).set_sample_width(2).export(
                    normalized_path, format="wav"
                )
                result = self._provider.transcribe(
                    normalized_path,
                    self._settings.transcription_language,
                )
                return result

            # Slow path: split + parallel transcribe + reassemble.
            chunks = split_into_chunks(
                audio=audio,
                output_dir=chunk_dir,
                max_chunk_size_mb=self._settings.chunk_size_mb,
            )
            logger.info("Split audio into %d chunks", len(chunks))
            return self._transcribe_chunks(chunks)

    def _transcribe_chunks(
        self,
        chunks: List[tuple],  # List[Tuple[str, float, float]]
    ) -> TranscriptionResult:
        """Transcribe chunks in parallel and reassemble into one result.

        Failure semantics
        -----------------
        If any chunk fails after retries, we surface a TranscriptionAPIError
        annotated with which chunk failed. We don't return a partial
        transcript, because partial transcripts are silently wrong: the
        client gets text that looks complete but has a gap. Better to fail
        loudly and let the caller (or the job's retry logic) handle it.

        Memory note
        -----------
        We keep results indexed by chunk position rather than appending in
        completion order. as_completed gives us results out of order; we
        need them in temporal order for the final transcript.
        """
        results: List[TranscriptionResult | None] = [None] * len(chunks)
        offsets = [chunk[1] for chunk in chunks]

        max_workers = min(self._settings.max_concurrent_chunks, len(chunks))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_index = {
                pool.submit(
                    self._provider.transcribe,
                    chunk_path,
                    self._settings.transcription_language,
                ): i
                for i, (chunk_path, _, _) in enumerate(chunks)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    # Cancel remaining work to avoid wasted API calls; the
                    # job is going to fail anyway.
                    for f in future_to_index:
                        f.cancel()
                    raise TranscriptionAPIError(
                        f"Chunk {index} failed: {exc}"
                    ) from exc

        # Reassemble: shift each chunk's timestamps by its global offset.
        all_segments: List[Segment] = []
        detected_language = ""
        for i, result in enumerate(results):
            if result is None:
                # Should be unreachable given the cancel-on-failure logic
                # above, but guard against logic errors.
                raise TranscriptionAPIError(f"Chunk {i} produced no result")
            if not detected_language:
                detected_language = result.language
            offset = offsets[i]
            for segment in result.segments:
                all_segments.append(
                    Segment(
                        text=segment.text,
                        start=segment.start + offset,
                        end=segment.end + offset,
                    )
                )

        # Concatenate full text in temporal order. Whisper segment text
        # already includes leading whitespace where appropriate, so simple
        # concatenation produces natural prose.
        full_text = "".join(s.text for s in all_segments).strip()

        return TranscriptionResult(
            segments=all_segments,
            language=detected_language or self._settings.transcription_language,
            full_text=full_text,
        )
