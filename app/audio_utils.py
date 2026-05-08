"""Audio file utilities: format detection, chunking, validation.

Reliance on pydub (which wraps ffmpeg) for decoding because it transparently
handles the long tail of formats clients send us. The chunking strategy is
deliberately simple: split by duration so each chunk lands under the
Whisper API's 25 MB request limit.

Why duration-based and not byte-based chunking
----------------------------------------------
Byte-based splitting cuts mid-frame and produces unplayable files. Even
when it works, the split point lands in the middle of a word, which hurts
transcription accuracy. Duration-based splitting:

  - Always produces decodable WAV chunks.
  - We control the audio parameters (16 kHz mono, the rate Whisper expects).
  - The size of each chunk is predictable from the bitrate.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import List, Tuple

from pydub import AudioSegment

from .exceptions import CorruptAudioError, EmptyAudioError, UnsupportedFormatError


# Content-Type header → file extension. Browsers and mobile clients send
# wildly inconsistent Content-Types, so this is intentionally permissive.
_CONTENT_TYPE_TO_EXT = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "m4a",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/webm": "webm",
}


def detect_extension(filename: str | None, content_type: str | None) -> str:
    """Determine the file extension from filename, falling back to Content-Type.

    Returns extension without the leading dot, lowercase. Raises
    UnsupportedFormatError if neither source yields a recognizable format.
    """
    if filename:
        ext = Path(filename).suffix.lstrip(".").lower()
        if ext:
            return ext
    if content_type:
        normalized = content_type.split(";")[0].strip().lower()
        if normalized in _CONTENT_TYPE_TO_EXT:
            return _CONTENT_TYPE_TO_EXT[normalized]
    raise UnsupportedFormatError(
        f"Could not determine audio format from filename={filename!r}, "
        f"content_type={content_type!r}"
    )


def validate_format(extension: str, allowed: set[str]) -> None:
    """Raise UnsupportedFormatError if ``extension`` isn't allowed."""
    if extension.lower() not in allowed:
        raise UnsupportedFormatError(
            f"Format '{extension}' is not supported. Allowed: {sorted(allowed)}"
        )


def load_audio(path: str, extension: str) -> AudioSegment:
    """Load audio with pydub, raising CorruptAudioError on decode failure."""
    try:
        return AudioSegment.from_file(path, format=extension)
    except FileNotFoundError:
        raise
    except Exception as exc:  # pydub wraps a wide variety of ffmpeg errors
        raise CorruptAudioError(f"Failed to decode audio: {exc}") from exc


def get_duration_seconds(audio: AudioSegment) -> float:
    """Return audio duration in seconds."""
    return len(audio) / 1000.0  # pydub measures in milliseconds


def split_into_chunks(
    audio: AudioSegment,
    output_dir: str,
    max_chunk_size_mb: int,
) -> List[Tuple[str, float, float]]:
    """Split audio into chunks small enough for the transcription API.

    Returns a list of (chunk_path, start_offset_sec, end_offset_sec) tuples.
    Offsets are relative to the original audio and used during reassembly to
    rebase per-chunk timestamps onto the global timeline.

    Strategy
    --------
    1. Normalize to 16 kHz mono WAV. This matches Whisper's preferred input
       and makes chunk size predictable: 16000 Hz * 2 bytes * 1 channel
       = 32 KB per second of audio.
    2. Compute the maximum chunk duration that fits under max_chunk_size_mb.
    3. Split evenly into N chunks where N is the smallest integer such that
       each chunk's duration <= max_chunk_duration.

    We don't try to align splits to silence boundaries here. Whisper handles
    mid-word splits surprisingly well at 24 MB chunks (~12 minutes of audio
    each); the marginal accuracy gain from silence-aware splitting isn't
    worth the complexity for this service. If accuracy degrades on real
    workloads, swap in a VAD-based splitter behind this function's interface.
    """
    if len(audio) == 0:
        raise EmptyAudioError("Audio file is empty (zero duration)")

    # Normalize: 16 kHz, mono, 16-bit PCM.
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    bytes_per_second = 16000 * 2 * 1  # frame_rate * sample_width * channels
    max_chunk_bytes = max_chunk_size_mb * 1024 * 1024
    # Leave 10% headroom for WAV header + multipart overhead.
    max_chunk_seconds = (max_chunk_bytes * 0.9) / bytes_per_second

    duration_seconds = get_duration_seconds(audio)
    num_chunks = max(1, math.ceil(duration_seconds / max_chunk_seconds))
    chunk_duration_ms = math.ceil((len(audio)) / num_chunks)

    os.makedirs(output_dir, exist_ok=True)
    chunks: List[Tuple[str, float, float]] = []

    for i in range(num_chunks):
        start_ms = i * chunk_duration_ms
        end_ms = min(start_ms + chunk_duration_ms, len(audio))
        chunk_audio = audio[start_ms:end_ms]
        chunk_path = os.path.join(output_dir, f"chunk_{i:04d}.wav")
        chunk_audio.export(chunk_path, format="wav")
        chunks.append((chunk_path, start_ms / 1000.0, end_ms / 1000.0))

    return chunks
