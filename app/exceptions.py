"""Domain-specific exceptions.

Each exception maps to a specific failure mode so the API layer can return
appropriate HTTP status codes without inspecting error messages.
"""


class TranscriptionError(Exception):
    """Base class for all transcription-related errors."""


class UnsupportedFormatError(TranscriptionError):
    """Audio format is not in the allowed list."""


class FileTooLargeError(TranscriptionError):
    """Uploaded file exceeds the configured size limit."""


class EmptyAudioError(TranscriptionError):
    """The audio file contains no audible speech (or is zero-length)."""


class CorruptAudioError(TranscriptionError):
    """The audio file could not be decoded by ffmpeg."""


class TranscriptionAPIError(TranscriptionError):
    """The upstream transcription provider returned an error after retries."""


class JobNotFoundError(Exception):
    """Looked up a job_id that does not exist."""
