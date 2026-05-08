"""FastAPI application: HTTP layer.

Endpoints
---------
POST   /transcribe            Submit an audio file. Returns job_id immediately.
GET    /jobs/{job_id}         Job status + result (when completed).
GET    /jobs/{job_id}/transcript  Just the transcript JSON (when completed).
POST   /jobs/{job_id}/retry   Re-run a failed job.
GET    /jobs                  List all jobs (debugging / admin).
GET    /health                Liveness probe.

Sync convenience endpoint:
POST   /transcribe?wait=true  Submit + poll internally + return result.
                              Useful for short clips and integration tests.

The handlers here only do HTTP concerns: validate inputs, translate
exceptions to HTTP status codes, and serialize responses. Anything that
looks like business logic lives in pipeline.py / jobs.py.
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from .audio_utils import detect_extension, validate_format
from .config import settings
from .exceptions import (
    CorruptAudioError,
    EmptyAudioError,
    FileTooLargeError,
    JobNotFoundError,
    TranscriptionAPIError,
    TranscriptionError,
    UnsupportedFormatError,
)
from .jobs import JobManager, JobStatus
from .pipeline import TranscriptionPipeline
from .storage import build_storage
from .transcription import OpenAIWhisperProvider

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# Globals populated during the lifespan startup hook. We use a dict instead
# of module-level names so tests can swap them out via dependency overrides.
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Wire up dependencies once at startup, tear them down at shutdown."""
    logger.info("Starting up: storage=%s, max_concurrent_jobs=%d",
                settings.storage_backend, settings.max_concurrent_jobs)

    storage = build_storage(
        settings.storage_backend,
        base_dir=settings.local_storage_dir,
    )
    provider = OpenAIWhisperProvider(
        api_key=settings.openai_api_key,
        model=settings.whisper_model,
        max_retries=settings.max_retries,
        base_retry_delay=settings.retry_base_delay_seconds,
    )
    pipeline = TranscriptionPipeline(provider=provider, settings=settings)
    job_manager = JobManager(
        pipeline=pipeline,
        storage=storage,
        max_concurrent_jobs=settings.max_concurrent_jobs,
    )

    state["storage"] = storage
    state["pipeline"] = pipeline
    state["job_manager"] = job_manager

    yield

    # No resources need explicit cleanup yet (executors are scoped to
    # individual jobs). When we add a persistent job store, close it here.
    state.clear()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Audio Transcription API",
    description="Speech-to-text service with timestamped segments.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS: open by default for the assessment. In production this would be a
# specific allowlist of frontend origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Submit transcription
# ---------------------------------------------------------------------------


@router.post("/transcribe", status_code=status.HTTP_202_ACCEPTED)
async def submit_transcription(
    audio: UploadFile = File(...),
    wait: bool = Query(False, description="If true, block until done."),
) -> dict:
    """Submit an audio file for transcription.

    Default response is 202 Accepted with a job_id. With ?wait=true, the
    handler polls internally and returns the final result (or 504 if it
    takes longer than the configured timeout). Use the wait flag for short
    clips and tests; production clients should poll GET /jobs/{job_id}.
    """
    job_manager: JobManager = state["job_manager"]
    storage = state["storage"]

    # Validate format up front so we reject obvious junk before paying the
    # cost of saving the upload to disk.
    try:
        extension = detect_extension(audio.filename, audio.content_type)
        validate_format(extension, settings.allowed_formats)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Read + size check + persist. The simple read-into-memory approach is
    # acceptable for the assessment; production would stream to disk with a
    # running size check to handle multi-GB uploads without exhausting RAM.
    audio_bytes = await audio.read()
    size_mb = len(audio_bytes) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File size {size_mb:.1f}MB exceeds limit of {settings.max_upload_size_mb}MB",
        )
    if len(audio_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    # Save to storage under a UUID to avoid collisions across concurrent
    # uploads of files with the same name.
    storage_key = f"uploads/{uuid.uuid4()}.{extension}"
    import io
    storage.save_stream(storage_key, io.BytesIO(audio_bytes))

    # The storage backend returns the resolved path/URI; for the local
    # backend that's an absolute path, which is what the pipeline needs.
    resolved_path = os.path.join(settings.local_storage_dir, storage_key) \
        if settings.storage_backend == "local" else storage_key

    job = await job_manager.create_job(
        audio_storage_key=resolved_path,
        original_filename=audio.filename,
        content_type=audio.content_type,
    )

    if not wait:
        return {"job_id": job.job_id, "status": job.status.value}

    # Synchronous mode: poll our own job manager. Capped at a sensible
    # timeout so a stuck job doesn't hold the connection forever.
    deadline = asyncio.get_event_loop().time() + 600  # 10 minutes
    while asyncio.get_event_loop().time() < deadline:
        current = await job_manager.get_job(job.job_id)
        if current.status == JobStatus.COMPLETED:
            return current.to_dict()
        if current.status == JobStatus.FAILED:
            raise HTTPException(status_code=500, detail=current.error or "Transcription failed")
        await asyncio.sleep(0.5)

    raise HTTPException(status_code=504, detail="Transcription timed out")


# ---------------------------------------------------------------------------
# Inspect jobs
# ---------------------------------------------------------------------------


@router.get("/jobs/{job_id}")
async def get_job_status(job_id: str) -> dict:
    job_manager: JobManager = state["job_manager"]
    try:
        job = await job_manager.get_job(job_id)
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job.to_dict()


@router.get("/jobs/{job_id}/transcript")
async def get_transcript(job_id: str) -> dict:
    """Return only the transcript (segments + text), not the job metadata.

    Useful for clients that just want the result and not the housekeeping.
    Returns 409 if the job hasn't completed yet, with the current status so
    the client knows whether to keep polling or give up.
    """
    job_manager: JobManager = state["job_manager"]
    try:
        job = await job_manager.get_job(job_id)
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    if job.status != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=409,
            detail=f"Job is in status '{job.status.value}', not completed",
        )
    if job.result is None:
        # Completed but no result: data inconsistency, surface as 500.
        raise HTTPException(status_code=500, detail="Job completed but result is missing")
    return job.result.to_dict()


@router.post("/jobs/{job_id}/retry")
async def retry_job(job_id: str) -> dict:
    job_manager: JobManager = state["job_manager"]
    try:
        job = await job_manager.retry_job(job_id)
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"job_id": job.job_id, "status": job.status.value, "retry_count": job.retry_count}


@router.get("/jobs")
async def list_jobs() -> dict:
    job_manager: JobManager = state["job_manager"]
    jobs = await job_manager.list_jobs()
    return {"jobs": [j.to_dict() for j in jobs]}


app.include_router(router)
