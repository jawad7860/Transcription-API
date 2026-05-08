"""Asynchronous job manager.

The API returns immediately with a job_id; the actual transcription runs
in a background worker pool. Clients poll GET /jobs/{job_id} to check
status and fetch the result.

State machine
-------------
    queued ──► processing ──► completed
                    │
                    └─────► failed (with error message + retry count)

Why this pattern instead of synchronous /transcribe?
----------------------------------------------------
1. Long files (1+ hours) can take minutes to transcribe. A synchronous HTTP
   handler holds the connection that whole time, which is fragile (proxy
   timeouts, mobile network interruptions, autoscaler killing the pod).

2. Concurrent uploads can be bounded at the job manager rather than at the
   HTTP layer. We can accept 100 uploads quickly but only run 4 in parallel,
   which protects the OpenAI rate limit and our own memory.

3. Retries become trivial: a failed job stays around with its input
   reference, so the client (or an operator) can POST /jobs/{id}/retry
   without re-uploading.

In-memory vs persistent storage
-------------------------------
This implementation keeps the job table in memory (dict + asyncio.Lock).
Pros: zero external dependencies, easy to read.
Cons: jobs vanish on restart; doesn't scale beyond one process.

For production, swap this class for one backed by Postgres or Redis. The
public interface stays identical; only the internals change. This is
called out as a TODO in the README.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

from .exceptions import JobNotFoundError, TranscriptionError
from .pipeline import PipelineInput, TranscriptionPipeline
from .storage import StorageBackend
from .transcription import TranscriptionResult

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    status: JobStatus
    audio_storage_key: str  # where the upload was saved
    original_filename: Optional[str]
    content_type: Optional[str]
    created_at: float
    updated_at: float
    result: Optional[TranscriptionResult] = None
    error: Optional[str] = None
    retry_count: int = 0
    # Stored separately so a partial pipeline run that produced segments
    # could in principle be resumed. Not implemented here, but the field
    # is reserved so the schema doesn't need to change later.
    transcript_storage_key: Optional[str] = None

    def to_dict(self) -> dict:
        body: dict = {
            "job_id": self.job_id,
            "status": self.status.value,
            "original_filename": self.original_filename,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "retry_count": self.retry_count,
        }
        if self.error:
            body["error"] = self.error
        if self.result:
            body["result"] = self.result.to_dict()
        return body


class JobManager:
    """Tracks jobs and dispatches them to the transcription pipeline.

    Concurrency
    -----------
    A bounded asyncio.Semaphore limits how many jobs run in parallel. New
    jobs over the limit wait in the asyncio queue, not in a thread pool, so
    the FastAPI workers stay responsive.

    The pipeline itself is sync (calls into pydub + the OpenAI SDK, both of
    which block). We run it via asyncio.to_thread so it doesn't block the
    event loop.
    """

    def __init__(
        self,
        pipeline: TranscriptionPipeline,
        storage: StorageBackend,
        max_concurrent_jobs: int,
    ):
        self._pipeline = pipeline
        self._storage = storage
        self._jobs: Dict[str, Job] = {}
        self._jobs_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max_concurrent_jobs)
        # Keep references to running tasks so they don't get garbage
        # collected mid-flight (asyncio holds them only weakly).
        self._tasks: set[asyncio.Task] = set()

    async def create_job(
        self,
        audio_storage_key: str,
        original_filename: Optional[str],
        content_type: Optional[str],
    ) -> Job:
        """Register a new job and schedule it for processing.

        The audio is assumed to already be persisted at audio_storage_key
        (the API layer does the save). We don't accept the bytes here so
        the manager stays storage-agnostic.
        """
        now = time.time()
        job = Job(
            job_id=str(uuid.uuid4()),
            status=JobStatus.QUEUED,
            audio_storage_key=audio_storage_key,
            original_filename=original_filename,
            content_type=content_type,
            created_at=now,
            updated_at=now,
        )
        async with self._jobs_lock:
            self._jobs[job.job_id] = job

        # Schedule processing. The task starts immediately but blocks on
        # the semaphore if too many jobs are already running.
        task = asyncio.create_task(self._process_job(job.job_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def get_job(self, job_id: str) -> Job:
        async with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    async def list_jobs(self) -> list[Job]:
        async with self._jobs_lock:
            return list(self._jobs.values())

    async def retry_job(self, job_id: str) -> Job:
        """Re-run a failed job using the same audio.

        Only failed jobs are retryable; retrying a completed job would
        waste API calls, and retrying an in-flight job would race.
        """
        async with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if job.status != JobStatus.FAILED:
                raise ValueError(f"Cannot retry job in status {job.status.value}")
            job.status = JobStatus.QUEUED
            job.error = None
            job.retry_count += 1
            job.updated_at = time.time()

        task = asyncio.create_task(self._process_job(job_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _process_job(self, job_id: str) -> None:
        """Internal: run a job through the pipeline.

        Wrapped in a broad try/except because this runs in a background
        task whose exceptions would otherwise be swallowed by asyncio.
        """
        async with self._semaphore:
            await self._set_status(job_id, JobStatus.PROCESSING)
            try:
                job = await self.get_job(job_id)
                # The pipeline is synchronous; offload it to a thread so
                # it doesn't block the event loop while ffmpeg is running
                # or while the OpenAI SDK is waiting on the network.
                result = await asyncio.to_thread(
                    self._pipeline.run,
                    PipelineInput(
                        audio_path=job.audio_storage_key,
                        original_filename=job.original_filename,
                        content_type=job.content_type,
                    ),
                )
                # Persist the transcript so it survives even if the in-memory
                # job table is later swapped for a sweeper that drops old jobs.
                transcript_key = f"transcripts/{job_id}.json"
                import json
                self._storage.save_text(transcript_key, json.dumps(result.to_dict()))

                async with self._jobs_lock:
                    job = self._jobs[job_id]
                    job.status = JobStatus.COMPLETED
                    job.result = result
                    job.transcript_storage_key = transcript_key
                    job.updated_at = time.time()
                logger.info("Job %s completed (%d segments)", job_id, len(result.segments))

            except TranscriptionError as exc:
                # Domain error: known failure mode, expected exception type.
                logger.warning("Job %s failed: %s", job_id, exc)
                await self._mark_failed(job_id, str(exc))
            except Exception as exc:
                # Unknown error: log full traceback so we can diagnose.
                logger.exception("Job %s failed unexpectedly", job_id)
                await self._mark_failed(job_id, f"Internal error: {exc}")

    async def _set_status(self, job_id: str, status: JobStatus) -> None:
        async with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = status
            job.updated_at = time.time()

    async def _mark_failed(self, job_id: str, error: str) -> None:
        async with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = JobStatus.FAILED
            job.error = error
            job.updated_at = time.time()
