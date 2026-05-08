# Audio Transcription API

A FastAPI service that accepts audio uploads, transcribes them with OpenAI Whisper, and returns text plus per-segment timestamps. Long files are chunked and transcribed in parallel; jobs run asynchronously so clients aren't holding HTTP connections for minutes.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# ffmpeg is required for non-WAV audio decoding:
#   macOS:  brew install ffmpeg
#   Ubuntu: apt-get install ffmpeg

# 2. Set your OpenAI key
export OPENAI_API_KEY=sk-...

# 3. Run
uvicorn app.main:app --reload

# Or with Docker:
docker build -t transcription-api .
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... transcription-api
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/transcribe` | Submit audio. Returns `job_id`. |
| `POST` | `/transcribe?wait=true` | Submit + block until done. Convenience for short clips. |
| `GET`  | `/jobs/{job_id}` | Job status + result. |
| `GET`  | `/jobs/{job_id}/transcript` | Just the transcript (when completed). |
| `POST` | `/jobs/{job_id}/retry` | Re-run a failed job. |
| `GET`  | `/jobs` | List all jobs. |
| `GET`  | `/health` | Liveness probe. |

### Examples

```bash
# Async submit
curl -X POST http://localhost:8000/transcribe \
  -F "audio=@interview.mp3"
# → {"job_id": "a1b2c3...", "status": "queued"}

# Poll for result
curl http://localhost:8000/jobs/a1b2c3...
# → {"job_id":"a1b2c3...","status":"completed","result":{...}}

# Sync mode for short files
curl -X POST "http://localhost:8000/transcribe?wait=true" \
  -F "audio=@short.wav"
```

### Response shape

```json
{
  "language": "en",
  "text": "Hello, how are you? I'm doing great, thanks for asking.",
  "segments": [
    {"text": " Hello, how are you?", "start": 0.0, "end": 2.5},
    {"text": " I'm doing great, thanks for asking.", "start": 2.5, "end": 5.8}
  ]
}
```

## Project layout

```
app/
  main.py           HTTP layer: endpoints, lifespan, exception → status mapping.
  jobs.py           Async job manager: state machine, bounded concurrency.
  pipeline.py       Orchestration: load → chunk → parallel transcribe → reassemble.
  transcription.py  Provider abstraction + OpenAI Whisper implementation.
  audio_utils.py    Format detection, chunking math, ffmpeg I/O.
  storage.py        Pluggable storage backend (local impl shipped).
  config.py         Settings dataclass loaded from environment.
  exceptions.py     Domain exceptions for clean error handling.
tests/
  test_basic.py     Smoke tests for components that don't touch the API.
```

The layering is deliberate: `main.py` only does HTTP, `jobs.py` only does scheduling, `pipeline.py` only does orchestration, `transcription.py` only does provider calls. Each layer can be tested or replaced without touching the others.

## Design decisions

---

### 1. Concurrent uploads

**Two layers of bounded concurrency.**

At the API layer, FastAPI + uvicorn handle as many concurrent uploads as the OS allows; a semaphore at the job manager (`max_concurrent_jobs`, default 4) bounds how many actually start processing at once. Uploads beyond that limit are queued — they get a `job_id` immediately and wait for a worker slot.

Inside each running job, a `ThreadPoolExecutor` with `max_concurrent_chunks` workers (default 5) sends chunks to OpenAI in parallel. So with the defaults, we can have 4 jobs × 5 chunks = 20 simultaneous Whisper API calls maximum.

**Why two layers?** They protect different things:
- The job-level limit protects our memory and CPU. ffmpeg decoding holds the entire file in RAM; running 100 of those concurrently would OOM the container.
- The chunk-level limit protects the OpenAI rate limit. A single 1-hour file produces ~10 chunks; we don't want one large file to exhaust our entire rate budget.

**Key implementation detail:** the synchronous pipeline runs via `asyncio.to_thread` so the event loop stays free to accept new uploads while existing jobs are processing. Without this, a single in-flight job would block all incoming HTTP requests.

**Production scaling.** The current job table is in-memory, which means a single process. To scale horizontally:

1. Replace `JobManager`'s in-memory dict with a Postgres-backed store. The public interface stays identical.
2. Move the actual processing to a worker pool (Celery, RQ, or a custom asyncio worker reading from Redis). The HTTP layer just enqueues jobs.
3. Run multiple API replicas behind a load balancer — they all read/write the shared job table.

The interface in `jobs.py` was designed with this swap in mind. The HTTP layer never reaches into the job table directly; it goes through `JobManager` methods, all of which are async and could trivially become network calls.

---

### 2. Audio and transcript storage

**Pluggable backend, local-disk default.**

`StorageBackend` (in `storage.py`) is an abstract base class with five methods: `save_stream`, `save_text`, `read_text`, `delete`, `exists`. Only `LocalStorage` is implemented in this repo. Adding S3 or Azure Blob is one new class plus a branch in `build_storage()`; nothing else changes.

**Why this abstraction?** Three reasons grounded in production experience:

1. **Local disk doesn't scale past one container.** Multi-replica deployments need shared storage so a job created on replica A can be read by replica B. S3 or Azure Blob handles this; local disk doesn't.
2. **Compliance and lifecycle.** Cloud object storage supports lifecycle policies (auto-delete after N days), encryption at rest, and access audit logs. These are checkbox requirements for healthcare and finance clients.
3. **Decoupled scaling.** Storage and compute scale on different curves. Storage costs grow linearly with retention; compute spikes during the day. Decoupling them lets each scale independently.

**Storage layout** (whichever backend is in use):
- `uploads/{uuid}.{ext}` — original audio, keyed by job UUID.
- `transcripts/{job_id}.json` — full transcript JSON.

**Audio retention.** The current implementation keeps audio until manually deleted. In production:
- Privacy-sensitive clients want audio deleted as soon as the transcript is produced. Add `delete_audio_after_transcription=True` config and call `storage.delete()` in the success branch of `_process_job`.
- Other clients want it kept for retraining or QA review. Add a TTL via S3 lifecycle policy (e.g., 30 days) rather than a custom sweeper.

**Transcript retention.** Always persist transcripts. They're tiny (a few KB even for hour-long files) and clients often want to fetch them later. The `transcript_storage_key` field on each `Job` is reserved for this even though it currently mirrors the in-memory result.

---

### 3. Retries and recovery for failed transcriptions

**Three layers of retry, each handling a different class of failure.**

**Layer 1: Within the OpenAI API call.** `OpenAIWhisperProvider.transcribe` retries on rate limits, connection errors, and 5xx responses with exponential backoff (1s, 2s, 4s by default). 4xx errors are surfaced immediately because they won't change on retry. The error-classification logic lives in `_handle_status_error` and translates provider-specific errors into our domain exceptions (`FileTooLargeError`, `EmptyAudioError`, etc.) so the higher layers don't need to know about OpenAI specifics.

**Layer 2: Within a single job.** If a chunk fails after exhausting its retries, `_transcribe_chunks` cancels the remaining chunk futures and fails the whole job. No partial results — partial transcripts are silently wrong (the client gets text that looks complete but has gaps), which is worse than a clear failure.

**Layer 3: At the job level.** Failed jobs are retryable via `POST /jobs/{job_id}/retry`. The audio is still in storage, the job state machine moves back to `queued`, the retry counter increments. This handles cases where the failure was transient and not properly classified (e.g., an OpenAI partial outage that fell outside the retry window).

**State machine**

```
       create_job          worker picks up         success
queued ─────────► queued ─────────────► processing ─────► completed
                                              │
                                              └──► failed
                                                    │
                                                    └─► retry → queued
```

**What's *not* implemented but documented as a production task:**

- **Dead-letter queue.** After N retries (e.g., 3), jobs should land in a separate "permanently failed" state and trigger an operator alert. Right now retries are unlimited.
- **Crash recovery.** If the process dies mid-job, the job is stuck in `processing` forever. With a Postgres-backed store, a startup hook can find any job in `processing` belonging to a dead worker (heartbeat timeout) and reset it to `queued`.
- **Idempotency keys.** A client retrying a failed *upload* (network blip during the POST, not a transcription failure) currently creates a new job. Accepting an `Idempotency-Key` header and deduping at the API layer prevents double charges from OpenAI when the client retries.

---

### 4. API design

**REST + JSON, async-job pattern.**

The submit endpoint returns `202 Accepted` with a `job_id` immediately — it doesn't wait for transcription. Clients poll `GET /jobs/{job_id}` until `status == completed`, then read the result. A `?wait=true` query parameter on the submit endpoint runs the same flow internally and blocks until done; useful for short clips and integration tests, but not the default because it's fragile to network interruptions on long files.

**Why async-job and not synchronous?**

A 1-hour audio file takes ~30 seconds to transcribe even with parallel chunking. A synchronous handler holding an HTTP connection that long is fragile:
- Mobile clients on flaky networks will disconnect mid-request.
- Most reverse proxies (nginx, ALB) have a default 60-second timeout; long-running synchronous handlers either time out or require careful proxy configuration on every deployment.
- Autoscalers can't safely terminate a pod with in-flight requests; long handlers block graceful shutdown.

The async-job pattern sidesteps all of this: connections are short, processing is decoupled from request lifetime, and the server can shut down gracefully by waiting for jobs to drain.

**Why REST and not GraphQL/gRPC?**

The API surface is tiny (5 endpoints) and the operations are CRUD-shaped. REST + multipart upload is what every audio client (browser, mobile, server-to-server) handles natively. GraphQL adds friction for binary uploads; gRPC adds friction for browsers. REST is the boring, correct choice here.

**Error handling.**

Domain exceptions in `exceptions.py` map cleanly to HTTP status codes:

| Exception | HTTP status | When |
|-----------|------------|------|
| `UnsupportedFormatError` | 400 | File extension or content-type not in allowlist |
| `EmptyAudioError`        | 400 | Zero-byte file or no detected speech |
| `CorruptAudioError`      | 400 | ffmpeg can't decode |
| `FileTooLargeError`      | 413 | Above `MAX_UPLOAD_SIZE_MB` |
| `JobNotFoundError`       | 404 | Unknown `job_id` |
| `TranscriptionAPIError`  | 500 | Upstream provider failed after retries |

The HTTP handlers don't inspect error messages or status codes from the OpenAI SDK — that translation happens once, inside the provider, and the rest of the system sees clean domain exceptions.

**Authentication.** In production: API keys via header for server-to-server clients, OAuth for end-user clients, with a middleware that rejects requests before they reach the handlers.

---

### 5. Source code

This README is in the root of the GitHub repository. The full source tree is described in **Project layout** above.

---

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

Tests cover the components that don't require the OpenAI API: format detection, format validation, and the local storage backend. The transcription provider itself is exercised end-to-end by submitting real audio (the `?wait=true` mode is convenient for this).

## Configuration reference

See `.env.example` for all environment variables. The defaults are tuned for local development; production values should override `MAX_CONCURRENT_JOBS`, `MAX_CONCURRENT_CHUNKS`, and `MAX_UPLOAD_SIZE_MB` based on the deployment's resources and rate limits.
