# syntax=docker/dockerfile:1
FROM python:3.11-slim

# ffmpeg is required by pydub for non-WAV audio decoding.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Storage directory for uploaded audio + saved transcripts.
RUN mkdir -p /data
ENV LOCAL_STORAGE_DIR=/data

EXPOSE 8000

# Single worker by default; horizontal scaling is done by running more
# containers behind a load balancer, not by uvicorn workers, because the
# in-memory job table doesn't sync across workers. See README.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
