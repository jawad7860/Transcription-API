"""Pluggable storage backend.

Why this exists
---------------
Audio files and transcripts need a home that survives across requests and,
in production, across container restarts. Different deployments want
different backends:

  - Local disk (this repo): fastest to develop against, no external deps.
  - S3 / Azure Blob: durable, decoupled from compute, supports lifecycle
    policies (auto-delete after N days), encryption at rest, and signed
    download URLs.

The abstract base class below pins the contract. The local implementation
is the only one shipped here. The README discusses the cloud variant.

Why an abstract base class instead of duck-typing
-------------------------------------------------
- Static analysis (mypy) catches misuse.
- New contributors can implement S3Storage by reading one class definition.
- Tests can swap in an in-memory fake without touching production code.
"""
from __future__ import annotations

import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO


class StorageBackend(ABC):
    """Contract every storage backend must implement.

    Keys are opaque strings. Implementations are free to interpret them as
    paths (LocalStorage), object keys (S3Storage), or blob names (AzureBlob).
    Callers should treat them as opaque identifiers.
    """

    @abstractmethod
    def save_stream(self, key: str, stream: BinaryIO) -> str:
        """Persist a binary stream and return a backend-specific reference.

        The returned string is what subsequent reads should pass back. For
        local storage it's the absolute path; for S3 it would be the s3:// URI.
        """

    @abstractmethod
    def save_text(self, key: str, content: str) -> str:
        """Persist a UTF-8 string (e.g., a JSON transcript)."""

    @abstractmethod
    def read_text(self, key: str) -> str:
        """Read back a previously-saved string."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove the object. No-op if it doesn't exist."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check whether a key has been persisted."""


class LocalStorage(StorageBackend):
    """Filesystem-backed storage. Keys are interpreted as relative paths
    rooted at ``base_dir``.

    Suitable for development, single-node deployments, and tests. Not
    suitable for multi-replica production: each replica would have its own
    disk, so a job created on replica A wouldn't be visible to replica B.
    """

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        # Defense against path traversal: reject any key whose resolved
        # absolute path escapes base_dir.
        candidate = (self.base_dir / key).resolve()
        if not str(candidate).startswith(str(self.base_dir)):
            raise ValueError(f"Invalid storage key (escapes base_dir): {key}")
        return candidate

    def save_stream(self, key: str, stream: BinaryIO) -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            shutil.copyfileobj(stream, out)
        return str(path)

    def save_text(self, key: str, content: str) -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return str(path)

    def read_text(self, key: str) -> str:
        return self._resolve(key).read_text(encoding="utf-8")

    def delete(self, key: str) -> None:
        path = self._resolve(key)
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()


def build_storage(backend: str, **kwargs) -> StorageBackend:
    """Factory used by the FastAPI lifespan hook.

    Adding a new backend = add a branch here + implement StorageBackend.
    The rest of the application doesn't change.
    """
    if backend == "local":
        return LocalStorage(base_dir=kwargs["base_dir"])
    # if backend == "s3":
    #     return S3Storage(bucket=kwargs["bucket"], prefix=kwargs.get("prefix", ""))
    # if backend == "azure":
    #     return AzureBlobStorage(...)
    raise ValueError(f"Unknown storage backend: {backend}")
