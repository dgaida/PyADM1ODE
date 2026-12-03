"""Versions of the settings and where they are kept.

Every change creates a new, complete version; nothing is overwritten. A
rollback is a new version with the content of an old one, so the history has
no gaps. A store only keeps versions; checks happen in
:class:`~pyadm1.settings.SettingsService`.

Two stores ship with the package:

- :class:`JsonlSettingsStore`: one JSON line per version in a file that only
  grows, e.g. ``settings/<plant>/history.jsonl``.
- :class:`InMemorySettingsStore`: for tests and studies.

A database store only has to implement :class:`SettingsStore`: ``versions()``,
``latest()`` and ``append(version)``, plus the ``model`` attribute.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .base import SettingsModel

TSettings = TypeVar("TSettings", bound=SettingsModel)


class SettingsConflictError(RuntimeError):
    """A version was written on top of a version that is no longer the latest."""


def utc_now() -> datetime:
    """Current time, timezone-aware in UTC."""
    return datetime.now(timezone.utc)


class SettingsVersion(BaseModel, Generic[TSettings]):
    """One stored version of the settings.

    Attributes:
        version: Number, counting from 1 without gaps.
        parent: Version this one was made from; ``None`` for the first.
        created_at: When it was stored (UTC).
        author: Who made the change.
        reason: Why.
        kind: ``"initial"``, ``"change"`` or ``"rollback"``.
        source_version: For a rollback, the version whose content was restored.
        settings: The complete settings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    parent: int | None = None
    created_at: datetime = Field(default_factory=utc_now)
    author: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    kind: Literal["initial", "change", "rollback"] = "change"
    source_version: int | None = None
    settings: TSettings


class SettingsStore(Protocol[TSettings]):
    """Where versions are kept."""

    @property
    def model(self) -> type[TSettings]:
        """The settings model the versions hold."""

    def versions(self) -> list[SettingsVersion[TSettings]]:
        """All versions, oldest first."""

    def latest(self) -> SettingsVersion[TSettings] | None:
        """The newest version; ``None`` for an empty store."""

    def append(self, version: SettingsVersion[TSettings]) -> None:
        """Store a new version.

        Raises:
            SettingsConflictError: If ``version.parent`` is not the newest
                stored version or ``version.version`` is not the next number.
        """


def check_successor(latest: SettingsVersion | None, version: SettingsVersion) -> None:
    """Reject a version that does not follow the newest one.

    Args:
        latest: The newest stored version, or ``None`` for an empty store.
        version: The version about to be stored.

    Raises:
        SettingsConflictError: If the numbering has a gap or the parent is stale.
    """
    expected_parent = None if latest is None else latest.version
    expected_number = 1 if latest is None else latest.version + 1
    if version.parent != expected_parent or version.version != expected_number:
        raise SettingsConflictError(
            f"Version {version.version} (parent {version.parent}) does not follow the newest stored version "
            f"{expected_parent}; someone else changed the settings in between. Read them again and retry."
        )


class InMemorySettingsStore(Generic[TSettings]):
    """Versions kept in memory, lost with the process.

    Args:
        model: The settings model the versions hold.
    """

    def __init__(self, model: type[TSettings]) -> None:
        self.model = model
        self._versions: list[SettingsVersion[TSettings]] = []

    def versions(self) -> list[SettingsVersion[TSettings]]:
        """All versions, oldest first."""
        return list(self._versions)

    def latest(self) -> SettingsVersion[TSettings] | None:
        """The newest version; ``None`` for an empty store."""
        return self._versions[-1] if self._versions else None

    def append(self, version: SettingsVersion[TSettings]) -> None:
        """Store a new version, see :meth:`SettingsStore.append`."""
        check_successor(self.latest(), version)
        self._versions.append(version)


class JsonlSettingsStore(Generic[TSettings]):
    """Versions kept as one JSON line each in a file that only grows.

    A lock file next to it (``<file>.lock``) serialises writers, so several
    processes on one machine can share the file. Readers do not lock: a line
    is written in one call and flushed to disk before the lock is released.

    Args:
        path: The history file; it and its folder are created on the first write.
        model: The settings model the versions hold.
        lock_timeout: Seconds to wait for the lock.
        stale_lock: Seconds after which a lock file is treated as left over
            by a crashed process and removed.
    """

    def __init__(self, path: str | Path, model: type[TSettings], lock_timeout: float = 10.0, stale_lock: float = 60.0) -> None:
        self.path = Path(path)
        self.model = model
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.lock_timeout = lock_timeout
        self.stale_lock = stale_lock

    def versions(self) -> list[SettingsVersion[TSettings]]:
        """All versions, oldest first.

        Raises:
            ValueError: If a line is not a valid version; the message names the line.
        """
        if not self.path.exists():
            return []
        version_model = SettingsVersion[self.model]  # type: ignore[valid-type]
        out = []
        with open(self.path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    out.append(version_model.model_validate_json(line))
                except ValidationError as exc:
                    raise ValueError(f"{self.path}, line {number}: not a valid settings version.\n{exc}") from exc
        return out

    def latest(self) -> SettingsVersion[TSettings] | None:
        """The newest version; ``None`` for an empty or missing file."""
        versions = self.versions()
        return versions[-1] if versions else None

    def append(self, version: SettingsVersion[TSettings]) -> None:
        """Store a new version, see :meth:`SettingsStore.append`."""
        with self._lock():
            check_successor(self.latest(), version)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(version.model_dump_json() + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Hold the lock file; works on every platform without extra packages."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.lock_timeout
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                try:
                    if time.time() - self.lock_path.stat().st_mtime > self.stale_lock:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Settings file {self.path} is locked by another process ({self.lock_path}). "
                        "Remove the lock file if no other process is running."
                    ) from None
                time.sleep(0.05)
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            yield
        finally:
            self.lock_path.unlink(missing_ok=True)


__all__ = [
    "InMemorySettingsStore",
    "JsonlSettingsStore",
    "SettingsConflictError",
    "SettingsStore",
    "SettingsVersion",
    "check_successor",
    "utc_now",
]
