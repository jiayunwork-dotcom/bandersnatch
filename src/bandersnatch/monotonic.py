"""Persistent per-project metadata watermarks (monotonic project metadata).

PyPI metadata is served through several caches and an older document can
arrive after a newer one.  When ``monotonic-project-metadata`` is enabled the
mirror keeps a durable per-project *watermark*: the ``last_serial`` of the
upstream JSON metadata that was last published, together with a digest of that
exact metadata and of every public file published for the project.

A fetched metadata document is only published when its serial is greater than
the published watermark.  The same serial is accepted only when the whole
metadata object is identical (compared ignoring whitespace and key order;
array order stays significant), in which case the already published files are
left untouched.  A missing or invalid serial, a serial below the watermark, or
the same serial with different content rejects the project.

The watermark only advances once the release files have been downloaded and
verified and every public entry point of the project - the Simple HTML and
JSON pages and the ``web/json`` / ``web/pypi`` project JSON - has been
switched to the new generation.  The switch happens inside a single publish
critical section guarded by a lock file, so concurrent sync processes compare
watermarks at the publish point and a slow request can never overwrite a
higher serial that was published in the meantime.  After a crash the ledger
still describes the last fully published generation, which remains
authoritative; a higher serial that was never fully published can simply be
retried.

The module has no dependency on the mirror itself so that both ``mirror`` and
``verify`` can use it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import threading
from collections.abc import Generator
from configparser import ConfigParser
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import filelock

from .config.exceptions import ConfigError
from .immutable import (
    REGISTRY_FILENAME,
    immutable_artifacts_enabled,
    validate_immutable_artifacts_config,
)

if TYPE_CHECKING:  # pragma: no cover
    from .storage import PATH_TYPES, Storage

logger = logging.getLogger(__name__)

#: File name of the watermark ledger inside the mirror directory.
LEDGER_FILENAME = "project-metadata.json"

LEDGER_VERSION = 1

#: Directory holding the publish lock and other monotonic bookkeeping.
BOOKKEEPING_DIRNAME = ".monotonic"

#: Name of the lock file serialising generation switches inside the
#: bookkeeping directory.
PUBLISH_LOCK_FILENAME = "publish.lock"

#: Seconds to wait for the publish lock before giving up.  The critical
#: section only rewrites a handful of small metadata files, so even a busy
#: mirror never holds it long; downloads happen outside the lock.
PUBLISH_LOCK_TIMEOUT = 60.0


class MonotonicError(ConfigError):
    """Base error for the monotonic project metadata feature."""


class MonotonicConfigError(MonotonicError):
    """The configuration is incompatible with monotonic project metadata."""


class InvalidProjectSerial(MonotonicError):
    """The upstream metadata does not carry a usable ``last_serial``."""


def monotonic_project_metadata_enabled(
    config: ConfigParser, fallback: bool = False
) -> bool:
    """Return whether ``monotonic-project-metadata`` is enabled in ``[mirror]``."""
    try:
        return config.getboolean(
            "mirror", "monotonic-project-metadata", fallback=fallback
        )
    except (ValueError, TypeError):
        return fallback


def _keep_index_versions(config: ConfigParser) -> int:
    """Return the configured keep_index_versions, accepting both spellings."""
    for option in ("keep_index_versions", "keep-index-versions"):
        try:
            value = config.getint("mirror", option, fallback=None)
        except ValueError:
            return -1
        if value is not None:
            return value
    return 0


def validate_monotonic_config(config: ConfigParser) -> None:
    """Raise :class:`MonotonicConfigError` for an unsupported setup.

    Monotonic project metadata builds on immutable artifact URLs and needs to
    switch every public metadata entry point of a project together, so JSON
    metadata mirroring is mandatory and versioned index pages (which keep old
    generations publicly visible) are not allowed.  Callers are expected to
    treat this as a configuration error and leave the mirror contents
    untouched.
    """
    if not monotonic_project_metadata_enabled(config):
        return

    problems: list[str] = []

    if not immutable_artifacts_enabled(config):
        problems.append("immutable-artifact-urls must be true")
    else:
        try:
            validate_immutable_artifacts_config(config)
        except ConfigError as err:
            problems.append(str(err))

    if not config.getboolean("mirror", "json", fallback=False):
        problems.append("json must be true")

    keep_index_versions = _keep_index_versions(config)
    if keep_index_versions != 0:
        problems.append(f"keep_index_versions must be 0, not {keep_index_versions!r}")

    if problems:
        raise MonotonicConfigError(
            "monotonic-project-metadata requires a compatible [mirror] "
            "configuration: " + "; ".join(problems)
        )


def monotonic_mirror_directory_is_empty(config: ConfigParser) -> bool:
    """Return whether the configured mirror has no published content.

    Enabling monotonic project metadata is only allowed on a mirror that has
    never published anything, so no project can be publicly visible without a
    watermark.  Bandersnatch's own scaffolding (status, lock, generation,
    todo, the immutable artifact registry, monotonic bookkeeping and empty
    web directories) is ignored: an interrupted first run that has not
    published any project yet is still considered empty.
    """
    directory = config.get("mirror", "directory", fallback="")
    if not directory:
        return False
    path = Path(directory)
    if not path.exists():
        return True

    allowed_root = {
        ".lock",
        "generation",
        "status",
        "todo",
        "web",
        REGISTRY_FILENAME,
        LEDGER_FILENAME,
        BOOKKEEPING_DIRNAME,
    }
    for entry in path.iterdir():
        if entry.name not in allowed_root:
            return False

    web = path / "web"
    if not web.exists():
        return True
    if not web.is_dir():
        return False
    for entry in web.iterdir():
        if entry.name in {"last-modified", "local-stats"}:
            continue
        if entry.name in {"packages", "json", "pypi"}:
            if entry.is_dir() and not any(entry.iterdir()):
                continue
            return False
        if entry.name == "simple":
            if not entry.is_dir():
                return False
            for simple_entry in entry.iterdir():
                # The global index files are scaffolding; project directories
                # (or an index-only mirror's subfolders) mean content exists.
                if simple_entry.name in {
                    "index.html",
                    "index.v1_html",
                    "index.v1_json",
                }:
                    continue
                return False
            continue
        return False
    return True


def monotonic_can_start(config: ConfigParser) -> bool:
    """Whether a mirror/sync may run with monotonic project metadata enabled.

    A fresh mirror must be empty.  A mirror that already has a watermark
    ledger was started with the feature enabled and may be resumed even after
    an interrupted run left partially published projects behind.
    """
    directory = config.get("mirror", "directory", fallback="")
    if directory and (Path(directory) / LEDGER_FILENAME).exists():
        return True
    return monotonic_mirror_directory_is_empty(config)


def project_serial(metadata: Any) -> int:
    """Return the ``last_serial`` of an upstream metadata document.

    Only non-negative integers are valid.  Booleans are rejected even though
    they are integers in Python, and so are strings, floats and any other
    type.  Raises :class:`InvalidProjectSerial` with the reason when the
    serial is missing or invalid.
    """
    if not isinstance(metadata, dict) or "last_serial" not in metadata:
        raise InvalidProjectSerial("metadata has no last_serial")
    serial: Any = metadata["last_serial"]
    if isinstance(serial, bool) or not isinstance(serial, int):
        raise InvalidProjectSerial(
            f"last_serial {serial!r} is not a non-negative integer"
        )
    if serial < 0:
        raise InvalidProjectSerial(f"last_serial {serial!r} is negative")
    return int(serial)


def canonical_metadata(metadata: Any) -> str:
    """Return the canonical form of a metadata object for comparison.

    Key order and whitespace are insignificant; array order is significant.
    """
    return json.dumps(metadata, sort_keys=True, separators=(",", ":"))


def canonical_metadata_digest(metadata: Any) -> str:
    """Return the SHA-256 of the canonical form of a metadata object."""
    return hashlib.sha256(canonical_metadata(metadata).encode("utf-8")).hexdigest()


def content_sha256(content: str) -> str:
    """Return the SHA-256 of text about to be published, UTF-8 encoded."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProjectRecord:
    """The published generation of one project.

    ``serial`` is the watermark: the ``last_serial`` of the upstream metadata
    that was published.  ``metadata_sha256`` is the digest of the canonical
    form of that metadata.  ``files`` maps every public metadata file of the
    generation (mirror relative path) to the SHA-256 of its content.
    """

    serial: int
    metadata_sha256: str
    files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "serial": self.serial,
            "metadata_sha256": self.metadata_sha256,
            "files": dict(sorted(self.files.items())),
        }

    @classmethod
    def from_dict(cls, name: str, data: Any) -> "ProjectRecord":
        if not isinstance(data, dict):
            raise MonotonicError(f"Invalid project metadata record for {name}")
        try:
            serial = data["serial"]
            metadata_sha256 = str(data["metadata_sha256"])
            files = data.get("files", {})
        except KeyError as err:
            raise MonotonicError(
                f"Invalid project metadata record for {name}: missing {err}"
            ) from err
        if isinstance(serial, bool) or not isinstance(serial, int) or serial < 0:
            raise MonotonicError(
                f"Invalid project metadata record for {name}: bad serial {serial!r}"
            )
        if not isinstance(files, dict):
            raise MonotonicError(
                f"Invalid project metadata record for {name}: bad files"
            )
        return cls(
            serial=serial,
            metadata_sha256=metadata_sha256,
            files={str(path): str(digest) for path, digest in files.items()},
        )


class ProjectMetadataLedger:
    """Durable per-project watermarks of everything the mirror has published.

    Instances are cheap to create; the ledger file is read on construction
    and re-read from disk at every publish point and on demand by
    :meth:`reload`, so concurrent processes always compare against the latest
    published watermarks.  Writes are atomic.
    """

    def __init__(self, storage_backend: "Storage", mirror_base_path: "PATH_TYPES"):
        self.storage_backend = storage_backend
        self.mirror_base_path = storage_backend.PATH_BACKEND(str(mirror_base_path))
        self.path = self.mirror_base_path / LEDGER_FILENAME
        self.records: dict[str, ProjectRecord] = {}
        self._lock = threading.RLock()
        self._loaded = False
        self._exists = False
        self.load()

    # -- persistence -----------------------------------------------------

    @property
    def exists(self) -> bool:
        """Whether a ledger file has already been created for this mirror."""
        return self._exists or self.storage_backend.exists(self.path)

    def load(self) -> None:
        try:
            if not self.storage_backend.exists(self.path):
                self._loaded = True
                self._exists = False
                return
            contents = self.storage_backend.read_file(self.path, text=True)
        except FileNotFoundError:
            self._loaded = True
            self._exists = False
            return
        if not isinstance(contents, str):
            contents = contents.decode("utf-8")
        try:
            data = json.loads(contents) if contents.strip() else {}
        except json.JSONDecodeError as err:
            raise MonotonicError(
                f"Unable to parse project metadata ledger {self.path}: {err}"
            ) from err
        if not isinstance(data, dict):
            raise MonotonicError(f"Invalid project metadata ledger {self.path}")
        raw_records = data.get("projects", {})
        if not isinstance(raw_records, dict):
            raise MonotonicError(
                f"Invalid project metadata ledger {self.path}: bad projects"
            )
        records = {}
        for name, raw_record in raw_records.items():
            records[str(name)] = ProjectRecord.from_dict(str(name), raw_record)
        self.records = records
        self._loaded = True
        self._exists = True

    def reload(self) -> None:
        """Discard in-memory state and re-read the ledger from disk."""
        with self._lock:
            self.load()

    def _serialize(self) -> str:
        payload = {
            "version": LEDGER_VERSION,
            "projects": {
                name: record.to_dict() for name, record in sorted(self.records.items())
            },
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def save(self) -> None:
        """Atomically write the ledger to disk."""
        with self._lock:
            contents = self._serialize()
            with self.storage_backend.rewrite(
                self.path, mode="w", encoding="utf-8"
            ) as handle:
                handle.write(contents)
            self._exists = True
            self._loaded = True

    # -- lookups ---------------------------------------------------------

    def projects(self) -> dict[str, ProjectRecord]:
        """Return a copy of the current per-project records."""
        with self._lock:
            return dict(self.records)

    def published(self, name: str) -> ProjectRecord | None:
        """Return the record of the last published generation of ``name``."""
        with self._lock:
            return self.records.get(name)

    # -- watermark checks --------------------------------------------------

    @staticmethod
    def _check_against_record(
        record: ProjectRecord | None, serial: int, metadata_sha256: str
    ) -> str | None:
        """Compare a candidate generation against a published record.

        Returns a human readable rejection reason, or ``None`` when the
        candidate may be published (or is already published unchanged).
        """
        if record is None:
            return None
        if serial < record.serial:
            return (
                f"metadata serial {serial} is below the published "
                f"serial {record.serial}"
            )
        if serial == record.serial:
            if metadata_sha256 == record.metadata_sha256:
                return None
            return (
                f"metadata serial {serial} was already published with "
                "different content"
            )
        return None

    def check(self, name: str, serial: int, metadata_sha256: str) -> str | None:
        """Check a candidate generation against the in-memory watermark."""
        with self._lock:
            return self._check_against_record(
                self.records.get(name), serial, metadata_sha256
            )

    def is_unchanged(self, name: str, serial: int, metadata_sha256: str) -> bool:
        """Whether the candidate is exactly the already published generation."""
        with self._lock:
            record = self.records.get(name)
            return (
                record is not None
                and record.serial == serial
                and record.metadata_sha256 == metadata_sha256
            )

    # -- publishing --------------------------------------------------------

    def publish_lock_path(self) -> Path:
        """Return the path of the lock serialising generation switches."""
        return self.mirror_base_path / BOOKKEEPING_DIRNAME / PUBLISH_LOCK_FILENAME

    @contextlib.contextmanager
    def publish_lock(
        self, timeout: float = PUBLISH_LOCK_TIMEOUT
    ) -> Generator[None, None, None]:
        """Hold the mirror wide publish lock (in-process and on disk).

        The critical section of a generation switch - re-reading the ledger,
        comparing the watermark, switching the public files and saving the
        ledger - runs under this lock.  ``verify --check-project-serials``
        takes the same lock so it never observes a switch half way.
        """
        lock_path = self.publish_lock_path()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = filelock.FileLock(str(lock_path))
        with self._lock:
            with lock.acquire(timeout=timeout):
                yield

    @contextlib.contextmanager
    def try_publish_lock(
        self, timeout: float = PUBLISH_LOCK_TIMEOUT
    ) -> Generator[bool, None, None]:
        """Like :meth:`publish_lock` but yield ``False`` instead of raising
        :class:`filelock.Timeout` when the lock cannot be acquired in time,
        and when the lock file cannot be created at all (e.g. a read-only
        mirror inspected by ``verify --check-project-serials``)."""
        try:
            with self.publish_lock(timeout=timeout):
                yield True
        except (filelock.Timeout, OSError):
            yield False

    def publish(self, name: str, record: ProjectRecord) -> None:
        """Record a fully published generation and persist the ledger.

        Must be called with the publish lock held, after every public file of
        the generation has been switched.  Records a concurrent process wrote
        since our last reload are preserved.
        """
        with self._lock:
            # Fold in projects another process published since we reloaded.
            self._merge_from_disk()
            self.records[name] = record
            self.save()

    def _merge_from_disk(self) -> None:
        """Fold records another process wrote since we last loaded into memory."""
        try:
            if not self.storage_backend.exists(self.path):
                return
            contents = self.storage_backend.read_file(self.path, text=True)
        except FileNotFoundError:
            return
        if not isinstance(contents, str):
            contents = contents.decode("utf-8")
        if not contents.strip():
            return
        try:
            data = json.loads(contents)
        except json.JSONDecodeError:
            # A concurrent writer always replaces the file atomically, so this
            # only happens for a corrupt/missing ledger; ours stays usable.
            return
        raw_records = data.get("projects", {}) if isinstance(data, dict) else {}
        if not isinstance(raw_records, dict):
            return
        for name, raw_record in raw_records.items():
            try:
                record = ProjectRecord.from_dict(str(name), raw_record)
            except MonotonicError:
                continue
            existing = self.records.get(str(name))
            if existing is None or record.serial > existing.serial:
                self.records[str(name)] = record


def public_project_names(webdir: Path, hash_index: bool = False) -> set[str]:
    """Return the normalized names of all projects with public metadata.

    Looks at the three public entry points of a project: the Simple index
    directory, the ``web/json`` metadata file and the ``web/pypi`` JSON
    directory.  Temporary files created while a generation is being switched
    are hidden dotfiles and ignored.
    """
    names: set[str] = set()

    def visible(name: str) -> bool:
        return bool(name) and not name.startswith(".")

    json_dir = webdir / "json"
    if json_dir.is_dir():
        for entry in json_dir.iterdir():
            if entry.is_file() and visible(entry.name):
                names.add(entry.name)

    pypi_dir = webdir / "pypi"
    if pypi_dir.is_dir():
        for entry in pypi_dir.iterdir():
            if entry.is_dir() and visible(entry.name) and (entry / "json").is_file():
                names.add(entry.name)

    simple_dir = webdir / "simple"
    if simple_dir.is_dir():
        for entry in simple_dir.iterdir():
            if not entry.is_dir() or not visible(entry.name):
                continue
            if hash_index and len(entry.name) == 1:
                for sub_entry in entry.iterdir():
                    if sub_entry.is_dir() and visible(sub_entry.name):
                        names.add(sub_entry.name)
            else:
                names.add(entry.name)

    return names
