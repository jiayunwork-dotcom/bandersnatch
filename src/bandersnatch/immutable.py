"""Persistent state for immutable artifact URLs.

When ``immutable-artifact-urls`` is enabled every mirrored release file is
addressed by the SHA-256 digest it was first published with.  A download link
therefore never changes meaning: re-publishing the same upstream URL with the
same digest reuses the existing link, while a different digest gets a brand new
link and the old link (plus its original digest) is retained forever.

The registry is the durable record of every link that has ever been listed by a
published Simple API page.  It lets ``bandersnatch verify`` check artifacts
which are no longer referenced by the current index, and it remembers the
upstream URL and first-published digest needed to repair a missing or corrupt
file.

The module has no dependency on the mirror itself so that both ``mirror`` and
``verify`` can use it.
"""

from __future__ import annotations

import json
import logging
import threading
from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config.exceptions import ConfigError

if TYPE_CHECKING:  # pragma: no cover
    from .storage import PATH_TYPES, Storage

logger = logging.getLogger(__name__)

#: File name of the registry inside the mirror directory.
REGISTRY_FILENAME = "immutable-artifacts.json"

REGISTRY_VERSION = 1

#: Prefix of every link created by the immutable artifact feature.
PACKAGES_PREFIX = "web/packages/"


class ImmutableArtifactsError(ConfigError):
    """Base error for the immutable artifact URL feature."""


class ImmutableArtifactsConfigError(ImmutableArtifactsError):
    """The configuration is incompatible with immutable artifact URLs."""


#: ``verify`` flags that are incompatible with immutable artifact URLs.
INCOMPATIBLE_VERIFY_FLAGS = ("delete", "json_update")


def immutable_artifacts_enabled(config: ConfigParser, fallback: bool = False) -> bool:
    """Return whether ``immutable-artifact-urls`` is enabled in ``[mirror]``."""
    try:
        return config.getboolean("mirror", "immutable-artifact-urls", fallback=fallback)
    except (ValueError, TypeError):
        return fallback


def validate_immutable_artifacts_config(config: ConfigParser) -> None:
    """Raise :class:`ImmutableArtifactsConfigError` for an unsupported setup.

    Immutable artifact URLs only make sense with a complete, digest addressed
    mirror layout, so a small set of options is mandatory when the feature is
    enabled.  Callers are expected to treat this as a configuration error and
    leave the mirror contents untouched.
    """
    if not immutable_artifacts_enabled(config):
        return

    def get(option: str) -> str:
        return (config.get("mirror", option, fallback="") or "").strip()

    problems: list[str] = []

    storage_backend = get("storage-backend") or "filesystem"
    if storage_backend != "filesystem":
        problems.append(
            f"storage-backend must be 'filesystem', not {storage_backend!r}"
        )

    simple_format = get("simple-format") or "ALL"
    if simple_format.upper() != "ALL":
        problems.append(f"simple-format must be 'ALL', not {simple_format!r}")

    digest_name = get("digest_name") or "sha256"
    if digest_name.lower() != "sha256":
        problems.append(f"digest_name must be 'sha256', not {digest_name!r}")

    release_files = config.getboolean("mirror", "release-files", fallback=True)
    if not release_files:
        problems.append("release-files must be true")

    root_uri = get("root_uri")
    if root_uri:
        problems.append("root_uri must be empty")

    if problems:
        raise ImmutableArtifactsConfigError(
            "immutable-artifact-urls requires a compatible [mirror] "
            "configuration: " + "; ".join(problems)
        )


def verify_flags_conflict(args: Any) -> bool:
    """Return whether the verify CLI flags are incompatible with the feature."""
    return any(bool(getattr(args, flag, False)) for flag in INCOMPATIBLE_VERIFY_FLAGS)


def mirror_directory_is_empty(config: ConfigParser) -> bool:
    """Return whether the configured mirror has no existing content.

    Enabling immutable artifact URLs is only allowed on a mirror that has never
    mirrored anything, so that pre-existing non-digest addressed links cannot be
    mistaken for immutable ones. Bandersnatch's own scaffolding (status, lock,
    generation, todo, empty web directories and the global index file) is
    ignored: an interrupted first run that has not published any package yet is
    still considered empty.
    """
    directory = config.get("mirror", "directory", fallback="")
    if not directory:
        return False
    path = Path(directory)
    if not path.exists():
        return True

    allowed_root = {".lock", "generation", "status", "todo", "web"}
    for entry in path.iterdir():
        if entry.name not in allowed_root:
            return False
        if entry.is_file() and entry.name != "web":
            continue

    web = path / "web"
    if not web.exists():
        return True
    for entry in web.iterdir():
        if entry.name in {"last-modified", "local-stats"}:
            continue
        if entry.name in {"packages", "json"}:
            if any(entry.iterdir()):
                return False
            continue
        if entry.name == "simple":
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


def mirror_can_start(config: ConfigParser) -> bool:
    """Whether a mirror/sync may run with immutable artifact URLs enabled.

    A fresh mirror must be empty. A mirror that already has a registry was
    started with the feature enabled and may be resumed even after an
    interrupted run left partially downloaded artifacts behind.
    """
    directory = config.get("mirror", "directory", fallback="")
    if directory and (Path(directory) / REGISTRY_FILENAME).exists():
        return True
    return mirror_directory_is_empty(config)


def link_relative_path(sha256: str, filename: str) -> str:
    """Return the mirror relative path used for a digest addressed artifact.

    The path is a pure function of the digest and file name, which is what
    makes re-publishing the same ``(url, digest)`` pair reuse the same link.
    Only the final path component keeps the original file name.
    """
    # Only retain the final path segment: the last segment of the link must be
    # the original file name no matter what the upstream URL looked like.
    safe_filename = filename.rsplit("/", 1)[-1]
    return f"{PACKAGES_PREFIX}{sha256[:2]}/{sha256[2:4]}/{sha256}/{safe_filename}"


def href_for_relative_path(relative_path: str) -> str:
    """Return the Simple API URL path for a mirror relative path."""
    if not relative_path.startswith(PACKAGES_PREFIX):
        raise ValueError(f"Not an immutable artifact path: {relative_path}")
    return "/" + relative_path[len("web/") :]


@dataclass(frozen=True)
class ArtifactLink:
    """A single published immutable artifact link."""

    relative_path: str
    url: str
    sha256: str
    filename: str
    project: str = ""

    @property
    def href(self) -> str:
        return href_for_relative_path(self.relative_path)

    def to_dict(self) -> dict[str, str]:
        return {
            "url": self.url,
            "sha256": self.sha256,
            "filename": self.filename,
            "project": self.project,
        }

    @classmethod
    def from_dict(cls, relative_path: str, data: Any) -> "ArtifactLink":
        if not isinstance(data, dict):
            raise ImmutableArtifactsError(
                f"Invalid immutable artifact entry for {relative_path}"
            )
        try:
            url = str(data["url"])
            sha256 = str(data["sha256"])
            filename = str(data["filename"])
        except KeyError as err:
            raise ImmutableArtifactsError(
                f"Invalid immutable artifact entry for {relative_path}: missing {err}"
            ) from err
        return cls(
            relative_path=relative_path,
            url=url,
            sha256=sha256,
            filename=filename,
            project=str(data.get("project", "")),
        )


class ImmutableArtifactRegistry:
    """Durable set of all artifact links ever published by the mirror.

    Instances are cheap to create; the registry file is read once on
    construction and written atomically by :meth:`save` / :meth:`commit`.
    """

    def __init__(self, storage_backend: "Storage", mirror_base_path: "PATH_TYPES"):
        self.storage_backend = storage_backend
        self.mirror_base_path = storage_backend.PATH_BACKEND(str(mirror_base_path))
        self.path = self.mirror_base_path / REGISTRY_FILENAME
        self.links: dict[str, ArtifactLink] = {}
        self._by_url_digest: dict[tuple[str, str], ArtifactLink] = {}
        self._lock = threading.RLock()
        self._loaded = False
        self._exists = False
        self.load()

    # -- persistence -----------------------------------------------------

    @property
    def exists(self) -> bool:
        """Whether a registry file has already been created for this mirror."""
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
            raise ImmutableArtifactsError(
                f"Unable to parse immutable artifact registry {self.path}: {err}"
            ) from err
        if not isinstance(data, dict):
            raise ImmutableArtifactsError(
                f"Invalid immutable artifact registry {self.path}"
            )
        raw_links = data.get("links", {})
        if not isinstance(raw_links, dict):
            raise ImmutableArtifactsError(
                f"Invalid immutable artifact registry {self.path}: bad links"
            )
        links = {}
        for relative_path, raw_entry in raw_links.items():
            entry = ArtifactLink.from_dict(str(relative_path), raw_entry)
            try:
                href_for_relative_path(entry.relative_path)
            except ValueError as err:
                raise ImmutableArtifactsError(
                    f"Invalid immutable artifact path {relative_path}"
                ) from err
            links[entry.relative_path] = entry
        self.links = links
        self._rebuild_index()
        self._loaded = True
        self._exists = True

    def _rebuild_index(self) -> None:
        index: dict[tuple[str, str], ArtifactLink] = {}
        for entry in self.links.values():
            key = (entry.url, entry.sha256)
            index.setdefault(key, entry)
        self._by_url_digest = index

    def _serialize(self) -> str:
        payload = {
            "version": REGISTRY_VERSION,
            "links": {
                relative_path: entry.to_dict()
                for relative_path, entry in sorted(self.links.items())
            },
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def save(self) -> None:
        """Atomically write the registry to disk."""
        with self._lock:
            contents = self._serialize()
            with self.storage_backend.rewrite(
                self.path, mode="w", encoding="utf-8"
            ) as handle:
                handle.write(contents)
            self._exists = True
            self._loaded = True

    def _merge_from_disk(self) -> None:
        """Fold entries another process wrote since we last loaded into memory."""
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
            # only happens for a corrupt/missing registry; ours stays usable.
            return
        raw_links = data.get("links", {}) if isinstance(data, dict) else {}
        if not isinstance(raw_links, dict):
            return
        for relative_path, raw_entry in raw_links.items():
            if relative_path in self.links:
                continue
            try:
                entry = ArtifactLink.from_dict(str(relative_path), raw_entry)
                href_for_relative_path(entry.relative_path)
            except (ImmutableArtifactsError, ValueError):
                continue
            self.links[entry.relative_path] = entry
            self._by_url_digest.setdefault((entry.url, entry.sha256), entry)

    # -- lookups ---------------------------------------------------------

    def entries(self) -> list[ArtifactLink]:
        with self._lock:
            return [self.links[key] for key in sorted(self.links)]

    def find(self, url: str, sha256: str) -> ArtifactLink | None:
        """Return the link previously published for ``(url, sha256)``."""
        with self._lock:
            return self._by_url_digest.get((url, sha256))

    def lookup_path(self, relative_path: str) -> ArtifactLink | None:
        with self._lock:
            return self.links.get(relative_path)

    def get_or_create(
        self, url: str, sha256: str, filename: str, project: str = ""
    ) -> ArtifactLink:
        """Return the link for ``(url, sha256)``, computing a new one if needed.

        The returned link is not persisted until :meth:`commit` is called.
        """
        with self._lock:
            existing = self._by_url_digest.get((url, sha256))
            if existing is not None:
                return existing
            relative_path = link_relative_path(sha256, filename)
            existing = self.links.get(relative_path)
            if existing is not None:
                return existing
            return ArtifactLink(
                relative_path=relative_path,
                url=url,
                sha256=sha256,
                filename=filename,
                project=project,
            )

    def commit(self, entries: list[ArtifactLink]) -> None:
        """Persist new links before the index page that lists them is written."""
        if not entries:
            return
        with self._lock:
            # Include links another process may have published since we loaded.
            self._merge_from_disk()
            changed = False
            for entry in entries:
                existing = self.links.get(entry.relative_path)
                if existing is None:
                    # A digest addressed path is unique to the content, so an
                    # existing file at this path must have the same digest.
                    self.links[entry.relative_path] = entry
                    existing = entry
                    changed = True
                self._by_url_digest.setdefault((entry.url, entry.sha256), existing)
            if changed or not self.exists:
                self.save()
