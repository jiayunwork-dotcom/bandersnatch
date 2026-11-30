"""Unit tests for the immutable artifact registry."""

import json
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.immutable import (
    ArtifactLink,
    ImmutableArtifactRegistry,
    ImmutableArtifactsError,
    href_for_relative_path,
    link_relative_path,
)
from bandersnatch.storage import Storage
from bandersnatch_storage_plugins.filesystem import FilesystemStorage


class FakeStorage(Storage):
    """In-memory storage backend supporting just what the registry needs."""

    name = "fake"
    PATH_BACKEND = Path

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def exists(self, path: Any) -> bool:
        return str(path) in self.files

    def read_file(  # type: ignore[override]
        self, path: Any, text: bool = True, **kw: Any
    ) -> Any:
        key = str(path)
        if key not in self.files:
            raise FileNotFoundError(key)
        data = self.files[key]
        return data.decode() if text else data

    def rewrite(self, filepath: Any, mode: str = "w", **kw: Any) -> Any:
        storage = self

        class _Ctx:
            def __enter__(self) -> "_Ctx":
                self._chunks: list[str] = []
                return self

            def __exit__(self, *args: Any) -> None:
                if args[0] is None:
                    storage.files[str(filepath)] = "".join(self._chunks).encode()

            def write(self, data: str) -> None:
                self._chunks.append(data)

        return _Ctx()


def _entry(sha: str, filename: str = "pkg.tar.gz", url: str = "https://u/pkg") -> Any:
    return ArtifactLink(
        relative_path=link_relative_path(sha, filename),
        url=url,
        sha256=sha,
        filename=filename,
        project="pkg",
    )


def test_href() -> None:
    sha = "a" * 64
    assert href_for_relative_path(link_relative_path(sha, "x.whl")) == (
        f"/packages/aa/aa/{sha}/x.whl"
    )
    with pytest.raises(ValueError):
        href_for_relative_path("foo/bar")


def test_commit_and_reload_roundtrip() -> None:
    storage = FakeStorage()
    registry = ImmutableArtifactRegistry(storage, "/mirror")
    entry = _entry("a" * 64)
    registry.commit([entry])
    assert storage.exists("/mirror/immutable-artifacts.json")

    reloaded = ImmutableArtifactRegistry(storage, "/mirror")
    assert reloaded.entries() == [entry]
    assert reloaded.find("https://u/pkg", "a" * 64) == entry


def test_same_url_digest_reuses_entry() -> None:
    storage = FakeStorage()
    registry = ImmutableArtifactRegistry(storage, "/m")
    entry = _entry("b" * 64)
    registry.commit([entry])
    again = registry.get_or_create(entry.url, entry.sha256, entry.filename)
    assert again is entry


def test_commit_merges_concurrent_writer() -> None:
    storage = FakeStorage()
    writer_a = ImmutableArtifactRegistry(storage, "/m")
    writer_b = ImmutableArtifactRegistry(storage, "/m")

    entry_a = _entry("a" * 64, url="https://u/a")
    entry_b = _entry("b" * 64, url="https://u/b")
    writer_a.commit([entry_a])
    # writer_b still has the registry as loaded before writer_a wrote.
    writer_b.commit([entry_b])

    final = ImmutableArtifactRegistry(storage, "/m")
    paths = {e.relative_path for e in final.entries()}
    assert entry_a.relative_path in paths
    assert entry_b.relative_path in paths


def test_corrupt_registry_raises() -> None:
    storage = FakeStorage()
    storage.files["/m/immutable-artifacts.json"] = b"{not json"
    with pytest.raises(ImmutableArtifactsError):
        ImmutableArtifactRegistry(storage, "/m")


def test_filesystem_roundtrip(tmp_path: Path) -> None:
    config = __import__("configparser").ConfigParser()
    config.add_section("mirror")
    config["mirror"]["directory"] = str(tmp_path)
    config["mirror"]["workers"] = "1"
    storage = FilesystemStorage(config=config)
    registry = ImmutableArtifactRegistry(storage, tmp_path)
    entry = _entry("c" * 64)
    registry.commit([entry])

    data = json.loads((tmp_path / "immutable-artifacts.json").read_text())
    assert data["links"][entry.relative_path]["sha256"] == "c" * 64
    assert ImmutableArtifactRegistry(storage, tmp_path).entries() == [entry]
