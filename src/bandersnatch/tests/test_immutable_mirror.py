"""Tests for immutable-artifact-urls mirroring behaviour.

The tests drive the real mirror code path with a fake ``Master`` that serves
release file contents, so links, digests, index pages, the registry and
verification are all exercised together.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.immutable import (
    ImmutableArtifactRegistry,
    link_relative_path,
)
from bandersnatch.master import Master
from bandersnatch.mirror import BandersnatchMirror


class FakeContent:
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def read(self, size: int = -1) -> bytes:
        chunk, self._data = self._data, b""
        return chunk


class FakeResponse:
    def __init__(self, data: bytes) -> None:
        self.content = FakeContent(data)

    async def __aenter__(self) -> "FakeResponse":
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass


class ArtifactMaster(Master):
    """A Master that serves known artifact URLs and package metadata."""

    def __init__(self) -> None:
        super().__init__("https://pypi.example.com")
        self.files: dict[str, bytes] = {}
        self.metadata: dict[str, dict] = {}
        self.requests: list[str] = []

    def add_file(self, url: str, data: bytes) -> str:
        self.files[url] = data
        return hashlib.sha256(data).hexdigest()

    def get(self, path: str, required_serial: int | None, **kw: Any) -> Any:
        if not path.startswith(("https://", "http://")):
            path = self.url + path
        self.requests.append(path)
        data = self.files[path]
        response = FakeResponse(data)

        class _Gen:
            async def asend(self, _: Any) -> FakeResponse:
                return response

        return _Gen()

    async def get_package_metadata(self, package_name: str, serial: int = 0) -> Any:
        return self.metadata[package_name]

    async def url_fetch(
        self, url: str, file_path: Path, executor: Any = None, chunk_size: int = 65536
    ) -> None:
        self.requests.append(url)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(self.files[url])

    async def all_packages(self) -> dict[str, int]:
        return {name: 1 for name in self.metadata}

    async def changed_packages(self, last_serial: int) -> dict[str, int]:
        return {name: 1 for name in self.metadata}


def _release(
    url: str, filename: str, data: bytes, *, size: int | None = None
) -> dict[str, Any]:
    sha256 = hashlib.sha256(data).hexdigest()
    return {
        "url": url,
        "filename": filename,
        "digests": {"md5": hashlib.md5(data).hexdigest(), "sha256": sha256},
        "size": len(data) if size is None else size,
        "upload_time_iso_8601": "2020-01-01T00:00:00.000000Z",
        "requires_python": ">=3.6",
        "yanked": False,
    }


def _project(name: str, releases: dict[str, list[dict]]) -> dict[str, Any]:
    return {
        "info": {"name": name, "version": "1.0"},
        "last_serial": 1234,
        "releases": releases,
    }


def _add_project(
    master: ArtifactMaster,
    name: str,
    version: str,
    filename: str,
    data: bytes,
    *,
    url: str | None = None,
) -> dict[str, Any]:
    url = url or f"https://files.example.com/packages/some/path/{filename}"
    master.add_file(url, data)
    release = _release(url, filename, data)
    master.metadata[name] = _project(name, {version: [release]})
    return release


@pytest.fixture
def artifact_master() -> ArtifactMaster:
    return ArtifactMaster()


def make_mirror(
    tmp_path: Path, master: ArtifactMaster, **kwargs: Any
) -> BandersnatchMirror:
    defaults: dict[str, Any] = dict(
        immutable_artifact_urls=True,
        json_save=True,
        digest_name="sha256",
        simple_format="ALL",
        root_uri=None,
    )
    defaults.update(kwargs)
    return BandersnatchMirror(tmp_path, master, **defaults)


def read_html_links(mirror: BandersnatchMirror, package: str) -> list[str]:
    page = mirror.simple_directory(_pkg(package)) / "index.html"
    return [
        line.split('href="', 1)[1].split("#", 1)[0]
        for line in page.read_text().splitlines()
        if 'href="' in line
    ]


def read_json_links(mirror: BandersnatchMirror, package: str) -> list[str]:
    page = mirror.simple_directory(_pkg(package)) / "index.v1_json"
    data = json.loads(page.read_text())
    return [entry["url"] for entry in data["files"]]


def _pkg(name: str) -> Any:
    from bandersnatch.package import Package

    return Package(name)


@pytest.mark.asyncio
async def test_links_are_digest_addressed_and_stable(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    release = _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"demo!")
    sha = release["digests"]["sha256"]

    await mirror.synchronize()

    html_links = read_html_links(mirror, "demo")
    json_links = read_json_links(mirror, "demo")
    expected = f"/packages/{sha[:2]}/{sha[2:4]}/{sha}/demo-1.0.tar.gz"
    assert html_links == [expected]
    assert json_links == [expected]

    # The link resolves below web/packages and keeps the original name.
    local = tmp_path / "web" / expected.lstrip("/")
    assert local.read_bytes() == b"demo!"
    assert local.relative_to(tmp_path).as_posix().startswith("web/packages/")

    # Both index formats refer to the same local file.
    assert html_links[0] == json_links[0]

    # The registry recorded the link and its original digest.
    registry = ImmutableArtifactRegistry(mirror.storage_backend, mirror.homedir)
    assert registry.find(release["url"], sha) is not None


@pytest.mark.asyncio
async def test_same_url_and_digest_reuses_link(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    release = _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"demo!")
    await mirror.synchronize()
    first_links = read_html_links(mirror, "demo")
    registry_path = tmp_path / "immutable-artifacts.json"
    first_registry = registry_path.read_text()

    # Re-sync: the exact same upstream URL and digest.
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert read_html_links(mirror, "demo") == first_links
    assert registry_path.read_text() == first_registry
    assert release["url"] in artifact_master.files


@pytest.mark.asyncio
async def test_changed_digest_gets_new_link_and_keeps_old(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    old_release = _add_project(
        artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"old", url=url
    )
    await mirror.synchronize()
    old_link = read_html_links(mirror, "demo")[0]
    old_sha = old_release["digests"]["sha256"]
    assert (
        old_link == f"/packages/{old_sha[:2]}/{old_sha[2:4]}/{old_sha}/demo-1.0.tar.gz"
    )
    old_local = tmp_path / "web" / old_link.lstrip("/")
    assert old_local.read_bytes() == b"old"

    # Upstream replaces the file behind the same URL with different content.
    new_data = b"new content"
    artifact_master.add_file(url, new_data)
    new_release = _release(url, "demo-1.0.tar.gz", new_data)
    artifact_master.metadata["demo"] = _project("demo", {"1.0": [new_release]})
    new_sha = new_release["digests"]["sha256"]

    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    new_link = read_html_links(mirror, "demo")[0]
    assert (
        new_link == f"/packages/{new_sha[:2]}/{new_sha[2:4]}/{new_sha}/demo-1.0.tar.gz"
    )
    assert new_link != old_link

    # The old link and its original content survive, and so does its digest.
    assert old_local.read_bytes() == b"old"
    registry = ImmutableArtifactRegistry(mirror.storage_backend, mirror.homedir)
    assert registry.find(url, old_sha) is not None
    assert registry.find(url, new_sha) is not None

    # Re-read from disk: the registry survives a restart.
    reloaded = ImmutableArtifactRegistry(mirror.storage_backend, mirror.homedir)
    assert reloaded.find(url, old_sha) is not None
    assert reloaded.find(url, new_sha) is not None


@pytest.mark.asyncio
async def test_failed_download_keeps_previous_index(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"good")
    await mirror.synchronize()
    old_page = (mirror.webdir / "simple" / "demo" / "index.html").read_text()
    old_json = (mirror.webdir / "simple" / "demo" / "index.v1_json").read_text()

    # Upstream now advertises a file whose content does not match its digest.
    url = "https://files.example.com/packages/some/path/demo-1.1.tar.gz"
    sha = "0" * 64
    artifact_master.metadata["demo"] = _project(
        "demo",
        {
            "1.1": [
                {
                    "url": url,
                    "filename": "demo-1.1.tar.gz",
                    "digests": {"md5": "0" * 32, "sha256": sha},
                    "size": 5,
                    "upload_time_iso_8601": "2020-01-01T00:00:00.000000Z",
                    "yanked": False,
                }
            ]
        },
    )
    artifact_master.add_file(url, b"wrong")

    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert mirror.errors
    assert (mirror.webdir / "simple" / "demo" / "index.html").read_text() == old_page
    assert (mirror.webdir / "simple" / "demo" / "index.v1_json").read_text() == old_json


@pytest.mark.asyncio
async def test_digest_verified_before_index_with_stat_compare(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    """stat compare must not let corrupt local files be published."""
    mirror = make_mirror(tmp_path, artifact_master, compare_method="stat")
    release = _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"data!")
    await mirror.synchronize()
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")

    # Corrupt the file but keep its size and mtime so stat would accept it.
    stat = local.stat()
    local.write_bytes(b"DATA!")
    import os

    os.utime(local, (stat.st_atime, stat.st_mtime))

    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert not mirror.errors
    assert local.read_bytes() == b"data!"


@pytest.mark.asyncio
async def test_deleted_release_is_still_verified(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    """A link once published stays in the registry when dropped upstream."""
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1")
    await mirror.synchronize()

    # Upstream removes the release entirely.
    artifact_master.metadata["demo"] = _project("demo", {})
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    registry = ImmutableArtifactRegistry(mirror.storage_backend, mirror.homedir)
    assert len(registry.entries()) == 1
    local = tmp_path / registry.entries()[0].relative_path
    assert local.exists()
