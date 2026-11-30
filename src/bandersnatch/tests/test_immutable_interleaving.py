"""Tests for the failure/interleaving guarantees of immutable-artifact-urls.

These cover the two safety properties that cannot be checked by looking at a
finished mirror:

* a single index page is only ever a complete old page or a complete new page;
* a repair of an old link can interleave with a sync publishing a new version
  without ever exposing unverified content or writing new content under an old
  link.
"""

import asyncio
import hashlib
import importlib
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.immutable import link_relative_path
from bandersnatch.tests.test_immutable_mirror import (
    ArtifactMaster,
    _add_project,
    make_mirror,
    read_html_links,
)


def _release(url: str, filename: str, data: bytes) -> dict[str, Any]:
    return {
        "url": url,
        "filename": filename,
        "digests": {
            "md5": hashlib.md5(data).hexdigest(),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
        "size": len(data),
        "upload_time_iso_8601": "2020-01-01T00:00:00.000000Z",
        "yanked": False,
    }


@pytest.mark.asyncio
async def test_interrupted_write_leaves_complete_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash while writing a page leaves the previous complete page intact."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"old")
    await mirror.synchronize()
    page_path = mirror.webdir / "simple" / "demo" / "index.html"
    old_page = page_path.read_text()

    # Add a second version so the freshly generated page differs.
    master.add_file(
        "https://files.example.com/packages/some/path/demo-2.0.tar.gz", b"new"
    )
    new_release = _release(
        "https://files.example.com/packages/some/path/demo-2.0.tar.gz",
        "demo-2.0.tar.gz",
        b"new",
    )
    master.metadata["demo"]["releases"]["2.0"] = [new_release]

    # Simulate the process dying part-way through writing the index page.
    filesystem = importlib.import_module("bandersnatch_storage_plugins.filesystem")

    class Boom(Exception):
        pass

    original_move = filesystem.FilesystemStorage.move_file

    def exploding_move(self: Any, source: Any, dest: Any) -> None:
        if str(dest).endswith("index.html"):
            raise Boom("simulated process death")
        original_move(self, source, dest)

    monkeypatch.setattr(filesystem.FilesystemStorage, "move_file", exploding_move)

    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert mirror.errors

    # The published page is still the complete old page.
    assert page_path.read_text() == old_page


@pytest.mark.asyncio
async def test_repair_old_link_does_not_break_new_version_sync(
    tmp_path: Path,
) -> None:
    """A pending repair of an old link does not stop new versions publishing."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    old = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"old", url=url)
    await mirror.synchronize()
    old_sha = old["digests"]["sha256"]
    old_local = tmp_path / link_relative_path(old_sha, "demo-1.0.tar.gz")
    old_content = old_local.read_bytes()

    # New release at the same URL.
    master.add_file(url, b"new")
    new_release = _release(url, "demo-1.0.tar.gz", b"new")
    master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": 7777,
        "releases": {"1.0": [new_release]},
    }
    old_local.unlink()

    # Simulate a verify repair that downloads slow, mismatching content for the
    # old link while a sync runs concurrently.
    master_requests_done = asyncio.Event()

    original_fetch = master.url_fetch

    async def slow_fetch(
        url_: str, path: Path, executor: Any = None, **kw: Any
    ) -> None:
        await master_requests_done.wait()
        await original_fetch(url_, path, executor)

    master.url_fetch = slow_fetch  # type: ignore[method-assign,assignment]

    from bandersnatch.verify import verify_immutable_link

    assert mirror.immutable_registry is not None
    link = mirror.immutable_registry.find(url, old_sha)
    assert link is not None

    import concurrent.futures

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    repair = asyncio.create_task(
        verify_immutable_link(master, link, tmp_path, executor, dry_run=False)
    )
    await asyncio.sleep(0)
    assert not repair.done()

    # While the repair waits on the upstream, the sync publishes the new version.
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert not mirror.errors
    new_sha = new_release["digests"]["sha256"]
    new_local = tmp_path / link_relative_path(new_sha, "demo-1.0.tar.gz")
    assert new_local.read_bytes() == b"new"
    # The old link must still not contain the new content.
    assert not old_local.exists() or old_local.read_bytes() == old_content

    # Let the repair finish; it must reject the new content for the old link.
    master_requests_done.set()
    repaired = await repair
    assert repaired is False
    assert not old_local.exists()
    executor.shutdown()


@pytest.mark.asyncio
async def test_new_content_never_written_under_old_link(
    tmp_path: Path,
) -> None:
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    old = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", url=url)
    await mirror.synchronize()
    old_sha = old["digests"]["sha256"]
    old_local = tmp_path / link_relative_path(old_sha, "demo-1.0.tar.gz")
    assert old_local.read_bytes() == b"v1"

    # Upstream replaces the URL with different content. Syncing must create a
    # second link; it must not overwrite the old link's file.
    master.add_file(url, b"v2")
    new_release = _release(url, "demo-1.0.tar.gz", b"v2")
    master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": 999,
        "releases": {"1.0": [new_release]},
    }
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert not mirror.errors

    assert old_local.read_bytes() == b"v1"
    new_sha = new_release["digests"]["sha256"]
    new_local = tmp_path / link_relative_path(new_sha, "demo-1.0.tar.gz")
    assert new_local.read_bytes() == b"v2"
    assert new_local != old_local
    assert read_html_links(mirror, "demo") == [
        f"/packages/{new_sha[:2]}/{new_sha[2:4]}/{new_sha}/demo-1.0.tar.gz"
    ]


@pytest.mark.asyncio
async def test_registry_written_before_index_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If writing the index page fails, the link is still registered forever."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"data")
    sha = release["digests"]["sha256"]

    original = mirror.sync_simple_pages

    def exploding_sync(package: Any) -> None:
        raise OSError("simulated crash before publishing the page")

    mirror.sync_simple_pages = exploding_sync  # type: ignore[method-assign]
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert mirror.errors
    mirror.sync_simple_pages = original  # type: ignore[method-assign]

    # The page was never published, but the link is recorded ahead of it. A
    # link that was never publicly listed is still tracked, which is the
    # conservative choice: it can only be verified, never quietly dropped.
    from bandersnatch.immutable import ImmutableArtifactRegistry

    registry = ImmutableArtifactRegistry(mirror.storage_backend, mirror.homedir)
    assert registry.find(release["url"], sha) is not None
