"""Tests for ``bandersnatch verify`` with immutable-artifact-urls."""

import argparse
from configparser import ConfigParser
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.immutable import link_relative_path
from bandersnatch.tests.test_immutable_mirror import (
    ArtifactMaster,
    _add_project,
    make_mirror,
)
from bandersnatch.verify import immutable_metadata_verify


def _args(**overrides: Any) -> argparse.Namespace:
    values = dict(
        delete=False,
        dry_run=False,
        json_update=False,
        workers=2,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _config(tmp_path: Path, **overrides: Any) -> ConfigParser:
    values = {
        "directory": str(tmp_path),
        "master": "https://pypi.example.com",
        "storage-backend": "filesystem",
        "simple-format": "ALL",
        "digest_name": "sha256",
        "release-files": "true",
        "root_uri": "",
        "immutable-artifact-urls": "true",
        "workers": "1",
        "timeout": "10",
        "global-timeout": "1800",
        "verifiers": "2",
    }
    values.update(overrides)
    config = ConfigParser()
    config.add_section("mirror")
    for key, value in values.items():
        config["mirror"][key] = str(value)
    return config


async def _mirror_with_one_link(
    tmp_path: Path, master: ArtifactMaster
) -> tuple[Any, dict]:
    mirror = make_mirror(tmp_path, master)
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"content")
    await mirror.synchronize()
    assert not mirror.errors
    return mirror, release


@pytest.mark.asyncio
async def test_verify_all_published_links(tmp_path: Path) -> None:
    master = ArtifactMaster()
    await _mirror_with_one_link(tmp_path, master)

    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0


@pytest.mark.asyncio
async def test_verify_missing_file_is_refetched(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror, release = await _mirror_with_one_link(tmp_path, master)
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.unlink()

    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0
    assert local.read_bytes() == b"content"


@pytest.mark.asyncio
async def test_verify_corrupt_file_is_refetched(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror, release = await _mirror_with_one_link(tmp_path, master)
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.write_bytes(b"corrupt")

    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0
    assert local.read_bytes() == b"content"


@pytest.mark.asyncio
async def test_verify_wrong_upstream_content_fails_with_1(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror, release = await _mirror_with_one_link(tmp_path, master)
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.unlink()
    # Upstream now serves different content at the published URL.
    master.add_file(release["url"], b"different content")

    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 1
    # Content that does not match the first published digest is not left behind.
    assert not local.exists()


@pytest.mark.asyncio
async def test_verify_continues_after_unrepairable_file(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    ok_release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"ok")
    bad_release = _add_project(
        master, "other", "2.0", "other-2.0.tar.gz", b"other content"
    )
    await mirror.synchronize()
    assert not mirror.errors

    bad_local = tmp_path / link_relative_path(
        bad_release["digests"]["sha256"], "other-2.0.tar.gz"
    )
    bad_local.unlink()
    master.add_file(bad_release["url"], b"tampered")

    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 1

    # The healthy link was still checked; the bad one was not accepted.
    good_local = tmp_path / link_relative_path(
        ok_release["digests"]["sha256"], "demo-1.0.tar.gz"
    )
    assert good_local.read_bytes() == b"ok"
    assert not bad_local.exists()


@pytest.mark.asyncio
async def test_verify_dry_run_does_not_write(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror, release = await _mirror_with_one_link(tmp_path, master)
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.unlink()

    config = _config(tmp_path)
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        # Repairable, so a real run would exit 0; dry run must not write.
        assert await immutable_metadata_verify(config, _args(dry_run=True)) == 0
    after = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    assert before == after
    assert not local.exists()


@pytest.mark.asyncio
async def test_verify_dry_run_reports_unrepairable(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror, release = await _mirror_with_one_link(tmp_path, master)
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.unlink()
    master.add_file(release["url"], b"tampered")

    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args(dry_run=True)) == 1
    assert not local.exists()


@pytest.mark.asyncio
async def test_verify_dry_run_ok_exit_0(tmp_path: Path) -> None:
    master = ArtifactMaster()
    await _mirror_with_one_link(tmp_path, master)
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args(dry_run=True)) == 0


@pytest.mark.asyncio
async def test_verify_checks_link_no_longer_in_current_index(
    tmp_path: Path,
) -> None:
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"v1")
    await mirror.synchronize()
    sha = release["digests"]["sha256"]
    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")

    # Upstream drops the release from the current index.
    master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": 5678,
        "releases": {},
    }
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    # The old link is gone from the index but still verified (and repaired).
    local.unlink()
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0
    assert local.read_bytes() == b"v1"


@pytest.mark.asyncio
async def test_verify_uses_registry_after_restart(tmp_path: Path) -> None:
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"restart")
    await mirror.synchronize()
    sha = release["digests"]["sha256"]

    # Simulate a restart: a brand new mirror object and registry.
    fresh = make_mirror(tmp_path, master)
    registry = fresh.immutable_registry
    assert registry is not None
    assert registry.find(release["url"], sha) is not None

    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.unlink()
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0
    assert local.read_bytes() == b"restart"


@pytest.mark.asyncio
async def test_verify_works_from_registry_alone(tmp_path: Path) -> None:
    """Even without any saved JSON metadata the registry drives verification."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"json-less")
    await mirror.synchronize()
    sha = release["digests"]["sha256"]

    # Remove the JSON metadata entirely; the registry must still suffice.
    for json_file in (tmp_path / "web" / "json").iterdir():
        json_file.unlink()

    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    local.unlink()
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0
    assert local.read_bytes() == b"json-less"


@pytest.mark.asyncio
async def test_verify_backfills_from_json_metadata(tmp_path: Path) -> None:
    """A missing registry is reconstructed from the saved JSON metadata."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"backfill")
    await mirror.synchronize()
    sha = release["digests"]["sha256"]

    # Simulate an older mirror that predates the registry.
    (tmp_path / "immutable-artifacts.json").unlink()

    local = tmp_path / link_relative_path(sha, "demo-1.0.tar.gz")
    assert local.exists()  # still on disk, so verify passes without repair
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 0
    # The registry was rebuilt from the JSON metadata.
    assert (tmp_path / "immutable-artifacts.json").exists()


@pytest.mark.asyncio
async def test_verify_uses_first_published_digest_not_current(
    tmp_path: Path,
) -> None:
    """Repair uses the digest the link was first published with."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    release = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"first", url=url)
    await mirror.synchronize()
    first_sha = release["digests"]["sha256"]
    first_local = tmp_path / link_relative_path(first_sha, "demo-1.0.tar.gz")

    # Upstream changes content at the same URL; a fresh sync creates a new link.
    master.add_file(url, b"second")
    new_release = {
        **release,
        "digests": {
            "md5": "0" * 32,
            "sha256": "1" * 64,  # deliberately inconsistent with content
        },
    }
    # Instead validate using the real digest of the new content.
    import hashlib

    new_sha = hashlib.sha256(b"second").hexdigest()
    new_release["digests"]["sha256"] = new_sha
    master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": 9999,
        "releases": {"1.0": [new_release]},
    }
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    # Delete the *old* link's file. Upstream now serves the new content at the
    # shared URL, which must not be accepted for the old link.
    first_local.unlink()
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 1
    assert not first_local.exists()


@pytest.mark.asyncio
async def test_new_link_written_while_old_link_repair_pending(
    tmp_path: Path,
) -> None:
    """Repairing an old link must never write new content under it."""
    master = ArtifactMaster()
    mirror = make_mirror(tmp_path, master)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    old = _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"old", url=url)
    await mirror.synchronize()
    old_sha = old["digests"]["sha256"]
    old_local = tmp_path / link_relative_path(old_sha, "demo-1.0.tar.gz")
    old_bytes = old_local.read_bytes()

    # New content published at the same URL, in a later sync.
    master.add_file(url, b"new")
    new_release = _release_helper(url, "demo-1.0.tar.gz", b"new")
    master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": 4242,
        "releases": {"1.0": [new_release]},
    }
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert not mirror.errors
    new_sha = new_release["digests"]["sha256"]
    new_local = tmp_path / link_relative_path(new_sha, "demo-1.0.tar.gz")
    assert new_local.read_bytes() == b"new"
    # Old link untouched by the new sync.
    assert old_local.read_bytes() == old_bytes

    # Now lose the old file while upstream only serves the new content.
    old_local.unlink()
    config = _config(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("bandersnatch.verify.Master", lambda *a, **k: master)
        assert await immutable_metadata_verify(config, _args()) == 1
    assert not old_local.exists()
    assert new_local.read_bytes() == b"new"


def _release_helper(url: str, filename: str, data: bytes) -> dict:
    import hashlib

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
