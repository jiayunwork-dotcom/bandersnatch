"""Tests for monotonic-project-metadata mirroring behaviour.

The tests drive the real mirror code path with a fake ``Master`` that serves
release file contents and metadata documents with controllable serials, so
watermarks, rejections and the atomic generation switch are all exercised
together.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.mirror import BandersnatchMirror
from bandersnatch.monotonic import (
    LEDGER_FILENAME,
    ProjectMetadataLedger,
    canonical_metadata_digest,
)
from bandersnatch.tests.test_immutable_mirror import ArtifactMaster, _release


def make_mirror(
    tmp_path: Path, master: ArtifactMaster, **kwargs: Any
) -> BandersnatchMirror:
    defaults: dict[str, Any] = dict(
        immutable_artifact_urls=True,
        monotonic_project_metadata=True,
        json_save=True,
        digest_name="sha256",
        simple_format="ALL",
        root_uri=None,
    )
    defaults.update(kwargs)
    return BandersnatchMirror(tmp_path, master, **defaults)


def _project(name: str, releases: dict[str, list[dict]], serial: int) -> dict[str, Any]:
    return {
        "info": {"name": name, "version": "1.0"},
        "last_serial": serial,
        "releases": releases,
    }


def _add_project(
    master: ArtifactMaster,
    name: str,
    version: str,
    filename: str,
    data: bytes,
    serial: int,
    *,
    url: str | None = None,
) -> dict[str, Any]:
    url = url or f"https://files.example.com/packages/some/path/{filename}"
    master.add_file(url, data)
    release = _release(url, filename, data)
    master.metadata[name] = _project(name, {version: [release]}, serial)
    return release


@pytest.fixture
def artifact_master() -> ArtifactMaster:
    return ArtifactMaster()


def ledger(tmp_path: Path, mirror: BandersnatchMirror) -> ProjectMetadataLedger:
    return ProjectMetadataLedger(mirror.storage_backend, tmp_path)


def public_files(tmp_path: Path, name: str = "demo") -> dict[str, Path]:
    return {
        "simple_html": tmp_path / "web" / "simple" / name / "index.html",
        "simple_v1_html": tmp_path / "web" / "simple" / name / "index.v1_html",
        "simple_json": tmp_path / "web" / "simple" / name / "index.v1_json",
        "json": tmp_path / "web" / "json" / name,
        "pypi_json": tmp_path / "web" / "pypi" / name / "json",
    }


def read_public(tmp_path: Path, name: str = "demo") -> dict[str, str]:
    return {key: path.read_text() for key, path in public_files(tmp_path, name).items()}


@pytest.mark.asyncio
async def test_first_sync_publishes_whole_generation(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"demo!", 1234)

    await mirror.synchronize()

    assert not mirror.errors
    assert not mirror.monotonic_rejections
    files = public_files(tmp_path)
    for path in files.values():
        assert path.exists(), path
    # The published project JSON is the pre-filter upstream document.
    published = json.loads(files["json"].read_text())
    assert published == artifact_master.metadata["demo"]
    assert json.loads(files["pypi_json"].read_text()) == published
    # The simple pages carry the published serial.
    assert "1234" in files["simple_json"].read_text()
    assert "<!--SERIAL 1234-->" in files["simple_html"].read_text()

    # The ledger recorded the watermark and every public file of the generation.
    record = ledger(tmp_path, mirror).published("demo")
    assert record is not None
    assert record.serial == 1234
    assert record.metadata_sha256 == canonical_metadata_digest(
        artifact_master.metadata["demo"]
    )
    assert set(record.files) == {
        "web/simple/demo/index.html",
        "web/simple/demo/index.v1_html",
        "web/simple/demo/index.v1_json",
        "web/json/demo",
        "web/pypi/demo/json",
    }
    for relative_path, sha256 in record.files.items():
        assert hashlib.sha256((tmp_path / relative_path).read_bytes()).hexdigest() == (
            sha256
        )


@pytest.mark.asyncio
async def test_same_serial_same_content_is_a_noop(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"demo!", 1234)
    await mirror.synchronize()
    assert not mirror.errors
    ledger_text = (tmp_path / LEDGER_FILENAME).read_text()

    # Corrupt every public file: a no-op resync must not rewrite them.
    for path in public_files(tmp_path).values():
        path.write_text("sentinel")

    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert not mirror.errors
    assert not mirror.monotonic_rejections
    for path in public_files(tmp_path).values():
        assert path.read_text() == "sentinel"
    assert (tmp_path / LEDGER_FILENAME).read_text() == ledger_text


@pytest.mark.asyncio
async def test_stale_serial_is_rejected(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"new", 100)
    await mirror.synchronize()
    assert not mirror.errors
    published_before = read_public(tmp_path)

    # A lagging cache now serves an older document with a lower serial.
    _add_project(artifact_master, "demo", "0.9", "demo-0.9.tar.gz", b"old", 90)
    mirror.errors = False
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert mirror.errors
    assert len(mirror.monotonic_rejections) == 1
    name, reason = mirror.monotonic_rejections[0]
    assert name == "demo"
    assert "90" in reason and "100" in reason
    # The published generation is untouched.
    assert read_public(tmp_path) == published_before
    record = ledger(tmp_path, mirror).published("demo")
    assert record is not None
    assert record.serial == 100


@pytest.mark.asyncio
async def test_same_serial_different_content_is_rejected(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"one", 100)
    await mirror.synchronize()
    assert not mirror.errors
    published_before = read_public(tmp_path)

    # Same serial, but the metadata content changed upstream.
    changed = _add_project(
        artifact_master, "demo", "1.1", "demo-1.1.tar.gz", b"two", 100
    )
    mirror.errors = False
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert mirror.errors
    assert len(mirror.monotonic_rejections) == 1
    name, reason = mirror.monotonic_rejections[0]
    assert name == "demo"
    assert "different content" in reason
    assert read_public(tmp_path) == published_before
    record = ledger(tmp_path, mirror).published("demo")
    assert record is not None
    assert record.serial == 100
    assert record.metadata_sha256 != canonical_metadata_digest(
        artifact_master.metadata["demo"]
    )
    assert changed["digests"]["sha256"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_serial",
    [None, True, False, "123", 1.5, -1],
)
async def test_invalid_serial_is_rejected(
    tmp_path: Path, artifact_master: ArtifactMaster, last_serial: Any
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    artifact_master.add_file(url, b"data")
    artifact_master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": last_serial,
        "releases": {"1.0": [_release(url, "demo-1.0.tar.gz", b"data")]},
    }

    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert mirror.errors
    assert len(mirror.monotonic_rejections) == 1
    name, reason = mirror.monotonic_rejections[0]
    assert name == "demo"
    assert "last_serial" in reason
    # Nothing was published for the project.
    assert ledger(tmp_path, mirror).published("demo") is None
    for path in public_files(tmp_path).values():
        assert not path.exists()


@pytest.mark.asyncio
async def test_missing_serial_is_rejected(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    artifact_master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "releases": {},
    }
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert mirror.errors
    assert mirror.monotonic_rejections[0][0] == "demo"
    assert "last_serial" in mirror.monotonic_rejections[0][1]


@pytest.mark.asyncio
async def test_higher_serial_switches_generation(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)
    await mirror.synchronize()
    assert not mirror.errors
    old_public = read_public(tmp_path)

    _add_project(artifact_master, "demo", "1.1", "demo-1.1.tar.gz", b"v2", 200)
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert not mirror.errors
    assert not mirror.monotonic_rejections
    new_public = read_public(tmp_path)
    assert new_public != old_public
    assert "200" in new_public["simple_json"]
    assert json.loads(new_public["json"])["last_serial"] == 200
    record = ledger(tmp_path, mirror).published("demo")
    assert record is not None
    assert record.serial == 200
    # The new release file is linked from the new simple page.
    assert "demo-1.1.tar.gz" in new_public["simple_html"]


@pytest.mark.asyncio
async def test_failed_download_keeps_previous_generation(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"good", 100)
    await mirror.synchronize()
    assert not mirror.errors
    published_before = read_public(tmp_path)

    # A higher serial whose release file does not match its digest.
    url = "https://files.example.com/packages/some/path/demo-1.1.tar.gz"
    artifact_master.add_file(url, b"wrong")
    artifact_master.metadata["demo"] = _project(
        "demo",
        {
            "1.1": [
                {
                    "url": url,
                    "filename": "demo-1.1.tar.gz",
                    "digests": {"md5": "0" * 32, "sha256": "0" * 64},
                    "size": 5,
                    "upload_time_iso_8601": "2020-01-01T00:00:00.000000Z",
                    "yanked": False,
                }
            ]
        },
        200,
    )
    mirror.errors = False
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert mirror.errors
    # The last fully published generation is still authoritative.
    assert read_public(tmp_path) == published_before
    record = ledger(tmp_path, mirror).published("demo")
    assert record is not None
    assert record.serial == 100

    # The unpublished higher serial can be retried and then succeeds.
    _add_project(
        artifact_master, "demo", "1.1", "demo-1.1.tar.gz", b"fixed", 200, url=url
    )
    mirror.errors = False
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()

    assert not mirror.errors
    assert "200" in read_public(tmp_path)["simple_json"]
    record = ledger(tmp_path, mirror).published("demo")
    assert record is not None
    assert record.serial == 200


@pytest.mark.asyncio
async def test_slow_sync_cannot_overwrite_published_higher_serial(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    """Two syncs compare watermarks again at the publish point.

    The slow mirror loaded its ledger before the fast one published a higher
    serial; its older generation must be rejected when it finally publishes.
    """
    slow = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)

    # The fast sync publishes serial 200 first.
    fast = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.1", "demo-1.1.tar.gz", b"v2", 200)
    await fast.synchronize()
    assert not fast.errors
    record = ledger(tmp_path, fast).published("demo")
    assert record is not None
    assert record.serial == 200
    published = read_public(tmp_path)

    # The slow sync now arrives with the older serial 100 document.
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)
    slow.packages_to_sync = {"demo": 0}
    await slow.sync_packages()

    assert slow.errors
    assert len(slow.monotonic_rejections) == 1
    assert slow.monotonic_rejections[0][0] == "demo"
    assert read_public(tmp_path) == published
    record = ledger(tmp_path, slow).published("demo")
    assert record is not None
    assert record.serial == 200


@pytest.mark.asyncio
async def test_concurrent_publish_of_same_generation_is_a_noop(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    """A second sync publishing the same serial and content succeeds silently."""
    first = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)
    await first.synchronize()
    assert not first.errors

    # A second mirror whose ledger is stale publishes the exact same document.
    second = make_mirror(tmp_path, artifact_master)
    second.packages_to_sync = {"demo": 0}
    await second.sync_packages()
    assert not second.errors
    assert not second.monotonic_rejections


@pytest.mark.asyncio
async def test_one_project_downloading_does_not_block_others(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master, workers=2)
    _add_project(artifact_master, "good", "1.0", "good-1.0.tar.gz", b"good", 100)
    # "bad" advertises a file whose content does not match its digest.
    bad_url = "https://files.example.com/packages/some/path/bad-1.0.tar.gz"
    artifact_master.add_file(bad_url, b"wrong")
    artifact_master.metadata["bad"] = _project(
        "bad",
        {
            "1.0": [
                {
                    "url": bad_url,
                    "filename": "bad-1.0.tar.gz",
                    "digests": {"md5": "0" * 32, "sha256": "0" * 64},
                    "size": 5,
                    "upload_time_iso_8601": "2020-01-01T00:00:00.000000Z",
                    "yanked": False,
                }
            ]
        },
        100,
    )

    await mirror.synchronize()

    assert mirror.errors
    # The healthy project was published anyway.
    record = ledger(tmp_path, mirror).published("good")
    assert record is not None
    assert record.serial == 100
    assert (tmp_path / "web" / "simple" / "good" / "index.html").exists()
    # The broken project was not.
    assert ledger(tmp_path, mirror).published("bad") is None
    assert not (tmp_path / "web" / "simple" / "bad").exists()


@pytest.mark.asyncio
async def test_point_sync_does_not_advance_global_status(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)

    await mirror.synchronize(specific_packages=["demo"])

    assert not mirror.errors
    assert ledger(tmp_path, mirror).published("demo") is not None
    # The global status file was not written by the point sync.
    assert not mirror.statusfile.exists()


@pytest.mark.asyncio
async def test_normalized_project_names_share_the_watermark(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    url = "https://files.example.com/packages/some/path/demo_pkg-1.0.tar.gz"
    artifact_master.add_file(url, b"v1")
    release = _release(url, "demo_pkg-1.0.tar.gz", b"v1")
    # Upstream serves the metadata under the normalized name.
    artifact_master.metadata["demo-pkg"] = _project("Demo_Pkg", {"1.0": [release]}, 100)
    await mirror.synchronize(specific_packages=["Demo_Pkg"])
    assert not mirror.errors
    # The watermark is stored under the normalized name.
    assert ledger(tmp_path, mirror).published("demo-pkg") is not None

    # A point sync using a different spelling shares the same watermark and
    # sees the already published generation as a no-op.
    (tmp_path / "web" / "json" / "demo-pkg").write_text("sentinel")
    mirror.packages_to_sync = {}
    await mirror.synchronize(specific_packages=["demo.pkg"])
    assert not mirror.errors
    assert not mirror.monotonic_rejections
    assert (tmp_path / "web" / "json" / "demo-pkg").read_text() == "sentinel"


@pytest.mark.asyncio
async def test_rejected_project_stays_on_todolist(
    tmp_path: Path, artifact_master: ArtifactMaster
) -> None:
    mirror = make_mirror(tmp_path, artifact_master)
    _add_project(artifact_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)
    await mirror.synchronize()
    assert not mirror.errors

    _add_project(artifact_master, "demo", "0.9", "demo-0.9.tar.gz", b"v0", 90)
    mirror.errors = False
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert mirror.errors
    # Not recorded as finished: a later sync retries the project.
    assert "demo" in mirror.packages_to_sync
