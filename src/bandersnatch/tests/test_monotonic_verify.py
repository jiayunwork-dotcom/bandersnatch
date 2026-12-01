"""Tests for ``bandersnatch verify --check-project-serials``."""

import argparse
import asyncio
import json
import threading
from configparser import ConfigParser
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.monotonic import LEDGER_FILENAME, ProjectMetadataLedger
from bandersnatch.tests.test_immutable_mirror import ArtifactMaster
from bandersnatch.tests.test_monotonic_mirror import (
    _add_project,
    make_mirror,
    public_files,
)
from bandersnatch.verify import project_serials_verify


def _args(**overrides: Any) -> argparse.Namespace:
    values = dict(
        delete=False,
        dry_run=False,
        json_update=False,
        check_project_serials=True,
        workers=1,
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
        "json": "true",
        "immutable-artifact-urls": "true",
        "monotonic-project-metadata": "true",
        "workers": "1",
        "timeout": "10",
        "global-timeout": "1800",
        "verifiers": "1",
    }
    values.update(overrides)
    config = ConfigParser()
    config.add_section("mirror")
    for key, value in values.items():
        config["mirror"][key] = str(value)
    return config


async def _mirror_one_project(
    tmp_path: Path, master: ArtifactMaster, serial: int = 1234
) -> Any:
    mirror = make_mirror(tmp_path, master)
    _add_project(master, "demo", "1.0", "demo-1.0.tar.gz", b"content", serial)
    await mirror.synchronize()
    assert not mirror.errors
    return mirror


@pytest.mark.asyncio
async def test_verify_clean_mirror_exit_0(tmp_path: Path) -> None:
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)
    assert await project_serials_verify(_config(tmp_path), _args()) == 0


@pytest.mark.asyncio
async def test_verify_empty_mirror_exit_0(tmp_path: Path) -> None:
    """Nothing published and nothing public: the check passes."""
    assert await project_serials_verify(_config(tmp_path), _args()) == 0


@pytest.mark.asyncio
async def test_verify_flag_disabled_exit_2(tmp_path: Path) -> None:
    config = _config(tmp_path, **{"monotonic-project-metadata": "false"})
    assert await project_serials_verify(config, _args()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["delete", "dry_run", "json_update"])
async def test_verify_combined_with_other_options_exit_2(
    tmp_path: Path, flag: str
) -> None:
    assert await project_serials_verify(_config(tmp_path), _args(**{flag: True})) == 2


@pytest.mark.asyncio
async def test_verify_missing_file_exit_1(
    tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)
    (tmp_path / "web" / "json" / "demo").unlink()

    assert await project_serials_verify(_config(tmp_path), _args()) == 1
    assert "demo" in capfd.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    ["simple_html", "simple_v1_html", "simple_json", "json", "pypi_json"],
)
async def test_verify_corrupted_file_exit_1(
    tmp_path: Path, capfd: pytest.CaptureFixture, key: str
) -> None:
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)
    public_files(tmp_path)[key].write_text("tampered")

    assert await project_serials_verify(_config(tmp_path), _args()) == 1
    assert "demo" in capfd.readouterr().err


@pytest.mark.asyncio
async def test_verify_public_metadata_without_record_exit_1(
    tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)

    # A project that has public metadata but no publish record.
    ghost = tmp_path / "web" / "simple" / "ghost"
    ghost.mkdir(parents=True)
    (ghost / "index.html").write_text("<html/>")

    assert await project_serials_verify(_config(tmp_path), _args()) == 1
    err = capfd.readouterr().err
    assert "ghost" in err
    assert "demo" not in err


@pytest.mark.asyncio
async def test_verify_record_without_files_exit_1(
    tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)
    for path in public_files(tmp_path).values():
        path.unlink()

    assert await project_serials_verify(_config(tmp_path), _args()) == 1
    assert "demo" in capfd.readouterr().err


@pytest.mark.asyncio
async def test_verify_tampered_watermark_exit_1(
    tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    """A ledger whose watermark does not match the published JSON is caught."""
    master = ArtifactMaster()
    mirror = await _mirror_one_project(tmp_path, master)

    ledger_path = tmp_path / LEDGER_FILENAME
    data = json.loads(ledger_path.read_text())
    data["projects"]["demo"]["serial"] = 9999
    ledger_path.write_text(json.dumps(data))

    assert await project_serials_verify(_config(tmp_path), _args()) == 1
    assert "demo" in capfd.readouterr().err
    # The mirror itself is untouched by the read-only check.
    assert mirror.metadata_ledger is not None


@pytest.mark.asyncio
async def test_verify_is_read_only(tmp_path: Path) -> None:
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)
    before = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file() and p.name != "publish.lock"
    }

    assert await project_serials_verify(_config(tmp_path), _args()) == 0

    after = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file() and p.name != "publish.lock"
    }
    assert before == after


@pytest.mark.asyncio
async def test_verify_corrupt_ledger_exit_1(tmp_path: Path) -> None:
    """A damaged publish record is reported like any other corruption."""
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)
    (tmp_path / LEDGER_FILENAME).write_text("{not json")

    assert await project_serials_verify(_config(tmp_path), _args()) == 1


@pytest.mark.asyncio
async def test_verify_after_generation_switch(tmp_path: Path) -> None:
    """A normal generation switch is not corruption: verify passes after it."""
    master = ArtifactMaster()
    mirror = await _mirror_one_project(tmp_path, master, serial=100)
    assert await project_serials_verify(_config(tmp_path), _args()) == 0

    _add_project(master, "demo", "1.1", "demo-1.1.tar.gz", b"v2", 200)
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert not mirror.errors

    assert await project_serials_verify(_config(tmp_path), _args()) == 0


@pytest.mark.asyncio
async def test_verify_while_download_in_progress(tmp_path: Path) -> None:
    """A sync still downloading release files does not disturb the check."""
    master = ArtifactMaster()
    await _mirror_one_project(tmp_path, master)

    # Simulate an in-flight download of another project: partial artifacts and
    # bookkeeping exist, but nothing public has been switched.
    partial = tmp_path / "web" / "packages" / "ab" / "cd"
    partial.mkdir(parents=True)
    (partial / ".partial-download").write_bytes(b"partial")

    assert await project_serials_verify(_config(tmp_path), _args()) == 0


@pytest.mark.asyncio
async def test_verify_during_concurrent_switches(tmp_path: Path) -> None:
    """Verify never reports corruption while generations are being switched."""
    master = ArtifactMaster()
    mirror = await _mirror_one_project(tmp_path, master, serial=100)

    stop = threading.Event()
    switch_errors: list[BaseException] = []

    def publish_generations() -> None:
        serial = 200
        try:
            while not stop.is_set():
                _add_project(
                    master,
                    "demo",
                    "1.0",
                    "demo-1.0.tar.gz",
                    f"v{serial}".encode(),
                    serial,
                )
                mirror.packages_to_sync = {"demo": 0}
                asyncio.run(mirror.sync_packages())
                serial += 1
        except Exception as err:  # pragma: no cover - failure path
            switch_errors.append(err)

    publisher = threading.Thread(target=publish_generations)
    publisher.start()
    try:
        for _ in range(10):
            assert await project_serials_verify(_config(tmp_path), _args()) == 0
    finally:
        stop.set()
        publisher.join(timeout=30)
    assert not switch_errors


@pytest.mark.asyncio
async def test_verify_recovers_after_interrupted_switch(tmp_path: Path) -> None:
    """A crashed switch leaves the last full generation authoritative.

    The incomplete newer generation is reported, and re-publishing the same
    higher serial repairs the mirror because the watermark never advanced.
    """
    master = ArtifactMaster()
    mirror = await _mirror_one_project(tmp_path, master, serial=100)

    # Crash in the middle of switching to serial 200: one public file was
    # replaced, the ledger still records the serial 100 generation.
    _add_project(master, "demo", "1.1", "demo-1.1.tar.gz", b"v2", 200)
    new_pages = mirror.simple_api.generate_simple_pages(
        _package_with_metadata(master.metadata["demo"])
    )
    (tmp_path / "web" / "simple" / "demo" / "index.html").write_text(new_pages.html)

    assert await project_serials_verify(_config(tmp_path), _args()) == 1

    # The watermark still says 100, so the higher serial may be republished.
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert not mirror.errors
    assert await project_serials_verify(_config(tmp_path), _args()) == 0


def _package_with_metadata(metadata: dict) -> Any:
    from bandersnatch.package import Package

    package = Package(metadata["info"]["name"])
    package._metadata = metadata
    return package


@pytest.mark.asyncio
async def test_verify_uses_fresh_ledger_state(tmp_path: Path) -> None:
    """The check re-reads the ledger, so a stale in-memory copy is fine."""
    master = ArtifactMaster()
    mirror = await _mirror_one_project(tmp_path, master, serial=100)

    # A verify-side ledger instance created before the next publish must not
    # report the mirror as corrupt after the generation switched.
    stale_ledger = ProjectMetadataLedger(mirror.storage_backend, tmp_path)
    assert stale_ledger.published("demo") is not None
    assert stale_ledger.published("demo").serial == 100  # type: ignore[union-attr]

    _add_project(master, "demo", "1.1", "demo-1.1.tar.gz", b"v2", 200)
    mirror.packages_to_sync = {"demo": 0}
    await mirror.sync_packages()
    assert not mirror.errors

    assert await project_serials_verify(_config(tmp_path), _args()) == 0
