"""End-to-end CLI tests for monotonic-project-metadata.

Drives ``bandersnatch.main`` (argument parsing, configuration validation,
mirror construction and the verify command) with a fake ``Master`` so the
full wiring is exercised.
"""

import asyncio
import sys
from pathlib import Path

import pytest

from bandersnatch.configuration import Singleton
from bandersnatch.main import main
from bandersnatch.tests.test_immutable_cli import _patch_master
from bandersnatch.tests.test_immutable_mirror import ArtifactMaster, _release
from bandersnatch.tests.test_monotonic_mirror import _add_project


def _write_config(tmp_path: Path, **overrides: str) -> Path:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    values = {
        "directory": mirror_dir.as_posix(),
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
    config_text = "[mirror]\n" + "".join(
        f"{key} = {value}\n" for key, value in values.items()
    )
    path = tmp_path / "bandersnatch.conf"
    path.write_text(config_text)
    return path


@pytest.fixture
def shared_master() -> ArtifactMaster:
    return ArtifactMaster()


def _run(config_path: Path, *command: str) -> int:
    Singleton._instances = {}
    sys.argv = ["bandersnatch", "-c", str(config_path), *command]
    return main(asyncio.new_event_loop())


def test_cli_mirror_then_verify(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"cli", 1234)
    _patch_master(monkeypatch, shared_master)

    assert _run(config_path, "mirror") == 0
    assert (tmp_path / "mirror" / "project-metadata.json").exists()
    assert (tmp_path / "mirror" / "web" / "json" / "demo").exists()

    assert _run(config_path, "verify", "--check-project-serials") == 0


def test_cli_verify_detects_corruption(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"cli", 1234)
    _patch_master(monkeypatch, shared_master)
    assert _run(config_path, "mirror") == 0

    (tmp_path / "mirror" / "web" / "json" / "demo").write_text("tampered")

    assert _run(config_path, "verify", "--check-project-serials") == 1
    assert "demo" in capfd.readouterr().err


def test_cli_sync_stale_metadata_exits_1(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"new", 100)
    _patch_master(monkeypatch, shared_master)
    assert _run(config_path, "mirror") == 0

    # A lagging cache serves an older document for the point sync.
    _add_project(shared_master, "demo", "0.9", "demo-0.9.tar.gz", b"old", 90)
    assert _run(config_path, "sync", "demo") == 1
    err = capfd.readouterr().err
    assert "demo" in err
    # The published generation is still the serial 100 one.
    assert (
        "100"
        in (tmp_path / "mirror" / "web" / "simple" / "demo")
        .joinpath("index.v1_json")
        .read_text()
    )


def test_cli_sync_same_serial_different_content_exits_1(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"one", 100)
    _patch_master(monkeypatch, shared_master)
    assert _run(config_path, "mirror") == 0

    _add_project(shared_master, "demo", "1.1", "demo-1.1.tar.gz", b"two", 100)
    assert _run(config_path, "sync", "demo") == 1
    assert "demo" in capfd.readouterr().err


def test_cli_mirror_rejection_exits_1_and_keeps_status(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    """A rejected project fails a full mirror run without saving the serial."""
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"new", 100)
    _add_project(shared_master, "other", "1.0", "other-1.0.tar.gz", b"ok", 100)
    _patch_master(monkeypatch, shared_master)
    assert _run(config_path, "mirror") == 0
    assert (tmp_path / "mirror" / "status").exists()

    # A lagging cache serves an older document for one project on the next run.
    _add_project(shared_master, "demo", "0.9", "demo-0.9.tar.gz", b"old", 90)
    _add_project(shared_master, "other", "1.1", "other-1.1.tar.gz", b"ok2", 200)
    status_before = (tmp_path / "mirror" / "status").read_text()
    assert _run(config_path, "mirror") == 1
    assert "demo" in capfd.readouterr().err
    # The global status serial was not advanced.
    assert (tmp_path / "mirror" / "status").read_text() == status_before
    # The healthy project still published its new generation.
    assert (
        "200"
        in (tmp_path / "mirror" / "web" / "simple" / "other")
        .joinpath("index.v1_json")
        .read_text()
    )
    # A retry with fresh metadata succeeds.
    _add_project(shared_master, "demo", "1.1", "demo-1.1.tar.gz", b"new2", 200)
    assert _run(config_path, "mirror") == 0
    assert _run(config_path, "verify", "--check-project-serials") == 0


def test_cli_sync_invalid_serial_exits_1(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    config_path = _write_config(tmp_path)
    url = "https://files.example.com/packages/some/path/demo-1.0.tar.gz"
    shared_master.add_file(url, b"data")
    shared_master.metadata["demo"] = {
        "info": {"name": "demo", "version": "1.0"},
        "last_serial": True,
        "releases": {"1.0": [_release(url, "demo-1.0.tar.gz", b"data")]},
    }
    _patch_master(monkeypatch, shared_master)

    assert _run(config_path, "sync", "demo") == 1
    assert "demo" in capfd.readouterr().err


def test_cli_sync_higher_serial_switches_generation(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)
    _patch_master(monkeypatch, shared_master)
    assert _run(config_path, "mirror") == 0

    _add_project(shared_master, "demo", "1.1", "demo-1.1.tar.gz", b"v2", 200)
    assert _run(config_path, "sync", "demo") == 0
    assert (
        "200"
        in (tmp_path / "mirror" / "web" / "simple" / "demo")
        .joinpath("index.v1_json")
        .read_text()
    )
    assert _run(config_path, "verify", "--check-project-serials") == 0


def test_cli_mirror_exit_2_for_bad_config(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, json="false")
    assert _run(config_path, "mirror") == 2


def test_cli_verify_check_project_serials_flag_off_exit_2(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, **{"monotonic-project-metadata": "false"})
    assert _run(config_path, "verify", "--check-project-serials") == 2


def test_cli_verify_check_project_serials_with_dry_run_exit_2(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    assert _run(config_path, "verify", "--check-project-serials", "--dry-run") == 2


def test_cli_point_sync_does_not_advance_status(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"v1", 100)
    _patch_master(monkeypatch, shared_master)

    assert _run(config_path, "sync", "demo") == 0
    # The point sync published the project but did not write the global status.
    assert (tmp_path / "mirror" / "web" / "json" / "demo").exists()
    assert not (tmp_path / "mirror" / "status").exists()
