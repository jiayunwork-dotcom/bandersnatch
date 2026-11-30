"""End-to-end CLI test for immutable-artifact-urls.

Drives ``bandersnatch.main`` (argument parsing, configuration validation,
mirror construction and the verify command) with a fake ``Master`` so the full
wiring is exercised.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.configuration import Singleton
from bandersnatch.main import main
from bandersnatch.tests.test_immutable_mirror import ArtifactMaster, _add_project


def _write_config(tmp_path: Path) -> Path:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    config_text = f"""\
[mirror]
directory = {mirror_dir.as_posix()}
master = https://pypi.example.com
storage-backend = filesystem
simple-format = ALL
digest_name = sha256
release-files = true
root_uri =
immutable-artifact-urls = true
workers = 1
timeout = 10
global-timeout = 1800
verifiers = 2
json = true
"""
    path = tmp_path / "bandersnatch.conf"
    path.write_text(config_text)
    return path


@pytest.fixture
def shared_master() -> ArtifactMaster:
    return ArtifactMaster()


def _patch_master(monkeypatch: pytest.MonkeyPatch, master: ArtifactMaster) -> None:
    import bandersnatch.mirror
    import bandersnatch.verify

    class _MasterFactory:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> ArtifactMaster:
            return master

        async def __aexit__(self, *args: Any) -> None:
            pass

    monkeypatch.setattr(bandersnatch.mirror, "Master", _MasterFactory)
    monkeypatch.setattr(bandersnatch.verify, "Master", _MasterFactory)


def test_full_cli_mirror_and_verify(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Singleton._instances = {}
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"cli content")
    _patch_master(monkeypatch, shared_master)

    sys.argv = ["bandersnatch", "-c", str(config_path), "mirror"]
    assert main(asyncio.new_event_loop()) == 0

    simple = tmp_path / "mirror" / "web" / "simple" / "demo"
    assert simple.joinpath("index.html").exists()
    assert simple.joinpath("index.v1_json").exists()
    assert (tmp_path / "mirror" / "immutable-artifacts.json").exists()
    package_files = list((tmp_path / "mirror" / "web" / "packages").rglob("*"))
    assert any(p.is_file() for p in package_files)

    sys.argv = ["bandersnatch", "-c", str(config_path), "verify"]
    assert main(asyncio.new_event_loop()) == 0


def test_full_cli_verify_repairs_after_restart(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Singleton._instances = {}
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"repair me")
    _patch_master(monkeypatch, shared_master)

    sys.argv = ["bandersnatch", "-c", str(config_path), "mirror"]
    assert main(asyncio.new_event_loop()) == 0

    artifacts = [
        p
        for p in (tmp_path / "mirror" / "web" / "packages").rglob("*")
        if p.is_file() and p.name.startswith("demo")
    ]
    assert len(artifacts) == 1
    artifacts[0].unlink()

    # A fresh process (new config singleton) verifies from the registry.
    Singleton._instances = {}
    sys.argv = ["bandersnatch", "-c", str(config_path), "verify"]
    assert main(asyncio.new_event_loop()) == 0
    assert artifacts[0].read_bytes() == b"repair me"


def test_full_cli_verify_dry_run_does_not_repair(
    tmp_path: Path,
    shared_master: ArtifactMaster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Singleton._instances = {}
    config_path = _write_config(tmp_path)
    _add_project(shared_master, "demo", "1.0", "demo-1.0.tar.gz", b"dry")
    _patch_master(monkeypatch, shared_master)

    sys.argv = ["bandersnatch", "-c", str(config_path), "mirror"]
    assert main(asyncio.new_event_loop()) == 0

    artifacts = [
        p
        for p in (tmp_path / "mirror" / "web" / "packages").rglob("*")
        if p.is_file() and p.name.startswith("demo")
    ]
    artifacts[0].unlink()

    sys.argv = ["bandersnatch", "-c", str(config_path), "verify", "--dry-run"]
    assert main(asyncio.new_event_loop()) == 0
    assert not artifacts[0].exists()
