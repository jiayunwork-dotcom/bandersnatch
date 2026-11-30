"""Tests for the immutable-artifact-urls configuration and CLI gates."""

import asyncio
import sys
from configparser import ConfigParser
from pathlib import Path
from typing import Any

import pytest

from bandersnatch.configuration import (
    BandersnatchConfig,
    Singleton,
    validate_config_values,
)
from bandersnatch.immutable import (
    ImmutableArtifactsConfigError,
    immutable_artifacts_enabled,
    link_relative_path,
    validate_immutable_artifacts_config,
    verify_flags_conflict,
)
from bandersnatch.main import async_main, main


def _immutable_config(**overrides: Any) -> BandersnatchConfig:
    Singleton._instances = {}
    config = BandersnatchConfig(load_defaults=True)
    values = {
        "master": "https://pypi.org",
        "directory": "/srv/pypi",
        "storage-backend": "filesystem",
        "simple-format": "ALL",
        "digest_name": "sha256",
        "release-files": "true",
        "root_uri": "",
        "immutable-artifact-urls": "true",
    }
    values.update(overrides)
    config.read_dict({"mirror": values})
    return config


def test_default_is_false() -> None:
    Singleton._instances = {}
    assert not immutable_artifacts_enabled(BandersnatchConfig(load_defaults=True))
    assert not validate_config_values(
        BandersnatchConfig(load_defaults=True)
    ).immutable_artifact_urls


def test_default_disabled_behaviour_is_unchanged() -> None:
    """Without the option nothing needs to be configured differently."""
    Singleton._instances = {}
    config = BandersnatchConfig(load_defaults=True)
    config.read_dict(
        {
            "mirror": {
                "storage-backend": "filesystem",
                "simple-format": "HTML",
                "digest_name": "md5",
                "release-files": "false",
                "root_uri": "https://files.pythonhosted.org",
            }
        }
    )
    # No exception: validation is a no-op when the feature is off.
    values = validate_config_values(config)
    assert values.simple_format.name == "HTML"
    assert values.digest_name.name == "MD5"


def test_enabled_config_is_valid() -> None:
    config = _immutable_config()
    values = validate_config_values(config)
    assert values.immutable_artifact_urls
    validate_immutable_artifacts_config(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"storage-backend": "swift"},
        {"simple-format": "HTML"},
        {"simple-format": "JSON"},
        {"digest_name": "md5"},
        {"release-files": "false"},
        {"root_uri": "https://example.com/packages"},
    ],
)
def test_incompatible_config_raises(overrides: dict[str, str]) -> None:
    config = _immutable_config(**overrides)
    with pytest.raises(ImmutableArtifactsConfigError):
        validate_immutable_artifacts_config(config)
    # Full config validation must fail too, so callers abort before syncing.
    with pytest.raises(ImmutableArtifactsConfigError):
        validate_config_values(config)


def test_link_relative_path_keeps_filename_last() -> None:
    sha256 = "ab" + "cd" * 31
    path = link_relative_path(sha256, "some/odd/name.tar.gz")
    assert path == f"web/packages/ab/cd/{sha256}/name.tar.gz"


def test_verify_flags_conflict() -> None:
    class Args:
        delete = False
        dry_run = False
        json_update = False

    assert not verify_flags_conflict(Args())
    Args.delete = True
    assert verify_flags_conflict(Args())
    Args.delete = False
    Args.json_update = True
    assert verify_flags_conflict(Args())


def _write_config(tmp_path: Path, mirror_dir: Path, **overrides: str) -> Path:
    Singleton._instances = {}
    values = {
        "directory": mirror_dir.as_posix(),
        "master": "https://pypi.org",
        "storage-backend": "filesystem",
        "simple-format": "ALL",
        "digest_name": "sha256",
        "release-files": "true",
        "root_uri": "",
        "immutable-artifact-urls": "true",
        "workers": "1",
        "json": "true",
    }
    values.update(overrides)
    config_text = "[mirror]\n" + "".join(
        f"{key} = {value}\n" for key, value in values.items()
    )
    path = tmp_path / "bandersnatch.conf"
    path.write_text(config_text)
    return path


def test_main_delete_exits_2_and_leaves_mirror_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    marker = mirror_dir / "untouched"
    marker.write_text("keep me")
    config_path = _write_config(tmp_path, mirror_dir)

    sys.argv = [
        "bandersnatch",
        "-c",
        str(config_path),
        "delete",
        "--dry-run",
        "foo",
    ]
    assert main(asyncio.new_event_loop()) == 2
    assert marker.read_text() == "keep me"


@pytest.mark.parametrize("flag", ["--delete", "--json-update"])
def test_main_verify_incompatible_flags_exit_2(tmp_path: Path, flag: str) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    config_path = _write_config(tmp_path, mirror_dir)
    sys.argv = ["bandersnatch", "-c", str(config_path), "verify", flag]
    assert main(asyncio.new_event_loop()) == 2


def test_main_verify_dry_run_exit_code_is_allowed(
    tmp_path: Path,
) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    config_path = _write_config(tmp_path, mirror_dir)
    sys.argv = ["bandersnatch", "-c", str(config_path), "verify", "--dry-run"]
    # No links have been published; nothing to verify, so exit 0.
    assert main(asyncio.new_event_loop()) == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"storage-backend": "swift"},
        {"simple-format": "JSON"},
        {"digest_name": "md5"},
        {"release-files": "false"},
        {"root_uri": "https://files.pythonhosted.org"},
    ],
)
def test_main_incompatible_config_all_commands_exit_2(
    tmp_path: Path, overrides: dict[str, str]
) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    marker = mirror_dir / "untouched"
    marker.write_text("keep me")
    config_path = _write_config(tmp_path, mirror_dir, **overrides)
    for command in (
        ["delete", "foo"],
        ["verify", "--dry-run"],
        ["mirror"],
        ["sync", "foo"],
    ):
        sys.argv = ["bandersnatch", "-c", str(config_path), *command]
        assert main(asyncio.new_event_loop()) == 2, command
    assert marker.read_text() == "keep me"


@pytest.mark.asyncio
async def test_async_main_mirror_refuses_non_empty_directory(
    tmp_path: Path,
) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    (mirror_dir / "existing").write_text("x")
    config = _immutable_config(directory=str(mirror_dir))

    class Args:
        op = "mirror"

    # The CLI gate reports this as a configuration error exit code before the
    # mirror is touched.
    assert await async_main(Args(), config) == 2  # type: ignore[arg-type]
    assert (mirror_dir / "existing").read_text() == "x"


def test_main_mirror_requires_empty_directory(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    (mirror_dir / "existing").write_text("x")
    config_path = _write_config(tmp_path, mirror_dir)
    sys.argv = ["bandersnatch", "-c", str(config_path), "mirror"]
    assert main(asyncio.new_event_loop()) == 2
    assert (mirror_dir / "existing").read_text() == "x"


def test_main_sync_requires_empty_directory(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    (mirror_dir / "existing").write_text("x")
    config_path = _write_config(tmp_path, mirror_dir)
    sys.argv = ["bandersnatch", "-c", str(config_path), "sync", "foo"]
    assert main(asyncio.new_event_loop()) == 2
    assert (mirror_dir / "existing").read_text() == "x"


def test_empty_directory_allows_mirror(tmp_path: Path) -> None:
    from bandersnatch.immutable import mirror_can_start, mirror_directory_is_empty

    config = ConfigParser()
    config.add_section("mirror")
    config["mirror"]["directory"] = str(tmp_path)
    assert mirror_directory_is_empty(config)
    assert mirror_can_start(config)
    (tmp_path / "file").write_text("x")
    assert not mirror_directory_is_empty(config)
    assert not mirror_can_start(config)


def test_started_mirror_can_resume(tmp_path: Path) -> None:
    """An interrupted first run leaves a registry; it may be resumed."""
    from bandersnatch.immutable import REGISTRY_FILENAME, mirror_can_start

    config = ConfigParser()
    config.add_section("mirror")
    config["mirror"]["directory"] = str(tmp_path)
    (tmp_path / REGISTRY_FILENAME).write_text('{"links": {}}')
    # Partial package files from the interrupted run no longer block a resume.
    (tmp_path / "web" / "packages" / "aa").mkdir(parents=True)
    (tmp_path / "web" / "packages" / "aa" / "partial").write_text("partial")
    assert mirror_can_start(config)
