"""Tests for the monotonic-project-metadata configuration and CLI gates."""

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
from bandersnatch.main import async_main, main
from bandersnatch.monotonic import (
    LEDGER_FILENAME,
    InvalidProjectSerial,
    MonotonicConfigError,
    ProjectMetadataLedger,
    ProjectRecord,
    canonical_metadata_digest,
    monotonic_can_start,
    monotonic_mirror_directory_is_empty,
    monotonic_project_metadata_enabled,
    project_serial,
    public_project_names,
    validate_monotonic_config,
)


def _monotonic_config(**overrides: Any) -> BandersnatchConfig:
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
        "json": "true",
        "immutable-artifact-urls": "true",
        "monotonic-project-metadata": "true",
    }
    values.update(overrides)
    config.read_dict({"mirror": values})
    return config


def test_default_is_false() -> None:
    Singleton._instances = {}
    assert not monotonic_project_metadata_enabled(
        BandersnatchConfig(load_defaults=True)
    )
    assert not validate_config_values(
        BandersnatchConfig(load_defaults=True)
    ).monotonic_project_metadata


def test_enabled_helper_tolerates_invalid_values() -> None:
    config = ConfigParser()
    config.add_section("mirror")
    assert not monotonic_project_metadata_enabled(config)
    config["mirror"]["monotonic-project-metadata"] = "not-a-bool"
    assert not monotonic_project_metadata_enabled(config)
    config["mirror"]["monotonic-project-metadata"] = "true"
    assert monotonic_project_metadata_enabled(config)


def test_validate_is_noop_when_disabled() -> None:
    config = ConfigParser()
    config.add_section("mirror")
    validate_monotonic_config(config)


def test_keep_index_versions_must_be_a_number() -> None:
    config = _monotonic_config(**{"keep_index_versions": "lots"})
    with pytest.raises(MonotonicConfigError):
        validate_monotonic_config(config)


def test_default_disabled_behaviour_is_unchanged() -> None:
    """Without the option nothing needs to be configured differently."""
    Singleton._instances = {}
    config = BandersnatchConfig(load_defaults=True)
    config.read_dict(
        {
            "mirror": {
                "json": "false",
                "keep_index_versions": "3",
                "immutable-artifact-urls": "false",
            }
        }
    )
    # No exception: validation is a no-op when the feature is off.
    values = validate_config_values(config)
    assert not values.monotonic_project_metadata


def test_enabled_config_is_valid() -> None:
    config = _monotonic_config()
    values = validate_config_values(config)
    assert values.monotonic_project_metadata
    assert values.immutable_artifact_urls
    validate_monotonic_config(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"immutable-artifact-urls": "false"},
        {"json": "false"},
        {"keep_index_versions": "2"},
        {"keep-index-versions": "2"},
        {"storage-backend": "swift"},
        {"simple-format": "HTML"},
        {"digest_name": "md5"},
        {"release-files": "false"},
        {"root_uri": "https://example.com/packages"},
    ],
)
def test_incompatible_config_raises(overrides: dict[str, str]) -> None:
    config = _monotonic_config(**overrides)
    with pytest.raises(MonotonicConfigError):
        validate_monotonic_config(config)
    # Full config validation must fail too, so callers abort before syncing.
    with pytest.raises(MonotonicConfigError):
        validate_config_values(config)


def test_project_serial_accepts_non_negative_ints() -> None:
    assert project_serial({"last_serial": 0}) == 0
    assert project_serial({"last_serial": 123456}) == 123456


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"last_serial": True},
        {"last_serial": False},
        {"last_serial": "123"},
        {"last_serial": 1.5},
        {"last_serial": 3.0},
        {"last_serial": None},
        {"last_serial": -1},
        {"last_serial": [1]},
        "not-a-dict",
    ],
)
def test_project_serial_rejects_invalid_values(metadata: Any) -> None:
    with pytest.raises(InvalidProjectSerial):
        project_serial(metadata)


def test_canonical_metadata_digest_ignores_key_order() -> None:
    first = {"b": 1, "a": {"y": [1, 2], "x": "z"}}
    second = {"a": {"x": "z", "y": [1, 2]}, "b": 1}
    assert canonical_metadata_digest(first) == canonical_metadata_digest(second)


def test_canonical_metadata_digest_array_order_matters() -> None:
    first = {"a": [1, 2, 3]}
    second = {"a": [3, 2, 1]}
    assert canonical_metadata_digest(first) != canonical_metadata_digest(second)


def test_ledger_roundtrip(tmp_path: Path) -> None:
    from bandersnatch.storage import storage_backend_plugins

    storage = next(iter(storage_backend_plugins("filesystem")))
    ledger = ProjectMetadataLedger(storage, tmp_path)
    assert ledger.published("demo") is None

    record = ProjectRecord(
        serial=7,
        metadata_sha256="ab" * 32,
        files={"web/json/demo": "cd" * 32},
    )
    ledger.publish("demo", record)
    assert (tmp_path / LEDGER_FILENAME).exists()

    reloaded = ProjectMetadataLedger(storage, tmp_path)
    assert reloaded.published("demo") == record


def test_ledger_check_watermarks(tmp_path: Path) -> None:
    from bandersnatch.storage import storage_backend_plugins

    storage = next(iter(storage_backend_plugins("filesystem")))
    ledger = ProjectMetadataLedger(storage, tmp_path)
    ledger.publish("demo", ProjectRecord(serial=5, metadata_sha256="ab" * 32, files={}))

    # Lower serial: rejected.
    assert ledger.check("demo", 4, "ef" * 32) is not None
    # Same serial, same content: accepted (already published).
    assert ledger.check("demo", 5, "ab" * 32) is None
    assert ledger.is_unchanged("demo", 5, "ab" * 32)
    # Same serial, different content: rejected.
    assert ledger.check("demo", 5, "ef" * 32) is not None
    # Higher serial: accepted.
    assert ledger.check("demo", 6, "ef" * 32) is None
    # Unknown project: accepted.
    assert ledger.check("other", 0, "ef" * 32) is None


def test_ledger_merge_keeps_highest_serial(tmp_path: Path) -> None:
    from bandersnatch.storage import storage_backend_plugins

    storage = next(iter(storage_backend_plugins("filesystem")))
    first = ProjectMetadataLedger(storage, tmp_path)
    second = ProjectMetadataLedger(storage, tmp_path)
    first.publish("demo", ProjectRecord(serial=5, metadata_sha256="a" * 64, files={}))
    second.publish("demo", ProjectRecord(serial=7, metadata_sha256="b" * 64, files={}))
    second.publish("other", ProjectRecord(serial=1, metadata_sha256="c" * 64, files={}))

    first.reload()
    assert first.published("demo") is not None
    assert first.published("demo").serial == 7  # type: ignore[union-attr]
    assert first.published("other") is not None


def _storage() -> Any:
    from bandersnatch.storage import storage_backend_plugins

    return next(iter(storage_backend_plugins("filesystem")))


@pytest.mark.parametrize(
    "raw",
    [
        "not-a-dict",
        {"metadata_sha256": "a" * 64},  # missing serial
        {"serial": 1},  # missing metadata_sha256
        {"serial": True, "metadata_sha256": "a" * 64},
        {"serial": "1", "metadata_sha256": "a" * 64},
        {"serial": -1, "metadata_sha256": "a" * 64},
        {"serial": 1, "metadata_sha256": "a" * 64, "files": ["not-a-dict"]},
    ],
)
def test_project_record_from_dict_rejects_invalid(raw: Any) -> None:
    from bandersnatch.monotonic import MonotonicError

    with pytest.raises(MonotonicError):
        ProjectRecord.from_dict("demo", raw)


def test_ledger_load_rejects_corrupt_file(tmp_path: Path) -> None:
    from bandersnatch.monotonic import MonotonicError

    (tmp_path / LEDGER_FILENAME).write_text("{not json")
    with pytest.raises(MonotonicError):
        ProjectMetadataLedger(_storage(), tmp_path)
    (tmp_path / LEDGER_FILENAME).write_text('["not-a-dict"]')
    with pytest.raises(MonotonicError):
        ProjectMetadataLedger(_storage(), tmp_path)
    (tmp_path / LEDGER_FILENAME).write_text('{"projects": ["bad"]}')
    with pytest.raises(MonotonicError):
        ProjectMetadataLedger(_storage(), tmp_path)
    (tmp_path / LEDGER_FILENAME).write_text('{"projects": {"demo": {"serial": -1}}}')
    with pytest.raises(MonotonicError):
        ProjectMetadataLedger(_storage(), tmp_path)


def test_ledger_merge_ignores_corrupt_disk_entries(tmp_path: Path) -> None:
    """A corrupt or foreign ledger on disk never breaks an in-memory one."""
    ledger = ProjectMetadataLedger(_storage(), tmp_path)
    ledger.publish("demo", ProjectRecord(serial=5, metadata_sha256="a" * 64, files={}))
    (tmp_path / LEDGER_FILENAME).write_text("{not json")
    # Merging a corrupt file keeps the in-memory records.
    ledger._merge_from_disk()
    assert ledger.published("demo") is not None
    (tmp_path / LEDGER_FILENAME).write_text('{"projects": "bad"}')
    ledger._merge_from_disk()
    assert ledger.published("demo") is not None
    (tmp_path / LEDGER_FILENAME).write_text(
        '{"projects": {"demo": "bad", "other": '
        '{"serial": 3, "metadata_sha256": "abc", "files": {}}}}'
    )
    ledger._merge_from_disk()
    assert ledger.published("other") is not None
    assert ledger.published("demo").serial == 5  # type: ignore[union-attr]


def test_try_publish_lock_falls_back_without_lock(tmp_path: Path) -> None:
    """When the lock file cannot be created the caller is told so."""
    ledger = ProjectMetadataLedger(_storage(), tmp_path)
    # Make the bookkeeping directory impossible to create.
    (tmp_path / ".monotonic").write_text("not a directory")
    with ledger.try_publish_lock() as acquired:
        assert not acquired


def test_publish_lock_roundtrip(tmp_path: Path) -> None:
    ledger = ProjectMetadataLedger(_storage(), tmp_path)
    with ledger.try_publish_lock() as acquired:
        assert acquired
    with ledger.publish_lock():
        ledger.reload()
        ledger.publish(
            "demo", ProjectRecord(serial=1, metadata_sha256="a" * 64, files={})
        )
    assert (tmp_path / LEDGER_FILENAME).exists()
    assert (tmp_path / ".monotonic" / "publish.lock").exists()


def test_empty_directory_allows_mirror(tmp_path: Path) -> None:
    config = ConfigParser()
    config.add_section("mirror")
    config["mirror"]["directory"] = str(tmp_path)
    assert monotonic_mirror_directory_is_empty(config)
    assert monotonic_can_start(config)
    (tmp_path / "file").write_text("x")
    assert not monotonic_mirror_directory_is_empty(config)
    assert not monotonic_can_start(config)


def test_empty_check_edge_cases(tmp_path: Path) -> None:
    config = ConfigParser()
    config.add_section("mirror")
    # No directory configured: not empty.
    assert not monotonic_mirror_directory_is_empty(config)
    # A missing directory is empty.
    config["mirror"]["directory"] = str(tmp_path / "missing")
    assert monotonic_mirror_directory_is_empty(config)
    # A web file (not a directory) is not empty.
    config["mirror"]["directory"] = str(tmp_path)
    (tmp_path / "web").write_text("x")
    assert not monotonic_mirror_directory_is_empty(config)
    (tmp_path / "web").unlink()
    # Non-empty packages/json/pypi directories mean published content.
    for name in ("packages", "json", "pypi"):
        (tmp_path / "web").mkdir()
        (tmp_path / "web" / name).mkdir()
        (tmp_path / "web" / name / "content").write_text("x")
        assert not monotonic_mirror_directory_is_empty(config)
        (tmp_path / "web" / name / "content").unlink()
        (tmp_path / "web" / name).rmdir()
        (tmp_path / "web").rmdir()
    assert monotonic_mirror_directory_is_empty(config)


def test_started_mirror_can_resume(tmp_path: Path) -> None:
    """A mirror with a ledger was started with the feature and may resume."""
    config = ConfigParser()
    config.add_section("mirror")
    config["mirror"]["directory"] = str(tmp_path)
    (tmp_path / LEDGER_FILENAME).write_text('{"projects": {}}')
    # Partial downloads from an interrupted run no longer block a resume.
    (tmp_path / "web" / "packages" / "aa").mkdir(parents=True)
    (tmp_path / "web" / "packages" / "aa" / "partial").write_text("partial")
    assert monotonic_can_start(config)


def test_scaffolding_is_still_empty(tmp_path: Path) -> None:
    """An interrupted first run that published nothing is still empty."""
    config = ConfigParser()
    config.add_section("mirror")
    config["mirror"]["directory"] = str(tmp_path)
    (tmp_path / "web" / "simple").mkdir(parents=True)
    (tmp_path / "web" / "simple" / "index.html").write_text("<html/>")
    (tmp_path / "web" / "json").mkdir()
    (tmp_path / "web" / "pypi").mkdir()
    (tmp_path / "web" / "packages").mkdir()
    (tmp_path / "status").write_text("5")
    (tmp_path / "generation").write_text("5")
    (tmp_path / ".monotonic").mkdir()
    assert monotonic_mirror_directory_is_empty(config)
    # A published project means the mirror is not empty anymore.
    (tmp_path / "web" / "simple" / "demo").mkdir()
    assert not monotonic_mirror_directory_is_empty(config)


def test_public_project_names(tmp_path: Path) -> None:
    web = tmp_path / "web"
    (web / "simple" / "demo").mkdir(parents=True)
    (web / "simple" / "index.html").write_text("<html/>")
    (web / "json").mkdir(parents=True)
    (web / "json" / "other").write_text("{}")
    (web / "json" / ".other.tmp").write_text("partial")
    (web / "pypi" / "third").mkdir(parents=True)
    (web / "pypi" / "third" / "json").write_text("{}")
    (web / "pypi" / "incomplete").mkdir()
    assert public_project_names(web) == {"demo", "other", "third"}


def test_public_project_names_hash_index(tmp_path: Path) -> None:
    web = tmp_path / "web"
    (web / "simple" / "d" / "demo").mkdir(parents=True)
    assert public_project_names(web, hash_index=True) == {"demo"}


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
        "json": "true",
        "immutable-artifact-urls": "true",
        "monotonic-project-metadata": "true",
        "workers": "1",
    }
    values.update(overrides)
    config_text = "[mirror]\n" + "".join(
        f"{key} = {value}\n" for key, value in values.items()
    )
    path = tmp_path / "bandersnatch.conf"
    path.write_text(config_text)
    return path


@pytest.mark.parametrize(
    "overrides",
    [
        {"immutable-artifact-urls": "false"},
        {"json": "false"},
        {"keep_index_versions": "1"},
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
        ["verify", "--check-project-serials"],
        ["mirror"],
        ["sync", "foo"],
    ):
        sys.argv = ["bandersnatch", "-c", str(config_path), *command]
        assert main(asyncio.new_event_loop()) == 2, command
    assert marker.read_text() == "keep me"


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


@pytest.mark.asyncio
async def test_async_main_mirror_refuses_non_empty_directory(
    tmp_path: Path,
) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    (mirror_dir / "existing").write_text("x")
    config = _monotonic_config(directory=str(mirror_dir))

    class Args:
        op = "mirror"

    # The CLI gate reports this as a configuration error exit code before the
    # mirror is touched.
    assert await async_main(Args(), config) == 2  # type: ignore[arg-type]
    assert (mirror_dir / "existing").read_text() == "x"


def test_main_verify_check_project_serials_requires_flag(tmp_path: Path) -> None:
    """--check-project-serials with the feature switched off exits 2."""
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    config_path = _write_config(
        tmp_path, mirror_dir, **{"monotonic-project-metadata": "false"}
    )
    sys.argv = [
        "bandersnatch",
        "-c",
        str(config_path),
        "verify",
        "--check-project-serials",
    ]
    assert main(asyncio.new_event_loop()) == 2


@pytest.mark.parametrize("flag", ["--delete", "--dry-run", "--json-update"])
def test_main_verify_check_project_serials_rejects_other_options(
    tmp_path: Path, flag: str
) -> None:
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    config_path = _write_config(tmp_path, mirror_dir)
    sys.argv = [
        "bandersnatch",
        "-c",
        str(config_path),
        "verify",
        "--check-project-serials",
        flag,
    ]
    assert main(asyncio.new_event_loop()) == 2


def test_main_verify_check_project_serials_empty_mirror_exit_0(tmp_path: Path) -> None:
    """Nothing published and nothing public: the check passes."""
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    config_path = _write_config(tmp_path, mirror_dir)
    sys.argv = [
        "bandersnatch",
        "-c",
        str(config_path),
        "verify",
        "--check-project-serials",
    ]
    assert main(asyncio.new_event_loop()) == 0
