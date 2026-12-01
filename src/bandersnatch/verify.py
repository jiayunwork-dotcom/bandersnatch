import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import logging
import os
import sys
from argparse import Namespace
from asyncio.queues import Queue
from configparser import ConfigParser
from pathlib import Path
from sys import stderr
from typing import Any
from urllib.parse import urlparse

import aiohttp

from .filter import LoadedFilters
from .immutable import (
    ArtifactLink,
    ImmutableArtifactRegistry,
    ImmutableArtifactsConfigError,
    immutable_artifacts_enabled,
    link_relative_path,
    validate_immutable_artifacts_config,
    verify_flags_conflict,
)
from .master import Master
from .monotonic import (
    InvalidProjectSerial,
    MonotonicConfigError,
    MonotonicError,
    ProjectMetadataLedger,
    canonical_metadata_digest,
    monotonic_project_metadata_enabled,
    project_serial,
    public_project_names,
    validate_monotonic_config,
)
from .package import Package
from .storage import storage_backend_plugins
from .utils import convert_url_to_path, find_all_files, hash, unlink_parent_dir

logger = logging.getLogger(__name__)


def on_error(stop_on_error: bool, exception: BaseException, package: str) -> None:
    if isinstance(exception, KeyboardInterrupt):
        # Setting self.errors to True to ensure we don't save Serial
        # and thus save to disk that we've had a successful sync
        logger.info(
            "Cancelling, all downloads are forcibly stopped, data may be "
            + "corrupted."
        )
    elif isinstance(exception, TypeError) or isinstance(exception, ValueError):
        # This occurs for testing or when todolist is corrupt
        pass
    else:
        if package:
            logger.exception(f"Error syncing package: {package}")
        if stop_on_error:
            logger.error("Exiting early after error.")
            sys.exit(1)


async def get_latest_json(
    master: Master,
    json_path: Path,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
    delete_removed_packages: bool = False,
) -> None:
    url_parts = urlparse(master.url)
    url = f"{url_parts.scheme}://{url_parts.netloc}/pypi/{json_path.name}/json"
    logger.debug(f"Updating {json_path.name} json from {url}")
    new_json_path = json_path.parent / f"{json_path.name}.new"
    try:
        await master.url_fetch(url, new_json_path, executor)
    except aiohttp.ClientResponseError as e:
        if e.status == 404:
            # A 404 means that the package has been removed from PyPI.
            # Allow function to continue, and remove package files if applicable.
            # write a blank json file to make the deletion process go through
            pass
        else:
            raise
    if new_json_path.exists():
        json_path.write_bytes(new_json_path.read_bytes())
        new_json_path.unlink()
    else:
        logger.error(
            f"{str(new_json_path)} does not exist - Did not get new JSON metadata"
        )
        if delete_removed_packages and json_path.exists():
            logger.debug(f"Unlinking {json_path} - assuming it does not exist upstream")
            json_path.unlink()


async def delete_unowned_files(
    mirror_base: Path,
    executor: concurrent.futures.ThreadPoolExecutor,
    all_package_files: list[Path],
    dry_run: bool,
) -> int:
    loop = asyncio.get_event_loop()
    packages_path = mirror_base / "web" / "packages"
    all_fs_files: set[Path] = set()
    await loop.run_in_executor(executor, find_all_files, all_fs_files, packages_path)

    all_package_files_set = set(all_package_files)
    unowned_files = all_fs_files - all_package_files_set
    logger.info(
        f"We have {len(all_package_files_set)} files. "
        + f"{len(unowned_files)} unowned files"
    )
    if not unowned_files:
        logger.info(f"{mirror_base} has no files to delete")
        return 0

    if dry_run:
        print("[DRY RUN] Unowned file list:", file=stderr)
        for f in sorted(unowned_files):
            print(f)
    else:
        del_coros = []
        for file_path in unowned_files:
            del_coros.append(
                loop.run_in_executor(executor, unlink_parent_dir, file_path)
            )
        await asyncio.gather(*del_coros)

    return 0


async def verify(
    master: Master,
    config: ConfigParser,
    json_file: str,
    mirror_base_path: Path,
    all_package_files: list[Path],
    args: argparse.Namespace,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
    releases_key: str = "releases",
) -> None:
    json_base = mirror_base_path / "web" / "json"
    json_full_path = json_base / json_file
    loop = asyncio.get_event_loop()
    logger.info(f"Parsing {json_file}")
    stop_on_error = config.getboolean("mirror", "stop-on-error")

    if args.json_update:
        if not args.dry_run:
            try:
                await get_latest_json(master, json_full_path, executor, args.delete)
            except Exception as e:
                on_error(stop_on_error, e, package=json_file)
        else:
            logger.info(f"[DRY RUN] Would of grabbed latest json for {json_file}")

    if (
        hasattr(json_full_path, "keep_file")
        and json_full_path.name == json_full_path.keep_file
    ):
        logger.debug(
            "Skipping deleting JSON file due to keep_file attribute "
            f"being set {str(json_full_path)}"
        )
        return

    if not json_full_path.exists():
        logger.debug(f"Not trying to sync package as {json_full_path} does not exist")
        return

    try:
        with json_full_path.open("r") as jfp:
            pkg = json.load(jfp)
    except json.decoder.JSONDecodeError as jde:
        logger.error(f"Failed to load {json_full_path}: {jde} - skipping ...")
        return

    # apply releases filter plugins like class Package
    pkg_c = Package(pkg["info"]["name"])
    # TODO: Maybe make a load_metadata method in Package
    pkg_c._metadata = pkg
    pkg = pkg_c
    pkg.filter_all_releases_files(LoadedFilters().filter_release_file_plugins())
    pkg.filter_all_releases(LoadedFilters().filter_release_plugins())

    deferred_exception = None
    for release_version in pkg.releases:
        for jpkg in pkg.releases[release_version]:
            pkg_file = mirror_base_path / "web" / convert_url_to_path(jpkg["url"])
            if not pkg_file.exists():
                if args.dry_run:
                    logger.info(f"{jpkg['url']} would be fetched")
                    all_package_files.append(pkg_file)
                    continue
                else:
                    try:
                        await master.url_fetch(jpkg["url"], pkg_file, executor)
                    except Exception as e:
                        logger.exception(
                            "Continuing to next file after error downloading: "
                            f"{jpkg['url']}"
                        )
                        if not deferred_exception:  # keep first exception
                            deferred_exception = e
                        continue

            calc_sha256 = await loop.run_in_executor(executor, hash, pkg_file)
            if calc_sha256 != jpkg["digests"]["sha256"]:
                if not args.dry_run:
                    await loop.run_in_executor(None, pkg_file.unlink)
                    await master.url_fetch(jpkg["url"], pkg_file, executor)
                else:
                    logger.info(
                        f"[DRY RUN] {jpkg['info']['name']} has a sha256 mismatch."
                    )

            all_package_files.append(pkg_file)

    if deferred_exception:
        on_error(stop_on_error, deferred_exception, package=json_file)

    logger.info(f"Finished validating {json_file}")


async def verify_producer(
    master: Master,
    config: ConfigParser,
    all_package_files: list[Path],
    mirror_base_path: Path,
    json_files: list[str],
    args: argparse.Namespace,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> None:
    queue: asyncio.Queue = asyncio.Queue()
    for jf in json_files:
        await queue.put(jf)

    async def consume(q: Queue) -> None:
        while not q.empty():
            json_file = await q.get()
            await verify(
                master,
                config,
                json_file,
                mirror_base_path,
                all_package_files,
                args,
                executor,
            )

    await asyncio.gather(
        *[consume(queue)] * config.getint("mirror", "verifiers", fallback=3)
    )


async def metadata_verify(config: ConfigParser, args: Namespace) -> int:
    """Crawl all saved JSON metadata or online to check we have all packages
    if delete - generate a diff of unowned files"""
    if getattr(args, "check_project_serials", False):
        return await project_serials_verify(config, args)

    if immutable_artifacts_enabled(config):
        return await immutable_metadata_verify(config, args)

    all_package_files: list[Path] = []

    storage_backend = next(
        iter(
            storage_backend_plugins(
                config=config,
                clear_cache=True,
                backend=config.get("mirror", "storage-backend"),
            )
        )
    )

    mirror_base_path = storage_backend.PATH_BACKEND(config.get("mirror", "directory"))
    json_base = mirror_base_path / "web" / "json"
    workers = args.workers or config.getint("mirror", "workers")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)

    logger.info(f"Starting verify for {mirror_base_path} with {workers} workers")
    try:
        json_files = list(x.name for x in json_base.iterdir())
    except FileExistsError as fee:
        logger.error(f"Metadata base dir {json_base} does not exist: {fee}")
        return 2
    if not json_files:
        logger.error("No JSON metadata files found. Can not verify")
        return 3

    logger.debug(f"Found {len(json_files)} objects in {json_base}")
    logger.debug(f"Using a {workers} thread ThreadPoolExecutor")
    async with Master(
        config.get("mirror", "master"),
        config.getfloat("mirror", "timeout"),
        config.getfloat("mirror", "global-timeout", fallback=None),
    ) as master:
        await verify_producer(
            master,
            config,
            all_package_files,
            mirror_base_path,
            json_files,
            args,
            executor,
        )

    if not args.delete:
        return 0

    return await delete_unowned_files(
        mirror_base_path, executor, all_package_files, args.dry_run
    )


def _registry_entries_from_json(
    registry: ImmutableArtifactRegistry,
    mirror_base_path: Path,
    storage_backend: Any,
    json_files: list[str],
) -> None:
    """Backfill the registry from saved JSON metadata.

    The registry is the primary record of published links. If it is missing or
    was written by an earlier run, every release file listed in the saved JSON
    metadata was, by definition, visible through a published index page once.
    """
    entries = []
    json_base = mirror_base_path / "web" / "json"
    for json_file in json_files:
        json_full_path = json_base / json_file
        if not storage_backend.exists(json_full_path):
            continue
        try:
            pkg = json.loads(storage_backend.read_file(json_full_path, text=True))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(pkg, dict):
            continue
        project = (pkg.get("info") or {}).get("name", json_file)
        for release_files in (pkg.get("releases") or {}).values():
            for release_file in release_files:
                try:
                    url = release_file["url"]
                    sha256 = release_file["digests"]["sha256"]
                    filename = release_file["filename"]
                except (KeyError, TypeError):
                    continue
                entries.append(
                    ArtifactLink(
                        relative_path=link_relative_path(sha256, filename),
                        url=url,
                        sha256=sha256,
                        filename=filename,
                        project=str(project),
                    )
                )
    if entries:
        registry.commit(entries)


async def verify_immutable_link(
    master: Master,
    link: ArtifactLink,
    mirror_base_path: Path,
    executor: concurrent.futures.ThreadPoolExecutor,
    dry_run: bool,
) -> bool:
    """Verify a single published immutable link, repairing it when possible.

    Returns True when the file exists with the digest it was first published
    with, False otherwise. A missing or corrupt file is re-fetched from the
    upstream URL it was published from and is only accepted if it matches the
    original digest. Repair downloads into a temporary file and only renames it
    into place once the digest matches, so the published link is never observed
    holding content that does not match its original digest.
    """
    loop = asyncio.get_event_loop()
    pkg_file = mirror_base_path / link.relative_path

    def matches() -> bool:
        try:
            if not pkg_file.is_file():
                return False
            return bool(hash(pkg_file) == link.sha256)
        except OSError:
            return False

    if await loop.run_in_executor(executor, matches):
        return True

    if dry_run:
        # Only check: never write. Probe whether the published URL still serves
        # the digest this link was first published with, so a dry run reaches
        # the same verdict (and exit code) as a real run would.
        repairable = await _probe_repair(master, link)
        if repairable:
            logger.info(
                f"[DRY RUN] {link.href} is missing or corrupt and would be "
                f"re-fetched from {link.url}"
            )
            return True
        logger.error(
            f"[DRY RUN] {link.href} is missing or corrupt and {link.url} does "
            f"not provide its sha256 {link.sha256}"
        )
        return False

    logger.warning(f"Repairing {link.href} from its published URL {link.url}")
    await loop.run_in_executor(
        executor, lambda: pkg_file.parent.mkdir(parents=True, exist_ok=True)
    )
    # Re-fetching a link that was superseded upstream may return new content
    # under the old URL; download to a scratch file and only move it into place
    # if it matches the digest the link was first published with. This also
    # keeps the old link intact while the repair is in flight, so a concurrent
    # sync of a newer version can publish in parallel.
    temp_path = pkg_file.parent / f".{pkg_file.name}.verify-{os.getpid()}"
    try:
        await master.url_fetch(link.url, temp_path, executor)
    except Exception:
        logger.exception(f"Unable to re-fetch {link.url} for {link.href}")
        await loop.run_in_executor(executor, _unlink_if_exists, temp_path)
        return False

    def temp_matches() -> bool:
        try:
            return bool(temp_path.is_file() and hash(temp_path) == link.sha256)
        except OSError:
            return False

    if await loop.run_in_executor(executor, temp_matches):

        def install() -> None:
            os.replace(temp_path, pkg_file)

        await loop.run_in_executor(executor, install)
        return True

    logger.error(
        f"Re-fetched {link.url} does not match the sha256 {link.sha256} "
        + f"first published for {link.href}"
    )
    # Never leave content that does not match the link's published digest.
    await loop.run_in_executor(executor, _unlink_if_exists, temp_path)
    return False


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


async def _probe_repair(
    master: Master, link: ArtifactLink, chunk_size: int = 65536
) -> bool:
    """Return whether the published URL currently serves the link's digest.

    Reads the upstream response into memory and never touches the mirror.
    """
    checksum = hashlib.sha256()
    try:
        response_generator = master.get(link.url, required_serial=None)
        response = await response_generator.asend(None)
        while True:
            chunk = await response.content.read(chunk_size)
            if not chunk:
                break
            checksum.update(chunk)
    except Exception:
        logger.exception(f"Unable to probe {link.url} for {link.href}")
        return False
    return bool(checksum.hexdigest() == link.sha256)


async def immutable_metadata_verify(config: ConfigParser, args: Namespace) -> int:
    """Verify every immutable link ever published by this mirror.

    Links are checked even when the current index no longer lists them,
    because the registry retains every link a public page has listed.
    """
    try:
        validate_immutable_artifacts_config(config)
    except ImmutableArtifactsConfigError as err:
        logger.error("%s", err)
        return 2
    if verify_flags_conflict(args):
        logger.error(
            "verify --delete and --json-update are not supported with "
            "immutable-artifact-urls enabled."
        )
        return 2

    storage_backend = next(
        iter(
            storage_backend_plugins(
                config=config,
                clear_cache=True,
                backend=config.get("mirror", "storage-backend"),
            )
        )
    )
    mirror_base_path = storage_backend.PATH_BACKEND(config.get("mirror", "directory"))
    json_base = mirror_base_path / "web" / "json"
    workers = args.workers or config.getint("mirror", "workers")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)

    registry = ImmutableArtifactRegistry(storage_backend, mirror_base_path)
    json_files: list[str] = []
    if storage_backend.exists(json_base):
        json_files = [x.name for x in json_base.iterdir() if x.is_file()]
    _registry_entries_from_json(registry, mirror_base_path, storage_backend, json_files)
    if not registry.exists and not registry.entries():
        logger.info("No immutable artifact links have been published yet")
        return 0

    entries = registry.entries()
    logger.info(
        f"Verifying {len(entries)} published immutable artifact links for "
        f"{mirror_base_path}"
    )

    async with Master(
        config.get("mirror", "master"),
        config.getfloat("mirror", "timeout"),
        config.getfloat("mirror", "global-timeout", fallback=None),
    ) as master:
        results = await asyncio.gather(
            *[
                verify_immutable_link(
                    master, link, mirror_base_path, executor, args.dry_run
                )
                for link in entries
            ]
        )

    failures = [link for link, ok in zip(entries, results) if not ok]
    if failures:
        logger.error(
            f"{len(failures)} immutable artifact link(s) are missing or corrupt"
        )
        for link in failures:
            logger.error(f"  {link.href} (sha256 {link.sha256})")
        return 1
    logger.info("All published immutable artifact links verified")
    return 0


def _project_generation_problems(
    ledger: ProjectMetadataLedger, mirror_base_path: Path, name: str
) -> list[str]:
    """Check one project's public metadata against its recorded generation.

    Every public file of the generation must exist with the recorded content,
    and the published project JSON must carry the recorded watermark serial
    and metadata.  Returns a list of human readable problems.
    """
    record = ledger.published(name)
    if record is None:
        return []

    problems: list[str] = []
    if not record.files:
        problems.append("publish record lists no public metadata files")

    for relative_path, expected_sha256 in record.files.items():
        path = mirror_base_path / relative_path
        if not path.is_file():
            problems.append(f"published file {relative_path} is missing")
            continue
        try:
            actual_sha256 = hash(path)
        except OSError as err:
            problems.append(f"published file {relative_path} is unreadable: {err}")
            continue
        if actual_sha256 != expected_sha256:
            problems.append(f"{relative_path} does not match the published generation")

    # Cross-check the watermark against the published project JSON metadata.
    json_path = mirror_base_path / "web" / "json" / name
    if json_path.is_file():
        try:
            metadata = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as err:
            problems.append(f"published JSON metadata is unreadable: {err}")
        else:
            try:
                serial = project_serial(metadata)
            except InvalidProjectSerial as err:
                problems.append(f"published JSON metadata serial is invalid: {err}")
            else:
                if serial != record.serial:
                    problems.append(
                        f"published JSON metadata serial {serial} does not match "
                        f"the recorded watermark serial {record.serial}"
                    )
            if canonical_metadata_digest(metadata) != record.metadata_sha256:
                problems.append(
                    "published JSON metadata does not match the recorded "
                    "metadata digest"
                )
    return problems


def _check_project_generation(
    ledger: ProjectMetadataLedger, mirror_base_path: Path, name: str
) -> list[str]:
    """Check one project, serialized against concurrent generation switches.

    Takes the same publish lock a sync takes to switch a generation, so a
    normal switch is never observed half way and cannot be mistaken for
    corruption.  If the lock cannot be taken the check still runs, re-reading
    the ledger once on a mismatch to tolerate a switch in flight.
    """
    with ledger.try_publish_lock() as acquired:
        if not acquired:
            logger.warning(
                f"Could not take the publish lock while checking {name}; "
                "checking without it"
            )
        ledger.reload()
        problems = _project_generation_problems(ledger, mirror_base_path, name)
        if problems and not acquired:
            # The generation may have been switched while reading; re-read the
            # ledger once and check again before reporting corruption.
            ledger.reload()
            problems = _project_generation_problems(ledger, mirror_base_path, name)
        return problems


def _project_has_publish_record(ledger: ProjectMetadataLedger, name: str) -> bool:
    """Re-read the ledger under the publish lock and look up ``name``."""
    with ledger.try_publish_lock() as acquired:
        if not acquired:
            logger.warning(
                f"Could not take the publish lock while checking {name}; "
                "checking without it"
            )
        ledger.reload()
        return ledger.published(name) is not None


async def project_serials_verify(config: ConfigParser, args: Namespace) -> int:
    """Verify per-project watermarks and public metadata against the ledger.

    Read-only and never contacts the upstream: for every project the check
    compares the recorded watermark and every public metadata file of the same
    published generation with what is on disk, and makes sure no project has
    public metadata without a publish record.  Prints the project name for
    every inconsistency and exits 1; exits 0 when everything is consistent.
    """
    if not monotonic_project_metadata_enabled(config):
        logger.error(
            "verify --check-project-serials requires monotonic-project-metadata "
            "to be enabled in the [mirror] section."
        )
        return 2
    if args.delete or args.dry_run or args.json_update:
        logger.error(
            "verify --check-project-serials cannot be combined with other "
            "verify options."
        )
        return 2
    try:
        validate_monotonic_config(config)
    except MonotonicConfigError as err:
        logger.error("%s", err)
        return 2

    storage_backend = next(
        iter(
            storage_backend_plugins(
                config=config,
                clear_cache=True,
                backend=config.get("mirror", "storage-backend"),
            )
        )
    )
    mirror_base_path = storage_backend.PATH_BACKEND(config.get("mirror", "directory"))
    hash_index = config.getboolean("mirror", "hash-index", fallback=False)

    try:
        ledger = ProjectMetadataLedger(storage_backend, mirror_base_path)
    except MonotonicError as err:
        # A corrupt ledger means the publish record itself is damaged.
        logger.error("%s", err)
        return 1

    failures: list[tuple[str, list[str]]] = []

    # Every recorded generation must be complete and intact on disk.
    for name in sorted(ledger.projects()):
        problems = _check_project_generation(ledger, mirror_base_path, name)
        if problems:
            failures.append((name, problems))

    # Every project with public metadata must have a publish record.
    public_names = public_project_names(mirror_base_path / "web", hash_index)
    for name in sorted(public_names - set(ledger.projects())):
        if _project_has_publish_record(ledger, name):
            # Published while this check was running: check its files too.
            problems = _check_project_generation(ledger, mirror_base_path, name)
            if problems:
                failures.append((name, problems))
        else:
            failures.append((name, ["public metadata exists without a publish record"]))

    for name, problems in failures:
        for problem in problems:
            logger.error(f"{name}: {problem}")
            # Look sys.stderr up dynamically so test capture sees the output.
            print(f"{name}: {problem}", file=sys.stderr)

    if failures:
        logger.error(f"{len(failures)} project(s) have inconsistent published metadata")
        return 1
    logger.info("All published project metadata generations verified")
    return 0
