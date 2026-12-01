import argparse
import asyncio
import logging
import logging.config
import shutil
import sys
from configparser import ConfigParser
from pathlib import Path
from tempfile import gettempdir

import bandersnatch.configuration
import bandersnatch.delete
import bandersnatch.log
import bandersnatch.master
import bandersnatch.mirror
import bandersnatch.verify
from bandersnatch.config.exceptions import ConfigError, ConfigFileNotFound
from bandersnatch.immutable import (
    ImmutableArtifactsConfigError,
    ImmutableArtifactsError,
    immutable_artifacts_enabled,
    mirror_can_start,
    validate_immutable_artifacts_config,
    verify_flags_conflict,
)
from bandersnatch.monotonic import (
    MonotonicConfigError,
    MonotonicError,
    monotonic_can_start,
    monotonic_project_metadata_enabled,
    validate_monotonic_config,
)
from bandersnatch.storage import storage_backend_plugins

# See if we have uvloop and use if so
try:
    import uvloop

    uvloop.install()
except ImportError:
    pass

logger = logging.getLogger(__name__)  # pylint: disable=C0103


def _delete_parser(subparsers: argparse._SubParsersAction) -> None:
    d = subparsers.add_parser(
        "delete",
        help=(
            "Consulte metadata (locally or remotely) and delete "
            + "entire package artifacts."
        ),
    )
    d.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Do not download or delete files",
    )
    d.add_argument(
        "--workers",
        type=int,
        default=0,
        help="# of parallel iops [Defaults to bandersnatch.conf]",
    )
    d.add_argument("pypi_packages", nargs="*")
    d.set_defaults(op="delete")


def _mirror_parser(subparsers: argparse._SubParsersAction) -> None:
    m = subparsers.add_parser(
        "mirror",
        help="Performs a one-time synchronization with the PyPI master server.",
    )
    m.add_argument(
        "--force-check",
        action="store_true",
        default=False,
        help=(
            "Force bandersnatch to reset the PyPI serial (move serial file to /tmp) to "
            + "perform a full sync"
        ),
    )
    m.set_defaults(op="mirror")


def _verify_parser(subparsers: argparse._SubParsersAction) -> None:
    v = subparsers.add_parser(
        "verify", help="Read in Metadata and check package file validity"
    )
    v.add_argument(
        "--delete",
        action="store_true",
        default=False,
        help="Enable deletion of packages not active",
    )
    v.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Do not download or delete files",
    )
    v.add_argument(
        "--json-update",
        action="store_true",
        default=False,
        help="Enable updating JSON from PyPI",
    )
    v.add_argument(
        "--check-project-serials",
        action="store_true",
        default=False,
        help=(
            "Check per-project metadata serials and all public project metadata "
            "against the monotonic-project-metadata ledger. Read-only and does "
            "not contact PyPI. Requires monotonic-project-metadata = true and "
            "cannot be combined with other verify options."
        ),
    )
    v.add_argument(
        "--workers",
        type=int,
        default=0,
        help="# of parallel iops [Defaults to bandersnatch.conf]",
    )
    v.set_defaults(op="verify")


def _sync_parser(subparsers: argparse._SubParsersAction) -> None:
    m = subparsers.add_parser(
        "sync",
        help="Synchronize specific packages with the PyPI master server.",
    )
    m.add_argument(
        "packages",
        metavar="package",
        nargs="+",
        help="The name of package to sync",
    )
    m.set_defaults(op="sync")
    m.add_argument(
        "--skip-simple-root",
        action="store_true",
        default=False,
        help="Skip updating simple index root page",
    )


def _make_parser() -> argparse.ArgumentParser:
    # Separated so sphinx-argparse-cli can do its auto documentation magic.
    parser = argparse.ArgumentParser(
        description="PyPI PEP 381 mirroring client.", prog="bandersnatch"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {bandersnatch.__version__}"
    )
    parser.add_argument(
        "-c",
        "--config",
        default="/etc/bandersnatch.conf",
        help="use configuration file (default: %(default)s)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Turn on extra logging (DEBUG level)",
    )

    subparsers = parser.add_subparsers()
    _delete_parser(subparsers)
    _mirror_parser(subparsers)
    _verify_parser(subparsers)
    _sync_parser(subparsers)

    return parser


def _check_immutable_artifacts_gate(
    args: argparse.Namespace, config: ConfigParser
) -> int:
    """Validate the immutable-artifact-urls configuration and command gates.

    Returns 0 when the command may proceed, 2 when it must be refused before
    the mirror is touched.
    """
    if not immutable_artifacts_enabled(config):
        return 0
    # Validate the configuration before any command touches the mirror and
    # refuse commands that would rewrite or bypass published links.
    try:
        validate_immutable_artifacts_config(config)
    except ImmutableArtifactsConfigError as err:
        logger.error("%s", err)
        return 2
    if args.op.lower() == "delete" or (
        args.op.lower() == "verify" and verify_flags_conflict(args)
    ):
        logger.error(
            "The requested command is not supported with "
            "immutable-artifact-urls enabled."
        )
        return 2
    # mirror and sync may only run against an empty mirror (or one already
    # started with the feature); otherwise fail before touching it.
    if args.op.lower() in ("mirror", "sync") and not mirror_can_start(config):
        logger.error(
            "immutable-artifact-urls can only be enabled with an empty mirror "
            f"directory, but {config.get('mirror', 'directory')} already "
            "contains content."
        )
        return 2
    return 0


def _check_monotonic_gate(args: argparse.Namespace, config: ConfigParser) -> int:
    """Validate the monotonic-project-metadata configuration and command gates.

    Returns 0 when the command may proceed, 2 when it must be refused before
    the mirror is touched.
    """
    if not monotonic_project_metadata_enabled(config):
        return 0
    # Validate the monotonic project metadata configuration before any
    # command touches the mirror.
    try:
        validate_monotonic_config(config)
    except MonotonicConfigError as err:
        logger.error("%s", err)
        return 2
    # mirror and sync may only run against an empty mirror (or one already
    # started with the feature); otherwise fail before touching it.
    if args.op.lower() in ("mirror", "sync") and not monotonic_can_start(config):
        logger.error(
            "monotonic-project-metadata can only be enabled with an empty "
            f"mirror directory, but {config.get('mirror', 'directory')} "
            "already contains content."
        )
        return 2
    return 0


async def async_main(args: argparse.Namespace, config: ConfigParser) -> int:
    if gate_result := _check_immutable_artifacts_gate(args, config):
        return gate_result
    if gate_result := _check_monotonic_gate(args, config):
        return gate_result

    if args.op.lower() == "delete":
        config_values = bandersnatch.configuration.validate_config_values(config)
        async with bandersnatch.master.Master(
            config.get("mirror", "master"),
            config.getfloat("mirror", "timeout"),
            config.getfloat("mirror", "global-timeout", fallback=None),
            api_method=config_values.api_method,
        ) as master:
            return await bandersnatch.delete.delete_packages(config, args, master)
    elif args.op.lower() == "verify":
        return await bandersnatch.verify.metadata_verify(config, args)
    elif args.op.lower() == "sync":
        try:
            return await bandersnatch.mirror.mirror(
                config, args.packages, not args.skip_simple_root
            )
        except (ImmutableArtifactsError, MonotonicError) as err:
            logger.error("%s", err)
            return 2

    if getattr(args, "force_check", False):
        storage_plugin = next(iter(storage_backend_plugins()))
        status_file = (
            storage_plugin.PATH_BACKEND(config.get("mirror", "directory")) / "status"
        )
        if status_file.exists():
            tmp_status_file = Path(gettempdir()) / "status"
            try:
                shutil.move(str(status_file), tmp_status_file)
                logger.debug(
                    "Force bandersnatch to check everything against the master PyPI"
                    + f" - status file moved to {tmp_status_file}"
                )
            except OSError as e:
                logger.error(
                    f"Could not move status file ({status_file} to "
                    + f" {tmp_status_file}): {e}"
                )
        else:
            logger.info(
                f"No status file to move ({status_file}) - Full sync will occur"
            )

    try:
        return await bandersnatch.mirror.mirror(config)
    except (ImmutableArtifactsError, MonotonicError) as err:
        logger.error("%s", err)
        return 2


def main(loop: asyncio.AbstractEventLoop | None = None) -> int:
    parser = _make_parser()
    if len(sys.argv) < 2:
        parser.print_help()
        parser.exit()

    args = parser.parse_args()

    bandersnatch.log.setup_logging(args)

    # Prepare default config file if needed.
    config_path = Path(args.config)
    try:
        logger.info("Reading configuration file '%s'", config_path)
        config = bandersnatch.configuration.BandersnatchConfig(config_path)
    except ConfigFileNotFound:
        logger.warning(f"Config file '{args.config}' missing, creating default config.")
        logger.warning("Please review the config file, then run 'bandersnatch' again.")
        bandersnatch.configuration.create_example_config(config_path)
        return 1
    except ConfigError as err:
        logger.error("Unable to load configuration: %s", err)
        logger.debug("Error details:", exc_info=err)
        return 2

    user_log_config = config.get("mirror", "log-config", fallback=None)
    if user_log_config:
        logging.config.fileConfig(Path(user_log_config))

    if loop:
        loop.set_debug(args.debug)
    return asyncio.run(async_main(args, config))


if __name__ == "__main__":
    exit(main())
