"""Shared CLI plumbing for the leaf commands.

- Running: :func:`run_command`, the body of every Click leaf's ``main(argv)``.
- Streamlit apps: :func:`serve_options` and :func:`launch_streamlit` (the atlas and the study).
- Options shared verbatim: :func:`sae_path_option`, :func:`worker_options` and
  :func:`feature_selection_options` (resolved by :func:`resolve_feature_ids`).
- Defaults: :func:`configure_logging` and :func:`default_device` (every ``--device`` default).

Subcommands still declare their own ``--hdf5-path`` / ``--seed`` / ``--force``, since the help
text differs enough per command not to be worth centralizing. The ``*_option(s)`` helpers return
Click option decorators, composed onto a command the way a plain ``@click.option(...)`` would be
(``@sae_path_option()`` above a command function); the ones that declare more than one flag
(``worker_options``, ``feature_selection_options``) apply each underlying ``click.option`` in turn
and hand back the same function, so they stack like any other decorator.

Importing this module stays cheap (no torch, numpy or sae_lens): every leaf imports it, including
the ones that never touch a model, and its heavy helpers import what they need inside.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import click

from zeitgeist.jobs import MAX_CORE_FRACTION, default_workers

F = TypeVar("F", bound=Callable)

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"


def run_command(command: click.Command, argv: list[str] | None, *, prog_name: str) -> Any:
    """Run a leaf's Click command on ``argv`` and return what its callback returned.

    Every Click leaf's ``main(argv)`` is this one call. Click's standalone mode would ``sys.exit``
    after the callback and drop its return value -- the ``bool`` a pipeline stage reports for
    "did real work" -- so the command runs non-standalone, and the one part of standalone mode
    worth keeping is restored here: a usage error prints the usage line and message to stderr
    and exits 2. ``--help`` prints and returns its exit code (0). An interrupt stays a
    ``KeyboardInterrupt`` rather than Click's ``Abort``, so a caller (or a resumable stage's own
    cleanup) sees the interruption it would have seen without Click in between.
    """
    try:
        return command.main(
            args=sys.argv[1:] if argv is None else list(argv), prog_name=prog_name, standalone_mode=False
        )
    except click.ClickException as exc:
        exc.show()
        raise SystemExit(exc.exit_code) from exc
    except click.Abort as exc:
        if isinstance(exc.__cause__, KeyboardInterrupt | EOFError):
            raise exc.__cause__ from None
        click.echo("Aborted!", err=True)
        raise SystemExit(1) from exc


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging to stdout with the shared format (idempotent per process)."""
    logging.basicConfig(level=level, format=_LOG_FORMAT, stream=sys.stdout)


def default_device() -> str:
    """First CUDA device if available, else CPU: the one ``--device`` default every command uses.

    Imports torch on call, not at module import, so a command that never builds a model does not
    pay for it just by importing this module.
    """
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def worker_options(*, workers_help_verb: str = "shard the work over") -> Callable[[F], F]:
    """The shared ``--workers`` / ``--threads-per-worker`` options for a process-pooled command.

    ``workers_help_verb`` phrases what ``--workers`` shards (e.g. "shard the live features
    over"), so each command's help text stays specific while the policy explanation — identical
    results regardless of worker count, and the shared-box core-fraction default — is shared.
    """

    def decorator(f: F) -> F:
        f = click.option(
            "--threads-per-worker",
            type=click.IntRange(min=1),
            default=1,
            help=(
                "OpenMP/BLAS/numba threads each worker may use. 1 is right for DTW (tslearn's cdist_dtw "
                "is single-threaded anyway) and keeps --workers x this within the core budget."
            ),
        )(f)
        f = click.option(
            "--workers",
            type=click.IntRange(min=1),
            default=default_workers(),
            help=(
                f"Worker processes to {workers_help_verb}. Results are identical whatever this "
                f"is. The default is {100 * MAX_CORE_FRACTION:.0f}% of the machine's cores ON PURPOSE — these "
                "boxes are shared, and each worker is pinned to a single thread so the process count is "
                "the whole CPU budget. Do not raise it to the full core count without checking who else "
                "is on the machine."
            ),
        )(f)
        return f

    return decorator


def feature_selection_options(
    *,
    verb: str = "scan",
    max_features_default: int | None = 1000,
    with_max_features: bool = True,
) -> Callable[[F], F]:
    """The shared way a per-feature command picks which features to work on.

    ``--feature-ids`` is a comma-separated explicit list. ``--max-features`` caps the run to a
    leading slice: pass an int for the commands that default to one, or ``None`` for the
    commands whose default is every feature in the SAE (which then need to give
    :func:`resolve_feature_ids` a ``total``). Pass ``with_max_features=False`` for the commands
    that offer no cap at all and are either given explicit IDs or run over the whole SAE.
    """

    def decorator(f: F) -> F:
        f = click.option(
            "--feature-ids",
            type=str,
            default=None,
            help=(
                f"Comma-separated explicit feature IDs to {verb} instead of "
                f"{'--max-features' if with_max_features else 'every feature in the SAE'}."
            ),
        )(f)
        if with_max_features:
            help_text = f"{verb.capitalize()} feature IDs 0..max-features-1."
            if max_features_default is None:
                help_text += f" Unset {verb}s every feature in the SAE."
            f = click.option("--max-features", type=int, default=max_features_default, help=help_text)(f)
        return f

    return decorator


def resolve_feature_ids(
    feature_ids: str | None, max_features: int | None = None, *, total: int | None = None
) -> list[int]:
    """Which features to work on: explicit ``--feature-ids``, else ``--max-features``, else all.

    ``total`` is the SAE's ``d_sae``, needed only by commands whose default is every feature.
    """
    if feature_ids:
        return [int(x) for x in feature_ids.replace(",", " ").split()]
    if max_features is not None:
        return list(range(int(max_features)))
    if total is None:
        raise ValueError("resolve_feature_ids needs --max-features or a `total` to fall back on")
    return list(range(int(total)))


def sae_path_option() -> Callable[[F], F]:
    """The shared, required ``--sae-path`` option. Always parsed to a ``Path``."""
    return click.option(
        "--sae-path",
        type=click.Path(path_type=Path),
        required=True,
        help="SAE inference checkpoint directory.",
    )


def serve_options[F: Callable](f: F) -> F:
    """The ``--host`` / ``--port`` / ``--confirm-nonlocal`` options of a command that launches a Streamlit app."""
    f = click.option(
        "--confirm-nonlocal",
        is_flag=True,
        help="Acknowledge that a non-loopback bind exposes this internal tool.",
    )(f)
    f = click.option("--port", type=click.IntRange(1, 65535), default=8501, show_default=True)(f)
    f = click.option("--host", default="127.0.0.1", show_default=True)(f)
    return f


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def streamlit_argv(app: Path, *, host: str, port: int) -> list[str]:
    """The ``streamlit run`` command line for ``app``: headless, no telemetry, no file watcher."""
    return [
        "streamlit",
        "run",
        str(app),
        f"--server.address={host}",
        f"--server.port={port}",
        "--server.headless=true",
        f"--browser.serverAddress={host}",
        f"--browser.serverPort={port}",
        "--browser.gatherUsageStats=false",
        "--server.enableXsrfProtection=true",
        "--server.enableCORS=true",
        "--server.fileWatcherType=none",
        # Hides Streamlit's own developer menu; the apps have nothing to offer there.
        "--client.toolbarMode=minimal",
    ]


def launch_streamlit(
    app: Path,
    *,
    config_env: str,
    config: dict[str, Any],
    host: str,
    port: int,
    confirm_nonlocal: bool,
    title: str,
) -> None:
    """Run the Streamlit script ``app`` in this process, handing it ``config`` through ``config_env``.

    Binds loopback unless ``confirm_nonlocal``: the apps have no authentication. There is no
    free-port probe -- a probe answers for a moment that has passed by the time Streamlit binds,
    and Streamlit already refuses a busy port with its own error, touching nothing else.
    """
    if not _is_loopback(host):
        warning = "WARNING: non-local binding exposes this internal tool and its data."
        if not confirm_nonlocal:
            raise SystemExit(f"{warning} Re-run with --confirm-nonlocal to proceed explicitly.")
        print(warning, file=sys.stderr)
    os.environ[config_env] = json.dumps(config, separators=(",", ":"))
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"
    from streamlit.web import cli as streamlit_cli

    print(f"Starting {title} on http://{host}:{port}", flush=True)
    sys.argv = streamlit_argv(app, host=host, port=port)
    raise SystemExit(streamlit_cli.main())
