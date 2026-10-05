#!/usr/bin/env python3

"""Plot per-SAE report metrics across the trained checkpoints, one training axis at a time.

Drives :mod:`zeitgeist.compare.checkpoints`: discovers every finished ``feature_analysis.h5``
under ``--checkpoints-root``, reads every training axis's value (the ``--axis`` choices, straight
from :data:`zeitgeist.compare.checkpoints.AXES`) and one latent-population summary per checkpoint,
and renders ``metrics.csv`` plus one PDF per metric into ``<checkpoints-root>/comparisons/by-<axis>/``.

Layers are 1-based in every input and output (``--filter layer=``, the ``layer`` column, the axis
ticks): block ``n`` is layer ``n + 1`` and layer 0 is the model input. Only the checkpoint
directory names keep the 0-based block index (``..._layer2_...`` is layer 3).

Example:
    uv run zeitgeist compare checkpoints --axis k
    uv run zeitgeist compare checkpoints --axis all
    uv run zeitgeist compare checkpoints --axis k --filter model=amazon/chronos-2
"""

import logging
from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, run_command
from zeitgeist.compare.checkpoints import AXES

logger = logging.getLogger("compare_checkpoints")

_AXIS_NAMES = tuple(axis.name for axis in AXES)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=f"Plot per-SAE report metrics across one training axis ({' / '.join(_AXIS_NAMES)}). "
    "Layers are 1-based (block n is layer n + 1); layer 0 is the model input.",
)
@click.option(
    "--axis",
    type=click.Choice((*_AXIS_NAMES, "all")),
    default=None,
    help="Training axis to plot checkpoints along, or 'all' to render every axis in turn. "
    "Omit to list the axes found across the checkpoints.",
)
@click.option(
    "--checkpoints-root",
    type=click.Path(path_type=Path),
    default=Path("checkpoints"),
    show_default=True,
    help="Root directory to search, at any depth, for 'final/inference/feature_analysis.h5'.",
)
@click.option(
    "--sae-path",
    type=click.Path(path_type=Path),
    multiple=True,
    help="Explicit inference directory to compare (repeatable). Replaces the discovered checkpoint "
    "list under --checkpoints-root entirely rather than adding to it, so pass every directory "
    "you want plotted -- e.g. to hand-pick specific mid-training snapshots alongside final "
    "exports (see docs/training_data.md for a worked example).",
)
@click.option(
    "--filter",
    "filter_",
    multiple=True,
    metavar="AXIS=VALUE[,VALUE...]",
    help="Restrict to checkpoints matching one axis's raw cfg value(s), e.g. '--filter "
    "model=amazon/chronos-2' or '--filter k=8,16' (comma-separated values OR together). "
    "Repeatable across different axes, which AND together; an axis may appear at most once. "
    "Values are the plain cfg value (a number for a numeric axis, an exact string for a "
    "categorical one) -- not the labelled form the no-'--axis' listing prints (e.g. pass '3', "
    "not 'layer 3'; layers are 1-based, so that is block 2). Any --filter switches the output root from comparisons/ to "
    "comparisons-subset/ so a narrowed run never overwrites the full one.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory; unset writes <checkpoints-root>/<comparisons|comparisons-subset>/by-<axis>.",
)
def command(
    axis: str | None,
    checkpoints_root: Path,
    sae_path: tuple[Path, ...],
    filter_: tuple[str, ...],
    output_dir: Path | None,
) -> None:
    configure_logging()

    from zeitgeist.compare.checkpoints import (
        axis_values,
        build_metrics_frame,
        discover_checkpoints,
        filter_checkpoints,
        parse_filters,
        render_comparison,
        resolve_output_dir,
    )

    sae_paths = list(sae_path) or discover_checkpoints(checkpoints_root)
    if not sae_paths:
        raise FileNotFoundError(
            f"No checkpoints found under {checkpoints_root} "
            "(expected '<root>/**/final/inference/feature_analysis.h5'); pass --sae-path explicitly."
        )
    logger.info("Found %d checkpoint(s)", len(sae_paths))

    filters = parse_filters(list(filter_))
    if filters:
        sae_paths = filter_checkpoints(sae_paths, filters)
        if not sae_paths:
            raise FileNotFoundError(f"No checkpoints matched --filter {filters!r}")
        logger.info("%d checkpoint(s) after --filter", len(sae_paths))

    if axis is None:
        print(f"Discovered {len(sae_paths)} checkpoint(s) under {checkpoints_root}. Pick --axis:\n")
        for name, values in axis_values(sae_paths).items():
            print(f"  {name}: {', '.join(values) if values else '(no values found)'}")
        raise SystemExit(2)

    frame = build_metrics_frame(sae_paths, checkpoints_root)

    if axis == "all":
        if output_dir is not None:
            raise click.UsageError("--output-dir is not supported with --axis all, which writes one directory per axis")
        from rich.progress import Progress

        axis_names = [entry.name for entry in AXES]
        with Progress() as progress:
            task = progress.add_task("Rendering axes", total=len(axis_names))
            for axis_name in axis_names:
                axis_dir = resolve_output_dir(checkpoints_root, axis_name, subset=bool(filters))
                written = render_comparison(frame, axis_name, axis_dir)
                for path in written:
                    logger.info("Wrote %s", path)
                progress.advance(task)
        return

    output_dir = output_dir or resolve_output_dir(checkpoints_root, axis, subset=bool(filters))
    written = render_comparison(frame, axis, output_dir)
    for path in written:
        logger.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist compare checkpoints")


if __name__ == "__main__":
    main()
