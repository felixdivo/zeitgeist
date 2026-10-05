#!/usr/bin/env python3

"""Radar plots of %mono / %duo / %local (hop 0) across foundation models, per layer position.

Drives :mod:`zeitgeist.compare.radar`: keeps only baseline-recipe checkpoints (tsae, 4x, k=4,
100k steps, default data mix) under ``--checkpoints-root`` on each model's default early/mid/late
block and writes ``model_radar.pdf`` (one panel per metric, one line per layer position),
``model_radar_by_layer.pdf`` (its transpose: one panel per layer position, one line per metric)
and the ``metrics.csv`` both were drawn from into ``<checkpoints-root>/comparisons/model-radar/``.
The CSV's ``layer`` column is 1-based (block n is layer n + 1; layer 0 is the model input).

Example:
    uv run zeitgeist compare model-radar
"""

import logging
from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, run_command

logger = logging.getLogger("compare_model_radar")


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Radar plots of baseline SAE metrics across foundation models: model_radar.pdf (one line per layer "
    "position) and model_radar_by_layer.pdf (one line per metric). metrics.csv's layer column is 1-based "
    "(block n is layer n + 1; layer 0 is the model input).",
)
@click.option(
    "--checkpoints-root",
    type=click.Path(path_type=Path),
    default=Path("checkpoints"),
    show_default=True,
    help="Root directory to search, at any depth, for 'final/inference/feature_analysis.h5'.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory; unset writes <checkpoints-root>/comparisons/model-radar.",
)
def command(checkpoints_root: Path, output_dir: Path | None) -> None:
    configure_logging()

    from zeitgeist.compare.radar import write_model_radar

    output_dir = output_dir or checkpoints_root / "comparisons" / "model-radar"
    frame, written = write_model_radar(checkpoints_root, output_dir)
    logger.info(
        "Wrote %s (%d models x 3 layers) and metrics.csv",
        ", ".join(str(path) for path in written) or "no figure",
        frame["slug"].nunique(),
    )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist compare model-radar")


if __name__ == "__main__":
    main()
