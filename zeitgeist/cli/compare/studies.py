#!/usr/bin/env python3

"""Paper figures for the one-factor-at-a-time studies branching off the baseline SAE recipe.

Drives :mod:`zeitgeist.compare.studies`: for each study (training steps, k, expansion factor,
SAE architecture, training-data mix, base model, T-SAE contrastive loss), selects the checkpoints
under ``--checkpoints-root`` that differ from the baseline recipe on ``--model`` in that one knob
only, and writes ``by_layer.pdf``, ``by_layer/<metric>.pdf`` and ``summary.pdf`` into
``<output-dir>/<study>/``, plus one ``metrics.csv`` of every checkpoint drawn. Layers are 1-based
in the figures and the CSV (block ``n`` is layer ``n + 1``; layer 0 is the model input).

Example:
    uv run zeitgeist compare studies
    uv run zeitgeist compare studies --study k --study sae-type
"""

import logging
from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, run_command

logger = logging.getLogger("compare_studies")

# Mirrors zeitgeist.compare.studies.STUDIES; kept literal so `--help` doesn't import the plotting stack.
_STUDY_NAMES = ("steps", "k", "expansion", "sae-type", "data-mix", "model", "contrastive")


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Paper figures for each one-knob study off the baseline SAE recipe (steps / k / expansion / "
    "architecture / data mix / base model / contrastive loss). Layers are 1-based (block n is layer n + 1); "
    "layer 0 is the model input.",
)
@click.option(
    "--checkpoints-root",
    type=click.Path(path_type=Path),
    default=Path("checkpoints"),
    show_default=True,
    help="Root directory to search, at any depth, for 'final/inference/feature_analysis.h5'.",
)
@click.option(
    "--model",
    default=None,
    help=(
        "Base model whose baseline recipe the studies branch off (raw cfg model name); unset is "
        "zeitgeist.models.DEFAULT_MODEL_ID (Chronos-2)."
    ),
)
@click.option(
    "--study",
    "studies",
    type=click.Choice(_STUDY_NAMES),
    multiple=True,
    help="Study to render (repeatable); default: all of them.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory; unset writes <checkpoints-root>/comparisons/studies/<model slug>.",
)
def command(checkpoints_root: Path, model: str | None, studies: tuple[str, ...], output_dir: Path | None) -> None:
    configure_logging()

    from zeitgeist.compare.studies import STUDIES_BY_NAME, baseline_for, render_studies, study_frame
    from zeitgeist.models.registry import DEFAULT_MODEL_ID, adapter_class_for

    model = model or DEFAULT_MODEL_ID

    selected = [STUDIES_BY_NAME[name] for name in studies or _STUDY_NAMES]
    baseline = baseline_for(model)
    output_dir = output_dir or checkpoints_root / "comparisons" / "studies" / adapter_class_for(model).name
    frame = study_frame(checkpoints_root, baseline, selected)
    for path in render_studies(frame, selected, baseline, output_dir):
        logger.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist compare studies")


if __name__ == "__main__":
    main()
