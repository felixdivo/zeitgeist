#!/usr/bin/env python3

"""Compare a linear probe on model activations against the single best SAE latent.

A thin CLI over :func:`zeitgeist.compare.concept_probes.run_concept_probes`, which documents the
method (linear probe vs. best single latent per synthetic concept, 80/20 split), the cache and
every file it writes under ``--out-dir``.

Example:
    uv run zeitgeist compare concept-probes \\
        --model chronos2 --data ks1m-gift5k --layers 3 --layers 7 --layers 11

Layers are 1-based everywhere -- ``--layers``, the CSV's ``layer`` column, the table and the file
names -- with layer 0 the model input; only the ``..._layer<block>_...`` checkpoint directory names
keep the 0-based block index (layer 3 is ``..._layer2_...``). A re-run reuses the rows
``concept_probing.csv`` already holds for the requested layers and architectures, computes only
the missing ones, and renders exactly what was asked; pass ``--force`` to recompute them.
"""

from __future__ import annotations

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command
from zeitgeist.compare.concept_probes import (
    DEFAULT_ARCHITECTURES,
    DEFAULT_LAYERS,
    DEFAULT_SAE_TEMPLATE,
    DEFAULT_WORKERS,
    run_concept_probes,
)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Compare a linear probe on model activations against the single best SAE latent, per synthetic concept. "
    "Layers are 1-based (block n is layer n + 1); layer 0 is the model input.",
)
@click.option(
    "--model", default="chronos2", show_default=True, help="Model slug (as in checkpoints/<model>-baseline-<data>)."
)
@click.option(
    "--data",
    default="ks1m-gift5k",
    show_default=True,
    help="Training-data slug (as in checkpoints/<model>-baseline-<data>).",
)
@click.option(
    "--sae",
    "sae_template",
    default=DEFAULT_SAE_TEMPLATE,
    show_default=True,
    help="SAE checkpoint directory name template; '{arch}' gets each --architectures entry and '{block}' the "
    "0-based block index of each --layers entry, as checkpoint directories spell it (layer - 1; 'input' for layer 0).",
)
@click.option(
    "--architectures",
    multiple=True,
    default=DEFAULT_ARCHITECTURES,
    show_default=True,
    help="SAE architecture label to compare (substituted into --sae's '{arch}' placeholder); repeat for several.",
)
@click.option(
    "--layers",
    type=click.IntRange(min=0),
    multiple=True,
    default=DEFAULT_LAYERS,
    show_default=True,
    help=(
        "Layer to compare, 1-based like every compare output (block n is layer n + 1, layer 0 the model "
        "input); repeat for several (--layers 3 --layers 7)."
    ),
)
@click.option(
    "--concepts-path",
    type=click.Path(path_type=Path),
    default=None,
    help="Labelled synthetic concept corpus; defaults to the model's patch-size corpus.",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory; defaults to checkpoints/<model>-baseline-<data>/comparisons/concept_probing.",
)
@click.option(
    "--device", default=default_device, show_default="cuda:0 if CUDA is available, else cpu", help="Torch device."
)
@click.option(
    "--batch-size", type=click.IntRange(min=1), default=128, show_default=True, help="Series per model forward pass."
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=DEFAULT_WORKERS,
    show_default=True,
    help="Parallel linear-probe fits (liblinear is single-threaded, so this many run truly in parallel).",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Train/test split and probe random seed.")
@click.option("--force", is_flag=True, help="Recompute the requested rows even if concept_probing.csv holds them.")
def command(layers: tuple[int, ...], architectures: tuple[str, ...], **settings: object) -> None:
    configure_logging()
    run_concept_probes(layers=list(layers), architectures=list(architectures), **settings)


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist compare concept-probes")


if __name__ == "__main__":
    main()
