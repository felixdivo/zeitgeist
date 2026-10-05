"""Generate the synthetic "known concepts" time-series pattern dataset.

The command over the generator in :mod:`zeitgeist.features.known_concepts_generator`, which
documents the corpus schema, the 14 pattern families and how their motifs adapt to other patch
lengths. It renders those families at ``--patch-length`` 16 or 32, or, for pointwise models
(FlowState, patch length 1), derives the corpus verbatim from an existing patch-16 one with
``--derive-pointwise-from``.

This is the one generator of the corpus ``build-index --known-concepts-path`` defaults to: both go
through :func:`zeitgeist.features.known_concepts_generator.known_concepts_path`, so they cannot
disagree about where a given patch length's corpus lives. The generator is pure numpy, so this
command never imports torch.
"""

from __future__ import annotations

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, run_command
from zeitgeist.features.known_concepts_generator import (
    KNOWN_CONCEPTS_DIR,
    SyntheticDatasetConfig,
    derive_pointwise_corpus,
    generate_known_concepts_corpus,
)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Generate the synthetic 'known concepts' time-series pattern dataset, parametrized over patch length.",
)
@click.option(
    "--patch-length",
    type=click.Choice(["16", "32"]),
    default=None,
    help="Patch length to generate motifs at. Required unless --derive-pointwise-from is given.",
)
@click.option(
    "--series-length", type=click.IntRange(min=1), default=1024, show_default=True, help="Total series length."
)
@click.option(
    "--samples-per-pattern",
    type=click.IntRange(min=1),
    default=512,
    show_default=True,
    help="Number of series generated per pattern class.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=KNOWN_CONCEPTS_DIR,
    show_default=True,
    help="Directory the HDF5 corpus (and, with --plots, the gallery PDFs) are written to.",
)
@click.option("--seed", type=int, default=1, show_default=True, help="Random seed.")
@click.option("--plots", is_flag=True, help="Also render the patch-zoom and full-series gallery PDFs.")
@click.option(
    "--derive-pointwise-from",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Skip generation; instead derive a patch_length=1 pointwise corpus (for FlowState) "
        "from an existing patch-N HDF5 corpus at this path."
    ),
)
def command(
    patch_length: str | None,
    series_length: int,
    samples_per_pattern: int,
    output_dir: Path,
    seed: int,
    plots: bool,
    derive_pointwise_from: Path | None,
) -> None:
    configure_logging()
    if derive_pointwise_from is not None:
        derive_pointwise_corpus(derive_pointwise_from, output_dir)
        return
    if patch_length is None:
        raise click.UsageError("--patch-length is required unless --derive-pointwise-from is given")

    cfg = SyntheticDatasetConfig(
        series_length=series_length,
        patch_length=int(patch_length),
        samples_per_pattern=samples_per_pattern,
        output_dir=str(output_dir),
        random_seed=seed,
    )
    generate_known_concepts_corpus(cfg, plots=plots)


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist gen-concepts")


if __name__ == "__main__":
    main()
