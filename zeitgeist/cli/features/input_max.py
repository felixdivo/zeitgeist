"""Optimize synthetic input time series that maximally activate SAE features.

The options and the one call into :func:`zeitgeist.features.input_max.run_input_maximization`;
every flag's default is :class:`~zeitgeist.features.input_max.InputMaxConfig`'s.
"""

from pathlib import Path

import click

from zeitgeist.cli._common import (
    configure_logging,
    default_device,
    feature_selection_options,
    resolve_feature_ids,
    run_command,
    sae_path_option,
)
from zeitgeist.features.input_max import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_L2_WEIGHT,
    DEFAULT_LR,
    DEFAULT_STEPS,
    InputMaxConfig,
    run_input_maximization,
)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Optimize synthetic input time series for SAE features.",
)
@sae_path_option()
@click.option("--output-dir", default=None, help="Defaults to <sae-path>/exploration/input_maximization.")
@click.option("--device", default=default_device, show_default="cuda:0 if CUDA is available, else cpu")
@click.option("--context-length", type=click.IntRange(min=1), default=DEFAULT_CONTEXT_LENGTH, show_default=True)
@click.option("--steps", type=click.IntRange(min=1), default=DEFAULT_STEPS, show_default=True)
@click.option("--lr", type=click.FloatRange(min=0, min_open=True), default=DEFAULT_LR, show_default=True)
@click.option("--l2-weight", type=click.FloatRange(min=0), default=DEFAULT_L2_WEIGHT, show_default=True)
@click.option("--create-folders", is_flag=True, help="Write each feature's plot into its own subdirectory.")
@click.option(
    "--force",
    is_flag=True,
    help="Re-optimize every (feature, seed) from scratch, ignoring an existing /input_max.",
)
@feature_selection_options(verb="optimize", with_max_features=False)
@click.option(
    "--seeds",
    type=int,
    multiple=True,
    default=(0,),
    show_default=True,
    help="Seed to optimize each feature from; repeat for several (--seeds 0 --seeds 1).",
)
def command(sae_path: Path, feature_ids: str | None, seeds: tuple[int, ...], **settings: object) -> bool:
    """Optimize a synthetic maximally-activating input per (feature, seed).

    Returns whether it optimized anything, as :func:`run_input_maximization` does.
    """
    configure_logging()
    return run_input_maximization(
        InputMaxConfig(
            sae_path=str(sae_path),
            feature_ids=resolve_feature_ids(feature_ids) if feature_ids else None,
            seeds=list(seeds),
            **settings,
        )
    )


def main(argv: list[str] | None = None) -> bool:
    return run_command(command, argv, prog_name="zeitgeist features input-max")


if __name__ == "__main__":
    main()
