#!/usr/bin/env python3

"""Caption SAE features from the shape clusters ``measure-geometricity`` already persisted.

A thin CLI over :func:`zeitgeist.features.captioning.run_captioning`, which documents what the
stage reads, buys, retries and writes back.

Example:
    uv run zeitgeist features caption-features \
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer6_4x_k4/final/inference \
        --feature-ids 1,2,4,40,43,55,91,92,99,103,709
"""

import inspect
from pathlib import Path

import click

from zeitgeist.cli._common import (
    configure_logging,
    feature_selection_options,
    resolve_feature_ids,
    run_command,
    sae_path_option,
)
from zeitgeist.features.captioning import run_captioning
from zeitgeist.paths import resolve_sae_path

#: Every flag defaults to the library's own default, which is what `features analyze` runs.
_DEFAULTS = {name: parameter.default for name, parameter in inspect.signature(run_captioning).parameters.items()}


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Caption SAE features from the shape clusters in /patch_clusters.",
)
@sae_path_option()
@feature_selection_options(verb="caption", max_features_default=None)
@click.option(
    "--max-clusters",
    type=click.IntRange(min=1),
    default=_DEFAULTS["max_clusters"],
    show_default=True,
    help=(
        "Cost guard: a feature with more shape clusters than this is recorded too_fragmented and "
        "captioned not at all. The clustering's size floor keeps the pipeline below it by construction."
    ),
)
@click.option("--model", default=None, help="Chat-completions model; unset uses features.captioning.MODEL.")
@click.option("--effort", default=None, help="Reasoning effort; unset uses features.captioning.EFFORT.")
@click.option(
    "--concurrency",
    type=click.IntRange(min=1),
    default=_DEFAULTS["concurrency"],
    show_default=True,
    help=(
        "Features captioned at once. These are threads, not processes: the work is entirely "
        "waiting on the API. Raise it to shorten a whole-SAE run, but the provider's rate limit "
        "is the real ceiling — past it the run just spends its time backing off."
    ),
)
@click.option(
    "--max-attempts",
    type=click.IntRange(min=1),
    default=_DEFAULTS["max_attempts"],
    show_default=True,
    help=(
        "Total tries per LLM call (the OpenAI SDK retries rate limits, timeouts and 5xx) before a feature "
        "is given up on. Each one costs money; keep it low."
    ),
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output root; unset writes <sae-path>/exploration/feature_captions",
)
@click.option(
    "--force",
    is_flag=True,
    help=(
        "Re-buy captions for features whose stored caption.json still matches this run. Without it, a "
        "record is reused only for the same clustering, captioned shapes, --model and --effort."
    ),
)
def command(sae_path: Path, feature_ids: str | None, max_features: int | None, force: bool, **settings: object) -> bool:
    """Caption every feature's activating-patch clusters. Returns whether it bought any.

    ``False`` means every caption came from the ``feature_<id>/caption.json`` cache, so no LLM
    was called and nothing new was learned.
    """
    configure_logging()
    # Unset --feature-ids and --max-features mean every feature, which the library resolves
    # against the SAE's d_sae.
    explicit = bool(feature_ids) or max_features is not None
    return run_captioning(
        resolve_sae_path(sae_path),
        feature_ids=resolve_feature_ids(feature_ids, max_features) if explicit else None,
        force=force,
        **settings,
    )


def main(argv: list[str] | None = None) -> bool:
    return run_command(command, argv, prog_name="zeitgeist features caption-features")


if __name__ == "__main__":
    main()
