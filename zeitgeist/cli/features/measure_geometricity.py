#!/usr/bin/env python3

"""Classify SAE features by activating-patch shape-cluster multiplicity (monogeometric, 2-geometric, or polygeometric).

Writes the per-feature verdict as ``geometricity_*`` columns in ``<SAE>/feature_analysis.h5``'s
``/properties`` and the per-cluster detail as its ``/patch_clusters`` table. The scan is sharded
over a process pool (``--workers``) and resumes where it left off; how that works lives with the
implementation, :func:`zeitgeist.features.geometricity.run_geometricity`.

Example:
    uv run zeitgeist features measure-geometricity \
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer6_4x_k4/final/inference
"""

from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

import click

from zeitgeist.cli._common import (
    configure_logging,
    feature_selection_options,
    resolve_feature_ids,
    run_command,
    sae_path_option,
    worker_options,
)
from zeitgeist.clustering.patches import (
    DEFAULT_DISTANCE_THRESHOLD_FACTOR,
    DEFAULT_LINKAGE_METHOD,
    DEFAULT_MAX_PATCHES,
    DEFAULT_MAX_SHIFT,
    DEFAULT_MIN_CLUSTER_FRACTION,
    DEFAULT_MIN_PATCHES,
    DEFAULT_PATCH_SIZE,
)
from zeitgeist.features.geometricity import DOMINANCE_THRESHOLD, GeometricityConfig, run_geometricity
from zeitgeist.io import get_d_sae, patch_size_for_sae
from zeitgeist.paths import resolve_sae_path


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "Classify SAE features as monogeometric, 2-geometric, or polygeometric from their "
        "activating-patch shape clusters."
    ),
)
@sae_path_option()
@feature_selection_options(verb="scan", max_features_default=None)
@click.option(
    "--force",
    is_flag=True,
    help="Re-classify from scratch, ignoring existing geometricity columns, /patch_clusters rows and parts.",
)
@worker_options(workers_help_verb="shard the live features over")
@click.option(
    "--patch-size",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Patch length in timesteps; unset reads it from the model the SAE was trained on "
        f"(16 for the Chronos encoders, 32 for TimesFM-3 / TiRex-2 / t0-beta, 1 for FlowState, "
        f"64 for TTM-R3). Default when the checkpoint records no model: {DEFAULT_PATCH_SIZE}."
    ),
)
@click.option(
    "--max-patches",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_PATCHES,
    show_default=True,
    help="Max activating patches pulled per feature.",
)
@click.option(
    "--min-patches",
    type=click.IntRange(min=1),
    default=DEFAULT_MIN_PATCHES,
    show_default=True,
    help="Skip features with fewer activating patches.",
)
# Every clustering knob below defaults to the one place the shipping configuration is written
# down, `zeitgeist.clustering.patches` -- a literal repeated here is a copy that drifts.
@click.option(
    "--max-shift",
    type=click.IntRange(min=0),
    default=DEFAULT_MAX_SHIFT,
    show_default=True,
    help="Largest relative shift the shape distance may align two patches at.",
)
@click.option(
    "--min-cluster-fraction",
    type=click.FloatRange(min=0),
    default=DEFAULT_MIN_CLUSTER_FRACTION,
    show_default=True,
    help="Clusters holding a smaller share of the feature's patches than this become 'diverse'.",
)
@click.option(
    "--linkage-method",
    default=DEFAULT_LINKAGE_METHOD,
    show_default=True,
    help="scipy.cluster.hierarchy.linkage method.",
)
@click.option(
    "--distance-threshold-factor",
    type=click.FloatRange(0, 1),
    default=DEFAULT_DISTANCE_THRESHOLD_FACTOR,
    show_default=True,
    help="Dendrogram cut height as a fraction of this feature's own max linkage distance.",
)
@click.option(
    "--mono-threshold",
    type=click.FloatRange(0, 1),
    default=DOMINANCE_THRESHOLD,
    show_default=True,
    help="Share of a feature's patches the largest cluster alone must reach to call it 'mono'.",
)
@click.option(
    "--duo-threshold",
    type=click.FloatRange(0, 1),
    default=DOMINANCE_THRESHOLD,
    show_default=True,
    help="Share of a feature's patches the largest TWO clusters must reach *summed* to call it "
    "'duo'; anything below is 'poly'.",
)
def command(
    sae_path: Path,
    feature_ids: str | None,
    max_features: int | None,
    force: bool,
    workers: int,
    threads_per_worker: int,
    patch_size: int | None,
    **knobs: object,
) -> bool:
    """Classify every requested feature. Returns whether it actually did that work.

    ``False`` means the stored verdicts already answered this exact question and were left untouched.
    """
    configure_logging()
    sae_path = resolve_sae_path(sae_path)
    return run_geometricity(
        sae_path,
        resolve_feature_ids(feature_ids, max_features, total=get_d_sae(sae_path)),
        _config(knobs, patch_size if patch_size is not None else patch_size_for_sae(sae_path)),
        workers=workers,
        threads_per_worker=threads_per_worker,
        force=force,
    )


def _config(params: Mapping[str, object], patch_size: int) -> GeometricityConfig:
    """The parsed flags as the library's config, at the already-resolved ``patch_size``.

    Every other field is the flag of the same name, so a knob added to the config only needs
    its flag declared above, not a third spelling here.
    """
    knobs = {f.name: params[f.name] for f in fields(GeometricityConfig) if f.name != "patch_size"}
    return GeometricityConfig(patch_size=patch_size, **knobs)


def main(argv: list[str] | None = None) -> bool:
    return run_command(command, argv, prog_name="zeitgeist features measure-geometricity")


if __name__ == "__main__":
    main()
