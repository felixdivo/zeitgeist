#!/usr/bin/env python3

"""Compare the shape-clustering configurations `measure-geometricity` could be run with.

Runs every configuration of the sweep (metric, cut, linkage, and the two "diverse" cutoffs)
over the same sample of features, and renders one self-contained `report.html` next to the
`cluster_sweep.h5` that holds the raw outcome. Nothing is written into `feature_analysis.h5`
and no LLM is called: this asks what the pipeline *would* produce, it does not change it.

The sweep is the expensive half and the report the cheap one, so the artifact is kept: a
re-run whose feature selection, patch and browser settings match the ones the artifact records
re-renders the report from it; any mismatch (or `--force`) clusters again.

Example:
    uv run zeitgeist compare cluster-sweep \
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer6_4x_k4/final/inference
"""

import logging
from pathlib import Path

import click

from zeitgeist.cli._common import (
    configure_logging,
    resolve_feature_ids,
    run_command,
    sae_path_option,
    worker_options,
)
from zeitgeist.clustering.patches import DEFAULT_MAX_PATCHES, DEFAULT_MIN_PATCHES
from zeitgeist.io import patch_size_for_sae
from zeitgeist.paths import resolve_sae_path

logger = logging.getLogger("cluster_sweep")


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Sweep the activating-patch clustering knobs and compare the outcomes.",
)
@sae_path_option()
@worker_options(workers_help_verb="shard the sampled features over")
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output root; unset writes <sae-path>/exploration/cluster_sweep",
)
@click.option(
    "--n-features", type=click.IntRange(min=1), default=100, show_default=True, help="Features to sample for the sweep."
)
@click.option(
    "--feature-ids",
    type=str,
    default=None,
    help="Comma-separated explicit feature IDs to sweep instead of a random sample.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Seed for the feature sample.")
@click.option(
    "--patch-size",
    type=click.IntRange(min=1),
    default=None,
    help="Patch length in timesteps; unset reads it from the model the SAE was trained on.",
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
@click.option(
    "--browser-features",
    type=click.IntRange(min=0),
    default=40,
    show_default=True,
    help=(
        "Features whose per-cluster shapes go into the report's browser. Each one is re-clustered "
        "under every configuration for its medoids and envelopes, and adds roughly 95 KB to the HTML."
    ),
)
@click.option(
    "--browser-feature-ids",
    type=str,
    default=None,
    help=(
        "Comma-separated feature IDs for the browser instead of the knob-sensitivity spread. Each must "
        "be one the sweep holds (in --feature-ids, or the sample, with enough activating patches)."
    ),
)
@click.option(
    "--browser-clusters",
    type=click.IntRange(min=1),
    default=12,
    show_default=True,
    help=(
        "Cluster ranks per configuration kept for the browser, on top of the diverse bucket, "
        "which is always kept. The browser then draws only those holding 2% or more of the "
        "patches, and 12 ranks leaves under 4% of cells truncated before that floor bites."
    ),
)
@click.option(
    "--report-only",
    is_flag=True,
    help="Re-render the report from an existing cluster_sweep.h5 without clustering again.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Re-run the sweep even if cluster_sweep.h5 was built for exactly this request (otherwise it is reused).",
)
def command(
    sae_path: Path,
    output_dir: Path | None,
    feature_ids: str | None,
    browser_feature_ids: str | None,
    patch_size: int | None,
    report_only: bool,
    **sweep: object,
) -> None:
    configure_logging()

    from zeitgeist.clustering.sweep import SWEEP_FILENAME, run_cluster_sweep
    from zeitgeist.clustering.sweep_report import build_sweep_report

    sae_path = resolve_sae_path(sae_path)
    output_dir = (output_dir or sae_path / "exploration" / "cluster_sweep").resolve()
    artifact_path = output_dir / SWEEP_FILENAME
    if report_only:
        if not artifact_path.exists():
            raise FileNotFoundError(f"--report-only needs an existing sweep: {artifact_path}")
    else:
        run_cluster_sweep(
            sae_path,
            artifact_path,
            # Which patches exist is not a knob this sweep varies, so it extracts them on the same
            # grid `features measure-geometricity` does -- the model's own.
            patch_size=patch_size if patch_size is not None else patch_size_for_sae(sae_path),
            feature_ids=resolve_feature_ids(feature_ids) if feature_ids else None,
            browser_feature_ids=resolve_feature_ids(browser_feature_ids) if browser_feature_ids else None,
            **sweep,
        )
    logger.info("Sweep artifact: %s", artifact_path)
    logger.info("Report: %s", build_sweep_report(artifact_path, output_dir / "report.html"))


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist compare cluster-sweep")


if __name__ == "__main__":
    main()
