#!/usr/bin/env python3

"""Sweep and compare every locality-measurement method/setting on one SAE.

The options and the one call into :func:`zeitgeist.locality.sweep.run_locality_sweep`, which drives
:mod:`zeitgeist.locality.study`: runs a chosen set of :class:`~zeitgeist.locality.study.
StudyVariant` recipes (perturbation families and strengths, plus the attribution methods) across
a range of preserved-neighborhood hops, and writes the tidy result to a single
``locality_sweep.h5`` next to the SAE. Unlike ``zeitgeist features measure-locality`` (which
answers "is this feature local?" with one fixed recipe), this command exists to attribute that
answer to a cause -- which perturbation, how strong, with or without the instance-norm fix.

Example:
    uv run zeitgeist compare locality-sweep \\
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer6_4x_k4/final/inference \\
        --hdf5-path data/chronos2/training_corpus_kernel_synth_1m+gifteval_pretrain_subset_5k_encoder_block_6.hdf5

``--variants`` defaults to ``all``, so this one command sweeps both the core perturbation-family
comparison and the strength grid and renders them into a single consolidated report -- no
separate ``--variants strength`` run and no merge step needed afterwards.
"""

from __future__ import annotations

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command, sae_path_option
from zeitgeist.io import EXAMPLE_SELECTIONS
from zeitgeist.locality.measure import DEFAULT_LOCALITY_SEED
from zeitgeist.locality.methods import ALPHA, DEFAULT_EXAMPLES_PER_FEATURE, RHO
from zeitgeist.locality.study import StudySpec, resolve_study_path, select_study_variants
from zeitgeist.locality.sweep import VARIANT_POOLS, merge_locality_shards, resolve_variants, run_locality_sweep


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Sweep and compare the locality measures (shuffle / modulation / hybrid / gradient / attention) on one SAE.",
)
@sae_path_option()
@click.option("--hdf5-path", type=click.Path(path_type=Path), required=True, help="Activation HDF5 corpus.")
@click.option(
    "--device",
    default=default_device,
    show_default="cuda:0 if CUDA is available, else cpu",
    help="Torch device to run on.",
)
@click.option(
    "--model-id",
    default=None,
    help=(
        "Model id to load; unset reads it from the SAE checkpoint's provenance. The "
        "attention and gradient variants are Chronos-2-only and raise for other models."
    ),
)
@click.option(
    "--variants",
    type=click.Choice(VARIANT_POOLS),
    default="all",
    show_default=True,
    help="Which variant set to sweep: core_variants(), strength_variants(), or both -- 'all' "
    "is what renders the consolidated report (both sections) from one run; 'core' or "
    "'strength' alone are for sharding the cost down (see --only-variants/--merge).",
)
@click.option(
    "--only-variants",
    multiple=True,
    metavar="NAME",
    help="Restrict the run to this variant of the --variants pool (repeat for several). Give each device a "
    "disjoint slice to shard one sweep across GPUs, then combine them with --merge.",
)
@click.option(
    "--merge",
    multiple=True,
    type=click.Path(path_type=Path),
    metavar="SHARD",
    help="Combine this shard study (repeat for each) into --output and report on the result, instead of "
    "running a sweep. All other sweep options are ignored.",
)
@click.option(
    "--hops",
    type=click.IntRange(min=0),
    multiple=True,
    default=(0, 1, 2, 3),
    show_default=True,
    help="Preserved-neighborhood hop count to measure; repeat for several (--hops 1 --hops 2).",
)
@click.option(
    "--examples-per-feature",
    type=click.IntRange(min=1),
    default=DEFAULT_EXAMPLES_PER_FEATURE,
    show_default=True,
    help="Indexed firing examples sampled per feature (default: measure-locality's own K).",
)
@click.option(
    "--example-selection",
    type=click.Choice(EXAMPLE_SELECTIONS),
    default="strongest",
    show_default=True,
    help=(
        "Which of a feature's indexed firing examples to test. Defaults to what the "
        "production stage runs; pass 'corpus' to sweep the selection policy itself."
    ),
)
@click.option(
    "--n-features",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Common/dense features to study (0 means every common/dense feature).",
)
@click.option(
    "--ratio-tolerance",
    type=click.FloatRange(0, 1),
    default=0.5,
    show_default=True,
    help="Fraction of clean activation counted as 'kept'.",
)
@click.option(
    "--rho",
    type=click.FloatRange(0, 1),
    default=RHO,
    show_default=True,
    help="Null-hypothesis firing-preservation rate.",
)
@click.option(
    "--alpha",
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    default=ALPHA,
    show_default=True,
    help="One-sided binomial test significance level.",
)
@click.option(
    "--seed",
    type=int,
    default=DEFAULT_LOCALITY_SEED,
    show_default=True,
    help="Shared random seed; the default is the pipeline's, so the default variant reproduces the stage.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=256,
    show_default=True,
    help="Perturbed series per model forward pass.",
)
@click.option(
    "--attribution-batch-size",
    type=click.IntRange(min=1),
    default=32,
    show_default=True,
    help="Series per forward pass for gradient/attention.",
)
@click.option(
    "--erf-coverage",
    type=click.FloatRange(0, 1, min_open=True),
    default=0.95,
    show_default=True,
    help="Attribution mass coverage for the effective-radius summary.",
)
@click.option("--store-examples/--no-store-examples", default=True, help="Whether to store per-example detail.")
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Study HDF5 to write; defaults to <SAE>/locality_sweep/locality_sweep.h5.",
)
@click.option("--force", is_flag=True, help="Recompute even if the output already exists.")
@click.option("--report/--no-report", default=True, help="Whether to render the study report after saving.")
@click.option(
    "--gallery-features",
    type=click.IntRange(min=0),
    default=6,
    show_default=True,
    help="Features to illustrate in the example-series gallery (0 disables it).",
)
def command(
    sae_path: Path,
    hdf5_path: Path,
    device: str,
    model_id: str | None,
    variants: str,
    only_variants: tuple[str, ...],
    merge: tuple[Path, ...],
    hops: tuple[int, ...],
    n_features: int,
    output: Path | None,
    force: bool,
    report: bool,
    gallery_features: int,
    **spec: object,
) -> None:
    configure_logging()
    sae_path = sae_path.resolve()
    output_path = (output or resolve_study_path(sae_path)).resolve()
    if merge:
        merge_locality_shards(merge, output_path, report=report)
        return
    pool = resolve_variants(variants)
    run_locality_sweep(
        sae_path,
        hdf5_path.resolve(),
        output_path,
        StudySpec(
            variants=select_study_variants(only_variants, pool) if only_variants else pool,
            hops=hops,
            n_features=n_features or None,  # 0: every common/dense feature
            **spec,
        ),
        device=device,
        model_id=model_id,
        force=force,
        report=report,
        gallery_features=gallery_features,
    )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist compare locality-sweep")


if __name__ == "__main__":
    main()
