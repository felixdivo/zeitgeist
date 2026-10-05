#!/usr/bin/env python3

"""Derive every feature property of a trained SAE in one pass, into one ``feature_analysis.h5``.

The options and the one call into :func:`zeitgeist.features.pipeline.run_analysis`, whose module
docstring lists the stages, what each writes, and how a bare re-run becomes a no-op chain that
just re-renders the report.

Example:
    uv run zeitgeist features analyze \\
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer6_4x_k4/final/inference \\
        --hdf5-path data/chronos2/training_corpus_kernel_synth_1m+gifteval_pretrain_subset_5k_encoder_block_6.hdf5 \\
        --devices cuda:0 --devices cuda:1
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import click

from zeitgeist.cli import build_index
from zeitgeist.cli._common import configure_logging, default_device, run_command, sae_path_option
from zeitgeist.features.pipeline import AnalysisConfig, run_analysis
from zeitgeist.locality.measure import LocalityConfig
from zeitgeist.paths import DEFAULT_SEED

_LOCALITY_DEFAULTS = {field.name: field.default for field in fields(LocalityConfig)}


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Derive every feature property of a trained SAE into one feature_analysis.h5.",
)
@sae_path_option()
@click.option(
    "--hdf5-path",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Activation HDF5 corpus scanned by the firing index, mask, locality, geometricity; "
        "unset derives it from the SAE's own provenance (model + activation key), same as "
        "build-index's own default."
    ),
)
@click.option(
    "--device",
    default=None,
    help=(
        "Torch device for single-GPU steps (build-index, input-max, GIFT-Eval, ...). Unset: the "
        "first of --devices if given, else cuda:0 if CUDA is available, else cpu."
    ),
)
@click.option(
    "--devices",
    multiple=True,
    help="Device for the multi-GPU locality step, one worker each; repeat for several. Defaults to --device.",
)
@click.option("--seed", type=int, default=DEFAULT_SEED, show_default=True, help="Shared random seed.")
@click.option(
    "--max-hops",
    type=click.IntRange(min=0),
    default=_LOCALITY_DEFAULTS["max_hops"],
    show_default=True,
    help="Largest preserved-neighborhood hop for locality.",
)
@click.option(
    "--model-batch-size",
    type=click.IntRange(min=1),
    default=_LOCALITY_DEFAULTS["model_batch_size"],
    show_default=True,
    help=(
        "Locality's perturbed series per model forward pass (measure-locality's --model-batch-size). "
        "Lower this when a locality worker's GPU is shared with something else and runs out "
        "of memory mid-forward-pass rather than at the predictable, sized-up-front index scan."
    ),
)
@click.option(
    "--inference-dtype",
    default=None,
    type=click.Choice(["float16", "bfloat16", "float32"]),
    help="Locality's model precision (measure-locality's --inference-dtype); unset uses the adapter's own default.",
)
@click.option(
    "--max-features",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Feature IDs 0..max-features-1 scanned/optimized by geometricity, captions (if enabled), and "
        "input-max (if enabled); unset (default) covers the whole SAE. Captioning an uncapped run calls "
        "an LLM per common/dense feature — costs real money."
    ),
)
@build_index.index_options  # --sample-fraction lives here
@click.option("--with-captions", is_flag=True, help="Also run the LLM captioning step (costs money).")
@click.option("--with-input-max", is_flag=True, help="Also run input-max for all features (slow).")
@click.option(
    "--with-gift-eval",
    is_flag=True,
    help="Also run the GIFT-Eval nCRPS-degradation sweep into /gift_eval (GPU, ~1.6 GB download, slow).",
)
@click.option(
    "--gift-eval-datasets",
    default="default",
    show_default=True,
    help=(
        "'default' (curated ~15-config subset spanning small/medium/large dataset scale), "
        "'all' (the full 55-config sweep), or a comma/space list of GIFT-Eval datasets."
    ),
)
@click.option(
    "--gift-eval-terms",
    default="short",
    show_default=True,
    help="Subset of 'short medium long' for GIFT-Eval.",
)
@click.option(
    "--gift-eval-skip-repro-check",
    is_flag=True,
    help="Skip loading the published Chronos-2 baseline for the GIFT-Eval cross-check.",
)
@click.option("--force", is_flag=True, help="Rebuild every step even if its group already exists.")
def command(
    sae_path: Path,
    device: str | None,
    devices: tuple[str, ...],
    seed: int,
    max_hops: int,
    model_batch_size: int,
    inference_dtype: str | None,
    **params: object,
) -> None:
    configure_logging()
    # A caller that names its cards (the scheduler passes only `--devices cuda:N`) means every
    # step to run there, not on cuda:0 behind another job's back.
    device = device or (devices[0] if devices else default_device())
    sizing = {option: params.pop(option) for option in build_index.INDEX_OPTION_NAMES}
    run_analysis(
        AnalysisConfig(
            scan=build_index.scan_config(sizing, seed=seed, device=device),
            devices=devices,
            locality=LocalityConfig(
                max_hops=max_hops, seed=seed, model_batch_size=model_batch_size, inference_dtype=inference_dtype
            ),
            sae_path=sae_path,
            **params,
        )
    )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist features analyze")


if __name__ == "__main__":
    main()
