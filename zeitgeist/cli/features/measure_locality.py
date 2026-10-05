#!/usr/bin/env python3

"""Measure hierarchical SAE feature locality in parallel across multiple GPUs.

The stage's defaults were revised over several rounds, each argued for by the sweep in
``docs/locality_measures.md`` and now documented at its own flag: the perturbation family
(``modulation`` -> ``shuffle`` -> back to ``modulation``, see ``--perturbation``), the
example-selection policy (``corpus`` -> ``strongest``, see ``--example-selection``), and the
instance-norm confound fix, which stopped being a choice at all and is now unconditional in
every :class:`~zeitgeist.locality.perturbation.Perturbation` (see that class's docstring).
The measurement itself lives in :func:`zeitgeist.locality.measure.run_locality_measurement`, and
every flag's default is :class:`~zeitgeist.locality.measure.LocalityConfig`'s, the recipe
``features analyze`` measures with -- each flag's name is the config field it sets.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, run_command, sae_path_option
from zeitgeist.io import EXAMPLE_SELECTIONS, FEATURE_ANALYSIS_FILENAME
from zeitgeist.locality.measure import LocalityConfig, run_locality_measurement

_DEFAULTS = {field.name: field.default for field in fields(LocalityConfig)}


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Measure hierarchical perturbation locality across one or more GPUs.",
)
@sae_path_option()
@click.option("--hdf5-path", type=click.Path(path_type=Path), required=True, help="Activation HDF5 corpus.")
@click.option(
    "--devices",
    multiple=True,
    required=True,
    help="Worker device, one worker each; repeat for several, e.g. --devices cuda:0 --devices cuda:1.",
)
@click.option(
    "--model-id",
    default=_DEFAULTS["model_id"],
    help="Model id to load; unset (the default) reads it from the SAE checkpoint's provenance.",
)
@click.option(
    "--inference-dtype",
    default=_DEFAULTS["inference_dtype"],
    type=click.Choice(["float16", "bfloat16", "float32"]),
    help=(
        "Precision the model runs in; unset uses the adapter's default (float16 for the "
        "Chronos encoders, float32 for TimesFM-3 / TiRex-2 / FlowState / Toto-2 / TTM-R3; "
        "t0-beta keeps float32 weights but autocasts its forward to float16/bfloat16 by GPU "
        "compute capability unless float32 is passed explicitly -- see "
        "zeitgeist.cli.prepare_activations)."
    ),
)
@click.option(
    "--feature-batch-size",
    type=click.IntRange(min=1),
    default=_DEFAULTS["feature_batch_size"],
    show_default=True,
    help="Features per resumable worker batch; 200+ matches the original notebook's efficient batching.",
)
@click.option(
    "--model-batch-size",
    type=click.IntRange(min=1),
    default=_DEFAULTS["model_batch_size"],
    show_default=True,
    help=(
        "Perturbed time series per model forward pass. Default lowered from an earlier "
        "1024: at batch 1024 a model with group self-attention (over the batch axis) alone "
        "already OOMs a 32 GB V100 on deeper blocks, before this stage's own memory is even "
        "counted, so 1024 was never actually usable in production there. 512 is the "
        "measured-safe ceiling on a full-depth float32 capture on that hardware; a "
        "float16-running model leaves further headroom on top of that. Reduce this if a "
        "worker still runs out of GPU memory on a shared card."
    ),
)
@click.option(
    "--seed",
    type=int,
    default=_DEFAULTS["seed"],
    show_default=True,
    help="Perturbation seed; the default is `features analyze`'s, so a standalone run reproduces the pipeline's.",
)
@click.option(
    "--max-hops",
    type=click.IntRange(min=0),
    default=_DEFAULTS["max_hops"],
    show_default=True,
    help="Largest preserved-neighborhood hop count.",
)
@click.option(
    "--perturbation",
    type=click.Choice(("modulation", "shuffle", "hybrid")),
    default=_DEFAULTS["perturbation"],
    show_default=True,
    help=(
        "Perturbation family used to probe locality. 'modulation' is the default because "
        "it is the family that does not take the input off-distribution: a distance-ramped "
        "sine plus noise leaves something that still looks like a plausible time series, "
        "where permuting patches hands the model a series unlike anything it was trained "
        "on. A survival verdict only means something if the perturbed context is one the "
        "forecaster can sensibly be asked about in the first place -- see "
        "docs/locality_measures.md."
    ),
)
@click.option(
    "--amplitude-frac",
    type=float,
    default=_DEFAULTS["amplitude_frac"],
    show_default=True,
    help="Modulation amplitude: dimensionless on the multiplicative channel, a fraction of the series' std on the additive one.",
)
@click.option(
    "--temperature",
    type=float,
    default=_DEFAULTS["temperature"],
    show_default=True,
    help="Steepness of the modulation's distance ramp.",
)
@click.option(
    "--noise-frac",
    type=float,
    default=_DEFAULTS["noise_frac"],
    show_default=True,
    help="Modulation noise amplitude, scaled per channel like --amplitude-frac.",
)
@click.option(
    "--example-selection",
    type=click.Choice(EXAMPLE_SELECTIONS),
    default=_DEFAULTS["example_selection"],
    show_default=True,
    help=(
        "Which of a feature's indexed firing examples to test. The index stores far more "
        "than the binomial test consumes, and 'corpus' order is an unbiased draw from the "
        "feature's firing distribution -- which is dominated by barely-above-threshold "
        "firings whose survival measures the gate's margin, not the receptive field. "
        "'strongest' takes the top ones by peak activation instead."
    ),
)
@click.option(
    "--readout",
    type=click.Choice(("fired", "ratio")),
    default=_DEFAULTS["readout"],
    show_default=True,
    help="'fired': the gate stayed open. 'ratio': the latent kept --ratio-tolerance of its clean activation.",
)
@click.option(
    "--ratio-tolerance",
    type=click.FloatRange(0, 1),
    default=_DEFAULTS["ratio_tolerance"],
    show_default=True,
    help="Fraction of clean activation counted as 'kept' (--readout ratio).",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Analysis HDF5 file to write the /locality group into.",
)
@click.option("--force", is_flag=True, help="Discard existing results and resume shards.")
def command(
    sae_path: Path, hdf5_path: Path, devices: tuple[str, ...], output: Path | None, force: bool, **knobs: object
) -> bool:
    """Measure hierarchical perturbation locality. Returns whether it actually did that work.

    ``False`` means the stored ``/locality`` already answered this exact question and was reused.
    """
    configure_logging()
    sae_path = sae_path.resolve()
    output_path = (output or sae_path / FEATURE_ANALYSIS_FILENAME).resolve()
    return run_locality_measurement(
        sae_path, hdf5_path.resolve(), output_path, _config(knobs), devices=list(devices), force=force
    )


def _config(params: Mapping[str, object]) -> LocalityConfig:
    """The parsed flags as the library's config (``--model-id``/``--inference-dtype`` still unresolved).

    Every field is the flag of the same name, so a knob added to the config only needs its flag.
    """
    return LocalityConfig(**{name: params[name] for name in _DEFAULTS})


def main(argv: list[str] | None = None) -> bool:
    return run_command(command, argv, prog_name="zeitgeist features measure-locality")


if __name__ == "__main__":
    main()
