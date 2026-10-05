#!/usr/bin/env python3

"""Dump a time-series foundation model's activations for an HF dataset to HDF5.

Parses the command line and hands off to :func:`zeitgeist.data.dump.dump_activation_corpora`; the module
docstring there describes what the dump does, resumes and records.

`--data` is either a bare config name (single source, e.g. ``training_corpus_tsmixup_10m``) or a
JSON list of weighted source specs (a *probing mixture*, e.g. ``'[{"dataset":
"training_corpus_kernel_synth_1m","weight":1.0},{"dataset":"gift_eval_pretrain_2k",
"source":"gift_pretrain","weight":0.5}]'``) -- see :func:`zeitgeist.data.sources.parse_source_specs`.
`--activation-dtype` (default `float16`) sets the on-disk dtype a newly created activation
dataset gets; `--inference-dtype` (default: the adapter's own default) sets the precision the
model itself runs in.
"""

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command
from zeitgeist.data.dump import DumpSpec, dump_activation_corpora
from zeitgeist.data.sources import SeriesSourceSpec, parse_source_specs
from zeitgeist.models import DEFAULT_MODEL_ID, MODEL_SLUGS


def _source_specs(value: str) -> list[SeriesSourceSpec]:
    try:
        return parse_source_specs(value)
    except ValueError as error:  # pydantic's ValidationError included
        raise click.BadParameter(str(error)) from error


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Dump a foundation model's activations for an HF time-series dataset to HDF5.",
)
@click.option(
    "--data",
    required=True,
    callback=lambda ctx, param, value: _source_specs(value),
    help=(
        "A single source name (e.g. training_corpus_tsmixup_10m, an autogluon/chronos_datasets "
        "config), or a JSON list of weighted source specs to dump a probing mixture, e.g. "
        '\'[{"dataset":"training_corpus_kernel_synth_1m","weight":1.0},'
        '{"dataset":"gift_eval_pretrain_2k","source":"gift_pretrain","weight":0.5}]\'. '
        "weight is a share of series, not tokens."
    ),
)
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
    help="Seed for the mixture's series interleaving; irrelevant with a single source. Stamped "
    "into the corpus and checked on resume, so changing it on an existing corpus is refused.",
)
@click.option(
    "--model-id",
    default=DEFAULT_MODEL_ID,
    show_default=True,
    help=f"HuggingFace model id, or a slug from {sorted(MODEL_SLUGS)}.",
)
@click.option(
    "--block",
    multiple=True,
    required=True,
    help=(
        "Activation key to capture, e.g. encoder_block_9 (Chronos) or block_9 (the others); "
        "<prefix>_input is the model input, before the first block. Repeat for several "
        "(--block block_1 --block block_6): they share one forward pass per batch and land in one "
        "HDF5 file each."
    ),
)
@click.option(
    "--batch-size", type=click.IntRange(min=1), default=128, show_default=True, help="Batch size for inference."
)
@click.option(
    "--device",
    default=default_device,
    show_default="cuda:0 if CUDA is available, else cpu",
    help="Torch device the model runs on, e.g. cuda:3 to pick a specific card.",
)
@click.option(
    "--end-series",
    type=click.IntRange(min=1),
    default=None,
    help="Dump only the first N series total (split across sources by weight, for a mixture); "
    "unset dumps every series each source's weight entitles it to.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory to write the HDF5 files into (default: data/<model slug>).",
)
@click.option(
    "--activation-dtype",
    type=click.Choice(["float16", "float32"]),
    default="float16",
    show_default=True,
    help=(
        "On-disk dtype for the captured activations (halving the corpus at float16). Measured "
        "peaks are ~93 (Chronos-2), ~5 (Bolt), ~343 (TimesFM-3) and ~2e3 (Toto-2, deepest block) "
        "against float16's 65504; the dump aborts rather than write an overflow. Use "
        "float32 only if that guard trips."
    ),
)
@click.option(
    "--inference-dtype",
    type=click.Choice(["float16", "bfloat16", "float32"]),
    default=None,
    help=(
        "Precision the model runs in; unset uses the adapter's default (float16 for the "
        "Chronos encoders, float32 for TimesFM-3 / TiRex-2 / FlowState / Toto-2 / TTM-R3, whose "
        "forwards build float32 tensors internally or crash in reduced precision -- see each "
        "adapter's docstring; t0-beta keeps float32 weights but unset autocasts its forward to "
        "float16 below GPU compute capability 8.0 and bfloat16 at or above it, so pass float32 "
        "explicitly for a full-precision run). bfloat16 has no tensor cores on GPUs below "
        "compute capability 8.0 (e.g. V100s) and is emulated and slower than float32 there for "
        "every model but t0-beta, whose auto-pick avoids it on such hardware for exactly that "
        "reason."
    ),
)
def command(
    data: list[SeriesSourceSpec],
    seed: int,
    model_id: str,
    block: tuple[str, ...],
    batch_size: int,
    device: str,
    end_series: int | None,
    output_dir: Path | None,
    activation_dtype: str,
    inference_dtype: str | None,
) -> None:
    configure_logging()
    dump_activation_corpora(
        DumpSpec(
            model_id=model_id,
            specs=data,
            blocks=block,
            batch_size=batch_size,
            device=device,
            seed=seed,
            end_series=end_series,
            output_dir=output_dir,
            activation_dtype=activation_dtype,
            inference_dtype=inference_dtype,
        )
    )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist prepare-activations")


if __name__ == "__main__":
    main()
