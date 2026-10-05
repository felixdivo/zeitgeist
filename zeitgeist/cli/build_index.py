#!/usr/bin/env python3

"""Evaluate an SAE checkpoint and build its offline feature index in one corpus pass.

The options and the one call into :func:`zeitgeist.io.build_index.build_feature_index`, whose
module docstring documents what is written (``/firing_index``, ``/activation_mask``,
``/known_concepts``, ``sae_core_metrics.json``), when each half is reused, and why. The scan-sizing
options are declared once here (:func:`index_options`) and shared with ``features analyze`` and
``train-and-build-index``, which hand the parsed values to the same library function via
:func:`scan_config`.

Example:
    uv run zeitgeist build-index \\
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer9_4x_k4/final/inference \\
        --hdf5-path data/chronos2/training_corpus_kernel_synth_1m+gifteval_pretrain_subset_5k_encoder_block_9.hdf5
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command, sae_path_option
from zeitgeist.features import known_concepts_generator
from zeitgeist.io.build_index import build_feature_index
from zeitgeist.io.corpus_scan import IndexScanConfig
from zeitgeist.io.feature_analysis import FEATURE_ANALYSIS_FILENAME
from zeitgeist.paths import DEFAULT_SEED


def index_options[F: Callable](f: F) -> F:
    """The options that size the evaluate + index work.

    Shared with ``train-and-build-index`` and ``features analyze`` so the defaults are declared
    once. Each option's name is an :class:`IndexScanConfig` field, which is what
    :func:`scan_config` builds from. Excludes the flags those commands derive themselves
    (``--sae-path``, ``--output``), the ones their own commands already own (``--device``,
    ``--seed``), and ``--known-concepts-path`` (:func:`known_concepts_option`), which only this
    command and ``train-and-build-index`` expose — ``features analyze`` takes its default.
    """
    f = click.option(
        "--end-series",
        type=click.IntRange(min=1),
        default=None,
        help="Final series index to scan, exclusive; unset scans the full corpus. Useful for smoke tests.",
    )(f)
    f = click.option(
        "--start-series", type=click.IntRange(min=0), default=0, show_default=True, help="First series index to scan."
    )(f)
    f = click.option(
        "--batch-series",
        type=click.IntRange(min=1),
        default=256,
        show_default=True,
        help=(
            "Series loaded and encoded per batch. The merged encode holds a transient "
            "(batch_series * n_patches, d_sae) latent tensor — the command's peak GPU "
            "allocation — so lower this if memory-bound."
        ),
    )(f)
    f = click.option(
        "--sample-fraction",
        type=click.FloatRange(0, 1, min_open=True),
        default=0.1,
        show_default=True,
        help="Fraction of the scanned [start, end) window to sample for the activation mask.",
    )(f)
    f = click.option(
        "--target-examples",
        type=click.IntRange(min=1),
        default=2000,
        show_default=True,
        help=(
            "Per-feature cap on firing examples to keep. One example is one series the feature "
            "fired in (however many of its patches fired), drawn as a uniform random sample "
            "of the feature's firing series over the scanned window."
        ),
    )(f)
    return f


def known_concepts_option[F: Callable](f: F) -> F:
    """The ``--known-concepts-path`` option, the concept pass's only input."""
    return click.option(
        "--known-concepts-path",
        type=click.Path(path_type=Path),
        default=None,
        help=(
            "Labelled synthetic concept corpus encoded into /known_concepts after the scan. "
            "Unset picks the corpus matching the SAE's model patch size "
            f"({known_concepts_generator.known_concepts_path(16).name} for the Chronos encoders). "
            "Skipped with a warning when the file is absent, and skipped when /known_concepts "
            "already exists, was built from the same corpus (sha256), patch size and --seed, and "
            "the corpus scan did not re-run, unless --force."
        ),
    )(f)


def _declared_options(*decorators: Callable[[Callable], Callable]) -> list[click.Option]:
    """The Click options a stack of option decorators declares, in command-line order."""

    def holder() -> None: ...

    for decorator in decorators:
        holder = decorator(holder)
    return list(reversed(holder.__click_params__))


#: The index-sizing options as Click declares them above -- what :func:`scan_config` reads and
#: :func:`add_index_arguments` mirrors into argparse.
_INDEX_OPTIONS = _declared_options(index_options)
#: Their parameter names, which are also :class:`IndexScanConfig` field names.
INDEX_OPTION_NAMES = tuple(option.name for option in _INDEX_OPTIONS)


def scan_config(params: Mapping[str, object], *, seed: int, device: str) -> IndexScanConfig:
    """The library's scan config from a command's parsed :func:`index_options` values."""
    return IndexScanConfig(**{name: params[name] for name in INDEX_OPTION_NAMES}, seed=seed, device=device)


def add_index_arguments(parser: argparse.ArgumentParser) -> None:
    """Add :func:`index_options` and :func:`known_concepts_option` to an argparse parser.

    For ``train-and-build-index``, whose parser is ``train``'s registry-driven argparse one, which
    Click decorators cannot compose into. Each argument is generated from the Click option itself
    -- flag, default, help, and its Click type for conversion -- so the two commands cannot drift.
    """
    for option in (*_INDEX_OPTIONS, *_declared_options(known_concepts_option)):

        def convert(value: str, option: click.Option = option) -> object:
            try:
                return option.type.convert(value, option, None)
            except click.BadParameter as error:
                raise argparse.ArgumentTypeError(error.message) from error

        convert.__name__ = option.type.name  # what argparse names in an "invalid <type> value" error
        parser.add_argument(*option.opts, dest=option.name, type=convert, default=option.default, help=option.help)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "Build an SAE's offline firing index and activation mask in one corpus pass, then "
        "measure its known-concept response."
    ),
)
@sae_path_option()
@click.option(
    "--hdf5-path",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Activation HDF5 corpus to scan; unset derives "
        "data/<model slug>/training_corpus_<DEFAULT_TRAINING_MIX>_<block>.hdf5 from the SAE's own "
        "provenance (model + activation key)."
    ),
)
@click.option(
    "--device",
    default=default_device,
    show_default="cuda:0 if CUDA is available, else cpu",
    help="Torch device for SAE encoding.",
)
@click.option(
    "--seed",
    type=int,
    default=DEFAULT_SEED,
    show_default=True,
    help="Seed for the mask series sample, the firing-index reservoir and the concept examples.",
)
@index_options
@known_concepts_option
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help=f"Output path; unset writes <sae-path>/{FEATURE_ANALYSIS_FILENAME}.",
)
@click.option(
    "--force", is_flag=True, help="Rebuild every group this command owns, including the ones that already exist."
)
@click.option(
    "--core-metrics-only",
    is_flag=True,
    help=(
        "Only refresh sae_core_metrics.json (reconstruction/sparsity summary and top-k FVU "
        "curve) from a short prefix of the corpus, then exit -- skips /firing_index, "
        "/activation_mask and /known_concepts entirely and never touches feature_analysis.h5. "
        "For cheaply refreshing an already-indexed checkpoint's reconstruction metrics "
        "without hours of redundant corpus scanning."
    ),
)
def command(
    sae_path: Path,
    hdf5_path: Path | None,
    device: str,
    seed: int,
    known_concepts_path: Path | None,
    output: Path | None,
    force: bool,
    core_metrics_only: bool,
    **sizing: object,
) -> bool:
    configure_logging()
    return build_feature_index(
        sae_path,
        scan_config(sizing, seed=seed, device=device),
        hdf5_path=hdf5_path,
        concepts_path=known_concepts_path,
        output_path=output,
        force=force,
        core_metrics_only=core_metrics_only,
    )


def main(argv: list[str] | None = None) -> bool:
    return run_command(command, argv, prog_name="zeitgeist build-index")


if __name__ == "__main__":
    main()
