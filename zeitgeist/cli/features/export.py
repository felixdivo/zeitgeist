#!/usr/bin/env python3

"""Export a checkpoint's full feature analysis into one portable, self-documenting HDF5 file.

Pulls every SAE feature's ``/properties`` row — every frequency class, unfiltered — and, where
``measure-geometricity`` has run, its ``/patch_clusters`` rows (per-cluster medoid/envelope
shapes, plus LLM captions where ``caption-features`` has run) out of ``<SAE>/feature_analysis.h5``
and repackages them into ``<SAE>/export/feature_export.h5``. Every group carries a ``description``
attr and the root carries checkpoint provenance, so the file can be read and understood by anyone
without the zeitgeist library or its docs.

Pass ``--data-dir`` to additionally encode externally-supplied time series through this
checkpoint's model + SAE and export the resulting sparse per-token activation grid to
``<SAE>/export/sae_activations.h5``. Every ``*.json`` file in that directory holds a list of
records ``{"signal": [...], "class": ...}``; every series across every file must share one
length, since they are all stacked into one ``(n_series, n_tokens, d_sae)`` array with a
``source_file`` column recording which input file each row came from.

Examples:
    uv run zeitgeist features export --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer6_4x_k4/final/inference
    uv run zeitgeist features export --sae-path <SAE> --data-dir data/bongard/BP1-BP40_1000
"""

from __future__ import annotations

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command, sae_path_option
from zeitgeist.io.export import STORE_DTYPES, export_activation_map, export_properties_bundle
from zeitgeist.paths import resolve_sae_path


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=__doc__,
)
@sae_path_option()
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory. Defaults to <sae-path>/export.",
)
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Directory of *.json series files to additionally encode into a sparse activation-map "
        "export (sae_activations.h5). Optional; without it only feature_export.h5 "
        "(/properties + /patch_clusters) is written."
    ),
)
@click.option(
    "--device",
    default=default_device,
    show_default="cuda:0 if CUDA is available, else cpu",
    help="Torch device for encoding. Only used with --data-dir.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=256,
    show_default=True,
    help="Series per model forward pass. Only used with --data-dir.",
)
@click.option(
    "--dtype",
    type=click.Choice(sorted(STORE_DTYPES)),
    default="float16",
    show_default=True,
    help="Stored activation dtype. Only used with --data-dir.",
)
@click.option(
    "--keep-all-features",
    is_flag=True,
    help="Store every SAE feature in the activation map, including ones the SAE itself considers rare or dead.",
)
def command(
    sae_path: Path,
    out_dir: Path | None,
    data_dir: Path | None,
    device: str,
    batch_size: int,
    dtype: str,
    keep_all_features: bool,
) -> None:
    configure_logging()
    sae_path = resolve_sae_path(sae_path)
    out_dir = out_dir if out_dir is not None else sae_path / "export"
    export_properties_bundle(sae_path, out_dir / "feature_export.h5")
    if data_dir is not None:
        export_activation_map(
            sae_path,
            data_dir,
            out_dir / "sae_activations.h5",
            device=device,
            batch_size=batch_size,
            store_dtype=STORE_DTYPES[dtype],
            keep_all_features=keep_all_features,
        )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist features export")


if __name__ == "__main__":
    main()
