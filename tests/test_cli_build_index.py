"""``zeitgeist build-index``: its flags reach ``build_feature_index`` as one scan config.

The staleness guard itself is the library's, tested in ``test_io_build_index.py``.
"""

from pathlib import Path
from unittest import mock

import click
import pytest
from conftest import parse_cli

from zeitgeist.cli import build_index
from zeitgeist.io.corpus_scan import IndexScanConfig
from zeitgeist.paths import DEFAULT_SEED


def test_flags_reach_the_library_as_one_scan_config() -> None:
    with mock.patch.object(build_index, "build_feature_index", return_value=False) as build:
        did_work = build_index.main(
            [
                "--sae-path",
                "sae",
                "--device",
                "cpu",
                "--seed",
                "3",
                "--end-series",
                "40",
                "--known-concepts-path",
                "c.h5",
            ]
        )

    assert did_work is False  # the library's verdict is the command's
    (sae_path, scan), kwargs = build.call_args
    assert sae_path == Path("sae")
    assert scan == IndexScanConfig(
        target_examples=2000, batch_series=256, start_series=0, end_series=40, sample_fraction=0.1, seed=3, device="cpu"
    )
    assert kwargs == {
        "hdf5_path": None,
        "concepts_path": Path("c.h5"),
        "output_path": None,
        "force": False,
        "core_metrics_only": False,
    }


def test_seed_defaults_to_the_pipeline_seed() -> None:
    assert parse_cli(build_index.command, "--sae-path", "sae").seed == DEFAULT_SEED


@pytest.mark.parametrize(
    "bad", [["--target-examples", "0"], ["--batch-series", "0"], ["--sample-fraction", "0"], ["--start-series", "-1"]]
)
def test_sizes_that_scan_nothing_are_usage_errors(bad: list[str]) -> None:
    with pytest.raises(click.BadParameter):
        parse_cli(build_index.command, "--sae-path", "sae", *bad)
