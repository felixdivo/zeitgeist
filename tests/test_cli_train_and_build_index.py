"""``zeitgeist train-and-build-index`` takes build-index's sizing flags from build-index's own Click
declaration, so the two commands' defaults cannot drift apart, and hands them to the library."""

from pathlib import Path
from unittest import mock

from conftest import parse_cli

from zeitgeist.cli import build_index, train_and_build_index

_TRAIN_ARGV = ["tsae", "--checkpoint-dir", "/tmp/sae", "--hdf5-path", "/tmp/corpus.hdf5"]


def test_index_flags_default_exactly_like_build_index() -> None:
    combined = train_and_build_index._parse_args(_TRAIN_ARGV)
    alone = parse_cli(build_index.command, "--sae-path", "/tmp/sae")
    for name in build_index.INDEX_OPTION_NAMES:
        assert getattr(combined, name) == getattr(alone, name), name
    assert combined.known_concepts_path is None


def test_index_flags_convert_through_their_click_types() -> None:
    args = train_and_build_index._parse_args(
        [*_TRAIN_ARGV, "--target-examples", "7", "--sample-fraction", "0.5", "--known-concepts-path", "c.hdf5"]
    )
    assert (args.target_examples, args.sample_fraction, args.known_concepts_path) == (7, 0.5, Path("c.hdf5"))


def test_the_index_step_gets_the_training_run_s_flags(tmp_path: Path) -> None:
    """No argv round-trip: the parsed sizing flags, --device and --seed reach the library directly."""
    checkpoint = tmp_path / "sae"
    (checkpoint / "final" / "inference").mkdir(parents=True)
    (checkpoint / "final" / "inference" / "cfg.json").write_text("{}")
    argv = [
        "tsae",
        "--checkpoint-dir",
        str(checkpoint),
        "--hdf5-path",
        "/tmp/corpus.hdf5",
        "--device",
        "cpu",
        "--seed",
        "5",
        "--end-series",
        "40",
        "--batch-series",
        "8",
    ]
    with (
        mock.patch.object(train_and_build_index.train, "run_from_args"),
        mock.patch.object(train_and_build_index, "build_feature_index") as build,
    ):
        train_and_build_index.main(argv)

    (sae_path, scan), kwargs = build.call_args
    assert sae_path == checkpoint / "final" / "inference"
    assert (scan.end_series, scan.batch_series, scan.start_series, scan.seed, scan.device) == (40, 8, 0, 5, "cpu")
    assert kwargs == {"hdf5_path": Path("/tmp/corpus.hdf5"), "concepts_path": None}
