"""``zeitgeist prepare-activations``: its option parsing (the block check lives in tests/test_data_dump.py)."""

import click
import pytest
from conftest import parse_cli

from zeitgeist.cli import prepare_activations
from zeitgeist.cli._common import default_device
from zeitgeist.data.sources import SeriesSourceSpec


def _args(*extra: str) -> list[str]:
    return ["--data", "training_corpus_kernel_synth_1m", "--model-id", "chronos2", *extra]


def test_device_defaults_to_the_shared_default_and_can_be_pinned() -> None:
    assert parse_cli(prepare_activations.command, *_args("--block", "encoder_block_2")).device == default_device()
    pinned = parse_cli(prepare_activations.command, *_args("--block", "encoder_block_2", "--device", "cuda:3"))
    assert pinned.device == "cuda:3"


def test_data_parses_to_a_spec_list() -> None:
    args = parse_cli(prepare_activations.command, "--data", "training_corpus_tsmixup_10m", "--block", "encoder_block_1")
    assert args.data == [SeriesSourceSpec(dataset="training_corpus_tsmixup_10m")]

    mixture = (
        '[{"dataset":"training_corpus_kernel_synth_1m"},'
        '{"dataset":"gift_eval_pretrain_2k","source":"gift_pretrain","weight":0.5}]'
    )
    args = parse_cli(prepare_activations.command, "--data", mixture, "--block", "encoder_block_1")
    assert [s.source for s in args.data] == ["chronos", "gift_pretrain"]


def test_a_malformed_data_spec_is_a_usage_error() -> None:
    with pytest.raises(click.BadParameter):
        parse_cli(prepare_activations.command, "--data", '[{"weight": 1}]', "--block", "encoder_block_1")


def test_block_repeats_one_key_per_flag() -> None:
    args = parse_cli(prepare_activations.command, *_args("--block", "encoder_block_1", "--block", "encoder_block_6"))
    assert args.block == ("encoder_block_1", "encoder_block_6")
    # The old space-separated form leaves the second key as a stray argument, not a silent drop.
    with pytest.raises(click.UsageError):
        parse_cli(prepare_activations.command, *_args("--block", "encoder_block_1", "encoder_block_6"))
