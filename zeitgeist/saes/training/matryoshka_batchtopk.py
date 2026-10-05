"""Matryoshka BatchTopK SAE training config builder."""

from __future__ import annotations

import argparse
import json
from typing import Any

from sae_lens import MatryoshkaBatchTopKTrainingSAE, MatryoshkaBatchTopKTrainingSAEConfig

from . import TrainingSpec
from .config import common_sae_kwargs

help = "Train a Matryoshka BatchTopK SAE."


def default_matryoshka_widths(d_sae: int) -> list[int]:
    """Four nested levels, each twice the last, ending at ``d_sae``: ``[384, 768, 1536, 3072]`` at 3072.

    Derived from ``d_sae`` rather than fixed, because sae-lens wants the last width to be
    ``d_sae`` (it appends it, with a warning, otherwise) and the widths strictly increasing (it
    raises otherwise) -- a fixed list fits one model at one expansion only.
    """
    return [d_sae // 8, d_sae // 4, d_sae // 2, d_sae]


def _matryoshka_widths(raw_widths: str) -> list[int]:
    try:
        widths = json.loads(raw_widths)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not valid JSON: {e}") from e
    if not isinstance(widths, list) or not widths:
        raise argparse.ArgumentTypeError("must be a non-empty JSON list")
    try:
        parsed = [int(width) for width in widths]
    except (TypeError, ValueError) as e:
        raise argparse.ArgumentTypeError("all widths must be integers") from e
    if any(width <= 0 for width in parsed):
        raise argparse.ArgumentTypeError("all widths must be > 0")
    return parsed


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--matryoshka-widths",
        type=_matryoshka_widths,
        default=None,
        help="JSON list of nested reconstruction widths, e.g. '[256,512,1024]'. "
        "Defaults to [d_sae/8, d_sae/4, d_sae/2, d_sae].",
    )


def build_training_spec(cfg: Any, buffer: Any, args: argparse.Namespace) -> TrainingSpec:
    kwargs = common_sae_kwargs(cfg, buffer)
    sae_train_cfg = MatryoshkaBatchTopKTrainingSAEConfig(
        **kwargs,
        matryoshka_widths=args.matryoshka_widths or default_matryoshka_widths(kwargs["d_sae"]),
    )
    return TrainingSpec(sae=MatryoshkaBatchTopKTrainingSAE(sae_train_cfg), sae_train_cfg=sae_train_cfg)
