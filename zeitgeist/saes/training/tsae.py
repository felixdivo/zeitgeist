"""Temporal SAE training config builder."""

from __future__ import annotations

import argparse
import dataclasses
from typing import Any

from zeitgeist.saes.tsae import TSAETrainingSAE, TSAETrainingSAEConfig, matryoshka_widths_for_split

from . import TrainingSpec
from .config import common_sae_kwargs

#: CLI defaults for the contrastive hyperparameters mirror TSAETrainingSAEConfig's own, read off
#: the dataclass rather than restated as literals so the two can't drift apart.
_CFG_DEFAULTS = {f.name: f.default for f in dataclasses.fields(TSAETrainingSAEConfig)}

help = "Train a temporal T-SAE."


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--high-frac",
        type=float,
        default=0.2,
        help="T-SAE high-level group fraction (matryoshka_widths = [round(high_frac*d_sae), d_sae]).",
    )
    parser.add_argument(
        "--contrastive-coefficient",
        type=float,
        default=_CFG_DEFAULTS["contrastive_coefficient"],
        help="T-SAE temporal contrastive loss weight.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=_CFG_DEFAULTS["temperature"],
        help="T-SAE contrastive logit temperature.",
    )
    parser.add_argument(
        "--temporal-offset",
        type=int,
        default=_CFG_DEFAULTS["temporal_offset"],
        help="T-SAE partner step distance: partner = t - temporal_offset.",
    )


def build_training_spec(cfg: Any, buffer: Any, args: argparse.Namespace) -> TrainingSpec:
    d_sae = buffer.d_in * cfg.expansion_factor
    sae_train_cfg = TSAETrainingSAEConfig(
        **common_sae_kwargs(cfg, buffer),
        matryoshka_widths=matryoshka_widths_for_split(d_sae, args.high_frac),
        contrastive_coefficient=args.contrastive_coefficient,
        temperature=args.temperature,
        temporal_offset=args.temporal_offset,
    )
    return TrainingSpec(sae=TSAETrainingSAE(sae_train_cfg), sae_train_cfg=sae_train_cfg)
