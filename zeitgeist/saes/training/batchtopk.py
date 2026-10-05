"""BatchTopK SAE training config builder."""

from __future__ import annotations

import argparse
from typing import Any

from sae_lens import BatchTopKTrainingSAE, BatchTopKTrainingSAEConfig

from . import TrainingSpec
from .config import common_sae_kwargs

help = "Train a BatchTopK SAE."


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """BatchTopK has no architecture-specific CLI arguments."""


def build_training_spec(cfg: Any, buffer: Any, args: argparse.Namespace) -> TrainingSpec:
    sae_train_cfg = BatchTopKTrainingSAEConfig(**common_sae_kwargs(cfg, buffer))
    return TrainingSpec(sae=BatchTopKTrainingSAE(sae_train_cfg), sae_train_cfg=sae_train_cfg)
