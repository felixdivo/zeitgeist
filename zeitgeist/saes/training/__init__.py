"""Architecture-specific builders for the SAE training CLI.

Each module in :data:`REGISTRY` exposes ``help`` (the subcommand's one-line help),
``add_model_args(parser)`` (its own CLI flags) and ``build_training_spec(cfg, buffer, args)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class TrainingSpec:
    sae: Any
    sae_train_cfg: Any


from . import batchtopk, matryoshka_batchtopk, tsae  # noqa: E402 (they import TrainingSpec from here)

REGISTRY: dict[str, ModuleType] = {
    "batchtopk": batchtopk,
    "matryoshka-batchtopk": matryoshka_batchtopk,
    "tsae": tsae,
}
