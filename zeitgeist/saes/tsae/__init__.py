"""T-SAE (Temporal Sparse Autoencoder) for time series.

Importing this package registers the ``"tsae"`` training architecture with sae-lens.
"""

from zeitgeist.saes.tsae.loss import temporal_infonce
from zeitgeist.saes.tsae.sae import (
    TSAETrainingSAE,
    TSAETrainingSAEConfig,
    matryoshka_widths_for_split,
)

__all__ = [
    "TSAETrainingSAE",
    "TSAETrainingSAEConfig",
    "matryoshka_widths_for_split",
    "temporal_infonce",
]
