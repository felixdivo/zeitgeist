"""Synthetic signals shared by the locality tests (a helper module, not a test module)."""

import numpy as np


def feature_signal(feature_id: int, length: int = 128) -> np.ndarray:
    """A sine plus noise keyed by ``feature_id`` alone, so a feature's signal is identical
    however the pool it is measured in is composed."""
    rng = np.random.default_rng(1000 + feature_id)
    return (np.sin(np.arange(length) / 4.0) + rng.standard_normal(length) * 0.1).astype(np.float32)
