"""The example data layer: top-activation series, read straight from the analysis file."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from atlas_data import N_TOKENS, SERIES_LENGTH

from zeitgeist.atlas import examples
from zeitgeist.io.feature_analysis import resolve_analysis_path

LIVE = 4


def test_top_example_ids_rank_by_max_then_mean_then_series_id() -> None:
    activation = np.array([[1.0, 0.0], [3.0, 0.0], [3.0, 1.0], [3.0, 1.0]])
    assert examples.top_example_ids(activation, np.array([10, 11, 12, 13]), count=3).tolist() == [12, 13, 11]
    with pytest.raises(ValueError):
        examples.top_example_ids(activation, np.array([1, 2, 3, 4]), count=5)


def test_top_examples_come_from_the_firing_index(synthetic_analysis: Path) -> None:
    analysis = resolve_analysis_path(synthetic_analysis)
    top = examples.top_example_series_ids(analysis, LIVE)
    stored = examples.example_activations(analysis, LIVE)
    assert len(top) == examples.MAIN_EXAMPLES
    assert set(top.tolist()) <= set(stored)
    assert all(values.shape == (N_TOKENS,) for values in stored.values())
    with pytest.raises(KeyError, match="dead"):
        examples.top_example_series_ids(analysis, 0)


def test_raw_series_tolerate_missing_values(synthetic_analysis: Path) -> None:
    natural = examples.load_raw_series(resolve_analysis_path(synthetic_analysis), 0)
    assert natural.shape == (SERIES_LENGTH,) and np.isnan(natural[5])


def test_a_regenerated_corpus_that_came_out_different_is_refused(synthetic_analysis: Path) -> None:
    """A published analysis file travels without its corpus; a regenerated one whose rows differ
    must fail loudly rather than show examples of the wrong series."""
    analysis = resolve_analysis_path(synthetic_analysis)
    examples.load_raw_series(analysis, 0)  # loads as built: the recorded digest matches
    with h5py.File(synthetic_analysis.parent / "corpus.hdf5", "a") as file:
        file["model_input"][...] = file["model_input"][:][::-1]
    with pytest.raises(ValueError, match="not the activation corpus"):
        examples.load_raw_series(analysis, 0)
