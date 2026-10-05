"""Read one feature's example series straight from ``feature_analysis.h5``.

An example is one series the explorer draws a feature's activation on: one of the feature's
strongest stored firings in ``/firing_index``, drawn from the checkpoint's own probing corpus --
the same corpus every other number on the page describes.

This is the only place the two inputs an example needs are opened: the per-SAE analysis file and
the raw activation corpus named by its ``hdf5_path`` root attr. File handles are short-lived and
only the rows asked for are ever read — the corpus is hundreds of gigabytes.
"""

from __future__ import annotations

import functools
from pathlib import Path

import h5py
import numpy as np

from zeitgeist.io.feature_analysis import FIRING_GROUP, corpus_input_sha256, open_analysis_for_read
from zeitgeist.paths import resolve_repo_path

MAIN_EXAMPLES = 6


def decode(value: object) -> str:
    """Decode one HDF5 variable-length string value."""
    return value.decode() if isinstance(value, bytes) else str(value)


def finite_or_none(value: float) -> float | None:
    """Map the NaN a step left for an uncovered latent to a missing value."""
    return float(value) if np.isfinite(value) else None


@functools.lru_cache(maxsize=32)
def _verify_corpus(path: str, mtime_ns: int, size: int, expected: str) -> None:
    """Raise unless ``path`` hashes to ``expected``; cached per file version, so hashed once."""
    actual = corpus_input_sha256(path)
    if actual != expected:
        raise ValueError(
            f"{path} is not the activation corpus this analysis was built from (sha256 {actual} != recorded "
            f"{expected}): its series would not line up with the stored example indices, so examples drawn "
            "from it would show the wrong series."
        )


def corpus_path(analysis: Path) -> Path:
    """The activation corpus the analysis file was built from, checked against its recorded digest.

    A published analysis file travels without its corpus, which gets regenerated -- and a
    regeneration that came out different would otherwise draw silently wrong examples. Files
    recorded before their digest was are taken as they are.
    """
    with open_analysis_for_read(analysis) as (_, file):
        stored, expected = file.attrs["hdf5_path"], file.attrs.get("corpus_input_sha256")
    path = resolve_repo_path(str(stored))
    if not path.exists():
        raise FileNotFoundError(
            f"Activation corpus {path} is missing; see docs/feature_atlas_gui.md for what the atlas reads."
        )
    if expected:
        stat = path.stat()
        _verify_corpus(str(path), stat.st_mtime_ns, stat.st_size, str(expected))
    return path


def top_example_ids(feature_activation: np.ndarray, series_ids: np.ndarray, *, count: int) -> np.ndarray:
    """Rank stored examples by maximum, then mean activation, then lower stable series ID."""
    values = np.asarray(feature_activation, dtype=np.float64)
    series_ids = np.asarray(series_ids, dtype=np.int64)
    if values.ndim != 2 or values.shape[0] != len(series_ids):
        raise ValueError("feature_activation must be [series, token]")
    if count <= 0 or count > len(series_ids):
        raise ValueError("invalid top-example count")
    order = np.lexsort((series_ids, -values.mean(axis=1), -values.max(axis=1)))
    return series_ids[order[:count]]


def _firing_rows(file: h5py.File, feature_id: int) -> tuple[np.ndarray, np.ndarray]:
    """The stored ``(series_ids, token_activation)`` of one fired feature."""
    group = file[FIRING_GROUP]
    feature_ids = np.asarray(group["feature_ids"][:], dtype=np.int64)
    matches = np.flatnonzero(feature_ids == int(feature_id))
    if not len(matches):
        raise KeyError(f"Feature {feature_id} is dead and absent from /firing_index")
    row = int(matches[0])
    count = int(group["hit_counts"][row])
    series_ids = np.asarray(group["series_ids"][row, :count], dtype=np.int64)
    activation = np.asarray(group["token_activation"][row, :count], dtype=np.float32)
    return series_ids, activation


def top_example_series_ids(analysis: Path, feature_id: int, *, count: int = MAIN_EXAMPLES) -> np.ndarray:
    """The feature's strongest stored firing examples, ranked by :func:`top_example_ids`."""
    with open_analysis_for_read(analysis) as (_, file):
        series_ids, activation = _firing_rows(file, feature_id)
    return top_example_ids(activation, series_ids, count=min(count, len(series_ids)))


def example_activations(analysis: Path, feature_id: int) -> dict[int, np.ndarray]:
    """Per-token activation of one feature on each of its stored examples, keyed by series ID."""
    with open_analysis_for_read(analysis) as (_, file):
        series_ids, activation = _firing_rows(file, feature_id)
    return {int(sid): activation[row] for row, sid in enumerate(series_ids.tolist())}


def load_raw_series(analysis: Path, series_id: int) -> np.ndarray:
    """One raw series of the activation corpus."""
    with h5py.File(corpus_path(analysis), "r") as file:
        return np.asarray(file["model_input"][int(series_id), 0, :], dtype=np.float32)
