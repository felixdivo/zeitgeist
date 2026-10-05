"""Bit-packed index of SAE feature firing over time-series patches."""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
from numpy.typing import NDArray

from zeitgeist.io.feature_analysis import (
    MASK_GROUP,
    RDCC_NBYTES,
    RDCC_NSLOTS,
    open_closing_on_error,
    resolve_analysis_path,
    rows_per_chunk,
    utc_now_iso,
)
from zeitgeist.paths import resolve_repo_path

_BITORDER = "little"

# Packed-feature bytes per chunk (8 features each). Small enough that reading one feature's
# byte-column is cheap, large enough that the chunk count stays modest. See
# create_activation_mask_group.
_CHUNK_FEATURE_BYTES = 16


class ActivationMaskIndex:
    """Read-only access to a bit-packed ``feature x series x patch`` firing mask."""

    def __init__(self, file: h5py.File):
        self._file = file
        group = file[MASK_GROUP]
        self._group = group
        self.n_features = int(group.attrs["n_features"])
        self.n_series = int(group.attrs["n_series"])
        self.n_patches = int(group.attrs["n_patches"])
        self.seed = int(group.attrs["seed"])
        self.sample_fraction = float(group.attrs["sample_fraction"])
        self.sae_path = str(file.attrs["sae_path"])
        self.hdf5_path = str(resolve_repo_path(str(file.attrs["hdf5_path"])))
        self.activation_key = str(file.attrs["activation_key"])
        self.built_at = str(group.attrs.get("built_at", ""))

    @property
    def shape(self) -> tuple[int, int, int]:
        """Logical mask shape: ``(n_features, n_series, n_patches)``."""
        return self.n_features, self.n_series, self.n_patches

    @property
    def source_series_ids(self) -> NDArray[np.int64]:
        """Corpus row ids represented by the index, in stored-series order."""
        return np.asarray(self._group["source_series_ids"][:], dtype=np.int64)

    @property
    def finite_tokens(self) -> int:
        """Tokens the mask actually measured -- the denominator of any rate derived from it.

        Non-finite patches are stored as all-zero bits, indistinguishable from "this feature was
        silent", so counting them in the denominator biases every rate downwards. Builds from this
        change on record the true count; older ones fall back to the full grid, which is exact only
        on a corpus with no missing values.
        """
        stored = self._group.attrs.get("finite_token_count")
        # legacy: retire after every checkpoint's build-index has re-run since finite_token_count.
        return int(stored) if stored is not None else self.n_series * self.n_patches

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> ActivationMaskIndex:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def sample_series_ids(population: int | NDArray[np.int64], *, fraction: float, seed: int) -> NDArray[np.int64]:
    """Draw a sorted, uniform sample without replacement.

    ``population`` is either an int (sample from ``range(population)``) or an explicit array
    of candidate ids (sample from those). The sample size is ``round(fraction * len)`` with
    a floor of 1.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    if np.isscalar(population):
        population = np.arange(int(population), dtype=np.int64)  # type: ignore[arg-type]
    candidates = np.asarray(population, dtype=np.int64)
    count = min(int(candidates.shape[0]), max(1, int(round(candidates.shape[0] * fraction))))
    return np.sort(rng.choice(candidates, size=count, replace=False).astype(np.int64))


def create_activation_mask_group(
    file: h5py.File,
    *,
    n_features: int,
    n_patches: int,
    sample_ids: NDArray[np.int64],
    source_series_count: int,
    seed: int,
    requested_fraction: float,
) -> h5py.Dataset:
    """Create (replacing any existing) the ``/activation_mask`` group and its datasets.

    Returns the writable, zero-initialised ``packed_mask`` dataset of shape
    ``(len(sample_ids), n_patches, ceil(n_features / 8))``; the caller fills it (e.g. via
    :class:`zeitgeist.io.corpus_scan.ActivationMaskConsumer`).
    """
    sample_ids = np.sort(np.asarray(sample_ids, dtype=np.int64))
    sample_count = int(sample_ids.shape[0])
    packed_features = (n_features + 7) // 8

    # Split the packed-feature axis. Reading one feature's mask reads the byte-column
    # ``[:, :, f // 8]``, so its cost is the chunk's extent along *that* axis alone: leaving
    # the axis whole (the obvious layout, since writes are series-major) makes reading one
    # feature decompress the entire bitmap. The series extent then just fills the chunk out
    # to the byte budget, and is what writes and the batched full scans stream along.
    feature_bytes = min(_CHUNK_FEATURE_BYTES, packed_features)
    chunk_series = rows_per_chunk(n_patches * feature_bytes, sample_count)

    if MASK_GROUP in file:
        del file[MASK_GROUP]
    destination = file.create_group(MASK_GROUP)
    destination.create_dataset("source_series_ids", data=sample_ids)
    packed_mask = destination.create_dataset(
        "packed_mask",
        shape=(sample_count, n_patches, packed_features),
        dtype=np.uint8,
        chunks=(chunk_series, n_patches, feature_bytes),
        **hdf5plugin.Zstd(clevel=5),
    )
    destination.attrs.update(
        {
            "schema_version": 1,
            "logical_axis_order": "feature,series,patch",
            "physical_axis_order": "series,patch,packed_feature_byte",
            "bitorder": _BITORDER,
            "n_features": int(n_features),
            "n_series": sample_count,
            "n_patches": int(n_patches),
            "source_series_count": int(source_series_count),
            "sample_fraction": sample_count / max(int(source_series_count), 1),
            "requested_sample_fraction": float(requested_fraction),
            "seed": int(seed),
            "built_at": utc_now_iso(),
        }
    )
    return packed_mask


def load_activation_mask_index(path: str | Path) -> ActivationMaskIndex:
    """Load a bit-packed activation-mask index from a checkpoint's ``feature_analysis.h5``."""
    index_path = resolve_analysis_path(path)
    if not index_path.exists():
        raise FileNotFoundError(f"Missing feature analysis file: {index_path}")
    with open_closing_on_error(index_path, "r", rdcc_nbytes=RDCC_NBYTES, rdcc_nslots=RDCC_NSLOTS) as file:
        if MASK_GROUP not in file:
            raise FileNotFoundError(f"No activation mask in {index_path}. Build it with 'zeitgeist build-index'.")
        # Inside the block: a present-but-malformed group (missing dataset or attr) must close
        # the handle on its way out instead of leaking it.
        return ActivationMaskIndex(file)
