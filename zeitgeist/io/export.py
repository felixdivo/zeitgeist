"""Portable, self-documenting exports of one SAE checkpoint's feature analysis.

:func:`export_properties_bundle` repackages every feature's ``/properties`` row and, where
``measure-geometricity`` has run, its ``/patch_clusters`` rows from ``<SAE>/feature_analysis.h5``
into ``<SAE>/export/feature_export.h5``. :func:`export_activation_map` additionally encodes
externally-supplied series (``*.json`` files of ``{"signal": [...], "class": ...}`` records, one
shared length across every file) through the checkpoint's model + SAE and writes their sparse
per-token activation grid to ``<SAE>/export/sae_activations.h5``. Every group carries a
``description`` attr and the root carries checkpoint provenance, so the files can be read
without the zeitgeist library or its docs.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from zeitgeist.frequency import is_frequent_series
from zeitgeist.io.checkpoints import infer_sae_dims, load_sae_cfg_json, load_sae_with_provenance, read_sae_provenance
from zeitgeist.io.feature_analysis import (
    PATCH_CLUSTER_COLUMNS,
    PATCH_CLUSTER_SHAPES,
    PATCH_CLUSTERS_GROUP,
    frame_to_group,
    group_exists,
    load_feature_properties,
    load_patch_clusters,
    resolve_analysis_path,
    rows_per_chunk,
    utc_now_iso,
    write_group,
)
from zeitgeist.models import load_adapter
from zeitgeist.saes.capture import iter_sae_latents

logger = logging.getLogger("export_features")

SCHEMA_VERSION = 1
STORE_DTYPES = {"float16": np.float16, "float32": np.float32}

_FILE_DESCRIPTION = (
    "Portable, self-documenting snapshot of one SAE checkpoint's feature analysis, written by "
    "'zeitgeist features export'. Every group carries its own 'description' attr."
)
_PROPERTIES_DESCRIPTION = (
    "One row per SAE feature (0..d_sae-1, every frequency class, in feature-id order). Scalar columns "
    "from every analysis stage that has run on this checkpoint: firing statistics, locality "
    "scope, geometricity verdict, captioning coverage, etc. See the file's root attrs for which "
    "checkpoint this came from."
)
_PATCH_CLUSTERS_DESCRIPTION = (
    "Zero or more rows per feature: one per activating-patch shape cluster found by "
    "'zeitgeist features measure-geometricity'. 'medoids'/'envelope_lo'/'envelope_hi' are "
    "(n_rows, patch_size) arrays holding each cluster's representative patch shape and its "
    "low/high envelope, row-aligned to the other columns. 'caption'/'caption_group' are the LLM "
    "description of the cluster and its de-duplication group, empty ('') if captioning has not "
    "run. This group is empty if 'measure-geometricity' has not run on this checkpoint."
)
_ACTIVATIONS_DESCRIPTION = (
    "Sparse per-token SAE feature activations for the series supplied via --data-dir: one row "
    "per input series, in the order its source file's records appeared, concatenated across "
    "every input file in the given directory (sorted by filename). 'sae_activations' is "
    "(n_series, n_tokens, len(feature_ids)) — most entries are zero, since only a handful of "
    "SAE features fire on any given token. 'feature_ids' maps the last axis back to the SAE's "
    "native feature numbering (see 'feature_selection' attr for which features were kept). "
    "'labels' is each record's 'class' field. 'source_file' names which input file each row "
    "came from."
)


def export_properties_bundle(sae_path: Path, out_path: Path) -> None:
    """Write ``/properties`` + ``/patch_clusters`` (unfiltered, every feature) to ``out_path``."""
    analysis_path = resolve_analysis_path(sae_path)
    if not analysis_path.exists():
        raise FileNotFoundError(f"No feature analysis file at {analysis_path}. Run 'zeitgeist features analyze' first.")

    provenance = read_sae_provenance(load_sae_cfg_json(sae_path))
    properties = load_feature_properties(sae_path)
    d_sae = len(properties)

    clusters = None
    cluster_shapes: dict[str, np.ndarray] = {}
    cluster_attrs: dict = {}
    if group_exists(sae_path, PATCH_CLUSTERS_GROUP):
        clusters, cluster_shapes, cluster_attrs = load_patch_clusters(sae_path)
    else:
        logger.warning(
            "No /%s group in %s; export will have /properties but no shape clusters or captions "
            "(run 'zeitgeist features measure-geometricity' first).",
            PATCH_CLUSTERS_GROUP,
            analysis_path,
        )

    n_with_clusters = int(clusters["feature_ids"].nunique()) if clusters is not None and len(clusters) else 0
    n_with_captions = 0
    if clusters is not None and "caption" in clusters.columns and len(clusters):
        captioned = clusters.loc[clusters["caption"].to_numpy() != "", "feature_ids"]
        n_with_captions = int(captioned.nunique())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.attrs.update(
            {
                "schema_version": SCHEMA_VERSION,
                "description": _FILE_DESCRIPTION,
                "sae_path": str(sae_path),
                "model_name": provenance.model_name,
                "activation_key": provenance.activation_key,
                "d_sae": d_sae,
                "n_features_with_clusters": n_with_clusters,
                "n_features_with_captions": n_with_captions,
                "created_at": utc_now_iso(),
            }
        )

        frame_to_group(f, "properties", properties, attrs={"description": _PROPERTIES_DESCRIPTION})

        cluster_datasets: dict[str, np.ndarray] = {}
        if clusters is not None:
            # Only the current schema: a group written by an older measure-geometricity can still
            # carry a since-removed column (jaggedness), which an export must not hand on as live.
            columns = [column for column in PATCH_CLUSTER_COLUMNS if column in clusters.columns]
            cluster_datasets.update({column: clusters[column].to_numpy() for column in columns})
            cluster_datasets.update({key: np.asarray(value, dtype=np.float32) for key, value in cluster_shapes.items()})
        write_group(
            f,
            PATCH_CLUSTERS_GROUP,
            cluster_datasets,
            attrs={
                "description": _PATCH_CLUSTERS_DESCRIPTION,
                "clustering_json": json.dumps(cluster_attrs, default=str),
            },
            compressed=[key for key in PATCH_CLUSTER_SHAPES if key in cluster_datasets],
        )

    logger.info(
        "Exported %d feature(s) (%d with shape clusters, %d with captions) from %s to %s",
        d_sae,
        n_with_clusters,
        n_with_captions,
        sae_path,
        out_path,
    )


def _discover_input_files(data_dir: Path) -> list[Path]:
    """Every ``*.json`` file in ``data_dir``, sorted by name."""
    paths = sorted(data_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No *.json files in {data_dir}.")
    return paths


def _load_series_file(path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Read one series file into its signals and labels.

    Each record is ``{"signal": [...], "class": ...}``, the class a boolean (``0``/``1`` accepted).
    Anything else is refused rather than coerced: ``bool("no")`` is ``True``. Every signal in the
    file must share one length (checked here); uniformity *across* files is checked by the caller,
    since stacking every file into one dense array needs one length overall.
    """
    with open(path) as f:
        records = json.load(f)

    signals = [np.asarray(record["signal"], dtype=np.float32) for record in records]
    classes = [record["class"] for record in records]
    invalid = sorted({repr(value) for value in classes if not isinstance(value, bool | int) or value not in (0, 1)})
    if invalid:
        raise ValueError(f"{path.name}: 'class' must be a boolean (or 0/1), got {', '.join(invalid[:5])}")
    labels = np.array([bool(value) for value in classes], dtype=np.bool_)

    lengths = {len(signal) for signal in signals}
    if len(lengths) != 1:
        raise ValueError(f"{path.name}: expected one signal length, got {sorted(lengths)}")
    return signals, labels


def _resolve_feature_ids(sae_path: Path, d_sae: int, ever_fired: np.ndarray, keep_all: bool) -> tuple[np.ndarray, str]:
    """Decide which SAE feature columns to keep; returns ``(feature_ids, selection)``.

    Defaults to every feature the SAE itself considers common or dense (``frequency_class``,
    derived from ``/properties``' stored firing counts), unioned with whatever actually fired
    somewhere in this export's own data — the union guards against the rare case where the SAE's
    own eval sample missed a feature this corpus happens to trigger. Falls back to this export's
    own firing mask alone when the analysis file has no frequency info yet. ``keep_all`` bypasses
    both and keeps every column.
    """
    if keep_all:
        return np.arange(d_sae), "all"

    fired = np.flatnonzero(ever_fired)
    properties = load_feature_properties(sae_path)
    if "frequency_class" not in properties.columns:
        logger.warning(
            "%s has no frequency info yet (build-index hasn't run); falling back to this "
            "export's own firing mask to decide which features are dead.",
            resolve_analysis_path(sae_path),
        )
        return fired, "export_fired_only"

    frequent = np.flatnonzero(is_frequent_series(properties).to_numpy())
    return np.union1d(frequent, fired), "sae_frequent_union_export_fired"


@dataclass(frozen=True)
class _SparseLatents:
    """Every nonzero of the stacked ``(n_series, n_tokens, d_sae)`` latent grid, as coordinates.

    The dense grid is what gets exported, but holding it whole costs ``d_sae`` floats per token
    (~2 MB per series at ``d_sae`` 8192, so tens of GB at 10k series) while a top-k SAE fires on a
    handful of latents per token. Collecting only the nonzeros keeps memory proportional to what
    actually fired; :meth:`dense_rows` re-materialises one write's worth of series at a time.
    """

    n_series: int
    n_tokens: int
    d_sae: int
    cells: np.ndarray  # int64 ``series * n_tokens + token``, ascending
    features: np.ndarray  # int64 latent id of each nonzero
    values: np.ndarray  # float32 activation of each nonzero (NaN counts as nonzero, as in the grid)

    @classmethod
    def collect(cls, batches: Iterable[np.ndarray], d_sae: int) -> _SparseLatents:
        """Gather ``(n_batch, n_tokens, d_sae)`` latent grids, in series order."""
        cells, features, values = [], [], []
        n_series = n_tokens = 0
        for latents in batches:
            if latents.shape[-1] != d_sae:
                raise ValueError(f"Expected {d_sae} features, got {latents.shape[-1]}")
            n_tokens = latents.shape[1]
            flat = latents.reshape(-1, d_sae)
            cell, feature = np.nonzero(flat)
            cells.append(cell + n_series * n_tokens)
            features.append(feature)
            values.append(flat[cell, feature])
            n_series += latents.shape[0]
        return cls(
            n_series=n_series,
            n_tokens=n_tokens,
            d_sae=d_sae,
            cells=np.concatenate(cells).astype(np.int64),
            features=np.concatenate(features).astype(np.int64),
            values=np.concatenate(values).astype(np.float32),
        )

    @property
    def ever_fired(self) -> np.ndarray:
        """``(d_sae,)`` bool: which latents are nonzero on any token of any series."""
        fired = np.zeros(self.d_sae, dtype=bool)
        fired[self.features] = True
        return fired

    def dense_rows(self, start: int, stop: int, feature_ids: np.ndarray, dtype: type) -> np.ndarray:
        """Series ``[start, stop)`` as the dense ``(stop - start, n_tokens, len(feature_ids))`` grid."""
        column = np.full(self.d_sae, -1, dtype=np.int64)
        column[feature_ids] = np.arange(len(feature_ids))
        lo, hi = np.searchsorted(self.cells, [start * self.n_tokens, stop * self.n_tokens])
        cells, columns = self.cells[lo:hi] - start * self.n_tokens, column[self.features[lo:hi]]
        kept = columns >= 0
        block = np.zeros((stop - start, self.n_tokens, len(feature_ids)), dtype=dtype)
        block.reshape(-1, len(feature_ids))[cells[kept], columns[kept]] = self.values[lo:hi][kept]
        return block


def _write_sae_activations(
    out_path: Path,
    *,
    latents: _SparseLatents,
    feature_ids: np.ndarray,
    store_dtype: type,
    labels: np.ndarray,
    source_files: np.ndarray,
    attrs: dict,
) -> None:
    """Write the selected columns of ``latents`` chunk by chunk, so only one chunk is ever dense."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_bytes = latents.n_tokens * len(feature_ids) * np.dtype(store_dtype).itemsize
    chunk_rows = rows_per_chunk(row_bytes, latents.n_series)
    with h5py.File(out_path, "w") as f:
        dataset = f.create_dataset(
            "sae_activations",
            shape=(latents.n_series, latents.n_tokens, len(feature_ids)),
            dtype=store_dtype,
            chunks=(chunk_rows, latents.n_tokens, len(feature_ids)),
            **hdf5plugin.Zstd(clevel=5),
        )
        for start in range(0, latents.n_series, chunk_rows):
            stop = min(start + chunk_rows, latents.n_series)
            dataset[start:stop] = latents.dense_rows(start, stop, feature_ids, store_dtype)
        f.create_dataset("feature_ids", data=feature_ids.astype(np.int32))
        f.create_dataset("labels", data=labels)
        f.create_dataset("source_file", data=source_files, dtype=h5py.string_dtype(encoding="utf-8"))
        f.attrs.update({"description": _ACTIVATIONS_DESCRIPTION, **attrs})


def export_activation_map(
    sae_path: Path,
    data_dir: Path,
    out_path: Path,
    *,
    device: str,
    batch_size: int,
    store_dtype: type,
    keep_all_features: bool,
) -> None:
    """Encode every series file in ``data_dir`` through the checkpoint's model + SAE into ``out_path``."""
    paths = _discover_input_files(data_dir)

    all_signals: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_source_files: list[str] = []
    for path in paths:
        signals, labels = _load_series_file(path)
        all_signals.extend(signals)
        all_labels.append(labels)
        all_source_files.extend([path.name] * len(signals))

    lengths = {len(signal) for signal in all_signals}
    if len(lengths) != 1:
        raise ValueError(
            f"Every series across every file in {data_dir} must share one length to be stacked "
            f"into one export; found {sorted(lengths)} across {len(paths)} file(s)."
        )
    labels = np.concatenate(all_labels)
    source_files = np.array(all_source_files, dtype=object)

    sae, provenance = load_sae_with_provenance(sae_path, device=device)
    d_in, d_sae = infer_sae_dims(sae)
    block_key = provenance.activation_key
    adapter = load_adapter(provenance.model_name, device=device)
    logger.info(
        "SAE %s: %s d_in=%d d_sae=%d on %s; encoding %d series from %d file(s)",
        sae_path.name,
        block_key,
        d_in,
        d_sae,
        device,
        len(all_signals),
        len(paths),
    )

    # The model's whole token grid is kept (no ``n_tokens``): a TiRex export includes its padding.
    batches = iter_sae_latents(
        all_signals, adapter=adapter, sae=sae, block_key=block_key, device=device, batch_size=batch_size
    )
    latents = _SparseLatents.collect((batch for _, batch in batches), d_sae)

    ever_fired = latents.ever_fired
    feature_ids, selection = _resolve_feature_ids(sae_path, d_sae, ever_fired, keep_all_features)
    if feature_ids.size == 0:
        raise RuntimeError("No SAE feature fired on any series; the capture or SAE path is wrong.")

    attrs = {
        "sae_path": str(sae_path),
        "activation_key": block_key,
        "model_name": provenance.model_name,
        "d_in": d_in,
        "d_sae": d_sae,
        "n_tokens": latents.n_tokens,
        "data_dir": str(data_dir),
        "feature_selection": selection,
        "created_at": utc_now_iso(),
    }
    _write_sae_activations(
        out_path,
        latents=latents,
        feature_ids=feature_ids,
        store_dtype=store_dtype,
        labels=labels,
        source_files=source_files,
        attrs=attrs,
    )

    n_fired = int(ever_fired.sum())
    logger.info(
        "Wrote %d series, %d/%d features fired, stored %d per sample (%s), to %s",
        len(all_signals),
        n_fired,
        d_sae,
        feature_ids.size,
        selection,
        out_path,
    )
