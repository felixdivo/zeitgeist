"""Classify SAE features by how many meaningfully-sized shape clusters their activating patches form.

A feature is "monogeometric" if its activating patches collapse into one
dominant shape cluster, "2-geometric" if two clusters together dominate, and
"poly" otherwise (three or more meaningful clusters, or no dominant cluster at
all — plausibly a feature responding to a general trend/shape rather than one
specific pattern). See `classify_geometricity` for the exact thresholds.

Clustering happens in `analyze_feature_geometricity`'s one `cluster_patches` call, the one place
the pipeline's metric is chosen (its knobs are `GeometricityConfig`'s): the shift-tolerant metric
at `max_shift=1` with a distance-threshold cut
rather than a forced cluster count, since forcing a fixed count either splinters a single true
shape or merges genuinely different ones. The metric is the sweep's outcome
(`zeitgeist.clustering.sweep`, rendered by `zeitgeist compare cluster-sweep`): tolerating
a one-step misalignment merges the shapes a reader would call the same, and the
warping metrics it was compared against cost far more without partitioning better.

`run_geometricity` is the whole-SAE scan behind `zeitgeist features measure-geometricity`: every
feature sharded over a resumable process pool, written into `feature_analysis.h5` once at the end.

Known limitations (not yet addressed): classification is size-only — two
clusters that are really the same concept executed slightly differently (same
shape, different noise texture, or same trend with a different ending) count
as separate clusters. Candidate same-concept merge criteria (mean-shape
correlation; linkage-tree merge distance) were prototyped but both broke down
in ways described in the analysis history — mean correlation is blind to
per-patch noise texture and unstable for small clusters. The 70% threshold is a
round number checked against a handful of hand-inspected examples, not fit to
data; `zeitgeist compare cluster-sweep` shows what moving it does.
"""

import logging
import os
import shutil
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from zeitgeist.clustering.patches import (
    DEFAULT_DISTANCE_THRESHOLD_FACTOR,
    DEFAULT_LINKAGE_METHOD,
    DEFAULT_MAX_PATCHES,
    DEFAULT_MAX_SHIFT,
    DEFAULT_METRIC,
    DEFAULT_MIN_CLUSTER_FRACTION,
    DEFAULT_MIN_PATCHES,
    DEFAULT_PATCH_SIZE,
    DIVERSE_CLUSTER,
    PatchSource,
    cluster_patches,
    open_patch_source,
)
from zeitgeist.frequency import ANALYZED_CLASSES
from zeitgeist.io import (
    FIRING_GROUP,
    PATCH_CLUSTERS_GROUP,
    atomic_savez,
    get_d_sae,
    group_exists,
    load_feature_firing_index,
    load_feature_properties,
    load_patch_clusters,
    mismatched_attrs,
    read_group_attrs,
    resolve_analysis_path,
    save_patch_clusters,
    scatter_column,
    upsert_properties_columns,
)
from zeitgeist.io.feature_analysis import file_sha256, stamp_group_attrs
from zeitgeist.io.shards import load_part, next_attempt, part_file, part_paths, prepare_parts_dir, run_shards
from zeitgeist.jobs import MAX_CORE_FRACTION, default_workers, thread_limited_environment

logger = logging.getLogger("measure_geometricity")

GeometricLabel = Literal["mono", "duo", "poly"]
FeatureStatus = Literal["ok", "dead", "rare", "too_few_patches"]

#: The share of a feature's patches one cluster ("mono") or the largest two together ("duo") must
#: reach. One number for both tests, so "70%" is written down once. Round, not fitted.
DOMINANCE_THRESHOLD = 0.70


@dataclass(frozen=True, slots=True)
class GeometricityResult:
    """Per-feature outcome of `analyze_feature_geometricity`.

    `clusters`/`shapes` are `PatchClusterResult.cluster_summary()` — the small per-cluster
    digest (a handful of rows, ~1 KB per feature), deliberately *not* the
    `PatchClusterResult` itself: that carries every activating patch (~280 KB per feature),
    so a caller accumulating results over a whole SAE would hold hundreds of MB for data it
    only summarizes. Both are `None` unless `status == "ok"`.
    """

    feature_id: int
    status: FeatureStatus
    n_patches: int = 0
    top_fracs: tuple[float, ...] = field(default_factory=tuple)
    label: GeometricLabel | None = None
    clusters: pd.DataFrame | None = None
    shapes: dict[str, np.ndarray] | None = None


def geometricity_from_fracs(
    top1: npt.ArrayLike,
    top2: npt.ArrayLike,
    mono_threshold: float = DOMINANCE_THRESHOLD,
    duo_threshold: float = DOMINANCE_THRESHOLD,
) -> np.ndarray:
    """`classify_geometricity`'s rule, vectorized over the two largest cluster fractions.

    The single rule both callers share: `classify_geometricity` applies it to one feature,
    `zeitgeist.clustering.sweep.geometricity_labels` to a whole sweep's metrics table at once.
    Inputs broadcast against each other; a missing rank is `0.0`.

    Returns:
        An array of `GeometricLabel`s shaped like the broadcast inputs (0-d for scalars).
    """
    top1, top2 = np.asarray(top1, dtype=float), np.asarray(top2, dtype=float)
    return np.where(top1 >= mono_threshold, "mono", np.where((top1 + top2) >= duo_threshold, "duo", "poly"))


def classify_geometricity(
    top_fracs: tuple[float, ...],
    mono_threshold: float = DOMINANCE_THRESHOLD,
    duo_threshold: float = DOMINANCE_THRESHOLD,
) -> GeometricLabel:
    """Classify a feature from its non-diverse cluster-size fractions, largest first.

    - "mono": the largest cluster alone is at least `mono_threshold` of the feature's patches.
    - "duo": the largest two together are at least `duo_threshold`.
    - "poly": everything else. Deliberately coarse: a feature with three or
      more meaningful clusters and one with no dominant cluster at all both
      land here, since finer 3-geometric vs. polygeometric granularity was not wanted.

    "mono" is tested first and wins, which it has to be: `top1 >= threshold` implies
    `top1 + top2 >= threshold`, so every "mono" feature also satisfies the "duo" test.

    A thin scalar wrapper over `geometricity_from_fracs`, so the sweep's vectorized
    verdict and the pipeline's cannot drift apart.
    """
    padded = (*top_fracs[:2], *(0.0,) * max(0, 2 - len(top_fracs)))
    label = geometricity_from_fracs(*padded, mono_threshold=mono_threshold, duo_threshold=duo_threshold)
    return cast(GeometricLabel, label.item())


#: The `GeometricityConfig` fields that only *label* stored rows -- re-derived from them on every
#: read -- as opposed to every other field, which decides which rows exist at all.
_CLASSIFY_FIELDS = ("mono_threshold", "duo_threshold")


@dataclass(frozen=True)
class GeometricityConfig:
    """The knobs of one geometricity scan: which patches to pull, how to cluster, how to label.

    Every default is the shipping configuration, read off the one place it is written down
    (`zeitgeist.clustering.patches` for the clustering, `DOMINANCE_THRESHOLD` for the labels).
    The metric is not a knob: it is `DEFAULT_METRIC`, the sweep's verdict, and is recorded with
    the knobs in `clustering_parameters`.
    """

    patch_size: int = DEFAULT_PATCH_SIZE
    max_patches: int = DEFAULT_MAX_PATCHES
    min_patches: int = DEFAULT_MIN_PATCHES
    max_shift: int = DEFAULT_MAX_SHIFT
    min_cluster_fraction: float = DEFAULT_MIN_CLUSTER_FRACTION
    linkage_method: str = DEFAULT_LINKAGE_METHOD
    distance_threshold_factor: float = DEFAULT_DISTANCE_THRESHOLD_FACTOR
    mono_threshold: float = DOMINANCE_THRESHOLD
    duo_threshold: float = DOMINANCE_THRESHOLD

    @property
    def classify_kwargs(self) -> dict[str, float]:
        """The classification thresholds, as `classify_geometricity`'s keyword arguments."""
        return {name: getattr(self, name) for name in _CLASSIFY_FIELDS}

    def clustering_parameters(self) -> dict[str, object]:
        """Everything that decides which `/patch_clusters` rows a run produces, `metric` included.

        Every field but the classification thresholds, read off the dataclass itself so a new
        knob cannot be left out: rows clustered under a different value of any of these are not
        interchangeable with this run's, whereas the thresholds never touch a stored row.
        """
        return {
            "metric": DEFAULT_METRIC,
            **{f.name: getattr(self, f.name) for f in fields(self) if f.name not in _CLASSIFY_FIELDS},
        }

    def run_parameters(self, n_features: int) -> dict[str, object]:
        """The attrs this run is stored under: `clustering_parameters`, the thresholds, the scope.

        Everything needed to reproduce the table, and to decide whether a stored one can be
        resumed from or has to be rebuilt. `n_features` is how many feature IDs the run covers
        (not all of them leave rows).
        """
        return {**self.clustering_parameters(), **self.classify_kwargs, "n_features": n_features}


def analyze_feature_geometricity(
    sae_path: Path,
    feature_id: int,
    config: GeometricityConfig | None = None,
    *,
    source: PatchSource | None = None,
) -> GeometricityResult:
    """Extract, shape-cluster, and classify one SAE feature's activating patches.

    The `cluster_patches` call below is the *whole* of the pipeline's clustering decision,
    metric included. That is deliberate, and it is what `zeitgeist.clustering.sweep.SHIPPING_CONFIG`
    claims to describe -- so `tests/test_clustering_sweep.py` runs both over the same patches and
    demands the identical partition. It cuts via `distance_threshold_factor` in a single call: a
    separate `num_clusters` run to find the threshold scale first would pay the `O(n^2)` distance
    computation twice.

    Args:
        sae_path: Inference SAE directory (must contain the feature firing index). Only opened
            when `source` is not given.
        feature_id: SAE feature to analyze.
        config: The scan's knobs; `None` is the shipping configuration.
        source: An already-open `PatchSource` to extract from — pass one (via
            `open_patch_source`) when looping over features, so the firing index and the
            activation corpus are opened once instead of once per feature.

    Returns:
        A `GeometricityResult`. `status="dead"` if the feature is not in the firing index at all
        (it never fired); `"too_few_patches"` below `config.min_patches` usable patches.
    """
    config = config or GeometricityConfig()
    with nullcontext(source) if source is not None else open_patch_source(sae_path) as opened:
        # Membership is checked, not inferred from a `KeyError`: one raised by a bug further down
        # would otherwise be persisted as a verdict ("dead") instead of failing the run.
        if not opened.has_feature(feature_id):
            return GeometricityResult(feature_id=feature_id, status="dead")
        patches, patch_metadata = opened.patches_for(
            feature_id, patch_size=config.patch_size, max_patches=config.max_patches
        )

    if len(patches) < config.min_patches:
        return GeometricityResult(feature_id=feature_id, status="too_few_patches", n_patches=len(patches))
    if patches.shape[1] < 2:
        # A pointwise model (FlowState: one token per sample) has no patch *shape* to cluster --
        # every 1-sample patch normalizes to the same scalar, and the shift metric would divide
        # by a zero-length overlap. Report it as unclassifiable rather than as one giant cluster.
        return GeometricityResult(feature_id=feature_id, status="too_few_patches", n_patches=len(patches))

    result = cluster_patches(
        feature_id,
        patches,
        patch_metadata,
        metric=DEFAULT_METRIC,
        max_shift=config.max_shift,
        distance_threshold_factor=config.distance_threshold_factor,
        min_cluster_fraction=config.min_cluster_fraction,
        linkage_method=config.linkage_method,
    )

    # The per-cluster summary is both what gets persisted and where the classification
    # fractions come from, so the cluster sizes are counted exactly once.
    clusters, shapes = result.cluster_summary()
    top_fracs = tuple(clusters.loc[clusters["cluster"] != DIVERSE_CLUSTER, "fraction"].tolist())
    return GeometricityResult(
        feature_id=feature_id,
        status="ok",
        n_patches=len(patches),
        top_fracs=top_fracs,
        label=classify_geometricity(top_fracs, **config.classify_kwargs),
        clusters=clusters,
        shapes=shapes,
    )


# --- The whole-SAE scan ---------------------------------------------------------------------

# Upper bound on how many freshly clustered features a worker may hold before rewriting its
# part file, so a crash in a multi-hour run costs at most this much work per worker. Rewriting
# is cheap — a part file is a couple of KB per feature, against a whole distance matrix to rebuild.
CHECKPOINT_EVERY = 50

# ... and every shard checkpoints at least this often regardless, because the part files are
# also what the parent reads progress off: a 48-way split of 870 features gives shards of 18,
# which under CHECKPOINT_EVERY alone would report nothing until the shard was done.
CHECKPOINTS_PER_SHARD = 8

_CLUSTER_COLUMNS = ("cluster", "rank", "n_patches", "fraction", "spread")
_SHAPE_KEYS = ("medoids", "envelope_lo", "envelope_hi")

#: Which inputs a stored `/patch_clusters` was clustered from, beside the knobs it was clustered
#: with: the firing index (its `built_at` stamp, which every `build-index` rebuild renews) and the
#: SAE checkpoint (its `cfg.json`). Without them a standalone re-run after `build-index --force`
#: would find its knobs unchanged and keep rows sliced out of the previous index.
_IDENTITY_ATTRS = ("firing_index_built_at", "sae_cfg_sha256")


def _upstream_identity(sae_path: Path) -> dict[str, str]:
    """This run's `_IDENTITY_ATTRS`; `""` for an input that is not there to identify."""
    cfg_path = Path(sae_path) / "cfg.json"
    return {
        "firing_index_built_at": str(read_group_attrs(sae_path, FIRING_GROUP).get("built_at", "")),
        "sae_cfg_sha256": file_sha256(cfg_path) if cfg_path.exists() else "",
    }


def _checkpoint_every(shard_size: int) -> int:
    """Features one worker clusters between rewrites of its part file."""
    return max(1, min(CHECKPOINT_EVERY, shard_size // CHECKPOINTS_PER_SHARD))


@dataclass(frozen=True)
class _WorkerConfig:
    """Everything one shard needs, picklable, with its own output file.

    ``geometricity`` carries the classification thresholds too, but nothing a worker labels is
    kept: the labels are re-derived in the parent from the persisted cluster rows (see
    :func:`_result_from_rows`), so a part file stays valid when only the thresholds change.
    """

    worker_id: int
    feature_ids: tuple[int, ...]
    sae_path: str
    part_path: str
    geometricity: GeometricityConfig
    checkpoint_every: int


def _flatten_results(results: Sequence[GeometricityResult]) -> dict[str, np.ndarray]:
    """A shard's results as flat, ``np.savez``-able arrays.

    Two blocks: the ``/patch_clusters`` rows of every feature that clustered, and one
    ``(feature_id, status, n_patches)`` outcome per feature the shard finished — including the
    ones that never reached clustering, which leave no rows but still have a verdict.
    """
    clustered = [result for result in results if result.clusters is not None]
    rows = pd.concat([result.clusters for result in clustered], ignore_index=True) if clustered else None
    return {
        "feature_ids": np.repeat([r.feature_id for r in clustered], [len(r.clusters) for r in clustered]).astype(
            np.int64
        ),
        **{
            name: (rows[name].to_numpy() if rows is not None else np.zeros(0))
            for name in _CLUSTER_COLUMNS
            if name != "cluster"
        },
        "cluster": (rows["cluster"].to_numpy().astype(str) if rows is not None else np.zeros(0, dtype="<U1")),
        **{
            key: (
                np.concatenate([r.shapes[key] for r in clustered]) if clustered else np.zeros((0, 0), dtype=np.float64)
            )
            for key in _SHAPE_KEYS
        },
        "done_ids": np.array([r.feature_id for r in results], dtype=np.int64),
        "done_status": np.array([r.status for r in results], dtype=str),
        "done_n_patches": np.array([r.n_patches for r in results], dtype=np.int64),
    }


def _unflatten_results(
    arrays: Mapping[str, np.ndarray], classify_kwargs: Mapping[str, float]
) -> list[GeometricityResult]:
    """Inverse of :func:`_flatten_results`, with labels re-derived at *this* run's thresholds."""
    row_feature_ids = np.asarray(arrays["feature_ids"], dtype=np.int64)
    table = pd.DataFrame({name: np.asarray(arrays[name]) for name in _CLUSTER_COLUMNS})
    results = []
    for feature_id, status, n_patches in zip(
        np.asarray(arrays["done_ids"], dtype=np.int64),
        np.asarray(arrays["done_status"]),
        np.asarray(arrays["done_n_patches"], dtype=np.int64),
        strict=True,
    ):
        positions = np.flatnonzero(row_feature_ids == feature_id)
        if not len(positions):
            results.append(GeometricityResult(feature_id=int(feature_id), status=str(status), n_patches=int(n_patches)))
            continue
        results.append(
            _result_from_rows(
                int(feature_id),
                table.iloc[positions].reset_index(drop=True),
                {key: np.asarray(arrays[key])[positions] for key in _SHAPE_KEYS},
                classify_kwargs,
            )
        )
    return results


def _save_part(path: Path, results: Sequence[GeometricityResult]) -> None:
    """Atomically (re)write one worker's part file, so a reader never sees a torn checkpoint."""
    atomic_savez(path, **_flatten_results(results))


def _load_part(path: Path, classify_kwargs: Mapping[str, float]) -> list[GeometricityResult]:
    """Read back a part file written by :func:`_save_part`."""
    return _unflatten_results(load_part(path), classify_kwargs)


def _geometricity_worker(config: _WorkerConfig) -> str:
    """Cluster one shard of features, checkpointing into ``config.part_path``. Returns that path.

    Runs in its own process with its own strictly read-only handles on the analysis file and
    the activation corpus (opened once for the whole shard by :func:`open_patch_source`, not
    once per feature). It never writes the HDF5 file: while any worker holds it open read-only
    the parent could not reopen it read-write, so all HDF5 writing happens after the pool drains.
    """
    part_path = Path(config.part_path)
    sae_path = Path(config.sae_path)
    # Labels are the parent's job, so any thresholds do here; see `_WorkerConfig`.
    results = _load_part(part_path, {}) if part_path.exists() else []
    recovered = {result.feature_id for result in results}
    pending = [feature_id for feature_id in config.feature_ids if feature_id not in recovered]
    if not pending:
        return str(part_path)

    since_checkpoint = 0
    with open_patch_source(sae_path) as source:
        for feature_id in pending:
            results.append(analyze_feature_geometricity(sae_path, feature_id, config.geometricity, source=source))
            since_checkpoint += 1
            if since_checkpoint >= config.checkpoint_every:
                _save_part(part_path, results)
                since_checkpoint = 0
    _save_part(part_path, results)
    return str(part_path)


def _frequency_lookup(sae_path: Path) -> tuple[set[int] | None, dict[int, str]]:
    """``(common/dense feature ids, geometricity status for the rest)``.

    Clustering a dead or rare feature is pure overhead: a dead one can only end in
    `status="dead"` (it never fired, so the firing index has no hits for it), and a
    rare one fires too seldom for the clustering to say anything trustworthy — so knowing this
    up front is what makes scanning every feature affordable. On a real SAE most features are
    not frequent (~870 common/dense out of 4608).

    Reads `/properties/frequency_class` (derived by `load_feature_properties` from the counts
    `build-index` writes), which also gives the correct status ("dead" or "rare") for every
    latent this run skips clustering for, so the fallback in the results list below never has to
    guess. Falls back to the firing index's own feature ids (everything that ever fired, so no
    rare/dead split) when there is no properties table to read yet.
    """
    if group_exists(sae_path, "properties"):
        properties = load_feature_properties(sae_path)
        if "frequency_class" in properties.columns:
            frequent = set(
                properties.loc[properties["frequency_class"].isin(ANALYZED_CLASSES), "feature_id"].astype(int)
            )
            status = {
                int(feature_id): ("dead" if cls == "dead" else "rare")
                for feature_id, cls in zip(properties["feature_id"], properties["frequency_class"], strict=True)
                if cls not in ANALYZED_CLASSES
            }
            return frequent, status
    try:
        with load_feature_firing_index(sae_path) as firing_index:
            return set(firing_index.feature_ids.tolist()), {}
    except FileNotFoundError:
        return None, {}


def _resumable_results(
    sae_path: Path, clustering: Mapping[str, object], classify_kwargs: Mapping[str, float]
) -> dict[int, GeometricityResult]:
    """Per-feature results recoverable from a previous run's `/patch_clusters` rows.

    Only features that clustered successfully leave rows behind, so those are exactly the
    expensive ones worth resuming; the cheap outcomes (dead, too few patches) are recomputed.
    Returns `{}` unless the stored rows were produced with this run's `clustering` parameters
    and inputs (`GeometricityConfig.clustering_parameters` plus `_IDENTITY_ATTRS`). The
    classification thresholds are *not* part of that check: they never touch the stored rows,
    and the labels are re-derived here with this run's values either way. Columns the stored
    table has beyond `_CLUSTER_COLUMNS` (one an older version wrote) are ignored.
    """
    if not group_exists(sae_path, PATCH_CLUSTERS_GROUP):
        return {}
    table, shapes, stored = load_patch_clusters(sae_path)
    incompatible = mismatched_attrs(stored, clustering, accept_absent=_IDENTITY_ATTRS)
    incompatible += [f"no {key}" for key in _SHAPE_KEYS if key not in shapes]
    if incompatible:
        logger.info("Ignoring existing /%s (%s)", PATCH_CLUSTERS_GROUP, ", ".join(incompatible))
        return {}

    results = {}
    for feature_id, rows in table.groupby("feature_ids", sort=True):
        positions = rows.index.to_numpy()
        results[int(feature_id)] = _result_from_rows(
            int(feature_id),
            rows[list(_CLUSTER_COLUMNS)].reset_index(drop=True),
            {key: shapes[key][positions] for key in _SHAPE_KEYS},
            classify_kwargs,
        )
    return results


def _stale_reasons(sae_path: Path, attrs: Mapping[str, object]) -> list[str]:
    """Why the stored verdicts do not answer this run -- empty means they do.

    Presence of the `/properties` columns is not enough: they are a *function* of the
    clustering and classification parameters, of how many features were scanned, and of the
    firing index and SAE they were read from (`_IDENTITY_ATTRS`), so a re-run that changed any
    of those is asking a different question. Changing only the
    classification thresholds is cheap to satisfy -- the labels are re-derived from the
    stored rows by :func:`_resumable_results` without re-clustering anything.
    """
    if (
        not group_exists(sae_path, "properties")
        or "geometricity_label" not in load_feature_properties(sae_path).columns
    ):
        return ["no geometricity columns in /properties"]
    stored = read_group_attrs(sae_path, PATCH_CLUSTERS_GROUP)
    if not stored:
        return [f"no /{PATCH_CLUSTERS_GROUP}"]
    reasons = mismatched_attrs(stored, attrs, skip=("n_features",), accept_absent=_IDENTITY_ATTRS)
    # A narrower earlier run (`--max-features 100`) must not block a wider one; the other way
    # round is fine, since every feature this run wants was already covered.
    if int(stored.get("n_features", 0)) < int(attrs["n_features"]):
        reasons.append(f"n_features: stored {stored.get('n_features')!r} < requested {attrs['n_features']!r}")
    return reasons


def _result_from_rows(
    feature_id: int,
    rows: pd.DataFrame,
    shapes: dict[str, np.ndarray],
    classify_kwargs: Mapping[str, float],
) -> GeometricityResult:
    """Rebuild the `/properties` half of a result from its already-persisted cluster rows.

    Fractions are recomputed from the integer patch counts rather than read back from the
    `fraction` column (stored as float32), so a resumed run writes bit-identical columns to
    an uninterrupted one.
    """
    counts = rows["n_patches"].to_numpy(dtype=np.int64)
    total = int(counts.sum())
    top_fracs = tuple((counts[(rows["cluster"] != DIVERSE_CLUSTER).to_numpy()] / total).tolist()) if total else ()
    return GeometricityResult(
        feature_id=feature_id,
        status="ok",
        n_patches=total,
        top_fracs=top_fracs,
        label=classify_geometricity(top_fracs, **classify_kwargs),
        clusters=rows,
        shapes=shapes,
    )


def _write_patch_clusters(sae_path: Path, results: list[GeometricityResult], attrs: dict[str, object]) -> None:
    """Write every clustered feature's summary rows to `/patch_clusters`, sorted by (feature, rank).

    Features that never reached clustering (dead, too few patches) contribute no rows — their
    outcome lives in `/properties/geometricity_status` instead of being duplicated here.
    """
    clustered = sorted((r for r in results if r.clusters is not None), key=lambda r: r.feature_id)
    patch_size = int(attrs["patch_size"])
    if clustered:
        table = pd.concat([r.clusters for r in clustered], ignore_index=True)
        feature_ids = np.repeat([r.feature_id for r in clustered], [len(r.clusters) for r in clustered])
        shapes = {key: np.concatenate([r.shapes[key] for r in clustered]) for key in _SHAPE_KEYS}
    else:
        table = pd.DataFrame({name: [] for name in _CLUSTER_COLUMNS})
        feature_ids = np.zeros(0, dtype=np.int64)
        shapes = {key: np.zeros((0, patch_size)) for key in _SHAPE_KEYS}

    save_patch_clusters(
        sae_path,
        feature_ids=feature_ids,
        cluster=table["cluster"].tolist(),
        rank=table["rank"].to_numpy(),
        n_patches=table["n_patches"].to_numpy(),
        fraction=table["fraction"].to_numpy(),
        spread=table["spread"].to_numpy(),
        medoids=shapes["medoids"],
        envelope_lo=shapes["envelope_lo"],
        envelope_hi=shapes["envelope_hi"],
        attrs=attrs,
    )


def _write_properties(sae_path: Path, results: list[GeometricityResult]) -> None:
    """Fold the per-feature verdicts into `/properties` (the single per-feature source of truth).

    Every latent gets a row: features this run did not reach keep the "unmeasured" sentinels
    (`""` / `-1` / `NaN`). Written once, at the end — an interrupted run leaves `/properties`
    untouched, which is what lets the next run resume instead of short-circuiting.
    """
    d_sae = get_d_sae(sae_path)
    ids = [int(result.feature_id) for result in results]
    label = scatter_column(d_sae, ids, [r.label or "" for r in results], fill="")
    status = scatter_column(d_sae, ids, [r.status for r in results], fill="")
    n_patches = scatter_column(d_sae, ids, [int(r.n_patches) for r in results], fill=-1)
    # Real shape clusters only: "diverse" is the catch-all for what did not cluster, and a
    # feature that never got a verdict keeps the -1 sentinel.
    n_clusters = scatter_column(d_sae, ids, [len(r.top_fracs) if r.status == "ok" else -1 for r in results], fill=-1)
    top1 = scatter_column(
        d_sae, ids, [float(r.top_fracs[0]) if len(r.top_fracs) >= 1 else np.nan for r in results], fill=np.nan
    )
    top2 = scatter_column(
        d_sae, ids, [float(r.top_fracs[1]) if len(r.top_fracs) >= 2 else np.nan for r in results], fill=np.nan
    )
    upsert_properties_columns(
        sae_path,
        {
            "geometricity_label": label,
            "geometricity_status": status,
            "geometricity_n_patches": n_patches,
            "geometricity_n_clusters": n_clusters,
            "geometricity_top1_frac": top1,
            "geometricity_top2_frac": top2,
        },
    )


def _collect_parts(
    parts_path: Path, classify_kwargs: Mapping[str, float], wanted: set[int]
) -> dict[int, GeometricityResult]:
    """Everything the shard files hold for the features in `wanted`, keyed by feature.

    A resume may reshard, so a feature can appear in an older attempt's file and nowhere in
    this one's; reading every file and keying by feature is what makes the merge insensitive
    to that, and to duplicates.
    """
    return {
        result.feature_id: result
        for part_path in part_paths(parts_path)
        for result in _load_part(part_path, classify_kwargs)
        if result.feature_id in wanted
    }


def _count_done(parts_path: Path, attempt: int) -> int:
    """Features this attempt's shards have finished, read off the atomically-replaced files."""
    total = 0
    for path in part_paths(parts_path, attempt):
        try:
            with np.load(path) as saved:
                total += int(saved["done_ids"].shape[0])
        except (OSError, ValueError, KeyError):  # a shard mid-replace or not yet flushed
            continue
    return total


def _run_workers(
    configs: Sequence[_WorkerConfig], parts_path: Path, attempt: int, n_pending: int, threads: int
) -> None:
    """Run the shards to completion, logging aggregate progress rather than per-worker chatter.

    A single shard skips the pool and runs here: it is the same worker function on the same
    part file, so the output is identical, but it costs no process spawn (this package pulls
    torch in, ~10 s per worker) and there is nothing to oversubscribe with one process.
    """
    if len(configs) == 1:
        _geometricity_worker(configs[0])
        return

    def report(running: int) -> None:
        logger.info(
            "Progress: %d/%d feature(s) clustered, %d/%d worker(s) still running",
            _count_done(parts_path, attempt),
            n_pending,
            running,
            len(configs),
        )

    with thread_limited_environment(threads):
        run_shards(_geometricity_worker, configs, on_progress=report)


def run_geometricity(
    sae_path: Path,
    feature_ids: Sequence[int],
    config: GeometricityConfig,
    *,
    workers: int,
    threads_per_worker: int,
    force: bool = False,
) -> bool:
    """Classify every requested feature. Returns whether it actually did that work.

    Writes two things into ``<SAE>/feature_analysis.h5``: the per-feature verdict as
    ``geometricity_*`` columns in ``/properties``, and the per-cluster detail (medoid shape,
    percentile envelope, size, spread) as the ``/patch_clusters`` table the report's
    shape browser and the captioning stage read.

    The distance matrix is ``O(n^2)`` in the activating patches of one feature and every feature is
    completely independent, so the scan is sharded over a process pool (``workers``). Each worker
    opens its own read-only handles on the corpus and the firing index and checkpoints its shard into a
    ``*.geometricity.parts`` directory; only the parent writes the HDF5 file, once, at the end —
    HDF5 refuses to reopen a file read-write while any handle still holds it read-only. Results
    do not depend on ``workers``: sharding, collection and the final ``(feature_id, rank)`` sort
    are all completion-order independent.

    Re-running picks up where it left off, from the persisted ``/patch_clusters`` rows of a
    finished run and from the parts directory of a crashed one.

    ``False`` means the stored verdicts already answered this exact question and were left
    untouched -- ``features analyze`` reads that to leave the earlier run's recorded timing
    and revision stamp alone.
    """
    identity = _upstream_identity(sae_path)
    clustering = {**config.clustering_parameters(), **identity}
    classify_kwargs = config.classify_kwargs
    attrs = {**config.run_parameters(len(feature_ids)), **identity}

    stale = _stale_reasons(sae_path, attrs)
    if not force and not stale:
        # A group written before the identity was recorded was just accepted at its word rather than
        # reclustered wholesale (`accept_absent=_IDENTITY_ATTRS`); stamp it so the strict check applies
        # from the next run on.
        stored = read_group_attrs(sae_path, PATCH_CLUSTERS_GROUP)
        stamp_group_attrs(sae_path, PATCH_CLUSTERS_GROUP, {key: identity[key] for key in identity if key not in stored})
        logger.info(
            "Geometricity is already current for these parameters and this feature scope; "
            "nothing to do (use --force to rebuild)."
        )
        return False
    if not force:
        logger.info("Measuring geometricity -- what is stored does not answer this run: %s", "; ".join(stale))

    frequent, unprocessed_status = _frequency_lookup(sae_path)
    resumable = {} if force else _resumable_results(sae_path, clustering, classify_kwargs)

    analysis_path = resolve_analysis_path(sae_path)
    parts_path = analysis_path.with_name(analysis_path.name + ".geometricity.parts")
    # Rows from a different clustering are not interchangeable with this run's, exactly as in
    # `_resumable_results`, so the shards are stamped with the parameters and inputs they were
    # clustered under.
    prepare_parts_dir(parts_path, clustering, force=force)
    scoped = set(feature_ids)
    from_parts = _collect_parts(parts_path, classify_kwargs, scoped - resumable.keys())

    finished = resumable.keys() | from_parts.keys()
    pending = [
        feature_id
        for feature_id in dict.fromkeys(feature_ids)
        if feature_id not in finished and (frequent is None or feature_id in frequent)
    ]

    logger.info("SAE path: %s", sae_path)
    logger.info(
        "Scanning %d feature ID(s)%s",
        len(feature_ids),
        f", of which {len(frequent.intersection(feature_ids))} common/dense" if frequent is not None else "",
    )
    if resumable:
        logger.info("Resuming: %d feature(s) already clustered in /%s", len(resumable), PATCH_CLUSTERS_GROUP)
    if from_parts:
        logger.info("Resuming: %d feature(s) recovered from %s", len(from_parts), parts_path.name)

    if pending:
        n_workers = min(workers, len(pending))
        if workers > default_workers():
            logger.warning(
                "--workers=%d is more than %.0f%% of this machine's %d cores; these boxes are shared, "
                "so this may starve other users.",
                workers,
                100 * MAX_CORE_FRACTION,
                os.cpu_count() or 1,
            )
        attempt = next_attempt(parts_path)
        shards = [shard for shard in np.array_split(np.array(pending, dtype=np.int64), n_workers) if len(shard)]
        configs = [
            _WorkerConfig(
                worker_id=worker_id,
                feature_ids=tuple(int(x) for x in shard),
                sae_path=str(sae_path),
                part_path=str(part_file(parts_path, worker_id, attempt)),
                geometricity=config,
                checkpoint_every=_checkpoint_every(len(shard)),
            )
            for worker_id, shard in enumerate(shards)
        ]
        logger.info(
            "Clustering %d feature(s) across %d worker process(es), %d thread(s) each",
            len(pending),
            len(configs),
            threads_per_worker,
        )
        _run_workers(configs, parts_path, attempt, len(pending), threads_per_worker)
        from_parts = _collect_parts(parts_path, classify_kwargs, scoped - resumable.keys())

    # Ordered by the requested feature IDs, never by completion: this is what makes the output
    # independent of --workers. `_write_patch_clusters` sorts by feature_id on top of that.
    results = [
        resumable.get(feature_id)
        or from_parts.get(feature_id)
        or GeometricityResult(feature_id=feature_id, status=unprocessed_status.get(feature_id, "dead"))
        for feature_id in feature_ids
    ]
    n_ok = sum(result.status == "ok" for result in results)
    logger.info("Classified %d/%d feature(s) (%d newly clustered)", n_ok, len(feature_ids), len(pending))

    _write_patch_clusters(sae_path, results, attrs)
    _write_properties(sae_path, results)
    logger.info("Wrote /%s and the geometricity columns into %s/feature_analysis.h5", PATCH_CLUSTERS_GROUP, sae_path)
    shutil.rmtree(parts_path, ignore_errors=True)
    return True
