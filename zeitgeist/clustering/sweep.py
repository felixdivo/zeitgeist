"""Sweep the knobs of the shape-clustering that `measure-geometricity` runs, on real features.

One clustering configuration decides both the geometricity verdict (`mono`/`duo`/`poly`) and
what the captioning LLM is ever shown, since `caption-features` consumes the clusters
`measure-geometricity` persisted. That configuration — `SHIPPING_CONFIG`, the shift-tolerant
metric at `max_shift=1`, a `0.8` distance-threshold cut, average linkage, a 5% size floor and no
MAD outlier test — is what this module exists to keep honest: it runs many configurations over the
same activating patches and records what each one produced, for `zeitgeist.clustering.sweep_report`
to render. Every one of those settings is itself an outcome of this sweep; DTW and the MAD test,
which both used to ship, are still among the alternatives they are measured against.

The distance matrix is the whole cost: DTW is ~8 s for one feature's 1000 patches, while cutting
a dendrogram is milliseconds. So a feature's patches are extracted once, each distinct metric is
computed once, and every configuration sharing that metric is then cut from the same matrix (see
`zeitgeist.clustering.patches.cluster_from_distances`). Features are independent, so they are
sharded over a process pool exactly as `measure-geometricity` shards its own scan.

Nothing here writes into `feature_analysis.h5`: the sweep is an exploration of what the pipeline
*could* do, and lands in its own `cluster_sweep.h5` beside it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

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
    PatchClusterResult,
    cluster_from_distances,
    open_patch_source,
    patch_distances,
    shape_normalize,
)
from zeitgeist.features.captioning import MAX_CAPTIONED_CLUSTERS, caption_selection_outcomes
from zeitgeist.features.geometricity import DOMINANCE_THRESHOLD, geometricity_from_fracs
from zeitgeist.io import (
    group_to_frame,
    load_feature_firing_index,
    load_feature_properties,
    mismatched_attrs,
    resolve_analysis_path,
)
from zeitgeist.io.feature_analysis import frame_to_group, write_group
from zeitgeist.jobs import thread_limited_environment

logger = logging.getLogger("cluster_sweep")

SWEEP_FILENAME = "cluster_sweep.h5"
SCHEMA_VERSION = 3

# Label encoding in the stored `(feature, config, patch)` array. Ranks are size-ordered so the
# same number means the same thing across configurations that disagree on how many clusters
# there are; the two negatives keep the *reason* a patch landed in "diverse" (see
# `cluster_from_distances`), which is what makes the two cutoffs separable in the report.
LABEL_DIVERSE_SMALL = -1
LABEL_DIVERSE_OUTLIER = -2
LABEL_PADDING = -3


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """One way of measuring the distance between two shape-normalized patches.

    Wraps the arguments of `zeitgeist.clustering.patches.patch_distances` so a metric can be a
    dictionary key, a column value and a plot label without being re-spelled each time.
    """

    metric: str = "dtw"
    max_shift: int | None = None
    sakoe_chiba_radius: int | None = None

    @property
    def name(self) -> str:
        """Short, stable label: `euclidean`, `spectral`, `shift2`, `dtw`, `dtw-sakoe2`, ..."""
        if self.metric == "shift":
            return f"shift{self.max_shift}"
        if self.sakoe_chiba_radius is not None:
            return f"dtw-sakoe{self.sakoe_chiba_radius}"
        return self.metric

    def distance_kwargs(self) -> dict[str, object]:
        """Keyword arguments for `patch_distances`."""
        kwargs: dict[str, object] = {"metric": self.metric}
        if self.max_shift is not None:
            kwargs["max_shift"] = self.max_shift
        if self.sakoe_chiba_radius is not None:
            kwargs["global_constraint"] = "sakoe_chiba"
            kwargs["sakoe_chiba_radius"] = self.sakoe_chiba_radius
        return kwargs


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """One complete clustering configuration: a metric, a cut, a linkage and two cutoffs.

    `outlier_mad_multiplier` is the one knob that exists only here: the pipeline never runs the
    MAD outlier test (see `zeitgeist.clustering.patches`), so its default, `inf`, is "off" —
    which is what the shipping configuration has to say — and the sweep keeps the test alive
    purely as an axis (`MAD_MULTIPLIERS`) to show that leaving it off costs nothing.
    """

    metric: MetricSpec
    num_clusters: int | None = None
    distance_threshold_factor: float | None = None
    linkage_method: str = DEFAULT_LINKAGE_METHOD
    min_cluster_fraction: float = DEFAULT_MIN_CLUSTER_FRACTION
    outlier_mad_multiplier: float = float("inf")

    @property
    def cut_name(self) -> str:
        """`k8` for a forced cluster count, `f0.8` for a distance-threshold cut."""
        if self.num_clusters is not None:
            return f"k{self.num_clusters}"
        return f"f{self.distance_threshold_factor:g}"

    @property
    def min_name(self) -> str:
        """`0.05`, not `0.05000000000000001` — the name is a join key, so it must be stable."""
        return f"{self.min_cluster_fraction:g}"

    @property
    def mad_name(self) -> str:
        return "off" if not np.isfinite(self.outlier_mad_multiplier) else f"{self.outlier_mad_multiplier:g}"

    @property
    def name(self) -> str:
        """Stable identity of the configuration, used as its key everywhere downstream."""
        return f"{self.metric.name}|{self.cut_name}|{self.linkage_method}|min{self.min_name}|mad{self.mad_name}"

    def cluster_kwargs(self) -> dict[str, object]:
        """Cut arguments for `cluster_from_distances` (exactly one of the two is set)."""
        if self.num_clusters is not None:
            return {"num_clusters": self.num_clusters}
        return {"distance_threshold_factor": self.distance_threshold_factor}


# The axes, as signed off. `patch_size`, `max_patches` and `min_patches` stay at the production
# values throughout: they change which patches exist, not how the patches are grouped.
# Itakura parallelogram windows (slopes 1.5, 2.0, 3.0) were swept here alongside these nine and
# dropped: three more full DTW passes bought no partition worth the cost over the cheaper
# Sakoe-Chiba band, and neither `SHIPPING_CONFIG` nor `LEGACY_CAPTION` used one. Do not re-add
# without new evidence weighed against that cost.
METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("euclidean"),
    MetricSpec("spectral"),
    *(MetricSpec("shift", max_shift=shift) for shift in (1, 2, 3)),
    MetricSpec("dtw"),
    *(MetricSpec("dtw", sakoe_chiba_radius=r) for r in (1, 2, 3)),
)
NUM_CLUSTERS: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10)
THRESHOLD_FACTORS: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LINKAGES: tuple[str, ...] = ("average", "complete", "single", "weighted", "ward")
MIN_CLUSTER_FRACTIONS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2)
MAD_MULTIPLIERS: tuple[float, ...] = (1.5, 2.0, 3.0, 5.0, float("inf"))

#: What `measure-geometricity` runs — built from the one place those defaults are written down, so
#: it cannot drift from the pipeline (`tests/test_clustering_sweep.py` compares it against the CLI's
#: parsed defaults knob by knob). Every one-at-a-time ray also pins its other four knobs here, and
#: the metric x cut grid is built from this corner. That is not a claim that it is correct: nothing
#: on the page is scored against it, and every agreement number is between two alternatives. It is
#: the hold point because it is what a reader already has. When a *different* configuration comes
#: up for evaluation, give it its own constant and point the rays at that instead — the sweep is
#: built to be re-anchored in one line.
SHIPPING_CONFIG = SweepConfig(
    MetricSpec(DEFAULT_METRIC, max_shift=DEFAULT_MAX_SHIFT),
    distance_threshold_factor=DEFAULT_DISTANCE_THRESHOLD_FACTOR,
)
#: What captioning used before it started consuming geometricity's clusters, kept for contrast.
#: Every knob is spelled out rather than inherited: this is a *historical* configuration, so it has
#: to stay where it was when those captions were written, not follow the shipping defaults around.
LEGACY_CAPTION = SweepConfig(
    MetricSpec("euclidean"),
    num_clusters=8,
    linkage_method="average",
    min_cluster_fraction=0.05,
    outlier_mad_multiplier=3.0,
)

#: The two numbers `geometricity_from_fracs` compares the cluster shares against: `top1 >= mono`
#: for "mono", and `top1 + top2 >= duo` — a threshold on the *sum* of the largest two, not on
#: either alone — for "duo". Both ship at the same value; they are separate keys so a ray can move
#: one without the other. Keyed by keyword so they can be splatted into the rule itself.
GEO_THRESHOLD_DEFAULTS: dict[str, float] = {
    "mono_threshold": DOMINANCE_THRESHOLD,
    "duo_threshold": DOMINANCE_THRESHOLD,
}
#: Per knob, the values its one-at-a-time ray tries with the other held at its default. Both are
#: shares of one feature's patches, so both move on the same scale.
GEO_THRESHOLD_RAYS: dict[str, tuple[float, ...]] = {
    "mono_threshold": (0.5, 0.6, 0.7, 0.8),
    "duo_threshold": (0.5, 0.6, 0.7, 0.8),
}


def build_sweep_configs() -> list[SweepConfig]:
    """Every configuration the sweep evaluates, anchors first, deduplicated.

    A full cross-product of all five axes is ~29k configurations per feature and unreadable in
    a report. Instead: the two axes most likely to interact (metric and cut — the right cut
    height plainly depends on what the distances mean) get a full grid, the two "diverse"
    cutoffs get their own grid because they trade off against each other, and linkage is varied
    one-at-a-time. Every one of those varies around `SHIPPING_CONFIG`, including the metric x cut
    grid: built from the plain `SweepConfig` defaults instead, that grid would pin linkage and the
    cutoffs wherever the dataclass happens to, and the metric and cut rays would hold different
    knobs still than every other ray on the page. `LEGACY_CAPTION` is seeded by hand because no ray
    passes through it.
    """
    configs: list[SweepConfig] = [SHIPPING_CONFIG, LEGACY_CAPTION]
    cuts: list[dict[str, object]] = [{"num_clusters": k} for k in NUM_CLUSTERS]
    cuts += [{"distance_threshold_factor": f} for f in THRESHOLD_FACTORS]

    for metric in METRICS:
        for cut in cuts:
            # `num_clusters` and `distance_threshold_factor` are mutually exclusive, so whichever
            # one the shipping config carries is cleared before `cut` sets the other.
            both_cuts_cleared = {"num_clusters": None, "distance_threshold_factor": None}
            configs.append(replace(SHIPPING_CONFIG, metric=metric, **(both_cuts_cleared | cut)))  # type: ignore[arg-type]
    for min_cluster_fraction in MIN_CLUSTER_FRACTIONS:
        for mad in MAD_MULTIPLIERS:
            configs.append(
                replace(SHIPPING_CONFIG, min_cluster_fraction=min_cluster_fraction, outlier_mad_multiplier=mad)
            )
    for linkage_method in LINKAGES:
        configs.append(replace(SHIPPING_CONFIG, linkage_method=linkage_method))

    seen: dict[str, SweepConfig] = {}
    for config in configs:
        seen.setdefault(config.name, config)
    return list(seen.values())


#: Every knob's values in reading order — monotone where the knob is ordered, metric families
#: grouped. The artifact stores configurations anchors-first instead, which reads as noise.
AXIS_VALUES: dict[str, tuple] = {
    "metric": tuple(spec.name for spec in METRICS),
    "cut": tuple(f"k{k}" for k in NUM_CLUSTERS) + tuple(f"f{factor:g}" for factor in THRESHOLD_FACTORS),
    "linkage_method": LINKAGES,
    "min_cluster_fraction": MIN_CLUSTER_FRACTIONS,
    "mad_label": tuple("off" if not np.isfinite(m) else f"{m:g}" for m in MAD_MULTIPLIERS),
}


def ofat_axis_configs() -> dict[str, list[str]]:
    """Per knob, the configurations that vary only it, named in `AXIS_VALUES` order.

    The other four knobs have to be pinned somewhere for a one-at-a-time ray to exist, and
    `SHIPPING_CONFIG` is where they are pinned: it is what the pipeline runs, so a reader already
    knows what the held-constant part means and every ray reads as "what moving this one knob would
    cost me". That is the *only* privilege it gets — nothing here measures agreement against it.
    """
    cuts = [replace(SHIPPING_CONFIG, num_clusters=k, distance_threshold_factor=None) for k in NUM_CLUSTERS]
    cuts += [replace(SHIPPING_CONFIG, num_clusters=None, distance_threshold_factor=f) for f in THRESHOLD_FACTORS]
    return {
        "metric": [replace(SHIPPING_CONFIG, metric=spec).name for spec in METRICS],
        "cut": [config.name for config in cuts],
        "linkage_method": [replace(SHIPPING_CONFIG, linkage_method=method).name for method in LINKAGES],
        "min_cluster_fraction": [
            replace(SHIPPING_CONFIG, min_cluster_fraction=fraction).name for fraction in MIN_CLUSTER_FRACTIONS
        ],
        "mad_label": [replace(SHIPPING_CONFIG, outlier_mad_multiplier=mad).name for mad in MAD_MULTIPLIERS],
    }


def configs_frame(configs: Sequence[SweepConfig]) -> pd.DataFrame:
    """One row per configuration, one column per knob — the report's index into everything."""
    return pd.DataFrame(
        [
            {
                "config": config.name,
                "metric": config.metric.name,
                "max_shift": -1 if config.metric.max_shift is None else config.metric.max_shift,
                "sakoe_chiba_radius": -1
                if config.metric.sakoe_chiba_radius is None
                else config.metric.sakoe_chiba_radius,
                "cut": config.cut_name,
                "num_clusters": -1 if config.num_clusters is None else config.num_clusters,
                "distance_threshold_factor": np.nan
                if config.distance_threshold_factor is None
                else config.distance_threshold_factor,
                "linkage_method": config.linkage_method,
                "min_cluster_fraction": config.min_cluster_fraction,
                "outlier_mad_multiplier": config.outlier_mad_multiplier,
            }
            for config in configs
        ]
    )


def sample_features(sae_path: Path, n: int, seed: int, min_patches: int = DEFAULT_MIN_PATCHES) -> np.ndarray:
    """`n` feature IDs drawn uniformly from those the geometricity stage could cluster.

    Uniform rather than stratified by label: the sweep asks what the knobs do to a typical
    feature, and stratifying would over-weight the rarer classes in every aggregate.

    Falls back to the firing index (features with at least `min_patches` indexed hits) when the
    checkpoint has no geometricity columns yet, so the sweep does not require a finished run.
    """
    try:
        properties = load_feature_properties(sae_path)
        eligible = properties.loc[properties["geometricity_status"] == "ok", "feature_id"].to_numpy()
    except (FileNotFoundError, KeyError):
        eligible = np.array([], dtype=np.int64)
    if len(eligible) == 0:
        with load_feature_firing_index(sae_path) as index:
            eligible = index.feature_ids[index.hit_counts >= min_patches]
    if len(eligible) == 0:
        raise ValueError(f"No feature in {sae_path} has {min_patches}+ activating patches to cluster.")

    rng = np.random.default_rng(seed)
    size = min(n, len(eligible))
    return np.sort(rng.choice(eligible, size=size, replace=False)).astype(np.int64)


@dataclass(frozen=True, slots=True)
class ClusterShapes:
    """One cluster's medoid and the band its members occupy around it."""

    feature_id: int
    config_index: int
    rank: int
    n_patches: int
    fraction: float
    medoid: np.ndarray
    envelope_lo: np.ndarray
    envelope_hi: np.ndarray


@dataclass(frozen=True, slots=True)
class FeatureSweep:
    """Everything one feature contributed: a metrics row per config, its partitions, timings."""

    feature_id: int
    n_patches: int
    metrics: pd.DataFrame
    labels: np.ndarray
    timings: pd.DataFrame
    shapes: list[ClusterShapes]


def _encode_labels(result: PatchClusterResult, n_slots: int) -> tuple[np.ndarray, list[int]]:
    """Size-ranked int16 labels for one clustering, plus each rank's member count."""
    metadata = result.patch_metadata
    labels = np.full(n_slots, LABEL_PADDING, dtype=np.int16)
    ranks = [cluster for cluster in result.cluster_order if cluster != DIVERSE_CLUSTER]
    sizes = []
    cluster_column = metadata["cluster"].to_numpy()
    for rank, cluster in enumerate(ranks):
        rows = np.flatnonzero(cluster_column == cluster)
        labels[rows] = rank
        sizes.append(len(rows))
    reasons = metadata["diverse_reason"].to_numpy()
    labels[np.flatnonzero(reasons == "small_cluster")] = LABEL_DIVERSE_SMALL
    labels[np.flatnonzero(reasons == "outlier")] = LABEL_DIVERSE_OUTLIER
    return labels, sizes


def _silhouette(square: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette over the non-diverse patches only, or NaN when it is undefined."""
    kept = np.flatnonzero(labels >= 0)
    if len(kept) < 3:
        return float("nan")
    subset = labels[kept]
    if len(np.unique(subset)) < 2 or len(np.unique(subset)) >= len(kept):
        return float("nan")
    return float(silhouette_score(square[np.ix_(kept, kept)], subset, metric="precomputed"))


def _medoid_rows(result: PatchClusterResult, labels: np.ndarray) -> list[int]:
    """The row of each rank's medoid — the member at distance zero from its own medoid."""
    distances = result.patch_metadata["distance_to_cluster_medoid"].to_numpy()
    rows = []
    for rank in range(labels.max() + 1 if labels.max() >= 0 else 0):
        members = np.flatnonzero(labels == rank)
        rows.append(int(members[np.argmin(distances[members])]))
    return rows


def _cluster_shapes(
    result: PatchClusterResult,
    feature_id: int,
    config_index: int,
    max_clusters: int,
) -> list[ClusterShapes]:
    """Medoid and envelope per cluster, for the browser.

    The medoid is the only summary stored, here and in the pipeline: it is a real member patch, so
    it cannot be a shape no patch actually had, and it is what the captioning LLM is shown. A
    coordinate-wise mean and a DTW barycenter were computed here too, and dropped — under a
    shift-tolerant metric the misalignment they existed to absorb is already gone, and the
    barycenter was the single most expensive step in a sweep.

    Only the `max_clusters` largest clusters are summarised — a fine cut can produce fifty, and
    nobody reads fifty charts — but the diverse bucket is always kept. It sits last in
    `cluster_order`, so truncating by rank alone silently drops it, and it is routinely the
    largest bucket of the lot: a browser without it shows shares that sum to single digits.
    """
    total = len(result.patch_metadata)
    ranked = [cluster for cluster in result.cluster_order if cluster != DIVERSE_CLUSTER][:max_clusters]
    kept = ranked + [cluster for cluster in result.cluster_order if cluster == DIVERSE_CLUSTER]
    shapes = []
    for rank, cluster in enumerate(kept):
        members = result.members(cluster)
        if len(members) == 0:
            continue
        lo, hi = result.envelope(cluster)
        n_patches = len(members)
        shapes.append(
            ClusterShapes(
                feature_id=feature_id,
                config_index=config_index,
                rank=LABEL_DIVERSE_SMALL if cluster == DIVERSE_CLUSTER else rank,
                n_patches=n_patches,
                fraction=n_patches / total if total else 0.0,
                medoid=result.medoid_shape(cluster),
                envelope_lo=lo,
                envelope_hi=hi,
            )
        )
    return shapes


def sweep_feature(
    feature_id: int,
    patches: np.ndarray,
    patch_metadata: pd.DataFrame,
    configs: Sequence[SweepConfig],
    *,
    with_shapes: bool = False,
    max_shape_clusters: int = 6,
) -> FeatureSweep:
    """Cluster one feature's patches under every configuration and measure each outcome.

    Each distinct metric's distance matrix is computed once and reused by every configuration
    that shares it — the only reason the whole sweep is affordable.

    Args:
        feature_id: The SAE feature these patches came from.
        patches: `(n, patch_size)` patches from `extract_activating_patches`.
        patch_metadata: The matching metadata frame.
        configs: Configurations to evaluate.
        with_shapes: Also compute the per-cluster summary shapes the report's browser draws.
            Off by default: the browser only ever shows a handful of features, and every stored
            curve is inlined into the HTML.
        max_shape_clusters: Ranks per configuration to summarise when `with_shapes`.
    """
    shape_patches = shape_normalize(patches)
    n_patches = len(patches)

    distances: dict[str, np.ndarray | None] = {}
    timings = []
    for spec in {config.metric.name: config.metric for config in configs}.values():
        started = time.perf_counter()
        square = patch_distances(shape_patches, **spec.distance_kwargs())
        elapsed = time.perf_counter() - started
        if not np.isfinite(square).all():
            # An infeasible warping window (a too-tight Sakoe-Chiba band) yields infinities rather
            # than raising; drop the metric for this feature instead of poisoning linkage.
            logger.warning("Feature %d: metric %s produced non-finite distances, skipping.", feature_id, spec.name)
            square = None
        distances[spec.name] = square
        timings.append({"feature_id": feature_id, "metric": spec.name, "seconds": elapsed})

    rows = []
    labels = np.full((len(configs), n_patches), LABEL_PADDING, dtype=np.int16)
    shapes: list[ClusterShapes] = []
    for index, config in enumerate(configs):
        square = distances[config.metric.name]
        row = {
            "feature_id": feature_id,
            "config": config.name,
            "n_patches": n_patches,
            "n_clusters": -1,
            "diverse_frac": np.nan,
            "diverse_small_frac": np.nan,
            "diverse_outlier_frac": np.nan,
            "top1_frac": np.nan,
            "top2_frac": np.nan,
            "top3_frac": np.nan,
            "silhouette": np.nan,
            "within_medoid_rel": np.nan,
            "between_medoid_rel": np.nan,
            "resolved_threshold": np.nan,
        }
        if square is None:
            rows.append(row)
            continue

        condensed = squareform(square, checks=False)
        scale = float(np.median(condensed)) or 1.0
        result = cluster_from_distances(
            feature_id,
            patches,
            shape_patches,
            condensed,
            patch_metadata,
            config.min_cluster_fraction,
            config.linkage_method,
            outlier_mad_multiplier=config.outlier_mad_multiplier,
            **config.cluster_kwargs(),  # type: ignore[arg-type]
        )
        encoded, sizes = _encode_labels(result, n_patches)
        labels[index] = encoded

        fractions = [size / n_patches for size in sizes]
        medoid_rows = _medoid_rows(result, encoded)
        medoid_distances = square[np.ix_(medoid_rows, medoid_rows)]
        within = result.patch_metadata.loc[encoded >= 0, "distance_to_cluster_medoid"].to_numpy()
        row.update(
            {
                "n_clusters": len(sizes),
                "diverse_frac": float((encoded < 0).mean()),
                "diverse_small_frac": float((encoded == LABEL_DIVERSE_SMALL).mean()),
                "diverse_outlier_frac": float((encoded == LABEL_DIVERSE_OUTLIER).mean()),
                "top1_frac": fractions[0] if fractions else 0.0,
                "top2_frac": fractions[1] if len(fractions) > 1 else 0.0,
                "top3_frac": fractions[2] if len(fractions) > 2 else 0.0,
                "silhouette": _silhouette(square, encoded),
                "within_medoid_rel": float(np.mean(within) / scale) if len(within) else np.nan,
                "between_medoid_rel": float(medoid_distances[np.triu_indices(len(medoid_rows), 1)].mean() / scale)
                if len(medoid_rows) > 1
                else np.nan,
                "resolved_threshold": result.distance_threshold if result.distance_threshold is not None else np.nan,
            }
        )
        rows.append(row)
        if with_shapes:
            shapes.extend(_cluster_shapes(result, feature_id, index, max_shape_clusters))

    metrics = pd.DataFrame(rows)
    return FeatureSweep(
        feature_id=feature_id,
        n_patches=n_patches,
        metrics=metrics,
        labels=labels,
        timings=pd.DataFrame(timings),
        shapes=shapes,
    )


def _sweep_one(payload: tuple) -> FeatureSweep:
    """Process-pool entry point: unpack, sweep, hand back one feature's results."""
    feature_id, patches, metadata_dict, configs, with_shapes, max_shape_clusters = payload
    return sweep_feature(
        feature_id,
        patches,
        pd.DataFrame(metadata_dict),
        configs,
        with_shapes=with_shapes,
        max_shape_clusters=max_shape_clusters,
    )


def extract_sample_patches(
    sae_path: Path,
    feature_ids: Iterable[int],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    max_patches: int = DEFAULT_MAX_PATCHES,
    min_patches: int = DEFAULT_MIN_PATCHES,
) -> dict[int, tuple[np.ndarray, pd.DataFrame]]:
    """Pull every sampled feature's activating patches in one pass over the corpus.

    Done in the parent, once: the corpus is hundreds of GB and opening it per worker per feature
    would cost more than the clustering. Features that come back with fewer than `min_patches`
    usable patches are dropped, exactly as `measure-geometricity` drops them.
    """
    extracted: dict[int, tuple[np.ndarray, pd.DataFrame]] = {}
    with open_patch_source(sae_path) as source:
        for feature_id in feature_ids:
            # Checked, not caught: a `KeyError` from a bug inside extraction must not pass for a
            # feature that simply never fired.
            if not source.has_feature(int(feature_id)):
                logger.info("Feature %d is not in the firing index, skipping.", feature_id)
                continue
            patches, metadata = source.patches_for(int(feature_id), patch_size=patch_size, max_patches=max_patches)
            if len(patches) < min_patches:
                logger.info("Feature %d has only %d usable patches, skipping.", feature_id, len(patches))
                continue
            extracted[int(feature_id)] = (patches, metadata)
    return extracted


def run_sweep(
    sae_path: Path,
    out_path: Path,
    *,
    feature_ids: Sequence[int],
    configs: Sequence[SweepConfig] | None = None,
    workers: int = 8,
    patch_size: int = DEFAULT_PATCH_SIZE,
    max_patches: int = DEFAULT_MAX_PATCHES,
    min_patches: int = DEFAULT_MIN_PATCHES,
    shape_feature_ids: Sequence[int] = (),
    max_shape_clusters: int = 6,
    feature_selection: str = "",
) -> Path:
    """Sweep every configuration over every sampled feature and write `cluster_sweep.h5`.

    `feature_selection` says how `feature_ids` were chosen (e.g. `"sample:n=100,seed=0"`); it is
    recorded beside the patch settings so a re-run can tell, via `stale_sweep_reasons`, whether
    this artifact answers it at all.

    Patches are extracted once in this process (the corpus is far too large to reopen per
    worker), then features are sharded over a process pool. Workers are spawned rather than
    forked, as in `measure-geometricity`: each pays numba's DTW JIT once, which is cheap next to
    the ~80 s of distance computation it then does. The caller is expected to have entered
    `zeitgeist.jobs.thread_limited_environment` so those children stay single-threaded.

    Returns the path written. Results do not depend on `workers`.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    configs = list(configs if configs is not None else build_sweep_configs())
    started = time.perf_counter()
    logger.info("Extracting patches for %d feature(s) from %s", len(feature_ids), sae_path)
    extracted = extract_sample_patches(
        sae_path, feature_ids, patch_size=patch_size, max_patches=max_patches, min_patches=min_patches
    )
    if not extracted:
        raise ValueError("No sampled feature had enough activating patches to cluster.")
    logger.info(
        "Sweeping %d configuration(s) over %d feature(s) on %d worker(s)", len(configs), len(extracted), workers
    )

    wanted_shapes = set(int(feature_id) for feature_id in shape_feature_ids)
    payloads = [
        (
            feature_id,
            patches,
            {column: metadata[column].to_numpy() for column in metadata.columns},
            configs,
            feature_id in wanted_shapes,
            max_shape_clusters,
        )
        for feature_id, (patches, metadata) in sorted(extracted.items())
    ]

    def report(result: FeatureSweep) -> FeatureSweep:
        logger.info(
            "[%d/%d] feature %d swept (%d patches)",
            len(results) + 1,
            len(payloads),
            result.feature_id,
            result.n_patches,
        )
        return result

    results: list[FeatureSweep] = []
    if workers <= 1:
        # Straight through, no pool: spawning re-imports the caller's `__main__`, which a test
        # or a notebook driving this directly need not be safe against.
        for payload in payloads:
            results.append(report(_sweep_one(payload)))
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(payloads)), mp_context=mp.get_context("spawn")
        ) as executor:
            for result in executor.map(_sweep_one, payloads):
                results.append(report(result))

    results.sort(key=lambda result: result.feature_id)  # completion order must not reach the file
    wall_seconds = time.perf_counter() - started
    save_sweep(
        out_path,
        sae_path=sae_path,
        results=results,
        configs=configs,
        extracted=extracted,
        max_patches=max_patches,
        patch_size=patch_size,
        min_patches=min_patches,
        workers=workers,
        wall_seconds=wall_seconds,
        feature_selection=feature_selection,
    )
    logger.info("Wrote %s in %.1f s", out_path, wall_seconds)
    return out_path


def pairwise_ari_per_feature(artifact: SweepArtifact, configs: Sequence[str]) -> np.ndarray:
    """`(features, len(configs), len(configs))` ARI between every pair, per feature.

    Symmetric by construction and with no privileged reference: the question it answers is "do
    these configurations tend to find the same groups?", not "does this one agree with the one
    we happen to ship". "diverse" patches keep their two negative labels, so a configuration
    that dissolves a cluster into the catch-all counts as disagreeing — which is the point.

    NaN wherever a configuration produced no partition for that feature, so a caller averaging
    over features uses each pair's own count.
    """
    columns = [artifact.config_index(name) for name in configs]
    scores = np.full((len(artifact.feature_ids), len(columns), len(columns)), np.nan)
    for row in range(len(artifact.feature_ids)):
        used = int(artifact.n_patches[row])
        labels = artifact.labels[row, :, :used]
        alive = [index for index, column in enumerate(columns) if not (labels[column] == LABEL_PADDING).all()]
        for position, first in enumerate(alive):
            scores[row, first, first] = 1.0
            for second in alive[position + 1 :]:
                value = adjusted_rand_score(labels[columns[first]], labels[columns[second]])
                scores[row, first, second] = scores[row, second, first] = value
    return scores


def axis_mean_agreement(cube: np.ndarray) -> np.ndarray:
    """Each feature's mean agreement across every configuration pair in one axis cube."""
    rows, cols = np.triu_indices(cube.shape[1], k=1)
    if not len(rows):
        return np.full(cube.shape[0], np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(cube[:, rows, cols], axis=1)


def sensitivity_from_axes(per_axis: Sequence[np.ndarray], feature_ids: np.ndarray) -> pd.Series:
    """Combine per-axis mean agreements into one score per feature.

    Split out from `feature_sensitivity` so the report, which has already built the same cubes
    for its figures, computes this from them instead of clustering the numbers twice.
    """
    if not len(per_axis):
        return pd.Series(np.nan, index=feature_ids, name="sensitivity")
    # Nested nanmean: an axis that is undefined for a feature must not drag the mean to NaN.
    with np.errstate(invalid="ignore"):
        values = np.nanmean(np.vstack(list(per_axis)), axis=0)
    return pd.Series(values, index=feature_ids, name="sensitivity")


def feature_sensitivity(artifact: SweepArtifact) -> pd.Series:
    """Per feature, how much the knobs move its partition, as a mean agreement in `[-1, 1]`.

    For each one-at-a-time axis, the mean ARI between every pair of configurations on that
    axis; then the mean over the five axes. 1.0 means every knob setting found the same groups
    and the feature has nothing to teach; low values mean the answer is a choice, not a fact.
    Deliberately not measured against any single configuration.
    """
    means = []
    for configs in ofat_axis_configs().values():
        present = [name for name in configs if name in artifact.config_names]
        if len(present) < 2:
            continue
        means.append(axis_mean_agreement(pairwise_ari_per_feature(artifact, present)))
    return sensitivity_from_axes(means, artifact.feature_ids)


def pick_browser_features(artifact_path: Path, count: int) -> list[int]:
    """Features spread across how much the knobs move them, most-sensitive first.

    A browser holding only stable features would show the same picture in every column and
    teach nothing; only the least-agreeing ones would suggest the knobs always matter. Sampling
    the range of `feature_sensitivity` gives both kinds, least agreement first.
    """
    artifact = load_sweep(artifact_path)
    sensitivity = feature_sensitivity(artifact).sort_values()
    if len(sensitivity) <= count:
        return [int(feature_id) for feature_id in sensitivity.index]
    picks = np.linspace(0, len(sensitivity) - 1, count).round().astype(int)
    return [int(sensitivity.index[pick]) for pick in dict.fromkeys(picks)]


def add_browser_shapes(
    sae_path: Path,
    artifact_path: Path,
    *,
    feature_ids: Sequence[int],
    configs: Sequence[SweepConfig] | None = None,
    workers: int = 8,
    patch_size: int = DEFAULT_PATCH_SIZE,
    max_patches: int = DEFAULT_MAX_PATCHES,
    min_patches: int = DEFAULT_MIN_PATCHES,
    max_shape_clusters: int = 6,
    browser_selection: str = "",
) -> Path:
    """Add the per-cluster summary shapes for a few features to a finished sweep.

    Which features are worth browsing is only knowable once the sweep has run — they are picked
    for how much the knobs move them — so the shapes cannot be computed in the first pass. They
    are recomputed for just those features here rather than for all of them, which is why this
    is a second pass and not a second sweep: clustering is deterministic, so the partitions this
    reproduces are the ones already stored.

    Every one of `feature_ids` must be a feature the sweep holds patches for: the report draws a
    browser feature's member patches out of the stored sample, so one from outside it has
    nothing to draw. `browser_selection` (how `feature_ids` were picked) and
    `max_shape_clusters` are recorded as the file's `browser_selection`/`browser_clusters`
    attrs, for `stale_sweep_reasons`.

    Raises:
        ValueError: If the artifact was swept with other `configs`, or a requested feature is
            not in its sample.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    configs = list(configs if configs is not None else build_sweep_configs())
    # Every stored shape row points at a configuration by its row in the artifact's own table, so
    # a mismatched list here would silently relabel the whole browser.
    with h5py.File(artifact_path, "r") as file:
        stored = [name.decode() if isinstance(name, bytes) else str(name) for name in file["configs/config"][:]]
        swept = set(file["patches/feature_ids"][:].tolist())
    if stored != [config.name for config in configs]:
        raise ValueError(f"{artifact_path} was swept with a different configuration list.")
    outside = sorted(set(int(feature_id) for feature_id in feature_ids) - swept)
    if outside:
        raise ValueError(
            f"Browser feature(s) {outside} are not in the sweep's sample in {artifact_path} (they were not "
            "requested, or had too few activating patches to sweep); pick browser features from the swept ones."
        )

    extracted = extract_sample_patches(
        sae_path, feature_ids, patch_size=patch_size, max_patches=max_patches, min_patches=min_patches
    )
    payloads = [
        (
            feature_id,
            patches,
            {column: metadata[column].to_numpy() for column in metadata.columns},
            configs,
            True,
            max_shape_clusters,
        )
        for feature_id, (patches, metadata) in sorted(extracted.items())
    ]
    logger.info("Computing browser shapes for %d feature(s)", len(payloads))
    if workers <= 1 or len(payloads) <= 1:
        results = [_sweep_one(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(payloads)), mp_context=mp.get_context("spawn")
        ) as executor:
            results = list(executor.map(_sweep_one, payloads))

    shapes = [shape for result in sorted(results, key=lambda r: r.feature_id) for shape in result.shapes]
    with h5py.File(artifact_path, "a") as file:
        write_group(file, "shapes", _shape_datasets(shapes, patch_size))
        file.attrs.update({"browser_selection": browser_selection, "browser_clusters": max_shape_clusters})
    logger.info("Wrote %d browser cluster row(s) into %s", len(shapes), artifact_path)
    return artifact_path


def stale_sweep_reasons(artifact_path: Path, requested: Mapping[str, object]) -> list[str]:
    """Which of `requested` a stored `cluster_sweep.h5` was not built with -- empty means reuse it.

    `requested` holds file attrs as `save_sweep`/`add_browser_shapes` record them (e.g.
    `feature_selection`, `patch_size`, `browser_clusters`). An artifact that predates one of
    them reads as not matching, so it is re-swept rather than trusted.
    """
    with h5py.File(artifact_path, "r") as file:
        stored = dict(file.attrs)
    return mismatched_attrs(stored, requested)


def save_sweep(
    out_path: Path,
    *,
    sae_path: Path,
    results: Sequence[FeatureSweep],
    configs: Sequence[SweepConfig],
    extracted: dict[int, tuple[np.ndarray, pd.DataFrame]],
    max_patches: int,
    patch_size: int,
    min_patches: int,
    workers: int,
    wall_seconds: float,
    feature_selection: str = "",
) -> Path:
    """Write one self-contained artifact: the patches, the partitions, the metrics, the shapes.

    The patches are stored so the report can be re-rendered — and new questions asked of the
    same partitions — without touching the hundreds of GB of corpus again.
    """
    feature_ids = np.array([result.feature_id for result in results], dtype=np.int64)
    n_patches = np.array([result.n_patches for result in results], dtype=np.int32)
    n_features, n_configs = len(results), len(configs)

    patches = np.full((n_features, max_patches, patch_size), np.nan, dtype=np.float32)
    series_id = np.full((n_features, max_patches), -1, dtype=np.int64)
    token_id = np.full((n_features, max_patches), -1, dtype=np.int16)
    max_activation = np.full((n_features, max_patches), np.nan, dtype=np.float32)
    labels = np.full((n_features, n_configs, max_patches), LABEL_PADDING, dtype=np.int16)
    for row, result in enumerate(results):
        feature_patches, metadata = extracted[result.feature_id]
        count = len(feature_patches)
        patches[row, :count] = feature_patches
        series_id[row, :count] = metadata["series_id"].to_numpy()
        token_id[row, :count] = metadata["token_id"].to_numpy()
        max_activation[row, :count] = metadata["max_activation"].to_numpy()
        labels[row, :, :count] = result.labels

    metrics = pd.concat([result.metrics for result in results], ignore_index=True)
    timings = pd.concat([result.timings for result in results], ignore_index=True)
    shapes = [shape for result in results for shape in result.shapes]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as file:
        file.attrs.update(
            {
                "schema_version": SCHEMA_VERSION,
                "sae_path": str(sae_path),
                "analysis_path": str(resolve_analysis_path(sae_path)),
                "patch_size": patch_size,
                "max_patches": max_patches,
                "min_patches": min_patches,
                "workers": workers,
                "wall_seconds": wall_seconds,
                "n_features": n_features,
                "n_configs": n_configs,
                "feature_selection": feature_selection,
            }
        )
        write_group(
            file,
            "patches",
            {
                "feature_ids": feature_ids,
                "n_patches": n_patches,
                "patches": patches,
                "series_id": series_id,
                "token_id": token_id,
                "max_activation": max_activation,
            },
            compressed=("patches", "series_id", "token_id", "max_activation"),
        )
        frame_to_group(file, "configs", configs_frame(configs))
        write_group(
            file,
            "labels",
            {"labels": labels},
            compressed=("labels",),
            chunks={"labels": (1, n_configs, max_patches)},
        )
        frame_to_group(file, "metrics", metrics)
        frame_to_group(file, "timings", timings)
        write_group(file, "shapes", _shape_datasets(shapes, patch_size))
    return out_path


def _shape_datasets(shapes: Sequence[ClusterShapes], patch_size: int) -> dict[str, np.ndarray]:
    """The browser's per-cluster rows as flat, row-aligned arrays."""
    scalars = ("feature_id", "config_index", "rank", "n_patches")
    floats = ("fraction",)
    curves = ("medoid", "envelope_lo", "envelope_hi")
    if not shapes:
        empty = {name: np.zeros(0, dtype=np.int64) for name in scalars}
        empty.update({name: np.zeros(0, dtype=np.float32) for name in floats})
        empty.update({name: np.zeros((0, patch_size), dtype=np.float32) for name in curves})
        return empty
    datasets: dict[str, np.ndarray] = {
        name: np.array([getattr(shape, name) for shape in shapes], dtype=np.int64) for name in scalars
    }
    datasets.update({name: np.array([getattr(shape, name) for shape in shapes], dtype=np.float32) for name in floats})
    datasets.update({name: np.array([getattr(shape, name) for shape in shapes], dtype=np.float32) for name in curves})
    return datasets


@dataclass(frozen=True, slots=True)
class SweepArtifact:
    """A finished `cluster_sweep.h5`, read back whole — see `load_sweep`."""

    path: Path
    attrs: dict
    feature_ids: np.ndarray
    n_patches: np.ndarray
    patches: np.ndarray
    configs: pd.DataFrame
    metrics: pd.DataFrame
    labels: np.ndarray
    timings: pd.DataFrame
    shapes: pd.DataFrame
    curves: dict[str, np.ndarray]

    @property
    def config_names(self) -> list[str]:
        return self.configs["config"].tolist()

    def config_index(self, name: str) -> int:
        return self.config_names.index(name)

    def feature_row(self, feature_id: int) -> int:
        rows = np.flatnonzero(self.feature_ids == feature_id)
        if not len(rows):
            raise KeyError(f"Feature {feature_id} is not in the sweep's sample in {self.path}.")
        return int(rows[0])

    def feature_patches(self, feature_id: int) -> np.ndarray:
        """That feature's patches, with the NaN padding removed."""
        row = self.feature_row(feature_id)
        return self.patches[row, : self.n_patches[row]]


def load_sweep(path: Path) -> SweepArtifact:
    """Read a `cluster_sweep.h5` written by `save_sweep`."""
    with h5py.File(path, "r") as file:
        attrs = {key: value for key, value in file.attrs.items()}
        stored_version = int(attrs.get("schema_version", -1))
        if stored_version != SCHEMA_VERSION:
            # Worth refusing rather than limping on. The configuration *names* are this file's join
            # keys, and they move whenever the shipping configuration does, so an older artifact
            # loads perfectly and then quietly answers every one-at-a-time question with a blank
            # column — a wrong report that looks like a working one.
            raise ValueError(
                f"{path} was written by schema version {stored_version}, but this is version "
                f"{SCHEMA_VERSION}. Re-run the sweep with --force to rebuild it."
            )
        patches_group, shapes_group = file["patches"], file["shapes"]
        curves = {name: shapes_group[name][:] for name in ("medoid", "envelope_lo", "envelope_hi")}
        artifact = SweepArtifact(
            path=Path(path),
            attrs=attrs,
            feature_ids=patches_group["feature_ids"][:],
            n_patches=patches_group["n_patches"][:],
            patches=patches_group["patches"][:],
            configs=group_to_frame(file["configs"]),
            metrics=group_to_frame(file["metrics"]),
            labels=file["labels/labels"][:],
            timings=group_to_frame(file["timings"]),
            shapes=group_to_frame(shapes_group, skip=tuple(curves)),
            curves=curves,
        )
    return artifact


# ------------------------------------------------------------------------------------------
# Derived downstream labels
#
# Both consumers of a clustering turn cluster *sizes* into a verdict, and neither needs the
# patches back. So every threshold combination is answered from the stored partitions, with no
# re-clustering and no LLM. Neither rule is re-implemented here: the two functions below are
# adapters that feed the sweep's arrays to the pipeline's own vectorized rules
# (`features.geometricity.geometricity_from_fracs`, `features.captioning.caption_selection_outcomes`),
# which `classify_geometricity` and `captionable_clusters` are themselves thin wrappers over.
# That way the study cannot drift away from the pipeline it is studying — it once did, disagreeing
# with captioning about whether a feature with one thin shape cluster is "no_clusters" or
# "too_fragmented". `tests/test_clustering_sweep.py` pins the agreement.
# ------------------------------------------------------------------------------------------


def cluster_size_matrix(labels: np.ndarray, max_ranks: int = MAX_CAPTIONED_CLUSTERS + 1) -> np.ndarray:
    """`(features, configs, max_ranks)` member counts per size rank, zero-padded.

    `max_ranks` bounds what any downstream rule can look at, and it has to clear captioning's cap
    by one. Captioning now captions *every* cluster, so the count of them is itself the verdict:
    truncate at the cap and a feature with more clusters than the cap is indistinguishable from one
    sitting exactly on it, and the `too_fragmented` this table is meant to derive could never fire
    — silently disagreeing with the pipeline it mirrors. One rank past the cap is enough to tell
    "over" from "at". Geometricity reads two ranks, so it is never the binding constraint.
    """
    n_features, n_configs, _ = labels.shape
    sizes = np.zeros((n_features, n_configs, max_ranks), dtype=np.int32)
    for feature in range(n_features):
        for config in range(n_configs):
            row = labels[feature, config]
            ranks = row[row >= 0]
            if len(ranks) == 0:
                continue
            counts = np.bincount(ranks, minlength=max_ranks)[:max_ranks]
            sizes[feature, config] = counts
    return sizes


def geometricity_labels(
    metrics: pd.DataFrame,
    mono_threshold: float = DOMINANCE_THRESHOLD,
    duo_threshold: float = DOMINANCE_THRESHOLD,
) -> np.ndarray:
    """`classify_geometricity`'s rule, applied to a whole metrics table."""
    return geometricity_from_fracs(
        metrics["top1_frac"].to_numpy(),
        metrics["top2_frac"].to_numpy(),
        mono_threshold=mono_threshold,
        duo_threshold=duo_threshold,
    )


def caption_outcomes(
    sizes: np.ndarray,
    totals: np.ndarray,
    max_clusters: int = MAX_CAPTIONED_CLUSTERS,
) -> tuple[np.ndarray, np.ndarray]:
    """`captionable_clusters`'s rule over size ranks: `(status, fraction_captioned)`.

    `status` is `"ok"` when the feature's clusters are captioned, `"no_clusters"` when it has no
    shape cluster at all, and `"too_fragmented"` when it has more than `max_clusters` of them —
    which the 5% size floor makes impossible, so that column is a cost guard firing rather than a
    verdict, and only the `min_cluster_fraction=0` axis can reach it. The rule itself is
    `zeitgeist.features.captioning.caption_selection_outcomes`; this only reshapes its result.

    `fraction_captioned` is NaN rather than the pipeline's `0.0` wherever `status` is not
    `"ok"`: the pipeline reports a share of one feature's patches (a partition that must sum to
    one), while this feeds means over many features, which are only meaningful conditioned on
    the feature having been captioned at all.
    """
    status, fraction, _ = caption_selection_outcomes(sizes, totals, max_clusters=max_clusters)
    return status, np.where(status == "ok", fraction, np.nan)


def run_cluster_sweep(
    sae_path: Path,
    artifact_path: Path,
    *,
    patch_size: int,
    feature_ids: Sequence[int] | None = None,
    n_features: int = 100,
    seed: int = 0,
    max_patches: int = DEFAULT_MAX_PATCHES,
    min_patches: int = DEFAULT_MIN_PATCHES,
    browser_feature_ids: Sequence[int] | None = None,
    browser_features: int = 40,
    browser_clusters: int = 12,
    workers: int = 1,
    threads_per_worker: int = 1,
    force: bool = False,
) -> bool:
    """Sweep every configuration over a feature sample into ``artifact_path``, unless it already holds this request.

    What ``zeitgeist compare cluster-sweep`` runs before rendering the report. ``feature_ids``
    unset samples ``n_features`` features with ``seed``; ``browser_feature_ids`` unset picks the
    ``browser_features`` the knobs move most. Everything that decides what the artifact holds is
    recorded as its attrs, and a stored sweep is reused only if it was built for this exact
    request (or ``force``). Returns whether it swept.
    """
    # Fail before the expensive pass, not after it: a browser feature outside the sample has no
    # stored patches to draw. (The sweep re-checks against what it actually kept, since a requested
    # feature with too few patches is dropped.)
    if browser_feature_ids is not None and feature_ids is not None and set(browser_feature_ids) - set(feature_ids):
        raise ValueError(
            f"--browser-feature-ids {sorted(set(browser_feature_ids) - set(feature_ids))} are not in --feature-ids; "
            "the browser can only show features the sweep clustered."
        )
    feature_selection = (
        f"ids:{','.join(map(str, feature_ids))}" if feature_ids is not None else f"sample:n={n_features},seed={seed}"
    )
    browser_selection = (
        f"ids:{','.join(map(str, browser_feature_ids))}"
        if browser_feature_ids is not None
        else f"spread:{browser_features}"
    )
    requested = {
        "feature_selection": feature_selection,
        "patch_size": patch_size,
        "max_patches": max_patches,
        "min_patches": min_patches,
        "browser_selection": browser_selection,
        "browser_clusters": browser_clusters,
    }
    stale = [] if force or not artifact_path.exists() else stale_sweep_reasons(artifact_path, requested)
    if stale:
        logger.info("Not reusing %s -- it was built for another request: %s", artifact_path, "; ".join(stale))
    if not (force or not artifact_path.exists() or stale):
        logger.info("Reusing %s (pass --force to sweep again)", artifact_path)
        return False

    configs = build_sweep_configs()
    if feature_ids is None:
        feature_ids = sample_features(sae_path, n_features, seed, min_patches=min_patches).tolist()
    logger.info("Sweeping %d configuration(s) over feature(s): %s", len(configs), list(feature_ids))
    # Two passes: the first clusters every sampled feature, the second revisits only the handful
    # the browser will show. Which those are is a question the first pass answers — they are
    # picked for how much the knobs move them — and their per-cluster shapes would be wasted work
    # on the rest.
    common = {
        "configs": configs,
        "workers": workers,
        "patch_size": patch_size,
        "max_patches": max_patches,
        "min_patches": min_patches,
    }
    with thread_limited_environment(threads_per_worker):
        run_sweep(sae_path, artifact_path, feature_ids=list(feature_ids), feature_selection=feature_selection, **common)
        add_browser_shapes(
            sae_path,
            artifact_path,
            feature_ids=list(browser_feature_ids)
            if browser_feature_ids is not None
            else pick_browser_features(artifact_path, browser_features),
            max_shape_clusters=browser_clusters,
            browser_selection=browser_selection,
            **common,
        )
    return True
