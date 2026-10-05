"""Extract and shape-cluster the input patches that activate an SAE feature.

Each complete series is z-scored before its maximum-activating patch is sliced.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform

from zeitgeist.data import ActivationHDF5Store, extract_univariate_signal
from zeitgeist.io import FeatureFiringIndex, load_feature_firing_index
from zeitgeist.io.token_alignment import patch_slice

DIVERSE_CLUSTER = "diverse"

# The shipping clustering configuration, written down exactly once. `zeitgeist.clustering.sweep`
# compared every alternative on the same features and these are what it settled on: tolerating a
# one-step misalignment merges the shapes a reader calls the same, and a cut at 0.8 of the max
# merge height splits what is genuinely different without splintering. The MAD outlier test moved
# 0.2% of patches once the size floor became a share — it was doing no work, so the pipeline does
# not run it at all; it survives only as one of the sweep's axes (see `cluster_from_distances`).
#
# Every default that means "what the pipeline runs" reads these: `cluster_patches` here,
# `zeitgeist.features.geometricity`, `zeitgeist.cli.features.measure_geometricity`'s flags, and the
# sweep's anchor. A test compares the CLI's parsed defaults against them knob by knob, so the
# copies cannot drift apart again.
# Which patches exist at all, as opposed to how they are grouped. The sweep holds these at the
# production values throughout — varying them would change the input to every configuration
# rather than the configuration — so they are one constant each, read by the library, both CLIs
# and the sweep alike.
DEFAULT_PATCH_SIZE = 16
DEFAULT_MAX_PATCHES = 1000
DEFAULT_MIN_PATCHES = 50

DEFAULT_METRIC = "shift"
DEFAULT_MAX_SHIFT = 1
DEFAULT_DISTANCE_THRESHOLD_FACTOR = 0.8
DEFAULT_LINKAGE_METHOD = "average"
DEFAULT_MIN_CLUSTER_FRACTION = 0.05


@dataclass(frozen=True, slots=True)
class PatchSource:
    """The two open file handles patch extraction reads from, reusable across features.

    Held open by :func:`open_patch_source`. Anything looping over more than a couple of
    features should open one source and pass it down, rather than paying the open/close of
    the analysis file *and* the (hundreds of GB) activation corpus once per feature.
    """

    firing_index: FeatureFiringIndex
    h5_store: ActivationHDF5Store

    def has_feature(self, feature_id: int) -> bool:
        """Whether the firing index stores hits for `feature_id` (it fired at build time).

        The explicit membership test callers make *before* :meth:`patches_for`, so a feature
        that never fired is told apart from a `KeyError` raised by a bug further down.
        """
        ids = self.firing_index.feature_ids  # sorted ascending
        position = int(np.searchsorted(ids, feature_id))
        return position < len(ids) and int(ids[position]) == int(feature_id)

    def patches_for(
        self,
        feature_id: int,
        patch_size: int = DEFAULT_PATCH_SIZE,
        max_patches: int = DEFAULT_MAX_PATCHES,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Slice the maximum-activating patch out of every indexed series that fires a feature.

        Exactly one patch per indexed series, so the returned patches inherit the firing
        index's unbiased per-series sampling. Taking *every* fired patch of every series
        instead would over-weight series where the feature fires repeatedly — see
        :class:`~zeitgeist.io.corpus_scan.SeriesHit`.

        Args:
            feature_id: SAE feature to pull activating patches for.
            patch_size: Patch length in timesteps.
            max_patches: Maximum number of indexed hits to pull from the firing index.

        Returns:
            ``(patches, patch_metadata)``. ``patches`` is ``(n, patch_size)`` float64,
            z-scored against its full source series. ``patch_metadata`` has one row per
            patch with ``series_id``, ``token_id``, and ``max_activation`` columns.

        Raises:
            KeyError: If the feature is absent from the firing index (dead at build time).
        """
        hits = self.firing_index.hits_for(feature_id, n=max_patches)
        patches = []
        metadata = []
        for hit in hits:
            signal = extract_univariate_signal(self.h5_store.sig_ds, hit.series_id)
            center = np.nanmean(signal)
            scale = np.nanstd(signal)
            normalized = (signal - center) / scale if scale > 0 else signal - center
            token_id = hit.peak_token
            # One block convention for the whole library -- see zeitgeist.io.token_alignment.
            patch = normalized[patch_slice(token_id, patch_size)]
            if len(patch) != patch_size or not np.isfinite(patch).all():
                continue
            patches.append(patch)
            metadata.append(
                {
                    "series_id": int(hit.series_id),
                    "token_id": token_id,
                    "max_activation": float(hit.max_activation),
                }
            )

        return np.asarray(patches, dtype=np.float64), pd.DataFrame(metadata)


@contextmanager
def open_patch_source(sae_path: Path) -> Iterator[PatchSource]:
    """Open the firing index and its activation corpus once, for many `patches_for` calls.

    Args:
        sae_path: Inference SAE directory (must contain the feature firing index).
    """
    with (
        load_feature_firing_index(sae_path) as firing_index,
        ActivationHDF5Store(
            firing_index.hdf5_path,
            activation_key=firing_index.activation_key,
            signal_key="model_input",
        ) as h5_store,
    ):
        yield PatchSource(firing_index=firing_index, h5_store=h5_store)


def extract_activating_patches(
    sae_path: Path,
    feature_id: int,
    patch_size: int = DEFAULT_PATCH_SIZE,
    max_patches: int = DEFAULT_MAX_PATCHES,
    source: PatchSource | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """One-shot :meth:`PatchSource.patches_for`: open the source, extract, close.

    Args:
        sae_path: Inference SAE directory (must contain the feature firing index).
            Ignored when `source` is given.
        feature_id: SAE feature to pull activating patches for.
        patch_size: Patch length in timesteps.
        max_patches: Maximum number of indexed hits to pull from the firing index.
        source: An already-open :class:`PatchSource` to read from instead of opening
            (and closing) one for this single call — what a loop over many features
            should pass, via :func:`open_patch_source`.

    Returns:
        See :meth:`PatchSource.patches_for`.
    """
    if source is not None:
        return source.patches_for(feature_id, patch_size=patch_size, max_patches=max_patches)
    with open_patch_source(sae_path) as opened:
        return opened.patches_for(feature_id, patch_size=patch_size, max_patches=max_patches)


@dataclass(frozen=True, slots=True)
class PatchClusterResult:
    """Shape-clustered activating patches for one SAE feature.

    `distance_threshold` is the resolved cut height when clustering was cut by
    distance (via `distance_threshold` or `distance_threshold_factor`); `None`
    when cut by a forced `num_clusters` instead.
    """

    feature_id: int
    patch_size: int
    patches: np.ndarray
    shape_patches: np.ndarray
    patch_metadata: pd.DataFrame
    linkage_matrix: np.ndarray
    distance_threshold: float | None = None

    @property
    def cluster_order(self) -> list[str]:
        """Cluster labels sorted by size, with `DIVERSE_CLUSTER` (if present) last."""
        sizes = self.patch_metadata["cluster"].value_counts()
        order = [cluster_id for cluster_id in sizes.index if cluster_id != DIVERSE_CLUSTER]
        if DIVERSE_CLUSTER in sizes.index:
            order.append(DIVERSE_CLUSTER)
        return order

    def members(self, cluster: str) -> np.ndarray:
        """Shape-normalized patches belonging to `cluster`."""
        rows = (self.patch_metadata["cluster"] == cluster).to_numpy()
        return self.shape_patches[rows]

    def medoid_shape(self, cluster: str) -> np.ndarray:
        """`cluster`'s medoid: the real member patch closest (by clustering distance) to all others.

        Found by position rather than by `patch_metadata`'s index labels, so it holds whatever
        index the metadata frame carries -- the rows of `shape_patches` are positional.
        """
        rows = np.flatnonzero((self.patch_metadata["cluster"] == cluster).to_numpy())
        distances = self.patch_metadata["distance_to_cluster_medoid"].to_numpy()[rows]
        return self.shape_patches[rows[np.argmin(distances)]]

    def representatives(self, cluster: str, n: int = 12) -> pd.DataFrame:
        """The `n` real patches closest to `cluster`'s medoid (its most central real member).

        The medoid itself (see `medoid_shape`) is always the first row.
        """
        return self.patch_metadata[self.patch_metadata["cluster"] == cluster].nsmallest(n, "distance_to_cluster_medoid")

    def envelope(self, cluster: str, lo: float = 10, hi: float = 90) -> tuple[np.ndarray, np.ndarray]:
        """Per-timestep `lo`/`hi` percentile band across `cluster`'s members.

        Captures how tightly members hug the medoid — the information the per-member overlay in
        `overview.pdf` conveyed, at a fraction of the storage. Computed here because it is the
        only point where the member patches exist.
        """
        members = self.members(cluster)
        return np.percentile(members, lo, axis=0), np.percentile(members, hi, axis=0)

    def cluster_summary(self) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        """Per-cluster summary rows plus row-aligned (n_clusters, patch_size) shape arrays.

        Returns exactly the arrays `zeitgeist.io.save_patch_clusters` expects: a frame with
        `cluster`, `rank`, `n_patches`, `fraction`, `spread`, and a dict with
        "medoids", "envelope_lo", "envelope_hi". Rows follow `cluster_order` (largest first,
        `DIVERSE_CLUSTER` last), so `rank` is just the row position.
        """
        total = len(self.patch_metadata)
        rows = []
        medoids, envelope_los, envelope_his = [], [], []
        for rank, cluster in enumerate(self.cluster_order):
            members_mask = self.patch_metadata["cluster"] == cluster
            n_patches = int(members_mask.sum())
            spread = float(self.patch_metadata.loc[members_mask, "distance_to_cluster_medoid"].mean())
            rows.append(
                {
                    "cluster": cluster,
                    "rank": rank,
                    "n_patches": n_patches,
                    "fraction": n_patches / total if total else 0.0,
                    "spread": spread,
                }
            )
            medoids.append(self.medoid_shape(cluster))
            lo, hi = self.envelope(cluster)
            envelope_los.append(lo)
            envelope_his.append(hi)

        frame = pd.DataFrame(rows, columns=["cluster", "rank", "n_patches", "fraction", "spread"])
        shapes = {
            "medoids": np.asarray(medoids, dtype=np.float64).reshape(len(rows), self.patch_size),
            "envelope_lo": np.asarray(envelope_los, dtype=np.float64).reshape(len(rows), self.patch_size),
            "envelope_hi": np.asarray(envelope_his, dtype=np.float64).reshape(len(rows), self.patch_size),
        }
        return frame, shapes


def shape_normalize(patches: np.ndarray) -> np.ndarray:
    """Remove each patch's own offset and scale, so clustering compares shape only."""
    patch_means = patches.mean(axis=1, keepdims=True)
    patch_scales = patches.std(axis=1, keepdims=True)
    return (patches - patch_means) / np.where(patch_scales > 0, patch_scales, 1)


def patch_distances(
    a: np.ndarray,
    b: np.ndarray | None = None,
    *,
    metric: str = "euclidean",
    max_shift: int = DEFAULT_MAX_SHIFT,
    global_constraint: str | None = None,
    sakoe_chiba_radius: int | None = None,
) -> np.ndarray:
    """Pairwise distances between shape-normalized patches, under one of four metrics.

    `cluster_patches` clusters on one of these; having it callable on its own lets a caller pay
    for one distance matrix and then cluster it many ways (see `cluster_from_distances`).

    Args:
        a: `(n, patch_size)` shape-normalized patches.
        b: Second set, or `None` to compare `a` against itself.
        metric: One of

            - `"euclidean"` — pointwise L2 on the shapes.
            - `"spectral"` — L2 on `|rfft|` with the ~zero DC bin dropped, so patches group by
              which frequencies dominate rather than by pointwise shape.
            - `"shift"` — smallest L2 over every relative shift in `[-max_shift, max_shift]`,
              keeping the overlapping timesteps and rescaling by `sqrt(patch_size / overlap)`
              so it stays comparable to the unshifted distance. `max_shift=0` is `"euclidean"`.
              The non-overlapping ends are trimmed rather than constant-padded: padding would
              compare a real edge value against an arbitrary invented one in exactly the region
              a shift-tolerant metric exists to be lenient about (e.g. a spike right at the
              patch boundary), whereas trimming only ever extrapolates the *observed* overlap's
              average per-timestep distance onto the untrimmed region.
            - `"dtw"` — `tslearn.metrics.cdist_dtw`, which additionally tolerates local
              stretching of the time axis (a pure shift is one particular warping).

        max_shift: Largest relative shift for `metric="shift"`, in `[0, patch_size)`: a shift of
            a whole patch leaves no overlap to compare.
        global_constraint: DTW warping window: `"sakoe_chiba"`, or `None` for an unconstrained
            warp. Constraining it bounds how far the alignment may wander off the diagonal,
            which keeps genuinely different shapes from being warped onto each other. Itakura
            parallelogram windows were swept (`zeitgeist.clustering.sweep.METRICS`) and dropped:
            three more DTW passes bought no partition worth the cost over Sakoe-Chiba. Passing
            `"itakura"` raises rather than silently running an unswept configuration.
        sakoe_chiba_radius: Band half-width, in timesteps, for `"sakoe_chiba"`.

    Returns:
        A `(len(a), len(b))` matrix, or the symmetric `(len(a), len(a))` one when `b` is None.
    """
    if global_constraint == "itakura":
        raise ValueError(
            "global_constraint='itakura' is not supported: swept in zeitgeist.clustering.sweep and "
            "dropped as not worth a full DTW pass over the Sakoe-Chiba alternative. Use "
            "'sakoe_chiba' or None."
        )
    if metric == "euclidean":
        return cdist(a, b if b is not None else a, metric="euclidean")
    if metric == "spectral":
        spectra = np.abs(np.fft.rfft(a, axis=1))[:, 1:]  # drop the ~zero DC bin
        other = spectra if b is None else np.abs(np.fft.rfft(b, axis=1))[:, 1:]
        return cdist(spectra, other, metric="euclidean")
    if metric == "shift":
        return _shifted_distances(a, a if b is None else b, max_shift, symmetric=b is None)
    if metric == "dtw":
        from tslearn.metrics import cdist_dtw  # lazy: numba JIT import cost, only pay it for DTW

        distances = cdist_dtw(
            a,
            b,
            global_constraint=global_constraint,
            sakoe_chiba_radius=sakoe_chiba_radius,
        )
        if b is None:
            np.fill_diagonal(distances, 0.0)  # tslearn leaves float dust on the diagonal
        return distances
    raise ValueError(f"Unknown metric {metric!r}; expected euclidean, spectral, shift or dtw.")


def _shifted_distances(a: np.ndarray, b: np.ndarray, max_shift: int, *, symmetric: bool) -> np.ndarray:
    """Smallest distance over every relative shift — see `patch_distances`'s `"shift"` metric,
    including why the non-overlapping ends are trimmed rather than padded."""
    patch_size = a.shape[1]
    if not 0 <= max_shift < patch_size:
        # A shift of a whole patch slices both sides down to nothing: there is no overlap left to
        # measure, and the empty slices would turn into NaN distances rather than an error.
        raise ValueError(f"max_shift must be in [0, patch_size={patch_size}), got {max_shift}")
    best = np.full((len(a), len(b)), np.inf)
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            u, v = a[:, shift:], b[:, : patch_size - shift]
        else:
            u, v = a[:, : patch_size + shift], b[:, -shift:]
        best = np.minimum(best, cdist(u, v, metric="euclidean") * np.sqrt(patch_size / u.shape[1]))
    if symmetric:
        best = np.minimum(best, best.T)
        np.fill_diagonal(best, 0.0)
    return best


def _medoid_index(square_distances: np.ndarray, member_rows: np.ndarray) -> int:
    """Row index (into the full patch array) of the member with smallest total distance to the rest."""
    sub_distances = square_distances[np.ix_(member_rows, member_rows)]
    return member_rows[np.argmin(sub_distances.sum(axis=1))]


def cluster_from_distances(
    feature_id: int,
    patches: np.ndarray,
    shape_patches: np.ndarray,
    condensed_distances: np.ndarray,
    patch_metadata: pd.DataFrame,
    min_cluster_fraction: float,
    linkage_method: str,
    *,
    num_clusters: int | None = None,
    distance_threshold: float | None = None,
    distance_threshold_factor: float | None = None,
    outlier_mad_multiplier: float = float("inf"),
) -> PatchClusterResult:
    """Shared hierarchical-clustering + diverse-reassignment core.

    Public because the distance matrix is the expensive part: a caller comparing many
    clusterings of the same patches (see `zeitgeist.clustering.sweep`) computes one
    `condensed_distances` with `patch_distances` and then cuts it every way it wants, instead
    of paying for the distances once per configuration.

    `condensed_distances` (a `scipy.spatial.distance.pdist`-format 1D array) drives
    the actual clustering (linkage + medoid distances); `shape_patches` is only
    carried along for display (mean shape, representative plots) and may be a
    different representation of the same patches (e.g. time-domain shape while
    `condensed_distances` come from a spectrum or a warping-tolerant metric).

    Exactly one of these must be given:
      - `num_clusters`: force this many clusters (`criterion="maxclust"`).
      - `distance_threshold`: cut the dendrogram wherever a merge exceeds this
        distance (`criterion="distance"`).
      - `distance_threshold_factor`: like `distance_threshold`, but computed as
        `factor * this linkage tree's own max merge distance` — collapses the
        common "one run with num_clusters just to find the right threshold
        scale, then a second real run with distance_threshold" pattern into a
        single call and a single (usually the expensive part, e.g. DTW)
        `condensed_distances` computation instead of two.

    Clusters holding less than `min_cluster_fraction` of the feature's patches are dissolved
    into the catch-all `DIVERSE_CLUSTER`. `outlier_mad_multiplier` adds a second, per-member
    route there: a member becomes "diverse" if its distance to its cluster's medoid (the real
    member with the smallest total distance to the rest — metric-agnostic, unlike a coordinate
    median) is more than that many MADs above the cluster's median distance. The pipeline never
    runs that test (the default `inf` is off); it exists only as one axis of
    `zeitgeist.clustering.sweep`, which is why it is a keyword here and nowhere else.

    `patch_metadata` may carry any index: the returned copy is re-indexed `0..n-1`, so its row
    labels line up with the rows of `patches`/`shape_patches`. It also carries
    `diverse_reason`: `"small_cluster"` for patches whose whole raw cluster held under
    `min_cluster_fraction` of the feature, `"outlier"` for patches the MAD test rejected from a
    cluster that was otherwise kept, and `""` for everything else.
    """
    given = sum(x is not None for x in (num_clusters, distance_threshold, distance_threshold_factor))
    if given != 1:
        raise ValueError("Exactly one of num_clusters, distance_threshold, or distance_threshold_factor must be given.")

    patch_metadata = patch_metadata.reset_index(drop=True)
    square_distances = squareform(condensed_distances, checks=False)

    linkage_matrix = linkage(condensed_distances, method=linkage_method)
    if num_clusters is not None:
        raw_cluster_ids = fcluster(linkage_matrix, t=num_clusters, criterion="maxclust")
        resolved_distance_threshold = None
    else:
        if distance_threshold_factor is not None:
            distance_threshold = distance_threshold_factor * linkage_matrix[:, 2].max()
        raw_cluster_ids = fcluster(linkage_matrix, t=distance_threshold, criterion="distance")
        resolved_distance_threshold = distance_threshold
    raw_cluster_sizes = pd.Series(raw_cluster_ids).value_counts()
    # The floor is a *share* of this feature's patches, not a member count: five patches mean
    # something quite different for a feature with 60 of them than for one with 1000. Shares are
    # compared directly rather than rounded to a member count, so `0.0` cleanly means "no floor".
    diverse_cluster_ids = set(raw_cluster_sizes[raw_cluster_sizes / len(raw_cluster_ids) < min_cluster_fraction].index)
    # The two routes into "diverse" are tracked apart, since they answer different questions:
    # `small_cluster` says the cut fragmented the feature, `outlier` says a member did not fit
    # the shape its own cluster settled on.
    small_mask = np.isin(raw_cluster_ids, list(diverse_cluster_ids))
    outlier_mask = np.zeros(len(raw_cluster_ids), dtype=bool)

    # An infinite multiplier turns the MAD test off. Worth its own branch rather than relying on
    # the arithmetic: a cluster whose members are all equidistant from the medoid has `mad == 0`,
    # and `inf * 0` is NaN, which would compare false by luck rather than by intent.
    if np.isfinite(outlier_mad_multiplier):
        for raw_cluster_id in raw_cluster_sizes.index:
            if raw_cluster_id in diverse_cluster_ids:
                continue
            member_rows = np.flatnonzero(raw_cluster_ids == raw_cluster_id)
            medoid = _medoid_index(square_distances, member_rows)
            distances = square_distances[medoid, member_rows]
            center = np.median(distances)
            mad = np.median(np.abs(distances - center))
            cutoff = center + outlier_mad_multiplier * 1.4826 * mad
            outlier_mask[member_rows] = distances > cutoff

    diverse_mask = small_mask | outlier_mask
    cluster_labels = np.array(
        [
            DIVERSE_CLUSTER if is_diverse else f"cluster {cluster_id}"
            for cluster_id, is_diverse in zip(raw_cluster_ids, diverse_mask, strict=True)
        ]
    )
    distance_to_medoid = np.full(len(cluster_labels), np.nan)
    for cluster_id in np.unique(cluster_labels):
        member_rows = np.flatnonzero(cluster_labels == cluster_id)
        medoid = _medoid_index(square_distances, member_rows)
        distance_to_medoid[member_rows] = square_distances[medoid, member_rows]

    patch_metadata["cluster"] = cluster_labels
    patch_metadata["diverse_reason"] = np.where(small_mask, "small_cluster", np.where(outlier_mask, "outlier", ""))
    patch_metadata["distance_to_cluster_medoid"] = distance_to_medoid

    return PatchClusterResult(
        feature_id=feature_id,
        patch_size=patches.shape[1],
        patches=patches,
        shape_patches=shape_patches,
        patch_metadata=patch_metadata,
        linkage_matrix=linkage_matrix,
        distance_threshold=resolved_distance_threshold,
    )


def cluster_patches(
    feature_id: int,
    patches: np.ndarray,
    patch_metadata: pd.DataFrame,
    *,
    metric: str = DEFAULT_METRIC,
    num_clusters: int | None = None,
    distance_threshold: float | None = None,
    distance_threshold_factor: float | None = None,
    min_cluster_fraction: float = DEFAULT_MIN_CLUSTER_FRACTION,
    linkage_method: str = DEFAULT_LINKAGE_METHOD,
    **distance_kwargs: object,
) -> PatchClusterResult:
    """Hierarchically cluster activating patches by shape (each patch's offset and scale removed).

    The one-call front end over `patch_distances` + `cluster_from_distances`: the patches are
    shape-normalized, compared under `metric` (with `distance_kwargs` such as `max_shift` or
    `sakoe_chiba_radius` forwarded to `patch_distances`), and cut by exactly one of
    `num_clusters`, `distance_threshold` or `distance_threshold_factor` — see
    `cluster_from_distances`. A distance cut lets the cluster count be whatever the data
    supports; prefer `distance_threshold_factor` over a `num_clusters` run followed by a
    `distance_threshold` one, which pays for the `O(n^2)` distances twice. Clusters holding less
    than `min_cluster_fraction` of the feature's patches are folded into "diverse".

    Args:
        feature_id: SAE feature the patches were extracted for.
        patches: `(n, patch_size)` array from `extract_activating_patches`.
        patch_metadata: Matching metadata frame from `extract_activating_patches`.
        metric: `patch_distances` metric — the pipeline's is `DEFAULT_METRIC`.
        num_clusters: Number of clusters to force via `fcluster(..., criterion="maxclust")`.
        distance_threshold: Cut the dendrogram wherever a merge exceeds this distance.
        distance_threshold_factor: Cut at `factor * this run's own max linkage distance`.
        min_cluster_fraction: Share of the feature's patches below which a cluster becomes
            "diverse"; `0.0` turns the floor off.
        linkage_method: `scipy.cluster.hierarchy.linkage` method.
        **distance_kwargs: Forwarded to `patch_distances` (`max_shift`, `global_constraint`,
            `sakoe_chiba_radius`).

    Returns:
        A `PatchClusterResult` whose `patch_metadata` gains `cluster`, `diverse_reason` and
        `distance_to_cluster_medoid` (in `metric`'s units, so `representatives()` picks the
        patches closest to the medoid under that same distance).
    """
    shape_patches = shape_normalize(patches)
    condensed = squareform(patch_distances(shape_patches, metric=metric, **distance_kwargs), checks=False)
    return cluster_from_distances(
        feature_id,
        patches,
        shape_patches,
        condensed,
        patch_metadata,
        min_cluster_fraction,
        linkage_method,
        num_clusters=num_clusters,
        distance_threshold=distance_threshold,
        distance_threshold_factor=distance_threshold_factor,
    )
