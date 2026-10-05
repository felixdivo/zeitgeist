"""What a caption-study rater sees: one feature's captions next to the real patches they describe.

A study item is one feature with ``caption_status == "ok"``. It carries the feature's summary
caption (``/properties/caption_title``) and, for every captioned shape cluster, the cluster's
caption phrase (``/patch_clusters/caption``) next to a sample of the cluster's member patches.

``/patch_clusters`` stores only each cluster's medoid and envelope, never its members, so the
members are recomputed: the feature's activating patches are re-extracted from the checkpoint's
own probing corpus (:meth:`~zeitgeist.clustering.patches.PatchSource.patches_for`, the same
sample ``measure-geometricity`` clustered) and re-clustered with the knobs recorded on
``/patch_clusters``. Hierarchical clustering is deterministic, so this reproduces the stored
clusters exactly — and :func:`load_feature_item` checks that it did, rather than showing a rater
patches the caption was never written from.
"""

from __future__ import annotations

import zlib
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from zeitgeist.clustering.patches import DIVERSE_CLUSTER, PatchSource, cluster_patches, open_patch_source
from zeitgeist.io.feature_analysis import load_feature_properties, load_patch_clusters

DEFAULT_N_FEATURES = 50
DEFAULT_PATCHES_PER_CLUSTER = 12


class StaleClustersError(RuntimeError):
    """The recomputed clusters disagree with ``/patch_clusters``: the captions describe other patches."""


@dataclass(frozen=True)
class ClusterItem:
    """One captioned shape cluster: its caption, its share of the feature's patches, and member patches."""

    label: str
    caption: str
    fraction: float
    patches: np.ndarray  # (n, patch_size), shape-normalized as clustered and captioned


@dataclass(frozen=True)
class FeatureItem:
    """One feature as a rater sees it: the summary caption plus each captioned cluster."""

    feature_id: int
    title: str
    clusters: tuple[ClusterItem, ...]


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else ("" if value is None else str(value))


def captioned_features(sae_path: Path) -> list[int]:
    """Every feature whose captioning succeeded (``caption_status == "ok"``), ascending."""
    properties = load_feature_properties(sae_path)
    if "caption_status" not in properties:
        return []
    status = properties["caption_status"].map(_text)
    return sorted(int(feature_id) for feature_id in properties.loc[status == "ok", "feature_id"])


def study_features(sae_path: Path, *, n: int = DEFAULT_N_FEATURES, seed: int = 0) -> list[int]:
    """The study's feature set: a seeded sample of ``n`` captioned features, ascending.

    Every rater of a study gets this same set (see :func:`rater_order` for the order they see it in).
    """
    candidates = captioned_features(sae_path)
    if len(candidates) <= n:
        return candidates
    chosen = np.random.default_rng(seed).choice(len(candidates), size=n, replace=False)
    return sorted(candidates[i] for i in chosen)


def rater_order(feature_ids: list[int], rater_id: str, *, seed: int = 0) -> list[int]:
    """``feature_ids`` shuffled per rater, so position effects spread across items instead of piling up.

    Seeded by the rater ID (a stable CRC, not Python's salted ``hash``), so a rater resuming a
    session sees the same order again.
    """
    rng = np.random.default_rng([seed, zlib.crc32(rater_id.encode())])
    return [feature_ids[i] for i in rng.permutation(len(feature_ids))]


def load_feature_item(
    sae_path: Path,
    feature_id: int,
    *,
    n_patches: int = DEFAULT_PATCHES_PER_CLUSTER,
    seed: int = 0,
    source: PatchSource | None = None,
) -> FeatureItem:
    """Assemble one feature's study item from its captions and its recomputed cluster members.

    Args:
        sae_path: Inference SAE directory.
        feature_id: A feature with ``caption_status == "ok"``.
        n_patches: Member patches shown per cluster: a seeded random sample, not the patches
            closest to the medoid, which would flatter a caption written from the medoid.
        seed: Patch-sampling seed (combined with the feature ID).
        source: An open :func:`~zeitgeist.clustering.patches.open_patch_source` to reuse.

    Raises:
        KeyError: The feature has no captioned clusters.
        StaleClustersError: Re-clustering does not reproduce ``/patch_clusters``.
    """
    properties = load_feature_properties(sae_path).set_index("feature_id")
    title = _text(properties.at[feature_id, "caption_title"]) if "caption_title" in properties else ""
    table, _, attrs = load_patch_clusters(sae_path)
    stored = table[table["feature_ids"] == feature_id].sort_values("rank")
    if stored.empty:
        raise KeyError(f"Feature {feature_id} has no /patch_clusters rows")

    with nullcontext(source) if source is not None else open_patch_source(sae_path) as opened:
        patches, metadata = opened.patches_for(
            feature_id, patch_size=int(attrs["patch_size"]), max_patches=int(attrs["max_patches"])
        )
    result = cluster_patches(
        feature_id,
        patches,
        metadata,
        metric=str(attrs["metric"]),
        distance_threshold_factor=float(attrs["distance_threshold_factor"]),
        min_cluster_fraction=float(attrs["min_cluster_fraction"]),
        linkage_method=str(attrs["linkage_method"]),
        max_shift=int(attrs["max_shift"]),
    )
    recomputed, _ = result.cluster_summary()
    expected = list(zip(stored["cluster"].map(_text), stored["n_patches"].astype(int), strict=True))
    got = list(zip(recomputed["cluster"], recomputed["n_patches"].astype(int), strict=True))
    if got != expected:
        raise StaleClustersError(
            f"Feature {feature_id}: re-clustering gives {got}, /patch_clusters holds {expected}. "
            "Re-run `zeitgeist features measure-geometricity` (and captioning) for this SAE."
        )

    rng = np.random.default_rng([seed, feature_id])
    clusters = []
    for row in stored.itertuples(index=False):
        label, caption = _text(row.cluster), _text(row.caption)
        if label == DIVERSE_CLUSTER or not caption:
            continue
        members = result.members(label)
        chosen = np.sort(rng.choice(len(members), size=min(n_patches, len(members)), replace=False))
        clusters.append(ClusterItem(label, caption, float(row.fraction), members[chosen]))
    if not clusters:
        raise KeyError(f"Feature {feature_id} has no captioned clusters")
    return FeatureItem(int(feature_id), title, tuple(clusters))
