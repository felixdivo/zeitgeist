"""What a study rater is shown: captioned features, per-rater order, and the recomputed patches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from atlas_data import DIVERSE_FEATURE, LIVE_IDS, add_captions, add_facets

from zeitgeist.io.feature_analysis import load_patch_clusters, upsert_patch_cluster_columns
from zeitgeist.study import items

CLUSTERED = 9  # two clusters of 6 and 2 patches under the fixture's clustering


@pytest.fixture
def captioned(synthetic_analysis: Path) -> Path:
    add_captions(synthetic_analysis)
    return synthetic_analysis


def test_captioned_features_are_the_ok_ones(captioned: Path) -> None:
    assert items.captioned_features(captioned) == sorted(LIVE_IDS)


def test_a_sae_without_captions_has_no_captioned_features(synthetic_analysis: Path) -> None:
    add_facets(synthetic_analysis, feature_id=4)  # writes /properties, but no caption_status column
    assert items.captioned_features(synthetic_analysis) == []


def test_study_features_sample_is_seeded_sorted_and_capped(captioned: Path) -> None:
    first = items.study_features(captioned, n=3, seed=5)
    assert first == items.study_features(captioned, n=3, seed=5)
    assert first == sorted(first) and len(set(first)) == 3 and set(first) <= set(LIVE_IDS)
    assert any(items.study_features(captioned, n=3, seed=seed) != first for seed in range(6, 12))
    assert items.study_features(captioned, n=100) == sorted(LIVE_IDS)  # fewer candidates than asked for


def test_rater_order_is_a_stable_per_rater_permutation() -> None:
    features = list(range(20))
    alice = items.rater_order(features, "alice")
    assert sorted(alice) == features
    assert alice == items.rater_order(features, "alice")
    assert alice != items.rater_order(features, "bob")
    assert alice != items.rater_order(features, "alice", seed=1)
    assert features == list(range(20))  # the input is not shuffled in place


def test_item_carries_both_caption_kinds_and_member_patches(captioned: Path) -> None:
    item = items.load_feature_item(captioned, CLUSTERED, n_patches=4)
    assert item.feature_id == CLUSTERED
    assert item.title == f"title {CLUSTERED}"
    table, _, _ = load_patch_clusters(captioned)
    stored = table[table["feature_ids"] == CLUSTERED].sort_values("rank")
    assert [c.label for c in item.clusters] == stored["cluster"].tolist()
    assert all(c.caption == f"{c.label} caption" for c in item.clusters)
    big, small = item.clusters
    assert big.patches.shape == (4, 16)
    assert small.patches.shape == (2, 16)  # every member, when the cluster is smaller than the sample
    assert big.fraction == pytest.approx(0.75)


def test_the_diverse_bucket_and_uncaptioned_clusters_are_skipped(captioned: Path) -> None:
    table, _, _ = load_patch_clusters(captioned)
    assert "diverse" in set(table.loc[table["feature_ids"] == DIVERSE_FEATURE, "cluster"])
    labels = [c.label for c in items.load_feature_item(captioned, DIVERSE_FEATURE).clusters]
    assert labels and "diverse" not in labels

    # Blank the caption of one of feature 9's two clusters, the way a failed caption call leaves it.
    captions = table["caption"].to_numpy(dtype=object).copy()
    captions[((table["feature_ids"] == CLUSTERED) & (table["rank"] == 1)).to_numpy()] = ""
    upsert_patch_cluster_columns(captioned, {"caption": captions})
    assert [c.label for c in items.load_feature_item(captioned, CLUSTERED).clusters] == ["cluster 2"]

    captions[(table["feature_ids"] == CLUSTERED).to_numpy()] = ""
    upsert_patch_cluster_columns(captioned, {"caption": captions})
    with pytest.raises(KeyError, match="no captioned clusters"):
        items.load_feature_item(captioned, CLUSTERED)


def test_patch_sampling_is_deterministic_per_seed(captioned: Path) -> None:
    def patches(seed: int) -> np.ndarray:
        return items.load_feature_item(captioned, CLUSTERED, n_patches=3, seed=seed).clusters[0].patches

    np.testing.assert_array_equal(patches(0), patches(0))
    assert any(not np.array_equal(patches(0), patches(seed)) for seed in range(1, 6))


def test_a_feature_without_clusters_is_a_key_error(captioned: Path) -> None:
    with pytest.raises(KeyError, match="no /patch_clusters rows"):
        items.load_feature_item(captioned, 0)


def test_stored_clusters_that_re_clustering_does_not_reproduce_are_stale(captioned: Path) -> None:
    table, _, _ = load_patch_clusters(captioned)
    n_patches = table["n_patches"].to_numpy().copy()
    n_patches[(table["feature_ids"] == CLUSTERED).to_numpy()] += 1
    upsert_patch_cluster_columns(captioned, {"n_patches": n_patches})
    with pytest.raises(items.StaleClustersError, match="measure-geometricity"):
        items.load_feature_item(captioned, CLUSTERED)
    assert items.load_feature_item(captioned, 4).clusters  # other features are unaffected
