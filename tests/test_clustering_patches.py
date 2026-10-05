"""Tests for `patch_distances`, `cluster_from_distances`/`cluster_patches`, `.envelope()` and `.cluster_summary()`."""

import unittest

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform

from zeitgeist.clustering.patches import (
    DIVERSE_CLUSTER,
    PatchClusterResult,
    cluster_from_distances,
    cluster_patches,
    patch_distances,
    shape_normalize,
)
from zeitgeist.io.token_alignment import (
    patch_slice,
    token_index_to_patch_bounds,
    token_index_to_signal_index,
    token_mask_to_signal_spans,
)


def _synthetic_result() -> PatchClusterResult:
    """A tiny 2-cluster (+ diverse) result with distinct, known shapes.

    "cluster 0" (3 members) is a clean rising ramp with small per-member noise; "cluster 1" (2
    members) is a flatter, noisier shape; `DIVERSE_CLUSTER` (1 member) is a lone outlier.
    `distance_to_cluster_medoid` is hand-picked (not literally derived from the shapes) since
    `cluster_summary`/`spread` only need to read that existing column back, not recompute it.
    """
    patch_size = 4
    shape_patches = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],  # cluster 0 (medoid: distance 0.0)
            [0.0, 1.0, 2.0, 4.0],  # cluster 0
            [0.0, 2.0, 2.0, 3.0],  # cluster 0
            [1.0, 1.0, 1.0, 1.0],  # cluster 1 (medoid: distance 0.0)
            [1.0, 1.0, 2.0, 1.0],  # cluster 1
            [5.0, -5.0, 5.0, -5.0],  # diverse
        ]
    )
    metadata = pd.DataFrame(
        {
            "cluster": ["cluster 0", "cluster 0", "cluster 0", "cluster 1", "cluster 1", DIVERSE_CLUSTER],
            "distance_to_cluster_medoid": [0.0, 1.0, 1.0, 0.0, 0.5, 0.0],
        }
    )
    return PatchClusterResult(
        feature_id=7,
        patch_size=patch_size,
        patches=shape_patches,
        shape_patches=shape_patches,
        patch_metadata=metadata,
        linkage_matrix=np.zeros((0, 4)),
    )


# Immutable (frozen dataclass) and deterministic, and every test below only reads it, so it's
# built once rather than once per test.
_RESULT = _synthetic_result()


class TestEnvelope(unittest.TestCase):
    def test_matches_percentile_of_members(self) -> None:
        for cluster, kwargs, lo_pct, hi_pct in (
            ("cluster 0", {"lo": 10, "hi": 90}, 10, 90),  # explicit args, still the default band
            ("cluster 1", {}, 10, 90),  # default band
            ("cluster 0", {"lo": 25, "hi": 75}, 25, 75),  # custom band
        ):
            with self.subTest(cluster=cluster, **kwargs):
                members = _RESULT.members(cluster)
                lo, hi = _RESULT.envelope(cluster, **kwargs)
                np.testing.assert_allclose(lo, np.percentile(members, lo_pct, axis=0))
                np.testing.assert_allclose(hi, np.percentile(members, hi_pct, axis=0))

    def test_medoid_is_bracketed_by_its_own_envelope(self) -> None:
        lo, hi = _RESULT.envelope("cluster 0", lo=10, hi=90)
        medoid = _RESULT.medoid_shape("cluster 0")
        self.assertTrue(np.all(lo <= medoid + 1e-9))
        self.assertTrue(np.all(hi >= medoid - 1e-9))


class TestClusterSummary(unittest.TestCase):
    def test_rows_follow_cluster_order_with_diverse_last(self) -> None:
        frame, _shapes = _RESULT.cluster_summary()

        self.assertEqual(list(frame["cluster"]), ["cluster 0", "cluster 1", DIVERSE_CLUSTER])
        self.assertEqual(list(frame["rank"]), [0, 1, 2])

    def test_n_patches_and_fraction(self) -> None:
        frame, _shapes = _RESULT.cluster_summary()

        self.assertEqual(list(frame["n_patches"]), [3, 2, 1])
        total = 6
        np.testing.assert_allclose(frame["fraction"], [3 / total, 2 / total, 1 / total])
        self.assertAlmostEqual(float(frame["fraction"].sum()), 1.0)

    def test_spread_is_mean_distance_to_medoid(self) -> None:
        frame, _shapes = _RESULT.cluster_summary()

        # cluster 0: mean([0.0, 1.0, 1.0]); cluster 1: mean([0.0, 0.5]); diverse: mean([0.0]).
        np.testing.assert_allclose(frame["spread"], [2.0 / 3.0, 0.25, 0.0], atol=1e-9)

    def test_shapes_are_row_aligned_with_frame(self) -> None:
        frame, shapes = _RESULT.cluster_summary()

        self.assertEqual(shapes["medoids"].shape, (3, _RESULT.patch_size))
        self.assertEqual(shapes["envelope_lo"].shape, (3, _RESULT.patch_size))
        self.assertEqual(shapes["envelope_hi"].shape, (3, _RESULT.patch_size))
        for row, cluster in enumerate(frame["cluster"]):
            np.testing.assert_allclose(shapes["medoids"][row], _RESULT.medoid_shape(cluster))
            lo, hi = _RESULT.envelope(cluster)
            np.testing.assert_allclose(shapes["envelope_lo"][row], lo)
            np.testing.assert_allclose(shapes["envelope_hi"][row], hi)


def _two_family_patches(seed: int = 0, n: int = 24) -> np.ndarray:
    """`n` patches drawn from two clearly different shapes (a ramp and a bump), plus noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 16)
    ramp = np.tile(x, (n // 2, 1))
    bump = np.tile(np.sin(np.pi * x), (n - n // 2, 1))
    return np.vstack([ramp, bump]) + rng.normal(scale=0.02, size=(n, 16))


def _majority_minority_patches(total: int, minority: int, seed: int) -> np.ndarray:
    """`total` patches: `total - minority` from a ramp family, `minority` from a distinct bump.

    Unlike `_two_family_patches`, the two families need not be anywhere near balanced -- this is
    what lets a test hold the minority cluster's *absolute* size fixed while varying `total`.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 16)
    ramp = np.tile(x, (total - minority, 1))
    bump = np.tile(np.sin(np.pi * x), (minority, 1))
    return np.vstack([ramp, bump]) + rng.normal(scale=0.02, size=(total, 16))


class TestPatchDistances(unittest.TestCase):
    def test_shift_zero_is_euclidean(self) -> None:
        patches = shape_normalize(_two_family_patches())
        np.testing.assert_allclose(
            patch_distances(patches, metric="shift", max_shift=0),
            patch_distances(patches, metric="euclidean"),
        )

    def test_dtw_sakoe_chiba_radius_zero_is_euclidean(self) -> None:
        """A zero-width warping band leaves DTW no freedom, so it collapses onto the diagonal."""
        patches = shape_normalize(_two_family_patches(n=8))
        dtw = patch_distances(patches, metric="dtw", global_constraint="sakoe_chiba", sakoe_chiba_radius=0)
        np.testing.assert_allclose(dtw, patch_distances(patches, metric="euclidean"), atol=1e-9)

    def test_two_set_form_matches_self_form(self) -> None:
        patches = shape_normalize(_two_family_patches(n=10))
        for metric in ("euclidean", "spectral", "shift", "dtw"):
            with self.subTest(metric=metric):
                np.testing.assert_allclose(
                    patch_distances(patches[:3], patches, metric=metric),
                    patch_distances(patches, metric=metric)[:3],
                    atol=1e-9,
                )

    def test_self_form_is_symmetric_with_zero_diagonal(self) -> None:
        patches = shape_normalize(_two_family_patches(n=8))
        for metric in ("euclidean", "spectral", "shift", "dtw"):
            with self.subTest(metric=metric):
                square = patch_distances(patches, metric=metric)
                np.testing.assert_allclose(square, square.T, atol=1e-9)
                np.testing.assert_allclose(np.diagonal(square), 0.0, atol=1e-9)

    def test_shift_never_exceeds_unshifted(self) -> None:
        """Shift-tolerance can only ever pick a *smaller* distance than the unshifted one."""
        patches = shape_normalize(_two_family_patches())
        shifted = patch_distances(patches, metric="shift", max_shift=3)
        self.assertTrue((shifted <= patch_distances(patches, metric="euclidean") + 1e-9).all())

    def test_unknown_metric_raises(self) -> None:
        with self.assertRaises(ValueError):
            patch_distances(np.zeros((2, 4)), metric="nonsense")

    def test_a_shift_with_no_overlap_left_raises(self) -> None:
        """A shift of a whole patch (or a negative one) leaves nothing to compare -- it must not
        come back as a matrix of NaNs or infinities that linkage then quietly clusters."""
        patches = shape_normalize(_two_family_patches(n=4))
        for max_shift in (16, 17, -1):
            with self.subTest(max_shift=max_shift), self.assertRaises(ValueError):
                patch_distances(patches, metric="shift", max_shift=max_shift)
        self.assertTrue(np.isfinite(patch_distances(patches, metric="shift", max_shift=15)).all())


class TestClusterFromDistances(unittest.TestCase):
    def test_matches_the_front_end_it_backs(self) -> None:
        """The public core reproduces `cluster_patches` when handed the same distances, per metric."""
        patches = _two_family_patches()
        metadata = pd.DataFrame({"series_id": np.arange(len(patches))})
        shapes = shape_normalize(patches)
        for metric, distance_kwargs in (("euclidean", {}), ("shift", {"max_shift": 2})):
            with self.subTest(metric=metric):
                expected = cluster_patches(3, patches, metadata, metric=metric, num_clusters=2, **distance_kwargs)
                condensed = squareform(patch_distances(shapes, metric=metric, **distance_kwargs), checks=False)
                # 0.05 matches `cluster_patches`'s own default `min_cluster_fraction`.
                actual = cluster_from_distances(
                    3, patches, shapes, condensed, metadata, 0.05, "average", num_clusters=2
                )
                pd.testing.assert_series_equal(actual.patch_metadata["cluster"], expected.patch_metadata["cluster"])

    def test_requires_exactly_one_cut(self) -> None:
        patches = _two_family_patches(n=6)
        shapes = shape_normalize(patches)
        condensed = squareform(patch_distances(shapes, metric="euclidean"), checks=False)
        metadata = pd.DataFrame({"series_id": np.arange(len(patches))})
        with self.assertRaises(ValueError):
            cluster_from_distances(0, patches, shapes, condensed, metadata, 0.05, "average")

    def test_any_metadata_index_lines_up_with_the_patch_rows(self) -> None:
        """Regression: the medoid distances and `medoid_shape` used to index `patch_metadata` by
        its *labels*, as if they were patch positions. A metadata frame with any other index
        (here: shuffled, offset labels) then got its distances written onto the wrong rows."""
        patches = _two_family_patches(n=12)
        ranged = pd.DataFrame({"series_id": np.arange(len(patches))})
        relabelled = ranged.set_axis(np.random.default_rng(0).permutation(len(patches)) + 100)

        expected = cluster_patches(0, patches, ranged, num_clusters=2)
        actual = cluster_patches(0, patches, relabelled, num_clusters=2)

        for column in ("cluster", "distance_to_cluster_medoid"):
            np.testing.assert_array_equal(actual.patch_metadata[column], expected.patch_metadata[column])
        for cluster in expected.cluster_order:
            np.testing.assert_array_equal(actual.medoid_shape(cluster), expected.medoid_shape(cluster))


class TestDiverseReason(unittest.TestCase):
    """The two routes into `DIVERSE_CLUSTER` are reported apart — see `cluster_from_distances`."""

    def _clustered(self, patches: np.ndarray, **kwargs):
        shapes = shape_normalize(patches)
        condensed = squareform(patch_distances(shapes, metric="euclidean"), checks=False)
        metadata = pd.DataFrame({"series_id": np.arange(len(patches))})
        return cluster_from_distances(0, patches, shapes, condensed, metadata, **kwargs)

    def test_small_clusters_are_labelled_small_cluster(self) -> None:
        """A lone far-away patch forms its own raw cluster, which `min_cluster_fraction` folds in.

        21 patches total, so the lone outlier is 1/21 =~ 4.8% of the feature -- comfortably under
        a 10% floor, while the two 10-patch families (~48% each) are nowhere near it.
        """
        patches = np.vstack([_two_family_patches(n=20), np.tile(np.arange(16) % 2, (1, 1)) * 40.0])
        result = self._clustered(
            patches, min_cluster_fraction=0.1, outlier_mad_multiplier=1e9, linkage_method="average", num_clusters=3
        )
        reasons = result.patch_metadata["diverse_reason"]
        self.assertEqual(reasons.iloc[-1], "small_cluster")
        self.assertEqual(set(reasons.unique()), {"", "small_cluster"})

    def test_reasons_partition_the_diverse_bucket(self) -> None:
        patches = np.vstack([_two_family_patches(n=20), np.tile(np.arange(16) % 2, (1, 1)) * 40.0])
        result = self._clustered(
            patches, min_cluster_fraction=0.1, outlier_mad_multiplier=2.0, linkage_method="average", num_clusters=3
        )
        metadata = result.patch_metadata
        diverse = metadata["cluster"] == DIVERSE_CLUSTER
        # Every diverse patch has a reason, and every non-diverse patch has none.
        self.assertTrue((metadata.loc[diverse, "diverse_reason"] != "").all())
        self.assertTrue((metadata.loc[~diverse, "diverse_reason"] == "").all())
        self.assertEqual(
            int(diverse.sum()),
            int((metadata["diverse_reason"] == "small_cluster").sum())
            + int((metadata["diverse_reason"] == "outlier").sum()),
        )

    def test_no_diverse_reason_when_both_cutoffs_are_off(self) -> None:
        result = self._clustered(
            _two_family_patches(),
            min_cluster_fraction=0.0,  # "floor off" -- see `cluster_from_distances`
            outlier_mad_multiplier=1e9,
            linkage_method="average",
            num_clusters=2,
        )
        self.assertTrue((result.patch_metadata["diverse_reason"] == "").all())
        self.assertNotIn(DIVERSE_CLUSTER, set(result.patch_metadata["cluster"]))

    def test_floor_is_relative_not_a_fixed_member_count(self) -> None:
        """The same `min_cluster_fraction` must dissolve or keep a cluster depending on how big
        the *rest* of the feature is, not on the cluster's own raw member count.

        A 5-patch minority cluster is a hefty 10% of a 50-patch feature -- comfortably above a
        2% floor, so it survives. The identical 5-patch cluster is a mere 0.5% of a 1000-patch
        feature -- below the same 2% floor, so it is folded into "diverse". An absolute
        `min_cluster_size` could not tell these two cases apart at all.
        """
        min_cluster_fraction = 0.02
        small = self._clustered(
            _majority_minority_patches(total=50, minority=5, seed=1),
            min_cluster_fraction=min_cluster_fraction,
            outlier_mad_multiplier=1e9,
            linkage_method="average",
            num_clusters=2,
        )
        large = self._clustered(
            _majority_minority_patches(total=1000, minority=5, seed=2),
            min_cluster_fraction=min_cluster_fraction,
            outlier_mad_multiplier=1e9,
            linkage_method="average",
            num_clusters=2,
        )
        self.assertNotIn(DIVERSE_CLUSTER, set(small.patch_metadata["cluster"]))
        large_diverse = large.patch_metadata["cluster"] == DIVERSE_CLUSTER
        self.assertEqual(int(large_diverse.sum()), 5)
        self.assertTrue((large.patch_metadata.loc[large_diverse, "diverse_reason"] == "small_cluster").all())


class TestZeroMadOutlierEdge(unittest.TestCase):
    """A cluster whose distances to the medoid are duplicate or near-duplicate gives `mad == 0`
    even with a finite `outlier_mad_multiplier` -- `cutoff = center + multiplier * 1.4826 * mad`
    then collapses to just `center` (the median distance), whatever the multiplier is. The
    behaviour that falls out is reasonable (flag anything strictly above the median rather than
    nothing, or everything), but it was only ever re-derivable from a comment -- this pins it
    down. Distances are hand-picked (not derived from real patches) for exact control over the
    medoid and its spread; see the `inf`-multiplier variant of this same `mad == 0` edge case in
    `cluster_from_distances`'s own comment above its MAD branch."""

    def _clustered(self, outlier_mad_multiplier: float) -> PatchClusterResult:
        # Five points, one cluster forced (`num_clusters=1`) so the raw partition never depends on
        # these distances -- only the MAD test can move a member into "diverse" here. Point 0 is
        # the medoid (smallest total distance to the rest, 11 vs 14/14/14/17): its distance to the
        # other four is [2, 2, 2, 5] -- three duplicates and one real outlier, so the median
        # absolute deviation from the median distance (2) is exactly 0.
        square = np.array(
            [
                [0, 2, 2, 2, 5],
                [2, 0, 4, 4, 4],
                [2, 4, 0, 4, 4],
                [2, 4, 4, 0, 4],
                [5, 4, 4, 4, 0],
            ],
            dtype=float,
        )
        condensed = squareform(square, checks=False)
        patches = np.zeros((5, 4))
        metadata = pd.DataFrame({"series_id": np.arange(5)})
        return cluster_from_distances(
            0,
            patches,
            patches,
            condensed,
            metadata,
            min_cluster_fraction=0.0,  # isolate the MAD test -- the floor must contribute nothing
            outlier_mad_multiplier=outlier_mad_multiplier,
            linkage_method="average",
            num_clusters=1,
        )

    def test_zero_mad_falls_back_to_strictly_above_the_median(self) -> None:
        result = self._clustered(outlier_mad_multiplier=1.5)
        # Only the point strictly farther than the (zero-spread) median distance is flagged; the
        # three duplicates sitting exactly at the median, and the medoid itself, are not.
        self.assertEqual(result.patch_metadata["diverse_reason"].tolist(), ["", "", "", "", "outlier"])
        self.assertEqual(result.patch_metadata["cluster"].iloc[-1], DIVERSE_CLUSTER)
        self.assertNotIn(DIVERSE_CLUSTER, set(result.patch_metadata["cluster"].iloc[:-1]))

    def test_the_multiplier_cannot_move_a_zero_spread_cutoff(self) -> None:
        """`multiplier * 1.4826 * mad` is 0 for any multiplier once `mad` is 0, so a cluster this
        degenerate ignores the knob entirely -- a tiny and a huge multiplier flag the same member."""
        tight = self._clustered(outlier_mad_multiplier=0.01)
        loose = self._clustered(outlier_mad_multiplier=100.0)
        pd.testing.assert_series_equal(tight.patch_metadata["diverse_reason"], loose.patch_metadata["diverse_reason"])


class TestBlockConvention(unittest.TestCase):
    """One token -> signal convention for the whole library.

    Patch extraction, the preserved-patch windows and the perturbation distance ramp all
    treat token ``t`` as ``signal[t * P : (t + 1) * P]``, so ``io.token_alignment`` must too:
    treating the position as the patch *centre* would be a half-patch offset from everything
    that measures anything.
    """

    def test_patch_slice_is_the_block_a_feature_fires_on(self) -> None:
        signal = np.arange(64, dtype=np.float64)
        for token in (0, 1, 3):
            np.testing.assert_array_equal(signal[patch_slice(token, 16)], np.arange(token * 16, (token + 1) * 16))

    def test_patch_slice_rejects_a_non_positive_patch_size(self) -> None:
        with self.assertRaises(ValueError):
            patch_slice(0, 0)

    def test_bounds_agree_with_the_slice_extraction_uses(self) -> None:
        signal_len, n_tokens = 1024, 64
        for token in (0, 1, 31, 63):
            left, right = token_index_to_patch_bounds(token, n_tokens=n_tokens, signal_len=signal_len)
            window = patch_slice(token, signal_len // n_tokens)
            self.assertEqual((left, right + 1), (window.start, window.stop))

    def test_bounds_tile_the_signal_without_gaps_or_overlap(self) -> None:
        covered = []
        for token in range(8):
            left, right = token_index_to_patch_bounds(token, n_tokens=8, signal_len=40)
            covered.extend(range(left, right + 1))
        self.assertEqual(covered, list(range(40)))

    def test_spans_merge_adjacent_token_blocks(self) -> None:
        mask = np.array([False, True, True, False, True], dtype=bool)
        # Blocks of 2: tokens 1,2 -> [2,5] merged; token 4 -> [8,9].
        self.assertEqual(token_mask_to_signal_spans(mask, signal_len=10), [(2, 5), (8, 9)])

    def test_out_of_range_tokens_are_rejected(self) -> None:
        with self.assertRaises(IndexError):
            token_index_to_patch_bounds(4, n_tokens=4, signal_len=16)


class TestTokenGeometry(unittest.TestCase):
    """Chronos-2 patches a context into contiguous blocks: token ``t`` is
    ``signal[t * P : (t + 1) * P]``. These helpers used to treat the interpolated position
    as the patch *centre* and take midpoints between neighbours, a half-patch offset from
    every measurement in the library -- see ``TestBlockConvention`` above, which also pins the
    patch bounds."""

    def test_token_index_to_signal_index(self) -> None:
        # The centre of the token's own block, i.e. where to draw a marker for it.
        self.assertEqual(token_index_to_signal_index(0, 1, 100), 50)  # one token covers it all
        self.assertEqual(token_index_to_signal_index(0, 8, 1), 0)
        self.assertEqual(token_index_to_signal_index(0, 5, 9), 0)
        self.assertEqual(token_index_to_signal_index(4, 5, 9), 8)
        self.assertEqual(token_index_to_signal_index(2, 5, 9), 4)

    def test_token_mask_to_signal_spans(self) -> None:
        """The merge-adjacent-blocks case itself is pinned in ``TestBlockConvention`` alongside the other
        conventions it must agree with; these are the edge cases that class does not cover."""
        self.assertEqual(token_mask_to_signal_spans(np.zeros((0,), dtype=bool), signal_len=10), [])
        self.assertEqual(token_mask_to_signal_spans(np.array([False, False], dtype=bool), signal_len=10), [])
