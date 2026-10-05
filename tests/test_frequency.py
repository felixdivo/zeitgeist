"""The firing counts the dead/rare/common/dense frequency class is decided from.

The corpus scan produces exact per-latent firing counts (:mod:`zeitgeist.io.corpus_scan`), which
these tests pin against an independent reduction, checking in particular that missing values are
excluded from both the numerator and the denominator.

The classification itself is checked where it is applied -- on read, in
``load_feature_properties`` -- and as a pure function in :mod:`zeitgeist.frequency`.
"""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from conftest import LinearFakeSAE, firing_totals, save_index, series_hit, totals_from_counts, write_activation_h5

from zeitgeist.data.hdf5 import ActivationHDF5Store
from zeitgeist.frequency import (
    COMMON_MIN_FIRING_RATE,
    counts_at_or_above,
    dense_rate_threshold,
    expected_count_at,
    frequency_class,
    is_frequent,
    relative_se,
)
from zeitgeist.io.activation_mask_index import (
    create_activation_mask_group,
    sample_series_ids,
)
from zeitgeist.io.corpus_scan import (
    ActivationMaskConsumer,
    FiringExamplesConsumer,
    scan_corpus,
)
from zeitgeist.io.feature_analysis import (
    FIRING_SOURCE_ATTR,
    FIRING_TOKENS_ATTR,
    load_feature_properties,
    set_root_provenance,
    upsert_properties_columns,
)

D_IN = 6
D_SAE = 11
N_SERIES = 40
N_PATCHES = 8
N_SPECIAL = 2


def _corpus(path: Path, *, nan_patches: list[tuple[int, int]]) -> np.ndarray:
    """Write a legacy corpus (no ``n_special`` attr, so two stored specials) with NaNs planted at
    ``(series, patch)`` and return the raw array."""
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((N_SERIES, N_PATCHES + N_SPECIAL, D_IN)).astype(np.float32)
    for series, patch in nan_patches:
        raw[series, patch, 0] = np.nan
    write_activation_h5(path, raw, key="encoder_block_0", n_special=None)
    return raw


def _expected(raw: np.ndarray, weight: torch.Tensor) -> tuple[np.ndarray, np.ndarray, int]:
    """Counts computed the naive way: encode everything, blank the non-finite patches, reduce."""
    acts = raw[:, :-N_SPECIAL, :] @ weight.numpy()
    finite = np.isfinite(raw[:, :-N_SPECIAL, :]).all(axis=-1)
    fired = (acts > 0) & finite[:, :, None]
    return fired.sum(axis=(0, 1)), fired.any(axis=1).sum(axis=0), int(finite.sum())


class TestScanCounts(unittest.TestCase):
    """The scan's exact counts, and the mask's reconstruction of them."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        rng = np.random.default_rng(5)
        # A wide spread of column scales makes some latents fire constantly and others almost
        # never -- the tail is the whole point of counting rather than sampling.
        self.weight = torch.tensor(
            rng.standard_normal((D_IN, D_SAE)) * np.linspace(0.05, 3.0, D_SAE), dtype=torch.float32
        )
        # One fully-missing patch and one that is missing in a single channel: both must be
        # excluded, and the store drops two trailing special tokens before any of this is seen.
        self.nan_patches = [(3, 0), (3, 1), (11, 5), (20, 7)]
        self.corpus = self.tmp / "corpus.h5"
        self.raw = _corpus(self.corpus, nan_patches=self.nan_patches)

    def _scan(self, *, sample_fraction: float, batch_series: int = 7):
        analysis = self.tmp / "feature_analysis.h5"
        sae = LinearFakeSAE(self.weight)  # no ReLU: the encode can go negative
        window = np.arange(N_SERIES, dtype=np.int64)
        sample = sample_series_ids(window, fraction=sample_fraction, seed=0)
        firing = FiringExamplesConsumer(d_sae=D_SAE, start_series=0, end_series=N_SERIES, target_examples=5, seed=0)
        with ActivationHDF5Store(self.corpus, "encoder_block_0") as store, h5py.File(analysis, "a") as out:
            set_root_provenance(out, sae_path=self.tmp, hdf5_path=self.corpus, activation_key="encoder_block_0")
            packed = create_activation_mask_group(
                out,
                n_features=D_SAE,
                n_patches=N_PATCHES,
                sample_ids=sample,
                source_series_count=N_SERIES,
                seed=0,
                requested_fraction=sample_fraction,
            )
            mask = ActivationMaskConsumer(packed, source_series_ids=sample, n_features=D_SAE)
            scan_corpus(
                sae=sae,
                act_ds=store.act_ds,
                series_order=np.union1d(sample, window),
                batch_series=batch_series,
                device="cpu",
                consumers=[firing, mask],
                show_progress=False,
            )
            packed.parent.attrs["finite_token_count"] = int(mask.finite_tokens)
        return analysis, firing, mask

    def test_scan_counts_are_exact_and_skip_missing_values(self) -> None:
        _, firing, _ = self._scan(sample_fraction=1.0)
        totals = firing.totals()
        fired_tokens, fired_series, finite_tokens = _expected(self.raw, self.weight)

        np.testing.assert_array_equal(totals.fired_tokens, fired_tokens)
        np.testing.assert_array_equal(totals.fired_series, fired_series)
        # The denominator is measured tokens, not the full grid: four patches carry NaN.
        self.assertEqual(totals.finite_tokens, finite_tokens)
        self.assertEqual(totals.finite_tokens, N_SERIES * N_PATCHES - len(self.nan_patches))
        self.assertEqual(totals.finite_series, N_SERIES)

    def test_magnitudes_cover_fired_tokens_only(self) -> None:
        """A negative-capable encode must not have its silent tokens folded into the mean."""
        _, firing, _ = self._scan(sample_fraction=1.0)
        totals = firing.totals()
        acts = self.raw[:, :-N_SPECIAL, :] @ self.weight.numpy()
        finite = np.isfinite(self.raw[:, :-N_SPECIAL, :]).all(axis=-1)
        fired = (acts > 0) & finite[:, :, None]

        self.assertTrue((acts < 0).any(), "fixture must exercise a negative encode")
        np.testing.assert_allclose(totals.max_activation, np.where(fired, acts, 0.0).max(axis=(0, 1)), rtol=1e-6)
        np.testing.assert_allclose(
            totals.mean_activation,
            np.divide(
                np.where(fired, acts, 0.0).sum(axis=(0, 1)),
                fired.sum(axis=(0, 1)),
                out=np.zeros(D_SAE),
                where=fired.sum(axis=(0, 1)) > 0,
            ),
            rtol=1e-5,
        )

    def test_every_latent_is_counted_but_only_firing_ones_are_indexed(self) -> None:
        """There is no liveness pre-filter: the scan measures the whole dictionary."""
        _, firing, _ = self._scan(sample_fraction=1.0)
        totals, examples = firing.totals(), firing.examples()

        self.assertEqual(totals.fired_tokens.shape, (D_SAE,))
        never = np.flatnonzero(totals.fired_tokens == 0)
        self.assertTrue(set(never.tolist()).isdisjoint(examples.feature_ids.tolist()))
        np.testing.assert_array_equal(examples.feature_ids, np.flatnonzero(totals.fired_series > 0).astype(np.int64))
        np.testing.assert_array_equal(examples.hit_counts, np.minimum(totals.fired_series, 5)[examples.feature_ids])


class TestDerivedFrequency(unittest.TestCase):
    """Rate and frequency class are computed on read, so re-cutting a threshold needs no rebuild."""

    def test_properties_derive_rate_and_frequency_class_from_the_stored_count(self) -> None:
        with TemporaryDirectory() as tmp:
            sae_path = Path(tmp)
            rng = np.random.default_rng(1)
            denominator_tokens = 6_400_000
            denominator_series = 1000
            # Rates spanning both sides of the common threshold, including exactly zero, plus
            # counts spanning both sides of the dense threshold (> denominator_series).
            counts = np.array([0, 1, 5, 6, 7, 64, 640, 999, 1000, 1001, 6400], dtype=np.int64)
            examples_ids = np.flatnonzero(counts > 0).astype(np.int64)
            hits = {int(i): [series_hit(0, rng.random(4).astype(np.float32))] for i in examples_ids.tolist()}
            save_index(
                sae_path,
                hits,
                totals_from_counts(counts, finite_tokens=denominator_tokens, finite_series=denominator_series),
                target_examples=2,
                n_tokens=4,
            )
            frame = load_feature_properties(sae_path)

        np.testing.assert_allclose(frame["firing_rate"].to_numpy(), counts / denominator_tokens)
        # 1e-6 over 6.4M tokens is 6.4 expected firings, so the common cut falls between the 6-
        # and 7-count latents: 0, 1, 5 and 6 are rare; 7 and up clear it. Of those, 999 and 1000
        # (== denominator_series) are still common; 1001 and 6400 (> denominator_series) are dense.
        self.assertEqual(
            frame["frequency_class"].astype(str).tolist(),
            ["dead", "rare", "rare", "rare", "common", "common", "common", "common", "common", "dense", "dense"],
        )

    def test_rate_and_frequency_class_are_not_stored(self) -> None:
        """Storing them would duplicate the count and let a stale rate outlive its denominator."""
        with TemporaryDirectory() as tmp:
            sae_path = Path(tmp)
            hits = {1: [series_hit(0, np.array([1.0, 0.0], dtype=np.float32))]}
            save_index(sae_path, hits, firing_totals(4, [1]), target_examples=1, n_tokens=2)
            with h5py.File(sae_path / "feature_analysis.h5", "r") as file:
                stored = set(file["properties"].keys())
                attrs = dict(file["properties"].attrs)

        self.assertIn("firing_count", stored)
        self.assertNotIn("firing_rate", stored)
        self.assertNotIn("is_live", stored)
        self.assertNotIn("frequency_class", stored)
        self.assertEqual(attrs[FIRING_SOURCE_ATTR], "full_scan")
        self.assertEqual(int(attrs[FIRING_TOKENS_ATTR]), 1000)

    def test_legacy_dead_geometricity_status_is_relabelled_to_rare_on_read(self) -> None:
        """Files written before measure-geometricity split rare out of "dead" (it used to call
        every non-live latent "dead") get the fired-but-rare ones relabelled on read, so none of
        the checkpoints already analyzed under the old scheme need rebuilding."""
        with TemporaryDirectory() as tmp:
            sae_path = Path(tmp)
            # latent 0 never fires (truly dead); latent 1 fires but stays rare; latent 2 is common.
            counts = np.array([0, 1, 6400], dtype=np.int64)
            hits = {1: [series_hit(0, np.array([1.0, 0.0], dtype=np.float32))]}
            save_index(
                sae_path,
                hits,
                totals_from_counts(counts, finite_tokens=6_400_000, finite_series=1000),
                target_examples=1,
                n_tokens=2,
            )
            upsert_properties_columns(sae_path, {"geometricity_status": np.array(["dead", "dead", "ok"], dtype=object)})
            frame = load_feature_properties(sae_path)

        self.assertEqual(frame["geometricity_status"].tolist(), ["dead", "rare", "ok"])
        self.assertEqual(frame["frequency_class"].astype(str).tolist(), ["dead", "rare", "dense"])


class TestThresholdHelpers(unittest.TestCase):
    def test_expected_count_says_whether_a_measurement_resolves_the_cut(self) -> None:
        """The number that separates the old pool from the new counts."""
        # The 65k pool it replaces expected ~0.065 firings at this rate -- a coin flip at best.
        self.assertAlmostEqual(expected_count_at(65_536), 0.065536)
        self.assertAlmostEqual(expected_count_at(6_400_000), 6.4)
        self.assertAlmostEqual(expected_count_at(64_000_000), 64.0)
        self.assertAlmostEqual(relative_se(64), 0.125)
        self.assertTrue(math.isnan(relative_se(0)))

    def test_counts_at_or_above_is_the_sensitivity_curve(self) -> None:
        counts = np.array([0, 1, 10, 100, 1000], dtype=np.int64)
        thresholds = np.array([1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
        np.testing.assert_array_equal(counts_at_or_above(counts, 1_000_000, thresholds), [4, 4, 3, 2, 1])

    def test_is_frequent_is_a_rate_so_it_survives_a_different_denominator(self) -> None:
        """The same latent, measured over 10x the tokens, is the same verdict."""
        np.testing.assert_array_equal(
            is_frequent(np.array([6, 7]), 6_400_000), is_frequent(np.array([60, 70]), 64_000_000)
        )

    def test_dense_rate_threshold_reads_off_the_series_denominator_not_a_fixed_fraction(self) -> None:
        """Tokens-per-series is a model property (64 for chronos2, 32 for timesfm3, ...), so the
        dense cut is derived per checkpoint rather than hardcoded as e.g. 1/64."""
        self.assertAlmostEqual(dense_rate_threshold(6_400_000, 100_000), 1 / 64)
        self.assertAlmostEqual(dense_rate_threshold(3_200_000, 100_000), 1 / 32)
        self.assertIsNone(dense_rate_threshold(6_400_000, 0))
        self.assertIsNone(dense_rate_threshold(0, 100_000))

    def test_frequency_class_boundaries(self) -> None:
        """dead < rare < common < dense, with the common cut inclusive and the dense cut strict."""
        counts = np.array([0, 5, 10, 50, 100, 150], dtype=np.int64)
        classes = frequency_class(counts, 10_000_000, 100, threshold=COMMON_MIN_FIRING_RATE)
        self.assertEqual(list(classes), ["dead", "rare", "common", "common", "common", "dense"])

    def test_frequency_class_without_a_series_denominator_never_reports_dense(self) -> None:
        """No series count on file (older mask-derived rates) means the dense/common split can't
        be drawn, so every latent that clears the common threshold is reported as common."""
        counts = np.array([0, 5, 10, 1_000_000], dtype=np.int64)
        classes = frequency_class(counts, 10_000_000, 0, threshold=COMMON_MIN_FIRING_RATE)
        self.assertEqual(list(classes), ["dead", "rare", "common", "common"])


if __name__ == "__main__":
    unittest.main()
