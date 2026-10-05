"""``zeitgeist.io.feature_firing_index``: the ``/firing_index`` writer/reader round trip and its
example-selection rules, on fabricated inputs."""

import unittest
import warnings

import h5py
import numpy as np
from conftest import firing_totals, sae_dir, save_index, series_hit

from zeitgeist.io.corpus_scan import FiringBySource
from zeitgeist.io.feature_firing_index import (
    EXAMPLE_SELECTIONS,
    load_feature_firing_index,
    load_firing_by_source,
)


class TestFeatureFiringIndexIO(unittest.TestCase):
    def test_save_load_roundtrip(self) -> None:
        n_tokens = 4
        target_examples = 3
        d_sae = 32
        # Feature 10: 5 candidate hits (> cap, exercises truncation + hit_counts padding).
        feature_10 = [series_hit(s, np.arange(n_tokens, dtype=np.float32) - s) for s in range(5)]
        # Feature 20: 2 candidate hits (< cap, exercises the no-padding-needed path).
        feature_20 = [
            series_hit(100, np.array([0.0, 2.0, 0.0, 0.0], dtype=np.float32)),
            series_hit(101, np.array([1.0, 0.0, 3.0, 0.0], dtype=np.float32)),
        ]
        hits_by_feature = {10: feature_10, 20: feature_20}
        totals = firing_totals(d_sae, [10, 20], finite_series=1234)

        with sae_dir() as sae_path:
            out = save_index(
                sae_path,
                hits_by_feature,
                totals,
                target_examples=target_examples,
                n_tokens=n_tokens,
            )
            self.assertTrue(out.exists())

            with load_feature_firing_index(sae_path) as index:
                self.assertEqual(index.scanned_series, 1234)
                self.assertEqual(index.target_examples, target_examples)
                self.assertEqual(index.activation_key, "encoder_block_9")
                self.assertEqual(index.hdf5_path, "/data/corpus.hdf5")
                np.testing.assert_array_equal(index.feature_ids, np.array([10, 20]))

                # Firing counts cover every latent, including the dead ones absent from the
                # index proper.
                self.assertEqual(index.d_sae, d_sae)
                self.assertEqual(index.firing_rates.shape, (d_sae,))
                np.testing.assert_allclose(index.firing_rates, totals.fired_tokens / totals.finite_tokens)
                np.testing.assert_array_equal(index.frequent_ids, [10, 20])
                self.assertEqual(index.max_activation[10], 3.0)
                self.assertEqual(index.firing_rates[0], 0.0)
                self.assertEqual(index.firing_counts.shape, (d_sae,))

                # Feature 10 truncated to the cap, preserving ascending series order.
                hits_10 = index.hits_for(10)
                self.assertEqual(len(hits_10), target_examples)
                self.assertEqual([h.series_id for h in hits_10], [0, 1, 2])
                np.testing.assert_array_equal(hits_10[0].token_activation, np.arange(n_tokens, dtype=np.float32))
                self.assertTrue(np.array_equal(hits_10[0].fired_mask, hits_10[0].token_activation > 0))

                # n= further truncates.
                self.assertEqual(len(index.hits_for(10, n=1)), 1)

                # Feature 20 kept in full (fewer than cap).
                hits_20 = index.hits_for(20)
                self.assertEqual([h.series_id for h in hits_20], [100, 101])
                self.assertEqual(hits_20[1].fired_token_count, 2)

                # Strict lookup raises for a missing id.
                with self.assertRaises(KeyError):
                    index.hits_for(999)

                # Lenient lookup warns and returns [] for a missing id.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    many = index.hits_for_many([10, 999])
                self.assertEqual(many[999], [])
                self.assertEqual(len(many[10]), target_examples)
                self.assertTrue(any("firing index" in str(w.message) for w in caught))

    def test_example_selection_picks_the_strongest(self) -> None:
        """The index over-collects, so which examples a consumer gets is a real choice."""
        n_tokens = 4
        d_sae = 8
        # Peak activation rises with the series id, so corpus order and strength order are
        # exactly opposed: whichever policy is in force is unambiguous from the result.
        hits = {7: [series_hit(series, np.full(n_tokens, float(series + 1), dtype=np.float32)) for series in range(6)]}
        totals = firing_totals(d_sae, [7])

        with sae_dir() as sae_path:
            save_index(
                sae_path,
                hits,
                totals,
                target_examples=6,
                n_tokens=n_tokens,
            )
            with load_feature_firing_index(sae_path) as index:
                self.assertEqual([h.series_id for h in index.hits_for(7, n=2)], [0, 1])
                # Still ascending in series order, but taken from the strong end.
                strongest = index.hits_for(7, n=2, selection="strongest")
                self.assertEqual([h.series_id for h in strongest], [4, 5])
                self.assertEqual(
                    [h.series_id for h in index.hits_for_many([7], n=3, selection="strongest")[7]], [3, 4, 5]
                )

                # Asking for everything makes the policy irrelevant.
                for selection in EXAMPLE_SELECTIONS:
                    self.assertEqual(len(index.hits_for(7, selection=selection)), 6)
                    self.assertEqual(len(index.hits_for(7, n=99, selection=selection)), 6)

                with self.assertRaisesRegex(ValueError, "unknown selection"):
                    index.hits_for(7, n=2, selection="loudest")

    def test_strongest_is_deterministic_and_takes_the_top_n(self) -> None:
        """strongest must be reproducible and never reach below the top n peaks."""
        n_tokens = 4
        d_sae = 4
        count = 40
        rng = np.random.default_rng(0)
        peaks = rng.permutation(count).astype(np.float32) + 1.0
        hits = {2: [series_hit(series, np.full(n_tokens, float(peaks[series]))) for series in range(count)]}
        totals = firing_totals(d_sae, [2])

        with sae_dir() as sae_path:
            save_index(
                sae_path,
                hits,
                totals,
                target_examples=count,
                n_tokens=n_tokens,
            )
            with load_feature_firing_index(sae_path) as index:
                n = 5
                first = index.hits_for(2, n=n, selection="strongest")
                second = index.hits_for(2, n=n, selection="strongest")
                self.assertEqual(
                    [h.series_id for h in first], [h.series_id for h in second], "same call must be deterministic"
                )
                self.assertEqual(len(first), n, "must never return fewer than n when count >= n")

                # Exactly the top n peaks, nothing weaker.
                expected = sorted(int(s) for s in np.argsort(-peaks, kind="stable")[:n])
                self.assertEqual([h.series_id for h in first], expected)

    def test_missing_index_message(self) -> None:
        with sae_dir() as sae:
            with self.assertRaises(FileNotFoundError) as ctx:
                load_feature_firing_index(sae)
            self.assertIn("zeitgeist build-index", str(ctx.exception))

    def test_feature_id_outside_totals_rejected(self) -> None:
        with sae_dir() as sae, self.assertRaisesRegex(ValueError, "d_sae"):
            save_index(
                sae,
                {99: [series_hit(0, np.array([1.0, 0.0], dtype=np.float32))]},
                firing_totals(8, [1]),
                target_examples=1,
                n_tokens=2,
            )


def _by_source(d_sae: int, *, labels: tuple[str, ...] = ("kernel_synth_1m", "gifteval_pretrain_subset_5k")):
    n = len(labels)
    fired = np.arange(n * d_sae, dtype=np.int64).reshape(n, d_sae)
    return FiringBySource(
        labels=labels,
        fired_tokens=fired,
        max_activation=fired.astype(np.float64) / 7.0,
        finite_tokens=np.arange(1, n + 1, dtype=np.int64) * 1000,
        finite_series=np.arange(1, n + 1, dtype=np.int64) * 10,
    )


class TestFiringBySourceIO(unittest.TestCase):
    """``/firing_by_source``: written beside ``/firing_index`` by the same call, read back only while
    it still belongs to that index."""

    def _save(self, sae_path, by_source):
        d_sae = 8
        hits = {3: [series_hit(1, np.array([0.0, 1.0], dtype=np.float32))]}
        return save_index(sae_path, hits, firing_totals(d_sae, [3]), target_examples=2, n_tokens=2, by_source=by_source)

    def test_roundtrip_and_shared_identity(self) -> None:
        expected = _by_source(8)
        with sae_dir() as sae_path:
            out = self._save(sae_path, expected)
            got = load_firing_by_source(sae_path)
            with h5py.File(out, "r") as file:
                group = file["firing_by_source"]
                self.assertEqual(group.attrs["firing_index_built_at"], file["firing_index"].attrs["built_at"])
                self.assertEqual(int(group.attrs["d_sae"]), 8)
                self.assertEqual(group["firing_count"].shape, (2, 8))

        assert got is not None
        self.assertEqual(got.labels, expected.labels)
        for field in ("fired_tokens", "max_activation", "finite_tokens", "finite_series"):
            np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))

    def test_a_rescan_without_a_split_removes_the_old_one(self) -> None:
        with sae_dir() as sae_path:
            self._save(sae_path, _by_source(8))
            out = self._save(sae_path, None)
            with h5py.File(out, "r") as file:
                self.assertNotIn("firing_by_source", file)
            self.assertIsNone(load_firing_by_source(sae_path))

    def test_a_group_orphaned_by_another_index_build_is_ignored(self) -> None:
        with sae_dir() as sae_path:
            out = self._save(sae_path, _by_source(8))
            with h5py.File(out, "r+") as file:  # what an index rebuilt by older code leaves behind
                file["firing_index"].attrs["built_at"] = "2099-01-01T00:00:00+00:00"
            self.assertIsNone(load_firing_by_source(sae_path))

    def test_absent_everywhere_reads_as_none(self) -> None:
        with sae_dir() as sae_path:
            self.assertIsNone(load_firing_by_source(sae_path))  # no analysis file at all
            self._save(sae_path, None)
            self.assertIsNone(load_firing_by_source(sae_path))  # an index without a split

    def test_rejects_a_single_source_or_misshapen_split(self) -> None:
        with sae_dir() as sae_path:
            with self.assertRaises(ValueError):
                self._save(sae_path, _by_source(8, labels=("only",)))
            with self.assertRaises(ValueError):
                self._save(sae_path, _by_source(5))
