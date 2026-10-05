"""``zeitgeist.locality.examples``: the example gallery must show exactly what the study measured.

It never did: ``build_example_gallery`` rebound its own ``feature_ids`` parameter to an empty
accumulator, so ``compare locality-sweep`` rendered no gallery at all -- and had it rendered, it
would have drawn a different example (top-(k+1) re-sorted instead of the study's top-K), under a
different selection default, with a differently seeded perturbation (a raw generator instead of
``reseed``, which gives a mixture's components their own streams) than the numbers beside it.
"""

import unittest
import unittest.mock
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from conftest import series_hit

from zeitgeist.locality import examples, methods
from zeitgeist.locality.measure import gather_firing_pairs
from zeitgeist.locality.study import StudySpec, StudyVariant, _run_perturbation_variant, default_variant

PATCH = 4
LENGTH = 64
N_TOKENS = LENGTH // PATCH


class _FakeFiringIndex:
    """Stored examples per feature, selected like the real index: top-``n`` by peak, re-sorted by series."""

    n_tokens = N_TOKENS

    def __init__(self, stored: dict[int, list[tuple[int, int, float]]]):
        self._stored = stored  # feature -> [(series_id, firing token, peak)], in series order

    def hits_for_many(self, feature_ids, n=None, selection="corpus"):
        assert selection == "strongest", "the study's own selection must reach the index"
        out = {}
        for feature_id in feature_ids:
            stored = self._stored[int(feature_id)]
            chosen = sorted(sorted(stored, key=lambda hit: -hit[2])[:n])
            hits = []
            for series_id, token, peak in chosen:
                activation = np.zeros(N_TOKENS, dtype=np.float32)
                activation[token] = peak
                hits.append(series_hit(series_id, activation))
            out[int(feature_id)] = hits
        return out


class TestGalleryShowsWhatTheStudyScored(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        signals = np.sin(np.arange(LENGTH) / 3.0)[None, :] + 0.3 * rng.standard_normal((20, LENGTH))
        self.store = SimpleNamespace(sig_ds=signals.astype(np.float32))
        # Feature 3's strongest three are series 11, 12, 13 -> example 1 is series 12 (token 7). The
        # strongest *two* re-sorted would be 11, 13, putting series 13 at example 1 instead.
        self.index = _FakeFiringIndex(
            {3: [(10, 2, 0.1), (11, 5, 0.9), (12, 7, 0.5), (13, 9, 0.8)], 4: [(14, 3, 1.0), (15, 4, 0.7)]}
        )
        self.adapter = SimpleNamespace(patch_size=PATCH)
        # hybrid: the family whose mixture components only reseed() keys separately; hops start
        # at 1, so the gallery must take the study's smallest hop rather than 0.
        self.spec = StudySpec(
            variants=[default_variant(), StudyVariant(name="hybrid_a1.0", family="hybrid")],
            hops=(1, 2),
            examples_per_feature=3,
            seed=5,
        )

    def _studied_inputs(self, variant: StudyVariant) -> dict[tuple[int, int], tuple[np.ndarray, int]]:
        """``(feature, example index) -> (perturbed input, firing token)`` the study scored at its smallest hop."""
        captured = []

        def fake_run(signals, *, feature_ids, firing_tokens, **kwargs):
            captured.append((list(signals), list(feature_ids), list(firing_tokens)))
            zeros = np.zeros(len(signals), dtype=np.float32)
            return zeros, zeros

        feature_ids = np.array([3, 4], dtype=np.int64)
        pairs = gather_firing_pairs(self.store, self.index, feature_ids, 3, "strongest")
        with unittest.mock.patch.object(methods, "run_signals_through_sae", fake_run):
            _run_perturbation_variant(
                variant,
                pairs=pairs,
                adapter=self.adapter,
                sae=None,
                spec=self.spec,
                block_key="b",
                device="cpu",
                feature_ids=feature_ids,
                patch_size=PATCH,
                n_patches=N_TOKENS,
                clean_reference=(np.ones(len(pairs)), np.ones(len(pairs))),
                show_progress=False,
            )
        signals, ids, tokens = captured[0]  # hop 1, the smallest
        inputs, seen = {}, {}
        for signal, feature_id, token in zip(signals, ids, tokens, strict=True):
            example = seen.get(feature_id, 0)
            seen[feature_id] = example + 1
            inputs[(feature_id, example)] = (np.asarray(signal), token)
        return inputs

    def test_the_gallery_draws_the_studied_example_and_perturbation(self) -> None:
        captured = []

        def fake_run(signals, *, feature_ids, firing_tokens, **kwargs):
            captured.append((list(signals), list(feature_ids), list(firing_tokens)))
            ones = np.ones(len(signals), dtype=np.float32)
            return ones, ones

        with unittest.mock.patch.object(examples, "run_signals_through_sae", fake_run):
            figures = examples.build_example_gallery(
                adapter=self.adapter,
                sae=None,
                activation_store=self.store,
                firing_index=self.index,
                feature_ids=[3],
                spec=self.spec,
                block_key="b",
                device="cpu",
                example_index=1,
            )
        plt.close("all")

        self.assertEqual(len(figures), 1, "the gallery must not come back empty")
        signals, ids, tokens = captured[0]
        self.assertEqual(set(ids), {3})
        np.testing.assert_array_equal(signals[0], self.store.sig_ds[12])  # the clean panel: series 12
        self.assertEqual(tokens[0], 7)
        for offset, variant in enumerate(self.spec.variants, start=1):
            studied, studied_token = self._studied_inputs(variant)[(3, 1)]
            np.testing.assert_array_equal(signals[offset], studied, err_msg=variant.name)
            self.assertEqual(tokens[offset], studied_token)


if __name__ == "__main__":
    unittest.main()
