"""Unit tests for `zeitgeist.locality.methods`: the scoring and decision primitives, and the
perturb-and-rescore loop.

`AttributionProfiles` (attribution locality: fraction-within, entropy, erf radius) and
`PerturbationScores` (perturbation locality: survival fractions and ratios) reduce raw
per-example arrays to the numbers a locality verdict is drawn from, and
`binomial_local_decision` draws that verdict. Those three are array algebra -- no SAE, no
real perturbation, no I/O. `measure_feature_locality_perturbation` is tested end to end at the
bottom, with a mocked SAE forward pass and a real `PermutePatches`; the headline property is that a
feature's seeded perturbation draw depends only on its own id (`perturbation_key`), never on how
the feature set was sharded across workers/devices, or on a resumed run. For the perturbation
classes these scores are computed on top of, see `test_locality_perturbation.py`; for the stage's
recipe constants and skip guard, `test_locality_measure.py`.
"""

import unittest

import numpy as np
from locality_data import feature_signal
from scipy.stats import binom

from zeitgeist.locality import methods
from zeitgeist.locality.methods import (
    ALPHA,
    BETA,
    RHO,
    RHO1,
    AttributionProfiles,
    PerturbationScores,
    binomial_local_decision,
    critical_count,
    critical_fraction,
    normalize_profile,
    optimal_binomial_sample_size,
)
from zeitgeist.locality.perturbation import PermutePatches, perturbation_key


class TestBinomialDecision(unittest.TestCase):
    def test_matches_the_designed_critical_value_at_full_sample_size(self) -> None:
        # The (298, 277) pair itself is pinned in test_locality_measure.py, against these same constants.
        n_examples, critical = optimal_binomial_sample_size(rho=RHO, rho1=RHO1, alpha=ALPHA, beta=BETA)
        successes = np.array([critical, critical - 1])
        trials = np.array([n_examples, n_examples])
        is_local, _ = binomial_local_decision(successes, trials, rho=RHO, alpha=ALPHA)
        self.assertTrue(bool(is_local[0]), "exactly the critical count must count as local")
        self.assertFalse(bool(is_local[1]), "one below the critical count must not")

    def test_small_samples_are_tested_at_their_own_size(self) -> None:
        """A feature with 5 examples cannot reach significance, even at 100% survival.

        Comparing its *fraction* (5/5 = 1.0) against the 298-example threshold would have
        declared it local on five coin flips.
        """
        is_local, p_values = binomial_local_decision(np.array([5]), np.array([5]), rho=0.9, alpha=0.05)
        self.assertFalse(bool(is_local[0]))
        self.assertGreater(float(p_values[0]), 0.05)

    def test_unmeasured_features_are_not_local(self) -> None:
        is_local, p_values = binomial_local_decision(np.array([0]), np.array([0]))
        self.assertFalse(bool(is_local[0]))
        self.assertTrue(np.isnan(p_values[0]))

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            binomial_local_decision(np.array([1, 2]), np.array([3]))

    def test_the_verdict_is_the_critical_count_rule_and_matches_the_p_value(self) -> None:
        """One rule, ``successes >= critical_count(n)``, decides; the reported p-value must agree
        with it (``p <= alpha`` exactly where the rule says local), so the two can never drift."""
        for n in (1, 7, 30, 298, 399):
            successes = np.arange(n + 1)
            is_local, p_values = binomial_local_decision(successes, np.full(n + 1, n), rho=RHO, alpha=ALPHA)
            np.testing.assert_array_equal(is_local, successes >= critical_count(n, RHO, ALPHA))
            np.testing.assert_array_equal(is_local, p_values <= ALPHA)
            np.testing.assert_allclose(p_values, binom.sf(successes - 1, n, RHO))

    def test_critical_fraction_is_the_critical_count_over_n(self) -> None:
        fractions = critical_fraction(np.array([0, 1, 298]), rho=RHO, alpha=ALPHA)
        self.assertTrue(np.isnan(fractions[0]), "never tested has no bar")
        self.assertGreater(fractions[1], 1.0, "one example can never be called local")
        self.assertAlmostEqual(
            float(fractions[2]), methods.DEFAULT_CRITICAL_COUNT / methods.DEFAULT_EXAMPLES_PER_FEATURE
        )


class TestAttributionProfiles(unittest.TestCase):
    def make_profiles(self) -> AttributionProfiles:
        # 7 patches, firing at 3, uniform mass on patches 1..5.
        profile = np.zeros((1, 7), dtype=np.float32)
        profile[0, 1:6] = 0.2
        valid = np.ones((1, 7), dtype=bool)
        return AttributionProfiles(profile=profile, firing_token=np.array([3]), valid=valid)

    def test_fraction_within(self) -> None:
        profiles = self.make_profiles()
        self.assertAlmostEqual(float(profiles.fraction_within(0)[0]), 0.2, places=5)
        self.assertAlmostEqual(float(profiles.fraction_within(1)[0]), 0.6, places=5)
        self.assertAlmostEqual(float(profiles.fraction_within(3)[0]), 1.0, places=5)

    def test_erf_radius(self) -> None:
        profiles = self.make_profiles()
        self.assertAlmostEqual(float(profiles.erf_radius(0.95)[0]), 2.0, places=5)
        self.assertAlmostEqual(float(profiles.erf_radius(0.5)[0]), 1.0, places=5)

    def test_erf_radius_is_zero_for_a_single_patch(self) -> None:
        profile = np.zeros((1, 7), dtype=np.float32)
        profile[0, 3] = 1.0
        profiles = AttributionProfiles(profile=profile, firing_token=np.array([3]), valid=np.ones((1, 7), dtype=bool))
        self.assertAlmostEqual(float(profiles.erf_radius(0.95)[0]), 0.0, places=5)

    def test_erf_radius_is_nan_for_empty_rows(self) -> None:
        profiles = AttributionProfiles(
            profile=np.zeros((1, 7), dtype=np.float32),
            firing_token=np.array([3]),
            valid=np.ones((1, 7), dtype=bool),
        )
        self.assertTrue(np.isnan(profiles.erf_radius()[0]))

    def test_mean_distance_and_entropy(self) -> None:
        profiles = self.make_profiles()
        self.assertAlmostEqual(float(profiles.mean_distance()[0]), 1.2, places=5)
        expected = np.log(5) / np.log(7)
        self.assertAlmostEqual(float(profiles.entropy()[0]), expected, places=4)
        self.assertAlmostEqual(float(profiles.entropy(normalized=False)[0]), float(np.log(5)), places=4)

    def test_normalize_profile_drops_invalid_patches(self) -> None:
        profile = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
        valid = np.array([[True, False, True], [True, True, True]])
        normalized = normalize_profile(profile, valid)
        np.testing.assert_allclose(normalized[0], [1 / 3, 0.0, 2 / 3], atol=1e-6)
        np.testing.assert_allclose(normalized[1], [0.0, 0.0, 0.0], atol=1e-6)


class TestAttributionVerdicts(unittest.TestCase):
    """The rules the study decides attribution locality with, at the same rho = 0.9 the
    perturbation readouts use -- they used to live as unreachable ``threshold=0.5`` defaults
    on classes nothing constructed."""

    def test_is_local_uses_the_same_rho_the_perturbation_test_does(self) -> None:
        within = np.array([0.95, 0.9, 0.89, np.nan])
        np.testing.assert_array_equal(AttributionProfiles.is_local(within, rho=0.9), [True, True, False, False])

    def test_is_local_applies_equally_to_a_per_feature_average(self) -> None:
        profiles = TestAttributionProfiles().make_profiles()
        per_pair = AttributionProfiles.is_local(profiles.fraction_within(3), rho=0.9)
        averaged = AttributionProfiles.is_local(np.array([float(profiles.fraction_within(3).mean())]), rho=0.9)
        self.assertTrue(bool(per_pair[0]))
        self.assertTrue(bool(averaged[0]))

    def test_receptive_field_verdict_is_the_stricter_one(self) -> None:
        radius = np.array([0.0, 1.0, 2.0, np.nan])
        np.testing.assert_array_equal(
            AttributionProfiles.is_within_receptive_field(radius, 1), [True, True, False, False]
        )


class TestPerturbationScores(unittest.TestCase):
    def make_scores(self) -> PerturbationScores:
        act = np.array([[1.0, 0.0, 0.4], [2.0, 2.0, 2.0]], dtype=np.float32)
        return PerturbationScores(
            fired=act > 0,
            act=act,
            pre_act=act - 0.1,
            clean_act=np.array([1.0, 2.0], dtype=np.float32),
            clean_pre_act=np.array([0.9, 1.9], dtype=np.float32),
            unchanged=np.zeros_like(act, dtype=bool),
        )

    def test_frac_still_fires(self) -> None:
        np.testing.assert_allclose(self.make_scores().frac_still_fires, [2 / 3, 1.0], atol=1e-6)

    def test_ratio_readout_grades_partial_survival(self) -> None:
        scores = self.make_scores()
        np.testing.assert_allclose(scores.act_ratio[0], [1.0, 0.0, 0.4], atol=1e-6)
        # Copy 3 keeps 40% of the clean activation: it fires, but fails a 50% tolerance.
        np.testing.assert_allclose(scores.frac_ratio_above(0.5), [1 / 3, 1.0], atol=1e-6)
        np.testing.assert_allclose(scores.frac_ratio_above(0.25), [2 / 3, 1.0], atol=1e-6)

    def test_ratio_is_nan_when_the_clean_activation_is_zero(self) -> None:
        act = np.array([[0.0, 0.0]], dtype=np.float32)
        scores = PerturbationScores(
            fired=act > 0,
            act=act,
            pre_act=act,
            clean_act=np.array([0.0], dtype=np.float32),
            clean_pre_act=np.array([-0.5], dtype=np.float32),
            unchanged=np.zeros_like(act, dtype=bool),
        )
        self.assertTrue(np.isnan(scores.act_ratio).all())

    def test_frac_ratio_above_is_nan_when_no_copy_has_a_defined_ratio(self) -> None:
        """Undefined is not failed.

        ``nan >= tol`` is ``False`` and ``.astype(float32)`` froze that to ``0.0`` before
        ``nanmean`` could see a NaN, so every example whose clean re-run did not fire became
        a binomial trial that always loses -- biasing ``--readout ratio`` toward "global".
        """
        act = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.4]], dtype=np.float32)
        scores = PerturbationScores(
            fired=act > 0,
            act=act,
            pre_act=act,
            clean_act=np.array([0.0, 1.0], dtype=np.float32),
            clean_pre_act=np.array([-0.5, 0.9], dtype=np.float32),
            unchanged=np.zeros_like(act, dtype=bool),
        )
        fractions = scores.frac_ratio_above(0.5)
        self.assertTrue(np.isnan(fractions[0]), "an all-undefined row must be nan, not 0.0")
        self.assertAlmostEqual(float(fractions[1]), 1 / 3, places=6)
        np.testing.assert_array_equal(np.isfinite(fractions), [False, True])

    def test_partially_defined_rows_average_only_over_the_defined_copies(self) -> None:
        act = np.array([[1.0, 0.4]], dtype=np.float32)
        scores = PerturbationScores(
            fired=act > 0,
            act=act,
            pre_act=act,
            clean_act=np.array([1.0], dtype=np.float32),
            clean_pre_act=np.array([0.9], dtype=np.float32),
            unchanged=np.zeros_like(act, dtype=bool),
        )
        # Both copies are defined here; the denominator is the defined count, not the width.
        np.testing.assert_allclose(scores.frac_ratio_above(0.5), [0.5], atol=1e-6)

    def test_unchanged_copies_are_surfaced(self) -> None:
        """A degenerate (e.g. constant) series comes back identical, so the latent trivially
        "survives" -- which must be visible rather than counted as evidence of locality."""
        act = np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        scores = PerturbationScores(
            fired=act > 0,
            act=act,
            pre_act=act,
            clean_act=np.array([1.0, 1.0], dtype=np.float32),
            clean_pre_act=np.array([0.9, 0.9], dtype=np.float32),
            unchanged=np.array([[True, True], [False, False]]),
        )
        np.testing.assert_allclose(scores.unchanged.mean(axis=1), [1.0, 0.0], atol=1e-6)
        # The readout alone cannot tell the two rows apart when both survive.
        np.testing.assert_allclose(scores.frac_still_fires, [1.0, 0.5], atol=1e-6)


if __name__ == "__main__":
    unittest.main()


# --- measure_feature_locality_perturbation, end to end ------------------------------


def _capture_perturbed(monkeypatch) -> list:
    """Stub the model/SAE pass so only the perturbed inputs are observed."""
    seen: list = []

    def fake_run(signals, **kwargs):
        seen.extend(np.asarray(s, dtype=np.float32) for s in signals)
        zeros = np.zeros(len(signals), dtype=np.float32)
        return (zeros, zeros) if kwargs.get("return_pre_acts") else zeros

    monkeypatch.setattr(methods, "run_signals_through_sae", fake_run)
    return seen


def _measure(signals, feature_ids, *, seed_key=None) -> methods.PerturbationScores:
    """One perturbation of every signal (keeping patch 2), against an all-ones clean reference."""
    n = len(signals)
    return methods.measure_feature_locality_perturbation(
        signals,
        perturbation=PermutePatches(16, rng=np.random.default_rng(0)),
        keep_patches=[[2]] * n,
        feature_ids=np.asarray(feature_ids, dtype=np.int64),
        firing_tokens=np.zeros(n, dtype=np.int64),
        n_perturbations=1,
        adapter=None,
        sae=None,
        block_key="b",
        device="cpu",
        seed_key=seed_key,
        clean_reference=(np.ones(n), np.ones(n)),
    )


def _perturbed_by_feature(feature_ids, *, seed_key, monkeypatch) -> dict[int, np.ndarray]:
    """Perturb one example per feature, in the given shard order, and return them by feature."""
    seen = _capture_perturbed(monkeypatch)
    _measure([feature_signal(int(f)) for f in feature_ids], feature_ids, seed_key=seed_key)
    return {int(f): seen[i] for i, f in enumerate(feature_ids)}


def test_seeded_perturbations_are_invariant_to_how_features_are_sharded(monkeypatch) -> None:
    """The decisive `--seed` check: a feature's draw must not depend on where it was measured.

    The old key mixed in the worker index and the feature's batch position, so `--seed 1
    --devices cuda:0` and `--seed 1 --devices cuda:0 cuda:1` perturbed the same feature
    differently, and a resumed run differed from an uninterrupted one.
    """
    features = np.arange(12)
    seed_key = perturbation_key(1, "shuffle", 0)
    reference = _perturbed_by_feature(features, seed_key=seed_key, monkeypatch=monkeypatch)
    for shards in (2, 3, 5):
        for shard in np.array_split(features, shards):
            for feature_id, perturbed in _perturbed_by_feature(
                shard, seed_key=seed_key, monkeypatch=monkeypatch
            ).items():
                np.testing.assert_array_equal(perturbed, reference[feature_id])


def test_two_examples_of_the_same_feature_draw_independently(monkeypatch) -> None:
    """The L2 regression: a feature-only reseed key made every example of one feature collide.

    ``[*seed_key, feature_id]`` had no example coordinate, so reseeding before each pair reset
    the generator to the same state for every example of that feature and every pair drew the
    identical permutation -- the binomial test's independence assumption then silently broke.
    Two distinct examples of feature 7 (same signal, same keep-patch, same seed_key) must
    still draw different permutations.
    """
    seen = _capture_perturbed(monkeypatch)
    series = feature_signal(7)
    _measure([series, series], [7, 7], seed_key=perturbation_key(1, "shuffle", 0))
    assert not np.array_equal(seen[0], seen[1])


def test_without_a_seed_key_a_features_draw_depends_on_its_position(monkeypatch) -> None:
    """Why the key is needed: one shared stream makes position part of the measurement."""
    features = np.arange(6)
    whole = _perturbed_by_feature(features, seed_key=None, monkeypatch=monkeypatch)
    tail = _perturbed_by_feature(features[3:], seed_key=None, monkeypatch=monkeypatch)
    assert not np.array_equal(whole[3], tail[3])


def test_a_constant_series_is_flagged_as_unchanged(monkeypatch) -> None:
    """A degenerate series cannot be perturbed, so 'it still fires' is not evidence."""
    _capture_perturbed(monkeypatch)
    constant = np.full(128, 2.5, dtype=np.float32)
    scores = _measure([constant, feature_signal(0)], [0, 1])
    np.testing.assert_array_equal(scores.unchanged.mean(axis=1), [1.0, 0.0])
