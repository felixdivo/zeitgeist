"""The perturbation classes and factory of `zeitgeist.locality.perturbation`: what corrupts a
kept-patch context, and how a build is seeded so it can be reproduced.

Covers `PermutePatches`/`ModulationAndNoise`/`MixturePerturbation`, the base class' mandatory
moment correction they all inherit, `build_perturbation`'s family -> class dispatch, and the
seed-key machinery (`stable_key`, `perturbation_key`) that makes a `--seed` reproduce
regardless of how the feature set was sharded. This is the layer everything else in the
locality cluster is built on: `test_locality_methods.py` covers the pure-math scoring this
module's output eventually feeds, `test_locality_methods.py` checks the sharding
independence of the seeding one level up, through
`zeitgeist.locality.methods.measure_feature_locality_perturbation`, and `test_locality_study.py`
covers `StudyVariant.build_perturbation`, the thin wrapper the comparison study calls this
module's factory through.
"""

import json
import os
import subprocess
import sys
import unittest
import warnings

import numpy as np

from zeitgeist.locality.perturbation import (
    PERTURBATION_FAMILIES,
    MixturePerturbation,
    ModulationAndNoise,
    PermutePatches,
    build_perturbation,
    perturbation_key,
    stable_key,
)

PATCH = 4
LENGTH = 64
KEEP = [5]


def make_series(seed: int = 0, *, pad: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    series = (np.sin(np.arange(LENGTH) / 3.0) * 2.0 + rng.standard_normal(LENGTH) * 0.2 + 5.0).astype(np.float32)
    series[:pad] = np.nan
    return series


def instance_norm(series: np.ndarray) -> np.ndarray:
    """Chronos-2's InstanceNorm: standardize over the whole context, NaN-aware."""
    finite = np.isfinite(series)
    loc = series[finite].mean()
    scale = np.sqrt(((series[finite] - loc) ** 2).mean())
    return (series - loc) / (scale if scale != 0 else 1e-5)


def kept_slice(patch: int) -> slice:
    return slice(patch * PATCH, (patch + 1) * PATCH)


class TestMixturePerturbation(unittest.TestCase):
    def test_each_draw_is_one_pure_component(self) -> None:
        series = make_series()
        shuffle = PermutePatches(PATCH, rng=np.random.default_rng(0))
        modulation = ModulationAndNoise(PATCH, multiplicative="sine", rng=np.random.default_rng(0))
        mixture = MixturePerturbation([shuffle, modulation], PATCH, rng=np.random.default_rng(3))

        n_shuffles = 0
        for _ in range(200):
            out = mixture(series, KEEP)
            finite = np.isfinite(out) & np.isfinite(series)
            # A permutation preserves the multiset of finite values; modulation does not.
            if np.allclose(np.sort(out[finite]), np.sort(series[finite]), atol=1e-5):
                n_shuffles += 1
        self.assertGreater(n_shuffles, 60, "shuffle component almost never sampled")
        self.assertLess(n_shuffles, 140, "modulation component almost never sampled")

    def test_weights_shift_the_mixture(self) -> None:
        series = make_series()
        shuffle = PermutePatches(PATCH, rng=np.random.default_rng(0))
        modulation = ModulationAndNoise(PATCH, multiplicative="sine", rng=np.random.default_rng(0))
        mixture = MixturePerturbation([shuffle, modulation], PATCH, weights=[1.0, 0.0], rng=np.random.default_rng(3))
        for _ in range(20):
            out = mixture(series, KEEP)
            finite = np.isfinite(out) & np.isfinite(series)
            np.testing.assert_allclose(np.sort(out[finite]), np.sort(series[finite]), atol=1e-5)

    def test_invalid_construction_is_rejected(self) -> None:
        shuffle = PermutePatches(PATCH)
        with self.assertRaises(ValueError):
            MixturePerturbation([], PATCH)
        with self.assertRaises(ValueError):
            MixturePerturbation([shuffle], PATCH, weights=[1.0, 1.0])
        with self.assertRaises(ValueError):
            MixturePerturbation([shuffle], PATCH, weights=[0.0])
        with self.assertRaises(ValueError):
            MixturePerturbation([shuffle], PATCH, weights=[-1.0])


class TestMomentCorrection(unittest.TestCase):
    """The base class' mandatory affine correction -- see ``Perturbation.__call__``."""

    def families(self) -> list:
        return [
            PermutePatches(PATCH, rng=np.random.default_rng(1)),
            ModulationAndNoise(PATCH, multiplicative="sine", additive="smooth-noise-and-noise"),
            MixturePerturbation(
                [PermutePatches(PATCH), ModulationAndNoise(PATCH, multiplicative="sine")],
                PATCH,
                rng=np.random.default_rng(2),
            ),
        ]

    def test_kept_patch_is_bit_identical(self) -> None:
        series = make_series()
        for perturbation in self.families():
            for _ in range(5):
                out = perturbation(series, KEEP)
                np.testing.assert_array_equal(out[kept_slice(KEEP[0])], series[kept_slice(KEEP[0])])

    def test_restores_finite_mean_and_std(self) -> None:
        series = make_series()
        finite = np.isfinite(series)
        for perturbation in self.families():
            for _ in range(5):
                out = perturbation(series, KEEP)
                self.assertAlmostEqual(float(out[finite].mean()), float(series[finite].mean()), places=3)
                self.assertAlmostEqual(float(out[finite].std()), float(series[finite].std()), places=3)

    def test_padding_is_preserved(self) -> None:
        series = make_series()
        for perturbation in self.families():
            out = perturbation(series, KEEP)
            self.assertTrue(np.isnan(out[:8]).all())
            self.assertTrue(np.isfinite(out[8:]).all())

    def test_uncorrected_modulation_moves_the_kept_patch_in_normalized_space(self) -> None:
        """The confound the correction fixes: raw ``_perturb`` output does drift."""
        series = make_series()
        modulation = ModulationAndNoise(
            PATCH, multiplicative="sine", additive="smooth-noise-and-noise", rng=np.random.default_rng(0)
        )
        raw = modulation._perturb(series, KEEP)
        np.testing.assert_allclose(raw[kept_slice(KEEP[0])], series[kept_slice(KEEP[0])], atol=1e-5)
        shift = np.abs(instance_norm(raw)[kept_slice(KEEP[0])] - instance_norm(series)[kept_slice(KEEP[0])]).max()
        self.assertGreater(shift, 0.05)
        # But the corrected __call__ output does not drift.
        corrected = modulation(series, KEEP)
        shift_corrected = np.abs(
            instance_norm(corrected)[kept_slice(KEEP[0])] - instance_norm(series)[kept_slice(KEEP[0])]
        ).max()
        self.assertLess(shift_corrected, 0.01)


class TestScaleEquivariance(unittest.TestCase):
    """``perturb(a*x) == a*perturb(x)`` for ``a > 0`` -- see ``_curve``'s ``scale`` param.

    The multiplicative channel is a dimensionless relative factor, so it must not care
    about the series' unit scale; the additive channel and the moment correction are both
    linear in the series, so the whole thing should commute with a positive rescaling.
    """

    def perturbation(self) -> ModulationAndNoise:
        return ModulationAndNoise(PATCH, multiplicative="sine", additive="smooth-noise-and-noise")

    def test_perturb_commutes_with_positive_rescaling(self) -> None:
        series = make_series()
        key = perturbation_key(1, "modulation", 0, 42)
        for a in (0.001, 0.5, 2.0, 61.5):
            unscaled = self.perturbation()
            scaled = self.perturbation()
            unscaled.reseed(key)
            scaled.reseed(key)  # identical draw, reseeded fresh so neither call advances the other's stream

            out_unscaled = unscaled(series, KEEP)
            out_scaled = scaled(a * series, KEEP)

            # Divided through by `a` so the tolerance means the same thing at every scale;
            # comparing raw outputs would make the small-`a` cases pass on magnitude alone.
            np.testing.assert_allclose(out_scaled / a, out_unscaled, rtol=1e-4, atol=1e-5)


class TestDescribe(unittest.TestCase):
    def test_descriptions_are_json_serializable_and_name_their_kind(self) -> None:
        perturbations = [
            PermutePatches(PATCH),
            ModulationAndNoise(PATCH, multiplicative="sine", additive="noise"),
            MixturePerturbation([PermutePatches(PATCH), ModulationAndNoise(PATCH)], PATCH),
        ]
        for perturbation in perturbations:
            described = perturbation.describe()
            self.assertEqual(described["kind"], type(perturbation).__name__)
            json.dumps(described)  # must not raise


class TestBuildPerturbation(unittest.TestCase):
    """The one family-name -> object factory both the stage and the study build through."""

    def test_each_family_builds_its_own_class(self) -> None:
        expected = {"shuffle": PermutePatches, "modulation": ModulationAndNoise, "hybrid": MixturePerturbation}
        self.assertEqual(set(expected), set(PERTURBATION_FAMILIES))
        for family, cls in expected.items():
            built = build_perturbation(family, patch_size=PATCH, rng=np.random.default_rng(0))
            self.assertIsInstance(built, cls)

    def test_unknown_family_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_perturbation("nonsense", patch_size=PATCH, rng=np.random.default_rng(0))

    def test_strength_arguments_reach_the_modulation(self) -> None:
        built = build_perturbation(
            "modulation", patch_size=PATCH, rng=np.random.default_rng(0), amplitude_frac=0.25, temperature=4.0
        )
        self.assertEqual(built.amplitude_frac, 0.25)
        self.assertEqual(built.temperature, 4.0)


class TestSeedKeys(unittest.TestCase):
    """``--seed`` must reproduce, which builtin ``hash`` and a worker index both prevent."""

    def test_stable_key_is_identical_across_processes(self) -> None:
        """``str.__hash__`` is PYTHONHASHSEED-salted; blake2b is not."""
        expected = int(
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from zeitgeist.locality.perturbation import stable_key; print(stable_key('shuffle'))",
                ],
                capture_output=True,
                text=True,
                check=True,
                env={**os.environ, "PYTHONHASHSEED": "12345"},
            ).stdout
        )
        self.assertEqual(stable_key("shuffle"), expected)

    def test_distinct_names_get_distinct_keys(self) -> None:
        keys = {name: stable_key(name) for name in ("shuffle", "modulation", "hybrid", "gradient", "attention")}
        self.assertEqual(len(set(keys.values())), len(keys))

    def test_key_separates_seed_variant_hop_and_feature(self) -> None:
        base = perturbation_key(1, "shuffle", 0, 7)
        self.assertNotEqual(base, perturbation_key(2, "shuffle", 0, 7))
        self.assertNotEqual(base, perturbation_key(1, "modulation", 0, 7))
        self.assertNotEqual(base, perturbation_key(1, "shuffle", 1, 7))
        self.assertNotEqual(base, perturbation_key(1, "shuffle", 0, 8))


class TestReseed(unittest.TestCase):
    def test_reseeding_makes_a_draw_a_function_of_the_key_alone(self) -> None:
        """Two objects at different points in their stream agree once re-keyed."""
        series = make_series()
        fresh = build_perturbation("hybrid", patch_size=PATCH, rng=np.random.default_rng(0))
        used = build_perturbation("hybrid", patch_size=PATCH, rng=np.random.default_rng(99))
        for _ in range(11):  # advance `used` well into its stream
            used(series, KEEP)

        key = perturbation_key(1, "hybrid", 2, 314)
        fresh.reseed(key)
        used.reseed(key)
        np.testing.assert_array_equal(fresh(series, KEEP), used(series, KEEP))

    def test_components_do_not_share_the_mixtures_stream(self) -> None:
        mixture = build_perturbation("hybrid", patch_size=PATCH, rng=np.random.default_rng(0))
        mixture.reseed([1, 2, 3])
        streams = [mixture.rng.bit_generator.state] + [c.rng.bit_generator.state for c in mixture.perturbations]
        rendered = [json.dumps(state, default=str) for state in streams]
        self.assertEqual(len(set(rendered)), len(rendered))


class TestDegenerateSeries(unittest.TestCase):
    """A constant series is unperturbable, which is not evidence that a latent is local."""

    def constant(self) -> np.ndarray:
        series = np.full(LENGTH, 3.0, dtype=np.float32)
        series[:8] = np.nan
        return series

    def test_modulation_is_a_no_op_on_a_constant_series(self) -> None:
        # nanstd == 0, so every injected curve is scaled to zero.
        modulation = build_perturbation("modulation", patch_size=PATCH, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(modulation(self.constant(), KEEP), self.constant())

    def test_an_all_nan_series_comes_back_unchanged_without_a_warning(self) -> None:
        """``np.nanstd`` on an all-NaN series warns once per call -- i.e. once per firing example."""
        series = np.full(LENGTH, np.nan, dtype=np.float32)
        for family in PERTURBATION_FAMILIES:
            perturbation = build_perturbation(family, patch_size=PATCH, rng=np.random.default_rng(0))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out = perturbation(series, KEEP)
            self.assertTrue(np.isnan(out).all(), family)

    def test_shuffle_is_a_no_op_on_a_constant_series(self) -> None:
        shuffle = build_perturbation("shuffle", patch_size=PATCH, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(shuffle(self.constant(), KEEP), self.constant())

    def test_a_real_series_is_actually_changed(self) -> None:
        series = make_series()
        for family in PERTURBATION_FAMILIES:
            perturbation = build_perturbation(family, patch_size=PATCH, rng=np.random.default_rng(0))
            self.assertFalse(np.array_equal(perturbation(series, KEEP), series, equal_nan=True), family)


if __name__ == "__main__":
    unittest.main()
