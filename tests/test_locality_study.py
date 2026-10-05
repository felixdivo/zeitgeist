"""`zeitgeist.locality.study`: the variant catalogue, feature sampling, HDF5 round-trip, and
merge rules for a comparison study spanning many perturbation/attribution variants at once.

Sits on top of the rest of the locality cluster rather than duplicating it: `StudyVariant`
(`TestStudyVariant`) is a thin catalogue entry over `zeitgeist.locality.perturbation.build_perturbation`
(see `test_locality_perturbation.py` for the family -> class mapping itself), and
`_summarize_perturbation` (`TestSummarizePerturbation`) turns a
`zeitgeist.locality.methods.PerturbationScores` (see `test_locality_methods.py`) into the
per-feature rows a study stores. What's genuinely this module's own: which variants ship
(`core_variants`/`strength_variants`), how features are subsampled for a sweep, the on-disk
schema (`save_study`/`load_study`, including the checkpoint-vs-finished completeness flag), and
the rules for merging per-device shards back into one study.
"""

import tempfile
import unittest
import unittest.mock
import warnings
from dataclasses import fields
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from conftest import parse_cli
from locality_data import feature_signal

from zeitgeist.cli.features import measure_locality
from zeitgeist.locality import measure, methods, study
from zeitgeist.locality.measure import FiringPairs, PerturbationLocality
from zeitgeist.locality.measure import measure_locality as run_measure_locality
from zeitgeist.locality.methods import AttributionProfiles, PerturbationScores
from zeitgeist.locality.perturbation import ModulationAndNoise, PermutePatches
from zeitgeist.locality.study import (
    ATTRIBUTION_FAMILIES,
    PERTURBATION_FAMILIES,
    StudyResults,
    StudySpec,
    StudyVariant,
    _assemble,
    _resumable,
    _run_attribution_variant,
    _run_perturbation_variant,
    _summarize_perturbation,
    core_variants,
    default_variant,
    load_study,
    merge_studies,
    resolve_study_path,
    save_study,
    select_study_features,
    select_study_variants,
    spec_mismatches,
    strength_variants,
    study_is_complete,
)

PATCH = 16


class _FakeFiringIndex:
    """Minimal stand-in exposing just what feature selection reads.

    ``frequent_ids`` is the threshold-derived population (see :mod:`zeitgeist.frequency`), not the
    index's weaker "fired at least once" membership -- which is what selection now reads.
    """

    def __init__(self, frequent_ids: np.ndarray, rates: np.ndarray):
        self.frequent_ids = frequent_ids
        self._rates = rates

    @property
    def firing_rates(self) -> np.ndarray:
        return self._rates


def _stage_defaults():
    """What `features measure-locality` parses to with nothing but its required flags."""
    return parse_cli(measure_locality.command, "--sae-path", "sae", "--hdf5-path", "corpus.h5", "--devices", "cpu")


class TestStudyVariant(unittest.TestCase):
    def build(self, variant: StudyVariant):
        return variant.build_perturbation(patch_size=PATCH, rng=np.random.default_rng(0))

    def test_forwards_patch_size_and_rng_to_the_shared_factory(self) -> None:
        """The family -> class mapping itself is pinned once, in
        ``test_locality_perturbation.TestBuildPerturbation.test_each_family_builds_its_own_class``; what
        ``StudyVariant`` adds on top is forwarding its own ``patch_size``/``rng`` through to
        that factory, which is what this pins.
        """
        rng = np.random.default_rng(0)
        built = StudyVariant(name="shuffle", family="shuffle").build_perturbation(patch_size=PATCH, rng=rng)
        self.assertEqual(built.patch_size, PATCH)
        self.assertIs(built.rng, rng)

    def test_attribution_families_have_no_perturbation(self) -> None:
        for family in ATTRIBUTION_FAMILIES:
            variant = StudyVariant(name=family, family=family)
            self.assertFalse(variant.is_perturbation)
            with self.assertRaises(ValueError):
                self.build(variant)

    def test_unknown_family_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StudyVariant(name="x", family="nonsense")

    def test_default_variant_matches_the_stage_defaults(self) -> None:
        """The report calls this "what measure-locality runs today", so it must stay true.

        The family is read off the CLI parser rather than restated here, so changing one
        without the other fails in a test instead of silently mislabelling a rendered report.
        The strength parameters are pinned because every historical locality number was
        produced at them.
        """
        args = _stage_defaults()
        variant = default_variant()
        self.assertEqual(args.perturbation, variant.family)

        built = self.build(variant)
        self.assertIsInstance(built, ModulationAndNoise)
        self.assertEqual(built.multiplicative, "sine")
        self.assertEqual(built.additive, "smooth-noise-and-noise")
        self.assertEqual(built.amplitude_frac, 1.0)
        self.assertEqual(built.temperature, 1.0)
        self.assertEqual(built.noise_frac, 0.1)

    def test_the_spec_defaults_match_the_stage_defaults(self) -> None:
        """Same reason, one level down: a `StudySpec` built directly must not describe a
        different recipe than the stage it is studying. `compare locality-sweep` always passes
        these through explicitly, which is what let `example_selection` sit at a superseded value
        unnoticed — a caller constructing a spec directly got the old one."""
        args = _stage_defaults()
        spec = StudySpec(variants=[default_variant()])
        self.assertEqual(spec.example_selection, args.example_selection)
        self.assertEqual(spec.ratio_tolerance, args.ratio_tolerance)
        self.assertEqual(spec.rho, methods.RHO)
        self.assertEqual(spec.alpha, methods.ALPHA)
        # Without the same seed the default variant's row is a different realization than the stage's.
        self.assertEqual(spec.seed, args.seed)
        self.assertEqual(spec.seed, measure.DEFAULT_LOCALITY_SEED)

    def test_describe_records_every_parameter_field(self) -> None:
        """Derived from the dataclasses, so a field added later is recorded (and compared) by default."""
        variant = StudyVariant(name="m", family="modulation", amplitude_frac=0.5)
        self.assertEqual(set(variant.describe()), {f.name for f in fields(StudyVariant)})
        described = StudySpec(variants=[variant]).describe()
        expected = {f.name for f in fields(StudySpec)} - {"batch_size", "attribution_batch_size"}
        self.assertEqual(set(described), expected)
        self.assertEqual(described["variants"], [variant.describe()])
        self.assertIsInstance(described["hops"], list)

    def test_variant_sets_have_unique_names(self) -> None:
        for variants in (core_variants(), strength_variants()):
            names = [variant.name for variant in variants]
            self.assertEqual(len(names), len(set(names)))

    def test_core_variants_cover_every_family_exactly_once(self) -> None:
        variants = core_variants()
        families = {variant.family for variant in variants}
        self.assertEqual(families, set(PERTURBATION_FAMILIES) | set(ATTRIBUTION_FAMILIES))
        for family in PERTURBATION_FAMILIES:
            matches = [v for v in variants if v.family == family]
            self.assertEqual(len(matches), 1, f"{family} must appear exactly once in core_variants()")


class TestPerturbationVariantSeeding(unittest.TestCase):
    """L4: `_run_perturbation_variant` built `PerturbationLocality` without `seed_key`, so
    `measure_feature_locality_perturbation` drew sequentially from one shared stream and a
    feature's perturbation depended on its *position* among the pairs in that call --
    `default_variant()`'s row was then a different realization than the stage's own, and a
    `--n-features` subsample perturbed a shared feature differently than a full sweep would.
    """

    def _draw_for_feature_3(self, feature_ids: list[int]) -> np.ndarray:
        """Run `_run_perturbation_variant` over `feature_ids` (one example each) and return
        feature 3's perturbed input, as handed to the (stubbed) SAE forward pass."""
        captured: list[list[tuple[int, np.ndarray]]] = []

        def fake_run(signals, *, feature_ids, **kwargs):
            captured.append(
                [(int(nid), np.asarray(s, dtype=np.float32)) for nid, s in zip(feature_ids, signals, strict=True)]
            )
            zeros = np.zeros(len(signals), dtype=np.float32)
            return (zeros, zeros) if kwargs.get("return_pre_acts") else zeros

        pairs = FiringPairs(
            signals=[feature_signal(f) for f in feature_ids],
            feature_ids=np.asarray(feature_ids, dtype=np.int64),
            firing_tokens=np.zeros(len(feature_ids), dtype=np.int64),
        )
        spec = StudySpec(variants=[default_variant()], hops=(0,), examples_per_feature=1, batch_size=64)
        with unittest.mock.patch.object(methods, "run_signals_through_sae", fake_run):
            _run_perturbation_variant(
                default_variant(),
                pairs=pairs,
                adapter=None,
                sae=None,
                spec=spec,
                block_key="b",
                device="cpu",
                feature_ids=pairs.feature_ids,
                patch_size=PATCH,
                n_patches=8,
                clean_reference=(np.ones(len(feature_ids)), np.ones(len(feature_ids))),
                show_progress=False,
            )
        return dict(captured[0])[3]

    def test_a_features_draw_does_not_depend_on_the_rest_of_the_sweep(self) -> None:
        full_pool = self._draw_for_feature_3([1, 2, 3, 4])
        # Feature 3 sits third in the full pool but first when swept alone -- e.g. a
        # `--n-features` subsample. Without seed_key its perturbed input would differ.
        alone = self._draw_for_feature_3([3])
        np.testing.assert_array_equal(full_pool, alone)


class TestFeatureSelection(unittest.TestCase):
    def make_index(self, n: int = 100) -> _FakeFiringIndex:
        frequent = np.arange(0, 2 * n, 2, dtype=np.int64)
        rates = np.zeros(2 * n)
        rates[frequent] = np.linspace(1e-5, 0.5, n)
        return _FakeFiringIndex(frequent, rates)

    def test_none_or_large_returns_every_frequent_feature(self) -> None:
        index = self.make_index()
        np.testing.assert_array_equal(select_study_features(index, None), index.frequent_ids)
        np.testing.assert_array_equal(select_study_features(index, 1000), index.frequent_ids)

    def test_subsample_is_sorted_unique_and_spans_the_firing_rate_range(self) -> None:
        index = self.make_index()
        picked = select_study_features(index, 10)
        self.assertLessEqual(len(picked), 10)
        self.assertTrue(np.all(np.diff(picked) > 0), "must be sorted and unique")
        self.assertTrue(set(picked.tolist()) <= set(index.frequent_ids.tolist()))
        rates = index.firing_rates[picked]
        # Spanning the range is the point: the lowest and highest deciles both appear.
        self.assertLess(rates.min(), np.quantile(index.firing_rates[index.frequent_ids], 0.2))
        self.assertGreater(rates.max(), np.quantile(index.firing_rates[index.frequent_ids], 0.8))


class TestStudyRoundTrip(unittest.TestCase):
    def make_results(self) -> StudyResults:
        features = pd.DataFrame(
            {
                "variant": ["a", "b"],
                "family": ["modulation", "gradient"],
                "amplitude_frac": np.float32([1.0, np.nan]),
                "hop": np.int16([0, 1]),
                "feature_id": np.int64([3, 7]),
                "frac_still_fires": np.float32([0.5, np.nan]),
                "is_local_fired": [True, False],
            }
        )
        examples = pd.DataFrame(
            {"variant": ["a"], "feature_id": np.int64([3]), "clean_act": np.float32([0.2]), "fired": [True]}
        )
        return StudyResults(
            features=features,
            examples=examples,
            spec=StudySpec(variants=core_variants(), hops=(0, 1)).describe(),
            provenance={"sae_path": "/tmp/sae", "activation_key": "encoder_block_2"},
        )

    def test_round_trip_preserves_values_column_order_and_spec(self) -> None:
        original = self.make_results()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_study(Path(tmp) / "study.h5", original)
            reloaded = load_study(path)

        # HDF5 groups iterate alphabetically, so column order is a real regression risk.
        self.assertEqual(list(reloaded.features.columns), list(original.features.columns))
        self.assertEqual(list(reloaded.examples.columns), list(original.examples.columns))
        pd.testing.assert_series_equal(reloaded.features["variant"], original.features["variant"], check_dtype=False)
        np.testing.assert_allclose(
            reloaded.features["frac_still_fires"].to_numpy(dtype=float),
            original.features["frac_still_fires"].to_numpy(dtype=float),
            equal_nan=True,
        )
        np.testing.assert_array_equal(
            reloaded.features["is_local_fired"].to_numpy(bool), original.features["is_local_fired"].to_numpy(bool)
        )
        self.assertEqual(reloaded.spec["hops"], [0, 1])
        self.assertEqual(len(reloaded.spec["variants"]), len(core_variants()))
        self.assertEqual(reloaded.provenance["activation_key"], "encoder_block_2")

    def test_a_study_without_recorded_column_order_still_loads(self) -> None:
        """Files written before `frame_to_group` (``write_group`` plus a hand-rolled ``columns`` attr and ``n_rows``)
        carry the same layout; one without the attr at all reads back with the same data, alphabetically."""
        original = self.make_results()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_study(Path(tmp) / "study.h5", original)
            with h5py.File(path, "r+") as file:
                del file["features"].attrs["columns"]
                file["features"].attrs["n_rows"] = len(original.features)
            reloaded = load_study(path)
        self.assertEqual(list(reloaded.features.columns), sorted(original.features.columns))
        self.assertEqual(len(reloaded.features), len(original.features))

    def test_empty_frames_round_trip(self) -> None:
        empty = StudyResults(features=pd.DataFrame(), examples=pd.DataFrame(), spec={}, provenance={})
        with tempfile.TemporaryDirectory() as tmp:
            reloaded = load_study(save_study(Path(tmp) / "study.h5", empty))
        self.assertTrue(reloaded.features.empty)
        self.assertTrue(reloaded.examples.empty)

    def test_completeness_flag_distinguishes_checkpoints_from_finished_runs(self) -> None:
        """A mid-run checkpoint must not be mistaken for a finished study."""
        results = self.make_results()
        spec = StudySpec(variants=core_variants(), hops=(0, 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.h5"
            save_study(path, results, complete=False)
            self.assertFalse(study_is_complete(path, spec))
            # Still a readable study, just partial.
            self.assertEqual(len(load_study(path).features), len(results.features))

            save_study(path, results, complete=True)
            self.assertTrue(study_is_complete(path, spec))

    def test_a_finished_study_for_another_spec_is_not_complete(self) -> None:
        """5a: ``--hops/--n-features/--seed/--variants`` changes used to be "nothing to do"."""
        with tempfile.TemporaryDirectory() as tmp:
            path = save_study(Path(tmp) / "study.h5", self.make_results())
            for changed in (
                StudySpec(variants=core_variants(), hops=(0, 1, 2)),
                StudySpec(variants=core_variants(), hops=(0, 1), seed=7),
                StudySpec(variants=core_variants(), hops=(0, 1), n_features=10),
                StudySpec(variants=[StudyVariant(name="shuffle", family="shuffle", noise_frac=0.3)], hops=(0, 1)),
                StudySpec(variants=[StudyVariant(name="new", family="shuffle")], hops=(0, 1)),
            ):
                self.assertFalse(study_is_complete(path, changed), changed)
            # A subset of the stored variants is already answered, and batching is not a parameter.
            self.assertTrue(study_is_complete(path, StudySpec(variants=core_variants()[:2], hops=(0, 1))))
            self.assertTrue(study_is_complete(path, StudySpec(variants=core_variants(), hops=(0, 1), batch_size=8)))

    def test_missing_file_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(study_is_complete(Path(tmp) / "absent.h5", StudySpec(variants=core_variants())))


class TestResume(unittest.TestCase):
    """5a: a resume used to compare only variant names and stamp the current spec onto old rows."""

    @staticmethod
    def prior(spec: StudySpec) -> StudyResults:
        names = [variant.name for variant in spec.variants]
        features = pd.DataFrame({"variant": names, "family": "shuffle", "feature_id": np.arange(len(names))})
        return StudyResults(features=features, examples=pd.DataFrame(), spec=spec.describe())

    def test_a_variant_requested_under_other_parameters_is_recomputed_and_the_rest_kept(self) -> None:
        old_a = StudyVariant(name="a", family="shuffle")
        b = StudyVariant(name="b", family="shuffle")
        prior = self.prior(StudySpec(variants=[old_a, b]))
        new_a = StudyVariant(name="a", family="shuffle", noise_frac=0.3)

        kept, features, _ = _resumable(prior, StudySpec(variants=[new_a, b]), Path("x"))

        self.assertEqual(list(kept), ["b"])
        self.assertEqual(features["variant"].tolist(), ["b"])
        # The stored spec then lists each variant under the parameters its rows were computed with.
        described = _assemble([features], [], StudySpec(variants=[new_a, b]), {**kept, "a": new_a.describe()})
        self.assertEqual(described.spec["variants"], [b.describe(), new_a.describe()])

    def test_nothing_is_resumed_across_a_changed_shared_parameter(self) -> None:
        variants = [StudyVariant(name="a", family="shuffle")]
        prior = self.prior(StudySpec(variants=variants, seed=1))
        kept, features, examples = _resumable(prior, StudySpec(variants=variants, seed=2), Path("x"))
        self.assertEqual(kept, {})
        self.assertTrue(features.empty and examples.empty)
        self.assertTrue(any("seed" in reason for reason in spec_mismatches(prior.spec, StudySpec(variants=variants))))


class TestResolveStudyPath(unittest.TestCase):
    def test_directory_gets_the_conventional_layout(self) -> None:
        self.assertEqual(resolve_study_path("/x/sae"), Path("/x/sae/locality_sweep/locality_sweep.h5"))

    def test_explicit_file_is_returned_unchanged(self) -> None:
        self.assertEqual(resolve_study_path("/x/custom.h5"), Path("/x/custom.h5"))


def _toy_study(variant: str, *, feature_ids=(1, 2), rho: float = 0.9) -> StudyResults:
    """A minimal one-variant study, standing in for a device's shard."""
    ids = np.asarray(feature_ids, dtype=np.int64)
    features = pd.DataFrame(
        {
            "variant": variant,
            "family": "shuffle",
            "hop": np.int16(0),
            "feature_id": ids,
            "n_examples": np.full(len(ids), 10, dtype=np.int64),
            "frac_still_fires": np.full(len(ids), 0.5, dtype=np.float32),
            "is_local_fired": np.zeros(len(ids), dtype=bool),
        }
    )
    examples = pd.DataFrame({"variant": variant, "feature_id": ids})
    spec = {
        "rho": rho,
        "alpha": 0.05,
        "seed": 1,
        "examples_per_feature": 298,
        "ratio_tolerance": 0.5,
        "variants": [StudyVariant(name=variant, family="shuffle").describe()],
    }
    return StudyResults(features=features, examples=examples, spec=spec, provenance={"sae_path": "x"})


class TestVariantSubsetting(unittest.TestCase):
    def test_subset_follows_pool_order_not_argument_order(self) -> None:
        pool = core_variants()
        picked = select_study_variants([pool[2].name, pool[0].name], pool)
        self.assertEqual([v.name for v in picked], [pool[0].name, pool[2].name])

    def test_unknown_name_is_rejected_with_the_valid_options(self) -> None:
        with self.assertRaises(ValueError) as caught:
            select_study_variants(["not_a_variant"], core_variants())
        self.assertIn("unknown variant", str(caught.exception))
        self.assertIn(core_variants()[0].name, str(caught.exception))


class TestMergeStudies(unittest.TestCase):
    """Shards are only mergeable when their rows are actually comparable."""

    def _write(self, tmp: str, name: str, **kwargs) -> Path:
        path = Path(tmp) / f"{name}.h5"
        save_study(path, _toy_study(name, **kwargs))
        return path

    def test_disjoint_shards_concatenate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            merged = merge_studies([self._write(tmp, "shuffle"), self._write(tmp, "modulation")])
        self.assertEqual(sorted(merged.features["variant"].unique()), ["modulation", "shuffle"])
        self.assertEqual(len(merged.features), 4)
        self.assertEqual(len(merged.examples), 4)
        self.assertEqual(merged.features["feature_id"].nunique(), 2)
        self.assertIn("merged_from", merged.provenance)
        # Descriptions, like every other study's spec -- not bare names.
        self.assertEqual([variant["name"] for variant in merged.spec["variants"]], ["shuffle", "modulation"])

    def test_duplicate_variant_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.h5"
            second = Path(tmp) / "b.h5"
            save_study(first, _toy_study("shuffle"))
            save_study(second, _toy_study("shuffle"))
            with self.assertRaises(ValueError) as caught:
                merge_studies([first, second])
        self.assertIn("appears in both", str(caught.exception))

    def test_mismatched_decision_parameters_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = self._write(tmp, "shuffle", rho=0.9)
            second = self._write(tmp, "modulation", rho=0.8)
            with self.assertRaises(ValueError) as caught:
                merge_studies([first, second])
        self.assertIn("decision parameters", str(caught.exception))

    def test_mismatched_feature_sets_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = self._write(tmp, "shuffle", feature_ids=(1, 2))
            second = self._write(tmp, "modulation", feature_ids=(1, 2, 3))
            with self.assertRaises(ValueError) as caught:
                merge_studies([first, second])
        self.assertIn("feature set", str(caught.exception))

    def test_empty_path_list_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            merge_studies([])


class TestSummarizePerturbation(unittest.TestCase):
    """The ratio readout's "undefined" population must be excluded, not scored as failures.

    Feature 0's two examples never fired on the clean re-run, so their activation ratio is
    undefined; feature 1's did. Before the ``frac_ratio_above`` fix ``ratio_frac`` was never
    NaN, which made ``ratio_defined`` and ``n_ratio_examples`` dead code and handed feature 0
    two always-losing binomial trials.
    """

    def scores(self) -> PerturbationScores:
        act = np.array([[0.0], [0.0], [1.0], [0.4]], dtype=np.float32)
        return PerturbationScores(
            fired=act > 0,
            act=act,
            pre_act=act,
            clean_act=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
            clean_pre_act=np.array([-0.5, -0.5, 0.9, 0.9], dtype=np.float32),
            unchanged=np.zeros_like(act, dtype=bool),
        )

    def summarize(self, feature_ids=(0, 1)) -> pd.DataFrame:
        """``_summarize_perturbation`` on ``measure_locality``'s own result for these scores --
        the readouts are reduced there once and reused, not re-derived by the study."""
        pairs = FiringPairs(
            signals=[np.zeros(32, dtype=np.float32)] * 4,
            feature_ids=np.array([0, 0, 1, 1], dtype=np.int64),
            firing_tokens=np.zeros(4, dtype=np.int64),
        )
        method = PerturbationLocality(PermutePatches(PATCH), ratio_tolerance=0.5)
        with warnings.catch_warnings():
            # An all-NaN slice must be masked out, not merely have its FP flags silenced:
            # "All-NaN slice encountered" is a warnings.warn, which np.errstate cannot reach.
            warnings.simplefilter("error", RuntimeWarning)
            with unittest.mock.patch.object(
                measure, "measure_feature_locality_perturbation", return_value=self.scores()
            ):
                result = run_measure_locality(
                    pairs, None, method=method, feature_ids=list(feature_ids), n_patches=2, sae=None, block_key="b"
                )
            return _summarize_perturbation(default_variant(), 0, result)

    def test_undefined_examples_are_not_ratio_trials(self) -> None:
        frame = self.summarize().set_index("feature_id")
        self.assertEqual(int(frame.loc[0, "n_examples"]), 2)
        self.assertTrue(np.isnan(frame.loc[0, "frac_activation_kept"]))
        self.assertTrue(np.isnan(frame.loc[0, "median_act_ratio"]))
        # Unmeasured, not non-local: no ratio trial means no ratio verdict.
        self.assertTrue(np.isnan(frame.loc[0, "is_local_ratio"]))
        # ... while the "fired" readout still counts both of them as trials it lost.
        self.assertEqual(float(frame.loc[0, "frac_still_fires"]), 0.0)
        self.assertEqual(float(frame.loc[0, "is_local_fired"]), 0.0)

    def test_a_feature_without_examples_has_no_verdict(self) -> None:
        frame = self.summarize(feature_ids=(0, 1, 5)).set_index("feature_id")
        self.assertEqual(int(frame.loc[5, "n_examples"]), 0)
        for column in ("is_local_fired", "is_local_ratio", "is_local_erf", "frac_still_fires", "p_value_fired"):
            self.assertTrue(np.isnan(frame.loc[5, column]), column)

    def test_defined_examples_are_summarized_over_their_own_count(self) -> None:
        frame = self.summarize().set_index("feature_id")
        self.assertEqual(int(frame.loc[1, "n_examples"]), 2)
        self.assertAlmostEqual(float(frame.loc[1, "frac_activation_kept"]), 0.5, places=6)
        self.assertAlmostEqual(float(frame.loc[1, "median_act_ratio"]), 0.7, places=5)


class TestAttributionFeatureSet(unittest.TestCase):
    """Attribution variants used to report only on features that had pairs, perturbation ones on
    every studied feature -- so a feature without indexed examples made ``merge_studies`` reject an
    attribution shard as studying "a different feature set"."""

    def test_every_studied_feature_gets_a_row_and_an_unmeasured_one_no_verdict(self) -> None:
        pairs = FiringPairs(
            signals=[np.zeros(32, dtype=np.float32)] * 2,
            feature_ids=np.array([1, 1], dtype=np.int64),
            firing_tokens=np.array([0, 1], dtype=np.int64),
        )
        profiles = AttributionProfiles(
            profile=np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32),
            firing_token=np.array([0, 1]),
            valid=np.ones((2, 2), dtype=bool),
        )
        variant = StudyVariant(name="gradient", family="gradient")
        spec = StudySpec(variants=[variant], hops=(0, 1))
        with unittest.mock.patch.object(study, "measure_feature_locality_gradient", return_value=profiles):
            frames = _run_attribution_variant(
                variant,
                pairs=pairs,
                adapter=None,
                sae=None,
                spec=spec,
                block_key="encoder_block_0",
                device="cpu",
                feature_ids=np.array([1, 2], dtype=np.int64),
                show_progress=False,
            )
        frame = pd.concat(frames).set_index(["hop", "feature_id"])

        self.assertEqual(sorted(frame.index.get_level_values("feature_id").unique()), [1, 2])
        self.assertEqual(int(frame.loc[(0, 1), "n_examples"]), 2)
        self.assertAlmostEqual(float(frame.loc[(0, 1), "attr_frac_within"]), 0.75)  # mean of 1.0 and 0.5
        self.assertEqual(float(frame.loc[(0, 1), "is_local_fired"]), 0.0)  # 0.75 < rho
        self.assertEqual(float(frame.loc[(1, 1), "is_local_fired"]), 1.0)  # +/-1 patch holds all the mass
        self.assertEqual(int(frame.loc[(0, 2), "n_examples"]), 0)
        for column in ("is_local_fired", "is_local_ratio", "is_local_erf", "attr_frac_within"):
            self.assertTrue(np.isnan(frame.loc[(0, 2), column]), column)


if __name__ == "__main__":
    unittest.main()
