"""End-to-end tests for the geometricity stage on a synthetic corpus + firing index.

Exercises the real path — `PatchSource.patches_for` → `cluster_patches` →
`cluster_summary` → `save_patch_clusters` → `load_patch_clusters` — rather than mocking the
clustering, since the parts worth testing here are exactly the seams between them: what ends
up in `/patch_clusters` vs. `/properties`, which features are skipped without touching the
corpus at all, and whether an interrupted run resumes into the file an uninterrupted one
would have written.

The stage's own skip guard -- a re-run whose parameters changed must rebuild, not keep the old
verdicts -- is tested at the bottom against a stored ``/patch_clusters`` written with other
parameters; the unchanged re-run is ``test_rerun_is_a_no_op_and_force_rebuilds``.

The stage shards its features over a process pool, so one of the tests below costs a real
`spawn` (this package pulls torch in, ~10 s per worker). Everything that is not specifically
about parallelism therefore runs at `--workers 1`, which the stage answers in-process.
"""

import os
import shutil
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pytest
from conftest import parse_cli, save_index, series_hit, totals_from_counts, write_patch_clusters

from zeitgeist import jobs
from zeitgeist.cli.features import measure_geometricity
from zeitgeist.clustering.patches import (
    DEFAULT_DISTANCE_THRESHOLD_FACTOR,
    DEFAULT_LINKAGE_METHOD,
    DEFAULT_MAX_SHIFT,
    DEFAULT_MIN_CLUSTER_FRACTION,
    DEFAULT_PATCH_SIZE,
    PatchSource,
)
from zeitgeist.features import geometricity
from zeitgeist.features.geometricity import DOMINANCE_THRESHOLD, classify_geometricity
from zeitgeist.io import (
    group_exists,
    load_feature_properties,
    load_patch_clusters,
    resolve_analysis_path,
    upsert_properties_columns,
)
from zeitgeist.io.corpus_scan import SeriesHit
from zeitgeist.io.shards import part_paths

D_SAE = 8
N_TOKENS = 4
PATCH_SIZE = 4
SIGNAL_LEN = N_TOKENS * PATCH_SIZE
ACTIVATION_KEY = "encoder_block_2"

# Features 0-2 cluster; 3 has too few patches; 4 has plenty of hits but is marked dead in
# /properties (the frequent-only skip must believe /properties, not the index); 5-7 never fired.
CLUSTERED = (0, 1, 2)
TOO_FEW = 3
INDEXED_BUT_DEAD = 4
HITS_PER_FEATURE = {0: 20, 1: 20, 2: 20, TOO_FEW: 2, INDEXED_BUT_DEAD: 20}
MIN_PATCHES = 5

# One worker unless a test says otherwise: same code path, no spawn, and monkeypatchable.
ARGS = ["--patch-size", str(PATCH_SIZE), "--min-patches", str(MIN_PATCHES), "--workers", "1"]


def _series_signals(n_series: int) -> np.ndarray:
    """`(n_series, 1, SIGNAL_LEN)` signals alternating between a ramp and a V shape."""
    rng = np.random.default_rng(0)
    ramp = np.linspace(-1.0, 1.0, SIGNAL_LEN)
    vee = np.abs(np.linspace(-1.0, 1.0, SIGNAL_LEN))
    signals = np.stack(
        [(ramp if i % 2 == 0 else vee) + 0.05 * rng.standard_normal(SIGNAL_LEN) for i in range(n_series)]
    )
    return signals[:, None, :].astype(np.float32)


def _build_fixture(sae_path: Path, corpus_path: Path) -> None:
    """A tiny corpus plus a firing index over it, deterministic across calls."""
    n_series = max(HITS_PER_FEATURE.values())
    if not corpus_path.exists():
        with h5py.File(corpus_path, "w") as file:
            file.create_dataset(ACTIVATION_KEY, data=np.zeros((n_series, N_TOKENS + 2, 2), dtype=np.float32))
            file.create_dataset("model_input", data=_series_signals(n_series))

    hits_by_feature: dict[int, list[SeriesHit]] = {}
    for feature_id, n_hits in HITS_PER_FEATURE.items():
        hits = []
        for series_id in range(n_hits):
            token_activation = np.zeros(N_TOKENS, dtype=np.float32)
            token_activation[0] = 1.0 + 0.1 * series_id
            hits.append(series_hit(series_id, token_activation))
        hits_by_feature[feature_id] = hits

    # firing_rate = firing_count / finite_tokens; frequency_class is derived from firing_count on
    # read (see zeitgeist.frequency), so contradicting the index for one feature means giving it a
    # firing_count of 0 despite the stored hits -- the frequent-latent filter must believe
    # /properties' counts, not the index.
    finite_tokens = 1000
    fired_tokens = np.zeros(D_SAE, dtype=np.int64)
    fired_tokens[list(HITS_PER_FEATURE)] = int(0.1 * finite_tokens)
    fired_tokens[INDEXED_BUT_DEAD] = 0
    totals = totals_from_counts(fired_tokens, finite_tokens=finite_tokens, finite_series=n_series)
    sae_path.mkdir(parents=True, exist_ok=True)
    save_index(
        sae_path,
        hits_by_feature,
        totals,
        hdf5_path=corpus_path,
        activation_key=ACTIVATION_KEY,
        target_examples=max(HITS_PER_FEATURE.values()),
        n_tokens=N_TOKENS,
    )


def _analysis_state(sae_path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict, dict]:
    """The stage's whole output as plain data: cluster columns, shapes, attrs, properties."""
    table, shapes, attrs = load_patch_clusters(sae_path)
    properties = load_feature_properties(sae_path)
    return (
        {name: table[name].to_numpy() for name in table.columns},
        shapes,
        # Timestamps differ between two builds of the same fixture -- the group's own, and the
        # firing index's it records as an input identity -- without the content differing.
        {key: value for key, value in attrs.items() if key not in ("built_at", "firing_index_built_at")},
        {name: properties[name].to_numpy() for name in properties.columns if name.startswith("geometricity_")},
    )


@contextmanager
def _crash_after(n_features: int) -> Iterator[None]:
    """Make the stage checkpoint every feature, then die once `n_features` have clustered.

    Only patches this process, so the run it wraps must be a `--workers 1` one — which the
    stage runs in-process. A spawned worker would import a fresh, unpatched module.
    """
    real_analyze = geometricity.analyze_feature_geometricity
    calls = 0

    def flaky(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls > n_features:
            raise KeyboardInterrupt("simulated crash")
        return real_analyze(*args, **kwargs)

    with (
        mock.patch.object(geometricity, "analyze_feature_geometricity", flaky),
        mock.patch.object(geometricity, "CHECKPOINT_EVERY", 1),
    ):
        yield


class GeometricityDefaultsTest(unittest.TestCase):
    """The stage's flag defaults *are* the shipping configuration, not a copy of it.

    `zeitgeist.clustering.patches` writes the clustering knobs down once and
    `zeitgeist.features.geometricity` the classification threshold; a literal repeated in the
    parser is what lets the pipeline quietly run something the sweep never looked at.
    """

    def test_clustering_flag_defaults_come_from_patch_clustering(self) -> None:
        args = parse_cli(measure_geometricity.command, "--sae-path", "unused")

        self.assertEqual(args.max_shift, DEFAULT_MAX_SHIFT)
        self.assertEqual(args.min_cluster_fraction, DEFAULT_MIN_CLUSTER_FRACTION)
        self.assertEqual(args.linkage_method, DEFAULT_LINKAGE_METHOD)
        self.assertEqual(args.distance_threshold_factor, DEFAULT_DISTANCE_THRESHOLD_FACTOR)

    def test_both_classification_thresholds_default_to_the_one_dominance_threshold(self) -> None:
        args = parse_cli(measure_geometricity.command, "--sae-path", "unused")

        self.assertEqual(args.mono_threshold, DOMINANCE_THRESHOLD)
        self.assertEqual(args.duo_threshold, DOMINANCE_THRESHOLD)

    def test_the_classification_thresholds_are_the_only_ones_the_stage_passes_on(self) -> None:
        # The rule takes exactly two numbers now; a stale third would be a TypeError at the
        # point where a whole SAE has already been clustered.
        args = parse_cli(measure_geometricity.command, "--sae-path", "unused")
        config = measure_geometricity._config(vars(args), PATCH_SIZE)
        classify_kwargs, attrs = config.classify_kwargs, config.run_parameters(D_SAE)

        self.assertEqual(classify_kwargs, {"mono_threshold": DOMINANCE_THRESHOLD, "duo_threshold": DOMINANCE_THRESHOLD})
        # The pipeline never runs the MAD outlier test, so it is neither a knob nor a stored attr.
        self.assertNotIn("outlier_mad_multiplier", attrs)
        # ... and they really are the rule's arguments: 0.8 of the patches in the top two.
        self.assertEqual(classify_geometricity((0.4, 0.4), **classify_kwargs), "duo")
        self.assertEqual(classify_geometricity((0.4, 0.2, 0.2), **classify_kwargs), "poly")

    def test_the_stored_parameters_are_every_config_field(self) -> None:
        """`run_parameters` is derived from the dataclass, so a new knob cannot miss the staleness
        check; the thresholds sit outside `clustering_parameters`, since they never touch a row."""
        config = geometricity.GeometricityConfig(patch_size=PATCH_SIZE)
        names = {f.name for f in fields(config)}
        clustering = config.clustering_parameters()

        self.assertEqual(set(config.run_parameters(D_SAE)), names | {"metric", "n_features"})
        self.assertEqual(set(clustering), names - set(config.classify_kwargs) | {"metric"})
        self.assertEqual(clustering["metric"], "shift")


class GeometricityStageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # A clean single-worker run over its own copy of the fixture: the answer everything else
        # must reproduce, whatever the worker count or how often the run was interrupted. Computed
        # once for the whole class since each run costs a real stage pass; nothing below mutates
        # this directory, only reads from it.
        cls._reference_tmp = tempfile.TemporaryDirectory()
        root = Path(cls._reference_tmp.name)
        reference_sae = root / "reference"
        _build_fixture(reference_sae, root / "corpus.h5")
        measure_geometricity.main(["--sae-path", str(reference_sae), *ARGS])
        cls._reference_result = _analysis_state(reference_sae)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._reference_tmp.cleanup()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.corpus = self.tmp / "corpus.h5"
        self.sae = self.tmp / "sae"
        _build_fixture(self.sae, self.corpus)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _reference_state(self) -> tuple[dict, dict, dict, dict]:
        return type(self)._reference_result

    def _crash_two_features(self) -> None:
        with _crash_after(2), self.assertRaises(KeyboardInterrupt):
            measure_geometricity.main(["--sae-path", str(self.sae), *ARGS])

    def _assert_state_equals(self, actual: tuple[dict, ...], expected: tuple[dict, ...]) -> None:
        for actual_part, expected_part in zip(actual, expected, strict=True):
            self.assertEqual(list(actual_part), list(expected_part))
            for name, expected_value in expected_part.items():
                if isinstance(expected_value, np.ndarray):
                    np.testing.assert_array_equal(actual_part[name], expected_value, err_msg=name)
                else:
                    self.assertEqual(actual_part[name], expected_value, msg=name)

    def _parts_path(self) -> Path:
        analysis = resolve_analysis_path(self.sae)
        return analysis.with_name(analysis.name + ".geometricity.parts")

    def _parts_feature_ids(self) -> list[int]:
        """Every feature a crashed run left checkpointed in its shard files."""
        return [
            result.feature_id for path in part_paths(self._parts_path()) for result in geometricity._load_part(path, {})
        ]

    def test_round_trip_through_patch_clusters(self) -> None:
        measure_geometricity.main(["--sae-path", str(self.sae), *ARGS])

        table, shapes, attrs = load_patch_clusters(self.sae)
        properties = load_feature_properties(self.sae)

        # Only the clustered features leave rows; status lives in /properties, not here.
        self.assertEqual(sorted(set(table["feature_ids"])), list(CLUSTERED))
        self.assertEqual(list(properties["geometricity_status"]), ["ok"] * 3 + ["too_few_patches"] + ["dead"] * 4)
        self.assertEqual(list(table["feature_ids"]), sorted(table["feature_ids"]))

        for feature_id in CLUSTERED:
            rows = table[table["feature_ids"] == feature_id]
            self.assertEqual(list(rows["rank"]), list(range(len(rows))))
            self.assertAlmostEqual(float(rows["fraction"].sum()), 1.0, places=5)
            self.assertEqual(int(rows["n_patches"].sum()), int(properties["geometricity_n_patches"][feature_id]))
            # /properties agrees with the table on how many real (non-"diverse") clusters.
            n_real = int((rows["cluster"] != "diverse").sum())
            self.assertGreaterEqual(n_real, 1)
            self.assertEqual(n_real, int(properties["geometricity_n_clusters"][feature_id]))
            self.assertAlmostEqual(
                float(properties["geometricity_top1_frac"][feature_id]), float(rows["fraction"].iloc[0]), places=5
            )

        for key in ("medoids", "envelope_lo", "envelope_hi"):
            self.assertEqual(shapes[key].shape, (len(table), PATCH_SIZE))
            self.assertTrue(np.isfinite(shapes[key]).all())
        self.assertTrue((shapes["envelope_lo"] <= shapes["envelope_hi"]).all())

        self.assertEqual(attrs["metric"], "shift")
        self.assertEqual(attrs["patch_size"], PATCH_SIZE)
        self.assertEqual(attrs["min_patches"], MIN_PATCHES)
        self.assertEqual(attrs["n_features"], D_SAE)

        # A feature that never reached clustering still records how far it got, and keeps the
        # "unmeasured" sentinels for everything the clustering would have produced.
        self.assertEqual(int(properties["geometricity_n_patches"][TOO_FEW]), HITS_PER_FEATURE[TOO_FEW])
        self.assertEqual(list(properties["geometricity_n_clusters"][TOO_FEW:]), [-1] * 5)
        self.assertTrue(np.isnan(properties["geometricity_top1_frac"].to_numpy()[TOO_FEW:]).all())

    def test_dead_features_are_skipped_without_reading_the_corpus(self) -> None:
        # Feature 4 has 20 indexed hits, so anything that actually looked at the corpus would
        # cluster it; the frequent-latent filter must skip it on /properties/frequency_class alone.
        self.corpus.unlink()
        with self.assertRaises(FileNotFoundError):  # ... which the genuinely frequent features need.
            measure_geometricity.main(["--sae-path", str(self.sae), *ARGS])

        measure_geometricity.main(["--sae-path", str(self.sae), "--feature-ids", "4,5,6,7", *ARGS])
        properties = load_feature_properties(self.sae)
        self.assertEqual(list(properties["geometricity_status"][INDEXED_BUT_DEAD:]), ["dead"] * 4)
        self.assertEqual(list(properties["geometricity_status"][:INDEXED_BUT_DEAD]), [""] * 4)
        # Nothing clustered, so the group is written empty rather than left stale or missing.
        self.assertEqual(len(load_patch_clusters(self.sae)[0]), 0)

    def test_interrupted_run_resumes_into_the_same_file(self) -> None:
        expected = self._reference_state()

        self._crash_two_features()

        # Nothing reached the HDF5 file: while a worker holds it open read-only the parent
        # cannot write it, so a crashed run's progress lives in the parts directory instead.
        # /properties has no verdict either, so the stage-level skip guard stays silent.
        self.assertFalse(group_exists(self.sae, "patch_clusters"))
        self.assertNotIn("geometricity_status", load_feature_properties(self.sae).columns)
        self.assertEqual(sorted(self._parts_feature_ids()), [0, 1])

        measure_geometricity.main(["--sae-path", str(self.sae), *ARGS])
        self._assert_state_equals(_analysis_state(self.sae), expected)
        self.assertFalse(self._parts_path().exists())  # cleaned up once the run succeeds

    def test_resume_ignores_rows_clustered_with_other_parameters(self) -> None:
        self._crash_two_features()

        # Same partial file, but this run wants a cluster-share floor no cluster can meet (over
        # 100% of a feature's own patches), so its rows are incompatible with the stored ones and
        # must all be recomputed.
        measure_geometricity.main(["--sae-path", str(self.sae), "--min-cluster-fraction", "1.1", *ARGS])
        table, _shapes, attrs = load_patch_clusters(self.sae)

        self.assertAlmostEqual(attrs["min_cluster_fraction"], 1.1)
        self.assertEqual(sorted(set(table["feature_ids"])), list(CLUSTERED))
        self.assertEqual(set(table["cluster"]), {"diverse"})
        self.assertEqual(
            list(load_feature_properties(self.sae)["geometricity_n_clusters"][: len(CLUSTERED)]), [0, 0, 0]
        )

    def test_results_do_not_depend_on_the_worker_count(self) -> None:
        # Four live features over four shards: every worker gets one, so completion order is
        # maximally free to differ from feature order. The output must not notice.
        expected = self._reference_state()

        measure_geometricity.main(["--sae-path", str(self.sae), *ARGS, "--workers", "4"])

        self._assert_state_equals(_analysis_state(self.sae), expected)

    def test_the_default_worker_count_leaves_the_machine_half_free(self) -> None:
        # These are shared boxes: the default must never be the full core count.
        self.assertGreaterEqual(jobs.default_workers(), 1)
        self.assertLessEqual(jobs.default_workers(), max(1, (os.cpu_count() or 1) // 2))

    def test_rerun_is_a_no_op_and_force_rebuilds(self) -> None:
        measure_geometricity.main(["--sae-path", str(self.sae), *ARGS])
        table, shapes, _attrs, _properties = _analysis_state(self.sae)

        # A bare re-run short-circuits on the /properties columns — even with no corpus left.
        shutil.copy(self.corpus, self.tmp / "corpus.bak")
        self.corpus.unlink()
        measure_geometricity.main(["--sae-path", str(self.sae), *ARGS])
        np.testing.assert_array_equal(_analysis_state(self.sae)[0]["feature_ids"], table["feature_ids"])

        # --force ignores both the columns and the resumable rows, and reproduces the table.
        shutil.copy(self.tmp / "corpus.bak", self.corpus)
        measure_geometricity.main(["--sae-path", str(self.sae), "--force", *ARGS])
        forced_table, forced_shapes, _attrs, _properties = _analysis_state(self.sae)
        for name, expected in table.items():
            np.testing.assert_array_equal(forced_table[name], expected, err_msg=name)
        for name, expected in shapes.items():
            np.testing.assert_array_equal(forced_shapes[name], expected, err_msg=name)

    def test_a_bug_inside_extraction_is_raised_not_recorded_as_dead(self) -> None:
        """Regression: any `KeyError` raised while extracting used to be persisted as
        `status="dead"`. Membership in the firing index is now checked explicitly, so only a
        feature the index lacks is "dead", and a bug fails the run instead of becoming a verdict."""
        never_fired = D_SAE - 1
        with mock.patch.object(PatchSource, "patches_for", side_effect=KeyError("a bug")) as patches_for:
            self.assertEqual(geometricity.analyze_feature_geometricity(self.sae, never_fired).status, "dead")
            patches_for.assert_not_called()
            with self.assertRaisesRegex(KeyError, "a bug"):
                geometricity.analyze_feature_geometricity(self.sae, CLUSTERED[0])

    def test_a_rebuilt_firing_index_makes_the_stored_verdicts_stale(self) -> None:
        """Regression: the staleness check compared only the clustering knobs, so a standalone
        re-run after `build-index --force` kept rows sliced out of the old index. A group that
        predates the identity attrs is accepted once (no wholesale recluster) and stamped."""
        self.assertTrue(measure_geometricity.main(["--sae-path", str(self.sae), *ARGS]))
        stored = load_patch_clusters(self.sae)[2]
        self.assertTrue(stored["firing_index_built_at"])
        self.assertFalse(measure_geometricity.main(["--sae-path", str(self.sae), *ARGS]))

        # A group written before the identity was recorded: taken at its word, nothing reclustered,
        # and stamped with the identity it was just accepted under.
        with h5py.File(resolve_analysis_path(self.sae), "a") as file:
            for key in ("firing_index_built_at", "sae_cfg_sha256"):
                del file["patch_clusters"].attrs[key]
        self.assertFalse(measure_geometricity.main(["--sae-path", str(self.sae), *ARGS]))
        restamped = load_patch_clusters(self.sae)[2]
        for key in ("firing_index_built_at", "sae_cfg_sha256"):
            self.assertEqual(restamped[key], stored[key], msg=key)

        # What `build-index --force` leaves behind: the same index group, freshly built.
        with h5py.File(resolve_analysis_path(self.sae), "a") as file:
            file["firing_index"].attrs["built_at"] = "a later rebuild"
        with self.assertLogs(geometricity.logger, level="INFO") as logs:
            self.assertTrue(measure_geometricity.main(["--sae-path", str(self.sae), *ARGS]))
        self.assertTrue(any("firing_index_built_at" in line for line in logs.output))
        self.assertEqual(load_patch_clusters(self.sae)[2]["firing_index_built_at"], "a later rebuild")


# --- the stage's skip guard -----------------------------------------------------------------


def _geometricity_fixture(sae: Path, argv: list[str], *, n_features: int) -> None:
    """A finished geometricity run: the /properties columns plus the /patch_clusters it came from.

    The cluster rows themselves are empty -- what the guard reads is the group's attrs, which
    record the parameters the (here, fictional) run used.
    """
    upsert_properties_columns(
        sae,
        {
            "geometricity_label": np.array(["mono"] * D_SAE, dtype=object),
            "geometricity_status": np.array(["ok"] * D_SAE, dtype=object),
        },
    )
    args = parse_cli(measure_geometricity.command, "--sae-path", str(sae), *argv)
    # main() fills an unset --patch-size from the model the checkpoint records before recording
    # the run parameters; these fixtures' cfg.json says Chronos-2.
    if args.patch_size is None:
        args.patch_size = DEFAULT_PATCH_SIZE
    attrs = measure_geometricity._config(vars(args), args.patch_size).run_parameters(n_features)
    patch_size = int(args.patch_size)
    write_patch_clusters(
        sae,
        feature_ids=np.zeros(0, dtype=np.int64),
        clusters=[],
        patch_size=patch_size,
        envelope_lo=np.zeros((0, patch_size)),
        envelope_hi=np.zeros((0, patch_size)),
        attrs=attrs,
    )


@pytest.mark.parametrize(
    "changed",
    [
        ["--patch-size", "8"],
        ["--distance-threshold-factor", "0.5"],
        ["--linkage-method", "complete"],
        ["--min-cluster-fraction", "0.09"],
        ["--mono-threshold", "0.8"],
        ["--duo-threshold", "0.6"],
    ],
    ids=lambda flags: flags[0].lstrip("-"),
)
def test_geometricity_rebuilds_when_a_parameter_changes(tmp_sae: Path, changed: list[str]) -> None:
    """Changing the knob you were trying to vary must not silently keep the old verdicts.

    Every value above has to differ from that flag's *default* -- the fixture is built from the
    defaults, so a value that drifted into agreeing with one would leave the case asserting
    nothing while still passing. The defaults themselves are pinned to the library constants by
    ``GeometricityDefaultsTest`` above.
    """
    _geometricity_fixture(tmp_sae, ["--max-features", "4"], n_features=4)

    # Reaching the firing index (which these fixtures never build) is the proof that the
    # guard let this run past; a guard that wrongly fired would return False instead.
    with pytest.raises(FileNotFoundError):
        measure_geometricity.main(["--sae-path", str(tmp_sae), "--max-features", "4", "--workers", "1", *changed])


def test_geometricity_rebuilds_when_the_scope_widens(tmp_sae: Path) -> None:
    """A capped first run must not permanently block the whole-SAE run that follows it."""
    _geometricity_fixture(tmp_sae, ["--max-features", "4"], n_features=4)

    with pytest.raises(FileNotFoundError):
        measure_geometricity.main(["--sae-path", str(tmp_sae), "--max-features", str(D_SAE), "--workers", "1"])
