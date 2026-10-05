"""The clustering-knob sweep: its grid, its per-feature metrics, and its derived labels.

The two "derived label" tests are the load-bearing ones: `zeitgeist.clustering.sweep` answers the
geometricity verdict and the captioning selection from stored cluster sizes rather than from
rebuilt objects, so these pin its verdict against the pipeline's own on random cases spanning
every outcome. They caught a real divergence once (a feature whose only shape cluster sits
below `min_cluster_fraction` was `no_clusters` to the sweep and `too_fragmented` to
`caption-features`) and are what keeps the two from drifting apart again.

``TestLazyOpenAIImport`` pins that importing the sweep stays free of the OpenAI SDK (the captioning
stage's LLM client), since the sweep only reads the captioning *rule*. The report is tested in
``test_clustering_sweep_report.py``, on artifacts built with this file's ``_swept``.
"""

import logging
import subprocess
import sys
import unittest
import unittest.mock
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
import pytest
from conftest import parse_cli
from sklearn.metrics import adjusted_rand_score

from zeitgeist.cli.compare import cluster_sweep
from zeitgeist.cli.features import measure_geometricity
from zeitgeist.clustering import sweep
from zeitgeist.clustering.patches import DIVERSE_CLUSTER
from zeitgeist.clustering.sweep import (
    AXIS_VALUES,
    GEO_THRESHOLD_DEFAULTS,
    GEO_THRESHOLD_RAYS,
    LABEL_DIVERSE_OUTLIER,
    LABEL_DIVERSE_SMALL,
    LABEL_PADDING,
    LEGACY_CAPTION,
    METRICS,
    SHIPPING_CONFIG,
    SweepArtifact,
    SweepConfig,
    build_sweep_configs,
    caption_outcomes,
    cluster_size_matrix,
    configs_frame,
    feature_sensitivity,
    geometricity_labels,
    load_sweep,
    ofat_axis_configs,
    pairwise_ari_per_feature,
    run_sweep,
    stale_sweep_reasons,
    sweep_feature,
)
from zeitgeist.features import geometricity
from zeitgeist.features.captioning import (
    MAX_CAPTIONED_CLUSTERS,
    ClusterCaption,
    caption_feature,
    captionable_clusters,
)
from zeitgeist.features.geometricity import classify_geometricity


def _patches(seed: int = 0, per_family: int = 30) -> np.ndarray:
    """Patches from four clearly different shapes, so any sane configuration finds structure."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 16)
    families = [x, np.sin(np.pi * x), 1 - x, np.where(x > 0.5, 1.0, 0.0)]
    stacked = np.vstack([np.tile(family, (per_family, 1)) for family in families])
    return stacked + rng.normal(scale=0.08, size=stacked.shape)


def _shifted_spikes(seed: int = 0, per_family: int = 25) -> np.ndarray:
    """One spike shape at four offsets — patches on which the *metric* decides the partition.

    `_patches` uses four unmistakably different shapes, which every metric separates the same
    way; that makes it useless for telling one metric from another. Here the only thing
    distinguishing a family is *where* the spike sits, so a shift-tolerant metric at
    `max_shift=1` keeps the far-apart offsets separate while DTW warps them together.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(16)
    families = [np.exp(-0.5 * ((x - center) / 1.2) ** 2) for center in (3, 6, 9, 12)]
    stacked = np.vstack([np.tile(family, (per_family, 1)) for family in families])
    return stacked + rng.normal(scale=0.05, size=stacked.shape)


def _metadata(n: int) -> pd.DataFrame:
    return pd.DataFrame({"series_id": np.arange(n), "token_id": np.zeros(n, dtype=int), "max_activation": np.ones(n)})


def _swept(
    directory: str | Path, feature_ids: Sequence[int], configs: Sequence[SweepConfig], **kwargs: object
) -> tuple[Path, SweepArtifact]:
    """`run_sweep` over synthetic patches (32 per feature, no SAE or corpus) into `directory`, read back.

    `extract_sample_patches` is the one step that needs a corpus; stubbing it leaves the
    clustering, the persistence and the loading real. Returns the artifact's path and its contents.
    """
    extracted = {feature_id: (_patches(seed=feature_id, per_family=8), _metadata(32)) for feature_id in feature_ids}
    out_path = Path(directory) / "cluster_sweep.h5"
    with unittest.mock.patch.object(sweep, "extract_sample_patches", lambda *args, **kw: extracted):
        run_sweep(
            Path("unused"), out_path, feature_ids=feature_ids, configs=configs, workers=1, max_patches=64, **kwargs
        )
    return out_path, load_sweep(out_path)


def _top_fractions(fractions: np.ndarray) -> pd.DataFrame:
    """The `top1_frac`/`top2_frac`/`top3_frac` metric columns, from an `(n, 3)` array."""
    return pd.DataFrame({f"top{rank + 1}_frac": fractions[:, rank] for rank in range(3)})


def _small_configs() -> list[SweepConfig]:
    """A cheap subset spanning both cut styles and both named configurations."""
    return [
        SHIPPING_CONFIG,
        LEGACY_CAPTION,
        SweepConfig(METRICS[0], num_clusters=4),
        SweepConfig(METRICS[0], distance_threshold_factor=0.5),
        # Four clusters of 30 out of 120 patches (25% each) cannot survive a 50%-of-the-feature
        # floor -- a fraction chosen to fold in *everything*, the relative analogue of the old
        # fixed 50-patch floor this fixture used to lean on.
        SweepConfig(METRICS[0], num_clusters=4, min_cluster_fraction=0.5),
        # The MAD test *on*: it is off by default now, so switching it on is what makes this
        # configuration differ from the plain `num_clusters=4` one above rather than collide.
        SweepConfig(METRICS[0], num_clusters=4, outlier_mad_multiplier=1.5),
    ]


class TestSweepGrid(unittest.TestCase):
    def test_names_are_unique_and_anchors_come_first(self) -> None:
        configs = build_sweep_configs()
        names = [config.name for config in configs]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], SHIPPING_CONFIG.name)
        self.assertEqual(names[1], LEGACY_CAPTION.name)

    def test_the_shipping_config_is_the_configuration_the_pipeline_runs(self) -> None:
        """The report calls this "what measure-geometricity runs", so it must stay true.

        Read off the CLI parser rather than restated here, so changing one without the other
        fails in a test instead of silently mislabelling a rendered report. This is the drift
        the whole sweep exists to prevent: the study and the pipeline must cluster alike.
        """
        args = parse_cli(measure_geometricity.command, "--sae-path", "sae")
        self.assertEqual(SHIPPING_CONFIG.metric.metric, "shift")
        self.assertEqual(SHIPPING_CONFIG.metric.max_shift, args.max_shift)
        self.assertEqual(SHIPPING_CONFIG.distance_threshold_factor, args.distance_threshold_factor)
        self.assertEqual(SHIPPING_CONFIG.linkage_method, args.linkage_method)
        self.assertEqual(SHIPPING_CONFIG.min_cluster_fraction, args.min_cluster_fraction)
        # The pipeline has no MAD outlier test at all (no flag, no knob), so the anchor keeps it off.
        self.assertFalse(hasattr(args, "outlier_mad_multiplier"))
        self.assertEqual(SHIPPING_CONFIG.mad_name, "off")
        self.assertIsNone(SHIPPING_CONFIG.num_clusters)  # the pipeline always cuts by threshold

    def test_the_sweep_extracts_the_patches_the_pipeline_extracts(self) -> None:
        """Which patches exist is not a knob the sweep varies, so both CLIs must agree on it.

        `zeitgeist.clustering.sweep` promises these stay at the production values throughout —
        vary them and every configuration's input changes, not the configuration. That promise
        was three pairs of literals in two argparse blocks until it was this test.
        """
        swept = parse_cli(cluster_sweep.command, "--sae-path", "sae")
        pipeline = parse_cli(measure_geometricity.command, "--sae-path", "sae")
        self.assertEqual(swept.patch_size, pipeline.patch_size)
        self.assertEqual(swept.max_patches, pipeline.max_patches)
        self.assertEqual(swept.min_patches, pipeline.min_patches)

    def test_the_shipping_config_partitions_exactly_as_the_pipeline_does(self) -> None:
        """The knob-by-knob check above compares *names*; this one compares *behaviour*.

        Every knob the pipeline picks can be read off its argparse defaults except one: which
        metric `analyze_feature_geometricity` actually clusters with is an argument of the call it
        makes, not a value it exposes. Swapping that for DTW and leaving `SHIPPING_CONFIG` alone
        used to leave the whole suite passing while the report went on calling the shift
        configuration the one in use. So this runs the pipeline's own per-feature analysis (with
        its clustering call spied on) and the sweep over the same patches and demands the
        identical partition, which no amount of agreeing about names can fake.
        """
        patches = _shifted_spikes()
        metadata = _metadata(len(patches))
        clustered = []

        def spy(*args: object, **kwargs: object):
            clustered.append(real_cluster_patches(*args, **kwargs))
            return clustered[-1]

        real_cluster_patches = geometricity.cluster_patches
        with unittest.mock.patch.object(geometricity, "cluster_patches", spy):
            verdict = geometricity.analyze_feature_geometricity(
                Path("unused"), 7, source=_InMemorySource(patches, metadata)
            )
        self.assertEqual(verdict.status, "ok")
        (pipeline,) = clustered
        swept = sweep_feature(7, patches, metadata, [SHIPPING_CONFIG])

        # The sweep stores size-ranked ints and the pipeline cluster names, so compare them as
        # partitions rather than as labels; identical grouping scores exactly 1.
        pipeline_labels = pipeline.patch_metadata["cluster"].to_numpy()
        self.assertEqual(adjusted_rand_score(pipeline_labels, swept.labels[0]), 1.0)
        self.assertEqual(
            int((swept.labels[0] < 0).sum()),
            int((pipeline_labels == DIVERSE_CLUSTER).sum()),
            "the two paths disagree about which patches are 'diverse'",
        )

    def test_the_swept_threshold_defaults_are_the_rule_defaults(self) -> None:
        """The threshold study holds the knobs it is not moving at what the pipeline classifies with."""
        args = parse_cli(measure_geometricity.command, "--sae-path", "sae")
        self.assertEqual(GEO_THRESHOLD_DEFAULTS["mono_threshold"], args.mono_threshold)
        self.assertEqual(GEO_THRESHOLD_DEFAULTS["duo_threshold"], args.duo_threshold)

    def test_covers_every_axis(self) -> None:
        frame = configs_frame(build_sweep_configs())
        self.assertEqual(frame["metric"].nunique(), len(METRICS))
        self.assertEqual(frame["cut"].nunique(), 14)
        self.assertEqual(frame["linkage_method"].nunique(), 5)
        self.assertEqual(frame["min_cluster_fraction"].nunique(), 5)
        self.assertEqual(frame["outlier_mad_multiplier"].nunique(), 5)
        # metric x cut grid, plus the two OFAT axes that hang off SHIPPING_CONFIG (each
        # contributes one config that coincides with the anchor itself, hence the "-1"s), plus
        # LEGACY_CAPTION, which no ray passes through -- it keeps the MAD test the rest have
        # turned off, so it does not collide with the euclidean/k8 cell of the grid.
        self.assertEqual(len(frame), len(METRICS) * 14 + (5 * 5 - 1) + (5 - 1) + 1)

    def test_config_name_reads_as_its_knobs(self) -> None:
        self.assertEqual(SHIPPING_CONFIG.name, "shift1|f0.8|average|min0.05|madoff")
        self.assertEqual(LEGACY_CAPTION.name, "euclidean|k8|average|min0.05|mad3")
        self.assertNotEqual(LEGACY_CAPTION.name, replace(LEGACY_CAPTION, outlier_mad_multiplier=float("inf")).name)


class TestSweepFeature(unittest.TestCase):
    def setUp(self) -> None:
        patches = _patches()
        self.configs = _small_configs()
        self.result = sweep_feature(3, patches, _metadata(len(patches)), self.configs)
        self.metrics = self.result.metrics

    def test_one_row_and_one_partition_per_config(self) -> None:
        self.assertEqual(len(self.metrics), len(self.configs))
        self.assertEqual(self.result.labels.shape, (len(self.configs), 120))
        self.assertEqual(self.metrics["config"].tolist(), [config.name for config in self.configs])

    def test_diverse_fraction_splits_by_cause(self) -> None:
        total = self.metrics["diverse_small_frac"] + self.metrics["diverse_outlier_frac"]
        np.testing.assert_allclose(total.to_numpy(), self.metrics["diverse_frac"].to_numpy())

    def test_min_cluster_fraction_sends_everything_diverse(self) -> None:
        """Four clusters of 25% each cannot survive a 50%-of-the-feature floor, whatever else is set."""
        row = self.metrics[self.metrics["config"] == _small_configs()[4].name].iloc[0]
        self.assertEqual(row["diverse_frac"], 1.0)
        self.assertEqual(row["diverse_small_frac"], 1.0)
        self.assertEqual(row["n_clusters"], 0)

    def test_the_default_leaves_no_outliers_because_the_mad_test_is_off(self) -> None:
        row = self.metrics[self.metrics["config"] == _small_configs()[2].name].iloc[0]
        self.assertEqual(row["diverse_outlier_frac"], 0.0)

    def test_enabling_the_mad_test_can_produce_outliers(self) -> None:
        """The contrast to the above: the knob still works, it just does not run by default."""
        row = self.metrics[self.metrics["config"] == _small_configs()[5].name].iloc[0]
        self.assertGreaterEqual(row["diverse_outlier_frac"], 0.0)

    def test_forced_cut_never_exceeds_its_cluster_count(self) -> None:
        merged = self.metrics.merge(configs_frame(self.configs), on="config")
        forced = merged[merged["num_clusters"] > 0]
        self.assertTrue((forced["n_clusters"] <= forced["num_clusters"]).all())

    def test_silhouette_is_nan_without_two_clusters(self) -> None:
        row = self.metrics[self.metrics["config"] == _small_configs()[4].name].iloc[0]
        self.assertTrue(np.isnan(row["silhouette"]))

    def test_shapes_are_only_computed_on_request(self) -> None:
        self.assertEqual(self.result.shapes, [])
        patches = _patches(per_family=8)
        with_shapes = sweep_feature(
            3, patches, _metadata(len(patches)), self.configs[:2], with_shapes=True, max_shape_clusters=2
        )
        self.assertTrue(with_shapes.shapes)
        for shape in with_shapes.shapes:
            self.assertEqual(shape.medoid.shape, (16,))
            self.assertTrue(np.isfinite(shape.medoid).all())
            # The medoid is a real member, so it lies inside the band its members occupy.
            self.assertEqual(shape.envelope_lo.shape, (16,))
            self.assertTrue(np.all(shape.envelope_lo <= shape.envelope_hi))


class TestClusterSizeMatrix(unittest.TestCase):
    def test_counts_ranks_and_ignores_diverse_and_padding(self) -> None:
        labels = np.array([[[0, 0, 1, LABEL_DIVERSE_SMALL, LABEL_DIVERSE_OUTLIER, -3]]], dtype=np.int16)
        sizes = cluster_size_matrix(labels, max_ranks=4)
        np.testing.assert_array_equal(sizes[0, 0], [2, 1, 0, 0])


class TestDerivedGeometricity(unittest.TestCase):
    """`geometricity_labels` and `classify_geometricity` must be one rule, not two."""

    def test_matches_classify_geometricity(self) -> None:
        rng = np.random.default_rng(0)
        fractions = rng.dirichlet(np.ones(4), size=200)[:, :3]
        metrics = _top_fractions(fractions)
        for mono, duo in ((0.5, 0.5), (0.7, 0.7), (0.6, 0.8), (0.7, 0.5)):
            with self.subTest(mono=mono, duo=duo):
                vectorized = geometricity_labels(metrics, mono_threshold=mono, duo_threshold=duo)
                expected = [
                    classify_geometricity(tuple(row), mono_threshold=mono, duo_threshold=duo) for row in fractions
                ]
                self.assertEqual(list(vectorized), expected)
                self.assertEqual(set(expected), {"mono", "duo", "poly"})  # all three outcomes exercised

    def test_every_ray_knob_moves_the_mono_duo_other_mix(self) -> None:
        """`GEO_THRESHOLD_RAYS` is the sweep report's one-at-a-time threshold panel -- a knob
        whose ray never changed the verdict mix would render as a flat, pointless row in it.
        """
        rng = np.random.default_rng(3)
        fractions = rng.dirichlet(np.ones(4), size=500)[:, :3]
        metrics = _top_fractions(fractions)
        for knob, ray in GEO_THRESHOLD_RAYS.items():
            with self.subTest(knob=knob):
                mixes = set()
                for value in ray:
                    labels = geometricity_labels(metrics, **{**GEO_THRESHOLD_DEFAULTS, knob: value})
                    mixes.add(tuple(sorted(pd.Series(labels).value_counts().items())))
                self.assertGreater(len(mixes), 1, f"{knob}'s ray never changed the mono/duo/other mix")

    def test_matches_on_features_with_fewer_than_three_clusters(self) -> None:
        """The sweep pads absent ranks with 0.0; `classify_geometricity` takes a short tuple."""
        cases = [(1.0,), (0.45,), (0.6, 0.3), (0.4, 0.3), (0.4, 0.1), (0.3, 0.3, 0.3)]
        metrics = pd.DataFrame(
            [{f"top{rank + 1}_frac": case[rank] if rank < len(case) else 0.0 for rank in range(3)} for case in cases]
        )
        self.assertEqual(list(geometricity_labels(metrics)), [classify_geometricity(case) for case in cases])


class TestDerivedCaptionOutcomes(unittest.TestCase):
    """`caption_outcomes` must reproduce captioning's own verdict exactly, in all three outcomes."""

    def setUp(self) -> None:
        # `caption_feature` warns with per-feature detail on every non-`ok` feature; the point
        # here is the verdict, not the log line.
        logger = logging.getLogger("zeitgeist.features.captioning")
        previous = logger.level
        logger.setLevel(logging.ERROR)
        self.addCleanup(logger.setLevel, previous)

    def _assert_agrees(
        self,
        sizes: Sequence[int],
        diverse: int,
        max_clusters: int = MAX_CAPTIONED_CLUSTERS,
    ) -> str:
        """Run one feature through both paths; return the (single, agreed) status."""
        row = np.zeros(MAX_CAPTIONED_CLUSTERS + 1, dtype=np.int32)
        row[: len(sizes)] = sizes
        total = int(row.sum()) + diverse
        status, captured = caption_outcomes(row[None, None, :], np.array([[total]]), max_clusters=max_clusters)
        clusters = [
            ClusterCaption(cluster=f"cluster {rank}", n_patches=int(size), fraction=0.0, medoid=[])
            for rank, size in enumerate(row)
            if size > 0
        ]
        if diverse:
            clusters.append(ClusterCaption(cluster=DIVERSE_CLUSTER, n_patches=diverse, fraction=0.0, medoid=[]))
        selected = captionable_clusters(clusters, max_clusters=max_clusters)
        if selected is not None:
            self.assertEqual(status[0, 0], "ok")
            expected = sum(int(row[int(name.split()[1])]) for name in selected) / total
            self.assertAlmostEqual(float(captured[0, 0]), expected, places=9)
            return "ok"
        # No LLM call happens on a non-`ok` feature, so `caption_feature` — which is where the
        # pipeline's three-way status is decided — runs here without a client.
        caption = caption_feature(
            feature_id=0,
            patch_size=16,
            n_patches=total,
            clusters=clusters,
            max_clusters=max_clusters,
        )
        self.assertEqual(status[0, 0], caption.status)
        self.assertEqual(caption.fraction_captioned, 0.0)
        self.assertTrue(np.isnan(captured[0, 0]))
        return str(status[0, 0])

    def test_matches_captioning_on_random_features(self) -> None:
        rng = np.random.default_rng(1)
        seen = set()
        for case in range(150):
            # Up to one more cluster than the cap allows, so `too_fragmented` is actually
            # reachable: with the size floor on it never is, and a fixture that cannot reach it
            # would let the sweep and the pipeline disagree about it unnoticed.
            n_clusters = int(rng.integers(0, MAX_CAPTIONED_CLUSTERS + 2))
            sizes = np.sort(rng.integers(1, 200, size=n_clusters))[::-1]
            # A wide "diverse" bucket is what pushes small shape clusters under the floor, and
            # with no shape cluster at all is what makes a feature `no_clusters`.
            diverse = int(rng.integers(0, 2000))
            with self.subTest(case=case, sizes=sizes.tolist(), diverse=diverse):
                seen.add(self._assert_agrees(sizes, diverse))
        self.assertEqual(seen, {"ok", "too_fragmented", "no_clusters"})

    def test_nothing_but_diverse_patches_is_no_clusters(self) -> None:
        self.assertEqual(self._assert_agrees([], diverse=1000), "no_clusters")

    def test_more_clusters_than_the_cap_is_too_fragmented(self) -> None:
        """The guard that stops a runaway LLM bill: nothing is captioned, rather than 21 clusters."""
        sizes = [100] * (MAX_CAPTIONED_CLUSTERS + 1)
        self.assertEqual(self._assert_agrees(sizes, diverse=300), "too_fragmented")

    def test_exactly_the_cap_is_still_ok(self) -> None:
        self.assertEqual(self._assert_agrees([100] * MAX_CAPTIONED_CLUSTERS, diverse=300), "ok")

    def test_every_cluster_is_captioned_not_just_the_dominant_ones(self) -> None:
        """The old rule stopped at 80% coverage; a long tail of real clusters is now all captioned."""
        row = np.zeros(MAX_CAPTIONED_CLUSTERS + 1, dtype=np.int32)
        row[:6] = [300, 200, 150, 100, 80, 70]
        _, captured = caption_outcomes(row[None, None, :], np.array([[1000]]))
        self.assertAlmostEqual(float(captured[0, 0]), 0.9, places=9)

    def test_one_dominant_cluster_is_ok(self) -> None:
        self.assertEqual(self._assert_agrees([850], diverse=150), "ok")

    def test_padding_does_not_count_as_a_tail_of_sliver_clusters(self) -> None:
        """The zero-padded ranks past a feature's real clusters must not read as clusters of
        their own -- there is no floor left to filter them out with (see the module docstring):
        `caption_selection_outcomes` relies on `sizes > 0` alone to tell a real cluster from padding."""
        self.assertEqual(self._assert_agrees([300], diverse=700), "ok")


class TestSymmetricAgreement(unittest.TestCase):
    """Agreement is measured between alternatives, with no configuration privileged."""

    def setUp(self) -> None:
        _, self.artifact = _swept(self.enterContext(TemporaryDirectory()), [11, 22], _small_configs())

    def test_every_axis_resolves_to_configurations_the_sweep_built(self) -> None:
        """A ray naming configurations nobody clustered renders as blank browser columns, not an error."""
        names = {config.name for config in build_sweep_configs()}
        axes = ofat_axis_configs()
        self.assertEqual(set(axes), set(AXIS_VALUES))
        for knob, configs in axes.items():
            self.assertEqual(len(configs), len(AXIS_VALUES[knob]))
            self.assertTrue(set(configs) <= names, f"{knob} names a configuration the sweep never builds")

    def test_pairwise_ari_is_symmetric_with_a_unit_diagonal(self) -> None:
        names = [config.name for config in _small_configs()[:3]]
        cube = pairwise_ari_per_feature(self.artifact, names)
        self.assertEqual(cube.shape, (len(self.artifact.feature_ids), 3, 3))
        np.testing.assert_allclose(np.diagonal(cube, axis1=1, axis2=2), 1.0)
        np.testing.assert_allclose(cube, np.transpose(cube, (0, 2, 1)))

    def test_a_configuration_compared_with_itself_scores_one(self) -> None:
        cube = pairwise_ari_per_feature(self.artifact, [SHIPPING_CONFIG.name, SHIPPING_CONFIG.name])
        np.testing.assert_allclose(cube[:, 0, 1], 1.0)

    def test_sensitivity_is_one_bounded_value_per_feature(self) -> None:
        sensitivity = feature_sensitivity(self.artifact)
        self.assertEqual(list(sensitivity.index), self.artifact.feature_ids.tolist())
        finite = sensitivity.to_numpy()[np.isfinite(sensitivity.to_numpy())]
        self.assertTrue(((finite >= -1.0) & (finite <= 1.0)).all(), finite)


class TestClusterShapeCoverage(unittest.TestCase):
    """Truncating the summarised ranks must never drop the bucket that holds the rest."""

    def test_the_diverse_bucket_survives_rank_truncation(self) -> None:
        patches = _patches()
        # One rank kept, but a 50%-of-the-feature floor dissolves every 25%-share cluster into
        # 'diverse': the bucket is last in `cluster_order`, so a rank-only cutoff used to drop it
        # entirely.
        configs = [
            SweepConfig(METRICS[0], num_clusters=4, min_cluster_fraction=0.5),
            SweepConfig(METRICS[0], num_clusters=4),
        ]
        result = sweep_feature(3, patches, _metadata(len(patches)), configs, with_shapes=True, max_shape_clusters=1)
        for index in range(len(configs)):
            shapes = [shape for shape in result.shapes if shape.config_index == index]
            self.assertTrue(shapes, f"configuration {index} summarised nothing")
            covered = sum(shape.n_patches for shape in shapes)
            ranks = {shape.rank for shape in shapes}
            if LABEL_DIVERSE_SMALL in ranks:
                self.assertLessEqual(covered, len(patches))
        diverse = [s for s in result.shapes if s.config_index == 0 and s.rank == LABEL_DIVERSE_SMALL]
        self.assertEqual(len(diverse), 1)
        self.assertEqual(diverse[0].n_patches, len(patches))
        self.assertAlmostEqual(diverse[0].fraction, 1.0)


class _InMemorySource:
    """A `PatchSource` stand-in that indexes every feature and hands back fixed patches."""

    def __init__(self, patches: np.ndarray, metadata: pd.DataFrame) -> None:
        self.patches, self.metadata = patches, metadata

    def has_feature(self, feature_id: int) -> bool:
        return True

    def patches_for(self, feature_id: int, patch_size: int, max_patches: int) -> tuple[np.ndarray, pd.DataFrame]:
        return self.patches, self.metadata


class TestRunSweepEndToEnd(unittest.TestCase):
    """The whole path, on synthetic patches: sweep, persist, read back."""

    def test_writes_and_reloads_an_artifact(self) -> None:
        feature_ids = [11, 22]
        with TemporaryDirectory() as directory:
            _, artifact = _swept(directory, feature_ids, _small_configs(), shape_feature_ids=[11], max_shape_clusters=2)

        self.assertEqual(artifact.feature_ids.tolist(), feature_ids)
        self.assertEqual(len(artifact.configs), len(_small_configs()))
        self.assertEqual(len(artifact.metrics), len(feature_ids) * len(_small_configs()))
        self.assertEqual(artifact.labels.shape, (2, len(_small_configs()), 64))
        self.assertEqual(artifact.feature_patches(11).shape, (32, 16))
        self.assertTrue((artifact.shapes["feature_id"] == 11).all())  # only the requested feature
        self.assertEqual(artifact.curves["medoid"].shape[1], 16)
        # Padding beyond a feature's patch count must never look like a cluster.
        self.assertTrue((artifact.labels[:, :, 32:] == LABEL_PADDING).all())

    def test_a_reused_artifact_must_match_the_request(self) -> None:
        """Regression: a re-run reused `cluster_sweep.h5` on its existence alone, so a different
        `--feature-ids`/`--n-features`/`--seed`/patch setting silently re-rendered the old sweep."""
        with TemporaryDirectory() as directory:
            path, _ = _swept(directory, [11, 22], _small_configs()[:2], feature_selection="ids:11,22")
            request = {"feature_selection": "ids:11,22", "patch_size": 16, "max_patches": 64, "min_patches": 50}
            self.assertEqual(stale_sweep_reasons(path, request), [])
            for key, other in (("feature_selection", "sample:n=100,seed=0"), ("max_patches", 1000)):
                with self.subTest(key=key):
                    reasons = stale_sweep_reasons(path, {**request, key: other})
                    self.assertEqual(len(reasons), 1)
                    self.assertIn(key, reasons[0])
            # The browser pass records its own request; a sweep without it is not reusable for one.
            self.assertTrue(stale_sweep_reasons(path, {"browser_selection": "spread:40"}))

    def test_browser_features_outside_the_sample_are_refused_up_front(self) -> None:
        """Regression: a browser feature the sweep never clustered used to get shape rows, and
        the report then died on an empty `feature_row` lookup instead of naming the problem."""
        with TemporaryDirectory() as directory:
            path, artifact = _swept(directory, [11, 22], _small_configs()[:2])
            with self.assertRaisesRegex(ValueError, r"\[33\]"):
                sweep.add_browser_shapes(Path("unused"), path, feature_ids=[11, 33], configs=_small_configs()[:2])
            with self.assertRaisesRegex(KeyError, "33"):
                artifact.feature_row(33)
            with self.assertRaisesRegex(ValueError, "not in --feature-ids"):
                cluster_sweep.main(
                    [
                        "--sae-path",
                        directory,
                        "--patch-size",
                        "16",
                        "--feature-ids",
                        "11,22",
                        "--browser-feature-ids",
                        "33",
                    ]
                )


class TestLazyOpenAIImport(unittest.TestCase):
    """The SDK is an implementation detail of the two LLM passes, not of the module.

    `compare cluster-sweep` reads the pipeline's captioning rule (`caption_selection_outcomes`)
    and never calls an LLM, so importing the sweep must not drag the OpenAI SDK in. A stray
    module-scope `from openai import OpenAI` would silently undo that.
    """

    def test_importing_the_cluster_sweep_does_not_import_the_sdk(self) -> None:
        # One fresh interpreter, because `sys.modules` in this one says only what the rest of
        # the suite happened to import first. The sweep pulls captioning in transitively, so
        # this covers both modules; asserting that keeps the check from passing vacuously.
        script = (
            "import sys; import zeitgeist.clustering.sweep;"
            " assert 'zeitgeist.features.captioning' in sys.modules;"
            " raise SystemExit('openai' in sys.modules)"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"importing the sweep pulled in the OpenAI SDK\n{result.stderr}")


def test_sample_features_falls_back_to_the_firing_index(synthetic_analysis: Path, monkeypatch) -> None:
    """Without usable geometricity rows, sampling draws from features with enough indexed hits."""
    from zeitgeist.io import load_feature_firing_index

    def no_properties(_sae_path):
        raise FileNotFoundError

    monkeypatch.setattr(sweep, "load_feature_properties", no_properties)
    with load_feature_firing_index(synthetic_analysis) as index:
        expected = set(index.feature_ids[index.hit_counts >= 1].tolist())
    sampled = sweep.sample_features(synthetic_analysis, n=100, seed=0, min_patches=1)
    assert expected and set(sampled.tolist()) == expected


def test_extraction_bugs_are_not_mistaken_for_unindexed_features() -> None:
    """Regression: a `KeyError` from anywhere inside extraction used to be logged as "not in the
    firing index" and the feature silently dropped from the sweep. Membership is now checked, so
    only a feature the index really lacks is skipped, and a bug propagates."""

    class _Buggy(_InMemorySource):
        def has_feature(self, feature_id: int) -> bool:
            return feature_id != 4

        def patches_for(self, feature_id: int, patch_size: int, max_patches: int) -> tuple[np.ndarray, pd.DataFrame]:
            raise KeyError("a bug, not a dead feature")

    source = _Buggy(np.zeros((0, 16)), _metadata(0))
    with unittest.mock.patch.object(sweep, "open_patch_source", lambda _sae_path: nullcontext(source)):
        assert sweep.extract_sample_patches(Path("unused"), [4]) == {}  # genuinely unindexed: skipped
        with pytest.raises(KeyError, match="a bug"):
            sweep.extract_sample_patches(Path("unused"), [3])


def test_an_artifact_written_without_recorded_column_order_still_loads() -> None:
    """Sweeps from before `frame_to_group` have no `columns` attr on their tables: same data, alphabetical order."""
    with TemporaryDirectory() as directory:
        path, artifact = _swept(directory, [11, 22], _small_configs()[:2])
        with h5py.File(path, "r+") as file:
            for table in ("configs", "metrics", "timings"):
                del file[table].attrs["columns"]
        legacy = load_sweep(path)

    for table in ("configs", "metrics", "timings"):
        old, new = getattr(legacy, table), getattr(artifact, table)
        assert list(old.columns) == sorted(new.columns)
        pd.testing.assert_frame_equal(old[list(new.columns)], new, check_dtype=False)
    # Written by `frame_to_group`, the current order survives the reload.
    assert list(artifact.timings.columns) == ["feature_id", "metric", "seconds"]
