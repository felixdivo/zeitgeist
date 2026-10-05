"""``zeitgeist.clustering.sweep_report``: the cluster-sweep report and its feature-browser payload.

The report renders from a sweep artifact alone -- no corpus, no re-clustering -- so these tests
build artifacts with ``test_clustering_sweep.py``'s ``_swept`` and render them.
"""

import re
import unittest
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from test_clustering_sweep import _small_configs, _swept

from zeitgeist.clustering import sweep_report
from zeitgeist.clustering.patches import shape_normalize
from zeitgeist.clustering.sweep import SHIPPING_CONFIG, SweepConfig, feature_sensitivity
from zeitgeist.clustering.sweep_report import (
    MIN_BROWSER_FRACTION,
    PINNED_KNOBS,
    AxisAgreement,
    _browser_payload,
    _diverse_last,
    _diverse_section,
    _joined,
    _metric_cut_prose,
    build_sweep_report,
)


def _diverse_frame(rows: Sequence[tuple[float, str, float, float]]) -> pd.DataFrame:
    """A sweep frame at the pinned metric/cut/linkage, one row per
    `(min_cluster_fraction, mad_label, diverse_small_frac, diverse_outlier_frac)`."""
    return pd.DataFrame(
        [
            {
                "metric": PINNED_KNOBS["metric"],
                "cut": PINNED_KNOBS["cut"],
                "linkage_method": PINNED_KNOBS["linkage_method"],
                "min_cluster_fraction": min_cluster_fraction,
                "mad_label": mad_label,
                "diverse_small_frac": small,
                "diverse_outlier_frac": outlier,
                "diverse_frac": small + outlier,
            }
            for min_cluster_fraction, mad_label, small, outlier in rows
        ]
    )


def _axis_configs() -> list[SweepConfig]:
    """A real one-at-a-time ray around `SHIPPING_CONFIG`, which is what a browser axis is built from.

    `_small_configs` deliberately spreads over several knobs at once for speed, so no two of its
    entries differ in exactly one — and an axis needs at least two that do. The `min_cluster_fraction`
    values must come from `MIN_CLUSTER_FRACTIONS` (what `_browser_axes` recognizes as that axis's
    domain) rather than an arbitrary fraction, or the report code drops the odd one out entirely.
    A tighter-than-default `outlier_mad_multiplier` is thrown in too: on this fixture's patches it
    is what actually produces a "diverse" bucket (the floor alone never does, at any of the
    recognized fractions), which `TestBrowserPayload` needs to exist at all.
    """
    return [
        SHIPPING_CONFIG,
        *(replace(SHIPPING_CONFIG, min_cluster_fraction=fraction) for fraction in (0.0, 0.2)),
        replace(SHIPPING_CONFIG, outlier_mad_multiplier=1.5),
    ]


class TestBrowserPayload(unittest.TestCase):
    """The browser's sampled members must live in the space the clustering compared."""

    def setUp(self) -> None:
        feature_ids = [11, 22]
        _, self.artifact = _swept(
            self.enterContext(TemporaryDirectory()),
            feature_ids,
            _axis_configs(),
            shape_feature_ids=feature_ids,
            max_shape_clusters=4,
        )

    def _payload(self) -> dict:
        frame = _joined(self.artifact)
        payload = _browser_payload(frame=frame, artifact=self.artifact, sensitivity=feature_sensitivity(self.artifact))
        self.assertIsNotNone(payload)
        return payload

    def test_sampled_members_are_shape_normalized_like_the_curves(self) -> None:
        """The overlay and the representative it checks have to be the same kind of curve.

        `PatchClusterResult`'s accessors all return `shape_patches`, so every stored medoid, mean,
        barycenter and envelope is shape-normalized; the artifact's `/patches` are raw. Drawing
        one under the other put them a per-patch offset and scale apart.
        """
        payload = self._payload()
        for feature_id, _, pool, _ in payload["features"]:
            expected = shape_normalize(self.artifact.feature_patches(int(feature_id)))
            for curve in pool:
                distance = np.abs(expected - np.asarray(curve)).max(axis=1).min()
                self.assertLess(distance, 0.01, f"feature {feature_id}: a pool curve is not a normalized patch")

    def test_every_axis_carries_one_label_per_configuration(self) -> None:
        for title, _, configs, labels in self._payload()["axes"]:
            self.assertEqual(len(configs), len(labels), f"axis {title} labels do not match its configurations")
            self.assertTrue(all(label for label in labels), f"axis {title} has a blank setting label")

    def test_no_cluster_under_the_browser_floor_is_shipped(self) -> None:
        """`n_total` counts real clusters only — see `_browser_payload` — so the diverse bucket,
        exempt from `MIN_BROWSER_FRACTION`, is the one row `clusters` may carry on top of it."""
        payload = self._payload()
        for _, _, pool, columns in payload["features"]:
            for _, n_total, clusters in columns:
                real = [cluster for cluster in clusters if cluster[0] >= 0]
                diverse = [cluster for cluster in clusters if cluster[0] < 0]
                self.assertLessEqual(len(real), n_total)
                self.assertLessEqual(len(diverse), 1)
                for cluster in real:
                    self.assertGreaterEqual(cluster[2], MIN_BROWSER_FRACTION - 1e-9)
                # `[rank, n, fraction, medoid, envelope_lo, envelope_hi, samples]` -- the sample
                # indices sit at 6 now that the mean and barycenter curves are gone.
                for cluster in clusters:
                    self.assertTrue(all(0 <= index < len(pool) for index in cluster[6]))

    def test_diverse_bucket_is_exempt_from_the_browser_floor(self) -> None:
        """Shrink a real diverse bucket below `MIN_BROWSER_FRACTION` and confirm it still ships —
        unlike a same-sized ranked cluster, which the floor would drop (the other test above)."""
        frame = _joined(self.artifact)
        shapes = self.artifact.shapes.copy()
        diverse_rows = shapes.index[shapes["rank"] < 0]
        self.assertTrue(len(diverse_rows), "fixture produced no diverse bucket to shrink")
        shapes.loc[diverse_rows, "fraction"] = np.float32(MIN_BROWSER_FRACTION / 2)
        shrunk = replace(self.artifact, shapes=shapes)
        payload = _browser_payload(frame=frame, artifact=shrunk, sensitivity=feature_sensitivity(shrunk))
        self.assertIsNotNone(payload)
        shipped_diverse = [
            cluster
            for _, _, _, columns in payload["features"]
            for _, _, clusters in columns
            for cluster in clusters
            if cluster[0] < 0
        ]
        self.assertTrue(shipped_diverse, "the shrunk diverse bucket was dropped by the browser floor")


class TestSweepReport(unittest.TestCase):
    """The report renders from an artifact alone — no corpus, no re-clustering."""

    def test_renders_a_self_contained_page(self) -> None:
        feature_ids = [11, 22, 33]
        with TemporaryDirectory() as directory:
            out_path, _ = _swept(
                directory, feature_ids, _small_configs(), shape_feature_ids=feature_ids[:1], max_shape_clusters=3
            )
            html = build_sweep_report(out_path, Path(directory) / "report.html").read_text()

        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertIn("</html>", html)
        # No external references: everything the page needs must be inline.
        self.assertNotIn('src="http', html)
        self.assertNotIn('href="http', html.split("<body")[0])
        self.assertIn("data:image/svg+xml", html)  # aggregate figures are embedded
        self.assertIn(SHIPPING_CONFIG.name, html)  # the configuration in use is named, once
        self.assertIn("currently used configuration", html)

    def test_browser_assets_are_fully_substituted_and_the_nav_matches_the_sections(self) -> None:
        feature_ids = [11, 22]
        with TemporaryDirectory() as directory:
            out_path, _ = _swept(
                directory, feature_ids, _axis_configs(), shape_feature_ids=feature_ids, max_shape_clusters=4
            )
            html = build_sweep_report(out_path, Path(directory) / "report.html").read_text()

        self.assertIn("id='cs-root'", html)
        self.assertIn("function xAt(", html)  # shared shape-chart JS spliced into the browser script
        self.assertIn(f".cs {{ --cs-diverse: {sweep_report._DIVERSE_HUE}; }}", html)  # palette placeholders
        self.assertIsNone(re.search(r"\{\{\w+\}\}|__[A-Z_]+__", html))
        self.assertEqual(re.findall(r"<a href='#([\w-]+)'>", html), re.findall(r"<section id='([\w-]+)'>", html))


def _diverse_grid_frame() -> pd.DataFrame:
    """A `min_cluster_fraction x mad_label` grid at the pinned metric/cut/linkage.

    `_small_configs` (used by `TestSweepReport`) varies metric and cut alongside the diverse
    knobs, which collapses `_diverse_section`'s own grid to effectively one row -- this is the
    real thing, several values of both knobs, all at the config the section actually holds.
    """
    floor = PINNED_KNOBS["min_cluster_fraction"]
    return _diverse_frame(
        [
            (0.02, "off", 0.04, 0.0),
            (0.02, "5", 0.04, 0.01),
            (floor, "off", 0.10, 0.0),  # the pinned cell -- what measure-geometricity ships today
            (floor, "3", 0.10, 0.02),
            (floor, "5", 0.10, 0.03),  # the nearest finite multiplier to "off"
            (0.2, "off", 0.30, 0.0),
            (0.2, "5", 0.30, 0.05),
        ]
    )


class TestSweepReportReductions(unittest.TestCase):
    """The report's own arithmetic, on the degenerate inputs a sparse sweep hands it."""

    def test_a_pair_no_feature_scored_averages_to_nan_without_warning(self) -> None:
        """`np.errstate` guards the IEEE flags; "Mean of empty slice" is a `warnings.warn`."""
        # Two features x a 2x2 pair matrix: the (0,1)/(1,0) pair was never scored by either.
        cube = np.array(
            [[[1.0, np.nan], [np.nan, 1.0]], [[1.0, np.nan], [np.nan, 0.5]]],
            dtype=float,
        )
        axis = AxisAgreement("min_cluster_fraction", ["a", "b"], ["0.02", "0.1"], cube)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            matrix = axis.matrix()
        self.assertTrue(np.isnan(matrix.iloc[0, 1]))
        self.assertAlmostEqual(matrix.iloc[1, 1], 0.75)  # the finite entries still average

    def test_an_all_missing_metric_row_has_no_silhouette_spread(self) -> None:
        grid = pd.DataFrame(
            [[0.4, 0.1], [np.nan, np.nan]],
            index=["dtw", "euclidean"],
            columns=["cut a", "cut b"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            prose = _metric_cut_prose({"silhouette": grid})
        self.assertIn("dtw", prose)
        self.assertNotIn("nan", prose)

    def test_the_diverse_bucket_sorts_last_past_a_hundred_clusters(self) -> None:
        """The old sentinel was a literal 99, which a feature with 100 clusters walks straight past."""
        ranks = pd.Series([150, -1, 0, 99, 100])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            order = ranks.sort_values(key=_diverse_last).tolist()
        self.assertEqual(order, [0, 99, 100, 150, -1])

    def test_diverse_section_contrasts_the_pinned_cell_against_a_finite_multiplier(self) -> None:
        """K1: the shipping MAD setting is "off" (`SHIPPING_CONFIG.mad_name`), so comparing the
        pinned cell against "off" again selects the very same rows -- `held.equals(without_mad)`
        -- which makes every "what does MAD buy" number a tautological zero. The section must
        instead contrast against a real, named finite multiplier (here "5", the nearest one to
        "off" in `MAD_MULTIPLIERS`), and the two numbers it compares must actually differ."""
        prose = _diverse_section(_diverse_grid_frame())

        # Names the specific multiplier it is comparing against -- never "off" again.
        self.assertIn("<code>5</code>", prose)
        # The pinned cell (10%) and the contrast cell (10% + 3% = 13%) are genuinely different.
        self.assertIn("10%", prose)
        self.assertIn("13%", prose)
        self.assertIn("+3.00%", prose)

    def test_diverse_section_says_so_when_no_finite_multiplier_was_swept(self) -> None:
        """Degrade plainly, rather than printing a vacuous "off vs off" comparison, when the grid
        has nothing finite to contrast the pinned "off" cell against."""
        frame = _diverse_frame([(PINNED_KNOBS["min_cluster_fraction"], "off", 0.10, 0.0)])
        prose = _diverse_section(frame)
        self.assertIn("no other MAD setting", prose)
