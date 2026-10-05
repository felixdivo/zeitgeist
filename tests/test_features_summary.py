"""Tests for ``zeitgeist.features.summary``: the whole-SAE summary, its group-sliced counterpart,
and the per-latent locality-critical-fraction array that ties the two together.

The central risk this file guards against: a per-group summary that *looks* like a legitimate
breakdown but silently disagrees with the whole-SAE numbers it's supposed to add up to. Every
additive field of ``LatentSummary`` is checked field-by-field against ``summarize_latents_by_group``
(``TestHeadlineInvariant``), and ``TestCriticalFractionByLatent`` reproduces the exact bug this
module used to have -- ``binomial_bars`` validates itself with a length check that only holds for
the whole SAE, so calling it on a group slice used to come back ``None`` and silently zero out
that group's ``untestable`` count. ``TestBinomialBars`` pins ``binomial_bars`` itself, and
``TestUntestableNeverExceedsNonlocalBucket`` the invariant the report's locality pie relies on.
"""

from __future__ import annotations

import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd
from conftest import sae_dir, write_locality

from zeitgeist.features.latent_groups import LatentGroups
from zeitgeist.features.summary import (
    binomial_bars,
    critical_fraction_by_latent,
    known_concept_counts,
    summarize_latents,
    summarize_latents_by_group,
)
from zeitgeist.io import load_feature_properties, upsert_properties_columns
from zeitgeist.locality.methods import binomial_local_decision

D_SAE = 8
GROUP_BOUNDARIES = (4, 8)

# Group 0 (latents 0-3) is comfortably tested at n=300; group 1 (latents 4-7) is forced
# untestable at n=1 (critical_fraction([1], rho=0.9, alpha=0.05) == 2.0 > 1). Both groups also
# carry a nontrivial, DIFFERENT mix of geometricity labels, scopes, and known-concept hits, so a
# headline-invariant failure on any one field can't hide behind an all-zero group.
EXAMPLE_COUNTS = np.array([300, 300, 300, 300, 1, 1, 1, 1], dtype=np.int64)
SCOPE = np.array([0, 1, 0, 1, 2, 0, 1, 2], dtype=np.int8)
SCOPE_LABELS = ["hop 0", "hop 1", "nonlocal"]
GEOMETRICITY_LABEL = np.array(["mono", "duo", "poly", "mono", "poly", "mono", "duo", ""], dtype=object)
GEOMETRICITY_STATUS = np.array(["ok"] * 7 + ["too_few_patches"], dtype=object)
FIRING_RATE = np.array([0.5, 0.2, 0.3, 0.1, 0.05, 0.4, 0.6, 0.15])
KNOWN_CONCEPT_AUC = np.array([0.95, np.nan, 0.5, 0.92, np.nan, 0.3, 0.91, 0.99])


def _groups() -> LatentGroups:
    return LatentGroups(architecture="matryoshka_batchtopk", d_sae=D_SAE, boundaries=GROUP_BOUNDARIES, k=4.0, extra={})


def _build_analysis(sae: Path) -> pd.DataFrame:
    """A tiny 8-latent, 2-group SAE: every ``/properties`` column ``summarize_latents`` reads,
    plus ``/locality`` with per-latent example counts split cleanly across the two groups.
    Returns the loaded ``/properties`` frame."""
    upsert_properties_columns(
        sae,
        {
            "frequency_class": np.array(["common"] * D_SAE, dtype=object),
            "firing_rate": FIRING_RATE,
            "geometricity_label": GEOMETRICITY_LABEL,
            "geometricity_status": GEOMETRICITY_STATUS,
            "known_concept_auc": KNOWN_CONCEPT_AUC,
        },
    )
    write_locality(
        sae,
        d_sae=D_SAE,
        scope_labels=SCOPE_LABELS,
        scope=SCOPE,
        scores=3,
        example_counts=EXAMPLE_COUNTS,
        attrs={"rho": 0.9, "alpha": 0.05, "examples_per_feature": 300},
    )
    return load_feature_properties(sae)


class TestHeadlineInvariant(unittest.TestCase):
    """Every additive field of the whole-SAE summary must equal the sum of the per-group ones."""

    def test_group_summaries_sum_to_the_whole_sae_summary(self) -> None:
        with sae_dir() as sae:
            frame = _build_analysis(sae)
            whole = summarize_latents(frame, sae)
            groups = summarize_latents_by_group(frame, sae, _groups())

        self.assertEqual(len(groups), 2)

        for field in (
            "n_latents",
            "n_dead",
            "n_rare",
            "n_common",
            "n_dense",
            "mono",
            "duo",
            "poly",
            "too_few_patches",
            "untestable",
        ):
            with self.subTest(field=field):
                self.assertEqual(sum(getattr(g.summary, field) for g in groups), getattr(whole, field))

        summed_scope: dict[str, int] = {}
        for g in groups:
            for label, count in g.summary.scope_counts.items():
                summed_scope[label] = summed_scope.get(label, 0) + count
        for label in set(whole.scope_counts) | set(summed_scope):
            with self.subTest(scope=label):
                self.assertEqual(summed_scope.get(label, 0), whole.scope_counts.get(label, 0))

        # And the two group-only counters (known-concept hits/scored) sum the same way, even
        # though they have no whole-SAE field of their own in ``LatentSummary`` -- checked
        # against ``known_concept_counts(frame)`` directly, the "all latents" reference row.
        whole_hits, whole_scored = known_concept_counts(frame)
        self.assertEqual(sum(g.known_concept_hits for g in groups), whole_hits)
        self.assertEqual(sum(g.known_concept_scored for g in groups), whole_scored)

    def test_group_boundaries_and_labels(self) -> None:
        with sae_dir() as sae:
            frame = _build_analysis(sae)
            groups = summarize_latents_by_group(frame, sae, _groups())

        self.assertEqual([(g.group, g.start, g.stop) for g in groups], [(0, 0, 4), (1, 4, 8)])
        self.assertEqual([g.label for g in groups], list(_groups().labels))


class TestCriticalFractionByLatent(unittest.TestCase):
    """``critical_fraction_by_latent`` scatters ``binomial_bars`` onto the full latent index, and
    is what makes a per-group ``untestable`` count trustworthy.
    """

    def test_matches_binomial_bars_on_the_full_population(self) -> None:
        with sae_dir() as sae:
            _build_analysis(sae)
            whole_sae_bars = binomial_bars(sae, D_SAE)
            per_latent_bars = critical_fraction_by_latent(sae, D_SAE)

        assert whole_sae_bars is not None
        assert per_latent_bars is not None
        # feature_ids are 0..D_SAE-1 in /locality here, so scattering is the identity permutation
        # and the two arrays must agree exactly, entry for entry.
        np.testing.assert_array_equal(np.asarray(per_latent_bars), np.asarray(whole_sae_bars))

    def test_regression_group_slice_no_longer_silently_reports_zero_untestable(self) -> None:
        """Reproduces the exact bug: ``summarize_latents`` used to derive ``untestable`` from
        ``binomial_bars(sae_path, len(labels))``, where ``len(labels)`` is the *sliced* frame's
        own classified-row count. Group 1 has 4 classified rows, but ``/locality`` holds 8 (the
        whole-SAE population) -- so that length check fails and the old code path returns no bars
        at all, i.e. an ``untestable`` of 0, even though all four of group 1's latents are truly
        untestable (example count 1, forced above the critical fraction)."""
        with sae_dir() as sae:
            frame = _build_analysis(sae)
            group1_mask = _groups().mask(1)
            group1_frame = frame.loc[group1_mask]
            classified = group1_frame.loc[group1_frame["scope_label"].astype(str) != ""]

            # The old call this fix replaces: binomial_bars validated against the *slice's* own
            # classified-row count, not the whole /locality population it's actually stored at.
            self.assertEqual(len(classified), 4)
            self.assertIsNone(binomial_bars(sae, len(classified)))

            # The fixed behaviour: summarize_latents_by_group shares one full-d_sae bars array,
            # so group 1's untestable count comes back correctly nonzero.
            groups = summarize_latents_by_group(frame, sae, _groups())
        self.assertEqual(groups[0].summary.untestable, 0)
        self.assertEqual(groups[1].summary.untestable, 4)

    def test_returns_none_without_a_locality_group(self) -> None:
        with sae_dir() as sae:
            self.assertIsNone(critical_fraction_by_latent(sae, D_SAE))

    def test_returns_none_without_stored_example_counts(self) -> None:
        with sae_dir() as sae:
            write_locality(
                sae,
                d_sae=3,
                scope_labels=["nonlocal"],
                attrs={"rho": 0.9, "alpha": 0.05, "examples_per_feature": 50},
            )
            self.assertIsNone(critical_fraction_by_latent(sae, 3))

    def test_an_unreadable_file_raises_rather_than_reading_as_zero_untestable(self) -> None:
        """Only a genuinely absent file/group means "no bars"; any other ``OSError`` (an HDF5
        lock held by a concurrent writer, say) must surface, not degrade to ``untestable == 0``."""
        with sae_dir() as sae:
            write_locality(sae, d_sae=3, scope_labels=["nonlocal"], example_counts=50, attrs={"rho": 0.9})
            with unittest.mock.patch(
                "zeitgeist.features.summary.load_locality_example_counts", side_effect=OSError("unable to lock file")
            ):
                with self.assertRaises(OSError):
                    critical_fraction_by_latent(sae, 3)
                with self.assertRaises(OSError):
                    binomial_bars(sae, 3)


class TestKnownConceptCounts(unittest.TestCase):
    def test_known_concept_counts(self) -> None:
        cases = {
            # latent 0: common, 0.95 > 0.9 -> a hit.
            # latent 1: common, exactly 0.9 -> a hit too (the cut is inclusive, as the
            #   known-concepts stage's own log line counts it).
            # latent 2: 0.95 but dead -> excluded entirely, not even counted as scored.
            # latent 3: common but NaN -> excluded from the denominator too.
            "frequent_only_nan_excluded_inclusive_cut": (
                pd.DataFrame(
                    {
                        "frequency_class": ["common", "common", "dead", "common"],
                        "known_concept_auc": [0.95, 0.9, 0.95, np.nan],
                    }
                ),
                (2, 2),
            ),
            "missing_known_concept_auc_column": (pd.DataFrame({"frequency_class": ["common", "common"]}), (0, 0)),
            "missing_frequency_class_column": (pd.DataFrame({"known_concept_auc": [0.95, 0.99]}), (0, 0)),
            "empty_frame": (pd.DataFrame(), (0, 0)),
        }
        for name, (frame, expected) in cases.items():
            with self.subTest(case=name):
                self.assertEqual(known_concept_counts(frame), expected)


class TestMedianFrequentFiringRate(unittest.TestCase):
    def test_nan_for_an_all_dead_group(self) -> None:
        frame = pd.DataFrame(
            {
                "feature_id": np.arange(4, dtype=np.int64),
                "frequency_class": np.array(["dead"] * 4, dtype=object),
                "firing_rate": np.zeros(4),
            }
        )
        groups = LatentGroups(architecture="matryoshka_batchtopk", d_sae=4, boundaries=(2, 4), k=2.0, extra={})
        with sae_dir() as sae:  # no /locality on file -- exercises the graceful-degradation path too
            result = summarize_latents_by_group(frame, sae, groups)
        self.assertEqual(len(result), 2)
        for g in result:
            with self.subTest(group=g.group):
                self.assertTrue(np.isnan(g.median_frequent_firing_rate))
                self.assertEqual(g.summary.n_frequent, 0)

    def test_median_over_frequent_latents_only(self) -> None:
        with sae_dir() as sae:
            frame = _build_analysis(sae)
            groups = summarize_latents_by_group(frame, sae, _groups())
        # Group 0: firing_rate [0.5, 0.2, 0.3, 0.1], all common -> median 0.25.
        # Group 1: firing_rate [0.05, 0.4, 0.6, 0.15], all common -> median 0.275.
        self.assertAlmostEqual(groups[0].median_frequent_firing_rate, 0.25)
        self.assertAlmostEqual(groups[1].median_frequent_firing_rate, 0.275)


class TestDegradesGracefully(unittest.TestCase):
    """Missing ``known_concept_auc`` or a missing ``/locality`` group must degrade to zeros, on
    both the whole-SAE path and the per-group one -- never raise.
    """

    def test_missing_known_concept_auc_column(self) -> None:
        with sae_dir() as sae:
            upsert_properties_columns(
                sae,
                {
                    "frequency_class": np.array(["common"] * D_SAE, dtype=object),
                    "firing_rate": FIRING_RATE,
                },
            )
            write_locality(
                sae, d_sae=D_SAE, scope_labels=SCOPE_LABELS, scope=SCOPE, scores=3, example_counts=EXAMPLE_COUNTS
            )
            frame = load_feature_properties(sae)
            groups = summarize_latents_by_group(frame, sae, _groups())
        for g in groups:
            with self.subTest(group=g.group):
                self.assertEqual((g.known_concept_hits, g.known_concept_scored), (0, 0))

    def test_missing_locality_group(self) -> None:
        with sae_dir() as sae:
            upsert_properties_columns(
                sae,
                {
                    "frequency_class": np.array(["common"] * D_SAE, dtype=object),
                    "firing_rate": FIRING_RATE,
                    "known_concept_auc": KNOWN_CONCEPT_AUC,
                },
            )
            frame = load_feature_properties(sae)
            whole = summarize_latents(frame, sae)
            groups = summarize_latents_by_group(frame, sae, _groups())

        self.assertEqual(whole.untestable, 0)
        self.assertEqual(whole.scope_counts, {})
        for g in groups:
            with self.subTest(group=g.group):
                self.assertEqual(g.summary.untestable, 0)
                self.assertEqual(g.summary.scope_counts, {})


if __name__ == "__main__":
    unittest.main()


class TestBinomialBars(unittest.TestCase):
    """The drawn cutoff comes from each latent's own trial count, not one global fraction."""

    @staticmethod
    def _write(sae: Path, *, n_features: int, counts: np.ndarray | None, attrs: dict) -> None:
        write_locality(
            sae,
            d_sae=8,
            scope_labels=["hop 0", "nonlocal"],
            feature_ids=np.arange(n_features),
            scores=np.full((n_features, 1), 0.5, dtype=np.float32),
            example_counts=counts,
            attrs=attrs,
        )

    def test_a_smaller_n_demands_a_higher_surviving_fraction(self) -> None:
        with sae_dir() as sae:
            self._write(sae, n_features=3, counts=np.array([298, 40, 0]), attrs={"rho": 0.9, "alpha": 0.05})
            bars = binomial_bars(sae, 3)
        assert bars is not None
        self.assertAlmostEqual(bars[0], 277 / 298, places=9)  # the K the pipeline sizes for
        self.assertGreater(bars[1], bars[0])  # 40 examples is a stricter fraction, not the same one
        self.assertTrue(np.isnan(bars[2]))  # never tested at all

    def test_no_per_latent_dataset_draws_no_bar_even_with_a_recorded_sample_size(self) -> None:
        """No fallback to a uniform sample size: an earlier version of this function retested
        every latent at one recorded ``examples_per_feature``, regardless of how many examples it
        was actually measured with -- see ``TestUntestableNeverExceedsNonlocalBucket`` for the
        pie-chart corruption that produced downstream. Backward compatibility is not a goal, so a
        file without ``/locality/example_counts`` now gets no bars at all."""
        with sae_dir() as sae:
            self._write(sae, n_features=3, counts=None, attrs={"rho": 0.9, "alpha": 0.05, "examples_per_feature": 298})
            self.assertIsNone(binomial_bars(sae, 3))

    def test_nothing_on_file_draws_no_bar(self) -> None:
        with sae_dir() as sae:
            self._write(sae, n_features=3, counts=None, attrs={"rho": 0.9, "alpha": 0.05})
            self.assertIsNone(binomial_bars(sae, 3))

    def test_the_bar_is_the_line_the_stored_verdicts_were_taken_on(self) -> None:
        counts = np.array([298, 200, 97, 41])
        with sae_dir() as sae:
            self._write(sae, n_features=len(counts), counts=counts, attrs={"rho": 0.9, "alpha": 0.05})
            bars = binomial_bars(sae, len(counts))
        assert bars is not None
        for n, bar in zip(counts, bars, strict=True):
            successes = np.arange(int(n) + 1)
            is_local, _ = binomial_local_decision(successes, np.full(int(n) + 1, int(n)), rho=0.9, alpha=0.05)
            with self.subTest(n=int(n)):
                self.assertTrue(np.array_equal(is_local, successes / n >= bar - 1e-12))


class TestUntestableNeverExceedsNonlocalBucket(unittest.TestCase):
    """Regression guard for the negative-pie-slice bug (see ``_locality_figures``).

    ``summarize_latents`` derives ``untestable`` from ``binomial_bars`` over *every* classified
    latent, not just the ones actually scoped ``nonlocal`` -- so it is only safe to subtract from
    that bucket (``counts["nonlocal"] -= summary.untestable``) when every untestable latent is
    provably one of them. That is true when ``binomial_bars`` uses each latent's own recorded
    example count (an untestable latent, by definition, could not have passed at any hop and so
    must have landed in ``nonlocal``), and false the moment a single recorded sample size gets
    applied uniformly instead: at n=20, rho=0.9, alpha=0.05 the critical fraction is 1.05 for
    *every* latent regardless of its real count, so every classified latent reads as untestable
    even though four of the five below plainly cleared a real hop.
    """

    def test_untestable_never_exceeds_the_nonlocal_bucket(self) -> None:
        with sae_dir() as sae:
            write_locality(
                sae,
                d_sae=5,
                scope_labels=["hop 0", "hop 1", "hop 2", "hop 3", "nonlocal"],
                scope=[0, 1, 2, 3, 4],
                scores=4,
                # A small recorded sample size with no per-latent /locality/example_counts on
                # file -- exactly the combination the old uniform fallback mishandled.
                attrs={"rho": 0.9, "alpha": 0.05, "examples_per_feature": 20},
            )
            upsert_properties_columns(sae, {"frequency_class": np.array(["common"] * 5, dtype=object)})
            frame = load_feature_properties(sae)

            summary = summarize_latents(frame, sae)

        self.assertEqual(summary.scope_counts.get("nonlocal", 0), 1)  # only feature 4 is scoped that way
        # The invariant this bug violated: only the "nonlocal" bucket can ever be untestable, so
        # a correct `untestable` count can never exceed it.
        self.assertLessEqual(summary.untestable, summary.scope_counts.get("nonlocal", 0))
