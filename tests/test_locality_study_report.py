"""``zeitgeist.locality.study_report``: per-feature grouping, NaN-aware verdicts, the agreement
matrices, and a warning-free render of a whole (synthetic) study."""

import re
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from zeitgeist.locality.study import StudyResults, StudySpec, core_variants, default_variant, save_study
from zeitgeist.locality.study_report import (
    _headline_table,
    _jaccard_matrix,
    _kappa_matrix,
    _sample_size_note,
    _spearman_matrix,
    build_study_report,
)


class TestStudySampleSizeNote(unittest.TestCase):
    """`features` holds one row per (variant, hop, feature) -- a per-feature claim must group."""

    @staticmethod
    def _features() -> pd.DataFrame:
        # Feature 1 is covered by three variants at 10 examples; feature 2 by one at 100.
        return pd.DataFrame(
            {
                "feature_id": [1, 1, 1, 2],
                "variant": ["a", "b", "c", "a"],
                "hop": [0, 0, 0, 0],
                "n_examples": [10, 10, 10, 100],
            }
        )

    def test_the_median_is_over_features_not_over_rows(self) -> None:
        note = _sample_size_note(self._features(), pd.DataFrame())
        self.assertIn("<b>2</b> features", note)
        self.assertIn("<b>55</b> indexed firing examples each", note)  # (10 + 100) / 2, not 10
        self.assertNotIn("<b>10</b> indexed", note)


class TestStudyHeadlineTable(unittest.TestCase):
    """A variant that produced no verdict for a feature did not call that feature local."""

    def test_missing_verdicts_count_against_the_same_denominator_as_n_features(self) -> None:
        features = pd.DataFrame(
            {
                "feature_id": [1, 2, 3, 4],
                "variant": ["shuffle"] * 4,
                "family": ["shuffle"] * 4,
                "hop": [0, 0, 0, 0],
                "n_examples": [10, 10, 10, 10],
                "frac_still_fires": [0.9, 0.5, np.nan, 0.2],
                "median_act_ratio": [1.0, 0.5, np.nan, 0.1],
                "is_local_fired": [True, False, np.nan, False],
                "is_local_ratio": [np.nan, np.nan, np.nan, np.nan],
            }
        )
        html = _headline_table(features)
        self.assertIn("25.0% (1)", html)  # 1 of the 4 features in the row, not 1 of the 3 measured
        self.assertIn("0.0% (0)", html)  # an all-missing verdict column is 0%, not "nan% (0)"
        self.assertNotIn("nan", html)


class TestAgreementMatrices(unittest.TestCase):
    """Pinned against hand-computed values (and, when they replaced the per-pair loops, against
    those loops on randomized frames with constant and NaN columns: identical to 1e-12)."""

    def test_jaccard_is_intersection_over_union(self) -> None:
        local = pd.DataFrame({"a": [1, 1, 0, 0], "b": [1, 0, 1, 0], "c": [0, 0, 0, 0], "d": [0, 0, 0, 0]}, dtype=bool)
        jaccard = _jaccard_matrix(local)
        self.assertAlmostEqual(jaccard.loc["a", "b"], 1 / 3)
        self.assertEqual(jaccard.loc["a", "c"], 0.0)  # disjoint, union non-empty
        self.assertTrue(np.isnan(jaccard.loc["c", "d"]), "two empty sets have no Jaccard index")
        self.assertEqual(jaccard.loc["c", "c"], 1.0)  # the diagonal is 1 by definition

    def test_kappa_compares_only_verdicts_both_gave(self) -> None:
        verdicts = pd.DataFrame({"a": [1.0, 1.0, 0.0, 0.0, 1.0], "b": [1.0, 0.0, 0.0, 0.0, np.nan]})
        kappa = _kappa_matrix(verdicts)
        # Over the four common rows: observed 3/4, chance 0.5 * 0.25 + 0.5 * 0.75 = 0.5.
        self.assertAlmostEqual(kappa.loc["a", "b"], (0.75 - 0.5) / (1 - 0.5))
        self.assertEqual(kappa.loc["a", "a"], 1.0)
        constant = _kappa_matrix(pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]}))
        self.assertTrue(np.isnan(constant.loc["a", "b"]), "chance agreement 1 leaves kappa undefined")

    def test_spearman_is_pairwise_complete_with_a_unit_diagonal(self) -> None:
        wide = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [3.0, 2.0, 1.0, 0.0], "c": [5.0, 5.0, 5.0, 5.0]})
        rho = _spearman_matrix(wide)
        self.assertAlmostEqual(rho.loc["a", "b"], -1.0)
        self.assertTrue(np.isnan(rho.loc["a", "c"]), "a constant column has no rank correlation")
        self.assertEqual(rho.loc["c", "c"], 1.0)


def _synthetic_study() -> StudyResults:
    """Every core variant at two hops over five features, one of them unmeasured throughout."""
    rng = np.random.default_rng(0)
    rows = []
    for variant in core_variants():
        attribution = not variant.is_perturbation
        for hop in (0, 1):
            for feature_id in range(5):
                measured = feature_id != 4
                verdict = float(rng.random() < 0.5) if measured else np.nan
                score = float(rng.random()) if measured else np.nan
                rows.append(
                    {
                        "variant": variant.name,
                        "family": variant.family,
                        "amplitude_frac": np.nan if attribution else variant.amplitude_frac,
                        "temperature": np.nan if attribution else variant.temperature,
                        "hop": hop,
                        "feature_id": feature_id,
                        "n_examples": 10 if measured else 0,
                        "frac_still_fires": np.nan if attribution else score,
                        "frac_activation_kept": np.nan if attribution else score,
                        "median_act_ratio": np.nan if attribution else score,
                        "p_value_fired": np.nan,
                        "p_value_ratio": np.nan,
                        "is_local_fired": verdict,
                        "is_local_ratio": verdict,
                        "is_local_erf": verdict if attribution else np.nan,
                        "attr_frac_within": score if attribution else np.nan,
                        "attr_erf_radius": float(hop) if attribution and measured else np.nan,
                        "attr_mean_distance": score if attribution else np.nan,
                        "attr_entropy": score if attribution else np.nan,
                    }
                )
    features = pd.DataFrame(rows)
    examples = pd.DataFrame(
        {
            "variant": default_variant().name,
            "family": "modulation",
            "hop": np.int16(0),
            "feature_id": np.repeat(np.arange(4), 5),
            "clean_act": rng.random(20).astype(np.float32),
            "fired": rng.random(20) < 0.5,
        }
    )
    return StudyResults(
        features=features,
        examples=examples,
        spec=StudySpec(variants=core_variants(), hops=(0, 1)).describe(),
        provenance={"sae_path": "/tmp/sae", "activation_key": "encoder_block_2"},
    )


class TestRender(unittest.TestCase):
    def test_a_study_with_unmeasured_verdicts_renders_without_warnings(self) -> None:
        """NaN verdicts reach every consumer: no pandas object-downcast FutureWarning from a
        ``fillna(False)``, no all-NaN-slice warning, no sklearn undefined-metric warning."""
        with tempfile.TemporaryDirectory() as tmp:
            path = save_study(Path(tmp) / "study.h5", _synthetic_study())
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                report = build_study_report(path, out_dir=Path(tmp) / "out")
            html = report.read_text(encoding="utf-8")
        self.assertIn("Method agreement", html)
        self.assertNotIn(">nan%", html)
        # Page keeps the nav and the sections in step and stamps the header with its timestamp.
        self.assertEqual(re.findall(r"<a href='#(\w+)'>", html), re.findall(r"<section id='(\w+)'>", html))
        self.assertRegex(html, r"generated \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC")


if __name__ == "__main__":
    unittest.main()
