"""Krippendorff's ordinal alpha and the study's per-kind score statistics."""

from __future__ import annotations

from pathlib import Path

import pytest

from zeitgeist.study.agreement import krippendorff_alpha_ordinal, study_agreement
from zeitgeist.study.ratings import SUMMARY_TARGET, Rating, RatingStore


def test_alpha_matches_a_hand_computed_example() -> None:
    # Units (1,2), (3,3), (4,5) plus a singleton that carries no pairs. Pooled counts n = [1, 1, 2, 1, 1],
    # N = 6 pairable values. Ordinal distance delta^2(c,k) = (sum_{g=c..k} n_g - (n_c + n_k)/2)^2, for
    # (c,k) = (1,2) (1,3) (1,4) (1,5) (2,3) (2,4) (2,5) (3,4) (3,5) (4,5):
    #   delta^2 = 1    6.25 16   25   2.25  9   16   2.25  6.25  1
    #   n_c n_k = 1    2    1    1    2     1   1    2     2     1
    # so sum_{c<k} n_c n_k delta^2 = 102, and over ordered pairs 204.
    # Observed: only (1,2) and (4,5) disagree, each once per ordering, so sum o_ck delta^2 = 4.
    # alpha = 1 - (N - 1) * 4 / 204 = 1 - 20/204 = 46/51.
    assert krippendorff_alpha_ordinal([[1, 2], [3, 3], [4, 5], [2]]) == pytest.approx(46 / 51)


def test_perfect_agreement_is_one() -> None:
    assert krippendorff_alpha_ordinal([[1, 1], [3, 3], [5, 5, 5]]) == pytest.approx(1.0)


def test_alpha_is_undefined_without_pairs_or_variation() -> None:
    assert krippendorff_alpha_ordinal([[1], [2], [5]]) is None  # no unit has two ratings
    assert krippendorff_alpha_ordinal([]) is None
    assert krippendorff_alpha_ordinal([[3, 3], [3, 3, 3]]) is None  # every value identical


def test_total_disagreement_is_below_chance() -> None:
    alpha = krippendorff_alpha_ordinal([[1, 5], [1, 5]])
    assert alpha is not None and alpha < 0


def _submit(store: RatingStore, rater: str, feature: int, cluster: tuple[int, str], summary: int) -> None:
    score, alternative = cluster
    store.submit(
        rater,
        feature,
        [Rating("cluster 1", "a ramp", score, alternative), Rating(SUMMARY_TARGET, "ramps", summary)],
        sae_weights_sha256="s",
    )


def test_study_agreement_splits_summary_from_cluster_ratings(tmp_path: Path) -> None:
    store = RatingStore(tmp_path / "ratings.sqlite")
    _submit(store, "alice", 1, (5, ""), 3)
    _submit(store, "bob", 1, (4, ""), 3)
    _submit(store, "alice", 2, (1, "a spike"), 4)
    _submit(store, "bob", 2, (2, "a spike"), 5)
    report = study_agreement(store.latest())

    cluster = report["cluster"]
    assert (cluster["ratings"], cluster["items"], cluster["items_with_multiple_raters"], cluster["raters"]) == (
        4,
        2,
        2,
        2,
    )
    assert cluster["mean_score"] == pytest.approx(3.0)
    assert cluster["histogram"] == {"1": 1, "2": 1, "3": 0, "4": 1, "5": 1}
    assert cluster["low_share"] == pytest.approx(0.5)
    assert cluster["krippendorff_alpha_ordinal"] == pytest.approx(krippendorff_alpha_ordinal([[5, 4], [1, 2]]))

    summary = report["summary"]
    assert summary["histogram"] == {"1": 0, "2": 0, "3": 2, "4": 1, "5": 1}
    assert summary["low_share"] == 0.0
    assert summary["mean_score"] == pytest.approx(3.75)

    everything = report["all"]
    assert everything["ratings"] == 8 and everything["items"] == 4
    assert everything["low_share"] == pytest.approx(0.25)
    assert everything["histogram"]["3"] == 2


def test_a_kind_nobody_rated_reports_empty_statistics(tmp_path: Path) -> None:
    store = RatingStore(tmp_path / "ratings.sqlite")
    store.submit("alice", 1, [Rating(SUMMARY_TARGET, "ramps", 4)], sae_weights_sha256="s")
    cluster = study_agreement(store.latest())["cluster"]
    assert cluster["ratings"] == 0
    assert cluster["mean_score"] is None and cluster["low_share"] is None
    assert cluster["krippendorff_alpha_ordinal"] is None
