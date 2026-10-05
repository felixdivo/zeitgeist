"""Summary statistics and inter-rater agreement of the caption study's latest ratings.

Reported separately for the two kinds of caption a rater scores — the feature's summary title and
its per-cluster phrases — and for both together (the whole-study view). Agreement is Krippendorff's
alpha with the ordinal metric, over the items (one caption of one feature) that at least two raters
scored: alpha = 1 - D_o / D_e, observed over chance-expected disagreement, so alpha = 1 is perfect
agreement and alpha = 0 is agreement at chance level.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from zeitgeist.study.ratings import LOW_SCORE, SCORES, SUMMARY_TARGET


def krippendorff_alpha_ordinal(units: Iterable[Sequence[int]], values: Sequence[int] = SCORES) -> float | None:
    """Krippendorff's alpha (ordinal metric) via the coincidence matrix.

    Each unit's value pairs are weighted by ``1 / (m_u - 1)`` before pooling, so units with more
    raters do not dominate. The ordinal distance between values ``c ≤ k`` is
    ``(Σ_{g=c}^{k} n_g - (n_c + n_k)/2)²``, with ``n_g`` the pooled count of value ``g``.

    Returns:
        alpha, or ``None`` when it is undefined: no unit has two ratings, or every pairable rating
        carries the same value (no variation, so no chance-expected disagreement to compare against).
    """
    index = {value: i for i, value in enumerate(values)}
    coincidence = np.zeros((len(values), len(values)))
    for unit in units:
        if len(unit) < 2:
            continue
        counts = np.bincount([index[value] for value in unit], minlength=len(values)).astype(float)
        coincidence += (np.outer(counts, counts) - np.diag(counts)) / (len(unit) - 1)
    marginals = coincidence.sum(axis=1)
    total = marginals.sum()
    if total < 2:
        return None
    cumulative = np.concatenate(([0.0], np.cumsum(marginals)))
    positions = np.arange(len(values))
    low, high = np.minimum.outer(positions, positions), np.maximum.outer(positions, positions)
    span = cumulative[high + 1] - cumulative[low]
    distance = (span - (marginals[low] + marginals[high]) / 2) ** 2
    observed = (coincidence * distance).sum()
    expected = (np.outer(marginals, marginals) * distance).sum() / (total - 1)
    if expected == 0:
        return None
    return float(1 - observed / expected)


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    scores = frame["score"].astype(int)
    units = frame.groupby(["feature_id", "target"])["score"].apply(list)
    return {
        "ratings": len(frame),
        "items": len(units),
        "items_with_multiple_raters": int((units.map(len) >= 2).sum()),
        "raters": int(frame["rater_id"].nunique()),
        "mean_score": float(scores.mean()) if len(scores) else None,
        "histogram": {str(value): int((scores == value).sum()) for value in SCORES},
        "low_share": float((scores <= LOW_SCORE).mean()) if len(scores) else None,
        "krippendorff_alpha_ordinal": krippendorff_alpha_ordinal(units.tolist()),
    }


def study_agreement(latest: pd.DataFrame) -> dict[str, Any]:
    """Per-kind and overall statistics of :meth:`~zeitgeist.study.ratings.RatingStore.latest`'s rows."""
    is_summary = latest["target"] == SUMMARY_TARGET
    return {
        "all": _summary(latest),
        "summary": _summary(latest[is_summary]),
        "cluster": _summary(latest[~is_summary]),
    }
