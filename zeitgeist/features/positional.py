"""Positional fingerprints of SAE features: *where* in the series does a feature fire?

Built on the offline :class:`~zeitgeist.io.feature_firing_index.FeatureFiringIndex`, whose
stored ``SeriesHit``s already carry each feature's per-token activation. We reduce every
feature to a positional *profile* (firing mass vs. normalized position), one bin per token
position, plus a few scalars, so that position-specialized features (e.g. "always at the end")
can be ranked and visualized across thousands of features at once.

Each stored hit is one series and contributes exactly one row to the average, so a series in
which the feature fires at many positions spreads mass over those positions without being
over-weighted relative to a series that fires once — which is the positional distribution we
want. See :class:`~zeitgeist.io.corpus_scan.SeriesHit` for the sampling contract this rests on.
"""

import numpy as np

from zeitgeist.io.feature_firing_index import FeatureFiringIndex

CONCENTRATION_THRESHOLD = 0.15  # below this, a feature's firing is called position-agnostic ("spread")
EDGE_FRACTION = 0.33  # center of mass within this fraction of a boundary -> "start"/"end", else "mid"
#: Every value :func:`classify_position` returns, in display order (left to right along the series).
POSITION_CLASSES: tuple[str, ...] = ("start", "mid", "end", "spread")


def feature_positional_profiles(firing_index: FeatureFiringIndex, feature_ids, n_tokens: int) -> np.ndarray:
    """Per-feature positional profile: firing mass as a function of position in the series.

    Each feature's stored firing examples are averaged over hits, one bin per token position,
    and each row is L1-normalized into a positional distribution (a row with no mass becomes
    uniform). Mass is weighted by activation magnitude rather than by bare occurrence, so a
    position the feature merely brushes does not count the same as one it fires hard on.

    Args:
        firing_index: Loaded feature-firing index.
        feature_ids:   Features to profile (e.g. ``firing_index.feature_ids``).
        n_tokens:     Tokens per series (``firing_index.n_tokens``).

    Returns:
        Array of shape ``(len(feature_ids), n_tokens)``; row ``i`` is feature
        ``feature_ids[i]``'s positional profile.

    NOTE: positions are on the raw fixed token grid, so "end of the series" is conflated with
    "end of the padded grid". A refinement would normalize each hit by the finite extent of its
    signal (see ``token_indices_to_signal_indices`` in ``zeitgeist.io.token_alignment``).
    """
    feature_ids = [int(n) for n in feature_ids]
    hits_by_nid = firing_index.hits_for_many(feature_ids)

    profiles = np.zeros((len(feature_ids), n_tokens), dtype=np.float64)
    for i, nid in enumerate(feature_ids):
        hits = hits_by_nid[nid]
        if not hits:
            continue
        stack = np.stack([h.token_activation.astype(np.float64) for h in hits])
        profiles[i] = stack.mean(axis=0)

    row_sums = profiles.sum(axis=1, keepdims=True)
    uniform = np.full(profiles.shape[1], 1.0 / profiles.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(row_sums > 0, profiles / np.where(row_sums > 0, row_sums, 1.0), uniform)


def positional_metrics(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce each positional profile to ``(mean_position, concentration, peak_bin)``.

    - ``mean_position`` in [0, 1]: center of mass (~0 start, ~1 end, ~0.5 middle/agnostic).
    - ``concentration`` in [0, 1]: ``1 - entropy/log(n_bins)`` (tight region -> 1, uniform -> 0).
    - ``peak_bin``: index of the strongest bin.
    """
    profiles = np.asarray(profiles, dtype=np.float64)
    n_bins = profiles.shape[1]

    row_sums = profiles.sum(axis=1, keepdims=True)
    p = np.where(row_sums > 0, profiles / np.where(row_sums > 0, row_sums, 1.0), 1.0 / n_bins)

    centers = (np.arange(n_bins) + 0.5) / n_bins
    mean_position = p @ centers

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log(p), 0.0)
    entropy = -(p * log_p).sum(axis=1)
    concentration = 1.0 - entropy / np.log(n_bins) if n_bins > 1 else np.ones(profiles.shape[0])

    peak_bin = profiles.argmax(axis=1).astype(int)
    return mean_position, concentration, peak_bin


def classify_position(
    mean_position: np.ndarray,
    concentration: np.ndarray,
    *,
    conc_threshold: float = CONCENTRATION_THRESHOLD,
    edge: float = EDGE_FRACTION,
) -> np.ndarray:
    """Bucket features into ``{"start", "mid", "end", "spread"}`` from their positional scalars.

    A feature is ``"spread"`` (position-agnostic) when ``concentration < conc_threshold``;
    otherwise it is ``"start"`` / ``"end"`` when its center of mass falls within ``edge`` of a
    boundary, else ``"mid"``.
    """
    mean_position = np.asarray(mean_position)
    concentration = np.asarray(concentration)
    out = np.where(mean_position < edge, "start", np.where(mean_position > 1.0 - edge, "end", "mid"))
    return np.where(concentration < conc_threshold, "spread", out)
