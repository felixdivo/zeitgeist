"""What it means for an SAE latent to be dead, rare, common or dense, in one place.

Frequency is a question about the *tail* of the firing-rate distribution, so it is decided by a
per-latent firing **count** over a stated number of tokens (and series), never by "did it show up
in a small random sample". The counts and their denominators are what ``build-index`` stores (see
:mod:`zeitgeist.io.feature_firing_index`); the rate and the frequency-class verdict are derived from
them on read by :func:`zeitgeist.io.load_feature_properties`, so re-cutting a threshold below
re-renders reports instead of rebuilding checkpoints.

Four classes, ordered from silent to loud:

- ``dead`` — never fired on the corpus scan (``firing_count == 0``). Nothing to analyze.
- ``rare`` — fired, but below :data:`COMMON_MIN_FIRING_RATE`. Fires, but too seldom to trust a
  per-latent stage's read on it.
- ``common`` — at or above :data:`COMMON_MIN_FIRING_RATE`, at most once per series on average.
- ``dense`` — fires more than once per series on average (``firing_count`` exceeds the number of
  series scanned). The "once per series" cut is read off each checkpoint's own
  ``firing_denominator_series`` rather than hardcoded, because tokens-per-series is a model
  property -- the adapter's ``context_tokens``: its patch size, or for a fixed-grid model its full
  context. On the 1024-sample KernelSynth series that is 64 for chronos2/chronos2_synth/
  chronos_bolt (16-sample patches) and tirex/tirex2 (a fixed 2048-sample grid of 32), 32 for
  timesfm3/toto2/t0 (32-sample patches) and ttm_r3 (a fixed 2048-sample grid of 64), and 1024
  for flowstate -- so a fixed fraction like 1/64 would silently mean something different on each.

``common`` and ``dense`` together are exactly what earlier code called "live": every per-latent
stage (patch clustering, locality, captioning, export) keeps analyzing that same union under the
new names, deliberately excluding ``rare`` for the reason above -- a rare latent still fires too
seldom for those stages to say anything trustworthy about it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray

#: Ordered from silent to loud. ``pd.Categorical`` on this order is what lets a report sort or
#: color by frequency class without re-deriving the ranking each time.
FREQUENCY_CLASSES: tuple[str, str, str, str] = ("dead", "rare", "common", "dense")

#: The classes a per-latent stage actually analyzes -- everything earlier code called "live".
ANALYZED_CLASSES: tuple[str, str] = ("common", "dense")

# Roughly one firing per million tokens.
#
# Chosen, not tuned. Two floors have to be cleared for a latent to be worth calling common: it must
# be measurable, and the per-latent stages must have something to chew on. Over the shipping 1M-series
# corpus window (~64M tokens) this rate yields ~64 firing tokens -- above ``patch_clustering``'s
# 50-patch floor and far above the atlas's 6-series one -- while the count itself carries a ~12%
# Poisson standard error, so the common/rare call near the boundary is stable.
#
# It replaces an accidental threshold: liveness used to mean "fired at least once in a pool of
# 65,536 random tokens", i.e. a silent cut at ~1.5e-5 where a latent sitting exactly on the
# boundary was called dead 37% of the time (e^-1). Measured across six SAEs, the old rule and a
# 1e-5 cut agree to within a few latents, while 1e-6 recovers 269-2234 latents per SAE that do fire
# and were being discarded (today's ``rare``, not ``dead``).
#
# No flag: the report plots the common-or-above count across the whole threshold range, so any
# other cut is readable straight off that figure without recomputing anything.
COMMON_MIN_FIRING_RATE = 1e-6


def firing_rate(counts: NDArray[np.integer], denominator: int) -> NDArray[np.float64]:
    """Per-latent firing rate: ``counts / denominator``, or all-NaN if nothing was measured."""
    counts = np.asarray(counts, dtype=np.int64)
    if denominator <= 0:
        return np.full(counts.shape, np.nan, dtype=np.float64)
    return counts.astype(np.float64) / float(denominator)


def frequency_class(
    counts: NDArray[np.integer],
    denominator_tokens: int,
    denominator_series: int,
    *,
    threshold: float = COMMON_MIN_FIRING_RATE,
) -> pd.Categorical:
    """Which of :data:`FREQUENCY_CLASSES` each latent falls into.

    ``denominator_series`` is the number of series the corpus scan covered (not tokens): a latent
    with ``counts > denominator_series`` fired more than once per series on average, i.e. ``dense``.
    When ``denominator_series <= 0`` (older files, or a mask-derived count with no series attr),
    the dense/common distinction can't be drawn, so every latent that clears ``threshold`` is
    reported as ``common`` rather than guessing.
    """
    counts = np.asarray(counts, dtype=np.int64)
    rates = firing_rate(counts, denominator_tokens)
    labels = np.full(counts.shape, "rare", dtype=object)
    labels[counts == 0] = "dead"
    common_or_above = np.isfinite(rates) & (rates >= threshold)
    labels[common_or_above] = "common"
    if denominator_series > 0:
        labels[common_or_above & (counts > denominator_series)] = "dense"
    return pd.Categorical(labels, categories=FREQUENCY_CLASSES, ordered=True)


def is_frequent(
    counts: NDArray[np.integer], denominator: int, *, threshold: float = COMMON_MIN_FIRING_RATE
) -> NDArray[np.bool_]:
    """Which latents fire often enough to be worth a per-latent stage's attention.

    A latent is frequent (common or dense) when its firing rate is at or above ``threshold``.
    Comparing the *rate* rather than the count keeps the verdict comparable across corpora,
    windows and mask sample fractions, which all move the denominator. Dense latents always
    clear this too, since firing more than once per series implies a rate far above the floor.
    """
    rates = firing_rate(counts, denominator)
    return np.asarray(rates >= threshold, dtype=bool) & np.isfinite(rates)


def is_frequent_series(frame: pd.DataFrame) -> pd.Series:
    """``frame``'s frequency verdict as a boolean mask, from its ``frequency_class`` column.

    Falls back to "everything counts" when the column is absent (older frames, or ones built
    without firing counts), matching every other frequency-aware reader in the codebase.
    """
    if "frequency_class" not in frame:
        return pd.Series(True, index=frame.index)
    return frame["frequency_class"].isin(ANALYZED_CLASSES)


def relative_se(count: float) -> float:
    """Poisson relative standard error ``1/sqrt(n)`` of a firing count (NaN at zero).

    Firings are rare and roughly independent across tokens, so a latent with true rate ``r``
    measured over ``N`` tokens has a count close to Poisson(``rN``). This is how far the measured
    rate can be trusted; the report quotes it at the threshold, where it is the difference between
    a cut the measurement resolves and a coin flip.
    """
    return 1.0 / math.sqrt(count) if count > 0 else float("nan")


def expected_count_at(denominator: int, *, threshold: float = COMMON_MIN_FIRING_RATE) -> float:
    """Firings a latent sitting exactly on ``threshold`` is expected to show over ``denominator``.

    The one number that says whether a measurement can resolve the threshold at all: at an
    expected count of ~1 the verdict is a coin flip, at ~64 it is a ~12% band.
    """
    return float(threshold) * float(max(denominator, 0))


def dense_rate_threshold(denominator_tokens: int, denominator_series: int) -> float | None:
    """The firing rate that corresponds to exactly one firing per series, or ``None`` if unknown.

    This is what "dense" actually cuts on, read off the scan's own denominators rather than a
    fixed fraction like 1/64 -- tokens-per-series is a model property, so a fixed fraction means
    something different on every model family (see the module docstring).
    """
    if denominator_series <= 0 or denominator_tokens <= 0:
        return None
    return float(denominator_series) / float(denominator_tokens)


def counts_at_or_above(
    counts: NDArray[np.integer], denominator: int, thresholds: NDArray[np.float64]
) -> NDArray[np.int64]:
    """How many latents are at or above each of ``thresholds`` -- the report's sensitivity curve.

    Sorted-search rather than a comparison per threshold: the curve is plotted over a few hundred
    thresholds and ``counts`` is the full dictionary.
    """
    rates = np.sort(firing_rate(counts, denominator))
    rates = rates[np.isfinite(rates)]
    return (rates.shape[0] - np.searchsorted(rates, np.asarray(thresholds, dtype=np.float64), side="left")).astype(
        np.int64
    )
