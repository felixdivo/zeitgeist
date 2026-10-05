"""One shared summary of an SAE's latent population.

The comparison plots (:mod:`zeitgeist.compare.checkpoints`) and the per-SAE HTML report
(:mod:`zeitgeist.features.report`) both need to say how many latents are dead/rare/common/dense,
mono/duo/poly, or locally scoped -- this module is the one place those category boundaries are
defined (including the known-concept AUC cut, :data:`KNOWN_CONCEPT_AUC_HIT`), so the outputs
cannot drift apart on what each category means. :func:`summarize_latents_by_group` slices that
same definition per Matryoshka/T-SAE latent group (:mod:`zeitgeist.features.latent_groups`) instead of
re-deriving any of it, so a per-group breakdown and the whole-SAE one always agree on how a
latent is counted.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from zeitgeist.features.latent_groups import LatentGroups
from zeitgeist.frequency import is_frequent_series
from zeitgeist.io import (
    group_exists,
    load_locality_example_counts,
    load_locality_scores,
    read_group_attrs,
    scatter_column,
)
from zeitgeist.locality.methods import ALPHA, RHO, critical_fraction

# The known-concept AUC a common/dense latent must clear to count as a "hit" -- kept beside the
# other category boundaries (mono/duo/poly, the binomial locality cut) this module owns.
KNOWN_CONCEPT_AUC_HIT = 0.9


@dataclass(frozen=True)
class LatentSummary:
    """Aggregate counts over one SAE's latents, all derived from ``/properties`` (+ ``/locality``)."""

    n_latents: int
    n_dead: int
    n_rare: int
    n_common: int
    n_dense: int
    mono: int
    duo: int
    poly: int
    too_few_patches: int
    scope_counts: dict[str, int]
    untestable: int

    @property
    def n_frequent(self) -> int:
        """Common + dense -- what earlier code called ``n_live`` (:mod:`zeitgeist.frequency`)."""
        return self.n_common + self.n_dense

    @property
    def n_geometricity_classified(self) -> int:
        """Latents the geometricity stage actually classified: mono + duo + poly + too_few_patches.

        Not ``n_frequent``: geometricity only classifies latents present in ``/firing_index``, a
        population that ``n_frequent`` now outstrips on any checkpoint not yet re-scanned under
        firing-count-based frequency classes (see :mod:`zeitgeist.frequency`). A fraction taken
        over this count means "share of latents geometricity actually looked at" in both regimes,
        and after a full re-scan the two populations coincide, so the fraction reduces to what it
        used to mean.
        """
        return self.mono + self.duo + self.poly + self.too_few_patches

    @property
    def n_locality_classified(self) -> int:
        """Latents the locality stage actually classified -- sum of :attr:`scope_counts`.

        Same rationale as :attr:`n_geometricity_classified`, with one difference: locality selects
        the same common/dense population but may *subsample* it (``--n-features``), so this stays
        at or below ``n_frequent`` by design rather than only until a re-scan. A share taken over
        it is "share of the latents locality actually tested", which is the only thing the
        numerator supports.
        """
        return sum(self.scope_counts.values())


@dataclass(frozen=True)
class GroupLatentSummary:
    """One Matryoshka/T-SAE latent group's slice of :func:`summarize_latents`, plus the two
    per-group numbers (median common/dense firing rate, known-concept hit rate) that only make
    sense computed *within* a group rather than pooled across the whole SAE.
    """

    group: int
    label: str
    start: int
    stop: int
    summary: LatentSummary
    median_frequent_firing_rate: float  # NaN when the group has no common/dense latents
    known_concept_hits: int  # common/dense and known_concept_auc >= KNOWN_CONCEPT_AUC_HIT
    known_concept_scored: int  # common/dense and finite known_concept_auc -- the denominator


def summarize_latents(frame: pd.DataFrame, sae_path: Path, *, bars: np.ndarray | None = None) -> LatentSummary:
    """Summarize one SAE's latent population from its ``load_feature_properties`` frame.

    ``bars`` is the optional per-``d_sae``-latent critical-fraction array from
    :func:`critical_fraction_by_latent`, indexed by ``feature_id``. Pass it in when summarizing a
    *subset* of the population (see :func:`summarize_latents_by_group`) so a group's
    ``untestable`` count is read off exactly the same per-latent verdicts the whole-SAE summary
    uses, rather than re-deriving them from a length check run against the subset's own (smaller)
    row count -- the length check :func:`binomial_bars` makes only holds for the whole-SAE
    population, so calling it on a slice silently reports zero untestable latents instead of the
    true count. Left ``None`` (the default), the whole-SAE case is unchanged: this function
    derives the array itself via :func:`critical_fraction_by_latent`.
    """
    n_latents = len(frame)
    class_counts = frame["frequency_class"].value_counts() if "frequency_class" in frame else {}
    n_dead = int(class_counts.get("dead", 0))
    n_rare = int(class_counts.get("rare", 0))
    n_common = int(class_counts.get("common", 0))
    n_dense = int(class_counts.get("dense", 0))
    label_counts = frame["geometricity_label"].value_counts() if "geometricity_label" in frame else {}
    status_counts = frame["geometricity_status"].value_counts() if "geometricity_status" in frame else {}

    scope_counts: dict[str, int] = {}
    untestable = 0
    if "scope_label" in frame and group_exists(sae_path, "locality"):
        labels = frame.loc[frame["scope_label"].astype(str) != "", "scope_label"].astype(str)
        counts = labels.value_counts()
        scope_counts = {label: int(counts[label]) for label in ordered_scope_labels(counts.index)}
        if bars is None:
            bars = critical_fraction_by_latent(sae_path, n_latents)
        if bars is not None:
            own_bars = np.asarray(bars)[frame["feature_id"].to_numpy(dtype=np.int64)]
            untestable = int(np.sum(own_bars > 1))

    return LatentSummary(
        n_latents=n_latents,
        n_dead=n_dead,
        n_rare=n_rare,
        n_common=n_common,
        n_dense=n_dense,
        mono=int(label_counts.get("mono", 0)),
        duo=int(label_counts.get("duo", 0)),
        poly=int(label_counts.get("poly", 0)),
        too_few_patches=int(status_counts.get("too_few_patches", 0)),
        scope_counts=scope_counts,
        untestable=untestable,
    )


def summarize_latents_by_group(frame: pd.DataFrame, sae_path: Path, groups: LatentGroups) -> list[GroupLatentSummary]:
    """One :class:`GroupLatentSummary` per latent group, in group order.

    Slices ``frame`` with each ``groups.mask(i)`` and calls :func:`summarize_latents` on the
    slice, sharing one :func:`critical_fraction_by_latent` array across every group so each
    group's ``untestable`` count uses the exact same per-latent verdicts the whole-SAE summary
    does -- see :func:`summarize_latents` for why that has to be shared rather than recomputed
    per slice. Category boundaries (mono/duo/poly, scope, untestable) are never re-derived here.
    """
    bars = critical_fraction_by_latent(sae_path, groups.d_sae)
    labels = groups.labels
    results: list[GroupLatentSummary] = []
    start = 0
    for group, stop in enumerate(groups.boundaries):
        sub = frame.loc[groups.mask(group)]
        summary = summarize_latents(sub, sae_path, bars=bars)
        hits, scored = known_concept_counts(sub)
        results.append(
            GroupLatentSummary(
                group=group,
                label=labels[group],
                start=start,
                stop=int(stop),
                summary=summary,
                median_frequent_firing_rate=median_frequent_firing_rate(sub),
                known_concept_hits=hits,
                known_concept_scored=scored,
            )
        )
        start = int(stop)
    return results


def known_concept_counts(frame: pd.DataFrame) -> tuple[int, int]:
    """``(hits, scored)`` over common/dense latents: hits have ``known_concept_auc >=`` the cut.

    ``scored`` is the denominator -- common/dense latents with a finite ``known_concept_auc``
    (the known-concepts corpus scores every common/dense latent it ran, NaN for the rest).
    Degrades to ``(0, 0)`` when the frame carries neither column, e.g. a checkpoint whose
    known-concepts stage never ran.
    """
    if "known_concept_auc" not in frame or "frequency_class" not in frame:
        return 0, 0
    frequent_auc = frame.loc[is_frequent_series(frame), "known_concept_auc"].to_numpy(dtype=np.float64)
    finite = frequent_auc[np.isfinite(frequent_auc)]
    scored = int(finite.shape[0])
    hits = int(np.sum(finite >= KNOWN_CONCEPT_AUC_HIT))  # a latent exactly at the cut is a hit
    return hits, scored


def median_frequent_firing_rate(frame: pd.DataFrame) -> float:
    """Median ``firing_rate`` over ``frame``'s common/dense latents; NaN when there are none or the
    frame carries no frequency columns. The one definition behind the group table's per-group and
    "all latents" cells."""
    if "frequency_class" not in frame or "firing_rate" not in frame:
        return float("nan")
    rates = frame.loc[is_frequent_series(frame), "firing_rate"]
    return float(rates.median()) if len(rates) else float("nan")


def hop_scope_label(hop: int) -> str:
    """The ``scope_label`` of a latent local at ``hop`` preserved hops, e.g. ``"hop 0"``."""
    return f"hop {int(hop)}"


def is_hop_scope(label: str) -> bool:
    """Whether ``label`` is a local ``"hop N"`` scope (rather than ``nonlocal`` or empty)."""
    return label.startswith("hop ")


def ordered_scope_labels(index) -> list[str]:
    hops = sorted((s for s in index if is_hop_scope(s)), key=lambda s: int(s.split()[-1]))
    rest = [s for s in index if not is_hop_scope(s)]
    return hops + rest


def binomial_bars(sae_path: Path, n_features: int) -> np.ndarray | None:
    """Per-feature survival fraction the binomial test demands, one entry per row of ``scores``.

    There is no single threshold to draw. :func:`zeitgeist.locality.methods.binomial_local_decision`
    tests each latent at its *own* number of indexed firing examples, so a latent the index holds
    fewer examples for must clear a *higher* fraction to reach the same exact critical count --
    which is precisely why the decision is taken in counts. ``/locality/example_counts`` is the
    only source for those per-latent counts: an earlier version of this function fell back to a
    single recorded sample size, applied uniformly, for files that predated that dataset. That
    fallback retested every latent at a count it was not actually measured with -- at a small
    enough uniform count the critical fraction exceeds 1 for *every* latent, which reads as "no
    latent could ever have passed" even though the real per-latent counts used to classify most of
    them were larger. Backward compatibility is not a goal, so a file without the per-latent
    counts now gets no bars at all rather than a fabricated uniform one.

    Returns ``None`` when nothing on file pins the test down (missing ``/locality``, or
    ``/locality/example_counts`` absent or not aligned to ``n_features``), and otherwise an array
    whose entries are NaN for latents with no examples (never tested).
    """
    rho_alpha = _locality_rho_alpha(sae_path)
    if rho_alpha is None:
        return None
    rho, alpha = rho_alpha
    with contextlib.suppress(FileNotFoundError):  # absent only; a lock/IO error must raise, not read as 0
        stored = load_locality_example_counts(sae_path)
        if stored is not None and len(stored) == n_features:
            return critical_fraction(np.asarray(stored, dtype=np.int64), rho=rho, alpha=alpha)
    return None


def critical_fraction_by_latent(sae_path: Path, d_sae: int) -> np.ndarray | None:
    """``binomial_bars`` scattered onto the full ``d_sae`` latent index via
    ``/locality/feature_ids``. NaN for latents locality never tested. Computed once and
    sliceable by any subset, so a per-group count uses the same rule as the whole-SAE one.

    Where :func:`binomial_bars` validates itself with a length check against whatever population
    the *caller* happens to be holding -- correct only when that population is the whole SAE --
    this instead places each ``/locality`` row at its own ``feature_id`` in a dense length-``d_sae``
    array, so any subsequent subset (any boolean mask over latent index) reads off the exact same
    per-latent verdict the whole-SAE summary would, with no length coincidence required. Returns
    ``None`` under the same conditions :func:`binomial_bars` does: no ``/locality`` group, or no
    ``/locality/example_counts`` on file.
    """
    rho_alpha = _locality_rho_alpha(sae_path)
    if rho_alpha is None:
        return None
    rho, alpha = rho_alpha
    with contextlib.suppress(FileNotFoundError):  # absent only; a lock/IO error must raise, not read as 0
        counts = load_locality_example_counts(sae_path)
        if counts is None:
            return None
        feature_ids, _scope, _scores, _scope_labels = load_locality_scores(sae_path)
        bars = critical_fraction(np.asarray(counts, dtype=np.int64), rho=rho, alpha=alpha)
        return scatter_column(int(d_sae), feature_ids, bars, fill=np.nan)
    return None


def _locality_rho_alpha(sae_path: Path) -> tuple[float, float] | None:
    """``(rho, alpha)`` the binomial locality test was run with, or ``None`` without a
    ``/locality`` group at all -- shared by :func:`binomial_bars` and
    :func:`critical_fraction_by_latent`, which otherwise differ only in how they scope the result.
    """
    attrs = read_group_attrs(sae_path, "locality")
    if not attrs:
        return None
    return _attr_float(attrs, "rho", RHO), _attr_float(attrs, "alpha", ALPHA)


def _attr_float(attrs: Mapping[str, object], key: str, default: float) -> float:
    try:
        value = float(attrs[key])  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


__all__ = [
    "KNOWN_CONCEPT_AUC_HIT",
    "GroupLatentSummary",
    "LatentSummary",
    "binomial_bars",
    "critical_fraction_by_latent",
    "hop_scope_label",
    "is_hop_scope",
    "known_concept_counts",
    "median_frequent_firing_rate",
    "ordered_scope_labels",
    "summarize_latents",
    "summarize_latents_by_group",
]
