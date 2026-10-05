"""Report section: how a Matryoshka/T-SAE checkpoint's population statistics split by latent group.

Matryoshka BatchTopK and T-SAE checkpoints partition their latents into nested prefix groups (see
:mod:`zeitgeist.features.latent_groups`); flat BatchTopK ones have none. Everything the rest of
``report.html`` already reports as one whole-SAE number -- liveness, mono/duo/poly, locality scope,
known-concept hits -- can be resolved *by group* instead, which is what this module renders as one
section, following the :mod:`zeitgeist.features.shape_browser` precedent of a separate module returning a
section's body HTML rather than growing ``features/report.py`` (1900+ lines) further.

Two things this module insists on everywhere, because a per-group breakdown that replaced the
whole-SAE view would be a strictly worse report:

1. **Additive, never a replacement.** The group table's last row is always ``"all latents"``,
   carrying the whole-SAE value of every column (from the ``summary`` the caller already computed
   -- never recomputed here, so it cannot drift from the rest of the report). Every figure draws
   the whole-SAE distribution as a thick grey reference series alongside the per-group ones.
2. **The math is stated, not implied.** Every figure carries a ``<p class='note'>`` recipe note
   giving the actual formula and its null value, in the spirit of ``features.report._locality_recipe_note``
   -- a reader must be able to tell a null result (nothing here, correctly) from a bug (nothing
   here, because something upstream broke).

Every figure degrades to being skipped -- never raises -- when its inputs are missing (no
``/locality``, no geometricity columns, no ``known_concept_auc``, no ``/firing_index``, no
multi-source ``/firing_by_source``, SAE weights that fail to load): a real checkpoint that never ran some stage still renders the section with
whatever figures it can. The group table itself never raises either; a cell with no defined value
renders ``"—"``. :func:`latent_groups_section` is the entry point.
"""

from __future__ import annotations

import html
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from zeitgeist.features.latent_groups import (
    NEAR_DUPLICATE_COSINE,
    FrequentDecoder,
    LatentGroups,
    persistence_by_latent,
)
from zeitgeist.features.positional import POSITION_CLASSES
from zeitgeist.features.summary import (
    GroupLatentSummary,
    LatentSummary,
    hop_scope_label,
    known_concept_counts,
    median_frequent_firing_rate,
    ordered_scope_labels,
    summarize_latents_by_group,
)
from zeitgeist.frequency import (
    COMMON_MIN_FIRING_RATE,
    FREQUENCY_CLASSES,
    dense_rate_threshold,
    is_frequent_series,
)
from zeitgeist.io import load_firing_by_source, read_properties_attrs
from zeitgeist.io.corpus_scan import FiringBySource
from zeitgeist.report_html import (
    FREQUENCY_CLASS_COLORS,
    GEOMETRICITY_COLORS,
    NOT_CLASSIFIED_COLOR,
    POSITION_COLORS,
    FigureSink,
    apply_plot_theme,
    draw_boxplot,
    draw_firing_rate_hist,
    draw_frequency_thresholds,
    draw_max_activation_hist,
    fmt_number,
    fmt_percent,
    html_table,
    kv_table,
    scope_palette,
)

if TYPE_CHECKING:
    from zeitgeist.saes.evaluation import CoreEvalMetrics

logger = logging.getLogger("feature_report")

#: Lag-1 firing-autocorrelation cut above which a group's indexed latents count as "persistent" in
#: the group table -- the headline stat; the ``groups_persistence`` figure shows the full spread
#: this collapses. ``phi``'s null value is 0 (temporally independent firing), so this is a small
#: positive margin above that null, not a "most latents pass" bar.
PERSISTENT_PHI = 0.1

# Canonical stacking order for the composition figure's geometricity/position/frequency panels --
# fixed rather than data-derived, so a latent's class sits in the same left-to-right position (and
# gets the same color) on every report, matching GEOMETRICITY_COLORS / POSITION_COLORS /
# FREQUENCY_CLASS_COLORS.
_GEOMETRICITY_ORDER = ("mono", "duo", "poly")
_FREQUENCY_ORDER = FREQUENCY_CLASSES

_ALL_LATENTS = "all latents"


# --------------------------------------------------------------------------------------------
# Small formatting helpers
# --------------------------------------------------------------------------------------------


def _share_cell(numerator: int, denominator: int) -> str:
    """``"27.3% (80/293)"`` -- a share cell that always carries its own denominator.

    ``"—"`` when the denominator is non-positive: no data, not a zero share. The denominators
    behind these cells can be small (a few hundred latents in one group of a real T-SAE), so a
    bare percentage would be misleading on its own.
    """
    if denominator <= 0:
        return "—"
    return f"{fmt_percent(numerator / denominator)} ({numerator}/{denominator})"


def _index_range(start: int, stop: int) -> str:
    return f"[{start}:{stop}]"


def _short_label(groups: LatentGroups, group: int) -> str:
    """``"g0"``, or ``"g0 · temporal"`` for T-SAE's group 0 -- the group-table's compact label.

    Deliberately shorter than :attr:`LatentGroups.labels`, which also carries the index range;
    that range is its own table column here, so repeating it in the group cell would be redundant.
    """
    label = f"g{group}"
    if group == 0 and groups.is_temporal:
        label += " · temporal"
    return label


# --------------------------------------------------------------------------------------------
# Header note + group map
# --------------------------------------------------------------------------------------------


def _header_html(groups: LatentGroups, metrics: CoreEvalMetrics | None) -> str:
    group_sizes = ", ".join(
        f"{html.escape(label)} ({size} latents)" for label, size in zip(groups.labels, groups.sizes, strict=True)
    )
    info: dict[str, object] = {
        "architecture": groups.architecture,
        "k": groups.k,
        "d_sae": groups.d_sae,
        "groups": group_sizes,
    }
    sentence = ""
    if groups.is_temporal:
        info["temporal_offset"] = groups.extra.get("temporal_offset")
        info["temperature"] = groups.extra.get("temperature")
        info["contrastive_coefficient"] = groups.extra.get("contrastive_coefficient")
        sentence = (
            f" T-SAE's temporal contrastive loss acted on group 0 ({html.escape(groups.labels[0])}) only -- every "
            "other group is trained purely on the nested Matryoshka reconstruction objective."
        )
    prefix_note = ""
    if metrics is not None and metrics.prefix_fvu_curve:
        prefix_note = (
            " The nested-prefix reconstruction curve this partition's training objective actually optimizes "
            "(FVU decoding only latents <code>[0, w)</code> at each boundary <code>w</code>) is plotted in the "
            "Reconstruction section, not here."
        )
    context = (
        "<p class='context'>Matryoshka/T-SAE latent groups are nested prefixes of the latent index: training "
        "required latents <code>[0, w)</code> to already reconstruct the input at every recorded boundary "
        f"<code>w</code>, so an earlier group carries more of the reconstruction on its own.{sentence}{prefix_note}"
        "</p>"
    )
    return context + kv_table(info)


# --------------------------------------------------------------------------------------------
# Persistence / duplication data, loaded once and shared between the table and the figures
# --------------------------------------------------------------------------------------------

# (feature_ids, phi, lift, group_of, lag)
_Persistence = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]


def _persistence_lag(groups: LatentGroups) -> int:
    """The lag persistence is measured at here: T-SAE's ``temporal_offset`` (the lag its
    contrastive loss pairs tokens at), else 1 -- the whole-SAE Frequency figure always uses 1."""
    raw = groups.extra.get("temporal_offset", 1)
    try:
        return max(1, int(raw))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1


def _load_persistence(sae_dir: Path, groups: LatentGroups) -> _Persistence | None:
    """``persistence_by_latent`` mapped through ``groups.group_of``, or ``None`` if unavailable.

    Degrades to ``None`` -- rather than raising -- whenever ``/firing_index`` is absent (the
    build-index stage never ran, or predates it) or otherwise unreadable, which is exactly the
    condition ``persistence_by_latent`` itself has no other way to signal.
    """
    lag = _persistence_lag(groups)
    try:
        feature_ids, phi, lift = persistence_by_latent(sae_dir, lag=lag)
    except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
        logger.warning("Skipping latent-group persistence: %s", exc)
        return None
    group_of = groups.group_of(feature_ids)
    return feature_ids, phi, lift, group_of, lag


# --------------------------------------------------------------------------------------------
# Group table
# --------------------------------------------------------------------------------------------


def _duplication_cell(group: int, decoder: FrequentDecoder | None) -> str:
    """Share of a group's common/dense latents whose max |cos| to an EARLIER group clears the cut.

    ``"—"`` for group 0 (no earlier group exists to compare against, not a zero share) and
    whenever decoder weights were unavailable (``decoder is None``).
    """
    if group == 0 or decoder is None:
        return "—"
    mask = decoder.groups.group_of(decoder.ids) == group
    hits = int(np.sum(decoder.max_cosine_to_earlier[mask] > NEAR_DUPLICATE_COSINE))
    return _share_cell(hits, int(mask.sum()))


def _duplication_cell_all(decoder: FrequentDecoder | None) -> str:
    """The "all latents" row's near-duplicate cell: max |cos| to any OTHER common/dense latent (no
    group notion applies at the whole-SAE level, so this is
    :func:`~zeitgeist.features.latent_groups.max_cosine_by_latent` rather than the per-earlier-group
    definition every other cell in this column uses)."""
    if decoder is None:
        return "—"
    hits = int(np.sum(decoder.max_cosine > NEAR_DUPLICATE_COSINE))
    return _share_cell(hits, len(decoder.max_cosine))


def _persistence_cell(group: int | None, persistence: _Persistence | None) -> str:
    """Share of (a group's, or -- when ``group`` is ``None`` -- every) indexed latent with
    ``phi > PERSISTENT_PHI``. ``"—"`` when persistence was never computed or nothing was indexed."""
    if persistence is None:
        return "—"
    _ids, phi, _lift, group_of, _lag = persistence
    mask = group_of == group if group is not None else np.ones(len(phi), dtype=bool)
    values = phi[mask]
    hits = int(np.sum(values > PERSISTENT_PHI))
    return _share_cell(hits, int(mask.sum()))


def _group_row(
    gs: GroupLatentSummary, groups: LatentGroups, persistence: _Persistence | None, decoder: FrequentDecoder | None
) -> list[object]:
    s = gs.summary
    return [
        _short_label(groups, gs.group),
        _index_range(gs.start, gs.stop),
        gs.stop - gs.start,
        _share_cell(s.n_dead, s.n_latents),
        _share_cell(s.n_rare, s.n_latents),
        _share_cell(s.n_common, s.n_latents),
        _share_cell(s.n_dense, s.n_latents),
        fmt_number(gs.median_frequent_firing_rate),
        _share_cell(s.mono, s.n_geometricity_classified),
        _share_cell(s.duo, s.n_geometricity_classified),
        _share_cell(s.scope_counts.get(hop_scope_label(0), 0), s.n_locality_classified),
        _share_cell(gs.known_concept_hits, gs.known_concept_scored),
        _duplication_cell(gs.group, decoder),
        _persistence_cell(gs.group, persistence),
    ]


def _all_latents_row(
    frame: pd.DataFrame,
    summary: LatentSummary,
    persistence: _Persistence | None,
    decoder: FrequentDecoder | None,
) -> list[object]:
    hits, scored = known_concept_counts(frame)
    return [
        _ALL_LATENTS,
        _index_range(0, summary.n_latents),
        summary.n_latents,
        _share_cell(summary.n_dead, summary.n_latents),
        _share_cell(summary.n_rare, summary.n_latents),
        _share_cell(summary.n_common, summary.n_latents),
        _share_cell(summary.n_dense, summary.n_latents),
        fmt_number(median_frequent_firing_rate(frame)),
        _share_cell(summary.mono, summary.n_geometricity_classified),
        _share_cell(summary.duo, summary.n_geometricity_classified),
        _share_cell(summary.scope_counts.get(hop_scope_label(0), 0), summary.n_locality_classified),
        _share_cell(hits, scored),
        _duplication_cell_all(decoder),
        _persistence_cell(None, persistence),
    ]


_GROUP_TABLE_HEADERS = (
    "group",
    "index range",
    "size",
    "dead %",
    "rare %",
    "common %",
    "dense %",
    "median common/dense firing rate",
    "mono %",
    "duo %",
    "hop-0 %",
    "concept match %",
    "near-duplicate %",
)


def _group_table_html(
    frame: pd.DataFrame,
    groups: LatentGroups,
    summary: LatentSummary,
    group_summaries: list[GroupLatentSummary],
    persistence: _Persistence | None,
    decoder: FrequentDecoder | None,
) -> str:
    rows = [_group_row(gs, groups, persistence, decoder) for gs in group_summaries]
    rows.append(_all_latents_row(frame, summary, persistence, decoder))
    lag = _persistence_lag(groups)
    headers = [*_GROUP_TABLE_HEADERS, f"persistent % (lag {lag})"]
    context = (
        "<p class='context'>One row per latent group, plus a final <b>all latents</b> row carrying the "
        "whole-SAE value of every column -- the same numbers the rest of this report already uses, so a "
        "per-group breakdown never replaces that reference point. dead/rare/common/dense are shares of the "
        "group's own size (:mod:`zeitgeist.frequency`); mono/duo are shares of the geometricity stage's "
        "classified population, hop-0 of the locality stage's, concept match of common/dense latents the "
        "known-concepts corpus scored; every share cell prints its own denominator alongside the percentage. "
        f"persistent % is the share of indexed latents with lag-{lag} <code>phi &gt; {PERSISTENT_PHI:g}</code>"
        + (
            " (the lag is T-SAE's <code>temporal_offset</code>, so it can differ from the Frequency section's "
            "lag-1 figure)"
            if groups.is_temporal
            else ""
        )
        + ".</p>"
    )
    return context + f"<div class='wide'>{html_table(rows, headers=headers)}</div>"


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------


def _ecdf(ax, values: np.ndarray, *, color: str, label: str, linewidth: float = 1.6) -> bool:
    """Draw one ECDF over the finite ``values``; returns whether anything was drawn."""
    values = values[np.isfinite(values)]
    if not len(values):
        return False
    ax.ecdf(values, color=color, linewidth=linewidth, label=f"{label} (n={len(values)})")
    return True


def _groups_firing_rate_figure(frame: pd.DataFrame, groups: LatentGroups, sink: FigureSink) -> str | None:
    if "firing_rate" not in frame or "frequency_class" not in frame:
        return None
    ids = frame["feature_id"].to_numpy(dtype=np.int64) if "feature_id" in frame else np.arange(len(frame))
    frequent_mask = is_frequent_series(frame).to_numpy()
    if not frequent_mask.any():
        return None
    rates = frame["firing_rate"].to_numpy(dtype=np.float64)
    group_of = groups.group_of(ids)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    palette = sns.color_palette("muted", groups.n_groups)
    drawn = False
    for g in range(groups.n_groups):
        mask = frequent_mask & (group_of == g)
        drawn |= _ecdf(ax, rates[mask], color=palette[g], label=groups.labels[g])
    drawn |= _ecdf(ax, rates[frequent_mask], color="#888888", label=_ALL_LATENTS, linewidth=2.6)
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xscale("log")
    draw_frequency_thresholds(ax, COMMON_MIN_FIRING_RATE, None)
    ax.set_xlabel("Firing Rate (Log)")
    ax.set_ylabel("Share of Common/Dense Latents at or Below")
    ax.set_title("Common/Dense Firing-Rate Distribution by Group")
    ax.legend(fontsize=7.5, loc="best")
    note = (
        "<p class='note'>Per group: step ECDF of <code>firing_rate = firing_count / denominator</code> "
        "restricted to common/dense latents (x log-scaled); the thick grey line is the same curve over "
        "every common/dense latent, ignoring groups. The dashed line marks "
        f"<code>frequency.COMMON_MIN_FIRING_RATE</code> = {COMMON_MIN_FIRING_RATE:g}, the common/rare cut "
        "itself -- every curve here starts at that rate by construction, since a latent below it is rare, "
        "not common/dense.</p>"
    )
    return note + sink.embed(
        fig,
        "groups_firing_rate",
        caption="Per-group common/dense-latent firing-rate ECDF, against the whole-SAE reference (thick grey).",
    )


def _groups_duplication_figure(decoder: FrequentDecoder | None, groups: LatentGroups, sink: FigureSink) -> str | None:
    if decoder is None:
        return None
    earlier_max, whole_max = decoder.max_cosine_to_earlier, decoder.max_cosine
    group_of_frequent = groups.group_of(decoder.ids)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    palette = sns.color_palette("muted", groups.n_groups)
    drawn = False
    # Only the "vs an earlier group" curve per group, plus the whole-SAE reference. The
    # own-group curve was drawn too and tracked its solid twin almost exactly, so on a
    # four-group Matryoshka SAE the figure carried eight near-coincident lines and a legend
    # over a third of the axes. The question this figure exists to answer -- do later groups
    # re-learn directions the earlier ones already hold -- needs only the solid curves.
    for g in range(groups.n_groups):
        mask = group_of_frequent == g
        drawn |= _ecdf(ax, earlier_max[mask], color=palette[g], label=f"{groups.labels[g]} vs earlier")
    drawn |= _ecdf(ax, whole_max, color="#888888", label=_ALL_LATENTS, linewidth=2.6)
    if not drawn:
        plt.close(fig)
        return None
    ax.axvline(
        NEAR_DUPLICATE_COSINE,
        color="#E45756",
        linestyle=":",
        linewidth=1.4,
        label=f"near-duplicate cut = {NEAR_DUPLICATE_COSINE:g}",
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"Max $|\cos\theta|$ to Another Common/Dense Latent's Decoder Row")
    ax.set_ylabel("Share of Common/Dense Latents at or Below")
    ax.set_title("Decoder-Direction Near-Duplication by Group")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    note = (
        "<p class='note'>Per group: step ECDF of <code>max_cosine_to_earlier_groups(W_dec, ids, groups)</code> "
        "over common/dense latents -- the largest |cosine| between a latent's decoder row and that of any "
        "common/dense latent in an EARLIER group. The grey reference is "
        "<code>max_cosine_by_latent(W_dec)</code> over every common/dense latent, ignoring groups. Null value: "
        f"0 (orthogonal decoder directions); the dotted line at {NEAR_DUPLICATE_COSINE:g} is "
        "<code>latent_groups.NEAR_DUPLICATE_COSINE</code>, the near-duplicate call the group table's "
        '"near-duplicate %" column uses. Group 0 has no earlier group, so it draws no curve. A curve that '
        "stays left of the dotted line says this group learned its own directions rather than re-learning the "
        "ones already held by the groups nested inside it.</p>"
    )
    return note + sink.embed(
        fig,
        "groups_duplication",
        caption="How close each group's decoder directions come to one an earlier group already holds, "
        "against the whole-SAE baseline (grey).",
    )


def _groups_persistence_figure(persistence: _Persistence | None, groups: LatentGroups, sink: FigureSink) -> str | None:
    if persistence is None:
        return None
    _ids, phi, lift, group_of, lag = persistence
    if not len(phi):
        return None

    labels = [*groups.labels, _ALL_LATENTS]
    phi_by_group = [phi[group_of == g] for g in range(groups.n_groups)] + [phi]
    lift_by_group = [lift[group_of == g] for g in range(groups.n_groups)] + [lift]
    phi_by_group = [d[np.isfinite(d)] for d in phi_by_group]
    lift_by_group = [d[np.isfinite(d)] for d in lift_by_group]
    if not any(len(d) for d in phi_by_group):
        return None

    palette = [*sns.color_palette("muted", groups.n_groups), "#888888"]
    fig, (ax_phi, ax_lift) = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, data, null_value, ylabel, title in (
        (ax_phi, phi_by_group, 0.0, r"$\phi$", rf"Persistence: $\phi$ (Lag={lag})"),
        (ax_lift, lift_by_group, 1.0, "Lift", f"Persistence: Lift (Lag={lag})"),
    ):
        draw_boxplot(ax, data, labels, palette)
        ax.axhline(null_value, color="#E45756", linestyle="--", linewidth=1.2, label=rf"null $= {null_value:g}$")
        if ax is ax_phi:
            # The boxes alone under-sell a two-group T-SAE, whose medians sit close together while
            # the share of genuinely persistent latents differs by nearly twenty points. That share
            # is the group table's "persistent %" column, so print it where the shapes are compared.
            ax.axhline(
                PERSISTENT_PHI, color="#4C78A8", linestyle=":", linewidth=1.2, label=rf"$\phi = {PERSISTENT_PHI:g}$"
            )
            # Anchored in axes fraction, not data coordinates: the boxes hide outliers, so the
            # data maximum routinely sits above the visible y-limit and an annotation placed
            # there lands outside the figure.
            for position, values in enumerate(data, start=1):
                if not len(values):
                    continue
                share = 100.0 * float(np.mean(values > PERSISTENT_PHI))
                ax.annotate(
                    f"{share:.0f}%",
                    (position, 0.98),
                    xycoords=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    fontweight="bold",
                    color="#4C78A8",
                )
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        ax.legend(fontsize=8)
    fig.suptitle("Temporal Firing Persistence by Group")
    note = (
        f"<p class='note'>Per indexed latent: <code>phi</code> is the lag-{lag} correlation of the binary firing "
        "indicator (the phi coefficient), <code>lift</code> is <code>P(fire at t+lag | fire at t) / "
        "P(fire at t+lag)</code>, both from <code>latent_groups.persistence_by_latent</code> over "
        "<code>/firing_index</code>. Null values: <code>phi == 0</code> and <code>lift == 1</code> both mean "
        "firings are temporally independent at this lag; clustered (bursty) firing pushes both above their "
        f'null. The dotted line at phi = {PERSISTENT_PHI:g} is the group table\'s "persistent %" cut, and the '
        "percentage above each box is that group's share of indexed latents clearing it.</p>"
    )
    lag_source = (
        " The lag is this T-SAE's temporal_offset, the one its contrastive loss pairs tokens at, so it can differ "
        "from the lag-1 whole-SAE persistence figure in the Frequency section."
        if groups.is_temporal
        else ""
    )
    return note + sink.embed(
        fig,
        "groups_persistence",
        caption=f"Per-group temporal firing persistence at lag {lag} against an 'all latents' reference box."
        + lag_source,
    )


def _category_shares(
    frame: pd.DataFrame, groups: LatentGroups, column: str, order: list[str] | None
) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """``(order, counts, totals)`` for a categorical ``/properties`` column, one row per group plus
    "all latents", or ``None`` when the column is absent or entirely empty (the stage never ran).
    """
    if column not in frame:
        return None
    values = frame[column].astype(str)
    non_empty = values != ""
    if not non_empty.any():
        return None
    ids = frame["feature_id"].to_numpy(dtype=np.int64) if "feature_id" in frame else np.arange(len(frame))
    group_of = groups.group_of(ids)
    resolved_order = order if order is not None else ordered_scope_labels(dict.fromkeys(values[non_empty]))

    rows = [values[non_empty & (group_of == g)].value_counts() for g in range(groups.n_groups)]
    rows.append(values[non_empty].value_counts())
    counts = np.array([[int(row.get(label, 0)) for label in resolved_order] for row in rows], dtype=np.int64)
    totals = counts.sum(axis=1)
    return resolved_order, counts, totals


def _groups_composition_figure(frame: pd.DataFrame, groups: LatentGroups, sink: FigureSink) -> str | None:
    panels: list[tuple[str, str, dict[str, str], tuple[list[str], np.ndarray, np.ndarray]]] = []
    for column, title, order, palette in (
        ("frequency_class", "Frequency Class", list(_FREQUENCY_ORDER), FREQUENCY_CLASS_COLORS),
        ("scope_label", "Locality Scope", None, None),
        ("geometricity_label", "Geometricity Class", list(_GEOMETRICITY_ORDER), GEOMETRICITY_COLORS),
        ("position_class", "Position Class", list(POSITION_CLASSES), POSITION_COLORS),
    ):
        stats = _category_shares(frame, groups, column, order)
        if stats is None:
            continue
        resolved_order, _counts, _totals = stats
        resolved_palette = palette if palette is not None else scope_palette(resolved_order)
        panels.append((column, title, resolved_palette, stats))
    if not panels:
        return None

    labels = [*groups.labels, _ALL_LATENTS]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 0.55 * len(labels) + 2.3))
    axes = np.atleast_1d(axes)
    for ax, (_column, title, palette, (order, counts, totals)) in zip(axes, panels, strict=True):
        fractions = np.divide(
            counts, totals[:, None], out=np.zeros(counts.shape, dtype=np.float64), where=totals[:, None] > 0
        )
        left = np.zeros(len(labels))
        for j, label in enumerate(order):
            ax.barh(
                y, fractions[:, j], left=left, color=palette.get(label, NOT_CLASSIFIED_COLOR), label=label, height=0.62
            )
            left += fractions[:, j]
        for row, total in enumerate(totals):
            ax.text(1.02, row, f"n={int(total)}", va="center", ha="left", fontsize=7.5, color="#444444")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 1.22)
        ax.set_xlabel("Share")
        ax.set_title(title)
        ax.legend(fontsize=6.5, loc="lower right")
    fig.suptitle("Per-Group Composition")
    note = (
        "<p class='note'>Each bar is a 100%-stacked share of that group's population classified by the named "
        "stage (<code>frequency_class</code> / <code>scope_label</code> / <code>geometricity_label</code> / "
        "<code>position_class</code>, empty-string latents excluded); <code>n</code> to the right of each bar "
        "is that denominator. A panel is dropped outright when its column is absent or entirely empty -- the "
        "stage never ran.</p>"
    )
    return note + sink.embed(
        fig,
        "groups_composition",
        caption="Per-group composition across whichever of frequency class, locality scope, geometricity "
        "class and position class this run has.",
    )


def _groups_firing_rate_hist_figure(
    frame: pd.DataFrame, groups: LatentGroups, denominator_tokens: int, denominator_series: int, sink: FigureSink
) -> str | None:
    """Whole-SAE firing-rate histogram (the same figure the Frequency section draws), stacked by
    latent group instead of by frequency class.

    Additive by construction rather than by an extra reference series: summing the stack at any
    bin recovers exactly the whole-SAE histogram, so this never needs a separate grey "all
    latents" line the way the ECDF and boxplot figures above it do.
    """
    if "firing_rate" not in frame or "feature_id" not in frame:
        return None
    ids = frame["feature_id"].to_numpy(dtype=np.int64)
    rates = frame["firing_rate"].to_numpy(dtype=np.float64)
    if not (rates > 0).any():
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    draw_firing_rate_hist(
        ax,
        rates,
        groups.group_of(ids),
        range(groups.n_groups),
        colors=sns.color_palette("muted", groups.n_groups).as_hex(),
        labels=groups.labels,
        dense_threshold=dense_rate_threshold(denominator_tokens, denominator_series),
    )
    ax.legend(fontsize=7.5, loc="best")
    ax.set_title("Firing-Rate Distribution by Group")
    note = (
        "<p class='note'>Stacked histogram of <code>log10(firing_rate)</code> over every latent that fired at "
        "least once (dead latents excluded -- no rate to place on a log axis), colored by latent group; the "
        "stack's total height at each bin is the same whole-SAE histogram the Frequency section draws above. "
        "The dashed/dotted lines mark the common and dense thresholds respectively.</p>"
    )
    return note + sink.embed(
        fig,
        "groups_firing_rate_hist",
        caption="Per-latent firing-rate distribution (log scale), stacked by latent group.",
    )


def _groups_max_activation_hist_figure(frame: pd.DataFrame, groups: LatentGroups, sink: FigureSink) -> str | None:
    """Whole-SAE max-activation histogram (the same figure the Frequency section draws), stacked
    by latent group instead of by frequency class -- see :func:`_groups_firing_rate_hist_figure`
    for why no separate whole-SAE reference series is needed.
    """
    if "max_activation" not in frame or "feature_id" not in frame:
        return None
    ids = frame["feature_id"].to_numpy(dtype=np.int64)
    vals = frame["max_activation"].to_numpy(dtype=np.float64)
    if not (np.isfinite(vals) & (vals > 0)).any():
        return None

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    draw_max_activation_hist(
        ax,
        vals,
        groups.group_of(ids),
        range(groups.n_groups),
        colors=sns.color_palette("muted", groups.n_groups).as_hex(),
        labels=groups.labels,
    )
    ax.legend(fontsize=7.5, loc="best")
    ax.set_title("Max-Activation Distribution by Group")
    note = (
        "<p class='note'>Stacked histogram of per-latent maximum activation over every token of the scanned "
        "window (latents with no finite positive maximum excluded), colored by latent group; the stack's "
        "total height at each bin is the same whole-SAE histogram the Frequency section draws above.</p>"
    )
    return note + sink.embed(
        fig,
        "groups_max_activation_hist",
        caption="Per-latent maximum activation, stacked by latent group.",
    )


# --------------------------------------------------------------------------------------------
# The same two histograms, split by data-mix component (/firing_by_source)
# --------------------------------------------------------------------------------------------

_ALL_SOURCES = "All Sources"


def _load_by_source(sae_dir: Path, groups: LatentGroups) -> FiringBySource | None:
    """``/firing_by_source`` when it holds a split worth drawing, else ``None`` (never raises).

    Absent on a single-source or legacy corpus and on every checkpoint indexed before the group
    existed (it appears on the next ``build-index --force``) -- the split figures then simply do
    not render.
    """
    try:
        by_source = load_firing_by_source(sae_dir)
    except (OSError, KeyError, ValueError) as exc:
        logger.warning("Skipping the by-source split: %s", exc)
        return None
    if by_source is None or len(by_source.labels) < 2:
        return None
    if by_source.fired_tokens.shape[1] != groups.d_sae:
        logger.warning(
            "Skipping the by-source split: it covers %d latents, the groups %d",
            by_source.fired_tokens.shape[1],
            groups.d_sae,
        )
        return None
    return by_source


def _shared_edges(values: list[np.ndarray], marks: list[float], bins: int = 40) -> np.ndarray:
    """One set of bin edges over every panel's values (plus exact edges at ``marks``), so every
    panel and the grey reference outline count latents into identical bins and their heights compare."""
    pooled = np.concatenate([v[np.isfinite(v)] for v in values])
    return np.unique(np.concatenate([np.histogram_bin_edges(pooled, bins=bins), np.asarray(marks, dtype=float)]))


_SOURCE_COLUMNS = 3
#: The split max-activation axis stops at ``_MAX_ACTIVATION_CLIP_MARGIN`` x the pooled 99th
#: percentile, but only when the largest value lies more than ``_MAX_ACTIVATION_TAIL_FACTOR`` x past
#: that -- on a real T-SAE a dozen latents out of ~800 stretched the axis to twice the bulk's extent.
_MAX_ACTIVATION_CLIP_MARGIN = 1.1
_MAX_ACTIVATION_TAIL_FACTOR = 1.5


def _source_axes(n_sources: int):
    """One panel per source, at most three to a row, sharing the y axis so heights compare."""
    ncols = min(n_sources, _SOURCE_COLUMNS)
    nrows = math.ceil(n_sources / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.4 * nrows + 0.6), sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[n_sources:]:
        ax.set_visible(False)
    return fig, flat[:n_sources]


def _finish_source_panel(ax, index: int, title: str, n_silent: int, *, extra: str = "") -> None:
    """Title (the source label over its counts) and the y label on the first column only.

    The count names the latents that fire on some other source but never on this one -- the ones a
    stack shorter than the grey outline is missing. It sits in the title, not the plot: inside, it
    covered the tallest bars at one end of the axis or the other.
    """
    ax.set_title(f"{title}\n{n_silent:,} latents fire only on other sources{extra}", fontsize=10)
    if index % _SOURCE_COLUMNS:
        ax.set_ylabel("")


_PER_PANEL_LEGEND = "Dense Threshold"


def _finish_source_figure(fig, axes, title: str) -> None:
    """One figure legend under the panels for what every panel shares (groups, the grey outline, the
    common cut); the one per-source entry, the dense cut, stays in its own panel. Per-panel copies of
    the shared entries were wide enough to squeeze the axes and collide with their neighbours'."""
    handles, labels = axes[0].get_legend_handles_labels()
    shared = [(h, label) for h, label in zip(handles, labels, strict=True) if not label.startswith(_PER_PANEL_LEGEND)]
    for ax in axes:
        own = [
            (h, label)
            for h, label in zip(*ax.get_legend_handles_labels(), strict=True)
            if label.startswith(_PER_PANEL_LEGEND)
        ]
        if own:
            ax.legend(*zip(*own, strict=True), fontsize=7, loc="upper left")
    fig.legend(*zip(*shared, strict=True), loc="lower center", ncol=len(shared), fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def _groups_firing_rate_by_source_figure(
    frame: pd.DataFrame, groups: LatentGroups, by_source: FiringBySource | None, sink: FigureSink
) -> str | None:
    """:func:`_groups_firing_rate_hist_figure` once per data-mix component, against the whole mix."""
    if by_source is None or "firing_rate" not in frame:
        return None
    rates = by_source.firing_rates  # (n_sources, d_sae)
    if not (rates > 0).any():
        return None
    whole = frame["firing_rate"].to_numpy(dtype=np.float64)
    whole_log = np.log10(whole[whole > 0])
    dense = [
        dense_rate_threshold(int(tokens), int(series))
        for tokens, series in zip(by_source.finite_tokens, by_source.finite_series, strict=True)
    ]
    marks = [float(np.log10(COMMON_MIN_FIRING_RATE))] + [float(np.log10(d)) for d in dense if d]
    edges = _shared_edges([np.log10(r[r > 0]) for r in rates] + [whole_log], marks)
    group_of = groups.group_of(np.arange(groups.d_sae))
    fires_anywhere = by_source.fired_tokens.sum(axis=0) > 0
    colors = sns.color_palette("muted", groups.n_groups).as_hex()

    fig, axes = _source_axes(len(by_source.labels))
    for i, ax in enumerate(axes):
        draw_firing_rate_hist(
            ax,
            rates[i],
            group_of,
            range(groups.n_groups),
            colors=colors,
            labels=groups.labels,
            dense_threshold=dense[i],
            bins=edges,
        )
        ax.hist(whole_log, bins=edges, histtype="step", color="#888888", linewidth=2.6, label=_ALL_SOURCES)
        ax.set_xlim(edges[-1], edges[0])  # one span in every panel, still most frequent on the left
        n_silent = int((fires_anywhere & (by_source.fired_tokens[i] == 0)).sum())
        _finish_source_panel(ax, i, by_source.labels[i], n_silent)
    _finish_source_figure(fig, axes, "Firing-Rate Distribution by Group, per Data-Mix Component")
    note = (
        "<p class='note'>One panel per data-mix component <code>s</code> of the probing corpus (its "
        "<code>source_id</code>, labelled from <code>probing_sources</code>): stacked histogram of "
        "<code>log10(rate_s)</code>, <code>rate_s = firing_count[s] / firing_denominator_tokens[s]</code> from "
        "<code>/firing_by_source</code> -- a latent's firings on the series that came from <code>s</code>, over "
        "those series' finite tokens -- across every latent that fired on <code>s</code>, colored by latent group. "
        "The thick grey outline is the whole-mix histogram above (<code>/properties</code> "
        "<code>firing_rate</code>), on the same bins in every panel. Null value: if firing did not depend on "
        "which component a series came from, <code>rate_s == firing_rate</code> for every latent and each stack "
        "would trace the grey outline, up to Poisson noise near the floor <code>1 / firing_denominator_tokens[s]"
        "</code>. A stack shifted left (right) of the outline fires more (less) often on that component; a stack "
        "shorter than it is missing the latents named in the panel, which fire only on other components. The "
        "dashed line is the common threshold, the dotted one this component's own dense threshold "
        "(<code>firing_denominator_series[s] / firing_denominator_tokens[s]</code>, one firing per series).</p>"
    )
    return note + sink.embed(
        fig,
        "groups_firing_rate_hist_by_source",
        caption="Per-latent firing rate on each data-mix component alone, stacked by latent group, against "
        "the whole-mix distribution (grey outline).",
    )


def _groups_max_activation_by_source_figure(
    frame: pd.DataFrame, groups: LatentGroups, by_source: FiringBySource | None, sink: FigureSink
) -> str | None:
    """:func:`_groups_max_activation_hist_figure` once per data-mix component, against the whole mix."""
    if by_source is None or "max_activation" not in frame:
        return None
    per_source = by_source.max_activation  # (n_sources, d_sae)
    shown = np.isfinite(per_source) & (per_source > 0)
    if not shown.any():
        return None
    whole = frame["max_activation"].to_numpy(dtype=np.float64)
    whole = whole[np.isfinite(whole) & (whole > 0)]
    values = [row[mask] for row, mask in zip(per_source, shown, strict=True)] + [whole]
    # A handful of outliers stretches this axis until the bulk sits in a few bars, so clip the axis
    # past the pooled 99th percentile when the tail is that long, and name what fell off it.
    pooled = np.concatenate(values)
    clip = float(np.quantile(pooled, 0.99)) * _MAX_ACTIVATION_CLIP_MARGIN
    if pooled.max() <= clip * _MAX_ACTIVATION_TAIL_FACTOR:
        clip = float("inf")
    edges = _shared_edges([v[v <= clip] for v in values], [])
    group_of = groups.group_of(np.arange(groups.d_sae))
    fires_anywhere = shown.any(axis=0)
    colors = sns.color_palette("muted", groups.n_groups).as_hex()

    fig, axes = _source_axes(len(by_source.labels))
    for i, ax in enumerate(axes):
        draw_max_activation_hist(
            ax, per_source[i], group_of, range(groups.n_groups), colors=colors, labels=groups.labels, bins=edges
        )
        ax.hist(whole, bins=edges, histtype="step", color="#888888", linewidth=2.6, label=_ALL_SOURCES)
        ax.set_xlim(edges[0], edges[-1])
        off_scale = int((per_source[i][shown[i]] > clip).sum())
        extra = f"; {off_scale:,} beyond {clip:.3g} (off-scale)" if np.isfinite(clip) else ""
        _finish_source_panel(ax, i, by_source.labels[i], int((fires_anywhere & ~shown[i]).sum()), extra=extra)
    _finish_source_figure(fig, axes, "Max-Activation Distribution by Group, per Data-Mix Component")
    note = (
        "<p class='note'>One panel per data-mix component <code>s</code>: stacked histogram of "
        "<code>max_activation[s]</code> from <code>/firing_by_source</code> -- a latent's largest activation on "
        "any token of the series that came from <code>s</code> -- across latents with a positive maximum there, "
        "colored by latent group. The thick grey outline is the whole-mix histogram above (<code>/properties"
        "</code> <code>max_activation</code>, which is the max over components), on the same bins in every panel. "
        "Null value: if activation strength did not depend on the component, every stack would trace the grey "
        "outline. Since the whole-mix value is the maximum over components, no latent sits right of its own "
        "whole-mix value; a stack shifted left is a component that never drives its latents as hard. When a few "
        "outliers would stretch the axis, it is cut at 1.1x the pooled 99th percentile and each panel's title "
        "counts the latents beyond it.</p>"
    )
    return note + sink.embed(
        fig,
        "groups_max_activation_hist_by_source",
        caption="Per-latent maximum activation on each data-mix component alone, stacked by latent group, "
        "against the whole-mix distribution (grey outline).",
    )


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


def latent_groups_section(
    sae_dir: Path,
    frame: pd.DataFrame,
    groups: LatentGroups,
    summary: LatentSummary,
    sink: FigureSink,
    metrics: CoreEvalMetrics | None,
    decoder: FrequentDecoder | None,
) -> str:
    """Body HTML for the report's "Latent groups" section.

    ``summary`` is the whole-SAE :class:`~zeitgeist.features.summary.LatentSummary` the rest of the
    report already computed -- passed in, not recomputed, so the "all latents" reference row can
    never disagree with the sections around it. Every figure here degrades to being skipped, never
    raises, when its own inputs (``/locality``, geometricity columns, ``known_concept_auc``,
    ``/firing_index``, a multi-source ``/firing_by_source``, loadable SAE weights) are missing.

    ``decoder`` is the caller's :func:`~zeitgeist.features.latent_groups.load_frequent_decoder`
    result, loaded with these same ``groups`` (``None`` when the weights did not load): the report
    shares one decoder and its one cosine pass between this section and its own whole-SAE
    duplication figure, so neither the weights nor the ~37s pass is repeated here.
    """
    if decoder is not None and decoder.groups != groups:
        raise ValueError("decoder was loaded without (or with different) latent groups")
    # Idempotent -- safe even though features/report.py's report build already called this once
    # before reaching this section. Called here too so this module's own figures render correctly
    # (theme, palette, math notation) even when invoked standalone, outside that report build.
    apply_plot_theme()
    group_summaries = summarize_latents_by_group(frame, sae_dir, groups)
    persistence = _load_persistence(sae_dir, groups)
    attrs = read_properties_attrs(sae_dir)
    denominator_tokens = int(attrs.get("firing_denominator_tokens", 0) or 0)
    denominator_series = int(attrs.get("firing_denominator_series", 0) or 0)
    by_source = _load_by_source(sae_dir, groups)

    body = _header_html(groups, metrics)
    body += _group_table_html(frame, groups, summary, group_summaries, persistence, decoder)

    for fig_html in (
        _groups_firing_rate_hist_figure(frame, groups, denominator_tokens, denominator_series, sink),
        _groups_firing_rate_by_source_figure(frame, groups, by_source, sink),
        _groups_max_activation_hist_figure(frame, groups, sink),
        _groups_max_activation_by_source_figure(frame, groups, by_source, sink),
        _groups_firing_rate_figure(frame, groups, sink),
        _groups_duplication_figure(decoder, groups, sink),
        _groups_persistence_figure(persistence, groups, sink),
        _groups_composition_figure(frame, groups, sink),
    ):
        if fig_html:
            body += f"<div class='figures-stacked'>{fig_html}</div>"
    return body


__all__ = ["PERSISTENT_PHI", "latent_groups_section"]
