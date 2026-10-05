"""Render one self-contained HTML page from a `cluster_sweep.h5` — which clustering to ship.

`measure-geometricity` clusters a feature's max-activating patches, and `caption-features` then
consumes exactly those clusters. So a single clustering configuration decides both the
`mono`/`duo`/`poly` verdict and what the captioning LLM is ever shown, and that configuration was
never compared against its alternatives. This page is what a researcher reads to settle that.

Deliberately, **no configuration is the reference**. Scoring every alternative against the one that
happens to ship answers the wrong question: it makes a configuration good by resembling the
incumbent, and the incumbent perfect by construction. So every agreement number here is symmetric —
an Adjusted Rand Index between two alternatives, or the share of features two settings label alike.
One configuration is named: :data:`zeitgeist.clustering.sweep.SHIPPING_CONFIG`, which the header spells
out as what the pipeline runs today and which is where every one-at-a-time ray holds the four knobs
it is not varying, so that each ray reads as "what moving this one knob costs me here". That is the
whole of its privilege — nothing on this page is scored against it.

The reading order follows from that. Which knobs are even load-bearing first, then each knob
one-at-a-time, then the two axes that interact (metric x cut) as a grid, then what all of it does to
the two *downstream* consumers — the geometricity label and captioning's cluster selection — because
that, not silhouette, is what a configuration is finally judged on. The interactive cluster browser
and the honest cost axis (DTW is three orders of magnitude slower than Euclidean) close the page.

Nothing here re-clusters, opens the corpus or reads `feature_analysis.h5`: every number comes from
the stored partitions, so the page is cheap to re-render and provably about the same partitions
the sweep measured. :func:`build_sweep_report` is the entry point, and writes exactly one file.
"""

from __future__ import annotations

import html
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never touch a display, safe under CLI/tests
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zeitgeist.clustering.patches import shape_normalize
from zeitgeist.clustering.sweep import (
    AXIS_VALUES,
    GEO_THRESHOLD_DEFAULTS,
    GEO_THRESHOLD_RAYS,
    LABEL_DIVERSE_OUTLIER,
    LABEL_DIVERSE_SMALL,
    LEGACY_CAPTION,
    METRICS,
    SHIPPING_CONFIG,
    SweepArtifact,
    SweepConfig,
    axis_mean_agreement,
    caption_outcomes,
    cluster_size_matrix,
    geometricity_labels,
    load_sweep,
    ofat_axis_configs,
    pairwise_ari_per_feature,
    sensitivity_from_axes,
)
from zeitgeist.features.captioning import MAX_CAPTIONED_CLUSTERS
from zeitgeist.report_html import (
    CLUSTER_COLORS,
    COMPOSITION_STRIP_CSS,
    COMPOSITION_STRIP_JS,
    SHAPE_CHART_JS,
    Page,
    apply_plot_theme,
    dataframe_table,
    draw_boxplot,
    embed_svg,
    figures_block,
    figures_block_stacked,
    fill_template,
    fmt_duration,
    fmt_number,
    fmt_percent,
    html_table,
    json_script,
    kv_table,
    load_asset,
    round_number,
    round_shape,
    title_case,
)

logger = logging.getLogger("cluster_sweep")

#: Where a one-at-a-time axis pins the four knobs it is not varying. A ray has to start somewhere,
#: and it starts at what the pipeline ships, because that is the held-constant part a reader already
#: knows the meaning of — so each ray answers "what does moving this one knob cost me". That is the
#: only role it plays here: nothing on this page is scored against it.
PINNED_KNOBS: dict[str, object] = {
    "metric": SHIPPING_CONFIG.metric.name,
    "cut": SHIPPING_CONFIG.cut_name,
    "linkage_method": SHIPPING_CONFIG.linkage_method,
    "min_cluster_fraction": SHIPPING_CONFIG.min_cluster_fraction,
    "mad_label": SHIPPING_CONFIG.mad_name,
}

#: Display order per knob is the sweep's own `AXIS_VALUES`, so the two cannot drift apart; the
#: artifact stores configurations anchors-first, which reads as noise.
CUT_ORDER: tuple[str, ...] = AXIS_VALUES["cut"]
FORCED_CUTS: tuple[str, ...] = tuple(cut for cut in CUT_ORDER if cut.startswith("k"))
FACTOR_CUTS: tuple[str, ...] = tuple(cut for cut in CUT_ORDER if cut.startswith("f"))
MAD_ORDER: tuple[str, ...] = AXIS_VALUES["mad_label"]

AXIS_TITLES: dict[str, str] = {
    "metric": "metric",
    "cut": "cut",
    "linkage_method": "linkage",
    "min_cluster_fraction": "min cluster share",
    "mad_label": "outlier MAD",
}

#: How each knob's values are spelled on an axis or in a matrix header.
AXIS_LABELS: dict[str, object] = {
    "metric": str,
    "cut": str,
    "linkage_method": str,
    "min_cluster_fraction": lambda value: f"min {value:.0%}",
    "mad_label": lambda value: f"MAD {value}",
}

#: The three geometricity verdicts in the order every figure stacks and colours them, worst-case
#: last. Written once because the bars, the scatter and the label mix all have to agree on it.
VERDICTS: tuple[str, str, str] = ("mono", "duo", "poly")
#: One colour per verdict, positional against `VERDICTS`. A slice of the one shared palette, not a
#: hand-picked reordering, so it stays in sync if `report_html.CLUSTER_COLORS` ever changes.
VERDICT_COLORS: tuple[str, str, str] = CLUSTER_COLORS[:3]

#: What each threshold is compared against, spelled as the comparison itself — the panel titles are
#: the one place a reader learns that the duo threshold is on the *sum* of the top two shares and
#: not on the runner-up alone, which is precisely what the old four-threshold rule was ambiguous
#: about.
THRESHOLD_TITLES: dict[str, str] = {
    "mono_threshold": r"Mono: Top1 $\geq$ This",
    "duo_threshold": r"Duo: Top1 + Top2 $\geq$ This",
}

SHAPE_DECIMALS = 2
BROWSER_BUDGET_BYTES = 8_000_000

#: Distance-matrix timings are reported per this many features. Per-feature seconds are too small
#: a unit to plan a run with — an SAE has thousands of latents, not one.
COST_FEATURES = 1000

#: A cluster holding less than this share of a feature's patches is not drawn: at 40 features and
#: 38 configurations the browser is already ~9000 charts, and a 0.4% cluster is a rounding error
#: that costs a card. What is dropped is always declared in the column footer. The diverse bucket
#: is exempt — see `_browser_payload` — since it is drawn unconditionally, not ranked by size.
MIN_BROWSER_FRACTION = 0.02
#: Choices offered by the browser's "members" control for how many sampled patches to overlay per
#: cluster; `None` means every member the shared pool has for that cluster. `8` (index 2) is the
#: historical default — enough to see whether the medoid is a fair stand-in for its cluster, few
#: enough to stay legible behind it.
BROWSER_SAMPLE_OPTIONS: tuple[int | None, ...] = (0, 4, 8, 16, 32, 64, None)
BROWSER_SAMPLES_DEFAULT_INDEX = BROWSER_SAMPLE_OPTIONS.index(8)
#: When a cluster's members barely overlap the pool, how many extra members to add so the "all"
#: option still has something to draw — unrelated to the UI options above, just enough that a
#: thin cluster is not stuck showing one curve.
BROWSER_SAMPLE_EXTENSION = 8
#: Patches shipped per browsable feature for those samples to point into. Every cluster of every
#: configuration draws from this one pool, so a curve is inlined once however many clusters show
#: it; the cap is what keeps 40 features' worth of members to a few MB rather than a few tens.
BROWSER_POOL = 256


# --------------------------------------------------------------------------------------------
# Small formatting / selection helpers
# --------------------------------------------------------------------------------------------


def _diverse_last(rank: pd.Series) -> pd.Series:
    """Sort key putting the diverse bucket (rank ``-1``) after every real cluster.

    Infinity, not a large integer: a finite sentinel silently stops working the day a feature
    has that many clusters, and nothing about this sort would say so. Built through numpy rather
    than ``Series.where``, which would try (and noisily fail) to downcast the key back to int.
    """
    values = np.asarray(rank, dtype=float)
    return pd.Series(np.where(values >= 0, values, np.inf), index=rank.index)


def _finite(values: object) -> pd.Series:
    """``values`` as floats with every non-finite entry dropped.

    The pandas reductions over it (``.mean()``, ``.median()``) are ``NaN`` for an empty series
    and, unlike ``np.nanmean``, say so quietly -- a report over a degenerate sweep would
    otherwise warn dozens of times for the same ``NaN``.
    """
    series = pd.Series(np.asarray(values, dtype=float))
    return series[np.isfinite(series)]


def _unavailable(text: str) -> str:
    return f"<p class='context optional-missing'>{html.escape(text)}</p>"


def _no_data(what: str) -> str:
    """Placeholder for a figure whose numbers are all missing — say so rather than drop it.

    A silently absent figure and a figure the sweep could not produce look identical to a reader,
    and only one of them is a finding.
    """
    return _unavailable(f"{what}: not available — no finite values in this sweep.")


def _hold(frame: pd.DataFrame, **fixed: object) -> pd.DataFrame:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in fixed.items():
        mask &= (frame[column] == value).to_numpy()
    return frame.loc[mask]


def _vary(frame: pd.DataFrame, *axes: str) -> pd.DataFrame:
    """The one-at-a-time slice: every knob except ``axes`` held at `PINNED_KNOBS`."""
    return _hold(frame, **{knob: value for knob, value in PINNED_KNOBS.items() if knob not in axes})


def _metric_order(frame: pd.DataFrame) -> list[str]:
    """Metric names in the sweep's own order (families adjacent), restricted to what is present."""
    present = set(frame["metric"].astype(str))
    return [spec.name for spec in METRICS if spec.name in present]


def _present(order: Sequence[object], values: pd.Series) -> list[object]:
    seen = set(values)
    return [value for value in order if value in seen]


def _joined(artifact: SweepArtifact) -> pd.DataFrame:
    """The metrics table with every knob of its configuration attached, ready to slice.

    ``n_clusters`` becomes a float column with the ``-1`` "this metric was infeasible for this
    feature" sentinel turned into ``NaN``, so no median is silently dragged down by a row that
    never produced a partition.
    """
    frame = artifact.metrics.merge(artifact.configs, on="config", how="left", validate="many_to_one")
    frame["valid"] = frame["n_clusters"] >= 0
    frame["n_clusters"] = frame["n_clusters"].astype(float).where(frame["valid"])
    mad = frame["outlier_mad_multiplier"].to_numpy(dtype=float)
    frame["mad_label"] = np.where(np.isfinite(mad), [f"{value:g}" for value in mad], "off")
    return frame


def _grid(
    frame: pd.DataFrame,
    values: str,
    index: str,
    columns: str,
    index_order: Sequence[object],
    column_order: Sequence[object],
    aggfunc: str = "median",
) -> pd.DataFrame:
    if frame.empty or values not in frame:
        return pd.DataFrame()
    table = frame.pivot_table(index=index, columns=columns, values=values, aggfunc=aggfunc)
    return table.reindex(index=list(index_order), columns=list(column_order))


def _feature_config_grid(artifact: SweepArtifact, frame: pd.DataFrame, values: str) -> pd.DataFrame:
    """One column per configuration, one row per feature, in the artifact's own orders."""
    table = frame.pivot(index="feature_id", columns="config", values=values)
    return table.reindex(index=list(artifact.feature_ids), columns=artifact.config_names)


# --------------------------------------------------------------------------------------------
# Figure helpers
# --------------------------------------------------------------------------------------------


def _box_strip(
    frame: pd.DataFrame,
    x: str,
    y: str,
    order: Sequence[object],
    *,
    title: str = "",
    ylabel: str,
    xlabel: str = "",
    caption: str = "",
    figsize: tuple[float, float] = (6.2, 4.0),
    rotate: int = 45,
) -> str:
    """Distribution over features of one metric along one axis, boxes plus the raw points.

    The points are always drawn: a sweep over ~100 features is small enough that a box alone hides
    whether a shifted median is every feature moving or three of them. ``title`` defaults to none
    -- a caller whose title would just restate ``ylabel`` should leave it unset rather than pass
    the same string twice; ``ylabel`` alone then stands in for it in the no-data placeholder and
    the embedded image's alt text.
    """
    heading = title or ylabel
    data = frame[[x, y]].dropna()
    if data.empty:
        return _no_data(heading)
    categories = [str(value) for value in order]
    data = data.assign(**{x: data[x].astype(str)})
    fig, ax = plt.subplots(figsize=figsize)
    groups = [data.loc[data[x] == category, y].to_numpy(dtype=float) for category in categories]
    draw_boxplot(ax, groups, categories, [CLUSTER_COLORS[0]] * len(groups))
    # Jittered, but seeded: re-rendering the same sweep must draw the same picture.
    jitter = np.random.default_rng(0)
    for position, values in enumerate(groups, start=1):
        ax.scatter(
            position + jitter.uniform(-0.22, 0.22, len(values)),
            values,
            s=7,
            color=CLUSTER_COLORS[0],
            alpha=0.6,
            linewidths=0,
            zorder=3,
        )
    if title:
        ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if rotate:
        plt.setp(ax.get_xticklabels(), rotation=rotate, ha="right")
    return embed_svg(fig, alt=heading, caption=caption)


def _heatmap(
    matrix: pd.DataFrame,
    *,
    title: str,
    cbar_label: str,
    caption: str = "",
    cmap: str = "viridis",
    fmt: str = ".2f",
    figsize: tuple[float, float] = (6.2, 4.4),
    vmin: float | None = None,
    vmax: float | None = None,
    xlabel: str = "",
    ylabel: str = "",
) -> str:
    if matrix.empty or not np.isfinite(matrix.to_numpy(dtype=float)).any():
        return _no_data(title)
    fig, ax = plt.subplots(figsize=figsize)
    values = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    n_rows, n_cols = values.shape
    mesh = ax.pcolormesh(values, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=0.4)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)  # row 0 on top, as the table reads
    ax.set_xticks(np.arange(n_cols) + 0.5, [str(c) for c in matrix.columns])
    ax.set_yticks(np.arange(n_rows) + 0.5, [str(r) for r in matrix.index])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(mesh, ax=ax, label=cbar_label).outline.set_linewidth(0)
    if matrix.size <= 220:  # cell values, in the legible one of white/dark for the cell's colour
        rgba = mesh.to_rgba(values.filled(np.nan))
        for (i, j), value in np.ndenumerate(values):
            if value is np.ma.masked:
                continue
            red, green, blue = rgba[i, j, :3]
            dark_cell = 0.2126 * red + 0.7152 * green + 0.0722 * blue <= 0.408
            ax.text(
                j + 0.5,
                i + 0.5,
                format(value, fmt),
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if dark_cell else ".15",
            )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    return embed_svg(fig, alt=title, caption=caption)


def _stacked_bars(
    table: pd.DataFrame,
    *,
    title: str,
    ylabel: str,
    colors: Sequence[str],
    caption: str = "",
    figsize: tuple[float, float] = (6.2, 4.0),
    rotate: int = 45,
) -> str:
    """One bar per row of ``table``, segmented by its columns (already in display order)."""
    if table.empty or not np.isfinite(table.to_numpy(dtype=float)).any():
        return _no_data(title)
    fig, ax = plt.subplots(figsize=figsize)
    bottom = np.zeros(len(table))
    positions = np.arange(len(table))
    for index, column in enumerate(table.columns):
        heights = np.nan_to_num(table[column].to_numpy(dtype=float))
        # `column` is often a raw snake_case status/verdict value (e.g. "too_fragmented") rather
        # than an already-display-ready string, so the underscore is turned into a space before
        # title-casing -- this is the one place every `_stacked_bars` caller's legend goes through,
        # so a caller that already passes a display-ready column (e.g. "Rejected by MAD") is
        # untouched by the replace and title_case() is idempotent on it.
        label = title_case(str(column).replace("_", " "))
        ax.bar(positions, heights, bottom=bottom, label=label, color=colors[index % len(colors)], width=0.72)
        bottom += heights
    ax.set_xticks(positions)
    ax.set_xticklabels([str(value) for value in table.index], rotation=rotate, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncols=min(len(table.columns), 3))
    return embed_svg(fig, alt=title, caption=caption)


# --------------------------------------------------------------------------------------------
# 1. Which knob decides the partition
#
# The obvious way to compare every configuration is to score them all against the one that ships.
# That answers the wrong question: it makes a configuration good by resembling the incumbent, and
# the incumbent perfect by construction. Everything here is symmetric instead — every number is
# an agreement between two alternatives, neither of which is treated as the answer.
# --------------------------------------------------------------------------------------------


class AxisAgreement:
    """Pairwise ARI along one one-at-a-time axis: the cube, and the views taken of it."""

    __slots__ = ("configs", "cube", "knob", "labels")

    def __init__(self, knob: str, configs: list[str], labels: list[str], cube: np.ndarray) -> None:
        self.knob, self.configs, self.labels, self.cube = knob, configs, labels, cube

    @property
    def title(self) -> str:
        return AXIS_TITLES.get(self.knob, self.knob)

    def matrix(self) -> pd.DataFrame:
        """Mean-over-features ARI between every pair of settings on this axis.

        Averaged over features rather than pooled: a feature with 1000 patches must not outvote
        one with 60 when the question is "do these two settings tend to find the same groups?".
        """
        values = np.asarray(self.cube, dtype=float)
        valid = np.isfinite(values)
        counts = valid.sum(axis=0)
        total = np.where(valid, values, 0.0).sum(axis=0)
        # Masked, like :func:`_finite`: `np.errstate` guards the IEEE floating-point flags, while
        # "Mean of empty slice" is a `warnings.warn` from `numpy.lib.nanfunctions` — so wrapping
        # `np.nanmean` in one suppresses nothing. A pair no feature scored stays NaN.
        mean = np.divide(total, counts, out=np.full(counts.shape, np.nan, dtype=float), where=counts > 0)
        return pd.DataFrame(mean, index=list(self.labels), columns=list(self.labels))

    def per_feature(self) -> np.ndarray:
        """Each feature's mean agreement across every pair on this axis."""
        return axis_mean_agreement(self.cube)


def _axis_agreement(artifact: SweepArtifact) -> dict[str, AxisAgreement]:
    """One `AxisAgreement` per knob, computed once and shared by every section that needs it.

    ~190 configuration pairs over ~100 features; each ARI is cheap but there are twenty thousand
    of them, so this is the one place they are computed.
    """
    result: dict[str, AxisAgreement] = {}
    for knob, configs in ofat_axis_configs().items():
        present = [name for name in configs if name in artifact.config_names]
        if len(present) < 2:
            continue
        spell = AXIS_LABELS[knob]
        index = {name: position for position, name in enumerate(configs)}
        labels = [str(spell(AXIS_VALUES[knob][index[name]])) for name in present]
        result[knob] = AxisAgreement(knob, present, labels, pairwise_ari_per_feature(artifact, present))
    return result


def _sensitivity(artifact: SweepArtifact, agreement: dict[str, AxisAgreement]) -> pd.Series:
    """`feature_sensitivity`, read off the cubes this render already built."""
    return sensitivity_from_axes([axis.per_feature() for axis in agreement.values()], artifact.feature_ids)


def _sensitivity_section(agreement: dict[str, AxisAgreement], sensitivity: pd.Series) -> str:
    """Rank the five knobs by how much moving them changes the partition."""
    context = (
        "<p class='context'>Before asking which setting is best, ask which knobs are even load-bearing. Every "
        "number here is an <b>Adjusted Rand Index between two settings of the same knob</b>, with the other four "
        "held fixed: 1.0 means the two partitions are identical, 0.0 means they agree no better than chance. No "
        "configuration is the reference — a knob whose settings all agree with each other is one you can stop "
        "thinking about, whichever value it currently has.</p>"
    )
    if not agreement:
        return context + _unavailable("This sweep has no complete one-at-a-time axis to compare along.")

    rows = []
    for axis in agreement.values():
        for value in axis.per_feature():
            rows.append({"knob": f"{axis.title} ({len(axis.labels)})", "agreement": value})
    spread = pd.DataFrame(rows)
    medians = spread.groupby("knob")["agreement"].median().sort_values()
    ranking = _box_strip(
        spread,
        "knob",
        "agreement",
        list(medians.index),
        title="How Much Each Knob Moves the Partition",
        ylabel="Mean Pairwise ARI Within the Axis",
        caption=(
            "One point per feature per knob: the mean agreement between every pair of settings of that knob. "
            "Low means the setting decides the answer; near 1.0 means it barely matters. Ordered most decisive "
            "first; the bracketed number is how many settings that knob was swept over."
        ),
        figsize=(6.6, 4.0),
        rotate=22,
    )

    grids = ""
    for axis in agreement.values():
        grids += _heatmap(
            axis.matrix(),
            title=f"{title_case(axis.title)}: Agreement Between Settings",
            cbar_label="Mean ARI",
            caption=f"Every pair of {axis.title} settings, with the other four knobs held fixed.",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            figsize=(5.4, 4.4) if len(axis.labels) <= 6 else (6.6, 5.2),
        )

    order = list(medians.index)
    most, least = order[0], order[-1]
    stable = int(np.sum(sensitivity.to_numpy() >= 0.8))
    contested = int(np.sum(sensitivity.to_numpy() < 0.4))
    prose = (
        f"<p class='context'>The most decisive knob is <b>{html.escape(most)}</b>, whose settings agree at a "
        f"median ARI of {fmt_number(medians.iloc[0], '.3f')}; the least is <b>{html.escape(least)}</b> at "
        f"{fmt_number(medians.iloc[-1], '.3f')}. A knob near the top of this list is one where the published result is "
        "a choice rather than a finding, and is worth an argument; one near the bottom can be left where it is. "
        f"Across features the same split shows up: {stable} of {len(sensitivity)} features hold together no "
        f"matter what the knobs do (mean agreement &ge; 0.8), while {contested} are genuinely contested "
        "(&lt; 0.4) — those are the ones the cluster browser opens on.</p>"
    )
    return context + figures_block(ranking) + prose + figures_block_stacked(grids)


# --------------------------------------------------------------------------------------------
# 2. Metric
# --------------------------------------------------------------------------------------------


def _agreement_prose(matrix: pd.DataFrame) -> str:
    rows, cols = np.triu_indices(len(matrix), 1)
    flat = matrix.to_numpy(dtype=float)[rows, cols]
    usable = np.flatnonzero(np.isfinite(flat))
    if not len(usable):
        return ""
    finite = flat[usable]
    closest, furthest = usable[np.argmax(finite)], usable[np.argmin(finite)]
    close_pair = (matrix.index[rows[closest]], matrix.columns[cols[closest]])
    far_pair = (matrix.index[rows[furthest]], matrix.columns[cols[furthest]])
    dtw_euclid = matrix.loc["dtw", "euclidean"] if {"dtw", "euclidean"} <= set(matrix.index) else np.nan
    return (
        f"<p class='context'>Mean pairwise ARI over all metric pairs is {fmt_number(np.mean(finite), '.3f')}. The two "
        f"most interchangeable metrics are <b>{html.escape(str(close_pair[0]))}</b> and "
        f"<b>{html.escape(str(close_pair[1]))}</b> ({fmt_number(flat[closest], '.3f')}); the two that disagree most are "
        f"<b>{html.escape(str(far_pair[0]))}</b> and <b>{html.escape(str(far_pair[1]))}</b> "
        f"({fmt_number(flat[furthest], '.3f')}). The question this section exists for — does DTW actually partition "
        f"differently from plain Euclidean? — reads off the corner: ARI {fmt_number(dtw_euclid, '.3f')}. Above ~0.8 the "
        "choice of metric is close to cosmetic at this cut and the far cheaper metric wins on cost alone; below "
        "~0.5 the metric is choosing the answer, and whichever one is running needs an argument of its own.</p>"
    )


def _metric_section(frame: pd.DataFrame, agreement: dict[str, AxisAgreement]) -> str:
    ofat = _vary(frame, "metric")
    order = _metric_order(ofat)
    context = (
        "<p class='context'>One knob at a time: the distance between two shape-normalized patches, with the cut, "
        "linkage and both diverse cutoffs held fixed. "
        f"{len(METRICS)} metrics across four families (plain Euclidean, a spectral distance, shift-tolerant "
        "Euclidean, and DTW with and without a Sakoe-Chiba warping window).</p>"
    )
    if ofat.empty or not order:
        return context + _unavailable("No configuration varies the metric alone in this sweep.")

    figs = ""
    for column, label, caption in (
        ("n_clusters", "Clusters Found", "Realised cluster count per metric, at the held cut."),
        ("silhouette", "Silhouette", "Each partition scored under its own distance — comparable within a metric."),
    ):
        figs += _box_strip(ofat, "metric", column, order, ylabel=label, caption=caption)

    diverse = ofat.groupby("metric")[["diverse_small_frac", "diverse_outlier_frac"]].mean().reindex(order)
    diverse.columns = ["Under the Size Floor", "Rejected by MAD"]
    figs += _stacked_bars(
        diverse,
        title="What Lands in 'Diverse', by Mechanism",
        ylabel="Mean Share of a Feature's Patches",
        colors=(CLUSTER_COLORS[4], CLUSTER_COLORS[3]),
        caption="The two diverse cutoffs are separate mechanisms; this splits the bucket by which one fired.",
    )

    axis = agreement.get("metric")
    if axis is None:
        return context + figures_block(figs)
    matrix = axis.matrix()
    heat = _heatmap(
        matrix,
        title="Metric Agreement (Mean Pairwise ARI)",
        cbar_label="Mean ARI Over Features",
        vmin=0.0,
        vmax=1.0,
        cmap="magma",
        figsize=(7.4, 6.0),
        caption="Do two metrics find the same groups? 1.0 = identical partition on every feature, 0.0 = chance.",
    )
    return context + figures_block(figs) + figures_block_stacked(heat) + _agreement_prose(matrix)


# --------------------------------------------------------------------------------------------
# 3. Cut
# --------------------------------------------------------------------------------------------


def _cut_section(frame: pd.DataFrame) -> str:
    ofat = _vary(frame, "cut")
    context = (
        "<p class='context'>Two different ways to decide how many clusters there are, both swept at the same "
        "held metric. A <b>forced k</b> cuts the dendrogram to exactly k branches, whatever the distances "
        "say; a <b>factor f</b> cuts at <code>f x max(merge height)</code>, letting each feature end up with as "
        "many clusters as its own geometry supports. They are not comparable knobs — the table below is the "
        "translation between them: which f behaves like which k on these features.</p>"
    )
    if ofat.empty:
        return context + _unavailable("No configuration varies the cut alone in this sweep.")

    forced = ofat[ofat["cut"].str.startswith("k")]
    factor = ofat[ofat["cut"].str.startswith("f")]
    figs = ""
    for subset, order, label in (
        (forced, _present(FORCED_CUTS, forced["cut"]), "forced k"),
        (factor, _present(FACTOR_CUTS, factor["cut"]), "threshold factor"),
    ):
        figs += _box_strip(
            subset,
            "cut",
            "n_clusters",
            order,
            title=f"Realised Clusters by {title_case(label)}",
            ylabel="Clusters (Excluding Diverse)",
            figsize=(4.6, 3.6),
            rotate=0,
            caption=f"What a {label} actually produced after the diverse cutoffs removed clusters.",
        )
    cut_order = _present(CUT_ORDER, ofat["cut"])
    figs += _box_strip(ofat, "cut", "silhouette", cut_order, ylabel="Silhouette")
    figs += _box_strip(
        ofat, "cut", "diverse_frac", cut_order, title="Share Left in 'Diverse'", ylabel="Share of a Feature's Patches"
    )

    summary = (
        ofat.groupby("cut")
        .agg(
            median_clusters=("n_clusters", "median"),
            median_diverse=("diverse_frac", "median"),
            median_silhouette=("silhouette", "median"),
            median_threshold=("resolved_threshold", "median"),
        )
        .reindex(cut_order)
    )
    rows = [
        [
            str(index),
            fmt_number(row.median_clusters, ".1f"),
            fmt_percent(row.median_diverse, ".0f"),
            fmt_number(row.median_silhouette, ".3f"),
            fmt_number(row.median_threshold, ".3g"),
        ]
        for index, row in summary.iterrows()
    ]
    table = html_table(
        rows,
        headers=["cut", "median clusters", "median diverse", "median silhouette", "cut height"],
    )

    held_cut = str(PINNED_KNOBS["cut"])
    prose = ""
    if held_cut in summary.index and summary["median_clusters"].notna().any():
        target = summary.loc[held_cut, "median_clusters"]
        forced_rows = summary.loc[[c for c in summary.index if c.startswith("k")], "median_clusters"].dropna()
        nearest = forced_rows.sub(target).abs().idxmin() if len(forced_rows) and np.isfinite(target) else None
        prose = (
            f"<p class='context'>Locating the shipping cut on this axis: "
            f"<code>{html.escape(held_cut)}</code> yields a median of {fmt_number(target, '.1f')} clusters"
            + (
                f", the same median a forced <code>{html.escape(str(nearest))}</code> reaches "
                f"({fmt_number(forced_rows.loc[nearest], '.1f')})"
                if nearest is not None
                else ""
            )
            + " — but only as a median: the point of a factor cut is that the per-feature spread above is wide, "
            "while a forced k pins every feature to the same number whether or not its patches support it. Two "
            "cuts with the same median can still disagree on most features; the cut matrix in the first section "
            "is what says whether they do.</p>"
        )
    return context + figures_block(figs) + prose + table


# --------------------------------------------------------------------------------------------
# 4. Metric x cut
# --------------------------------------------------------------------------------------------


def _metric_cut_section(frame: pd.DataFrame) -> str:
    grid_frame = _vary(frame, "metric", "cut")
    context = (
        "<p class='context'>The two knobs most likely to interact, as a full grid — the right cut height plainly "
        "depends on what the distances mean, so neither can be chosen alone. Each cell is the median over "
        "features; linkage and both diverse cutoffs are held fixed. A row that is blank is a metric whose "
        "warping window was infeasible on these features.</p>"
    )
    if grid_frame.empty:
        return context + _unavailable("The metric x cut grid is not present in this sweep.")
    rows = _metric_order(grid_frame)
    cols = _present(CUT_ORDER, grid_frame["cut"])
    figs = ""
    grids: dict[str, pd.DataFrame] = {}
    for column, description, cbar, cmap, fmt in (
        ("n_clusters", "median clusters found", "clusters", "viridis", ".1f"),
        ("silhouette", "median silhouette", "silhouette", "rocket", ".2f"),
        ("diverse_frac", "median 'diverse' share", "share of patches", "mako", ".2f"),
        ("top1_frac", "median largest-cluster share", "share of patches", "magma", ".2f"),
    ):
        grids[column] = _grid(grid_frame, column, "metric", "cut", rows, cols)
        figs += _heatmap(
            grids[column],
            title=title_case(description),
            cbar_label=title_case(cbar),
            cmap=cmap,
            fmt=fmt,
            figsize=(8.6, 5.2),
            xlabel="Cut (Forced k | Threshold Factor)",
            ylabel="Metric",
            caption=f"{description.capitalize()} across every metric x cut combination the sweep ran.",
        )
    return context + figures_block_stacked(figs) + _metric_cut_prose(grids)


def _metric_cut_prose(grids: dict[str, pd.DataFrame]) -> str:
    """Name the best-separated cell, and say what silhouette can and cannot settle here."""
    silhouette = grids.get("silhouette", pd.DataFrame())
    if silhouette.empty or not np.isfinite(silhouette.to_numpy(dtype=float)).any():
        return ""
    values = silhouette.to_numpy(dtype=float)
    best = np.unravel_index(np.nanargmax(values), values.shape)
    best_cell = (silhouette.index[best[0]], silhouette.columns[best[1]])
    # Row-wise range over the finite cells only: `np.nanmax` warns (and returns NaN) on an
    # all-NaN row, which a row whose metric scored nothing legitimately is.
    finite = np.isfinite(values)
    highs = np.where(finite, values, -np.inf).max(axis=1)
    lows = np.where(finite, values, np.inf).min(axis=1)
    spread = np.where(finite.any(axis=1), highs - lows, np.nan)
    widest = silhouette.index[int(np.nanargmax(spread))] if np.isfinite(spread).any() else None
    return (
        f"<p class='context'>Best-separated cell in the grid: <code>{html.escape(str(best_cell[0]))}</code> at "
        f"<code>{html.escape(str(best_cell[1]))}</code> (median silhouette {fmt_number(np.nanmax(values), '.3f')}). "
        "Resist reading that as a winner. Silhouette is computed under each row's own distance, so it is only "
        'comparable down a column: it answers "which cut suits this metric", never "which metric is right" — a '
        "metric can score well simply by being the yardstick. Across rows, the only honest comparison is the "
        "agreement matrices in the first section, which never ask a distance to grade itself."
        + (
            f" The metric whose score depends most on its cut is <code>{html.escape(str(widest))}</code>, spanning "
            f"{fmt_number(np.nanmax(spread), '.2f')} silhouette across the row — the clearest sign in this grid that the "
            "two knobs cannot be chosen independently.</p>"
            if widest is not None
            else "</p>"
        )
    )


# --------------------------------------------------------------------------------------------
# 5. Linkage
# --------------------------------------------------------------------------------------------


def _linkage_section(frame: pd.DataFrame) -> str:
    ofat = _vary(frame, "linkage_method")
    context = (
        "<p class='context'>How agglomerative clustering merges two groups, everything else held fixed. "
        "<b>Caveat, and it is not a small one:</b> <code>ward</code> (like centroid- and median-style linkages) "
        "is derived from squared Euclidean distances in a vector space and minimises within-cluster variance. "
        "On a precomputed DTW matrix — which is not a metric, let alone Euclidean — SciPy will happily compute it, "
        "but the quantity it minimises has no such interpretation. Treat its column as a heuristic, and prefer "
        "<code>average</code>, <code>complete</code>, <code>single</code> or <code>weighted</code>, which need "
        "only the pairwise distances they are given.</p>"
    )
    if ofat.empty:
        return context + _unavailable("No configuration varies linkage alone in this sweep.")
    order = _present(AXIS_VALUES["linkage_method"], ofat["linkage_method"])
    figs = ""
    for column, label in (
        ("n_clusters", "Clusters Found"),
        ("silhouette", "Silhouette"),
        ("top1_frac", "Largest-Cluster Share"),
        ("diverse_frac", "Share in 'Diverse'"),
    ):
        figs += _box_strip(ofat, "linkage_method", column, order, ylabel=label, figsize=(4.6, 3.6), rotate=25)
    singles = _hold(ofat, linkage_method="single")
    prose = ""
    if len(singles):
        prose = (
            f"<p class='context'>Chaining is the thing to watch: <code>single</code> linkage leaves a median "
            f"{fmt_percent(_finite(singles['top1_frac']).median(), '.0f')} of a feature's patches in its largest cluster against "
            f"{fmt_percent(_finite(_hold(ofat, linkage_method='average')['top1_frac']).median(), '.0f')} for "
            "<code>average</code>, which is the signature of one cluster swallowing everything.</p>"
        )
    return context + figures_block(figs) + prose


# --------------------------------------------------------------------------------------------
# 6. Diverse cutoffs
# --------------------------------------------------------------------------------------------


def _diverse_section(frame: pd.DataFrame) -> str:
    grid_frame = _vary(frame, "min_cluster_fraction", "mad_label")
    context = (
        "<p class='context'>Two independent mechanisms decide what gets dumped into the catch-all 'diverse' "
        "bucket: a <b>size floor</b> (a cluster holding less than <code>min_cluster_fraction</code> of the "
        "feature's patches is dissolved — a share, so it means the same thing for a feature with 60 patches and "
        "one with 1000) and a <b>MAD outlier test</b> (a patch further than k median-absolute-deviations from its "
        "cluster medoid is rejected, <code>off</code> disables it). They are swept together because they trade "
        "off, and the question that matters is which one is actually doing the work.</p>"
    )
    if grid_frame.empty:
        return context + _unavailable("The diverse-cutoff grid is not present in this sweep.")
    rows = _present(AXIS_VALUES["min_cluster_fraction"], grid_frame["min_cluster_fraction"])
    cols = _present(MAD_ORDER, grid_frame["mad_label"])
    figs = ""
    for column, title, cmap, fmt in (
        ("diverse_frac", "Median 'Diverse' Share (Total)", "mako", ".2f"),
        ("diverse_small_frac", "…From the Size Floor", "mako", ".2f"),
        ("diverse_outlier_frac", "…From the MAD Test", "rocket", ".2f"),
        ("n_clusters", "Median Clusters Surviving", "viridis", ".1f"),
    ):
        figs += _heatmap(
            _grid(grid_frame, column, "min_cluster_fraction", "mad_label", rows, cols),
            title=title,
            cbar_label=column,
            cmap=cmap,
            fmt=fmt,
            xlabel="Outlier MAD Multiplier",
            ylabel="Min Cluster Share",
            figsize=(5.2, 4.2),
        )
    floor = PINNED_KNOBS["min_cluster_fraction"]
    pinned_mad = PINNED_KNOBS["mad_label"]
    held = _hold(grid_frame, min_cluster_fraction=floor, mad_label=pinned_mad)

    # The shipping multiplier is "off" (see the why-comment above DEFAULT_OUTLIER_MAD_MULTIPLIER in
    # clustering/patches.py), so comparing the pinned cell against "off" again is the same rows twice:
    # `diverse_outlier_frac` at that cell is then always exactly 0 and "what MAD buys" is a
    # tautological zero on every run. Contrast against the nearest *finite* multiplier the grid
    # actually swept instead — MAD_ORDER runs ascending with "off" last, so that is simply the last
    # finite label still in the grid. (If the pinned setting ever moves to a finite multiplier
    # instead, "off" is already a genuine contrast and is used as-is.)
    finite_cols = [c for c in cols if c != "off"]
    contrast_mad = (
        (finite_cols[-1] if finite_cols else None) if pinned_mad == "off" else ("off" if "off" in cols else None)
    )
    contrast = _hold(grid_frame, min_cluster_fraction=floor, mad_label=contrast_mad) if contrast_mad else pd.DataFrame()

    prose = ""
    if len(held):
        small = _finite(held["diverse_small_frac"]).mean()
        outlier = _finite(held["diverse_outlier_frac"]).mean()
        held_total = _finite(held["diverse_frac"]).mean()
        setting = f"the shipping cell (min {floor:.0%}, MAD {pinned_mad})"
        if held_total < 0.005:
            # Attributing a driver here would be attributing rounding noise.
            prose = (
                f"<p class='context'>At {setting} the diverse bucket is effectively empty "
                f"({fmt_percent(held_total, '.2f')} of a feature's patches), so neither cutoff is doing any work on "
                "these features and the grid above is flat where it matters. The bucket only starts filling at the "
                "tighter settings in the top-left of each panel.</p>"
            )
        elif contrast_mad is None:
            prose = (
                f"<p class='context'>At {setting} the diverse bucket holds {fmt_percent(held_total, '.0f')} of a feature's "
                f"patches ({fmt_percent(small, '.0f')} from the floor, {fmt_percent(outlier, '.0f')} from MAD). This sweep has no other MAD "
                "setting at the same floor to contrast it with, so what a different multiplier would buy cannot "
                "be measured here.</p>"
            )
        else:
            contrast_total = _finite(contrast["diverse_frac"]).mean() if len(contrast) else np.nan
            moved = contrast_total - held_total
            prose = (
                f"<p class='context'>At {setting} the diverse bucket holds {fmt_percent(held_total, '.0f')} of a feature's "
                f"patches ({fmt_percent(small, '.0f')} from the floor, {fmt_percent(outlier, '.0f')} from MAD). Holding the floor fixed and "
                f"moving MAD to <code>{html.escape(str(contrast_mad))}</code> instead moves the bucket to "
                f"{fmt_percent(contrast_total, '.0f')} — a change of {fmt_percent(moved, '+.2f')} — which is exactly what the outlier "
                "test buys at that multiplier.</p>"
            )
    return context + figures_block(figs) + prose


# --------------------------------------------------------------------------------------------
# 7. Downstream: geometricity
# --------------------------------------------------------------------------------------------


def _label_grid(artifact: SweepArtifact, frame: pd.DataFrame) -> pd.DataFrame:
    """`(feature, config)` geometricity label at the pipeline's thresholds, empty where undefined."""
    labelled = frame.assign(label=geometricity_labels(frame))
    labelled.loc[~labelled["valid"], "label"] = ""
    return _feature_config_grid(artifact, labelled, "label").fillna("")


def _label_agreement(grid: pd.DataFrame, configs: Sequence[str], names: Sequence[str]) -> pd.DataFrame:
    """Share of features two configurations give the same verdict — the label-level pairwise ARI.

    Only features both configurations could label are counted, so a metric that fails on a
    feature neither gains nor loses from it.
    """
    values = grid[list(configs)].to_numpy()
    size = len(configs)
    matrix = np.full((size, size), np.nan)
    for left in range(size):
        for right in range(left, size):
            both = (values[:, left] != "") & (values[:, right] != "")
            if both.any():
                matrix[left, right] = matrix[right, left] = float(np.mean(values[both, left] == values[both, right]))
    return pd.DataFrame(matrix, index=list(names), columns=list(names))


def _label_mix(grid: pd.DataFrame, configs: Sequence[str], names: Sequence[str]) -> pd.DataFrame:
    """Share of features each configuration calls mono / duo / poly."""
    rows = {}
    for config, name in zip(configs, names, strict=True):
        labels = grid[config].to_numpy()
        labels = labels[labels != ""]
        counts = pd.Series(labels).value_counts(normalize=True) if len(labels) else pd.Series(dtype=float)
        rows[name] = {verdict: float(counts.get(verdict, 0.0)) for verdict in VERDICTS}
    return pd.DataFrame(rows).T[list(VERDICTS)]


#: Read before every threshold figure: the rule itself, in words, with each number named against
#: what it is compared with. Spelled out because "the duo threshold" invites exactly one wrong
#: reading — that it applies to the runner-up alone — and it does not: it applies to the pair.
_THRESHOLD_CONTEXT = (
    "<p class='context'>Nothing below re-clusters anything: the verdict is a function of two numbers a feature "
    "already has — the shares of its largest and second-largest cluster, <code>top1 &gt;= top2</code>, with the "
    "'diverse' bucket excluded — and of <b>two</b> thresholds. A feature is <code>mono</code> if <code>top1 &gt;= "
    "mono</code>, and that test runs first and wins outright; it has to, because <code>top1 &gt;= t</code> already "
    "implies <code>top1 + top2 &gt;= t</code>, so every <code>mono</code> feature would otherwise pass the duo "
    "test as well. Failing it, a feature is <code>duo</code> if <code>top1 + top2 &gt;= duo</code> — a threshold "
    "on the <b>sum of the top two shares</b>, not on <code>top2</code> alone, and the only number the runner-up "
    "is ever weighed by. Everything else is <code>poly</code>: three or more meaningful clusters, or no dominant "
    "shape at all. Each panel moves one of the two and holds the other at its shipping value (mono "
    f"{GEO_THRESHOLD_DEFAULTS['mono_threshold']:g}, duo {GEO_THRESHOLD_DEFAULTS['duo_threshold']:g}; they ship at "
    "the same number, but they are separate knobs and nothing forces them to stay equal).</p>"
)


def _threshold_mix(held: pd.DataFrame, **overrides: float) -> dict[str, float]:
    """Share of features called mono / duo / poly when only `overrides` move off the defaults."""
    labels = geometricity_labels(held, **{**GEO_THRESHOLD_DEFAULTS, **overrides})
    counts = pd.Series(labels).value_counts(normalize=True) if len(labels) else pd.Series(dtype=float)
    return {verdict: float(counts.get(verdict, 0.0)) for verdict in VERDICTS}


def _threshold_map(held: pd.DataFrame) -> str:
    """Every feature as a point in (top1, top2), with both boundaries drawn over it.

    The bars say what moving a threshold does to the totals. They cannot say whether a threshold
    is a *safe* place to stand: a boundary in empty space can move a little without relabelling
    anyone, one through a dense band cannot. That is what this plot is for, and it is the figure
    to look at first when picking values rather than auditing them. Both thresholds live in this
    plane, so between them the two lines are the whole rule, drawn against every feature at once.
    """
    title = "Cluster Verdict by Top-1/Top-2 Share"
    data = held[["top1_frac", "top2_frac"]].dropna()
    if data.empty:
        return _no_data(title)
    labels = geometricity_labels(data, **GEO_THRESHOLD_DEFAULTS)
    mono = GEO_THRESHOLD_DEFAULTS["mono_threshold"]
    duo = GEO_THRESHOLD_DEFAULTS["duo_threshold"]

    top1 = data["top1_frac"].to_numpy(dtype=float)
    top2 = data["top2_frac"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    # `top2 <= top1` by construction, so half the plane is unreachable; shading it stops a reader
    # reading the empty triangle as "no features here".
    ax.fill_between([0.0, 1.0], [0.0, 1.0], 1.0, color="#000000", alpha=0.05, lw=0)
    for verdict, color in zip(VERDICTS, VERDICT_COLORS, strict=True):
        rows = labels == verdict
        ax.scatter(top1[rows], top2[rows], s=20, color=color, alpha=0.75, lw=0, label=verdict.capitalize())

    # `top2` cannot exceed 0.5 — it is bounded by `top1` below and by `1 - top1` above — but the
    # anti-diagonal still meets the axis at `top2 = duo`, which is higher than that whenever the duo
    # threshold is. Tie the limit to the thresholds rather than to a tuned constant, or moving `duo`
    # pushes its own boundary (and the label riding under it) silently off the figure.
    ceiling = max(0.5, duo, float(top2.max())) + 0.06
    ax.axvline(mono, color=VERDICT_COLORS[0], ls="--", lw=1.2)
    ax.plot([0.0, duo], [duo, 0.0], color=VERDICT_COLORS[1], ls=":", lw=1.5)
    # Both labels ride their own line, kept clear of the legend in the top-right corner and of the
    # scatter: the mono label hangs below the legend, the duo label sits in the unreachable triangle.
    ax.text(
        mono + 0.012,
        0.74 * ceiling,
        rf"Mono: Top1 $\geq$ {mono:g}",
        color=VERDICT_COLORS[0],
        fontsize=7.5,
        rotation=90,
        va="top",
    )
    ax.text(
        0.05,
        duo - 0.06,
        rf"Top1 + Top2 $\geq$ {duo:g}",
        color=VERDICT_COLORS[1],
        fontsize=7.5,
        rotation=-45,
        va="center",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, ceiling)
    ax.set_xlabel("Top-1 — Largest Cluster's Share")
    ax.set_ylabel("Top-2 — Runner-Up's Share")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncols=2)
    return embed_svg(
        fig,
        alt=title,
        caption=(
            "One point per sampled feature at the shipping clustering configuration, coloured by the verdict "
            "today's thresholds give it. Both boundaries are here: the vertical line is the mono test, the "
            "anti-diagonal the duo test, and a feature right of the first is mono whichever side of the second it "
            "falls on. The shaded triangle is unreachable (top2 can never exceed top1). A threshold line crossing "
            "empty space is one you can move; a line through a crowd relabels features as it moves."
        ),
    )


def _geometricity_section(artifact: SweepArtifact, frame: pd.DataFrame) -> str:
    context = (
        "<p class='context'>The first thing a clustering configuration decides for the pipeline: each feature's "
        "published <code>mono</code>/<code>duo</code>/<code>poly</code> verdict, derived from the top-two cluster "
        "shares exactly as <code>classify_geometricity</code> derives it. Two questions, kept apart: does "
        "a knob change <i>which</i> features get which verdict (the agreement matrices), and does it change the "
        "<i>mix</i> of verdicts overall (the bars)? A knob can leave the mix untouched while relabelling half "
        "the features.</p>"
    )
    grid = _label_grid(artifact, frame)
    if grid.empty:
        return context + _unavailable("Geometricity labels could not be derived from this sweep.")

    axes = ofat_axis_configs()
    mixes, matrices, movement = "", "", {}
    for knob, configs in axes.items():
        present = [name for name in configs if name in grid.columns]
        if len(present) < 2:
            continue
        spell = AXIS_LABELS[knob]
        index = {name: position for position, name in enumerate(configs)}
        names = [str(spell(AXIS_VALUES[knob][index[name]])) for name in present]
        title = AXIS_TITLES.get(knob, knob)

        agreement = _label_agreement(grid, present, names)
        upper = np.triu_indices(len(names), k=1)
        flat = agreement.to_numpy()[upper]
        movement[title] = float(np.nanmean(flat)) if np.isfinite(flat).any() else np.nan
        matrices += _heatmap(
            agreement,
            title=f"{title_case(title)}: Same Verdict for the Same Feature",
            cbar_label="Share of Features Labelled Alike",
            cmap="rocket",
            vmin=0.0,
            vmax=1.0,
            caption=f"Every pair of {title} settings. 1.0 means the published verdict never changes between them.",
            figsize=(5.4, 4.4) if len(names) <= 6 else (6.6, 5.2),
        )
        mixes += _stacked_bars(
            _label_mix(grid, present, names),
            title=f"Verdict Mix by {title_case(title)}",
            ylabel="Share of Features",
            colors=VERDICT_COLORS,
            figsize=(4.8, 3.6),
            caption=f"What each {title} setting publishes overall.",
        )

    held = _hold(frame, config=SHIPPING_CONFIG.name)
    held = held[held["valid"].to_numpy().astype(bool)]
    rays, ray_mixes = "", {}
    for knob, values in GEO_THRESHOLD_RAYS.items():
        ray_mixes[knob] = pd.DataFrame({f"{value:g}": _threshold_mix(held, **{knob: value}) for value in values}).T
        rays += _stacked_bars(
            ray_mixes[knob],
            title=THRESHOLD_TITLES[knob],
            ylabel="Share of Features",
            colors=VERDICT_COLORS,
            figsize=(3.4, 3.2),
            rotate=0,
            caption="",
        )

    prose = ""
    if movement:
        ranked = sorted(movement.items(), key=lambda item: item[1])
        worst, best = ranked[0], ranked[-1]
        # Only the mono threshold can move the mono share — the duo test is never reached by a
        # feature the mono test already claimed — so its ray is the scale to weigh the metrics on.
        mono_ray = ray_mixes.get("mono_threshold", pd.DataFrame())
        threshold_span = float(mono_ray["mono"].max() - mono_ray["mono"].min()) if "mono" in mono_ray else np.nan
        mono_span = np.nan
        if axes.get("metric"):
            metric_present = [name for name in axes["metric"] if name in grid.columns]
            if len(metric_present) > 1:
                mono_mix = _label_mix(grid, metric_present, metric_present)["mono"]
                mono_span = float(mono_mix.max() - mono_mix.min())
        prose = (
            f"<p class='context'>The knob that relabels the most features is <b>{html.escape(worst[0])}</b>: two of "
            f"its settings publish the same verdict for only {fmt_percent(worst[1], '.0f')} of features on average. The steadiest "
            f"is <b>{html.escape(best[0])}</b> at {fmt_percent(best[1], '.0f')}. For scale, sweeping the mono threshold over the "
            f"range in the panels below swings the <code>mono</code> share by {fmt_percent(threshold_span, '.0f')}"
            + (
                f", against {fmt_percent(mono_span, '.0f')} across the {len(METRICS)} metrics"
                if np.isfinite(mono_span)
                else ""
            )
            + ". Whichever of those is larger is the knob that actually governs the published split — and it is "
            "not necessarily the one that changes the clusters most.</p>"
        )
    return (
        context
        + figures_block_stacked(matrices)
        + figures_block(mixes)
        + prose
        + _THRESHOLD_CONTEXT
        + figures_block(rays)
        + figures_block(_threshold_map(held))
    )


# --------------------------------------------------------------------------------------------
# 8. Downstream: captioning
# --------------------------------------------------------------------------------------------


#: Caption statuses in stacking order, worst last, with one colour each.
CAPTION_STATUSES: tuple[str, str, str] = ("ok", "too_fragmented", "no_clusters")
#: Same green/orange/red hue roles as the old hand-picked tuple, now a reordering of the one
#: shared palette instead of its own hex literals.
CAPTION_STATUS_COLORS: tuple[str, str, str] = (CLUSTER_COLORS[2], CLUSTER_COLORS[1], CLUSTER_COLORS[3])


def _caption_by_axis(
    artifact: SweepArtifact,
    frame: pd.DataFrame,
    sizes: np.ndarray,
    valid: np.ndarray,
    totals: np.ndarray,
    knob: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Captioning's outcome along one one-at-a-time axis: `(status mix, captured share, labels)`.

    The two frames share their columns — one setting of `knob` each, spelled by `AXIS_LABELS` so
    they match the chips and the agreement matrices — and are empty when the sweep has no ray
    along this knob to read. Features a configuration could not partition are dropped per column,
    so a metric that failed on a feature neither gains nor loses from it.
    """
    ofat = _vary(frame, knob).drop_duplicates("config")
    values = _present(AXIS_VALUES[knob], ofat[knob])
    if len(values) < 2:
        return pd.DataFrame(), pd.DataFrame(), []
    spell = AXIS_LABELS[knob]
    labels = [str(spell(value)) for value in values]
    columns = [artifact.config_index(name) for name in ofat.set_index(knob).reindex(values)["config"]]
    status, share = caption_outcomes(sizes[:, columns, :], np.repeat(totals[:, None], len(columns), axis=1))
    alive = valid[:, columns]

    mix = {}
    for position, label in enumerate(labels):
        column = status[:, position][alive[:, position]]
        counts = pd.Series(column).value_counts(normalize=True) if len(column) else pd.Series(dtype=float)
        mix[label] = {name: float(counts.get(name, 0.0)) for name in CAPTION_STATUSES}
    # `caption_outcomes` leaves the share NaN wherever the status is not "ok", which is what
    # conditions the captured-share distribution on the feature having been captioned at all.
    captured = pd.DataFrame(np.where(alive, share, np.nan), columns=labels)
    return pd.DataFrame(mix).T[list(CAPTION_STATUSES)], captured, labels


def _caption_section(artifact: SweepArtifact, frame: pd.DataFrame, sizes: np.ndarray) -> str:
    context = (
        "<p class='context'>The second consumer: <code>caption-features</code> describes <b>every</b> shape "
        "cluster the clustering left standing, largest first, and only those shapes ever reach the LLM. It has no "
        "coverage target and no size floor of its own — which patches form a describable cluster at all was "
        "already decided by the clustering's <code>min_cluster_fraction</code>, and a second cut here could only "
        "throw away shapes that survived the first one. So captioning contributes no knob of its own, and "
        "everything below is a property of the <i>clustering</i>. Only two things can go wrong: a feature is "
        "<code>no_clusters</code> when every patch ended up in 'diverse', and <code>too_fragmented</code> when it "
        f"shattered into more than {MAX_CAPTIONED_CLUSTERS} clusters — a runaway-cost guard rather than a policy, "
        f"unreachable at the shipping {PINNED_KNOBS['min_cluster_fraction']:.0%} size floor (which cannot leave "
        "that many clusters) but very much reachable at the <code>min 0%</code> settings swept here. Both "
        "verdicts are answered from the stored cluster sizes, with no LLM call.</p>"
    )
    totals = np.asarray(artifact.n_patches, dtype=float)
    if not len(totals) or sizes.size == 0:
        return context + _unavailable("No stored partitions to apply captioning's selection rule to.")
    if SHIPPING_CONFIG.name not in artifact.config_names:
        # Never silently fall back to some other configuration: the header names this one, and a
        # number published under the wrong name is worse than a section that says it is missing.
        logger.warning(
            "Sweep %s does not contain the shipping configuration %s, so the captioning section has no "
            "one-at-a-time ray to read; re-run the sweep to rebuild it.",
            artifact.path,
            SHIPPING_CONFIG.name,
        )
        return context + _unavailable(
            f"This sweep does not contain the shipping configuration ({SHIPPING_CONFIG.name}), which every "
            "one-at-a-time ray on this page holds its other knobs at, so there is nothing here to vary the "
            "clustering around."
        )
    valid = _feature_config_grid(artifact, frame, "valid").fillna(False).to_numpy().astype(bool)

    metric_table, captured, order = _caption_by_axis(artifact, frame, sizes, valid, totals, "metric")
    if metric_table.empty:
        return context + _unavailable("No configuration varies the metric alone in this sweep.")

    figs = _stacked_bars(
        metric_table,
        title="Caption Status by Metric",
        ylabel="Share of Features",
        colors=CAPTION_STATUS_COLORS,
        figsize=(6.6, 4.2),
        caption=(
            "Whether a feature can be captioned at all is entirely the clustering's doing now: a metric that "
            "leaves a feature as slivers dissolves them into 'diverse' instead of describing them."
        ),
    )
    floor_table, _, _ = _caption_by_axis(artifact, frame, sizes, valid, totals, "min_cluster_fraction")
    figs += _stacked_bars(
        floor_table,
        title="Caption Status by Size Floor",
        ylabel="Share of Features",
        colors=CAPTION_STATUS_COLORS,
        figsize=(6.6, 4.2),
        caption=(
            "The one knob that can trip the fragmentation guard: with no floor at all a feature shatters into more "
            f"clusters than the {MAX_CAPTIONED_CLUSTERS}-cluster cap allows, and buys no captions whatsoever. A "
            "tighter floor wins that back by dissolving thin shapes into 'diverse' — captions about less of the "
            "feature, which is what the distribution below prices."
        ),
    )
    figs += _box_strip(
        captured.melt(var_name="metric", value_name="captured").dropna(),
        "metric",
        "captured",
        order,
        title="How Much of a Feature Reaches the LLM",
        ylabel="Share of Patches in Captioned Clusters",
        caption=(
            "One point per captionable feature: the share of its patches sitting in clusters the LLM is shown. "
            "The rest is the 'diverse' bucket, which has no single shape to describe — so this is the ceiling on "
            "how much of a feature any caption can be about, and the clustering alone sets it."
        ),
    )

    mean_share = pd.Series({metric: _finite(captured[metric]).mean() for metric in captured.columns}).dropna()
    ok_by_metric = metric_table["ok"].dropna()
    held_metric = str(PINNED_KNOBS["metric"])
    held_ok = fmt_percent(ok_by_metric.get(held_metric, np.nan), ".0f")
    captured_note = (
        f" The captioned clusters account for most of a feature where the metric is "
        f"<code>{html.escape(str(mean_share.idxmax()))}</code> ({fmt_percent(mean_share.max(), '.0f')}, against "
        f"{fmt_percent(mean_share.get(held_metric, np.nan), '.0f')} for the shipping metric)."
        if len(mean_share) and mean_share.max() - mean_share.min() > 0.005
        else ""
    )
    prose = ""
    if len(ok_by_metric) and ok_by_metric.max() > ok_by_metric.min():
        prose = (
            f"<p class='context'>The metric decides how captionable a feature is: "
            f"<code>{html.escape(str(ok_by_metric.idxmax()))}</code> leaves {fmt_percent(ok_by_metric.max(), '.0f')} of features "
            f"captionable against only {fmt_percent(ok_by_metric.min(), '.0f')} for "
            f"<code>{html.escape(str(ok_by_metric.idxmin()))}</code>, with the shipping "
            f"<code>{html.escape(held_metric)}</code> at {held_ok}.{captured_note}</p>"
        )
    elif len(ok_by_metric):
        prose = (
            f"<p class='context'>Every metric leaves the same {held_ok} of features captionable, so on this sample "
            "the metric does not decide whether a feature gets a caption at all — only which shapes the LLM is "
            f"shown, and how much of the feature they account for.{captured_note}</p>"
        )
    return context + figures_block(figs) + prose


# --------------------------------------------------------------------------------------------
# 9. Cluster browser (one JSON blob + client-side SVG, as in `zeitgeist.features.shape_browser`)
# --------------------------------------------------------------------------------------------


def _browser_axes(frame: pd.DataFrame) -> list[tuple[str, str, list[str], list[str]]]:
    """The one-at-a-time axes the browser steps along: `(title, note, config names, setting labels)`.

    Only the OFAT slices go into the payload. Every configuration's shapes are stored for the
    browsable features, but shipping all of them would be tens of MB of curves for columns nobody
    can line up against anything.

    The setting labels are what a column header and its chip are called — `f0.8`, `min 5%`,
    `MAD off` — spelled by `AXIS_LABELS`, the same function the agreement matrices use, so the two
    cannot drift into calling the same setting different things.
    """
    axes: list[tuple[str, str, list[str], list[str]]] = []
    for knob, note in (
        ("metric", "distance between two shape-normalized patches"),
        ("cut", "forced k, then threshold factor"),
        ("linkage_method", "how two groups are merged"),
        ("min_cluster_fraction", "the share of a feature below which a cluster is dissolved"),
        ("mad_label", "the outlier test's multiplier; 'off' disables it"),
    ):
        subset = _vary(frame, knob).drop_duplicates("config")
        if subset.empty:
            continue
        # Columns read as a progression only in the knob's own order, not the artifact's storage order.
        values = _present(AXIS_VALUES[knob], subset[knob])
        names = list(subset.set_index(knob).reindex(values)["config"])
        spell = AXIS_LABELS[knob]
        if len(names) > 1:
            axes.append((AXIS_TITLES.get(knob, knob), note, names, [str(spell(value)) for value in values]))
    return axes


def _cluster_members(labels: np.ndarray, rank: int) -> np.ndarray:
    """Rows of one cluster in a trimmed label row; the diverse bucket is both negative labels."""
    if rank >= 0:
        return np.flatnonzero(labels == rank)
    return np.flatnonzero((labels == LABEL_DIVERSE_SMALL) | (labels == LABEL_DIVERSE_OUTLIER))


def _sample_pool(patches: np.ndarray, feature_id: int) -> tuple[np.ndarray, np.ndarray]:
    """A bounded, fixed subsample of a feature's patches: `(row indices, rank of each row)`.

    Every cluster draws its example members from this one pool, so overlapping clusters across
    the ~38 configurations reuse the same curves and the payload ships each curve once. The
    order is seeded by the feature id, which keeps a rebuilt report identical to the last one.
    """
    order = np.random.default_rng(feature_id).permutation(len(patches))
    position = np.empty(len(patches), dtype=np.int64)
    position[order] = np.arange(len(patches))
    return order[:BROWSER_POOL], position


def _browser_payload(artifact: SweepArtifact, frame: pd.DataFrame, sensitivity: pd.Series) -> dict | None:
    """Per-cluster curves for the browsable features along each OFAT axis, rounded and positional.

    Positional rows rather than objects, and shapes rounded to 2 dp, for the reason
    :mod:`zeitgeist.features.shape_browser` documents: the blob is inlined into the page, and keys repeated
    a few hundred thousand times cost more than the numbers do. Schema::

        {patch_size, n_missing, min_fraction, sample_options, sample_default,
         configs: [[name, "metric · cut · linkage · min · MAD"], ...],
         axes:    [[label, note, [configIndex, ...], [setting label, ...]], ...],
         features:[[feature_id, sensitivity, pool[[value, ...]], columns], ...]}

        column  = [configIndex, nRealClustersInPartition, [cluster, ...]]
        cluster = [rank, n_patches, fraction, medoid[], envelope_lo[], envelope_hi[], [poolIndex, ...]]

    ``rank`` is ``-1`` for the diverse bucket, which always sorts last within a configuration and
    is exempt from `MIN_BROWSER_FRACTION`: it is drawn unconditionally (the sweep never truncates
    it either — see `--browser-clusters`), so the page can say plainly how much of a feature is
    unexplained rather than have a thin diverse bucket silently vanish. It is also excluded from
    ``nRealClustersInPartition``, since that count answers "how many clusters", not "how many
    rows" — the diverse bucket is not a cluster. Real clusters under `MIN_BROWSER_FRACTION` are
    left out, as are ranks the sweep truncated; the column knows how many real clusters the
    partition had, so the page can say how many of them are shown. Returns ``None`` when the sweep
    stored no shapes, which is what lets the section say so.
    """
    if artifact.shapes.empty:
        return None
    axes = _browser_axes(frame)
    if not axes:
        return None

    wanted: list[str] = list(dict.fromkeys(name for _, _, names, _ in axes for name in names))
    index_of = {name: position for position, name in enumerate(wanted)}
    config_rows = {artifact.config_index(name): name for name in wanted}

    shapes = artifact.shapes
    large_enough = shapes["fraction"] >= MIN_BROWSER_FRACTION
    kept = shapes[shapes["config_index"].isin(config_rows) & (large_enough | (shapes["rank"] < 0))]
    if kept.empty:
        return None
    curves = {name: np.asarray(values, dtype=float) for name, values in artifact.curves.items()}

    knobs = artifact.configs.set_index("config")
    configs = []
    for name in wanted:
        row = knobs.loc[name]
        mad = "off" if not np.isfinite(row["outlier_mad_multiplier"]) else f"{row['outlier_mad_multiplier']:g}"
        configs.append(
            [
                name,
                f"{row['metric']} · cut {row['cut']} · {row['linkage_method']} linkage · "
                f"min {row['min_cluster_fraction']:.0%} · MAD {mad}",
            ]
        )

    features: list[list] = []
    for feature_id in sorted(kept["feature_id"].unique()):
        rows = kept[kept["feature_id"] == feature_id]
        feature_row = artifact.feature_row(int(feature_id))
        used = int(artifact.n_patches[feature_row])
        # The artifact stores raw patches, but both curves drawn beside them — the medoid and the
        # envelope — come from `PatchClusterResult`, whose accessors all return `shape_patches`.
        # Normalize here or the overlay is in a different space from the shape it is meant to
        # check, off by each patch's own offset and scale: the clustering compared shapes, so the
        # browser has to draw shapes.
        patches = shape_normalize(artifact.patches[feature_row, :used])
        pool, position = _sample_pool(patches, int(feature_id))
        pool_index = {int(row_index): slot for slot, row_index in enumerate(pool)}

        columns: list[list] = []
        for config_index, group in rows.groupby("config_index", sort=True):
            labels = artifact.labels[feature_row, int(config_index), :used]
            real = labels[labels >= 0]
            n_clusters = int(real.max()) + 1 if len(real) else 0

            clusters = []
            for row in group.sort_values("rank", key=_diverse_last).itertuples():
                slot = int(row.Index)
                members = _cluster_members(labels, int(row.rank))
                ranked = members[np.argsort(position[members])]
                samples = [pool_index[int(member)] for member in ranked if int(member) in pool_index]
                if len(samples) < 2:
                    # A cluster the bounded pool happened to miss: extend the pool rather than
                    # show an empty overlay for it.
                    for member in ranked[:BROWSER_SAMPLE_EXTENSION]:
                        if int(member) not in pool_index:
                            pool_index[int(member)] = len(pool_index)
                            pool = np.append(pool, int(member))
                    samples = [pool_index[int(member)] for member in ranked if int(member) in pool_index]
                clusters.append(
                    [
                        int(row.rank),
                        int(row.n_patches),
                        round_number(row.fraction, 4),
                        round_shape(curves["medoid"][slot], SHAPE_DECIMALS),
                        round_shape(curves["envelope_lo"][slot], SHAPE_DECIMALS),
                        round_shape(curves["envelope_hi"][slot], SHAPE_DECIMALS),
                        # Every pool member the cluster has, not truncated: the browser's "members"
                        # control picks how many of these to draw at render time.
                        samples,
                    ]
                )
            columns.append([index_of[config_rows[int(config_index)]], n_clusters, clusters])
        # `round_number` collapses a non-finite value to 0, which here would read as "this
        # feature is maximally contested" — exactly backwards. Undefined stays undefined.
        score = float(sensitivity.get(int(feature_id), np.nan))
        features.append(
            [
                int(feature_id),
                round_number(score, 3) if np.isfinite(score) else None,
                [round_shape(patches[row_index], SHAPE_DECIMALS) for row_index in pool],
                columns,
            ]
        )

    # Least agreement first: the contested features are the ones worth opening on.
    features.sort(key=lambda feature: (feature[1] is None, feature[1] if feature[1] is not None else 0.0))
    browsable = {int(value) for value in kept["feature_id"].unique()}
    return {
        "patch_size": int(artifact.attrs.get("patch_size", curves["medoid"].shape[1] if curves else 16)),
        "configs": configs,
        "axes": [[label, note, [index_of[name] for name in names], labels] for label, note, names, labels in axes],
        "features": features,
        "min_fraction": MIN_BROWSER_FRACTION,
        # `null` (None) stands for "all"; the script reads this once to build the <select>.
        "sample_options": list(BROWSER_SAMPLE_OPTIONS),
        "sample_default": BROWSER_SAMPLES_DEFAULT_INDEX,
        # Only the count is shown; the ids of unbrowsable features would be dead weight in the blob.
        "n_missing": int(len(artifact.feature_ids) - len(browsable)),
    }


def _browser_html(payload: dict) -> str:
    """The widget's static skeleton; the script fills every region below from the JSON blob."""
    missing = payload["n_missing"]
    note = (
        f"Of the {len(payload['features']) + missing} swept features, {len(payload['features'])} have stored "
        "per-cluster shapes and can be browsed here."
        if missing
        else "Every swept feature has stored shapes."
    )
    return (
        "<p class='context'>The one place to look at what a knob actually did to a feature. Pick a feature and a "
        "knob: <b>every setting of that knob becomes a column</b>, and every cluster in it a chart, largest first "
        "with the leftover <b class='cs-div-label'>diverse</b> bucket last, set apart by a dashed border and its "
        "own hue — so the <i>n</i>-th row lines up across columns and you can read sideways to see a cluster "
        "survive, split or dissolve. Use the chips to drop settings you are not comparing; the grid re-scales to "
        "what is left. Each column header carries a <b>composition strip</b>: the whole feature as one bar, one "
        "segment per cluster, with the hatched tail standing for everything too small or too far down the ranking "
        "to be drawn. Each chart shows the cluster's 10/90 envelope and its <b>medoid</b>, over a tint whose width "
        "is that cluster's share; the medoid is a real member patch rather than an average, so it is always a "
        "shape some patch actually had — choose how many sampled members to overlay to judge whether it is a fair "
        "stand-in for the rest of them. Every curve here is <b>shape-normalized</b> — each patch's own offset and "
        "scale removed, which is what the clustering compared — so the vertical axis is standard deviations of "
        "that patch, not activation. "
        f"Ranked clusters holding under {payload['min_fraction']:.0%} of a feature's patches are not drawn; the "
        "<b class='cs-div-label'>diverse</b> bucket is always drawn regardless of its size, since it is what is "
        "left over rather than a ranked finding — its own card caption carries its share. Each column's footer "
        f"says how much of the feature its <i>ranked</i> clusters account for, never folding diverse into that "
        f"figure. {html.escape(note)}</p>"
        "<noscript><p class='note'>This browser needs JavaScript; the aggregate sections above cover the same "
        "run.</p></noscript>"
        "<div class='cs needs-js' id='cs-root'>"
        "<div class='cs-bar'>"
        "<label>feature <select id='cs-feature' aria-label='Feature to browse'></select></label>"
        "<label>knob <select id='cs-axis' aria-label='Configuration axis to step along'></select></label>"
        "<label>members <select id='cs-samples' aria-label='Sampled members to overlay per cluster'></select></label>"
        "<span class='cs-legend'>"
        "<span class='cs-key'><span class='cs-swatch cs-sw-med'></span>medoid</span>"
        "<span class='cs-key'><span class='cs-swatch cs-band-swatch'></span>10/90 envelope</span>"
        "<span class='cs-key'><span class='cs-swatch cs-sw-div'></span>diverse (catch-all, dashed)</span></span>"
        "</div>"
        "<div class='cs-chips' id='cs-chips' role='group' aria-label='Settings to show'></div>"
        "<p class='cs-note' id='cs-note'></p>"
        "<div class='cs-grid' id='cs-grid'></div>"
        "</div>" + json_script(payload, "cs-data")
    )


#: A single-hue ramp for the composition strip, darkest first. Deliberately not `CLUSTER_COLORS`:
#: cluster ranks are an *ordering*, so a ramp says "largest first" at a glance, where six unrelated
#: categorical hues would invite a reader to match a segment against something else on the page.
_STRIP_RAMP = ("#2A4869", "#3C6089", "#4C78A8", "#7297BE", "#98B5D3", "#BED3E8")
#: The medoid is the only curve drawn over the envelope, so one fixed hue covers it — named here
#: because the legend swatch and the polyline's stroke have to be the same colour.
_MEDOID_HUE = CLUSTER_COLORS[0]
#: The diverse bucket is a different kind of thing from a cluster, so it gets a different hue in
#: both the strip and the caption tint — unexplained mass should not look like a finding.
_DIVERSE_HUE = CLUSTER_COLORS[3]

_BROWSER_STYLE = fill_template(
    load_asset("sweep_browser.css"), diverse_hue=_DIVERSE_HUE, rank_tint_hue=CLUSTER_COLORS[0], medoid_hue=_MEDOID_HUE
) + "".join(f".cs-seg-{index} {{ background:{color}; }}\n" for index, color in enumerate(_STRIP_RAMP))

_BROWSER_SCRIPT = fill_template(load_asset("sweep_browser.js"), shape_chart_js=SHAPE_CHART_JS.strip())


# --------------------------------------------------------------------------------------------
# 10. Run configuration, timings, full config table
# --------------------------------------------------------------------------------------------


def _config_display(configs: pd.DataFrame) -> pd.DataFrame:
    """The config grid with its "not applicable" sentinels blanked, so the table reads as knobs.

    The artifact stores ``-1``/``NaN``/``inf`` where a knob does not apply to a configuration
    (there is no ``max_shift`` for DTW), which is right for a numeric dataset and unreadable in
    the full configuration table.
    """
    frame = configs.copy()
    for column in ("max_shift", "sakoe_chiba_radius", "num_clusters"):
        frame[column] = frame[column].astype(object).where(configs[column] >= 0, "")
    frame["distance_threshold_factor"] = (
        frame["distance_threshold_factor"].astype(object).where(configs["distance_threshold_factor"].notna(), "")
    )
    finite = np.isfinite(configs["outlier_mad_multiplier"].to_numpy(dtype=float))
    frame["outlier_mad_multiplier"] = frame["outlier_mad_multiplier"].astype(object).where(finite, "off")
    return frame


def _run_section(artifact: SweepArtifact) -> str:
    attrs = dict(artifact.attrs)
    wall = attrs.get("wall_seconds")
    identity = {
        "schema version": attrs.get("schema_version"),
        "SAE path": attrs.get("sae_path"),
        "analysis path": attrs.get("analysis_path"),
        "features swept": attrs.get("n_features"),
        "configurations": attrs.get("n_configs"),
        "patch size": attrs.get("patch_size"),
        "max patches per feature": attrs.get("max_patches"),
        "min patches per feature": attrs.get("min_patches"),
        "workers": attrs.get("workers"),
        "wall time": fmt_duration(wall) if wall is not None else None,
        "patches per feature (actual)": (
            f"median {int(np.median(artifact.n_patches))}, range {int(artifact.n_patches.min())}"
            f"-{int(artifact.n_patches.max())}"
            if len(artifact.n_patches)
            else None
        ),
    }

    timing_html, timing_prose = "", ""
    if not artifact.timings.empty:
        # Per 1000 features, not per feature: a run is planned over a whole SAE, and 0.0104 vs 14.3
        # does not read as the difference between ten seconds and four hours.
        per_metric = COST_FEATURES * artifact.timings.groupby("metric")["seconds"].mean()
        order = [name for name in _metric_order(pd.DataFrame({"metric": per_metric.index})) if name in per_metric.index]
        per_metric = per_metric.reindex(order)
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        ax.barh(np.arange(len(per_metric)), per_metric.to_numpy(), color=CLUSTER_COLORS[0])
        ax.set_yticks(np.arange(len(per_metric)))
        ax.set_yticklabels(per_metric.index)
        ax.set_xscale("log")
        ax.set_xlabel(f"Mean Seconds per {COST_FEATURES:,} Features (Log)")
        ax.set_title("Distance-Matrix Cost per Metric")
        ax.invert_yaxis()
        timing_html = embed_svg(
            fig,
            alt="Distance-matrix cost per metric",
            caption=(
                f"The whole cost of a configuration, scaled to {COST_FEATURES:,} features: cutting a dendrogram is "
                "milliseconds, the distances are not. One core per feature, as the sweep ran them."
            ),
        )
        cheapest, dearest = per_metric.idxmin(), per_metric.idxmax()
        ratio = per_metric.max() / per_metric.min() if per_metric.min() > 0 else np.nan
        held = per_metric.get(str(PINNED_KNOBS["metric"]), np.nan)

        def cost(value: float) -> str:
            """Seconds, spelled the way a reader plans with — never `1.05e+04`, never `nan s`."""
            digits = fmt_number(value, ",.0f" if value >= 1000 else ".3g")
            if digits == "n/a":
                return digits
            # A wall-clock gloss earns its parentheses only once seconds stop being readable.
            return f"{digits} s ({fmt_duration(value)})" if value >= 60 else f"{digits} s"

        timing_prose = (
            f"<p class='context'>This is the honest cost axis, in seconds per {COST_FEATURES:,} features — one "
            f"core-second each, so a real run divides by however many workers it gets. "
            f"<code>{html.escape(str(dearest))}</code> costs {cost(per_metric.max())} against "
            f"<code>{html.escape(str(cheapest))}</code>'s {cost(per_metric.min())} — a factor of "
            f"{fmt_number(ratio, '.0f')}. The metric the pipeline ships, "
            f"<code>{html.escape(str(PINNED_KNOBS['metric']))}</code>, costs {cost(held)}; whether that is worth "
            "paying is exactly what the agreement matrices in the first section answer.</p>"
        )

    table = dataframe_table(_config_display(artifact.configs), max_rows=len(artifact.configs))
    details = (
        f"<details><summary>All {len(artifact.configs)} configurations, one row per knob combination</summary>"
        f"{table}</details>"
    )
    return (
        "<p class='context'>What produced this page, what it cost, and the exact configuration grid behind every "
        "figure above.</p>" + kv_table(identity) + figures_block(timing_html) + timing_prose + details
    )


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


def _spell_config(config: SweepConfig) -> str:
    """A configuration's name followed by its knobs in words, for the header's identity table."""
    cut = (
        f"cut {config.cut_name} ({config.distance_threshold_factor:g} x max merge height)"
        if config.num_clusters is None
        else f"cut {config.cut_name} (forced {config.num_clusters} clusters)"
    )
    return (
        f"{config.name} — {config.metric.name}, {cut}, {config.linkage_method} linkage, "
        f"min cluster share {config.min_cluster_fraction:.0%}, outlier MAD {config.mad_name}"
    )


def _header_html(artifact: SweepArtifact) -> str:
    attrs = artifact.attrs
    wall = attrs.get("wall_seconds")
    subtitle = (
        f"{int(attrs.get('n_features', len(artifact.feature_ids)))} features x "
        f"{int(attrs.get('n_configs', len(artifact.configs)))} configurations"
        + (f" · swept in {fmt_duration(wall)}" if wall is not None else "")
    )
    identity = {
        "SAE": attrs.get("sae_path"),
        "sweep artifact": str(artifact.path),
        "features sampled": int(attrs.get("n_features", len(artifact.feature_ids))),
        "configurations": int(attrs.get("n_configs", len(artifact.configs))),
        "patches per feature": f"{attrs.get('min_patches')}-{attrs.get('max_patches')} of length {attrs.get('patch_size')}",
        "currently used configuration": _spell_config(SHIPPING_CONFIG),
        "captioning's alternative configuration": f"{LEGACY_CAPTION.name} (compared here, not run by the pipeline)",
    }
    return (
        "<h1>Shape-clustering sweep</h1>"
        f"<p class='sub'>{html.escape(subtitle)}</p>"
        "<p class='context'>One clustering configuration decides both a feature's geometricity verdict and what "
        "the captioning LLM is ever shown. This page compares the alternatives on the same features and the same "
        "patches. One configuration is singled out below — the one the pipeline runs (the row beneath it is "
        "an alternative setting the pipeline does not use). It is named for two reasons at once: it is what a reader's "
        "existing results came from, and it is where every one-at-a-time axis holds the four knobs it is not "
        "varying, so each of those figures reads as <em>what moving this one knob would cost</em>. <b>It is not a "
        "reference:</b> every agreement number on this page is between two alternatives, so nothing scores well "
        "merely by resembling what already ships, and the incumbent cannot come out perfect by "
        "construction.</p>" + kv_table(identity)
    )


def build_sweep_report(artifact_path: Path, out_html: Path) -> Path:
    """Render `cluster_sweep.h5` into one standalone HTML page; return the path written.

    Writes exactly one file: the artifact is the source of truth, and every figure, table and
    interactive curve on the page is derived from it at render time.
    """
    artifact_path, out_html = Path(artifact_path), Path(out_html)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing sweep artifact: {artifact_path}")

    apply_plot_theme()
    artifact = load_sweep(artifact_path)
    frame = _joined(artifact)
    sizes = cluster_size_matrix(artifact.labels)  # one F*C Python pass; reused by the caption section

    agreement = _axis_agreement(artifact)
    sensitivity = _sensitivity(artifact, agreement)
    payload = _browser_payload(artifact, frame, sensitivity)
    extra_style, extra_script = "", ""
    if payload is not None:
        browser_body = _browser_html(payload)
        size = len(browser_body.encode("utf-8"))
        if size > BROWSER_BUDGET_BYTES:
            logger.warning(
                "Cluster browser payload is %.1f MB; re-run the sweep with fewer --browser-features", size / 1e6
            )
        extra_style = COMPOSITION_STRIP_CSS + _BROWSER_STYLE
        extra_script = COMPOSITION_STRIP_JS + _BROWSER_SCRIPT
        logger.info(
            "Cluster browser: %d feature(s) x %d configuration(s), %.2f MB inline",
            len(payload["features"]),
            len(payload["configs"]),
            size / 1e6,
        )
    else:
        browser_body = _unavailable(
            "This sweep stored no per-cluster shapes, so there is nothing to browse. Re-run "
            "'zeitgeist compare cluster-sweep' with --browser-features to populate it."
        )

    page = Page(title="Shape-clustering sweep")
    page.add("sensitivity", "Which knob decides the partition", _sensitivity_section(agreement, sensitivity))
    page.add("metric", "Metric", _metric_section(frame, agreement))
    page.add("cut", "Cut: forced k vs threshold factor", _cut_section(frame))
    page.add("metric-cut", "Metric x cut", _metric_cut_section(frame))
    page.add("linkage", "Linkage", _linkage_section(frame))
    page.add("diverse", "Diverse cutoffs", _diverse_section(frame))
    page.add("geometricity", "Downstream: geometricity label", _geometricity_section(artifact, frame))
    page.add("captioning", "Downstream: captioning", _caption_section(artifact, frame, sizes))
    page.add("browser", "Cluster browser", browser_body)
    page.add("run", "Run configuration & cost", _run_section(artifact))
    document = page.render(_header_html(artifact), extra_style=extra_style, extra_script=extra_script)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(document, encoding="utf-8")
    logger.info("Wrote sweep report to %s (%.2f MB)", out_html, len(document.encode("utf-8")) / 1e6)
    return out_html
