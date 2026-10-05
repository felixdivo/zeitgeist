"""Paper figures for the one-factor-at-a-time studies that branch off the baseline SAE recipe.

Every study varies one recipe knob (:data:`STUDIES`) away from
:data:`~zeitgeist.compare.checkpoints.BASELINE_RECIPE` on one base model while every other knob
holds its baseline value, so -- unlike ``compare checkpoints``, which draws every discovered run
and lets the studies overlap -- each figure shows exactly one study's runs. The baseline recipe was
trained on every layer; the variants on a few. Per study, :func:`render_study` writes:

- ``by_layer.pdf`` -- the four :data:`~zeitgeist.compare.checkpoints.HEADLINE_METRICS` over the
  model's layers (1-based, layer 0 being the model input), one series per value of the varied knob; ``by_layer/<metric>.pdf`` is
  the same view for every metric in :data:`~zeitgeist.compare.checkpoints.METRICS`, one per file.
  Every study's by-layer figures share one y scale per metric. Skipped when the variants sit on a
  single layer.
- ``summary.pdf`` -- the same four metrics side by side over the varied knob itself. A numeric
  knob is a line per layer the variants were trained on; a categorical one is a bar per value (the
  mean over the layers every value was trained on) with each layer's own value as a dot on it, in
  layer order, colored as in the by-layer figure.

The baseline is gray in every figure.

Metric definitions and null values: FVU = sum ||x - x_hat||^2 / sum ||x - mean(x)||^2 (null 1);
mono / duo / hop-0 shares are over their own stage's classified latents (null 0). See
docs/compare_checkpoints.md.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from zeitgeist.compare.checkpoints import (
    AXES_BY_NAME,
    BASELINE_RECIPE,
    HEADLINE_METRICS,
    METRICS,
    Metric,
    build_metrics_frame,
    cell_value,
    discover_checkpoints,
    filter_checkpoints,
    fmt_num,
    style_fraction_axis,
    style_magnitude_axis,
    value_matches,
)
from zeitgeist.report_html import (
    CLUSTER_COLORS,
    PAPER_COLUMN_WIDTH,
    PAPER_RC,
    PAPER_ROW_WIDTH,
    apply_plot_theme,
)

logger = logging.getLogger("checkpoint_studies")


@dataclass(frozen=True)
class Study:
    """One recipe knob varied away from the baseline, every other knob held at its baseline value.

    ``series_axis`` is a second knob varied jointly with ``axis`` (a grid, e.g. contrastive
    coefficient x temperature); in the summary figure its values become extra series rather than
    extra x positions. ``values``, if given, are the only off-baseline settings of ``axis`` drawn
    (raw cfg values) -- for a knob whose other settings belong to a different comparison.
    """

    name: str
    axis: str
    series_axis: str | None = None
    values: tuple[str, ...] = ()

    @property
    def varied(self) -> tuple[str, ...]:
        return (self.axis,) if self.series_axis is None else (self.axis, self.series_axis)


STUDIES: tuple[Study, ...] = (
    Study("steps", "steps"),
    Study("k", "k"),
    Study("expansion", "expansion"),
    Study("sae-type", "sae-type"),
    Study("data-mix", "data-mix"),
    # The same architecture and depth pretrained on synthetic data only; every other base model is
    # a different network with a different depth, compared by `compare model-radar` instead.
    Study("model", "model", values=("autogluon/chronos-2-synth",)),
    Study("contrastive", "contrastive-coef", series_axis="temperature"),
)

STUDIES_BY_NAME: dict[str, Study] = {study.name: study for study in STUDIES}

_ROW_SIZE = (PAPER_ROW_WIDTH, 1.8)
_PANEL_SIZE = (PAPER_COLUMN_WIDTH, 2.3)
# The baseline is the reference every variant is read against, so it is the one series drawn in
# the repo's reference gray (see the figures skill), in every figure: the heavy line in a by-layer
# plot, the dotted marker line in a numeric summary, the bar in a categorical one.
_BASELINE_GRAY = "#8c8c8c"
_BASELINE_WIDTH = 2.2

# A numeric knob's value and the layer are both ordered, so both get sequential ramps rather than
# the qualitative "muted" cycle -- but two different ramps, because a numeric study's by-layer
# figure (colored by knob value) and its summary (colored by layer) sit side by side in the paper
# and must not read as one legend. The ends are pulled in so no series is a near-invisible yellow.
_LAYER_CMAP = "viridis"
_VALUE_CMAP = "plasma"
_CMAP_RANGE = (0.05, 0.8)


def baseline_for(model: str) -> dict[str, str]:
    """:data:`BASELINE_RECIPE` on one base model, as ``--filter``-style raw values."""
    return {"model": model, **BASELINE_RECIPE}


def select_study(frame: pd.DataFrame, study: Study, baseline: Mapping[str, str]) -> pd.DataFrame:
    """The rows of ``frame`` that hold every baseline knob except the ones ``study`` varies.

    A hyperparameter axis that only one architecture has (the T-SAE's contrastive knobs, see
    :attr:`~zeitgeist.compare.checkpoints.Axis.architecture`) cannot disqualify a row of another
    architecture -- a BatchTopK SAE has no contrastive coefficient to be off-baseline in.
    """
    keep = frame["layer"].notna()
    for name, value in baseline.items():
        if name in study.varied:
            continue
        axis = AXES_BY_NAME[name]
        matches = frame[name].map(lambda v, axis=axis, value=value: value_matches(axis, v, [value])).astype(bool)
        if axis.architecture is not None:
            matches |= frame["sae-type"] != axis.architecture
        keep &= matches
    if study.values:
        axis = AXES_BY_NAME[study.axis]
        wanted = [baseline[study.axis], *study.values]
        keep &= frame[study.axis].map(lambda v: value_matches(axis, v, wanted)).astype(bool)
    return frame[keep]


def _keys(frame: pd.DataFrame, study: Study) -> pd.Series:
    return frame[list(study.varied)].apply(tuple, axis=1)


def _baseline_key(study: Study, baseline: Mapping[str, str], keys: Sequence[tuple]) -> tuple | None:
    for key in keys:
        if all(
            value_matches(AXES_BY_NAME[name], value, [baseline[name]])
            for name, value in zip(study.varied, key, strict=True)
        ):
            return key
    return None


def _ordered_keys(study: Study, keys: Sequence[tuple], baseline_key: tuple | None) -> list[tuple]:
    """Numeric knobs in value order; categorical ones with the baseline first, then alphabetical."""
    unique = list(dict.fromkeys(keys))
    if AXES_BY_NAME[study.axis].kind == "numeric":
        return sorted(unique)
    return sorted(unique, key=lambda key: (key != baseline_key, tuple(map(str, key))))


def _studied_layers(selected: pd.DataFrame, study: Study) -> list[float]:
    """Layers holding at least two distinct settings of the varied knob(s) -- where a comparison exists."""
    counts = selected.drop_duplicates(["layer", *study.varied]).groupby("layer").size()
    return sorted(float(layer) for layer, n in counts.items() if n >= 2)


def _ramp(cmap: str, fraction: float) -> tuple:
    low, high = _CMAP_RANGE
    return plt.get_cmap(cmap)(low + (high - low) * fraction)


def _layer_color(layer: float, n_layers: int) -> tuple:
    """A fixed color per layer, so layer 7 reads the same in every study's summary.

    The ramp spans layer 0 (the model input) to ``n_layers`` (the last block), so an input-layer
    SAE gets the first color rather than falling off the low end.
    """
    return _ramp(_LAYER_CMAP, layer / max(n_layers, 1))


def _layers_text(layers: Sequence[float]) -> str:
    """``3, 7, 11``, or an en-dash range ``1-12`` for a contiguous run too long to list."""
    if len(layers) > 3 and np.allclose(np.diff(layers), 1):
        return f"{layers[0]:g}\N{EN DASH}{layers[-1]:g}"
    return ", ".join(f"{layer:g}" for layer in layers)


def _short_value(axis_name: str, value: float) -> str:
    """A tick label: the axis title already names the quantity, so no ``k=`` / ``steps`` suffix."""
    if axis_name == "steps":
        return f"{value / 1000:g}k"
    if axis_name == "expansion":
        return rf"{fmt_num(value)}$\times$"
    return fmt_num(value)


def _value_label(axis_name: str, value: object) -> str:
    """A legend entry: no axis title sits beside it, so it names its quantity -- as math where the axis label does."""
    symbol = {"k": "k", "contrastive-coef": r"\lambda_\mathrm{temp}", "temperature": r"\tau"}.get(axis_name)
    if symbol is not None:
        return rf"${symbol} = {fmt_num(float(value))}$"
    if axis_name == "steps":
        return f"{_short_value(axis_name, float(value))} Steps"
    if axis_name == "expansion":
        return f"{_short_value(axis_name, float(value))} Expansion"
    return AXES_BY_NAME[axis_name].format_value(value)


def _key_label(study: Study, key: tuple, baseline_key: tuple | None) -> str:
    label = ", ".join(_value_label(name, value) for name, value in zip(study.varied, key, strict=True))
    return f"{label} (Baseline)" if key == baseline_key else label


def _key_colors(study: Study, ordered: Sequence[tuple], baseline_key: tuple | None) -> dict[tuple, tuple | str]:
    """The baseline gray; every other key by its primary knob -- a sequential ramp if ordered, else muted."""
    primary = list(dict.fromkeys(key[0] for key in ordered if key != baseline_key))
    if AXES_BY_NAME[study.axis].kind == "numeric":
        colors = {v: _ramp(_VALUE_CMAP, i / max(len(primary) - 1, 1)) for i, v in enumerate(primary)}
    else:
        colors = {v: CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i, v in enumerate(primary)}
    return {key: _BASELINE_GRAY if key == baseline_key else colors[key[0]] for key in ordered}


_SECONDARY_STYLES = (("-", "o"), ("--", "s"), (":", "^"))


def _secondary_styles(study: Study, ordered: Sequence[tuple]) -> dict[tuple, tuple[str, str]]:
    """Linestyle + marker per value of the second knob, if any; every key solid-with-dots otherwise."""
    if study.series_axis is None:
        return {key: _SECONDARY_STYLES[0] for key in ordered}
    secondary = sorted(dict.fromkeys(key[1] for key in ordered))
    style = {v: _SECONDARY_STYLES[i % len(_SECONDARY_STYLES)] for i, v in enumerate(secondary)}
    return {key: style[key[1]] for key in ordered}


def _style_share_or_magnitude(ax: Axes, values: pd.Series, *, percent: bool) -> None:
    """Zero-based y axis (the comparison rule's); shares print as percentages, like the model radar."""
    if percent:
        style_fraction_axis(ax, values)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}"))
    else:
        style_magnitude_axis(ax, values)


def _style_layer_axis(ax: Axes, first_layer: int, n_layers: int) -> None:
    """Layers ``first_layer`` (0 when an SAE reads the model input, else 1) through ``n_layers``."""
    ax.set_xlim(first_layer - 0.5, n_layers + 0.5)
    # Every layer gets a tick, every other layer a label: twelve labels don't fit a 1.6in panel.
    # Odd layers are labelled because the default early/mid/late blocks (2, 6, 10 zero-based) are
    # layers 3, 7 and 11 -- the layers most studies were trained on.
    ax.xaxis.set_major_locator(FixedLocator(list(range(1, n_layers + 1, 2))))
    ax.xaxis.set_minor_locator(FixedLocator(list(range(first_layer, n_layers + 1))))
    ax.tick_params(axis="x", which="minor", length=1.5, width=0.5)
    ax.grid(axis="x", which="major", visible=False)


def _draw_by_layer(
    ax: Axes,
    selected: pd.DataFrame,
    study: Study,
    column: str,
    ordered: Sequence[tuple],
    baseline_key: tuple | None,
    colors: Mapping[tuple, object],
    styles: Mapping[tuple, tuple[str, str]],
) -> None:
    keys = _keys(selected, study)
    for key in ordered:
        rows = selected[(keys == key) & selected[column].notna()]
        layers = sorted(rows["layer"].unique())
        values = [
            cell_value(rows, rows["layer"] == layer, column, cell=f"{study.name}: {key!r}, layer {layer:g}")
            for layer in layers
        ]
        is_baseline = key == baseline_key
        linestyle, marker = styles[key]
        # A variant trained on a few layers only (3, 7, 11) is drawn dashed between them: the line
        # guides the eye from one measured layer to the next, but nothing was measured in between.
        contiguous = len(layers) > 1 and np.allclose(np.diff(layers), 1)
        ax.plot(
            layers,
            values,
            color=colors[key],
            linestyle=linestyle if contiguous or is_baseline else "--",
            linewidth=_BASELINE_WIDTH if is_baseline else 1.1,
            marker=marker,
            markersize=3.4 if is_baseline else 4.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=2 if is_baseline else 3,
            label=_key_label(study, key, baseline_key),
        )


def _top_legend(fig: plt.Figure, handles: Sequence, labels: Sequence[str]) -> None:
    """A figure legend above the panels, in the fewest rows that fit the figure's width.

    Entries run left to right, then wrap -- matplotlib fills a multi-row legend column by column,
    which would scatter an ordered knob's values.
    """
    for ncol in range(len(labels), 0, -1):
        order = [i for column in range(ncol) for i in range(column, len(labels), ncol)]
        legend = fig.legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            loc="outside upper center",
            ncol=ncol,
            frameon=False,
            # A thin inner pad: the gap to the panel titles below comes from the layout's h_pad.
            borderpad=0.2,
            handlelength=2.0,
            handletextpad=0.5,
            columnspacing=1.2,
        )
        if ncol == 1 or legend.get_window_extent(fig.canvas.get_renderer()).width <= fig.bbox.width:
            return
        legend.remove()


def _numeric_x_axis(ax: Axes, axis_name: str, values: Sequence[float]) -> None:
    """Ticks only at trained values; log-spaced when the values are (as for k, expansion, the contrastive weight)."""
    values = sorted(values)
    if values[0] > 0 and values[-1] / values[0] >= 8:
        powers_of_two = all(math.isclose(math.log2(v), round(math.log2(v))) for v in values)
        ax.set_xscale("log", base=2 if powers_of_two else 10)
        pad = (values[-1] / values[0]) ** 0.08
        ax.set_xlim(values[0] / pad, values[-1] * pad)
    else:
        pad = 0.08 * (values[-1] - values[0])
        ax.set_xlim(values[0] - pad, values[-1] + pad)
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _short_value(axis_name, v)))
    ax.grid(axis="x", visible=False)


def _draw_summary_numeric(
    ax: Axes,
    selected: pd.DataFrame,
    study: Study,
    column: str,
    series: Sequence[tuple[float, object]],
    series_styles: Mapping[tuple[float, object], tuple[object, str, str]],
    baseline_x: float | None,
) -> None:
    for layer, secondary in series:
        mask = (selected["layer"] == layer) & selected[column].notna()
        if study.series_axis is not None:
            mask &= selected[study.series_axis] == secondary
        rows = selected[mask]
        xs = sorted(rows[study.axis].unique())
        ys = [cell_value(rows, rows[study.axis] == x, column, cell=f"{study.name}: layer {layer:g}, {x!r}") for x in xs]
        color, linestyle, marker = series_styles[(layer, secondary)]
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=1.3,
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=3,
        )
    if baseline_x is not None:
        ax.axvline(baseline_x, color=_BASELINE_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    _numeric_x_axis(ax, study.axis, sorted(selected[study.axis].dropna().unique()))


def _draw_summary_categorical(
    ax: Axes,
    selected: pd.DataFrame,
    study: Study,
    column: str,
    categories: Sequence[object],
    layers: Sequence[float],
    colors: Mapping[object, object],
) -> None:
    """A bar per category at its mean over ``layers``, each layer's own value a dot on it.

    ``layers`` is the set every category was trained on, so no bar averages over a different set of
    layers than its neighbours. The dots run across the bar in layer order, joined by a thin line, so
    each bar also shows how the metric moves with depth. Bars and dots are one color per category
    (the study's by-layer colors) -- which layer a dot is, is its position, the same in every bar.
    """
    offsets = np.linspace(-0.3, 0.3, len(layers)) if len(layers) > 1 else np.zeros(1)
    for i, category in enumerate(categories):
        rows = selected[(selected[study.axis] == category) & selected[column].notna()]
        values = np.array(
            [
                cell_value(rows, rows["layer"] == layer, column, cell=f"{study.name}: {category!r}, layer {layer:g}")
                for layer in layers
            ],
            dtype=float,
        )
        color = colors[category]
        if np.isnan(values).all():
            logger.info("%s, %s: no value for %r on layers %s; no bar drawn", study.name, column, category, layers)
            continue
        ax.bar(i, np.nanmean(values), width=0.8, facecolor=to_rgba(color, 0.25), edgecolor=color, linewidth=0.8)
        ax.plot(
            i + offsets,
            values,
            color=color,
            linewidth=0.7,
            marker="o",
            # Twelve dots share a bar a third of an inch wide; three have room to be as big as a line plot's.
            markersize=4 if len(layers) <= 4 else 2.8,
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=3,
        )
    ax.set_xlim(-0.55, len(categories) - 0.45)
    ax.set_xticks([])
    ax.grid(axis="x", visible=False)


def _panel_row(n: int, xlabel: str) -> tuple[plt.Figure, np.ndarray]:
    """A 7in row of ``n`` panels sharing one x label (every panel's x axis is the same quantity)."""
    fig, axes = plt.subplots(1, n, figsize=_ROW_SIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.05, wspace=0.06)
    fig.supxlabel(xlabel)
    return fig, np.atleast_1d(axes)


def _reference_rows(frame: pd.DataFrame, baseline: Mapping[str, str]) -> pd.DataFrame:
    """Every row any by-layer figure draws: each scales a metric's y axis to all of them.

    Each by-layer figure carries the full-depth baseline, which sets most of every metric's range
    anyway, so one shared scale costs little height and lets a reader hold two studies' figures side
    by side. The summaries keep their own scale -- they show three layers, not twelve, and one study's
    outlier (k=2's hop-0 share at layer 3) would flatten every other study's summary.
    """
    index: set = set()
    for study in STUDIES:
        selected = select_study(frame, study, baseline)
        if len(_studied_layers(selected, study)) > 1:
            index |= set(selected.index)
    return frame.loc[sorted(index)]


def _share_label(metric: Metric) -> str:
    """A single panel's y label: ``Dead Features (%)`` -- the unit already says it is a share."""
    return f"{metric.y_label.removeprefix('Share of ')} (%)" if metric.scale == "share" else metric.y_label


def _render_by_layer(
    selected: pd.DataFrame,
    study: Study,
    baseline: Mapping[str, str],
    n_layers: int,
    reference: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    keys = _keys(selected, study)
    baseline_key = _baseline_key(study, baseline, keys.unique())
    ordered = _ordered_keys(study, keys, baseline_key)
    colors = _key_colors(study, ordered, baseline_key)
    styles = _secondary_styles(study, ordered)
    first_layer = int(min(selected["layer"].min(), 1))
    written = []

    fig, axes = _panel_row(len(HEADLINE_METRICS), "Layer")
    for ax, metric in zip(axes, HEADLINE_METRICS, strict=True):
        _draw_by_layer(ax, selected, study, metric.column, ordered, baseline_key, colors, styles)
        _style_layer_axis(ax, first_layer, n_layers)
        _style_share_or_magnitude(ax, reference[metric.column], percent=metric.percent)
        ax.set_title(metric.title)
    _top_legend(fig, *axes[0].get_legend_handles_labels())
    path = out_dir / "by_layer.pdf"
    fig.savefig(path, pad_inches=0.02, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    (out_dir / "by_layer").mkdir(exist_ok=True)
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=_PANEL_SIZE, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.05)
        _draw_by_layer(ax, selected, study, metric.column, ordered, baseline_key, colors, styles)
        _style_layer_axis(ax, first_layer, n_layers)
        _style_share_or_magnitude(ax, reference[metric.column], percent=metric.scale == "share")
        ax.set_xlabel("Layer")
        ax.set_ylabel(_share_label(metric))
        _top_legend(fig, *ax.get_legend_handles_labels())
        path = out_dir / "by_layer" / f"{metric.stem}.pdf"
        fig.savefig(path, pad_inches=0.02, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def _render_summary(
    selected: pd.DataFrame,
    study: Study,
    baseline: Mapping[str, str],
    layers: Sequence[float],
    n_layers: int,
    path: Path,
) -> Path:
    axis = AXES_BY_NAME[study.axis]
    in_layers = selected[selected["layer"].isin(layers)]
    baseline_key = _baseline_key(study, baseline, _keys(in_layers, study).unique())

    if axis.kind == "numeric":
        fig, axes = _panel_row(len(HEADLINE_METRICS), axis.label)
        secondaries = [None] if study.series_axis is None else sorted(in_layers[study.series_axis].dropna().unique())
        series = [(layer, secondary) for layer in layers for secondary in secondaries]
        series_styles = {}
        for layer, secondary in series:
            if len(layers) > 1:
                color = _layer_color(layer, n_layers)
                linestyle, marker = _SECONDARY_STYLES[secondaries.index(secondary) % len(_SECONDARY_STYLES)]
            else:
                # One layer: the second knob is the only thing left to tell series apart, so it
                # takes the color too (sequential, since it is ordered).
                color = _ramp(_VALUE_CMAP, secondaries.index(secondary) / max(len(secondaries) - 1, 1))
                linestyle, marker = "-", "o"
            series_styles[(layer, secondary)] = (color, linestyle, marker)
        baseline_x = baseline_key[0] if baseline_key is not None else None
        for ax, metric in zip(axes, HEADLINE_METRICS, strict=True):
            _draw_summary_numeric(ax, in_layers, study, metric.column, series, series_styles, baseline_x)
            _style_share_or_magnitude(ax, in_layers[metric.column], percent=metric.percent)
            ax.set_title(metric.title)

        def series_label(layer: float, secondary: object) -> str:
            # A single-layer study names its layer in the caption, not on every entry.
            parts = [f"Layer {layer:g}"] if len(layers) > 1 else []
            if secondary is not None:
                is_baseline = baseline_key is not None and secondary == baseline_key[1]
                parts.append(_value_label(study.series_axis, secondary) + (" (Baseline)" if is_baseline else ""))
            return ", ".join(parts)

        handles = [
            Line2D([], [], color=c, linestyle=ls, marker=m, markersize=4, markeredgecolor="white", linewidth=1.3)
            for c, ls, m in series_styles.values()
        ]
        labels = [series_label(*s) for s in series]
        if baseline_x is not None:
            handles.append(Line2D([], [], color=_BASELINE_GRAY, linestyle=":", linewidth=0.9))
            labels.append(f"Baseline ({_value_label(study.axis, baseline_x)})")
        _top_legend(fig, handles, labels)
    else:
        values_per_layer = in_layers.groupby("layer")[study.axis].apply(set)
        keys = _ordered_keys(study, [(c,) for c in set.union(*values_per_layer)], baseline_key)
        categories = [key[0] for key in keys]
        common = [layer for layer in layers if values_per_layer[layer] >= set(categories)]
        colors = {key[0]: color for key, color in _key_colors(study, keys, baseline_key).items()}
        fig, axes = _panel_row(
            len(HEADLINE_METRICS), f"Bar: Mean over Layers {_layers_text(common)}  ·  Dots: Each Layer, Left to Right"
        )
        for ax, metric in zip(axes, HEADLINE_METRICS, strict=True):
            _draw_summary_categorical(ax, in_layers, study, metric.column, categories, common, colors)
            _style_share_or_magnitude(ax, in_layers[metric.column], percent=metric.percent)
            ax.set_title(metric.title)
        # The legend, not tick labels, names the categories: "Matryoshka" or "KernelSynth 1M + GIFT-Eval
        # 5k" do not fit under a third of a 1.6in panel, and the legend matches the by-layer figure's.
        handles = [
            (
                Patch(facecolor=to_rgba(colors[c], 0.25), edgecolor=colors[c], linewidth=0.8),
                Line2D([], [], color=colors[c], marker="o", markersize=4, markeredgecolor="white", linestyle=""),
            )
            for c in categories
        ]
        _top_legend(fig, handles, [_key_label(study, key, baseline_key) for key in keys])

    fig.savefig(path, pad_inches=0.02, bbox_inches="tight")
    plt.close(fig)
    return path


def render_study(
    frame: pd.DataFrame, study: Study, baseline: Mapping[str, str], out_dir: Path
) -> tuple[list[Path], pd.DataFrame]:
    """Every figure for one study into ``out_dir``; returns the paths and the rows it drew from."""
    selected = select_study(frame, study, baseline)
    layers = _studied_layers(selected, study)
    if not layers:
        logger.warning("Study %r: no layer holds two settings of %s; nothing to draw", study.name, study.varied)
        return [], selected
    # The baseline recipe covers every layer, so the selection's largest layer is the model's depth.
    n_layers = int(selected["layer"].max())
    logger.info(
        "Study %r: %d checkpoint(s), compared on layer(s) %s",
        study.name,
        len(selected),
        ", ".join(f"{layer:g}" for layer in layers),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_plot_theme()
    written = []
    with plt.rc_context(PAPER_RC):
        if len(layers) > 1:
            reference = _reference_rows(frame, baseline)
            written += _render_by_layer(selected, study, baseline, n_layers, reference, out_dir)
        written.append(_render_summary(selected, study, baseline, layers, n_layers, out_dir / "summary.pdf"))
    return written, selected


def study_frame(checkpoints_root: Path, baseline: Mapping[str, str], studies: Sequence[Study]) -> pd.DataFrame:
    """The metrics frame of every checkpoint under ``checkpoints_root`` any of ``studies`` can draw.

    Narrowed by base model before any analysis file is read -- a fleet-wide root holds every
    model's baseline runs, and only the baseline model (plus a model study's ``values``) matter.
    """
    models = [baseline["model"], *(v for study in studies if study.axis == "model" for v in study.values)]
    sae_paths = filter_checkpoints(discover_checkpoints(checkpoints_root), {"model": models})
    if not sae_paths:
        raise FileNotFoundError(f"No checkpoints on {models} under {checkpoints_root}")
    logger.info("%d checkpoint(s) on %s", len(sae_paths), ", ".join(models))
    return build_metrics_frame(sae_paths, checkpoints_root)


def render_studies(
    frame: pd.DataFrame, studies: Sequence[Study], baseline: Mapping[str, str], out_dir: Path
) -> list[Path]:
    """Every study's figures under ``out_dir/<study>/``, plus one ``metrics.csv`` of the rows used.

    ``metrics.csv`` holds each checkpoint once, whatever number of studies drew it (every baseline
    run is in all of them); its ``studies`` column lists which.
    """
    written: list[Path] = []
    membership: dict[object, list[str]] = {}
    for study in studies:
        paths, selected = render_study(frame, study, baseline, out_dir / study.name)
        written += paths
        if paths:
            for index in selected.index:
                membership.setdefault(index, []).append(study.name)
    used = frame.loc[list(membership)].assign(studies=[";".join(membership[i]) for i in membership])
    csv_path = out_dir / "metrics.csv"
    used.sort_values(["studies", "name"]).to_csv(csv_path, index=False)
    written.append(csv_path)
    return written


__all__ = [
    "STUDIES",
    "STUDIES_BY_NAME",
    "Study",
    "baseline_for",
    "render_studies",
    "render_study",
    "select_study",
    "study_frame",
]
