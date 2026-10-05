"""Radar plots of the baseline SAE metrics across foundation models, one line per layer position.

Keeps only the checkpoints trained with the baseline recipe
(:data:`~zeitgeist.compare.checkpoints.BASELINE_RECIPE`), so every spoke compares like with like. The only things that vary
are the foundation model and which of its three default blocks (early / mid / late,
``ModelAdapter.default_blocks``) the SAE was trained on. Models in :data:`EXCLUDED_SLUGS` are left off.

Metrics are the ones :mod:`zeitgeist.compare.checkpoints` already computes, with the same
definitions (see docs/compare_checkpoints.md, "Cross-model radar"):

- %Mono / %Duo = mono (duo) latents / geometricity-classified latents; null value 0.
- %Local (hop 0) = latents whose locality scope is hop 0 / locality-classified latents; null 0.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from zeitgeist.compare.checkpoints import (
    BASELINE_RECIPE,
    HEADLINE_METRICS,
    HeadlineMetric,
    build_metrics_frame,
    discover_checkpoints,
    filter_checkpoints,
)
from zeitgeist.models.registry import ADAPTER_CLASSES, adapter_class_for
from zeitgeist.paths import layer_of_block_key
from zeitgeist.report_html import CLUSTER_COLORS, GEOMETRICITY_COLORS, apply_plot_theme

logger = logging.getLogger("checkpoint_radar")

#: The recipe includes the T-SAE contrastive-loss axes, so Chronos-2's ``_ccX_tY`` ablation cells
#: (which match on every other axis) are excluded here too.
BASELINE_FILTERS: dict[str, list[str]] = {axis: [value] for axis, value in BASELINE_RECIPE.items()}

LAYER_POSITIONS: tuple[str, ...] = ("early", "mid", "late")

# Ordered quantity -> viridis samples (not the qualitative "muted" cycle); the ends are pulled in
# so the late line isn't a near-invisible yellow on white.
_POSITION_COLORS: dict[str, tuple] = dict(
    zip(LAYER_POSITIONS, plt.get_cmap("viridis")(np.array([0.08, 0.48, 0.82])), strict=True)
)

#: Models left off the plot for now. FlowState is pointwise (patch 1), so its geometricity
#: panels are all n/a and its tokens are not comparable to the patch-based models' tokens.
EXCLUDED_SLUGS: frozenset[str] = frozenset({"flowstate"})

#: Spoke order: the adapter registry's, which is the paper's model table (encoder transformers, decoder
#: transformers, recurrent, SSM, MLP-mixer).
_SLUG_ORDER: dict[str, int] = {cls.name: i for i, cls in enumerate(ADAPTER_CLASSES)}

#: The radar is about what the latents look like, so reconstruction FVU is left off it (the
#: `compare studies` figures still carry it).
RADAR_METRICS = tuple(m for m in HEADLINE_METRICS if m.column != "fvu")

# Metrics are categorical -> the shared muted palette; mono/duo keep the report's geometricity
# colors, hop-0 locality takes the next free slot (poly's green never appears on the radar).
_METRIC_COLORS: dict[str, str] = {
    "fraction_mono": GEOMETRICITY_COLORS["mono"],
    "fraction_duo": GEOMETRICITY_COLORS["duo"],
    "locality_hop0": CLUSTER_COLORS[2],
}


def baseline_frame(checkpoints_root: Path) -> pd.DataFrame:
    """Metrics of every baseline-recipe checkpoint under ``checkpoints_root``, with layer positions."""
    sae_paths = filter_checkpoints(discover_checkpoints(checkpoints_root), BASELINE_FILTERS)
    if not sae_paths:
        raise FileNotFoundError(f"No baseline checkpoints ({BASELINE_FILTERS}) under {checkpoints_root}")
    logger.info("%d baseline checkpoint(s)", len(sae_paths))
    frame = assign_layer_position(build_metrics_frame(sae_paths, checkpoints_root))
    # A pointwise model (FlowState, patch size 1) leaves every latent `too_few_patches`, so
    # mono = duo = poly = 0 and the shares read 0 % when they are really unmeasurable.
    untestable = (frame["mono"] + frame["duo"] + frame["poly"]) == 0
    frame.loc[untestable, ["fraction_mono", "fraction_duo"]] = math.nan
    return frame


def assign_layer_position(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep each model's ``default_blocks`` rows (from its adapter); add ``slug`` and ``layer_position``.

    A model missing one of its default blocks, or with more than one checkpoint on one, is dropped
    with a warning rather than drawn with a hole or an arbitrary pick.
    """
    frame = frame.copy()
    frame["slug"] = frame["model"].map(lambda m: adapter_class_for(m).name)
    kept = []
    for slug, group in frame.groupby("slug"):
        if slug in EXCLUDED_SLUGS:
            logger.info("Omitting %s (EXCLUDED_SLUGS)", slug)
            continue
        position_of = {
            float(layer_of_block_key(f"block_{block}")): pos
            for block, pos in zip(adapter_class_for(slug).default_blocks, LAYER_POSITIONS, strict=True)
        }
        group = group[group["layer"].isin(position_of)]
        if sorted(group["layer"]) != sorted(position_of):
            logger.warning(
                "Dropping %s: want one checkpoint on each of layers %s, got %s",
                slug,
                sorted(position_of),
                sorted(group["layer"]),
            )
            continue
        kept.append(group.assign(layer_position=group["layer"].map(position_of)))
    if not kept:
        raise ValueError("No model has a baseline checkpoint on each of its default blocks")
    out = pd.concat(kept, ignore_index=True)
    out["_order"] = out["slug"].map(lambda s: _SLUG_ORDER.get(s, len(_SLUG_ORDER)))
    return out.sort_values(["_order", "layer"]).drop(columns="_order").reset_index(drop=True)


def _radial_ticks(max_value: float) -> np.ndarray:
    """3-5 rings on a round step (1/2/5 x 10^n), the outermost at or just above ``max_value``."""
    for step in sorted(m * 10.0**e for e in range(-3, 3) for m in (1, 2, 5)):
        n = math.ceil(max_value / step - 1e-9)
        if n <= 5:
            return step * np.arange(1, max(n, 3) + 1)
    raise ValueError(f"No radial ticks for {max_value}")


def _side_wrapped(name: str, angle: float) -> str:
    """Break a long name at its last hyphen/space when its spoke points sideways.

    Side labels sit in the gap between neighbouring panels, so their width sets how close the
    panels can be; wrapping the long ones there keeps the row narrow.
    """
    if abs(np.sin(angle)) < 0.6 or len(name) <= 10:
        return name
    cut = max(name.rfind("-"), name.rfind(" "))
    if cut <= 0:
        return name
    head = name[: cut + 1] if name[cut] == "-" else name[:cut]
    return f"{head}\n{name[cut + 1 :]}"


@dataclass(frozen=True)
class _Series:
    """One closed line on a radar panel: a value per spoke (NaN = no value) and its legend entry."""

    values: np.ndarray
    color: object
    label: str


def _draw_panel(
    ax, angles: np.ndarray, labels: list[str], ticks: np.ndarray, series: list[_Series], title: str
) -> None:
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, ticks[-1])
    ax.set_yticks(ticks)
    ax.set_yticklabels([])
    # Ring values at the bottom, the same place in every panel, in the gap between spokes nearest
    # straight down: clear of every model name. Drawn as text above the lines because tick labels
    # would render beneath them.
    label_angle = np.pi if len(angles) % 2 else np.pi + np.pi / len(angles)
    for t in ticks:
        ax.text(
            label_angle,
            t,
            f"{t * 100:.0f}",
            fontsize=7.5,
            color="#555555",
            ha="center",
            va="center",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.tick_params(axis="x", pad=-6)
    # Anchor each name on its side facing the circle, so side labels grow outward, not into it.
    for label, angle in zip(ax.get_xticklabels(), angles, strict=True):
        x = np.sin(angle)
        label.set_horizontalalignment("left" if x > 0.1 else "right" if x < -0.1 else "center")
    ax.grid(color="#d9d9d9", linewidth=0.6)
    ax.spines["polar"].set_color("#b0b0b0")
    ax.spines["polar"].set_linewidth(0.7)

    theta = np.append(angles, angles[0])
    for s in series:
        ok = ~np.isnan(s.values)
        ax.fill(angles[ok], s.values[ok], color=s.color, alpha=0.06, zorder=2, linewidth=0)
        ax.plot(theta, np.append(s.values, s.values[0]), color=s.color, linewidth=1.7, zorder=3)
        ax.scatter(angles, s.values, color=s.color, s=18, zorder=4, edgecolor="white", linewidth=0.5)
    missing = np.all([np.isnan(s.values) for s in series], axis=0)
    for angle in angles[missing]:
        ax.text(angle, ticks[-1] * 0.8, "n/a", fontsize=8.5, color="#888888", style="italic", ha="center", va="center")
    ax.set_title(title, fontsize=13.5, pad=24)


def _radar_row(
    frame: pd.DataFrame, panels: list[tuple[str, list[_Series]]], ticks: list[np.ndarray], path: Path
) -> Path:
    """One row of radar panels sharing the spokes (models, in ``frame`` order) and one legend."""
    apply_plot_theme()
    slugs = list(dict.fromkeys(frame["slug"]))
    angles = np.linspace(0, 2 * np.pi, len(slugs), endpoint=False)
    labels = [_side_wrapped(adapter_class_for(s).display_name, a) for s, a in zip(slugs, angles, strict=True)]

    fig, axes = plt.subplots(1, len(panels), figsize=(8.9, 3.0), subplot_kw={"projection": "polar"}, squeeze=False)
    fig.set_layout_engine("none")
    for ax, (title, series), panel_ticks in zip(axes[0], panels, ticks, strict=True):
        _draw_panel(ax, angles, labels, panel_ticks, series, title)

    handles = [
        Line2D([], [], color=s.color, linewidth=2, marker="o", markersize=5.5, label=s.label) for s in panels[0][1]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=12, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.82, bottom=0.12, wspace=1.05)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return path


def _spoke_values(frame: pd.DataFrame, position: str, column: str) -> np.ndarray:
    slugs = list(dict.fromkeys(frame["slug"]))
    rows = frame[frame["layer_position"] == position].set_index("slug").reindex(slugs)
    return rows[column].to_numpy(dtype=float)


def _measured_metrics(frame: pd.DataFrame, path: Path) -> list[HeadlineMetric]:
    """:data:`RADAR_METRICS` that have a value on at least one checkpoint, logging the rest.

    A metric no checkpoint measured (its stage never ran on any of them) has no radial scale to
    draw on -- ``nanmax`` of nothing is NaN -- so it is left off rather than drawn as an empty panel.
    """
    measured = [m for m in RADAR_METRICS if frame[m.column].notna().any()]
    for metric in RADAR_METRICS:
        if metric not in measured:
            logger.info("%s: leaving %r out -- no checkpoint has a value for it", path.name, metric.title)
    return measured


def render_model_radar(frame: pd.DataFrame, path: Path) -> Path | None:
    """One panel per metric (:data:`RADAR_METRICS`), one line per layer position; spokes = models.

    ``None`` (nothing written) when no metric was measured on any checkpoint.
    """
    metrics = _measured_metrics(frame, path)
    if not metrics:
        logger.warning("Skipping %s: no checkpoint has any radar metric", path)
        return None
    panels = [
        (
            metric.title,
            [
                _Series(_spoke_values(frame, p, metric.column), _POSITION_COLORS[p], f"{p.title()} Layer")
                for p in LAYER_POSITIONS
            ],
        )
        for metric in metrics
    ]
    ticks = [_radial_ticks(float(frame[m.column].max())) for m in metrics]
    return _radar_row(frame, panels, ticks, path)


def render_model_radar_by_layer(frame: pd.DataFrame, path: Path) -> Path | None:
    """The transpose of :func:`render_model_radar`: one panel per layer position, one line per metric.

    All panels share one radial scale, so a metric can be read across layers panel to panel.
    ``None`` (nothing written) when no metric was measured on any checkpoint.
    """
    metrics = _measured_metrics(frame, path)
    if not metrics:
        logger.warning("Skipping %s: no checkpoint has any radar metric", path)
        return None
    panels = [
        (
            f"{p.title()} Layer",
            [
                _Series(_spoke_values(frame, p, metric.column), _METRIC_COLORS[metric.column], metric.title)
                for metric in metrics
            ],
        )
        for p in LAYER_POSITIONS
    ]
    shared = _radial_ticks(float(frame[[m.column for m in metrics]].max().max()))
    return _radar_row(frame, panels, [shared] * len(panels), path)


def write_model_radar(checkpoints_root: Path, output_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """``compare model-radar``: the baseline frame as ``metrics.csv`` plus both radar PDFs in ``output_dir``.

    Returns the frame and the figure paths actually written (a figure is skipped when no
    checkpoint measured any of its metrics, see :func:`render_model_radar`).
    """
    frame = baseline_frame(checkpoints_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "metrics.csv", index=False)
    written = [
        render_model_radar(frame, output_dir / "model_radar.pdf"),
        render_model_radar_by_layer(frame, output_dir / "model_radar_by_layer.pdf"),
    ]
    return frame, [path for path in written if path is not None]
