"""Helpers for the notebooks under ``notebooks/``: signal, patch and shape-cluster plots, plus
``repo_root`` so a notebook can find the checkout from wherever it runs.
"""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np

from zeitgeist.paths import repo_root
from zeitgeist.report_html import CLUSTER_COLORS, apply_plot_theme


def plot_signal_with_spans(
    ax,
    signal,
    spans,
    *,
    line_color: str = CLUSTER_COLORS[0],
    line_width: float = 1.2,
    span_color: str = CLUSTER_COLORS[1],
    span_alpha: float = 0.26,
) -> None:
    apply_plot_theme()
    x = np.arange(signal.shape[0], dtype=np.int64)
    ax.plot(x, signal, color=line_color, linewidth=line_width)
    for left, right in spans:
        ax.axvspan(left, right, color=span_color, alpha=span_alpha, linewidth=0)


def plot_signal_patch(
    ax,
    patch_signal,
    left: int,
    right: int,
    *,
    line_color: str = CLUSTER_COLORS[0],
    line_width: float = 1.6,
    baseline_color: str = "0.7",
    baseline_lw: float = 0.8,
    span_color: str = CLUSTER_COLORS[1],
    span_alpha: float = 0.26,
) -> None:
    x = np.arange(left, right + 1, dtype=np.int64)
    y = np.asarray(patch_signal, dtype=np.float32)
    ax.plot(x, y, color=line_color, linewidth=line_width)
    ax.axhline(0.0, color=baseline_color, lw=baseline_lw, ls="--")
    ax.axvspan(left, right, color=span_color, alpha=span_alpha, linewidth=0)


def plot_placeholder_panel(ax, message: str, *, fontsize: float | None = None) -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, fontsize=fontsize)


def render_patch_grid(
    *,
    concepts,
    examples_map,
    examples_per_concept: int,
    figsize: tuple[float, float],
    title_fn: Callable[[dict], str],
    row_label_fn: Callable[[str], str] | None = None,
    title_fontsize: int = 13,
    label_fontsize: int = 14,
    tick_fontsize: int = 12,
    placeholder_fontsize: int = 12,
    line_width: float = 1.6,
    baseline_lw: float = 0.8,
    x_label: str = "Time Index",
):
    apply_plot_theme()

    fig, axes = plt.subplots(
        len(concepts),
        examples_per_concept,
        figsize=figsize,
        squeeze=False,
    )

    for row_idx, concept_name in enumerate(concepts):
        concept_patches = examples_map.get(concept_name, [])
        row_label = concept_name if row_label_fn is None else row_label_fn(concept_name)

        for col_idx in range(examples_per_concept):
            ax = axes[row_idx, col_idx]

            if col_idx == 0:
                ax.set_ylabel(row_label, rotation=90, fontsize=label_fontsize)

            if col_idx >= len(concept_patches):
                plot_placeholder_panel(ax, "No Patch", fontsize=placeholder_fontsize)
                continue

            ex = concept_patches[col_idx]
            left = int(ex["left"])
            right = int(ex["right"])

            plot_signal_patch(
                ax,
                ex["patch_signal"],
                left,
                right,
                line_width=line_width,
                baseline_lw=baseline_lw,
            )

            ax.set_title(title_fn(ex), fontsize=title_fontsize)
            ax.set_xlim(left, right)
            ax.grid(alpha=0.22, linewidth=0.6)
            ax.tick_params(axis="both", labelsize=tick_fontsize)

            if row_idx == len(concepts) - 1:
                ax.set_xlabel(x_label, fontsize=label_fontsize)

    return fig, axes


__all__ = [
    "plot_placeholder_panel",
    "plot_signal_patch",
    "plot_signal_with_spans",
    "render_patch_grid",
    "repo_root",
]
