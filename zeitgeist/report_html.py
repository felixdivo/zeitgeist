"""Shared skeleton for the repo's self-contained, one-file HTML reports.

Every report in this repo (``zeitgeist.features.report``'s per-SAE ``report.html``, and any report
built alongside it) is the same kind of document: a page-with-nav shell, figures embedded inline
as data URIs so the file needs no external assets, and small HTML-table/JSON helpers to render
pandas frames and dicts without pulling in a templating engine. This module holds that plumbing so
a second report can reuse it instead of copying it.

Nothing here reads pipeline artifacts or knows what a "feature" or a "cluster" is — it only knows
how to turn already-computed strings, tables and matplotlib figures into HTML. Report-specific
figure logic (what to plot, what the sections are) stays in the report module that owns it.
"""

from __future__ import annotations

import base64
import functools
import html
import importlib.resources
import io
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

# No ``matplotlib.use("Agg")`` here: the notebook helpers import this module, and forcing Agg at
# import would silently switch a Jupyter kernel off its inline backend. A headless CLI/test run
# needs no help -- matplotlib resolves to Agg by itself when no display is available -- and the
# report modules that only ever render to file select it themselves.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from zeitgeist.frequency import COMMON_MIN_FIRING_RATE

# Figures are vector (SVG in the page, PDF on disk, where a report mirrors one). This dpi only
# applies to artists explicitly marked ``rasterized=True`` — dense scatters and heatmap images,
# which would otherwise be megabytes of unreadable vector primitives.
FIGURE_DPI = 150

# The repo's one qualitative palette (seaborn "muted") -- every categorical figure in every
# report, notebook and script draws from this instead of defining its own hex constants, so a
# class reads as the same color everywhere it appears. Index 7 of seaborn's 10-color "muted" set
# is itself a gray, so it is skipped here: NOT_CLASSIFIED_COLOR reserves gray to mean "not a
# verdict" everywhere, and no live category may also render gray.
_MUTED = sns.color_palette("muted").as_hex()
CLUSTER_COLORS = (_MUTED[0], _MUTED[1], _MUTED[2], _MUTED[3], _MUTED[4], _MUTED[5])

# Fixed categorical palettes so classes read the same across every figure, all slices of
# CLUSTER_COLORS so they stay in sync with the one qualitative palette above by construction.
POSITION_COLORS = {
    "start": CLUSTER_COLORS[0],
    "mid": CLUSTER_COLORS[2],
    "end": CLUSTER_COLORS[3],
    "spread": CLUSTER_COLORS[4],
}

# Geometricity's colors: shared with ``zeitgeist.features.shape_browser``'s per-latent browser chip (which
# imports this constant rather than redefining it) so the aggregate bar chart and the browser
# agree by construction.
GEOMETRICITY_COLORS = {"mono": CLUSTER_COLORS[0], "duo": CLUSTER_COLORS[1], "poly": CLUSTER_COLORS[2]}

# One muted gray for every "this is not a real class" pie/legend slice: locality's unclassified
# and too-few-examples scopes, and geometricity's too-few-patches slice. Kept as a single named
# constant so a reader learns "gray = not a verdict" once and it holds everywhere. Deliberately
# outside the categorical cycle above rather than one more slice of it.
NOT_CLASSIFIED_COLOR = "#BAB0AC"

# The four firing-frequency classes (:mod:`zeitgeist.frequency`), shared by the report's Frequency
# section, the group-composition breakdown and the feature browser's frequency chip. They are
# ordered (dead < rare < common < dense), unlike geometricity's or locality's categories, so this
# uses viridis steps rather than the qualitative muted palette -- gray still means "no verdict",
# here "never fired", so dead reuses NOT_CLASSIFIED_COLOR rather than sitting at one end of the
# viridis ramp.
FREQUENCY_CLASS_COLORS = {
    "dead": NOT_CLASSIFIED_COLOR,
    "rare": sns.color_palette("viridis", 3).as_hex()[0],
    "common": sns.color_palette("viridis", 3).as_hex()[1],
    "dense": sns.color_palette("viridis", 3).as_hex()[2],
}


def scope_palette(ordered_labels: Sequence[str], not_a_verdict: Sequence[str] = ()) -> dict[str, str]:
    """``{scope label: hex}`` over already-ordered scope labels, viridis for the classified ones.

    One palette for every figure that colors by locality scope — the rank plot, the locality-scope
    pie, and the feature-direction embedding that shares the rank plot's coloring — so "hop 1" is
    the same green wherever a reader meets it. Viridis is ordered, which matters: the scopes run
    hop 0 → hop 1 → … → nonlocal, i.e. smallest preserved neighborhood to largest, so a sequential
    ramp encodes that progression instead of scattering it across unrelated hues.
    ``not_a_verdict`` labels (``feature_report``'s ``_UNCLASSIFIED_SCOPE`` and
    ``_TOO_FEW_EXAMPLES_SCOPE``) sit outside that ordering — neither is a verdict about a latent's
    locality — and both get the same neutral gray.
    """
    classified = [s for s in ordered_labels if s not in not_a_verdict]
    palette = dict(zip(classified, sns.color_palette("viridis", len(classified)).as_hex(), strict=True))
    for scope in not_a_verdict:
        palette[scope] = NOT_CLASSIFIED_COLOR
    return palette


# --------------------------------------------------------------------------------------------
# Figure plumbing
# --------------------------------------------------------------------------------------------


def fig_to_bytes(fig, fmt: str, dpi: int = FIGURE_DPI) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()


def _embed(data: bytes, mime: str, *, fig, alt: str, caption: str) -> str:
    """Close ``fig`` and wrap ``data`` as a ``<figure>`` with the image inline as a data URI."""
    plt.close(fig)
    b64 = base64.b64encode(data).decode("ascii")
    cap = f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
    return f'<figure><img alt="{html.escape(alt)}" src="data:{mime};base64,{b64}">{cap}</figure>'


def embed_svg(fig, *, alt: str = "", caption: str = "") -> str:
    """Close ``fig`` and return an ``<figure>`` embedding it inline as a vector SVG data URI.

    The image is a data URI rather than an inline ``<svg>`` element: a report can hold a dozen-plus
    figures in one document and matplotlib emits fixed glyph and clip-path ``id``s, which would
    collide across figures and render the wrong glyphs. A data URI keeps each SVG its own document.
    matplotlib's default ``svg.fonttype="path"`` turns text into outlines, so each figure is
    self-contained and needs no webfont.
    """
    return _embed(fig_to_bytes(fig, "svg"), "image/svg+xml", fig=fig, alt=alt, caption=caption)


def embed_png(fig, *, alt: str = "", caption: str = "", dpi: int = 110) -> str:
    """Like :func:`embed_svg`, but rasterized to PNG.

    For a figure with hundreds of vector primitives (dense scatters, heatmap images) an SVG would
    be far larger than a PNG at a legible dpi, with no perceptible gain in fidelity — the same
    reasoning :func:`embed_svg` documents, just resolved the other way for these figures.
    """
    return _embed(fig_to_bytes(fig, "png", dpi=dpi), "image/png", fig=fig, alt=alt, caption=caption)


class FigureSink:
    """Embeds figures inline as vector SVG and mirrors each as a PDF in ``supporting/``.

    Reports that want a standalone, lossless copy of every figure alongside the single HTML
    file use this instead of :func:`embed_svg` directly; ``stem`` names the PDF.
    """

    def __init__(self, supporting_dir: Path):
        self.supporting_dir = Path(supporting_dir)
        self.supporting_dir.mkdir(parents=True, exist_ok=True)

    def embed(self, fig, stem: str, *, caption: str = "", raster: bool = False) -> str:
        """Save ``fig`` as ``supporting/<stem>.pdf`` and return an ``<figure>`` with it inline.

        ``raster`` embeds a PNG instead of an SVG, for a figure dense enough that the vector
        form is far larger with no visible gain -- heatmaps and many-point line panels. The
        PDF written alongside stays vector either way, so the lossless copy is never lost.
        """
        (self.supporting_dir / f"{stem}.pdf").write_bytes(fig_to_bytes(fig, "pdf"))
        if raster:
            return embed_png(fig, alt=stem, caption=caption)
        return embed_svg(fig, alt=stem, caption=caption)


def annotate_bar_percentages(ax, counts) -> None:
    """Write each bar's share of the total above it, leaving headroom so nothing clips.

    Non-finite counts are skipped rather than annotated: ``nan <= 0`` is ``False``, so an
    unguarded NaN would both label every bar ``"nan%"`` (the total is NaN) and make
    ``set_ylim`` raise on a NaN limit.
    """
    values = np.asarray(counts, dtype=float)
    finite = values[np.isfinite(values)]
    total = float(finite.sum())
    if not finite.size or total <= 0:
        return
    for bar, value in zip(ax.patches, values, strict=False):
        if not np.isfinite(value):
            continue
        ax.annotate(
            f"{100 * value / total:.1f}%",
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(top=float(finite.max()) * 1.12)


def draw_frequency_thresholds(
    ax, common: float, dense: float | None, *, log10: bool = False, common_note: str = ""
) -> None:
    """Mark the common (dashed) and, when known, dense (dotted) firing-rate cuts on ``ax``'s x axis.

    One look for every firing-rate figure, so the two cuts read the same wherever they appear.
    ``log10`` places them on an axis of ``log10(rate)`` rather than of the rate itself;
    ``common_note`` is appended to the common line's legend label. The legend is left to the caller.
    """
    position = np.log10 if log10 else float
    ax.axvline(
        position(common),
        color=CLUSTER_COLORS[3],
        linestyle="--",
        linewidth=1.4,
        label=f"Common Threshold {fmt_threshold('>=', common)}{common_note}",
    )
    if dense is not None and dense > 0:
        ax.axvline(
            position(dense),
            color=CLUSTER_COLORS[5],
            linestyle=":",
            linewidth=1.4,
            label=f"Dense Threshold {fmt_threshold('>', dense)}",
        )


def draw_stacked_hist(
    ax,
    values: np.ndarray,
    keys: np.ndarray,
    order: Sequence[object],
    *,
    colors: Sequence[str],
    labels: Sequence[str],
    bins: int | Sequence[float] = 40,
    edges_include: Sequence[float] = (),
) -> None:
    """Histogram of ``values`` stacked by category: one layer per ``order`` entry ``k`` holding
    ``values[keys == k]``, colored and labelled by the matching ``colors``/``labels`` entry.

    Values whose key is not in ``order`` are left out entirely (bins included); empty layers are
    skipped, so the legend never names a category with nothing in it, and the stack's total height
    is the histogram of every value drawn. ``edges_include`` adds exact bin edges (e.g. a
    threshold), so no bar straddles a line drawn there. ``bins`` is a bin count, or explicit edges
    -- what lets several panels (and a reference outline over them) share one binning, so their bar
    heights compare.
    """
    values, keys = np.asarray(values), np.asarray(keys)
    drawn = np.isin(keys, np.asarray(list(order), dtype=keys.dtype))
    values, keys = values[drawn], keys[drawn]
    if not len(values):
        return
    edges = np.unique(np.concatenate([np.histogram_bin_edges(values, bins=bins), np.asarray(edges_include, float)]))
    layers = [(values[keys == key], color, label) for key, color, label in zip(order, colors, labels, strict=True)]
    layers = [layer for layer in layers if len(layer[0])]
    if not layers:
        return
    data, layer_colors, layer_labels = zip(*layers, strict=True)
    ax.hist(list(data), bins=edges, stacked=True, color=list(layer_colors), label=list(layer_labels))


def draw_firing_rate_hist(
    ax,
    rates: np.ndarray,
    keys: np.ndarray,
    order: Sequence[object],
    *,
    colors: Sequence[str],
    labels: Sequence[str],
    dense_threshold: float | None,
    bins: int | Sequence[float] = 40,
) -> None:
    """The firing-rate histogram both the Frequency section and the latent-groups section draw:
    ``log10(rate)`` over every latent with a positive rate (dead ones have none to place), stacked
    by ``keys`` (:func:`draw_stacked_hist`), bin edges on both thresholds, the axis flipped to run
    most frequent to rarest, and the thresholds marked (:func:`draw_frequency_thresholds`).
    ``bins`` is passed through, as a count or as edges on the ``log10(rate)`` axis.
    """
    rates = np.asarray(rates, dtype=np.float64)
    positive = rates > 0
    marks = [np.log10(COMMON_MIN_FIRING_RATE)]
    if dense_threshold is not None and dense_threshold > 0:
        marks.append(np.log10(dense_threshold))
    draw_stacked_hist(
        ax,
        np.log10(rates[positive]),
        np.asarray(keys)[positive],
        order,
        colors=colors,
        labels=labels,
        bins=bins,
        edges_include=marks,
    )
    # Flipped to run most-frequent -> rarest, matching reading order and the rank figure, which
    # also starts at the busiest latent. The axis label says so outright because a reversed log10
    # axis is not something a reader notices from tick values.
    ax.invert_xaxis()
    draw_frequency_thresholds(ax, COMMON_MIN_FIRING_RATE, dense_threshold, log10=True)
    ax.set_xlabel(r"$\log_{10}$(Firing Rate) — Most Frequent (Left) to Rarest (Right)")
    ax.set_ylabel("Latents (Any Nonzero Count)")


def draw_max_activation_hist(
    ax,
    values: np.ndarray,
    keys: np.ndarray,
    order: Sequence[object],
    *,
    colors: Sequence[str],
    labels: Sequence[str],
    bins: int | Sequence[float] = 40,
) -> None:
    """Per-latent maximum activation, stacked by ``keys``; latents with no finite positive maximum
    are left out. Shared by the Frequency section and the latent-groups section."""
    values = np.asarray(values, dtype=np.float64)
    shown = np.isfinite(values) & (values > 0)
    draw_stacked_hist(ax, values[shown], np.asarray(keys)[shown], order, colors=colors, labels=labels, bins=bins)
    ax.set_xlabel("Max Activation")
    ax.set_ylabel("Latents")


def draw_boxplot(ax, data: Sequence[np.ndarray], labels: Sequence[str], colors: Sequence[str]) -> None:
    """Box-and-whisker per ``data`` entry, outliers hidden, boxes in ``colors`` at the repo's muted alpha.

    Built on ``ax.boxplot`` rather than ``sns.boxplot``: on seaborn 0.13 + matplotlib 3.11 the
    latter passes the deprecated ``vert`` keyword and warns on every call.
    """
    boxes = ax.boxplot(
        list(data), tick_labels=list(labels), patch_artist=True, showfliers=False, medianprops={"color": "#333333"}
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)


def nav_links(entries: Sequence[tuple[str, str]]) -> str:
    """Build the sidebar links from ``(section_id, title)`` pairs."""
    return "".join(f"<a href='#{section_id}'>{html.escape(title)}</a>" for section_id, title in entries)


def apply_plot_theme() -> None:
    """One consistent look for every figure in a report.

    Report figures are small (roughly 6x4 in) and rendered at page width, so seaborn's "talk"
    context typesets them for a projector: labels overflow their axes and legends dwarf the data.
    "notebook" plus explicit sizes keeps every figure legible at the size it is shown. ``palette=
    "muted"`` makes the seaborn "muted" set the default color cycle for *any* plot that doesn't
    pass explicit colors (a bare ``ax.plot(...)``, a seaborn call with no ``palette=``), not just
    the figures that reference :data:`CLUSTER_COLORS` directly -- one call, one palette, repo-wide.
    Idempotent: safe to call more than once per process (e.g. from a module that may also be
    rendered standalone, outside the report that would otherwise have called this first).
    """
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")
    plt.rcParams.update(
        {
            "figure.titlesize": 13,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9.5,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.autolayout": True,
        }
    )


# Paper-sized typography, applied with ``plt.rc_context(PAPER_RC)`` on top of apply_plot_theme():
# paper figures are placed at their natural size (a full-width row or a single column), so fonts
# are set in points as they will print, not scaled down from a report. Type 42 embeds TrueType
# fonts, which camera-ready checks (and arXiv) accept, unlike Type 3.
PAPER_ROW_WIDTH = 7.0
PAPER_COLUMN_WIDTH = 3.4
PAPER_RC = {
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "axes.titlepad": 3,
    "axes.labelpad": 2,
    "figure.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.autolayout": False,
}


# --------------------------------------------------------------------------------------------
# Title Case and math-notation formatting
# --------------------------------------------------------------------------------------------

# Minor words stay lowercase in the middle of a title (standard title-case convention), but are
# still capitalized as the first or last word. Kept short and exactly matched against whole words,
# case-insensitively.
_TITLE_CASE_MINOR_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "but",
        "by",
        "for",
        "in",
        "nor",
        "of",
        "on",
        "or",
        "per",
        "the",
        "to",
        "vs.",
        "vs",
        "with",
        "via",
    }
)

# Tokens that are never re-cased, wherever they fall in the title: acronyms and symbols that
# Title Case would otherwise mangle (``"Sae"``, ``"Fvu"``, ``"L0"`` lowercased to ``"l0"``, ...).
# Matched case-insensitively against a whole word; extend this set rather than hand-casing a
# string when a new figure introduces another acronym.
_TITLE_CASE_KEEP = {
    "SAE",
    "SAEs",
    "FVU",
    "L0",
    "ECDF",
    "LLM",
    "LLMs",
    "nCRPS",
    "GIFT",
    "PCA",
    "ID",
    "GPU",
}
_TITLE_CASE_KEEP_LOWER = {w.lower(): w for w in _TITLE_CASE_KEEP}


def _capitalize_first_alpha(word: str) -> str:
    """Uppercase the first alphabetic character, leaving any leading punctuation untouched.

    Plain ``word[:1].upper()`` would leave a parenthesized word like ``"(log)"`` uncapitalized,
    since its first character is ``"("``, not a letter.
    """
    for i, ch in enumerate(word):
        if ch.isalpha():
            return word[:i] + ch.upper() + word[i + 1 :]
    return word


def title_case(text: str) -> str:
    """Title-case ``text`` for a plot title, axis label or legend entry.

    Standard rule (minor words lowercase unless first/last word) plus a fixed allow-list of
    acronyms preserved verbatim (see :data:`_TITLE_CASE_KEEP`). Splits on whitespace only, so
    punctuation stays attached to its word (``"vs."``, ``"latents,"``) and each hyphenated
    compound is title-cased on both sides of the hyphen (``"top-k"`` -> ``"Top-K"``).

    Titles and axis labels use this; prose -- recipe notes, figure captions -- does not, and
    keeps normal sentence case throughout.
    """
    words = text.split(" ")
    out = []
    for i, word in enumerate(words):
        if not word:
            out.append(word)
            continue
        parts = word.split("-")
        cased_parts = []
        for part in parts:
            lower = part.lower()
            stripped = lower.strip(".,;:()[]")
            if stripped in _TITLE_CASE_KEEP_LOWER:
                cased_parts.append(part.replace(stripped, _TITLE_CASE_KEEP_LOWER[stripped], 1))
            elif stripped in _TITLE_CASE_MINOR_WORDS and 0 < i < len(words) - 1:
                cased_parts.append(lower)
            else:
                cased_parts.append(_capitalize_first_alpha(part))
        out.append("-".join(cased_parts))
    return " ".join(out)


def fmt_sci(x: float) -> str:
    """Render ``x`` as mathtext scientific notation, e.g. ``1e-06`` -> ``"$10^{-6}$"``.

    For the exponent-of-ten values (thresholds, rates) that otherwise print as an ugly literal
    ``1e-06`` in a title, legend or axis label. Two significant digits (``2.5e-6`` -> mantissa
    ``2.5``, ``1/1024`` -> ``9.8`` times ``10^{-4}``), since one rounds a threshold far enough to
    misstate it; an exact power of ten stays a bare ``10^n`` and a trailing ``.0`` is dropped.
    """
    mantissa, exponent = f"{x:.1e}".split("e")
    exponent_int = int(exponent)
    if float(mantissa) == 1.0:
        return f"$10^{{{exponent_int}}}$"
    mantissa = mantissa.removesuffix(".0")
    return rf"$\mathdefault{{{mantissa}}} \times 10^{{{exponent_int}}}$"


def fmt_threshold(op: str, x: float, *, unit_plural: str = "tokens") -> str:
    """Mathtext comparison plus a human-readable gloss, e.g. ``fmt_threshold(">=", 1e-6)`` ->
    ``"$\\geq 10^{-6}$ (1 per 1,000,000 tokens)"``.

    Generalizes the one place in the repo that already got this right
    (``features/report.py``'s firing-rate-threshold caption) into a shared helper, so every
    ``COMMON_MIN_FIRING_RATE``-style comparison (currently duplicated across
    ``features/report.py``, ``features/latent_groups_report.py``, ``compare/checkpoints.py`` and
    ``clustering/sweep_report.py``, each with its own ad hoc ``f"{x:g}"``) renders identically.
    ``op`` is one of ``">="``, ``"<="``, ``">"``, ``"<"``, ``"="``.
    """
    symbols = {">=": r"\geq", "<=": r"\leq", ">": ">", "<": "<", "=": "="}
    rendered = fmt_sci(x) if 0 < x < 1e-2 else f"{x:g}"
    rendered = rendered.lstrip("$").rstrip("$") if rendered.startswith("$") else rendered
    comparison = rf"${symbols[op]} {rendered}$"
    if x > 0:
        gloss = f" (1 per {round(1 / x):,} {unit_plural})"
    else:
        gloss = ""
    return comparison + gloss


# Reader-facing names for the raw cfg strings that identify an SAE architecture and training-data
# corpus (the base model's comes from its adapter, see :func:`model_display_name`). Anything not listed falls back to the raw string (title-cased for an
# architecture), so an unlisted value still renders, just less prettily.
_ARCHITECTURE_DISPLAY_NAMES = {
    "tsae": "T-SAE",
    "batchtopk": "BatchTopK",
    "matryoshka": "Matryoshka",
    "matryoshka_batchtopk": "Matryoshka",
}
_CORPUS_DISPLAY_NAMES = {
    "kernel_synth_1m": "KernelSynth 1M",
    "gifteval_pretrain_subset_5k": "GIFT-Eval 5k",
    "tsmixup_10m": "TSMixup 10M",
}


def architecture_display_name(architecture: str) -> str:
    return _ARCHITECTURE_DISPLAY_NAMES.get(architecture, title_case(architecture.replace("_", " ")))


def model_display_name(model_name: str) -> str:
    """The adapter's reader-facing name for a HuggingFace model id (or slug), else the raw string.

    The registry imports torch and every report/notebook module imports this one, so it is imported
    here, on first use, to keep ``import zeitgeist.report_html`` torch-free.
    """
    from zeitgeist.models.registry import adapter_class_for

    try:
        return adapter_class_for(model_name).display_name
    except ValueError:
        return model_name


def data_mix_display_name(mix: str) -> str:
    """``"kernel_synth_1m+gifteval_pretrain_subset_5k"`` -> ``"KernelSynth 1M + GIFT-Eval 5k"``."""
    return " + ".join(_CORPUS_DISPLAY_NAMES.get(part, part) for part in mix.split("+"))


# --------------------------------------------------------------------------------------------
# HTML table / value formatting
# --------------------------------------------------------------------------------------------


def html_table(rows: Sequence[Sequence[object]], *, headers: Sequence[str] | None = None) -> str:
    if not rows:
        return ""
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) if headers else ""
    head = f"<thead><tr>{head}</tr></thead>" if head else ""
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table>{head}<tbody>{body}</tbody></table>"


def kv_table(data: Mapping[str, object]) -> str:
    """Render a mapping as a two-column table, dropping absent values.

    "Absent" is ``None`` or the empty string only. It is deliberately *not* ``v != ""``:
    that comparison broadcasts for an array-valued entry (an HDF5 attr that decoded to an
    ndarray) and raises ``ValueError: The truth value of an array ... is ambiguous``.
    """
    rows = [[k, fmt_value(v)] for k, v in data.items() if v is not None and not (isinstance(v, str) and not v)]
    return html_table(rows, headers=["field", "value"])


def dataframe_table(frame: pd.DataFrame, *, max_rows: int = 40) -> str:
    if frame.empty:
        return ""
    shown = frame.head(max_rows)
    rows = [[fmt_value(v) for v in record] for record in shown.itertuples(index=False, name=None)]
    note = f"<p class='note'>Showing {max_rows} of {len(frame)} rows.</p>" if len(frame) > max_rows else ""
    return html_table(rows, headers=list(frame.columns)) + note


def fmt_number(value: object, spec: str = ".4g", *, missing: str = "n/a", scale: float = 1.0) -> str:
    """Format a number that may be missing, with one convention for "missing" per report.

    Every report in this repo reads numbers out of HDF5 attrs and pandas reductions, both of
    which produce NaN for "this was never measured". This is the single place that decides how
    that renders: callers pick the spelling with ``missing`` (the pipeline reports use
    ``"n/a"``; the study report's tables use ``"--"``) instead of each growing its own guard,
    and a value that is not a number at all is missing too rather than an exception.
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return missing
    if not math.isfinite(number):
        return missing
    return format(number * scale, spec)


def fmt_percent(value: object, spec: str = ".1f", *, missing: str = "n/a") -> str:
    """``fmt_number`` on a fraction, rendered as a percentage (``missing`` carries no ``%``)."""
    text = fmt_number(value, spec, missing=missing, scale=100.0)
    return text if text == missing else f"{text}%"


def fmt_value(value: object) -> str:
    if isinstance(value, float):
        return fmt_number(value)
    return str(value)


def fmt_duration(seconds: float) -> str:
    """Seconds as a human duration, or ``"n/a"`` when the duration was never measured.

    Guarded here rather than at each call site: every caller reads its seconds out of an HDF5
    attr, and an unguarded non-finite value reaches ``int(nan)`` and takes down the whole
    report build with ``ValueError: cannot convert float NaN to integer``.
    """
    seconds = float(seconds)
    if not math.isfinite(seconds):
        return "n/a"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {int(rem)}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h {minutes}m"


# --------------------------------------------------------------------------------------------
# Page skeleton: style, nav script, section wrapper, assembly
# --------------------------------------------------------------------------------------------


@functools.cache
def load_asset(name: str) -> str:
    """The text of ``zeitgeist/report_assets/<name>``, read once per process.

    The reports' CSS and JavaScript live as real ``.css``/``.js`` files there (registered as
    package data) rather than as Python string literals, and are inlined into the page at render
    time -- a report stays one self-contained file with no external asset.
    """
    return (importlib.resources.files("zeitgeist") / "report_assets" / name).read_text(encoding="utf-8")


def fill_template(text: str, **values: object) -> str:
    """``text`` with each ``{{key}}`` replaced by ``str(values[key])``.

    The few dynamic values an asset needs (a palette colour, a page size, another asset spliced in)
    are explicit ``{{placeholder}}`` markers, replaced by plain ``str.replace``; no template engine.
    A value with no placeholder, or a placeholder left unfilled, is a bug and raises.
    """
    for key, value in values.items():
        placeholder = "{{" + key + "}}"
        if placeholder not in text:
            raise KeyError(f"asset has no {placeholder} placeholder")
        text = text.replace(placeholder, str(value))
    if (left := re.search(r"\{\{\w+\}\}", text)) is not None:
        raise KeyError(f"unfilled asset placeholder {left.group()}")
    return text


#: The page stylesheet and the scroll-spy script that highlights the nav link of the section in view.
STYLE = load_asset("report.css")
NAV_SCRIPT = load_asset("nav.js")

#: A flex row of proportional segments plus a hatched "rest" tail for the share that is not drawn.
#: Shared by the sweep report's per-configuration cards (``clustering.sweep_report.strip``) and the
#: shape browser's per-feature panel (``shape_browser.buildStrip``) — both needed the same box
#: model and hatch pattern for the same reason, so it lives once here instead of twice. Only the
#: per-segment colour ramp, click behaviour and margins are report-specific, and each report layers
#: those on top of this as its own small CSS/JS (concatenated into its own ``extra_style``/
#: ``extra_script`` before reaching :func:`assemble`, which still ships each page as one style tag
#: and one script tag).
COMPOSITION_STRIP_CSS = load_asset("composition_strip.css")

#: ``el``/``pct`` as top-level function declarations (not wrapped in an IIFE) so a report's own
#: ``(function () { ... })();`` script — concatenated after this in the same ``<script>`` tag —
#: resolves calls to them through the normal JS scope chain without redeclaring either.
COMPOSITION_STRIP_JS = load_asset("composition_strip.js")

#: The shape charts' shared JS: ``xAt``/``yAt`` map a sample index and a value into the viewBox,
#: ``points``/``band`` turn a shape and its envelope into an SVG ``points`` attribute, and
#: ``setHashState`` writes a page's "state in the URL" fragment. Used by the shape browser
#: (``shape_browser``) and the sweep report's per-configuration cards, which draw the same kind of
#: chart. Unlike :data:`COMPOSITION_STRIP_JS` these read ``W``/``H``/``PADX``/``PADY``, which each
#: report sets to its own viewBox inside its IIFE, so a report splices this into that IIFE at a
#: ``{{shape_chart_js}}`` placeholder (function declarations, so where it sits does not matter)
#: instead of concatenating it ahead.
SHAPE_CHART_JS = load_asset("shape_chart.js")


def section(section_id: str, title: str, body: str, *, badge: str = "") -> str:
    badge_html = f"<span class='badge'>{html.escape(badge)}</span>" if badge else ""
    return f"<section id='{section_id}'><h2>{html.escape(title)}{badge_html}</h2>{body}</section>"


def figures_block(html_figs: str) -> str:
    return f"<div class='figures'>{html_figs}</div>" if html_figs else ""


def figures_block_stacked(html_figs: str) -> str:
    """One figure per row, for panels too wide to sit side by side."""
    return f"<div class='figures-stacked'>{html_figs}</div>" if html_figs else ""


def assemble(
    header: str,
    nav_html: str,
    sections_html: str,
    *,
    extra_style: str = "",
    extra_script: str = "",
    title: str = "Feature analysis report",
) -> str:
    """Wrap rendered sections into the full document.

    ``extra_style``/``extra_script`` are a report widget's own CSS/JS (e.g. the feature report's
    feature browser) — empty when the widget's data was never built. The extra script is emitted
    as its own ``<script>`` element rather than concatenated into ``NAV_SCRIPT``'s: a syntax error
    in one must not take out the other, since the nav highlighting should keep working even if the
    widget's script does not.
    """
    extra_script_tag = f"<script>{extra_script}</script>" if extra_script else ""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title>"
        f"<style>{STYLE}{extra_style}</style></head><body><div class='layout'>"
        f"<nav><h2>Contents</h2>{nav_html}</nav>"
        f"<main>{header}{sections_html}</main>"
        f"</div><script>{NAV_SCRIPT}</script>{extra_script_tag}</body></html>"
    )


class Page:
    """One report page under construction: its sections in order, the nav built from them, and
    the generation timestamp, rendered into the full document by :meth:`render`.

    Replaces the ``add()`` closure plus hand-built nav each report used to carry, so a section
    can never be in the page without its nav link or the other way round.
    """

    def __init__(self, title: str = "Feature analysis report"):
        self.title = title
        self.generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        self._nav: list[tuple[str, str]] = []
        self._sections: list[str] = []

    def add(self, section_id: str, title: str, body: str, *, badge: str = "") -> None:
        """Append one section (and its nav link); an empty ``body`` adds nothing."""
        if not body:
            return
        self._nav.append((section_id, title))
        self._sections.append(section(section_id, title, body, badge=badge))

    def render(self, header: str, *, extra_style: str = "", extra_script: str = "") -> str:
        """The finished document: ``header`` above every added section, the nav beside them."""
        return assemble(
            header,
            nav_links(self._nav),
            "".join(self._sections),
            extra_style=extra_style,
            extra_script=extra_script,
            title=self.title,
        )


# --------------------------------------------------------------------------------------------
# JSON payload embedding + compact-number helpers (for client-side-rendered widgets)
# --------------------------------------------------------------------------------------------


def json_script(payload: Mapping[str, object], element_id: str) -> str:
    """Embed ``payload`` as a ``<script type="application/json">`` element.

    SECURITY (rule 1 of 2 — see also the ``textContent`` rule that must hold in whatever script
    reads this payload back out, e.g. the shape browser's ``_BROWSER_SCRIPT``). Payload values may
    be arbitrary text (e.g. LLM output), so the blob must not be able to close its own ``<script>``
    element. ``<`` can only ever appear *inside* a JSON string (the structural characters are
    ``{}[],:"``), and ``\\/`` and ``\\uXXXX`` are legal JSON escapes, so rewriting ``</`` → ``<\\/``
    and ``<!--`` → ``<\\u0021--`` makes both the end tag and the comment-open that flips the HTML
    tokenizer into its double-escaped state unrepresentable, while ``json.loads`` still reads back
    the identical string. U+2028/U+2029 are escaped because ``ensure_ascii=False`` would otherwise
    emit them raw and they terminate a line to a JS parser.

    Do NOT ``html.escape`` the result: this element's content is raw text, so escaping would
    corrupt the JSON rather than protect it. ``allow_nan=False`` makes a stray ``NaN`` — not valid
    JSON, and fatal to ``JSON.parse`` in the browser — fail loudly here instead.
    """
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    safe = (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\u0021--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return f'<script type="application/json" id="{element_id}">{safe}</script>'


def round_number(value: object, decimals: int) -> float | int:
    """Round to ``decimals``, collapsing non-finite values and ``-0.0`` to ``0``.

    Integral results come back as ``int`` so ``json.dumps`` writes ``0`` rather than ``0.0`` —
    the same number, two characters shorter, a few hundred thousand times over.
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(number):
        return 0
    number = round(number, decimals)
    return int(number) if number.is_integer() else number


def round_shape(values: Iterable[float], decimals: int) -> list[float | int]:
    return [round_number(v, decimals) for v in values]


def dictionary_encode(values: Sequence[str]) -> tuple[list[str], dict[str, int]]:
    """Build an enum dictionary whose index 0 is always ``""`` (the absent value)."""
    table = ["", *sorted({v for v in values if v})]
    return table, {value: index for index, value in enumerate(table)}
