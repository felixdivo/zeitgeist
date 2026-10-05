"""Render one self-contained ``report.html`` summarizing a SAE's ``feature_analysis.h5``.

Everything the ``features analyze`` pipeline derived is consolidated into a single browsable
document with embedded plots (inline vector SVG), prose context, and a navigation pane, in this
order: **Reconstruction & sparsity** (SAE core metrics, with GIFT-Eval's downstream-degradation
check folded in as an inline, opt-in subsection) → **Frequency** (per-latent dead/rare/common/dense
classification, named for the firing-rate measurement it reports) → **Latent groups** (Matryoshka/T-SAE population breakdown
by nested latent group — see :mod:`zeitgeist.features.latent_groups_report` — rendered only when the
checkpoint has one) → embedding-space overview → **Locality** → **Geometricity** (mono/duo/poly
aggregates and per-class ID lists, with a **Captioning** sub-heading for captioning's own
status/coverage figures, since captioning only names the same shape clusters geometricity found)
→ **Feature browser** (the per-latent drill-down behind those aggregates — see
:mod:`zeitgeist.features.shape_browser`) → **Position Affinity** → input maximization (aggregate objective
+ shape-recovery figures, opt-in) → compute cost → run config → debug. Input maximization is now
the only opt-in stage rendered as a whole-section placeholder when it wasn't run; GIFT-Eval and
captions instead render as inline "optional, not run" notes inside the section each belongs to
(Reconstruction & sparsity and Geometricity, respectively), since both are logically part of — not
standalone alongside — a stage that may have run without them. The feature browser is the only
section skipped outright (no placeholder) when its stage never ran, because the aggregates above
it already cover that case.

Beside ``report.html`` go only figures: a sibling ``supporting/`` folder of lossless vector copies
of every plot (PDF; when the corpus directory is not writable, also the hidden fallback cache of
the costly raw-activation embedding, normally shared under ``<corpus dir>/.report_cache/`` -- see
:func:`_raw_activation_figure`) and ``paper/positional_heatmap.pdf``, the positional heatmap
trimmed for a paper column (:func:`render_paper_positional_heatmap`). Figures are the one output
not recoverable from an artifact, since they are rendered here. No table is mirrored: the report used to also write CSV/JSON
copies of ``/properties``, locality, patch clusters, captions, GIFT-Eval, positional profiles and
input-max patches, which were a second copy of data that already lived in ``feature_analysis.h5``
(or ``exploration/``) and went stale the moment a stage re-ran. ``zeitgeist features dump <group>``
(:mod:`zeitgeist.cli.features.dump`) prints any of them as CSV or JSON on demand instead.

The report reads only artifacts already on disk (``feature_analysis.h5``, ``sae_core_metrics.json``,
``cfg.json`` and, for the embedding overview, the SAE weights + activation corpus), so it never
recomputes a pipeline stage and is cheap to (re)generate. ``build_report`` is the entry point.
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # renders straight to file: never touch a display, safe under CLI/tests
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zeitgeist.clustering.patches import DIVERSE_CLUSTER
from zeitgeist.features.latent_groups import (
    NEAR_DUPLICATE_COSINE,
    FrequentDecoder,
    LatentGroups,
    load_frequent_decoder,
    persistence_by_latent,
    read_latent_groups,
    true_architecture,
)
from zeitgeist.features.latent_groups_report import latent_groups_section
from zeitgeist.features.shape_browser import build_shape_browser
from zeitgeist.features.summary import (
    LatentSummary,
    binomial_bars,
    is_hop_scope,
    ordered_scope_labels,
    summarize_latents,
)
from zeitgeist.frequency import (
    COMMON_MIN_FIRING_RATE,
    FREQUENCY_CLASSES,
    counts_at_or_above,
    dense_rate_threshold,
    expected_count_at,
    is_frequent_series,
    relative_se,
)
from zeitgeist.io import (
    FEATURE_ANALYSIS_FILENAME,
    FIRING_GROUP,
    FIRING_SERIES_ATTR,
    FIRING_SOURCE_ATTR,
    FIRING_TOKENS_ATTR,
    INPUT_MAX_GROUP,
    MASK_GROUP,
    NONLOCAL_SCOPE,
    PATCH_CLUSTERS_GROUP,
    group_exists,
    load_feature_properties,
    load_gift_eval_results,
    load_input_max_patches,
    load_locality_example_counts,
    load_locality_scores,
    load_patch_clusters,
    load_positional_profiles,
    load_sae_cfg_json,
    read_caption_usage,
    read_group_attrs,
    read_properties_attrs,
    read_root_provenance,
    read_timings,
    resolve_analysis_path,
)
from zeitgeist.io.checkpoints import load_training_cfg
from zeitgeist.jobs import atomic_write_bytes
from zeitgeist.paths import git_revision, resolve_repo_path
from zeitgeist.report_html import (
    CLUSTER_COLORS,
    FREQUENCY_CLASS_COLORS,
    GEOMETRICITY_COLORS,
    NOT_CLASSIFIED_COLOR,
    PAPER_COLUMN_WIDTH,
    PAPER_RC,
    POSITION_COLORS,
    FigureSink,
    Page,
    annotate_bar_percentages,
    apply_plot_theme,
    dataframe_table,
    draw_firing_rate_hist,
    draw_frequency_thresholds,
    draw_max_activation_hist,
    figures_block,
    figures_block_stacked,
    fmt_duration,
    fmt_percent,
    html_table,
    kv_table,
    scope_palette,
    title_case,
)

logger = logging.getLogger("feature_report")

MAX_EMBED_POINTS = 4000  # cap points into t-SNE/UMAP so the report stays fast
RAW_ACTIVATION_TOKENS = 5000  # tokens subsampled from the corpus for the raw-embedding figure

# Opt-in stages of ``features analyze``: if one wasn't run, the report still renders its
# section — as a placeholder saying so — rather than dropping it silently.
_OPTIONAL_STAGE_NOTES = {
    "gift-eval": (
        "This stage is optional — run <code>zeitgeist features analyze --with-gift-eval</code> to populate it. "
        "It splices the SAE into the model and measures how much forecasting nCRPS degrades on GIFT-Eval "
        "relative to the clean model. It was not run for this SAE."
    ),
    "captions": (
        "This stage is optional — run <code>zeitgeist features analyze --with-captions</code> to populate it. "
        "It asks an LLM to name each latent from its activating-patch shape clusters (costs money). "
        "It was not run for this SAE."
    ),
    "input-max": (
        "This stage is optional — run <code>zeitgeist features analyze --with-input-max</code> to populate it. "
        "It optimizes synthetic input series that maximally activate each latent (slow). "
        "It was not run for this SAE."
    ),
}


def _optional_note(section_id: str) -> str:
    """The "this optional stage wasn't run" prose for ``section_id``.

    Shared by the whole-section placeholder in ``build_report.add`` (input-max) and the inline
    notes rendered in place of real content when a stage that's folded into another section didn't
    run: "Geometricity" for captions specifically (it ran geometricity but not captioning) and
    "Reconstruction & sparsity" for GIFT-Eval (see :func:`_gift_eval_block`) — one source of the
    text either way.
    """
    return _OPTIONAL_STAGE_NOTES.get(section_id, "This optional stage was not run for this SAE.")


# --------------------------------------------------------------------------------------------
# Figure plumbing
# --------------------------------------------------------------------------------------------


# Leader-label separation in axes data units, on a pie whose radius is 1 — so this is "about a
# fifth of the radius", which at fontsize 9 on a 4.5in-tall figure is roughly a line and a half of
# text. Measured against the real 96.1/2.1/1.0/0.5/0.3 locality split rather than guessed: 0.22
# clears all four hop labels with visible white between them, 0.16 still separates but crowds them
# to the point of reading as one block, and the untouched anchors sit ~0.07 apart, so any gap near
# that is indistinguishable from doing no spreading at all.
_PIE_LABEL_MIN_GAP = 0.22


def _spread_label_positions(ys: Sequence[float], min_gap: float) -> list[float]:
    """Push a column of label anchors apart to at least ``min_gap``, preserving input order.

    Pie leader labels want to sit at their own wedge's angle, which is fine until the shares are
    skewed. The locality-scope distribution is exactly that: 96.1% / 2.1% / 1.0% / 0.5% / 0.3%,
    so the four small wedges together span about 4 degrees of arc and their natural anchors land
    within ~0.07 of each other on the unit circle. Four labels stacked that tightly render as one
    unreadable smear — the same overlapping-label defect :func:`_cluster_count_ticks` exists to
    fix on a tick axis, here on a radial layout instead. Separating the *label* y-coordinates
    while the leader lines keep pointing at the untouched anchors is what makes those wedges
    legible at all.

    Two passes over the entries sorted by ``y``: sweep up from the bottom raising anything closer
    than ``min_gap`` to its predecessor, then lower the whole block by the mean displacement that
    sweep accumulated. A uniform shift leaves every gap intact, so the column stays separated, but
    its drift now sits symmetric about the anchors' original centre of mass rather than piling
    entirely off the top of the pie. Returns the adjusted y for ``ys[i]`` at index ``i``.
    """
    values = [float(y) for y in ys]
    n = len(values)
    if n < 2:
        return values
    order = sorted(range(n), key=lambda i: values[i])
    spread = [values[i] for i in order]
    for k in range(1, n):
        spread[k] = max(spread[k], spread[k - 1] + min_gap)
    drift = sum(spread[k] - values[i] for k, i in enumerate(order)) / n
    out = [0.0] * n
    for k, i in enumerate(order):
        out[i] = spread[k] - drift
    return out


def _leader_angle(angle: float) -> float:
    """A wedge's mid-angle, nudged off the horizontal.

    The leader's first segment is horizontal (``angleA=0``), so an ``angleB`` of exactly 0 or 180
    asks matplotlib to intersect two parallel lines and it raises instead of drawing. Two equal
    slices are enough to land there. A hundredth of a degree is invisible and always intersects.
    """
    return angle + 0.01 if angle % 180 == 0 else angle


def _pie_figure(ax, labels: Sequence[str], values, colors: Sequence[str], *, fontsize: float = 11.0) -> None:
    """Draw a pie on ``ax`` with an outside leader-line label on *every* slice.

    matplotlib's own ``labels``/``autopct`` place text inside or hugging each wedge, which fails
    the moment one share dominates: a 0.3% wedge has no inside to write in and no arc to hang a
    label off. Every label therefore goes out to a fixed column on its side of the circle, spaced
    by :func:`_spread_label_positions`, with a thin leader line back to the wedge's mid-angle — so
    a slice too thin to see still says what it is, how many latents it holds, and what share that
    is. The count is carried alongside the percentage because a percentage alone is unreadable at
    this skew: "0.3%" of an unstated denominator is not a fact anyone can use.

    ``fontsize`` defaults higher than the 9pt used elsewhere in this module on purpose. Report
    figures are laid out two per flex row and each gets the same on-screen width, so a figure
    with a wider intrinsic SVG is scaled down further and its text lands smaller. Leader labels
    make these pies ~524pt and ~528pt wide against the 456pt and 420pt of the histograms they sit
    beside, so at 9pt their labels rendered 18% and 25% smaller than those neighbors' 9.5pt tick
    text. Measured over figure sizes and label sizes against the rendered SVGs: 11pt at the
    current figure size brings those ratios to 1.01 and 0.92. Shrinking the figure instead does
    not work — the label column is physical text whose width does not scale with the figure, so a
    smaller figure spends proportionally more of its width on text, not less.
    """
    counts = np.asarray(values, dtype=float)
    if not counts.size or not np.any(counts > 0):
        return
    # An empty category is drawn by nobody: it has no wedge to point at, and "duo — 0 (0.0%)" is
    # a label about nothing. Categories arrive reindexed to a fixed order, so this is routine.
    # A category can also go *negative* (a derived count subtracted past what it started with --
    # see the locality "too few examples" split), which must not count towards the denominator
    # either: `total` is computed from the kept (positive) slices only, after filtering, so it
    # matches what `ax.pie` below actually draws and the leader labels' percentages sum to 100%.
    kept = counts > 0
    labels = [label for label, keep in zip(labels, kept, strict=True) if keep]
    colors = [color for color, keep in zip(colors, kept, strict=True) if keep]
    counts = counts[kept]
    total = float(counts.sum())
    wedges, *_ = ax.pie(
        counts,
        colors=list(colors),
        startangle=90,
        counterclock=False,
        labels=None,
        autopct=None,
        wedgeprops={"linewidth": 0.6, "edgecolor": "white"},
    )
    angles = [(w.theta1 + w.theta2) / 2 for w in wedges]
    anchors = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles]
    # Each half of the circle gets its own label column, and so its own independent spreading: a
    # label pushed down on the right must not care what the left half is doing.
    placed = [0.0] * len(wedges)
    halves = ([i for i, (x, _) in enumerate(anchors) if x >= 0], [i for i, (x, _) in enumerate(anchors) if x < 0])
    for half in halves:
        spread = _spread_label_positions([anchors[i][1] for i in half], _PIE_LABEL_MIN_GAP)
        for i, y in zip(half, spread, strict=True):
            placed[i] = y
    for i, (label, (x, y)) in enumerate(zip(labels, anchors, strict=True)):
        side = 1.0 if x >= 0 else -1.0
        ax.annotate(
            f"{title_case(str(label))} — {int(round(counts[i]))} ({100 * counts[i] / total:.1f}%)",
            xy=(x, y),
            xytext=(1.28 * side, placed[i]),
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=fontsize,
            arrowprops={
                "arrowstyle": "-",
                "color": "#888888",
                "linewidth": 0.8,
                "connectionstyle": f"angle,angleA=0,angleB={_leader_angle(angles[i])}",
            },
        )
    ax.set_aspect("equal")
    # Required, not cosmetic: apply_plot_theme() selects seaborn's ``whitegrid``, whose grid lines
    # would otherwise be drawn straight across the pie.
    ax.set_axis_off()
    # Room on both sides for the label columns, which start at 1.28 and run outward from there.
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.35, 1.35)


# --------------------------------------------------------------------------------------------
# Embedding-space overview (PCA | t-SNE | UMAP)
# --------------------------------------------------------------------------------------------


def _projections(vectors: np.ndarray, *, seed: int) -> dict[str, np.ndarray]:
    """Project ``(n, d)`` vectors to 2D with PCA, t-SNE and UMAP."""
    import umap
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(np.nan_to_num(vectors.astype(np.float64)))
    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(scaled)
    # t-SNE and UMAP only use neighbor structure, which far fewer than the input's raw
    # dimensionality already preserves -- reduce to that first so their (dominant) neighbor
    # search runs in a much cheaper space instead of the full activation dimensionality.
    reduced = PCA(n_components=min(50, scaled.shape[0] - 1, scaled.shape[1]), random_state=seed).fit_transform(scaled)
    perplexity = float(min(30, len(scaled) - 1, max(5, (len(scaled) - 1) / 3)))
    return {
        "PCA": pca_2d,
        # n_jobs=-1: TSNE's neighbor search (its expensive half) defaults to a single thread
        # even though the Barnes-Hut gradient step is already parallel; random_state still
        # fixes the result, so this changes nothing but wall-clock.
        "t-SNE": TSNE(n_components=2, random_state=seed, perplexity=perplexity, init="pca", n_jobs=-1).fit_transform(
            reduced
        ),
        # n_jobs=1 explicitly: a fixed random_state forces umap single-threaded anyway, and leaving
        # n_jobs at its default makes it warn that it overrode it, twice per report.
        "UMAP": umap.UMAP(n_components=2, random_state=seed, n_jobs=1).fit_transform(reduced),
    }


def _embedding_figure(
    vectors: np.ndarray,
    colors: np.ndarray,
    *,
    title: str,
    color_label: str,
    seed: int,
    categorical_palette: Mapping[str, str] | None = None,
    cmap: str = "viridis",
):
    """A 1-by-N figure (PCA | t-SNE | UMAP) of ``vectors``, points colored by ``colors``."""
    projections = _projections(vectors, seed=seed)
    n = len(projections)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.0), squeeze=False)
    axes = axes[0]

    for ax, (name, coords) in zip(axes, projections.items(), strict=True):
        if categorical_palette is not None:
            for value, color in categorical_palette.items():
                mask = colors == value
                if mask.any():
                    # Rasterized: thousands of markers as vector primitives would balloon the
                    # SVG/PDF without adding anything a reader can see.
                    ax.scatter(
                        coords[mask, 0],
                        coords[mask, 1],
                        s=6,
                        alpha=0.6,
                        color=color,
                        label=title_case(str(value)),
                        rasterized=True,
                    )
        else:
            scatter = ax.scatter(coords[:, 0], coords[:, 1], s=6, alpha=0.6, c=colors, cmap=cmap, rasterized=True)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])

    if categorical_palette is not None:
        axes[-1].legend(title=title_case(color_label), markerscale=2, loc="best", framealpha=0.85)
    else:
        fig.colorbar(scatter, ax=axes[-1], label=title_case(color_label), fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _feature_direction_figure(
    decoder: FrequentDecoder | None, frame: pd.DataFrame, *, seed: int, sink: FigureSink
) -> str | None:
    """Figure B: SAE decoder directions (each feature a point in the model's block-embedding space).

    ``decoder`` is the :func:`~zeitgeist.features.latent_groups.load_frequent_decoder` result
    ``build_report`` already loaded -- this never loads the SAE itself, so a report with no
    loadable weights just gets ``None`` here.
    """
    if decoder is None or len(decoder.ids) < 5:
        return None
    positions = _subsample(np.arange(len(decoder.ids)), MAX_EMBED_POINTS, seed)
    ids = decoder.ids[positions]
    vectors = decoder.weights[positions]

    palette, colors, label = _color_by_property(frame, ids)
    fig = _embedding_figure(
        vectors,
        colors,
        title="SAE Feature Directions",
        color_label=label,
        seed=seed,
        categorical_palette=palette,
        cmap="viridis",
    )
    caption = f"SAE decoder directions ({len(ids)} common/dense features) projected to 2D, colored by {label}."
    n_unclassified = int(np.sum(colors == _UNCLASSIFIED_SCOPE)) if label == "locality scope" else 0
    if n_unclassified:
        caption += (
            f" {n_unclassified} of them were not classified by the locality stage and are drawn in gray as "
            f"'{_UNCLASSIFIED_SCOPE}'; the scope colors match the firing-rate rank plot and the scope pie."
        )
    return sink.embed(fig, "embedding_feature_directions", caption=caption)


# Bump whenever `_raw_activation_figure`, `_embedding_figure` or `_projections` change what the
# raw-activation figure draws: it is part of the cache key below, so a bump re-renders every
# cached copy instead of serving the old picture.
_RAW_ACTIVATION_FIGURE_VERSION = 1
_RAW_ACTIVATION_STEM = "embedding_raw_activations"


def _raw_activation_cache_key(hdf5_path: Path, activation_key: str, seed: int) -> str:
    """Everything the raw-activation figure depends on: the corpus (by path, size and mtime, so a
    rewritten corpus is a different one), the activation key, the seed, the sample size and the
    figure code's version."""
    stat = hdf5_path.stat()
    raw = "|".join(
        str(part)
        for part in (
            hdf5_path,
            stat.st_size,
            stat.st_mtime_ns,
            activation_key,
            seed,
            RAW_ACTIVATION_TOKENS,
            _RAW_ACTIVATION_FIGURE_VERSION,
        )
    )
    return hashlib.blake2b(raw.encode(), digest_size=8).hexdigest()


def _raw_activation_cache_dir(corpus: Path, sink: FigureSink) -> Path:
    """Where the raw-activation figure is cached: shared beside the corpus when that is writable.

    ``<corpus dir>/.report_cache/`` is shared by every report on that corpus (every SAE of an
    expansion/k/steps sweep on one block reads the same corpus). A corpus directory this user
    cannot write -- e.g. files outside the UID namespace that show up as ``nobody:nogroup`` --
    falls back to the report's own ``supporting/``, so the cost is then paid once per report
    rather than once per render.
    """
    shared = corpus.parent / ".report_cache"
    target = shared if shared.exists() else corpus.parent
    return shared if os.access(target, os.W_OK) else sink.supporting_dir


def _raw_activation_figure(sae_path: Path, *, seed: int, sink: FigureSink) -> str | None:
    """Figure A: a subsample of raw model token activations from the corpus.

    This figure depends only on the corpus, activation key and seed -- never on the SAE -- and
    costs ~60-110s (a corpus read plus PCA/t-SNE/UMAP), far more than the rest of a bare report
    re-render. So the rendered figure (HTML + PDF) is cached in
    ``<corpus dir>/.report_cache/embedding_raw_activations_<key>.{html,pdf}``, keyed on everything
    it depends on (:func:`_raw_activation_cache_key`): every report on the same corpus -- the whole
    expansion/k/steps sweep of one block -- reuses one computation, while a rewritten corpus or a
    bumped figure version recomputes, and the entries the new one supersedes (older keys) are
    deleted. When the corpus directory is not writable the cache falls back to the report's own
    ``supporting/`` as a hidden ``.embedding_raw_activations_<key>.html`` beside the figure's PDF
    (see :func:`_raw_activation_cache_dir`).
    """
    provenance = read_root_provenance(sae_path)
    hdf5_path = resolve_repo_path(str(provenance["hdf5_path"])) if provenance.get("hdf5_path") else None
    activation_key = provenance.get("activation_key")
    if hdf5_path is None or not activation_key or not hdf5_path.exists():
        logger.warning("Skipping raw-activation embedding: corpus %s unavailable.", hdf5_path)
        return None

    corpus = hdf5_path
    pdf_path = sink.supporting_dir / f"{_RAW_ACTIVATION_STEM}.pdf"
    cache_dir = _raw_activation_cache_dir(corpus, sink)
    shared = cache_dir != sink.supporting_dir
    # Shared entries carry their own PDF copy; the per-report fallback's PDF *is* the figure's.
    prefix = f"{_RAW_ACTIVATION_STEM}_" if shared else f".{_RAW_ACTIVATION_STEM}_"
    cache_key = _raw_activation_cache_key(corpus, str(activation_key), seed)
    html_cache = cache_dir / f"{prefix}{cache_key}.html"
    pdf_cache = cache_dir / f"{prefix}{cache_key}.pdf" if shared else pdf_path
    if html_cache.exists() and pdf_cache.exists():
        try:
            if shared:
                pdf_path.write_bytes(pdf_cache.read_bytes())
            return html_cache.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Ignoring unreadable raw-activation cache entry (%s); recomputing.", exc)

    try:
        from zeitgeist.data.hdf5 import ActivationHDF5Store, finite_token_mask

        rng = np.random.default_rng(seed)
        with ActivationHDF5Store(str(hdf5_path), activation_key=str(activation_key)) as store:
            n_series = int(store.n_series)
            n_tokens = int(store.n_tokens)
            n_rows = min(n_series, max(64, RAW_ACTIVATION_TOKENS // max(1, n_tokens) + 8))
            rows = np.sort(rng.choice(n_series, size=n_rows, replace=False))
            raw = store.act_ds[rows][:, :n_tokens, :]  # drop trailing special tokens
    except Exception as exc:
        logger.warning("Skipping raw-activation embedding: %s", exc)
        return None

    positions = np.broadcast_to(np.linspace(0.0, 1.0, raw.shape[1]), raw.shape[:2]).reshape(-1)
    tokens = raw.reshape(-1, raw.shape[-1])
    finite = finite_token_mask(tokens)
    tokens, positions = tokens[finite], positions[finite]
    if len(tokens) < 5:
        return None
    keep = _subsample(np.arange(len(tokens)), RAW_ACTIVATION_TOKENS, seed)
    tokens, positions = tokens[keep], positions[keep]

    fig = _embedding_figure(
        tokens, positions, title="Raw Token Activations", color_label="position in series", seed=seed, cmap="magma"
    )
    embedded = sink.embed(
        fig,
        _RAW_ACTIVATION_STEM,
        caption=f"{len(tokens)} token activations sampled from the corpus, colored by normalized position in series.",
    )
    try:
        cache_dir.mkdir(exist_ok=True)
        # Entries under any other key (an older corpus mtime, seed or figure version -- or the
        # pre-key-fix naming, which shares this prefix) are superseded; drop them so they don't pile up.
        for stale in cache_dir.glob(f"{prefix}*"):
            if stale.suffix in (".html", ".pdf") and stale.stem != html_cache.stem:
                with contextlib.suppress(OSError):
                    stale.unlink()
        if shared:
            atomic_write_bytes(pdf_cache, pdf_path.read_bytes())
        atomic_write_bytes(html_cache, embedded.encode("utf-8"))
    except OSError as exc:
        logger.warning("Could not write raw-activation cache (%s); next report will recompute it.", exc)
    return embedded


def _color_by_property(frame: pd.DataFrame, ids: np.ndarray) -> tuple[Mapping[str, str] | None, np.ndarray, str]:
    """Pick the most informative available per-feature coloring for the feature embedding.

    Locality scope when the stage classified anything, colored by :func:`_frame_scope_palette`
    -- the same map the rank plot and the scope pie use. A latent locality did not classify is
    drawn as :data:`_UNCLASSIFIED_SCOPE` in gray (and first, so beneath the rest) rather than
    dropped, so the plot holds every latent its caption counts.
    """
    if "scope_label" in frame and (frame["scope_label"].astype(str) != "").any():
        labels = frame["scope_label"].to_numpy()[ids].astype(str)
        labels = np.where(labels == "", _UNCLASSIFIED_SCOPE, labels)
        shared = _frame_scope_palette(frame)
        palette = {scope: shared[scope] for scope in (_UNCLASSIFIED_SCOPE, *shared) if scope in labels}
        return palette, labels, "locality scope"
    if "geometricity_label" in frame:
        return GEOMETRICITY_COLORS, frame["geometricity_label"].to_numpy()[ids].astype(str), "geometricity"
    if "position_class" in frame:
        return POSITION_COLORS, frame["position_class"].to_numpy()[ids].astype(str), "position class"
    values = frame["firing_rate"].to_numpy()[ids] if "firing_rate" in frame else np.zeros(len(ids))
    return None, values, "firing rate"


def _subsample(ids: np.ndarray, cap: int, seed: int) -> np.ndarray:
    if len(ids) <= cap:
        return ids
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(ids, size=cap, replace=False))


# Recipe note for the whole-SAE decoder near-duplication figure (see _feature_duplication_figure) --
# a formula/null-value aside, not a per-run recipe (unlike _locality_recipe_note), so it is a fixed
# constant rather than built from stored attrs.
_FEATURE_DUPLICATION_NOTE = (
    "<p class='note'>Each common/dense latent's decoder direction is L2-normalized, then compared against "
    "every OTHER common/dense latent's normalized direction; the value plotted is the largest absolute "
    "cosine similarity over that comparison set. Dead and rare latents are excluded -- they fire too "
    "seldom (or never) on this corpus for a near-duplicate reading to be trustworthy. Null value: 0 "
    "(orthogonal directions); the dashed "
    f"line marks <code>latent_groups.NEAR_DUPLICATE_COSINE</code> = {NEAR_DUPLICATE_COSINE:g}.</p>"
)


def _feature_duplication_figure(decoder: FrequentDecoder | None, sink: FigureSink) -> str:
    """Whole-SAE decoder near-duplication: the distribution of ``max_cosine_by_latent`` over
    common/dense latents, with a marker at :data:`zeitgeist.features.latent_groups.NEAR_DUPLICATE_COSINE`.

    A whole-SAE result for every checkpoint (flat BatchTopK included) -- unlike
    :func:`zeitgeist.features.latent_groups_report._groups_duplication_figure`, which only exists for
    Matryoshka/T-SAE checkpoints and additionally splits the comparison by latent group. Reads
    ``decoder.max_cosine``, the same cosine pass that section reuses. Skips cleanly (returns
    ``""``) when ``decoder`` is ``None`` (weights didn't load) or nothing finite remains.
    """
    if decoder is None:
        return ""
    cosines = decoder.max_cosine
    finite = cosines[np.isfinite(cosines)]
    if not len(finite):
        return ""
    share = float(np.mean(finite > NEAR_DUPLICATE_COSINE))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(finite, bins=40, color=CLUSTER_COLORS[4])
    ax.axvline(
        NEAR_DUPLICATE_COSINE,
        color=CLUSTER_COLORS[3],
        linestyle="--",
        linewidth=1.4,
        label=rf"Near-Duplicate Cut $= {NEAR_DUPLICATE_COSINE:g}$",
    )
    ax.legend(loc="best", framealpha=0.85)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"Max $|\cos\theta|$ to Another Common/Dense Latent's Decoder Row")
    ax.set_ylabel("Common/Dense Latents")
    ax.set_title(f"Decoder-Direction Near-Duplication (n={len(finite)})")
    return sink.embed(
        fig,
        "feature_duplication",
        caption=(
            f"{fmt_percent(share)} of the {len(finite)} common/dense latents shown have a decoder direction "
            "that near-duplicates another common/dense latent's."
        ),
    )


# --------------------------------------------------------------------------------------------
# Per-section figures
# --------------------------------------------------------------------------------------------


def _reconstruction_figures(metrics, sink: FigureSink, d_sae: int | None = None) -> str:
    parts: list[str] = []
    if metrics.topk_fvu_curve:
        ks = sorted(metrics.topk_fvu_curve)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ks, [metrics.topk_fvu_curve[k] for k in ks], marker="o")
        ax.set_xscale("log", base=2)
        # Log y: the curve spans orders of magnitude and flattens hard once k passes the SAE's
        # actual sparsity, which a linear axis renders as an uninformative floor.
        ax.set_yscale("log")
        median_l0 = metrics.summary.get("median_l0")
        if median_l0:
            ax.axvline(
                float(median_l0),
                color=CLUSTER_COLORS[3],
                linestyle="--",
                linewidth=1.4,
                label=rf"Median L0 $= {float(median_l0):.1f}$ (Effective $k$)",
            )
            ax.legend(loc="best", framealpha=0.85)
        ax.set_xlabel("Top-K Latents Kept")
        ax.set_ylabel("Reconstruction FVU")
        ax.set_title("Top-K Decode Curve")
        parts.append(
            sink.embed(fig, "reconstruction_topk", caption="Reconstruction FVU using only each token's top-k latents.")
        )
    if metrics.prefix_fvu_curve:
        widths = sorted(metrics.prefix_fvu_curve)
        values = [metrics.prefix_fvu_curve[w] for w in widths]
        headline = float(metrics.summary.get("fvu", float("nan")))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(widths, values, marker="o", color=CLUSTER_COLORS[2], label="Nested Prefix")
        # The stored curve deliberately stops one boundary short of d_sae, because that last point
        # *is* the headline fvu. Drawing it anyway completes the curve and lets the reader see the
        # two coincide, which is the claim the caption makes.
        if d_sae and math.isfinite(headline) and d_sae > widths[-1]:
            ax.plot([widths[-1], d_sae], [values[-1], headline], color=CLUSTER_COLORS[2], linewidth=1.2)
            ax.plot([d_sae], [headline], marker="*", markersize=13, color=CLUSTER_COLORS[2], linestyle="none")
            ax.axhline(
                headline,
                color=CLUSTER_COLORS[3],
                linestyle="--",
                linewidth=1.2,
                label=rf"Full Dictionary (Headline FVU $= {headline:.3f}$)",
            )
            ax.legend(loc="best", framealpha=0.85, fontsize=8)
        # Linear y: unlike the top-k curve this spans a narrow band (a nested prefix always
        # reconstructs *something*), and a log axis there only turns readable numbers into
        # exponent-notation ticks.
        ax.set_xlabel(r"Prefix Width $w$ (Latents $[0, w)$ Decoded)")
        ax.set_ylabel("Reconstruction FVU")
        ax.set_title("Nested-Prefix (Matryoshka/T-SAE) Decode Curve")
        parts.append(
            sink.embed(
                fig,
                "reconstruction_prefix_fvu",
                caption=(
                    "FVU decoding only the nested prefix [0, w) of each token's already-selected top-k "
                    "activations, at each trained Matryoshka/T-SAE boundary w. The full-width point (star) "
                    "is the same pooled quantity as the headline fvu above, so the two coincide by "
                    "construction. How steeply this falls is what the nesting bought."
                ),
            )
        )
    if len(metrics.l0_counts):
        edges = metrics.l0_bin_edges
        centers = (
            0.5 * (edges[:-1] + edges[1:])
            if len(edges) == len(metrics.l0_counts) + 1
            else np.arange(len(metrics.l0_counts))
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(centers, metrics.l0_counts, width=(centers[1] - centers[0]) if len(centers) > 1 else 1.0)
        ax.set_xlabel("Per-Token L0 (Active Latents)")
        ax.set_ylabel("Token Count")
        parts.append(sink.embed(fig, "reconstruction_l0", caption="How many latents fire per token."))
    return "".join(parts)


def _frequency_layers(frame: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """``(keys, order, colors, labels)`` stacking a Frequency-section histogram by frequency class.

    Without a ``frequency_class`` column every latent is one unlabelled layer (``_nolegend_``
    keeps it out of the legend), so the figure still renders as a plain histogram.
    """
    if "frequency_class" not in frame:
        return np.zeros(len(frame), dtype=object), [0], [CLUSTER_COLORS[0]], ["_nolegend_"]
    order = ["rare", "common", "dense"]
    keys = frame["frequency_class"].astype(str).to_numpy()
    return keys, order, [FREQUENCY_CLASS_COLORS[c] for c in order], [title_case(c) for c in order]


def _firing_figures(frame: pd.DataFrame, denominator_tokens: int, denominator_series: int, sink: FigureSink) -> str:
    parts: list[str] = []
    has_classes = "frequency_class" in frame
    keys, order, colors, labels = _frequency_layers(frame)
    if "firing_rate" in frame:
        rates = frame["firing_rate"].to_numpy(dtype=float)
        never_fired = int((frame["firing_count"].to_numpy() == 0).sum()) if "firing_count" in frame else 0
        if (rates > 0).any():
            fig, ax = plt.subplots(figsize=(6, 4))
            draw_firing_rate_hist(
                ax,
                rates,
                keys,
                order,
                colors=colors,
                labels=labels,
                dense_threshold=dense_rate_threshold(denominator_tokens, denominator_series),
            )
            ax.legend(loc="best", framealpha=0.85, fontsize=8)
            ax.set_title("Firing-Rate Distribution" + (" by Frequency Class" if has_classes else ""))
            caption = (
                "Distribution of per-latent firing rate (log scale) among latents that fired at least "
                "once, most frequent on the left through to rarest on the right"
            )
            if has_classes:
                caption += ", colored by frequency class (dead excluded — it never fires, so it has no rate to plot)"
            caption += f". {never_fired} latents never fired at all."
            parts.append(sink.embed(fig, "firing_rate_hist", caption=caption))
    if "max_activation" in frame:
        values = frame["max_activation"].to_numpy(dtype=float)
        # Dead latents are left out by their key (no layer for "dead"), not by their value.
        if (np.isfinite(values) & (values > 0) & np.isin(keys, order)).any():
            fig, ax = plt.subplots(figsize=(6, 4))
            draw_max_activation_hist(ax, values, keys, order, colors=colors, labels=labels)
            if has_classes:
                ax.legend(loc="best", framealpha=0.85, fontsize=8)
            caption = "Per-latent maximum activation over every token of the scanned window"
            caption += ", colored by frequency class (dead excluded)." if has_classes else "."
            parts.append(sink.embed(fig, "max_activation_hist", caption=caption))
    if "firing_count" in frame and denominator_tokens:
        parts.append(_count_by_threshold_figure(frame, denominator_tokens, denominator_series, sink))
    return "".join(parts)


def _count_by_threshold_figure(
    frame: pd.DataFrame, denominator_tokens: int, denominator_series: int, sink: FigureSink
) -> str:
    """Common-or-above latent count against the rate threshold -- the auditability plot.

    There is deliberately no CLI flag for :data:`COMMON_MIN_FIRING_RATE`: instead the report plots
    the common-or-above count across the whole measured range of thresholds, so any other cut a
    reader might want is readable straight off this curve without recomputing anything. The dense
    threshold (read off ``denominator_series``, not a fixed fraction -- see
    :func:`zeitgeist.frequency.dense_rate_threshold`) is marked on the same axis for reference.
    """
    counts = frame["firing_count"].to_numpy(dtype=np.int64)
    thresholds = np.logspace(-8, -1, 200)
    common_or_above = counts_at_or_above(counts, denominator_tokens, thresholds)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, common_or_above, color=CLUSTER_COLORS[0])
    ax.set_xscale("log")
    n_at_common = int(counts_at_or_above(counts, denominator_tokens, np.array([COMMON_MIN_FIRING_RATE]))[0])
    draw_frequency_thresholds(
        ax,
        COMMON_MIN_FIRING_RATE,
        dense_rate_threshold(denominator_tokens, denominator_series),
        common_note=f" → {n_at_common} Common+",
    )
    ax.legend(loc="best", framealpha=0.85, fontsize=8)
    ax.set_xlabel("Firing-Rate Threshold (Log)")
    ax.set_ylabel("Latents at or Above That Threshold")
    return sink.embed(
        fig,
        "latents_by_threshold",
        caption=(
            "Common-or-above latent count as a function of the rate threshold. This is what makes the "
            f"{COMMON_MIN_FIRING_RATE:g} cut auditable — any other threshold is readable straight off this "
            "curve, which is why there is no CLI flag for it. The dashed line marks the common threshold; "
            "the dotted line (when the per-latent series denominator is on file) marks the dense threshold."
        ),
    )


# Recipe note for the whole-SAE persistence figure (see _firing_persistence_figure) -- a formula/
# null-value aside, so a fixed constant rather than built from stored attrs.
_FIRING_PERSISTENCE_NOTE = (
    "<p class='note'><code>phi = corr(f[t], f[t+1])</code>, the lag-1 correlation of the binary firing "
    "indicator; <code>lift = P(f[t+1]=1 | f[t]=1) / P(f[t+1]=1)</code>. <code>phi == 0</code> and "
    "<code>lift == 1</code> both mean firings are temporally independent at lag 1; clustered (bursty) firing "
    "pushes both above their null. Pairs are taken within one stored firing example only -- the last token "
    "of one example is never paired with the first token of the next.</p>"
)


def _firing_persistence_figure(sae_path: Path, sink: FigureSink) -> str:
    """Whole-SAE temporal firing persistence: distributions of phi and lift over every indexed
    latent (see :func:`zeitgeist.features.latent_groups.persistence_by_latent`), two panels, with a
    reference line at each statistic's null value.

    A whole-SAE result for every checkpoint (flat BatchTopK included) -- unlike
    :func:`zeitgeist.features.latent_groups_report._groups_persistence_figure`, which only exists for
    Matryoshka/T-SAE checkpoints and additionally splits the distribution by latent group. Skips
    cleanly (returns ``""``) when ``/firing_index`` is absent or unreadable, or nothing in it
    yields a finite statistic.
    """
    try:
        _ids, phi, lift = persistence_by_latent(sae_path)
    except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
        logger.warning("Skipping firing-persistence figure: %s", exc)
        return ""
    phi = phi[np.isfinite(phi)]
    lift = lift[np.isfinite(lift)]
    if not len(phi) and not len(lift):
        return ""

    # lift is an unbounded ratio with a very heavy tail -- a rare latent that fires twice in a row
    # far more often than its base rate predicts reaches into the thousands, which on a shared axis
    # squeezes every other latent into the leftmost bin and hides the whole distribution. The panel
    # is clipped and its title says how many latents fell off the end; phi is bounded in [-1, 1]
    # and needs no clip. The cut is the 95th percentile rather than the 99th because the tail stays
    # heavy well below the 99th: cutting there still left two thirds of a real T-SAE's axis empty.
    lift_cut = float(np.percentile(lift, 95)) if len(lift) else 0.0
    clipped = int(np.sum(lift > lift_cut)) if len(lift) else 0

    fig, (ax_phi, ax_lift) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, null_value, xlabel, title, upper in (
        (ax_phi, phi, 0.0, r"$\phi$", r"Persistence: $\phi$", None),
        (ax_lift, lift, 1.0, "Lift", "Persistence: Lift", lift_cut),
    ):
        if len(values):
            ax.hist(values, bins=40, range=(0.0, upper) if upper and upper > 0 else None, color=CLUSTER_COLORS[0])
        ax.axvline(
            null_value, color=CLUSTER_COLORS[3], linestyle="--", linewidth=1.4, label=rf"Null $= {null_value:g}$"
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Indexed Latents")
        ax.set_title(title)
        ax.legend(fontsize=8)
    if clipped:
        ax_lift.set_title(f"Persistence: Lift (Top {clipped} Off-Scale)")
    fig.suptitle("Whole-SAE Firing Persistence (Lag 1)")
    return sink.embed(
        fig,
        "firing_persistence",
        caption=(
            f"Distribution of lag-1 firing persistence across {max(len(phi), len(lift))} indexed latents. "
            f"<code>phi</code> is the correlation of the binary firing indicator between adjacent tokens and "
            f"<code>lift</code> is <code>P(fire at t+1 | fire at t) / P(fire at t+1)</code>; a latent whose "
            f"firings are temporally independent sits at <code>phi = 0</code> and <code>lift = 1</code>. "
            f"The lift axis is clipped at its 95th percentile ({lift_cut:.1f}). The lag here is always 1; a "
            "T-SAE's latent-groups section measures at its own temporal_offset instead, and says which."
        ),
    )


# Locality does not classify every latent: one excluded from its sample — or every latent, when
# ``measure-locality`` never ran — carries an empty ``scope_label``. Such a latent still fires, so
# the rank figure keeps it under this name in neutral gray rather than dropping it from the curve.
_UNCLASSIFIED_SCOPE = "unclassified"

# Latents split out of "nonlocal" whose own indexed-example count could never have cleared the
# exact binomial test (see ``locality.methods.critical_fraction``) — not a verdict, so it gets the
# same "not a class" gray as ``_UNCLASSIFIED_SCOPE`` rather than a spot on the viridis ramp.
_TOO_FEW_EXAMPLES_SCOPE = "too few examples"

# Not a real geometricity class (mono/duo/poly) — latents with too few activating patches to
# cluster at all. Built from the imported per-class map plus the shared "not classified" gray,
# rather than mutating ``GEOMETRICITY_COLORS`` itself.
_GEOMETRICITY_PIE_COLORS = {**GEOMETRICITY_COLORS, "too few patches": NOT_CLASSIFIED_COLOR}

_NOT_A_VERDICT_SCOPES = (_UNCLASSIFIED_SCOPE, _TOO_FEW_EXAMPLES_SCOPE)


def _frame_scope_palette(frame: pd.DataFrame) -> dict[str, str]:
    """The one scope -> color map every figure that colors by locality scope shares.

    Built over every scope label in the frame rather than each figure's own subset (the ranked
    common/dense latents, a subsampled embedding), so a scope missing from one figure's subset
    cannot shift the viridis ramp and recolor the others.
    """
    labels = frame["scope_label"].astype(str)
    return scope_palette(ordered_scope_labels(dict.fromkeys(labels[labels != ""])), _NOT_A_VERDICT_SCOPES)


def _frequent_ranked(frame: pd.DataFrame) -> pd.DataFrame:
    """The common/dense rows of ``frame``, sorted by firing rate, descending.

    Common/dense means the frame's own ``frequency_class`` column (the count-vs-threshold verdict
    from :mod:`zeitgeist.frequency`) when present, so this and the frequency KV table above never
    disagree about which latents count. Older files that predate that column fall back to
    ``firing_rate > 0`` (fired at all, dead excluded, rare included).

    Split out from :func:`_firing_rank_figure` so the "which latents make it onto the curve"
    decision can be unit-checked directly, instead of by decoding an SVG for its point count.
    """
    rates = frame["firing_rate"].to_numpy(dtype=float)
    if "frequency_class" in frame:
        mask = is_frequent_series(frame).to_numpy()
    else:
        mask = np.isfinite(rates) & (rates > 0)
    return frame.loc[mask].sort_values("firing_rate", ascending=False)


def _firing_rank_figure(frame: pd.DataFrame, sink: FigureSink) -> str:
    """Every *common/dense* latent ranked by firing rate, colored by locality scope.

    The working dictionary in one view: how steeply firing rate falls off across the ranking and
    where each locality scope sits in it. Firing rates span orders of magnitude, so the y-axis is
    log — on a linear one everything below a few percent collapses into one unreadable band where
    the scopes overplot into a single color.

    Dead and rare latents are excluded rather than floored onto a baseline: a log axis cannot
    place a rate of exactly 0 (or a rate below the common threshold that still rounds away on this
    scale), and dead+rare latents are typically the majority, so keeping them would mean clipping
    most of the x-axis onto a flat artificial line — most of the figure's width spent on numbers
    the Frequency KV table already states exactly, while the latents that actually matter here get
    squeezed into a sliver. The caption carries the excluded counts so they do not disappear
    quietly, which is the one job the floor line was doing well.

    A side effect worth knowing when reading the legend: if locality classified every common/dense
    latent, there are no ``unclassified`` points left after the filter. :data:`_UNCLASSIFIED_SCOPE`
    survives as a fallback for frames where locality sampled only a subset of them.
    """
    if "firing_rate" not in frame or "scope_label" not in frame:
        return ""
    ranked = _frequent_ranked(frame)
    scopes = ranked["scope_label"].astype(str)
    if not len(ranked) or not (scopes != "").any():
        return ""  # nothing common/dense, or locality classified nothing — no coloring dimension
    scopes = scopes.where(scopes != "", _UNCLASSIFIED_SCOPE).to_numpy()
    rates = ranked["firing_rate"].to_numpy(dtype=float)
    n_features = len(rates)
    if "frequency_class" in frame:
        n_dead = int((frame["frequency_class"] == "dead").sum())
        n_rare = int((frame["frequency_class"] == "rare").sum())
    else:
        n_dead = len(frame) - n_features
        n_rare = 0
    ranks = np.arange(1, n_features + 1)

    # Same viridis-over-ordered-scopes coloring the feature-direction embedding and the
    # locality-scope pie use, so a scope reads as the same color in all three figures.
    classified = [s for s in ordered_scope_labels(dict.fromkeys(scopes.tolist())) if s != _UNCLASSIFIED_SCOPE]
    palette = _frame_scope_palette(frame)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(ranks, rates, color="#CCCCCC", linewidth=0.8, zorder=1)
    # Unclassified first, so the classified scopes — the point of the figure — land on top of it.
    handles: dict[str, object] = {}
    for label in (_UNCLASSIFIED_SCOPE, *classified):
        mask = scopes == label
        if mask.any():
            # Rasterized: thousands of markers as vector primitives would balloon the SVG/PDF.
            handles[label] = ax.scatter(
                ranks[mask], rates[mask], s=8, alpha=0.5, color=palette[label], rasterized=True, zorder=2
            )
    ax.set_yscale("log")

    # Decile bands, so "the top 10% of latents" is readable straight off the x-axis.
    for percent in range(0, 100, 10):
        start = int(percent / 100 * n_features) + 1
        if percent % 20 == 0:
            end = int((percent + 10) / 100 * n_features) if percent < 90 else n_features
            ax.axvspan(start, max(end, start), color="#808080", alpha=0.06, linewidth=0, zorder=0)
        if percent:
            ax.axvline(start, color="#666666", linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)
            ax.text(
                start,
                0.98,
                f"{percent}%",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                fontsize=8.5,
                color="#555555",
            )

    ax.set_xlim(1, max(n_features, 2))  # a one-latent frame would otherwise be a degenerate axis
    ax.set_xlabel("Latent Rank (by Firing Rate, Descending)")
    ax.set_ylabel("Firing Rate (Log)")
    ax.set_title("All Common/Dense Latents Ranked by Firing Rate, Colored by Locality Scope")
    order = [s for s in (*classified, _UNCLASSIFIED_SCOPE) if s in handles]
    ax.legend(
        [handles[s] for s in order],
        [title_case(s) for s in order],
        title="Locality Scope",
        markerscale=2,
        loc="best",
        framealpha=0.85,
    )
    exclusion_bits = []
    if n_dead:
        exclusion_bits.append(f"{n_dead} dead (firing rate = 0)")
    if n_rare:
        exclusion_bits.append(f"{n_rare} rare (below the common threshold)")
    exclusion_clause = (
        f" {' and '.join(exclusion_bits)} latents are excluded; they are counted in the Frequency section above."
        if exclusion_bits
        else ""
    )
    return sink.embed(
        fig,
        "firing_rate_rank",
        caption=(
            f"All {n_features} common/dense latents ranked by firing rate (descending, log scale) and colored "
            f"by locality scope; dashed lines mark deciles of the ranking.{exclusion_clause}"
        ),
    )


# Recipe note for the nested-prefix decode curve (see _reconstruction_figures) -- states the
# formula and, crucially, that this IS the Matryoshka/T-SAE training objective rather than a
# report-invented probe, unlike the top-k curve beside it (which re-selects which latents to keep
# at every k, something the model was never trained to do).
_PREFIX_FVU_NOTE = (
    "<p class='note'><code>FVU(w) = sum_t ||x_t - (a_t[:w] @ W_dec[:w] + b_dec)||^2 / sum_t ||x_t - "
    "mean(x)||^2</code>, pooled over every evaluated token exactly like the headline <code>fvu</code> above. "
    "This <b>is</b> the Matryoshka/T-SAE nested-prefix training objective itself: it decodes prefix slices "
    "<code>[0, w)</code> of the token's already-selected top-k activations at each trained boundary "
    "<code>w</code>, rather than re-selecting which <code>k</code> latents to keep at each width the way the "
    "top-k decode curve above it does.</p>"
)


def _reconstruction_html(
    metrics, sae_dir: Path, sink: FigureSink, timings: Mapping[str, dict], d_sae: object = None
) -> str:
    """Body for "Reconstruction & sparsity": SAE core metrics (may be absent), with GIFT-Eval's
    downstream-degradation check folded in as an inline, opt-in subsection (see
    :func:`_gift_eval_block`) rather than kept as its own top-level section — GIFT-Eval *is* a
    reconstruction-quality question (does splicing this SAE into the model hurt forecasts?), just
    measured downstream on forecasts instead of directly on activations, so it reads as a
    continuation of this section rather than a peer of it.
    """
    parts: list[str] = [
        "<p class='context'>How faithfully the SAE reconstructs the model's activations, and how sparse its code is. "
        "FVU near 0 and cosine near 1 are good; L0 is the typical number of active latents per token.</p>",
        "<p class='context'><code>fvu</code> (fraction of variance unexplained) is the total squared "
        "reconstruction error over the whole token pool divided by the pool's total variance around its "
        "<b>dataset mean vector</b> (the <code>d_in</code>-dimensional mean across tokens, not any one token's own "
        "mean) -- both sums pooled over every token and dimension, so 1.0 is what predicting that dataset mean for "
        "every token would score and 0.0 is perfect reconstruction. <code>explained_variance</code> is "
        "<code>1 - fvu</code>. <code>mean_mse</code> is unnormalized, so it is only comparable between SAEs "
        "trained on the same block -- activation scale differs by block, and a deeper block can carry the larger "
        "raw MSE and the smaller normalized error at once.</p>",
    ]
    if metrics is None:
        # Without this, an SAE with no sae_core_metrics.json would render the reconstruction
        # section as just the context paragraph + the GIFT-Eval subsection below, which reads as
        # a broken/empty "Reconstruction & sparsity" section rather than a deliberately-absent one.
        parts.append(
            "<p class='context optional-missing'>No sae_core_metrics.json found for this SAE; "
            "reconstruction/sparsity metrics are unavailable.</p>"
        )
    else:
        parts.append(kv_table(dict(metrics.summary)))
        parts.append(figures_block(_reconstruction_figures(metrics, sink, int(d_sae) if d_sae else None)))
        if metrics.prefix_fvu_curve:
            parts.append(_PREFIX_FVU_NOTE)
    parts.append(_gift_eval_block(sae_dir, sink, timings))
    return "".join(parts)


def _firing_html(frame: pd.DataFrame, sae_path: Path, sink: FigureSink) -> str:
    """Body for "Frequency": per-latent dead/rare/common/dense classification, from the
    ``build-index`` stage.

    Reads ``/properties``' firing attrs once and hands them down: the denominators the figures
    scale by and the provenance the KV table reports are the same numbers.
    """
    attrs = read_properties_attrs(sae_path)
    denominator_tokens = int(attrs.get("firing_denominator_tokens", 0) or 0)
    denominator_series = int(attrs.get("firing_denominator_series", 0) or 0)
    persistence_fig = _firing_persistence_figure(sae_path, sink)
    persistence_block = (_FIRING_PERSISTENCE_NOTE + figures_block(persistence_fig)) if persistence_fig else ""
    return (
        _frequency_summary(frame, attrs)
        + figures_block(_firing_figures(frame, denominator_tokens, denominator_series, sink))
        + figures_block(_firing_rank_figure(frame, sink))
        + persistence_block
    )


def _locality_figures(sae_path: Path, frame: pd.DataFrame, summary: LatentSummary, sink: FigureSink) -> str:
    parts: list[str] = []
    if "scope_label" in frame:
        counts = dict(summary.scope_counts)
        # Split "too few examples" out of "nonlocal" rather than adding a fifth independent
        # bucket: every untestable latent lands in "nonlocal" by construction (it can never clear
        # the binomial test at *any* hop, see ``features.summary.summarize_latents``), so the raw
        # "nonlocal" share silently mixes genuinely-global latents with ones that were never
        # really testable. Subtracting makes that mixture visible instead of hiding it.
        if summary.untestable and counts.get(NONLOCAL_SCOPE):
            counts[NONLOCAL_SCOPE] -= summary.untestable
            counts[_TOO_FEW_EXAMPLES_SCOPE] = summary.untestable
        if counts:
            # A pie, not bars: the question this figure answers is compositional — what fraction of
            # the dictionary is genuinely local — and the answer is one dominant share against a
            # handful of slivers, which a bar chart renders as one tall bar beside indistinguishable
            # stubs. The wide figure is for the leader labels, which live outside the circle on both
            # sides.
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            palette = _frame_scope_palette(frame)
            _pie_figure(ax, list(counts), list(counts.values()), [palette[s] for s in counts])
            ax.set_title(f"Locality Scope (n={sum(counts.values())})")
            caption = (
                "Smallest neighborhood that still preserves each latent's firing, as a share of the classified latents."
            )
            if _TOO_FEW_EXAMPLES_SCOPE in counts:
                caption = caption[:-1] + (
                    f"; '{_TOO_FEW_EXAMPLES_SCOPE}' is split out of '{NONLOCAL_SCOPE}' — those latents had "
                    "too few indexed firing examples to ever clear the exact binomial test, so "
                    f"'{NONLOCAL_SCOPE}' was never a real verdict for them."
                )
            parts.append(sink.embed(fig, "locality_scope", caption=caption))
    scores = _locality_scores(sae_path)
    if scores is not None:
        parts.append(_hop_response_figure(scores, sink))
        bars = binomial_bars(sae_path, len(scores))
        # binomial_bars returns bars only when /locality/example_counts exists and lines up with
        # the score rows, so the counts are guaranteed present whenever bars are.
        example_counts = load_locality_example_counts(sae_path) if bars is not None else None
        parts.append(_survival_ecdf_figure(scores, bars, example_counts, sink))
    return "".join(parts)


def _locality_scores(sae_path: Path) -> np.ndarray | None:
    """The stored per-feature x per-hop survival matrix, or None if the stage has not run."""
    if not group_exists(sae_path, "locality"):
        return None
    try:
        _, _, scores, _ = load_locality_scores(sae_path)
    except FileNotFoundError:
        return None
    return scores if scores.ndim == 2 and scores.shape[1] else None


def _hop_response_figure(scores: np.ndarray, sink: FigureSink) -> str:
    """Median survival against preserved window -- does the measure respond to its own knob?

    A locality probe that barely moves as more neighborhood is preserved is not measuring
    locality; it is measuring how hard the perturbation hits. On block 2 the families spread
    from 0.13 -> 0.20 to 0.13 -> 0.61 across this curve while the instance-norm confound was
    still in place, which is how that confound was found; it is now corrected for in every
    :class:`zeitgeist.locality.perturbation.Perturbation`.
    """
    hops = np.arange(scores.shape[1])
    # pandas, not np.nanmedian/np.nanpercentile: a hop no latent was measured at is an all-NaN
    # column, which numpy warns on and pandas quietly reduces to NaN.
    by_hop = pd.DataFrame(scores)
    median = by_hop.median().to_numpy()
    lower, upper = by_hop.quantile(0.25).to_numpy(), by_hop.quantile(0.75).to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.fill_between(hops, lower, upper, color=CLUSTER_COLORS[0], alpha=0.2, label="IQR")
    ax.plot(hops, median, marker="o", color=CLUSTER_COLORS[0], label="Median")
    ax.set_xlabel("Preserved Neighborhood (Hops)")
    ax.set_ylabel("Fraction Still Firing")
    ax.set_title("Hop Response")
    ax.set_xticks(hops)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    gain = float(median[-1] - median[0])
    return sink.embed(
        fig,
        "locality_hop_response",
        caption=(
            f"Median survival rises {gain:+.2f} from hop 0 to hop {hops[-1]}. A flat curve means the "
            "perturbation damages the latent regardless of how much context is preserved, so the scope "
            "verdict reflects the perturbation's strength more than the latent's receptive field."
        ),
    )


def _survival_ecdf_figure(
    scores: np.ndarray, bars: np.ndarray | None, example_counts: np.ndarray | None, sink: FigureSink
) -> str:
    """The full survival distribution per hop, with the binary cutoff drawn on it.

    The scope pie reports only which side of its own bar each latent landed on; this shows how
    much of the distribution that discards, and how close the near-misses came. ``bars`` holds
    one cutoff *per latent* (see :func:`zeitgeist.features.summary.binomial_bars`), so the line
    drawn is the median of a spread and the band around it is where the remaining latents' bars
    sit; ``example_counts`` is each latent's number of scored examples ``n``, aligned with
    ``bars`` and ``scores`` (both present or both ``None``).

    The caption's "clear their own bar" count is decided in integers, exactly as the stage's own
    verdict is: ``successes = rint(score * n)`` against the critical count ``r(n) = rint(bar * n)``.
    Comparing the float32-stored fraction with the float64 bar instead flips roughly half of the
    latents sitting exactly on their bar (``successes == r(n)``, the modal case for a discrete
    ``k/n``) to "fail" after float32 round-down. Every number in the caption is computed over the
    latents the hop-0 curve is drawn from -- the ones with a finite score: a latent the stage never
    measured is not a latent that failed.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for hop in range(scores.shape[1]):
        column = scores[np.isfinite(scores[:, hop]), hop]
        if len(column):
            ax.ecdf(column, label=f"Hop {hop}")
    caption = "Cumulative distribution of each latent's survival fraction, one curve per preserved window."
    if bars is not None and example_counts is not None and np.isfinite(bars).any():
        bars = np.asarray(bars, dtype=float)
        n = np.asarray(example_counts, dtype=np.int64)
        low, middle, high = (float(v) for v in np.percentile(bars[np.isfinite(bars)], [5, 50, 95]))
        varies = high - low > 1e-6
        if varies:
            ax.axvspan(low, high, color="#B03A2E", alpha=0.10, linewidth=0)
        ax.axvline(middle, color="#B03A2E", linestyle="--", linewidth=1)
        ax.text(middle, 0.04, f" Binomial Bar {middle:.3f}", color="#B03A2E", fontsize=8, ha="left")
        measured = np.isfinite(scores[:, 0]) & np.isfinite(bars) & (n > 0)
        successes = np.rint(scores[measured, 0].astype(np.float64) * n[measured])
        share = float(np.mean(successes >= np.rint(bars[measured] * n[measured]))) if measured.any() else float("nan")
        spread = (
            f"median {middle:.3f}, 5-95% {low:.3f}-{high:.3f} across latents, since each is tested at its own "
            "number of indexed firing examples"
            if varies
            else f"{middle:.3f} for every latent"
        )
        caption += (
            f" Only {fmt_percent(share)} of the {int(measured.sum())} measured latents clear their own bar "
            f"({spread}) at hop 0, but the curves show the rest are spread across the whole range rather than "
            "piled at zero."
        )
    ax.set_xlabel("Fraction Still Firing")
    ax.set_ylabel("Share of Latents at or Below")
    ax.set_title("Survival Distribution")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8)
    return sink.embed(fig, "locality_survival_ecdf", caption=caption)


def _locality_recipe_note(sae_path: Path) -> str:
    """Spell out which recipe produced the scope -- the verdict is not recipe-independent.

    Block 2's sweep moved the share called local by a factor of fifteen across perturbation
    strengths alone, and again by six across example-selection policies, so a scope column is
    only interpretable next to what produced it.
    """
    attrs = read_group_attrs(sae_path, "locality")
    if not attrs:
        return ""
    described: list[str] = []
    perturbation = attrs.get("perturbation_json")
    if perturbation:
        with contextlib.suppress(TypeError, ValueError):
            kind = json.loads(str(perturbation)).get("kind", "?")
            described.append(f"perturbation <code>{html.escape(str(kind))}</code>")
    # Everything below interpolates an HDF5 attr straight into the page, so it is escaped: an
    # attr is data written by a run, not markup this module controls.
    for key, label in (("example_selection", "examples"),):
        if key in attrs:
            described.append(f"{label} <code>{html.escape(str(attrs[key]))}</code>")
    sample_size = attrs.get("examples_per_feature")
    if sample_size is not None:
        described.append(f"{html.escape(str(sample_size))} examples per latent")
    if not described:
        return ""
    return f"<p class='context'>Recipe: {', '.join(described)}. See docs/locality_measures.md.</p>"


def _too_few_patches_note(sae_dir: Path) -> str:
    """One sentence naming the ``too_few_patches`` cutoff and the clustering caps beside it.

    The threshold lives on ``/patch_clusters``' attrs (``min_patches``, alongside ``max_patches``,
    ``metric``, ``distance_threshold_factor``) — see :func:`zeitgeist.io.load_patch_clusters` —
    not anywhere in ``/properties`` itself, so the status table below would otherwise show a
    ``too_few_patches`` count with no way to know what "too few" meant for this run. Returns
    ``""`` (falling back to the status table's current plain wording) whenever geometricity never
    ran or its attrs don't carry ``min_patches``.
    """
    if not group_exists(sae_dir, PATCH_CLUSTERS_GROUP):
        return ""
    try:
        _table, _shapes, attrs = load_patch_clusters(sae_dir)
    except FileNotFoundError:
        return ""
    min_patches = attrs.get("min_patches")
    if min_patches is None:
        return ""
    max_patches = attrs.get("max_patches")
    metric = attrs.get("metric")
    threshold = attrs.get("distance_threshold_factor")
    metric_bits = [str(metric).upper()] if metric else []
    if threshold is not None:
        metric_bits.append(f"distance-threshold cut at {float(threshold):g}")
    metric_clause = f" ({', '.join(metric_bits)})" if metric_bits else ""
    cap_clause = (
        f"clustering uses at most {int(max_patches)} patches per latent" if max_patches is not None else "clustering"
    )
    return (
        f"<p class='context'><code>too_few_patches</code> = fewer than {int(min_patches)} activating patches "
        f"found in the scanned corpus; {cap_clause}{metric_clause}.</p>"
    )


def _geometricity_section(
    frame: pd.DataFrame, summary: LatentSummary, sink: FigureSink, sae_dir: Path
) -> tuple[str, str]:
    """Return (figures_html, lists_html) for the folded-in geometricity report."""
    status = frame["geometricity_status"].astype(str)
    ok = frame[status == "ok"]
    figures = ""
    measured = summary.n_geometricity_classified
    if measured:
        counts = {
            "mono": summary.mono,
            "duo": summary.duo,
            "poly": summary.poly,
            "too few patches": summary.too_few_patches,
        }
        # Same compositional question as the locality-scope pie, so the same treatment: the slices
        # partition every common/dense, measured latent (status "ok" or "too_few_patches" -- "dead"
        # and "rare" latents are the Frequency section's job, and "" means geometricity never
        # looked at that latent at all), and what a reader wants off this figure is the split
        # between them rather than four absolute heights. Counts come from :func:`summarize_latents`
        # rather than being recomputed here, so this figure and the checkpoint-comparison plots
        # cannot disagree about "too few".
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        _pie_figure(ax, list(counts.keys()), list(counts.values()), [_GEOMETRICITY_PIE_COLORS[k] for k in counts])
        ax.set_title(f"Geometricity Class (n={measured})")
        figures = sink.embed(
            fig,
            "geometricity_class",
            caption=(
                "Activating-patch shape-cluster multiplicity, as a share of common/dense, measured latents "
                "(status 'ok' or 'too_few_patches'); 'too few patches' latents had too few activating "
                "patches to cluster at all."
            ),
        )
    figures += _geometricity_cluster_count_figure(frame, sink)

    status_counts = status[status != ""].value_counts()
    status_rows = [[k, str(int(v))] for k, v in status_counts.items()]
    lists = _too_few_patches_note(sae_dir) if status_rows else ""
    lists += html_table(status_rows, headers=["status", "count"]) if status_rows else ""
    for label in ("mono", "duo", "poly"):
        ids = sorted(int(f) for f in ok.loc[ok["geometricity_label"].astype(str) == label, "feature_id"])
        preview = ", ".join(str(i) for i in ids) if ids else "(none)"
        lists += f"<details><summary><b>{label}</b> ({len(ids)})</summary><p class='ids'>{html.escape(preview)}</p></details>"
    return figures, lists


def _cluster_count_ticks(top: int, *, max_ticks: int = 20) -> list[int]:
    """Thinned integer tick positions covering ``0..top`` inclusive, at most ``max_ticks`` of them.

    Extracted for a direct unit check: on the real data ``top`` can reach ~100 (863 latents, min
    0, max 100 clusters), and one unrotated tick label per integer bin would render as an
    unreadable, overlapping smear on a ``figsize=(6, 4)`` axis. The stride never leaves the
    maximum unlabeled — that's the one number a reader most wants off this axis — so ``top`` is
    added whenever the strided range doesn't already land on it, *replacing* the last strided
    tick when it would otherwise crowd right up against it (which is the overlap this exists to
    avoid, just at the other end of the axis).
    """
    step = max(1, math.ceil((top + 1) / max_ticks))
    ticks = list(range(0, top + 1, step))
    if ticks[-1] != top:
        if len(ticks) > 1 and top - ticks[-1] <= step / 2:
            ticks[-1] = top
        else:
            ticks.append(top)
    return ticks


def _geometricity_cluster_count_figure(frame: pd.DataFrame, sink: FigureSink) -> str:
    """How many real (non-``diverse``) shape clusters each classified latent's patches form."""
    if "geometricity_n_clusters" not in frame:
        return ""
    n_clusters = frame["geometricity_n_clusters"].to_numpy(dtype=np.int64)
    measured = n_clusters[n_clusters >= 0]  # -1 = unmeasured (dead / rare / too few patches / not scanned)
    if not len(measured):
        return ""
    top = int(measured.max())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(measured, bins=np.arange(-0.5, top + 1.5, 1.0), color=CLUSTER_COLORS[4], rwidth=0.85)
    # Keep every integer bin, but thin the tick *labels* — one per integer would overlap into
    # noise once `top` gets much past ~20.
    ax.set_xticks(_cluster_count_ticks(top))
    ax.set_xlabel("Shape Clusters per Latent (Excluding 'Diverse')")
    ax.set_ylabel("Classified Latents")
    ax.set_title(f"Shape-Cluster Count (n={len(measured)})")
    return sink.embed(
        fig,
        "geometricity_cluster_count",
        caption="How many distinct shape clusters each classified latent's activating patches form.",
    )


def _positional_figures(sae_path: Path, frame: pd.DataFrame, sink: FigureSink) -> str:
    parts: list[str] = []
    if "position_class" in frame:
        counts = frame.loc[frame["position_class"].astype(str) != "", "position_class"].astype(str).value_counts()
        counts = counts.reindex([k for k in POSITION_COLORS if k in counts.index], fill_value=0)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(counts.index, counts.to_numpy(), color=[POSITION_COLORS[k] for k in counts.index])
        ax.set_ylabel("Fired Latents")
        ax.set_title("Positional Class")
        annotate_bar_percentages(ax, counts.to_numpy())
        parts.append(
            sink.embed(fig, "position_class", caption="Where in the series each latent concentrates its firing.")
        )
    if {"mean_position", "concentration"} <= set(frame.columns):
        live = frame.dropna(subset=["mean_position", "concentration"])
        if len(live):
            fig, ax = plt.subplots(figsize=(6, 5))
            classes = live["position_class"].astype(str) if "position_class" in live else None
            if classes is not None:
                for value, color in POSITION_COLORS.items():
                    m = classes == value
                    if m.any():
                        ax.scatter(
                            live.loc[m, "mean_position"],
                            live.loc[m, "concentration"],
                            s=10,
                            alpha=0.6,
                            color=color,
                            label=title_case(value),
                        )
                ax.legend(fontsize=8, title="Class")
            else:
                ax.scatter(live["mean_position"], live["concentration"], s=10, alpha=0.6)
            ax.set_xlabel("Mean Firing Position (0 = Start, 1 = End)")
            ax.set_ylabel("Concentration")
            ax.set_title("Positional Specialization")
            parts.append(
                sink.embed(
                    fig, "positional_specialization", caption="Center of mass vs concentration of each latent's firing."
                )
            )
    if group_exists(sae_path, "positional"):
        try:
            norm = _positional_heatmap_rows(sae_path, frame)
            if norm is not None:
                fig, ax = plt.subplots(figsize=(7.5, 5))
                im = ax.imshow(norm, aspect="auto", cmap="magma", vmin=0, vmax=1, rasterized=True)
                ax.set_xlabel("Token Position (One Bin per Model Patch)")
                # Short label: the long form overflows the axis height and gets clipped.
                ax.set_ylabel("Latent")
                ax.set_title("All-Latent Positional Profiles (Sorted by Mean Firing Position)")
                ax.grid(False)
                fig.colorbar(im, ax=ax, label=r"Firing Mass (Per-Latent Max $= 1$)", fraction=0.046, pad=0.04)
                fig.tight_layout()
                parts.append(
                    sink.embed(
                        fig,
                        "positional_heatmap",
                        caption=(
                            "Each row is one latent's firing profile across the series, max-normalized; "
                            "rows are sorted by mean firing position."
                        ),
                    )
                )
                render_paper_positional_heatmap(norm, sink.supporting_dir.parent / "paper" / "positional_heatmap.pdf")
        except FileNotFoundError:
            pass
    return "".join(parts)


def _positional_heatmap_rows(sae_path: Path, frame: pd.DataFrame) -> np.ndarray | None:
    """Every latent's positional profile, each row scaled to its own maximum, sorted by mean position.

    ``None`` when the analysis file holds no profiles. Shared by the report's heatmap and its
    paper variant, so the two always draw the same matrix.
    """
    feature_ids, profiles, _ = load_positional_profiles(sae_path)
    if profiles.ndim != 2 or not len(profiles):
        return None
    rows = profiles[_profile_order(frame, feature_ids, profiles)]
    # nanmax, not max: one missing bin would otherwise make the whole row NaN, which imshow draws
    # as a blank stripe -- indistinguishable from a latent that never fired.
    return rows / np.clip(_nanmax_rows(rows), 1e-9, None)


def render_paper_positional_heatmap(norm: np.ndarray, path: Path) -> Path:
    """The report's positional heatmap trimmed for a paper column; not embedded in ``report.html``.

    No title, no normalization note on the colorbar, token positions 1-based at the ends and middle
    only. What the report says in its title and colorbar -- rows are sorted by mean firing position,
    each scaled so its own maximum is 1 -- belongs in the paper's caption (the sort is also on the
    y axis). Null picture: a latent with no positional preference is a uniformly bright row.
    """
    apply_plot_theme()
    n_latents, n_tokens = norm.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_COLUMN_WIDTH, 2.6), layout="constrained")
        im = ax.imshow(
            norm,
            aspect="auto",
            cmap="magma",
            vmin=0,
            vmax=1,
            rasterized=True,
            extent=(0.5, n_tokens + 0.5, n_latents, 0),
        )
        ax.set_xticks([1, n_tokens // 2, n_tokens])
        ax.set_xlabel("Token Position")
        # Two lines: on one, the label is as tall as the panel and clips at its ends.
        ax.set_ylabel("Latents, Sorted by\nMean Firing Position")
        ax.grid(False)
        bar = fig.colorbar(im, ax=ax, label="Firing Mass", fraction=0.05, pad=0.02)
        bar.outline.set_linewidth(0.4)
        bar.ax.tick_params(width=0.5, length=2)
        fig.savefig(path, dpi=300, pad_inches=0.02, bbox_inches="tight")
        plt.close(fig)
    return path


def _nanmax_rows(rows: np.ndarray) -> np.ndarray:
    """Per-row maximum over the finite entries, as a column; 0 for an all-missing row.

    ``np.nanmax`` would warn (and return NaN) on an all-NaN row, so non-finite entries are masked
    to ``-inf`` first and an all-masked row's ``-inf`` maximum is then mapped to 0 -- no reduction
    here ever sees an all-NaN row.
    """
    finite = np.where(np.isfinite(rows), rows, -np.inf)
    largest = finite.max(axis=1, keepdims=True)
    return np.where(np.isfinite(largest), largest, 0.0)


def _profile_order(frame: pd.DataFrame, feature_ids: np.ndarray, profiles: np.ndarray) -> np.ndarray:
    """Row order for the positional heatmap: by mean firing position, unmeasured latents last.

    The sort is stable because every unmeasured latent shares the same 2.0 sentinel: an
    introsort would order that tie-heavy block differently across numpy builds, so the same
    analysis file would render a different picture on a different machine.
    """
    if "mean_position" in frame:
        key = frame.set_index("feature_id")["mean_position"].reindex(feature_ids).to_numpy(dtype=float)
        key = np.where(np.isfinite(key), key, 2.0)
        return np.argsort(key, kind="stable")
    centers = np.linspace(0.0, 1.0, profiles.shape[1])
    clean = np.where(np.isfinite(profiles), profiles, 0.0)
    mass = clean / np.clip(clean.sum(axis=1, keepdims=True), 1e-9, None)
    return np.argsort(mass @ centers, kind="stable")


def _caption_figures(frame: pd.DataFrame, sink: FigureSink) -> str:
    parts: list[str] = []
    if "caption_status" in frame:
        counts = frame.loc[frame["caption_status"].astype(str) != "", "caption_status"].astype(str).value_counts()
        if len(counts):
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(counts.index, counts.to_numpy(), color=CLUSTER_COLORS[2])
            ax.set_ylabel("Latents")
            ax.set_title("Caption Status")
            ax.tick_params(axis="x", rotation=20)
            annotate_bar_percentages(ax, counts.to_numpy())
            parts.append(sink.embed(fig, "caption_status", caption="Outcome of the LLM captioning pass per latent."))
    if "fraction_captioned" in frame:
        vals = frame["fraction_captioned"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(vals, bins=30, color=CLUSTER_COLORS[0])
            ax.set_xlabel("Fraction of Activating Patches Captioned")
            ax.set_ylabel("Latents")
            ax.set_title("Caption Coverage")
            parts.append(
                sink.embed(
                    fig,
                    "caption_coverage",
                    caption="Share of each captioned latent's patches covered by a named cluster.",
                )
            )
    return "".join(parts)


def _input_max_objective_figure(table: pd.DataFrame, sink: FigureSink) -> str:
    if "best_objective" not in table:
        return ""
    vals = table["best_objective"].to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vals, bins=30, color=CLUSTER_COLORS[0])
    ax.set_xlabel("Best Objective (Optimized Pre-ReLU Activation)")
    ax.set_ylabel("Feature/Seed Runs")
    ax.set_title("Input-Maximization Objective Distribution")
    return sink.embed(
        fig,
        "input_max_objective",
        caption="Highest activation the optimizer reached, one value per (feature, seed) run.",
    )


def _patch_pearson_r(patch: np.ndarray, medoids: np.ndarray) -> float:
    """Best Pearson r of ``patch`` against each row of ``medoids`` (each already shape-normalized).

    Each correlation is taken over the positions where that medoid and the patch are *both*
    finite, so a missing sample costs one position rather than the whole comparison. ``NaN``
    when no medoid overlaps the patch in at least two positions, or every overlap is constant.
    """
    patch = np.asarray(patch, dtype=float)
    medoids = np.atleast_2d(np.asarray(medoids, dtype=float))
    # Correlate each medoid with the patch over the positions where *both* are defined, and
    # center within that overlap. Series may carry NaNs (see AGENTS.md), and a single missing
    # sample would otherwise poison the mean, the correlation and hence the whole feature's row
    # in the recovery figure -- silently, since the figure just drops non-finite r.
    joint = np.isfinite(medoids) & np.isfinite(patch)[None, :]
    counts = joint.sum(axis=1)
    p_rows = np.where(joint, patch[None, :], 0.0)
    m_rows = np.where(joint, medoids, 0.0)
    usable = counts >= 2
    if not usable.any():
        return float("nan")
    p_rows, m_rows, counts = p_rows[usable], m_rows[usable], counts[usable]
    p_rows = np.where(joint[usable], p_rows - (p_rows.sum(axis=1, keepdims=True) / counts[:, None]), 0.0)
    m_rows = np.where(joint[usable], m_rows - (m_rows.sum(axis=1, keepdims=True) / counts[:, None]), 0.0)
    num = np.sum(m_rows * p_rows, axis=1)
    denom = np.sqrt(np.sum(p_rows * p_rows, axis=1)) * np.sqrt(np.sum(m_rows * m_rows, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(denom > 0, num / denom, np.nan)
    r = r[np.isfinite(r)]
    return float(r.max()) if len(r) else float("nan")


def _input_max_recovery_figure(
    sae_dir: Path, frame: pd.DataFrame, im_table: pd.DataFrame, im_patches: np.ndarray, sink: FigureSink
) -> str:
    """The headline input-max figure: does the optimized input recover a feature's own shapes?

    For each feature, the best Pearson r of its optimized patch (best of every seed) against any
    of its *non*-``diverse`` shape-cluster medoids — split by locality scope, since a local
    feature should recover its medoid almost exactly while a global one need not.
    """
    if not group_exists(sae_dir, PATCH_CLUSTERS_GROUP):
        return ""
    clusters, shapes, _ = load_patch_clusters(sae_dir)
    medoids = shapes.get("medoids")
    if medoids is None or not len(clusters):
        return ""

    real = (clusters["cluster"].astype(str) != DIVERSE_CLUSTER).to_numpy()
    cluster_fids = clusters["feature_ids"].to_numpy(dtype=np.int64)
    rows_by_feature: dict[int, np.ndarray] = {}
    for fid in np.unique(cluster_fids[real]):
        rows_by_feature[int(fid)] = medoids[(cluster_fids == fid) & real]

    im_fids = im_table["feature_ids"].to_numpy(dtype=np.int64)
    best_r: dict[int, float] = {}
    n_seeds: dict[int, int] = {}
    for row, fid in enumerate(im_fids.tolist()):
        candidate_medoids = rows_by_feature.get(int(fid))
        if candidate_medoids is None:
            continue
        n_seeds[int(fid)] = n_seeds.get(int(fid), 0) + 1
        r = _patch_pearson_r(im_patches[row], candidate_medoids)
        if np.isfinite(r) and (int(fid) not in best_r or r > best_r[int(fid)]):
            best_r[int(fid)] = r
    if not best_r:
        return ""

    fids = np.array(sorted(best_r))
    rs = np.array([best_r[f] for f in fids])
    multi_seed = any(n_seeds[int(f)] > 1 for f in fids)

    scope = frame.set_index("feature_id")["scope_label"].astype(str) if "scope_label" in frame else None
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    split = False
    if scope is not None:
        labels = scope.reindex(fids).fillna("").to_numpy()
        groups = {
            "Local (Some Hop)": np.array([is_hop_scope(label) for label in labels], dtype=bool),
            "Nonlocal (Global)": labels == NONLOCAL_SCOPE,
        }
        for name, mask in groups.items():
            values = rs[mask]
            if len(values):
                ax.hist(values, bins=20, range=(-1, 1), alpha=0.6, density=True, label=f"{name} (n={len(values)})")
                split = True
    if split:
        ax.legend(fontsize=8, loc="upper left")
        ax.set_ylabel("Density")
    else:
        ax.hist(rs, bins=20, range=(-1, 1), color=CLUSTER_COLORS[0])
        ax.set_ylabel("Features")
    ax.set_xlabel("Best Pearson r vs. This Feature's Own Shape-Cluster Medoids")
    ax.set_title("Input-Maximization Recovery of Feature Shapes")
    seed_note = " (best of every seed)" if multi_seed else ""
    return sink.embed(
        fig,
        "input_max_recovery",
        caption=(
            f"Per feature, the best correlation{seed_note} of its optimized input patch against any of its "
            "non-'diverse' shape-cluster medoids, split by locality scope."
        ),
    )


def _input_max_section(sae_dir: Path, frame: pd.DataFrame, sink: FigureSink) -> str:
    """Body for the "Input maximization" section: aggregates over every persisted run."""
    table, patches, _ = load_input_max_patches(sae_dir)
    figs = _input_max_objective_figure(table, sink) + _input_max_recovery_figure(sae_dir, frame, table, patches, sink)
    return (
        "<p class='context'>Synthetic input series Adam-optimized to maximize each latent's pre-ReLU activation, "
        "with an L2 penalty. Full per-feature plots and <code>config.json</code> live in "
        "<code>exploration/input_maximization/</code>; the feature browser above overlays the optimized patch on "
        "the same axes as the shape-cluster medoids it is compared against below.</p>"
        + figures_block(figs)
        + "<p class='context'>Why the two patch sources are comparable: an activating patch is z-scored against "
        "its whole source series and then shape-normalized before it lands in <code>/patch_clusters</code>; the "
        "optimized series carries an L2 penalty that keeps it roughly unit-variance, and its argmax patch is "
        "shape-normalized the same way before being persisted to <code>/input_max</code>. Both are therefore "
        "offset- and scale-free by construction, which is what makes a plain Pearson correlation between them a "
        "fair comparison of shape alone.</p>"
    )


# Curated column set/order for the per-config GIFT-Eval table — the raw frame carries ~23
# columns (bookkeeping like `univariate_path`, `windows`, `smoke`, `valid`...) that aren't
# useful in the report. Selected as the intersection with what's actually in the frame, in this
# order, so an older/partial table (missing some of these) still renders rather than breaking.
_GIFT_EVAL_TABLE_COLUMNS = (
    "dataset",
    "config",
    "term",
    "freq",
    "domain",
    "scale",
    "comparable",
    "baseline_CRPS",
    "sae_CRPS",
    "delta_CRPS",
    "rel_delta_pct",
    "baseline_MASE",
    "sae_MASE",
    "mase_rel_delta_pct",
    "published_CRPS",
    "repro_rel_err_pct",
)


def _curate_gift_eval_columns(per_config: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in _GIFT_EVAL_TABLE_COLUMNS if c in per_config.columns]
    return per_config[columns] if columns else per_config


def _gift_eval_block(sae_dir: Path, sink: FigureSink, timings: Mapping[str, dict]) -> str:
    """The whole "Forecasting degradation (GIFT-Eval)" subsection, as one HTML string.

    Folded into "Reconstruction & sparsity" (see :func:`_reconstruction_html`) rather than kept as
    its own top-level ``build_report`` section, so this — unlike the other opt-in stages, which
    get their placeholder from the ``add()`` closure when their section body is empty — renders
    its own heading and "optional, not run" note directly. That mirrors how "Geometricity" folds
    in captions as an inline note rather than a section (same call site pattern: check whether the
    stage ran, render real content or a note, no ``add()`` involved either way). The heading
    carries its own ``id='gift-eval'`` and stage badge — ``add()`` only badges whole sections — so
    a deep link to the old standalone section still resolves to the right place.

    The per-config table (up to 16 bookkeeping-heavy columns even after curation) is the biggest
    block of text in the report, so it renders collapsed behind a ``<details>``; the headline
    numbers and the warnings stay visible, since those are what someone skimming the report
    actually needs — the warnings in particular are what stops a curated-subset run from being
    quoted as a leaderboard score.
    """
    badge = _stage_badge(timings, "gift-eval-degradation")
    badge_html = f"<span class='badge'>{html.escape(badge)}</span>" if badge else ""
    heading = f"<h3 id='gift-eval'>Forecasting degradation (GIFT-Eval){badge_html}</h3>"
    not_run = heading + f"<p class='context optional-missing'>{_optional_note('gift-eval')}</p>"

    if not group_exists(sae_dir, "gift_eval"):
        return not_run
    try:
        per_config, aggregate = load_gift_eval_results(sae_dir)
    except FileNotFoundError:
        return not_run

    # Which sweep this is -- the parameters the reuse guard compares (see `cli/features/analyze.py`'s
    # gift-eval `stale_group_reasons` call) are stamped here too, so the headline number below is never
    # shown without saying which run produced it.
    sweep_attrs = read_group_attrs(sae_dir, "gift_eval")
    sweep_bits = [
        f"{label}=<code>{html.escape(str(sweep_attrs[key]))}</code>"
        for key, label in (("gift_eval_datasets", "datasets"), ("gift_eval_terms", "terms"))
        if key in sweep_attrs
    ]
    sweep_note = f"<p class='context'>Sweep: {', '.join(sweep_bits)}.</p>" if sweep_bits else ""

    comparable = aggregate.get("comparable", {}) if isinstance(aggregate, Mapping) else {}
    headline_rows = []
    for key, pretty in (
        ("geomean_crps_ratio", "geomean nCRPS ratio (SAE / clean)"),
        ("median_rel_delta_pct", "median relative degradation"),
        ("mean_rel_delta_pct", "mean relative degradation"),
    ):
        if key in comparable:
            suffix = "%" if key.endswith("pct") else ""
            headline_rows.append([pretty, f"{float(comparable[key]):.3f}{suffix}"])
    headline = html_table(headline_rows, headers=["metric", "value"]) if headline_rows else ""

    figures = ""
    # `config` and `rel_delta_pct` are columns every per-config row `gift_eval.runner` writes has.
    if {"config", "rel_delta_pct"} <= set(per_config.columns) and len(per_config):
        ordered = per_config.sort_values("rel_delta_pct")
        fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(ordered))))
        bars = ax.barh(ordered["config"].astype(str), ordered["rel_delta_pct"].astype(float), color=CLUSTER_COLORS[3])
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
        ax.margins(x=0.12)
        ax.set_xlabel("Relative nCRPS Degradation (%)")
        ax.set_title("Per-Config Forecasting Degradation")
        fig.tight_layout()
        figures = sink.embed(
            fig, "gift_eval_degradation", caption="How much SAE reconstruction worsens nCRPS per GIFT-Eval config."
        )

    per_config_table = dataframe_table(_curate_gift_eval_columns(per_config), max_rows=40)
    details = f"<details><summary>Per-config results ({len(per_config)} configs)</summary>{per_config_table}</details>"

    return (
        heading
        + "<p class='context'>Downstream cost of splicing the SAE into the model: forecasting nCRPS is measured "
        "clean vs SAE-reconstructed on the same pipeline; the relative delta is the degradation.</p>"
        + sweep_note
        + figures_block(figures)
        + headline
        + details
        + _warnings_html(sae_dir)
    )


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------


def build_report(sae_path: str | Path, out_dir: str | Path | None = None) -> Path:
    """Render ``report.html`` (+ ``supporting/`` figure PDFs) for the SAE at ``sae_path``; return the HTML path."""
    sae_path = Path(sae_path)
    analysis_path = resolve_analysis_path(sae_path)
    if not analysis_path.exists():
        raise FileNotFoundError(
            f"Missing {FEATURE_ANALYSIS_FILENAME} at {analysis_path}. Run 'zeitgeist features analyze' first."
        )
    sae_dir = sae_path if sae_path.is_dir() else analysis_path.parent
    out_dir = Path(out_dir) if out_dir is not None else sae_dir / "report"
    supporting = out_dir / "supporting"
    sink = FigureSink(supporting)

    apply_plot_theme()
    frame = load_feature_properties(sae_path)
    groups = read_latent_groups(sae_dir, d_sae=len(frame))
    summary = summarize_latents(frame, sae_path)
    # Loaded once and shared by the embedding figure, the whole-SAE duplication figure and the
    # latent-groups section, whose cosine pass it also computes only once (see FrequentDecoder).
    decoder = load_frequent_decoder(sae_dir, frame, groups)
    provenance = read_root_provenance(sae_path)
    timings = read_timings(sae_path)
    # Both cfg.json files, read once: the inference export's own (d_in/d_sae/metadata) and the
    # TRAINING one a directory up, the only place k/matryoshka_widths survive (see latent_groups).
    try:
        cfg = load_sae_cfg_json(sae_dir)
    except FileNotFoundError:
        cfg = {}
    training_cfg = load_training_cfg(sae_dir, default={})
    seed = 42

    page = Page()

    def add(
        section_id: str, title: str, body: str, *, stage: str | tuple[str, ...] | None = None, optional: bool = False
    ) -> None:
        if not body and optional:
            body = f"<p class='context optional-missing'>{_optional_note(section_id)}</p>"
            page.add(section_id, title, body, badge="optional · not run")
            return
        page.add(section_id, title, body, badge=_stage_badge(timings, stage) if stage else "")

    # Reconstruction & sparsity (SAE core metrics + folded-in GIFT-Eval), first section, followed
    # immediately by Frequency (per-latent dead/rare/common/dense classification) — both come from
    # build-index, split into two sections rather than the one merged section this used to be.
    # Frequency has exactly one definition now (the count-vs-threshold verdict in
    # `zeitgeist.frequency`), so there is no dead count to thread between the two sections any more.
    metrics = _load_core_metrics(sae_dir)
    reconstruction_body = _reconstruction_html(metrics, sae_dir, sink, timings, cfg.get("d_sae"))
    add("reconstruction", "Reconstruction & sparsity", reconstruction_body, stage="build-index")
    add("firing", "Frequency", _firing_html(frame, sae_path, sink), stage="build-index")

    # Latent groups: only for a Matryoshka/T-SAE checkpoint (`groups is None` for a flat one, e.g.
    # BatchTopK), right after Frequency -- everything it reports (frequency class, mono/duo/poly,
    # locality scope, near-duplication, persistence) is a per-group slice of sections already
    # rendered above and below it. `summary` is the same whole-SAE LatentSummary those sections
    # use, and `decoder` the same already-loaded decoder, so neither can drift or reload here.
    if groups is not None:
        add(
            "latent-groups",
            "Latent groups",
            latent_groups_section(sae_dir, frame, groups, summary, sink, metrics, decoder),
            stage=("build-index", "measure-locality", "measure-geometricity"),
        )

    # Embedding-space overview
    figs = ""
    for html_fig in (
        _raw_activation_figure(sae_dir, seed=seed, sink=sink),
        _feature_direction_figure(decoder, frame, seed=seed, sink=sink),
    ):
        if html_fig:
            figs += html_fig
    duplication_fig = _feature_duplication_figure(decoder, sink)
    if figs or duplication_fig:
        d_in = cfg.get("d_in")
        space = f"{d_in}-d " if d_in else ""
        body = (
            f"<p class='context'>Two views of the {space}{html.escape(_model_label(cfg, provenance))} "
            "block-embedding space this SAE decomposes: a subsample of the raw token activations and the "
            "learned feature directions (each latent is one direction). Each is projected to 2D three "
            "ways — PCA, t-SNE, UMAP.</p>" + figures_block_stacked(figs)
        )
        if duplication_fig:
            body += _FEATURE_DUPLICATION_NOTE + figures_block(duplication_fig)
        add("embedding", "Embedding-space overview", body)

    # Locality
    if group_exists(sae_dir, "locality") or "scope_label" in frame:
        add(
            "locality",
            "Locality",
            "<p class='context'>The smallest preserved neighborhood (hop) around a latent's activating patch that still "
            "makes it fire — small hops mean a locally-defined feature, 'nonlocal' a global one.</p>"
            + _locality_recipe_note(sae_dir)
            + figures_block(_locality_figures(sae_dir, frame, summary, sink)),
            stage="measure-locality",
        )

    # Geometricity: geometricity (intrinsic) + captions (opt-in), merged into one section since
    # captions are just names for the same shape clusters geometricity already found.
    if "geometricity_status" in frame:
        geo_figs, geo_lists = _geometricity_section(frame, summary, sink, sae_dir)
        body = (
            "<p class='context'>How many distinct activating-patch shapes a latent responds to: <b>mono</b> (one "
            "dominant shape), <b>duo</b> (two), or <b>poly</b> — and, where captioning ran, the LLM-written name "
            "for each shape cluster. Per-latent detail (which cluster, its share, its caption) is in the feature "
            "browser below; the full caption record is under <code>exploration/feature_captions/</code>.</p>"
            + figures_block(geo_figs)
            + geo_lists
        )
        body += "<h3>Captioning</h3>"
        if "caption_status" in frame:
            body += figures_block(_caption_figures(frame, sink))
        else:
            body += f"<p class='context optional-missing'>{_optional_note('captions')}</p>"
        add("geometricity", "Geometricity", body, stage=("measure-geometricity", "caption-features"))

    # Feature browser: the per-latent drill-down behind the aggregates above. Skipped outright
    # (no placeholder) when geometricity never ran — the aggregates already say so.
    browser = build_shape_browser(sae_dir, frame, groups=groups)
    extra_style, extra_script = "", ""
    if browser is not None:
        extra_style, browser_body, extra_script = browser
        add(
            "browser",
            "Feature browser",
            "<p class='context'>Per-latent drill-down: pick a latent to see every activating-patch shape cluster "
            "it responds to, its share of the latent's firing, and the LLM caption written for it — plus, where "
            "input maximization ran, the optimized input overlaid on the same axes.</p>" + browser_body,
        )

    # Position Affinity
    if group_exists(sae_dir, "positional") or "position_class" in frame:
        add(
            "positional",
            "Position Affinity",
            "<p class='context'>Where in the series each latent concentrates its firing, and how tightly.</p>"
            + figures_block(_positional_figures(sae_dir, frame, sink)),
            stage="positional",
        )

    # Input maximization (opt-in stage; section still rendered when absent)
    input_max_body = _input_max_section(sae_dir, frame, sink) if group_exists(sae_dir, INPUT_MAX_GROUP) else ""
    add("input-max", "Input maximization", input_max_body, stage="input-max", optional=True)

    # Compute cost
    if timings:
        add("compute", "Compute cost", _compute_cost_html(sae_dir, timings, sink))

    # Run configuration
    add("config", "Run configuration", _config_html(sae_dir, provenance, training_cfg))

    # Debug: where the numbers behind this report live. The report copies no table — every one is
    # read straight out of the artifact that owns it, so there is no second copy to go stale, and
    # `zeitgeist features dump` is how you read one without HDF5. A row is listed only when the thing it
    # names is actually on disk, so the table never points at a file that is not there.
    add("debug", "Debug", _debug_html(sae_dir, out_dir))

    # The header goes first but is built last so it can use the already-loaded frame/provenance.
    header = _header_html(sae_dir, provenance, frame, groups, cfg, training_cfg, page.generated)
    document = page.render(header, extra_style=extra_style, extra_script=extra_script)

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.html"
    report_path.write_text(document, encoding="utf-8")
    logger.info("Wrote report to %s (figure PDFs in %s)", report_path, supporting)
    return report_path


def _fmt_maybe_int(value: object) -> str | None:
    """``value`` as a bare int when it's numerically integral (training cfg's ``k`` is stored as a
    float, e.g. ``4.0``, so the header would otherwise always show "4.0"), else its plain string.
    """
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)
    return str(int(number)) if math.isfinite(number) and number.is_integer() else str(value)


def _model_label(cfg: Mapping[str, object], provenance: Mapping[str, object]) -> str:
    """Which foundation model this SAE reads, for the report's prose.

    The SAE's own ``cfg.json`` metadata (``cfg``) is the source of truth; the analysis file's root
    ``model_name`` attr is the fallback for a report rendered next to an analysis file whose
    checkpoint has moved.
    """
    metadata = cfg.get("metadata")
    name = (metadata or {}).get("model_name") if isinstance(metadata, dict) else None
    return str(name or provenance.get("model_name") or "the model")


def _header_html(
    sae_dir: Path,
    provenance: Mapping[str, object],
    frame: pd.DataFrame,
    groups: LatentGroups | None,
    cfg: Mapping[str, object],
    training_cfg: Mapping[str, object],
    generated: str,
) -> str:
    """The page header: the SAE's identity table. ``cfg``/``training_cfg`` are the inference and
    training ``cfg.json`` contents ``build_report`` read once; ``generated`` is the page's timestamp."""
    d_in = cfg.get("d_in")
    d_sae = cfg.get("d_sae", len(frame))
    identity: dict[str, object] = {
        "SAE": sae_dir.parent.parent.name if sae_dir.name == "inference" else sae_dir.name,
        "block": provenance.get("activation_key"),
        # Which activation corpus (or weighted mixture) this file's every group was scanned
        # against -- the "probing dataset" -- read straight off the corpus's own root attrs at
        # build-index time (see zeitgeist.io.feature_analysis.set_root_provenance). Absent only
        # for a report rendered from an analysis file that predates this attr.
        "probing data": provenance.get("probing_data"),
        "model": (cfg.get("metadata") or {}).get("model_name") if isinstance(cfg.get("metadata"), dict) else None,
        # The INFERENCE cfg's own "architecture" is not trustworthy -- sae-lens rewrites it to
        # "jumprelu" on every checkpoint (see zeitgeist.features.latent_groups); true_architecture() reads
        # the training cfg one directory up instead, falling back to the inference value only when
        # no training cfg exists at all.
        "architecture": true_architecture(sae_dir),
        "k": _fmt_maybe_int(training_cfg.get("k")),
        "d_in": d_in,
        "d_sae": d_sae,
        "expansion": f"{d_sae / d_in:.0f}x" if d_in else None,
    }
    if groups is not None:
        identity["groups"] = f"{groups.n_groups} groups: {'/'.join(str(size) for size in groups.sizes)}"
    return (
        f"<h1>Feature analysis report</h1><p class='sub'>{html.escape(str(identity['SAE']))} · generated {generated}</p>"
        f"{kv_table(identity)}"
    )


def _frequency_summary(frame: pd.DataFrame, attrs: Mapping[str, object]) -> str:
    """Prose + KV table for per-latent frequency classification.

    Four classes, derived by :func:`zeitgeist.io.load_feature_properties` from the stored firing
    count and its denominators: ``dead`` (never fired), ``rare`` (fired, below
    :data:`zeitgeist.frequency.COMMON_MIN_FIRING_RATE`), ``common`` (at or above it, at most once
    per series on average) and ``dense`` (more than once per series on average -- see
    :func:`zeitgeist.frequency.dense_rate_threshold`). Alongside the class counts, this renders the
    measurement's own provenance -- the denominators and the expected count (and its Poisson
    relative SE) a latent sitting exactly on the common threshold would show -- so a reader can
    judge whether the measurement resolves the cut it is making rather than trusting the verdict
    blind.
    """
    if "frequency_class" not in frame:
        return "<p class='context'>Per-latent firing statistics.</p>"
    n = len(frame)
    class_counts = frame["frequency_class"].value_counts()
    counts = {cls: int(class_counts.get(cls, 0)) for cls in FREQUENCY_CLASSES}
    tokens = int(attrs.get("firing_denominator_tokens", 0) or 0)
    series = int(attrs.get("firing_denominator_series", 0) or 0)
    source = str(attrs.get("firing_count_source", "") or "")
    expected = expected_count_at(tokens) if tokens else 0.0
    expected_se = f"{100 * relative_se(expected):.0f}%"
    dense_threshold = dense_rate_threshold(tokens, series)
    stats: dict[str, object] = {
        "latents": n,
        "dead": counts["dead"],
        "rare": counts["rare"],
        "common": counts["common"],
        "dense": counts["dense"],
        "common threshold": f"≥ {COMMON_MIN_FIRING_RATE:g} (1 firing per {round(1 / COMMON_MIN_FIRING_RATE):,} tokens)",
        "dense threshold": (
            f"> 1 firing per series (rate > {dense_threshold:.2e})"
            if dense_threshold
            else "n/a (no series denominator)"
        ),
        "denominator": f"{tokens:,} tokens over {series:,} series",
        "expected count at common threshold": (
            f"{expected:.1f} (±{expected_se} Poisson relative SE)" if tokens else "n/a"
        ),
    }
    note = ""
    if source == "activation_mask":
        note = (
            "<p class='note'>Firing counts were recovered from the stored 10% firing bitmap rather than a full "
            "corpus scan, so rates near the common threshold carry roughly that much sampling noise. A full "
            "<code>build-index --force</code> re-scan makes them exact.</p>"
        )
    return "<p class='context'>How many latents ever fire, and how often.</p>" + kv_table(stats) + note


def _config_html(sae_dir: Path, provenance: Mapping[str, object], training_cfg: Mapping[str, object]) -> str:
    """ "Run configuration": every hyperparameter each stage actually ran with.

    Grouped under the same five names as the paper (and the sections above): Frequency, Position
    Affinity, Locality, Geometricity, Captioning -- each stage's own persisted attrs are the single
    source of truth here, so a knob shown in this section can never drift from the one that ran.
    """
    provenance_block = {k: v for k, v in provenance.items() if k != "schema_version"}
    stored_commit = provenance.get("git_commit")
    rendered_commit = git_revision()
    # A stored git_commit (if any) is already in provenance_block above, straight from the root
    # attrs. Only add a second row when there's something to say: no commit was ever stamped, or
    # the code rendering this report has moved on since the run that produced the data — either
    # way, showing the render-time commit rather than silently overwriting the stored one.
    if rendered_commit is not None and rendered_commit != stored_commit:
        provenance_block["git_commit (report render)"] = rendered_commit

    firing_denominators = {
        k: v
        for k, v in read_properties_attrs(sae_dir).items()
        if k in (FIRING_TOKENS_ATTR, FIRING_SERIES_ATTR, FIRING_SOURCE_ATTR)
    }
    captions_attrs = {k: v for k, v in read_group_attrs(sae_dir, "captions").items() if k != "usage_json"}

    # Each entry is (section title, [(subtitle, attrs), ...]); an empty subtitle renders no
    # sub-heading. Splitting a section into subsections (rather than merging their attrs into one
    # dict) keeps e.g. "seed", which several stages record independently, from colliding.
    sections: list[tuple[str, list[tuple[str, Mapping[str, object]]]]] = [
        ("provenance", [("", provenance_block)]),
        # The training cfg.json one directory up -- the inference export's own cfg.json (which
        # `_caption_stage_*` checkpoints don't even have a training cfg one level above at all,
        # e.g. a captioning-only stage export) can't be trusted for `architecture`/`k`/
        # `matryoshka_widths`; see the note below and zeitgeist.features.latent_groups's module docstring.
        ("training config", [("", training_cfg)]),
        (
            "Frequency",
            [
                ("firing index", read_group_attrs(sae_dir, FIRING_GROUP)),
                ("activation mask", read_group_attrs(sae_dir, MASK_GROUP)),
                ("firing counts", firing_denominators),
                (
                    "frequency",
                    {"common_min_firing_rate (applied at render, not a stored knob)": COMMON_MIN_FIRING_RATE},
                ),
            ],
        ),
        ("Position Affinity", [("", read_group_attrs(sae_dir, "positional"))]),
        ("Locality", [("", {k: v for k, v in read_group_attrs(sae_dir, "locality").items() if k != "scope_labels"})]),
        ("Geometricity", [("", read_group_attrs(sae_dir, PATCH_CLUSTERS_GROUP))]),
        ("Captioning", [("", captions_attrs)]),
    ]
    blocks = ""
    for name, subsections in sections:
        non_empty = [(sub, attrs) for sub, attrs in subsections if attrs]
        if not non_empty:
            continue
        body = "".join((f"<h4>{html.escape(sub)}</h4>" if sub else "") + kv_table(attrs) for sub, attrs in non_empty)
        blocks += f"<div><h3>{html.escape(name)}</h3>{body}</div>"
    return (
        "<p class='context'>The exact inputs and parameters this analysis ran with.</p>"
        "<p class='note'>The inference export rewrites <code>architecture</code> to <code>jumprelu</code> and "
        "drops <code>k</code>/<code>matryoshka_widths</code> entirely, so the training cfg one directory up "
        "(<b>training config</b> below, when present) is the source of truth -- the <code>sae_architecture</code> "
        "row inside <b>provenance</b> above is therefore <code>jumprelu</code> on every file on disk.</p>"
        "<div class='config-grid'>" + blocks + "</div>"
    )


def _compute_cost_html(sae_dir: Path, timings: Mapping[str, dict], sink: FigureSink) -> str:
    """What each stage cost to produce its artifact, whenever that cost was actually paid.

    A stage that reused an existing artifact contributed nothing to *this* run, but the artifact
    was not free — so a stage that carries a real measurement from an earlier run keeps showing
    it, dated, rather than being reset to 0s. Only a stage reused with no measurement on record
    at all falls back to "reused"; the ``measured`` column is what separates the two.
    """
    rows = []
    for stage, record in timings.items():
        seconds = float(record.get("seconds", 0.0))
        reused = bool((record.get("extra") or {}).get("skipped"))
        measured = str(record.get("at", ""))[:10] or "—"
        if reused:
            rows.append([stage, "reused (never measured)", "—", 0.0])
        else:
            rows.append([stage, fmt_duration(seconds), measured, seconds])
    rows.sort(key=lambda r: r[3], reverse=True)
    table = html_table([r[:3] for r in rows], headers=["stage", "compute time", "measured"])

    figure = ""
    charted = [r for r in rows if r[3] > 0]
    if charted:
        fig, ax = plt.subplots(figsize=(7, max(3, 0.45 * len(charted))))
        bars = ax.barh([r[0] for r in charted][::-1], [r[3] for r in charted][::-1], color=CLUSTER_COLORS[0])
        ax.bar_label(bars, labels=[fmt_duration(r[3]) for r in charted][::-1], padding=2, fontsize=8)
        ax.margins(x=0.15)
        ax.set_xlabel("Seconds")
        ax.set_title("Compute Cost per Stage")
        fig.tight_layout()
        figure = sink.embed(
            fig, "compute_cost", caption="Wall-clock time each pipeline stage took to produce its results."
        )

    unmeasured = [r[0] for r in rows if r[3] == 0.0]
    note = (
        f"<p class='note'>Reused with no timing on record: {', '.join(unmeasured)}. "
        "Their artifacts predate this file's timing records, so what they cost is not known.</p>"
        if unmeasured
        else ""
    )
    return (
        "<p class='context'>What each stage cost to produce its results. A stage that reused an existing "
        "artifact keeps the measurement from the run that built it — see the <code>measured</code> date.</p>"
        + figures_block(figure)
        + note
        + table
        + _llm_cost_html(sae_dir)
    )


def _llm_cost_html(sae_dir: Path) -> str:
    """The money side of the bill: tokens and dollars the LLM captioning pass spent."""
    usage = read_caption_usage(sae_dir)
    if not usage:
        return ""
    rows, totals = [], {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "usd": 0.0}
    priced = True
    for label, record in sorted(usage.items()):
        dollars = record.get("estimated_usd")
        rows.append(
            [
                label,
                f"{int(record.get('input_tokens', 0)):,}",
                f"{int(record.get('output_tokens', 0)):,}",
                f"{int(record.get('total_tokens', 0)):,}",
                f"${float(dollars):.4f}" if dollars is not None else "n/a",
            ]
        )
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            totals[key] += int(record.get(key, 0))
        if dollars is None:
            priced = False
        else:
            totals["usd"] += float(dollars)
    if len(rows) > 1:  # with a single model the row *is* the total
        rows.append(
            [
                "total",
                f"{totals['input_tokens']:,}",
                f"{totals['output_tokens']:,}",
                f"{totals['total_tokens']:,}",
                f"${totals['usd']:.4f}" if priced else "n/a",
            ]
        )
    return (
        "<p class='context'>What the LLM captioning pass billed. Dollars are an estimate at "
        "standard list prices (see <code>PRICES_USD_PER_MTOK</code> in "
        "<code>zeitgeist/features/captioning.py</code>), charging cached prompt tokens at the "
        "cached rate but ignoring any account-specific discount or batch tier; "
        "<code>n/a</code> means the model is not in that table. Input tokens include cached "
        "ones, output tokens include reasoning tokens.</p>"
        + html_table(rows, headers=["model (effort)", "input tokens", "output tokens", "total tokens", "est. dollars"])
    )


def _stage_badge(timings: Mapping[str, dict], stage: str | tuple[str, ...] | None) -> str:
    """The section badge for one stage, or several joined with " · " (e.g. a section covering
    both ``measure-geometricity`` and ``caption-features``).

    A single stage with no timing record renders silently (``""``) — as before, since that only
    means the timing was never captured, not that the stage didn't run. A *missing* stage inside
    a multi-stage tuple is different: there the section itself is otherwise showing real content,
    so a covered stage with no record at all is called out as "not run" rather than left silent.
    """
    if not stage:
        return ""
    if isinstance(stage, str):
        return _one_stage_badge(timings, stage)
    return " · ".join(_one_stage_badge(timings, s) or f"{s}: not run" for s in stage)


def _one_stage_badge(timings: Mapping[str, dict], stage: str) -> str:
    record = timings.get(stage)
    if not record:
        return ""
    extra = record.get("extra") or {}
    if extra.get("skipped"):
        return "reused"
    badge = fmt_duration(float(record.get("seconds", 0.0)))
    devices = extra.get("devices")
    if devices:
        badge += f" · {devices}"
    return badge


def _warnings_html(sae_dir: Path) -> str:
    attrs = read_group_attrs(sae_dir, "gift_eval")
    raw = attrs.get("warnings_json")
    if not raw:
        return ""
    try:
        warnings = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return ""
    if not warnings:
        return ""
    items = "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings)
    return f"<p class='note'><b>Warnings:</b></p><ul class='note'>{items}</ul>"


def _load_core_metrics(sae_dir: Path):
    from zeitgeist.saes.evaluation import load_core_metrics_json

    try:
        return load_core_metrics_json(sae_dir)
    except (FileNotFoundError, ValueError) as exc:
        # Missing or stale: skip the reconstruction section rather than failing the whole report.
        logger.warning("No usable SAE core metrics for the report (%s).", exc)
        return None


def _debug_html(sae_dir: Path, out_dir: Path) -> str:
    """The Debug section: a pointer to every artifact behind this report, and how to read it.

    Nothing is exported here. The report used to mirror ``/properties``, locality, patch
    clusters, captions, GIFT-Eval, positional profiles and input-max patches into
    ``supporting/`` as CSV/JSON; each was a second copy of a table that already lived in
    ``feature_analysis.h5`` (or ``exploration/``), and each went stale the moment a stage re-ran
    without the report. ``zeitgeist features dump <group> --sae-path <SAE>`` prints any of them on
    demand from the source of truth instead — see :mod:`zeitgeist.cli.features.dump`. The figure PDFs
    stay: they are rendered here, so they are the one output no artifact already holds.

    Rows are filtered by what exists, so the table never names a file that is not there.
    """
    candidates = [
        (
            sae_dir / FEATURE_ANALYSIS_FILENAME,
            "feature_analysis.h5",
            "every table in this report; read it with 'zeitgeist features dump <group>'",
        ),
        # The glob, not the directory: FigureSink creates `supporting/` up front, so an empty one
        # would otherwise put a row in the table for PDFs that were never rendered.
        (
            next((out_dir / "supporting").glob("*.pdf"), out_dir / "supporting" / "none.pdf"),
            "report/supporting/*.pdf",
            "standalone lossless vector copies of every figure above",
        ),
        (sae_dir / "sae_core_metrics.json", "sae_core_metrics.json", "SAE reconstruction / sparsity metrics"),
        (
            sae_dir / "exploration" / "feature_captions",
            "exploration/feature_captions/",
            "full per-feature caption records + LLM prompt logs",
        ),
        (
            sae_dir / "exploration" / "input_maximization",
            "exploration/input_maximization/",
            "full per-feature optimization plots + config",
        ),
    ]
    rows = [[name, contents] for path, name, contents in candidates if path.exists()]
    return (
        "<p class='context'>This report copies no data: every table it draws is read straight out of "
        "<code>feature_analysis.h5</code>. To read one without HDF5, dump it as CSV or JSON with "
        "<code>uv run zeitgeist features dump &lt;group&gt; --sae-path &lt;SAE&gt;</code> "
        "(<code>zeitgeist features dump --help</code> lists the groups). The rows below say where each artifact "
        "this report drew on already lives.</p>" + html_table(rows, headers=["file", "contents"])
    )
