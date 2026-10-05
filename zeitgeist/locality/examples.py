"""Show what each locality perturbation actually does to a time series.

The locality verdict is a number per feature, which makes it easy to compare recipes and
hard to see what was done to the input to produce them. This module renders the inputs
themselves: for one firing example of a feature, the clean series and the series each
perturbation produces, with the preserved patch window shaded and the latent's resulting
activation annotated on every panel.

Reading these panels is the quickest way to see the two failure modes the study quantifies
-- a perturbation that visibly dwarfs the signal it is supposed to leave interpretable, and
a latent whose clean activation sits so close to its threshold that any disturbance ends
its firing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sae_lens import SAE

from zeitgeist.data import ActivationHDF5Store
from zeitgeist.io import FeatureFiringIndex
from zeitgeist.locality.measure import gather_firing_pairs, keep_patch_windows
from zeitgeist.locality.perturbation import perturbation_key, perturbation_pair_key
from zeitgeist.locality.study import FAMILY_COLORS, StudyResults, StudySpec, default_variant
from zeitgeist.models import ModelAdapter
from zeitgeist.report_html import FigureSink, apply_plot_theme, figures_block
from zeitgeist.saes.capture import run_signals_through_sae

logger = logging.getLogger("locality_examples")

CLEAN_COLOR = "#9a9a9a"
KEPT_COLOR = "#a8e6a3"


def build_example_gallery(
    *,
    adapter: ModelAdapter,
    sae: SAE,
    activation_store: ActivationHDF5Store,
    firing_index: FeatureFiringIndex,
    feature_ids: Sequence[int],
    spec: StudySpec,
    block_key: str,
    device: str,
    example_index: int = 0,
    batch_size: int = 64,
) -> list[tuple[Figure, str, str]]:
    """Render one figure per feature showing every perturbation applied to one example.

    Everything that decides *which* input a panel shows comes from ``spec``, the study's own
    -- the examples (``examples_per_feature`` under ``example_selection``, gathered exactly as
    :func:`zeitgeist.locality.study.run_study` gathers them), the preserved window (the study's
    smallest hop, the one its per-example rows are stored at) and the draw (``seed``) -- so the
    gallery has no knobs of its own that could illustrate something other than what was scored.

    Args:
        adapter: Loaded :class:`~zeitgeist.models.base.ModelAdapter`.
        sae: Inference SAE.
        activation_store: Corpus store opened with ``signal_key="model_input"``.
        firing_index: The SAE's firing index, for choosing firing examples.
        feature_ids: Latents to illustrate (one figure each).
        spec: The study the gallery illustrates; its perturbation variants are drawn
            (attribution variants have no perturbed input and are skipped).
        block_key: Activation capture key (e.g. ``"encoder_block_2"``).
        device: Torch device for the SAE forward pass.
        example_index: Which of the feature's *studied* examples to draw -- its position among
            that feature's pairs, the same ``example_index`` the measurement keys its draw by.
        batch_size: Signals per model forward pass.

    Returns:
        ``(figure, stem, caption)`` triples ready to hand to a report's figure sink.
    """
    apply_plot_theme()
    patch_size = adapter.patch_size
    num_hops = min(spec.hops)
    perturbation_variants = [variant for variant in spec.variants if variant.is_perturbation]
    if not perturbation_variants:
        return []

    pairs = gather_firing_pairs(
        activation_store, firing_index, feature_ids, spec.examples_per_feature, spec.example_selection
    )
    panels: list[dict] = []
    run_series: list[np.ndarray] = []
    run_feature_ids: list[int] = []
    run_firing_tokens: list[int] = []
    for feature_id in feature_ids:
        feature_pairs = np.flatnonzero(pairs.feature_ids == int(feature_id))
        if len(feature_pairs) <= example_index:
            logger.warning("Feature %s has no example %d; skipping", feature_id, example_index)
            continue
        pair = int(feature_pairs[example_index])
        signal = np.asarray(pairs.signals[pair], dtype=np.float32)
        firing_token = int(pairs.firing_tokens[pair])
        keep_patches = keep_patch_windows(np.array([firing_token]), firing_index.n_tokens, num_hops)[0]

        # The clean series is the first entry of each feature's block, so the panels can be
        # scored in one batched pass together with every perturbed copy.
        entries = [("clean", None, signal)]
        for variant in perturbation_variants:
            # Built and re-keyed exactly as the study's measurement does it -- the variant's
            # perturbation keyed per (seed, variant, hop), then reseed()-ed per (feature,
            # example), which also gives a mixture's components their own spawned streams --
            # so the panel shows the same draw the numbers beside it were scored on.
            seed_key = perturbation_key(spec.seed, variant.name, num_hops)
            perturbation = variant.build_perturbation(patch_size=patch_size, rng=np.random.default_rng(seed_key))
            perturbation.reseed(perturbation_pair_key(seed_key, int(feature_id), example_index))
            entries.append((variant.name, variant, perturbation(signal, keep_patches)))

        for _, _, series in entries:
            run_series.append(np.asarray(series, dtype=np.float32))
            run_feature_ids.append(int(feature_id))
            run_firing_tokens.append(firing_token)
        panels.append(
            {
                "feature_id": int(feature_id),
                "firing_token": firing_token,
                "keep_patches": keep_patches,
                "labels": [label for label, _, _ in entries],
                "variants": [variant for _, variant, _ in entries],
                "series": [np.asarray(series, dtype=np.float32) for _, _, series in entries],
            }
        )

    if not panels:
        return []

    acts, pre_acts = run_signals_through_sae(
        run_series,
        adapter=adapter,
        sae=sae,
        feature_ids=run_feature_ids,
        firing_tokens=run_firing_tokens,
        block_key=block_key,
        device=device,
        batch_size=batch_size,
        return_pre_acts=True,
    )

    figures: list[tuple[Figure, str, str]] = []
    cursor = 0
    for panel in panels:
        count = len(panel["series"])
        figures.append(
            _render_panel(panel, acts[cursor : cursor + count], pre_acts[cursor : cursor + count], patch_size, num_hops)
        )
        cursor += count
    return figures


def _render_panel(panel: dict, acts: np.ndarray, pre_acts: np.ndarray, patch_size: int, num_hops: int) -> tuple:
    """Draw one feature's clean series and every perturbed copy, stacked and x-aligned."""
    series_list = panel["series"]
    clean = series_list[0]
    clean_act = float(acts[0])
    n_rows = len(series_list)
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 1.5 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    keep_start = min(panel["keep_patches"]) * patch_size
    keep_end = (max(panel["keep_patches"]) + 1) * patch_size
    finite = np.isfinite(clean)
    x = np.arange(len(clean))

    for row, (ax, label, variant, series) in enumerate(
        zip(axes, panel["labels"], panel["variants"], series_list, strict=True)
    ):
        color = CLEAN_COLOR if variant is None else FAMILY_COLORS[variant.family]
        ax.axvspan(keep_start, keep_end, color=KEPT_COLOR, alpha=0.55, zorder=0)
        if row:  # overlay the clean series for reference on every perturbed panel
            ax.plot(x[finite], clean[finite], color=CLEAN_COLOR, lw=0.8, alpha=0.75, zorder=1)
        series_finite = np.isfinite(series)
        ax.plot(x[series_finite], series[series_finite], color=color, lw=0.9, zorder=2)

        activation, pre_activation = float(acts[row]), float(pre_acts[row])
        if row == 0:
            status = f"clean act {activation:.4f}"
        else:
            ratio = activation / clean_act if clean_act > 0 else float("nan")
            verdict = "fires" if activation > 0 else "silent"
            status = f"act {activation:.4f} ({verdict}, {ratio:.0%} of clean; pre-gate {pre_activation:+.4f})"
        ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
        ax.text(
            0.995,
            0.9,
            status,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color="#333",
        )
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Sample Index", fontsize=9)
    axes[0].set_title(
        f"Feature {panel['feature_id']} — Firing Patch {panel['firing_token']}, "
        f"{2 * num_hops + 1} Patch(es) Preserved (Shaded)",
        fontsize=10,
    )
    fig.subplots_adjust(hspace=0.12)

    caption = (
        f"Feature {panel['feature_id']}: the clean series (grey) and one draw of each perturbation, "
        f"with the preserved window shaded. Each panel reports the latent's activation on that input, "
        f"what fraction of its clean activation survived, and the pre-gate value — negative pre-gate "
        f"means the latent fell below its JumpReLU threshold rather than merely weakening."
    )
    return fig, f"example_feature_{panel['feature_id']}_hop{num_hops}", caption


def gallery_feature_ids(results: StudyResults, n_features: int) -> list[int]:
    """Pick features spanning the production variant's survival range.

    Showing only the features a recipe likes (or dislikes) would make the gallery an
    illustration of the conclusion; sampling evenly along the score puts a clearly-local, a
    borderline and a clearly-global feature side by side in the same figure set.
    """
    frame = results.features
    if frame.empty or n_features <= 0:
        return []
    baseline = default_variant().name
    subset = frame[frame["variant"] == baseline] if (frame["variant"] == baseline).any() else frame
    subset = subset[subset["hop"] == subset["hop"].min()]
    subset = subset[np.isfinite(subset["frac_still_fires"])]
    if subset.empty:
        subset = frame[frame["hop"] == frame["hop"].min()]
    ordered = subset.sort_values("frac_still_fires")["feature_id"].to_numpy()
    if not len(ordered):
        return []
    picks = np.unique(np.linspace(0, len(ordered) - 1, num=min(n_features, len(ordered))).round().astype(int))
    return [int(ordered[index]) for index in picks]


def gallery_section(
    results: StudyResults,
    *,
    adapter: ModelAdapter,
    sae: SAE,
    activation_store: ActivationHDF5Store,
    firing_index: FeatureFiringIndex,
    spec: StudySpec,
    block_key: str,
    device: str,
    out_dir: Path,
    n_features: int,
) -> list[tuple[str, str, str]]:
    """The example-series gallery as a ready-to-embed study-report section (``[]`` when empty).

    ``n_features`` features picked by :func:`gallery_feature_ids`; the figures go to
    ``out_dir/supporting``.
    """
    feature_ids = gallery_feature_ids(results, n_features)
    if not feature_ids:
        return []
    logger.info("Rendering example gallery for features %s", feature_ids)
    figures = build_example_gallery(
        adapter=adapter,
        sae=sae,
        activation_store=activation_store,
        firing_index=firing_index,
        feature_ids=feature_ids,
        # The gallery must illustrate the examples the numbers beside it were measured on, and
        # redraw the same perturbations every render -- so it reads all of that off the spec.
        spec=spec,
        block_key=block_key,
        device=device,
        batch_size=spec.attribution_batch_size,
    )
    if not figures:
        return []
    sink = FigureSink(out_dir / "supporting")
    body = "<p class='context'>What each perturbation actually does to the input. Features are sampled "
    body += "evenly along the production recipe's survival rate, so the set spans clearly-local to "
    body += "clearly-global. Grey is the clean series, the shaded band is the preserved window, and each "
    body += "panel reports the latent's resulting activation and its pre-gate value.</p>"
    # Vector, despite the density: these panels measured the same either way (3.06 MB of PNG
    # against 3.09 MB of SVG for five features), because the PNG cost is the panel *area*
    # rather than the path count. At equal bytes the scalable form wins. The agreement
    # heatmaps are the figures that genuinely shrink -- see _heatmap_figure.
    body += figures_block("".join(sink.embed(fig, stem, caption=caption) for fig, stem, caption in figures))
    return [("gallery", "Example perturbed series", body)]
