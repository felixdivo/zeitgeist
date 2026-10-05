"""Feature intervention: force one SAE feature high on the latest context token and compare forecasts.

:func:`run_feature_intervention` forecasts a GIFT-Eval-style test set twice -- with the SAE
spliced in unchanged (:class:`~zeitgeist.saes.capture.SAEReconstructionHook`) and with one latent
additionally clamped (:class:`SAEFeatureInterventionHook`) -- ranks series by how much the CRPS
moved (:func:`select_largest_crps_changes`), and plots the biggest movers side by side
(:func:`plot_comparison`, built on :func:`plot_quantile_forecasts`).
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sae_lens import SAE

from zeitgeist.gift_eval.forecasting import (
    evaluate_quantile_forecasts,
    generate_forecasts,
    load_data,
    setup_model,
)
from zeitgeist.models import ModelAdapter
from zeitgeist.report_html import CLUSTER_COLORS, apply_plot_theme
from zeitgeist.saes.capture import SAEReconstructionHook

logger = logging.getLogger("feature_intervention_forecasts")

DEFAULT_INTERVALS = ((0.1, 0.9), (0.2, 0.8), (0.3, 0.7), (0.4, 0.6))


@dataclass
class InterventionConfig:
    sae_path: Path
    model_device: str
    sae_device: str
    data_path: Path
    offset: int
    prediction_length: int
    batch_size: int
    num_plots: int
    min_metric_delta: float
    feature_id: int
    feature_value: float
    output_path: Path


class TestDataSlice:
    """List-backed view with the TestData fields used by GluonTS evaluation."""

    def __init__(self, instances: list):
        self.instances = instances

    def __iter__(self):
        return iter(self.instances)

    def __len__(self):
        return len(self.instances)

    @property
    def input(self):
        return (instance[0] for instance in self.instances)

    @property
    def label(self):
        return (instance[1] for instance in self.instances)


class SAEFeatureInterventionHook(SAEReconstructionHook):
    """Reconstruction hook that additionally forces one feature high before decoding."""

    def __init__(
        self,
        adapter: ModelAdapter,
        activation_key: str,
        sae: SAE,
        intervention_id: int,
        intervention_value: float,
        n_special: int = 0,
    ):
        super().__init__(adapter, activation_key, sae, n_special=n_special)
        self.intervention_id = int(intervention_id)
        self.intervention_value = float(intervention_value)

    def _transform_features(
        self,
        feature_acts: torch.Tensor,
        *,
        reconstruct_mask: torch.Tensor,
        batch: int,
        tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        # The feature is forced high on the latest context patch of each series only --
        # every other position is reconstructed from its own unmodified activations.
        mask_2d = reconstruct_mask.reshape(batch, tokens)
        has_context = mask_2d.any(dim=1)
        last_context = (tokens - 1) - mask_2d.flip(dims=[1]).float().argmax(dim=1)
        latest_2d = torch.zeros_like(mask_2d)
        latest_2d[torch.arange(batch, device=device)[has_context], last_context[has_context]] = True
        clamp_rows = latest_2d.reshape(-1)[reconstruct_mask]

        feature_acts[clamp_rows.to(feature_acts.device), self.intervention_id] = self.intervention_value
        return feature_acts


def select_largest_crps_changes(
    baseline_df: pd.DataFrame,
    intervention_df: pd.DataFrame,
    *,
    num_plots: int,
    min_metric_delta: float,
) -> pd.DataFrame:
    crps_col = "mean_weighted_sum_quantile_loss"
    scores = pd.DataFrame(
        {
            "series_index": np.arange(len(baseline_df), dtype=np.int64),
            "baseline_CRPS": baseline_df[crps_col].to_numpy(),
            "intervention_CRPS": intervention_df[crps_col].to_numpy(),
        }
    )
    scores["delta_CRPS"] = scores["intervention_CRPS"] - scores["baseline_CRPS"]
    scores["abs_delta_CRPS"] = scores["delta_CRPS"].abs()
    scores = scores.sort_values("abs_delta_CRPS", ascending=False).reset_index(drop=True)

    return scores[scores["abs_delta_CRPS"] >= min_metric_delta].head(num_plots)


def _target_array(entry: dict[str, Any]) -> np.ndarray:
    target = np.asarray(entry["target"], dtype=np.float32)
    if target.ndim > 1:
        target = np.squeeze(target)
    if target.ndim != 1:
        raise ValueError(f"Expected a univariate target, got shape {target.shape}.")
    return target


def _split_test_instance(instance: Any) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(instance, tuple) and len(instance) == 2:
        context_entry, label_entry = instance
        return _target_array(context_entry), _target_array(label_entry)
    if isinstance(instance, dict):
        return _target_array(instance), None
    raise TypeError(
        "Expected each test data item to be a GluonTS (input, label) pair "
        f"or a data entry dict, got {type(instance)!r}."
    )


def _as_axes_array(axes) -> np.ndarray:
    return np.asarray(axes, dtype=object).reshape(-1)


def plot_quantile_forecasts(
    test_data: Iterable,
    quantile_forecasts: Sequence,
    *,
    max_plots: int = 12,
    intervals: Sequence[tuple[float, float]] = DEFAULT_INTERVALS,
    median_quantile: float = 0.5,
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
    context_color: str = "0.25",
    truth_color: str = "black",
    forecast_color: str = CLUSTER_COLORS[0],
):
    """Plot held-out targets together with quantile forecasts.

    Parameters
    ----------
    test_data
        GluonTS test data, such as the ``TestData`` returned by
        ``zeitgeist.gift_eval.forecasting.load_data``. Items may be ``(input, label)``
        pairs or plain data-entry dictionaries.
    quantile_forecasts
        Forecasts returned by ``zeitgeist.gift_eval.forecasting.generate_forecasts``.
        Each item is expected to implement ``quantile(level)``.
    max_plots
        Maximum number of series to draw.
    intervals
        Quantile intervals to shade. Wider intervals should come first.
    median_quantile
        Quantile level used as the forecast line.

    Returns
    -------
    tuple
        ``(fig, axes)`` from Matplotlib.
    """
    import matplotlib.pyplot as plt

    apply_plot_theme()

    if max_plots < 1:
        raise ValueError("max_plots must be at least 1.")
    if ncols < 1:
        raise ValueError("ncols must be at least 1.")

    plot_items = []
    for idx, (instance, forecast) in enumerate(zip(test_data, quantile_forecasts, strict=False)):
        if idx >= max_plots:
            break
        context, future = _split_test_instance(instance)
        plot_items.append((idx, context, future, forecast))

    if not plot_items:
        raise ValueError("No test-data/forecast pairs were provided.")

    nplots = len(plot_items)
    ncols = min(ncols, nplots)
    nrows = int(np.ceil(nplots / ncols))
    if figsize is None:
        figsize = (6.0 * ncols, 3.2 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, sharex=False)
    flat_axes = _as_axes_array(axes)

    for ax, (idx, context, future, forecast) in zip(flat_axes[:nplots], plot_items, strict=True):
        prediction_length = int(getattr(forecast, "prediction_length", len(forecast.quantile(median_quantile))))
        context_x = np.arange(-len(context), 0)
        forecast_x = np.arange(prediction_length)

        ax.plot(context_x, context, color=context_color, linewidth=1.2, label="Context")

        if future is not None:
            future = future[:prediction_length]
            ax.plot(
                forecast_x[: len(future)],
                future,
                color=truth_color,
                linewidth=1.4,
                label="Ground Truth",
            )

        sorted_intervals = sorted(intervals, key=lambda pair: pair[1] - pair[0], reverse=True)
        for band_idx, (lower_q, upper_q) in enumerate(sorted_intervals):
            lower = np.asarray(forecast.quantile(lower_q), dtype=np.float32)
            upper = np.asarray(forecast.quantile(upper_q), dtype=np.float32)
            alpha = max(0.08, 0.24 - band_idx * 0.04)
            ax.fill_between(
                forecast_x,
                lower,
                upper,
                color=forecast_color,
                alpha=alpha,
                linewidth=0,
                label=rf"$q_{{{lower_q:g}}}$—$q_{{{upper_q:g}}}$" if band_idx == 0 else None,
            )

        median = np.asarray(forecast.quantile(median_quantile), dtype=np.float32)
        ax.plot(
            forecast_x,
            median,
            color=forecast_color,
            linewidth=1.6,
            label=rf"$q_{{{median_quantile:g}}}$",
        )

        ax.axvline(0, color="0.55", linewidth=0.8, linestyle="--")
        ax.set_title(f"Series {idx}")
        ax.set_xlabel("Steps From Forecast Start")
        ax.grid(alpha=0.22, linewidth=0.6)
        ax.legend(loc="best", fontsize=8)

    for ax in flat_axes[nplots:]:
        ax.axis("off")

    fig.tight_layout()
    return fig, axes


def plot_comparison(cfg, selected_test_instances, selected_forecasts, selected_indices, selected_sae_forecasts):
    """Write the baseline and the intervened forecasts' PDFs to ``cfg.output_path``.

    Each figure is closed once saved -- like every helper here that renders straight to a file --
    so a run over many features never accumulates open figures.
    """
    import matplotlib.pyplot as plt

    for stem, forecasts in (
        ("baseline_top_crps_change_forecasts", selected_forecasts),
        ("intervention_top_crps_change_forecasts", selected_sae_forecasts),
    ):
        fig, _ = plot_quantile_forecasts(selected_test_instances, forecasts, max_plots=len(selected_indices))
        fig.savefig(cfg.output_path / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)


def run_feature_intervention(cfg: InterventionConfig) -> None:
    """Forecast with and without the clamp, then write the CRPS-change CSV and comparison PDFs to ``cfg.output_path``."""
    model_setup = setup_model(
        sae_path=cfg.sae_path,
        model_device=cfg.model_device,
        sae_device=cfg.sae_device,
    )
    logger.info(
        "Loaded %s with SAE %s (%s -> %s dims) on %s",
        model_setup.model_name,
        model_setup.sae_path,
        model_setup.d_in,
        model_setup.d_sae,
        model_setup.model_device,
    )

    test_data = load_data(
        cfg.data_path,
        offset=cfg.offset,
        prediction_length=cfg.prediction_length,
    )
    test_instances = list(test_data)
    test_data_slice = TestDataSlice(test_instances)

    forecasts, sae_forecasts = generate_forecasts(
        test_data_slice,
        model_setup,
        prediction_length=cfg.prediction_length,
        batch_size=cfg.batch_size,
        hook_factory=partial(
            SAEFeatureInterventionHook,
            intervention_id=cfg.feature_id,
            intervention_value=cfg.feature_value,
        ),
    )
    baseline_df = evaluate_quantile_forecasts(forecasts=forecasts, test_data=test_data_slice, axis=1)
    sae_df = evaluate_quantile_forecasts(forecasts=sae_forecasts, test_data=test_data_slice, axis=1)

    selected_scores = select_largest_crps_changes(
        baseline_df,
        sae_df,
        num_plots=cfg.num_plots,
        min_metric_delta=cfg.min_metric_delta,
    )

    cfg.output_path.mkdir(parents=True, exist_ok=True)
    selected_scores.to_csv(cfg.output_path / "selected_crps_changes.csv", index=False)

    if selected_scores.empty:
        logger.warning("No series exceeded min_metric_delta=%s; no forecast plots were saved.", cfg.min_metric_delta)
        return

    selected_indices = selected_scores["series_index"].astype(int).to_list()
    selected_test_instances = [test_instances[idx] for idx in selected_indices]
    selected_forecasts = [forecasts[idx] for idx in selected_indices]
    selected_sae_forecasts = [sae_forecasts[idx] for idx in selected_indices]

    plot_comparison(
        cfg=cfg,
        selected_indices=selected_indices,
        selected_test_instances=selected_test_instances,
        selected_forecasts=selected_forecasts,
        selected_sae_forecasts=selected_sae_forecasts,
    )
