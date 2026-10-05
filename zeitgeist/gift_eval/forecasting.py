"""Forecasting with an SAE spliced in: model setup, the forecast pass, and scoring.

This is the machinery every "how much does the SAE cost the forecast?" question runs on — the
GIFT-Eval degradation runner (:mod:`zeitgeist.gift_eval.runner`) and the feature-intervention
study (:mod:`zeitgeist.features.intervention`) both drive the same two passes (once clean, once
with a reconstruction hook installed) over the same quantile levels, and score the results with
the same metrics. It is model-agnostic: which foundation model is loaded follows entirely from
the SAE checkpoint's own provenance, through :func:`zeitgeist.models.load_adapter`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import torch
from gluonts.dataset.common import ListDataset
from gluonts.dataset.split import TestData, split
from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
from gluonts.itertools import batcher
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.model.forecast import QuantileForecast
from sae_lens import SAE
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from zeitgeist.io import infer_sae_dims, load_sae_with_provenance
from zeitgeist.models import ModelAdapter, load_adapter
from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS
from zeitgeist.paths import REPO_ROOT, resolve_sae_path
from zeitgeist.saes.capture import SAEReconstructionHook

logger = logging.getLogger("forecasting")


@dataclass
class EvaluationModelSetup:
    adapter: ModelAdapter
    sae: SAE
    sae_path: Path
    activation_key: str
    model_name: str
    model_device: str
    sae_device: str
    d_in: int
    d_sae: int


def setup_model(
    *,
    sae_path: str | Path,
    model_device: str = "cpu",
    sae_device: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> EvaluationModelSetup:
    """Load the SAE + the model it was trained on, reading both from the SAE's provenance."""
    sae_device = model_device if sae_device is None else sae_device
    resolved_sae_path = resolve_sae_path(sae_path, repo_root=repo_root)
    sae, provenance = load_sae_with_provenance(resolved_sae_path, sae_device)
    d_in, d_sae = infer_sae_dims(sae)
    logger.info("SAE provenance: block=%s model=%s", provenance.activation_key, provenance.model_name)

    # Nothing here trains, and the intervention hook writes into the latents mid-forward; leaving
    # the SAE's parameters trainable would build a graph over the whole forecast for no reason.
    for param in sae.parameters():
        param.requires_grad_(False)

    # float32, not the adapter's own default_dtype: that default (fp16 for the Chronos encoders)
    # is tuned for captured hidden-state activations, which stay small (Chronos-2 peaks ~93
    # against fp16's 65504 max). The final de-normalized quantile forecast this module produces
    # lives in the series' own raw scale instead, which is unbounded -- e.g. GIFT-Eval's
    # m4_yearly/m4_monthly/electricity configs routinely produce upper-quantile forecasts in the
    # tens to hundreds of thousands, silently overflowing to +inf in fp16 and then getting
    # dropped as a non-finite CRPS. Every caller here (gift-eval-degradation,
    # feature-intervention) scores or plots the forecast values themselves, where correctness
    # matters more than the speed fp16 buys.
    adapter = load_adapter(provenance.model_name, device=model_device, dtype=torch.float32)

    return EvaluationModelSetup(
        adapter=adapter,
        sae=sae,
        sae_path=resolved_sae_path,
        activation_key=provenance.activation_key,
        model_name=provenance.model_name,
        model_device=model_device,
        sae_device=sae_device,
        d_in=d_in,
        d_sae=d_sae,
    )


def load_data(
    data_path: str | Path,
    *,
    offset: int = 64,
    prediction_length: int = 48,
    freq: str = "s",
) -> TestData:
    """Rolling test instances from a ``save_to_disk`` dataset with a ``train`` split.

    ``data_path`` is e.g. what ``zeitgeist gen-kernel-synth`` writes; the caller's CLI owns its
    default rather than this function.
    """
    hf_ds = datasets.load_from_disk(str(data_path))["train"]
    ds = ListDataset(hf_ds, freq=freq)  # type:ignore

    _, test_template = split(ds, offset=offset)
    return test_template.generate_instances(prediction_length)


def _forecast_start(entry) -> pd.Period:
    if isinstance(entry["start"], pd.Period):
        return entry["start"] + len(entry["target"])

    start = np.asarray(entry["start"]).astype("datetime64[s]")
    start_period = pd.Period(str(np.datetime_as_string(start, unit="s")), freq="s")
    return start_period + len(entry["target"])


def _quantiles_to_numpy(quantiles: torch.Tensor) -> np.ndarray:
    """``(batch, horizon, n_quantiles)`` -> ``(batch, n_quantiles, horizon)``, as GluonTS wants."""
    return np.swapaxes(quantiles.detach().cpu().numpy(), -1, -2)


def _make_quantile_forecasts(forecast_outputs, forecast_starts) -> list[QuantileForecast]:
    forecast_arrays = np.concatenate(forecast_outputs)
    return [
        QuantileForecast(
            forecast_arrays=item,
            forecast_keys=list(map(str, DEFAULT_QUANTILE_LEVELS)),
            start_date=forecast_start_date,
        )
        for item, forecast_start_date in zip(forecast_arrays, forecast_starts, strict=True)
    ]


def generate_forecasts(
    test_data_input: Iterable,
    model_setup: EvaluationModelSetup,
    prediction_length: int,
    batch_size: int,
    *,
    hook_factory: Callable[..., object] = SAEReconstructionHook,
    run_baseline: bool = True,
    run_sae: bool = True,
) -> tuple[list[QuantileForecast], list[QuantileForecast]]:
    """Forecast every test instance, optionally with and/or without the SAE spliced in.

    Returns ``(baseline_forecasts, sae_forecasts)``; a list is empty when its pass is
    disabled. Skipping the baseline pass halves inference cost when only the SAE
    reconstruction is of interest (e.g. the published clean-model numbers are reused).

    ``hook_factory`` builds the context manager installed for the SAE pass, called as
    ``hook_factory(adapter, activation_key, sae, n_special=...)``. The default splices the SAE
    in unchanged; ``feature-intervention`` passes a ``partial`` that also forces one latent
    high, so both commands run this one forecast loop rather than a copy of it.
    """
    if not (run_baseline or run_sae):
        raise ValueError("generate_forecasts: at least one of run_baseline / run_sae must be True")

    adapter = model_setup.adapter
    sae = model_setup.sae
    activation_key = model_setup.activation_key

    forecast_outputs = []
    sae_forecasts_outputs = []
    forecast_starts = []

    for batch in tqdm(batcher(test_data_input, batch_size=batch_size)):
        entries = [instance[0] for instance in batch]
        # One NaN-left-padded (batch, length) context, which is what every adapter takes.
        context = pad_sequence(
            [torch.as_tensor(entry["target"], dtype=torch.float32) for entry in entries],
            batch_first=True,
            padding_value=float("nan"),
            padding_side="left",
        )

        if run_baseline:
            quantiles, _ = adapter.predict_quantiles(
                context,
                prediction_length=prediction_length,
                quantile_levels=DEFAULT_QUANTILE_LEVELS,
            )
            forecast_outputs.append(_quantiles_to_numpy(quantiles))

        if run_sae:
            with hook_factory(adapter, activation_key, sae, n_special=adapter.n_special_for(prediction_length)):
                sae_quantiles, _ = adapter.predict_quantiles(
                    context,
                    prediction_length=prediction_length,
                    quantile_levels=DEFAULT_QUANTILE_LEVELS,
                )
            sae_forecasts_outputs.append(_quantiles_to_numpy(sae_quantiles))

        forecast_starts.extend(_forecast_start(entry) for entry in entries)

    baseline = _make_quantile_forecasts(forecast_outputs, forecast_starts) if forecast_outputs else []
    sae_fc = _make_quantile_forecasts(sae_forecasts_outputs, forecast_starts) if sae_forecasts_outputs else []
    return baseline, sae_fc


def evaluate_quantile_forecasts(
    forecasts, test_data, *, axis: int | None = None, seasonality: int | None = None
) -> pd.DataFrame:
    """MASE + nCRPS (``mean_weighted_sum_quantile_loss``) of ``forecasts``, as upstream GIFT-Eval scores them.

    ``axis=None`` aggregates over the whole set (one row); ``axis=1`` scores each series. Pass
    ``seasonality`` (the MASE season length) explicitly when it must match a published number --
    GIFT-Eval's ``evaluate_model`` passes ``get_seasonality(dataset.freq)``; left ``None``, gluonts
    infers it from each forecast's own frequency. NaN labels are masked out (series may carry
    missing values) and a NaN forecast is an error, both as upstream; ``batch_size`` only bounds
    memory.
    """
    return evaluate_forecasts(
        forecasts,
        test_data=test_data,
        metrics=[MASE(), MeanWeightedSumQuantileLoss(DEFAULT_QUANTILE_LEVELS)],
        axis=axis,
        batch_size=512,
        mask_invalid_label=True,
        allow_nan_forecast=False,
        seasonality=seasonality,
    ).reset_index(drop=True)
