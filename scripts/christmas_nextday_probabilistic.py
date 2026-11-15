"""Score the frozen one-feature next-day policy on all Chronos forecast quantiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.christmas_nextday_forecast import _bootstrap_delta, _dated_data, _meter_selection, _setup
from zeitgeist.features.steering import QUANTILES, _forecast_and_capture, _forecast_with_hidden, _window_edit


def _per_meter_scores(quantiles: np.ndarray, future: np.ndarray, context: np.ndarray) -> dict[str, np.ndarray]:
    if future.ndim != 2 or quantiles.shape != (*future.shape, len(QUANTILES)) or len(future) != len(context):
        raise ValueError("Expected paired meter-hour forecasts with nine quantiles")
    levels = np.asarray(QUANTILES, dtype=np.float32)[None, None, :]
    error = future[:, :, None] - quantiles
    pinball = np.maximum(levels * error, (levels - 1) * error)
    scale = context.mean(axis=1)
    return {
        "nwql": 2 * pinball.mean(axis=(1, 2)) / scale,
        "nmae": np.abs(future - quantiles[:, :, 4]).mean(axis=1) / scale,
        "coverage_10_90": ((future >= quantiles[:, :, 0]) & (future <= quantiles[:, :, 8])).mean(axis=1),
        "width_10_90": (quantiles[:, :, 8] - quantiles[:, :, 0]).mean(axis=1) / scale,
        "quantile_crossing_rate": (np.diff(quantiles, axis=2) < 0).any(axis=2).mean(axis=1),
    }


def _summarize(
    base: dict[str, np.ndarray],
    edit: dict[str, np.ndarray],
    mask: np.ndarray,
    future: np.ndarray,
    base_quantiles: np.ndarray,
    edit_quantiles: np.ndarray,
) -> dict:
    baseline = {key: float(values[mask].mean()) for key, values in base.items()}
    edited = {key: float(values[mask].mean()) for key, values in edit.items()}
    calibration = {
        label: (future[mask, :, None] <= quantiles[mask]).mean(axis=(0, 1)).tolist()
        for label, quantiles in (("chronos", base_quantiles), ("sae_edit", edit_quantiles))
    }
    delta = edit["nwql"][mask] - base["nwql"][mask]
    return {
        "meters": int(mask.sum()),
        "chronos": baseline,
        "sae_edit": edited,
        "edit_minus_chronos_nwql_ci95": _bootstrap_delta(delta),
        "meters_with_lower_nwql": int((delta < 0).sum()),
        "empirical_cdf_at_nominal_quantiles": calibration,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(2013, 2014), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--sae-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    data = _dated_data(args.dataset, args.year)
    with np.load(args.policy) as policy:
        if int(policy["selected_candidate_index"]) < 0:
            raise ValueError("Frozen 2013 policy did not pass its audit")
        direction = policy["selected_direction"].astype(np.float32)
        gain = float(policy["selected_gain"])
        width = int(policy["selected_width"])
        feature_ids = policy["feature_ids"].astype(int).tolist()
    pipeline, activation_key, n_special = _setup(args)
    base = np.full((len(data["item_id"]), 24, len(QUANTILES)), np.nan, dtype=np.float32)
    edited = np.full_like(base, np.nan)
    direction_t = torch.from_numpy(direction).to(args.device)
    identity_error = None
    with torch.no_grad():
        for start in range(0, len(data["item_id"]), args.batch_size):
            stop = min(start + args.batch_size, len(data["item_id"]))
            contexts = data["context"][start:stop]
            forecast, hidden = _forecast_and_capture(
                pipeline, contexts, activation_key=activation_key, prediction_length=24
            )
            base[start:stop] = forecast
            if identity_error is None:
                identity = _forecast_with_hidden(
                    pipeline, contexts, hidden, activation_key=activation_key, prediction_length=24
                )
                identity_error = float(np.max(np.abs(identity - forecast)))
                if identity_error > 1e-5:
                    raise RuntimeError(f"Zero-edit hook changed quantiles by {identity_error}")
            edit = _window_edit(
                hidden,
                direction_t.expand(len(contexts), -1),
                n_special=n_special,
                width=width,
                profile="uniform",
                normalization="per_token",
                alpha=gain,
            )
            edited[start:stop] = _forecast_with_hidden(
                pipeline, contexts, edit, activation_key=activation_key, prediction_length=24
            )
            print(f"{args.year}: {stop}/{len(data['item_id'])}", flush=True)

    valid = np.isfinite(base).all(axis=(1, 2))
    failed_edit = ~np.isfinite(edited).all(axis=(1, 2))
    edited[valid & failed_edit] = base[valid & failed_edit]
    ids, context, future = (data[key][valid] for key in ("item_id", "context", "future"))
    base, edited = base[valid], edited[valid]
    base_scores = _per_meter_scores(base, future, context)
    edit_scores = _per_meter_scores(edited, future, context)
    groups = {"all": np.ones(len(ids), dtype=bool)}
    if args.year == 2013:
        groups["selection"] = _meter_selection(ids)
        groups["audit"] = ~groups["selection"]
    summary = {
        "stage": f"{args.year}_nextday_frozen_policy_probabilistic_exploratory",
        "note": "Policy selected by 2013 median nMAE; quantile metrics added after 2014 median outcomes were inspected",
        "metric": "nWQL = mean over meters of [2 * mean over 24 hours and q=0.1,...,0.9 of max(q*(y-Qq),(q-1)*(y-Qq)) / 512-hour context mean]; perfect=0, smaller is better",
        "interval": "10-90% empirical coverage ideally 0.8; width is mean(q90-q10)/context mean; sharpness alone is not accuracy",
        "feature_ids": feature_ids,
        "gain": gain,
        "width": width,
        "quantile_levels": list(QUANTILES),
        "excluded_nonfinite_base_quantile_ids": data["item_id"][~valid].tolist(),
        "nonfinite_edit_quantile_fallbacks": int((valid & failed_edit).sum()),
        "identity_error": identity_error,
        "groups": {
            name: _summarize(base_scores, edit_scores, mask, future, base, edited) for name, mask in groups.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        item_id=ids,
        context=context,
        future=future,
        quantile_levels=np.asarray(QUANTILES),
        forecast_base_quantiles=base,
        forecast_edited_quantiles=edited,
        **{f"base_{key}": values for key, values in base_scores.items()},
        **{f"edit_{key}": values for key, values in edit_scores.items()},
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
