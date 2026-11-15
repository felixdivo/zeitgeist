"""Run a post-hoc alpha sensitivity sweep for the frozen Christmas SAE direction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.christmas_nextday_forecast import _dated_data, _error, _ratio_forecast, _setup
from zeitgeist.features.steering import _forecast_and_capture, _forecast_with_hidden, _window_edit

ALPHAS = (-8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 16.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--sae-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    data = _dated_data(a.dataset, 2014)
    with np.load(a.policy) as f:
        if int(f["selected_candidate_index"]) < 0:
            raise ValueError("No qualifying 2013 direction")
        direction = f["selected_direction"].astype(np.float32)
        fid = int(f["feature_ids"][0])
        width = int(f["selected_width"])
    pipeline, key, n_special = _setup(argparse.Namespace(device=a.device, sae_path=a.sae_path))
    n = len(data["item_id"])
    forecasts = np.empty((len(ALPHAS), n, 24), np.float32)
    base = np.empty((n, 24), np.float32)
    dt = torch.from_numpy(direction).to(a.device)
    with torch.no_grad():
        for start in range(0, n, a.batch_size):
            stop = min(start + a.batch_size, n)
            contexts = data["context"][start:stop]
            native, hidden = _forecast_and_capture(pipeline, contexts, activation_key=key, prediction_length=24)
            base[start:stop] = native[:, :, 4]
            for ai, alpha in enumerate(ALPHAS):
                if alpha == 0:
                    forecasts[ai, start:stop] = native[:, :, 4]
                    continue
                edit = _window_edit(
                    hidden,
                    dt.expand(stop - start, -1),
                    n_special=n_special,
                    width=width,
                    profile="uniform",
                    normalization="per_token",
                    alpha=alpha,
                )
                forecasts[ai, start:stop] = _forecast_with_hidden(
                    pipeline, contexts, edit, activation_key=key, prediction_length=24
                )[:, :, 4]
            print(f"Forecasted {stop}/{n} meters", flush=True)
    valid = np.isfinite(base).all(1)
    failed = ~np.isfinite(forecasts).all(2)
    forecasts[failed & valid[None, :]] = np.broadcast_to(base[None], forecasts.shape)[failed & valid[None, :]]
    ids = data["item_id"][valid]
    ctx = data["context"][valid]
    truth = data["future"][valid]
    forecasts = forecasts[:, valid]
    base = base[valid]
    replay = _ratio_forecast(a.dataset, ids, data["previous_week"][valid])
    err = np.stack([_error(f, truth, ctx) for f in forecasts])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.output,
        item_id=ids,
        context=ctx,
        future=truth,
        forecast_native=base,
        forecast_replay=replay,
        alphas=np.asarray(ALPHAS),
        forecast_alpha=forecasts,
        nmae_alpha=err,
        feature_id=np.asarray(fid),
        width=np.asarray(width),
        failed_forecasts=np.asarray(int(failed[:, valid].sum())),
    )
    summary = {
        "stage": "post_hoc_2014_christmas_alpha_sensitivity",
        "note": "Outcome previously inspected; descriptive sensitivity plot, not a blind test or fresh efficacy claim. Direction/feature/width frozen from 2013 selection.",
        "n_meters": int(valid.sum()),
        "feature_id": fid,
        "width_patches": width,
        "alphas": list(ALPHAS),
        "nmae": {str(alpha): float(err[i].mean()) for i, alpha in enumerate(ALPHAS)},
        "native_nmae": float(_error(base, truth, ctx).mean()),
        "replay_nmae": float(_error(replay, truth, ctx).mean()),
    }
    a.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
