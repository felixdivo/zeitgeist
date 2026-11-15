"""One-pass Christmas forecast issued after December 24 hourly load is observed."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from zeitgeist.features.steering import _forecast_and_capture, _forecast_with_hidden, _window_edit
from zeitgeist.gift_eval.forecasting import setup_model

GAINS = (-32.0, -16.0, -8.0, -4.0, -2.0, 2.0, 4.0, 8.0, 16.0, 32.0)
WIDTHS = (1, 8)


def _training_ratios(
    dataset: dict[str, np.ndarray], *, through_year: int = 2012
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    by_meter: dict[str, list[np.ndarray]] = defaultdict(list)
    pooled = []
    for item_id, year, future, reference in zip(
        dataset["item_id"], dataset["year"], dataset["future"], dataset["previous_week"], strict=True
    ):
        if year > through_year:
            continue
        denominator = np.asarray([reference[:24].mean(), reference[24:].mean()])
        if np.any(denominator <= 5):
            continue
        ratio = np.asarray([future[:24].mean(), future[24:].mean()]) / denominator
        ratio = np.clip(ratio, 0.2, 2.0)
        by_meter[str(item_id)].append(ratio)
        pooled.append(ratio)
    global_ratio = np.median(np.stack(pooled), axis=0)
    return {meter: np.median(np.stack(ratios), axis=0) for meter, ratios in by_meter.items()}, global_ratio


def _bootstrap_delta(values: np.ndarray, *, seed: int = 251225) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(values), size=(2000, len(values)))
    return [float(x) for x in np.quantile(values[samples].mean(axis=1), [0.025, 0.975])]


def _dated_data(path: Path, year: int) -> dict[str, np.ndarray]:
    with np.load(path) as source:
        ids = np.flatnonzero(source["year"] == year)
        original_context = source["context"][ids]
        original_future = source["future"][ids]
        result = {
            "item_id": source["item_id"][ids],
            "context": np.concatenate((original_context[:, 24:], original_future[:, :24]), axis=1),
            "future": original_future[:, 24:],
            "previous_week": source["previous_week"][ids, 24:],
        }
    if result["context"].shape[1:] != (512,) or result["future"].shape[1:] != (24,):
        raise ValueError("Expected 512 observed hours followed by 24 Christmas hours")
    return result


def _meter_selection(ids: np.ndarray) -> np.ndarray:
    return np.asarray([hashlib.sha256(str(item).encode()).digest()[0] % 2 == 0 for item in ids])


def _ratio_forecast(dataset: Path, ids: np.ndarray, previous_week: np.ndarray) -> np.ndarray:
    with np.load(dataset) as source:
        training = {name: source[name] for name in ("item_id", "year", "future", "previous_week")}
    by_meter, global_ratio = _training_ratios(training)
    ratios = np.asarray([by_meter.get(str(item), global_ratio)[1] for item in ids])
    return previous_week * ratios[:, None]


def _directions(discovery: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(discovery) as source:
        ids = source["feature_ids"][:16].astype(int)
        raw = source["feature_directions"][:16].astype(np.float32)
        titles = source["feature_titles"][:16]
    norms = np.linalg.norm(raw, axis=1)
    if np.any(norms < 1e-8) or len(ids) != 16:
        raise ValueError("Expected 16 nonzero T-SAE feature directions")
    return ids, raw * (norms[0] / norms)[:, None], titles


def _setup(args):
    if args.device.startswith("cuda:"):
        torch.cuda.set_device(args.device)
    setup = setup_model(sae_path=args.sae_path, model_device=args.device, sae_device=args.device)
    if (setup.activation_key, setup.d_sae, setup.d_in) != ("encoder_block_2", 3072, 768):
        raise ValueError("Unexpected layer-2 T-SAE checkpoint")
    if int(setup.adapter.pipeline.model.chronos_config.input_patch_size) != 16:
        raise ValueError("Unexpected Chronos input patch size")
    n_special = setup.adapter.n_special_for(24)
    if n_special != 3:
        raise ValueError("Expected [REG] and two future tokens")
    return setup.adapter.pipeline, setup.activation_key, n_special


def _error(prediction: np.ndarray, future: np.ndarray, context: np.ndarray) -> np.ndarray:
    return np.abs(prediction - future).mean(axis=-1) / context.mean(axis=-1)


def _validate(args) -> None:
    data = _dated_data(args.dataset, 2013)
    feature_ids, directions, titles = _directions(args.discovery)
    specs = [
        {"feature_id": int(feature_ids[i]), "direction_id": i, "gain": gain, "width": width}
        for i in range(len(feature_ids))
        for gain in GAINS
        for width in WIDTHS
    ]
    pipeline, activation_key, n_special = _setup(args)
    n = len(data["item_id"])
    base = np.empty((n, 24), dtype=np.float32)
    scores = np.empty((len(specs), n), dtype=np.float32)
    directions_t = torch.from_numpy(directions).to(args.device)
    identity_error = None
    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            contexts = data["context"][start:stop]
            forecast, hidden = _forecast_and_capture(
                pipeline, contexts, activation_key=activation_key, prediction_length=24
            )
            base[start:stop] = forecast[:, :, 4]
            if identity_error is None:
                check = _forecast_with_hidden(
                    pipeline, contexts, hidden, activation_key=activation_key, prediction_length=24
                )
                identity_error = float(np.max(np.abs(check - forecast)))
                if identity_error > 1e-5:
                    raise RuntimeError(f"Zero-edit hook changed forecasts by {identity_error}")
            for first in range(0, len(specs), args.candidate_chunk):
                chunk = specs[first : first + args.candidate_chunk]
                edits = [
                    _window_edit(
                        hidden,
                        directions_t[spec["direction_id"]].expand(len(contexts), -1),
                        n_special=n_special,
                        width=spec["width"],
                        profile="uniform",
                        normalization="per_token",
                        alpha=spec["gain"],
                    )
                    for spec in chunk
                ]
                pred = _forecast_with_hidden(
                    pipeline,
                    np.concatenate([contexts] * len(chunk)),
                    torch.cat(edits),
                    activation_key=activation_key,
                    prediction_length=24,
                )[:, :, 4].reshape(len(chunk), len(contexts), 24)
                scores[first : first + len(chunk), start:stop] = _error(
                    pred, data["future"][None, start:stop], contexts[None]
                )
            print(f"Validated {stop}/{n} meters", flush=True)
    valid = np.isfinite(base).all(axis=1)
    base_error = _error(base, data["future"], data["context"])
    failed = ~np.isfinite(scores)
    scores[failed] = np.broadcast_to(base_error[None], scores.shape)[failed]
    ratio_error = _error(
        _ratio_forecast(args.dataset, data["item_id"], data["previous_week"]),
        data["future"],
        data["context"],
    )
    selected = valid & _meter_selection(data["item_id"])
    audit = valid & ~selected
    if not selected.any() or not audit.any():
        raise ValueError("Empty selection or audit split")
    means = scores[:, selected].mean(axis=1)
    winner = int(np.argmin(means))
    chosen = specs[winner]
    audit_error = float(scores[winner, audit].mean())
    qualified = audit_error < float(base_error[audit].mean())
    summary = {
        "stage": "2013_nextday_selection",
        "note": "Exploratory after earlier 2014 Christmas outcomes were inspected",
        "cutoff": "December 24 23:00 local time; 24 observed Dec24 hours enter the 512-hour context",
        "horizon": "December 25 00:00-23:00",
        "n_candidates": len(specs),
        "selection_meters": int(selected.sum()),
        "audit_meters": int(audit.sum()),
        "chosen": {**chosen, "caption": str(titles[chosen["direction_id"]])},
        "selection_nmae": {
            "chronos": float(base_error[selected].mean()),
            "edited": float(means[winner]),
            "historical_ratio": float(ratio_error[selected].mean()),
        },
        "audit_nmae": {
            "chronos": float(base_error[audit].mean()),
            "edited": audit_error,
            "historical_ratio": float(ratio_error[audit].mean()),
        },
        "passes_baseline_audit_gate": qualified,
        "nonfinite_edit_fallbacks": int((failed[winner] & valid).sum()),
        "identity_error": identity_error,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        selected_candidate_index=np.asarray(winner if qualified else -1),
        selected_direction=directions[chosen["direction_id"]] if qualified else np.zeros(768, np.float32),
        selected_gain=np.asarray(chosen["gain"] if qualified else 0.0),
        selected_width=np.asarray(chosen["width"]),
        feature_ids=np.asarray([chosen["feature_id"]] if qualified else [], dtype=np.int64),
        candidate_scores=scores,
        validation_item_ids=data["item_id"],
        valid_baseline_mask=valid,
        selection_mask=selected,
        audit_mask=audit,
        specs_json=np.asarray(json.dumps(specs)),
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def _test(args) -> None:
    data = _dated_data(args.dataset, 2014)
    with np.load(args.policy) as policy:
        chosen_index = int(policy["selected_candidate_index"])
        if chosen_index < 0:
            raise ValueError("2013 audit did not qualify an edit")
        direction = policy["selected_direction"].astype(np.float32)
        gain = float(policy["selected_gain"])
        width = int(policy["selected_width"])
        feature_ids = policy["feature_ids"].astype(int).tolist()
    pipeline, activation_key, n_special = _setup(args)
    n = len(data["item_id"])
    base = np.empty((n, 24), dtype=np.float32)
    edited = np.empty_like(base)
    direction_t = torch.from_numpy(direction).to(args.device)
    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            contexts = data["context"][start:stop]
            forecast, hidden = _forecast_and_capture(
                pipeline, contexts, activation_key=activation_key, prediction_length=24
            )
            base[start:stop] = forecast[:, :, 4]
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
            )[:, :, 4]
            print(f"Tested {stop}/{n} meters", flush=True)
    valid = np.isfinite(base).all(axis=1)
    failed = ~np.isfinite(edited).all(axis=1)
    edited[valid & failed] = base[valid & failed]
    ids = data["item_id"][valid]
    context, future = data["context"][valid], data["future"][valid]
    base, edited = base[valid], edited[valid]
    ratio = _ratio_forecast(args.dataset, ids, data["previous_week"][valid])
    base_error = _error(base, future, context)
    edit_error = _error(edited, future, context)
    ratio_error = _error(ratio, future, context)
    delta = edit_error - base_error
    summary = {
        "stage": "2014_nextday_exploratory_test",
        "cutoff": "December 24 23:00; actual December 24 load observed",
        "n_meters": len(ids),
        "excluded_nonfinite_baseline_ids": data["item_id"][~valid].tolist(),
        "nonfinite_edit_fallbacks": int((valid & failed).sum()),
        "feature_ids": feature_ids,
        "gain": gain,
        "width": width,
        "christmas_nmae": {
            "chronos": float(base_error.mean()),
            "sae_edit": float(edit_error.mean()),
            "historical_ratio": float(ratio_error.mean()),
        },
        "edit_minus_chronos_ci95": _bootstrap_delta(delta),
        "meters_improved": int((delta < 0).sum()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        item_id=ids,
        context=context,
        future=future,
        forecast_base=base,
        forecast_edited=edited,
        forecast_historical_ratio=ratio,
        base_nmae=base_error,
        edit_nmae=edit_error,
        ratio_nmae=ratio_error,
        feature_ids=np.asarray(feature_ids),
        gain=np.asarray(gain),
        width=np.asarray(width),
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--discovery", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--sae-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--candidate-chunk", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.candidate_chunk < 1:
        parser.error("Batch sizes must be positive")
    if args.stage == "validate":
        if args.discovery is None:
            parser.error("validate requires --discovery")
        _validate(args)
    else:
        if args.policy is None:
            parser.error("test requires --policy")
        _test(args)


if __name__ == "__main__":
    main()
