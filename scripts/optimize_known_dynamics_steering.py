"""Select sparse T-SAE edits against a known future effect, then test on untouched pairs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from zeitgeist.features.steering import (
    _apply_final_hidden_edit,
    _final_patch_codes,
    _forecast_and_capture,
    _forecast_with_hidden,
)
from zeitgeist.gift_eval.forecasting import setup_model


def _strings(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _parse_ks(value: str) -> list[int | str]:
    result: list[int | str] = []
    for part in value.split(","):
        result.append("full" if part == "full" else int(part))
    if not result or len(set(result)) != len(result) or any(isinstance(k, int) and k < 1 for k in result):
        raise ValueError("Invalid or duplicate feature counts")
    return result


def _context_scales(context_control: np.ndarray) -> np.ndarray:
    """Observable scale estimate from control history only."""
    return np.maximum(np.std(context_control, axis=1), 0.05).astype(np.float32)


def _effect_errors(effect: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    absolute = np.mean(np.abs(effect - truth), axis=-1)
    relative = absolute / np.maximum(np.mean(np.abs(truth), axis=-1), 1e-12)
    return absolute, relative


def _macro_ci(values: np.ndarray, labels: np.ndarray, *, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    rule_means = []
    samples = []
    for rule_id in range(8):
        selected = values[labels == rule_id]
        if len(selected) == 0:
            raise ValueError(f"Empty rule {rule_id}")
        rule_means.append(float(selected.mean()))
        picks = rng.integers(0, len(selected), size=(2000, len(selected)))
        samples.append(selected[picks].mean(axis=1))
    draws = np.mean(samples, axis=0)
    return {
        "macro_mean": float(np.mean(rule_means)),
        "ci95": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
        "by_rule": rule_means,
    }


def _split_ids(
    labels: np.ndarray,
    selection: np.ndarray,
    heldout: np.ndarray,
    *,
    train_per_rule: int,
    val_per_rule: int,
    test_per_rule: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    train_ids, val_ids, test_ids = [], [], []
    for rule_id in range(8):
        available = rng.permutation(np.flatnonzero(selection & (labels == rule_id)))
        test = np.flatnonzero(heldout & (labels == rule_id))
        if train_per_rule + val_per_rule > len(available) or test_per_rule > len(test):
            raise ValueError("Requested split exceeds available examples")
        train_ids.append(available[:train_per_rule])
        val_ids.append(available[train_per_rule : train_per_rule + val_per_rule])
        test_ids.append(test[:test_per_rule])
    all_groups = [np.concatenate(group) for group in (train_ids, val_ids, test_ids)]
    if len(np.unique(np.concatenate(all_groups))) != sum(map(len, all_groups)):
        raise ValueError("Train, validation, and test IDs overlap")
    return train_ids, val_ids, test_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--sae-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--train-per-rule", type=int, default=128)
    parser.add_argument("--val-per-rule", type=int, default=128)
    parser.add_argument("--test-per-rule", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--candidate-chunk", type=int, default=12)
    parser.add_argument("--ks", default="1,3,5,10,20,50,full")
    parser.add_argument("--alphas", default="-4,-2,-1,0,0.5,1,2,3,4,6,8,12")
    parser.add_argument("--modes", default="constant,context_scale")
    parser.add_argument("--seed", type=int, default=260930)
    args = parser.parse_args(argv)
    ks = _parse_ks(args.ks)
    alphas = [float(item) for item in args.alphas.split(",")]
    modes = args.modes.split(",")
    if not alphas or len(set(alphas)) != len(alphas) or not all(map(math.isfinite, alphas)):
        raise ValueError("Alphas must be distinct and finite")
    if not modes or any(mode not in ("constant", "context_scale") for mode in modes) or len(set(modes)) != len(modes):
        raise ValueError("Modes must be distinct and either constant or context_scale")
    if (
        min(
            args.train_per_rule,
            args.val_per_rule,
            args.test_per_rule,
            args.batch_size,
            args.train_batch_size,
            args.candidate_chunk,
        )
        < 1
    ):
        raise ValueError("Counts and batch sizes must be positive")
    specs = [(str(k), alpha, mode) for k in ks for mode in modes for alpha in alphas]
    with h5py.File(args.dataset_path) as dataset:
        labels = np.asarray(dataset["rule_labels"], dtype=np.int64)
        names = _strings(dataset["rule_names"][:])
        if len(names) != 8 or dataset["context_control"].shape[1] != 512:
            raise ValueError("Unexpected benchmark geometry")
    with np.load(args.split_path) as split:
        if not np.array_equal(split["rule_labels"], labels):
            raise ValueError("Split labels differ from dataset")
        selection = np.asarray(split["selection_mask"], dtype=bool)
        heldout = np.asarray(split["heldout_mask"], dtype=bool)
    if np.any(selection & heldout):
        raise ValueError("Selection/test overlap")
    train_ids, val_ids, test_ids = _split_ids(
        labels,
        selection,
        heldout,
        train_per_rule=args.train_per_rule,
        val_per_rule=args.val_per_rule,
        test_per_rule=args.test_per_rule,
        seed=args.seed,
    )
    with h5py.File(args.dataset_path) as dataset:
        context_control = np.asarray(dataset["context_control"], dtype=np.float32)
        context_treated = np.asarray(dataset["context_treated"], dtype=np.float32)
        oracle_effect = np.asarray(dataset["oracle_effect"], dtype=np.float32)
    # The edit may use only the visible control context to estimate scale.
    scales = _context_scales(context_control)
    if args.device.startswith("cuda:"):
        torch.cuda.set_device(args.device)
    setup = setup_model(sae_path=args.sae_path, model_device=args.device, sae_device=args.device)
    if setup.activation_key != "encoder_block_2" or setup.d_sae != 3072 or setup.d_in != 768:
        raise ValueError("Unexpected checkpoint geometry")
    pipeline, sae = setup.adapter.pipeline, setup.sae
    patch_size = int(pipeline.model.chronos_config.input_patch_size)
    n_special = setup.adapter.n_special_for(128)
    if patch_size != 16 or n_special != 9:
        raise ValueError("Unexpected token geometry")

    mean_codes = np.zeros((8, setup.d_sae), dtype=np.float64)
    mean_train_scale = np.array([float(scales[ids].mean()) for ids in train_ids], dtype=np.float32)
    with torch.no_grad():
        for rule_id, ids in enumerate(train_ids):
            for start in range(0, len(ids), args.train_batch_size):
                batch_ids = ids[start : start + args.train_batch_size]
                batch = len(batch_ids)
                _, hidden = _forecast_and_capture(
                    pipeline,
                    np.concatenate((context_control[batch_ids], context_treated[batch_ids])),
                    activation_key=setup.activation_key,
                    prediction_length=128,
                )
                control_codes = _final_patch_codes(sae, hidden[:batch], n_special=n_special)
                treated_codes = _final_patch_codes(sae, hidden[batch:], n_special=n_special)
                mean_codes[rule_id] += (treated_codes - control_codes).sum(dim=0).cpu().numpy()
            mean_codes[rule_id] /= len(ids)
            print(f"Train rule {rule_id}: {len(ids)} pairs", flush=True)
    mean_codes = mean_codes.astype(np.float32)
    ranked = np.argsort(np.abs(mean_codes), axis=1)[:, ::-1]
    code_vectors = np.zeros((8, len(ks), setup.d_sae), dtype=np.float32)
    for rule_id in range(8):
        for k_index, k in enumerate(ks):
            if k == "full":
                code_vectors[rule_id, k_index] = mean_codes[rule_id]
            else:
                selected = ranked[rule_id, :k]
                code_vectors[rule_id, k_index, selected] = mean_codes[rule_id, selected]
    with torch.no_grad():
        codes = torch.from_numpy(code_vectors.reshape(-1, setup.d_sae)).to(args.device)
        directions = (sae.decode(codes) - sae.decode(torch.zeros_like(codes))).reshape(8, len(ks), setup.d_in).detach()

    n_candidates, n_val = len(specs), args.val_per_rule
    val_absolute = np.full((8, n_candidates, n_val), np.nan, dtype=np.float32)
    val_relative = np.full_like(val_absolute, np.nan)
    val_native_absolute = np.full((8, n_val), np.nan, dtype=np.float32)
    val_native_relative = np.full_like(val_native_absolute, np.nan)
    with torch.no_grad():
        for rule_id, ids in enumerate(val_ids):
            for start in range(0, len(ids), args.batch_size):
                batch_ids = ids[start : start + args.batch_size]
                batch = len(batch_ids)
                base, hidden = _forecast_and_capture(
                    pipeline,
                    np.concatenate((context_control[batch_ids], context_treated[batch_ids])),
                    activation_key=setup.activation_key,
                    prediction_length=128,
                )
                control_forecast, treated_forecast = base[:batch], base[batch:]
                truth = oracle_effect[batch_ids]
                native_effect = treated_forecast[:, :, 4] - control_forecast[:, :, 4]
                absolute, relative = _effect_errors(native_effect, truth)
                val_native_absolute[rule_id, start : start + batch] = absolute
                val_native_relative[rule_id, start : start + batch] = relative
                control_hidden = hidden[:batch]
                sample_scale = torch.from_numpy(scales[batch_ids] / mean_train_scale[rule_id]).to(args.device)
                for chunk_start in range(0, n_candidates, args.candidate_chunk):
                    chunk = specs[chunk_start : chunk_start + args.candidate_chunk]
                    edits = []
                    for k_name, alpha, mode in chunk:
                        k_index = ks.index("full" if k_name == "full" else int(k_name))
                        direction = directions[rule_id, k_index].expand(batch, -1)
                        if mode == "context_scale":
                            direction = direction * sample_scale[:, None]
                        edits.append(
                            _apply_final_hidden_edit(control_hidden, direction, n_special=n_special, alpha=alpha)
                        )
                    forecasts = _forecast_with_hidden(
                        pipeline,
                        np.concatenate([context_control[batch_ids]] * len(chunk)),
                        torch.cat(edits),
                        activation_key=setup.activation_key,
                        prediction_length=128,
                    ).reshape(len(chunk), batch, 128, 9)
                    effects = forecasts[:, :, :, 4] - control_forecast[None, :, :, 4]
                    absolute, relative = _effect_errors(effects, truth[None, :, :])
                    val_absolute[rule_id, chunk_start : chunk_start + len(chunk), start : start + batch] = absolute
                    val_relative[rule_id, chunk_start : chunk_start + len(chunk), start : start + batch] = relative
                if start + batch == len(ids) or (start + batch) % 32 == 0:
                    print(f"Validate rule {rule_id}: {start + batch}/{len(ids)}", flush=True)
    if not np.isfinite(val_absolute).all():
        raise RuntimeError("Missing validation score")
    val_scores = val_absolute.mean(axis=2)
    sparse_allowed = np.array([name != "full" and int(name) <= 5 for name, _, _ in specs])
    if not np.any(sparse_allowed):
        raise ValueError("Need at least one K<=5 candidate")
    best_all = np.argmin(val_scores, axis=1)
    best_sparse = np.flatnonzero(sparse_allowed)[np.argmin(val_scores[:, sparse_allowed], axis=1)]
    chosen = np.stack((best_all, best_sparse), axis=1)
    for rule_id in range(8):
        print(
            f"Chosen {names[rule_id]}: all={specs[best_all[rule_id]]} sparse={specs[best_sparse[rule_id]]}", flush=True
        )

    all_test_ids = np.concatenate(test_ids)
    n_test = len(all_test_ids)
    test_labels = labels[all_test_ids]
    forecast_control = np.full((n_test, 128, 9), np.nan, dtype=np.float32)
    forecast_treated = np.full_like(forecast_control, np.nan)
    forecast_edited = np.full((2, n_test, 128, 9), np.nan, dtype=np.float32)
    offset = 0
    with torch.no_grad():
        for rule_id, ids in enumerate(test_ids):
            for start in range(0, len(ids), args.batch_size):
                batch_ids = ids[start : start + args.batch_size]
                batch = len(batch_ids)
                base, hidden = _forecast_and_capture(
                    pipeline,
                    np.concatenate((context_control[batch_ids], context_treated[batch_ids])),
                    activation_key=setup.activation_key,
                    prediction_length=128,
                )
                positions = slice(offset + start, offset + start + batch)
                forecast_control[positions] = base[:batch]
                forecast_treated[positions] = base[batch:]
                sample_scale = torch.from_numpy(scales[batch_ids] / mean_train_scale[rule_id]).to(args.device)
                edits = []
                for candidate_index in chosen[rule_id]:
                    k_name, alpha, mode = specs[int(candidate_index)]
                    k_index = ks.index("full" if k_name == "full" else int(k_name))
                    direction = directions[rule_id, k_index].expand(batch, -1)
                    if mode == "context_scale":
                        direction = direction * sample_scale[:, None]
                    edits.append(_apply_final_hidden_edit(hidden[:batch], direction, n_special=n_special, alpha=alpha))
                forecasts = _forecast_with_hidden(
                    pipeline,
                    np.concatenate([context_control[batch_ids]] * 2),
                    torch.cat(edits),
                    activation_key=setup.activation_key,
                    prediction_length=128,
                ).reshape(2, batch, 128, 9)
                forecast_edited[:, positions] = forecasts
                if start + batch == len(ids) or (start + batch) % 64 == 0:
                    print(f"Test rule {rule_id}: {start + batch}/{len(ids)}", flush=True)
            offset += len(ids)
    if not np.isfinite(forecast_edited).all():
        raise RuntimeError("Missing test forecast")
    truth = oracle_effect[all_test_ids]
    control_median = forecast_control[:, :, 4]
    native_effect = forecast_treated[:, :, 4] - control_median
    edit_effects = forecast_edited[:, :, :, 4] - control_median[None, :, :]
    methods = {"native": native_effect, "best_all": edit_effects[0], "best_sparse": edit_effects[1]}
    metrics: dict = {}
    for method, effect in methods.items():
        absolute, relative = _effect_errors(effect, truth)
        metrics[method] = {
            "absolute_mae": _macro_ci(absolute, test_labels, seed=args.seed + 10),
            "relative_mae": _macro_ci(relative, test_labels, seed=args.seed + 11),
        }
    for method in ("best_all", "best_sparse"):
        metrics[method]["difference_vs_native"] = {}
        for metric in ("absolute_mae", "relative_mae"):
            edit_values = _effect_errors(methods[method], truth)[0 if metric == "absolute_mae" else 1]
            native_values = _effect_errors(native_effect, truth)[0 if metric == "absolute_mae" else 1]
            metrics[method]["difference_vs_native"][metric] = _macro_ci(
                edit_values - native_values, test_labels, seed=args.seed + 12
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "optimized_forecasts.npz",
        train_ids=np.concatenate(train_ids),
        val_ids=np.concatenate(val_ids),
        test_ids=all_test_ids,
        test_labels=test_labels,
        rule_names=np.asarray(names),
        oracle_effect=truth,
        forecast_control=forecast_control,
        forecast_treated=forecast_treated,
        forecast_edited=forecast_edited,
        chosen_candidate_indices=chosen,
        selection_mean_code_delta=mean_codes,
        ranked_feature_ids=ranked[:, :50],
        mean_train_scale=mean_train_scale,
    )
    np.savez_compressed(
        args.output_dir / "validation_scores.npz",
        val_ids=np.concatenate(val_ids),
        rule_names=np.asarray(names),
        candidate_specs=np.asarray([f"{k}|{alpha:g}|{mode}" for k, alpha, mode in specs]),
        candidate_absolute_mae=val_absolute,
        candidate_relative_mae=val_relative,
        native_absolute_mae=val_native_absolute,
        native_relative_mae=val_native_relative,
        chosen_candidate_indices=chosen,
    )
    summary = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "rules": names,
        "candidate_count_per_rule": n_candidates,
        "chosen": {
            name: {
                "best_all": {
                    "k": specs[int(chosen[i, 0])][0],
                    "alpha": specs[int(chosen[i, 0])][1],
                    "mode": specs[int(chosen[i, 0])][2],
                    "validation_absolute_mae": float(val_scores[i, chosen[i, 0]]),
                },
                "best_sparse": {
                    "k": specs[int(chosen[i, 1])][0],
                    "alpha": specs[int(chosen[i, 1])][1],
                    "mode": specs[int(chosen[i, 1])][2],
                    "validation_absolute_mae": float(val_scores[i, chosen[i, 1]]),
                },
                "native_validation_absolute_mae": float(val_native_absolute[i].mean()),
            }
            for i, name in enumerate(names)
        },
        "test_metrics": metrics,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                m: {k: round(v["macro_mean"], 5) for k, v in values.items() if k in ("absolute_mae", "relative_mae")}
                for m, values in metrics.items()
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
