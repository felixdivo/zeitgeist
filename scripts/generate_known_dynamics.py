"""Generate matched counterfactual forecasts from a known linear state-space process."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np

RULES = (
    ("level_shock_positive", (1.0, 0.0, 0.0, 0.0)),
    ("level_shock_negative", (-1.0, 0.0, 0.0, 0.0)),
    ("velocity_shock_positive", (0.0, 0.09, 0.0, 0.0)),
    ("velocity_shock_negative", (0.0, -0.09, 0.0, 0.0)),
    ("seasonal_cosine_positive", (0.0, 0.0, 1.0, 0.0)),
    ("seasonal_cosine_negative", (0.0, 0.0, -1.0, 0.0)),
    ("seasonal_sine_positive", (0.0, 0.0, 0.0, 1.0)),
    ("seasonal_sine_negative", (0.0, 0.0, 0.0, -1.0)),
)


def transition_matrix() -> np.ndarray:
    """Stable level/velocity system plus a damped 32-step oscillator."""
    theta = 2 * math.pi / 32
    damping = 0.995
    return np.asarray(
        [
            [0.985, 1.0, 0, 0],
            [0, 0.965, 0, 0],
            [0, 0, damping * math.cos(theta), -damping * math.sin(theta)],
            [0, 0, damping * math.sin(theta), damping * math.cos(theta)],
        ],
        dtype=np.float64,
    )


def generate(*, samples_per_rule: int, seed: int) -> dict[str, np.ndarray]:
    if samples_per_rule < 2 or samples_per_rule % 2:
        raise ValueError("samples_per_rule must be positive and even")
    rng = np.random.default_rng(seed)
    n_rules = len(RULES)
    n = n_rules * samples_per_rule
    context_length, future_length, burn, patch_size = 512, 128, 128, 16
    total = context_length + future_length
    source_start = context_length - patch_size
    matrix = transition_matrix()
    observation = np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    process_noise_std = np.asarray([0.015, 0.0005, 0.006, 0.006], dtype=np.float64)
    observation_noise_std = 0.02

    initial = rng.normal(size=(n, 4)) * np.asarray([0.3, 0.002, 0.15, 0.15])
    base_state = np.empty((n, total, 4), dtype=np.float64)
    innovations = np.empty_like(base_state)
    measurement_noise = np.empty((n, total), dtype=np.float64)
    state = initial
    for time in range(burn + total):
        noise = rng.normal(size=(n, 4)) * process_noise_std
        state = state @ matrix.T + noise
        if time >= burn:
            step = time - burn
            base_state[:, step] = state
            innovations[:, step] = noise
            measurement_noise[:, step] = rng.normal(size=n) * observation_noise_std
    control = base_state @ observation + measurement_noise
    scale = np.maximum(np.std(control[:, :context_length], axis=1), 0.05) * rng.uniform(0.9, 1.1, size=n)
    labels = np.repeat(np.arange(n_rules), samples_per_rule)
    shocks = np.asarray([RULES[int(label)][1] for label in labels], dtype=np.float64) * scale[:, None]

    treated = control.copy()
    treated_state = base_state[:, source_start].copy() + shocks
    treated_state_at_origin = np.empty((n, 4), dtype=np.float64)
    for step in range(source_start, total):
        if step > source_start:
            treated_state = treated_state @ matrix.T + innovations[:, step]
        treated[:, step] = treated_state @ observation + measurement_noise[:, step]
        if step == context_length - 1:
            treated_state_at_origin[:] = treated_state

    oracle_control = np.empty((n, future_length), dtype=np.float64)
    oracle_treated = np.empty_like(oracle_control)
    control_prediction_state = base_state[:, context_length - 1].copy()
    treated_prediction_state = treated_state_at_origin.copy()
    for step in range(future_length):
        control_prediction_state = control_prediction_state @ matrix.T
        treated_prediction_state = treated_prediction_state @ matrix.T
        oracle_control[:, step] = control_prediction_state @ observation
        oracle_treated[:, step] = treated_prediction_state @ observation
    oracle_effect = oracle_treated - oracle_control
    observed_effect = treated[:, context_length:] - control[:, context_length:]
    if not np.allclose(observed_effect, oracle_effect, rtol=1e-9, atol=1e-9):
        raise RuntimeError("Shared-noise counterfactual differs from analytic oracle effect")
    if not np.isfinite(control).all() or not np.isfinite(treated).all():
        raise RuntimeError("Generated series contain nonfinite values")

    source_mask = np.zeros((n, context_length), dtype=np.int8)
    source_mask[:, source_start:] = 1
    target_mask = np.ones((n, future_length), dtype=np.int8)
    target_horizon_patch = np.empty(n, dtype=np.int16)
    for rule_id in range(n_rules):
        ids = labels == rule_id
        by_patch = (oracle_effect[ids].reshape(-1, future_length // patch_size, patch_size) ** 2).mean(axis=(0, 2))
        target_horizon_patch[ids] = int(np.argmax(by_patch)) + 1

    permutation = rng.permutation(n)
    result: dict[str, np.ndarray] = {
        "context_control": control[:, :context_length].astype(np.float32)[permutation],
        "context_treated": treated[:, :context_length].astype(np.float32)[permutation],
        "future_control": control[:, context_length:].astype(np.float32)[permutation],
        "future_treated": treated[:, context_length:].astype(np.float32)[permutation],
        "oracle_future_control": oracle_control.astype(np.float32)[permutation],
        "oracle_future_treated": oracle_treated.astype(np.float32)[permutation],
        "oracle_effect": oracle_effect.astype(np.float32)[permutation],
        "rule_labels": labels[permutation],
        "target_horizon_patch": target_horizon_patch[permutation],
        "source_mask": source_mask[permutation],
        "target_mask": target_mask[permutation],
        "state_shock": shocks.astype(np.float32)[permutation],
        "observation_scale": scale.astype(np.float32)[permutation],
        "rule_names": np.asarray([name for name, _ in RULES], dtype=object),
        "transition_matrix": matrix,
        "observation_vector": observation,
    }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-rule", type=int, default=512)
    parser.add_argument("--seed", type=int, default=260926)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = generate(samples_per_rule=args.samples_per_rule, seed=args.seed)
    labels = data["rule_labels"]
    rng = np.random.default_rng(args.seed + 1)
    selection = np.zeros(len(labels), dtype=bool)
    heldout = np.zeros(len(labels), dtype=bool)
    for rule_id in range(len(RULES)):
        ids = rng.permutation(np.flatnonzero(labels == rule_id))
        half = len(ids) // 2
        selection[ids[:half]] = True
        heldout[ids[half:]] = True
    np.savez_compressed(
        args.output_dir / "split.npz", rule_labels=labels, selection_mask=selection, heldout_mask=heldout
    )
    with h5py.File(args.output_dir / "known_dynamics.h5", "w") as handle:
        text_dtype = h5py.string_dtype("utf-8")
        for key, value in data.items():
            if key == "rule_names":
                handle.create_dataset(key, data=value, dtype=text_dtype)
            else:
                handle.create_dataset(key, data=value, compression="gzip" if value.ndim > 1 else None)
        handle.attrs["config_json"] = json.dumps(vars(args), default=str)
        handle.attrs["design"] = (
            "Stable linear state-space process; source state shock at last context patch; identical future innovations; exact analytic conditional-mean counterfactual."
        )
    summary = {
        "rules": [name for name, _ in RULES],
        "pairs_per_rule": args.samples_per_rule,
        "selection_per_rule": args.samples_per_rule // 2,
        "heldout_per_rule": args.samples_per_rule // 2,
        "max_observed_minus_oracle_effect": float(
            np.max(np.abs((data["future_treated"] - data["future_control"]) - data["oracle_effect"]))
        ),
        "mean_ground_truth_effect_rms_by_rule": [
            float(np.sqrt(np.mean(data["oracle_effect"][labels == rule_id] ** 2))) for rule_id in range(len(RULES))
        ],
        "target_patch_by_rule": [
            int(data["target_horizon_patch"][np.flatnonzero(labels == i)[0]]) for i in range(len(RULES))
        ],
    }
    (args.output_dir / "generator_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
