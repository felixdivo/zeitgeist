"""Frozen, split-safe synthetic steering benchmark and streaming HDF5 results."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.generate_known_dynamics import generate
from zeitgeist.features.steering_controls import fit_directions, forecast_capture, forecast_edit
from zeitgeist.gift_eval.forecasting import setup_model
from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS

METRICS = (
    "effect_mae",
    "effect_mae_relative",
    "signed_projection",
    "right_sign",
    "effect_rms_ratio",
    "off_target_rms_relative",
    "oracle_future_mae",
    "injected_series_l2",
    "injected_per_token_l2",
)
DATA_KEYS = (
    "context_control",
    "context_treated",
    "oracle_effect",
    "oracle_future_control",
    "oracle_future_treated",
    "rule_labels",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> tuple[dict, str]:
    manifest = json.loads(path.read_text())
    if manifest["splits"] != {"train_per_rule": 128, "val_per_rule": 128, "test_per_rule": 256}:
        raise ValueError("Full benchmark must preserve the 128/128/256 per-rule split")
    if manifest["ks"] != [1, 3, 5] or manifest["random_decoder_draws"] < 10:
        raise ValueError("Full benchmark requires K=1,3,5 and at least 10 decoder draws")
    return manifest, sha256_file(path)


def make_splits(
    labels: np.ndarray, seed: int, optimizer_seed: int = 260930
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the original generator/optimizer split (primary seed 260928).

    Generator selects half per rule using seed+1. The optimizer permutes only
    that selection using optimizer_seed (260930), taking 128 train and 128 validation. The entire
    heldout half (256/rule) remains test, in its original index order.
    """
    selection_rng = np.random.default_rng(seed + 1)
    optimizer_rng = np.random.default_rng(optimizer_seed)
    train, val, test = [], [], []
    for rule in range(8):
        ids = selection_rng.permutation(np.flatnonzero(labels == rule))
        if len(ids) != 512:
            raise ValueError("Expected original 512 generated pairs per rule")
        available = optimizer_rng.permutation(np.sort(ids[:256]))
        train.append(available[:128])
        val.append(available[128:])
        test.append(np.sort(ids[256:]))
    groups = tuple(np.stack(part) for part in (train, val, test))
    if len(np.unique(np.concatenate([part.ravel() for part in groups]))) != len(labels):
        raise ValueError("Split overlap or missing pair")
    return groups


def centered_pca_from_moments(total: np.ndarray, gram: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Descending orthonormal PCs of centered TRAIN rows, without saving rows."""
    covariance_sum = gram - np.outer(total, total) / count
    eigenvalues, eigenvectors = np.linalg.eigh((covariance_sum + covariance_sum.T) / 2)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvectors[:, order].T, np.sqrt(np.maximum(eigenvalues[order], 0))


def verify_original_anchor(data: dict, splits: tuple[np.ndarray, ...], manifest: dict, anchor_root: Path) -> dict:
    """Require byte-identical source data/split IDs for the paper-seed anchor.

    The 16-step source shock is identical across models. Only the native hidden
    edit token's physical width changes with the adapter.
    """
    anchor = manifest["anchor_artifacts"]
    dataset_path, split_path = anchor_root / anchor["dataset_path"], anchor_root / anchor["split_path"]
    if sha256_file(dataset_path) != anchor["dataset_sha256"] or sha256_file(split_path) != anchor["split_sha256"]:
        raise ValueError("Original anchor artifacts differ from frozen hashes")
    checked = list(DATA_KEYS)
    with h5py.File(dataset_path) as original:
        if not all(np.array_equal(data[key], original[key][:]) for key in checked):
            raise ValueError("Regenerated paper-seed trajectories differ from original artifact")
    with np.load(split_path) as original:
        labels = data["rule_labels"]
        rng = np.random.default_rng(manifest["optimizer_seed"])
        expected = ([], [], [])
        for rule in range(8):
            available = rng.permutation(np.flatnonzero(original["selection_mask"] & (labels == rule)))
            expected[0].append(available[:128])
            expected[1].append(available[128:256])
            expected[2].append(np.flatnonzero(original["heldout_mask"] & (labels == rule)))
        if not all(np.array_equal(np.stack(part), current) for part, current in zip(expected, splits, strict=True)):
            raise ValueError("Regenerated train/validation/test IDs differ from original paper split")
    return {
        "verified_keys": checked,
        "exact_split_ids": True,
        "dataset_sha256": anchor["dataset_sha256"],
        "split_sha256": anchor["split_sha256"],
    }


def score_forecasts(
    quantiles: np.ndarray,
    reference: np.ndarray,
    target_effect: np.ndarray,
    desired_future: np.ndarray,
    norms: np.ndarray | None = None,
) -> np.ndarray:
    median = np.asarray(quantiles[:, :, DEFAULT_QUANTILE_LEVELS.index(0.5)], dtype=np.float64)
    effect = median - np.asarray(reference, dtype=np.float64)
    truth = np.asarray(target_effect, dtype=np.float64)
    denominator = np.maximum(np.mean(np.abs(truth), axis=1), 1e-12)
    truth_rms = np.maximum(np.sqrt(np.mean(truth**2, axis=1)), 1e-12)
    projection = np.sum(effect * truth, axis=1) / np.maximum(np.sum(truth**2, axis=1), 1e-12)
    mae = np.mean(np.abs(effect - truth), axis=1)
    result = np.stack(
        (
            mae,
            mae / denominator,
            projection,
            projection > 0,
            np.sqrt(np.mean(effect**2, axis=1)) / truth_rms,
            np.sqrt(np.mean((effect - projection[:, None] * truth) ** 2, axis=1)) / truth_rms,
            np.mean(np.abs(median - desired_future), axis=1),
            np.zeros(len(median)) if norms is None else norms[:, 0],
            np.zeros(len(median)) if norms is None else norms[:, 1],
        ),
        axis=1,
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction or metric; do not silently exclude pairs")
    return result.astype(np.float32)


def policy_groups(names: list[str]) -> dict[str, list[str]]:
    """Rank selection competes over K; random draws remain separate policies."""
    groups = {}
    for name in names:
        if name.startswith("sae_k"):
            group = "sae"
        elif name.startswith("pca_variance_k"):
            group = "pca_variance"
        elif name.startswith("pca_contrast_k"):
            group = "pca_contrast"
        elif name.startswith("random_decoder_k"):
            group = "random_decoder_" + name.rsplit("_", 1)[1]
        else:
            group = name
        groups.setdefault(group, []).append(name)
    return groups


def freeze_policies(names: list[str], gains: list[float], val_scores: np.ndarray) -> dict[str, dict]:
    """Choose once using validation error only, deterministic ties prefer smaller K/gain."""
    errors = val_scores[..., METRICS.index("effect_mae")].mean(axis=-1)
    policies = {}
    for group, candidates in policy_groups(names).items():
        choices = [
            (float(errors[names.index(name), g]), name, float(gain))
            for name in candidates
            for g, gain in enumerate(gains)
        ]
        error, name, gain = min(choices, key=lambda item: (item[0], item[2], item[1]))
        policies[group] = {"direction": name, "gain": gain, "validation_error": error, "candidate_count": len(choices)}
    # Per-K comparisons select only gain, and never borrow a favorable random draw.
    for i, name in enumerate(names):
        g = int(np.argmin(errors[i]))
        policies[f"fixed_rank/{name}"] = {
            "direction": name,
            "gain": float(gains[g]),
            "validation_error": float(errors[i, g]),
            "candidate_count": len(gains),
        }
    return policies


def _setup(sae_path: Path, device: str):
    torch.set_float32_matmul_precision("highest")
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    setup = setup_model(sae_path=sae_path, model_device=device, sae_device=device)
    setup.adapter.eval()
    return setup


def _provenance(setup) -> dict:
    config = getattr(setup.adapter.model, "config", None)
    return {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_id": setup.adapter.model_id,
        "model_revision": getattr(config, "_commit_hash", None),
        "activation_key": setup.activation_key,
        "sae_hashes": {path.name: sha256_file(path) for path in sorted(setup.sae_path.iterdir()) if path.is_file()},
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "model_parameter_dtype": str(next(setup.adapter.model.parameters()).dtype),
        "sae_parameter_dtype": str(next(setup.sae.parameters()).dtype),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_model": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def prepare_cache(
    manifest_path: Path,
    sae_path: Path,
    output_path: Path,
    *,
    seed: int,
    device: str,
    anchor_root: Path,
    batch_size: int = 64,
):
    """Capture TRAIN only; fit one global, centered PCA basis on all observed tokens."""
    start = time.monotonic()
    manifest, manifest_hash = read_manifest(manifest_path)
    if seed not in manifest["dgp_seeds"]:
        raise ValueError("Seed is absent from frozen manifest")
    setup = _setup(sae_path, device)
    adapter = setup.adapter
    data = generate(samples_per_rule=512, seed=seed)
    train, val, test = make_splits(data["rule_labels"], seed, manifest["optimizer_seed"])
    anchor_verification = (
        verify_original_anchor(data, (train, val, test), manifest, anchor_root)
        if seed == manifest["anchor_seed"]
        else None
    )
    ids = train.ravel()
    width = setup.d_in
    total = np.zeros(width, dtype=np.float64)
    gram = np.zeros((width, width), dtype=np.float64)
    count = 0
    final = {side: np.empty((len(ids), width), dtype=np.float32) for side in ("control", "treated")}
    n_special = adapter.n_special_for(128)
    for side in final:
        for start_id in range(0, len(ids), batch_size):
            batch_ids = ids[start_id : start_id + batch_size]
            contexts = data[f"context_{side}"][batch_ids]
            _, hidden = forecast_capture(adapter, contexts, activation_key=setup.activation_key, horizon=128)
            observed = hidden[:, : hidden.shape[1] - n_special]
            final[side][start_id : start_id + len(batch_ids)] = observed[:, -1]
            valid = adapter.token_valid_mask(torch.as_tensor(contexts)).cpu().numpy()
            if valid.shape != observed.shape[:2]:
                raise ValueError("Observed token grid and adapter validity mask differ")
            rows = observed[valid].astype(np.float64)
            if not np.isfinite(rows).all():
                raise ValueError("TRAIN hidden states must be finite")
            total += rows.sum(axis=0)
            gram += rows.T @ rows
            count += len(rows)
    pcs, singular = centered_pca_from_moments(total, gram, count)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as handle:
        handle.attrs.update(
            {
                "manifest_sha256": manifest_hash,
                "manifest_json": json.dumps(manifest, sort_keys=True),
                "provenance_json": json.dumps(_provenance(setup), sort_keys=True),
                "seed": seed,
                "source_patch_size": 16,
                "native_edit_patch_size": adapter.patch_size,
                "pca_train_token_rows": count,
                "pca_basis_description": "Centered ALL observed data tokens of TRAIN control+treated contexts; no validation or test rows",
                "created_utc": utc_now(),
                "anchor_verification_json": json.dumps(anchor_verification, sort_keys=True),
            }
        )
        for key in DATA_KEYS:
            handle.create_dataset(key, data=data[key], compression="gzip", compression_opts=1)
        for key, value in (
            ("train_ids", train),
            ("val_ids", val),
            ("test_ids", test),
            ("pca_basis", pcs),
            ("pca_singular_values", singular),
            ("pca_mean", total / count),
        ):
            handle.create_dataset(key, data=value)
        for side, hidden in final.items():
            handle.create_dataset(
                f"train_{side}_hidden", data=hidden.reshape(8, 128, width), compression="gzip", compression_opts=1
            )
        handle.attrs["runtime_seconds"] = time.monotonic() - start
    print(
        json.dumps({"prepared": str(output_path), "pca_rows": count, "seconds": time.monotonic() - start}), flush=True
    )


def _capture_batches(setup, contexts: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    quantiles, finals = [], []
    n_special = setup.adapter.n_special_for(128)
    for start in range(0, len(contexts), batch_size):
        q, hidden = forecast_capture(
            setup.adapter, contexts[start : start + batch_size], activation_key=setup.activation_key, horizon=128
        )
        quantiles.append(q)
        finals.append(hidden[:, hidden.shape[1] - n_special - 1])
    return np.concatenate(quantiles), np.concatenate(finals)


def _edited_batches(
    setup, contexts, batch_size, *, vector=None, gain=1.0, orientation=None, delete_indices=None, random_unit=None
):
    quantiles = np.empty((len(contexts), 128, len(DEFAULT_QUANTILE_LEVELS)), dtype=np.float32)
    norms = np.zeros((len(contexts), 2), dtype=np.float32)
    orientation = np.ones(len(contexts), dtype=np.int8) if orientation is None else orientation
    for sign in np.unique(orientation):
        ids = np.flatnonzero(orientation == sign)
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start : start + batch_size]
            diagnostics = []
            quantiles[batch_ids] = forecast_edit(
                setup.adapter,
                contexts[batch_ids],
                activation_key=setup.activation_key,
                horizon=128,
                direction=vector,
                alpha=gain * int(sign),
                sae=setup.sae if delete_indices is not None else None,
                delete_indices=delete_indices,
                deletion_control_direction=random_unit,
                edit_diagnostics=diagnostics,
            )
            norms[batch_ids, 0] = np.concatenate([item["series_l2"] for item in diagnostics])
            norms[batch_ids, 1] = np.concatenate([item["per_token_l2"] for item in diagnostics])
    return quantiles, norms


def _evaluate_group(
    handle, setup, data, train_ids, val_ids, test_ids, directions, scale, manifest, batch_size, *, reversal
):
    names = list(directions)
    val_gains = list(map(float, manifest["absolute_gains"]))
    test_gains = sorted({0.0, *val_gains, *(-gain for gain in val_gains)})
    handle.attrs["directions_json"] = json.dumps(
        {name: item.metadata for name, item in directions.items()}, sort_keys=True
    )
    handle.create_dataset("direction_units", data=np.stack([directions[name].unit for name in names]))
    handle.attrs["reference_scale"] = scale
    handle.attrs["direction_names_json"] = json.dumps(names)
    handle.attrs["metrics_json"] = json.dumps(METRICS)
    handle.create_dataset("train_fit_ids", data=train_ids)
    val_orientation = (
        np.where(data["rule_labels"][val_ids] % 2 == 0, 1, -1) if reversal else np.ones(len(val_ids), dtype=np.int8)
    )
    test_orientation = (
        np.where(data["rule_labels"][test_ids] % 2 == 0, 1, -1) if reversal else np.ones(len(test_ids), dtype=np.int8)
    )
    selected_policies = None
    forecast_count = 0
    for split, ids, gains, orientation in (
        ("validation", val_ids, val_gains, val_orientation),
        ("test", test_ids, test_gains, test_orientation),
    ):
        if split == "test":
            handle.attrs["test_started_utc"] = utc_now()
            handle.file.flush()
        group = handle.create_group(split)
        group.create_dataset("pair_ids", data=ids)
        group.create_dataset("rule_labels", data=data["rule_labels"][ids])
        group.create_dataset("gains", data=gains)
        group.create_dataset("orientation", data=orientation)
        clean, _ = _capture_batches(setup, data["context_control"][ids], batch_size)
        treated, treated_final = _capture_batches(setup, data["context_treated"][ids], batch_size)
        forecast_count += 2 * len(ids)
        clean_median = clean[:, :, DEFAULT_QUANTILE_LEVELS.index(0.5)]
        target = data["oracle_effect"][ids]
        desired = data["oracle_future_treated"][ids]
        baseline = score_forecasts(clean, clean_median, target, desired)
        group.create_dataset("no_edit_scores", data=baseline)
        group.create_dataset(
            "input_counterfactual_scores", data=score_forecasts(treated, clean_median, target, desired)
        )
        scores = group.create_dataset(
            "scores",
            shape=(len(names), len(gains), len(ids), len(METRICS)),
            dtype="f4",
            chunks=(1, 1, min(128, len(ids)), len(METRICS)),
            compression="gzip",
            compression_opts=1,
        )
        saved = group.create_group("selected_forecasts") if split == "test" else None
        if saved is not None:
            saved.create_dataset("no_edit", data=clean, compression="gzip", compression_opts=1)
        for i, name in enumerate(names):
            for a, gain in enumerate(gains):
                if gain == 0:
                    scores[i, a] = baseline
                    q = clean
                else:
                    q, norms = _edited_batches(
                        setup,
                        data["context_control"][ids],
                        batch_size,
                        vector=directions[name].unit * scale,
                        gain=gain,
                        orientation=orientation,
                    )
                    forecast_count += len(ids)
                    scores[i, a] = score_forecasts(q, clean_median, target, desired, norms)
                if saved is not None:
                    for policy, choice in selected_policies.items():
                        if policy.startswith("fixed_rank/") or choice["direction"] != name or choice["gain"] != gain:
                            continue
                        if gain == 0:
                            saved[policy] = saved["no_edit"]
                        else:
                            saved.create_dataset(policy, data=q, compression="gzip", compression_opts=1)
            handle.file.flush()
        if split == "validation":
            selected_policies = freeze_policies(names, gains, scores[:])
            text = json.dumps(selected_policies, sort_keys=True)
            handle.attrs["selection_json"] = text
            handle.attrs["selection_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            handle.attrs["selection_frozen_utc"] = utc_now()
            handle.file.flush()
            print(
                json.dumps(
                    {
                        "selection_frozen": handle.name,
                        "sha256": handle.attrs["selection_sha256"],
                        "utc": handle.attrs["selection_frozen_utc"],
                    }
                ),
                flush=True,
            )
        else:
            deletion = group.create_group("deletion")
            treated_median = treated[:, :, DEFAULT_QUANTILE_LEVELS.index(0.5)]
            deletion.create_dataset(
                "no_delete_scores",
                data=score_forecasts(treated, treated_median, -target, data["oracle_future_control"][ids]),
            )
            parameter = next(setup.sae.parameters())
            with torch.no_grad():
                codes = (
                    setup.sae.encode(torch.as_tensor(treated_final, device=parameter.device, dtype=torch.float32))
                    .cpu()
                    .numpy()
                )
            for k in manifest["ks"]:
                indices = directions[f"sae_k{k}"].metadata["indices"]
                kg = deletion.create_group(f"k{k}")
                kg.create_dataset("active", data=np.any(np.abs(codes[:, indices]) > 1e-8, axis=1))
                q, norms = _edited_batches(setup, data["context_treated"][ids], batch_size, delete_indices=indices)
                forecast_count += len(ids)
                kg.create_dataset(
                    "sae_scores",
                    data=score_forecasts(q, treated_median, -target, data["oracle_future_control"][ids], norms),
                )
                random_scores = kg.create_dataset(
                    "random_matched_norm_scores",
                    shape=(manifest["random_decoder_draws"], len(ids), len(METRICS)),
                    dtype="f4",
                    compression="gzip",
                    compression_opts=1,
                )
                for repeat in range(manifest["random_decoder_draws"]):
                    unit = directions[f"random_decoder_k{k}_r{repeat}"].unit
                    fallback = np.linalg.norm(unit) < 1e-8
                    if fallback:
                        unit = directions[f"random_isotropic_r{repeat}"].unit
                    q, norms = _edited_batches(
                        setup, data["context_treated"][ids], batch_size, delete_indices=indices, random_unit=unit
                    )
                    forecast_count += len(ids)
                    random_scores[repeat] = score_forecasts(
                        q, treated_median, -target, data["oracle_future_control"][ids], norms
                    )
                    random_scores.attrs[f"draw{repeat}_zero_decoder_fallback"] = fallback
    handle.attrs["forecast_contexts"] = forecast_count


def evaluate_task(
    manifest_path: Path,
    cache_path: Path,
    sae_path: Path,
    output_path: Path,
    *,
    family: int,
    arm: str,
    device: str,
    batch_size: int = 64,
):
    start = time.monotonic()
    manifest, manifest_hash = read_manifest(manifest_path)
    if family not in range(4) or arm not in ("independent", "reversal"):
        raise ValueError("Unknown family or training arm")
    with h5py.File(cache_path) as cache:
        if cache.attrs["manifest_sha256"] != manifest_hash:
            raise ValueError("Cache and evaluation manifest differ")
        data = {key: cache[key][:] for key in DATA_KEYS}
        train, val, test = (cache[key][:] for key in ("train_ids", "val_ids", "test_ids"))
        train_control, train_treated = (cache[key][:] for key in ("train_control_hidden", "train_treated_hidden"))
        basis, singular = cache["pca_basis"][:], cache["pca_singular_values"][:]
        seed = int(cache.attrs["seed"])
        cached_provenance = json.loads(cache.attrs["provenance_json"])
    setup = _setup(sae_path, device)
    provenance = _provenance(setup)
    if provenance["sae_hashes"] != cached_provenance["sae_hashes"]:
        raise ValueError("SAE changed after TRAIN cache preparation")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as handle:
        handle.attrs.update(
            {
                "manifest_sha256": manifest_hash,
                "manifest_json": json.dumps(manifest, sort_keys=True),
                "cache_sha256": sha256_file(cache_path),
                "provenance_json": json.dumps(provenance, sort_keys=True),
                "seed": seed,
                "family": family,
                "arm": arm,
                "started_utc": utc_now(),
            }
        )
        positive = family * 2
        fit_rules = (positive,) if arm == "reversal" else (positive, positive + 1)
        for rule in fit_rules:
            rules = (positive, positive + 1) if arm == "reversal" else (rule,)
            directions, scale = fit_directions(
                train_control[rule],
                train_treated[rule],
                setup.sae,
                ks=tuple(manifest["ks"]),
                seed=seed + 10000 * (arm == "reversal") + rule,
                random_repeats=manifest["random_decoder_draws"],
                isotropic_repeats=manifest["isotropic_draws"],
                pca_basis=basis,
                pca_singular_values=singular,
            )
            group = handle.create_group("family" if arm == "reversal" else f"rule_{rule}")
            _evaluate_group(
                group,
                setup,
                data,
                train[rule],
                np.concatenate([val[r] for r in rules]),
                np.concatenate([test[r] for r in rules]),
                directions,
                scale,
                manifest,
                batch_size,
                reversal=arm == "reversal",
            )
        handle.attrs["runtime_seconds"] = time.monotonic() - start
        handle.attrs["completed_utc"] = utc_now()
        handle.attrs["cuda_peak_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0
        )
    print(json.dumps({"completed": str(output_path), "seconds": time.monotonic() - start}), flush=True)
