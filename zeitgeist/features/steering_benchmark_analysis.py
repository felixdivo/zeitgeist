"""Paired, rule/seed-stratified summaries of completed frozen steering tasks."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from zeitgeist.features.steering_benchmark import METRICS, read_manifest, utc_now


def paired_stratified_bootstrap(strata: list[np.ndarray], *, draws: int = 2000, seed: int = 9501):
    """Equal-stratum means; shared multinomial weights preserve method pairing.

    Each stratum is one fixed DGP seed/rule and has shape (pairs, methods, metrics).
    Resample examples within strata; this is conditional on these trained SAE weights.
    """
    if not strata or min(len(part) for part in strata) < 1:
        raise ValueError("Bootstrap needs nonempty rule/seed strata")
    shape = strata[0].shape[1:]
    if any(part.shape[1:] != shape or not np.isfinite(part).all() for part in strata):
        raise ValueError("Bootstrap strata must have aligned finite methods/metrics")
    rng = np.random.default_rng(seed)
    mean = np.mean([part.mean(axis=0, dtype=np.float64) for part in strata], axis=0)
    boot = np.zeros((draws, *shape), dtype=np.float64)
    for part in strata:
        weights = rng.multinomial(len(part), np.full(len(part), 1 / len(part)), size=draws)
        boot += (weights @ part.reshape(len(part), -1)).reshape(draws, *shape) / len(part) / len(strata)
    return mean, np.quantile(boot, [0.025, 0.975], axis=0), boot


def _keep_policy(name: str) -> bool:
    return not name.startswith("fixed_rank/") or name.startswith(
        ("fixed_rank/sae_k", "fixed_rank/pca_", "fixed_rank/random_decoder_k")
    )


def _mean_draw_columns(columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    for prefix in ("random_decoder_r", "random_isotropic_r"):
        names = [name for name in columns if name.startswith(prefix)]
        columns[prefix.rstrip("r").rstrip("_") + "_mean"] = np.mean([columns[name] for name in names], axis=0)
    for k in (1, 3, 5):
        prefix = f"fixed_rank/random_decoder_k{k}_r"
        columns[f"fixed_rank/random_decoder_k{k}_mean"] = np.mean(
            [value for name, value in columns.items() if name.startswith(prefix)], axis=0
        )
    return columns


def _extract_group(group):
    names = json.loads(group.attrs["direction_names_json"])
    policies = json.loads(group.attrs["selection_json"])
    test = group["test"]
    gains = test["gains"][:].tolist()
    proper, wrong = {}, {}
    for policy, choice in policies.items():
        if not _keep_policy(policy):
            continue
        i = names.index(choice["direction"])
        proper[policy] = test["scores"][i, gains.index(choice["gain"])]
        wrong[policy] = test["scores"][i, gains.index(-choice["gain"])]
    for target in (proper, wrong):
        target["no_edit"] = test["no_edit_scores"][:]
        target["input_counterfactual"] = test["input_counterfactual_scores"][:]
        _mean_draw_columns(target)
    curve = test["scores"][:].mean(axis=2, dtype=np.float64)
    curve_columns = {name: curve[i] for i, name in enumerate(names) if not name.startswith("random_")}
    for k in (1, 3, 5):
        picks = [i for i, name in enumerate(names) if name.startswith(f"random_decoder_k{k}_r")]
        curve_columns[f"random_decoder_k{k}_mean"] = curve[picks].mean(axis=0)
    picks = [i for i, name in enumerate(names) if name.startswith("random_isotropic_r")]
    curve_columns["random_isotropic_mean"] = curve[picks].mean(axis=0)
    deletion = {}
    for k in (1, 3, 5):
        kg = test[f"deletion/k{k}"]
        deletion[k] = {
            "active": kg["active"][:],
            "sae": kg["sae_scores"][:],
            "random_mean": kg["random_matched_norm_scores"][:].mean(axis=0),
            "random_draws": kg["random_matched_norm_scores"][:],
            "no_delete": test["deletion/no_delete_scores"][:],
        }
    return proper, wrong, deletion, test["rule_labels"][:], gains, curve_columns, policies


def summarize_suite(manifest_path: Path, model_dir: Path, output_path: Path, *, draws: int = 2000):
    manifest, manifest_hash = read_manifest(manifest_path)
    result = {
        "created_utc": utc_now(),
        "manifest_sha256": manifest_hash,
        "model_dir": str(model_dir),
        "bootstrap": {
            "draws": draws,
            "seed": 9501,
            "scheme": "paired examples within fixed DGPseed/rule strata; equal rule and seed macro; conditional on current SAE weights; pointwise95%CI, no multiplicity correction",
        },
        "arms": {},
    }
    for arm in ("independent", "reversal"):
        strata = {"proper": [], "wrong": []}
        stratum_labels = []
        curve_strata = []
        deletion_strata = {k: [] for k in (1, 3, 5)}
        policies_record = []
        method_names = None
        input_paths = []
        for seed in manifest["dgp_seeds"]:
            for family in range(4):
                path = model_dir / f"seed{seed}-family{family}-{arm}.h5"
                with h5py.File(path) as handle:
                    if "completed_utc" not in handle.attrs or handle.attrs["manifest_sha256"] != manifest_hash:
                        raise ValueError(f"Incomplete task or wrong manifest: {path}")
                    input_paths.append(str(path))
                    for group in handle.values():
                        proper, wrong, deletion, rules, gains, curves, policies = _extract_group(group)
                        current_names = sorted(proper)
                        if method_names is not None and current_names != method_names:
                            raise ValueError("Policy columns differ across rules/seeds")
                        method_names = current_names
                        policies_record.append(
                            {
                                "seed": seed,
                                "family": family,
                                "group": group.name,
                                "selection_sha256": group.attrs["selection_sha256"],
                                "selection_frozen_utc": group.attrs["selection_frozen_utc"],
                                "test_started_utc": group.attrs["test_started_utc"],
                                "policies": policies,
                            }
                        )
                        for rule in np.unique(rules):
                            mask = rules == rule
                            for label, columns in (("proper", proper), ("wrong", wrong)):
                                strata[label].append(np.stack([columns[name][mask] for name in method_names], axis=1))
                            stratum_labels.append({"seed": seed, "rule": int(rule), "n": int(mask.sum())})
                            for k, values in deletion.items():
                                deletion_strata[k].append(
                                    {
                                        key: value[:, mask] if key == "random_draws" else value[mask]
                                        for key, value in values.items()
                                    }
                                )
                        # Each group contains either one rule or a balanced sign pair;
                        # averaging group curves therefore preserves equal-rule weight.
                        curve_strata.append(curves)
        arm_result = {
            "input_paths": input_paths,
            "n_test_pairs": sum(part["n"] for part in stratum_labels),
            "strata": stratum_labels,
            "policies": policies_record,
        }
        for orientation in ("proper", "wrong"):
            mean, ci, boot = paired_stratified_bootstrap(strata[orientation], draws=draws)
            rows = []
            for i, name in enumerate(method_names):
                rows.append(
                    {
                        "method": name,
                        "metrics": {
                            metric: {"mean": float(mean[i, m]), "ci95": ci[:, i, m].tolist()}
                            for m, metric in enumerate(METRICS)
                        },
                        "by_stratum": [
                            dict(label, **{metric: float(part[:, i, m].mean()) for m, metric in enumerate(METRICS)})
                            for label, part in zip(stratum_labels, strata[orientation], strict=True)
                        ],
                    }
                )
            comparisons = []
            comparison_pairs = [
                ("sae", name)
                for name in (
                    "pca_variance",
                    "pca_contrast",
                    "raw",
                    "residual",
                    "sae_full",
                    "random_decoder_mean",
                    "random_isotropic_mean",
                )
            ]
            for k in (1, 3, 5):
                comparison_pairs.extend(
                    (f"fixed_rank/sae_k{k}", other)
                    for other in (
                        f"fixed_rank/pca_variance_k{k}",
                        f"fixed_rank/pca_contrast_k{k}",
                        f"fixed_rank/random_decoder_k{k}_mean",
                    )
                )
            for sae, other in comparison_pairs:
                i, j = method_names.index(sae), method_names.index(other)
                for metric in ("effect_mae", "effect_mae_relative"):
                    m = METRICS.index(metric)
                    comparisons.append(
                        {
                            "sae": sae,
                            "other": other,
                            "metric": metric,
                            "difference_other_minus_sae": float(mean[j, m] - mean[i, m]),
                            "paired_ci95": np.quantile(boot[:, j, m] - boot[:, i, m], [0.025, 0.975]).tolist(),
                        }
                    )
            arm_result[orientation] = {"rows": rows, "comparisons": comparisons}
        arm_result["gain_curves"] = {
            name: {
                "signed_gains_relative_to_correct_orientation": gains,
                "metrics": {
                    metric: np.mean([part[name][:, m] for part in curve_strata], axis=0).tolist()
                    for m, metric in enumerate(METRICS)
                },
            }
            for name in curve_strata[0]
        }
        arm_result["deletion"] = {}
        for k, parts in deletion_strata.items():
            population_results = {}
            for population in ("all", "active"):
                selected = []
                counts = []
                for label, part in zip(stratum_labels, parts, strict=True):
                    mask = np.ones(len(part["active"]), dtype=bool) if population == "all" else part["active"]
                    counts.append({**label, "n_population": int(mask.sum())})
                    if mask.any():
                        selected.append(
                            np.stack([part[name][mask] for name in ("sae", "random_mean", "no_delete")], axis=1)
                        )
                if selected:
                    mean, ci, _ = paired_stratified_bootstrap(selected, draws=draws)
                    population_results[population] = {
                        "n": sum(item["n_population"] for item in counts),
                        "nonempty_rule_seed_strata": len(selected),
                        "total_rule_seed_strata": len(parts),
                        "counts": counts,
                        "macro_definition": "equal weight to nonempty rule/seed strata; active strata with no active examples are undefined and explicitly excluded",
                        "methods": {
                            name: {
                                metric: {"mean": float(mean[i, m]), "ci95": ci[:, i, m].tolist()}
                                for m, metric in enumerate(METRICS)
                            }
                            for i, name in enumerate(("sae", "random_mean", "no_delete"))
                        },
                    }
                else:
                    population_results[population] = {
                        "n": 0,
                        "nonempty_rule_seed_strata": 0,
                        "counts": counts,
                        "methods": None,
                    }
            arm_result["deletion"][f"k{k}"] = population_results
        result["arms"][arm] = arm_result
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps({"summary": str(output_path), "n_per_arm": result["arms"]["independent"]["n_test_pairs"]}),
        flush=True,
    )
