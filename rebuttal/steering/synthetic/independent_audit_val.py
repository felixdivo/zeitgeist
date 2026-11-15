"""Read-only numerical/selection audit. No forecaster or SAE imports."""

import argparse
import hashlib
import json

import h5py
import numpy as np

from rebuttal.steering.paths import RUN_ROOT

ROOT = RUN_ROOT
LANE = ROOT / "runs/synthetic_alpha_search_20261113"
BASE = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
REUSED = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def readrows(ds, ids):
    order = np.argsort(ids)
    return ds[ids[order]][np.argsort(order)]


def primary_metrics(q, native_median, target, future):
    median = np.asarray(q[..., 4], dtype=np.float64)
    change = median - native_median
    target = np.asarray(target, dtype=np.float64)
    l1 = np.maximum(np.abs(target).mean(1), 1e-12)
    rms = np.maximum(np.linalg.norm(target, axis=1) / np.sqrt(target.shape[1]), 1e-12)
    projection = (change * target).sum(1) / np.maximum((target * target).sum(1), 1e-12)
    error = np.abs(change - target).mean(1)
    return np.column_stack(
        [
            error,
            error / l1,
            projection,
            projection > 0,
            np.linalg.norm(change, axis=1) / np.sqrt(target.shape[1]) / rms,
            np.linalg.norm(change - projection[:, None] * target, axis=1) / np.sqrt(target.shape[1]) / rms,
            np.abs(median - future).mean(1),
        ]
    )


def check_close(a, b, label, rtol=3e-6, atol=3e-7):
    if not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=False):
        raise AssertionError((label, float(np.nanmax(np.abs(np.asarray(a) - b)))))


def group_name(name):
    if name.startswith("sae_k"):
        return "sae"
    if name.startswith("pca_variance_k"):
        return "pca_variance"
    if name.startswith("pca_contrast_k"):
        return "pca_contrast"
    if name.startswith("random_decoder_k"):
        return "random_decoder_" + name.rsplit("_", 1)[1]
    return name


def audit(name):
    dest = LANE / "val_v1" / name
    ledger = json.loads((dest / "ledger.json").read_text())
    assert ledger["status"] == "complete" and ledger["reuse_parity"] == "PASS"
    seed = int(name.split("-")[0][4:])
    result = {"name": name, "status": "PASS", "ledger": ledger, "groups": []}
    with (
        h5py.File(dest / "validation.h5") as new,
        h5py.File(ROOT / f"runs/controls/full/chronos2/{name}.h5") as old,
        h5py.File(ROOT / f"runs/controls/full/chronos2/cache-seed{seed}.h5") as cache,
    ):
        total_rows = 0
        extension_required = False
        evaluated_gains = BASE + ([64.0, 128.0] if new.attrs["extended_all_groups_64_128"] else [])
        for key in new:
            g, original = new[key], old[key]
            ids = g["pair_ids"][:]
            total_rows += len(ids)
            np.testing.assert_array_equal(ids, original["validation/pair_ids"][:])
            np.testing.assert_array_equal(g["orientation"][:], original["validation/orientation"][:])
            np.testing.assert_array_equal(g["direction_units"][:], original["direction_units"][:])
            assert g.attrs["reference_scale"] == original.attrs["reference_scale"]
            names = json.loads(g.attrs["direction_names_json"])
            gains = g["gains"][:].tolist()
            score, valid = g["final_scores"][:], g["final_valid"][:]
            np.testing.assert_array_equal(g["scores_incremental"][:], score)
            np.testing.assert_array_equal(g["valid_incremental"][:], valid)
            assert len(names) == 52
            for j, gain in enumerate(gains):
                if gain not in evaluated_gains:
                    assert not valid[:, j].any() and np.isnan(score[:, j]).all()
                else:
                    assert np.isfinite(score[:, j][valid[:, j]]).all()
                    for i in np.flatnonzero(~valid[:, j]):
                        if gain not in REUSED:
                            matches = [
                                x
                                for x in ledger["invalid_candidates"]
                                if x["group"] == g.name and x["direction"] == names[i] and x["gain"] == gain
                            ]
                            assert matches and all((dest / x["file"]).is_file() for x in matches)
            for j, gain in enumerate(REUSED):
                np.testing.assert_array_equal(score[:, gains.index(gain)], original["validation/scores"][:, j])
            baseline = np.load(dest / f"{key}_baseline.npz")
            native = baseline["clean"][:, :, 4].astype(np.float64)
            target = readrows(cache["oracle_effect"], ids)
            future = readrows(cache["oracle_future_treated"], ids)
            check_close(
                primary_metrics(baseline["clean"], native, target, future),
                g["baseline_scores"][:, :7],
                "native metrics",
            )
            check_close(
                primary_metrics(baseline["counterfactual"], native, target, future),
                g["counterfactual_scores"][:, :7],
                "counterfactual metrics",
            )
            for n in g["old_gain1_parity"]:
                i, j = names.index(n), gains.index(1.0)
                q = g["new_gain_quantiles"][i, j]
                check_close(
                    primary_metrics(q, native, target, future),
                    g["old_gain1_parity"][n][:, :7],
                    "old gain replay metrics",
                )
                check_close(g["old_gain1_parity"][n][:], score[i, j], "old gain parity", rtol=1e-5, atol=1e-7)
            checked = 0
            for i in range(len(names)):
                direction_norm = np.linalg.norm(
                    (g["direction_units"][i] * g.attrs["reference_scale"]).astype(np.float64)
                )
                for j, gain in enumerate(gains):
                    if gain in REUSED or not valid[i, j]:
                        continue
                    q = g["new_gain_quantiles"][i, j]
                    assert q.shape == (len(ids), 128, 9) and np.isfinite(q).all()
                    check_close(primary_metrics(q, native, target, future), score[i, j, :, :7], "new gain metrics")
                    check_close(score[i, j, :, 7:], gain * direction_norm, "actual norm", rtol=2e-5, atol=1e-5)
                    checked += len(ids)
            families = {}
            for i, n in enumerate(names):
                families.setdefault(group_name(n), []).append(i)
                families["fixed_rank/" + n] = [i]
            expected = {}
            for family, members in families.items():
                choices = [
                    (float(score[i, j, :, 0].mean()), gains[j], names[i])
                    for i in members
                    for j in range(len(gains))
                    if valid[i, j]
                ]
                loss, gain, direction = min(choices)
                expected[family] = {
                    "validation_error": loss,
                    "gain": gain,
                    "direction": direction,
                    "candidate_count": len(choices),
                }
                base_choices = [x for x in choices if x[1] in BASE]
                extension_required |= min(base_choices)[1] == 32.0
            stored = json.loads(g.attrs["selection_json"])
            assert stored == expected
            assert hashlib.sha256(g.attrs["selection_json"].encode()).hexdigest() == g.attrs["selection_sha256"]
            active = [gains.index(x) for x in evaluated_gains]
            result["groups"].append(
                {
                    "group": key,
                    "pairs": len(ids),
                    "evaluated_gains": evaluated_gains,
                    "new_gain_pair_metrics_recomputed": checked,
                    "policies": stored,
                    "invalid_count": int((~valid[:, active]).sum()),
                    "selected_at_128": [n for n, p in stored.items() if p["gain"] == 128.0],
                }
            )
        assert bool(new.attrs["extended_all_groups_64_128"]) == extension_required
        if not ledger["invalid_candidates"]:
            assert ledger["attempted_contexts"] == total_rows * (2 + 4 + 52 * (9 if extension_required else 7))
        assert ledger["attempted_contexts"] == ledger["completed_contexts"] <= 125000
        assert ledger["edited_hook_rows"] == ledger["completed_contexts"] - 2 * total_rows
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    a = p.parse_args()
    out = LANE / "independent_val_audit_v1"
    out.mkdir(exist_ok=True)
    result = audit(a.name)
    (out / f"{a.name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(a.name, "PASS")
