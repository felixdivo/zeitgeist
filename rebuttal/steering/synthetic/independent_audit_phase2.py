"""Independent phase2 raw-metric, trigger, selection, and query audit; no models."""

import argparse
import hashlib
import json

import h5py
import numpy as np

from rebuttal.steering.paths import RUN_ROOT
from rebuttal.steering.synthetic import independent_audit_val as math

ROOT = RUN_ROOT
LANE = ROOT / "runs/synthetic_alpha_search_20261113"


def audit(name):
    dest = LANE / "phase2_val_v1" / name
    ledger = json.loads((dest / "ledger.json").read_text())
    assert ledger["status"] == "complete"
    seed = int(name.split("-")[0][4:])
    prior_path = LANE / "val_v1" / name / "validation.h5"
    report = {"name": name, "status": "PASS", "ledger": ledger, "groups": []}
    triggered_pairs = 0
    with (
        h5py.File(dest / "validation.h5") as new,
        h5py.File(prior_path) as prior,
        h5py.File(ROOT / f"runs/controls/full/chronos2/cache-seed{seed}.h5") as cache,
    ):
        assert new.attrs["phase1_sha256"] == hashlib.sha256(prior_path.read_bytes()).hexdigest()
        assert set(new) == set(prior)
        for key in new:
            g, pg = new[key], prior[key]
            names = json.loads(g.attrs["direction_names_json"])
            ids, gains = g["pair_ids"][:], g["gains"][:].tolist()
            old_gains = pg["gains"][:].tolist()
            previous = json.loads(pg.attrs["selection_json"])
            trigger = any(p["gain"] == 128.0 for k, p in previous.items() if not k.startswith("fixed_rank/"))
            assert bool(g.attrs["triggered"]) == trigger
            assert gains == [*old_gains, 256.0, 512.0, 1024.0]
            for field in ("pair_ids", "orientation", "direction_units"):
                np.testing.assert_array_equal(g[field][:], pg[field][:])
            assert g.attrs["reference_scale"] == pg.attrs["reference_scale"]
            assert g.attrs["phase1_selection_json"] == pg.attrs["selection_json"]
            score, valid = g["final_scores"][:], g["final_valid"][:]
            np.testing.assert_array_equal(score[:, : len(old_gains)], pg["final_scores"][:])
            np.testing.assert_array_equal(valid[:, : len(old_gains)], pg["final_valid"][:])
            np.testing.assert_array_equal(g["scores_incremental"][:], score)
            np.testing.assert_array_equal(g["valid_incremental"][:], valid)
            checked = 0
            if trigger:
                triggered_pairs += len(ids)
                assert g.attrs["reuse_parity"] == "PASS"
                raw = np.load(dest / f"{key}_baseline.npz")
                native = raw["clean"][:, :, 4].astype(np.float64)
                target = math.readrows(cache["oracle_effect"], ids)
                future = math.readrows(cache["oracle_future_treated"], ids)
                math.check_close(
                    math.primary_metrics(raw["clean"], native, target, future),
                    pg["baseline_scores"][:, :7],
                    "phase2 native",
                    rtol=1e-5,
                    atol=1e-7,
                )
                math.check_close(
                    math.primary_metrics(raw["counterfactual"], native, target, future),
                    pg["counterfactual_scores"][:, :7],
                    "phase2 counterfactual",
                    rtol=1e-5,
                    atol=1e-7,
                )
                for z, n in enumerate(("sae_k1", "pca_variance_k1", "raw", "random_decoder_k1_r0")):
                    q = g["old_gain1_parity/q"][z]
                    math.check_close(
                        math.primary_metrics(q, native, target, future),
                        g["old_gain1_parity"][n][:, :7],
                        "phase2 edited raw parity",
                    )
                    math.check_close(
                        g["old_gain1_parity"][n][:],
                        pg["final_scores"][names.index(n), old_gains.index(1.0)],
                        "phase2 archived parity",
                        rtol=1e-5,
                        atol=1e-7,
                    )
                for i, n in enumerate(names):
                    norm = np.linalg.norm(
                        (g["direction_units"][i] * float(g.attrs["reference_scale"])).astype(np.float64)
                    )
                    for j, gain in enumerate((256.0, 512.0, 1024.0)):
                        k = len(old_gains) + j
                        q = g["new_gain_quantiles"][i, j]
                        if valid[i, k]:
                            assert np.isfinite(q).all() and np.isfinite(score[i, k]).all()
                            math.check_close(
                                math.primary_metrics(q, native, target, future),
                                score[i, k, :, :7],
                                "phase2 new-gain metrics",
                            )
                            math.check_close(
                                score[i, k, :, 7:], gain * norm, "phase2 actual norm", rtol=2e-5, atol=1e-5
                            )
                            checked += len(ids)
                        else:
                            assert np.isnan(score[i, k]).all()
                            assert any(
                                x["group"] == key and x["direction"] == n and x["gain"] == gain
                                for x in ledger["invalid_candidates"]
                            )
            else:
                assert not valid[:, len(old_gains) :].any()
                assert np.isnan(score[:, len(old_gains) :]).all()
            families = {}
            for i, n in enumerate(names):
                families.setdefault(math.group_name(n), []).append(i)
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
            selected = json.loads(g.attrs["selection_json"])
            assert selected == expected
            assert hashlib.sha256(g.attrs["selection_json"].encode()).hexdigest() == g.attrs["selection_sha256"]
            report["groups"].append(
                {
                    "group": key,
                    "triggered": trigger,
                    "pairs": len(ids),
                    "new_gain_metric_rows_recomputed": checked,
                    "policies": selected,
                    "selected_at_1024": [k for k, p in selected.items() if p["gain"] == 1024.0],
                }
            )
    if not ledger["invalid_candidates"]:
        assert ledger["completed_contexts"] == triggered_pairs * 162
    assert ledger["attempted_contexts"] == ledger["completed_contexts"] <= 45000
    assert ledger["edited_hook_rows"] == ledger["completed_contexts"] - 2 * triggered_pairs
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    a = p.parse_args()
    out = LANE / "independent_phase2_audit_v1"
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(audit(a.name), indent=2) + "\n")
    print(a.name, "PASS")
