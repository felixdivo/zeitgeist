"""Export frozen VAL curves and selections, preserving unevaluated/invalid flags."""

import csv
import json
import re

import h5py

from rebuttal.steering.paths import RUN_ROOT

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
p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
plan = json.loads((p / "phase2_plan.v1.json").read_text())
rows = []
policies = []
for task in plan["tasks"]:
    name = task["name"]
    phase1 = p / "val_v1" / name / "validation.h5"
    src = (p / "phase2_val_v1" / name / "validation.h5") if task["triggered_groups"] else phase1
    with h5py.File(phase1) as f1, h5py.File(src) as f:
        for group in f:
            g = f[group]
            oldg = f1[group]
            names = json.loads(g.attrs["direction_names_json"])
            gains = g["gains"][:].tolist()
            scores = g["final_scores"][:]
            valid = g["final_valid"][:]
            extended = bool(f1.attrs["extended_all_groups_64_128"])
            triggered = bool(task["triggered_groups"].get(group))

            def evaluated(alpha, extended=extended, triggered=triggered):
                return alpha <= 32 or (alpha in (64, 128) and extended) or (alpha in (256, 512, 1024) and triggered)

            for i, direction in enumerate(names):
                m = re.match(r"^(sae|pca_variance|pca_contrast|random_decoder)_k(1|3|5)(?:_r(\d+))?$", direction)
                family = m.group(1) if m else direction.split("_r")[0]
                rank = int(m.group(2)) if m else ""
                draw = (
                    int(m.group(3))
                    if m and m.group(3) is not None
                    else (int(direction.rsplit("_r", 1)[1]) if direction.startswith("random_isotropic_r") else "")
                )
                for j, gain in enumerate(gains):
                    e = evaluated(gain)
                    v = bool(valid[i, j])
                    assert not v or e
                    row = {
                        "model": "chronos2",
                        "fit_seed": task["seed"],
                        "family": task["family"],
                        "arm": task["arm"],
                        "group": group,
                        "method": family,
                        "K": rank,
                        "draw": draw,
                        "direction": direction,
                        "gain": gain,
                        "evaluated": int(e),
                        "valid": int(v),
                        "pair_count": scores.shape[2],
                    }
                    row.update(
                        {
                            "val_" + metric: float(scores[i, j, :, z].mean()) if v else ""
                            for z, metric in enumerate(METRICS)
                        }
                    )
                    rows.append(row)
            versioned = {
                "old": json.loads(g.attrs["old_selection_json"]),
                "phase1": json.loads(oldg.attrs["selection_json"]),
                "final": json.loads(g.attrs["selection_json"]),
            }
            for version, selections in versioned.items():
                for family, v in selections.items():
                    policies.append(
                        {
                            "fit_seed": task["seed"],
                            "family": task["family"],
                            "arm": task["arm"],
                            "group": group,
                            "policy_version": version,
                            "method": family,
                            **v,
                        }
                    )


def write(path, data):
    with (p / path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


write("val_gain_curves.v1.csv", rows)
write("val_policies.v1.csv", policies)
print(json.dumps({"curve_rows": len(rows), "policy_rows": len(policies), "scope": "VAL only"}))
