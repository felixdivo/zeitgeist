"""Export every fixed old/final policy's fresh TEST scores; no model calls or selection."""

import csv
import gzip
import json

import h5py
import numpy as np

from rebuttal.steering.paths import RUN_ROOT

p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
plan = json.loads((p / "phase2_plan.v1.json").read_text())
mapping = {260928: 20261113, 20261106: 20261116, 20261107: 20261118}
metrics = (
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
summaries = []
keys = [
    "fit_seed",
    "fresh_seed",
    "family",
    "arm",
    "group",
    "rule",
    "pair_id",
    "version",
    "method",
    "sign",
    "action",
    "valid",
    *list(metrics),
]
with gzip.open(p / "fresh_per_case.v1.csv.gz", "wt", newline="") as gz:
    writer = csv.DictWriter(gz, fieldnames=keys)
    writer.writeheader()
    for task in plan["tasks"]:
        name = task["name"]
        fs = mapping[task["seed"]]
        path = p / "fresh_results_v1" / name / "fresh.h5"
        with np.load(p / "fresh_data_v1" / f"fresh_seed{fs}.npz") as d:
            lookup = {int(i): int(r) for i, r in zip(d["pair_ids"], d["rule_labels"], strict=False)}
        with h5py.File(path) as f:
            for group in f:
                g = f[group]
                ids = g["pair_ids"][:]
                rules = np.array([lookup[int(i)] for i in ids])
                mapping_actions = json.loads(g.attrs["policy_map_json"])
                actions = []
                for ref in ("no_edit", "input_counterfactual"):
                    actions.append(("reference", ref, "reference", ref, True, g[ref + "_scores"][:]))
                for k, tag in sorted(mapping_actions.items()):
                    version, method, sign = k.split("/")
                    a = g["actions"][tag]
                    ok = bool(a.attrs["valid_all_cases"])
                    actions.append((version, method, sign, tag, ok, a["scores"][:]))
                for version, method, sign, tag, ok, score in actions:
                    for rule in np.unique(rules):
                        take = np.flatnonzero(rules == rule)
                        assert len(take) == 256
                        base = {
                            "fit_seed": task["seed"],
                            "fresh_seed": fs,
                            "family": task["family"],
                            "arm": task["arm"],
                            "group": group,
                            "rule": int(rule),
                            "version": version,
                            "method": method,
                            "sign": sign,
                            "action": tag,
                            "valid": int(ok),
                        }
                        aggregate = {**base, "pair_count": len(take)}
                        aggregate.update(
                            {
                                m: float(np.mean(score[take, j], dtype=np.float64)) if ok else ""
                                for j, m in enumerate(metrics)
                            }
                        )
                        summaries.append(aggregate)
                        for x in take:
                            row = {**base, "pair_id": int(ids[x])}
                            row.update({m: float(score[x, j]) if ok else "" for j, m in enumerate(metrics)})
                            writer.writerow(row)
with (p / "fresh_per_rule.v1.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summaries[0]))
    w.writeheader()
    w.writerows(summaries)
print(
    json.dumps(
        {
            "summary_rows": len(summaries),
            "case_rows": sum(r["pair_count"] for r in summaries),
            "scope": "frozen old/final policies; no TEST selection",
        }
    )
)
