"""Aggregate frozen fresh TEST results without selecting policies or draws."""

import csv
import json
from statistics import mean

from rebuttal.steering.paths import RUN_ROOT

p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
rows = list(csv.DictReader((p / "fresh_per_rule.v1.csv").open()))
out = []
for arm in ("independent", "reversal"):
    for scope in ("all_rules", "velocity"):
        for version in ("old", "expanded"):
            for sign in ("correct", "wrong"):
                for method in (
                    "sae",
                    "pca_variance",
                    "pca_contrast",
                    "raw",
                    "residual",
                    "sae_full",
                    "random_decoder_mean",
                    "random_isotropic_mean",
                ):
                    subset = [
                        r
                        for r in rows
                        if r["arm"] == arm
                        and r["version"] == version
                        and r["sign"] == sign
                        and (scope == "all_rules" or int(r["rule"]) in (2, 3))
                        and (
                            r["method"].startswith(method.removesuffix("_mean") + "_r")
                            if method.endswith("_mean")
                            else r["method"] == method
                        )
                    ]
                    expected = (24 if scope == "all_rules" else 6) * (10 if method.endswith("_mean") else 1)
                    assert len(subset) == expected
                    valid = all(r["valid"] == "1" for r in subset)
                    out.append(
                        {
                            "arm": arm,
                            "scope": scope,
                            "version": version,
                            "sign": sign,
                            "method": method,
                            "rule_seed_rows": len(subset),
                            "valid": int(valid),
                            "mean_effect_mae": mean(float(r["effect_mae"]) for r in subset) if valid else "",
                        }
                    )
        for method in ("no_edit", "input_counterfactual"):
            subset = [
                r
                for r in rows
                if r["arm"] == arm
                and r["version"] == "reference"
                and r["method"] == method
                and (scope == "all_rules" or int(r["rule"]) in (2, 3))
            ]
            assert len(subset) == (24 if scope == "all_rules" else 6)
            out.append(
                {
                    "arm": arm,
                    "scope": scope,
                    "version": "reference",
                    "sign": "reference",
                    "method": method,
                    "rule_seed_rows": len(subset),
                    "valid": 1,
                    "mean_effect_mae": mean(float(r["effect_mae"]) for r in subset),
                }
            )
with (p / "fresh_macro.v1.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(
    json.dumps(
        [
            r
            for r in out
            if r["sign"] == "correct" and r["method"] in ("sae", "pca_variance", "pca_contrast", "random_decoder_mean")
        ],
        indent=2,
    )
)
