"""Conditional paired, rule-by-DGP-stratified bootstrap of frozen fresh-policy scores."""

import csv
import gzip
import json

import numpy as np

from rebuttal.steering.paths import RUN_ROOT

p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
fs = (20261113, 20261116, 20261118)
arms = ("independent", "reversal")
versions = ("old", "expanded")
signs = ("correct", "wrong")
methods = (
    "sae",
    "pca_variance",
    "pca_contrast",
    "raw",
    "residual",
    "sae_full",
    "random_decoder_mean",
    "random_isotropic_mean",
)
lookup = {}
for z, seed in enumerate(fs):
    with np.load(p / "fresh_data_v1" / f"fresh_seed{seed}.npz") as x:
        for rule in range(8):
            ids = x["pair_ids"][x["rule_labels"] == rule]
            assert len(ids) == 256
            for t, pair in enumerate(ids):
                lookup[(seed, rule, int(pair))] = (z, t)
# Last dimensions are [arm, version, method, sign]; sum random draws before division.
shape = (3, 8, 256, 2, 2, 8, 2)
values = np.zeros(shape, dtype=np.float64)
counts = np.zeros(shape, dtype=np.int16)
refs = np.zeros((3, 8, 256, 2, 2))
refcounts = np.zeros_like(refs, dtype=np.int8)
with gzip.open(p / "fresh_per_case.v1.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        assert r["valid"] == "1"
        seed = int(r["fresh_seed"])
        rule = int(r["rule"])
        z, t = lookup[(seed, rule, int(r["pair_id"]))]
        a = arms.index(r["arm"])
        x = float(r["effect_mae"])
        if r["version"] == "reference":
            m = ("no_edit", "input_counterfactual").index(r["method"])
            refs[z, rule, t, a, m] = x
            refcounts[z, rule, t, a, m] += 1
            continue
        sign = signs.index(r["sign"])
        version = versions.index(r["version"])
        name = r["method"]
        m = methods.index(
            "random_decoder_mean"
            if name.startswith("random_decoder_r")
            else ("random_isotropic_mean" if name.startswith("random_isotropic_r") else name)
        )
        values[z, rule, t, a, version, m, sign] += x
        counts[z, rule, t, a, version, m, sign] += 1
assert np.all(refcounts == 1)
for m, name in enumerate(methods):
    assert np.all(counts[:, :, :, :, :, m, :] == (10 if name.endswith("_mean") else 1))
values /= counts
B = 4000
rng = np.random.default_rng(20261126)
bootall = np.zeros((B, 2, 2, 8, 2))
bootvel = np.zeros_like(bootall)
refall = np.zeros((B, 2, 2))
refvel = np.zeros_like(refall)
for z in range(3):
    for rule in range(8):
        index = rng.integers(0, 256, size=(B, 256))
        sample = values[z, rule][index].mean(axis=1)
        reference = refs[z, rule][index].mean(axis=1)
        bootall += sample / 24
        refall += reference / 24
        if rule in (2, 3):
            bootvel += sample / 6
            refvel += reference / 6
rows = []
diffs = []
for scope, ruleids, boot, refboot in [
    ("all_rules", list(range(8)), bootall, refall),
    ("velocity", [2, 3], bootvel, refvel),
]:
    point = values[:, ruleids].mean(axis=(0, 1, 2))
    refpoint = refs[:, ruleids].mean(axis=(0, 1, 2))
    for a, arm in enumerate(arms):
        for v, version in enumerate(versions):
            for m, method in enumerate(methods):
                for q, sign in enumerate(signs):
                    x = boot[:, a, v, m, q]
                    rows.append(
                        {
                            "arm": arm,
                            "scope": scope,
                            "version": version,
                            "method": method,
                            "sign": sign,
                            "n_pairs": len(ruleids) * 3 * 256,
                            "effect_mae": point[a, v, m, q],
                            "ci_low": np.quantile(x, 0.025),
                            "ci_high": np.quantile(x, 0.975),
                        }
                    )
        for m, method in enumerate(("no_edit", "input_counterfactual")):
            x = refboot[:, a, m]
            rows.append(
                {
                    "arm": arm,
                    "scope": scope,
                    "version": "reference",
                    "method": method,
                    "sign": "reference",
                    "n_pairs": len(ruleids) * 3 * 256,
                    "effect_mae": refpoint[a, m],
                    "ci_low": np.quantile(x, 0.025),
                    "ci_high": np.quantile(x, 0.975),
                }
            )
        for m, method in enumerate(methods):
            x = boot[:, a, 1, m, 0] - boot[:, a, 0, m, 0]
            diffs.append(
                {
                    "arm": arm,
                    "scope": scope,
                    "comparison": "expanded_minus_old",
                    "method": method,
                    "n_pairs": len(ruleids) * 3 * 256,
                    "difference": point[a, 1, m, 0] - point[a, 0, m, 0],
                    "ci_low": np.quantile(x, 0.025),
                    "ci_high": np.quantile(x, 0.975),
                }
            )
        for m in range(1, len(methods)):
            x = boot[:, a, 1, 0, 0] - boot[:, a, 1, m, 0]
            diffs.append(
                {
                    "arm": arm,
                    "scope": scope,
                    "comparison": "sae_minus_" + methods[m],
                    "method": "sae",
                    "n_pairs": len(ruleids) * 3 * 256,
                    "difference": point[a, 1, 0, 0] - point[a, 1, m, 0],
                    "ci_low": np.quantile(x, 0.025),
                    "ci_high": np.quantile(x, 0.975),
                }
            )


def write(path, data):
    with (p / path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


write("fresh_bootstrap.v1.csv", rows)
write("fresh_paired_differences.v1.csv", diffs)
(p / "fresh_bootstrap_metadata.v1.json").write_text(
    json.dumps(
        {
            "draws": B,
            "seed": 20261126,
            "strata": "fresh DGP seed × signed rule, 256 paired cases per stratum; same indices for methods, arms, policies and signs",
            "scope": "conditional on frozen model/SAE/policies and three DGP strata; not SAE-training-seed uncertainty",
            "random": "mean of all ten decoder or isotropic losses per paired case",
            "confidence": "pointwise 2.5th and 97.5th percentile; no multiplicity adjustment",
        },
        indent=2,
    )
    + "\n"
)
print(json.dumps({"rows": len(rows), "paired_difference_rows": len(diffs), "draws": B}))
