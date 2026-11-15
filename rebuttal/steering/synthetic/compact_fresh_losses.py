"""Export all fresh per-pair EffectMAE values including every random draw."""

import csv
import gzip
import json

import numpy as np

from rebuttal.steering.paths import RUN_ROOT

p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
seeds = (20261113, 20261116, 20261118)
arms = ("independent", "reversal")
versions = ("old", "expanded")
signs = ("correct", "wrong")
methods = ("sae", "pca_variance", "pca_contrast", "raw", "residual", "sae_full")
lookup = {}
ids = np.zeros((3, 8, 256), dtype=np.int32)
for z, seed in enumerate(seeds):
    with np.load(p / "fresh_data_v1" / f"fresh_seed{seed}.npz") as d:
        for rule in range(8):
            pairs = d["pair_ids"][d["rule_labels"] == rule]
            assert len(pairs) == 256
            ids[z, rule] = pairs
            for i, pair in enumerate(pairs):
                lookup[(seed, rule, int(pair))] = (z, i)
shape = (2, 3, 8, 256, 2, 2)
main = np.full((*shape, 6), np.nan, dtype=np.float32)
decoder = np.full((*shape, 10), np.nan, dtype=np.float32)
isotropic = np.full_like(decoder, np.nan)
reference = np.full((2, 3, 8, 256, 2), np.nan, dtype=np.float32)
seen = 0
with gzip.open(p / "fresh_per_case.v1.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        assert r["valid"] == "1"
        z, i = lookup[(int(r["fresh_seed"]), int(r["rule"]), int(r["pair_id"]))]
        a = arms.index(r["arm"])
        rule = int(r["rule"])
        v = np.float32(r["effect_mae"])
        name = r["method"]
        if r["version"] == "reference":
            k = ("no_edit", "input_counterfactual").index(name)
            assert np.isnan(reference[a, z, rule, i, k])
            reference[a, z, rule, i, k] = v
        else:
            j = versions.index(r["version"])
            q = signs.index(r["sign"])
            index = (a, z, rule, i, j, q)
            if name.startswith("random_decoder_r"):
                arr = decoder
                k = int(name.rsplit("r", 1)[1])
            elif name.startswith("random_isotropic_r"):
                arr = isotropic
                k = int(name.rsplit("r", 1)[1])
            else:
                arr = main
                k = methods.index(name)
            assert np.isnan(arr[(*index, k)])
            arr[(*index, k)] = v
        seen += 1
assert seen == 1302528 and all(np.isfinite(a).all() for a in (main, decoder, isotropic, reference))
np.savez_compressed(
    p / "fresh_effectmae_per_pair.v1.npz",
    pair_ids=ids,
    fit_seeds=np.array([260928, 20261106, 20261107]),
    fresh_seeds=np.array(seeds),
    arms=np.array(arms),
    versions=np.array(versions),
    signs=np.array(signs),
    methods=np.array(methods),
    method_effect_mae=main,
    random_decoder_effect_mae=decoder,
    random_isotropic_effect_mae=isotropic,
    reference_methods=np.array(["no_edit", "input_counterfactual"]),
    reference_effect_mae=reference,
)
(p / "fresh_effectmae_per_pair.schema.v1.json").write_text(
    json.dumps(
        {
            "scope": "exact float32 stored score cells; all 6144 unique pairs per arm; random draws separate",
            "main_axes": ["arm", "fresh_seed", "rule", "pair", "policy_version", "sign", "method"],
            "random_axes": ["arm", "fresh_seed", "rule", "pair", "policy_version", "sign", "draw"],
            "reference_axes": ["arm", "fresh_seed", "rule", "pair", "reference_method"],
            "raw_full_quantiles_and_all_metrics": "authoritative remote fresh_results_v1 and fresh_per_case.v1.csv.gz",
        },
        indent=2,
    )
    + "\n"
)
print("PASS rows", seen)
