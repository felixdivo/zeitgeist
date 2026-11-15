"""Metadata/array-join verification only; no forecaster, fit, or outcome display."""

import hashlib
import json

import h5py
import numpy as np

from rebuttal.steering.paths import RUN_ROOT
from scripts.generate_known_dynamics import generate

ROOT = RUN_ROOT
LANE = ROOT / "runs/synthetic_alpha_search_20261113"
MAPPING = {260928: 20261113, 20261106: 20261116, 20261107: 20261118}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def context_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


ledger = json.loads((LANE / "fresh_data_v1/ledger.json").read_text())
assert ledger["status"] == "complete" and ledger["total_unique_contexts"] == 6144
old_hashes, fresh_hashes = set(), set()
for seed in MAPPING:
    with h5py.File(ROOT / f"runs/controls/full/chronos2/cache-seed{seed}.h5") as old:
        old_hashes.update(context_hash(x) for x in old["context_control"])
report = {"status": "PASS", "mapping": MAPPING, "seeds": {}}
for fit_seed, fresh_seed in MAPPING.items():
    path = LANE / f"fresh_data_v1/fresh_seed{fresh_seed}.npz"
    assert sha(path) == ledger["counts"][str(fresh_seed)]["sha256"]
    data = generate(samples_per_rule=512, seed=fresh_seed)
    rng = np.random.default_rng(fresh_seed + 1)
    ids = np.concatenate(
        [np.sort(rng.permutation(np.flatnonzero(data["rule_labels"] == rule))[256:]) for rule in range(8)]
    )
    assert len(ids) == len(np.unique(ids)) == 2048
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["pair_ids"], ids)
        for key in saved.files:
            if key != "pair_ids":
                np.testing.assert_array_equal(saved[key], data[key][ids])
                assert np.isfinite(saved[key]).all()
        np.testing.assert_array_equal(saved["rule_labels"], np.repeat(np.arange(8), 256))
        assert saved["context_control"].shape == saved["context_treated"].shape == (2048, 512)
        assert saved["oracle_effect"].shape == saved["oracle_future_treated"].shape == (2048, 128)
        hashes = {context_hash(x) for x in saved["context_control"]}
        assert len(hashes) == 2048 and not hashes & old_hashes and not hashes & fresh_hashes
        fresh_hashes.update(hashes)
    report["seeds"][str(fresh_seed)] = {
        "fit_seed": fit_seed,
        "pairs": 2048,
        "each_rule": 256,
        "sha256": sha(path),
        "exact_generated_array_and_split_join": True,
        "no_old_cache_context_overlap": True,
    }
assert len(fresh_hashes) == 6144
report["unique_fresh_contexts"] = 6144
(LANE / "independent_fresh_data_results.v1.json").write_text(json.dumps(report, indent=2) + "\n")
print("PASS: source/splits/hashes/finite shapes;6144 distinct fresh contexts; no target values displayed.")
