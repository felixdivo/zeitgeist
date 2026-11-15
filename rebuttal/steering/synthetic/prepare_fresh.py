"""Generate prespecified fresh TEST datasets only; no forecast, fit, or outcome display."""

import hashlib
import json
import traceback

import numpy as np

from rebuttal.steering.paths import RUN_ROOT
from scripts.generate_known_dynamics import generate
from zeitgeist.features.steering_benchmark import make_splits

R = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
output_dir = R / "fresh_data_v1"
output_dir.mkdir(exist_ok=False, parents=True)
ledger = {"status": "started", "seeds": [20261113, 20261116, 20261118], "counts": {}, "exception": None}
seen = set()
try:
    for seed in ledger["seeds"]:
        data = generate(samples_per_rule=512, seed=seed)
        train, val, test = make_splits(data["rule_labels"], seed, 260930)
        assert train.shape == (8, 128) and val.shape == (8, 128) and test.shape == (8, 256)
        ids = test.reshape(-1)
        assert len(np.unique(ids)) == 2048
        context = data["context_control"][ids]
        digests = [hashlib.sha256(x.tobytes()).hexdigest() for x in context]
        assert len(set(digests)) == 2048 and not (seen & set(digests))
        seen.update(digests)
        keys = (
            "context_control",
            "context_treated",
            "oracle_effect",
            "oracle_future_control",
            "oracle_future_treated",
            "rule_labels",
            "future_control",
            "future_treated",
        )
        selected = {k: data[k][ids] for k in keys}
        assert np.array_equal(selected["rule_labels"], np.repeat(np.arange(8), 256))
        for k in keys:
            if k == "rule_labels":
                continue
            assert (
                selected[k].shape == (2048, 512 if k.startswith("context_") else 128) and np.isfinite(selected[k]).all()
            )
        path = output_dir / f"fresh_seed{seed}.npz"
        np.savez_compressed(path, pair_ids=ids, **selected)
        ledger["counts"][str(seed)] = {
            "test_pairs": len(ids),
            "per_rule": 256,
            "unique_control_contexts": len(set(digests)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        del data, context
    ledger["total_unique_contexts"] = len(seen)
    assert len(seen) == 6144
    ledger["status"] = "complete"
except Exception as e:
    ledger["status"] = "failed"
    ledger["exception"] = repr(e)
    (output_dir / "traceback.txt").write_text(traceback.format_exc())
    raise
finally:
    (output_dir / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
