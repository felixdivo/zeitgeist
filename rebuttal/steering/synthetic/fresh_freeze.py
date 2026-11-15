"""Bind final VAL selections and already-prepared fresh input file hashes; no forecasting."""

import hashlib
import json

import h5py

from rebuttal.steering.paths import RUN_ROOT

p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
plan = json.loads((p / "phase2_plan.v1.json").read_text())
entries = []
lines = []


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as r:
        for chunk in iter(lambda: r.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bind(f):
    h = sha(f)
    lines.append(f"{h}  {f}\n")
    return h


for t in plan["tasks"]:
    name = t["name"]
    a = p / "independent_val_audit_v1" / f"{name}.json"
    assert json.loads(a.read_text())["status"] == "PASS"
    bind(a)
    if t["triggered_groups"]:
        phase2audit = p / "independent_phase2_audit_v1" / f"{name}.json"
        assert json.loads(phase2audit.read_text())["status"] == "PASS"
        bind(phase2audit)
        src = p / "phase2_val_v1" / name / "validation.h5"
    else:
        src = p / "val_v1" / name / "validation.h5"
    sh = bind(src)
    bind(RUN_ROOT / "runs/controls/full/chronos2" / f"{name}.h5")
    groups = {}
    with h5py.File(src) as h:
        for k in h:
            g = h[k]
            text = g.attrs["selection_json"]
            assert hashlib.sha256(text.encode()).hexdigest() == g.attrs["selection_sha256"]
            groups[k] = {
                "selection_sha256": g.attrs["selection_sha256"],
                "frozen_utc": g.attrs["selection_frozen_utc"],
                "old_selection_sha256": hashlib.sha256(g.attrs["old_selection_json"].encode()).hexdigest(),
            }
    entries.append({"task": t["task"], "name": name, "source": str(src), "source_sha256": sh, "groups": groups})
for seed in (20261113, 20261116, 20261118):
    bind(p / "fresh_data_v1" / f"fresh_seed{seed}.npz")
bind(p / "independent_fresh_data_results.v1.json")
(p / "fresh_frozen_inputs.v1.sha256").write_text("".join(lines))
(p / "fresh_policy_manifest.v1.json").write_text(
    json.dumps(
        {
            "status": "ALL_VAL_POLICIES_FROZEN",
            "cells": entries,
            "fresh_seed_map": {"260928": 20261113, "20261106": 20261116, "20261107": 20261118},
            "phase2_adaptive_gains": [256, 512, 1024],
        },
        indent=2,
    )
    + "\n"
)
print(
    json.dumps(
        {
            "status": "ALL_VAL_POLICIES_FROZEN",
            "cells": len(entries),
            "groups": sum(len(x["groups"]) for x in entries),
            "fresh_dgps": 3,
        }
    )
)
