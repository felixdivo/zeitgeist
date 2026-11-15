"""Read audited phase1 VAL policy metadata and bind prospective phase2 inputs."""

import hashlib
import json

import h5py

from rebuttal.steering.paths import RUN_ROOT

p = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
families = (1, 0, 2, 3)
seeds = (260928, 20261106, 20261107)
arms = ("independent", "reversal")
rows = []
hash_lines = []


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as r:
        for chunk in iter(lambda: r.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


for i in range(24):
    family = families[i // 6]
    seed = seeds[(i % 6) // 2]
    arm = arms[i % 2]
    name = f"seed{seed}-family{family}-{arm}"
    h = p / "val_v1" / name / "validation.h5"
    audit = p / "independent_val_audit_v1" / f"{name}.json"
    assert json.loads(audit.read_text())["status"] == "PASS"
    sha_h = sha(h)
    sha_a = sha(audit)
    hash_lines.extend([f"{sha_h}  {h}\n", f"{sha_a}  {audit}\n"])
    triggers = {}
    with h5py.File(h) as f:
        for key in f:
            d = json.loads(f[key].attrs["selection_json"])
            triggers[key] = [k for k, v in d.items() if not k.startswith("fixed_rank/") and v["gain"] == 128.0]
    rows.append(
        {
            "task": i,
            "name": name,
            "seed": seed,
            "family": family,
            "arm": arm,
            "triggered_groups": {k: v for k, v in triggers.items() if v},
            "phase1_sha256": sha_h,
            "audit_sha256": sha_a,
        }
    )
(p / "phase2_input_hashes.v1.sha256").write_text("".join(hash_lines))
(p / "phase2_plan.v1.json").write_text(
    json.dumps(
        {
            "scope": "adaptive VAL-only phase2; all 52 directions in each group with any family/draw selected gain128",
            "tasks": rows,
            "triggered_task_indices": [x["task"] for x in rows if x["triggered_groups"]],
        },
        indent=2,
    )
    + "\n"
)
print(
    json.dumps(
        {
            "triggered_task_indices": [x["task"] for x in rows if x["triggered_groups"]],
            "task_count": len(rows),
            "triggered_group_count": sum(len(x["triggered_groups"]) for x in rows),
        }
    )
)
