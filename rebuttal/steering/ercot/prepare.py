"""Create fixed real ERCOT observed contexts and separate factual future."""

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq

from rebuttal.steering.paths import RUN_ROOT

R = RUN_ROOT
output_dir = R / "runs/real_event_feature_search_20261108/ercot_context_v1/data_v1"
output_dir.mkdir(parents=True, exist_ok=False)
p = R / "runs/domain_search_20261107/fev/source/ercot.parquet"
expected = "40d2f8dd8742ea9e8afeda65eb542bdc2109d5f2b29d8ce8777635a0f4baa0fc"
assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
rows = pq.read_table(p, columns=["id", "timestamp", "target"]).to_pylist()
expected_ids = ["COAST", "EAST", "FAR_WEST", "NORTH", "NORTH_C", "SOUTHERN", "SOUTH_C", "WEST"]
assert [r["id"] for r in rows] == expected_ids
prior = []
current = []
future = []
replay = []
times = []
normal_time = []
for row in rows:
    ts = np.asarray(row["timestamp"], dtype="datetime64[ms]")
    v = np.asarray(row["target"], dtype=np.float32)
    indices = []
    for cutoff in ("2021-02-08T08", "2021-02-15T08"):
        z = np.flatnonzero(ts == np.datetime64(cutoff))
        assert len(z) == 1
        indices.append(int(z[0]))
    a, b = indices
    assert b - a == 168 and a >= 512 and b + 48 <= len(v)
    for k in (a, b):
        assert np.array_equal(np.diff(ts[k - 512 : k + 48]), np.repeat(np.timedelta64(1, "h"), 559))
    old = v[a - 512 : a]
    now = v[b - 512 : b]
    y = v[b : b + 48]
    assert np.isfinite(old).all() and np.isfinite(now).all() and np.isfinite(y).all()
    oldscale = float(np.mean(np.abs(old[-168:])))
    curscale = float(np.mean(np.abs(now[-168:])))
    assert oldscale > 1e-6 and curscale > 1e-6
    prior.append(old)
    current.append(now)
    future.append(y)
    replay.append(now[-168:-120] * (curscale / oldscale))
    times.append(ts[b : b + 48])
    normal_time.append(ts[a - 512 : a])
np.savez_compressed(
    output_dir / "observed_inputs.npz",
    ids=np.asarray(expected_ids),
    prior=np.asarray(prior),
    current=np.asarray(current),
    prior_timestamp=np.asarray(normal_time),
    future_timestamp=np.asarray(times),
    replay=np.asarray(replay),
)
np.savez_compressed(
    output_dir / "factual_future.npz",
    ids=np.asarray(expected_ids),
    future=np.asarray(future),
    timestamp=np.asarray(times),
)
(output_dir / "data_manifest.json").write_text(
    json.dumps(
        {
            "source_sha256": expected,
            "ids": expected_ids,
            "prior_cutoff": "2021-02-08T08:00",
            "current_cutoff": "2021-02-15T08:00",
            "timestamp_timezone": "naive / unverified",
            "context_length": 512,
            "horizon": 48,
            "replay": "current observed history[-168:-120] scaled by meanabs(current[-168:])/meanabs(prior[-168:]); zero denominator abort",
            "all_context_and_future_finite": True,
            "observed_input_and_future_stored_separately": True,
        },
        indent=2,
    )
    + "\n"
)
