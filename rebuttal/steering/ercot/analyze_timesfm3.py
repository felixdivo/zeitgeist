"""Saved-array analysis, TimesFM WEST 2021, no model calls."""

import csv
import hashlib
import json
import shutil

import numpy as np

from rebuttal.steering.paths import RUN_ROOT

R = RUN_ROOT / "runs/real_event_feature_search_20261108"
S = R / "ercot_context_v1/results_v2/timesfm3"
output_dir = R / "second_model_bidirectional_v1"
output_dir.mkdir(parents=True, exist_ok=True)
levels = np.array(json.loads((S / "summary.json").read_text())["levels"])
assert np.allclose(levels, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ix = 7
with np.load(S / "observed_inputs.npz") as z:
    ids = z["ids"]
    x = z["current"][ix].astype(np.float64)
    ts = z["timestamp"][ix]
    assert ids[ix] == "WEST"
with np.load(S / "factual_future.npz") as z:
    assert z["ids"][ix] == "WEST"
    y = z["future"][ix].astype(np.float64)
assert x.shape == (512,) and y.shape == (48,) and ts.shape == (48,) and str(ts[0]).startswith("2021-02-15T08")
arms = {
    "native": "native",
    "sae_minus": "sae_k3__-0.5",
    "sae_plus": "sae_k3__+0.5",
    "pca_minus": "pca_variance_k3__-0.5",
    "pca_plus": "pca_variance_k3__+0.5",
    "random0_minus": "random_k3_r0__-0.5",
    "random0_plus": "random_k3_r0__+0.5",
}
q = {name: np.load(S / "raw" / f"{a}_q.npy")[ix].astype(np.float64) for name, a in arms.items()}
assert all(a.shape == (48, 9) and np.isfinite(a).all() for a in q.values())
np.savez_compressed(output_dir / "selected_arrays.v1.npz", levels=levels, current=x, future=y, timestamp=ts, **q)
scale = np.mean(abs(x))
assert scale > 0
nat = q["native"]
i10, i50, i90 = 0, 4, 8
steps = []
metrics = []
perq = []
for name, a in q.items():
    err = y[:, None] - a
    pin = np.maximum(levels * err, (levels - 1) * err)
    low = a[:, i10]
    med = a[:, i50]
    high = a[:, i90]
    width = high - low
    score = width + 10 * np.maximum(low - y, 0) + 10 * np.maximum(y - high, 0)
    shift = med - nat[:, i50]
    lowdev = (low - med) - (nat[:, i10] - nat[:, i50])
    highdev = (high - med) - (nat[:, i90] - nat[:, i50])
    delta_width = width - (nat[:, i90] - nat[:, i10])
    cross = a[:, :-1] > a[:, 1:]
    row = {
        "arm": name,
        "archive_arm": arms[name],
        "mae": float(np.mean(abs(y - med))),
        "nwql_q10_q90": float(2 * np.mean(pin) / scale),
        "mean_width_80": float(np.mean(width)),
        "coverage_80": float(np.mean((y >= low) & (y <= high))),
        "interval_score_80": float(np.mean(score)),
        "crossing_pairs": int(cross.sum()),
        "crossing_timesteps": int(np.any(cross, axis=1).sum()),
        "common9_crossing_pairs": int(cross.sum()),
        "common9_crossing_timesteps": int(np.any(cross, axis=1).sum()),
        "mean_median_shift": float(shift.mean()),
        "mean_abs_median_shift": float(abs(shift).mean()),
        "mean_lower_deviation_shift": float(lowdev.mean()),
        "mean_upper_deviation_shift": float(highdev.mean()),
        "mean_width_change": float(delta_width.mean()),
    }
    metrics.append(row)
    for j, lev in enumerate(levels):
        perq.append(
            {
                "arm": name,
                "quantile": float(lev),
                "mean_pinball": float(pin[:, j].mean()),
                "mean_quantile_shift": float(np.mean(a[:, j] - nat[:, j])),
                "mean_shift_less_median_shift": float(np.mean(a[:, j] - nat[:, j] - shift)),
            }
        )
    for t in range(48):
        row = {
            "arm": name,
            "hour": t + 1,
            "timestamp": str(ts[t]),
            "truth": float(y[t]),
            "median_shift": float(shift[t]),
            "lower_deviation_shift": float(lowdev[t]),
            "upper_deviation_shift": float(highdev[t]),
            "width_change": float(delta_width[t]),
            "covered_80": bool(low[t] <= y[t] <= high[t]),
            "interval_score_80": float(score[t]),
        }
        row.update({f"q{int(round(100 * level)):02d}": float(a[t, j]) for j, level in enumerate(levels)})
        steps.append(row)


def write(name, rows):
    with (output_dir / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


write("arm_metrics.v1.csv", metrics)
write("quantile_metrics.v1.csv", perq)
write("per_step.v1.csv", steps)
with (S / "per_series.csv").open() as f:
    archive = list(csv.DictReader(f))
archive_comparison = []
for m in metrics:
    row = next(
        r for r in archive if r["arm"] == m["archive_arm"] and int(r["prefix_hours"]) == 48 and r["region"] == "WEST"
    )
    archive_comparison.append(
        {
            "arm": m["arm"],
            "mae_abs_difference": abs(float(row["mae"]) - m["mae"]),
            "nwql_abs_difference": abs(float(row["nwql"]) - m["nwql_q10_q90"]),
        }
    )
files = [
    S / "summary.json",
    S / "observed_inputs.npz",
    S / "factual_future.npz",
    S / "per_series.csv",
    S / "directions.npz",
    S / "directions.json",
] + [S / "raw" / f"{a}_q.npy" for a in arms.values()]
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(output_dir / "metadata.v1.json").write_text(
    json.dumps(
        {
            "scope": "single posthoc WEST 2021 case; 48 dependent hourly observations, not calibration evidence",
            "levels": levels.tolist(),
            "region_index": ix,
            "scale_context_mean_abs": scale,
            "issue_dataset_naive": "2021-02-15T08:00",
            "arms": arms,
            "source_sha256": hashes,
            "archive_comparison": archive_comparison,
            "interval_score": "q90-q10 + 10*(q10-y)+ when y<q10 + 10*(y-q90)+ when y>q90",
            "coverage": "fraction of 48 realized values within inclusive q10–q90",
            "crossing": "count adjacent descending quantile pairs",
        },
        indent=2,
    )
    + "\n"
)
print(json.dumps({"metrics": metrics, "archive_comparison": archive_comparison}, indent=2))

# Preserve the complete frozen archive and all same-K controls, not only displayed traces.

shutil.copy2(S / "per_series.csv", output_dir / "all_archive_scores.v1.csv")
shutil.copy2(S / "directions.json", output_dir / "directions.v1.json")
controls = [
    r
    for r in archive
    if r["region"] == "WEST"
    and (
        r["arm"] in ("native", "prior_week_replay")
        or (
            r["arm"].endswith(("__-0.5", "__+0.5"))
            and (r["arm"].startswith(("sae_k3", "pca_variance_k3", "pca_contrast_k3", "random_k3", "raw", "isotropic")))
        )
    )
]
write("matched_controls.v1.csv", controls)
with np.load(S / "fit_codes.npz") as z:
    selected = [897, 22, 4468]
    prior = z["prior_codes"][ix, selected].astype(float).tolist()
    current = z["current_codes"][ix, selected].astype(float).tolist()
    delta = z["mean_delta"][selected].astype(float).tolist()
directions = json.loads((S / "directions.json").read_text())
(output_dir / "selected_features.v1.json").write_text(
    json.dumps(
        {
            "ids": selected,
            "west_prior_native_codes": prior,
            "west_current_native_codes": current,
            "paired_mean_code_deltas": delta,
            "reference_l2": directions["reference_l2"],
            "gain": [-0.5, 0.5],
            "requested_l2": 0.5 * directions["reference_l2"],
            "caveat": "observed-context association, not semantic label or isolated causal feature",
        },
        indent=2,
    )
    + "\n"
)
with np.load(S / "observed_inputs.npz") as z:
    prior_patch = z["prior"][ix, -32:].astype(float)
    current_patch = z["current"][ix, -32:].astype(float)
issue = np.datetime64("2021-02-15T08:00")
patch_rows = []
for label, offset, patch in [("current", 0, current_patch), ("prior_week", 168, prior_patch)]:
    for j, v in enumerate(patch):
        patch_rows.append(
            {"context": label, "timestamp": str(issue - np.timedelta64(offset + 32 - j, "h")), "value": float(v)}
        )
write("observed_last32_patches.v1.csv", patch_rows)
all_control_names = sorted({r["arm"] for r in controls if r["arm"] not in ("native", "prior_week_replay")})
metadata = json.loads((output_dir / "metadata.v1.json").read_text())
metadata["source_sha256"][str(S / "fit_codes.npz")] = hashlib.sha256((S / "fit_codes.npz").read_bytes()).hexdigest()
for name in all_control_names:
    path = S / "raw" / f"{name}_q.npy"
    metadata["source_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
metadata["scope"] = "single posthoc TimesFM WEST 2021 case; 48 dependent hourly observations, no calibration inference"
metadata["crossing"] = "count adjacent descending quantile pairs in raw nine levels; no repair"
(output_dir / "metadata.v1.json").write_text(json.dumps(metadata, indent=2) + "\n")
