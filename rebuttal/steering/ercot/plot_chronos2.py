"""Saved Chronos-2 WEST H48, both signs, medians and exact q10/q90 bounds; no model calls."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from rebuttal.steering.paths import RUN_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = RUN_ROOT
B = R / "runs/real_event_feature_search_20261108/ercot_context_v1/results_v2/chronos2"
output_dir = R / "runs/real_event_feature_search_20261108/bidirectional_chronos_west_quantiles_v1"
output_dir.mkdir(parents=True, exist_ok=True)
s = json.loads((B / "summary.json").read_text())
levels = np.asarray(s["levels"])
assert np.array_equal(levels, np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]))
assert (np.flatnonzero(levels == 0.1)[0], np.flatnonzero(levels == 0.5)[0], np.flatnonzero(levels == 0.9)[0]) == (
    1,
    5,
    9,
)
with np.load(B / "observed_inputs.npz") as z:
    assert str(z["ids"][7]) == "WEST"
    history = z["current"][7].copy()
    origin = str(z["timestamp"][7, 0])
with np.load(B / "factual_future.npz") as z:
    assert str(z["ids"][7]) == "WEST"
    truth = z["future"][7].copy()
md = json.loads((B / "directions.json").read_text())
assert md["metadata"]["sae_k1"]["indices"] == [214]
armnames = ["native"] + [
    f"{family}__{g:+g}" for family in ["sae_k1", "pca_variance_k1", "random_k1_r0"] for g in [-0.5, 0.5]
]
qs = {}
sources = [B / "summary.json", B / "observed_inputs.npz", B / "factual_future.npz", B / "directions.json"]
for arm in armnames:
    p = B / "raw" / f"{arm}_q.npy"
    q = np.load(p)
    assert q.shape == (8, 48, 11) and np.isfinite(q).all()
    qs[arm] = q[7].copy()
    sources.append(p)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.labelsize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
colors = {"native": "#2d6bb6", "sae_k1": "#e57f0b", "pca_variance_k1": "#238f8a", "random_k1_r0": "#8a69a6"}
x = np.arange(48)
hx = np.arange(-64, 0)
combinedx = np.arange(-64, 48)
actual = np.r_[history[-64:], truth]
legend_checks = []
for kind in ["median", "quantiles"]:
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.19, top=0.975, wspace=0.075)
    for ax, gain in zip(axes, [-0.5, 0.5], strict=False):
        sg = f"{gain:+g}"
        shade = ax.axvspan(-16, 0, color="#b8c3cf", alpha=0.25, zorder=0, label="Last 16h token")
        ax.axvline(0, color="#68747d", ls=":", lw=0.9)
        (actual_line,) = ax.plot(combinedx, actual, color="#20252b", lw=2.1, label="Observed", zorder=6)
        if kind == "median":
            (native,) = ax.plot(
                x, qs["native"][:, 5], color=colors["native"], ls="--", lw=1.8, label="Native", zorder=3
            )
            handles = [actual_line, native]
        else:
            ax.fill_between(x, qs["native"][:, 1], qs["native"][:, 9], color="#9fa7b2", alpha=0.27, zorder=1)
            handles = [actual_line, Patch(facecolor="#9fa7b2", alpha=0.27, label="Native q10–q90")]
        method_handles = []
        for family, label in [("sae_k1", "SAE"), ("pca_variance_k1", "PCA"), ("random_k1_r0", "Random 0")]:
            arm = f"{family}__{sg}"
            c = "#cf4b48" if family == "sae_k1" and gain > 0 else colors[family]
            lw = 2.2 if family == "sae_k1" else 1.7
            if kind == "median":
                (line,) = ax.plot(
                    x,
                    qs[arm][:, 5],
                    color=c,
                    lw=lw,
                    ls="-" if family == "sae_k1" else (":" if family == "pca_variance_k1" else "-."),
                    label=f"{label} ({sg})",
                    zorder=5 if family == "sae_k1" else 4,
                )
            else:
                ax.plot(x, qs[arm][:, 1], color=c, lw=1.55, ls="--", zorder=5 if family == "sae_k1" else 4)
                (line,) = ax.plot(
                    x,
                    qs[arm][:, 9],
                    color=c,
                    lw=1.55,
                    ls="-",
                    label=f"{label} ({sg})",
                    zorder=5 if family == "sae_k1" else 4,
                )
            method_handles.append(line)
        # Matplotlib fills legend columns vertically. Keep sign-identifying primary/control labels clear.
        handles = handles + method_handles + [shade]
        if kind == "quantiles":
            handles += [
                Line2D([], [], color="#535962", ls="--", lw=1.4, label="q10 outline"),
                Line2D([], [], color="#535962", ls="-", lw=1.4, label="q90 outline"),
            ]
        leg = ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.005, 0.005),
            ncol=2,
            frameon=False,
            columnspacing=0.8,
            handlelength=2.0,
            handletextpad=0.55,
        )
        ax.set(xlabel="Hours from forecast start", xlim=(-64, 47), xticks=[-64, -32, 0, 24, 47])
        ax.grid(axis="y", color="#e0e4e8", lw=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.get_xticklabels()[0].set_horizontalalignment("left")
        ax.get_xticklabels()[-1].set_horizontalalignment("right")
    axes[0].set_ylabel("Load (source units)")
    fig.canvas.draw()
    for ax in axes:
        bb = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
        right = ax.transData.inverted().transform([bb.x1, bb.y1])[0]
        legend_checks.append({"kind": kind, "legend_right_relative_hour": float(right)})
        assert right < 0, "Legend must remain in observed-history side"
    name = "chronos2_WEST_" + ("median_with_PCA_both_signs" if kind == "median" else "q10_q90_with_PCA_both_signs")
    fig.savefig(
        output_dir / (name + ".pdf"),
        metadata={"Title": "", "Subject": "", "Creator": "Saved real Chronos quantile plotting source"},
    )
    fig.savefig(output_dir / (name + ".png"), dpi=180)
    plt.close(fig)
fields = ["relative_hour", "actual_target"] + [a + "__" + q for a in armnames for q in ["q10", "q50", "q90"]]
with (output_dir / "small_plotted_curves.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for h in range(-64, 48):
        w.writerow(
            {
                "relative_hour": h,
                "actual_target": float(history[h] if h < 0 else truth[h]),
                **{
                    a + "__" + lab: float(qs[a][h, j]) if h >= 0 else ""
                    for a in armnames
                    for lab, j in [("q10", 1), ("q50", 5), ("q90", 9)]
                },
            }
        )
prov = {
    "model": "Chronos-2",
    "case": "ERCOT WEST",
    "case_index": 7,
    "origin_naive": origin,
    "feature_ids": [214],
    "K": 1,
    "signed_gains": [-0.5, 0.5],
    "reference_l2": md["reference_l2"],
    "requested_l2_each_sign": 0.5 * md["reference_l2"],
    "original_H": 48,
    "observed_context": 512,
    "display_history": 64,
    "hook_block": 2,
    "native_token": 31,
    "native_patch_hours": 16,
    "quantile_levels": levels.tolist(),
    "shown_indices": {"q10": 1, "q50": 5, "q90": 9},
    "interval": "Nominal central80%; no sorting/clipping/crossing repairs. Not a calibration guarantee.",
    "controls": "Predeclared random decoder draw0 and PCA variance, SAME K/sign/absdose/norm/hook/token in each panel.",
    "selection": "Existing retrospective selected example; no new calls or policy choice.",
    "legend_checks": legend_checks,
    "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(output_dir / "plot_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
print(
    json.dumps(
        {
            "out": str(output_dir),
            "pdfs": 2,
            "plot_rows": 112,
            "arms": 7,
            "quantiles": levels.tolist(),
            "legend_checks": legend_checks,
        }
    )
)
