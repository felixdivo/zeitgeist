"""VAL-only Chronos-2 gain envelopes from audited frozen score exports; no model calls."""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

from rebuttal.steering.paths import RUN_ROOT

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

R = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
output_dir = R / "figure_packet_v1"
output_dir.mkdir(exist_ok=True)
P = R / "val_gain_curves.v1.csv"
Q = R / "val_policies.v1.csv"
rows = list(csv.DictReader(P.open()))
policies = list(csv.DictReader(Q.open()))
v = [r for r in rows if int(r["family"]) == 1]
seeds = [260928, 20261106, 20261107]
gains = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0]
methods = ["sae", "pca_variance", "pca_contrast", "raw", "residual", "sae_full", "random_decoder", "random_isotropic"]
panels = [
    ("independent", "rule_2", "Independent velocity +"),
    ("independent", "rule_3", "Independent velocity −"),
    ("reversal", "family", "Balanced velocity reversal"),
]
assert len(v) == 9 * 52 * len(gains) and {int(r["fit_seed"]) for r in v} == set(seeds)
assert all(int(r["evaluated"]) == 1 for r in v)
index = {}
for r in v:
    index.setdefault((int(r["fit_seed"]), r["arm"], r["group"], r["method"], float(r["gain"])), []).append(r)
group_envelopes = []
plot_rows = []
for arm, group, title in panels:
    for method in methods:
        for alpha in gains:
            seedvals = []
            for seed in seeds:
                candidates = index[seed, arm, group, method, alpha]
                draws = range(10) if method in ["random_decoder", "random_isotropic"] else [None]
                losses = []
                chosen = []
                for draw in draws:
                    dr = [r for r in candidates if draw is None or int(r["draw"]) == draw]
                    assert len(dr) == (3 if method in ["sae", "pca_variance", "pca_contrast", "random_decoder"] else 1)
                    valid = [r for r in dr if int(r["valid"]) == 1 and math.isfinite(float(r["val_effect_mae"]))]
                    if not valid:
                        raise RuntimeError("Missing valid full-group envelope; do not average partial groups")
                    best = min(valid, key=lambda r: (float(r["val_effect_mae"]), r["direction"]))
                    losses.append(float(best["val_effect_mae"]))
                    chosen.append(best["direction"])
                assert len(losses) == (10 if draw is not None else 1)
                value = float(np.mean(losses))
                seedvals.append(value)
                group_envelopes.append(
                    {
                        "fit_seed": seed,
                        "arm": arm,
                        "group": group,
                        "method": method,
                        "gain": alpha,
                        "val_effect_mae": value,
                        "draw_count": len(losses),
                        "selected_directions_at_this_gain": json.dumps(chosen),
                        "candidate_count": len(candidates),
                        "evaluated": 1,
                    }
                )
            plot_rows.append(
                {
                    "arm": arm,
                    "group": group,
                    "panel": title,
                    "method": method,
                    "gain": alpha,
                    "mean_val_effect_mae": float(np.mean(seedvals)),
                    "fit_count": 3,
                    "draw_count_per_fit": 10 if method in ["random_decoder", "random_isotropic"] else 1,
                    "individual_fit_values": json.dumps(seedvals),
                }
            )
assert len(group_envelopes) == 1296 and len(plot_rows) == 432
for name, data in [
    ("validation_velocity_group_envelopes.v1.csv", group_envelopes),
    ("validation_velocity_plot_values.v1.csv", plot_rows),
]:
    with (output_dir / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
vp = [r for r in policies if int(r["family"]) == 1 and not r["method"].startswith("fixed_rank/")]
with (output_dir / "validation_velocity_all_method_policies.v1.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(vp[0]))
    w.writeheader()
    w.writerows(vp)
summary = [
    "| Fit seed | Velocity +: old→final α (K) | Velocity −: old→final α (K) | Reversal: old→final α (K) |",
    "|---|---|---|---|",
]
for seed in seeds:
    vals = []
    for arm, group, _ in panels:
        r = {
            version: next(
                r
                for r in vp
                if int(r["fit_seed"]) == seed
                and r["arm"] == arm
                and r["group"] == group
                and r["method"] == "sae"
                and r["policy_version"] == version
            )
            for version in ["old", "final"]
        }
        vals.append(
            f"{float(r['old']['gain']):g}→{float(r['final']['gain']):g} ({r['final']['direction'].split('_k')[-1]})"
        )
    summary.append("| " + str(seed) + " | " + " | ".join(vals) + " |")
(output_dir / "validation_SAE_selected_gains.md").write_text("\n".join(summary) + "\n")
styles = {
    "sae": ("#D55E00", "-", 2.6, "o", "SAE"),
    "pca_variance": ("#0072B2", "-", 1.8, "s", "PCA variance"),
    "pca_contrast": ("#009E73", "--", 1.8, "^", "PCA contrast"),
    "raw": ("#333333", "-", 1.7, "d", "Raw hidden"),
    "residual": ("#808080", "--", 1.3, None, "Residual"),
    "sae_full": ("#CC79A7", "--", 1.3, None, "Full SAE"),
    "random_decoder": ("#6F42C1", ":", 2.0, "v", "Random decoder (10)"),
    "random_isotropic": ("#56B4E9", "-.", 1.8, "x", "Isotropic (10)"),
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(19.8, 5.2))
fig.subplots_adjust(left=0.055, right=0.99, bottom=0.18, top=0.89, wspace=0.22)
handles = []
legend_checks = []
for pi, (ax, (arm, group, title)) in enumerate(zip(axes, panels, strict=False)):
    for method in methods:
        data = [
            next(
                r
                for r in plot_rows
                if r["arm"] == arm and r["group"] == group and r["method"] == method and r["gain"] == a
            )
            for a in gains
        ]
        y = np.array([r["mean_val_effect_mae"] for r in data])
        assert np.isfinite(y).all() and (y > 0).all()
        c, ls, lw, marker, label = styles[method]
        (line,) = ax.plot(
            gains,
            y,
            color=c,
            ls=ls,
            lw=lw,
            marker=marker,
            markersize=3.5,
            markevery=1,
            label=label,
            zorder=5 if method == "sae" else 3,
        )
        if pi == 0:
            handles.append(line)
    baseline = next(
        r["mean_val_effect_mae"]
        for r in plot_rows
        if r["arm"] == arm and r["group"] == group and r["method"] == "raw" and r["gain"] == 0
    )
    ax.axhline(baseline, color="#555555", lw=1.05, ls=(0, (6, 4)), zorder=1)
    ax.axvline(4, color="#8a8a8a", lw=1.15, ls=":", zorder=1)
    ax.set_xscale("symlog", linthresh=0.25, linscale=0.65, base=2)
    ax.set_ylim(
        math.floor(min(r["mean_val_effect_mae"] for r in plot_rows) * 100) / 100,
        math.ceil(max(r["mean_val_effect_mae"] for r in plot_rows) * 100) / 100,
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlim(0, 1100)
    ax.set_xticks([0, 1, 4, 16, 64, 256, 1024])
    ax.set_xticklabels(["0", "1", "4", "16", "64", "256", "1024"])
    ax.set_xlabel("Gain magnitude α")
    ax.set_title(title, pad=10)
    ax.grid(axis="y", which="major", color="#dce1e5", lw=0.65)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Validation effect MAE")
handles += [
    Line2D([], [], color="#555555", lw=1.05, ls=(0, (6, 4)), label="No edit (Δ=0)"),
    Line2D([], [], color="#8a8a8a", lw=1.15, ls=":", label="Old maximum α=4"),
]
# One common legend, placed only if it clears every response segment in that panel.
legend = None
placement = None
for ax in axes:
    for loc in ["upper left", "upper right"]:
        leg = ax.legend(
            handles=handles,
            loc=loc,
            ncol=2,
            fontsize=11.5,
            frameon=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor="none",
            columnspacing=0.9,
            handlelength=2.1,
            borderpad=0.45,
        )
        fig.canvas.draw()
        bb = leg.get_window_extent(fig.canvas.get_renderer())
        hit = False
        for line in ax.lines[:8]:
            xy = np.c_[line.get_xdata(), line.get_ydata()]
            xy = ax.transData.transform(xy)
            dense = np.concatenate([a + (b - a) * np.linspace(0, 1, 50)[:, None] for a, b in itertools.pairwise(xy)])
            inside = (
                (dense[:, 0] >= bb.x0 - 3)
                & (dense[:, 0] <= bb.x1 + 3)
                & (dense[:, 1] >= bb.y0 - 3)
                & (dense[:, 1] <= bb.y1 + 3)
            )
            hit |= bool(np.any(inside))
        if not hit:
            legend = leg
            placement = {"panel": panels[list(axes).index(ax)][2], "location": loc}
            break
        leg.remove()
    if legend:
        break
if legend is None:
    fig.subplots_adjust(top=0.80)
    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        fontsize=11.5,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.4,
    )
    placement = {"location": "common above panels; all inside attempts intersected response data"}
fig.savefig(
    output_dir / "validation_velocity_alpha_response.pdf",
    metadata={"Title": "Validation gain response: velocity", "Creator": "VAL-only frozen-score plotting source"},
)
fig.savefig(output_dir / "validation_velocity_alpha_response.png", dpi=180)
plt.close(fig)
caption = "Chronos-2 validation effect recovery across gain magnitudes for independent positive/negative velocity and balanced-sign reversal. At each α, SAE/PCA and each random decoder draw choose their own best K∈{1,3,5} within each fit; curves then average three fit replicas. Random/isotropic curves average all ten draws’ losses. These are per-α validation envelopes, not policies selected from the pooled curve. All nine groups have complete evaluated0–1024 coverage. The vertical line marks the old maximumα=4; gains scale a fit-specific hidden reference norm. Gain uses a zero-inclusive symlog scale; effect MAE is linear with common y limits. No fresh TEST performance is shown."
caption = caption.replace("evaluated0", "evaluated 0").replace("maximumα", "maximum α")
(output_dir / "validation_caption.md").write_text(caption + "\n")
(output_dir / "validation_caption.tex").write_text(
    caption.replace("α", r"$\alpha$").replace("K∈{1,3,5}", r"$K\in\{1,3,5\}$") + "\n"
)
prov = {
    "stage": "VALIDATION ONLY; provisional graphic pending independent collector/plot audit",
    "model": "Chronos-2",
    "panels": [{"arm": a, "group": g, "fit_count": 3, "label": label} for a, g, label in panels],
    "gains": gains,
    "methods": methods,
    "random_loss_draw_count": 10,
    "aggregation": "At each alpha, own K envelope per method/draw within each fit group; mean all draws then equalmean3fits separately for each panel. No pooled-policy selection.",
    "legend": placement,
    "selected_policy_versions": "OLD archivedold_selection_json; FINAL adaptive-expandedselection_json; phase1 retained asdiagnostic.",
    "high_gain_stage": "Adaptive phase2 approved afterVALphase1 review and before anyfreshTEST forecasts; allvelocitygroups shared0..1024.",
    "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [P, Q]},
    "source_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "plot_rows": len(plot_rows),
    "group_envelope_rows": len(group_envelopes),
}
(output_dir / "validation_figure_provenance.v1.json").write_text(json.dumps(prov, indent=2) + "\n")
print(
    json.dumps(
        {
            "output": str(output_dir),
            "legend": placement,
            "plot_rows": len(plot_rows),
            "group_envelopes": len(group_envelopes),
            "policy_rows": len(vp),
        }
    )
)
