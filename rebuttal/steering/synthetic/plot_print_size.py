"""Print-size layouts from immutable, previously audited plot-point CSVs."""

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

output_dir = RUN_ROOT / "runs/synthetic_alpha_search_20261113/figure_packet_v1"
S = output_dir
order = [
    "no_edit",
    "input_counterfactual",
    "sae",
    "pca_variance",
    "pca_contrast",
    "raw",
    "residual",
    "sae_full",
    "random_decoder_mean",
    "random_isotropic_mean",
]
labels = [
    "No edit",
    "Native response",
    "SAE",
    "PCA variance",
    "PCA contrast",
    "Raw hidden",
    "Residual",
    "Full SAE",
    "Random decoder",
    "Isotropic",
]
style = {"old": ("#0072B2", "o", -0.13), "expanded": ("#D55E00", "s", 0.13), "reference": ("#6f747a", "D", 0)}
limits = (0.03902843306133831, 0.06837105544686324)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read(name):
    return list(csv.DictReader((S / name).open()))


def panel(ax, arm, rows, repeats, main=False):
    for yi, method in enumerate(order):
        versions = ["reference"] if method in order[:2] else (["expanded"] if main else ["old", "expanded"])
        for version in versions:
            r = next(x for x in rows if x["arm"] == arm and x["method"] == method and x["version"] == version)
            c, m, offset = style[version]
            y = yi + (0 if main else offset)
            if method.startswith("random_"):
                ds = sorted(
                    [x for x in repeats if x["arm"] == arm and x["method"] == method and x["version"] == version],
                    key=lambda x: int(x["draw"]),
                )
                assert len(ds) == 10
                offsets = np.linspace(-0.075, 0.075, 10) if main else np.linspace(-0.05, 0.05, 10)
                ax.scatter(
                    [float(d["effect_mae"]) for d in ds],
                    y + offsets,
                    s=5.5,
                    color=c,
                    marker=m,
                    alpha=0.48,
                    linewidths=0,
                    zorder=3,
                )
            low, high, value = map(float, [r["ci_low"], r["ci_high"], r["effect_mae"]])
            ax.scatter([value], [y], s=7, color=c, marker=m, linewidths=0.25, zorder=4)
            ax.hlines(y, low, high, color=c, lw=1.3, zorder=5)
            ax.vlines([low, high], y - 0.085, y + 0.085, color=c, lw=1.0, zorder=6)
    ax.set_xlim(*limits)
    ax.set_ylim(9.5, -0.5)
    ax.set_yticks(range(10), labels)
    ax.set_xticks([0.04, 0.05, 0.06], ["0.04", "0.05", "0.06"])
    ax.grid(axis="x", color="#dde2e6", lw=0.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=3, pad=4)


main = read("main_plot_points.csv")
mr = read("main_repeat_points.csv")
full = read("appendix_plot_points.csv")
fr = read("appendix_repeat_points.csv")
assert (len(main), len(mr), len(full), len(fr)) == (20, 40, 36, 80)
fig, axes = plt.subplots(1, 2, figsize=(5.5, 4.0), sharey=True, sharex=True)
fig.subplots_adjust(left=0.26, right=0.985, bottom=0.16, top=0.855, wspace=0.13)
for ax, arm, title in zip(axes, ["independent", "reversal"], ["Independent rules", "Balanced reversal"], strict=False):
    panel(ax, arm, main, mr, True)
    ax.set_title(title, pad=9)
fig.supxlabel("Analytic effect MAE (lower is better)", x=0.615, y=0.035, fontsize=10.5)
fig.legend(
    handles=[
        Line2D([], [], color="#333333", marker="s", ls="-", markersize=2.7, lw=1.3, label="Mean + 95% CI"),
        Line2D([], [], color="#D55E00", marker="o", ls="none", markersize=2.2, alpha=0.5, label="Random-repeat means"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.57, 0.995),
    ncol=2,
    frameon=False,
    fontsize=9.5,
    handlelength=1.4,
    columnspacing=1.1,
)
fig.savefig(
    output_dir / "synthetic_method_comparison.pdf",
    metadata={"Title": "Synthetic method comparison", "Creator": "Audited frozen plot points; print-size layout"},
)
fig.savefig(output_dir / "synthetic_method_comparison.png", dpi=180)
plt.close(fig)
fig, axes = plt.subplots(2, 1, figsize=(5.5, 7.1), sharex=True)
fig.subplots_adjust(left=0.26, right=0.985, bottom=0.095, top=0.875, hspace=0.32)
for ax, arm, title in zip(axes, ["independent", "reversal"], ["Independent rules", "Balanced reversal"], strict=False):
    panel(ax, arm, full, fr)
    ax.set_title(title, pad=9)
    ax.tick_params(axis="x", labelbottom=True)
fig.supxlabel("Analytic effect MAE (lower is better)", x=0.615, y=0.025, fontsize=10.5)
fig.legend(
    handles=[
        Line2D([], [], color=style["old"][0], marker="o", ls="-", markersize=2.7, lw=1.3, label="Initial gains"),
        Line2D([], [], color=style["expanded"][0], marker="s", ls="-", markersize=2.7, lw=1.3, label="Expanded gains"),
        Line2D([], [], color=style["reference"][0], marker="D", ls="-", markersize=2.7, lw=1.3, label="Reference"),
        Line2D([], [], color="#777777", marker="o", ls="none", markersize=2.2, alpha=0.5, label="Random-repeat means"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.59, 0.995),
    ncol=2,
    frameon=False,
    fontsize=9.5,
    handlelength=1.5,
    columnspacing=1.3,
)
fig.savefig(
    output_dir / "synthetic_policy_comparison_stacked.pdf",
    metadata={"Title": "Synthetic policy comparison", "Creator": "Audited frozen plot points; print-size layout"},
)
fig.savefig(output_dir / "synthetic_policy_comparison_stacked.png", dpi=180)
plt.close(fig)
record = {
    "main": {
        "PDF": "synthetic_method_comparison.pdf",
        "inches": [5.5, 4.0],
        "mean_CI_points": 20,
        "random_repeat_points": 40,
        "policies": "Final expanded + references",
    },
    "appendix": {
        "PDF": "synthetic_policy_comparison_stacked.pdf",
        "inches": [5.5, 7.1],
        "mean_CI_points": 36,
        "random_repeat_points": 80,
        "policies": "Initial + expanded + references",
    },
    "font_points": {"method_labels": 10, "axis_ticks": 10, "axis_label": 10.5, "panel_headings": 11, "legend": 9.5},
    "x_limits": limits,
    "all_data_and_CI_values": "Unchanged from V4; main is exact final/reference subset",
    "repeat_offset": "Fixed deterministic by draw index, not random jitter",
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in S.glob("*.csv")},
}
(S / "plot_metadata.json").write_text(json.dumps(record, indent=2) + "\n")
print("Print-size main20/40 and appendix36/80 authored from frozen values.")
