"""Main Figure 6: intended grayscale/green style, immutable final-policy data."""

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
rows = list(csv.DictReader((S / "main_plot_points.csv").open()))
repeats = list(csv.DictReader((S / "main_repeat_points.csv").open()))
assert (len(rows), len(repeats)) == (20, 40)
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
    "Zero effect",
    "Native response",
    "Sparse SAE",
    "PCA variance",
    "PCA contrast",
    "Raw hidden",
    "Residual",
    "Full SAE",
    "Random decoder",
    "Isotropic",
]
green = "#27896F"
gray = "#4B5258"
ref = "#7B8288"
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
fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.6), sharey=True, sharex=True)
fig.subplots_adjust(left=0.26, right=0.985, bottom=0.16, top=0.835, wspace=0.13)
for ax, arm, title in zip(
    axes, ["independent", "reversal"], ["(a) Independent rules", "(b) Balanced reversal"], strict=False
):
    ax.axhspan(1.56, 2.44, color="#EAF4F1", zorder=0)
    for yi, method in enumerate(order):
        version = "reference" if method in order[:2] else "expanded"
        r = next(x for x in rows if x["arm"] == arm and x["method"] == method and x["version"] == version)
        color = green if method == "sae" else (ref if version == "reference" else gray)
        marker = "D" if version == "reference" else "o"
        if method.startswith("random_"):
            ds = sorted(
                [x for x in repeats if x["arm"] == arm and x["method"] == method and x["version"] == version],
                key=lambda x: int(x["draw"]),
            )
            assert len(ds) == 10
            ax.scatter(
                [float(d["effect_mae"]) for d in ds],
                yi + np.linspace(-0.075, 0.075, 10),
                s=5.5,
                color=gray,
                alpha=0.4,
                linewidths=0,
                zorder=3,
            )
        low, high, value = map(float, [r["ci_low"], r["ci_high"], r["effect_mae"]])
        ax.scatter([value], [yi], s=8 if method == "sae" else 7, color=color, marker=marker, linewidths=0.25, zorder=4)
        ax.hlines(yi, low, high, color=color, lw=1.4, zorder=5)
        ax.vlines([low, high], yi - 0.085, yi + 0.085, color=color, lw=1.1, zorder=6)
    ax.set_title(title, pad=9)
    ax.set_xlim(*limits)
    ax.set_ylim(9.5, -0.5)
    ax.set_yticks(range(10), labels)
    ax.set_xticks([0.04, 0.05, 0.06], ["0.04", "0.05", "0.06"])
    ax.grid(axis="x", color="#DDE2E6", lw=0.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=3, pad=4)
for tick in axes[0].get_yticklabels():
    if tick.get_text() == "Sparse SAE":
        tick.set_color(green)
        tick.set_fontweight("bold")
fig.supxlabel("Effect MAE (lower is better)", x=0.615, y=0.035, fontsize=10.5)
fig.legend(
    handles=[
        Line2D([], [], color=gray, marker="o", ls="-", markersize=2.7, lw=1.4, label="Mean + 95% CI"),
        Line2D([], [], color=gray, marker="o", ls="none", markersize=2.2, alpha=0.4, label="Random-repeat means"),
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
    metadata={
        "Title": "Synthetic method comparison",
        "Creator": "Frozen final-policy data; intended main Figure 6 style",
    },
)
fig.savefig(output_dir / "synthetic_method_comparison.png", dpi=180)
plt.close(fig)
record = {
    "style_reference": "Original uploaded synthetic_fresh_comparison.pdf: green Sparse SAE highlight, grayscale controls, gray reference diamonds",
    "native_inches": [5.5, 3.6],
    "mean_CI_points": 20,
    "random_repeat_points": 40,
    "frozen_values": "Unchanged final/reference subset of audited V4 data",
    "headings": ["(a) Independent rules", "(b) Balanced reversal"],
    "method_and_axis_fonts_pt": 10,
    "panel_heading_pt": 11,
    "x_limits": limits,
    "appendix_PDF_changed": False,
    "data_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [S / "main_plot_points.csv", S / "main_repeat_points.csv"]
    },
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(S / "main_intended_style_metadata.json").write_text(json.dumps(record, indent=2) + "\n")
print("Main intended-style20/40 authored; appendix untouched.")
