"""Select the plotted policies and random-repeat means from the held-out summaries."""

import csv

import numpy as np

from rebuttal.steering.paths import RUN_ROOT


def main():
    run = RUN_ROOT / "runs/synthetic_alpha_search_20261113"
    output = run / "figure_packet_v1"
    output.mkdir(exist_ok=True)

    with (run / "fresh_bootstrap.v1.csv").open(newline="") as stream:
        points = [
            row
            for row in csv.DictReader(stream)
            if row["scope"] == "all_rules" and row["sign"] in ("correct", "reference")
        ]

    repeats = []
    with np.load(run / "fresh_effectmae_per_pair.v1.npz", allow_pickle=False) as losses:
        for method in ("random_decoder", "random_isotropic"):
            values = losses[f"{method}_effect_mae"]
            correct = losses["signs"].tolist().index("correct")
            means = values[..., correct, :].mean(axis=(1, 2, 3), dtype=np.float64)
            for arm_index, arm in enumerate(losses["arms"].tolist()):
                for version_index, version in enumerate(losses["versions"].tolist()):
                    for draw, value in enumerate(means[arm_index, version_index]):
                        repeats.append(
                            {
                                "arm": arm,
                                "version": version,
                                "method": f"{method}_mean",
                                "draw": draw,
                                "effect_mae": value,
                            }
                        )

    for scope in ("appendix", "main"):
        for name, rows in (("plot_points", points), ("repeat_points", repeats)):
            subset = rows if scope == "appendix" else [row for row in rows if row["version"] != "old"]
            with (output / f"{scope}_{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=subset[0].keys())
                writer.writeheader()
                writer.writerows(subset)


if __name__ == "__main__":
    main()
