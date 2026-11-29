"""Generate the figures used by poster-revised.html.

The values are the five-seed means recorded for seeds 2024--2028.  Keeping the
numbers here makes the poster figures reviewable instead of embedding opaque
base64 images in the HTML.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


OUTPUT_DIR = Path(__file__).resolve().parent
NAVY = "#1b365d"
BLUE = "#2d80b3"
TEAL = "#149a7e"
AMBER = "#e99a0c"
PURPLE = "#7b60a9"
SLATE = "#64748b"


def style_axes(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#b8c5d4")
    axis.tick_params(colors="#334155", labelsize=11)
    axis.grid(axis="x", color="#dbe3ec", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)


def plot_noise_sensitivity() -> None:
    rates = np.array([5, 10, 20])
    values = {
        "Diginetica": {
            "Deletion": ([0.568, 1.152, 2.255], [0.047, 0.117, 0.181]),
            "Mixed": ([3.183, 6.374, 13.359], [0.072, 0.103, 0.118]),
            "Substitution": ([4.401, 9.005, 17.716], [0.047, 0.112, 0.198]),
        },
        "RetailRocket": {
            "Deletion": ([0.270, 0.508, 1.190], [0.051, 0.085, 0.058]),
            "Mixed": ([2.034, 4.105, 8.818], [0.040, 0.076, 0.085]),
            "Substitution": ([2.749, 5.356, 11.100], [0.060, 0.123, 0.136]),
        },
    }
    colors = {"Deletion": TEAL, "Mixed": AMBER, "Substitution": BLUE}

    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), sharey=True, constrained_layout=True)
    for axis, (dataset, conditions) in zip(axes, values.items(), strict=True):
        for condition, (means, deviations) in conditions.items():
            axis.errorbar(
                rates,
                means,
                yerr=deviations,
                marker="o",
                markersize=7,
                linewidth=2.4,
                capsize=3,
                color=colors[condition],
                label=condition,
            )
        axis.set_xticks(rates, ["5%", "10%", "20%"])
        axis.set_xlabel("Corrupted clicks", fontsize=12, color=NAVY)
        axis.set_title(dataset, fontsize=16, weight="bold", color=NAVY)
        axis.set_ylim(0, 19.5)
        axis.grid(axis="y", color="#dbe3ec", linewidth=0.8, alpha=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#b8c5d4")
        axis.tick_params(colors="#334155", labelsize=11)
    axes[0].set_ylabel("Relative Recall@20 decrease (%)", fontsize=12, color=NAVY)
    axes[0].legend(frameon=False, fontsize=11, loc="upper left")
    figure.suptitle(
        "Noise sensitivity grows with corruption severity",
        fontsize=18,
        weight="bold",
        color=NAVY,
    )
    figure.savefig(OUTPUT_DIR / "noise_sensitivity.png", dpi=220, facecolor="white")
    plt.close(figure)


def plot_intervention_effects() -> None:
    rows = ["SR-GNN-DA", "Recency SSL", "Masked Recency", "Masked Uniform"]
    columns = ["Clean R", "Noisy R", "Clean MRR", "Noisy MRR"]
    values = {
        "Diginetica": np.array(
            [
                [-0.091, -0.112, -0.074, -0.075],
                [-0.429, -0.466, -0.323, -0.366],
                [-0.114, -0.134, -0.020, -0.047],
                [-0.051, -0.079, -0.026, -0.053],
            ]
        ),
        "RetailRocket": np.array(
            [
                [0.236, 0.264, 0.003, 0.035],
                [0.196, 0.203, -0.002, -0.005],
                [0.154, 0.160, 0.000, 0.010],
                [0.151, 0.150, 0.004, 0.021],
            ]
        ),
    }
    color_map = LinearSegmentedColormap.from_list(
        "intervention_delta", [AMBER, "#ffffff", TEAL]
    )

    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.7), constrained_layout=True)
    image = None
    for axis, (dataset, matrix) in zip(axes, values.items(), strict=True):
        image = axis.imshow(matrix, cmap=color_map, vmin=-0.5, vmax=0.5, aspect="auto")
        axis.set_xticks(np.arange(len(columns)), columns)
        axis.set_yticks(np.arange(len(rows)), rows)
        axis.set_title(dataset, fontsize=16, weight="bold", color=NAVY, pad=12)
        axis.tick_params(axis="x", labelrotation=0, labelsize=10, colors="#334155")
        axis.tick_params(axis="y", labelsize=10, colors="#334155")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    weight="bold" if abs(value) >= 0.15 else "normal",
                    color=NAVY,
                )
        axis.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        axis.grid(which="minor", color="#dbe3ec", linewidth=1.2)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)

    figure.suptitle(
        "SR-GNN intervention effects (percentage-point change vs plain SR-GNN)",
        fontsize=17,
        weight="bold",
        color=NAVY,
    )
    color_bar = figure.colorbar(image, ax=axes, orientation="horizontal", shrink=0.55, pad=0.09)
    color_bar.set_label("Worse ← change from SR-GNN → Better", fontsize=11, color=NAVY)
    color_bar.ax.tick_params(labelsize=9, colors="#334155")
    figure.savefig(OUTPUT_DIR / "intervention_effects.png", dpi=220, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    plot_noise_sensitivity()
    plot_intervention_effects()
