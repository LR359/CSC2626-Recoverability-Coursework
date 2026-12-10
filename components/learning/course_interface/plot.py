"""Standalone figures for the complete diagnostic panel; no selected favorable runs."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from course_interface.common import BASE, CONFIG


def main():
    result = json.loads((BASE / "RESULTS.json").read_text())
    cfg = json.loads(CONFIG.read_text())
    rows = result["rows"]
    arms = [
        "B_50hz",
        "B_10hz",
        "R_50hz",
        "R_10hz",
        "reference_original",
        "reference_common",
        "equal_label_original",
        "equal_label_common",
    ]
    colors = {"SUPPORTED": 0, "REFUTED": 1, "UNRESOLVED": 2}
    by = {(r["context"], r["arm"]): r for r in rows}
    matrix = np.array([[colors[by[c, a]["status"]] for a in arms] for c in cfg["contexts"]])
    fig, (ax, b) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax.imshow(
        matrix,
        cmap=ListedColormap(["#27986a", "#c95757", "#aab1bb"]),
        vmin=0,
        vmax=2,
        aspect="auto",
    )
    for i, c in enumerate(cfg["contexts"]):
        for j, a in enumerate(arms):
            ax.text(
                j,
                i,
                ["S", "F", "U"][matrix[i, j]],
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    ax.set_yticks(
        range(4), ["TRAIN occupied", "TRAIN open", "Validation occupied", "Validation open"]
    )
    ax.set_xticks(
        range(8),
        [
            "B\n50Hz",
            "B\n10Hz",
            "R\n50Hz",
            "R\n10Hz",
            "Ref\noriginal",
            "Ref\ncommon",
            "Learned\noriginal",
            "Learned\ncommon",
        ],
        fontsize=9,
    )
    ax.set_title("All 32 physical outcomes: S supported / F refuted / U unresolved")
    selected = arms[4:]
    for i, a in enumerate(selected):
        values = [by[c, a]["pre_cue_max_abs_difference_from_B50"]["d_m"] for c in cfg["contexts"]]
        b.bar(i, np.mean(values), color="#667e9e" if "original" in a else "#35a7a0", alpha=0.7)
        b.scatter(
            np.array([i] * 4) + np.linspace(-0.12, 0.12, 4), values, color="#182536", s=20, zorder=3
        )
    b.set_xticks(
        range(4),
        ["Reference\noriginal", "Reference\ncommon", "Learned\noriginal", "Learned\ncommon"],
        fontsize=9,
    )
    b.set_ylabel("Maximum pre-cue lateral difference from B50 (m)")
    b.set_title("Approach drift: each dot is one context")
    b.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Controller cadence and pre-emergency approach", fontweight="bold")
    fig.text(
        0.02,
        0.02,
        "Four existing TRAIN/validation contexts in two base groups. One execution per condition; no fresh-test or causal-certainty claim. Learned = equal-label/full identical weights.",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(BASE / "interface_results.png", dpi=180)
    fig.savefig(BASE / "interface_results.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
