"""Export a scientific figure; seed spread is not a confidence interval."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from course_comparison.common import BASE


def main():
    result = json.loads((BASE / "RESULTS.json").read_text())
    rows = result["test_cue_endpoint"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    a, b = axes
    labels = [
        "Descriptor\nmean",
        "Descriptor\nmedian",
        "Direct\nhistory",
        "Equal-label\nworld model",
        "Full\nworld model",
    ]
    keys = ["descriptor_mean", "descriptor_median", "direct_history", "equal_label", "full"]
    for i, k in enumerate(keys):
        vals = [
            v["macro_group_margin_mae"]
            for name, v in rows.items()
            if name == k or name.startswith(k + "_seed")
        ]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        a.bar(
            i,
            np.mean(vals),
            width=0.65,
            color=["#94a3b8", "#64748b", "#22a699", "#3670b5", "#e68a2e"][i],
            alpha=0.8,
        )
        a.scatter(np.linspace(i - 0.12, i + 0.12, len(vals)), vals, color="#172033", s=22, zorder=3)
    a.set_xticks(range(5), labels)
    a.set_ylabel("Macro group clipped-margin MAE ↓")
    a.set_title("Fresh parameter-group test: initial cue")
    bottom = np.zeros(3)
    arms = ["reference", "equal_label", "full"]
    for status, color in [
        ("SUPPORTED", "#25a56f"),
        ("REFUTED", "#ce5050"),
        ("UNRESOLVED", "#c5c9d0"),
        ("PENDING", "#f6c650"),
    ]:
        values = np.array([result["student_counts"][arm].get(status, 0) for arm in arms])
        b.bar(range(3), values, bottom=bottom, label=status.title(), color=color, width=0.6)
        bottom += values
    b.set_xticks(range(3), ["Reference\nteacher", "Equal-label\nteacher", "Full\nteacher"])
    b.set_ylabel("Executed test contexts")
    b.set_ylim(0, 10)
    b.set_title("Matched student executions: nine per arm")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)
    fig.suptitle("Recovery-profile learning and checked imitation", fontweight="bold")
    fig.text(
        0.02,
        0.02,
        "Dots: all three model seeds. Shared physical test data; seed spread is not a confidence interval. One motorway template.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])
    fig.savefig(BASE / "comparison_results.png", dpi=180)
    fig.savefig(BASE / "comparison_results.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
