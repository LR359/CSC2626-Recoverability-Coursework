"""Static, exportable held-out dynamics comparison (no confidence claims)."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from course_dynamics_repair.freeze import BASE


def main():
    rows = json.loads((BASE / "DYNAMICS_DIAGNOSIS.json").read_text())["results"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, component, title in zip(
        axes,
        ["all", "object_motion", "visibility_known"],
        ["All normalized features", "Observed-object motion", "Visibility and known tracks"],
    ):
        for model, label in [
            ("persistence", "Persistence"),
            ("constant_velocity", "Constant velocity"),
            ("equal_label", "Residual: equal labels"),
            ("full_diagnostic", "Residual: full objective"),
        ]:
            r = sorted(
                [
                    r
                    for r in rows
                    if r["split"] == "test"
                    and r["region"] == "critical_3s"
                    and r["component"] == component
                    and r["model"] == model
                    and r["mse"] is not None
                ],
                key=lambda r: r["steps"],
            )
            ax.plot([x["steps"] for x in r], [x["mse"] for x in r], marker="o", label=label)
        ax.set(
            title=title,
            xlabel="Prediction intervals (usually 0.1 s)",
            ylabel="Normalized MSE",
            yscale="log",
        )
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Held-out critical windows • recorded-action prediction • one seed", fontsize=12)
    fig.savefig(BASE / "dynamics_horizons.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
