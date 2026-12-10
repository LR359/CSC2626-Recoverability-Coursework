"""Generate the complete outcome table, paired progress descriptives and figure."""

from collections import Counter
import numpy as np
from course_selector.common import BASE, read, write

LABELS = {
    "library_B": "Always brake (B)",
    "library_R": "Library R",
    "library_BR": "Library BR",
    "checked_reference": "Checked reference selector",
    "reference": "Reference-trained selector",
    "equal_label": "Equal-label selector",
    "full": "Full selector",
    "continuous_reference": "Continuous reference / common approach",
    "continuous_equal_label": "Continuous equal=full / common approach",
}


def main():
    test = read(BASE / "TEST_RESULTS.json")
    val = read(BASE / "VALIDATION_RESULTS.json")
    data = read(BASE / "DATASET.json")
    rows = test["rows"]
    arms = list(test["summary"])
    by = {(r["context"], r["arm"]): r for r in rows}
    contexts = list(dict.fromkeys(r["context"] for r in rows))
    comparisons = {}
    for arm in arms:
        pairs = []
        for context in contexts:
            r, b = by[context, arm], by[context, "library_B"]
            if r["status"] == b["status"] == "SUPPORTED" and r["alignment_to_B"]["pass_alignment"]:
                pairs.append(
                    dict(
                        context=context,
                        group=r["group"],
                        progress_gain_m=r["progress_m"] - b["progress_m"],
                        rms_long_accel_difference=r["comfort"]["rms_long_accel_mps2"]
                        - b["comfort"]["rms_long_accel_mps2"],
                        rms_lateral_accel_difference=r["comfort"]["rms_lateral_accel_mps2"]
                        - b["comfort"]["rms_lateral_accel_mps2"],
                    )
                )
        group_means = {
            g: float(np.mean([p["progress_gain_m"] for p in pairs if p["group"] == g]))
            for g in sorted({p["group"] for p in pairs})
        }
        comparisons[arm] = dict(
            supported_pairs=len(pairs),
            group_progress_gains_m=group_means,
            macro_group_progress_gain_m=(
                float(np.mean(list(group_means.values()))) if group_means else None
            ),
            pairs=pairs,
        )
    write(
        BASE / "PAIRED_PROGRESS.json",
        dict(
            scope="Both executions must be supported and the public approach must pass the frozen alignment gate; no progress credit for collisions, unresolved outcomes or unmatched histories. This is conditional progress, not a safety improvement or a comfort benefit.",
            comparisons=comparisons,
        ),
    )
    selector_arms = ["reference", "equal_label", "full"]
    common_contexts = [
        c
        for c in contexts
        if by[c, "library_B"]["status"] == "SUPPORTED"
        and all(
            by[c, a]["status"] == "SUPPORTED" and by[c, a]["alignment_to_B"]["pass_alignment"]
            for a in selector_arms
        )
    ]
    common_progress = {}
    for arm in selector_arms:
        group_gains = {
            g: float(
                np.mean(
                    [
                        by[c, arm]["progress_m"] - by[c, "library_B"]["progress_m"]
                        for c in common_contexts
                        if by[c, arm]["group"] == g
                    ]
                )
            )
            for g in sorted({by[c, arm]["group"] for c in common_contexts})
        }
        common_progress[arm] = dict(
            group_gains_m=group_gains,
            macro_group_gain_m=float(np.mean(list(group_gains.values()))) if group_gains else None,
        )
    write(
        BASE / "COMMON_SELECTOR_PROGRESS.json",
        dict(
            contexts=common_contexts,
            comparisons=common_progress,
            scope="The same supported, history-matched contexts for all three selectors and B; descriptive progress only, no optimized-progress or comfort claim",
        ),
    )
    lines = [
        "# Committed selector: complete physical results",
        "",
        "All conditions use the same approach, cue, 0.65 s queue, 50 Hz physics and 28 s horizon. Models were frozen after the six validation executions, before any fresh-test simulation. No test-driven tuning or outcome-dependent retries.",
        "",
        "## Physical validation",
        "",
        "| Selector | Supported | Refuted | Unresolved | Choices |",
        "|---|---:|---:|---:|---|",
    ]
    for arm, s in val["summary"].items():
        o = s["outcomes"]
        lines.append(
            "| %s | %d | %d | %d | %s |"
            % (
                LABELS[arm],
                o.get("SUPPORTED", 0),
                o.get("REFUTED", 0),
                o.get("UNRESOLVED", 0),
                ", ".join(k + ":" + str(v) for k, v in s["selections"].items()),
            )
        )
    lines += [
        "",
        "Two existing c06 contexts from one validation base group. All six choices were independently supported and all six physical executions were supported. This is development evidence, not the fresh test.",
        "",
        "## Fresh grouped test",
        "",
        "**81 executions, nine contexts, three held-out parameter groups.** The 27 library executions include the always-brake baseline. The six other conditions contribute 54 executions. Group siblings are correlated; these are not 81 independent scenarios.",
        "",
        "| Condition | Supported | Refuted | Unresolved | Ego contacts | Choices | Matched reference support (S/F/U) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for arm, s in test["summary"].items():
        o = s["outcomes"]
        support = s["selected_reference_support"]
        lines.append(
            "| %s | %d | %d | %d | %d | %s | %s |"
            % (
                LABELS[arm],
                o.get("SUPPORTED", 0),
                o.get("REFUTED", 0),
                o.get("UNRESOLVED", 0),
                s["contacts"],
                ", ".join(k + ":" + str(v) for k, v in s["selections"].items()) or "continuous",
                (
                    "/".join(str(support.get(k, 0)) for k in ["SUPPORTED", "REFUTED", "UNRESOLVED"])
                    if support
                    else "not applicable"
                ),
            )
        )
    lines += [
        "",
        "## Every fresh context",
        "",
        "S = supported; F = refuted; U = unresolved. Choice shown after slash.",
        "",
        "| Context | " + " | ".join(LABELS[a] for a in arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    for c in contexts:
        lines.append(
            "| "
            + c
            + " | "
            + " | ".join(
                {"SUPPORTED": "S", "REFUTED": "F", "UNRESOLVED": "U"}[by[c, a]["status"]]
                + (" / " + by[c, a]["selected"] if by[c, a]["selected"] else "")
                for a in arms
            )
            + " |"
        )
    lines += [
        "",
        "## Conditional progress against always-brake",
        "",
        "Only contexts where both executions are supported and the approach passes the frozen history-alignment gate are compared. First average within each base group, then across represented groups. These arm-specific subsets differ, so do not rank methods using this table; use the common subset below. No confidence interval or independence claim is justified by three groups.",
        "",
        "| Condition | Supported matched pairs | Mean group gain on arm-specific subset |",
        "|---|---:|---:|",
    ]
    for a, c in comparisons.items():
        lines.append(
            "| %s | %d | %s |"
            % (
                LABELS[a],
                c["supported_pairs"],
                (
                    "%.2f m" % c["macro_group_progress_gain_m"]
                    if c["macro_group_progress_gain_m"] is not None
                    else "n/a"
                ),
            )
        )
    lines += [
        "",
        "For a comparison across the three selectors, the common supported and history-matched intersection contains **%d contexts**: %s. All three use exactly this same subset in COMMON_SELECTOR_PROGRESS.json."
        % (len(common_contexts), ", ".join(common_contexts)),
    ]
    lines.append("")
    for arm, values in common_progress.items():
        gain = values["macro_group_gain_m"]
        lines.append(
            "- %s: %s mean group progress gain over B on that common subset."
            % (LABELS[arm], "%.2f m" % gain if gain is not None else "n/a")
        )
    lines += [
        "",
        "Full per-context progress, acceleration and jerk metrics are in TEST_RESULTS.json and PAIRED_PROGRESS.json. Evasive progress can cost more lateral acceleration; it is not automatically more comfortable.",
        "",
        "## Training and qualification",
        "",
        "Each arm receives 16 qualified TRAIN histories (six base groups), and the checkpoint uses seven qualified validation histories (three base groups). Two histories in each split have no qualified target and remain excluded. All targets are initial-cue labels; this is not learner-state aggregation.",
        "",
        "Targets are uniform over checked supported options. Unknown and unchecked logits are excluded from cross-entropy, not converted to negative labels. The reference checks three candidates; the two learned teachers each check exactly two. This differs from the earlier first-supported stopping rule. Equal-label and full targets are distinct here, so both conditions are retained. Frozen continuous equal-label/full weights remain identical and share one baseline.",
        "",
        "Reference support is conditioned on numerical public-history and cue-state alignment, using the old thresholds. An unresolved or unmatched reference is not evidence of failure or success. Physical outcome is separately computed from the complete rollout, including traffic quality, all prefix violations and terminal stability.",
        "",
        "No world-model architecture, world-model weights, controller implementation, queue, evaluator or old results were changed. One selector seed and one constructed scenario family limit the conclusion. The added world-model loss need not win for this to be a useful imitation repair.",
        "",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(lines))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    colors = {"SUPPORTED": 0, "REFUTED": 1, "UNRESOLVED": 2}
    matrix = np.array([[colors[by[c, a]["status"]] for a in arms] for c in contexts])
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(
        matrix,
        cmap=ListedColormap(["#268267", "#c55c57", "#a79569"]),
        vmin=0,
        vmax=2,
        aspect="auto",
    )
    for i, c in enumerate(contexts):
        for j, a in enumerate(arms):
            r = by[c, a]
            text = ["S", "F", "U"][matrix[i, j]] + (" / " + r["selected"] if r["selected"] else "")
            if not r["alignment_to_B"]["pass_alignment"]:
                text += " †"
            ax.text(
                j, i, text, ha="center", va="center", color="white", fontsize=10, fontweight="bold"
            )
    ax.set_yticks(range(len(contexts)), contexts)
    ax.set_xticks(
        range(len(arms)),
        [
            "Always B",
            "Library R",
            "Library BR",
            "Checked\nreference",
            "Selector\nreference",
            "Selector\nequal-label",
            "Selector\nfull",
            "Continuous\nreference",
            "Continuous\nequal=full",
        ],
    )
    ax.set_title(
        "Committed recovery selection: all fresh physical outcomes", pad=18, fontweight="bold"
    )
    fig.text(
        0.03,
        0.025,
        "S supported / F refuted / U unresolved. Three held-out parameter groups × three corridor contexts; one execution per arm/context, one selector seed.\nSame approach protocol, controller library, queue and horizon. Choice after slash; continuous policies output commands.\n† Approach history fails independent-reference matching; the displayed physical outcome is retained.",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(BASE / "selector_results.png", dpi=180)
    fig.savefig(BASE / "selector_results.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
