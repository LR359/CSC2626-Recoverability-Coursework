"""Training-only descriptor means expose trivial controller-identity shortcuts."""

import collections, json
import numpy as np
from course_dynamics_repair.freeze import BASE


def main():
    rows = json.loads((BASE / "dataset_v1.json").read_text())["records"]
    buckets = collections.defaultdict(list)
    for r in rows:
        if r["split"] == "train" and r["resolved"]:
            buckets[tuple(r["descriptor"])].append(r["margin"])
    means = {k: float(np.mean(v)) for k, v in buckets.items()}
    fallback = float(np.mean([v for values in buckets.values() for v in values]))
    predictions = [
        dict(
            tag=r["tag"],
            split=r["split"],
            resolved=r["resolved"],
            reference=r["margin"],
            predicted=means.get(tuple(r["descriptor"]), fallback),
        )
        for r in rows
    ]
    metrics = {}
    for split in ["train", "validation", "test"]:
        rs = [r for r in predictions if r["split"] == split and r["resolved"]]
        accepted = [r for r in rs if r["predicted"] >= 0]
        supported = [r for r in rs if r["reference"] >= 0]
        metrics[split] = dict(
            resolved=len(rs),
            margin_mae=(
                float(np.mean([abs(r["predicted"] - r["reference"]) for r in rs])) if rs else None
            ),
            false_admissions=sum(r["reference"] < 0 for r in accepted),
            accepted=len(accepted),
            false_rejections=sum(r["predicted"] < 0 for r in supported),
            supported=len(supported),
        )
    out = dict(
        scope="No observations or history: each complete policy descriptor gets the mean resolved training margin. Diagnostic shortcut control, not a planner.",
        metrics=metrics,
        predictions=predictions,
    )
    (BASE / "POLICY_ONLY_BASELINE.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    main()
