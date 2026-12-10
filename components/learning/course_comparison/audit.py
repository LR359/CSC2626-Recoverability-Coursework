"""Data gates and accounting, including unresolved and unmatched profiles."""

import json
from collections import Counter
from course_comparison.common import BASE, CONFIG, sha, write


def main():
    meta = json.loads((BASE / "dataset_v1.json").read_text())
    cfg = json.loads(CONFIG.read_text())
    splits = {
        s: {r["group"] for r in meta["records"] if r["split"] == s}
        for s in ["train", "validation", "test"]
    }
    assert all(
        not (splits[a] & splits[b])
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    )
    by = {}
    for split in splits:
        records = [r for r in meta["records"] if r["split"] == split]
        ps = [p for p in meta["profiles"] if p["split"] == split]
        by[split] = dict(
            groups=sorted(splits[split]),
            runs=len(records),
            outcomes=dict(Counter(r["status"] for r in records)),
            learning_resolved=sum(r["resolved"] for r in records),
            profiles=len(ps),
            aligned_profiles=sum(p["alignment"]["within_declared_tolerance"] for p in ps),
            complete_profiles=sum(all(p["mask"]) for p in ps),
            candidate_outcomes={
                candidate: dict(
                    Counter(
                        r["status"] for r in records if r["policy"] == candidate and r["resolved"]
                    )
                )
                for candidate in ["B", "R", "BR"]
            },
        )
    for split in by:
        assert by[split]["learning_resolved"] > 0, "No resolved labels in " + split
        assert any(
            p["split"] == split and p["query"] == "cue" and any(p["mask"]) for p in meta["profiles"]
        ), ("No aligned initial-cue profile labels in " + split)
    train = by["train"]["candidate_outcomes"]
    contrasts = [
        k for k, v in train.items() if v.get("SUPPORTED", 0) > 0 and v.get("REFUTED", 0) > 0
    ]
    assert (
        contrasts
    ), "No qualified within-controller TRAIN contrast: do not train an uninformative comparison"
    paired = []
    for query in cfg["queries"]:
        ps = [p for p in meta["profiles"] if p["split"] == "train" and p["query"] == query]
        for i, a in enumerate(ps):
            for b in ps[i + 1 :]:
                common = [j for j in range(3) if a["mask"][j] and b["mask"][j]]
                if common:
                    paired.append(
                        dict(
                            a=a["id"],
                            b=b["id"],
                            resolved_entries=len(common),
                            distance=max(abs(a["margins"][j] - b["margins"][j]) for j in common),
                        )
                    )
    assert paired, "No aligned training profile pairs"
    out = dict(
        config_sha256=sha(CONFIG),
        dataset_sha256=sha(BASE / "dataset_v1.npz"),
        metadata_sha256=sha(BASE / "dataset_v1.json"),
        splits=by,
        train_within_controller_contrasts=contrasts,
        pairs=paired,
        old_test_groups_used=False,
        qualification="Existing reference evaluator unchanged; invalid scenes and pre-query contacts are masked; profile history discrepancy now gates training pairs",
        scope="Parameter-group holdout in one motorway template; not broader-world generalization",
    )
    write(BASE / "DATASET_AUDIT.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
