"""One causal prefix per context, with stable independently supported targets."""

import gzip
import json
import numpy as np
from course_selector.common import ROOT, BASE, SOURCE, CONFIG, OPTIONS, read, sha, immutable
from course_motorway.data import features, FEATURES


def target(mask, margins, checked):
    known = [bool(mask[i] and i in checked) for i in range(3)]
    supported = [bool(known[i] and margins[i] >= 0) for i in range(3)]
    n = sum(supported)
    return known, [float(s) / n if n else 0.0 for s in supported]


def build():
    cfg = read(CONFIG)
    meta = read(SOURCE / "dataset_v1.json")
    scores = {
        a: [
            {
                p["id"]: p["predictions"]["actual"]
                for p in read(SOURCE / "models" / ("%s_seed%d" % (a, s)) / "results.json")[
                    "profiles"
                ]
            }
            for s in [17, 29, 43]
        ]
        for a in ["equal_label", "full"]
    }
    arrays, records = {}, []
    for p in meta["profiles"]:
        if p["query"] != "cue" or p["split"] not in ["train", "validation"]:
            continue
        assert [x.rsplit("_", 1)[1] for x in p["members"]] == OPTIONS
        rec = dict(
            profile=p["id"],
            context=p["context"],
            group=p["group"],
            split=p["split"],
            alignment=p["alignment"],
            targets={},
        )
        for arm in ["reference", "equal_label", "full"]:
            pred = (
                None
                if arm == "reference"
                else np.mean([s[p["id"]] for s in scores[arm]], axis=0).tolist()
            )
            checked = (
                list(range(3))
                if pred is None
                else sorted(range(3), key=lambda i: (-pred[i], i))[:2]
            )
            known, y = target(p["mask"], p["margins"], checked)
            rec["targets"][arm] = dict(
                known=known,
                distribution=y,
                checked=checked,
                ranking_scores=pred,
                eligible=sum(y) > 0,
            )
        # Every arm sees exactly this canonical public approach, never future data.
        folder = SOURCE / "runs" / p["members"][0]
        ref = read(folder / "reference.json")
        q = ref["query_time_s"]
        xs, times, last = [], [], -1e9
        if q is not None:
            with gzip.open(str(folder / "trace.jsonl.gz"), "rt") as f:
                for line in f:
                    r = json.loads(line)
                    t = r["pre_time_s"]
                    if t > q + 1e-8:
                        break
                    active = t >= q - 1e-8
                    if t - last < 0.1 - 1e-8 and not active:
                        continue
                    xs.append(
                        np.r_[features(r["observation"], 0.65)[0], float(active)].astype(np.float32)
                    )
                    times.append(t)
                    last = t
        rec.update(
            samples=len(xs),
            query_time_s=q,
            source_tag=p["members"][0],
            trace_sha256=sha(folder / "trace.jsonl.gz"),
        )
        arrays[p["id"] + "_x"] = np.array(xs, dtype=np.float32).reshape(-1, 100)
        arrays[p["id"] + "_time"] = np.array(times)
        records.append(rec)
    path = BASE / "dataset_v1.npz"
    assert not path.exists(), "Retain frozen training tensors"
    np.savez_compressed(str(path), **arrays)
    identical = all(
        r["targets"]["equal_label"][k] == r["targets"]["full"][k]
        for r in records
        for k in ["known", "distribution", "eligible"]
    )
    result = dict(
        records=records,
        features=FEATURES + ["delivered_cue_active"],
        equal_full_targets_identical=identical,
        unique_arms=["reference", "equal_label"] + ([] if identical else ["full"]),
        dataset_sha256=sha(path),
        protocol_sha256=sha(CONFIG),
        source_dataset_sha256=sha(SOURCE / "dataset_v1.json"),
        scope="TRAIN and validation initial-cue histories only; independent approximately aligned references; no learner-state aggregation",
    )
    immutable(BASE / "DATASET.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
