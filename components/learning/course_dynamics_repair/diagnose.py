"""Component/horizon audit of recorded-action rollouts; no test-time tuning."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from course_dynamics_repair.freeze import ROOT, BASE
from course_dynamics_repair.model import constant_velocity

COMPONENTS = {
    "ego_motion": [0, 1, 2, 5],
    "object_motion": [i + j for i in range(11, 99, 8) for j in [0, 1, 2, 3]],
    "acceleration": [3, 4] + list(range(15, 99, 8)),
    "visibility_known": [i + j for i in range(11, 99, 8) for j in [6, 7]],
    "age": list(range(16, 99, 8)),
    "contract_controls": list(range(6, 11)),
    "all": list(range(99)),
}


def audit(base, old=False):
    if old:
        from course_motorway.model import WorldModel
    else:
        from course_dynamics_repair.model import WorldModel
    torch.set_num_threads(4)
    meta = json.loads((base / "dataset_v1.json").read_text())
    data = np.load(str(base / "dataset_v1.npz"))
    out = {
        "scope": "Recorded future actions supplied; not closed-loop policy planning. Horizons count observation intervals (usually 0.1s). Old inspected test excluded from design audit.",
        "components": COMPONENTS,
        "results": {},
    }
    records = [r for r in meta["records"] if not old or r["split"] != "test"]
    models = {}
    for arm in ["equal_label", "full_diagnostic"]:
        saved = torch.load(base / (arm + ".pt"), map_location="cuda", weights_only=False)
        model = WorldModel(99, 8, saved["config"]["model_hidden"]).cuda().eval()
        model.load_state_dict(saved["state_dict"])
        models[arm] = model
    buckets = {}
    with torch.no_grad():
        for r in records:
            k = r["tag"]
            x = torch.tensor(data[k + "_obs"], device="cuda")[None]
            a = torch.tensor(data[k + "_action"], device="cuda")[None]
            m = data[k + "_mask"]
            valid = data[k + "_valid"]
            times = data[k + "_time"]
            latents = {n: model.encode(x, a) for n, model in models.items()}
            for steps in [1, 5, 10, 20, 30]:
                starts = np.arange(0, len(times) - steps, 5)
                starts = starts[np.array([valid[j : j + steps].all() for j in starts])]
                if not len(starts):
                    continue
                idx = torch.tensor(starts, device="cuda")
                pred = {n: h[:, idx] for n, h in latents.items()}
                cv = x[:, idx]
                persist = x[:, idx]
                for j in range(steps):
                    ac = a[:, idx + j]
                    cv = constant_velocity(cv, ac)
                    estimates = {}
                    for n, model in models.items():
                        estimates[n], pred[n] = model.imagine(pred[n], ac)
                estimates.update(constant_velocity=cv, persistence=persist)
                truth = x[:, idx + steps].cpu().numpy()[0]
                masks = m[starts + steps]
                for region in ["all", "critical_3s"]:
                    selected = (
                        np.ones(len(starts), bool)
                        if region == "all"
                        else (
                            (times[starts] >= r["query_time"])
                            & (times[starts] < r["query_time"] + 3)
                        )
                    )
                    for name, y in estimates.items():
                        err = (y.cpu().numpy()[0] - truth) ** 2
                        for component, cols in COMPONENTS.items():
                            w = masks[selected][:, cols]
                            e = err[selected][:, cols]
                            key = (r["split"], region, steps, name, component)
                            b = buckets.setdefault(key, [0.0, 0, 0.0, 0])
                            b[0] += float((e * w).sum())
                            b[1] += int(w.sum())
                            b[2] += float(
                                (times[starts[selected] + steps] - times[starts[selected]]).sum()
                            )
                            b[3] += int(selected.sum())
    out["results"] = [
        dict(
            split=k[0],
            region=k[1],
            steps=k[2],
            model=k[3],
            component=k[4],
            mse=v[0] / v[1] if v[1] else None,
            feature_count=v[1],
            windows=v[3],
            mean_elapsed_s=v[2] / v[3] if v[3] else None,
        )
        for k, v in sorted(buckets.items())
    ]
    (BASE / ("OLD_DYNAMICS_DIAGNOSIS.json" if old else "DYNAMICS_DIAGNOSIS.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--old", action="store_true")
    args = p.parse_args()
    audit(ROOT / "reports/course_motorway" if args.old else BASE, args.old)
