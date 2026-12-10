"""Matched test forecasting diagnostics; future recorded controls are supplied."""

import json
import numpy as np
import torch
from course_comparison.common import BASE, CONFIG, write
from course_dynamics_repair.model import WorldModel, constant_velocity


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads((BASE / "dataset_v1.json").read_text())
    data = np.load(str(BASE / "dataset_v1.npz"))
    cfg = json.loads(CONFIG.read_text())
    models = {}
    for seed in cfg["train_seeds"]:
        for arm in ["equal_label", "full"]:
            ck = torch.load(
                BASE / "models" / ("%s_seed%d" % (arm, seed)) / "model.pt",
                map_location="cuda",
                weights_only=False,
            )
            model = WorldModel(99, 8, 64).cuda().eval()
            model.load_state_dict(ck["state_dict"])
            models["%s_seed%d" % (arm, seed)] = model
    buckets = {}
    with torch.no_grad():
        for r in meta["records"]:
            if r["split"] != "test" or not r["resolved"]:
                continue
            tag = r["tag"]
            x = torch.tensor(data[tag + "_obs"], device="cuda")[None]
            a = torch.tensor(data[tag + "_action"], device="cuda")[None]
            mask = data[tag + "_mask"]
            valid = data[tag + "_valid"]
            times = data[tag + "_time"]
            latents = {name: m.encode(x, a) for name, m in models.items()}
            for steps in [10, 30]:
                starts = np.arange(0, len(times) - steps, 5)
                starts = np.asarray([j for j in starts if valid[j : j + steps].all()], dtype=int)
                if not len(starts):
                    continue
                ix = torch.tensor(starts, device="cuda")
                latent = {n: h[:, ix] for n, h in latents.items()}
                cv = x[:, ix]
                est = {}
                for j in range(steps):
                    ac = a[:, ix + j]
                    cv = constant_velocity(cv, ac)
                    for name, m in models.items():
                        est[name], latent[name] = m.imagine(latent[name], ac)
                est.update(constant_velocity=cv, persistence=x[:, ix])
                truth = x[0, ix + steps].cpu().numpy()
                masks = mask[starts + steps]
                for region in ["all", "critical_3s"]:
                    use = (
                        np.ones(len(starts), dtype=bool)
                        if region == "all"
                        else (
                            (times[starts] >= r["query_time"])
                            & (times[starts] < r["query_time"] + 3)
                        )
                    )
                    if not use.any():
                        continue
                    for name, pred in est.items():
                        delta = pred[0].cpu().numpy()[use] - truth[use]
                        w = masks[use]
                        b = buckets.setdefault(
                            (region, steps, name),
                            dict(
                                squared=0.0,
                                features=0,
                                windows=0,
                                ego_speed_abs=0.0,
                                ego_lateral_abs=0.0,
                                visible_object_longitudinal_abs=0.0,
                                visible_object_count=0,
                            ),
                        )
                        b["squared"] += float((delta**2 * w).sum())
                        b["features"] += int(w.sum())
                        b["windows"] += int(use.sum())
                        b["ego_speed_abs"] += float(np.abs(delta[:, 0] * 35).sum())
                        b["ego_lateral_abs"] += float(np.abs(delta[:, 1] * 7).sum())
                        for start in range(11, 99, 8):
                            visible = (truth[use, start + 6] > 0.5) & (w[:, start] > 0)
                            b["visible_object_longitudinal_abs"] += float(
                                np.abs(delta[visible, start] * 150).sum()
                            )
                            b["visible_object_count"] += int(visible.sum())
    rows = [
        dict(
            region=k[0],
            steps=k[1],
            model=k[2],
            normalized_mse=v["squared"] / v["features"],
            windows=v["windows"],
            scored_features=v["features"],
            ego_speed_mae_mps=v["ego_speed_abs"] / v["windows"],
            ego_lateral_mae_m=v["ego_lateral_abs"] / v["windows"],
            visible_object_longitudinal_mae_m=(
                v["visible_object_longitudinal_abs"] / v["visible_object_count"]
                if v["visible_object_count"]
                else None
            ),
            visible_object_samples=v["visible_object_count"],
        )
        for k, v in sorted(buckets.items())
    ]
    write(
        BASE / "FORECAST_DIAGNOSTICS.json",
        dict(
            scope="Test only, matched valid/contact-free windows, 10/30 observation intervals (~1/3s), future recorded controls supplied; visible object geometry excludes stale memory. No closed-loop imagined policy claim.",
            results=rows,
        ),
    )
    print("FORECAST_DIAGNOSTICS_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
