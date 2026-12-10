"""Matched diagnostic fits and untouched grouped-test evaluation on CUDA."""

import json, time, hashlib
import numpy as np
import torch
from torch.nn import functional as F
from course_dynamics_repair.freeze import ROOT, BASE, CONFIG
from course_dynamics_repair.model import WorldModel


def main():
    torch.set_num_threads(4)
    cfg = json.loads(CONFIG.read_text())
    meta = json.loads((BASE / "dataset_v1.json").read_text())
    data = np.load(str(BASE / "dataset_v1.npz"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = [r for r in meta["records"] if r["split"] == "train"]
    val = [r for r in meta["records"] if r["split"] == "validation"]
    test = [r for r in meta["records"] if r["split"] == "test"]
    allrecords = {r["tag"]: r for r in meta["records"]}
    assert any(r["resolved"] and r["margin"] >= 0 for r in train), "No supported training labels"
    assert any(r["resolved"] and r["margin"] < 0 for r in train), "No refuted training labels"
    assert any(r["resolved"] for r in val), "No resolved validation labels"
    assert any(r["resolved"] for r in test), "No resolved test labels"
    assert set(r["group"] for r in train).isdisjoint(r["group"] for r in test)

    def batch(records):
        n = len(records)
        length = max(len(data[r["tag"] + "_obs"]) for r in records)
        obs = np.zeros((n, length, len(meta["features"])), np.float32)
        mask = obs.copy()
        act = np.zeros((n, length - 1, 30), np.float32)
        valid = np.zeros((n, length - 1), np.float32)
        for i, r in enumerate(records):
            k = r["tag"]
            t = len(data[k + "_obs"])
            obs[i, :t] = data[k + "_obs"]
            mask[i, :t] = data[k + "_mask"]
            act[i, : t - 1] = data[k + "_action"]
            valid[i, : t - 1] = data[k + "_valid"]
        return [torch.as_tensor(x, device=device) for x in [obs, mask, act, valid]]

    x, mask, actions, valid = batch(train)
    q = torch.tensor([r["query_index"] for r in train], device=device)
    desc = torch.tensor([r["descriptor"] for r in train], device=device)
    target = torch.tensor([r["margin"] for r in train], device=device)
    resolved = torch.tensor([r["resolved"] for r in train], device=device)
    idx = torch.arange(len(train), device=device)
    profiles = [p for p in meta["profiles"] if p["split"] == "train"]
    lookup = {r["tag"]: i for i, r in enumerate(train)}
    results = {}
    started = time.time()
    for arm in ["equal_label", "full_diagnostic"]:
        torch.manual_seed(cfg["train_seed"])
        np.random.seed(cfg["train_seed"])
        model = WorldModel(x.shape[-1], len(meta["descriptor_features"]), cfg["model_hidden"]).to(
            device
        )
        opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        history = []
        best = float("inf")
        best_state = None
        for step in range(cfg["train_steps"]):
            model.train()
            opt.zero_grad()
            h = model.encode(x, actions)
            sample = torch.randperm(x.shape[1] - 1, device=device)[:64]
            pred, _ = model.imagine(h[:, sample], actions[:, sample])
            m = mask[:, sample + 1] * valid[:, sample, None]
            prediction = ((pred - x[:, sample + 1]).square() * m).sum() / m.sum().clamp_min(1)
            margins = model.margin(h[idx, q], desc)
            supervised = (
                F.smooth_l1_loss(margins, target, reduction="none") * resolved
            ).sum() / resolved.sum().clamp_min(1)
            # Eq.5-like distance objective on audited, matched candidate profiles.
            pair = h.sum() * 0
            terms = []
            for i, p in enumerate(profiles):
                for pp in profiles[i + 1 :]:
                    if p["query"] != pp["query"]:
                        continue  # compare identical controller initialization semantics
                    common = np.array(p["mask"]) & np.array(pp["mask"])
                    if not common.any():
                        continue
                    distance = float(
                        np.max(
                            np.abs(np.array(p["margins"])[common] - np.array(pp["margins"])[common])
                        )
                    )
                    a = h[lookup[p["anchor"]], p["query_index"]]
                    b = h[lookup[pp["anchor"]], pp["query_index"]]
                    terms.append(
                        (
                            torch.linalg.vector_norm(model.projection(a) - model.projection(b))
                            - distance
                        )
                        ** 2
                    )
            pair_count = len(terms)
            if terms:
                pair = torch.stack(terms).mean()
            # Independently executed successor profiles, not copied rollout labels.
            multi = h.sum() * 0
            terms = []
            for p in profiles:
                if p["query"] == "cue" or not any(p["mask"]):
                    continue
                i = lookup[p["anchor"]]
                end = p["query_index"]
                times = data[p["anchor"] + "_time"]
                start = allrecords[p["anchor"]]["original_query_index"]
                imagined = h[i, start][None]
                for j in range(start, end):
                    _, imagined = model.imagine(imagined, actions[i, j][None])
                ds = torch.tensor(
                    [allrecords[k]["descriptor"] for k in p["members"]], device=device
                )
                mm = torch.tensor(p["mask"], device=device)
                yy = torch.tensor(p["margins"], device=device)
                terms.append(
                    (
                        F.smooth_l1_loss(
                            model.margin(imagined.expand(len(ds), -1), ds), yy, reduction="none"
                        )
                        * mm
                    ).sum()
                    / mm.sum().clamp_min(1)
                )
            successor_count = len(terms)
            if terms:
                multi = torch.stack(terms).mean()
            # Supervise actual multi-step observations, with no teacher forcing.
            starts = torch.randperm(x.shape[1] - 11, device=device)[:8]
            latent = h[:, starts]
            rollout_loss = h.sum() * 0
            alive = torch.ones_like(valid[:, starts])
            for offset in range(10):
                at = starts + offset
                predicted, latent = model.imagine(latent, actions[:, at])
                alive = alive * valid[:, at]
                weights = mask[:, at + 1] * alive[..., None]
                rollout_loss = (
                    rollout_loss
                    + ((predicted - x[:, at + 1]).square() * weights).sum()
                    / weights.sum().clamp_min(1)
                    / 10
                )
            variance = F.relu(
                0.1 - h[idx, q, : cfg["model_hidden"]].std(dim=0, unbiased=False)
            ).mean()
            # Equal-label control keeps the same dynamics, labels, multi-step objective
            # and regularization. Only the profile-distance term is removed.
            loss = (
                prediction
                + rollout_loss
                + supervised
                + 0.3 * multi
                + 0.01 * variance
                + (0.1 * pair if arm == "full_diagnostic" else 0.0)
            )
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 50 == 0 or step == cfg["train_steps"] - 1:
                model.eval()
                with torch.no_grad():
                    vx, vm, va, vvalid = batch(val)
                    vh = model.encode(vx, va)
                    vi = torch.arange(len(val), device=device)
                    vq = torch.tensor([r["query_index"] for r in val], device=device)
                    vd = torch.tensor([r["descriptor"] for r in val], device=device)
                    vy = torch.tensor([r["margin"] for r in val], device=device)
                    vr = torch.tensor([r["resolved"] for r in val], device=device)
                    vp, _ = model.imagine(vh[:, :-1], va)
                    pm = vm[:, 1:] * vvalid[:, :, None]
                    vpred = ((vp - vx[:, 1:]).square() * pm).sum() / pm.sum().clamp_min(1)
                    vrec = (abs(model.margin(vh[vi, vq], vd) - vy) * vr).sum() / vr.sum().clamp_min(
                        1
                    )
                    vs = torch.arange(0, vx.shape[1] - 11, 10, device=device)
                    vl = vh[:, vs]
                    alive = torch.ones_like(vvalid[:, vs])
                    vmulti = vx.sum() * 0
                    for offset in range(10):
                        vp_step, vl = model.imagine(vl, va[:, vs + offset])
                        alive = alive * vvalid[:, vs + offset]
                        vw = vm[:, vs + offset + 1] * alive[..., None]
                        vmulti = (
                            vmulti
                            + ((vp_step - vx[:, vs + offset + 1]).square() * vw).sum()
                            / vw.sum().clamp_min(1)
                            / 10
                        )
                    score = float(vpred + vmulti + vrec)
                history.append(
                    dict(
                        step=step,
                        loss=float(loss),
                        prediction=float(prediction),
                        rollout=float(rollout_loss),
                        margin=float(supervised),
                        pair=float(pair),
                        active_profile_pairs=pair_count,
                        active_successor_profiles=successor_count,
                        multi=float(multi),
                        validation_score=score,
                    )
                )
                if score < best:
                    best = score
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                print(arm, history[-1], flush=True)
        model.load_state_dict(best_state)
        model.eval()
        torch.save(
            dict(
                state_dict=best_state,
                config=cfg,
                feature_names=meta["features"],
                descriptor_names=meta["descriptor_features"],
            ),
            BASE / (arm + ".pt"),
        )
        evaluated = []
        metrics = {}
        with torch.no_grad():
            for split, records in [("train", train), ("validation", val), ("test", test)]:
                xx, mm, aa, vv = batch(records)
                hh = model.encode(xx, aa)
                ii = torch.arange(len(records), device=device)
                qq = torch.tensor([r["query_index"] for r in records], device=device)
                dd = torch.tensor([r["descriptor"] for r in records], device=device)
                pp = model.margin(hh[ii, qq], dd).cpu().numpy()
                predict, _ = model.imagine(hh[:, :-1], aa)
                weights = mm[:, 1:] * vv[:, :, None]
                mse = float(
                    ((predict - xx[:, 1:]).square() * weights).sum() / weights.sum().clamp_min(1)
                )
                persistence = float(
                    ((xx[:, :-1] - xx[:, 1:]).square() * weights).sum() / weights.sum().clamp_min(1)
                )
                critical = torch.zeros_like(vv)
                for n, r in enumerate(records):
                    times = data[r["tag"] + "_time"]
                    qtime = times[r["query_index"]]
                    critical[n, : len(times) - 1] = torch.as_tensor(
                        (times[:-1] >= qtime) & (times[:-1] < qtime + 3.0), device=device
                    )
                cw = weights * critical[:, :, None]
                critical_mse = float(
                    ((predict - xx[:, 1:]).square() * cw).sum() / cw.sum().clamp_min(1)
                )
                critical_persistence = float(
                    ((xx[:, :-1] - xx[:, 1:]).square() * cw).sum() / cw.sum().clamp_min(1)
                )
                rr = [(r, float(v)) for r, v in zip(records, pp) if r["resolved"]]
                accepted = [(r, v) for r, v in rr if v >= 0]
                refuted = [(r, v) for r, v in rr if r["margin"] < 0]
                supported = [(r, v) for r, v in rr if r["margin"] >= 0]
                metrics[split] = dict(
                    groups=len(set(r["group"] for r in records)),
                    queries=len(records),
                    resolved=len(rr),
                    resolved_groups=len({r["group"] for r, v in rr}),
                    normalized_observation_mse=mse,
                    persistence_mse=persistence,
                    critical_three_second_mse=critical_mse,
                    critical_three_second_persistence_mse=critical_persistence,
                    margin_mae=(
                        float(np.mean([abs(v - r["margin"]) for r, v in rr])) if rr else None
                    ),
                    false_admissions=sum(r["margin"] < 0 for r, v in accepted),
                    accepted=len(accepted),
                    false_rejections=sum(v < 0 for r, v in supported),
                    supported=len(supported),
                    refuted=len(refuted),
                )
                for r, v in zip(records, pp):
                    evaluated.append(
                        dict(
                            tag=r["tag"],
                            group=r["group"],
                            split=split,
                            status=r["status"],
                            reference_margin=r["margin"],
                            predicted_margin=float(v),
                            prediction_supported=bool(v >= 0),
                        )
                    )
        successor_predictions = []
        with torch.no_grad():
            for profile in meta["profiles"]:
                if profile["query"] == "cue":
                    continue
                r = allrecords[profile["anchor"]]
                xx, mm, aa, vv = batch([r])
                hh = model.encode(xx, aa)
                start = r["original_query_index"]
                end = r["query_index"]
                latent = hh[:, start]
                for j in range(start, end):
                    _, latent = model.imagine(latent, aa[:, j])
                ds = torch.tensor(
                    [allrecords[k]["descriptor"] for k in profile["members"]], device=device
                )
                values = model.margin(latent.expand(len(ds), -1), ds).cpu().tolist()
                successor_predictions.append(
                    dict(
                        profile=profile["id"],
                        split=profile["split"],
                        predicted=values,
                        reference=profile["margins"],
                        mask=profile["mask"],
                        steps=end - start,
                    )
                )
        result = dict(
            successor_imagination=successor_predictions,
            arm=arm,
            metrics=metrics,
            predictions=evaluated,
            training=history,
            seed=cfg["train_seed"],
            best_validation_score=best,
            device=device,
        )
        (BASE / (arm + "_results.json")).write_text(json.dumps(result, indent=2) + "\n")
        results[arm] = result
    report = dict(
        status="DIAGNOSTIC_COMPLETE",
        device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        wall_seconds=time.time() - started,
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "course_dynamics_repair").glob("*.py")
        },
        torch_version=torch.__version__,
        results={k: v["metrics"] for k, v in results.items()},
        limitations=[
            "One family, six disjoint parameter groups, one training seed; no statistical method comparison or course completion claim",
            "Deterministic latent diagnostic; stochastic model and full ablations remain course work",
            "No held-out-policy test or imitation student in this first slice",
            "Applied future control sequences used only as action-conditioning targets; no policy-generated imagination claim",
            "Approximate replay history grouping is audited; no exact common-history or hidden-mode robustness claim",
        ],
    )
    (BASE / "TRAINING_SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
