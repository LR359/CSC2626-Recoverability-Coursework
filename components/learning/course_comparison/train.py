"""Same-data three-seed comparison; validation-only selection, no test-time fitting."""

import copy, json, time
import numpy as np
import torch
from torch.nn import functional as F
from course_dynamics_repair.model import WorldModel
from course_comparison.common import BASE, CONFIG, ROOT, sha, write


class Dataset:
    def __init__(self):
        self.meta = json.loads((BASE / "dataset_v1.json").read_text())
        self.arrays = np.load(str(BASE / "dataset_v1.npz"), allow_pickle=False)
        self.records = self.meta["records"]
        self.lookup = {r["tag"]: r for r in self.records}
        self.cache = {}

    def batch(self, records):
        key = tuple(r["tag"] for r in records)
        if key in self.cache:
            return self.cache[key]
        n = len(records)
        length = max(len(self.arrays[r["tag"] + "_obs"]) for r in records)
        obs = np.zeros((n, length, 99), np.float32)
        mask = obs.copy()
        act = np.zeros((n, length - 1, 30), np.float32)
        valid = np.zeros((n, length - 1), np.float32)
        for i, r in enumerate(records):
            tag = r["tag"]
            t = len(self.arrays[tag + "_obs"])
            obs[i, :t] = self.arrays[tag + "_obs"]
            mask[i, :t] = self.arrays[tag + "_mask"]
            act[i, : t - 1] = self.arrays[tag + "_action"]
            valid[i, : t - 1] = self.arrays[tag + "_valid"]
        out = [torch.as_tensor(x, device="cuda") for x in [obs, mask, act, valid]]
        self.cache[key] = out
        return out


def tensors(records):
    def ten(x):
        return torch.tensor(x, device="cuda")

    return (
        torch.arange(len(records), device="cuda"),
        ten([r["query_index"] for r in records]),
        ten([r["descriptor"] for r in records]),
        ten([r["margin"] for r in records]),
        ten([r["resolved"] for r in records]),
    )


def variance_loss(latent, resolved):
    """Unresolved histories must not contribute through an auxiliary regularizer."""
    return F.relu(0.1 - latent[resolved].std(dim=0, unbiased=False)).mean()


def metrics(rows):
    rr = [r for r in rows if r["resolved"]]
    admitted = [r for r in rr if r["prediction"] >= 0]
    supported = [r for r in rr if r["target"] >= 0]
    return dict(
        labels=len(rr),
        margin_mae=float(np.mean([abs(r["prediction"] - r["target"]) for r in rr])) if rr else None,
        false_admissions=sum(r["target"] < 0 for r in admitted),
        accepted=len(admitted),
        missed_supported=sum(r["prediction"] < 0 for r in supported),
        supported=len(supported),
        unknown_accepted=sum(not r["resolved"] and r["prediction"] >= 0 for r in rows),
    )


def score_profiles(profiles, split, query, protocol):
    selected = [
        p
        for p in profiles
        if p["split"] == split and p["query"] == query and protocol in p["predictions"]
    ]
    rows = [
        dict(prediction=v, target=y, resolved=m)
        for p in selected
        for v, y, m in zip(p["predictions"][protocol], p["targets"], p["mask"])
    ]
    out = metrics(rows)
    complete = [p for p in selected if all(p["mask"])]
    out.update(
        complete_profiles=len(complete),
        exact_option_sets=sum(
            all((v >= 0) == (y >= 0) for v, y in zip(p["predictions"][protocol], p["targets"]))
            for p in complete
        ),
    )
    pergroup = []
    for group in sorted({p["group"] for p in selected}):
        ps = [p for p in selected if p["group"] == group]
        rs = [
            dict(prediction=v, target=y, resolved=m)
            for p in ps
            for v, y, m in zip(p["predictions"][protocol], p["targets"], p["mask"])
        ]
        pergroup.append(dict(group=group, **metrics(rs)))
    out["group_metrics"] = pergroup
    out["macro_group_margin_mae"] = (
        float(np.mean([g["margin_mae"] for g in pergroup if g["margin_mae"] is not None]))
        if any(g["labels"] for g in pergroup)
        else None
    )
    return out


def evaluate(model, data, arm, seed, means=None):
    records = data.records
    x, mask, a, valid = data.batch(records)
    idx, q, d, y, res = tensors(records)
    loc = {r["tag"]: i for i, r in enumerate(records)}
    with torch.no_grad():
        h = model.encode(x, a) if model is not None else None
        values = (
            model.margin(h[idx, q], d).cpu().tolist()
            if model is not None
            else [means[tuple(r["descriptor"])] for r in records]
        )
        predictions = [
            dict(
                tag=r["tag"],
                group=r["group"],
                context=r["context"],
                query=r["query"],
                split=r["split"],
                resolved=r["resolved"],
                target=r["margin"],
                raw_margin=r["raw_margin"],
                prediction=v,
            )
            for r, v in zip(records, values)
        ]
        profiles = []
        for p in data.meta["profiles"]:
            i = loc[p["anchor"]]
            r = records[i]
            desc = torch.tensor([data.lookup[k]["descriptor"] for k in p["members"]], device="cuda")
            if model is None:
                vals = [means[tuple(data.lookup[k]["descriptor"])] for k in p["members"]]
                ps = dict(actual=vals, no_propagation=vals)
            else:
                at = h[i, p["query_index"]][None]
                start = h[i, r["original_query_index"]][None]
                ps = dict(
                    actual=model.margin(at.expand(3, -1), desc).cpu().tolist(),
                    no_propagation=model.margin(start.expand(3, -1), desc).cpu().tolist(),
                )
                if p["query"] != "cue" and arm in ["equal_label", "full"]:
                    imagined = start
                    for j in range(r["original_query_index"], p["query_index"]):
                        _, imagined = model.imagine(imagined, a[i, j][None])
                    ps["imagined"] = model.margin(imagined.expand(3, -1), desc).cpu().tolist()
            profiles.append(
                dict(
                    id=p["id"],
                    group=p["group"],
                    context=p["context"],
                    query=p["query"],
                    split=p["split"],
                    members=p["members"],
                    targets=p["margins"],
                    mask=p["mask"],
                    alignment=p["alignment"],
                    predictions=ps,
                )
            )
    summary = {
        s: {
            query: {
                protocol: score_profiles(profiles, s, query, protocol)
                for protocol in ["actual", "no_propagation", "imagined"]
                if any(protocol in p["predictions"] and p["query"] == query for p in profiles)
            }
            for query in ["cue", "after_prefix_1s"]
        }
        for s in ["train", "validation", "test"]
    }
    return dict(
        arm=arm,
        seed=seed,
        record_metrics={
            s: metrics([r for r in predictions if r["split"] == s])
            for s in ["train", "validation", "test"]
        },
        profile_metrics=summary,
        predictions=predictions,
        profiles=profiles,
        successor_scope="Recorded-action imagination; full prefix-plus-continuation original 28s target; no policy-in-imagination claim",
    )


def fit(data, arm, seed, cfg):
    path = BASE / "models" / ("%s_seed%d" % (arm, seed))
    path.mkdir(parents=True, exist_ok=True)
    assert not (path / "model.pt").exists(), "Preserve frozen fit; use new version"
    train = [r for r in data.records if r["split"] == "train"]
    val = [r for r in data.records if r["split"] == "validation"]
    x, mask, actions, valid = data.batch(train)
    vx, vm, va, vv = data.batch(val)
    idx, q, desc, target, resolved = tensors(train)
    vi, vq, vd, vy, vr = tensors(val)
    loc = {r["tag"]: i for i, r in enumerate(train)}
    profiles = [p for p in data.meta["profiles"] if p["split"] == "train"]
    pairs = []
    for i, p in enumerate(profiles):
        for pp in profiles[i + 1 :]:
            common = np.array(p["mask"]) & np.array(pp["mask"])
            if p["query"] == pp["query"] and common.any():
                distance = float(
                    np.max(np.abs(np.array(p["margins"])[common] - np.array(pp["margins"])[common]))
                )
                pairs.append(
                    (
                        loc[p["anchor"]],
                        p["query_index"],
                        loc[pp["anchor"]],
                        pp["query_index"],
                        distance,
                    )
                )
    pa = torch.tensor([[int(v) for v in row[:4]] for row in pairs], device="cuda")
    py = torch.tensor([p[-1] for p in pairs], device="cuda")
    successors = [p for p in profiles if p["query"] != "cue" and any(p["mask"])]
    si = torch.tensor([loc[p["anchor"]] for p in successors], device="cuda")
    ss = torch.tensor(
        [train[loc[p["anchor"]]]["original_query_index"] for p in successors], device="cuda"
    )
    se = torch.tensor([p["query_index"] for p in successors], device="cuda")
    sd = torch.tensor(
        [[data.lookup[k]["descriptor"] for k in p["members"]] for p in successors], device="cuda"
    )
    sy = torch.tensor([p["margins"] for p in successors], device="cuda")
    sm = torch.tensor([p["mask"] for p in successors], device="cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WorldModel(99, 8, cfg["model_hidden"]).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    best = float("inf")
    state = None
    curve = []
    started = time.time()
    pair_gradient = None
    for step in range(cfg["train_steps"]):
        model.train()
        opt.zero_grad()
        h = model.encode(x, actions)
        supervised = (
            F.smooth_l1_loss(model.margin(h[idx, q], desc), target, reduction="none") * resolved
        ).sum() / resolved.sum().clamp_min(1)
        variance = variance_loss(h[idx, q, : cfg["model_hidden"]], resolved)
        prediction = rollout = multi = pair = h.sum() * 0
        if arm != "direct_history":
            sample = torch.randperm(x.shape[1] - 1, device="cuda")[:64]
            pred, _ = model.imagine(h[:, sample], actions[:, sample])
            m = mask[:, sample + 1] * valid[:, sample, None]
            prediction = ((pred - x[:, sample + 1]).square() * m).sum() / m.sum().clamp_min(1)
            starts = torch.randperm(x.shape[1] - 11, device="cuda")[:8]
            latent = h[:, starts]
            alive = torch.ones_like(valid[:, starts])
            for offset in range(10):
                at = starts + offset
                predicted, latent = model.imagine(latent, actions[:, at])
                alive = alive * valid[:, at]
                w = mask[:, at + 1] * alive[..., None]
                rollout = (
                    rollout
                    + ((predicted - x[:, at + 1]).square() * w).sum() / w.sum().clamp_min(1) / 10
                )
            if successors:
                imagined = h[si, ss]
                for j in range(int((se - ss).max())):
                    _, proposed = model.imagine(imagined, actions[si, ss + j])
                    imagined = torch.where((ss + j < se)[:, None], proposed, imagined)
                mp = model.margin(imagined[:, None, :].expand(-1, 3, -1), sd)
                multi = (
                    (F.smooth_l1_loss(mp, sy, reduction="none") * sm).sum(1)
                    / sm.sum(1).clamp_min(1)
                ).mean()
            if arm == "full":
                z1 = model.projection(h[pa[:, 0], pa[:, 1]])
                z2 = model.projection(h[pa[:, 2], pa[:, 3]])
                pair = (torch.linalg.vector_norm(z1 - z2, dim=-1) - py).square().mean()
                if step == 0:
                    grad = torch.autograd.grad(pair, model.encoder[0].weight, retain_graph=True)[0]
                    pair_gradient = float(grad.norm())
                    assert pair_gradient > 0, "Profile loss does not reach encoder"
        loss = (
            supervised
            + 0.01 * variance
            + prediction
            + rollout
            + 0.3 * multi
            + (0.1 * pair if arm == "full" else 0)
        )
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % 50 == 0 or step == cfg["train_steps"] - 1:
            model.eval()
            with torch.no_grad():
                vh = model.encode(vx, va)
                score = float(
                    (abs(model.margin(vh[vi, vq], vd) - vy) * vr).sum() / vr.sum().clamp_min(1)
                )
            row = dict(
                step=step,
                loss=float(loss),
                margin=float(supervised),
                prediction=float(prediction),
                rollout=float(rollout),
                successor=float(multi),
                pair=float(pair),
                validation_margin_mae=score,
            )
            curve.append(row)
            if score < best:
                best = score
                best_step = step
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(arm, seed, row, flush=True)
    model.load_state_dict(state)
    model.eval()
    torch.save(
        dict(
            state_dict=state,
            config=cfg,
            arm=arm,
            seed=seed,
            features=data.meta["features"],
            dataset_sha256=sha(BASE / "dataset_v1.npz"),
        ),
        path / "model.pt",
    )
    out = evaluate(model, data, arm, seed)
    out.update(
        best_step=best_step,
        best_validation_mae=best,
        curve=curve,
        wall_seconds=time.time() - started,
        pair_encoder_gradient_norm=pair_gradient,
        profile_pairs=len(pairs),
        successor_profiles=len(successors),
        checkpoint_sha256=sha(path / "model.pt"),
    )
    write(path / "results.json", out)
    del model, opt
    torch.cuda.empty_cache()
    return dict(
        arm=arm,
        seed=seed,
        best_step=best_step,
        wall_seconds=out["wall_seconds"],
        checkpoint_sha256=out["checkpoint_sha256"],
    )


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    cfg = json.loads(CONFIG.read_text())
    data = Dataset()
    from course_comparison.audit import main as audit

    audit()
    source = {str(p.relative_to(ROOT)): sha(p) for p in (ROOT / "course_comparison").glob("*.py")}
    write(
        BASE / "LEARNING_SOURCE_SNAPSHOT.json",
        dict(
            files=source,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            config_sha256=sha(CONFIG),
        ),
    )
    buckets = {}
    for r in data.records:
        if r["split"] == "train" and r["resolved"]:
            buckets.setdefault(tuple(r["descriptor"]), []).append(r["margin"])
    for estimator in ["mean", "median"]:
        means = {k: float(getattr(np, estimator)(v)) for k, v in buckets.items()}
        assert all(tuple(r["descriptor"]) in means for r in data.records)
        result = evaluate(None, data, "descriptor_only_" + estimator, None, means)
        result["training_descriptor_values"] = [
            dict(descriptor=list(k), value=v, count=len(buckets[k])) for k, v in means.items()
        ]
        write(BASE / ("descriptor_" + estimator + ".json"), result)
    fits = []
    for seed in cfg["train_seeds"]:
        for arm in ["direct_history", "equal_label", "full"]:
            fits.append(fit(data, arm, seed, cfg))
    write(
        BASE / "TRAINING_SUMMARY.json",
        dict(
            fits=fits,
            device=torch.cuda.get_device_name(),
            matched_labels=True,
            selection="validation margin MAE, fixed cadence",
            seeds=cfg["train_seeds"],
            limitations=[
                "One motorway template with held-out parameter groups",
                "Deterministic model; no calibrated hidden-mode belief",
                "Recorded actions condition imagination",
                "Three seeds measure optimization variability, not independent physical environments",
            ],
        ),
    )


if __name__ == "__main__":
    main()
