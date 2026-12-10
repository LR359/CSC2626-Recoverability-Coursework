"""Matched CUDA fits; select by common exhaustive-reference validation CE."""

import copy
import time
import numpy as np
import torch
from course_selector.common import BASE, CONFIG, read, sha, write
from course_selector.model import Selector, masked_cross_entropy
from course_selector.runtime import NumpySelector, choose


def main():
    cfg = read(CONFIG)["training"]
    meta = read(BASE / "DATASET.json")
    arrays = np.load(str(BASE / "dataset_v1.npz"), allow_pickle=False)
    assert sha(BASE / "dataset_v1.npz") == meta["dataset_sha256"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    def batch(records, arm):
        n = max(r["samples"] for r in records)
        x = np.zeros((len(records), n, 100), np.float32)
        for i, r in enumerate(records):
            x[i, : r["samples"]] = arrays[r["profile"] + "_x"]
        return (
            torch.tensor(x, device="cuda"),
            torch.tensor([r["samples"] for r in records], device="cuda"),
            torch.tensor([r["targets"][arm]["distribution"] for r in records], device="cuda"),
            torch.tensor(
                [r["targets"][arm]["known"] for r in records], device="cuda", dtype=torch.bool
            ),
        )

    for arm in meta["unique_arms"]:
        folder = BASE / "models" / arm
        assert not folder.exists(), "Retain frozen fits"
        folder.mkdir(parents=True)
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        tr = [r for r in meta["records"] if r["split"] == "train" and r["targets"][arm]["eligible"]]
        va = [
            r
            for r in meta["records"]
            if r["split"] == "validation" and r["targets"]["reference"]["eligible"]
        ]
        train, val = batch(tr, arm), batch(va, "reference")
        model = Selector(cfg["hidden"]).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        best = float("inf")
        state = None
        curve = []
        started = time.time()
        for step in range(cfg["steps"] + 1):
            if step % cfg["validation_every"] == 0:
                model.eval()
                with torch.no_grad():
                    v = float(masked_cross_entropy(model(*val[:2]), *val[2:]))
                curve.append(dict(step=step, validation_ce=v))
                if v < best:
                    best = v
                    best_step = step
                    state = copy.deepcopy(model.state_dict())
            if step == cfg["steps"]:
                break
            model.train()
            optimizer.zero_grad()
            loss = masked_cross_entropy(model(*train[:2]), *train[2:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        state = {k: v.cpu() for k, v in state.items()}
        model = Selector(cfg["hidden"]).cpu().eval()
        model.load_state_dict(state)
        torch.save(dict(state_dict=state, config=cfg), folder / "selector.pt")
        np.savez_compressed(
            str(folder / "selector_numpy.npz"), **{k: v.numpy() for k, v in state.items()}
        )
        parity = 0.0
        predictions = []
        for r in meta["records"]:
            if not r["samples"]:
                continue
            x = arrays[r["profile"] + "_x"]
            with torch.no_grad():
                pred = torch.softmax(model(torch.tensor(x[None]), torch.tensor([len(x)])), dim=-1)[
                    0
                ].numpy()
            runtime = NumpySelector(folder / "selector_numpy.npz")
            for v in x:
                npred = runtime.step(v)
            parity = max(parity, float(abs(pred - npred).max()))
            predictions.append(
                dict(
                    profile=r["profile"],
                    split=r["split"],
                    probabilities=npred.tolist(),
                    selected=choose(npred, read(CONFIG)["tie_tolerance"]),
                    reference_known=r["targets"]["reference"]["known"],
                    reference_target=r["targets"]["reference"]["distribution"],
                )
            )
        assert parity < 1e-5
        summary = dict(
            arm=arm,
            config=cfg,
            train_profiles=len(tr),
            validation_profiles=len(va),
            best_step=best_step,
            validation_ce=best,
            curve=curve,
            predictions=predictions,
            export_max_abs_difference=parity,
            numpy_sha256=sha(folder / "selector_numpy.npz"),
            checkpoint_sha256=sha(folder / "selector.pt"),
            dataset_sha256=sha(BASE / "dataset_v1.npz"),
            training_wall_s=time.time() - started,
            device=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
        )
        write(folder / "TRAINING_SUMMARY.json", summary)
        print(arm, best_step, best, parity, flush=True)


if __name__ == "__main__":
    main()
