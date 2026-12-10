"""Matched student training with CPU-reference verification of the NumPy export."""

import copy, json, time
import numpy as np
import torch
from course_imitation.data import BASE, CONFIG, ROOT, build, sha
from course_imitation.model import Student, masked_loss
from course_imitation.runtime import NumpyStudent


def main():
    assert not (BASE / "student.pt").exists(), "Retain frozen training evidence; use a new version"
    cfg = json.loads(CONFIG.read_text())
    meta = build()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required for this declared experiment"
    device = torch.device("cuda")
    arrays = np.load(str(BASE / "teacher_v1.npz"), allow_pickle=False)
    batches = {}
    for split in ["train", "validation"]:
        records = [r for r in meta["records"] if r["split"] == split]
        length = max(r["samples"] for r in records)
        x, y, m = (
            np.zeros((len(records), length, 100), np.float32),
            np.zeros((len(records), length, 2), np.float32),
            np.zeros((len(records), length), np.float32),
        )
        for i, r in enumerate(records):
            n = r["samples"]
            tag = r["tag"]
            x[i, :n] = arrays[tag + "_x"]
            y[i, :n] = arrays[tag + "_y"]
            m[i, :n] = arrays[tag + "_loss_mask"] if tag + "_loss_mask" in arrays else 1
        batches[split] = tuple(torch.tensor(v, device=device) for v in [x, y, m])
    model = Student(hidden=cfg["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    best, best_step, state = float("inf"), None, None
    curve = []
    started = time.time()
    for step in range(cfg["steps"] + 1):
        if step % cfg["validation_every"] == 0:
            model.eval()
            with torch.no_grad():
                x, y, m = batches["validation"]
                value = float(masked_loss(model(x)[0], y, m))
            curve.append(dict(step=step, validation_mse=value))
            if value < best:
                best, best_step, state = value, step, copy.deepcopy(model.state_dict())
        if step == cfg["steps"]:
            break
        model.train()
        optimizer.zero_grad()
        x, y, m = batches["train"]
        pred = model(x)[0]
        loss = masked_loss(pred, y, m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    model.load_state_dict(state)
    model.eval()
    torch.save(
        dict(
            state_dict={k: v.cpu() for k, v in state.items()},
            config=cfg,
            features=meta["features"],
            teacher_dataset_sha256=meta["dataset_sha256"],
        ),
        BASE / "student.pt",
    )
    np.savez_compressed(
        str(BASE / "student_numpy.npz"), **{k: v.detach().cpu().numpy() for k, v in state.items()}
    )
    cpu_model = Student(hidden=cfg["hidden"]).cpu().eval()
    cpu_model.load_state_dict({k: v.cpu() for k, v in state.items()})
    metrics = {}
    max_gpu_cpu_delta = 0
    max_gpu_numpy_delta = 0
    max_delta = 0
    predictions = {}
    with torch.no_grad():
        for split, (x, y, m) in batches.items():
            pred = model(x)[0]
            err = (pred - y).abs()
            metrics[split] = dict(
                normalized_mse=float(masked_loss(pred, y, m)),
                requested_ax_mae_mps2=float((err[..., 0] * m).sum() / m.sum() * 10),
                requested_target_d_mae_m=float((err[..., 1] * m).sum() / m.sum() * 7),
                samples=int(m.sum()),
            )
        for r in meta["records"]:
            tag = r["tag"]
            x = arrays[tag + "_x"]
            pred = model(torch.tensor(x[None], device=device))[0][0].cpu().numpy()
            cpu_pred = cpu_model(torch.tensor(x[None]))[0][0].numpy()
            runtime = NumpyStudent(BASE / "student_numpy.npz")
            nppred = np.stack([runtime.step(row) for row in x])
            max_delta = max(max_delta, float(np.max(np.abs(cpu_pred - nppred))))
            max_gpu_cpu_delta = max(max_gpu_cpu_delta, float(np.max(np.abs(pred - cpu_pred))))
            max_gpu_numpy_delta = max(max_gpu_numpy_delta, float(np.max(np.abs(pred - nppred))))
            predictions[tag + "_prediction"] = cpu_pred
    assert max_delta < 1e-5
    np.savez_compressed(str(BASE / "offline_predictions.npz"), **predictions)
    summary = dict(
        stage=cfg.get("stage", "INITIAL_REFERENCE_IMITATION_ONLY"),
        config=cfg,
        best_step=best_step,
        metrics=metrics,
        validation_curve=curve,
        training_wall_s=time.time() - started,
        device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        numpy_export_max_abs_difference=max_delta,
        export_reference_backend="CPU PyTorch float32; unchanged 1e-5 tolerance",
        offline_prediction_backend="CPU PyTorch float32",
        cuda_cpu_max_abs_difference=max_gpu_cpu_delta,
        cuda_numpy_max_abs_difference=max_gpu_numpy_delta,
        checkpoint_sha256=sha(BASE / "student.pt"),
        numpy_weights_sha256=sha(BASE / "student_numpy.npz"),
        source_sha256={
            str(p.relative_to(ROOT)): sha(p) for p in (ROOT / "course_imitation").glob("*.py")
        },
        limits=meta["limits"]
        + [
            "Offline imitation error is not executed recovery success",
            "Validation results selected checkpoint; not an untouched evaluation",
            "No TEST trajectories consumed",
            "Shared causal cue detector is retained; cue detection itself is not learned",
            "Learned policy runs at 10Hz with immediate cue update; teacher runs at 50Hz",
        ],
    )
    summary["source_sha256"]["course_comparison/student_train.py"] = sha(
        ROOT / "course_comparison/student_train.py"
    )
    (BASE / "TRAINING_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "validation_curve"}, indent=2))


if __name__ == "__main__":
    main()
