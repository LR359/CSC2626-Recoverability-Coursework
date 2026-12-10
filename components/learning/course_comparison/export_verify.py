"""Verify all student exports in the actual Python 3.7 CARLA inference environment."""

import json
import sys
import numpy as np
from course_comparison.common import BASE, write, sha
from course_imitation.runtime import NumpyStudent


def main():
    rows = []
    for arm in ["reference", "equal_label", "full"]:
        folder = BASE / "teachers" / arm
        meta = json.loads((folder / "TEACHER_DATA.json").read_text())
        data = np.load(str(folder / "teacher_v1.npz"))
        expected = np.load(str(folder / "offline_predictions.npz"))
        maximum = 0
        for record in meta["records"]:
            student = NumpyStudent(folder / "student_numpy.npz")
            tag = record["tag"]
            actual = np.stack([student.step(x) for x in data[tag + "_x"]])
            maximum = max(maximum, float(np.max(np.abs(actual - expected[tag + "_prediction"]))))
        assert maximum < 1e-5
        rows.append(
            dict(
                arm=arm,
                max_abs_difference=maximum,
                records=len(meta["records"]),
                weights_sha256=sha(folder / "student_numpy.npz"),
                predictions_sha256=sha(folder / "offline_predictions.npz"),
            )
        )
    result = dict(
        status="PASS",
        python=sys.version,
        numpy=np.__version__,
        reference="Saved CPU PyTorch float32 per-record predictions",
        tolerance=1e-5,
        rows=rows,
    )
    write(BASE / "CARLA_RUNTIME_EXPORT_VERIFICATION.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
