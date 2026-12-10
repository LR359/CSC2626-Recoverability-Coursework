"""Read-only campaign accounting; updates a compact local progress receipt."""

import json
from collections import Counter
from course_comparison.common import BASE, write
from course_comparison.run import jobs


def main():
    planned = jobs()
    counts = {s: Counter() for s in ["train", "validation", "test"]}
    for job in planned:
        path = BASE / "runs" / job["tag"] / "reference.json"
        status = json.loads(path.read_text())["status"] if path.exists() else "PENDING"
        counts[job["course_group"]["split"]][status] += 1
    models = len(list((BASE / "models").glob("*/results.json")))
    students = len(list((BASE / "student_executions/runs").glob("*/reference.json")))
    result = dict(
        planned_reference_runs=len(planned),
        completed_reference_runs=sum(
            v for c in counts.values() for k, v in c.items() if k != "PENDING"
        ),
        reference_status_by_split={s: dict(c) for s, c in counts.items()},
        completed_model_fits=models,
        planned_model_fits=9,
        completed_student_runs=students,
        planned_student_runs=27,
        results_report_written=(BASE / "RESULTS.json").exists(),
    )
    write(BASE / "PROGRESS.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
