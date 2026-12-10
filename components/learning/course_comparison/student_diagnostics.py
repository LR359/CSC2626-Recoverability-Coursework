"""Post-evaluation failure accounting; never changes selection, labels or weights."""

import gzip
import json
import math
from collections import Counter
from course_comparison.common import BASE, write, sha
from course_imitation.runtime import StudentPolicy
from course_imitation.data import request


def main():
    jobs = json.loads((BASE / "teachers/STUDENT_JOBS.json").read_text())
    rows = []
    for job in jobs:
        folder = BASE / "student_executions/runs" / job["tag"]
        result = json.loads((folder / "reference.json").read_text())
        policy = StudentPolicy(job["policy"], job["ego_speed_kmh"] / 3.6)
        request_delta = 0.0
        with gzip.open(str(folder / "trace.jsonl.gz"), "rt") as f:
            for line in f:
                last = json.loads(line)
                t = last["pre_time_s"]
                replay = policy.step(t, last["observation"], t >= result["query_time_s"] - 1e-8)
                actual = request(last)
                request_delta = max(
                    request_delta,
                    abs(replay["ax"] - actual["ax"]),
                    abs(replay["target_d"] - actual["target_d"]),
                )
        assert request_delta < 1e-5
        ego = last["actors"]["ego"]
        heading = (ego["yaw_rad"] - ego["road_heading_rad"] + math.pi) % (2 * math.pi) - math.pi
        rows.append(
            dict(
                tag=job["tag"],
                causal_request_replay_max_difference=request_delta,
                arm=job["student_contract"]["teacher_arm"],
                context=job["course_group"]["context"],
                status=result["status"],
                negative_components=[k for k, v in result["components"].items() if v < 0],
                components=result["components"],
                quality_failures=result["quality_failures"],
                ego_contact=result["ego_contact"],
                terminal_pass=result["terminal_pass"],
                final_speed_mps=ego["speed_mps"],
                final_lateral_position_m=ego["d_m"],
                final_heading_error_deg=math.degrees(heading),
                final_applied_request=last["control_info"]["ego"]["request"],
                trace_sha256=sha(folder / "trace.jsonl.gz"),
            )
        )
    out = dict(
        scope="Post-evaluation descriptive diagnosis only; no model retraining or test-dependent repair",
        rows=rows,
        counts={
            arm: dict(
                status=dict(Counter(r["status"] for r in rows if r["arm"] == arm)),
                negative_components=dict(
                    Counter(k for r in rows if r["arm"] == arm for k in r["negative_components"])
                ),
                ego_contact=sum(r["ego_contact"] for r in rows if r["arm"] == arm),
                terminal_pass=sum(r["terminal_pass"] for r in rows if r["arm"] == arm),
            )
            for arm in ["reference", "equal_label", "full"]
        },
    )
    write(BASE / "STUDENT_DIAGNOSTICS.json", out)
    print(json.dumps(out["counts"], indent=2))


if __name__ == "__main__":
    main()
