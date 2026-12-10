"""Measure the frozen public-interface smoke contract; never invent recovery labels."""

import gzip
import json
from pathlib import Path
import numpy as np
from .prepare import ROOT, PublicHistory, FEATURES, digest, write

BASE = ROOT / "reports/course_pedestrian/public_v2"
FEATURES_V2 = FEATURES + ["observed_red_light"]


def public_arrays(rows, duration):
    history = PublicHistory()
    arrays = {k: [] for k in ["obs", "mask", "action", "time", "ego_position", "ego_speed"]}
    for row in rows:
        public = row["public_policy"]
        x, mask = history.step(row["actors"]["ego"], row["observations"], row["time_s"], duration)
        control = row["commands"]["ego"]["applied"]
        action = [control[k] for k in ["throttle", "brake", "steer"]]
        arrays["obs"].append(np.r_[x, float(public["red_light_observed"])])
        arrays["mask"].append(np.r_[mask, 1.0])
        arrays["action"].append(action)
        arrays["time"].append(row["time_s"])
        arrays["ego_position"].append(row["actors"]["ego"]["position"][:2])
        arrays["ego_speed"].append(row["actors"]["ego"]["speed_mps"])
        history.previous_control = action
    return {k: np.asarray(v) for k, v in arrays.items()}


def compare(a, b, end, tol):
    # Query-frame controls may already differ; strictly pre-query comparisons only.
    n = min(np.searchsorted(a["time"], end - 1e-8), np.searchsorted(b["time"], end - 1e-8))
    if n == 0:
        return dict(matched=False, reason="NO_COMMON_PREQUERY_SAMPLES", samples=0)
    categorical = [
        i
        for i, name in enumerate(FEATURES_V2)
        if name.endswith("visible") or name.endswith("known") or name == "observed_red_light"
    ]
    measures = dict(
        time_max_s=float(np.max(np.abs(a["time"][:n] - b["time"][:n]))),
        ego_position_max_m=float(
            np.max(np.linalg.norm(a["ego_position"][:n] - b["ego_position"][:n], axis=1))
        ),
        ego_speed_max_mps=float(np.max(np.abs(a["ego_speed"][:n] - b["ego_speed"][:n]))),
        normalized_feature_max=float(np.max(np.abs(a["obs"][:n] - b["obs"][:n]))),
        command_max=float(np.max(np.abs(a["action"][:n] - b["action"][:n]))),
        masks_equal=bool(np.array_equal(a["mask"][:n], b["mask"][:n])),
        categories_equal=bool(np.array_equal(a["obs"][:n, categorical], b["obs"][:n, categorical])),
    )
    ok = (
        measures["time_max_s"] <= tol["time_tolerance_s"]
        and measures["ego_position_max_m"] <= tol["ego_position_tolerance_m"]
        and measures["ego_speed_max_mps"] <= tol["ego_speed_tolerance_mps"]
        and measures["normalized_feature_max"] <= tol["normalized_feature_max_difference"]
        and measures["command_max"] <= tol["command_max_difference"]
        and measures["masks_equal"]
        and measures["categories_equal"]
    )
    return dict(matched=bool(ok), samples=int(n), end_exclusive_s=end, **measures)


def main():
    contract = json.loads((BASE / "SMOKE_MATCH_CONTRACT.json").read_text())
    jobs = json.loads(
        (ROOT / "configs/course_pedestrian/public_v2/development_jobs.json").read_text()
    )["jobs"]
    inventory, arrays, by_tag = [], {}, {}
    for job in jobs:
        path = BASE / "B04/runs" / job["tag"]
        rows = [json.loads(line) for line in gzip.open(str(path / "trace.jsonl.gz"), "rt")]
        scenario = json.loads((path / "scenario.json").read_text())
        result = json.loads((path / "result.json").read_text())
        review = json.loads((path / "independent_review.json").read_text())
        road = json.loads((path / "full_road_review.json").read_text())
        data = public_arrays(rows, scenario["duration"])
        by_tag[job["tag"]] = data
        query = next(
            (
                r["public_policy"]["query_time_s"]
                for r in rows
                if r["public_policy"]["query_time_s"] is not None
            ),
            None,
        )
        clock = all(
            abs(b["time_s"] - a["time_s"] - 0.02) < 1e-7 and b["pre_frame"] == a["post_frame"]
            for a, b in zip(rows, rows[1:])
        )
        inventory.append(
            dict(
                tag=job["tag"],
                mode=job["mode"],
                candidate=job["candidate"],
                query_time_s=query,
                completed=result["completed"],
                clock_continuous=clock,
                physical_checks_pass=review["physical_checks_pass"],
                all_corners_pass=road["pass_all_recorded_corners"],
                physical_contacts=len(review["physical_contact_events"]),
                envelope_violations=review["envelope_violation_samples"],
                ego_terminal_speed_mps=float(data["ego_speed"][-1]),
                qualified_learning=False,
                recovery_status="UNRESOLVED",
                source_sha256={
                    name: digest(path / name)
                    for name in [
                        "trace.jsonl.gz",
                        "scenario.json",
                        "result.json",
                        "independent_review.json",
                        "full_road_review.json",
                    ]
                },
            )
        )
        for key in ["obs", "mask", "action", "time"]:
            arrays[job["tag"] + "_" + key] = data[key]
        arrays[job["tag"] + "_qualified_learning_mask"] = np.zeros(len(rows), dtype=np.bool_)
    comparisons = []
    for kind in ["within_mode", "across_modes"]:
        keys = (
            ["cross_then_pause", "wait_on_sidewalk"]
            if kind == "within_mode"
            else ["brake", "nominal"]
        )
        for key in keys:
            chosen = [
                r for r in inventory if r["mode" if kind == "within_mode" else "candidate"] == key
            ]
            a, b = chosen
            queries = [r["query_time_s"] for r in chosen if r["query_time_s"] is not None]
            end = (
                min(queries)
                if queries
                else min(by_tag[r["tag"]]["time"][-1] for r in chosen) + 0.02
            )
            match = compare(by_tag[a["tag"]], by_tag[b["tag"]], end, contract["history_match"])
            common_query = (
                len(queries) == 2
                and abs(queries[0] - queries[1]) <= contract["history_match"]["time_tolerance_s"]
            )
            comparisons.append(
                dict(
                    kind=kind,
                    key=key,
                    tags=[r["tag"] for r in chosen],
                    common_query=common_query,
                    mode_compatibility_established=kind == "across_modes"
                    and common_query
                    and match["matched"],
                    **match,
                )
            )
    np.savez_compressed(BASE / "public_histories_v2.npz", **arrays)
    out = dict(
        scope="Four development smoke executions; no recovery-learning labels",
        features=FEATURES_V2,
        feature_count=len(FEATURES_V2),
        runs=inventory,
        history_comparisons=comparisons,
        match_contract_sha256=digest(BASE / "SMOKE_MATCH_CONTRACT.json"),
        processed_sha256=digest(BASE / "public_histories_v2.npz"),
        remaining=[
            "Independent mode-specific semantic and terminal qualification",
            "Fresh independent grouped design",
            "Compatible-mode continuation coverage before robust labels",
        ],
    )
    write(BASE / "SMOKE_AUDIT.json", out)
    lines = [
        "# Public-observation pedestrian smoke panel",
        "",
        "Four frozen development executions use only delivered tracks, ego proprioception and observed red-light state. Nominal retains ordinary following. Original prototype evidence is unchanged. The versioned processed data has 68 inputs, including the red-light flag; every qualified-learning mask remains false.",
        "",
        "| Mode | Response | Query (s) | Physical checks | All corners | Contacts |",
        "|---|---|---:|---|---|---:|",
    ]
    for r in inventory:
        lines.append(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                r["mode"],
                r["candidate"],
                r["query_time_s"],
                r["physical_checks_pass"],
                r["all_corners_pass"],
                r["physical_contacts"],
            )
        )
    lines += [
        "",
        "## Pre-query history contract",
        "",
        "Tolerances were written before the first execution. Public masks/visibility/known/red-light flags must match exactly; normalized feature discrepancy must be ≤0.02, positions ≤0.3 m, speed ≤0.2 m/s, controls ≤0.02 and time ≤20 ms. No tolerance was relaxed after observing outcomes.",
        "",
    ]
    for c in comparisons:
        lines.append(
            "- %s / %s: history matched **%s**, common query **%s**, compared %d frames."
            % (c["kind"], c["key"], c["matched"], c["common_query"], c["samples"])
        )
    lines += [
        "",
        "These are causal-interface and physical smoke checks, not qualified recovery profiles. A candidate cannot be pooled across hidden modes merely because its policy code is identical. Different or unmatched observed histories require separate conditioning; no compatible-mode support is assigned here. All unqualified evidence remains UNRESOLVED. Full numerical differences and source hashes are in `SMOKE_AUDIT.json`.",
        "",
        "Reproduce offline with `.venv-m07/bin/python -m course_pedestrian.smoke_audit` after all four recorded executions and their independent/full-road reviews exist.",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(runs=len(inventory), features=len(FEATURES_V2), qualified_labels=0)))


if __name__ == "__main__":
    main()
