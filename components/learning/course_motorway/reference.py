"""Complete executed-horizon diagnostic labels, with independent native road checks."""

import gzip, json, math, hashlib
from pathlib import Path
import numpy as np
from motorway_recovery_search.evaluate import evaluate
from base_scenes.road_review import run as road_review
from motorway_recovery_search.common import write

G = 9.80665


def assess(path):
    path = Path(path)
    # Original M13 scene timing predicates are inapplicable to the later M16 scene.
    # Retain its independently measured geometry/envelope/terminal computations;
    # replace ONLY scene timing predicates by checks of this executed mechanism.
    raw = evaluate(path, write_output=False)
    road_review(path, physical_fallback=True)
    road = json.loads((path / "native_road_review.json").read_text())
    events = json.loads((path / "events.json").read_text())
    execution = json.loads((path / "execution.json").read_text())
    job = json.loads((path / "job.json").read_text())["job"]
    with gzip.open(str(path / "trace.jsonl.gz"), "rt") as f:
        rows = [json.loads(x) for x in f]
    quality = [x for x in raw["scene_quality_failures"] if x != "SEMANTICS_OR_CLOCK"]
    clocks = all(
        r["post_frame"] == r["pre_frame"] + 1
        and abs(r["actual_timestamp_s"] - r["origin_timestamp_s"] - r["post_time_s"]) < 1e-4
        for r in rows
    )
    mechanism = all(
        any(e["event"] == name for e in events)
        for name in ["queue_boundary_reached", "lead_cutout_requested"]
    )
    if not clocks or not mechanism or not raw["complete"]:
        quality.append("CLOCK_OR_MECHANISM")
    first_ego_impact = min((c["frame"] for c in raw["ego_contacts"]), default=10**20)
    first_frame = rows[0]["pre_frame"]
    if any(
        n != "ego" and first_frame + t / 0.02 < first_ego_impact
        for n, t in road.get("first_failure_time_by_actor", {}).items()
    ):
        quality.append("NON_EGO_NATIVE_ROAD_BEFORE_IMPACT")
    components = {k: float(v) for k, v in raw["margins"].items()}
    if road.get("failed_by_actor", {}).get("ego", 0):
        components["road"] = min(components["road"], -0.05)
    components["envelope"] /= G
    components["stability"] /= 0.2
    components["terminal_spacing"] /= 5.0
    terminal = rows[-150:]
    stability = []
    for r in terminal:
        e = r["actors"]["ego"]
        heading = abs(
            math.atan2(
                math.sin(e["yaw_rad"] - e["road_heading_rad"]),
                math.cos(e["yaw_rad"] - e["road_heading_rad"]),
            )
        )
        stability.extend(
            [
                (0.4 - abs(e["road_velocity"][1])) / 0.4,
                (0.1 - heading) / 0.1,
                (0.1 - abs(e["sideslip_rad"])) / 0.1,
                (0.35 - min(abs(e["d_m"] - d) for d in [-3.5, 0, 3.5])) / 0.35,
            ]
        )
    components["terminal_stability"] = min(stability)
    components["contact"] = -1.0 if raw["ego_contacts"] else 1.0
    margin = min(components.values())
    # A clear executed ego violation is still refuted; malformed scenes are masked.
    status = "UNRESOLVED" if quality else ("REFUTED" if margin < 0 else "SUPPORTED")
    switch = next((e["time_s"] for e in events if e["event"] == "executed_prefix_successor"), None)
    query = switch if job.get("continuation_policy") else execution["query"]
    if query is None:
        quality.append("QUERY_NOT_REACHED")
        status = "UNRESOLVED"
    result = dict(
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        status=status,
        resolved=not quality,
        margin=margin,
        components=components,
        quality_failures=quality,
        query_time_s=query,
        original_query_s=execution["query"],
        horizon_end_s=28.0,
        prefix_violations_retained=True,
        ego_contact=bool(raw["ego_contacts"]),
        terminal_pass=raw["terminal_pass"],
        progress_m=raw["progress_m"],
        native_road=road,
        source_evaluator=raw,
        scope="single dt, finite policy and singleton actor law; sampled footprint/native surface checks, not a safety certificate",
    )
    write(path / "reference.json", result)
    print("COURSE_REFERENCE", path.name, status, round(margin, 4), quality, flush=True)
    return result
