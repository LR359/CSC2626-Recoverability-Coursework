"""SYNTHETIC test fixture: a tiny fake teammate_rcx hand-off root (`results_search/`) in the delivery's run format.

Every value in it is invented. It is not CARLA output and not experimental evidence; it only exercises the real
loaders, labelling, history, profile, sequence and split code paths (`wmdata.build`, `wmdata.validate`). Used by the
tests (tests/test_wmdata_rcx.py and the tests that import from it) and by the smoke command (`python -m wmdata.smoke`).
Moved here unchanged from tests/test_wmdata_rcx.py so that it can be imported outside pytest.
"""
import csv
import gzip
import json

N_TICKS = 6  # Victor-style runs
CUE_TICK = 2
K_TICKS = 8  # Kent-style runs: sim_time -0.15 ... 0.2, the pre-roll ends at tick 3
K_PREROLL = 3
SEEN_FIELDS = ("visible", "rel_s", "rel_t", "rel_vs", "rel_vt", "yaw_rel", "length", "width")
VICTOR_HEAD = ["frame", "sim_time", "t_since_cue", "phase", "ego_s", "ego_t", "ego_yaw_rel", "speed", "accel_long",
               "accel_lat", "accel_long_f", "accel_lat_f", "accel_planar_f", "a_req", "a_req_clipped", "t_des",
               "throttle", "brake", "steer", "hand_brake", "contact", "obs_t", "obs_v", "obs_cue"]
KENT_HEAD = ["frame", "sim_time", "t_since_cue", "phase", "ego_s", "ego_t", "ego_yaw_rel", "speed", "accel_long",
             "yaw_rate", "accel_long_f", "accel_lat_f", "a_req", "r_req", "throttle", "brake", "steer", "contact",
             "obs_ego_v", "obs_hazard", "obs_La0_present", "obs_La0_dx"]
RC01_ACTORS = ["parked", "van"]
RC10_ACTORS = ["spin_car", "rear"]
INPUT_COLUMNS = {"sim_time", "speed", "accel_long", "accel_lat_f", "ego_yaw_rel", "ego_t", "throttle", "brake",
                 "steer", "hand_brake"}
INDEX_HEAD = ["case", "batch", "role", "current", "run_id", "scene", "uid", "site", "split", "history_id",
              "hidden_world", "family", "kind", "label", "reason", "constraints_pass", "history_s", "short_history",
              "pass_rule_id", "margin_r", "scene_seed", "evidence_dir"]


def ego_csv(head, actors, n, cue_tick, t0=100.0, frame0=500, contact_tick=None, flag_tick=None):
    """n ticks at 20 Hz from sim_time t0; `t_since_cue` from `cue_tick` (None: no cue); actor j is visible at tick i
    when (i + j) is even (its other cells empty when hidden); obs_cue / obs_hazard turn True / 1 at `flag_tick`."""
    head = head + [f"seen_{a}_{f}" for a in actors for f in SEEN_FIELDS]
    flag_tick = cue_tick if flag_tick is None else flag_tick
    lines = [",".join(head)]
    for i in range(n):
        v = {c: str(0.5 * i + 0.25) for c in head}
        v.update(frame=str(frame0 + i), sim_time=f"{t0 + 0.05 * i:.2f}", phase="follow",
                 t_since_cue="" if cue_tick is None or i < cue_tick else f"{0.05 * (i - cue_tick):.2f}",
                 t_des="" if i < 3 else "0.5", hand_brake="0", speed=str(8.0 - 0.5 * i), throttle=str(0.3 - 0.05 * i),
                 brake=str(0.1 * i), steer=str(0.01 * i), contact="1" if contact_tick is not None and i >= contact_tick
                 else "0", obs_La0_dx="" if i == 1 else str(80.0 - i))
        on = flag_tick is not None and i >= flag_tick
        if "obs_cue" in v:
            v["obs_cue"] = "True" if on else "False"
        if "obs_hazard" in v:
            v["obs_hazard"] = "1.0" if on else "0.0"
        for j, a in enumerate(actors):
            seen = (i + j) % 2 == 0
            v[f"seen_{a}_visible"] = "1" if seen else "0"
            for f in SEEN_FIELDS[1:]:
                v[f"seen_{a}_{f}"] = str(10.0 * (j + 1) + i + 0.125) if seen else ""
        lines.append(",".join(v[c] for c in head))
    return "\n".join(lines) + "\n"


def decisions(n, frame0=500, every=1, first=0):
    """One record per `every` ticks from frame0 + first; pending_commands hold the frame as throttle."""
    out = []
    for i in range(first, n, every):
        f = frame0 + i
        pending = [{"frame": f, "throttle": 0.01 * f % 1, "brake": 0.0, "steer": 0.0}]
        if every == 1:
            pending[0]["hand_brake"] = 0
        out.append(json.dumps({"frame": f, "pending_commands": pending}))
    return "\n".join(out) + "\n"


def victor_constraints(label, contact=False, clearance=4.5):
    held = label == "PASS" or contact
    return [
        {"name": "no_contact", "kind": "contact", "measured": 3.0 if contact else 0.0, "required": 0.0, "op": "==",
         "unit": "frames", "passed": not contact},
        {"name": "clearance_during_hold", "kind": "clearance", "measured": clearance, "required": 2.0, "op": ">=",
         "unit": "m", "passed": clearance >= 2.0},
        {"name": "stop_and_hold", "kind": "state", "measured": held, "required": True, "op": "==", "unit": "bool",
         "passed": held},
        {"name": "envelope_braking", "kind": "limit", "measured": 6.6, "required": 9.81, "op": "<=", "unit": "m/s2",
         "passed": True},
    ]


def kent_constraints(label, clearance=1.2, terminal=0.6):
    ok = label == "PASS"
    return [
        {"name": "clearance", "kind": "clearance", "unit": "m", "measured": clearance, "required": 0.05, "op": ">=",
         "passed": clearance >= 0.05, "reserve_m": 0.5, "definition": "min footprint distance - 0.5 m reserve"},
        {"name": "road", "kind": "clearance", "unit": "m", "measured": 3.0, "required": 0.05, "op": ">=",
         "passed": True},
        {"name": "friction", "kind": "limit", "unit": "fraction of the budget", "measured": 0.4, "required": 0.05,
         "op": ">=", "passed": True},
        {"name": "terminal", "kind": "clearance", "unit": "m", "measured": terminal if ok or terminal is not None
         else None, "required": 0.05, "op": ">=", "passed": ok or (terminal is not None and terminal >= 0.05)},
        {"name": "no_contact", "kind": "contact", "unit": "frames", "measured": 0.0, "required": 0.0, "op": "==",
         "passed": True},
        {"name": "goal", "kind": "state", "unit": "violations", "measured": 0.0, "required": 0.0, "op": "==",
         "passed": True},
        {"name": "envelope", "kind": "limit", "unit": "ticks", "measured": 0.0, "required": 0.0, "op": "==",
         "passed": True},
    ]


def victor_summary(rid, label, family, kind, theta_p, scenario_params, history_id, constraints, hidden_world=None,
                   hidden_settings=(), policy_name="profile_policy"):
    return {
        "schema": "rcx-run-1", "run_id": rid, "rc": "RC01-01", "label": label, "reason": f"reason {rid}",
        "end_reason": "time_limit", "family": family, "candidate_kind": kind, "variation_id": rid.split("_")[1],
        "scenario_params": scenario_params, "scenario": dict(scenario_params, map="Town01", v_ego=8.0),
        "policy": {"name": policy_name, "version": "rc09-prof-v1", "params": dict(theta_p, v_target=8.0)},
        "policy_params": theta_p, "scene_seed": 7, "metrics": {"min_gap": 4.5, "max_filtered_accel": {"brake": 6.6}},
        "contact": {"frames": [], "actors": []}, "scene_name": "street_van", "hidden_settings": list(hidden_settings),
        "scene": {"name": "street_van", "uid": None, "site": None, "split": None, "history_id": history_id,
                  "hidden_world": hidden_world, "hidden_params": list(hidden_settings)},
        "constraints": constraints, "constraints_pass": None if constraints is None else label == "PASS",
        "contact_detail": None, "first_violated_constraint": None if label == "PASS" else {"name": "x"},
        "history_s": 0.1, "short_history": True, "units": {"angle": "deg"}, "pass_rule_id": "victor-v1",
        "evidence_meta": {"frames_contiguous": True, "collision_sensor_ok": True},
        "surrogate_prediction": {"verdict": "PASS"}, "policy_source": {"optimizer": "icem"},
    }


def kent_summary(rid, label, family, kind, theta_p, scenario_params, history_id, constraints, hidden_world=None,
                 uid="A_p_benign"):
    hidden = ["spin", "t_reveal"]
    return {
        "schema": "rcx-run-1", "run_id": rid, "rc": "RC10", "label": label, "reason": f"reason {rid}",
        "end_reason": "horizon", "family": family, "candidate_kind": kind, "variation_id": uid,
        "scenario_params": scenario_params, "scenario": {"town": "Town06", "params": scenario_params},
        "policy": {"name": f"options.{family}", "family": family, "params": theta_p, "t_trigger": 0.1},
        "policy_params": theta_p, "scene_seed": {"seed": 7, "index": 0, "how": "preset"},
        "metrics": {"r": 0.4, "min_margins": {"clear": 1.2}}, "contact": {"frames": [], "actors": []},
        "scene_name": "spinning_lead", "hidden_settings": hidden,
        "scene": {"name": "spinning_lead", "uid": uid, "site": "A", "split": "train", "history_id": history_id,
                  "hidden_world": hidden_world, "hidden_params": hidden},
        "constraints": constraints, "constraints_pass": label == "PASS", "contact_detail": None,
        "first_violated_constraint": None, "history_s": 3.0, "short_history": False, "units": {"angle": "deg"},
        "pass_rule_id": "kent-v1", "surrogate_prediction": {"verdict": "PASS", "r": 0.4},
        "policy_source": {"optimizer": "vsearch"},
    }


def _write_gz(path, text):
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _run_folder(root, rc, batch, rid, summary, ego, dec, plain=False):
    d = root / rc / "carla" / batch / "runs" / rid
    if batch.endswith("/repeats"):
        d = root / rc / "carla" / batch[:-len("/repeats")] / "repeats" / "runs" / rid
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(summary))
    if ego is None:
        return d
    if plain:
        (d / "ego_observable.csv").write_text(ego, newline="\n")
        (d / "decisions.jsonl").write_text(dec, newline="\n")
    else:
        _write_gz(d / "ego_observable.csv.gz", ego)
        _write_gz(d / "decisions.jsonl.gz", dec)
        _write_gz(d / "ground_truth.csv.gz", "frame,sim_time,contact_actor\n")
    return d


# (rc, batch, role, current, run_id, summary, ego csv or None, decisions or None, plain files)
def _rc01_runs():
    tp_a, tp_b = {"a0": 0.0, "t1": 99.0, "d0": 1.1, "a1": 5.7}, {"a0": 0.0, "t1": 99.0, "d0": 1.4, "a1": 6.2}
    tp_two = {"a0": 0.0, "t1": 1.0, "d0": 0.9, "a1": 4.0, "a2": 3.0}
    sp = {"gap": 20.0, "v_ego": 8.0, "delay_s": 0.0}
    out = []

    def add(batch, role, current, rid, label, family, kind, tp, params, hid, cons, ego, dec, plain=False):
        out.append(("rc01", batch, role, current, rid,
                    victor_summary(rid, label, family, kind, tp, params, hid, cons), ego, dec, plain))

    vic = decisions(N_TICKS)
    add("baseline", "baseline", True, "000_g20_brake_best", "PASS", "brake", "best", tp_a, sp, "h01",
        victor_constraints("PASS"), ego_csv(VICTOR_HEAD, ["parked"], N_TICKS, CUE_TICK), vic)
    # cues one tick later (the policy triggers later): its decision step is the history's
    add("baseline", "baseline", True, "001_g20_brake_boundary", "FAIL", "brake", "boundary", tp_b, sp, "h01",
        victor_constraints("FAIL", contact=True, clearance=0.0),
        ego_csv(VICTOR_HEAD, RC01_ACTORS, N_TICKS, CUE_TICK + 1, contact_tick=4), vic)
    add("baseline", "baseline", True, "002_g20_two_stage_best", "PASS", "two_stage", "best", tp_two, sp, "h01",
        victor_constraints("PASS"), ego_csv(VICTOR_HEAD, RC01_ACTORS, N_TICKS, CUE_TICK), vic, True)
    # a repeat with another seed: same history, same policy as run 000
    add("r6_seeds", "seeds", True, "000_g20_brake_best_s8", "PASS", "brake", "best", tp_a, dict(sp, seed=8), "h01",
        victor_constraints("PASS", clearance=4.0), ego_csv(VICTOR_HEAD, ["parked"], N_TICKS, CUE_TICK), vic)
    # superseded: kept as a row without a sequence
    add("old_batch", "baseline", False, "000_g15_brake_best", "FAIL", "brake", "best", tp_a,
        dict(sp, gap=15.0), "h02", victor_constraints("FAIL", clearance=1.0),
        ego_csv(VICTOR_HEAD, RC01_ACTORS, N_TICKS, CUE_TICK), vic)
    # INVALID: constraints null
    add("rerun_invalid", "rerun", True, "000_g15_brake_best", "INVALID", "brake", "best", tp_a, dict(sp, gap=15.0),
        "h02", None, ego_csv(VICTOR_HEAD, RC01_ACTORS, N_TICKS, CUE_TICK), vic)
    # a Victor history whose only run has no cue: no decision step
    add("baseline", "baseline", True, "003_g30_brake_best", "PASS", "brake", "best", tp_a, dict(sp, gap=30.0),
        "h03", victor_constraints("PASS"), ego_csv(VICTOR_HEAD, ["parked"], N_TICKS, None), vic)
    return out


def _rc10_runs():
    tp = {"b_frac": 0.7, "off": 0.02}
    sp = {"spin": 0, "t_reveal": 0.5, "v": 24.0, "rear": 0, "wx": "dry"}
    out = []
    t0 = -0.05 * K_PREROLL

    def add(batch, role, rid, label, family, tp_, params, hid, cons, ego, hidden_world=None, uid="A_p_benign"):
        dec = decisions(K_TICKS, frame0=900, every=2, first=0).replace('"frame": 900,', '"frame": 899,', 1)
        out.append(("rc10", batch, role, True, rid,
                    kent_summary(rid, label, family, "best", tp_, params, hid, cons, hidden_world, uid), ego, dec,
                    False))

    k = dict(t0=t0, frame0=900)
    add("vsearch", "search", "000_A_p_benign_brake_best", "PASS", "brake", tp, sp, "A_p_benign",
        kent_constraints("PASS"), ego_csv(KENT_HEAD, RC10_ACTORS, K_TICKS, 4, **k))
    # another hidden world of the same history, the same policy
    add("vsearch", "search", "001_A_p_benign~hidden1_brake_best", "FAIL", "brake", tp, dict(sp, spin=1, t_reveal=0.3),
        "A_p_benign", kent_constraints("FAIL", clearance=0.02, terminal=None),
        ego_csv(KENT_HEAD, RC10_ACTORS, K_TICKS, 4, **k), hidden_world="hidden1", uid="A_p_benign~hidden1")
    # the same source history id in another batch with a rear car: another scene, another history
    add("vsearch_rear", "search", "000_A_p_benign_brake_best", "PASS", "brake", tp, dict(sp, rear=1),
        "A_p_benign", kent_constraints("PASS"), ego_csv(KENT_HEAD, RC10_ACTORS, K_TICKS, 4, **k))
    # a shifted-start repeat of run 000
    add("vsearch/repeats", "seeds", "000_A_p_benign_brake_best_x+0.60_v+0.15", "PASS", "brake", tp, sp, "A_p_benign",
        kent_constraints("PASS", clearance=1.1), ego_csv(KENT_HEAD, RC10_ACTORS, K_TICKS, 4, **k))
    # a history without any cue: the decision step is the end of the pre-roll
    add("vsearch", "search", "002_B_benign_keep_best", "PASS", "keep", {}, dict(sp, v=20.0), "B_benign",
        kent_constraints("PASS"), ego_csv(KENT_HEAD, ["rear"], K_TICKS, None, **k), uid="B_benign")
    # ends in the pre-roll (three ticks, all before sim_time 0)
    add("vsearch", "search", "003_B_benign_brake_best", "FAIL", "brake", tp, dict(sp, v=20.0), "B_benign",
        kent_constraints("FAIL", clearance=-0.3, terminal=None), ego_csv(KENT_HEAD, ["rear"], 3, None, **k),
        uid="B_benign")
    return out


def build_rcx_fixture(root):
    """A tiny fake hand-off root (`results_search/` under `root`, a pathlib.Path). Returns that root.

    RC01 (Victor's engine, history h01: three policies, a later-cueing run, a seeds repeat; h02: a superseded run and
    an INVALID re-run; h03: one run without a cue) and RC10 (Kent's engine: source history A_p_benign in two hidden
    worlds and, with a rear car, in batch vsearch_rear; a shifted-start repeat; history B_benign without a cue, with a
    run that ends in the pre-roll). One RC01 run has plain (not gzipped) tables. rc02/members.json names two RC01
    runs."""
    root = root / "results_search"
    (root / "summary").mkdir(parents=True)
    rows = []
    for rc, batch, role, current, rid, summary, ego, dec, plain in _rc01_runs() + _rc10_runs():
        d = _run_folder(root, rc, batch, rid, summary, ego, dec, plain)
        scene = summary["scene"]
        rows.append({"case": rc, "batch": batch, "role": role, "current": str(current), "run_id": rid,
                     "scene": summary["scene_name"], "uid": scene["uid"] or "", "site": scene["site"] or "",
                     "split": scene["split"] or "", "history_id": scene["history_id"],
                     "hidden_world": json.dumps(scene["hidden_world"]) if scene["hidden_world"] else "",
                     "family": summary["family"], "kind": summary["candidate_kind"], "label": summary["label"],
                     "reason": summary["reason"], "constraints_pass": str(summary["constraints_pass"]),
                     "history_s": summary["history_s"], "short_history": str(summary["short_history"]),
                     "pass_rule_id": summary["pass_rule_id"], "margin_r": "", "scene_seed": "7",
                     "evidence_dir": "results_search/" + d.relative_to(root).as_posix()})
    with open(root / "summary" / "carla_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_HEAD)
        w.writeheader()
        w.writerows(rows)
    (root / "rc02").mkdir()
    (root / "rc02" / "members.json").write_text(json.dumps({
        "definition": "RC02: rc01 scenes where nothing passes", "rule": "no policy passes",
        "scenes": [{"scene": {"gap": 20.0}, "runs": [
            {"run_id": "001_g20_brake_boundary", "dir": "results_search/rc01/carla/baseline/runs/001_g20_brake_boundary",
             "label": "FAIL"},
            {"run_id": "000_g15_brake_best", "dir": "results_search/rc01/carla/old_batch/runs/000_g15_brake_best",
             "label": "FAIL"}]}]}))
    return root
