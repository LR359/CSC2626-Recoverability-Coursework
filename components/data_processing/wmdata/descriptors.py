"""Policy descriptors: a fixed-length vector that tells the world model which candidate policy it is asked about.

Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Policy descriptor". `describe` returns
{"values": [...], "mask": [...]} over NAMES then a one-hot of the policy family; a slot the policy does not have is
masked (value 0.0, mask 0). Teammate braking levels are m/s^2, Fred braking levels are command fractions
(`brake_unit_is_fraction`). Fred slots come from the policy's own parameters (theta_p, then numbers in the policy
name) and the first recorded command only (see `_fred_slots`). teammate_rcx slots come from the searched theta_p and
the fixed `policy.*` values the amendment names (see `_rcx_slots`). `family_param_1..4` hold the family's other searched
parameters: the numeric theta_p keys no named slot reads and that are not scene constants, in sorted key order
(`family_param_names`). One policy has one descriptor in every world and repeat of a scene.
"""
import math
import re

SLOTS = ("t_intervene_s", "brake_1", "stage_1_s", "brake_2", "surge_accel", "lat_target_m", "lc_time_s",
         "trigger_ttc_s", "trigger_gap_m", "speed_target_mps")
N_FAMILY_PARAMS = 10  # spec amendment (k): Kent's options.watch_merge has 10 searched parameters and no named slot
FAMILY_PARAMS = tuple(f"family_param_{i}" for i in range(1, N_FAMILY_PARAMS + 1))
NAMES = SLOTS + FAMILY_PARAMS + ("brake_unit_is_fraction",)
NO_STAGE_S = 90.0  # the teammate source writes t1 = 99 for "the first braking level is held to the end"

# numeric theta_p keys that are scene constants, not policy parameters: kept in theta_p, never in the descriptor
SCENE_CONSTANTS = {
    "lane_w": "the lane width, m",
    "ped_r": "the pedestrian body radius the reachable set uses, m",
    "ego_half_w": "half the ego's width, m",
    "ego_half_l": "half the ego's length, m",
    "lane_half": "half the lane width, m",
    "prefix_s": "Fred: the scene's shared prefix before the decision, equal for every policy of the scene; "
                "t_intervene_s takes the first command's time",
}
# non-numeric theta_p keys; the policy family carries them
CATEGORICAL = {
    "mode": "teammate abort or commit; the family (abort, abort_surge, commit_surge) carries it",
    "blind": "Fred: what a branch policy does when the side is unobserved",
    "memory": "Fred: whether a branch policy remembers a side seen earlier",
}
# a commit policy never aborts or returns, so the abort settings summary.json records for it are not its parameters
COMMIT_UNUSED = ("t_ret", "ttc_abort", "gap_abort")
# Fred families whose lateral target is chosen from what they observe, so it differs between the worlds of a scene;
# their lat_target_m is masked (the realized side is in the action sequence, not in the policy's description)
REACTIVE_LATERAL = frozenset({
    "branch_current_frame_latched_lc", "branch_current_frame_only", "branch_or_assume_left_0.5",
    "shared_slowdown_then_branch", "side_memory", "side_memory_keep", "wait_observe_enter",
    "wait_brake_observe_enter",
})

_BRAKE_UNIT = ("m/s2 when brake_unit_is_fraction is 0 (teammate sources), a brake command fraction in [0, 1] when "
               "it is 1 (fred_scenariorunner)")
# spec amendment (i): {name: (meaning, unit)} of every slot of NAMES, from the rules below (feature_spec.json
# policy_descriptor_fields)
SLOT_DOCS = {
    "t_intervene_s": ("when the policy starts to act. Teammate sources: the delay d0 (profile policies) or the "
                      "reaction time t_react (teammate_rcx escape) after the decision point; fred_scenariorunner: the "
                      "N of an enter_at_<N>s name, else the time (decision_t) of the first recorded command", "s"),
    "brake_1": ("the first braking level (teammate: a1, a_max or a_react; teammate_rcx escape: a_brake; "
                "fred_scenariorunner: brake_frac, wait_brake_frac or trunk_brake, a number in the name, or 1.0 when "
                "the first command brakes)", _BRAKE_UNIT),
    "stage_1_s": ("how long the first braking level is held before the second (teammate: t1 below 90 s; "
                  "fred_scenariorunner: brake_<N>s_then_ in the name, assume_left_after or brake_s)", "s"),
    "brake_2": ("the second braking level; masked when the policy has no second stage (teammate: a2; "
                "fred_scenariorunner: branch_brake)", _BRAKE_UNIT),
    "surge_accel": ("the forward acceleration of a surge, when positive (teammate: a0 or surge_acc)", "m/s2"),
    "lat_target_m": ("the lateral target offset (teammate_rcx escape:lane_change: policy.esc_dir x policy.lane_w; "
                     "fred_scenariorunner: the first command's lat_target, masked for 0 and for the families that "
                     "choose the side from what they observe)", "m"),
    "lc_time_s": ("the duration of the lane change or of the return (teammate commit: t_lc; teammate abort: t_ret; "
                  "teammate_rcx escape: t_lc; fred_scenariorunner: lc_time or _lc<N> in the name)", "s"),
    "trigger_ttc_s": ("the time-to-collision that triggers the policy (teammate abort: ttc_abort; "
                      "fred_scenariorunner: back_t)", "s"),
    "trigger_gap_m": ("the gap that triggers the policy (teammate abort: gap_abort, zone or d_react; "
                      "fred_scenariorunner: front_m)", "m"),
    "speed_target_mps": ("a speed the policy aims at, which differs per family: a slow-down or target speed "
                         "(teammate: v_slow or v_target), or a speed floor (fred_scenariorunner: v_floor). On every "
                         "teammate_rcx run it equals the scene's ego speed (policy.v_target)", "m/s"),
    **{slot: (f"the family's searched parameter number {i} without a named slot: the theta_p key that "
              f"feature_spec.json family_param_names lists at position {i} for the run's family",
              "the unit of that theta_p key (per family)") for i, slot in enumerate(FAMILY_PARAMS, 1)},
    "brake_unit_is_fraction": ("1 when brake_1 and brake_2 are brake command fractions (fred_scenariorunner), 0 when "
                               "they are decelerations in m/s2 (teammate sources)", "0 or 1"),
}
FAMILY_ONE_HOT_DOC = ("family=<family>: a one-hot over feature_spec.json policy_descriptor.families, after the named "
                      "slots; 1 for the run's policy_family, else 0")

_NUMBER = r"(\d+(?:\.\d+)?)"
_ENTER_AT = re.compile(rf"^enter_at_{_NUMBER}s$")
_BRAKE_THEN = re.compile(rf"^brake_{_NUMBER}s_then_")
_LC = re.compile(rf"_lc{_NUMBER}(?:_|$)")
_BRAKE_FRAC = re.compile(rf"(?:^brake_in_grip_|_b){_NUMBER}$")


def families(runs):
    """The sorted distinct policy families; the order of the one-hot."""
    return sorted({r["policy_family"] for r in runs})


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


class _Reader:
    """Reads theta_p values and remembers which keys a named slot read."""

    def __init__(self, theta_p):
        self.tp = theta_p or {}
        self.used = set()

    def first(self, *keys):
        for k in keys:
            v = _num(self.tp.get(k))
            if v is not None:
                self.used.add(k)
                return v
        return None


def _positive(v):
    return v if v is not None and v > 0 else None


def _name_number(pattern, name):
    m = pattern.search(name)
    return float(m.group(1)) if m else None


def _teammate_slots(run):
    rd = _Reader(run.get("theta_p"))
    stage = rd.first("t1")
    stage = stage if stage is not None and stage < NO_STAGE_S else None
    brake_2 = rd.first("a2")  # read either way: with no second stage, a2 is a copy of a1 and is masked
    if rd.tp.get("mode") == "commit":
        rd.used.update(COMMIT_UNUSED)
        lc, ttc, gap = rd.first("t_lc"), None, None
    else:
        # an abort policy's searched duration is the return (t_ret); its fixed t_lc stays a family parameter
        lc, ttc, gap = rd.first("t_ret"), rd.first("ttc_abort"), rd.first("gap_abort", "zone", "d_react")
    out = {
        "t_intervene_s": rd.first("d0"),
        "brake_1": rd.first("a1", "a_max", "a_react"),
        "stage_1_s": stage,
        "brake_2": brake_2 if stage is not None else None,
        "surge_accel": _positive(rd.first("a0", "surge_acc")),
        "lc_time_s": lc,
        "trigger_ttc_s": ttc,
        "trigger_gap_m": gap,
        "speed_target_mps": rd.first("v_slow", "v_target"),
        "brake_unit_is_fraction": 0.0,
    }
    return out, rd.used


def _fred_slots(run):
    """Fred slots. Only the first recorded command (the decision itself) is read: a later command is the policy's
    reaction to what happened after the decision, and whether it was issued at all depends on how long the run
    lasted, so reading it would put the outcome into an input. Stage lengths therefore come from the policy's
    parameters or its name only."""
    rd = _Reader(run.get("theta_p"))
    name = run.get("policy_name") or ""
    t_intervene = _name_number(_ENTER_AT, name)
    commands = [c for c in (run.get("commands") or []) if isinstance(c, dict)]
    # when the name schedules the intervention, a run that ended before that time has no command at all, so the
    # commands are not read (enter_at_7s / enter_at_8s: 8 of 12 runs each)
    first = commands[0] if commands and t_intervene is None else None

    frac = rd.first("brake_frac", "wait_brake_frac", "trunk_brake")
    if frac is None:
        frac = _name_number(_BRAKE_FRAC, name)
    if frac is not None:
        brake_1 = _positive(frac)
    else:
        brake_1 = 1.0 if first is not None and first.get("long") == "brake" else None

    stage = _name_number(_BRAKE_THEN, name)
    if stage is None:
        stage = _positive(rd.first("assume_left_after", "brake_s"))
    # with no second stage, branch_brake is not a second braking level and stays a family parameter
    brake_2 = _positive(rd.first("branch_brake")) if stage is not None else None

    if t_intervene is None and first is not None:
        t_intervene = _num(first.get("decision_t"))
    lat = _num(first.get("lat_target")) if first is not None else None
    if run.get("policy_family") in REACTIVE_LATERAL:
        lat = None
    lc = rd.first("lc_time")
    if lc is None:
        lc = _name_number(_LC, name)
    out = {
        "t_intervene_s": t_intervene,
        "brake_1": brake_1,
        "stage_1_s": stage,
        "brake_2": brake_2,
        "surge_accel": None,
        "lat_target_m": lat if lat else None,  # 0.0 is "hold the current lane": no lateral target
        "lc_time_s": lc,
        "trigger_ttc_s": rd.first("back_t"),
        "trigger_gap_m": rd.first("front_m"),
        "speed_target_mps": rd.first("v_floor"),
        "brake_unit_is_fraction": 1.0,
    }
    return out, rd.used


TEAMMATE_RULE_POLICIES = ("lane_change_family", "pre_slow", "react_to_motion", "reachable_set_pedestrian")
KENT_PREFIX = "options."


def _rcx_slots(run):
    """teammate_rcx (spec "Amendment 2026-11-17", "Policy descriptor"; amendment (k)): values from theta_p (the searched
    parameters) and the fixed `policy.v_target`; escape:lane_change also takes its fixed `policy.esc_dir *
    policy.lane_w`. `profile_policy:*` and Victor's RC05 / RC13 policies (TEAMMATE_RULE_POLICIES) map as the old
    source's rule, whose theta_p held v_target. Kent's `options.*` policies have no named slot: their searched
    parameters fill the family slots."""
    m = run.get("metrics") or {}
    policy, _, family = run["policy_family"].partition(":")
    v_target = _num(m.get("policy.v_target"))
    if policy == "profile_policy":
        tp = dict(run.get("theta_p") or {})
        tp.setdefault("v_target", v_target)
        return _teammate_slots(dict(run, theta_p=tp))
    if policy in TEAMMATE_RULE_POLICIES:  # the same policies as the old source's RC05 / RC13, same parameter names
        tp = dict(run.get("theta_p") or {})
        if v_target is not None:
            tp.setdefault("v_target", v_target)
        return _teammate_slots(dict(run, theta_p=tp))
    if policy.startswith(KENT_PREFIX):  # Kent's engine: every searched parameter is a family parameter
        return {"brake_unit_is_fraction": 0.0}, set()
    if policy == "escape":
        rd = _Reader(run.get("theta_p"))
        lat = None
        if family == "lane_change":
            esc_dir, lane_w = _num(m.get("policy.esc_dir")), _num(m.get("policy.lane_w"))
            lat = esc_dir * lane_w if esc_dir is not None and lane_w is not None else None
        out = {
            "t_intervene_s": rd.first("t_react"),
            "brake_1": rd.first("a_brake"),
            "lat_target_m": lat,
            "lc_time_s": rd.first("t_lc"),
            "speed_target_mps": v_target,
            "brake_unit_is_fraction": 0.0,
        }
        return out, rd.used
    raise ValueError(f"no descriptor rules for teammate_rcx policy family {run['policy_family']!r}")


def _named(run):
    if run["source"] == "teammate_search":
        return _teammate_slots(run)
    if run["source"] == "teammate_rcx":
        return _rcx_slots(run)
    if run["source"] == "fred_scenariorunner":
        return _fred_slots(run)
    raise ValueError(f"no descriptor rules for source {run['source']!r}")


def family_param_keys(run):
    """The run's numeric theta_p keys that no named slot reads and that are not scene constants, sorted."""
    _, used = _named(run)
    tp = run.get("theta_p") or {}
    return sorted(k for k, v in tp.items() if _num(v) is not None and k not in used and k not in SCENE_CONSTANTS)


def family_param_names(runs):
    """{family: [theta_p key of family_param_1, family_param_2, ...]}: the union of family_param_keys over the
    family's runs, sorted. Raises ValueError when a family has more than N_FAMILY_PARAMS such keys."""
    out = {}
    for r in runs:
        out.setdefault(r["policy_family"], set()).update(family_param_keys(r))
    for fam, keys in out.items():
        if len(keys) > N_FAMILY_PARAMS:
            raise ValueError(f"family {fam!r} has {len(keys)} unslotted parameters {sorted(keys)}, "
                             f"more than {N_FAMILY_PARAMS}")
    return {fam: sorted(keys) for fam, keys in sorted(out.items())}


def slots(run, param_names):
    """{name: value or None (masked)} over NAMES for one run row. `param_names` is family_param_names(all runs)
    (required: the generic slots must be filled in one order for every run of a family)."""
    out, _ = _named(run)
    names = param_names.get(run["policy_family"], [])
    missing = sorted(set(family_param_keys(run)) - set(names))
    if missing:
        raise ValueError(f"{run['run_id']}: parameters {missing} are not in the family's parameter names")
    keys = names
    if len(keys) > N_FAMILY_PARAMS:
        raise ValueError(f"family {run['policy_family']!r} has more than {N_FAMILY_PARAMS} unslotted parameters {keys}")
    tp = run.get("theta_p") or {}
    for slot, k in zip(FAMILY_PARAMS, keys):
        out[slot] = _num(tp.get(k))
    return {n: out.get(n) for n in NAMES}


def describe(run, family_list, param_names):
    """{"values": [...], "mask": [...]} of length len(NAMES) + len(family_list); masked slots are 0.0 with mask 0,
    the family one-hot slots always have mask 1. A family missing from family_list raises ValueError.
    `param_names` is family_param_names(runs), so every run of a family fills the generic slots in the same order."""
    if run["policy_family"] not in family_list:
        raise ValueError(f"policy family {run['policy_family']!r} is not in the family list")
    values, mask = [], []
    for v in slots(run, param_names).values():
        values.append(float(v) if v is not None else 0.0)
        mask.append(1 if v is not None else 0)
    for f in family_list:
        values.append(1.0 if f == run["policy_family"] else 0.0)
        mask.append(1)
    return {"values": values, "mask": mask}


def unaccounted_keys(run):
    """theta_p keys that are neither read by a slot, nor a family parameter, nor a scene constant, nor categorical."""
    _, used = _named(run)
    accounted = used | set(family_param_keys(run)) | set(SCENE_CONSTANTS) | set(CATEGORICAL)
    return sorted(k for k, v in (run.get("theta_p") or {}).items() if k not in accounted and v is not None)
