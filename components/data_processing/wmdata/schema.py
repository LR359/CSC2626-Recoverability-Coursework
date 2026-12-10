"""Field names, label strings and row checks. Specs: docs/design/specs/2026-11-14-wm-dataset-design.md (v1) and
docs/design/specs/2026-11-15-wm-dataset-v2-design.md (the v2 run fields and the profile rows; amendment (i) adds
the v2.1 fields; amendment (k) the v3 fields)."""
import re

RUN_FIELDS = (
    "run_id", "source", "case", "scene_id", "scenario", "theta_s", "world", "town", "policy_family", "policy_name",
    "policy_kind", "theta_p", "label", "fail_reason", "contact", "margin_norm", "terminal_ok", "in_noise_band",
    "min_clearance_m", "metrics", "surrogate", "commands", "superseded", "in_default_set", "has_telemetry",
    "telemetry_file", "telemetry_key", "n_steps", "dt_s", "cue_step", "split", "split_group", "provenance",
    # v2
    "base_scenario", "split_strict", "policy_descriptor", "margin_signed", "constraint_margins", "validity", "checks",
    "has_sequence", "sequence_file", "sequence_key", "decision_step", "history_id",
    # v2.1 (spec amendment (i))
    "limiting_constraint", "history_s", "short_history", "actor_free_excluded", "actor_free_tracks",
    # v3 (spec amendment (k)), reference only
    "engine", "pass_rule_id", "role", "batch", "source_history_id", "hidden_world", "hidden_settings", "source_uid",
    "site", "source_split", "contact_detail", "first_violated_constraint", "derived_cases", "decision_step_source",
    "source_short_history",
)
PROFILE_FIELDS = (
    "history_id", "source", "case", "scene_id", "scene_ids", "hidden_params", "base_scenario", "worlds_compatible",
    "decision_time_s", "alignment", "history_ref", "entries", "n_supported", "n_refuted", "n_unresolved",
    "recoverable_in_library", "split", "split_strict", "history_s",
    # v3 (spec amendments (k) and (l)), reference only
    "source_history_id", "observed_group", "split_from",
)
ENTRY_FIELDS = ("policy_name", "policy_family", "policy_descriptor", "margins_by_world", "margin_robust", "status",
                "run_ids", "n_repeats", "worlds_missing", "margin_robust_complete")
ALIGNMENT_FIELDS = ("status", "max_abs_diff", "n_runs_compared", "n_runs_with_pending", "window_ticks",
                    "pending_count_differs", "repeats_max_abs_diff")
PROFILE_STATUSES = ("supported", "refuted", "unresolved")
ALIGNMENT_STATUSES = ("aligned", "misaligned", "unverified")  # spec amendment (k)
DECISION_STEP_SOURCES = ("cue", "act", "history", "preroll_end")  # spec amendments (k) scan result 3, and (m)
ENGINES = ("victor", "kent")
VALIDITY = ("valid", "invalid", "inconsistent")
SPLITS = ("train", "val", "test")
SCENE_FIELDS = (
    "scene_id", "source", "case", "scenario", "theta_s", "town", "worlds", "policies", "policies_passing",
    "scene_label", "evidence_class", "n_runs", "n_invalid", "split", "split_group", "in_default_set", "label_notes",
)
RUN_LABELS = ("PASS", "FAIL", "INVALID")
SCENE_LABELS = ("RECOVERABLE", "UNRECOVERABLE_IN_LIBRARY", "UNRESOLVED")
SOURCES = ("teammate_search", "fred_scenariorunner", "teammate_rcx")
NOISE_BAND = 0.03

_CASE_RE = re.compile(r"^RC\d\d$")
_NONE = type(None)
_NUM = (int, float)
# Allowed types per field; _NONE in the tuple means null is allowed. A bool never counts as a number.
_RUN_TYPES = {
    "run_id": (str,), "source": (str,), "case": (str,), "scene_id": (str,), "scenario": (str,), "theta_s": (dict,),
    "world": (str,), "town": (str, _NONE), "policy_family": (str,), "policy_name": (str,), "policy_kind": (str,),
    "theta_p": (dict,), "label": (str,), "fail_reason": (str, _NONE), "contact": (bool, _NONE),
    "margin_norm": _NUM + (_NONE,), "terminal_ok": (bool, _NONE), "in_noise_band": (bool, _NONE),
    "min_clearance_m": _NUM + (_NONE,), "metrics": (dict,), "surrogate": (dict, _NONE),
    "commands": (list, _NONE), "superseded": (bool,), "in_default_set": (bool,), "has_telemetry": (bool,),
    "telemetry_file": (str, _NONE), "telemetry_key": (str, _NONE), "n_steps": _NUM + (_NONE,),
    "dt_s": _NUM + (_NONE,), "cue_step": _NUM + (_NONE,), "split": (str,), "split_group": (str,),
    "provenance": (dict,),
    "base_scenario": (str, _NONE), "split_strict": (str, _NONE), "policy_descriptor": (dict, _NONE),
    "margin_signed": _NUM + (_NONE,), "constraint_margins": (dict,), "validity": (str, _NONE), "checks": (list,),
    "has_sequence": (bool,), "sequence_file": (str, _NONE), "sequence_key": (str, _NONE),
    "decision_step": _NUM + (_NONE,), "history_id": (str, _NONE),
    "limiting_constraint": (str, _NONE), "history_s": _NUM + (_NONE,), "short_history": (bool, _NONE),
    "actor_free_excluded": (list, _NONE), "actor_free_tracks": (list, _NONE),
    "engine": (str, _NONE), "pass_rule_id": (str, _NONE), "role": (str, _NONE), "batch": (str, _NONE),
    "source_history_id": (str, _NONE), "hidden_world": (str, dict, _NONE), "hidden_settings": (list, _NONE),
    "source_uid": (str, _NONE), "site": (str, _NONE), "source_split": (str, _NONE), "contact_detail": (dict, _NONE),
    "first_violated_constraint": (dict, _NONE), "derived_cases": (list, _NONE), "decision_step_source": (str, _NONE),
    "source_short_history": (bool, _NONE),
}
_PROFILE_TYPES = {
    "history_id": (str,), "source": (str,), "case": (str,), "scene_id": (str,), "scene_ids": (list,),
    "hidden_params": (dict,), "base_scenario": (str,),
    "worlds_compatible": (list,), "decision_time_s": _NUM + (_NONE,), "alignment": (dict,),
    "history_ref": (str, _NONE), "entries": (list,), "n_supported": (int,), "n_refuted": (int,),
    "n_unresolved": (int,), "recoverable_in_library": (bool, _NONE), "split": (str,), "split_strict": (str,),
    "history_s": _NUM + (_NONE,),
    "source_history_id": (str, _NONE), "observed_group": (int, _NONE), "split_from": (str, _NONE),
}
_ENTRY_TYPES = {
    "policy_name": (str,), "policy_family": (str,), "policy_descriptor": (dict, _NONE), "margins_by_world": (dict,),
    "margin_robust": _NUM + (_NONE,), "status": (str,), "run_ids": (list,), "n_repeats": (int,),
    "worlds_missing": (list,), "margin_robust_complete": (bool,),
}
_ALIGNMENT_TYPES = {"status": (str,), "max_abs_diff": (dict,), "n_runs_compared": (int,), "n_runs_with_pending": (int,),
                    "window_ticks": (int, _NONE), "pending_count_differs": (bool, _NONE),
                    "repeats_max_abs_diff": (dict, _NONE)}
_SCENE_TYPES = {
    "scene_id": (str,), "source": (str,), "case": (str,), "scenario": (str,), "theta_s": (dict,),
    "town": (str, _NONE), "worlds": (list,), "policies": (list,), "policies_passing": (list,),
    "scene_label": (str,), "evidence_class": (str, _NONE), "n_runs": (int,), "n_invalid": (int,), "split": (str,),
    "split_group": (str,), "in_default_set": (bool,), "label_notes": (list,),
}


def make_run(**fields):
    """Build a full run row. An unknown field or label raises ValueError; `in_default_set` is always computed."""
    unknown = sorted(set(fields) - set(RUN_FIELDS))
    if unknown:
        raise ValueError(f"unknown run field(s): {unknown}")
    if "label" in fields and fields["label"] not in RUN_LABELS:
        raise ValueError(f"label {fields['label']!r} not in {RUN_LABELS}")
    row = {k: fields.get(k) for k in RUN_FIELDS}
    row["superseded"] = bool(fields.get("superseded", False))
    row["has_telemetry"] = bool(fields.get("has_telemetry", False))
    row["metrics"] = fields["metrics"] if fields.get("metrics") is not None else {}
    row["in_default_set"] = (not row["superseded"]) and row["label"] != "INVALID"
    row["constraint_margins"] = fields["constraint_margins"] if fields.get("constraint_margins") is not None else {}
    row["checks"] = fields["checks"] if fields.get("checks") is not None else []
    row["has_sequence"] = bool(fields.get("has_sequence", False))
    return row


def _type_problems(row, types, what):
    problems = []
    for k, allowed in types.items():
        if k not in row:
            problems.append(f"{what}: missing field {k}")
            continue
        v = row[k]
        names = [t.__name__ for t in allowed]
        if isinstance(v, bool) and bool not in allowed:
            problems.append(f"{what}: {k} is a bool, expected {names}")
        elif not isinstance(v, allowed):
            problems.append(f"{what}: {k} is {type(v).__name__}, expected {names}")
    for k in row:
        if k not in types:
            problems.append(f"{what}: unknown field {k}")
    return problems


def check_run(row):
    problems = _type_problems(row, _RUN_TYPES, "run")
    if isinstance(row.get("case"), str) and not _CASE_RE.match(row["case"]):
        problems.append(f"run: case {row['case']!r} does not match ^RC\\d\\d$")
    if row.get("label") not in RUN_LABELS:
        problems.append(f"run: label {row.get('label')!r} not in {RUN_LABELS}")
    if row.get("source") not in SOURCES:
        problems.append(f"run: source {row.get('source')!r} not in {SOURCES}")
    if isinstance(row.get("superseded"), bool):
        expected = (not row["superseded"]) and row.get("label") != "INVALID"
        if row.get("in_default_set") != expected:
            problems.append(f"run: in_default_set {row.get('in_default_set')!r} should be {expected}")
    if row.get("validity") is not None and row["validity"] not in VALIDITY:
        problems.append(f"run: validity {row['validity']!r} not in {VALIDITY}")
    if row.get("engine") is not None and row["engine"] not in ENGINES:
        problems.append(f"run: engine {row['engine']!r} not in {ENGINES}")
    if row.get("decision_step_source") is not None and row["decision_step_source"] not in DECISION_STEP_SOURCES:
        problems.append(f"run: decision_step_source {row['decision_step_source']!r} not in {DECISION_STEP_SOURCES}")
    if row.get("split_strict") is not None and row["split_strict"] not in SPLITS:
        problems.append(f"run: split_strict {row['split_strict']!r} not in {SPLITS}")
    if isinstance(row.get("policy_descriptor"), dict):
        problems += descriptor_problems(row["policy_descriptor"], "run: policy_descriptor")
    if isinstance(row.get("checks"), list) and not all(isinstance(c, str) for c in row["checks"]):
        problems.append("run: checks holds a non-string")
    return problems


def descriptor_problems(desc, what):
    """A descriptor is {"values": [float], "mask": [0 or 1]} of equal length, with 0.0 wherever the mask is 0."""
    values, mask = desc.get("values"), desc.get("mask")
    if set(desc) != {"values", "mask"} or not isinstance(values, list) or not isinstance(mask, list):
        return [f"{what}: expected {{'values': [...], 'mask': [...]}}"]
    problems = []
    if len(values) != len(mask):
        problems.append(f"{what}: {len(values)} values but {len(mask)} mask entries")
    if not all(isinstance(v, _NUM) and not isinstance(v, bool) for v in values):
        problems.append(f"{what}: a value is not a number")
    if not all(m in (0, 1) and not isinstance(m, bool) for m in mask):
        problems.append(f"{what}: a mask entry is not 0 or 1")
    elif any(m == 0 and v != 0 for v, m in zip(values, mask)):
        problems.append(f"{what}: a masked slot is not 0")
    return problems


def check_profile(row):
    """Problems of one profiles.jsonl row (v2 spec, "History alignment and recovery profiles")."""
    problems = _type_problems(row, _PROFILE_TYPES, "profile")
    if isinstance(row.get("case"), str) and not _CASE_RE.match(row["case"]):
        problems.append(f"profile: case {row['case']!r} does not match ^RC\\d\\d$")
    if row.get("source") not in SOURCES:
        problems.append(f"profile: source {row.get('source')!r} not in {SOURCES}")
    for k in ("split", "split_strict"):
        if row.get(k) not in SPLITS:
            problems.append(f"profile: {k} {row.get(k)!r} not in {SPLITS}")
    alignment = row.get("alignment")
    if isinstance(alignment, dict):
        problems += _type_problems(alignment, _ALIGNMENT_TYPES, "profile: alignment")
        if alignment.get("status") not in ALIGNMENT_STATUSES:
            problems.append(f"profile: alignment status {alignment.get('status')!r} not in {ALIGNMENT_STATUSES}")
    entries = row.get("entries") if isinstance(row.get("entries"), list) else []
    statuses = []
    for i, e in enumerate(entries):
        what = f"profile: entry {i}"
        if not isinstance(e, dict):
            problems.append(f"{what} is not an object")
            continue
        problems += _type_problems(e, _ENTRY_TYPES, what)
        if e.get("status") not in PROFILE_STATUSES:
            problems.append(f"{what}: status {e.get('status')!r} not in {PROFILE_STATUSES}")
        if isinstance(e.get("policy_descriptor"), dict):
            problems += descriptor_problems(e["policy_descriptor"], f"{what}: policy_descriptor")
        statuses.append(e.get("status"))
    for status in PROFILE_STATUSES:
        if row.get(f"n_{status}") != statuses.count(status):
            problems.append(f"profile: n_{status} {row.get(f'n_{status}')!r} but {statuses.count(status)} entries")
    if "supported" in statuses:
        recoverable = True
    elif statuses and all(s == "refuted" for s in statuses):
        recoverable = False
    else:
        recoverable = None
    if "recoverable_in_library" in row and row["recoverable_in_library"] is not recoverable:
        problems.append(f"profile: recoverable_in_library {row['recoverable_in_library']!r} should be {recoverable}")
    return problems


def check_scene(row):
    problems = _type_problems(row, _SCENE_TYPES, "scene")
    if isinstance(row.get("case"), str) and not _CASE_RE.match(row["case"]):
        problems.append(f"scene: case {row['case']!r} does not match ^RC\\d\\d$")
    if row.get("scene_label") not in SCENE_LABELS:
        problems.append(f"scene: scene_label {row.get('scene_label')!r} not in {SCENE_LABELS}")
    return problems
