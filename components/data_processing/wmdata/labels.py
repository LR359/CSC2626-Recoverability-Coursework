"""Scene labels from run labels (spec: "Two label levels")."""


def _scene_label(used):
    """A policy passes the scene when it has a run in every world of the scene and all its runs are PASS."""
    worlds = {r["world"] for r in used}
    by_policy, worlds_of = {}, {}
    for r in used:
        by_policy.setdefault(r["policy_name"], []).append(r["label"])
        worlds_of.setdefault(r["policy_name"], set()).add(r["world"])
    passing = sorted(p for p, ls in by_policy.items() if all(x == "PASS" for x in ls) and worlds_of[p] == worlds)
    if passing:
        return "RECOVERABLE", passing
    if by_policy and all("FAIL" in ls for ls in by_policy.values()):
        return "UNRECOVERABLE_IN_LIBRARY", passing
    return "UNRESOLVED", passing


def scene_rows(runs, notes=None):
    """One scene row per scene_id. Superseded runs are ignored unless every run of the scene is superseded."""
    notes = notes or {}
    scenes = {}
    for r in runs:
        scenes.setdefault(r["scene_id"], []).append(r)
    out = []
    for scene_id, rs in scenes.items():
        current = [r for r in rs if not r["superseded"]]
        used = current or rs
        label, passing = _scene_label(used)
        first = used[0]
        out.append({
            "scene_id": scene_id, "source": first["source"], "case": first["case"], "scenario": first["scenario"],
            "theta_s": first["theta_s"], "town": first["town"],
            "worlds": sorted({r["world"] for r in used}),
            "policies": sorted({r["policy_name"] for r in used}),
            "policies_passing": passing, "scene_label": label, "evidence_class": None,
            "n_runs": len(used), "n_invalid": sum(r["label"] == "INVALID" for r in used),
            "split": first["split"], "split_group": first["split_group"],
            "in_default_set": bool(current), "label_notes": list(notes.get(scene_id, [])),
        })
    return out
