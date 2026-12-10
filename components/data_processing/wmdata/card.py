"""The dataset card of v3 (docs/dataset/WM_DATASET_V3.md), generated from a built dataset folder.

Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Amendment 2026-11-22 (k)", "Validator, card, report":
a "Changes in v3" list, per-engine notes and loading examples that read the sharded sequence files. Every number is
read from the files; nothing here changes a row. `python -m wmdata.report <dataset> --out docs/dataset` writes it.
"""
import json
import os
import statistics

from . import margins, profiles, sequences

RCX, FRED, SEARCH = "teammate_rcx", "fred_scenariorunner", "teammate_search"
SOURCES = (RCX, FRED, SEARCH)
CARD_FILE = "WM_DATASET_V3.md"


# ---- helpers shared with the report ----

def n(x):
    """An integer with a thousands separator."""
    return f"{int(x):,}"


def pct(a, b):
    return "0%" if not b else f"{100.0 * a / b:.0f}%"


def table(header, rows, align=None):
    """A markdown table; `align` is a string of l/r per column (default: first left, others right if numeric)."""
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    if align is None:
        align = "l" + "".join("r" if rows and all(_numeric(r[i]) for r in rows) else "l"
                              for i in range(1, len(header)))
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _numeric(s):
    try:
        float(s.replace(",", "").rstrip("%"))
        return True
    except ValueError:
        return s == ""


def load(dataset):
    """Everything the two documents read: runs, profiles, scenes, feature spec, manifest, views and sizes."""
    from . import io as wio
    d = str(dataset)
    with open(os.path.join(d, "feature_spec.json"), encoding="utf-8") as f:
        spec = json.load(f)
    with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    sizes = {}
    for root, _, files in os.walk(d):
        top = os.path.relpath(root, d).replace(os.sep, "/").split("/")[0]
        sizes[top] = sizes.get(top, 0) + sum(os.path.getsize(os.path.join(root, x)) for x in files)
    return {"name": "data/" + os.path.basename(os.path.normpath(d)), "path": d, "runs": wio.load_runs(d),
            "profiles": wio.load_profiles(d), "scenes": wio.load_scenes(d), "spec": spec, "manifest": manifest,
            "views": wio.load_views(d), "size_mb": sum(sizes.values()) / 1e6,
            "sequences_mb": sizes.get("sequences", 0) / 1e6}


def cases_of(data, source):
    return sorted({r["case"] for r in data["runs"] if r["source"] == source})


def live(data, source=None, case=None):
    """Current runs (not superseded)."""
    return [r for r in data["runs"] if not r["superseded"] and (source is None or r["source"] == source)
            and (case is None or r["case"] == case)]


def engine_of_case(data, case):
    engines = sorted({r["engine"] for r in data["runs"] if r["source"] == RCX and r["case"] == case})
    return ", ".join(engines)


def history_seconds(runs):
    return [r["history_s"] for r in runs if r.get("history_s") is not None]


def median(xs):
    return statistics.median(xs) if xs else None


# ---- loading examples (run by tests/test_wmdata_report.py on a fixture build) ----

EXAMPLE_SAMPLE = '''import numpy as np

from wmdata import io

D = "data/wm_dataset_v3"
runs = [r for r in io.load_runs(D) if r["in_default_set"] and r["validity"] == "valid" and r["has_sequence"]]
train = [r for r in runs if r["split"] == "train" and r["decision_step"] is not None]

r = train[0]
seq = io.load_sequence(D, r)          # reads the run's shard: r["sequence_file"], key r["sequence_key"]
INPUTS = ("t", "ego", "actors_free", "actor_free_visible", "actor_free_new", "action", "valid",
          "policy_obs", "policy_obs_valid")
k = r["decision_step"]                # the decision point of the run's history
history = {name: seq[name][:k] for name in INPUTS}   # model input: what the ego observed and did
future = {name: seq[name][k:] for name in INPUTS}    # dynamics target: what happened next
policy = np.asarray(r["policy_descriptor"]["values"], dtype=np.float32)
margin = r["margin_signed"]           # run-level target: the margin in this run's own world

print(r["run_id"], r["engine"], "history", r["history_s"], "s, short:", r["short_history"])
print("history", history["ego"].shape, history["actors_free"].shape, history["policy_obs"].shape)
print("future", future["ego"].shape, "policy", policy.shape, "margin", round(margin, 3),
      "limited by", r["limiting_constraint"])
'''

EXAMPLE_SHARDS = '''import collections

import numpy as np

from wmdata import io

D = "data/wm_dataset_v3"
runs = [r for r in io.load_runs(D) if r["has_sequence"]]
by_file = collections.defaultdict(list)
for r in runs:
    by_file[r["sequence_file"]].append(r)
# one shard at a time: each holds at most 200 runs of one case, in run_id order
name, members = sorted(by_file.items())[0]
with np.load(f"{D}/{name}") as z:
    for r in members[:3]:
        ego = z[f"{r['sequence_key']}/ego"]
        print(name, r["run_id"], ego.shape)
print(len(by_file), "shards")
'''

EXAMPLE_PROFILE = '''from wmdata import io

D = "data/wm_dataset_v3"
profiles = io.load_profiles(D)
# the history with the most hidden worlds
p = max((p for p in profiles if p["source"] == "teammate_rcx"), key=lambda p: len(p["worlds_compatible"]))
print(p["history_id"], p["case"], p["worlds_compatible"], p["alignment"]["status"],
      "recoverable_in_library =", p["recoverable_in_library"])
for e in p["entries"]:
    m = e["margin_robust"]           # history-level target, with e["status"]
    shown = "null" if m is None else f"{m:+.3f}"
    # margin_robust_complete false: margin_robust is only an upper bound, so mask it out of a regression loss
    print(f"{e['policy_name']:34s} {e['status']:10s} margin_robust {shown:>7s}"
          f"  complete {e['margin_robust_complete']!s:5s}")
'''

EXAMPLES = (("training sample", EXAMPLE_SAMPLE), ("one shard at a time", EXAMPLE_SHARDS),
            ("recovery profile", EXAMPLE_PROFILE))


RELEASE_TAG = "wm-dataset-v3"  # the GitHub release that carries the sequence files
SEQUENCES_ZIP = "wm_dataset_v3_sequences.zip"

# ---- the card ----

CHANGES = (
    "**New delivery.** All 20 RCs in one run format (`rcx-run-1`) from the hand-off repository; the run list is its "
    "`summary/carla_runs.csv`. The old `teammate_search` source is no longer built (its cases were re-run).",
    "**17 cases with runs, two engines.** Victor's engine (RC01, RC03, RC04, RC05, RC06, RC09, RC13) and Kent's "
    "(RC07, RC08, RC10, RC11, RC12, RC14, RC15, RC16, RC18, RC19). RC02, RC17 and RC20 are views over other cases' "
    "runs (`views.json`).",
    "**Margins from each run's delivered constraint block** (R1): no per-case table, so a new case needs no code. "
    "Labels are never recomputed.",
    "**Histories from the delivered grouping, checked on the data.** A history is (case, `scene.history_id`, the "
    "observable keys that split it); its worlds are `scene.hidden_world`. Hidden worlds that look different before "
    "the decision point become separate histories (`#obs<k>`), and the alignment of each history is measured.",
    "**The decision point belongs to the history**: its smallest cue tick (or an earlier tick at which a policy "
    "already acts), else the end of the pre-roll (Kent's engine).",
    "**Splits by delivered history id**: every history cut from one `source_history_id` is in one split.",
    "**Units correction.** `ego_yaw_rel` and every `yaw_rel` are in degrees, positive = nose to the right. The v2 and "
    "v2.1 feature specs said rad; the values were degrees there too.",
    "**`accel_lat_f`** (0.2 s trailing mean, recorded by both engines) replaces `accel_lat` as the third EGO channel.",
    "**`policy_obs` / `policy_obs_valid`**: the observation the policy itself was given (`obs_*` columns), a model "
    "input; Kent's engine reports background traffic only there. Its copies of the clock, the frame number and the "
    "absolute road position are left out (`policy_obs_excluded`).",
    "**Sharded sequence files** of at most 200 runs (`sequences/teammate_rcx__<CASE>__<NNN>.npz`) with the role-free "
    "arrays only; no named actor arrays.",
    "**No audit arrays** (`telemetry/teammate_rcx__<CASE>.npz` is gone): the raw tables are public in the delivery "
    "repository; `provenance.run_dir` and `manifest.inputs_commit` locate them.",
)

FILES = (
    ("`runs.jsonl.gz`", "gzipped JSON lines (`io.load_runs`): one row per run of every source (superseded and INVALID runs included)"),
    ("`scenes.jsonl`", "one row per scene"),
    ("`profiles.jsonl`", "one recovery profile per history (current runs only)"),
    ("`sequences/teammate_rcx__<CASE>__<NNN>.npz`", "model-ready arrays, key `<run_id>/<array>`, at most 200 runs per "
                                                   "file"),
    ("`feature_spec.json`", "unit and role of every array and field, policy_obs columns, engine notes, hidden "
                            "settings per case"),
    ("`views.json`", "the derived cases RC02, RC17, RC20 as delivered, with our run_ids"),
    ("`telemetry_meta.json`", "the v1 channels of the other sources"),
    ("`manifest.json`", "version, build, inputs (`inputs_commit`), counts, sequence errors, loader reports"),
)


def _sources_table(data):
    rows = []
    for s in SOURCES:
        rs = [r for r in data["runs"] if r["source"] == s]
        if not rs:
            continue
        cur = [r for r in rs if not r["superseded"]]
        rows.append([f"`{s}`", len(cases_of(data, s)), n(len(rs)),
                     n(len(cur)), n(sum(r["in_default_set"] for r in rs)), n(sum(r["has_sequence"] for r in rs))])
    return table(["source", "cases", "runs", "current", "default set", "with a sequence"], rows)


def _arrays_table(spec):
    rows = []
    for name, a in spec["arrays"].items():
        unit = a.get("unit")
        unit = ", ".join(unit) if isinstance(unit, list) else unit
        rows.append([f"`{name}`", f"`{a.get('shape')}`", unit, a["role"]])
    return table(["array", "shape", "unit", "role"], rows, "llll")


def _engine_table(data):
    rows = []
    notes = data["spec"].get("engine_notes", {})
    for eng in ("victor", "kent"):
        rs = [r for r in data["runs"] if r["source"] == RCX and r["engine"] == eng]
        if not rs:
            continue
        cases = sorted({r["case"] for r in rs})
        note = notes.get(eng, {})
        rows.append([eng, ", ".join(cases), n(len(rs)), note.get("pass_rule_id"), note.get("action"),
                     note.get("decisions"), note.get("sim_time")])
    return table(["engine", "cases", "runs", "pass rule", "action", "decisions.jsonl", "sim_time"], rows, "lllllll")


def _decision_table(data):
    rows = []
    for case in cases_of(data, RCX):
        rs = [r for r in live(data, RCX, case) if r["label"] != "INVALID"]
        src = {}
        for r in rs:
            src[r["decision_step_source"]] = src.get(r["decision_step_source"], 0) + 1
        ended = sum(profiles.ENDED in r["checks"] for r in rs)
        rows.append([case, n(src.get("cue", 0)), n(src.get("act", 0)), n(src.get("history", 0)),
                     n(src.get("preroll_end", 0)), n(src.get(None, 0)), n(ended)])
    return table(["case", "own cue", "own first policy tick", "another run's", "pre-roll end", "none",
                  "ended before the decision"], rows)


def card_markdown(data):
    m, spec = data["manifest"], data["spec"]
    rcx_runs = [r for r in data["runs"] if r["source"] == RCX]
    rcx_live = [r for r in rcx_runs if not r["superseded"] and r["label"] != "INVALID"]
    band = (m.get("reports", {}).get(RCX, {}) or {}).get("kent_band_fails", {})
    hist = history_seconds([r for r in rcx_live if r["has_sequence"]])
    L = []
    a = L.append
    a(f"# World-model dataset v3 (`{data['name']}`)")
    a("")
    a(f"Version `{m['dataset_version']}`, built {m['built_utc']} from code `{m['code_version']}`; delivery commit "
      f"`{m.get('inputs_commit')}`. Generated by `python -m wmdata.report {data['name']} --out docs/dataset` from the "
      "built files; do not edit by hand. Spec: `docs/design/specs/2026-11-15-wm-dataset-v2-design.md`, "
      "amendment (k) and its scan results.")
    a("")
    a(f"Size: {data['size_mb']:.0f} MB, of which {data['sequences_mb']:.0f} MB are the sequence files.")
    a("")
    a("## Changes in v3")
    a("")
    L.extend(f"- {c}" for c in CHANGES)
    a("")
    a("## Files")
    a("")
    a(table(["file", "content"], [list(x) for x in FILES], "ll"))
    a("")
    a("**The sequence files are not in the repository** (their size is given above). Get them one of two ways:")
    a("")
    a(f"- Download `{SEQUENCES_ZIP}` from the GitHub release `{RELEASE_TAG}` of this repository and extract it into "
      "`data/wm_dataset_v3/`, so that the files sit in `data/wm_dataset_v3/sequences/`. With the GitHub CLI: "
      f"`gh release download {RELEASE_TAG} -p {SEQUENCES_ZIP}`.")
    a("- Or build them: clone the hand-off repository at the commit in `manifest.json` (`inputs_commit`) and run "
      "`python -m wmdata.build --rcx-root <clone>/results_search --fred-root mining/results/carla_scenariorunner "
      "--out data/wm_dataset_v3` (about 15 minutes, under 1 GB of memory).")
    a("")
    a("Every other file is in the repository, and the run rows, profiles and labels can be read without the "
      "sequence files.")
    a("")
    a("## Sources")
    a("")
    a(_sources_table(data))
    a("")
    a("## The two engines")
    a("")
    a(_engine_table(data))
    a("")
    a(f"`pass_rule_id` says which threshold convention a run's own label uses; the margin uses each run's own "
      f"`required`, so its sign agrees with the label. {n(sum(band.values()))} `kent-v1` FAIL runs fail only inside "
      f"the 0.05 band above a reserve (they would pass a rule without it): "
      + ", ".join(f"{c} {n(v)}" for c, v in band.items()) + ". Treat `pass_rule_id` (or `engine`) as a categorical "
      "feature or train one engine at a time. Kent's `scene.split` is kept as `source_split` only; `split` is ours.")
    a("")
    a("## Model inputs")
    a("")
    a(_arrays_table(spec))
    a("")
    a(f"- {spec['units_note']}.")
    a(f"- `policy_obs` columns are fixed per case (`feature_spec.json` `policy_obs_columns`): "
      + ", ".join(f"{c} {len(v)}" for c, v in spec.get("policy_obs_columns", {}).items()) + ".")
    a(f"- {spec['cue_note']}.")
    a(f"- The role-free slots: K = {sequences.K_FREE}, an actor keeps its slot {sequences.RELEASE_S} s after it was "
      f"last visible; {n(sum(len(r['actor_free_excluded'] or []) for r in rcx_runs))} actors were left out "
      f"(`actor_free_excluded`). `actor_free_tracks` names the source actor of every track; at build time the "
      "role-free arrays were checked cell by cell against each run's own `seen_*` columns.")
    a("- Everything in `ground_truth.csv`, `decisions.jsonl`, `theta_s`, `hidden_world`, `hidden_settings` and "
      "every `surrogate` field is reference only, never an input.")
    a("")
    a("## Histories, worlds and the decision point")
    a("")
    with_profile = {p["history_id"] for p in data["profiles"] if p["source"] == RCX}
    on_runs = {r["history_id"] for r in data["runs"] if r["source"] == RCX and r.get("history_id")}
    a(f"{n(len(with_profile))} `teammate_rcx` histories have a profile; {n(len(on_runs - with_profile))} more hold "
      "only runs that ended before the decision point and have none. A history is "
      "(case, the delivered `scene.history_id`, the values of the `scenario_params` keys that split that id: not "
      "hidden, not `seed`, more than one value among its current valid runs); `source_history_id` keeps the "
      "delivered id. `feature_spec.json` `hidden_params` lists per case the declared hidden settings, the keys that "
      "split a source id (`split_keys`) and the keys that vary inside a history. Whether the variants of one source "
      "id look the same before the decision point is not measured in v3.")
    a("")
    obs = {c: h["observable_before_decision"] for c, h in sorted(data["spec"].get("hidden_params", {}).items())
           if (h.get("observable_before_decision") or {}).get("histories_split")}
    a("**Hidden worlds that are visible before the decision point are separate histories.** The delivery declares "
      "which scene settings are hidden, but some of them change what the ego sees before the decision point. In "
      "RC14 the setting `bike_fast` changes where the motorbike is and whether it is visible 1.4 s before the "
      "decision; in RC12 a world with another `intrude` / `psi_rest` already shows the victim turning at the last "
      "tick before the cue. A world the history tells apart is not a compatible hidden world, so the hidden worlds "
      "of each history are grouped by their pre-decision windows (the alignment tolerances), and a history with more "
      "than one group becomes one history per group, `<history_id>#obs<k>`. The profile carries `observed_group` "
      "(k) and `split_from` (the id before the split); both are null when the history was not split. Histories "
      "split, per case: "
      + ("; ".join(f"{c} {n(o['histories_split'])} into {n(o['histories_after_split'])}" for c, o in obs.items())
         or "none") + ". The decision step is not recomputed after a split.")
    a("")
    a("The decision step of every run of a history is the smallest cue tick among its current valid runs (a policy "
      "that triggers later is a policy with a delay), or an earlier tick at which one of them already leaves the "
      "pre-decision phases (`follow`, `prefix`, `before_trigger`): 13 RC13 runs start to yield 3 to 4 ticks before "
      "the cue; when none has a cue, the end of the pre-roll (first tick with "
      "`sim_time` >= 0) in Kent's engine, and no decision point in Victor's. A run whose table ends before that tick "
      "gets the check `ended_before_decision`, validity `invalid`, no sequence, and stays out of its profile. "
      "Current valid runs by `decision_step_source`:")
    a("")
    a(_decision_table(data))
    a("")
    a("Each history's runs are compared with its reference run over the pre-decision window (0.3 m/s, 0.5 m, 0.05 "
      "command units, equal visibility and pending commands): `aligned`, `misaligned` (kept and flagged, not "
      "regrouped) or `unverified`. Repeats (role `seeds`; Kent's shifted starts) merge with their base run as repeats "
      "and are compared separately (`repeats_max_abs_diff`), because a 0.6 m shift exceeds the position tolerance by "
      "design.")
    a("")
    short = sum(h < sequences.MIN_HISTORY_S for h in hist)
    a(f"History length: median {median(hist) or 0:.2f} s over {n(len(hist))} runs with a decision point; "
      f"{n(short)} are below {sequences.MIN_HISTORY_S} s (`short_history`, Yige's preferred minimum). The delivery's "
      "own flag (3.0 s) is kept as `source_short_history`; which minimum the model needs is open.")
    a("")
    a("## Targets")
    a("")
    a("- `margin_signed` (run): from `constraint_margins`, one entry per delivered constraint. Numeric: slack "
      "`measured - required` (`>=`) or `required - measured` (`<=`), divided by 5.0 for m, by `required` for m/s2, "
      "kept for a fraction of the budget; yes/no entries carry `value`. -1.0 when a yes/no entry failed (a contact "
      f"is one), else the smallest numeric margin clipped to [-1, 1]; null on INVALID. Clip floor "
      f"{margins.FAILED_END_MARGIN}.")
    a("- `limiting_constraint`, `terminal_ok`, `contact`, `min_clearance_m` (kent-v1: plus the 0.5 m reserve).")
    a(f"- Per history (`profiles.jsonl`): each policy's `margins_by_world`, `margin_robust`, `status` (noise band "
      f"{profiles.BAND}) and `margin_robust_complete` (mask for a regression on `margin_robust`).")
    a("")
    a("## Splits")
    a("")
    a("`split` is assigned per delivered history id within each case: every history cut from one "
      "`source_history_id` (its worlds and repeats, RC19's look-alike variants, the `#obs` groups) is in one split. "
      "RC19's histories are look-alikes of RC03, RC07 and RC10 scenes; agreement of their split with those cases' "
      "splits is not enforced, so check it before training on several cases together. "
      "`split_strict` per base scenario, which for `teammate_rcx` is the whole case. Splits belong to one build.")
    a("")
    a("## Derived cases")
    a("")
    a(table(["case", "rule", "member runs"],
            [[c, str(v.get("rule", "")), n(len(v.get("run_ids", [])))] for c, v in sorted(data["views"].items())],
            "llr"))
    a("")
    a("The delivery wrote these views before its longer pre-roll batches, so some members are superseded runs "
      "(no history, no sequence): "
      + ", ".join(f"{c} {n(len(v.get('superseded_run_ids', [])))} of {n(len(v.get('run_ids', [])))}"
                  for c, v in sorted(data["views"].items())) + " (`superseded_run_ids`).")
    a("")
    a("## Known limits")
    a("")
    mis = [p for p in data["profiles"] if p["source"] == RCX and p["alignment"]["status"] == "misaligned"]
    for line in (
        f"**{n(len(mis))} histories are `misaligned`** after the split of visible hidden worlds. Most differ only in "
        "the pre-cue controls or speed: Kent's lane-keeping steer varies by about 0.1 between runs of one world "
        "(tolerance 0.05) and the speed by up to 0.5 m/s (tolerance 0.3). They are kept and flagged; filter on "
        "`alignment.status` for a strict set.",
        "**The RC12 world groups are a close call.** Their worlds differ at one tick, the last before the cue, by a "
        "median 0.307 m/s in `rel_vt` against a tolerance of 0.3. RC14's groups differ by about 30 m and by whether "
        "the motorbike is visible.",
        f"**History length.** The world-model owner asked for {sequences.MIN_HISTORY_S} s before the decision point. "
        "Victor's cases have it; most of Kent's have 3 to 4.5 s and RC15 about 2 s (`history_s`, `short_history`). "
        "Whether 3 s is enough is an open question for the world-model owner.",
        "**Two pass rules.** `victor-v1` needs 0.5 m of clearance, `kent-v1` 0.55 m. Labels follow each run's own "
        "rule (`pass_rule_id`); the coverage report counts the `kent-v1` FAIL runs that fail only inside that band.",
        "**Runs that end in the pre-roll** (check `ended_before_decision`) are labelled FAIL by the delivery but say "
        "nothing about a policy; they are `invalid` here.",
        "**RC19 imitates scenes of other cases** (RC03, RC07, RC10). Its split is not tied to theirs.",
        "**Label balance differs a lot per case**, and Victor's cases have few scenes: split by history, as `split` "
        "does, not by run.",
    ):
        a(f"- {line}")
    a("")
    a("## Loading examples")
    a("")
    for title, code in EXAMPLES:
        a(f"**{title}**")
        a("")
        a("```python")
        a(code.rstrip("\n"))
        a("```")
        a("")
    return "\n".join(L)
