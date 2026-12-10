"""The coverage and quality report of v3 (docs/dataset/WM_COVERAGE_REPORT_V3.md) and the card (WM_DATASET_V3.md).

Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Amendment 2026-11-22 (k)", "Validator, card,
report": per case runs, histories, worlds, statuses, alignment, history length and engine. Every number is read from
the built files.

python -m wmdata.report data/wm_dataset_v3 --out docs/dataset
"""
import argparse
import os

from . import card, profiles, sequences
from .card import RCX, cases_of, live, median, n, table

REPORT_FILE = "WM_COVERAGE_REPORT_V3.md"
STATUSES = ("supported", "refuted", "unresolved")
ALIGNMENTS = ("aligned", "misaligned", "unverified")


def case_rows(data):
    """One dict per teammate_rcx case with the numbers of the report's main table."""
    out = []
    for case in cases_of(data, RCX):
        rs = [r for r in data["runs"] if r["source"] == RCX and r["case"] == case]
        cur = [r for r in rs if not r["superseded"]]
        valid = [r for r in cur if r["label"] != "INVALID"]
        ps = [p for p in data["profiles"] if p["source"] == RCX and p["case"] == case]
        entries = [e for p in ps for e in p["entries"]]
        hist = card.history_seconds([r for r in valid if r["has_sequence"]])
        src = {}
        for r in valid:
            src[r["decision_step_source"]] = src.get(r["decision_step_source"], 0) + 1
        out.append({
            "case": case, "engine": card.engine_of_case(data, case), "runs": len(rs), "current": len(cur),
            "current_valid": len(valid), "with_sequence": sum(r["has_sequence"] for r in rs),
            "histories": len(ps), "worlds": len({w for p in ps for w in p["worlds_compatible"]}),
            "multi_world_histories": sum(len(p["worlds_compatible"]) > 1 for p in ps),
            "entries": {s: sum(e["status"] == s for e in entries) for s in STATUSES},
            "alignment": {s: sum(p["alignment"]["status"] == s for p in ps) for s in ALIGNMENTS},
            "recoverable": {k: sum(p["recoverable_in_library"] is v for p in ps)
                            for k, v in (("true", True), ("false", False), ("null", None))},
            "history_median_s": median(hist), "short_history": sum(h < sequences.MIN_HISTORY_S for h in hist),
            "decision_step_source": src,
            "ended_before_decision": sum(profiles.ENDED in r["checks"] for r in valid),
            "excluded_actors": sum(len(r["actor_free_excluded"] or []) for r in rs),
            "validity": {v: sum(r["validity"] == v for r in valid) for v in ("valid", "invalid", "inconsistent")},
            "superseded": sum(r["superseded"] for r in rs), "invalid_label": sum(r["label"] == "INVALID" for r in rs),
        })
    return out


def _fmt_s(x):
    return "" if x is None else f"{x:.2f}"


def report_markdown(data):
    m = data["manifest"]
    rows = case_rows(data)
    rep = (m.get("reports", {}) or {}).get(RCX, {}) or {}
    L = []
    a = L.append
    a(f"# Coverage and quality report, dataset v3 (`{data['name']}`)")
    a("")
    a(f"Version `{m['dataset_version']}`, built {m['built_utc']} from code `{m['code_version']}`, delivery commit "
      f"`{m.get('inputs_commit')}`. Generated from the built files by `python -m wmdata.report`; do not edit by hand. "
      f"The card is `docs/dataset/{card.CARD_FILE}`.")
    a("")
    a("## 1. What was read")
    a("")
    a(f"- `teammate_rcx`: {n(rep.get('rows_read', 0))} index rows; {n(rep.get('no_summary', 0))} without a "
      f"summary.json; {n(rep.get('unindexed_summaries', 0))} summary.json files that no index row names.")
    fred = [r for r in data["runs"] if r["source"] == card.FRED]
    if fred:
        a(f"- `fred_scenariorunner`: {n(len(fred))} runs ({n(sum(not r['superseded'] for r in fred))} current), "
          "unchanged from v2.")
    a(f"- Sequence errors (a missing or NaN model-input column; the run keeps its row): "
      f"{n(len(m.get('sequence_errors', {})))}.")
    a("")
    a("## 2. Runs per case")
    a("")
    a(table(["case", "engine", "runs", "superseded", "INVALID", "current valid", "with a sequence", "valid",
             "invalid", "inconsistent"],
            [[x["case"], x["engine"], n(x["runs"]), n(x["superseded"]), n(x["invalid_label"]),
              n(x["current_valid"]), n(x["with_sequence"]), n(x["validity"]["valid"]), n(x["validity"]["invalid"]),
              n(x["validity"]["inconsistent"])] for x in rows]))
    a("")
    checks = {}
    for r in data["runs"]:
        if r["source"] == RCX:
            for c in r["checks"]:
                checks[c] = checks.get(c, 0) + 1
    a("Failed checks over all `teammate_rcx` runs: " + (", ".join(f"`{k}` {n(v)}" for k, v in sorted(checks.items()))
                                                        or "none") + ".")
    a("")
    a("## 3. Histories, worlds and recovery profiles")
    a("")
    a(table(["case", "histories", "with >1 world", "worlds", "supported", "refuted", "unresolved",
             "recoverable true", "false", "null"],
            [[x["case"], n(x["histories"]), n(x["multi_world_histories"]), n(x["worlds"])]
             + [n(x["entries"][s]) for s in STATUSES]
             + [n(x["recoverable"][k]) for k in ("true", "false", "null")] for x in rows]))
    a("")
    split = data["spec"].get("hidden_params", {})
    keys = [(c, h.get("split_keys", {})) for c, h in sorted(split.items()) if h.get("split_keys")]
    a("Keys that split a delivered `history_id` (number of source ids split): "
      + ("; ".join(f"{c}: " + ", ".join(f"`{k}` {v}" for k, v in ks.items()) for c, ks in keys) or "none") + ".")
    a("")
    obs = [(c, h["observable_before_decision"]) for c, h in sorted(split.items())
           if (h.get("observable_before_decision") or {}).get("histories_split")]
    a("### Hidden worlds that are visible before the decision point")
    a("")
    a("A history whose hidden worlds look different in the pre-decision window is split into one history per group "
      "of worlds that look the same (spec amendment (l)). `settings` counts, per declared hidden setting, the split "
      "histories in which its value differs between two groups; settings that change together are all counted, so "
      "it shows which settings travel with a visible difference, not which one causes it.")
    a("")
    a(table(["case", "histories split", "histories after the split", "settings that differ between groups"],
            [[c, n(o["histories_split"]), n(o["histories_after_split"]),
              ", ".join(f"`{k}` {v}" for k, v in o["settings"].items()) or "-"] for c, o in obs])
      if obs else "No history was split.")
    a("")
    a("## 4. Alignment of the histories")
    a("")
    a(table(["case", "aligned", "misaligned", "unverified"],
            [[x["case"]] + [n(x["alignment"][s]) for s in ALIGNMENTS] for x in rows]))
    a("")
    mis = [p for p in data["profiles"] if p["source"] == RCX and p["alignment"]["status"] == "misaligned"]
    worst = {}
    for p in mis:
        for q, v in p["alignment"]["max_abs_diff"].items():
            if v is not None and v > profiles.QUANTITY_TOL.get(q, float("inf")):
                worst[q] = worst.get(q, 0) + 1
    a(f"{n(len(mis))} histories are still misaligned after that split; they are kept and flagged. Quantities beyond their tolerance, "
      "by number of misaligned histories: " + (", ".join(f"`{q}` {n(v)}" for q, v in sorted(worst.items()))
                                               or "none") + ".")
    a("")
    reps = [p for p in data["profiles"] if p["source"] == RCX and p["alignment"].get("repeats_max_abs_diff")]
    a(f"{n(len(reps))} histories have repeats compared separately (`repeats_max_abs_diff`).")
    a("")
    a("## 5. Decision point and history length")
    a("")
    a(table(["case", "own cue", "own first policy tick", "another run's", "pre-roll end", "none", "ended before",
             "median history s",
             f"< {sequences.MIN_HISTORY_S} s", "excluded actors"],
            [[x["case"], n(x["decision_step_source"].get("cue", 0)), n(x["decision_step_source"].get("act", 0)),
              n(x["decision_step_source"].get("history", 0)),
              n(x["decision_step_source"].get("preroll_end", 0)), n(x["decision_step_source"].get(None, 0)),
              n(x["ended_before_decision"]), _fmt_s(x["history_median_s"]), n(x["short_history"]),
              n(x["excluded_actors"])] for x in rows]))
    a("")
    band = rep.get("kent_band_fails", {})
    a("## 6. Pass rules")
    a("")
    a(f"{n(sum(band.values()))} `kent-v1` FAIL runs fail only inside the 0.05 band above a reserve (they would pass "
      "a 0.5 m rule): " + (", ".join(f"{c} {n(v)}" for c, v in band.items()) or "none") + ". Labels are not "
      "recomputed.")
    a("")
    a("## 7. Totals")
    a("")
    tot = {k: sum(x[k] for x in rows) for k in ("runs", "current_valid", "with_sequence", "histories",
                                                 "ended_before_decision", "excluded_actors")}
    a(table(["runs", "current valid", "with a sequence", "histories", "ended before the decision",
             "excluded actors", "dataset MB", "sequences MB"],
            [[n(tot["runs"]), n(tot["current_valid"]), n(tot["with_sequence"]), n(tot["histories"]),
              n(tot["ended_before_decision"]), n(tot["excluded_actors"]), f"{data['size_mb']:.0f}",
              f"{data['sequences_mb']:.0f}"]]))
    a("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    data = card.load(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, REPORT_FILE), "w", encoding="utf-8", newline="\n") as f:
        f.write(report_markdown(data))
    with open(os.path.join(args.out, card.CARD_FILE), "w", encoding="utf-8", newline="\n") as f:
        f.write(card.card_markdown(data))
    print(f"wrote {REPORT_FILE} and {card.CARD_FILE} to {args.out}")


if __name__ == "__main__":
    main()
