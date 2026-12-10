"""Leak-free splits: all runs of one split_group share one split."""
import hashlib

PATTERN = ("train", "test", "train", "val", "train")


def assign_splits(runs):
    """Set `split` in place. Per (source, case), groups sorted by sha1(group) take PATTERN by position."""
    groups = {}
    for r in runs:
        groups.setdefault((r["source"], r["case"]), set()).add(r["split_group"])
    split_of = {}
    for key, gs in groups.items():
        for i, g in enumerate(sorted(gs, key=lambda g: hashlib.sha1(g.encode()).hexdigest())):
            split_of[(key, g)] = PATTERN[i % len(PATTERN)]
    for r in runs:
        r["split"] = split_of[((r["source"], r["case"]), r["split_group"])]


def base_scenario(run):
    """The base scenario a setting varies: teammate (both formats) `<source>:<case>`; Fred the record's split_group."""
    if run["source"] in ("teammate_search", "teammate_rcx"):
        return f"{run['source']}:{run['case']}"
    return run["split_group"]


def assign_strict(runs):
    """Set `base_scenario` and `split_strict` in place. Per source, base scenarios sorted by sha1 take PATTERN by
    position, so no base scenario is ever in two splits."""
    bases = {}
    for r in runs:
        r["base_scenario"] = base_scenario(r)
        bases.setdefault(r["source"], set()).add(r["base_scenario"])
    split_of = {}
    for source, bs in bases.items():
        for i, b in enumerate(sorted(bs, key=lambda b: hashlib.sha1(b.encode()).hexdigest())):
            split_of[(source, b)] = PATTERN[i % len(PATTERN)]
    for r in runs:
        r["split_strict"] = split_of[(r["source"], r["base_scenario"])]
