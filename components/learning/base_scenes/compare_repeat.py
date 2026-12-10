"""Gross repeat comparison by stable authoring role, never actor instance IDs."""

import gzip, json, math, sys
from pathlib import Path
from motorway_recovery_search.common import write


def compare(first, second):
    first = Path(first)
    second = Path(second)
    maximum = 0.0
    frames = 0
    with gzip.open(str(first / "trace.jsonl.gz"), "rt") as a, gzip.open(
        str(second / "trace.jsonl.gz"), "rt"
    ) as b:
        while True:
            la = a.readline()
            lb = b.readline()
            assert bool(la) == bool(lb), "Different duration"
            if not la:
                break
            x = json.loads(la)
            y = json.loads(lb)
            assert x["time_s"] == y["time_s"]
            assert set(x["actors"]) == set(y["actors"])
            for n, p in x["actors"].items():
                q = y["actors"][n]
                d = math.sqrt(sum((v - w) ** 2 for v, w in zip(p["position"], q["position"])))
                maximum = max(maximum, d)
            frames += 1
    ra = json.loads((first / "result.json").read_text())
    rb = json.loads((second / "result.json").read_text())
    events = lambda r: [{k: v for k, v in e.items() if k != "id"} for e in r["events"]]
    result = dict(
        first=str(first),
        second=str(second),
        frames=frames,
        max_all_actor_position_difference_m=maximum,
        first_events=events(ra),
        second_events=events(rb),
        first_contacts=len(ra["contacts"]),
        second_contacts=len(rb["contacts"]),
        gross_consistent=maximum < 0.5 and len(ra["contacts"]) == len(rb["contacts"]),
        scope="Same-seed gross consistency, not exact determinism or timestep convergence",
    )
    write(second / "repeat_comparison.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    compare(*sys.argv[1:3])
