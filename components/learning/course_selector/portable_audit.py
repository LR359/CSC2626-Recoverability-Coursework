"""Independently re-evaluate exported selector decisions from portable public prefixes."""

import numpy as np
from course_selector.common import BASE, OPTIONS, read, sha, write
from course_selector.runtime import NumpySelector, choose


def main():
    evidence = read(BASE / "PORTABLE_EVIDENCE.json")
    assert sha(BASE / "execution_prefixes.npz") == evidence["prefixes_sha256"]
    arrays = np.load(str(BASE / "execution_prefixes.npz"), allow_pickle=False)
    rows = read(BASE / "VALIDATION_RESULTS.json")["rows"] + read(BASE / "TEST_RESULTS.json")["rows"]
    verified = []
    for r in rows:
        if r["arm"] not in ["reference", "equal_label", "full"]:
            continue
        folder = BASE / "models" / r["arm"]
        assert (
            sha(folder / "selector_numpy.npz")
            == read(folder / "TRAINING_SUMMARY.json")["numpy_sha256"]
        )
        model = NumpySelector(folder / "selector_numpy.npz")
        x = arrays[r["tag"] + "_x"]
        t = arrays[r["tag"] + "_time"]
        assert len(x) == len(t) and x[-1, -1] == 1 and np.all(x[:-1, -1] == 0)
        assert abs(float(t[-1]) - r["query_time_s"]) < 1e-8
        for value in x:
            p = model.step(value)
        delta = float(np.max(abs(p - np.array(r["probabilities"]))))
        assert delta < 1e-5 and OPTIONS[choose(p)] == r["selected"]
        verified.append(
            dict(tag=r["tag"], selected=r["selected"], max_probability_difference=delta)
        )
    out = dict(
        status="PASS",
        decisions=len(verified),
        rows=verified,
        scope="Portable public-prefix and NumPy-export decision replay only; full controller/queue replay and physics qualification require raw traces",
    )
    write(BASE / "PORTABLE_AUDIT.json", out)
    print(out["status"], out["decisions"])


if __name__ == "__main__":
    main()
