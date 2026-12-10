#!/usr/bin/env python
"""Simulator-free smoke test: the real iCEM (search/cem.py) on the real RC01 surrogate with a tiny budget.
These budgets are NOT the ones used for dataset generation.   python scripts/smoke.py [--out smoke_out]"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(pop=8, iters=2, seed=0):
    sys.path.insert(0, ROOT)
    from search.cases import CASES
    from search.cem import icem
    cwd = os.getcwd(); os.chdir(ROOT)                     # calibration paths are relative to the repository root
    try:
        case, fam, th, log = CASES["rc01"](), "brake", {}, []
        f = lambda u: max(case.cost(case.simulate(t, case.decode(fam, u), fam)) for t in case.perturbed(th))
        u, cost, hist = icem(f, len(case.FAM[fam]["names"]), np.random.default_rng(seed), pop=pop, iters=iters, min_pop=4, log=log)
        r = case.simulate(th, case.decode(fam, u), fam)
    finally:
        os.chdir(cwd)
    return dict(source="SURROGATE ONLY - not a CARLA label", case="rc01", scenario="baseline", family=fam, seed=seed,
                pop=pop, iters=iters, evaluations=len(log), theta_p=case.decode(fam, u), robust_cost=cost,
                history=hist, surrogate_verdict=r["verdict"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="smoke_out"); a = ap.parse_args()
    res = run()
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "smoke_result.json"), "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))
