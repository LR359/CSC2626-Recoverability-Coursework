"""
contract.py - the recoverability contract from "Recoverability: definitions, formulations and a constructed
CARLA case catalogue" (sections 2-3), as code.

Input: margin matrix R[j, w] = G(pi_j, omega_w; h)   (policies x worlds), NaN = unresolved (never run / pruned).

    r_j      = min_w R[j, w]                       worst-world margin of policy j
    V        = max_j r_j                           best causal-policy margin (robust)
    V_hind   = min_w max_j R[j, w]                 best per-world margin (hindsight; each world may use its own policy)
    V <= V_hind always (max-min <= min-max); the gap V_hind - V is the price of not knowing the world.

Evidence classes (section 3):
    R_REF         some policy has every world resolved and r_j >= eps          (positive witness)
    U_LIBRARY     every policy has a resolved refutation (a world with G < eps) (negative, scope = this library only)
    U_INFORMATION U_LIBRARY, and every world individually has a witness         (hindsight-feasible, not causal-feasible)
    UNRESOLVED    anything else (missing entries, no witness, no full refutation)
    (U_MODEL needs an external sound proof; INVALID_RUN is set by the run harness. Neither can be derived here.)

A refutation needs only ONE resolved world with G < eps for that policy; a witness needs ALL worlds resolved.

Threshold band (PDF p4: UNRESOLVED covers "errors overlap the threshold" and is never a negative label; p19: "if signs change near the
threshold, mark the band unresolved").  With band > 0, a G in the open interval (eps - band, eps + band) is neither a witness nor a
refutation: a witness needs every world >= eps + band, a refutation one resolved world <= eps - band (-inf included), U_INFORMATION
every world's best >= eps + band.  A label whose deciding margin lies in the band is therefore UNRESOLVED.  The band defaults to 0, so
stored labels do not change silently; EPS_BAND is the declared value, applied in the re-label report (scripts/band_relabel.py).

best_policy (classify) = argmax_j r_j: the safest move.  It is a label-side quantity and never changes.
best_by_progress (separate, never part of a label) ranks lexicographically, safety first, then progress (rulebooks, Censi et al.
ICRA 2019): among the witnesses (every world resolved, r_j >= safety_floor, default eps) the move with the largest WORST-WORLD
progress p_j = min_w P[j, w] (P = distance along the road, records.progress_matrix), ties broken by r_j.  No witness -> None
(choosing a mitigation among failing moves is out of scope).
"""
import numpy as np

R_REF, U_LIBRARY, U_INFORMATION, UNRESOLVED = "R_REF", "U_LIBRARY", "U_INFORMATION", "UNRESOLVED"

# Declared threshold band (PDF conformance addendum, 2026-11-05).  CARLA's measured margin noise: repeats in one server session differ by
# up to 0.028; the cross-session re-check (Town06/noise_recheck_2026-11-04.json, 3 scenes x 5 fresh sessions) spread by at most 0.0082.
# 0.03 covers the larger of the two.  The single 0.196 RC03 sample was not reproduced; it stays a "fragile" flag, not the band.
EPS_BAND = 0.03


def _gap(V_hind, V):
    """V_hind - V; NaN if either is unresolved or both are -inf (terminal failures; no finite price of ignorance)."""
    if np.isnan(V) or np.isnan(V_hind) or (np.isneginf(V) and np.isneginf(V_hind)):
        return np.nan
    return float(V_hind - V)


def classify(R, eps=0.0, band=0.0):
    R = np.asarray(R, float)
    if R.ndim != 2:
        raise ValueError("R must be (policies, worlds)")
    if band < 0:
        raise ValueError("band must be >= 0")
    n, w = R.shape
    known = ~np.isnan(R)
    # band 0: a refutation is G < eps, as always; band > 0: G <= eps - band (the open band around eps is neither side)
    below = (lambda x: x < eps) if band == 0 else (lambda x: x <= eps - band)
    refuted = np.array([below(R[j][known[j]]).any() for j in range(n)])
    witness = np.array([known[j].all() and (R[j] >= eps + band).all() for j in range(n)])

    # robust value: only defined for policies fully resolved or already refuted (upper bound = min over resolved)
    r_upper = np.array([np.nanmin(R[j]) if known[j].any() else np.inf for j in range(n)])
    r_exact = np.where(known.all(axis=1), r_upper, np.nan)
    V_upper = float(np.max(r_upper)) if n else -np.inf                    # optimistic bound on V
    V = float(np.nanmax(r_exact)) if (~np.isnan(r_exact)).any() else np.nan  # exact over fully-resolved policies (-inf allowed)

    # hindsight per world (needs the column resolved for at least the best policy)
    world_best = np.array([np.nanmax(R[:, k]) if known[:, k].any() else np.nan for k in range(w)])
    world_feasible = world_best >= eps + band
    V_hind = float(np.nanmin(world_best)) if (~np.isnan(world_best)).any() else np.nan

    if witness.any():
        ev = R_REF
    elif refuted.all():
        if known.all() and world_feasible.all():
            ev = U_INFORMATION
        elif band > 0 and known.all() and not below(world_best).any():
            ev = UNRESOLVED                       # some world's best lies in the band: U_INFORMATION vs U_LIBRARY not decided
        else:
            ev = U_LIBRARY
    else:
        ev = UNRESOLVED
    return {"evidence": ev, "band": float(band), "V": V, "V_upper": V_upper, "V_hind": V_hind,
            "info_gap": _gap(V_hind, V),
            "n_witness": int(witness.sum()), "n_refuted": int(refuted.sum()),
            "n_unresolved_entries": int((~known).sum()),
            "world_feasible": world_feasible.tolist(),
            "best_policy": int(np.nanargmax(r_exact)) if (~np.isnan(r_exact)).any() else None}


def best_by_progress(R, P, eps=0.0, safety_floor=None):
    """Safety first, then progress.  R, P: (policies x worlds); NaN = unresolved.  Never changes classify's outputs.
    Returns {best: index or None, candidates: witness indices, progress: worst-world progress per move (NaN if any world
    lacks it), missing_progress: candidates without progress (ranked below the others, then by r_j), safety_floor}."""
    R = np.asarray(R, float)
    P = np.asarray(P, float)
    floor = eps if safety_floor is None else safety_floor
    known = ~np.isnan(R)
    cand = [j for j in range(R.shape[0]) if known[j].all() and (R[j] >= floor).all()]
    prog = [float(np.min(P[j])) if not np.isnan(P[j]).any() else float("nan") for j in range(R.shape[0])]
    key = lambda j: (not np.isnan(prog[j]), -np.inf if np.isnan(prog[j]) else prog[j], float(np.min(R[j])))
    return {"best": max(cand, key=key) if cand else None, "candidates": cand, "progress": prog,
            "missing_progress": [j for j in cand if np.isnan(prog[j])], "safety_floor": float(floor)}
