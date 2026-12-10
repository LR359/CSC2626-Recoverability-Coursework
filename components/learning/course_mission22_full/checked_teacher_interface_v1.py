"""Budgeted causal-program teacher, independent of any model or simulator.

Only public candidate identities and predicted scores enter ranking. The reference
callback is invoked after the entire shortlist is fixed. It evaluates every
declared compatible world, including a charged conservative candidate. Targets
are categorical executable-program choices, never averages of steering requests.
This interface does not release a dataset, choose a production teacher rule, or
certify a learned prediction. The caller must qualify the common public history,
world set, executable programs and underlying physical reference contract.
"""
from dataclasses import dataclass, asdict
import math

from course_successor_learning.teacher_check import rank


@dataclass(frozen=True)
class Candidate:
    name: str
    program_key: str
    prediction: float


@dataclass(frozen=True)
class WorldCheck:
    history_key: str
    program_key: str
    world: str
    status: str
    eligible: bool
    progress_m: float | None
    evidence_key: str
    # Explicitly measured costs; None means unavailable, not zero.
    comfort_cost: float | None = None
    reference_wall_s: float | None = None
    lookup_wall_s: float | None = None
    execution_kind: str = 'cached_reference'


def _finite(value, name, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Invalid finite ' + name)
    if nonnegative and value < 0:
        raise ValueError('Negative ' + name)


def _names(values, field):
    if not values or any(not isinstance(x, str) or not x for x in values):
        raise ValueError('Missing ' + field)
    if len(values) != len(set(values)):
        raise ValueError('Duplicate ' + field)


def shortlist(candidates, mandatory, budget):
    """Use the earlier qualified ranking rule, with fail-closed input validation."""
    _names([c.name for c in candidates], 'candidate')
    _names([c.program_key for c in candidates], 'executable program')
    if type(budget) is not int or not 1 <= budget <= len(candidates):
        raise ValueError('The exact check budget must fit the candidate bank')
    if mandatory not in {c.name for c in candidates}:
        raise ValueError('Mandatory candidate absent')
    for c in candidates:
        _finite(c.prediction, 'prediction')
    ordered = rank([dict(plan=c.name, prediction=c.prediction) for c in candidates])
    names = [r['plan'] for r in ordered]
    chosen = [n for n in names if n != mandatory][:budget-1] + [mandatory]
    return names, chosen


def _read_check(check, history_key, candidate, world):
    r = check(candidate.name, world)
    if r is None:
        return dict(world=world, status='UNRESOLVED', missing=True,
                    eligible=False, evidence_key=None, progress_m=None,
                    comfort_cost=None, reference_wall_s=None, lookup_wall_s=None,
                    execution_kind='missing')
    if not isinstance(r, WorldCheck):
        raise ValueError('Checker must return a WorldCheck or an explicit missing result')
    if (r.history_key, r.program_key, r.world) != (history_key, candidate.program_key, world):
        raise ValueError('Reference history/program/world binding mismatch')
    if r.status not in ('SUPPORTED', 'REFUTED', 'UNRESOLVED') or type(r.eligible) is not bool:
        raise ValueError('Invalid reference classification')
    if not isinstance(r.evidence_key, str) or not r.evidence_key:
        raise ValueError('Reference lacks evidence identity')
    if r.execution_kind not in ('cached_reference', 'fresh_execution'):
        raise ValueError('Unspecified execution provenance')
    for field in ('progress_m', 'comfort_cost', 'reference_wall_s', 'lookup_wall_s'):
        value = getattr(r, field)
        if value is not None:
            _finite(value, field, nonnegative=field != 'progress_m')
    if r.eligible and r.status == 'SUPPORTED' and r.progress_m is None:
        raise ValueError('Supported reference lacks progress')
    result = asdict(r)
    result['missing'] = False
    result['status'] = r.status if r.eligible else 'UNRESOLVED'
    result['native_status'] = r.status
    return result


def checked_teacher(candidates, check, *, history_key, worlds, mandatory,
                    budget=3, progress_tolerance_m=0., comfort_tiebreak=False):
    """Return support-only categorical targets plus a complete checking ledger.

    The target is uniform over checked supported programs within the explicitly
    declared tolerance of best worst-world progress. Optional measured comfort
    breaks ties only inside that set. A one-hot distribution is valid. Every
    positive target commits to one executable causal continuation; controls are
    not averaged. The rollout caller carries its state and command queue.

    If none is supported, the target is all-zero with training_mask=False.
    The mandatory candidate is recorded but never silently promoted to a safe
    fallback. Choosing and executing a fallback remains a separate contract.
    """
    if not isinstance(history_key, str) or not history_key:
        raise ValueError('Missing qualified public-history key')
    _names(worlds, 'compatible world')
    _finite(progress_tolerance_m, 'progress tolerance', nonnegative=True)
    if type(comfort_tiebreak) is not bool:
        raise ValueError('Comfort tie-break must be Boolean')
    candidates = tuple(candidates)
    ordered, chosen = shortlist(candidates, mandatory, budget)
    by_name = {c.name: c for c in candidates}
    checked = []
    for name in chosen:
        candidate = by_name[name]
        results = [_read_check(check, history_key, candidate, w) for w in sorted(worlds)]
        states = [r['status'] for r in results]
        status = ('REFUTED' if 'REFUTED' in states else
                  'SUPPORTED' if all(s == 'SUPPORTED' for s in states) else 'UNRESOLVED')
        supported = status == 'SUPPORTED'
        complete_comfort = all(r['comfort_cost'] is not None for r in results)
        if supported and comfort_tiebreak and not complete_comfort:
            raise ValueError('Requested comfort tie-break has missing measurements')
        checked.append(dict(name=name, program_key=candidate.program_key, status=status,
                            worst_world_progress_m=min(r['progress_m'] for r in results) if supported else None,
                            worst_world_comfort_cost=max(r['comfort_cost'] for r in results) if supported and complete_comfort else None,
                            worlds=results))
    supported = [r for r in checked if r['status'] == 'SUPPORTED']
    preferred = []
    if supported:
        best = max(r['worst_world_progress_m'] for r in supported)
        preferred = [r for r in supported if r['worst_world_progress_m'] >= best-progress_tolerance_m]
        if comfort_tiebreak:
            best_comfort = min(r['worst_world_comfort_cost'] for r in preferred)
            preferred = [r for r in preferred if r['worst_world_comfort_cost'] == best_comfort]
    preferred_names = {r['name'] for r in preferred}
    distribution = {c.name: (1./len(preferred) if c.name in preferred_names else 0.)
                    for c in sorted(candidates, key=lambda x: x.name)}
    all_worlds = [w for r in checked for w in r['worlds']]
    costs = {}
    for field in ('reference_wall_s', 'lookup_wall_s'):
        known = [r[field] for r in all_worlds if r[field] is not None]
        costs[field] = dict(known_sum=math.fsum(known), measured_checks=len(known),
                            missing_checks=len(all_worlds)-len(known),
                            complete_total=math.fsum(known) if len(known) == len(all_worlds) else None)
    return dict(history_key=history_key, compatible_worlds=sorted(worlds), ranked=ordered,
                shortlist=chosen, mandatory=mandatory, budget=budget,
                candidate_checks=len(chosen), candidate_world_checks=len(all_worlds),
                cached_world_checks=sum(r['execution_kind'] == 'cached_reference' for r in all_worlds),
                fresh_world_checks=sum(r['execution_kind'] == 'fresh_execution' for r in all_worlds),
                missing_world_checks=sum(r['missing'] for r in all_worlds),
                unresolved_world_checks=sum(r['status'] == 'UNRESOLVED' for r in all_worlds),
                checked=checked, costs=costs, target_distribution=distribution,
                target_program_keys={c.name: c.program_key for c in candidates},
                target_interface='categorical_executable_continuation_selection',
                training_mask=bool(preferred), abstained=not preferred,
                preferred=sorted(preferred_names),
                progress_tolerance_m=progress_tolerance_m, comfort_tiebreak=comfort_tiebreak,
                mandatory_status=next(r['status'] for r in checked if r['name'] == mandatory))
