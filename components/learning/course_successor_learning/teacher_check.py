"""Budgeted proposal checking with an explicit boundary against label leakage.

Ranking receives predictions only. The checker reveals an independent physical
outcome only after a proposal is selected for checking. Retrospective reference
lookups measure proposal efficiency, not live CARLA search latency.
"""
import math


def rank(predictions):
    """Stable deterministic ordering; neither labels nor physical progress enter."""
    assert len({p['plan'] for p in predictions})==len(predictions)
    assert all(math.isfinite(p['prediction']) for p in predictions)
    return sorted(predictions,key=lambda p:(-p['prediction'],p['plan']))


def checked_teacher(predictions,check,budget=3,fallback='cue/B',progress_tolerance=.1):
    """Reserve one of the same total checks for braking; no free oracle fallback.

    The first budget-1 non-fallback proposals are checked, then the fallback. All
    qualified support witnesses compete on measured progress; tiny progress ties
    use conservative braking first, then a fixed plan identifier. Every queried
    outcome is returned for coverage/cost accounting, including unresolved ones.
    """
    assert budget>=1 and progress_tolerance>=0
    ordered=rank(predictions)
    assert any(p['plan']==fallback for p in ordered)
    shortlist=[p for p in ordered if p['plan']!=fallback][:budget-1]
    shortlist.append(next(p for p in ordered if p['plan']==fallback))
    checked=[]
    for proposal in shortlist:
        evidence=check(proposal['plan'])
        assert evidence['plan']==proposal['plan']
        checked.append(dict(evidence,prediction=proposal['prediction']))
    witnesses=[r for r in checked if r['resolved'] and r['margin']>=0]
    selected=None
    if witnesses:
        best=max(r['progress_m'] for r in witnesses)
        tied=[r for r in witnesses if r['progress_m']>=best-progress_tolerance]
        selected=min(tied,key=lambda r:(r['plan']!=fallback,r['plan']))['plan']
    return dict(ranked=[p['plan'] for p in ordered],checked=checked,selected=selected,
        checks=len(checked),budget=budget,unknown_checks=sum(not r['resolved'] for r in checked),
        physical_episode_seconds=sum(r.get('episode_seconds',28.) for r in checked),
        reference_execution_wall_seconds=sum(r.get('reference_wall_seconds',0.) for r in checked),
        scope='Retrospective independent-reference checks; no live latency or executed-student claim.')


def plan_id(profile,policy):
    if profile['horizon_s']==0:return 'cue/'+policy
    return profile['prefix']+'/h'+str(profile['horizon_s'])+'/'+policy


def context_predictions(profiles,mode,allowed_plans):
    """Convert a model evaluation into ranked plans; ignore all label fields."""
    output=[]
    for profile in profiles:
        channel='actual' if profile['horizon_s']==0 else mode
        for policy,value,member in zip(profile['policies'],profile['predictions'][channel],profile['members']):
            plan=plan_id(profile,policy)
            if plan in allowed_plans:output.append(dict(plan=plan,prediction=float(value),member=member,mode=channel))
    assert {p['plan'] for p in output}==set(allowed_plans)
    return output
