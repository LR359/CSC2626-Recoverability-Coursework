"""Prospective, coverage-preserving reducers for the forty-fit course study.

Only observed DEVELOPMENT recovery margins choose the shared learning rate.
Imagined outputs and confirmation outcomes cannot enter these reducers.
"""
import collections
import math

SEEDS=(11,23,47,71,101)
ARMS=('O00','O10','O01','O11')
FAMILIES=('motorway','pedestrian')


def identity(row):
    return row['family'],row['base_group'],row['mode'],row['profile'],row['program_key']


def inventory(table, family):
    result=[]
    for p in table['profiles']:
        if p['family'] != family:continue
        assert p['split']=='development'
        for e in p['entries']:
            numeric=e['margin_valid'] and p['public_history_qualified']
            result.append(dict(family=family,base_group=p['base_group'],mode='observed_'+p['query_kind'],
                profile=p['id'],program_key=e['program_key'],reference_numeric=numeric,
                reference_margin=e['margin'] if numeric else None))
    assert result and len({identity(r) for r in result})==len(result)
    return result


def observed_score(evaluation, expected):
    assert evaluation['complete_development_accounting'], 'Partial DEVELOPMENT cannot select models'
    assert not evaluation['omitted_reference_profiles'] and not evaluation['one_to_many_groups']
    families={r['family'] for r in expected};assert len(families)==1
    modes={'observed_initial','observed_successor'}
    assert {r['mode'] for r in expected}==modes
    rows=[r for r in evaluation['rows'] if r['family'] in families and r['mode'] in modes]
    actual={identity(r):r for r in rows};target={identity(r):r for r in expected}
    assert len(actual)==len(rows) and len(target)==len(expected)
    assert actual.keys()==target.keys(), 'Missing or extra observed DEVELOPMENT entries'
    errors=collections.defaultdict(list);invalid=[]
    for key,row in actual.items():
        reference=target[key]
        assert row['reference_numeric']==reference['reference_numeric'] and row['reference_margin']==reference['reference_margin']
        valid=row['prediction_valid'] and row['prediction'] is not None
        valid=valid and all(math.isfinite(x) for x in row['prediction'].values())
        if not valid:invalid.append(key)
        elif reference['reference_numeric']:
            assert math.isfinite(reference['reference_margin'])
            errors[key[:4]].append(abs(row['prediction']['margin_mean']-reference['reference_margin']))
    profile_means={k:math.fsum(v)/len(v) for k,v in errors.items()}
    groups=collections.defaultdict(list)
    for (family,group,mode,profile),value in profile_means.items():groups[group,mode].append(value)
    required={(r['base_group'],r['mode']) for r in expected}
    # Every group must have the same pair of query kinds; do not drop an
    # entirely unresolved group/kind to make a candidate appear better.
    assert required=={(r['base_group'],m) for r in expected for m in modes}
    group_means={k:math.fsum(v)/len(v) for k,v in groups.items()}
    eligible=not invalid and group_means.keys()==required
    kind_means={mode:math.fsum(v for (g,m),v in group_means.items() if m==mode)/
                sum(m==mode for g,m in group_means) for mode in modes if any(m==mode for g,m in group_means)}
    return dict(eligible=eligible,score=math.fsum(kind_means.values())/2 if eligible else None,
        assigned_entries=len(rows),invalid_predictions=len(invalid),numeric_entries=sum(r['reference_numeric'] for r in expected),
        assigned_profiles=len({identity(r)[:4] for r in expected}),scored_profiles=len(profile_means),
        group_kind_scores=[dict(base_group=g,mode=m,score=v) for (g,m),v in sorted(group_means.items())],
        query_kind_scores=kind_means,missing_numeric_group_kinds=sorted(required-group_means.keys()))


def select_rate(evaluations,expected):
    assert set(evaluations)=={.0001,.0003,.001}
    scored={rate:observed_score(value,expected) for rate,value in evaluations.items()}
    eligible=[rate for rate,s in scored.items() if s['eligible']]
    return dict(selected_rate=min(eligible,key=lambda rate:(scored[rate]['score'],rate)) if eligible else None,
        candidates=scored,scope='Shared O00 DEVELOPMENT learning-rate choice; no objective-arm winner or confirmation claim')


def extension(scores):
    """Keys are (family, arm, seed, joint_pass); inputs are qualified DEV scores."""
    required={(f,a,s,e) for f in FAMILIES for a in ARMS for s in SEEDS for e in [24,27,30]}
    assert set(scores)==required, 'All forty matched fits and three registered checkpoints required'
    assert all(v is not None and math.isfinite(v) and v>=0 for v in scores.values())
    trigger=[];curves=[]
    for f in FAMILIES:
        for a in ARMS:
            values=[math.fsum(scores[f,a,s,e] for s in SEEDS)/len(SEEDS) for e in [24,27,30]]
            qualifies=values[0]>values[1]>values[2] and (values[0]-values[2])/values[0]>=.01
            curves.append(dict(family=f,arm=a,passes=[24,27,30],five_seed_mean=values,triggers=qualifies))
            if qualifies:trigger.append([f,a])
    return dict(extend_all_forty=bool(trigger),joint_passes=100 if trigger else 30,triggering_cells=trigger,curves=curves,
        confirmation_accessed=False,warmstart_repeated=False)
