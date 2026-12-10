"""Outcome-blind executable trajectory exclusions for archive transfer studies."""
import collections
import gzip
import json
from pathlib import Path

import numpy as np

from .common import BULK, DATA, RAW, REPORT, dump, sha

COMPOSITION_DEV={'options.memory_left:memory_left'}
COMPOSITION_TEST={'options.brake_free:brake_free','options.watch_merge:watch_merge',
                  'options.wait_overtake:wait_overtake'}
PARAMETER_PRIORITY=['t_react','d0','t_start','b_frac','a_brake','a1','t1','t_lc',
                    'ttc_abort','gap_abort','surge_dur','v_slow','thr','v_ped_max',
                    'A_lat','d_gap','D','a','h_dv']


def parameter_role(value,bounds):
    lo,inner_lo,inner_hi,hi=bounds
    if value<lo or value>hi:return 'policy_test'
    if value<inner_lo or value>inner_hi:return 'policy_validation'
    return 'policy_train'


def main():
    runs=[json.loads(l) for l in gzip.open(DATA/'runs.jsonl.gz','rt')]
    split={r['run_id']:r for r in json.loads((BULK/'split_candidates_v2/runs.json').read_text())}
    current=[r for r in runs if r.get('has_sequence')]
    byfamily=collections.defaultdict(list)
    for r in current:
        if split[r['run_id']]['split_candidate']=='train':byfamily[r['policy_family']].append(r)
    rules={};unsupported=[]
    for family,rr in sorted(byfamily.items()):
        candidates={}
        for r in rr:
            for name,value in r.get('theta_p',{}).items():
                if isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value):
                    candidates.setdefault(name,set()).add(float(value))
        keys=PARAMETER_PRIORITY+sorted(set(candidates)-set(PARAMETER_PRIORITY))
        key=next((k for k in keys if len(candidates.get(k,[]))>=8),None)
        if key is None:
            unsupported.append(family);continue
        values=sorted(candidates[key])
        bounds=np.quantile(values,[.1,.2,.8,.9]).tolist()
        rules[family]={'parameter':key,'bounds':bounds,'training_unique_values':len(values),
                       'bounds_source':'unique values in candidate TRAIN components only'}
    rows=[];counts=collections.defaultdict(collections.Counter)
    for r in current:
        s=split[r['run_id']];family=r['policy_family']
        composition=('policy_test' if family in COMPOSITION_TEST else
                     'policy_validation' if family in COMPOSITION_DEV else 'policy_train')
        rule=rules.get(family);value=r.get('theta_p',{}).get(rule['parameter']) if rule else None
        parameter=(parameter_role(float(value),rule['bounds']) if isinstance(value,(int,float)) else 'not_applicable')
        row={'run_id':r['run_id'],'case':r['case'],'scene_split':s['split_candidate'],
             'component_id':s['component_id'],'family':family,'composition_role':composition,
             'parameter_role':parameter,
             'composition_pretraining_allowed':s['split_candidate']=='train' and composition=='policy_train',
             'parameter_pretraining_allowed':s['split_candidate']=='train' and parameter in ['policy_train','not_applicable'],
             'family_exclusion_strata':s['family_exclusion_strata']}
        rows.append(row)
        counts['composition_'+s['split_candidate']][composition]+=1
        counts['parameter_'+s['split_candidate']][parameter]+=1
    out=BULK/'transfer_protocols_v1';out.mkdir(parents=True,exist_ok=True)
    dump(out/'run_roles.json',rows);dump(out/'parameter_rules.json',rules)
    # Exact family exclusion applies to all its trajectories, not just labels.
    assert not any(r['composition_pretraining_allowed'] and r['family'] in COMPOSITION_DEV|COMPOSITION_TEST for r in rows)
    assert not any(r['parameter_pretraining_allowed'] and r['parameter_role'] in ['policy_test','policy_validation'] for r in rows)
    report={'status':'POLICY_TRAJECTORY_EXCLUSIONS_IMPLEMENTED','sequence_runs':len(rows),
        'composition_development_families':sorted(COMPOSITION_DEV),'composition_test_families':sorted(COMPOSITION_TEST),
        'composition_semantics':{'brake_free':'brake, observe the triggering actor leaving, escape on the other side',
            'watch_merge':'nudge and observe adjacent acceleration, then choose front/back merge',
            'wait_overtake':'stop/peek, wait for observed oncoming gap, then overtake'},
        'source_semantics_path':str(RAW/'carla_rc/teachers/options.py'),
        'source_semantics_sha256':sha(RAW/'carla_rc/teachers/options.py'),
        'parameter_families':len(rules),'no_parameter_range_families':unsupported,
        'counts':{k:dict(v) for k,v in counts.items()},
        'composition_pretraining_runs':sum(r['composition_pretraining_allowed'] for r in rows),
        'parameter_pretraining_runs':sum(r['parameter_pretraining_allowed'] for r in rows),
        'all_held_policy_trajectories_excluded_from_respective_pretraining':True,
        'label_values_read_for_selection':False,'training_release':False,
        'remaining':['Composition descriptor grammar must encode executable primitives and predicates; family one-hot is insufficient.',
                     'Scenario-parameter transfer manifests and final data release remain pending.',
                     'These are retrospective archive protocols, not fresh prospective confirmation.'],
        'code_sha256':sha(Path(__file__)),
        'split_sha256':sha(BULK/'split_candidates_v2/runs.json'),
        'outputs':{p.name:sha(p) for p in out.glob('*.json')}}
    dump(REPORT/'POLICY_TRANSFER_PROTOCOLS.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['counts','outputs','composition_semantics']},indent=2))


if __name__=='__main__':main()
