"""Rebuild profile roles and eight training populations after weather closure.

No target values are changed or newly unmasked. Numeric policy holdout bounds are
refitted solely from the revised TRAIN population, using the existing rule.
"""
import collections
import copy
import gzip
import json
from pathlib import Path

import numpy as np

from .common import BULK, DATA, REPORT, dump, sha
from .policy_release_revision import ACTIVE_ESCAPE
from .transfer_protocols import COMPOSITION_DEV, COMPOSITION_TEST, PARAMETER_PRIORITY, parameter_role
from .split_candidates import STRATA

OUT=BULK/'lineage_repair_data_v1'
REG=REPORT/'LINEAGE_REPAIR_DATA_V1.json'


def policy_rules(native, mappings, programs, assignments):
    values=collections.defaultdict(lambda:collections.defaultdict(set))
    for rid,m in mappings.items():
        if assignments[rid]['split_candidate']!='train':continue
        p=programs[m['program_id']];family=p['family']
        keys=set(native[rid]['theta_p'])
        if family.startswith('escape:'):keys &= ACTIVE_ESCAPE[family.split(':')[1]]
        keys -= {'v_target','lane_w','mode','dt'}
        for key in keys:
            value=p['numeric_parameters'].get(key)
            if value is not None and np.isfinite(value):values[family][key].add(value)
    rules={}
    for family,fields in sorted(values.items()):
        priorities=PARAMETER_PRIORITY+sorted(set(fields)-set(PARAMETER_PRIORITY))
        key=next((k for k in priorities if len(fields.get(k,()))>=8),None)
        if key is not None:
            rules[family]=dict(parameter=key,bounds=np.quantile(sorted(fields[key]),[.1,.2,.8,.9]).tolist(),
                training_unique_values=len(fields[key]),source='Revised TRAIN executed-program active searched parameters only')
    return rules


def remap_profiles(profiles, assignments):
    result=[]
    for original in profiles:
        p=copy.deepcopy(original)
        if p['reference_run'] is not None:
            r=assignments[p['reference_run']]
            p.update(v2_component_id=p['component_id'],v2_split_candidate=p['split_candidate'],
                     component_id=r['component_id'],split_candidate=r['split_candidate'])
            # Existing positive eligibility must still be justified by all members.
            for e in p['entries']:
                if e['all_members_in_reference_component']:
                    assert all(assignments[rid]['component_id']==p['component_id'] for rid in e['run_ids'])
        assert p['entries']==original['entries']
        result.append(p)
    return result


def main():
    assert not OUT.exists() and not REG.exists(),'Preserve prior repair data'
    verification=REPORT/'WEATHER_LINEAGE_INDEPENDENT_VERIFICATION_V1.json'
    checked=json.loads(verification.read_text())
    assert checked['status']=='PASS_RAW_SUMMARIES_AND_INDEPENDENT_COMPONENT_CLOSURE'
    audit=REPORT/'WEATHER_LINEAGE_AUDIT_V1.json';assert sha(audit)==checked['audit_sha256']
    candidate=BULK/'weather_lineage_audit_v1/candidate_runs.json'
    assert sha(candidate)==json.loads(audit.read_text())['outputs']['candidate_runs.json']
    paths=[candidate,verification,audit,DATA/'runs.jsonl.gz',BULK/'policy_programs_v1/programs.json',
           BULK/'policy_programs_v1/runs.json',BULK/'target_eligibility_v4/profiles.json',
           Path(__file__),Path(__file__).with_name('policy_release_revision.py'),
           Path(__file__).with_name('transfer_protocols.py'),Path(__file__).with_name('split_candidates.py')]
    sources={str(p):sha(p) for p in paths}
    assignments={r['run_id']:r for r in json.loads(candidate.read_text())}
    with gzip.open(DATA/'runs.jsonl.gz','rt') as f:native={r['run_id']:r for r in map(json.loads,f)}
    mappings={r['run_id']:r for r in json.loads(paths[5].read_text())}
    programs={r['program_id']:r for r in json.loads(paths[4].read_text())}
    rules=policy_rules(native,mappings,programs,assignments)
    component_strata=collections.defaultdict(set)
    for r in assignments.values():component_strata[r['component_id']].update(r['family_exclusion_strata'])
    roles=[]
    for rid,m in sorted(mappings.items()):
        a=assignments[rid];p=programs[m['program_id']];family=p['family']
        composition=('policy_test' if family in COMPOSITION_TEST else 'policy_validation'
                     if family in COMPOSITION_DEV else 'policy_train')
        rule=rules.get(family)
        parameter=parameter_role(p['numeric_parameters'][rule['parameter']],rule['bounds']) if rule else 'not_applicable'
        roles.append(dict(run_id=rid,program_id=p['program_id'],effective_family=family,
            component_id=a['component_id'],scene_split=a['split_candidate'],
            composition_role=composition,parameter_role=parameter,
            composition_pretraining_allowed=a['split_candidate']=='train' and composition=='policy_train',
            parameter_pretraining_allowed=a['split_candidate']=='train' and parameter in {'policy_train','not_applicable'}))
    base={rid for rid,a in assignments.items() if a['has_sequence'] and a['split_candidate']=='train'}
    assert set(mappings)=={rid for rid,a in assignments.items() if a['has_sequence']}
    studies={'archive':sorted(base),
             'composition':sorted(r['run_id'] for r in roles if r['composition_pretraining_allowed']),
             'policy_parameter':sorted(r['run_id'] for r in roles if r['parameter_pretraining_allowed'])}
    family_roles={}
    for name in STRATA:
        rows=[]
        for rid in sorted(mappings):
            a=assignments[rid]
            role=('held_family_test' if name in component_strata[a['component_id']] else
                  'train' if a['split_candidate']=='train' else 'validation'
                  if a['split_candidate']=='validation' else 'other_retrospective_test')
            rows.append(dict(run_id=rid,component_id=a['component_id'],role=role,trajectory_pretraining_allowed=role=='train'))
        family_roles[name]=rows
        studies['family_'+name]=sorted(r['run_id'] for r in rows if r['trajectory_pretraining_allowed'])
    for ids in studies.values():assert set(ids)<=base
    profiles=remap_profiles(json.loads(paths[6].read_text()),assignments)
    OUT.mkdir()
    dump(OUT/'candidate_runs.json',list(assignments.values()))
    dump(OUT/'profiles.json',profiles)
    dump(OUT/'policy_roles.json',roles);dump(OUT/'policy_parameter_rules.json',rules)
    for name,rows in family_roles.items():dump(OUT/'family_roles'/f'{name}.json',rows)
    for name,ids in studies.items():dump(OUT/'training_runs'/f'{name}.json',ids)
    for p,h in sources.items():assert sha(p)==h,p
    result=dict(status='REBUILT_EIGHT_POPULATIONS_AND_PROFILE_ROLES_QUALIFICATION_PENDING',
        sources=sources,profiles=len(profiles),numeric_targets_and_eligibility_unchanged=True,
        policy_parameter_bounds_refitted_on_revised_train=True,
        studies={name:dict(training_runs=len(ids),components=len({assignments[r]['component_id'] for r in ids})) for name,ids in studies.items()},
        profile_split_counts=dict(collections.Counter(str(p['split_candidate']) for p in profiles)),
        retrospective_design=True,training_release=False,scientific_fit_credit=0,
        remaining=['Independent population/profile checks','Refit and independently verify observation/measurement normalizers',
                   'Rebuild normalized profile caches and role-aware readers','Version all affected schedules and registrations',
                   'Requalify numerical runtime and restart required affected fits from fresh initialization'],
        outputs={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*.json')})
    dump(REG,result);print(json.dumps({k:v for k,v in result.items() if k not in ('sources','outputs')},indent=2))


if __name__=='__main__':main()
