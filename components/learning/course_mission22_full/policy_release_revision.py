"""Version eligibility and policy exclusions using verified executed programs."""
import collections
import gzip
import json
from pathlib import Path

import numpy as np

from .common import BULK,DATA,REPORT,dump,sha
from .transfer_protocols import COMPOSITION_DEV,COMPOSITION_TEST,PARAMETER_PRIORITY,parameter_role

ACTIVE_ESCAPE = {'brake':{'t_react','a_brake','shift'},'keep':set(),
    'lane_change':{'t_react','t_lc','a_lc','a_post'},
    'staged':{'t_react','t_slow','a_slow','t_lc','a_lc','a_post'}}


def main():
    out=BULK/'target_eligibility_v3';transfer=BULK/'transfer_protocols_v2'
    if out.exists() or transfer.exists():raise FileExistsError('Preserve earlier release revision')
    source=BULK/'policy_programs_v1'
    programs={p['program_id']:p for p in json.loads((source/'programs.json').read_text())}
    mappings={r['run_id']:r for r in json.loads((source/'runs.json').read_text())}
    previous=BULK/'target_eligibility_v2'
    profiles=json.loads((previous/'profiles.json').read_text());check=collections.Counter()
    for p in profiles:
        for e in p['entries']:
            ids=[mappings.get(r,{}).get('program_id') for r in e['run_ids']]
            same=bool(ids) and None not in ids and len(set(ids))==1
            old=e['native_robust_learning_candidate']
            e.update(v2_native_robust_learning_candidate=old,all_members_same_source_bound_program=same,
                     source_bound_program_id=ids[0] if same else None,
                     native_robust_learning_candidate=old and same)
            e['program_qualified_incomplete_bound_candidate']=bool(e['input_compatible_incomplete_or_unresolved'] and same and e['all_members_in_reference_component'])
            check['native_robust_learning_candidates']+=int(old and same)
            check['new_program_mismatch_exclusions']+=int(old and not same)
            check['incomplete_bound_candidates']+=int(e['program_qualified_incomplete_bound_candidate'])
    dump(out/'profiles.json',profiles)
    run_rows=json.loads((previous/'runs.json').read_text())
    for r in run_rows:
        m=mappings.get(r['run_id'])
        r['source_bound_program_id']=m['program_id'] if m else None
        r['effective_policy_family']=m['effective_family'] if m else None
        r['declared_policy_family_discrepancy']=m['declared_family_disagrees'] if m else None
    dump(out/'runs.json',run_rows)
    native={r['run_id']:r for r in map(json.loads,gzip.open(DATA/'runs.jsonl.gz','rt'))}
    split={r['run_id']:r for r in json.loads((BULK/'split_candidates_v2/runs.json').read_text())}
    values=collections.defaultdict(lambda:collections.defaultdict(set))
    for rid,m in mappings.items():
        if split[rid]['split_candidate']!='train':continue
        p=programs[m['program_id']];family=p['family']
        keys=set(native[rid]['theta_p'])
        if family.startswith('escape:'):keys &= ACTIVE_ESCAPE[family.split(':')[1]]
        # Target speed/lane geometry are context-bound constants, not searched
        # continuation parameters. Do not manufacture a policy-transfer region.
        keys-={'v_target','lane_w','mode','dt'}
        for k in keys:
            v=p['numeric_parameters'].get(k)
            if v is not None and np.isfinite(v):values[family][k].add(v)
    rules={}
    for family,vv in sorted(values.items()):
        keys=PARAMETER_PRIORITY+sorted(set(vv)-set(PARAMETER_PRIORITY))
        key=next((k for k in keys if len(vv.get(k,[]))>=8),None)
        if key is not None:rules[family]={'parameter':key,'bounds':np.quantile(sorted(vv[key]),[.1,.2,.8,.9]).tolist(),
                                         'training_unique_values':len(vv[key]),'source':'executed program TRAIN values; active searched parameters only'}
    rows=[];counts=collections.Counter()
    for rid,m in mappings.items():
        p=programs[m['program_id']];family=p['family'];s=split[rid]
        composition='policy_test' if family in COMPOSITION_TEST else 'policy_validation' if family in COMPOSITION_DEV else 'policy_train'
        rule=rules.get(family)
        role=parameter_role(p['numeric_parameters'][rule['parameter']],rule['bounds']) if rule else 'not_applicable'
        row={'run_id':rid,'program_id':p['program_id'],'effective_family':family,'scene_split':s['split_candidate'],
             'component_id':s['component_id'],'composition_role':composition,'parameter_role':role,
             'composition_pretraining_allowed':s['split_candidate']=='train' and composition=='policy_train',
             'parameter_pretraining_allowed':s['split_candidate']=='train' and role in {'policy_train','not_applicable'}}
        rows.append(row)
        for flag in ['composition_pretraining_allowed','parameter_pretraining_allowed']:counts[flag]+=int(row[flag])
    dump(transfer/'run_roles.json',rows);dump(transfer/'parameter_rules.json',rules)
    report={'status':'EXECUTED_PROGRAM_ELIGIBILITY_AND_EXCLUSIONS_RECONCILED','training_release':False,
            'original_labels_changed':False,'original_families_preserved':True,'eligibility':dict(check),
            'parameter_families':len(rules),'transfer_training_counts':dict(counts),
            'normalization_action':'policy_parameter normalizer must be refitted on v2 allowed IDs before any fit. Other normalizers may be retained only after ID-set comparison.',
            'source_code_sha256':sha(Path(__file__)),
            'inputs':{str(p.relative_to(BULK)):sha(p) for p in [source/'programs.json',source/'runs.json',previous/'profiles.json',BULK/'split_candidates_v2/runs.json']},
            'outputs':{str(p.relative_to(BULK)):sha(p) for p in list(out.glob('*.json'))+list(transfer.glob('*.json'))}}
    dump(REPORT/'POLICY_RELEASE_REVISION.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['inputs','outputs']},indent=2))


if __name__=='__main__':main()
