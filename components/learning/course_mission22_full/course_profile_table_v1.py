"""TRAIN-only, append-only common-bank profiles for the objective factorial.

Runs only completed, input-qualified contexts. This is an evolving engineering
snapshot, never a frozen training release or a new fit. Confirmation is not read.
"""
import argparse
import collections
import copy
import gzip
import itertools
import math
from pathlib import Path

from .course_core_preflight import ROOT,REPORT,read,write,sha
from .course_public_history_v1 import digest,motorway,pedestrian

BULK=Path('/mnt/recoverability/Recoverability_Project/coursework/course_mission22_full_v1')
OUT=BULK/'course_profile_table_v1'


def program(family, descriptor, successor=False):
    """Identity is executable parameters + code + public binding, never a label ID."""
    if family=='motorway':
        from motorway_recovery_search.policies import DEFAULT
        params=dict(DEFAULT,**descriptor['parameters'])
        definition=dict(family=descriptor['family'],parameters=params)
        files=['motorway_recovery_search/policies.py','motorway_recovery_search/observation.py']
        binding='inherit commanded cruise from public task; apply common command delay'
        if successor:
            binding+='; relative lateral start; nearest lane hold from delivered ego at successor'
            files+=['course_successor_students/two_decision.py']
    else:
        definition={k:v for k,v in descriptor.items() if k!='id'}
        files=['course_mission22_full/course_pedestrian_policy_v1.py','course_pedestrian_belief/control.py',
               'course_pedestrian/control.py']
        binding='inherit commanded cruise and prefix from public task'
        if successor:
            files+=['course_mission22_full/course_pedestrian_successor_policy_v1.py']
            binding+='; preserve ordinary response memory; bind candidate delay relative to successor'
    result=dict(definition=definition,binding=binding,sources={p:sha(ROOT/p) for p in files})
    return dict(program_key=digest(result),program=result)


def aggregate(rows, worlds):
    """Keep classification, continuous target and unresolved coverage separate."""
    by={r['world']:r for r in rows};assert len(by)==len(rows) and set(by)<=set(worlds)
    valid=[by.get(w,{}) for w in worlds]
    status=[r.get('status','UNRESOLVED') if r.get('eligible',False) else 'UNRESOLVED' for r in valid]
    assert all(s in ['SUPPORTED','REFUTED','UNRESOLVED'] for s in status)
    label='REFUTED' if 'REFUTED' in status else 'SUPPORTED' if all(s=='SUPPORTED' for s in status) else 'UNRESOLVED'
    numeric=all(s!='UNRESOLVED' and r.get('margin') is not None and math.isfinite(float(r['margin'])) for s,r in zip(status,valid))
    values=[float(r['margin']) for s,r in zip(status,valid) if s!='UNRESOLVED' and r.get('margin') is not None and math.isfinite(float(r['margin']))]
    return dict(status=label,classification_valid=label!='UNRESOLVED',margin_valid=numeric,
        margin=min(values) if numeric else None,observed_upper_bound=min(values) if values and not numeric else None,
        worlds=list(worlds),evidence=copy.deepcopy(rows))


def check_record(path, successor=False):
    name='successor_provenance.json' if successor else 'bank_provenance.json'
    r=read(path/name)
    for field,file in [('trace_sha256','trace.jsonl.gz'),('controller_state_sha256','controller_state.json.gz'),
        ('reference_sha256','reference.json'),('qualification_sha256','qualification.json'),
        ('remaining_reference_sha256','remaining_reference_v1.json')]:
        if field in r:assert sha(path/file)==r[field],(path,field)
    assert r['command_barrier']['pending']==r['command_barrier']['extra_ticks']==0
    return r


def capsule(family,path,query,successor=False):
    view=motorway(path,query,successor) if family=='motorway' else pedestrian(path,query)
    key=digest(view);target=OUT/'histories'/str(key+'.json.gz')
    if not target.exists():
        import json
        target.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(target,'wt') as f:json.dump(view,f,allow_nan=False,separators=(',',':'))
    else:
        import json
        with gzip.open(target,'rt') as f:assert digest(json.load(f))==key
    return dict(path=str(target),public_history_sha256=key,sha256=sha(target),
        ticks=len(view['records']),query_s=query)


def initial_motorway():
    base=BULK/'course_motorway_bank_v1';jobs=read(base/'JOBS.json')
    jobs=[j for j in jobs if j['mission22']['role']=='train'];groups=collections.defaultdict(list)
    for j in jobs:groups[j['course_group']['context']].append(j)
    output=[];pending=[]
    for name,members in sorted(groups.items()):
        ap=base/'context_audits'/str(name+'.json')
        if not ap.exists():pending.append(name);continue
        a=read(ap);assert len(members)==a['complete']==12
        records=[];entries=[]
        for job in members:
            path=base/'runs'/job['tag'];assert sha(path/'bank_provenance.json')==a['provenance_sha256'][job['tag']]
            r=check_record(path);assert r['registration_sha256']==sha(base/'REGISTRATION.json')
            eligible=a['matched_history'] and a['valid_safe_prefix'] and r['resolved']
            evidence=dict(world='native_singleton_law',status=r['status'],margin=r['margin'],eligible=bool(eligible),
                tag=job['tag'],provenance_sha256=a['provenance_sha256'][job['tag']])
            entries.append(dict(policy_name=job['policy']['id'],**program('motorway',job['policy']),
                                **aggregate([evidence],['native_singleton_law'])))
            records.append(r)
        h=capsule('motorway',base/'runs'/members[0]['tag'],records[0]['query_s']) if a['matched_history'] else None
        output.append(dict(id='motorway/initial/'+name,family='motorway',query_kind='initial',split='train',
            base_group=members[0]['mission22']['base_group'],entries=entries,history=h,
            public_history_qualified=bool(a['matched_history'] and a['valid_safe_prefix']),
            context_audit=str(ap),context_audit_sha256=sha(ap)))
    return output,pending


def initial_pedestrian():
    from .audit_course_pedestrian_inputs_v1 import audit
    base=BULK/'course_pedestrian_bank_v1';jobs=[j for j in read(base/'JOBS.json') if j['role']=='train']
    groups=collections.defaultdict(list)
    for j in jobs:groups[(j['group']['id'],j['condition']['id'])].append(j)
    output=[];pending=[]
    for (group,condition),members in sorted(groups.items()):
        name=group+'_'+condition;ap=base/'condition_audits'/str(name+'.json')
        if not ap.exists():pending.append(name);continue
        a=read(ap);assert len(members)==a['complete']==36
        records={};inputchecks={}
        for job in members:
            path=base/'B04/runs'/job['tag'];assert sha(path/'bank_provenance.json')==a['provenance_sha256'][job['tag']]
            r=check_record(path);assert r['registration_sha256']==sha(base/'REGISTRATION.json')
            records[job['tag']]=r
            cache=OUT/'full_input_checks'/str(job['tag']+'.json')
            if cache.exists():v=read(cache);assert v['provenance_sha256']==sha(path/'bank_provenance.json')
            else:v=audit(job);write(cache,v)
            inputchecks[job['tag']]=v
        hashes={v['public_history_sha256'] for v in inputchecks.values()}
        common=bool(a['common_observed_history'] and len(hashes)==1 and None not in hashes)
        entries=[];worlds=sorted({j['world']['id'] for j in members})
        for policy in sorted({j['policy']['id'] for j in members}):
            children=[j for j in members if j['policy']['id']==policy];evidence=[]
            for j in children:
                r=records[j['tag']]
                evidence.append(dict(world=j['world']['id'],status=r['status'],margin=r['margin'],
                    eligible=bool(common and r['construction_valid']),tag=j['tag'],
                    provenance_sha256=a['provenance_sha256'][j['tag']]))
            entry=dict(policy_name=policy,**program('pedestrian',children[0]['policy']),**aggregate(evidence,worlds))
            original=next(p['reference'] for p in a['profiles'] if p['policy_id']==policy)
            if common and all(e['eligible'] for e in evidence):
                assert entry['status']==original['status'] and entry['margin']==original['margin']
            entries.append(entry)
        path=base/'B04/runs'/members[0]['tag'];h=capsule('pedestrian',path,records[members[0]['tag']]['query_s']) if common else None
        output.append(dict(id='pedestrian/initial/'+name,family='pedestrian',query_kind='initial',split='train',
            base_group=group,entries=entries,history=h,public_history_qualified=common,
            full_input_hash=next(iter(hashes)) if common else None,context_audit=str(ap),context_audit_sha256=sha(ap)))
    return output,pending


def pairs(profiles):
    """Outcome-blind eligible pairing; align exact programs despite different ordering."""
    output=[]
    for i,j in itertools.combinations(range(len(profiles)),2):
        a,b=profiles[i],profiles[j]
        if (a['family'],a['query_kind'],a['split'])!=(b['family'],b['query_kind'],b['split']):continue
        if not a['public_history_qualified'] or not b['public_history_qualified']:continue
        aa={e['program_key']:k for k,e in enumerate(a['entries'])}
        bb={e['program_key']:k for k,e in enumerate(b['entries'])}
        assert len(aa)==len(a['entries']) and len(bb)==len(b['entries'])
        common=sorted(set(aa)&set(bb))
        if common:output.append(dict(left=i,right=j,entry_indices=[[aa[k],bb[k]] for k in common],
            shared_programs=common,same_independent_group=a['base_group']==b['base_group']))
    return output


def build(name):
    assert name and all(c.isalnum() or c in '-_' for c in name)
    target=OUT/str(name+'.json');assert not target.exists(),'Snapshots are immutable'
    # Original acquisition code/registrations are never edited by this adapter.
    for family in ['course_motorway_bank_v1','course_pedestrian_bank_v1']:
        for source,h in read(BULK/family/'REGISTRATION.json')['sources'].items():assert sha(source)==h,source
    OUT.mkdir(parents=True,exist_ok=True)
    mw,mp=initial_motorway();ped,pp=initial_pedestrian();profiles=mw+ped
    assert profiles and all(p['split']=='train' for p in profiles)
    ppairs=pairs(profiles)
    result=dict(status='PARTIAL_TRAIN_PROFILE_TABLE_NOT_A_TRAINING_RELEASE',profiles=profiles,pairs=ppairs,
        pending_initial_contexts=dict(motorway=mp,pedestrian=pp),
        successor_profiles='Pending separate successor table integration and fresh branch completion',
        rules=dict(no_confirmation_read=True,unknowns_masked=True,exact_program_pairing=True,
            query_actions_excluded_from_history=True,scenario_metadata_not_neural_inputs=True,
            public_task_conditioning='Desired cruise and fixed route/constraints are known task inputs, not hidden actor parameters.'),
        sources={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('course_public_history_v1.py')]},
        scientific_fit_credit=0)
    write(target,result)
    counts=collections.Counter()
    for p in profiles:
        counts[p['family']+'_profiles']+=1
        for e in p['entries']:counts[e['status']]+=1
    report=dict(status=result['status'],table=str(target),sha256=sha(target),counts=dict(counts),
        profile_pairs=len(ppairs),shared_program_comparisons=sum(len(p['entry_indices']) for p in ppairs),
        independent_groups={f:len({p['base_group'] for p in profiles if p['family']==f}) for f in ['motorway','pedestrian']},
        pending_initial_contexts=result['pending_initial_contexts'],scientific_fit_credit=0)
    write(REPORT/str('COURSE_PROFILE_TABLE_'+name.upper()+'.json'),report)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);a=p.parse_args();build(a.snapshot)
