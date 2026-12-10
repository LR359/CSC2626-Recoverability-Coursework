"""Development-only reference profiles, separate from immutable TRAIN tables.

Uses the same native aggregation/public-history semantics as TRAIN V1, with
explicit recorded-role admission before payload reads. Partial snapshots never
release selection. Confirmation is never read and unknowns remain masked.
"""
import argparse
import collections
import gzip
import json
from pathlib import Path

from .common import ROOT,BULK,REPORT,dump as write,sha
from .course_core_preflight import read
from .course_public_history_v1 import digest,motorway,pedestrian
from .course_profile_table_v1 import aggregate,program,pairs,check_record as train_check_record
from .course_successor_profile_table_v1 import verified as train_verified
from .course_observed_future_v2 import require_role

OUT=BULK/'course_development_profiles_v1'


def guard(path):
    family='motorway' if (path/'job.json').exists() else 'pedestrian'
    require_role(path,family,'development')
    return family


def check_record(path,successor=False):
    family=guard(path)
    r=train_check_record(path,successor)
    original=path/('scenario.json' if family=='pedestrian' else 'job.json')
    expected=r['config_sha256' if family=='pedestrian' else 'job_sha256']
    if family=='motorway':
        assert sha(original)==expected,'Recorded role/configuration is not bound to provenance'
    else:
        # The native runner adds only execution metadata to scenario.json.
        # Bind every original field, including the split, to the frozen config.
        config=path.parents[2]/'configs'/(path.name+'.json')
        assert sha(config)==expected
        recorded=read(original);source=read(config)
        assert all(k in recorded and recorded[k]==v for k,v in source.items())
        assert set(recorded)-set(source)<= {'tag','response','config_source'}
        assert recorded['tag']==path.name
        assert recorded['config_source']==dict(path=str(config),sha256=expected)
    return r


def verified(path,audit,tag,registration):
    check_record(path,True)
    return train_verified(path,audit,tag,registration)


def capsule(family,path,query,successor=False):
    guard(path)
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
    jobs=[j for j in jobs if j['mission22']['role']=='development'];groups=collections.defaultdict(list)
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
        output.append(dict(id='motorway/initial/'+name,family='motorway',query_kind='initial',split='development',
            base_group=members[0]['mission22']['base_group'],entries=entries,history=h,
            public_history_qualified=bool(a['matched_history'] and a['valid_safe_prefix']),
            context_audit=str(ap),context_audit_sha256=sha(ap)))
    return output,pending

def initial_pedestrian():
    from .audit_course_pedestrian_inputs_v1 import audit
    base=BULK/'course_pedestrian_bank_v1';jobs=[j for j in read(base/'JOBS.json') if j['role']=='development']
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
        output.append(dict(id='pedestrian/initial/'+name,family='pedestrian',query_kind='initial',split='development',
            base_group=group,entries=entries,history=h,public_history_qualified=common,
            full_input_hash=next(iter(hashes)) if common else None,context_audit=str(ap),context_audit_sha256=sha(ap)))
    return output,pending

def motorway_profiles():
    base=BULK/'course_motorway_successor_bank_v1';cfg=read(ROOT/'configs/mission22_full/course_motorway_successor_bank_v1.json')
    lookup={p['id']:p for p in cfg['library']};groups=collections.defaultdict(list)
    for j in read(base/'JOBS.json'):
        if j['mission22']['role']=='development':groups[j['mission22']['bank']].append(j)
    output=[];pending=[]
    for bank,members in sorted(groups.items()):
        ap=base/'bank_audits'/str(bank+'.json')
        if not ap.exists():pending.append(bank);continue
        a=read(ap);assert a['complete']==len(members)==6
        entries=[];records=[]
        for j in members:
            path=base/'runs'/j['tag'];r=verified(path,a,j['tag'],base/'REGISTRATION.json');records.append(r)
            evidence=dict(world='native_singleton_law',status=r['status'],margin=r['margin'],
                eligible=bool(r['eligible'] and a['matched_history_controller_queue']),tag=j['tag'],
                provenance_sha256=a['provenance_sha256'][j['tag']],remaining_reference_sha256=r['remaining_reference_sha256'])
            child=lookup[j['mission22']['continuation']]
            entries.append(dict(policy_name=child['id'],**program('motorway',child,True),
                **aggregate([evidence],['native_singleton_law'])))
        good=bool(a['matched_history_controller_queue'] and all(r['prefix']['physical_valid'] and r['prefix']['safety_valid'] for r in records))
        output.append(dict(id='motorway/successor/'+bank,family='motorway',query_kind='successor',split='development',
            base_group=members[0]['mission22']['base_group'],entries=entries,
            history=capsule('motorway',base/'runs'/members[0]['tag'],records[0]['query_s'],True) if good else None,
            public_history_qualified=good,context_audit=str(ap),context_audit_sha256=sha(ap),
            predecessor_context=members[0]['course_group']['context'],
            initial_program=members[0]['mission22']['initial_policy'],
            feedback_interval_s=members[0]['post_action_observation_s']))
    return output,pending

def pedestrian_profiles():
    from .course_pedestrian_successor_audit_v1 import compatible_classes
    base=BULK/'course_pedestrian_successor_bank_v1';groups=collections.defaultdict(list)
    for j in read(base/'JOBS.json'):
        if j['role']=='development':groups[j['bank']].append(j)
    output=[];pending=[]
    for bank,members in sorted(groups.items()):
        ap=base/'bank_audits'/str(bank+'.json')
        if not ap.exists():pending.append(bank);continue
        a=read(ap);assert a['complete']==len(members)==18
        by={j['tag']:verified(base/'B04/runs'/j['tag'],a,j['tag'],base/'REGISTRATION.json') for j in members}
        worlds=sorted({j['world']['id'] for j in members});policies=sorted({j['continuation']['id'] for j in members})
        classes=compatible_classes(list(by.values()),worlds,policies)
        assert classes==a['compatible_world_classes']
        for number,group in enumerate(classes):
            children=[j for j in members if j['world']['id'] in group['worlds']];entries=[]
            for policy in policies:
                subset=[j for j in children if j['continuation']['id']==policy];evidence=[]
                for j in subset:
                    r=by[j['tag']]
                    evidence.append(dict(world=j['world']['id'],status=r['status'],margin=r['margin'],eligible=r['eligible'],
                        tag=j['tag'],provenance_sha256=a['provenance_sha256'][j['tag']],
                        remaining_reference_sha256=r['remaining_reference_sha256']))
                e=dict(policy_name=policy,**program('pedestrian',subset[0]['continuation'],True),**aggregate(evidence,group['worlds']))
                original=next(p for p in a['profiles'] if p['public_history_sha256']==group['public_history_sha256'])
                old=next(v['reference'] for v in original['entries'] if v['policy']==policy)
                assert e['status']==old['status'] and e['margin']==old['margin']
                entries.append(e)
            # Prefix masks retain already incurred failure even when a suffix is supported.
            good=all(by[j['tag']]['prefix']['physical_valid'] and by[j['tag']]['prefix']['safety_valid'] for j in children)
            output.append(dict(id='pedestrian/successor/'+bank+'/class%02d'%number,family='pedestrian',query_kind='successor',
                split='development',base_group=children[0]['group']['id'],entries=entries,public_history_qualified=bool(good),
                history=capsule('pedestrian',base/'B04/runs'/children[0]['tag'],group['query_s'],True) if good else None,
                context_audit=str(ap),context_audit_sha256=sha(ap),compatible_worlds=group['worlds'],
                predecessor_context=children[0]['group']['id']+'_'+children[0]['condition']['id'],
                initial_program=program('pedestrian',children[0]['initial_policy']),
                feedback_interval_s=children[0]['observation_s']))
    return output,pending


def validate_roles(profiles,job_sets):
    roles={}
    for family,definitions in job_sets:
        for j in definitions:
            role=j['mission22']['role'] if family=='motorway' else j['role']
            group=j['mission22']['base_group'] if family=='motorway' else j['group']['id']
            previous=roles.setdefault((family,group),role)
            assert previous==role,'Group crosses source splits'
    assert all(p['split']=='development' and roles[(p['family'],p['base_group'])]=='development' for p in profiles)
    assert len({p['id'] for p in profiles})==len(profiles)
    assert all(p['id'].startswith(p['family']+'/'+p['query_kind']+'/') for p in profiles)


def build(snapshot,require_complete=False):
    assert snapshot and all(c.isalnum() or c in '-_' for c in snapshot)
    target=OUT/(snapshot+'.json');assert not target.exists(),'Preserve immutable snapshots'
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[];files=[Path(__file__),Path(__file__).with_name('course_profile_table_v1.py'),
        Path(__file__).with_name('course_successor_profile_table_v1.py'),Path(__file__).with_name('course_public_history_v1.py'),
        Path(__file__).with_name('audit_course_pedestrian_inputs_v1.py'),Path(__file__).with_name('course_observed_future_v2.py')]
    completion={}
    for family in ['motorway','pedestrian']:
        for kind in ['bank','successor_bank']:
            bank=BULK/('course_'+family+'_'+kind+'_v1')
            for path,h in read(bank/'REGISTRATION.json')['sources'].items():assert sha(path)==h,path
            jobs.append((family,read(bank/'JOBS.json')));files.extend([bank/'REGISTRATION.json',bank/'JOBS.json'])
            receipt=bank/'DEVELOPMENT_COMPLETE.json'
            completion[family+'_'+kind]=receipt.exists() and bool(read(receipt)['complete'])
            if completion[family+'_'+kind]:files.append(receipt)
    if require_complete:assert all(completion.values()),'Wait for all four registered development stages'
    mw,mp=initial_motorway();ped,pp=initial_pedestrian();smw,smp=motorway_profiles();sped,spp=pedestrian_profiles()
    profiles=mw+ped+smw+sped;validate_roles(profiles,jobs)
    pending=dict(initial_motorway=mp,initial_pedestrian=pp,successor_motorway=smp,successor_pedestrian=spp)
    counts=dict(collections.Counter(p['family']+'_'+p['query_kind'] for p in profiles))
    full=all(completion.values()) and not any(pending.values())
    if require_complete:assert full
    if full:
        assert len(mw)==len(ped)==16 and len(smw)==64 and len(sped)>=64
    result=dict(status='COMPLETE_DEVELOPMENT_REFERENCE_ACCOUNTING' if full else 'PARTIAL_DEVELOPMENT_REFERENCE_SNAPSHOT',
        profiles=profiles,pairs=pairs(profiles),pending=pending,counts=counts,collector_completion=completion,
        qualified_profiles=sum(p['public_history_qualified'] for p in profiles),
        sources={str(p):sha(p) for p in files},scientific_fit_credit=0,confirmation_accessed=False,
        selection_release=False,training_use_prohibited=True,
        rules=dict(same_reference_semantics_as_train=True,recorded_role_checked_before_payload=True,
            classification_and_numeric_masks_preserved=True,world_classes_from_public_inputs=True),
        scope='Reference extraction only. No model selection or gradient updates. A complete profile/link evaluation protocol remains separately required.')
    write(target,result)
    report={k:v for k,v in result.items() if k not in ['profiles','pairs','sources']}
    report.update(path=str(target),sha256=sha(target),profiles=len(profiles))
    write(REPORT/('COURSE_DEVELOPMENT_PROFILES_'+snapshot.upper()+'.json'),report)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--require-complete',action='store_true')
    a=p.parse_args();build(a.snapshot,a.require_complete)
