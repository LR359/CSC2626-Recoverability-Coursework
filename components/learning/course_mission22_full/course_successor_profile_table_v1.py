"""Fresh remaining-horizon profile adapter; never copies initial-query labels.

This extends the initial table with completed TRAIN successor banks. Every mode
class is established by delivered-input equality before any outcome aggregation.
"""
import argparse
import collections
from pathlib import Path
from .course_core_preflight import ROOT,REPORT,read,write,sha
from .course_profile_table_v1 import BULK,OUT,aggregate,program,check_record,capsule,pairs


def verified(path, audit, tag, registration):
    assert sha(path/'successor_provenance.json')==audit['provenance_sha256'][tag]
    r=check_record(path,True)
    assert r['registration_sha256']==sha(registration)
    reference='reference.json' if (path/'reference.json').exists() else 'qualification.json'
    assert sha(path/reference)==r['original_reference_sha256']
    remaining=read(path/'remaining_reference_v1.json')
    assert remaining['remaining_status']==r['status'] and remaining['remaining_margin']==r['margin']
    assert remaining['eligible_for_successor_learning']==r['eligible']
    assert remaining['query_time_s']==r['query_s'] and remaining['horizon_end_s']==28.
    return r


def motorway_profiles():
    base=BULK/'course_motorway_successor_bank_v1';cfg=read(ROOT/'configs/mission22_full/course_motorway_successor_bank_v1.json')
    lookup={p['id']:p for p in cfg['library']};groups=collections.defaultdict(list)
    for j in read(base/'JOBS.json'):
        if j['mission22']['role']=='train':groups[j['mission22']['bank']].append(j)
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
        output.append(dict(id='motorway/successor/'+bank,family='motorway',query_kind='successor',split='train',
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
        if j['role']=='train':groups[j['bank']].append(j)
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
                split='train',base_group=children[0]['group']['id'],entries=entries,public_history_qualified=bool(good),
                history=capsule('pedestrian',base/'B04/runs'/children[0]['tag'],group['query_s'],True) if good else None,
                context_audit=str(ap),context_audit_sha256=sha(ap),compatible_worlds=group['worlds'],
                predecessor_context=children[0]['group']['id']+'_'+children[0]['condition']['id'],
                initial_program=program('pedestrian',children[0]['initial_policy']),
                feedback_interval_s=children[0]['observation_s']))
    return output,pending


def build(snapshot,initial):
    assert all(c.isalnum() or c in '-_' for c in snapshot)
    target=OUT/str(snapshot+'.json');assert not target.exists()
    old=read(OUT/str(initial+'.json'))
    for path,h in old['sources'].items():assert sha(path)==h,path
    assert all(p['split']=='train' for p in old['profiles'])
    for family in ['course_motorway_successor_bank_v1','course_pedestrian_successor_bank_v1']:
        for path,h in read(BULK/family/'REGISTRATION.json')['sources'].items():assert sha(path)==h,path
    mw,mp=motorway_profiles();ped,pp=pedestrian_profiles();profiles=old['profiles']+mw+ped
    result=dict(status='PARTIAL_TRAIN_INITIAL_SUCCESSOR_TABLE_NOT_A_TRAINING_RELEASE',profiles=profiles,pairs=pairs(profiles),
        initial_snapshot=str(OUT/str(initial+'.json')),initial_snapshot_sha256=sha(OUT/str(initial+'.json')),
        pending_initial_contexts=old['pending_initial_contexts'],pending_successor_banks=dict(motorway=mp,pedestrian=pp),
        sources={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('course_profile_table_v1.py'),
            Path(__file__).with_name('course_public_history_v1.py')]},scientific_fit_credit=0,
        rules=dict(no_confirmation_read=True,successor_labels_independently_executed=True,
            full_prefix_masks_retained=True,world_classes_from_inputs_only=True))
    write(target,result)
    report=dict(status=result['status'],table=str(target),sha256=sha(target),initial_profiles=len(old['profiles']),
        motorway_successor_profiles=len(mw),pedestrian_successor_profiles=len(ped),
        pending_successor_banks={k:len(v) for k,v in result['pending_successor_banks'].items()},
        scientific_fit_credit=0)
    write(REPORT/str('COURSE_PROFILE_TABLE_'+snapshot.upper()+'.json'),report);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--initial',required=True)
    a=p.parse_args();build(a.snapshot,a.initial)
