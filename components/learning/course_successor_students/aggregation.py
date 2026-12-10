"""One learner-state correction round; past public histories only enter ranking."""
import argparse
import copy
import numpy as np
from course_successor_learning.common import ROOT,read,write,sha,trace
from course_successor_learning.teacher_check import rank,checked_teacher
from course_successor_learning.audit import history_view
from course_successor_learning.prefix_validity import inspect_anchor
from course_comparison.data import descriptor,features
from .core_data import BASE,WORLD,CONFIG
from .two_decision import history


def shortlist(predictions):
    ordered=rank(predictions)
    assert any(p['plan']=='B' for p in ordered)
    return [p['plan'] for p in ordered if p['plan']!='B'][:2]+['B']


def prefix_flags(evidence,end):
    stop=round(end/.02)
    invalid={str(i):v for i,v in evidence['invalid'].items() if int(i)<stop}
    safety={str(i):v for i,v in evidence['safety'].items() if int(i)<stop}
    return dict(physical_valid=not invalid,safety_valid=not safety,invalid=invalid,safety=safety)


def propose():
    import torch
    from course_dynamics_repair.model import WorldModel
    from .physical_v2 import assignments,verify
    verify('acquisition');cfg=read(CONFIG);jobs=assignments('acquisition')
    assert all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in jobs)
    assert not (BASE/'AGGREGATION_PROPOSALS.json').exists()
    torch.set_num_threads(4);models={};world_hashes={};records=[];checks=[]
    descriptors=np.asarray([descriptor(dict(p,parameters=dict(p['parameters'],relative_lateral_start=True)),True)
                            for p in cfg['library']],np.float32)
    for job in jobs:
        path=BASE/'runs'/job['tag'];ref=read(path/'reference.json');rows=trace(path)
        exp=job['student_experiment'];name='%s_seed%d'%(exp['arm'],exp['seed'])
        q=ref['original_query_s'];record=dict(anchor=job['tag'],name=name,context=job['course_group']['context'],
            group=job['course_group']['id'],query_s=q,has_successor=q is not None and q+1.<28.,predictions=[],checks=[],
            trace_sha256=sha(path/'trace.jsonl.gz'))
        if record['has_successor']:
            end=q+1.;view,_=history_view(rows,q,end)
            arm=next(a for a in cfg['arms'] if a['id']==exp['arm'])['world_arm'];key=(arm,exp['seed'])
            if key not in models:
                file=WORLD/'models'/('%s_seed%d'%key)/'model.pt'
                checkpoint=torch.load(file,map_location='cuda',weights_only=False)
                model=WorldModel(99,8,64).cuda().eval();model.load_state_dict(checkpoint['state_dict'])
                models[key]=model;world_hashes[str(file.relative_to(ROOT))]=sha(file)
            with torch.no_grad():
                model=models[key]
                encoded=model.encode(torch.tensor(view['obs'][None],device='cuda'),torch.tensor(view['action'][None],device='cuda'))[:,-1]
                predictions=model.margin(encoded[:,None,:].expand(-1,6,-1),torch.tensor(descriptors[None],device='cuda'))[0].cpu().tolist()
            record['predictions']=[dict(plan=p['id'],prediction=float(v)) for p,v in zip(cfg['library'],predictions)]
            record['checks']=shortlist(record['predictions'])
            record['prefix']=prefix_flags(inspect_anchor(path),end)
            record['successor_s']=end
            for policy in record['checks']:
                child=copy.deepcopy(job)
                child['tag']='check_v2_'+job['tag'][len('acquisition_v2_'):]+'_'+policy
                child['policy']['parameters']['continuation_override']=policy
                child['student_experiment'].update(phase='checks',anchor=job['tag'],continuation=policy)
                checks.append(child)
        records.append(record)
        print('PROPOSE',job['tag'],record['checks'],flush=True)
    write(BASE/'AGGREGATION_PROPOSALS.json',dict(records=records,world_checkpoints=world_hashes,
        assigned_learner_episodes=len(jobs),checks_assigned=len(checks),
        scope='Frozen proposals from current observed histories before accessing new continuation outcomes. No future suffix inputs.'))
    write(BASE/'CHECKS_V2_JOBS.json',checks)


def process():
    from course_transfer import data as matching
    from .physical_v2 import verify
    verify('checks');proposal=read(BASE/'AGGREGATION_PROPOSALS.json');jobs=read(BASE/'CHECKS_V2_JOBS.json')
    assert all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in jobs)
    assert not (BASE/'AGGREGATION_DATASET.json').exists()
    for name,value in proposal['world_checkpoints'].items():assert sha(ROOT/name)==value
    matching.CONFIG=ROOT/'configs/course_successor_learning/stage2_v1.json'
    records=[];arrays={};details=[]
    for p in proposal['records']:
        path=BASE/'runs'/p['anchor'];rows=trace(path);assert sha(path/'trace.jsonl.gz')==p['trace_sha256']
        key=p['anchor']+'_successor';outcomes={};selection=None
        if p['has_successor']:
            arrays[key],times=history(rows,p['query_s'],p['successor_s'])
            for plan in p['checks']:
                job=next(j for j in jobs if j['student_experiment']['anchor']==p['anchor'] and j['student_experiment']['continuation']==plan)
                child=BASE/'runs'/job['tag'];ref=read(child/'reference.json');childrows=trace(child)
                alignment=matching.match(childrows,rows,p['successor_s'])
                alignment['matched'] &= abs(ref['original_query_s']-p['query_s'])<1e-8
                switches=[e for e in read(child/'events.json') if e['event']=='executed_prefix_successor' and e.get('trigger')=='student_observed_successor']
                exact=len(switches)==1 and abs(switches[0]['time_s']-p['successor_s'])<1e-8
                proven=read(child/'student_provenance.json')
                outcomes[plan]=dict(plan=plan,tag=job['tag'],resolved=bool(ref['resolved'] and alignment['matched'] and exact
                    and p['prefix']['physical_valid'] and p['prefix']['safety_valid'] and proven['initial_acceleration_max']<=20.),
                    physical_resolved=ref['resolved'],margin=ref['margin'],progress_m=ref['progress_m'],
                    physical_status=ref['status'],alignment=alignment,exact_successor_time=exact,
                    reference_sha256=sha(child/'reference.json'),ego_contact=ref['ego_contact'],episode_seconds=28.)
            teacher=checked_teacher(p['predictions'],lambda plan:outcomes[plan],fallback='B')
            assert [r['plan'] for r in teacher['checked']]==p['checks']
            selection=teacher['selected']
        else:
            # Retain the assigned trajectory with no positive target. This row is
            # never used for training; its sole observed frame supports accounting.
            arrays[key]=np.r_[features(rows[0]['observation'],.65)[0],0.][None].astype(np.float32)
            times=[rows[0]['pre_time_s']];teacher=dict(selected=None,checks=0,reason='Successor not reached')
        records.append(dict(id=key,context=p['context'],group=p['group'],split='train',head=1,source='learner',
            reference=None,targets={p['name']:selection},teacher=teacher,sample_times=times,
            has_successor=p['has_successor'],prefix=p.get('prefix'),anchor=p['anchor']))
        details.append(dict(anchor=p['anchor'],name=p['name'],teacher=teacher,outcomes=outcomes))
        print('CHECKED',p['anchor'],selection,flush=True)
    np.savez_compressed(str(BASE/'aggregation_histories.npz'),**arrays)
    write(BASE/'AGGREGATION_DATASET.json',dict(records=records,arrays_sha256=sha(BASE/'aggregation_histories.npz'),
        proposals_sha256=sha(BASE/'AGGREGATION_PROPOSALS.json'),assigned=len(records),
        positive_targets=sum(next(iter(r['targets'].values())) is not None for r in records),
        scope='All assigned learner states retained. Unknown/invalid/no-support states have no positive target. Full 28-second outcomes include prefix violations.'))
    write(BASE/'AGGREGATION_CHECK_RESULTS.json',dict(records=details,checks=len(jobs),physical_simulation_seconds=28*len(jobs)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['propose','process']);a=p.parse_args()
    propose() if a.action=='propose' else process()
