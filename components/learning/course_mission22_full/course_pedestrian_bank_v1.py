"""Full-horizon causal pedestrian bank with measured-history qualification."""
import argparse
import collections
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from .course_core_preflight import ROOT, REPORT, read, write, sha
from .course_pedestrian_bank_design_v1 import design,assignments,scenario
from .course_pedestrian_policy_v1 import PedestrianResponse

OUT=Path('/mnt/recoverability/Recoverability_Project/coursework/course_mission22_full_v1/course_pedestrian_bank_v1')
CONFIG=ROOT/'configs/mission22_full/course_pedestrian_bank_v1.json'
REG=REPORT/'COURSE_PEDESTRIAN_BANK_REGISTRATION_V1.json'
TEMPLATE=ROOT/'configs/course_pedestrian_timing/cross_then_pause_early.json'


def storage():
    d=shutil.disk_usage(OUT)
    assert d.free>=.2*d.total and shutil.disk_usage(ROOT).free>=21*2**30
    assert os.stat(OUT).st_dev==os.stat('/dev/disk/by-uuid/26ca0795-1c2c-460f-b4dd-c1e6f3b88a09').st_rdev


def configure():
    from base_scenes import runtime
    runtime.PORT=32620;runtime.USERDIR=str(OUT/'runtime/user');runtime.LOGBASE=OUT/'runtime/logs'
    return runtime


def register():
    if REG.exists() or CONFIG.exists():raise FileExistsError('Preserve registration')
    qualification=REPORT/'COURSE_PEDESTRIAN_POLICY_QUALIFICATION_V1.json'
    q=read(qualification);assert q['status']=='PASS_CANONICAL_REPLAY_AND_EXPANDED_PUBLIC_INTERFACE'
    for name,digest in q['source_sha256'].items():assert sha(name)==digest
    cfg=design();cfg['qualification']=read(ROOT/'configs/course_pedestrian_timing/qualification_v1.json')['qualification']
    jobs=assignments(cfg);assert len(jobs)==2304
    OUT.mkdir(parents=True,exist_ok=True);storage();disk=shutil.disk_usage(OUT)
    assert disk.free-cfg['evidence_budget_gib']*2**30>=.2*disk.total
    write(CONFIG,cfg);write(OUT/'JOBS.json',jobs)
    files=[Path(__file__),CONFIG,TEMPLATE,OUT/'JOBS.json',qualification,Path(__file__).with_name('course_core_preflight.py')]
    files += [Path(__file__).with_name(n+'.py') for n in ['course_pedestrian_policy_v1','course_pedestrian_bank_design_v1','course_pedestrian_tracker_v1']]
    for folder in ['course_pedestrian_belief','course_pedestrian_timing','course_pedestrian','base_scenes',
                   'motorway_recovery_search','research_selection/engine','video_replica_1034']:
        files.extend((ROOT/folder).glob('*.py'))
    reg=dict(status='REGISTERED_BEFORE_FRESH_PEDESTRIAN_BANK',created_unix=time.time(),sources={str(p):sha(p) for p in files},
        independent_base_groups=32,worlds=3,timing_conditions=2,policies_per_condition=12,
        assignments=cfg['executions'],confirmation_locked=True,
        continuous_native_controller_logging=True,controller_physical_gate='Every execution must replay all 1400 request/control/memory transitions exactly.',
        expansion=dict(extra_initial_executions=1152,reason=cfg['expansion_reason'],evidence_budget_gib=10.,does_not_reduce_other_mission_assignments=True),
        scientific_fit_credit=0)
    write(REG,reg);write(OUT/'REGISTRATION.json',reg);print('REGISTERED_PEDESTRIAN_BANK',cfg['executions'],flush=True)


def verify():
    r=read(REG)
    for name,digest in r['sources'].items():assert sha(name)==digest,name
    storage();return read(CONFIG),read(OUT/'JOBS.json')


def run_one(tag):
    cfg,jobs=verify();job=next(j for j in jobs if j['tag']==tag)
    assert job['role'] in ['train','development'],'Confirmation remains locked'
    rt=configure();path=OUT/'B04/runs'/tag;assert not path.exists(),'Preserve incomplete attempts'
    spec=scenario(read(TEMPLATE),cfg,job);spec_path=OUT/'configs'/str(tag+'.json');write(spec_path,spec)
    from course_pedestrian_belief import runner_main as runner,control,audit
    from course_pedestrian_belief.synchronized_vehicle import Client
    from base_scenes.encounter_review import review
    from base_scenes.full_road_review import review as road_review
    from course_pedestrian_belief.terminal_review import review_all,measure
    from .course_pedestrian_tracker_v1 import RecordedTracker,save_and_replay
    control.GateResponse=PedestrianResponse;audit.GateResponse=PedestrianResponse
    RecordedTracker.instances=[];runner.Tracker=RecordedTracker
    (OUT/'B04').mkdir(exist_ok=True);client=Client(rt.connect());runner.connect=lambda:client;runner.BASE=OUT
    runner.execute('B04','nominal',tag,False,str(spec_path))
    controller=save_and_replay(path)
    review(path);road_review(path);review_all([path]);reference=measure(path,cfg['qualification']);write(path/'qualification.json',reference)
    with gzip.open(str(path/'trace.jsonl.gz'),'rt') as stream:rows=[json.loads(line) for line in stream]
    arrays=audit.arrays(rows,28.);q=reference['query_s']
    if q is not None:
        n=int(np.searchsorted(arrays['time'],q+1.e-8));arrays={k:v[:n] for k,v in arrays.items()}
    np.savez_compressed(str(path/'prefix.npz'),**arrays)
    assert not client.pending and reference['delivery_replay_exact'] and reference['policy_replay_max_error']<1.e-9
    receipt=dict(registration_sha256=sha(REG),config_sha256=sha(spec_path),trace_sha256=sha(path/'trace.jsonl.gz'),
        qualification_sha256=sha(path/'qualification.json'),prefix_sha256=sha(path/'prefix.npz'),
        controller_state_sha256=sha(path/'controller_state.json.gz'),controller_replay=controller,
        command_barrier=dict(batches=client.batch_count,commands=client.command_count,pending=0,extra_ticks=0),
        query_s=q,status=reference['status'],margin=reference['margin'],construction_valid=reference['construction_valid'],
        policy_id=job['policy']['id'],world_id=job['world']['id'],condition=job['condition']['id'],base_group=job['group']['id'])
    write(path/'bank_provenance.json',receipt)
    print('PEDESTRIAN_BANK_COMPLETE',tag,reference['status'],flush=True)


def view(job):
    path=OUT/'B04/runs'/job['tag'];receipt=read(path/'bank_provenance.json')
    assert sha(path/'prefix.npz')==receipt['prefix_sha256']
    with np.load(str(path/'prefix.npz'),allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    return receipt,arrays


def matched(a,b,q):
    from course_pedestrian.smoke_audit import compare
    ar,aa=a;br,ba=b
    if ar['query_s'] is None or br['query_s'] is None:return dict(matched=False,reason='NO_QUERY')
    end=ar['query_s'];tol=dict(time_tolerance_s=1.e-7,ego_position_tolerance_m=q['ego_position_tolerance_m'],
        ego_speed_tolerance_mps=q['ego_speed_tolerance_mps'],normalized_feature_max_difference=q['feature_tolerance'],command_max_difference=q['control_tolerance'])
    result=compare(aa,ba,end,tol)
    result['query_equal']=abs(br['query_s']-end)<1.e-7
    same_shape=aa['obs'][-1].shape==ba['obs'][-1].shape
    result['query_observation_match']=same_shape and bool(np.array_equal(aa['mask'][-1],ba['mask'][-1])) and float(np.max(np.abs(aa['obs'][-1]-ba['obs'][-1])))<=q['feature_tolerance']
    result['matched']=result['matched'] and result['query_equal'] and result['query_observation_match']
    return result


def review_condition(group,condition,jobs,cfg):
    selected=[j for j in jobs if j['group']['id']==group and j['condition']['id']==condition]
    assert len(selected)==36
    views={j['tag']:view(j) for j in selected};checks={};anchors={}
    for world in cfg['worlds']:
        bank=[j for j in selected if j['world']==world];anchor=next(j for j in bank if j['policy']['id']=='nominal')
        anchors[world['id']]=views[anchor['tag']]
        for job in bank:checks[job['tag']]=matched(views[anchor['tag']],views[job['tag']],cfg['qualification'])
    world_checks={}
    keys=sorted(anchors)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:world_checks[a+'/'+b]=matched(anchors[a],anchors[b],cfg['qualification'])
    common=all(r['matched'] for r in checks.values()) and all(r['matched'] for r in world_checks.values())
    profiles=[]
    from course_pedestrian.contract import aggregate_modes
    for policy in sorted({j['policy']['id'] for j in selected}):
        members=[j for j in selected if j['policy']['id']==policy]
        evidence={j['world']['id']:views[j['tag']][0] for j in members}
        profile=aggregate_modes(evidence,keys) if common else dict(status='UNRESOLVED',margin=None,classification_resolved=False,margin_resolved=False)
        profiles.append(dict(policy_id=policy,reference=profile,evidence_tags=[j['tag'] for j in members]))
    result=dict(group=group,condition=condition,complete=36,candidate_history_checks=checks,world_history_checks=world_checks,
        common_observed_history=common,profiles=profiles,construction_valid=sum(v[0]['construction_valid'] for v in views.values()),
        provenance_sha256={j['tag']:sha(OUT/'B04/runs'/j['tag']/'bank_provenance.json') for j in selected})
    path=OUT/'condition_audits'/str(group+'_'+condition+'.json')
    if path.exists():assert read(path)==result
    else:write(path,result)
    assert all(r['matched'] for r in checks.values()),'Candidate histories differ; preserve and diagnose'
    print('PEDESTRIAN_CONDITION_COMPLETE',group,condition,'common_worlds',common,flush=True)


def collect(stage):
    cfg,jobs=verify();selected=[j for j in jobs if j['role']==stage];assert len(selected)==576
    (OUT/'logs').mkdir(exist_ok=True);command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_mission22_full.course_pedestrian_bank_v1']
    with (OUT/'collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(status='RUNNING',pid=os.getpid(),stage=stage,assigned=len(selected),completed=[],confirmation_locked=True)
        write(OUT/'COLLECTION_STATUS.json',status)
        try:
            for offset in range(0,len(selected),12):
                batch=selected[offset:offset+12]
                if not all((OUT/'B04/runs'/j['tag']/'bank_provenance.json').exists() for j in batch):
                    with (OUT/'logs/runtime.log').open('a') as log:
                        for op in ['stop','start']:subprocess.run(command+[op],stdout=log,stderr=subprocess.STDOUT,check=True)
                    for job in batch:
                        if (OUT/'B04/runs'/job['tag']/'bank_provenance.json').exists():continue
                        status['active_job']=job['tag'];write(OUT/'COLLECTION_STATUS.json',status)
                        with (OUT/'logs'/str(job['tag']+'.log')).open('a') as log:
                            subprocess.run(command+['one','--tag',job['tag']],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
                        status['completed'].append(job['tag']);write(OUT/'COLLECTION_STATUS.json',status)
                        print('COLLECTED',job['tag'],flush=True)
                if (offset+12)%36==0:review_condition(batch[0]['group']['id'],batch[0]['condition']['id'],jobs,cfg)
            write(OUT/str(stage.upper()+'_COMPLETE.json'),dict(assigned=len(selected),registration_sha256=sha(REG),complete=True))
            status['status']='STAGE_COMPLETE';write(OUT/'COLLECTION_STATUS.json',status)
        except Exception as error:
            status.update(status='FAILED',error=repr(error));write(OUT/'COLLECTION_STATUS.json',status);raise
        finally:
            with (OUT/'logs/runtime.log').open('a') as log:subprocess.run(command+['stop'],stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','collect','one','start','stop'])
    p.add_argument('--stage',choices=['train','development'],default='train');p.add_argument('--tag');a=p.parse_args()
    if a.phase=='register':register()
    elif a.phase in ['start','stop']:verify();getattr(configure(),a.phase)()
    elif a.phase=='one':run_one(a.tag)
    else:collect(a.stage)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
