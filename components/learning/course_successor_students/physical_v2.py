"""Owned two-worker CARLA campaign under the fixed-training-budget amendment."""
import argparse
import copy
import os
import subprocess
import sys
import numpy as np
from course_successor_learning.common import ROOT,read,write,sha
from .core_data import BASE,CONFIG,verify_design
from .core_execute import base_job,configure,storage_gate

AMENDMENT=ROOT/'configs/course_successor_students/execution_v2.json'
PHASES=['core','acquisition','checks','pretest','posttest']


def model_phase(phase):return 'core' if phase=='core' else ('post' if phase=='posttest' else 'pre')


def verify(phase):
    cfg=verify_design();kind='CORE' if phase=='core' else 'EXTENSION'
    f=read(BASE/(kind+'_FIXED_IMPLEMENTATION.json'))
    assert f['amendment_sha256']==sha(AMENDMENT)
    for path,value in f['files'].items():assert sha(ROOT/path)==value,path
    selected=read(BASE/(model_phase(phase).upper()+'_FIXED_STUDENTS.json'))
    for path,value in selected['weights'].items():assert sha(BASE/path)==value,path
    assert selected['amendment_sha256']==sha(AMENDMENT)
    return cfg


def assignments(phase):
    cfg=verify(phase);out=BASE/(phase.upper()+'_V2_JOBS.json')
    if phase=='checks':return read(out)
    groups=[g for g in cfg['development_groups'] if g['split']=='train'] if phase=='acquisition' else cfg['test_groups']
    arms=[a['id'] for a in cfg['arms']]+(['reference','always_B'] if phase=='core' else [])
    jobs=[]
    for group in groups:
        for arm in arms:
            for seed in ([None] if arm=='always_B' else cfg['seeds']):
                job=base_job(group);name=arm if seed is None else '%s_seed%d'%(arm,seed)
                if seed is None:policy=copy.deepcopy(next(p for p in cfg['library'] if p['id']=='B'))
                else:
                    params=dict(weights=str(BASE/('models_'+model_phase(phase)+'_v2')/name/'student_numpy.npz'),
                        plans=cfg['plans'],library=cfg['library'],continuations=cfg['aggregation']['continuation_library'])
                    policy=dict(id=name,family='PLAN_SELECTOR' if phase=='core' else 'TWO_DECISION',parameters=params)
                job.update(tag=phase+'_v2_'+group['id']+'_'+name,policy=policy,
                    student_experiment=dict(phase=phase,arm=arm,seed=seed,protocol_sha256=sha(CONFIG),amendment_sha256=sha(AMENDMENT)))
                jobs.append(job)
    assert len(jobs)==(156 if phase=='core' else 108)
    if out.exists():assert read(out)==jobs
    else:write(out,jobs)
    return jobs


def execute(job):
    from base_scenes import runner,runtime
    from motorway_recovery_search import successor
    from course_successor_learning.synchronized import Client
    from course_dynamics_repair import run
    phase=job['student_experiment']['phase']
    if phase=='core':
        from .runtime import policy_factory,PlanSuccessor as Successor
        from .core_audit import replay
    else:
        from .two_decision import policy_factory,TwoDecisionSuccessor as Successor
        from .extension_gate import replay
    storage_gate();path=BASE/'runs'/job['tag']
    if (path/'student_provenance.json').exists():return
    assert not path.exists(),'Retain incomplete physical attempts'
    original=(runner.Policy,runner.connect,successor.Successor)
    client=Client(runtime.connect())
    runner.Policy=policy_factory;runner.connect=lambda:client;successor.Successor=Successor
    run.BASE=BASE;run.CONFIG=CONFIG
    try:run.execute(job)
    finally:runner.Policy,runner.connect,successor.Successor=original
    audit=replay(path)
    initial=read(path/'initial.json')['actors']
    maximum=max(float(np.linalg.norm(a['road_acceleration'])) for a in initial.values())
    write(path/'student_provenance.json',dict(job_sha256=sha(path/'job.json'),trace_sha256=sha(path/'trace.jsonl.gz'),
        replay=audit,amendment_sha256=sha(AMENDMENT),initial_acceleration_max=maximum,
        implementation_sha256=sha(BASE/(('CORE' if phase=='core' else 'EXTENSION')+'_FIXED_IMPLEMENTATION.json')),
        checkpoint_freeze_sha256=sha(BASE/(model_phase(phase).upper()+'_FIXED_STUDENTS.json')),
        command_barrier=dict(batches=client.batch_count,commands=client.command_count,pending=len(client.pending),extra_ticks=0)))


def collect(phase,worker):
    jobs=assignments(phase);logs=BASE/'logs';logs.mkdir(exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_successor_students.physical_v2',phase,'--worker',str(worker)]
    try:
        for offset in range(0,len(jobs),6):
            if (offset//6)%2!=worker:continue
            batch=jobs[offset:offset+6]
            if all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in batch):continue
            with (logs/('%s_runtime%d.log'%(phase,worker))).open('a') as log:
                for operation in ['stop','start']:
                    subprocess.run(command+['--runtime',operation],stdout=log,stderr=subprocess.STDOUT,check=True)
            for j in batch:
                if (BASE/'runs'/j['tag']/'student_provenance.json').exists():continue
                with (logs/(j['tag']+'.log')).open('a') as log:
                    subprocess.run(command+['--one',j['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',j['tag'],flush=True)
    finally:configure(worker).stop()


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=PHASES)
    p.add_argument('--worker',type=int,choices=[0,1],default=0);p.add_argument('--one')
    p.add_argument('--runtime',choices=['start','stop']);p.add_argument('--freeze-only',action='store_true')
    a=p.parse_args();rt=configure(a.worker)
    if a.runtime=='stop':rt.stop();return
    if a.runtime=='start':verify(a.phase);storage_gate();rt.start();return
    if a.freeze_only:assignments(a.phase);return
    if a.one:execute(next(j for j in assignments(a.phase) if j['tag']==a.one));return
    collect(a.phase,a.worker)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
