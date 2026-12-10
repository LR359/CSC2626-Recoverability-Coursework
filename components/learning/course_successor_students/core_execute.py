"""Append-only physical execution of all 12 frozen students on 12 fresh contexts."""
import argparse
import copy
import os
import shutil
import subprocess
import sys
from course_successor_learning.common import ROOT, read, write, sha
from .core_data import BASE, CONFIG, verify_design


def verify():
    cfg=verify_design()
    f=read(BASE/'CORE_IMPLEMENTATION_FREEZE.json')
    assert sha(CONFIG)==f['protocol_sha256']
    for name,value in f['files'].items():
        assert sha(ROOT/name)==value,name
    selected=read(BASE/'CORE_SELECTED_STUDENTS.json')
    assert len(selected['weights'])==12 and selected['protocol_sha256']==sha(CONFIG)
    for name,value in selected['weights'].items():
        assert sha(BASE/name)==value,name
    return cfg


def base_job(group):
    old=read(ROOT/'configs/course_parameter_learning/protocol_v1.json')
    spec=copy.deepcopy(old['base_spec'])
    for actor in spec['actors']:
        if actor['role']=='right_rear_sedan':actor['s_offset_m']+=group['right_rear_delta_m']
        if actor['role']=='right_lead_suv':actor['s_offset_m']+=group['right_lead_delta_m']
    return dict(kind='COURSE_SUCCESSOR_STUDENT',spec=spec,duration=28.,dt=.02,
        ego_speed_kmh=group['ego_speed_kmh'],capture=False,npc_actuator_v2=True,
        origin='cue',observation_delay=0.,command_delay=.65,
        traffic_parameters=dict(right_brake_phase_s=group['right_brake_phase_s']),
        course_group=dict(id=group['base_group'],context=group['id'],split=group.get('split','student_test')),
        course_query='cue')


def assignments():
    cfg=verify();jobs=[]
    for group in cfg['test_groups']:
        for arm in [a['id'] for a in cfg['arms']]+['reference','always_B']:
            for seed in ([None] if arm=='always_B' else cfg['seeds']):
                job=base_job(group)
                name=arm if seed is None else '%s_seed%d'%(arm,seed)
                if seed is None:
                    policy=copy.deepcopy(next(p for p in cfg['library'] if p['id']=='B'))
                else:
                    policy=dict(id=name,family='PLAN_SELECTOR',parameters=dict(
                        weights=str(BASE/'models'/name/'student_numpy.npz'),plans=cfg['plans'],library=cfg['library']))
                job.update(tag='core_'+group['id']+'_'+name,policy=policy,
                    student_experiment=dict(stage='core',arm=arm,seed=seed,protocol_sha256=sha(CONFIG)))
                jobs.append(job)
    assert len(jobs)==156
    out=BASE/'CORE_JOBS.json'
    if out.exists():assert read(out)==jobs
    else:write(out,jobs)
    return jobs


def configure(worker):
    from base_scenes import runtime
    runtime.PORT=29710+10*worker
    runtime.USERDIR=str(ROOT/('.runtime/carla_successor_students_'+str(worker)))
    runtime.LOGBASE=BASE/'runtime'/str(runtime.PORT)
    return runtime


def storage_gate():
    mount=ROOT/'reports/course_successor_students_v1/runs'
    device='/dev/disk/by-uuid/26ca0795-1c2c-460f-b4dd-c1e6f3b88a09'
    assert mount.is_dir() and os.stat(mount).st_dev==os.stat(device).st_rdev, 'Evidence SSD must be mounted'
    assert shutil.disk_usage(mount).free>10*1024**3
    assert shutil.disk_usage(ROOT).free>21*1024**3


def execute(job):
    from base_scenes import runner,runtime
    from motorway_recovery_search import successor
    from course_successor_learning.synchronized import Client
    from course_dynamics_repair import run
    from .runtime import policy_factory,PlanSuccessor
    from .core_audit import replay
    storage_gate()
    path=BASE/'runs'/job['tag']
    if (path/'student_provenance.json').exists():return
    assert not path.exists(), 'Preserve incomplete physical attempts'
    original=(runner.Policy,runner.connect,successor.Successor)
    client=Client(runtime.connect())
    runner.Policy=policy_factory;runner.connect=lambda:client;successor.Successor=PlanSuccessor
    run.BASE=BASE;run.CONFIG=CONFIG
    try:
        run.execute(job)
    finally:
        runner.Policy,runner.connect,successor.Successor=original
    audit=replay(path)
    write(path/'student_provenance.json',dict(job_sha256=sha(path/'job.json'),trace_sha256=sha(path/'trace.jsonl.gz'),
        replay=audit,registration_sha256=sha(BASE/'CORE_IMPLEMENTATION_FREEZE.json'),
        checkpoint_freeze_sha256=sha(BASE/'CORE_SELECTED_STUDENTS.json'),
        command_barrier=dict(batches=client.batch_count,commands=client.command_count,pending=len(client.pending),extra_ticks=0)))


def collect(worker):
    jobs=assignments();logs=BASE/'logs';logs.mkdir(exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_successor_students.core_execute','--worker',str(worker)]
    try:
        for offset in range(0,len(jobs),6):
            if (offset//6)%2!=worker:continue
            batch=jobs[offset:offset+6]
            if all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in batch):continue
            with (logs/('core_runtime%d.log'%worker)).open('a') as log:
                for operation in ['stop','start']:
                    subprocess.run(command+['--runtime',operation],stdout=log,stderr=subprocess.STDOUT,check=True)
            for job in batch:
                if (BASE/'runs'/job['tag']/'student_provenance.json').exists():continue
                with (logs/(job['tag']+'.log')).open('a') as log:
                    subprocess.run(command+['--one',job['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',job['tag'],flush=True)
    finally:configure(worker).stop()


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,choices=[0,1],default=0)
    p.add_argument('--one');p.add_argument('--runtime',choices=['start','stop']);p.add_argument('--freeze-only',action='store_true')
    a=p.parse_args();rt=configure(a.worker)
    if a.runtime=='stop':rt.stop();return
    if a.runtime=='start':verify();storage_gate();rt.start();return
    if a.freeze_only:assignments();return
    if a.one:execute(next(j for j in assignments() if j['tag']==a.one));return
    collect(a.worker)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
