"""Four owned CARLA workers; append-only raw traces on the project SSD."""
import argparse
import os
import subprocess
import sys
import numpy as np
from .common import ROOT, BASE, CONFIG, read, write, sha, trace, verify


def configure(worker):
    from base_scenes import runtime
    runtime.PORT=30310+10*worker
    runtime.USERDIR=str(ROOT/('.runtime/carla_mission17_'+str(worker)))
    runtime.LOGBASE=BASE/'runtime'/str(runtime.PORT)
    return runtime


def storage():
    from course_successor_students.core_execute import storage_gate
    storage_gate()
    assert os.stat(BASE/'runs').st_dev==os.stat('/dev/disk/by-uuid/26ca0795-1c2c-460f-b4dd-c1e6f3b88a09').st_rdev


def replay(path):
    from course_transfer.adapter import Adapter
    from .runtime import policy_factory, PostActionSuccessor
    job=read(path/'job.json')['job']
    a=Adapter(dict(job,policy=dict(family='B',parameters={})),read(path/'physics.json'))
    a.policy=policy_factory(job['policy'],job['ego_speed_kmh']/3.6)
    a.successor=PostActionSuccessor(job)
    maxima=dict(request=0.,control=0.,memory=0.,queue=0.)
    rows=trace(path)
    for row in rows:
        request, command, info=a.step(row['pre_time_s'],row['observation'])
        original=row['control_info']['ego'];pending=original['queue']
        target=original.get('raw_request') or (pending[-1]['request'] if pending else original['request'])
        maxima['request']=max(maxima['request'],*[abs(request[k]-target[k]) for k in ['ax','target_d']])
        maxima['control']=max(maxima['control'],*[abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer']])
        assert len(a.pending)==len(pending)
        for x,y in zip(a.pending,pending):
            maxima['queue']=max(maxima['queue'],abs(x['apply_s']-y['apply_s']),abs(x['generated_s']-y['generated_s']),
                *[abs(x['request'][k]-y['request'][k]) for k in ['ax','target_d']])
        if info:maxima['memory']=max(maxima['memory'],*[abs(info[k]-original[k]) for k in ['filtered_ax','integral']])
        assert a.query==row['policy_state']['query'] and a.release==row['policy_state']['release']
    assert max(maxima.values())<=1e-9,maxima
    assert a.successor.second_done
    events=[e for e in read(path/'events.json') if e.get('trigger')=='timing_pilot_successor']
    assert len(events)==1 and events[0]==a.successor.events[-1]
    return dict(frames=len(rows),maximum_errors=maxima,pass_=True,event=events[0],trace_sha256=sha(path/'trace.jsonl.gz'))


def execute(job):
    from base_scenes import runner,runtime
    from motorway_recovery_search import successor
    from course_successor_learning.synchronized import Client
    from course_dynamics_repair import run
    from .runtime import policy_factory,PostActionSuccessor
    verify();storage();path=BASE/'runs'/job['tag']
    if job['mission17']['split']=='confirmation':
        assert (BASE/'CONFIRMATION_FREEZE.json').exists(), 'No confirmation before model/student freeze'
    if (path/'provenance.json').exists():return
    assert not path.exists(),'Preserve incomplete attempts: '+str(path)
    original=(runner.Policy,runner.connect,successor.Successor,runner.execute)
    client=Client(runtime.connect())
    runner.Policy=policy_factory;runner.connect=lambda:client;successor.Successor=PostActionSuccessor
    from .hooks import make_hook
    runner.execute=lambda job:original[3](job,decision_hook=make_hook(job))
    run.BASE=BASE;run.CONFIG=CONFIG
    try:run.execute(job)
    finally:runner.Policy,runner.connect,successor.Successor,runner.execute=original
    audit=replay(path)
    maximum=max(float(np.linalg.norm(a['road_acceleration'])) for a in read(path/'initial.json')['actors'].values())
    write(path/'provenance.json',dict(job_sha256=sha(path/'job.json'),trace_sha256=sha(path/'trace.jsonl.gz'),
        reference_sha256=sha(path/'reference.json'),replay=audit,initial_acceleration_max=maximum,
        registration_sha256=sha(BASE/'REGISTRATION.json'),
        command_barrier=dict(batches=client.batch_count,commands=client.command_count,pending=len(client.pending),extra_ticks=0)))


def assigned(stage):
    if stage in ['students','demos']:
        return read(BASE/(stage.upper()+'_JOBS.json'))
    jobs=read(BASE/'JOBS.json')
    if stage=='confirmation':return [j for j in jobs if j['mission17']['split']=='confirmation']
    if stage=='preflight':
        first=next(j['course_group']['context'] for j in jobs if j['mission17']['split']=='train')
        return [j for j in jobs if j['course_group']['context']==first]
    return [j for j in jobs if j['mission17']['split'] in ['train','validation']]


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,choices=range(4));p.add_argument('--one')
    p.add_argument('--runtime',choices=['start','stop'])
    p.add_argument('--stage',choices=['preflight','development','confirmation','students','demos'],default='development')
    a=p.parse_args()
    jobs=assigned(a.stage)
    cmd=[str(ROOT/'.venv/bin/python'),'-u','-m','course_post_action_learning.physical','--stage',a.stage]
    if a.worker is None:
        verify();handles=[];processes=[]
        try:
            for w in range(4):
                h=(BASE/'logs'/('worker%d.log'%w)).open('a');handles.append(h)
                processes.append(subprocess.Popen(cmd+['--worker',str(w)],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT))
            codes=[q.wait() for q in processes];assert not any(codes),codes
        finally:
            for h in handles:h.close()
        assert all((BASE/'runs'/j['tag']/'provenance.json').exists() for j in jobs)
        write(BASE/(a.stage.upper()+'_COMPLETE.json'),dict(assigned=len(jobs),complete=True,jobs_sha256=sha(BASE/'JOBS.json')))
        return
    rt=configure(a.worker)
    if a.runtime=='stop':rt.stop();return
    verify();storage()
    if a.runtime=='start':rt.start();return
    if a.one:execute(next(j for j in jobs if j['tag']==a.one));return
    cmd+=['--worker',str(a.worker)]
    try:
        for offset in range(0,len(jobs),6):
            if (offset//6)%4!=a.worker:continue
            batch=jobs[offset:offset+6]
            if all((BASE/'runs'/j['tag']/'provenance.json').exists() for j in batch):continue
            with (BASE/'logs'/('runtime%d.log'%a.worker)).open('a') as h:
                for op in ['stop','start']:subprocess.run(cmd+['--runtime',op],stdout=h,stderr=subprocess.STDOUT,check=True)
            for j in batch:
                if (BASE/'runs'/j['tag']/'provenance.json').exists():continue
                with (BASE/'logs'/(j['tag']+'.log')).open('a') as h:subprocess.run(cmd+['--one',j['tag']],stdout=h,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',j['tag'],flush=True)
    finally:rt.stop()

if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
