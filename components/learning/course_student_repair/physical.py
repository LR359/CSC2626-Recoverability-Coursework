"""Versioned validation and conditional confirmation executions; old runner unchanged."""
import argparse,os,subprocess,sys
import numpy as np
from .common import ROOT,BASE,OLD,CONFIG,read,write,sha

def verify():
    from course_successor_students.physical_v2 import verify as old_verify
    old_verify('acquisition')
    f=read(BASE/'PHYSICAL_FREEZE.json')
    assert sha(CONFIG)==f['protocol_sha256']
    for p,h in f['sources'].items():assert sha(ROOT/p)==h,p
    for p,h in f['weights'].items():assert sha(ROOT/p)==h,p
    return f

def configure(worker):
    from base_scenes import runtime
    runtime.PORT=29910+10*worker
    runtime.USERDIR=str(ROOT/('.runtime/carla_student_repair_'+str(worker)))
    runtime.LOGBASE=BASE/'runtime'/str(runtime.PORT)
    return runtime

def storage():
    from course_successor_students.core_execute import storage_gate
    storage_gate()
    assert os.stat(BASE/'runs').st_dev==os.stat('/dev/disk/by-uuid/26ca0795-1c2c-460f-b4dd-c1e6f3b88a09').st_rdev

def execute(job):
    from base_scenes import runner,runtime
    from motorway_recovery_search import successor
    from course_successor_learning.synchronized import Client
    from course_dynamics_repair import run
    from course_successor_students.two_decision import policy_factory,TwoDecisionSuccessor
    from course_successor_students.extension_gate import replay
    verify();storage();path=BASE/'runs'/job['tag']
    if (path/'student_provenance.json').exists():return
    assert not path.exists(),'Preserve incomplete attempts: '+str(path)
    original=(runner.Policy,runner.connect,successor.Successor)
    client=Client(runtime.connect())
    runner.Policy=policy_factory;runner.connect=lambda:client;successor.Successor=TwoDecisionSuccessor
    run.BASE=BASE;run.CONFIG=CONFIG
    try:run.execute(job)
    finally:runner.Policy,runner.connect,successor.Successor=original
    audit=replay(path);initial=read(path/'initial.json')['actors']
    maximum=max(float(np.linalg.norm(a['road_acceleration'])) for a in initial.values())
    write(path/'student_provenance.json',dict(job_sha256=sha(path/'job.json'),trace_sha256=sha(path/'trace.jsonl.gz'),
        replay=audit,initial_acceleration_max=maximum,physical_freeze_sha256=sha(BASE/'PHYSICAL_FREEZE.json'),
        weights_sha256=sha(job['policy']['parameters']['weights']),
        command_barrier=dict(batches=client.batch_count,commands=client.command_count,pending=len(client.pending),extra_ticks=0)))

def main():
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('--worker',type=int,choices=range(4));p.add_argument('--one');p.add_argument('--runtime',choices=['start','stop']);a=p.parse_args()
    jobs=read(BASE/(a.phase.upper()+'_JOBS.json'))
    cmd=[str(ROOT/'.venv/bin/python'),'-u','-m','course_student_repair.physical',a.phase]
    if a.worker is None:
        verify();handles=[];ps=[]
        try:
            for w in range(4):
                h=(BASE/'logs'/(a.phase+'_worker%d.log'%w)).open('a');handles.append(h)
                ps.append(subprocess.Popen(cmd+['--worker',str(w)],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT))
            codes=[q.wait() for q in ps];assert not any(codes),codes
        finally:
            for h in handles:h.close()
        assert all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in jobs)
        write(BASE/(a.phase.upper()+'_COMPLETE.json'),dict(assigned=len(jobs),complete=True,manifest_sha256=sha(BASE/(a.phase.upper()+'_JOBS.json'))))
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
            if all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in batch):continue
            with (BASE/'logs'/(a.phase+'_runtime%d.log'%a.worker)).open('a') as h:
                for op in ['stop','start']:subprocess.run(cmd+['--runtime',op],stdout=h,stderr=subprocess.STDOUT,check=True)
            for j in batch:
                if (BASE/'runs'/j['tag']/'student_provenance.json').exists():continue
                with (BASE/'logs'/(j['tag']+'.log')).open('a') as h:subprocess.run(cmd+['--one',j['tag']],stdout=h,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',j['tag'],flush=True)
    finally:rt.stop()

if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
