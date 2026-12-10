"""Owned CARLA workers, unmodified reference contract, exact controller replay."""
import argparse
import os
import subprocess
import sys
import numpy as np
from .pilot_common import ROOT, BASE, CONFIG, read, write, sha, verify


def configure(worker):
    from base_scenes import runtime
    runtime.PORT=30610+worker*10
    runtime.USERDIR=str(ROOT/('.runtime/carla_mission20_'+str(worker)))
    runtime.LOGBASE=BASE/'runtime'/str(runtime.PORT)
    return runtime


def storage():
    from course_successor_students.core_execute import storage_gate
    storage_gate()
    device='/dev/disk/by-uuid/26ca0795-1c2c-460f-b4dd-c1e6f3b88a09'
    assert os.stat(BASE/'runs').st_dev==os.stat(device).st_rdev


def execute(job):
    from base_scenes import runner, runtime
    from motorway_recovery_search import successor
    from course_successor_learning.synchronized import Client
    from course_dynamics_repair import run
    from course_post_action_learning.runtime import policy_factory, PostActionSuccessor
    from .pilot_replay import replay
    verify();storage();path=BASE/'runs'/job['tag']
    if (path/'provenance.json').exists():return
    assert not path.exists(), 'Incomplete attempt preserved: '+str(path)
    original=(runner.Policy,runner.connect,successor.Successor)
    client=Client(runtime.connect())
    runner.Policy=policy_factory;runner.connect=lambda:client;successor.Successor=PostActionSuccessor
    run.BASE=BASE;run.CONFIG=CONFIG
    try:run.execute(job)
    finally:runner.Policy,runner.connect,successor.Successor=original
    audit=replay(path)
    maximum=max(float(np.linalg.norm(a['road_acceleration'])) for a in read(path/'initial.json')['actors'].values())
    write(path/'provenance.json',dict(job_sha256=sha(path/'job.json'),trace_sha256=sha(path/'trace.jsonl.gz'),
        reference_sha256=sha(path/'reference.json'),replay=audit,initial_acceleration_max=maximum,
        registration_sha256=sha(BASE/'REGISTRATION.json'),
        command_barrier=dict(batches=client.batch_count,commands=client.command_count,pending=len(client.pending),extra_ticks=0)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=range(4));parser.add_argument('--one')
    parser.add_argument('--runtime',choices=['start','stop'])
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    jobs=read(BASE/'JOBS.json')
    if args.preflight:jobs=jobs[:48]
    command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_structured_targets.pilot_physical']
    if args.preflight:command+=['--preflight']
    if args.worker is None:
        verify();storage();handles=[];processes=[]
        try:
            for worker in range(4):
                handle=(BASE/'logs'/('worker%d.log'%worker)).open('a');handles.append(handle)
                processes.append(subprocess.Popen(command+['--worker',str(worker)],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT))
            codes=[p.wait() for p in processes]
            assert not any(codes),codes
        finally:
            for h in handles:h.close()
        assert all((BASE/'runs'/j['tag']/'provenance.json').exists() for j in jobs)
        write(BASE/('PREFLIGHT_COMPLETE.json' if args.preflight else 'COLLECTION_COMPLETE.json'),dict(assigned=len(jobs),complete=True,jobs_sha256=sha(BASE/'JOBS.json')))
        return
    rt=configure(args.worker)
    if args.runtime=='stop':rt.stop();return
    verify();storage()
    if args.runtime=='start':rt.start();return
    if args.one:execute(next(j for j in jobs if j['tag']==args.one));return
    command+=['--worker',str(args.worker)]
    try:
        for offset in range(0,len(jobs),12):
            if (offset//12)%4!=args.worker:continue
            batch=jobs[offset:offset+12]
            if all((BASE/'runs'/j['tag']/'provenance.json').exists() for j in batch):continue
            with (BASE/'logs'/('runtime%d.log'%args.worker)).open('a') as h:
                for op in ['stop','start']:subprocess.run(command+['--runtime',op],stdout=h,stderr=subprocess.STDOUT,check=True)
            for job in batch:
                if (BASE/'runs'/job['tag']/'provenance.json').exists():continue
                with (BASE/'logs'/(job['tag']+'.log')).open('a') as h:
                    subprocess.run(command+['--one',job['tag']],stdout=h,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',job['tag'],flush=True)
    finally:rt.stop()

if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
