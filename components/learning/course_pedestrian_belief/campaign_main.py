"""Separately registered synchronization revision; original attempts retained."""
import argparse
import os
import subprocess
import sys
import time
from .common import *
from .campaign import configure

def one(manifest,tag,capture=False):
    from . import runner_main as runner
    from base_scenes import runtime
    from .synchronized_vehicle import Client
    from .campaign import one as original
    client=Client(runtime.connect());old=runner.connect;runner.connect=lambda:client
    from . import runner as historical_runner
    old_execute=historical_runner.execute
    historical_runner.execute=runner.execute
    try:original(manifest,tag,capture)
    finally:
        runner.connect=old
        historical_runner.execute=old_execute
    assert not client.pending
    immutable(BASE/'B04/runs'/tag/'command_barrier.json',dict(batches=client.batch_count,
        commands=client.command_count,pending=len(client.pending),extra_ticks=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default=str(CONFIG/'development_v1.json'))
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--one');p.add_argument('--runtime',choices=['start','stop']);p.add_argument('--capture',action='store_true')
    a=p.parse_args();rt=configure(a.worker)
    if a.runtime:return getattr(rt,a.runtime)()
    if a.one:return one(a.manifest,a.one,a.capture)
    jobs=read(a.manifest)['jobs'][a.worker::a.workers];logs=SSD/'logs';logs.mkdir(exist_ok=True,parents=True)
    cmd=[str(ROOT/'.venv/bin/python'),'-m','course_pedestrian_belief.campaign_main','--worker',str(a.worker),'--manifest',a.manifest]
    active=False;count=0
    with (logs/f'sync_worker{a.worker}.log').open('a') as log:
        for j in jobs:
            if (BASE/'B04/runs'/j['tag']/'command_barrier.json').exists():continue
            if not active or count%6==0:
                subprocess.run(cmd+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run(cmd+['--runtime','start'],stdout=log,stderr=subprocess.STDOUT,check=True);active=True
            start=time.time()
            with (logs/f"{j['tag']}.log").open('a') as out:
                rc=subprocess.run(cmd+['--one',j['tag']],stdout=out,stderr=subprocess.STDOUT).returncode
            with (logs/f'attempts_sync{a.worker}.jsonl').open('a') as f:f.write(json.dumps(dict(tag=j['tag'],started=start,ended=time.time(),returncode=rc))+'\n')
            if rc:raise RuntimeError(f"Job failed: {j['tag']}; evidence preserved")
            count+=1;print(j['tag'],'complete',flush=True)
        if active:subprocess.run(cmd+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
