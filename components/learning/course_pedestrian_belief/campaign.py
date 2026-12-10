"""Isolated CARLA workers with append-only attempts and qualified receipts."""
import argparse
import os
import subprocess
import sys
import time
from .common import *

def configure(worker):
    from base_scenes import runtime
    runtime.PORT=29800+worker*10
    runtime.USERDIR=str(SSD/'runtime'/f'worker{worker}')
    runtime.LOGBASE=SSD/'runtime'/str(runtime.PORT)
    return runtime

def one(manifest,tag,capture=False):
    cfg=read(manifest);j=next(j for j in cfg['jobs'] if j['tag']==tag)
    assert sha(ROOT/j['config'])==j['sha256']
    for p,h in cfg['source_sha256'].items():assert sha(ROOT/p)==h,p
    path=BASE/'B04/runs'/tag
    from .runner import execute
    from base_scenes.encounter_review import review
    from base_scenes.full_road_review import review as road
    from .terminal_review import review_all,measure
    if not path.exists():execute('B04',j['response'],tag,capture,str(ROOT/j['config']))
    assert read(path/'result.json')['completed'], 'Incomplete attempt requires explicit archived recovery'
    if not (path/'independent_review.json').exists():review(path)
    if not (path/'full_road_review.json').exists():road(path)
    if not (path/'terminal_review.json').exists():review_all([path])
    r=measure(path,cfg['qualification']);write(path/'qualification.json',r)
    print(tag,r['status'],r['margin'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default=str(CONFIG/'preparation_v2.json'))
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--one');p.add_argument('--runtime',choices=['start','stop']);p.add_argument('--capture',action='store_true')
    a=p.parse_args();rt=configure(a.worker)
    if a.runtime:return getattr(rt,a.runtime)()
    if a.one:return one(a.manifest,a.one,a.capture)
    jobs=read(a.manifest)['jobs'][a.worker::a.workers]
    logs=SSD/'logs';logs.mkdir(parents=True,exist_ok=True)
    cmd=[str(ROOT/'.venv/bin/python'),'-m','course_pedestrian_belief.campaign',
         '--worker',str(a.worker),'--manifest',a.manifest]
    active=False;count=0
    with (logs/f'worker{a.worker}.log').open('a') as log:
        for j in jobs:
            if (BASE/'B04/runs'/j['tag']/'qualification.json').exists():continue
            if not active or count%6==0:
                subprocess.run(cmd+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run(cmd+['--runtime','start'],stdout=log,stderr=subprocess.STDOUT,check=True);active=True
            start=time.time()
            with (logs/f"{j['tag']}.log").open('a') as out:
                rc=subprocess.run(cmd+['--one',j['tag']],stdout=out,stderr=subprocess.STDOUT).returncode
            with (logs/f'attempts{a.worker}.jsonl').open('a') as f:
                f.write(json.dumps(dict(tag=j['tag'],started=start,ended=time.time(),returncode=rc))+'\n')
            if rc:raise RuntimeError(f"Job failed: {j['tag']}; evidence preserved")
            count+=1;print(j['tag'],'complete',flush=True)
        if active:subprocess.run(cmd+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
