"""Append-only Stage 2 collection on two dedicated CARLA servers."""
import argparse
import os
import subprocess
import sys
from .common import ROOT, BASE, CONFIG, verify
from .protocol import jobs


def configure(worker):
    from base_scenes import runtime
    runtime.PORT=29670+10*worker
    runtime.USERDIR=str(ROOT/('.runtime/carla_successor_'+str(worker)))
    runtime.LOGBASE=BASE/'runtime'/str(runtime.PORT)
    return runtime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,choices=[0,1],default=0)
    parser.add_argument('--one');parser.add_argument('--runtime',choices=['start','stop']);args=parser.parse_args()
    rt=configure(args.worker)
    if args.runtime=='stop':rt.stop();return
    verify()
    if args.runtime=='start':rt.start();return
    assigned=jobs()
    if args.one:
        from course_dynamics_repair import run
        run.BASE=BASE;run.CONFIG=CONFIG
        run.execute(next(j for j in assigned if j['tag']==args.one));return
    command=[str(ROOT/'.venv/bin/python'),'-m','course_successor_learning.run','--worker',str(args.worker)]
    batches=[assigned[i:i+6] for i in range(0,len(assigned),6)]
    try:
        for index,batch in enumerate(batches):
            if index%2!=args.worker:continue
            if all((BASE/'runs'/j['tag']/'reference.json').exists() for j in batch):continue
            with (BASE/'logs'/('worker'+str(args.worker)+'.log')).open('a') as log:
                subprocess.run(command+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run(command+['--runtime','start'],stdout=log,stderr=subprocess.STDOUT,check=True)
            for job in batch:
                with (BASE/'logs'/(job['tag']+'.log')).open('a') as log:
                    subprocess.run(command+['--one',job['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',job['tag'],flush=True)
    finally:
        with (BASE/'logs'/('worker'+str(args.worker)+'.log')).open('a') as log:
            subprocess.run(command+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
