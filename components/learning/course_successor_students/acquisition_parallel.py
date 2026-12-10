"""Run the independent TRAIN acquisition on two additional owned CARLA slots.

This changes only scheduling. Registered jobs, controls, models, seeds, and labels
are unchanged. It can run alongside the longer held-out core panel.
"""
import argparse
import os
import subprocess
import sys
from course_successor_learning.common import ROOT,read,write,sha
from .core_data import BASE
from .physical_v2 import assignments,execute,verify
from .core_execute import configure,storage_gate


def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=[0,1]);p.add_argument('--one')
    p.add_argument('--runtime',choices=['start','stop']);a=p.parse_args()
    logs=BASE/'logs';logs.mkdir(exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_successor_students.acquisition_parallel']
    if a.shard is None:
        receipt=BASE/'ACQUISITION_PARALLEL_SCHEDULING.json'
        value=dict(source_sha256=sha(__file__),slots=[2,3],ports=[29730,29740],
            scope='Scheduling only; independent TRAIN acquisition alongside core TEST. No outcomes shared with fitting or selection.',
            job_manifest_sha256=None)
        assignments('acquisition');value['job_manifest_sha256']=sha(BASE/'ACQUISITION_V2_JOBS.json')
        if receipt.exists():assert read(receipt)==value
        else:write(receipt,value)
        handles=[];processes=[]
        try:
            for shard in [0,1]:
                log=(logs/('acquisition_extra%d.log'%shard)).open('a');handles.append(log)
                processes.append(subprocess.Popen(command+['--shard',str(shard)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT))
            codes=[p.wait() for p in processes];assert all(c==0 for c in codes),codes
        finally:
            for log in handles:log.close()
        write(BASE/'ACQUISITION_EXTRA_COMPLETE.json',dict(complete=True,assigned=108))
        return
    rt=configure(a.shard+2)
    if a.runtime=='stop':rt.stop();return
    verify('acquisition');storage_gate()
    if a.runtime=='start':rt.start();return
    jobs=assignments('acquisition')
    if a.one:execute(next(j for j in jobs if j['tag']==a.one));return
    child=command+['--shard',str(a.shard)]
    try:
        for offset in range(0,len(jobs),6):
            if (offset//6)%2!=a.shard:continue
            batch=jobs[offset:offset+6]
            if all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in batch):continue
            with (logs/('acquisition_extra_runtime%d.log'%a.shard)).open('a') as log:
                for operation in ['stop','start']:
                    subprocess.run(child+['--runtime',operation],stdout=log,stderr=subprocess.STDOUT,check=True)
            for j in batch:
                if (BASE/'runs'/j['tag']/'student_provenance.json').exists():continue
                with (logs/(j['tag']+'.log')).open('a') as log:
                    subprocess.run(child+['--one',j['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',j['tag'],flush=True)
    finally:rt.stop()


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
