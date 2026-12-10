"""Append-only jobs on two owned CARLA servers; empty-server restart each six jobs."""
import argparse,os,subprocess,sys
from .common import *
from .protocol import jobs

def configure(worker):
 from base_scenes import runtime
 runtime.PORT=29630+10*worker;runtime.USERDIR=str(ROOT/('.runtime/carla_transfer_'+str(worker)));runtime.LOGBASE=BASE/'runtime'/str(runtime.PORT)
 return runtime

def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--stage',default='development');p.add_argument('--one');p.add_argument('--runtime');a=p.parse_args()
 rt=configure(a.worker)
 assert sha(CONFIG)==read(BASE/'FREEZE.json')['protocol_sha256']
 if a.runtime:
  rt.start() if a.runtime=='start' else rt.stop();return
 assigned=jobs(a.stage)
 if a.one:
  from course_dynamics_repair import run
  run.BASE=BASE;run.CONFIG=CONFIG
  run.execute(next(j for j in assigned if j['tag']==a.one));return
 if a.stage=='confirmation':
  receipt=read(BASE/'ADAPTER_DEVELOPMENT.json');assert receipt['request_gate_pass'] and receipt['control_gate_pass']
 cmd=[str(ROOT/'.venv/bin/python'),'-m','course_transfer.run','--worker',str(a.worker),'--stage',a.stage]
 batches=[assigned[i:i+6] for i in range(0,len(assigned),6)]
 for k,b in enumerate(batches):
  if k%2!=a.worker:continue
  if all((BASE/'runs'/j['tag']/'reference.json').exists() for j in b):continue
  with (BASE/'logs'/('worker'+str(a.worker)+'.log')).open('a') as f:
   subprocess.run(cmd+['--runtime','stop'],stdout=f,stderr=subprocess.STDOUT,check=True)
   subprocess.run(cmd+['--runtime','start'],stdout=f,stderr=subprocess.STDOUT,check=True)
  for j in b:
   with (BASE/'logs'/(j['tag']+'.log')).open('a') as f:subprocess.run(cmd+['--one',j['tag']],stdout=f,stderr=subprocess.STDOUT,check=True)
   print('COMPLETE',j['tag'],flush=True)
 with (BASE/'logs'/('worker'+str(a.worker)+'.log')).open('a') as f:subprocess.run(cmd+['--runtime','stop'],stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
 main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
