"""Recover task-owned simulator processes without retrying scientific outcomes."""
import subprocess,time,sys
from .common import BASE,read,write

def run(args,worker,logname,environment=None,retries=3):
 path=BASE/'runtime'/logname;receipt=BASE/'runtime'/(logname+'.recoveries.json');recoveries=read(receipt) if receipt.exists() else []
 for retry in range(retries+1):
  with path.open('a') as log:
   started=time.time();p=subprocess.Popen(['.venv/bin/python']+args,stdout=log,stderr=subprocess.STDOUT,env=environment)
   while p.poll() is None:
    if time.time()-max(started,path.stat().st_mtime)>600:
     p.terminate()
     try:p.wait(10)
     except subprocess.TimeoutExpired:p.kill();p.wait()
     break
    time.sleep(5)
  if p.returncode==0:return
  recoveries.append(dict(time=time.time(),args=args,worker=worker,pid=p.pid,exit=p.returncode,retry=retry,reason='Nonzero process exit or 600-second silence; completed evidence is preserved, outcomes never trigger retries.'));write(receipt,recoveries)
  with (BASE/'runtime'/('worker%d_job_restart.log'%worker)).open('a') as log:
   r=subprocess.run(['.venv/bin/python','-m','research_selection.engine.runtime','stop',str(worker)],stdout=log,stderr=subprocess.STDOUT)
  assert r.returncode==0
 raise RuntimeError('Owned worker job failed after bounded process recovery: '+str(args))
