"""Continue independent frozen transfer/successor work after all main workers exit."""
import os,sys,time,subprocess
from .common import BASE,read,write

def command(args,log,environment=None):
 with (BASE/'runtime'/log).open('a') as f:
  result=subprocess.run([sys.executable]+args,stdout=f,stderr=subprocess.STDOUT,env=environment)
 assert result.returncode==0,(args,result.returncode)

def worker(worker,family,kind):
 global command
 from .worker_job import run
 command=lambda args,log,environment=None:run(args,worker,log,environment)
 if kind=='successor':command(['-m','research_selection.engine.successors',str(worker),family],'successors_'+family+'.log');return
 mainmap='Town04' if family=='SF02' else 'Town01';env=dict(os.environ,M06_MAP=mainmap)
 command(['-m','research_selection.engine.campaign','run','--worker',str(worker),'--family',family,'--cohort','1200','--transfer'],'transfer_main_'+family+'.log',env)
 command(['-m','research_selection.engine.runtime','stop',str(worker)],'transfer_map_stop_'+family+'.log')
 held='Town02' if family=='SF01' else 'Town05';env=dict(os.environ,M06_MAP=held)
 command(['-m','research_selection.engine.campaign','run','--worker',str(worker),'--family',family,'--cohort','1200','--transfer'],'transfer_site_'+family+'.log',env)

def main():
 import psutil
 from .orchestrate import gate
 gate(960,True)
 # A completed matrix does not itself prove its acquisition process exited.
 while any('research_selection.engine.campaign' in (p.info['cmdline'] or []) for p in psutil.process_iter(['cmdline'])):time.sleep(2)
 jobs=[]
 for i,family in enumerate(['SF01','SF02','SF03','SF04']):
  for w,kind in [(i,'transfer'),(i+4,'successor')]:
   log=(BASE/'runtime'/('post_worker%d.log'%w)).open('a');p=subprocess.Popen([sys.executable,'-m','research_selection.engine.post_acquisition',str(w),family,kind],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log,w,kind))
 failures=[]
 for p,log,w,kind in jobs:
  code=p.wait();log.close()
  if code:failures.append(dict(worker=w,kind=kind,exit=code))
 write(BASE/'post_acquisition_completed.json',dict(time=time.time(),failures=failures));assert not failures,failures
if __name__=='__main__':
 if len(sys.argv)>1:worker(int(sys.argv[1]),sys.argv[2],sys.argv[3])
 else:main()
