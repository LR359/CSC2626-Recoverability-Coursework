"""Same frozen acquisition, partitioned into disjoint deterministic shards."""
import subprocess,time,sys,concurrent.futures
from .common import BASE,write,read
from .orchestrate import gate

def acquire(worker,family,cohort,shard):
 """Bound native client hangs; atomic completed cells survive process recovery."""
 path=BASE/'runtime'/('acquisition_%d_%s_shard%d.log'%(cohort,family,shard))
 recoveries=[]
 for retry in range(4):
  with path.open('a') as log:
   launched=time.time();p=subprocess.Popen([sys.executable,'-m','research_selection.engine.campaign','run','--worker',str(worker),'--family',family,'--cohort',str(cohort),'--shard',str(shard),'--shards','2'],stdout=log,stderr=subprocess.STDOUT)
   while p.poll() is None:
    if time.time()-max(launched,path.stat().st_mtime)>600:
     p.terminate()
     try:p.wait(10)
     except subprocess.TimeoutExpired:p.kill();p.wait()
     recoveries.append(dict(time=time.time(),reason='No progress output for 600 seconds; native client hang or stalled episode.',pid=p.pid,retry=retry))
     break
    time.sleep(5)
   if p.returncode==0:return dict(worker=worker,exit=0,recoveries=recoveries)
  # A failed cell is never accepted. Stop only this task-owned server in a
  # separate process; the next client starts a fresh world and replays the cell.
  with (BASE/'runtime'/('worker%d_recoveries.log'%worker)).open('a') as log:
   stopped=subprocess.run([sys.executable,'-m','research_selection.engine.runtime','stop',str(worker)],stdout=log,stderr=subprocess.STDOUT)
  write(BASE/'runtime'/('worker%d_client_recoveries.json'%worker),recoveries)
  if stopped.returncode:break
 return dict(worker=worker,exit=p.returncode,recoveries=recoveries)

def main():
 gate(128,True)
 for cohort in [384,960]:
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
   jobs=[pool.submit(acquire,i+shard*4,family,cohort,shard) for shard in [0,1] for i,family in enumerate(['SF01','SF02','SF03','SF04'])]
   receipts=[j.result() for j in jobs]
  failures=[r for r in receipts if r['exit']]
  write(BASE/'runtime'/('cohort%d_eight_processes.json'%cohort),dict(failures=failures,time=time.time()));assert not failures,failures;print('COHORT COMPLETE',gate(cohort),flush=True)
if __name__=='__main__':main()
