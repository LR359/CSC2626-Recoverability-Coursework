"""Execute the fixed offline/live/capture protocol after primary training freezes."""
import sys,time,subprocess,concurrent.futures,os
from .common import BASE,read,write
from .worker_job import run as worker_run

def learning(module):
 with (BASE/'runtime'/(module+'_execution.log')).open('a') as log:
  r=subprocess.run(['.venv-learning/bin/python','-m','research_selection.engine.'+module],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
 assert r.returncode==0,(module,r.returncode)

def family_work(worker,family):
 for protocol in ['one_shot','events','latency']:worker_run(['-m','research_selection.engine.live',str(worker),family,protocol],worker,'live_'+family+'_'+protocol+'.log')
 worker_run(['-m','research_selection.engine.on_policy',str(worker),family],worker,'on_policy_'+family+'.log')
 worker_run(['-m','research_selection.engine.gallery','capture',str(worker),family],worker,'gallery_'+family+'.log')

def main():
 while not (BASE/'training_completed.json').exists() or not (BASE/'live_plan.json').exists():time.sleep(10)
 while not (BASE/'runtime/merge_window_complete.json').exists():time.sleep(10)
 if not (BASE/'evaluation/completed.json').exists():learning('evaluate')
 if not (BASE/'gallery_plan.json').exists():
  r=subprocess.run(['.venv-learning/bin/python','-m','research_selection.engine.gallery','plan']);assert r.returncode==0
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
  jobs=[pool.submit(family_work,i+4,f) for i,f in enumerate(['SF01','SF02','SF03','SF04'])]
  if not (BASE/'evaluation/diagnostics_complete.json').exists():jobs.append(pool.submit(learning,'diagnostics'))
  for j in jobs:j.result()
 learning('on_policy_fit')
 if read(BASE/'on_policy/live_plan.json')['eligible']:
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   jobs=[pool.submit(worker_run,['-m','research_selection.engine.on_policy_live',str(i+4),f],i+4,'on_policy_live_'+f+'.log') for i,f in enumerate(['SF01','SF02','SF03','SF04'])]
   for j in jobs:j.result()
 with (BASE/'runtime/gallery_build.log').open('a') as log:
  r=subprocess.run(['.venv-learning/bin/python','-m','research_selection.engine.gallery','build'],stdout=log,stderr=subprocess.STDOUT);assert r.returncode==0
 write(BASE/'experiments_completed.json',dict(time=time.time(),complete=True))
if __name__=='__main__':main()
