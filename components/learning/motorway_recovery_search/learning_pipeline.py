"""Wait for complete TRAIN evidence, fit once per seed, then evaluate held-out."""
import json,time,subprocess,sys,os
from .common import ROOT,BASE,write,resolve_run
from .workqueue import enqueue
def ready():
 m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text())
 for l in m['lineages']:
  if l['split']!='train':continue
  sp=BASE/'search'/(l['id']+'_U.json')
  if not sp.exists():return False
  search=json.loads(sp.read_text())
  for w in l['worlds']:
   tags=[w['id']+'_'+d['id'] for d in m['references']]+[w['id']+'_search_U_%02d'%i for i in range(len(search['shortlist']))]
   for tag in tags:
    p=BASE/'runs'/resolve_run(tag)/'outcome.json'
    if not p.exists():return False
    try:json.loads(p.read_text())
    except json.JSONDecodeError:return False
 return True
def run():
 while not ready():time.sleep(15)
 write(BASE/'TRAIN_READY.json',dict(time=time.time(),all_assigned_train_world_outcomes_present=True));print('TRAIN_EVIDENCE_COMPLETE',flush=True)
 from .proposal import train
 train()
 if len(list((BASE/'learning').glob('proposal_seed*.pt')))<3:print('LEARNING_BLOCKED_SEE_REPORT',flush=True);return
 service=BASE/'planner_service.json'
 if not service.exists():
  log=(BASE/'runtime/planner_service.log').open('a');p=subprocess.Popen([sys.executable,'-m','motorway_recovery_search.planner_service'],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();write(BASE/'planner_service_launch.json',dict(pid=p.pid,time=time.time()))
 while not service.exists():time.sleep(1)
 from .comparison import produce,live_jobs
 enqueue(live_jobs());print('FRESH_LIVE_QUEUED',flush=True);produce();write(BASE/'learning_pipeline_complete.json',dict(completed=True,time=time.time()))
if __name__=='__main__':run()
