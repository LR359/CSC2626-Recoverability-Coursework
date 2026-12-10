"""Frozen matched-budget held-out comparisons and fresh deadline executions."""
import json,time,copy
from .common import ROOT,BASE,write,digest,resolve_run
from .policies import FAMILIES
from .search import history
from .fast_search import optimize
from .proposal import load,predict
from .workqueue import enqueue
from .zstd_codec import encode
def generation():
 p=BASE/'comparison_generation.json'
 return json.loads(p.read_text()).get('suffix','') if p.exists() else ''
def save_search(path,result):
 candidates=result.pop('candidates',None)
 if candidates is not None:
  archive=path.with_suffix('.candidates.json.zst');archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(encode(json.dumps(candidates,separators=(',',':')).encode()));result['candidates_archive']=str(archive.relative_to(ROOT));result['candidates_sha256']=digest(archive)
 write(path,result)
def policy_job(l,w,tag,kind,descriptor,**extra):
 return dict(tag=tag+generation(),logical_tag=tag,kind=kind,lineage=l['id'],split=l['split'],world=w['id'],spec=w['spec'],ego_speed_kmh=l['coordinates']['ego_speed_kmh'],origin='cue',command_delay=.2,policy=descriptor,**extra)
def produce():
 m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());models={s:load(s) for s in [0,1,2]};jobs=[]
 for index,l in enumerate(m['lineages']):
  if l['split']=='train':continue
  ref=l['worlds'][0]['id']+'_reference_B'
  while not (BASE/'runs'/resolve_run(ref)/'execution.json').exists():time.sleep(2)
  h=history(ref)
  for seed in [0,1,2]:
   target=BASE/('comparison'+generation())/(l['id']+'_seed%d.json'%seed)
   if target.exists():continue
   proposal=predict(models[seed],h);record=dict(lineage=l['id'],split=l['split'],seed=seed,checkpoint_sha256=digest(BASE/'learning'/('proposal_seed%d.pt'%seed)),generation=generation(),proposal=proposal,history=h,arms={});jobs=[]
   for w in l['worlds']:jobs.append(policy_job(l,w,w['id']+'_P_seed%d'%seed,'matched_P',proposal['descriptor'],seed=seed,arm='P'))
   if l['split']=='test' and h['query'] is not None:
    for arm in ['U','PU']:
     result=optimize(h,33000+index*17+seed,proposal if arm=='PU' else None);path=BASE/('comparison'+generation())/(l['id']+'_'+arm+'_seed%d.json'%seed);chosen=[min(result['shortlist'][:6],key=lambda c:c['surrogate']),result['shortlist'][6]];record['arms'][arm]=dict(model_rollouts=result['model_rollouts'],wall_seconds=result['wall_seconds'],candidates=chosen,physical_calls_per_world=2);save_search(path,result)
     for rank,c in enumerate(chosen):
      for w in l['worlds']:jobs.append(policy_job(l,w,w['id']+'_'+arm+'_seed%d_rank%d'%(seed,rank),'matched_'+arm,c['descriptor'],seed=seed,arm=arm,rank=rank,screen_rejection_audit=rank==1,model_source=str(path.relative_to(ROOT))))
   write(target,record);enqueue(jobs);print('MATCHED_PROPOSED',l['id'],seed,len(jobs),flush=True)
 write(BASE/'comparison_producer_complete.json',dict(completed=True))
def live_jobs():
 m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());jobs=[];fallback=next(d for d in m['references'] if d['family']=='B')
 for l in m['lineages']:
  if l['split']!='test':continue
  for seed in [0,1,2]:
   for arm in ['U','P','PU']:
    for w in l['worlds']:jobs.append(policy_job(l,w,w['id']+'_live_'+arm+'_seed%d'%seed,'fresh_live',fallback,live=dict(arm=arm,seed=seed),seed=seed,arm=arm))
 return jobs
if __name__=='__main__':
 import sys
 if '--live-jobs' in sys.argv:write(ROOT/'configs/mission13/live_jobs.json',live_jobs());print('Prepared fresh live jobs')
 else:produce()
