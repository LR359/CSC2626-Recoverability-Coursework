"""Causal search producer. Requires frozen histories; never reads test outcomes."""
import json,time
from .common import ROOT,BASE,write,digest,resolve_run
from .search import history,optimize
from .workqueue import enqueue
def run():
 m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text())
 for i,l in enumerate(m['lineages']):
  target=BASE/'search'/(l['id']+'_U.json')
  if target.exists():continue
  # All six references have the same observation-conditioned approach until the
  # common cue. Use the first available completed prefix, never its outcome.
  ref=None
  while ref is None:
   for family in ['B','F','R','BR','L','RA']:
    candidate=l['worlds'][0]['id']+'_reference_'+family
    if (BASE/'runs'/resolve_run(candidate)/'execution.json').exists():ref=candidate;break
   if ref is None:time.sleep(2)
  h=history(ref)
  if h['query'] is None:
   write(target,dict(history=h,status='NO_QUERY',model_rollouts=0,shortlist=[],scope='Encounter not triggered under the declared cue; all references still executed.'));continue
  result=optimize(h,13000+i);result.update(lineage=l['id'],split=l['split'],model_sha256=digest(ROOT/'configs/mission13/screening_model.json'));write(target,result);jobs=[]
  for rank,c in enumerate(result['shortlist']):
   for w in l['worlds']:
    jobs.append(dict(tag=w['id']+'_search_U_%02d'%rank,kind='offline_search',lineage=l['id'],split=l['split'],world=w['id'],spec=w['spec'],ego_speed_kmh=l['coordinates']['ego_speed_kmh'],origin='cue',command_delay=.2,policy=c['descriptor'],model_source=str(target.relative_to(ROOT)),candidate_rank=rank,screen_rejection_audit=bool(c.get('audit_rejected'))))
  enqueue(jobs);print('PROPOSED',l['id'],result['wall_seconds'],len(jobs),flush=True)
 write(BASE/'search_producer_complete.json',dict(lineages=len(m['lineages']),completed=True))
if __name__=='__main__':run()
