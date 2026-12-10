"""Additional diagnostic deployment only within the prospectively fixed system cap."""
import sys
from .common import BASE,read,write
from .live import run_system
def main(worker,family):
 plan=read(BASE/'on_policy/live_plan.json')
 if not plan['eligible']:return
 parents={p['id']:p for p in read(BASE/'acquisition_manifest.json')['parents']};sites={s['id']:s for s in read(BASE/'site_candidates.json')};out=BASE/'live/on_policy_events';out.mkdir(parents=True,exist_ok=True)
 for pid in plan['parents']:
  p=parents[pid]
  if p['family']!=family:continue
  for spec in plan['systems']:
   path=out/(pid+'__'+spec['name']+'.json');g=read(path) if path.exists() else dict(parent=p,system=spec,records=[],protocol='on_policy_events',delay_ticks=0,complete=False)
   if g['complete']:continue
   for world in p['worlds']:
    if world not in [r['world'] for r in g['records']]:g['records'].append(run_system(spec,p,sites[p['site_id']],world,worker,event=True));write(path,g)
   from .audit import compare_initial
   from .evidence import aggregate
   g['initial_audit']=compare_initial([r['run'] for r in g['records']]);g['robust_status']=aggregate(p['worlds'],g['records']) if g['initial_audit']['match'] else 'UNRESOLVED';g['complete']=True;write(path,g);print('ON_POLICY_LIVE',pid,spec['name'],flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
