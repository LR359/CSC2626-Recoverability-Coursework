"""Group complete policy/world evidence; missing or invalid is not a negative."""
import json,hashlib
from .common import ROOT,BASE,write,digest,resolve_run

def group_status(outcomes):
 if any(o and o['status']=='REFUTED' for o in outcomes):return 'REFUTED'
 if all(o and o['status']=='SUPPORTED' for o in outcomes):return 'SUPPORTED'
 return 'UNKNOWN'
def build(split=None,write_output=True):
 manifest=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());parents=[]
 for l in manifest['lineages']:
  if split and l['split']!=split:continue
  entries=[(d['id'],d,[w['id']+'_'+d['id'] for w in l['worlds']],False) for d in manifest['references']]
  search=BASE/'search'/(l['id']+'_U.json')
  if search.exists():
   record=json.loads(search.read_text())
   for rank,c in enumerate(record['shortlist']):entries.append(('local_U_%02d'%rank,c['descriptor'],[w['id']+'_search_U_%02d'%rank for w in l['worlds']],bool(c.get('audit_rejected'))))
  for coordinate,descriptor,runs,audit in entries:
   outcomes=[];worlds=[]
   for run in runs:
    run=resolve_run(run);p=BASE/'runs'/run;o=json.loads((p/'outcome.json').read_text()) if (p/'outcome.json').exists() else None;outcomes.append(o);worlds.append(dict(run=run,status=o['status'] if o else 'MISSING',policy_status=o.get('policy_status') if o else None,margins=o['margins'] if o else None,terminal=o['terminal_mode'] if o else None,failures=o['failures'] if o else None,scene_failures=o['scene_quality_failures'] if o else None))
   physical_status=group_status(outcomes);status=physical_status;history_qualification=None
   if len(runs)>1 and all(o is not None for o in outcomes):
    from .history_scope import qualify
    history_qualification=qualify([w['run'] for w in worlds])
    if not history_qualification['qualified']:status='UNKNOWN'
   present=[o for o in outcomes if o];valid=[o for o in outcomes if o and o['status']!='INVALID_SCENE'];scales=dict(envelope=9.80665,clearance=.30,road=.05,stability=.2,terminal_spacing=3.);scores=[]
   for o in valid:
    score=min(v/scales[k] for k,v in o['margins'].items())
    if o['ego_contacts'] or not o['terminal_pass']:score=min(score,-1.)
    scores.append(score)
   complete=len(valid)==len(outcomes) and not (history_qualification and not history_qualification['qualified'])
   parents.append(dict(lineage=l['id'],split=l['split'],panel=l['coordinates']['panel'],coordinate=coordinate,descriptor=descriptor,scope='named_fixed_library' if coordinate.startswith('reference') else 'locally_optimized',required_worlds=len(runs),evidence=worlds,status=status,unknown_mask=[o is None or o['status'] in ['INVALID_SCENE','UNRESOLVED'] for o in outcomes],screen_rejection_audit=audit,minimum_supported_clearance_margin=min((o['margins']['clearance'] for o in present),default=None),minimum_progress_m=min((o['progress_m'] for o in present),default=None),r_pi=min(scores) if complete and scores else None,r_pi_upper_bound=min(scores) if scores else None,robust_margins={k:min(o['margins'][k] for o in valid) for k in scales} if complete and valid else None,score_scales=scales,score_note='Minimum normalized physical margin over complete declared worlds; contact/terminal categorical failure <= -1. Missing worlds give only an upper bound, never a supported scalar. Numerical guard remains separate.'))
   parents[-1].update(conditioned_history_run=worlds[0]['run'],physical_world_status=physical_status,common_history_qualification=history_qualification,history_unknown=bool(history_qualification and not history_qualification['qualified']))
 result=dict(schema='mission13.complete_world_archive.v2',manifest_sha256=digest(ROOT/'configs/mission13/frozen_manifest.json'),parents=parents,scope='Finite complete causal controllers, not physical impossibility. Multi-world profile labels require frozen same-history qualification; mismatches retain physical results but have an unknown same-history profile.',counts={s:sum(p['status']==s for p in parents) for s in ['SUPPORTED','REFUTED','UNKNOWN']})
 if write_output:write(BASE/'DEMONSTRATION_ARCHIVE'/('parents_'+(split or 'all')+'.json'),result)
 return result
if __name__=='__main__':
 import sys
 a=build(sys.argv[1] if len(sys.argv)>1 else None);print(a['counts'])
