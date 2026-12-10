"""Lineage-level uncertainty and proposal/search/deadline attribution."""
import json,collections,math
import numpy as np
from .common import ROOT,BASE,write,resolve_run,open_trace
from .archive import group_status
from .history_scope import checked_status
def outcome(tag):
 p=BASE/'runs'/resolve_run(tag)/'outcome.json';return json.loads(p.read_text()) if p.exists() else None
def bootstrap(values,seed=13):
 if not values:return None
 a=np.asarray(values,dtype=float);rng=np.random.RandomState(seed);b=a[rng.randint(len(a),size=(2000,len(a)))].mean(1);return dict(mean=float(a.mean()),lineages=len(a),ci95=[float(x) for x in np.quantile(b,[.025,.975])])
def analyze(write_output=True):
 m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());entries=[];live=[]
 for l in m['lineages']:
  if l['split']!='test':continue
  for seed in [0,1,2]:
   for arm in ['U','PU','P']:
    ranks=[0] if arm=='P' else [0,1];statuses=[];physical_statuses=[]
    for rank in ranks:
     tags=[resolve_run(w['id']+'_P_seed%d'%seed if arm=='P' else w['id']+'_'+arm+'_seed%d_rank%d'%(seed,rank)) for w in l['worlds']];oo=[outcome(t) for t in tags];statuses.append(checked_status(tags,oo,input_run=resolve_run(l['worlds'][0]['id']+'_reference_B')));physical_statuses.append(group_status(oo))
    first=next((i+1 for i,s in enumerate(statuses) if s=='SUPPORTED'),None);entries.append(dict(lineage=l['id'],seed=seed,arm=arm,rank_statuses=statuses,physical_rank_statuses=physical_statuses,any_supported=first is not None,any_physical_world_pass='SUPPORTED' in physical_statuses,first_supported_calls_per_world=first,all_assigned_profile_labels_qualified=all(s!='UNKNOWN' for s in statuses)))
    tags=[resolve_run(w['id']+'_live_'+arm+'_seed%d'%seed) for w in l['worlds']];oo=[outcome(t) for t in tags];selections=[]
    for tag in tags:
     p=BASE/'runs'/resolve_run(tag)/'live_selection.json';selections.append(json.loads(p.read_text()) if p.exists() else None)
    live.append(dict(lineage=l['id'],panel=l['coordinates']['panel'],seed=seed,arm=arm,status=checked_status(tags,oo),paired_input_status=checked_status(tags,oo,input_run=resolve_run(l['worlds'][0]['id']+'_reference_B')),physical_world_status=group_status(oo),mean_progress_m=float(np.mean([o['progress_m'] for o in oo])) if all(oo) else None,selected_families=[s['response']['descriptor']['family'] for s in selections if s and s.get('selected_controller_executed') and s.get('response')],no_query=[s.get('query') is None if s else None for s in selections],selected=[s.get('selected_controller_executed',False) if s else None for s in selections],fallback=[s.get('fallback_executed',False) if s else None for s in selections],planning_seconds=[s['response']['planning_seconds'] for s in selections if s and s.get('response')],selected_wall_latency=[s['response']['observed_response_wall_s'] for s in selections if s and s.get('selected_controller_executed') and s.get('response')],all_world_records=all(s is not None for s in selections)))
 metrics={}
 for arm in ['U','P','PU']:
  # Seed averages per independent lineage, not frames/worlds as independent N.
  vals=[];livevals=[]
  for l in [x for x in m['lineages'] if x['split']=='test']:
   vals.append(np.mean([float(e['any_supported']) for e in entries if e['lineage']==l['id'] and e['arm']==arm]));livevals.append(np.mean([float(e['status']=='SUPPORTED') for e in live if e['lineage']==l['id'] and e['arm']==arm]))
  physical=[np.mean([float(e['any_physical_world_pass']) for e in entries if e['lineage']==l['id'] and e['arm']==arm]) for l in m['lineages'] if l['split']=='test']
  metrics[arm]=dict(offline_any_supported=bootstrap(vals),physical_all_world_pass_before_history_gate=bootstrap(physical),fresh_live_supported=bootstrap(livevals),seed_offline_rates=[float(np.mean([e['any_supported'] for e in entries if e['arm']==arm and e['seed']==seed])) for seed in [0,1,2]],fallback_worlds=sum(sum(v is True for v in e['fallback']) for e in live if e['arm']==arm),selected_worlds=sum(sum(v is True for v in e['selected']) for e in live if e['arm']==arm))
  for field in ['planning_seconds','selected_wall_latency']:
   timing=[v for e in live if e['arm']==arm for v in e[field]];metrics[arm][field]=dict(n=len(timing),median=float(np.median(timing)),p95=float(np.percentile(timing,95)),max=float(max(timing))) if timing else None
  metrics[arm]['no_query_worlds']=sum(sum(v is True for v in e['no_query']) for e in live if e['arm']==arm)
  metrics[arm]['selected_families']=dict(collections.Counter(f for e in live if e['arm']==arm for f in e['selected_families']))
 delta=[];physical_delta=[]
 for l in [x for x in m['lineages'] if x['split']=='test']:
  pu=np.mean([e['any_supported'] for e in entries if e['lineage']==l['id'] and e['arm']=='PU']);u=np.mean([e['any_supported'] for e in entries if e['lineage']==l['id'] and e['arm']=='U']);delta.append(pu-u)
  physical_delta.append(float(np.mean([e['any_physical_world_pass'] for e in entries if e['lineage']==l['id'] and e['arm']=='PU'])-np.mean([e['any_physical_world_pass'] for e in entries if e['lineage']==l['id'] and e['arm']=='U'])))
 baselines={};p_minus_b=[]
 for family in ['B','F']:
  records=[]
  for l in [x for x in m['lineages'] if x['split']=='test']:
   tags=[resolve_run(w['id']+'_reference_'+family) for w in l['worlds']];oo=[outcome(t) for t in tags];status=checked_status(tags,oo,input_run=resolve_run(l['worlds'][0]['id']+'_reference_B'));records.append(dict(lineage=l['id'],status=status,physical_world_status=group_status(oo),mean_progress_m=float(np.mean([o['progress_m'] for o in oo])) if all(oo) else None))
   if family=='B':p_minus_b.append(float(np.mean([e['any_supported'] for e in entries if e['lineage']==l['id'] and e['arm']=='P']))-float(status=='SUPPORTED'))
  baselines[family]=dict(records=records,qualified_supported=bootstrap([float(x['status']=='SUPPORTED') for x in records]),physical_all_world_pass=bootstrap([float(x['physical_world_status']=='SUPPORTED') for x in records]),physical_calls_per_world=1)
 utility={}
 for family in ['B','F']:
  diffs=[];pairs=[]
  for ref in baselines[family]['records']:
   selected=[e for e in live if e['lineage']==ref['lineage'] and e['arm']=='P' and e['status']=='SUPPORTED' and e['paired_input_status']=='SUPPORTED' and all(e['selected'])]
   if ref['status']!='SUPPORTED' or not selected:continue
   values=[e['mean_progress_m']-ref['mean_progress_m'] for e in selected];diffs.append(float(np.mean(values)));pairs.extend(dict(lineage=e['lineage'],panel=e['panel'],seed=e['seed'],delta_progress_m=v) for e,v in zip(selected,values))
  utility[family]=dict(qualified_selected_subset=bootstrap(diffs),matched_seed_pairs=len(pairs),pairs=pairs,scope='Progress preference only, on jointly supported and input-history-qualified selected-controller pairs; protected braking remains a valid recovery. Not an all-assigned safety improvement.')
 result=dict(offline=entries,live=live,metrics=metrics,fixed_baselines=baselines,selected_P_progress_minus_fixed=utility,paired_P_minus_fixed_B=bootstrap(p_minus_b),paired_PU_minus_U=bootstrap(delta),paired_physical_PU_minus_U=bootstrap(physical_delta),unknown_not_negative=True,note='All-assigned success denominator includes missing/unknown as not demonstrated, never as a refutation. Physical all-world passes are separately reported because history mismatches can affect comparative support. Parent status masks retained. Bootstrap resamples independent lineages and averages training seeds within lineage.')
 if write_output:write(BASE/'comparison_results.json',result)
 print(json.dumps(metrics,indent=2));return result
if __name__=='__main__':analyze()
